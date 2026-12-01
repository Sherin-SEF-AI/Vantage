"""Constants and small helpers every part of the CARLA bridge uses (split out of carla_bridge.py in round 18).

The schemas, limits and role names of a run, Cancelled, the conversions between CARLA's left-handed world and
Vantage's frames (_m, _mirror, pose_matrix, euler_zyx ...), fired_at and feather, and the PNG/JSON writers. It is the
lowest carla_* module: it imports no other, so each of them can import it, and carla_bridge re-exports every name.
Like the whole bridge it runs in CARLA's own Python: numpy only, no carla import (carla is passed in).
"""
from __future__ import annotations

import datetime
import json
import math
import os

import numpy as np

from . import frames as FR


RUN_SCHEMA = 'vantage.sim_run/1'
RIG_SCHEMA = 'vantage.sim_rig/1'
TF_HZ = 50.0
SELF_MARGIN_M = 0.05
VIS_TOL_M = 0.3
MAP_MARGIN_M = 500.0
MAP_MAX_PX = 12000
MAX_CAMERA_JOBS = 6              # camera frames in flight (being encoded and labelled): beyond, the run waits for them
SIGNAL_GRACE_S = 15.0            # after SIGINT / SIGTERM: this long to tidy up, else the watchdog ends the process
# role names of everything a bridge spawns (the ego: CARLA's 'hero', with sensors of the bridge's): tidy_server removes
# only these after a bridge was killed
ROLE_PREFIX = 'vantage_'
ROLE_SENSOR, ROLE_TRAFFIC, ROLE_WALKER, ROLE_TARGET = 'vantage_sensor', 'vantage_traffic', 'vantage_walker', \
    'vantage_target'
ROLE_PROBE = 'vantage_exposure_probe'      # the metering probes (destroyed before the recording starts)
ROLE_SUMO = 'vantage_sumo'          # the vehicles SUMO drives (sumo_cosim.ROLE_SUMO)
TRAFFIC_SOURCES = ('carla', 'sumo')


class Cancelled(Exception):
    pass


# =========================================================================== geometry helpers
def _loc(carla, xyz):
    return carla.Location(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))


def _tf(carla, location, rotation):
    return carla.Transform(_loc(carla, location),
                           carla.Rotation(pitch=float(rotation['pitch']), yaw=float(rotation['yaw']),
                                          roll=float(rotation['roll'])))


def _m(t) -> np.ndarray:
    """4x4 (CARLA axes) of a carla.Transform."""
    return np.array(t.get_matrix(), float)


S4 = np.diag([1.0, -1.0, 1.0, 1.0])


def _mirror(M: np.ndarray) -> np.ndarray:
    """A 4x4 between CARLA frames as one between the mirrored (Vantage-axes) frames."""
    return S4 @ M @ S4


def _kb_project(K, D, model, P):
    """Pixel coordinates (OpenCV) and the angle off the axis of optical-frame points (K, 3), cv2.fisheye's model for
    'equidistant', a plain pinhole otherwise."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    rho = np.hypot(x, y)
    th = np.arctan2(rho, z)
    if model == 'equidistant':
        k1, k2, k3, k4 = (list(D) + [0, 0, 0, 0])[:4]
        t2 = th * th
        thd = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        s = np.where(rho > 1e-12, thd / np.maximum(rho, 1e-12), 0.0)
        u, v = K[0, 0] * x * s + K[0, 2], K[1, 1] * y * s + K[1, 2]
    else:
        zz = np.where(z > 1e-6, z, np.nan)
        u, v = K[0, 0] * x / zz + K[0, 2], K[1, 1] * y / zz + K[1, 2]
    return u, v, th


def _sample(img, x, y, cols=1024):
    """img (h, w, 3) read bilinearly at the points (x, y) (M,): (M, 3). The points go through cv2.remap as a block
    of rows (it takes images under 32767 pixels a side); outside the image reads 0."""
    import cv2
    m = len(x)
    rows = max(-(-m // cols), 1)
    px = np.full(rows * cols, -1.0, np.float32)
    py = np.full(rows * cols, -1.0, np.float32)
    px[:m], py[:m] = x, y
    out = cv2.remap(img, px.reshape(rows, cols), py.reshape(rows, cols), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out.reshape(-1, img.shape[2])[:m]


def fired_at(P, W_prev, W_cur, a) -> np.ndarray:
    """Points P (n, 3) in a sensor's frame at the end of a step (W_cur: world <- sensor then; W_prev: a step
    earlier) as the sensor saw them at the fraction a (n,) of the step: in its pose then, the motion over the step
    interpolated at constant velocity (translation a·t, rotation a·θ about the step's axis). a = 1 leaves them."""
    T = np.linalg.inv(W_prev) @ W_cur                    # sensor at the end -> sensor at the start
    R, t = T[:3, :3], T[:3, 3]
    q = P @ R.T + t                                      # the points in the start pose's frame
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = math.acos(cos)
    a = np.asarray(a, float)[:, None]
    q = q - a * t
    if th < 1e-12:
        return q
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(th))
    phi = -a * th                                        # undo a·θ: into the pose at the firing time
    return q * np.cos(phi) + np.cross(k, q) * np.sin(phi) + k * (q @ k)[:, None] * (1.0 - np.cos(phi))


def feather(out, atlas, blend, devignette=None):
    """The output image (h, w, 3) uint8, read from each pixel's first face, with the cube faces feathered across their
    seams (blend: idx, x, y, w of core.simrig.blend_tables; None leaves it as it is). devignette: a tonemap.Devignette
    per other face's samples, applied before mixing (each sample's vignette is its own view's)."""
    if blend is None or not len(blend[0]):
        return out
    idx, bx, by, bw = blend
    flat = out.reshape(-1, out.shape[2])
    acc = flat[idx].astype(np.float32) * bw[:, :1]
    for j in range(bx.shape[1]):
        smp = _sample(atlas, bx[:, j], by[:, j])
        if devignette is not None:
            smp = devignette[j].apply(smp[None])[0]
        acc += smp.astype(np.float32) * bw[:, 1 + j:2 + j]
    flat[idx] = np.clip(np.rint(acc), 0, 255).astype(out.dtype) if out.dtype == np.uint8 else acc
    return out


# =========================================================================== blueprint attributes
def _attr_value(a):
    """A blueprint attribute's value as its type has it (carla's as_str refuses a number or a bool)."""
    for fn in ('as_str', 'as_int', 'as_float', 'as_bool'):
        try:
            return getattr(a, fn)()
        except Exception:                              # noqa: BLE001 (a cast of the wrong type)
            continue
    return str(a)


# =========================================================================== small helpers
def _rot_x(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _rot_xy(ax, ay):
    return _rot_y(math.degrees(ay)) @ _rot_x(math.degrees(ax))


def pose_matrix(p) -> np.ndarray:
    """Body -> vehicle rotation of a Vantage pose (yaw, pitch, roll degrees; Rz·Ry·Rx, pitch positive down)."""
    return FR.rot_z(float(p['yaw'])) @ _rot_y(float(p['pitch'])) @ _rot_x(float(p['roll']))


def euler_zyx(R) -> list:
    """[yaw, pitch, roll] degrees of a rotation (the inverse of pose_matrix; pitch in [−90, 90])."""
    R = np.asarray(R, float)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(R[2, 0])))))
    if abs(R[2, 0]) < 1.0 - 1e-12:
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    else:
        yaw = math.degrees(math.atan2(-R[0, 1], R[1, 1]))
        roll = 0.0
    return [yaw, pitch, roll]


def _wrap180(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def _in_box(P, b, margin=0.1) -> np.ndarray:
    q = (P - b['centre']) @ b['R']
    L, W, H = b['size_lwh']
    return (np.abs(q[:, 0]) <= L / 2 + margin) & (np.abs(q[:, 1]) <= W / 2 + margin) & \
        (np.abs(q[:, 2]) <= H / 2 + margin)


def _box_points(L, W, H):
    """Corner and face-centre points of a box about its centre and their outward normals (corners: the diagonal)."""
    P, N = [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                P.append([sx * L / 2, sy * W / 2, sz * H / 2])
                n = np.array([sx, sy, sz], float)
                N.append(n / np.linalg.norm(n))
    for ax, half in ((0, L / 2), (1, W / 2), (2, H / 2)):
        for sgn in (-1, 1):
            p = [0.0, 0.0, 0.0]
            p[ax] = sgn * half
            n = [0.0, 0.0, 0.0]
            n[ax] = float(sgn)
            P.append(p)
            N.append(n)
    return np.array(P), np.array(N)


def _png(a) -> bytes:
    import cv2
    ok, buf = cv2.imencode('.png', np.ascontiguousarray(a), [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        raise RuntimeError('PNG encoding failed')
    return buf.tobytes()


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _write_json(path, doc):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(doc, indent=1, default=_jsonable) + '\n')
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
