"""Synthetic pan footage with a known lens: the test bench of core.pan_calib.

A camera turns about its lens centre (or nearly: translation_m) while it looks at scenery all around it, at a
distance of about scene_m that varies smoothly with direction (scene_spread: exp(±spread) times scene_m, the near
buildings and the far ones of a street), painted with a procedural texture (seeded multi-scale noise, edges, shapes
and lines: the detail SIFT features need). Every frame is rendered through a KNOWN Kannala–Brandt lens (the cv::fisheye model a calibration
record holds), so what core.pan_calib.solve measures can be compared with the truth, parameter by parameter and as
the pixel difference over the whole field.

What can be switched on, each on its own: pixel noise (grey levels, 1σ), a Gaussian blur, a static body in the
lower image (a camera on the car sees its own bonnet or roof, which never moves in the image however the car turns),
translation of the lens centre (a camera held at arm's length, a tripod head that turns about a point behind the
lens: the lens centre swings on a circle about the pivot; translation_m is the farthest it gets from where it
started) and a rolling shutter (rows read top to bottom over readout_ms while the camera turns).

Rendering is direct: each pixel's ray (the lens's inverse, calib_coach.kb_unproject) is turned into the scene by the
frame's rotation, met with the scenery from the lens centre's position (three fixed-point steps on the distance
along the ray), and looked up in the equirectangular
texture (bilinear), at supersample² samples per pixel averaged (anti-aliasing the compressed rim of a fisheye).
Rows are rendered in bands so a full-resolution frame stays within a few hundred MB.

Coordinates: the camera's optical frame (x right, y down, z forward, as OpenCV); the scene frame is the first
frame's optical frame at the start of the path (y down). Pixels are OpenCV's (pixel centre at integer i)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .calib import make_record, nominal_record
from .calib_coach import kb_unproject
from .lens import Lens, Module

BAND_ROWS = 96              # rows rendered at once (memory: rows × width × supersample² × ~80 bytes)


@dataclass
class SynthSettings:
    width: int = 480                    # frame size, px (the lens is scaled to it: keep the sensor's aspect)
    height: int = 384
    frames: int = 36                    # frames along the path
    yaw_deg: float = 60.0               # the pan swings ± this far (left and right)
    pitch_deg: float = 28.0             # the tilt swings ± this far (up and down)
    seconds: float = 24.0               # the path's duration (sets the turn rate a rolling shutter sees)
    noise: float = 0.0                  # grey-level noise, 1σ (0–255 scale)
    blur_px: float = 0.0                # Gaussian blur σ, px
    mask: bool = False                  # a static body in the lower image
    translation_m: float = 0.0          # the farthest the lens centre gets from where it started, m
    scene_m: float = math.inf           # distance of the scenery around the camera, m (inf: at infinity)
    scene_spread: float = 0.5           # the distance varies with direction by exp(± this) (0: a sphere)
    readout_ms: float = 0.0             # rolling-shutter readout, first row to last (0: global shutter)
    supersample: int = 2
    texture_px: int = 0                 # equirectangular texture width (0: about one texel per pixel at the centre)
    seed: int = 0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d['scene_m'] = None if not math.isfinite(self.scene_m) else self.scene_m
        return d

    @staticmethod
    def from_dict(d) -> 'SynthSettings':
        st = SynthSettings()
        for k, v in (d or {}).items():
            if hasattr(st, k):
                setattr(st, k, math.inf if k == 'scene_m' and v is None else type(getattr(st, k))(v))
        return st


@dataclass
class SynthFootage:
    frames: list                        # uint8 grey (height, width)
    rotations: np.ndarray               # (N, 3, 3) camera -> scene at each frame's middle row
    times: np.ndarray                   # (N,) seconds
    record: dict                        # the true lens at the frames' resolution (calib record, OpenCV pixels)
    mask: np.ndarray | None             # True where the static body is
    settings: SynthSettings = field(default_factory=SynthSettings)


# ---------------------------------------------------------------- the true lens
def truth_record(module: Module, lens: Lens, f_pct=1.5, pp_px=(15.0, -15.0), k_pct=(3.0, -3.0, 3.0, -3.0)) -> dict:
    """The library lens as a record at sensor resolution, perturbed the way one unit differs from the datasheet:
    the focal length by f_pct %, the principal point by pp_px (px) and each k by its k_pct %. Deterministic."""
    r = nominal_record(module, lens)
    k = [float(x) * (1 + float(p) / 100) for x, p in zip(r['k'], k_pct)]
    return make_record(r['width'], r['height'], r['fx'] * (1 + f_pct / 100), r['fy'] * (1 + f_pct / 100),
                       r['cx'] + pp_px[0], r['cy'] + pp_px[1], k, serial='SYNTH', source='synthetic', date='')


def scale_record(rec: dict, width: int, height: int) -> dict:
    """The same lens at another resolution (OpenCV pixel coordinates: centres at integers)."""
    sx, sy = width / float(rec['width']), height / float(rec['height'])
    return dict(rec, width=int(width), height=int(height), fx=rec['fx'] * sx, fy=rec['fy'] * sy,
                cx=(rec['cx'] + 0.5) * sx - 0.5, cy=(rec['cy'] + 0.5) * sy - 0.5, k=list(rec['k']))


def params(rec: dict) -> np.ndarray:
    """[fx, fy, cx, cy, k1..k4] of a record (calib_coach's parameter order)."""
    return np.array([rec['fx'], rec['fy'], rec['cx'], rec['cy'], *rec['k'][:4]], float)


# ---------------------------------------------------------------- the scenery
def texture(width: int, seed: int = 0) -> np.ndarray:
    """An equirectangular grey texture (width × width/2, uint8) with detail at every scale: multi-octave seeded
    noise, filled shapes with hard edges, lines and small blobs."""
    import cv2
    w = int(max(256, width)) // 2 * 2
    h = w // 2
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for cells, amp in ((4, 50.0), (16, 34.0), (64, 22.0), (256, 14.0), (w // 6, 10.0)):
        g = rng.standard_normal((max(2, cells // 2), max(2, cells))).astype(np.float32)
        img += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    img = img + 128.0
    n = max(120, int(w * h / 3000))
    for _ in range(n):
        kind = rng.integers(0, 4)
        x, y = int(rng.integers(0, w)), int(rng.integers(int(h * 0.04), int(h * 0.96)))
        s = int(rng.integers(max(3, w // 900), max(6, w // 60)))
        val = float(rng.uniform(0, 255))
        if kind == 0:
            cv2.rectangle(img, (x, y), (x + s, y + int(s * rng.uniform(0.4, 2.5))), val, -1)
        elif kind == 1:
            cv2.circle(img, (x, y), max(2, s // 2), val, -1)
        elif kind == 2:
            ang = rng.uniform(0, math.pi)
            dx, dy = int(3 * s * math.cos(ang)), int(3 * s * math.sin(ang))
            cv2.line(img, (x - dx, y - dy), (x + dx, y + dy), val, int(rng.integers(1, max(2, s // 4))))
        else:
            pts = (np.array([x, y]) + rng.integers(-s, s, (5, 2))).astype(np.int32)
            cv2.fillPoly(img, [pts], val)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)            # no detail finer than about a texel: no aliasing
    return np.clip(img, 0, 255).astype(np.uint8)


def _body(width: int, height: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A static body in the lower image: (mask, grey image of it). Its edge is a gentle curve, its surface a dark
    paint with a few fixed highlights (they make features that never move)."""
    import cv2
    rng = np.random.default_rng(seed + 7)
    u = np.arange(width)
    edge = height * (0.80 + 0.06 * ((u - width / 2) / (width / 2)) ** 2)
    v = np.arange(height)[:, None]
    mask = v >= edge[None, :]
    body = np.full((height, width), 52.0, np.float32)
    body += 18 * cv2.resize(rng.standard_normal((6, 12)).astype(np.float32), (width, height),
                            interpolation=cv2.INTER_CUBIC)
    for _ in range(14):
        x, y = int(rng.integers(0, width)), int(rng.integers(int(height * 0.82), height))
        cv2.circle(body, (x, y), int(rng.integers(2, max(3, width // 80))), float(rng.uniform(120, 230)), -1)
    return mask, np.clip(body, 0, 255)


# ---------------------------------------------------------------- the path
def _rot(yaw_deg, pitch_deg) -> np.ndarray:
    """Camera -> scene for a pan of yaw (to the right) then a tilt of pitch (up), optical frame (y down)."""
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), math.sin(b)], [0, -math.sin(b), math.cos(b)]])
    return ry @ rx


def path_angles(st: SynthSettings, s) -> tuple[np.ndarray, np.ndarray]:
    """(yaw, pitch) in degrees at path positions s in [0, 1]: a 1:2 Lissajous figure (one swing left and right,
    two up and down), so the scenery passes through every part of the image and the turn axes vary."""
    s = np.asarray(s, float)
    return st.yaw_deg * np.sin(2 * math.pi * s), st.pitch_deg * np.sin(4 * math.pi * s + 0.6) - \
        st.pitch_deg * math.sin(0.6)


def rotation_at(st: SynthSettings, s) -> np.ndarray:
    y, p = path_angles(st, np.atleast_1d(s))
    return np.stack([_rot(a, b) for a, b in zip(y, p)])


# ---------------------------------------------------------------- rendering
def _depth(depth_tex, q, st: SynthSettings) -> np.ndarray:
    """The scenery's distance (m) in scene directions q (..., 3): scene_m × exp(spread × a smooth field in ±1)."""
    if depth_tex is None:
        return np.full(q.shape[:-1] + (1,), st.scene_m)
    import cv2
    th, tw = depth_tex.shape
    lon = np.arctan2(q[..., 0], q[..., 2])
    lat = np.arcsin(np.clip(-q[..., 1], -1, 1))
    mx = ((lon / (2 * math.pi) + 0.5) * tw - 0.5).astype(np.float32)
    my = ((0.5 - lat / math.pi) * th - 0.5).astype(np.float32)
    shp = mx.shape
    v = cv2.remap(depth_tex, mx.reshape(shp[0], -1), my.reshape(shp[0], -1),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).reshape(shp)
    return (st.scene_m * np.exp(st.scene_spread * np.clip((v - 128.0) / 40.0, -1, 1)))[..., None]


def render(module: Module, lens: Lens, st: SynthSettings | None = None, rec: dict | None = None,
           progress=None) -> SynthFootage:
    """Frames of the path through the lens rec (default truth_record(module, lens)) at st.width × st.height."""
    import cv2
    st = st or SynthSettings()
    full = rec or truth_record(module, lens)
    r = scale_record(full, st.width, st.height)
    p = params(r)
    ss = max(1, int(st.supersample))
    tex_w = int(st.texture_px or min(8192, max(1024, 2 * math.pi * p[0] * 1.1)))
    tex = texture(tex_w, st.seed).astype(np.float32)
    th, tw = tex.shape
    W, H = st.width, st.height
    # sub-pixel sample positions (OpenCV pixels), one band of rows at a time
    off = (np.arange(ss) + 0.5) / ss - 0.5
    n = max(2, int(st.frames))
    s_frame = np.linspace(0, 1, n)
    times = s_frame * st.seconds
    mid = rotation_at(st, s_frame)
    # the lens centre: ahead of a pivot by a lever so it swings on a circle; scaled so its farthest is translation_m
    lever = np.zeros(3)
    if st.translation_m > 0:
        ss_ = np.linspace(0, 1, 721)
        z = np.array([0.0, 0.0, 1.0])
        far = np.max(np.linalg.norm(rotation_at(st, ss_) @ z - z, axis=1))
        lever = z * st.translation_m / max(far, 1e-9)
    depth = None
    if st.scene_spread > 0:
        import cv2
        depth = cv2.GaussianBlur(texture(256, st.seed + 11).astype(np.float32), (0, 0), 1.5)
    mask = body = None
    if st.mask:
        mask, body = _body(W, H, st.seed)
    frames = []
    for i in range(n):
        out = np.zeros((H, W), np.float32)
        for v0 in range(0, H, BAND_ROWS):
            v1 = min(H, v0 + BAND_ROWS)
            vv = np.arange(v0, v1)[:, None] + off[None, :]                      # (rows, ss)
            uu = np.arange(W)[:, None] + off[None, :]                            # (W, ss)
            V = np.repeat(np.repeat(vv[:, None, :, None], W, 1), ss, 3)          # (rows, W, ss, ss)
            U = np.repeat(np.repeat(uu[None, :, None, :], v1 - v0, 0), ss, 2)
            d = kb_unproject(p, U, V)                                            # (rows, W, ss, ss, 3)
            if st.readout_ms > 0:
                # each row is read at its own time: the camera has turned on by then
                t_row = times[i] + (V[..., 0, 0][:, :1].ravel() / H - 0.5) * st.readout_ms / 1000.0
                Rr = rotation_at(st, np.clip(t_row / max(st.seconds, 1e-9), -0.1, 1.1))   # (rows, 3, 3)
                dw = np.einsum('rij,rwabj->rwabi', Rr, d)
                cw = np.einsum('rij,j->ri', Rr, lever)[:, None, None, None, :] - lever
            else:
                dw = d @ mid[i].T
                cw = (mid[i] @ lever - lever)[None, None, None, None, :]
            if math.isfinite(st.scene_m) and st.translation_m > 0:
                # meet the scenery from the lens centre: |c + s d| = D(direction of c + s d), by fixed-point steps
                cd = np.sum(cw * dw, -1, keepdims=True)
                cc = np.sum(cw * cw, -1, keepdims=True)
                q = dw
                for _ in range(3):
                    D = _depth(depth, q, st)
                    s_ = -cd + np.sqrt(np.maximum(cd * cd - cc + D * D, 0))
                    q = cw + s_ * dw
                    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
                dw = q
            lon = np.arctan2(dw[..., 0], dw[..., 2])
            lat = np.arcsin(np.clip(-dw[..., 1], -1, 1))
            mx = ((lon / (2 * math.pi) + 0.5) * tw - 0.5).astype(np.float32)
            my = ((0.5 - lat / math.pi) * th - 0.5).astype(np.float32)
            rows = v1 - v0
            sam = cv2.remap(tex, mx.reshape(rows, -1), my.reshape(rows, -1), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_WRAP)
            out[v0:v1] = sam.reshape(rows, W, ss, ss).mean(axis=(2, 3))
            del d, dw, U, V
        if body is not None:
            out[mask] = body[mask]
        if st.blur_px > 0:
            out = cv2.GaussianBlur(out, (0, 0), st.blur_px)
        if st.noise > 0:
            out += np.random.default_rng(st.seed * 1000 + i + 1).normal(0, st.noise, out.shape).astype(np.float32)
        frames.append(np.clip(np.round(out), 0, 255).astype(np.uint8))
        if progress:
            progress((i + 1) / n, f'rendered frame {i + 1} of {n}')
    return SynthFootage(frames, mid, times, r, mask, st)


def field_error(truth: dict, measured: dict, n: int = 40) -> dict:
    """How far apart the true and the measured lens put the same ray, over the true image (both records at the same
    resolution): max and RMS pixels over an n × n grid inside the image circle the record covers (θ ≤ 87°)."""
    pt, pm = params(truth), params(measured)
    sx = truth['width'] / float(measured['width'])
    pm = pm * np.array([sx, truth['height'] / float(measured['height']), 1, 1, 1, 1, 1, 1])
    pm[2] = (measured['cx'] + 0.5) * sx - 0.5
    pm[3] = (measured['cy'] + 0.5) * truth['height'] / float(measured['height']) - 0.5
    us = (np.arange(n) + 0.5) / n * truth['width'] - 0.5
    vs = (np.arange(n) + 0.5) / n * truth['height'] - 0.5
    U, V = np.meshgrid(us, vs)
    d = kb_unproject(pt, U.ravel(), V.ravel())
    keep = np.arccos(np.clip(d[:, 2], -1, 1)) <= math.radians(87.0)
    from .calib_coach import kb_project
    uv, _ = kb_project(pm, d[keep])
    e = np.hypot(uv[:, 0] - U.ravel()[keep], uv[:, 1] - V.ravel()[keep])
    return {'max_px': float(e.max()), 'rms_px': float(np.sqrt(np.mean(e ** 2)))}


__all__ = ['SynthSettings', 'SynthFootage', 'truth_record', 'scale_record', 'params', 'texture', 'render',
           'field_error', 'path_angles', 'rotation_at']


def trial(module: Module, lens: Lens, st: SynthSettings | None = None, settings=None, progress=None) -> dict:
    """Render footage, solve it with core.pan_calib and compare with the truth: the errors of fx, fy, cx, cy (px at
    the frames' resolution), the field difference (max, RMS px; also in sensor pixels) and what the solve reported."""
    from . import pan_calib as PC
    st = st or SynthSettings()
    foot = render(module, lens, st)
    res = PC.solve(list(zip(foot.frames, foot.times)), module, lens, settings, progress=progress)
    out = {'settings': st.to_dict(), 'ok': res.ok, 'message': res.message, 'result': res}
    if res.record:
        t, m = foot.record, res.record
        out['errors_px'] = {k: m[k] - t[k] for k in ('fx', 'fy', 'cx', 'cy')}
        out['sigma_px'] = {k: res.sigma[k] for k in ('fx', 'fy', 'cx', 'cy')}
        out['k_errors'] = [a - b for a, b in zip(m['k'], t['k'])]
        out['field'] = field_error(t, m)
        s = module.width_px / float(st.width)
        out['field_sensor_px'] = {k: v * s for k, v in out['field'].items()}
        out['rms_px'] = res.rms_px
    return out


def ideal_tracks(module: Module, lens: Lens, st: SynthSettings | None = None, points: int = 1500,
                 noise_px: float = 0.2, rec: dict | None = None, seed: int = 1, max_theta_deg: float = 85.0):
    """Feature tracks without images: scene directions spread over the sphere, projected through the true lens at
    each frame of the path with Gaussian pixel noise (noise_px, 1σ per axis). (core.pan_calib.Tracks with no first
    rotations, the true record at the frames' resolution, the true rotations.) For the solver's own tests: what it
    does with perfect features."""
    from .calib_coach import kb_project
    from .pan_calib import Tracks
    st = st or SynthSettings()
    r = scale_record(rec or truth_record(module, lens), st.width, st.height)
    p = params(r)
    n = max(2, int(st.frames))
    R = rotation_at(st, np.linspace(0, 1, n))
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((int(points), 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    fr, tk, uv = [], [], []
    for k in range(n):
        dc = X @ R[k]                                           # Rᵀ X: camera terms
        th = np.arccos(np.clip(dc[:, 2], -1, 1))
        u, _ = kb_project(p, dc)
        ok = (th < math.radians(max_theta_deg)) & (u[:, 0] > 0) & (u[:, 0] < st.width - 1) & (u[:, 1] > 0) & \
            (u[:, 1] < st.height - 1)
        i = np.flatnonzero(ok)
        fr.append(np.full(len(i), k))
        tk.append(i)
        uv.append(u[i] + rng.normal(0, noise_px, (len(i), 2)))
    fr, tk, uv = np.concatenate(fr), np.concatenate(tk), np.concatenate(uv)
    keep = np.bincount(tk, minlength=len(X))[tk] >= 2
    _, tk = np.unique(tk[keep], return_inverse=True)
    times = np.linspace(0, st.seconds, n)
    return Tracks(st.width, st.height, fr[keep], tk, uv[keep], None, times), r, R
