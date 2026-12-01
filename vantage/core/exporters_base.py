"""What every export writer shares (split out of exporters.py in round 18; exporters.py re-exports every name).

The options and the format record (ExportOptions, ExportFormat), the fixed texts and colours of the documents, safe
file tags, the number formats (_fs, _fn, _sig, _json), the camera model in OpenCV terms (kb_coefficients, CameraModel,
camera_model) and _Ctx, the per-export context every writer receives: the export frame, the units and each camera's
model. It sits below every other exporters_* module so that each can import it without a cycle; nothing here knows a
format.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import rules
from .lens import Intrinsics, Lens, Module, r_of_theta, resolve
from .mathutil import BODY_TO_OPTICAL, quat_from_matrix, rot_zyx
from .project import Camera, Project, Variant


SCHEMA_EXTRINSICS = 'vantage.extrinsics/1'
SCHEMA_JETSON = 'vantage.jetson/1'
ROTATION_TEXT = 'intrinsic Z-Y-X (yaw, pitch, roll); pitch positive down'
AXES_TEXT = 'x forward, y left, z up'
OPTICAL_TEXT = 'OpenCV optical: x right, y down, z forward'
SENSOR_FRAME_TEXT = ('lidars and radars: x forward, y left, z up (REP 103) at the optical centre; GNSS antennas: the '
                     'same axes at the phase centre; IMUs: the IMU\'s own axes at their centre; T_world_sensor maps '
                     'sensor-frame points into this frame')
PLATFORM = 'Jetson AGX Orin'
AIM_LENGTH_M = 0.3

CAM_COLORS = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767']
CAM_ACI = [5, 30, 3, 40, 6, 94, 171, 1]          # nearest AutoCAD colour index per slot, for DXF
SEVERITY_STYLE = {                                # label, fill, text
    'critical': ('CRITICAL', '#d03b3b', '#ffffff'),
    'serious': ('SERIOUS', '#ec835a', '#1b1b1a'),
    'warning': ('WARNING', '#fab219', '#1b1b1a'),
    'good': ('GOOD', '#0ca30c', '#ffffff'),
}
INK, INK2, MUTED, HAIR, TINT, GRID = '#1b1b1a', '#52514e', '#898781', '#d6d4cc', '#f4f3ef', '#ecebe6'

_ORIGIN_TEXT = {
    'rear_axle': 'rear axle centre, on the ground',
    'front_axle': 'front axle centre, on the ground',
    'front_bumper': 'front of the front bumper, on the centreline, on the ground',
    'centre': 'midpoint between the bumpers, on the centreline, on the ground',
}
_FRAME_SHORT = {'rear_axle': 'rear axle', 'front_axle': 'front axle', 'front_bumper': 'front bumper',
                'centre': 'vehicle centre', 'custom': 'custom origin'}


# ====================================================================== public types
@dataclass
class ExportOptions:
    frame: str = 'rear_axle'
    units: str = 'm'
    angles: str = 'deg'
    out_dir: str = ''
    images: dict | None = None     # {'viewport', 'bev', 'coverage', 'cam:<uid>'} -> PNG bytes (from the UI)
    issues: list | None = None     # list[rules.Issue]
    worst_single: tuple | None = None   # (blind m2, cam uid, perturbation) or None
    lut: object | None = None           # stitch.StitchLUT for the bird's-eye remap tables (built on demand if None)
    engine: object | None = None        # analysis.Engine to build them with (a fresh one if None)
    bowl_shape: object | None = None    # bowl.BowlShape for the 3D surround-view bowl (the project's if None)
    bowl_texture: object | None = None  # RGBA texture for it (a synthetic parking scene is rendered if None)


@dataclass
class ExportFormat:
    id: str
    group: str
    label: str
    ext_label: str
    filename: Callable          # (project, variant) -> str | list[str], relative to out_dir
    kind: str                   # 'text' | 'binary'
    multi: bool = False
    default: bool = True        # among the formats batch --export writes when none are named (False: slow or large)


def _safe(s: str) -> str:
    t = re.sub(r'[^A-Za-z0-9_-]+', '_', s or '').strip('_')
    return t or 'cam'


def safe_tags(variant: Variant) -> dict:
    """uid -> file and frame safe tag, unique ignoring case."""
    out, used = {}, set()
    for c in variant.cameras:
        base = _safe(c.tag)
        t, k = base, 2
        while t.lower() in used:
            t, k = f'{base}_{k}', k + 1
        used.add(t.lower())
        out[c.uid] = t
    return out


def sensor_tags(variant: Variant) -> dict:
    """uid -> file and frame safe tag of each lidar and radar, unique ignoring case and apart from the cameras'."""
    out, used = {}, {t.lower() for t in safe_tags(variant).values()}
    for s in variant.sensors:
        base = _safe(s.tag)
        t, k = base, 2
        while t.lower() in used:
            t, k = f'{base}_{k}', k + 1
        used.add(t.lower())
        out[s.uid] = t
    return out


def _view_cams(variant: Variant) -> list:
    return [c for c in variant.cameras if c.visible]


def _names(fmt: ExportFormat, project: Project, variant: Variant) -> list:
    n = fmt.filename(project, variant)
    return [n] if isinstance(n, str) else list(n)


def _slug(s: str) -> str:
    t = re.sub(r'[^a-z0-9]+', '-', (s or '').lower()).strip('-')
    return t or 'variant'


def default_out_dir(project: Project, variant: Variant | None = None) -> str:
    """<project folder>/exports/<variant slug>; needs a saved project."""
    variant = variant or project.variant
    if not project.path:
        raise ValueError('No output folder: set ExportOptions.out_dir or save the project first.')
    return os.path.join(os.path.dirname(os.path.abspath(project.path)), 'exports', _slug(variant.name))


# ====================================================================== numbers
def _fs(v, dp: int) -> str:
    """Fixed decimals, plain ASCII minus, never '-0.000'."""
    s = f'{float(v):.{dp}f}'
    if s.startswith('-') and s.strip('-0.') == '':
        s = s[1:]
    return s


def _fn(v, dp: int):
    """Rounded number for JSON/YAML (int when dp == 0, no negative zero)."""
    r = round(float(v), dp) + 0.0
    if r == 0:
        r = 0.0
    return int(r) if dp == 0 else r


def _sig(v, n: int = 10) -> float:
    return float(f'{float(v):.{n}g}') + 0.0


# ====================================================================== camera model
def kb_coefficients(intr: Intrinsics, samples: int = 256) -> tuple[tuple, float]:
    """Kannala-Brandt k1..k4 for an Intrinsics, and the fit RMS in pixels (0 for native KB lenses).

    theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8), r_px = f_px theta_d,
    i.e. the OpenCV cv::fisheye model. Non-KB projections are fitted by least squares to r_of_theta
    sampled over theta in [0, max_theta].
    """
    if intr.projection == 'kannala_brandt':
        return tuple(float(k) for k in intr.kb), 0.0
    th = np.linspace(0.0, max(float(intr.max_theta), 1e-3), samples + 1)[1:]
    target = np.asarray(r_of_theta(th, 1.0, intr.projection, radial=intr.radial), float)
    A = np.stack([th ** 3, th ** 5, th ** 7, th ** 9], axis=1)
    k, *_ = np.linalg.lstsq(A, target - th, rcond=None)
    resid = th + A @ k - target
    return tuple(float(x) for x in k), float(np.sqrt(np.mean(resid ** 2))) * intr.f_px


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> Rodrigues vector, robust near 180 degrees (via the quaternion)."""
    x, y, z, w = quat_from_matrix(R)
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return np.zeros(3)
    return np.array([x, y, z]) / s * (2.0 * math.atan2(s, w))


@dataclass
class CameraModel:
    cam: Camera
    tag: str                 # file/frame safe tag
    module: Module
    lens: Lens
    intr: Intrinsics
    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple
    fit_rms_px: float        # 0 when the lens is natively Kannala-Brandt
    R: np.ndarray            # body -> world
    W2O: np.ndarray          # world -> optical
    p: np.ndarray            # position in the export frame and units (unrounded)

    @property
    def fitted(self) -> bool:
        return self.intr.projection != 'kannala_brandt'

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def O2W(self) -> np.ndarray:
        return self.W2O.T

    @property
    def rvec(self) -> np.ndarray:
        return _rotvec(self.W2O)

    @property
    def tvec(self) -> np.ndarray:
        return -self.W2O @ self.p

    @property
    def aim(self) -> np.ndarray:
        return self.R[:, 0]


def camera_model(project: Project, cam: Camera, origin=(0.0, 0.0, 0.0), scale: float = 1.0, tag: str = '') -> CameraModel:
    module, lens = project.module_for(cam), project.lens_for(cam)
    intr = resolve(module, lens)
    k, rms = kb_coefficients(intr)
    R = rot_zyx(cam.yaw, cam.pitch, cam.roll)
    W2O = BODY_TO_OPTICAL @ R.T
    p = (cam.pos() - np.asarray(origin, float)) * scale
    f = intr.f_px
    # OpenCV pixel coordinates put pixel centres on integers; Vantage's sensor coordinates on i + 0.5
    return CameraModel(cam, tag or _safe(cam.tag), module, lens, intr, f, f * intr.aspect, float(intr.cx) - 0.5,
                       float(intr.cy) - 0.5, k, rms, R, W2O, p)


# ====================================================================== context
@dataclass
class _Ctx:
    project: Project
    variant: Variant
    result: object
    opts: ExportOptions
    frame: str
    units: str
    angles: str
    origin: np.ndarray
    now: _dt.datetime
    models: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    _measured: dict | None = None
    _issues: tuple | None = None

    # -- units
    @property
    def scale(self):
        return 1000.0 if self.units == 'mm' else 1.0

    @property
    def pdp(self):
        return 0 if self.units == 'mm' else 3

    @property
    def adp(self):
        return 5 if self.angles == 'rad' else 1

    def L(self, metres):
        return _fn(metres * self.scale, self.pdp)

    def Ls(self, metres):
        return _fs(metres * self.scale, self.pdp)

    def A(self, deg):
        return _fn(math.radians(deg) if self.angles == 'rad' else deg, self.adp)

    def As(self, deg):
        return _fs(math.radians(deg) if self.angles == 'rad' else deg, self.adp)

    # machine-readable files keep the angles to 0.0001° (or 1 µrad), not the 0.1° shown on sheets
    def Ap(self, deg):
        return _fn(math.radians(deg) if self.angles == 'rad' else deg, 6 if self.angles == 'rad' else 4)

    def Aps(self, deg):
        return _fs(math.radians(deg) if self.angles == 'rad' else deg, 6 if self.angles == 'rad' else 4)

    @property
    def angle_unit(self):
        return 'rad' if self.angles == 'rad' else '°'

    # -- text
    @property
    def frame_label(self):
        return f'ISO 8855 · {_FRAME_SHORT.get(self.frame, self.frame)}'

    @property
    def origin_text(self):
        if self.frame == 'custom':
            o = self.origin
            return f'custom point ({_fs(o[0], 3)}, {_fs(o[1], 3)}, {_fs(o[2], 3)}) m from the rear axle centre'
        return _ORIGIN_TEXT.get(self.frame, self.frame)

    @property
    def stamp(self):
        return self.now.isoformat(timespec='seconds')

    @property
    def images(self) -> dict:
        return self.opts.images or {}

    @property
    def vehicle_model(self):
        veh = self.project.vehicle
        return veh.spec_name or veh.name or 'Vehicle'

    def measured(self) -> dict:
        if self._measured is None:
            try:
                self._measured = self.project.vehicle.measured() or {}
            except Exception:
                self._measured = {}
        return self._measured

    def issues(self) -> tuple[list, bool]:
        """(issues, computed_here). Falls back to the rule checks that need no mount geometry."""
        if self._issues is None:
            if self.opts.issues is not None:
                self._issues = (list(self.opts.issues), False)
            elif self.variant is self.project.variant:
                try:
                    self._issues = (rules.collect_issues(self.project, self.result, None, None, self.opts.engine), True)
                except Exception:
                    self._issues = ([], True)
            else:
                self._issues = ([], True)
        return self._issues


def _port_parts(port: int, lay=None):
    """(deserializer name, link on it) of a camera port from the project's compute layout (core.platforms.layout:
    'A' and 'B' of four ports on the default platform, '2A' … on a second unit); (None, None) for no port or one no
    unit has. Without a layout: the default platform's (A = 1–4, B = 5–8), as before platforms were data."""
    if not port or port <= 0:
        return None, None
    if lay is None:
        return ('A' if port <= 4 else 'B'), ((port - 1) % 4) + 1
    b = lay.board_of(port)
    return (b.name, int(port) - b.first + 1) if b is not None else (None, None)


def _port_text(port: int, lay=None) -> str:
    d, link = _port_parts(port, lay)
    if d is None and port and port > 0 and lay is not None:
        return f'{port} · no such port'                 # past the last port of the project's compute units
    return f'{port} · {d}{link}' if d else '—'


_NUM_LIST = re.compile(r'\[\s+((?:-?[0-9][0-9.eE+-]*|null),(?:\s+(?:-?[0-9][0-9.eE+-]*|null),)*\s+(?:-?[0-9][0-9.eE+-]*|null))\s+\]')


def _json(doc) -> str:
    """Indented JSON with numeric vectors and matrix rows kept on one line."""
    text = json.dumps(doc, indent=2, ensure_ascii=False)
    return _NUM_LIST.sub(lambda m: '[' + re.sub(r',\s+', ', ', m.group(1)) + ']', text) + '\n'


def _png_size(data: bytes):
    if len(data) >= 24 and data[:8] == b'\x89PNG\r\n\x1a\n' and data[12:16] == b'IHDR':
        return struct.unpack('>II', data[16:24])
    return None
