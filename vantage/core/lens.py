"""Camera modules, lenses and projection models, and the built-in library of real camera modules (e-con Systems first,
then Leopard Imaging, Sekonix, D3 Embedded, Basler, FLIR and LUCID: VENDOR_NOTE).

r(θ) is the image height in millimetres for a ray θ radians off the optical axis.

A rectilinear lens can carry OpenCV's radial and tangential terms (Lens.radtan: k1, k2, p1, p2, k3, the 'plumb bob'
or 'radtan' model): with x = X/Z, y = Y/Z and r² = x² + y², the image point is f·(x·(1 + k1r² + k2r⁴ + k3r⁶) + 2p1xy
+ p2(r² + 2x²)) and likewise in y. Projection (Intrinsics.project_dirs), its inverse (unproject, by Newton's method),
the Jacobian and the exporters use the same terms; all zero (the default) is the plain pinhole. r_of_theta carries the
radial part only: the tangential terms are not a function of θ.

The built-in library holds e-con Systems' automotive / GMSL2 / FPD-Link camera modules whose figures could be read on
e-con's own public product pages and datasheets (see LIBRARY_NOTE): each module and lens carries a `note` naming the
source and the date it was read, and a figure e-con does not state is left as not given (0 or ''), never filled with a
guess. e-con's public pages state each lens's field of view but mostly not its focal length: where no datasheet states
it (all but the STURDeCAM31's H05R2 and H03R2) a built-in lens's focal length is derived from the stated FOV (the base
projection that fits them best), and Kannala-Brandt terms are fitted so the model reproduces the stated FOV
(fit_kb_to_fov). The FOV is a measurement e-con publishes; the distortion curve between the stated angles is a model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict, replace

import numpy as np

PROJECTIONS = ('rectilinear', 'equidistant', 'equisolid', 'stereographic', 'orthographic', 'kannala_brandt')
PROJECTION_LABEL = {
    'rectilinear': 'Rectilinear', 'equidistant': 'Equidistant', 'equisolid': 'Equisolid',
    'stereographic': 'Stereographic', 'orthographic': 'Orthographic', 'kannala_brandt': 'Measured',
}
COC_MM = 0.005          # circle of confusion used for hyperfocal distance
SHUTTERS = ('', 'rolling', 'global')
# a module whose size leaves a dimension out (0) is drawn and checked with these (width, height, length) mm: the
# STURDeCAM31 library figures, the same fallback core/brackets.py uses
TYPICAL_BODY_MM = (25.0, 25.0, 43.8)
RADTAN0 = (0.0, 0.0, 0.0, 0.0, 0.0)     # no distortion terms: k1, k2, p1, p2, k3 (OpenCV's order)
UNDISTORT_TOL = 1e-12   # the iterative inverse stops when the distorted point is reproduced within this, in units of
                        # the focal length (about 1e-9 px); tests/test_r18_resolution.py holds it to 1e-6 px


def _f(v, default=0.0) -> float:
    """A library figure as a finite float (a hand-edited project file may hold anything)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _nums(v, n=None, default=()) -> tuple:
    """A tuple of finite floats from a list/tuple (n: exactly that many), else the default."""
    if not isinstance(v, (list, tuple)):
        return tuple(default)
    out = []
    for x in v:
        try:
            x = float(x)
        except (TypeError, ValueError):
            return tuple(default)
        if not math.isfinite(x):
            return tuple(default)
        out.append(x)
    if n is not None and len(out) != n:
        return tuple(default)
    return tuple(out)


MODALITIES = ('rgb', 'nir', 'lwir', 'event')    # Module.modality


@dataclass
class SensorMode:
    """A readout mode of a module that is not its full frame: a window of the full output frame (a crop), optionally
    binned or scaled down (scale 2 = 2 × 2 binning). The window covers width_px × scale by height_px × scale full-frame
    pixels from (x0_px, y0_px). The full frame is always the mode '' and is not listed. core.sensor_modes applies one."""
    id: str
    label: str = ''
    width_px: int = 1920
    height_px: int = 1080
    x0_px: int = 0                     # the window's origin on the full output frame, full-frame pixels
    y0_px: int = 0
    scale: int = 1                     # 1 = a crop at the full frame's pixel size, 2 = 2 × 2 binning …
    fps: float = 0.0                   # 0 = the module's frame rate
    source: str = ''                   # where the mode comes from and what is assumed about it

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        """A mode from a saved dictionary, or None when it is not a usable one (junk in a hand-edited file)."""
        if not isinstance(d, dict) or not isinstance(d.get('id'), str) or not d['id'].strip():
            return None
        try:
            m = SensorMode(id=d['id'].strip(), label=str(d.get('label') or ''), width_px=int(d.get('width_px', 0)),
                           height_px=int(d.get('height_px', 0)), x0_px=int(d.get('x0_px', 0)),
                           y0_px=int(d.get('y0_px', 0)), scale=int(d.get('scale', 1) or 1),
                           fps=max(0.0, _f(d.get('fps', 0.0))), source=str(d.get('source') or ''))
        except (TypeError, ValueError, OverflowError):
            return None
        if m.width_px <= 0 or m.height_px <= 0 or m.scale < 1 or m.x0_px < 0 or m.y0_px < 0:
            return None
        return m


@dataclass
class Module:
    """Sensor + housing (one physical camera product). A figure of 0 or '' is not given by the source."""
    id: str
    name: str = 'Camera'
    vendor: str = ''
    sensor: str = ''
    width_px: int = 1920
    height_px: int = 1536
    pixel_um: float = 3.0
    optical_format: str = ''
    interface: str = 'GMSL2'
    fps: float = 30.0
    hw_sync: bool = True
    size_mm: tuple = (25.0, 25.0, 43.8)   # width, height (across the optical axis), length along it; 0 = not given
    weight_g: float = 45.0
    cables_m: tuple = (3.0, 15.0)
    power_w: float = 0.0               # 0 = not given (the power budget then uses its typical camera figure)
    builtin: bool = False
    shutter: str = ''                  # 'rolling' | 'global' | '' (not given)
    dynamic_range_db: float = 0.0      # the sensor's stated dynamic range (HDR figure); 0 = not given
    ip_rating: str = ''                # e.g. 'IP69K'; '' = not given or no enclosure
    temp_c: tuple = ()                 # operating temperature (min, max) °C; () = not given
    chroma: str = ''                   # 'colour' | 'monochrome' | 'RGB-IR' | ''
    url: str = ''                      # where the figures come from
    note: str = ''                     # the source and any caveat, shown in the library and the module editor
    modality: str = 'rgb'              # what the sensor records (MODALITIES): rgb (visible, colour or mono), nir,
                                       # lwir (thermal, 8–14 µm), event (neuromorphic: per-pixel contrast events)
    modality_params: dict = field(default_factory=dict)   # the modality's own datasheet figures (core.thermal_ir,
                                       # core.event_camera own the keys); a figure not stated is absent, never guessed
    modes: list = field(default_factory=list)   # SensorMode: readout modes other than the full frame (a file without
                                       # any has no such key)
    window: tuple = ()                 # set only on a camera's view of a mode (core.sensor_modes.apply, never saved
                                       # in the library): (full width, full height, x0, y0, scale) of the full frame

    @property
    def sensor_w_mm(self):
        return self.width_px * self.pixel_um * 1e-3

    @property
    def sensor_h_mm(self):
        return self.height_px * self.pixel_um * 1e-3

    @property
    def body_mm(self) -> tuple:
        """(width, height, length) mm for drawing and clearance checks: size_mm with a dimension that is not given
        (0, missing, junk) taken from TYPICAL_BODY_MM."""
        sz = list(_nums(self.size_mm)) + [0.0, 0.0, 0.0]
        return tuple(v if v > 1.0 else d for v, d in zip(sz[:3], TYPICAL_BODY_MM))

    def summary(self) -> str:
        """One line for tooltips and the assistant: what the module is, figures not given left out."""
        win = _window(self)
        crop = (f' ({"crop" if win[4] == 1 else f"{win[4]:g} × {win[4]:g} binned"} of {win[0]:g} × {win[1]:g})'
                if win else '')
        parts = [f'{self.vendor} {self.name}'.strip(), self.sensor, f'{self.width_px} × {self.height_px}{crop}',
                 f'{self.pixel_um:g} µm', self.optical_format, self.interface, f'{self.fps:g} fps',
                 f'{self.shutter} shutter' if self.shutter else '', self.chroma if self.chroma != 'colour' else '',
                 f'{self.dynamic_range_db:g} dB' if _f(self.dynamic_range_db) > 0 else '', self.ip_rating,
                 f'{self.temp_c[0]:g} to {self.temp_c[1]:g} °C' if len(self.temp_c) == 2 else '',
                 f'{self.power_w:g} W' if _f(self.power_w) > 0 else '']
        return ' · '.join(p for p in parts if p)

    def missing(self) -> list[str]:
        """The figures the source does not give (shown so a user knows what is unconfirmed)."""
        out = []
        sz = (list(_nums(self.size_mm)) + [0.0, 0.0, 0.0])[:3]
        if not all(v > 0 for v in sz):
            out.append('length (depth)' if sz[0] > 0 and sz[1] > 0 else 'size')
        for k, text in (('weight_g', 'weight'), ('power_w', 'power')):
            if _f(getattr(self, k)) <= 0:
                out.append(text)
        if not self.shutter:
            out.append('shutter')
        if _f(self.dynamic_range_db) <= 0:
            out.append('dynamic range')
        if not self.ip_rating:
            out.append('IP rating')
        if len(self.temp_c) != 2:
            out.append('operating temperature')
        return out

    def to_dict(self):
        d = asdict(self)
        d['size_mm'] = list(self.size_mm)
        d['cables_m'] = list(self.cables_m)
        d['temp_c'] = list(self.temp_c)
        if not d['modes']:                 # a module without modes is written as it always was
            del d['modes']
        if self.window:
            d['window'] = list(self.window)
        else:
            del d['window']
        return d

    @staticmethod
    def from_dict(d):
        """Tolerant: older projects lack the newer fields (they take the defaults) and junk in them is dropped. An image
        size or pixel pitch that is not a positive number raises ValueError naming the module (every figure of the
        camera follows from them; 0 divided by zero deep in a study)."""
        d = dict(d)
        for k in ('width_px', 'height_px', 'pixel_um'):
            if k in d:
                v = d[k]
                if isinstance(v, bool) or not (_f(v, -1.0) > 0) or (k != 'pixel_um' and _f(v) != int(_f(v))):
                    raise ValueError(f'Module {d.get("id", "")!r}: {k} must be a positive '
                                     f'{"number" if k == "pixel_um" else "whole number"}, not {v!r}')
                if type(v) not in ((int, float) if k == 'pixel_um' else (int,)):    # (a number stays as written)
                    d[k] = float(_f(v)) if k == 'pixel_um' else int(_f(v))
        if 'fps' in d:                          # junk (NaN, negative, not a number): the dataclass's default
            v = d['fps']
            f = -1.0 if isinstance(v, bool) else _f(v, -1.0)
            d['fps'] = (v if type(v) in (int, float) else f) if f >= 0 else 30.0
        modes = [SensorMode.from_dict(x) for x in (d.get('modes') if isinstance(d.get('modes'), list) else [])]
        d['modes'] = [m for m in modes if m is not None]
        d['window'] = _nums(d.get('window'), 5, ())
        d['size_mm'] = _nums(d.get('size_mm', (25, 25, 43.8)), 3, (25.0, 25.0, 43.8))
        d['cables_m'] = _nums(d.get('cables_m', (3.0, 15.0)), None, (3.0, 15.0)) or (3.0, 15.0)
        d['temp_c'] = _nums(d.get('temp_c', ()), 2, ())
        d['dynamic_range_db'] = max(0.0, _f(d.get('dynamic_range_db', 0.0)))
        for k in ('shutter', 'ip_rating', 'chroma', 'url', 'note'):
            d[k] = d.get(k) if isinstance(d.get(k), str) else ''
        if d['shutter'] not in SHUTTERS:
            d['shutter'] = ''
        d['modality'] = d.get('modality') if d.get('modality') in MODALITIES else 'rgb'
        d['modality_params'] = dict(d['modality_params']) if isinstance(d.get('modality_params'), dict) else {}
        known = Module.__dataclass_fields__.keys()
        return Module(**{k: v for k, v in d.items() if k in known})


@dataclass
class Lens:
    id: str
    name: str = 'Lens'
    label: str = ''                    # 'wide' / 'narrow' / 'fisheye'
    module_id: str = ''                # module it was characterised on ('' = any)
    focal_mm: float = 2.62
    f_number: float = 2.0              # 0 = not given
    focus_near_m: float = 0.35         # 0 = not given (no near focus limit is applied)
    focus_far_m: float = math.inf
    projection: str = 'equisolid'
    kb: tuple = (0.0, 0.0, 0.0, 0.0)   # Kannala-Brandt k1..k4 (used when projection == 'kannala_brandt')
    sheet_fov: tuple = (0.0, 0.0, 0.0)  # datasheet H, V, D degrees (0 = unknown)
    max_half_deg: float = 0.0          # image-circle limit (half angle); 0 = derive from sheet D
    pp_offset_px: tuple = (0.0, 0.0)   # principal point offset from the sensor centre
    aspect: float = 1.0                # fy / fx (pixel aspect of a calibrated unit; 1 for a nominal lens)
    measured: list = field(default_factory=list)   # [(theta_deg, r_mm), ...] calibration samples
    fit_rms_px: float = 0.0
    builtin: bool = False
    note: str = ''                     # the source and how the model was made from it
    radtan: tuple = RADTAN0            # rectilinear only: radial k1, k2, k3 and tangential p1, p2 in OpenCV's order
                                       # (k1, k2, p1, p2, k3); all zero = no distortion (a file then has no such key)
    maker: str = ''                    # who makes the lens ('' = not known; a file then has no such key)
    module_weight_g: float = 0.0       # the camera's weight with this lens fitted, when the source states it per lens
                                       # (0 = the module's weight_g; a file then has no such key): camera_weight_g

    def summary(self) -> str:
        """One line for tooltips and the assistant: the maker, stated FOV, focal length, aperture and focus range."""
        fov = ' × '.join(f'{v:g}° {a}' for v, a in zip(tuple(self.sheet_fov)[:3], 'HVD') if _f(v) > 0)
        far = '∞' if math.isinf(_f(self.focus_far_m, math.inf)) else f'{self.focus_far_m:g} m'
        parts = [f'{self.name} ({self.label})' if self.label else self.name, self.maker, fov, f'{self.focal_mm:.3g} mm',
                 f'F{self.f_number:g}' if _f(self.f_number) > 0 else 'aperture not given',
                 f'focus {self.focus_near_m:g} m – {far}' if _f(self.focus_near_m) > 0 else 'focus not given']
        return ' · '.join(p for p in parts if p)

    def missing(self) -> list[str]:
        out = []
        if _f(self.f_number) <= 0:
            out.append('aperture')
        if _f(self.focus_near_m) <= 0:
            out.append('focus distance')
        if not any(_f(v) > 0 for v in tuple(self.sheet_fov)[:3]):
            out.append('field of view')
        return out

    def to_dict(self):
        d = asdict(self)
        d['kb'] = list(self.kb)
        d['sheet_fov'] = list(self.sheet_fov)
        d['pp_offset_px'] = list(self.pp_offset_px)
        d['focus_far_m'] = None if math.isinf(self.focus_far_m) else self.focus_far_m
        d['measured'] = [list(p) for p in self.measured]
        d['radtan'] = list(self.radtan)
        if not any(d['radtan']):           # a lens without the terms is written as it always was
            del d['radtan']
        for k in ('maker', 'module_weight_g'):     # likewise a lens without a maker or a weight of its own
            if not d[k]:
                del d[k]
        return d

    @staticmethod
    def from_dict(d):
        """Tolerant of older files (the newer fields take their defaults) and of junk in the figures a hand-edited
        file can hold: lists of the wrong length or with text in them take their defaults, a measured sample that is
        not a pair of numbers is dropped, a pixel aspect that is not a positive number is 1 (as resolve() always read
        0). A focal length that is not a positive number raises ValueError naming the lens (no default would be
        honest, and 0 put every ray at the image centre)."""
        d = dict(d)
        for k, n, default in (('kb', 4, (0.0, 0.0, 0.0, 0.0)), ('sheet_fov', None, (0.0, 0.0, 0.0)),
                              ('pp_offset_px', 2, (0.0, 0.0))):
            if k in d:
                d[k] = _nums(d[k], n, default)
        if 'focal_mm' in d:
            v = d['focal_mm']
            if isinstance(v, bool) or not (_f(v, -1.0) > 0):
                raise ValueError(f'Lens {d.get("id", "")!r}: focal_mm must be a positive number, not {v!r}')
            d['focal_mm'] = float(v)
        if 'aspect' in d:
            d['aspect'] = _f(d['aspect'], 1.0) if _f(d['aspect'], 1.0) > 0 else 1.0
        if 'max_half_deg' in d:
            d['max_half_deg'] = max(0.0, _f(d['max_half_deg']))
        if d.get('focus_far_m') is None:
            d['focus_far_m'] = math.inf
        meas = d.get('measured', [])
        d['measured'] = [tuple(p) for p in (meas if isinstance(meas, (list, tuple)) else [])
                         if len(_nums(p, 2)) == 2]
        d['note'] = d.get('note') if isinstance(d.get('note'), str) else ''
        d['radtan'] = _nums(d.get('radtan'), 5, RADTAN0)
        d['maker'] = d.get('maker').strip() if isinstance(d.get('maker'), str) else ''
        d['module_weight_g'] = max(0.0, _f(d.get('module_weight_g', 0.0)))
        known = Lens.__dataclass_fields__.keys()
        return Lens(**{k: v for k, v in d.items() if k in known})


# ---------------------------------------------------------------- projection maths
def _radial(radial):
    """(k1, k2, k3) of a rectilinear lens's radial terms, or None when there are none to apply."""
    if radial is None:
        return None
    k = (tuple(float(v) for v in radial) + (0.0, 0.0, 0.0))[:3]
    return k if any(k) else None


def radial_of(radtan) -> tuple:
    """(k1, k2, k3) out of OpenCV's (k1, k2, p1, p2, k3)."""
    q = (tuple(radtan or ()) + RADTAN0)[:5]
    return float(q[0]), float(q[1]), float(q[4])


def radial_limit(radial) -> float:
    """tan θ where a rectilinear lens's radial curve t·(1 + k1t² + k2t⁴ + k3t⁶) stops rising (inf: it never does).
    A radial polynomial fitted to an image is not meant to be used past that point: two rays would share a pixel."""
    k = _radial(radial)
    if k is None:
        return math.inf
    roots = np.roots([7 * k[2], 5 * k[1], 3 * k[0], 1.0])           # d/dt = 0 in s = t²
    pos = [float(r.real) for r in np.atleast_1d(roots) if abs(r.imag) < 1e-9 * max(1.0, abs(r.real)) and r.real > 0]
    return math.sqrt(min(pos)) if pos else math.inf


_TAN_MAX = math.tan(math.radians(89.9))


def _radial_curve(t, k):
    t2 = t * t
    return t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * k[2])))


def _radial_slope(t, k):
    t2 = t * t
    return 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * 7 * k[2]))


def _radial_inverse(x, k):
    """t ≥ 0 with t·(1 + k1t² + k2t⁴ + k3t⁶) = x on the rising part of the curve (x past its top gives the top):
    Newton's method, then bisection for any point it left short."""
    x = np.asarray(x, float)
    top = min(radial_limit(k), _TAN_MAX)
    t = np.clip(np.array(x, float, copy=True), 0.0, top)
    for i in range(40):
        g = _radial_curve(t, k) - x
        d = _radial_slope(t, k)
        t = np.clip(t - g / np.where(np.abs(d) < 1e-9, 1e-9, d), 0.0, top)
        if i >= 3 and not np.any(np.abs(g) > 1e-15):
            break
    bad = np.abs(_radial_curve(t, k) - x) > 1e-12 * (1 + np.abs(x))
    if np.any(bad):
        lo, hi = np.zeros_like(t), np.full_like(t, top)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            below = _radial_curve(mid, k) < x
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        t = np.where(bad, 0.5 * (lo + hi), t)
    return t


def r_of_theta(theta, f, projection, kb=(0, 0, 0, 0), radial=None):
    """radial: a rectilinear lens's (k1, k2, k3) (None or zeros: the plain pinhole); past the angle where that curve
    stops rising (radial_limit) r stays at its top."""
    t = np.asarray(theta, float)
    if projection == 'rectilinear':
        k = _radial(radial)
        if k is None:
            return f * np.tan(np.minimum(t, math.radians(89.9)))
        return f * _radial_curve(np.minimum(np.tan(np.minimum(t, math.radians(89.9))), radial_limit(k)), k)
    if projection == 'equidistant':
        return f * t
    if projection == 'equisolid':
        return 2 * f * np.sin(t / 2)
    if projection == 'stereographic':
        return 2 * f * np.tan(np.minimum(t, math.radians(179)) / 2)
    if projection == 'orthographic':
        return f * np.sin(np.minimum(t, math.pi / 2))
    if projection == 'kannala_brandt':
        k1, k2, k3, k4 = kb
        t2 = t * t
        return f * t * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    raise ValueError(projection)


def dr_dtheta(theta, f, projection, kb=(0, 0, 0, 0), radial=None):
    t = np.asarray(theta, float)
    if projection == 'rectilinear':
        c = np.cos(np.minimum(t, math.radians(89.9)))
        k = _radial(radial)
        if k is None:
            return f / (c * c)
        tn = np.tan(np.minimum(t, math.radians(89.9)))
        return np.where(tn < radial_limit(k), f / (c * c) * _radial_slope(tn, k), 0.0)
    if projection == 'equidistant':
        return f * np.ones_like(t)
    if projection == 'equisolid':
        return f * np.cos(t / 2)
    if projection == 'stereographic':
        c = np.cos(t / 2)
        return f / (c * c)
    if projection == 'orthographic':
        return f * np.cos(np.minimum(t, math.pi / 2))
    if projection == 'kannala_brandt':
        k1, k2, k3, k4 = kb
        t2 = t * t
        return f * (1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4))))
    raise ValueError(projection)


def theta_of_r(r, f, projection, kb=(0, 0, 0, 0), radial=None):
    x = np.asarray(r, float) / f
    if projection == 'rectilinear':
        k = _radial(radial)
        return np.arctan(x) if k is None else np.arctan(_radial_inverse(x, k))
    if projection == 'equidistant':
        return x
    if projection == 'equisolid':
        return 2 * np.arcsin(np.clip(x / 2, -1, 1))
    if projection == 'stereographic':
        return 2 * np.arctan(x / 2)
    if projection == 'orthographic':
        return np.arcsin(np.clip(x, -1, 1))
    if projection == 'kannala_brandt':
        # on the rising part of the curve only: a fitted or calibrated curve can fold back (r falls again past its
        # top, kb_top), and there Newton's method could land on the falling branch or wander for an r past the top
        top = kb_top(kb)
        t = np.clip(np.array(x, float, copy=True), 0.0, top)
        for i in range(40):                 # Newton until converged (a strongly bent wide-angle fit needs ~20 steps)
            g = r_of_theta(t, 1.0, projection, kb) - x
            d = dr_dtheta(t, 1.0, projection, kb)
            t = t - g / np.where(np.abs(d) < 1e-9, 1e-9, d)
            t = np.clip(t, 0, top)
            if i >= 11 and not np.any(np.abs(g) > 1e-15):
                break
        # a point Newton left short (an r past the top: no ray reaches it): bisection on the rising part, which
        # gives the top for such an r, as _radial_inverse does for a rectilinear lens
        bad = np.abs(r_of_theta(t, 1.0, projection, kb) - x) > 1e-12 * (1 + np.abs(x))
        if np.any(bad):
            lo, hi = np.zeros_like(t), np.full_like(t, top)
            for _ in range(64):
                mid = 0.5 * (lo + hi)
                below = r_of_theta(mid, 1.0, projection, kb) < x
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            t = np.where(bad, 0.5 * (lo + hi), t)
        return t
    raise ValueError(projection)


_KB_TOPS = None


def kb_top(kb) -> float:
    """θ (radians, at most π) where a Kannala-Brandt curve r(θ) = θ·(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸) stops rising (π when
    it rises all the way there). Past it two rays would share a pixel, so the model is not used beyond it: resolve()
    ends the image half a degree before it and theta_of_r inverts the rising part only. Remembered per curve."""
    global _KB_TOPS
    key = tuple(float(v) for v in kb)
    if _KB_TOPS is None:
        from .cache import ResultCache
        _KB_TOPS = ResultCache(256, 'lens kb_top')
    hit = _KB_TOPS.get(key)
    if hit is not None:
        return hit
    t = np.linspace(0.0, math.pi, 4097)[1:]
    bad = np.flatnonzero(dr_dtheta(t, 1.0, 'kannala_brandt', key) <= 0)
    if not len(bad):
        top = math.pi
    else:                                   # the first sample past the top: bisect the slope's sign change before it
        lo, hi = (float(t[bad[0] - 1]) if bad[0] else 0.0), float(t[bad[0]])
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(dr_dtheta(mid, 1.0, 'kannala_brandt', key)) > 0:
                lo = mid
            else:
                hi = mid
        top = lo
    _KB_TOPS.put(key, top)
    return top


# ---------------------------------------------------------------- radial and tangential terms (rectilinear)
def radtan_distort(xn, yn, radtan):
    """Ideal pinhole coordinates (x = X/Z, y = Y/Z) -> distorted ones, by OpenCV's plumb-bob model with
    radtan = (k1, k2, p1, p2, k3)."""
    k1, k2, p1, p2, k3 = radtan
    r2 = xn * xn + yn * yn
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn),
            yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn)


def radtan_jacobian(xn, yn, radtan):
    """∂(xd, yd)/∂(xn, yn) of radtan_distort as (dxd/dxn, dxd/dyn, dyd/dxn, dyd/dyn)."""
    k1, k2, p1, p2, k3 = radtan
    r2 = xn * xn + yn * yn
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    dr = 2 * (k1 + r2 * (2 * k2 + r2 * 3 * k3))                    # d rad / d r², times 2 (r² = x² + y²)
    cross = xn * yn * dr + 2 * p1 * xn + 2 * p2 * yn
    return (rad + xn * xn * dr + 2 * p1 * yn + 6 * p2 * xn, cross,
            cross, rad + yn * yn * dr + 6 * p1 * yn + 2 * p2 * xn)


def radtan_undistort(xd, yd, radtan, tol=UNDISTORT_TOL, iters=50):
    """Distorted pinhole coordinates -> (xn, yn, found): the ideal ones that radtan_distort maps back within tol,
    by Newton's method on both coordinates from the inverse of the radial curve alone. found is False where no ray
    on the rising part of the radial curve gives that point (a pixel the model does not image): xn, yn are then the
    nearest point of that part along the pixel's direction."""
    xd, yd = np.asarray(xd, float), np.asarray(yd, float)
    k = radial_of(radtan)
    top = min(radial_limit(k), _TAN_MAX)
    rd = np.hypot(xd, yd)
    r0 = _radial_inverse(rd, k) if _radial(k) else np.minimum(rd, top)
    s0 = np.where(rd > 1e-300, r0 / np.where(rd > 1e-300, rd, 1.0), 1.0)
    x, y = xd * s0, yd * s0
    x0, y0 = x, y
    for _ in range(iters):
        fx, fy = radtan_distort(x, y, radtan)
        ex, ey = fx - xd, fy - yd
        if not np.any(np.hypot(ex, ey) > tol):
            break
        a, b, c, d = radtan_jacobian(x, y, radtan)
        det = a * d - b * c
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        x, y = x - (d * ex - b * ey) / det, y - (a * ey - c * ex) / det
        r = np.hypot(x, y)                                           # stay on the rising part of the radial curve
        over = r > top
        x, y = np.where(over, x * top / np.where(over, r, 1.0), x), np.where(over, y * top / np.where(over, r, 1.0), y)
    fx, fy = radtan_distort(x, y, radtan)
    found = (np.hypot(fx - xd, fy - yd) <= tol * 10 * (1 + rd)) & np.isfinite(x) & np.isfinite(y)
    return np.where(found, x, x0), np.where(found, y, y0), found


def radial_as_kb(radial, max_theta, n=400):
    """Kannala-Brandt k1..k4 that follow a rectilinear lens's radial curve tan θ·(1 + k1 tan²θ + k2 tan⁴θ + k3 tan⁶θ)
    out to max_theta (radians), by least squares, and the largest difference in units of the focal length."""
    th = np.linspace(max_theta / n, max_theta, n)
    r = _radial_curve(np.tan(th), (tuple(radial) + (0.0, 0.0, 0.0))[:3])
    A = np.stack([th ** (2 * i + 3) for i in range(4)], 1)          # r − θ = θ³k1 + θ⁵k2 + θ⁷k3 + θ⁹k4
    kb, *_ = np.linalg.lstsq(A, r - th, rcond=None)
    return tuple(float(x) for x in kb), float(np.abs(A @ kb - (r - th)).max())


def fit_kb_to_fov(f_mm, sheet_fov_deg, half_sizes_mm, base='equisolid', ridge=1e-3, weight=8.0):
    """Kannala-Brandt k1..k4 so r(θ_sheet) matches the sensor half sizes.

    The distortion polynomial is fitted to the datasheet FOV points plus the base projection
    sampled densely (so the curve stays well behaved), weighting the sheet points strongly (weight against 1 for each
    base sample; SHEET_WEIGHT reproduces the sheet within ~0.3° for the built-in lenses).
    """
    th_s, r_s = [], []
    for fov, half in zip(sheet_fov_deg, half_sizes_mm):
        if fov and fov > 0:
            th_s.append(math.radians(fov / 2))
            r_s.append(half)
    th_b = np.linspace(0.02, max(th_s) if th_s else 1.2, 24)
    r_b = r_of_theta(th_b, f_mm, base)
    th = np.concatenate([np.array(th_s), th_b])
    r = np.concatenate([np.array(r_s), r_b])
    w = np.concatenate([np.full(len(th_s), float(weight)), np.full(len(th_b), 1.0)])
    # r/f - θ = k1 θ^3 + k2 θ^5 + k3 θ^7 + k4 θ^9
    A = np.stack([th ** 3, th ** 5, th ** 7, th ** 9], axis=1) * w[:, None]
    b = (r / f_mm - th) * w
    k = np.linalg.solve(A.T @ A + ridge * np.eye(4), A.T @ b)
    return tuple(float(v) for v in k)


SHEET_WEIGHT = 50.0      # fit_kb_to_fov weight for the built-in e-con lenses and the module editor's fit
FIT_BASES = ('rectilinear', 'stereographic', 'equidistant', 'equisolid')


def _sheet_points(sheet_fov_deg, half_sizes_mm):
    th = [math.radians(f / 2) for f in tuple(sheet_fov_deg)[:3] if f and f > 0]
    r = [h for f, h in zip(tuple(sheet_fov_deg)[:3], half_sizes_mm) if f and f > 0]
    return np.array(th, float), np.array(r, float)


def focal_from_fov(sheet_fov_deg, half_sizes_mm, base) -> float:
    """The focal length (mm) of a `base` projection lens that best reproduces the stated FOV points: least squares of
    r = f·g(θ) over the stated H/V/D points, relative to each half size (so the diagonal does not dominate)."""
    th, r = _sheet_points(sheet_fov_deg, half_sizes_mm)
    if not len(th):
        raise ValueError('no field of view to fit')
    g = np.asarray(r_of_theta(th, 1.0, base), float) / r
    return float(g.sum() / (g @ g))


def best_base(sheet_fov_deg, half_sizes_mm, bases=FIT_BASES) -> tuple[str, float, float]:
    """(base projection, focal mm, relative RMS) of the base that alone best reproduces the stated FOV points: the
    honest starting curve for the distortion fit. Rectilinear is only a candidate below 160° (a wider lens cannot be
    one)."""
    th, r = _sheet_points(sheet_fov_deg, half_sizes_mm)
    best = None
    for b in bases:
        if b == 'rectilinear' and th.max() >= math.radians(80):
            continue
        f = focal_from_fov(sheet_fov_deg, half_sizes_mm, b)
        rel = float(np.sqrt(np.mean((np.asarray(r_of_theta(th, f, b), float) / r - 1.0) ** 2)))
        if best is None or rel < best[2] - 1e-12:
            best = (b, f, rel)
    return best


def monotonic(f_mm, kb, max_theta_rad, n=720) -> bool:
    """True when the Kannala-Brandt curve r(θ) rises all the way to max_theta (a lens model that folds back would map
    two rays to one pixel)."""
    t = np.linspace(1e-4, max(float(max_theta_rad), 1e-3), n)
    return bool(np.all(dr_dtheta(t, f_mm, 'kannala_brandt', kb) > 0))


def fit_sheet(f_mm, sheet_fov_deg, half_sizes_mm, base='equisolid', reach_deg=0.0):
    """fit_kb_to_fov at SHEET_WEIGHT, falling back to the gentler default weight if the strong fit would fold back
    before reach_deg (default: the widest stated half angle + 2°)."""
    reach = math.radians(reach_deg or max(f / 2 for f in tuple(sheet_fov_deg)[:3] if f) + 2.0)
    for w in (SHEET_WEIGHT, 20.0, 8.0):
        kb = fit_kb_to_fov(f_mm, sheet_fov_deg, half_sizes_mm, base=base, weight=w)
        if monotonic(f_mm, kb, reach):
            return kb
    return kb


@dataclass
class Intrinsics:
    """Everything the analysis needs to map a ray to a pixel, resolved for one module + lens."""
    width: int
    height: int
    pixel_mm: float
    f_mm: float
    projection: str
    kb: tuple
    cx: float
    cy: float
    max_theta: float     # radians, image-circle limit
    focus_near: float
    focus_far: float
    aspect: float = 1.0  # fy / fx
    radtan: tuple = RADTAN0   # rectilinear only: k1, k2, p1, p2, k3 (OpenCV's order); zeros = the plain pinhole

    @property
    def f_px(self):
        return self.f_mm / self.pixel_mm

    @property
    def distorted(self) -> bool:
        """A rectilinear lens with radial or tangential terms."""
        return self.projection == 'rectilinear' and any(self.radtan)

    @property
    def radial(self):
        """(k1, k2, k3) for r_of_theta / dr_dtheta / theta_of_r, None for a lens without radial terms."""
        return _radial(radial_of(self.radtan)) if self.projection == 'rectilinear' else None

    def _pinhole_coords(self, d_opt):
        """x = X/Z, y = Y/Z of optical-frame directions, held on the rising part of the radial curve (and finite for
        a ray at or behind the image plane, which the caller marks invalid)."""
        x, y, z = d_opt[..., 0], d_opt[..., 1], d_opt[..., 2]
        front = z > 1e-9
        zs = np.where(front, z, 1.0)
        xn, yn = np.where(front, x / zs, 0.0), np.where(front, y / zs, 0.0)
        top = min(radial_limit(radial_of(self.radtan)), _TAN_MAX)
        rn = np.hypot(xn, yn)
        over = rn > top
        k = np.where(over, top / np.where(over, rn, 1.0), 1.0)
        return xn * k, yn * k, front & ~over

    def project_dirs(self, d_opt: np.ndarray):
        """Optical-frame directions (K,3) -> (u, v, theta, valid_in_image)."""
        x, y, z = d_opt[..., 0], d_opt[..., 1], d_opt[..., 2]
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        if self.distorted:
            xn, yn, inside = self._pinhole_coords(d_opt)
            xd, yd = radtan_distort(xn, yn, self.radtan)
            u = self.cx + self.f_px * xd
            v = self.cy + self.f_px * self.aspect * yd
            ok = inside & (theta <= self.max_theta) & (u >= 0) & (u <= self.width) & (v >= 0) & (v <= self.height)
            return u, v, theta, ok & (z > 1e-6)
        r = r_of_theta(theta, self.f_mm, self.projection, self.kb) / self.pixel_mm
        s = np.where(rho > 1e-12, r / np.where(rho > 1e-12, rho, 1.0), 0.0)
        u = self.cx + x * s
        v = self.cy + y * s * self.aspect
        ok = (theta <= self.max_theta) & (u >= 0) & (u <= self.width) & (v >= 0) & (v <= self.height)
        if self.projection == 'rectilinear':
            ok &= z > 1e-6
        return u, v, theta, ok

    def unproject(self, u, v):
        """Pixel coordinates -> optical-frame unit directions and theta."""
        x = (np.asarray(u, float) - self.cx) * self.pixel_mm
        y = (np.asarray(v, float) - self.cy) / self.aspect * self.pixel_mm
        if self.distorted:
            # the iterative inverse (radtan_undistort); a pixel no ray reaches comes back past max_theta
            xn, yn, found = radtan_undistort(x / self.f_mm, y / self.f_mm, self.radtan)
            n = np.sqrt(xn * xn + yn * yn + 1.0)
            theta = np.arctan(np.hypot(xn, yn))
            theta = np.where(found, theta, np.maximum(theta, self.max_theta + 1e-6))
            return np.stack([xn / n, yn / n, 1.0 / n], axis=-1), theta
        r = np.hypot(x, y)
        theta = theta_of_r(r, self.f_mm, self.projection, self.kb)
        if self.projection == 'kannala_brandt':
            # a pixel past the top of the curve (a calibration or fit that folds back inside the sensor): no ray
            # reaches it, so it comes back past max_theta as the distorted rectilinear lens's do (it held some ray
            # inside the field until 0.11, one that projects elsewhere)
            miss = np.abs(r_of_theta(theta, self.f_mm, self.projection, self.kb) - r) > 1e-9 * (self.f_mm + r)
            theta = np.where(miss, np.maximum(theta, self.max_theta + 1e-6), theta)
        s = np.where(r > 1e-12, np.sin(theta) / np.where(r > 1e-12, r, 1.0), 0.0)
        d = np.stack([x * s, y * s, np.cos(theta)], axis=-1)
        return d, theta

    def margin(self, u, v, theta):
        """Signed distance-like margin to the image border, positive inside (unitless, ~[-1, 1])."""
        mu = np.minimum(u, self.width - u) / (self.width / 2)
        mv = np.minimum(v, self.height - v) / (self.height / 2)
        mt = (self.max_theta - theta) / max(self.max_theta, 1e-6)
        return np.minimum(np.minimum(mu, mv), mt * 2)

    def density_px_per_cm(self, theta, rng_m):
        """Pixel density on a target facing the camera at range rng_m, in px/cm:
        sqrt(radial x tangential) angular sampling, i.e. sqrt(pixels per cm^2).  fy = aspect * fx stretches every
        pixel area by the aspect, so the density by its square root."""
        th = np.maximum(theta, 1e-4)
        k = self.radial                 # (a rectilinear lens's tangential terms are left out of this headline figure:
                                        # jacobian() has them)
        radial = np.maximum(dr_dtheta(th, self.f_mm, self.projection, self.kb, k), 1e-6) / self.pixel_mm
        tang = np.maximum(r_of_theta(th, self.f_mm, self.projection, self.kb, k), 1e-9) / self.pixel_mm / np.sin(np.minimum(th, math.pi - 1e-3))
        return np.sqrt(radial * tang * self.aspect) / (np.maximum(rng_m, 1e-3) * 100.0)

    def jacobian(self, p_opt: np.ndarray) -> np.ndarray:
        """∂(u, v)/∂(X, Y, Z) in pixels per metre at optical-frame points (..., 3) in metres: the lens's local
        magnification, exact for every projection model (the derivative of project_dirs, not a small-angle or cosine
        estimate). Shape (..., 2, 3). Projected onto a surface's two tangent directions it gives the pixels a metre
        of that surface covers, whatever its slant (core.resolution). Valid inside the lens's field."""
        p = np.asarray(p_opt, float)
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        J = np.zeros(p.shape[:-1] + (2, 3))
        if self.distorted:
            zs = np.where(np.abs(z) > 1e-12, z, 1e-12)
            xn, yn = x / zs, y / zs
            a, b, c, d = radtan_jacobian(xn, yn, self.radtan)
            f, fa = self.f_px, self.f_px * self.aspect
            J[..., 0, 0], J[..., 0, 1], J[..., 0, 2] = f * a / zs, f * b / zs, -f * (a * xn + b * yn) / zs
            J[..., 1, 0], J[..., 1, 1], J[..., 1, 2] = fa * c / zs, fa * d / zs, -fa * (c * xn + d * yn) / zs
            return J
        rho = np.hypot(x, y)
        R2 = np.maximum(x * x + y * y + z * z, 1e-300)
        theta = np.arctan2(rho, z)
        r = r_of_theta(theta, self.f_mm, self.projection, self.kb) / self.pixel_mm           # px
        rp = dr_dtheta(theta, self.f_mm, self.projection, self.kb) / self.pixel_mm           # px per radian
        off = rho > 1e-9 * np.sqrt(R2)
        rs = np.where(off, rho, 1.0)
        ex, ey = np.where(off, x / rs, 1.0), np.where(off, y / rs, 0.0)
        # r/ρ: on the axis θ ≈ ρ/Z, so r/ρ → r'(0)/Z
        q = np.where(off, r / rs, rp / np.where(np.abs(z) > 1e-12, np.abs(z), 1e-12))
        g = rp * z / R2
        h = -rp * rho / R2
        J[..., 0, 0], J[..., 0, 1], J[..., 0, 2] = g * ex * ex + q * ey * ey, (g - q) * ex * ey, h * ex
        J[..., 1, 0], J[..., 1, 1], J[..., 1, 2] = (g - q) * ex * ey, g * ey * ey + q * ex * ex, h * ey
        J[..., 1, :] *= self.aspect
        return J


def resolve(module: Module, lens: Lens) -> Intrinsics:
    pm = module.pixel_um * 1e-3
    proj = lens.projection
    kb = tuple(lens.kb)
    max_half = lens.max_half_deg
    if not max_half:
        d = lens.sheet_fov[2] if len(lens.sheet_fov) > 2 and lens.sheet_fov[2] else 0
        if d:
            max_half = min(d / 2 + 2.0, 95.0)
        else:
            win = _window(module)       # (a mode's view: the image circle is the lens's on the full frame)
            hd = math.hypot(win[0], win[1]) / win[4] * pm / 2 if win else math.hypot(module.sensor_w_mm,
                                                                                     module.sensor_h_mm) / 2
            # the same 95° cap as the datasheet path: a short lens would otherwise reach past 180° (behind itself)
            max_half = min(math.degrees(float(theta_of_r(hd, lens.focal_mm, proj, kb, _lens_radial(lens)))) + 1.0,
                           95.0)
    radtan = RADTAN0
    if proj == 'rectilinear':
        max_half = min(max_half, 89.0)
        radtan = _lens_radtan(lens)
        if any(radtan):                 # the image ends before the radial curve stops rising (half a degree short:
            lim = radial_limit(radial_of(radtan))                    # at the top itself the magnification is zero)
            if math.isfinite(lim):
                max_half = min(max_half, math.degrees(math.atan(lim)) - 0.5)
    elif proj == 'kannala_brandt':      # likewise before a Kannala-Brandt curve folds back (a unit calibration's terms
        top = kb_top(kb)                # can, inside the library lens's image circle); no built-in lens is cut by it
        if top < math.pi:
            max_half = min(max_half, math.degrees(top) - 0.5)
    win = _window(module)
    if win:     # a mode's view (core.sensor_modes): the principal point, stated on the full frame, seen in the window
        W, H, x0, y0, s = win
        cx, cy = (W / 2 + lens.pp_offset_px[0] - x0) / s, (H / 2 + lens.pp_offset_px[1] - y0) / s
    else:
        cx, cy = module.width_px / 2 + lens.pp_offset_px[0], module.height_px / 2 + lens.pp_offset_px[1]
    return Intrinsics(width=module.width_px, height=module.height_px, pixel_mm=pm, f_mm=lens.focal_mm,
                      projection=proj, kb=kb, cx=cx, cy=cy,
                      max_theta=math.radians(max_half), focus_near=lens.focus_near_m, focus_far=lens.focus_far_m,
                      aspect=float(lens.aspect or 1.0), radtan=radtan)


def _window(module) -> tuple:
    """(full width, full height, x0, y0, scale) of a mode's view of a module, () for the full frame (or junk)."""
    w = _nums(getattr(module, 'window', ()), 5, ())
    return w if w and w[0] > 0 and w[1] > 0 and w[4] >= 1 else ()


def camera_weight_g(module: Module, lens: Lens) -> float:
    """The camera's weight with this lens fitted, g: the lens's module_weight_g when its source states the weight per
    lens (e-con: STURDeCAM31 40 g with the narrow lens, 45 g with the wide one), else the module's weight_g. 0 = not
    given (the callers then use their typical figure)."""
    w = _f(getattr(lens, 'module_weight_g', 0.0)) if lens is not None else 0.0
    return w if w > 0 else max(0.0, _f(getattr(module, 'weight_g', 0.0)))


def _lens_radtan(lens: Lens) -> tuple:
    """A lens's (k1, k2, p1, p2, k3) as five finite floats (zeros for anything else: an older or hand-edited file)."""
    return _nums(getattr(lens, 'radtan', None), 5, RADTAN0)


def _lens_radial(lens: Lens, projection: str | None = None):
    """(k1, k2, k3) for the r(θ) functions when the lens is rectilinear and has radial terms, else None."""
    if (projection or lens.projection) != 'rectilinear' or lens.projection != 'rectilinear':
        return None
    return _radial(radial_of(_lens_radtan(lens)))


def lens_from_plumb_bob(lid: str, K, D, image_size, pixel_um: float, name: str = '', note: str = '') -> Lens:
    """A rectilinear Lens with the radial and tangential terms of an OpenCV / ROS / KITTI calibration: K (3 × 3,
    OpenCV pixel coordinates: centres on whole numbers), D = (k1, k2, p1, p2, k3) (shorter: zeros), the image's
    (width, height) and the pixel pitch. On a Module of that size and pitch, resolve() then projects as
    cv2.projectPoints does with K and D (Vantage counts pixel centres at i + ½: add 0.5 to OpenCV's)."""
    K = np.asarray(K, float).reshape(3, 3)
    d = (tuple(float(v) for v in np.asarray(D, float).reshape(-1)) + RADTAN0)[:5]
    w, h = float(image_size[0]), float(image_size[1])
    fx, fy = float(K[0, 0]), float(K[1, 1])
    corner = math.hypot(max(K[0, 2] + 0.5, w - K[0, 2] - 0.5) / fx, max(K[1, 2] + 0.5, h - K[1, 2] - 0.5) / fy)
    reach = math.degrees(float(theta_of_r(corner, 1.0, 'rectilinear', radial=radial_of(d)))) + 1.0
    return Lens(id=lid, name=name or lid, focal_mm=fx * float(pixel_um) * 1e-3, f_number=0.0, focus_near_m=0.0,
                projection='rectilinear', pp_offset_px=(float(K[0, 2]) + 0.5 - w / 2, float(K[1, 2]) + 0.5 - h / 2),
                aspect=fy / fx, max_half_deg=min(reach, 89.0), radtan=d, note=note)


def model_fov(module: Module, lens: Lens, projection: str | None = None, kb=None, circle: bool = False):
    """Horizontal, vertical and diagonal FOV (degrees) for the chosen projection.

    circle=True gives the field the image actually shows: each limited by the lens's image circle (resolve's
    max_theta), e.g. a fisheye whose circle cuts the sensor corners."""
    proj = projection or lens.projection
    kb = lens.kb if kb is None else kb
    hw, hh = module.sensor_w_mm / 2, module.sensor_h_mm / 2
    hd = math.hypot(hw, hh)
    lim = math.degrees(resolve(module, lens).max_theta) if circle else math.inf
    out = []
    k = _lens_radial(lens, proj)
    for half in (hw, hh, hd):
        out.append(2 * min(math.degrees(float(theta_of_r(half, lens.focal_mm, proj, kb, k))), lim))
    return tuple(out)


def derived(module: Module, lens: Lens) -> dict:
    """Figures the module editor shows. hyperfocal_m is None when the aperture is not given."""
    intr = resolve(module, lens)
    pm = intr.pixel_mm
    fpx = lens.focal_mm / pm
    fh, fv, fd = model_fov(module, lens)
    th_h = math.radians(fh / 2)
    k = _lens_radial(lens)
    px_deg_c = float(dr_dtheta(1e-4, lens.focal_mm, lens.projection, lens.kb, k)) / pm * math.pi / 180
    px_deg_e = float(dr_dtheta(th_h, lens.focal_mm, lens.projection, lens.kb, k)) / pm * math.pi / 180
    fno = _f(lens.f_number)
    hyper = lens.focal_mm ** 2 / (fno * COC_MM) / 1000 + lens.focal_mm / 1000 if fno > 0 else None
    return {
        'fov': (fh, fv, fd), 'ifov_deg': math.degrees(pm / lens.focal_mm), 'px_per_deg_centre': px_deg_c,
        'px_per_deg_edge': px_deg_e, 'h_edge_deg': fh / 2, 'f_px': fpx, 'cx': intr.cx, 'cy': intr.cy,
        'hyperfocal_m': hyper,
        'image_circle_r_mm': float(r_of_theta(intr.max_theta, lens.focal_mm, lens.projection, lens.kb, k)),
        'max_half_deg': math.degrees(intr.max_theta), 'half_diag_mm': math.hypot(module.sensor_w_mm, module.sensor_h_mm) / 2,
    }


# ---------------------------------------------------------------- built-in library
CHECKED = '2026-10-24'             # when e-con's pages were read for the figures below
VENDOR_CHECKED = '2026-11-04'      # when the other makers' pages (and e-con's newer ones) were read
_E = 'https://www.e-consystems.com'
LIBRARY_NOTE = (
    'Built-in modules: e-con Systems camera modules first, with the figures e-con states on its public product pages '
    f'and datasheets (read {CHECKED}; each entry names its source), then other makers\' (VENDOR_NOTE). A figure the '
    'source does not state is left as not given (0 or blank) and the app says so where it needs one (a power budget '
    'counts it 0 W and lists it). e-con\'s pages state each lens\'s field of view but mostly not its focal length or '
    'aperture: where a datasheet states them (the STURDeCAM31\'s H05R2 and H03R2 lenses) they are used, otherwise the '
    'focal length is derived from the stated FOV with the base projection that fits it best. No e-con datasheet gives '
    'a distortion table, so the distortion terms are fitted so the model reproduces the stated FOV within 0.5°. The '
    'resolution between the stated angles, the centre resolution and the image circle are therefore modelled, not '
    'measured; a unit calibration (Calibrate…) replaces them with your camera\'s own.')


def _module(mid, name, sensor, res, pixel_um, fmt, fps, *, shutter, dr_db, temp, size, urls, extra='', weight=0.0,
            cables=(15.0,), power=0.0, sync=False, ip='', chroma='colour', interface='GMSL2',
            checked=CHECKED, modes=()) -> Module:
    pages = ' and '.join(urls)
    note = f'Figures from e-con Systems\' page{"s" if len(urls) > 1 else ""} {pages} (read {checked}).'
    return Module(id=mid, name=name, vendor='e-con Systems', sensor=sensor, width_px=res[0], height_px=res[1],
                  pixel_um=pixel_um, optical_format=fmt, interface=interface, fps=fps, hw_sync=sync,
                  size_mm=tuple(float(v) for v in size), weight_g=weight, cables_m=tuple(float(c) for c in cables),
                  power_w=power, builtin=True, shutter=shutter, dynamic_range_db=dr_db, ip_rating=ip,
                  temp_c=tuple(float(t) for t in temp), chroma=chroma, url=urls[0],
                  note=(note + ' ' + extra).strip(), modes=[replace(x) for x in modes])


# The STURDeCAM31's modes on the Jetson besides its full 1920 × 1536 frame. e-con's isx031 device tree names two,
# ISX031_MODE_1920X1536_CROP_30FPS and ISX031_MODE_1920X1080_CROP_30FPS, with the same line length and pixel clock: the
# 1080 mode is a 1920-wide window over 1080 of the 1536 rows at the same pixel size. Which rows the camera's MCU reads
# out is not documented: the window is taken as centred (rows 228 to 1307) and a camera can set its own row offset
# (Camera.mode_y0_px).
STURDECAM31_MODES = (
    SensorMode(id='1080', label='1920 × 1080 crop', width_px=1920, height_px=1080, x0_px=0, y0_px=(1536 - 1080) // 2,
               scale=1, fps=30.0,
               source='e-con\'s isx031 device tree mode ISX031_MODE_1920X1080_CROP_30FPS (same line length and pixel '
                      'clock as the 1920 × 1536 mode: a crop at the same pixel size); window position assumed centred '
                      '(the camera\'s MCU sets it and e-con does not state it)'),
)


def builtin_modules() -> list[Module]:
    """e-con Systems' GMSL2 / FPD-Link camera modules whose figures e-con's public pages state (see LIBRARY_NOTE).
    The first is the STURDeCAM31 every new camera starts with."""
    k = _E + '/nvidia-cameras/jetson-agx-orin-cameras/'
    return [
        # ---- STURDeCAM: enclosed, automotive grade
        _module('sturdecam31', 'STURDeCAM31', 'Sony ISX031', (1920, 1536), 3.0, '1/2.42"', 30.0,
                shutter='rolling', dr_db=120.0, temp=(-40, 85), size=(25.0, 25.0, 43.8), weight=40.0,
                cables=(3.0, 15.0), sync=True, ip='IP69K', power=1.324,
                urls=(_E + '/camera-modules/sony-isx031-ip69k-gmsl2-hdr-camera.asp',
                      k + 'sony-isx031-ip69k-hdr-gmsl2-camera.asp'),
                extra='1920 × 1536 at 30 fps with up to 8 cameras on one Orin (60 fps with up to 4). Weight 40 g with '
                      'the narrow lens (H03R2) and 45 g with the wide lens (H05R2), e-con\'s STURDeCAM31 Module '
                      'Datasheet (Rev 1.4): each lens carries the camera\'s weight with it fitted. e-con gives the '
                      'enclosure as 25 × 25 mm; the 43.8 mm length is the earlier library figure, not on e-con\'s '
                      'current pages. 3 m cable by default, 15 m on request. On the Jetson e-con\'s isx031 driver '
                      'offers two modes, 1920 × 1536 and a 1920 × 1080 crop (STURDECAM31_MODES).',
                modes=STURDECAM31_MODES),
        _module('sturdecam31fsh', 'STURDeCAM31FSH', 'Sony ISX031', (1920, 1536), 3.0, '1/2.42"', 30.0,
                shutter='rolling', dr_db=120.0, temp=(-40, 85), size=(35.0, 35.0, 36.8), cables=(3.0, 15.0),
                power=4.5, ip='IP69K',
                urls=(_E + '/camera-modules/automatic-defogging-de-icing-lens/3mp-sony-isx031-gmsl2-camera.asp',),
                extra='Heated lens for de-icing and de-fogging: the heater draws 2–4 W while enabled; 4.5 W is '
                      'e-con\'s typical figure with the heater on. Hardware frame sync is not stated.'),
        _module('sturdecam34', 'STURDeCAM34', 'onsemi AR0341AT', (1920, 1536), 2.1, '1/3.6"', 30.0,
                shutter='rolling', dr_db=140.0, temp=(-40, 85), size=(25.0, 25.0, 0.0), weight=46.3,
                cables=(3.0, 15.0), power=2.192, sync=True, ip='IP69K',
                urls=(_E + '/automotive-cameras/3mp-ar0341at-ip69k-gmsl2-140db-hdr-camera.asp',
                      k + '3mp-ar0341at-ip69k-gmsl2-140db-hdr-camera.asp'),
                extra='140 dB HDR is e-con\'s headline figure; its specification list says up to 150 dB. Weight '
                      '46.3 g with lens and enclosure. Enclosure 25 × 25 mm (length not given).'),
        _module('sturdecam39', 'STURDeCAM39', 'OmniVision OX03J10', (1920, 1536), 3.0, '1/2.4"', 30.0,
                shutter='rolling', dr_db=140.0, temp=(-40, 85), size=(25.0, 25.0, 48.53), power=1.332, sync=True,
                ip='IP69K',
                urls=(_E + '/gmsl-cameras/3mp-ox03j10-140db-hdr-surround-view-gmsl2-camera.asp',
                      k + '3mp-ox03j10-140db-hdr-surround-view-gmsl2-camera.asp'),
                extra='Surround-view camera. 25 × 25 × 48.53 mm with the lens (38.77 mm without). Cable up to 15 m. '
                      'Frame sync per e-con\'s trigger-mode application note.'),
        _module('sturdecam25', 'STURDeCAM25', 'onsemi AR0234CS', (1920, 1200), 3.0, '1/2.6"', 60.0,
                shutter='global', dr_db=71.4, temp=(-30, 70), size=(42.0, 42.0, 45.22), weight=77.67,
                power=1.5, sync=True, ip='IP67',
                urls=(_E + '/camera-modules/gmsl2-ar0234-global-shutter-camera.asp',
                      k + 'fhd-ar0234-IP67-global-shutter-gmsl2-multi-camera.asp'),
                extra='Global shutter, 1920 × 1200 at 60 fps (“2.3 MP @ 60 fps”; Full HD 65 fps, HD 120 fps). '
                      'Linear sensor (71.4 dB), not HDR.'),
        _module('sturdecam29', 'STURDeCAM29', 'OmniVision OV2311', (1600, 1300), 3.0, '1/2.9"', 60.0,
                shutter='global', dr_db=68.0, temp=(-40, 85), size=(59.02, 52.52, 42.75), weight=131.0,
                power=1.7, ip='IP65', chroma='monochrome',
                urls=(_E + '/gmsl-cameras/2mp-ov2311-monochrome-global-shutter-gmsl2-camera.asp',),
                extra='Monochrome global shutter with 940 nm IR LEDs. Size 52.52 (L) × 59.02 (W) × 42.75 (D) mm, '
                      'taken as 59.02 wide, 52.52 high and 42.75 long. Cable up to 15 m. Hardware frame sync is not '
                      'stated.'),
        _module('sturdecam57', 'STURDeCAM57', 'OmniVision OX05B1S', (2592, 1944), 2.2, '1/2.5"', 50.0,
                shutter='global', dr_db=71.0, temp=(-40, 85), size=(70.0, 35.0, 30.0), weight=100.0,
                cables=(3.0, 15.0), power=3.42, ip='IP67', chroma='RGB-IR',
                urls=(_E + '/gmsl-cameras/5mp-ox05b1s-rgb-ir-global-shutter-gmsl2-camera.asp',
                      k + '5mp-ox05b1s-rgb-ir-global-shutter-gmsl2-camera.asp'),
                extra='In-cabin (driver and occupant monitoring) camera: 50 fps of interleaved RGB and IR frames '
                      '(25 + 25), 940 nm IR LED for 0.5–2 m. Size 70 × 35 × 30 mm, taken as 70 wide, 35 high, 30 '
                      'long. Hardware frame sync is not stated.'),
        _module('sturdecam81', 'STURDeCAM81', 'onsemi AR0821', (3840, 2160), 2.1, '1/1.7"', 30.0,
                shutter='rolling', dr_db=100.0, temp=(-30, 70), size=(42.0, 42.0, 0.0), power=2.496, sync=True,
                ip='IP67', urls=(k + '4k-ar0821-IP67-hdr-gmsl2-multi-camera.asp',),
                extra='8 MP at 30 fps in HDR and linear modes (3840 × 2160 used; active area 3848 × 2168). '
                      'Enclosure 42 × 42 mm (length not given). Cable 15 m. Frame sync and trigger controls.'),
        _module('sturdecam88', 'STURDeCAM88', 'OmniVision OX08B40', (3840, 2160), 2.1, '1/1.73"', 30.0,
                shutter='rolling', dr_db=140.0, temp=(-40, 80), size=(42.0, 42.0, 0.0), weight=80.0,
                cables=(3.0, 15.0), power=2.5, sync=True, ip='IP67',
                urls=(_E + '/gmsl-cameras/8mp-ox08b40-ip67-gmsl2-140db-hdr-camera.asp',
                      k + '4k-omnivision-ox08b40-140db-hdr-gmsl2-camera.asp'),
                extra='4K front-view camera. 2.5 W typical (Orin kit page). Weight 80 g with the narrow lens. '
                      'Enclosure 42 × 42 mm (length not given). Sync of up to 8 cameras.'),
        _module('sturdecam20', 'STURDeCAM20', 'onsemi AR0230AT', (1920, 1080), 3.0, '1/2.7"', 30.0,
                shutter='rolling', dr_db=96.0, temp=(-40, 85), size=(42.0, 42.0, 0.0), power=2.196, sync=True,
                ip='IP67',
                urls=(_E + '/camera-modules/gmsl2-surround-view-camera.asp',
                      k + 'ar0230-ip67-gmsl2-hdr-camera-for-agx-xavier.asp'),
                extra='Older model (its page is live but not in e-con\'s current GMSL menu). Full HD at 30 fps; the '
                      'stated FOV is taken as the Full HD image\'s. Power 0.78–2.196 W (the maximum is used). '
                      'Aluminium enclosure 42 × 42 mm (length not given).'),
        _module('sturdecam21', 'STURDeCAM21', 'onsemi AR0233AT', (1920, 1080), 3.0, '1/2.5"', 30.0,
                shutter='rolling', dr_db=120.0, temp=(-40, 85), size=(42.0, 42.0, 0.0), power=2.196, sync=True,
                ip='IP67',
                urls=(_E + '/camera-modules/ip67-ar0233-gmsl2-hdr-camera.asp',
                      k + 'ar0233-ip67-full-hd-gmsl2-hdr-camera.asp'),
                extra='Older model (its page is live but not in e-con\'s current GMSL menu). Full HD at 30 fps from '
                      'the 2048 × 1280 sensor; the stated FOV is taken as the Full HD image\'s. Up to 120 dB (module '
                      'page; the Orin kit page says 140 dB). Power 0.78–2.196 W (the maximum is used). Enclosure '
                      '42 × 42 mm (length not given).'),
        # ---- NileCAM: board cameras (no enclosure)
        _module('nilecam81', 'NileCAM81', 'onsemi AR0821', (3840, 2160), 2.1, '1/1.7"', 16.0,
                shutter='rolling', dr_db=100.0, temp=(-30, 70), size=(30.0, 30.0, 0.0), cables=(3.0, 15.0),
                power=2.496,
                urls=(_E + '/camera-modules/ar0821-4k-hdr-gmsl2-camera-module.asp',
                      k + 'ar0821-4k-hdr-gmsl2-camera.asp'),
                extra='Board camera, 30 × 30 mm, no enclosure (IP67 enclosure optional). 8 MP at 16 fps (3840 × 2160 '
                      'used); Full HD at 60 fps.'),
        _module('nilecam85', 'NileCAM85', 'Sony IMX715', (3840, 2160), 1.45, '1/2.8"', 30.0,
                shutter='rolling', dr_db=0.0, temp=(-30, 70), size=(30.0, 30.0, 0.0), cables=(3.0, 15.0),
                urls=(_E + '/camera-modules/sony-starvis-imx715-low-light-gmsl2-camera-module.asp',),
                extra='Board camera, 30 × 30 mm, no enclosure. Low-light 4K at 30 fps, RAW 10/12-bit.'),
        _module('nilecam130', 'NileCAM130', 'onsemi AR1335', (4208, 3120), 1.1, '1/3.2"', 10.0,
                shutter='rolling', dr_db=69.0, temp=(-30, 70), size=(30.0, 30.0, 0.0), power=1.1,
                urls=(_E + '/camera-modules/ar1335-13mp-gmsl2-camera-module.asp',),
                extra='Board camera, 30 × 30 mm, no enclosure. 13 MP at 10 fps (4K at 15, HD at 72).'),
        _module('nilecam210', 'NileCAM210', 'Sony IMX462', (1920, 1080), 2.9, '1/2.8"', 60.0,
                shutter='rolling', dr_db=0.0, temp=(-30, 70), size=(30.0, 30.0, 0.0), cables=(3.0, 15.0),
                urls=(_E + '/camera-modules/sony-starvis-imx462-low-light-gmsl2-camera-module.asp',),
                extra='Board camera, 30 × 30 mm, no enclosure. Low-light Full HD at 60 fps, RAW 12-bit. e-con states '
                      '7.488 W without saying for how many cameras: not used (power not given).'),
        # ---- FPD-Link
        _module('neducam25', 'NeduCAM25', 'onsemi AR0234CS', (1920, 1200), 3.0, '1/2.6"', 60.0,
                shutter='global', dr_db=71.4, temp=(-20, 70), size=(30.0, 30.0, 0.0), sync=True,
                interface='FPD-Link III',
                urls=(_E + '/fpd-link-iii-camera-modules/full-hd-ar0234-global-shutter-camera.asp',
                      k + 'ar0234-global-shutter-fpd-link-iii-synchronized-multi-camera.asp'),
                extra='FPD-Link III board camera, 30 × 30 mm (IP67 enclosure optional). 2 MP (1920 × 1200) at 60 '
                      'fps. The link budget checks it against the same per-link figure as a GMSL2 camera.'),
        _module('nedu4cam57', 'Nedu4CAM57', 'OmniVision OX05B1S', (2592, 1944), 2.2, '1/2.53"', 50.0,
                shutter='global', dr_db=71.0, temp=(-40, 85), size=(70.0, 35.0, 30.0), weight=100.0, cables=(10.0,),
                power=3.48, ip='IP67', chroma='RGB-IR', interface='FPD-Link IV',
                urls=(_E + '/fpd-link-iv-camera-modules/5mp-ox05b1s-global-shutter-rgb-ir-camera.asp',),
                extra='FPD-Link IV twin of STURDeCAM57 (in-cabin RGB-IR, 25 + 25 fps), cable up to 10 m. Size 70 × 35 '
                      '× 30 mm, taken as 70 wide, 35 high, 30 long. Hardware frame sync is not stated.'),
        _module('sturdecam84', 'STURDeCAM84', 'onsemi AR0823AT', (3840, 2160), 2.1, '1/1.8"', 30.0,
                shutter='rolling', dr_db=150.0, temp=(-40, 80), size=(20.8, 20.8, 0.0), weight=25.0,
                cables=(3.0, 15.0), ip='IP69K',
                checked=VENDOR_CHECKED, urls=(_E + '/automotive-cameras/4k-ar0823at-ip69k-gmsl2-150db-hdr-camera.asp',),
                extra='4K front-view camera, 20.8 × 20.8 mm with its IP69K enclosure (length not given), 25 g with '
                      'lens and enclosure. Up to 150 dB HDR with LED flicker mitigation. Power is "TBD" on e-con\'s '
                      'page. Hardware frame sync is not stated.'),
        _module('nedu4cam88', 'Nedu4CAM88', 'OmniVision OX08B40', (3840, 2160), 2.1, '1/1.73"', 30.0,
                shutter='rolling', dr_db=140.0, temp=(-40, 85), size=(42.0, 42.0, 0.0), cables=(10.0,),
                power=2.4, ip='IP67', interface='FPD-Link IV',
                checked=VENDOR_CHECKED, urls=(_E + '/fpd-link-iv-camera-modules/8mp-ox08b40-hdr-camera.asp',),
                extra='FPD-Link IV twin of STURDeCAM88: 4K at 30 fps, 140 dB HDR. 2.4 W typical at 12 V. 42 × 42 mm '
                      '(length not given). Cable up to 10 m. Hardware frame sync is not stated.'),
        _module('neducam81', 'NeduCAM81', 'onsemi AR0821', (3840, 2160), 2.1, '1/1.7"', 22.0,
                shutter='rolling', dr_db=0.0, temp=(-30, 70), size=(30.0, 30.0, 0.0), interface='FPD-Link III',
                checked=VENDOR_CHECKED, urls=(_E + '/fpd-link-iii-serdes/4k-onsemi-ar0821-hdr-camera-for-ti-sk-tda4vm.asp',),
                extra='FPD-Link III board camera (30 × 30 mm, IP67 enclosure optional) on TI\'s SK-TDA4VM: 4K at 22 '
                      'fps, Full HD at 60. HDR is claimed without a dB figure; power "TBD".'),
        _module('nilecam21', 'NileCAM21', 'onsemi AR0233AT', (1920, 1080), 3.0, '1/2.5"', 30.0,
                shutter='rolling', dr_db=140.0, temp=(-40, 85), size=(30.0, 30.0, 0.0), power=2.196, sync=True,
                checked=VENDOR_CHECKED, urls=(_E + '/camera-modules/ar0233-hdr-gmsl-camera-module.asp',),
                extra='Board version of STURDeCAM21 (no enclosure; IP67 enclosure optional): Full HD at 30 fps from '
                      'the 2048 × 1280 sensor, up to 140 dB. Power 0.78–2.196 W (the maximum is used). External '
                      'trigger for multi-camera sync.'),
        _module('nilecam56', 'NileCAM56', 'Sony IMX568', (2472, 2064), 2.74, '1/1.8"', 90.0,
                shutter='global', dr_db=0.0, temp=(-30, 70), size=(30.0, 30.0, 0.0),
                checked=VENDOR_CHECKED, urls=(_E + '/camera-modules/5mp-sony-imx568-global-shutter-gmsl2-camera-module.asp',),
                extra='Board camera (IP67 enclosure offered): 5 MP Pregius S global shutter at 90 fps, RAW Bayer, no '
                      'default firmware. Power "TBD"; dynamic range and frame sync are not stated.'),
    ] + _vendor_modules() + _modality_library('modules') + _proxy_library('modules')


# ---------------------------------------------------------------- other vendors
VENDOR_NOTE = ('Modules from other makers, with the figures each maker states on its public pages and datasheets '
               f'(read {VENDOR_CHECKED}). Lenses sold with a camera carry their maker\'s stated FOV, focal length and '
               'aperture; a machine-vision camera sold without a lens carries the lens its dataset used (nuScenes, '
               'KITTI) or one real lens product, modelled from its stated focal length (KITTI\'s hand-set varifocal '
               'lens from the dataset\'s own calibration: KITTI_LENS).')


def _vmod(mid, vendor, name, sensor, res, pixel_um, fmt, fps, *, interface, url, note, shutter='', dr_db=0.0,
          temp=(), size=(0.0, 0.0, 0.0), weight=0.0, cables=(), power=0.0, sync=False, ip='', chroma='colour'):
    return Module(id=mid, name=name, vendor=vendor, sensor=sensor, width_px=res[0], height_px=res[1],
                  pixel_um=pixel_um, optical_format=fmt, interface=interface, fps=fps, hw_sync=sync,
                  size_mm=tuple(float(v) for v in size), weight_g=weight,
                  cables_m=tuple(float(c) for c in cables) or (3.0,), power_w=power, builtin=True, shutter=shutter,
                  dynamic_range_db=dr_db, ip_rating=ip, temp_c=tuple(float(t) for t in temp), chroma=chroma,
                  url=url, note=f'Figures from {vendor}\'s {url} (read {VENDOR_CHECKED}). {note}'.strip())


_SEKONIX = ('https://www.sekonix.co.kr/SEKONIX/file/SF332X-10X_2Mega-LVDS-Automotive-Camera-Datasheet_Ver-2.2.5_'
            '190726.pdf')


# the other modalities' products (thermal LWIR, event sensors) come from the modules that model them: each offers
# library('modules') and library('lenses'), built from its makers' datasheets (absent when that module is not there)
MODALITY_LIBRARIES = ('thermal_ir', 'event_camera')


def _modality_library(what) -> list:
    import importlib
    out = []
    for name in MODALITY_LIBRARIES:
        try:
            mod = importlib.import_module(f'{__package__}.{name}')
        except ImportError:
            continue
        fn = getattr(mod, 'library', None)
        if fn is not None:
            out += list(fn(what))
    return out


def _vendor_modules() -> list[Module]:
    li = 'https://leopardimaging.com/wp-content/uploads/'
    d3 = 'https://www.d3embedded.com/product/'
    return [
        _vmod('leopard_imx390_gmsl2', 'Leopard Imaging', 'LI-IMX390-GMSL2', 'Sony IMX390', (1937, 1217), 3.0,
              '1/2.7"', 60.0, interface='GMSL2', url=li + 'pdf/LI-IMX390-GMSL2-xxxH_Datasheet.pdf',
              temp=(-40, 85), size=(30.0, 30.0, 50.96), weight=45.0, cables=(3.0,), power=1.464, sync=True,
              ip='IP67',
              note='60 fps at 1937 × 1217, HDR with LED flicker mitigation (no dB figure). Power: about 122 mA at '
                   '12 V (1.464 W, measured at 1936 × 1100 and 35 fps). 30 × 30 mm, 50.96 mm long with the 60° lens '
                   '(47.98 mm with the 120°). The sensor\'s FSYNC is wired to the serializer (block diagram). '
                   'Shutter type not stated.'),
        _vmod('leopard_imx728_gmsl2', 'Leopard Imaging', 'LI-IMX728-GM2B', 'Sony IMX728', (3857, 2177), 2.1,
              '1/1.72"', 45.0, interface='GMSL2', url=li + '2025/11/LI-IMX728-GM2B-xxxH-xx-AA_Datasheet.pdf',
              temp=(-40, 85), size=(30.0, 30.0, 57.78), cables=(3.0,), power=1.464, sync=True,
              note='8 MP at 45 fps, HDR with LED flicker mitigation (no dB figure), active-alignment lenses. A rev '
                   '0.1 draft: weight and IP rating are TBD, and its power line (about 122 mA at 12 V, 1.464 W) is '
                   'the IMX390\'s word for word, so it may be a placeholder. 30 × 30 mm, 57.78 mm long with the 120° '
                   'lens. Shutter type not stated.'),
        _vmod('leopard_imx490_gmsl2', 'Leopard Imaging', 'LI-IMX490-GMSL2', 'Sony IMX490', (2880, 1860), 3.0,
              '1/1.55"', 40.0, interface='GMSL2', url=li + '2025/07/LI-IMX490-GMSL2-xxxH_Datasheet.pdf',
              temp=(-40, 85), weight=55.0, cables=(3.0,), power=1.224, sync=True, ip='IP67',
              note='5.4 MP HDR: 40 fps at 2880 × 1860 (rev 2.1 datasheet, July 2025). Power: about 102 mA at 12 V '
                   '(1.224 W, measured at 19 fps). About 55 g. IP69K with the 30° and 120° lenses, IP67 with the '
                   'others. Its size is given only as drawings. Sensor FSIN wired to the serializer. Shutter type '
                   'not stated.'),
        _vmod('sekonix_sf3324_101', 'Sekonix', 'SF3324-101', 'onsemi AR0231AT', (1928, 1208), 3.0, '1/2.7"', 30.0,
              interface='GMSL', url=_SEKONIX, temp=(-40, 85), size=(26.0, 26.0, 30.7), ip='IP69K',
              note='An NVIDIA DRIVE camera with the 120° lens (-101: RGB; -100 is RCCB). Sekonix states no frame '
                   'rate: 30 fps is onsemi\'s for the AR0231AT at full size with 4-exposure HDR (40 fps with 3), the '
                   'sensor maker\'s figure. GMSL (MAX96705), 8 V supply over the coax; power, weight, shutter and '
                   'dynamic range not stated. 26 × 26 mm; 30.7 mm long read off the drawing. A preliminary '
                   'datasheet (rev 2.2.5, 2019).'),
        _vmod('sekonix_sf3325_101', 'Sekonix', 'SF3325-101', 'onsemi AR0231AT', (1928, 1208), 3.0, '1/2.7"', 30.0,
              interface='GMSL', url=_SEKONIX, temp=(-40, 85), size=(26.0, 26.0, 30.7), ip='IP69K',
              note='An NVIDIA DRIVE camera with the 60° lens (-101: RGB). Frame rate, power and the rest as for the '
                   'SF3324: 30 fps is onsemi\'s sensor figure; Sekonix states none.'),
        _vmod('d3_imx390_gmsl2', 'D3 Embedded', 'Discovery PRO IMX390 (GMSL2, sealed)', 'Sony IMX390',
              (1920, 1080), 3.0, '1/2.7"', 30.0, interface='GMSL2', url=d3 + 'imx390-medium-fov-gmsl2-sealed/',
              shutter='rolling', temp=(-40, 85), size=(31.0, 31.0, 40.17), sync=True, ip='IP67',
              note='30 fps at 1920 × 1080 on the product pages (the series datasheet says 60), HDR with LED flicker '
                   'mitigation (no dB figure), frame sync. 31 × 31 mm, 40.17 mm long with the medium lens (32.42 '
                   'wide, 48.08 narrow) plus 7.1 mm of connector. 12 V nominal; power not stated.'),
        _vmod('d3_imx728_gmsl2', 'D3 Embedded', 'Discovery PRO IMX728 (GMSL2, sealed)', 'Sony IMX728',
              (3840, 2160), 2.1, '1/1.72"', 30.0, interface='GMSL2', url=d3 + 'imx728-medium-fov-gmsl2-sealed/',
              shutter='rolling', temp=(-40, 85), sync=True, ip='IP67',
              note='8 MP at 30 fps, linear mode only ("HDR mode is not yet supported"), frame sync. Dimensions '
                   '("line drawings coming soon"), weight and power are not published.'),
        _vmod('basler_aca1600_60gc', 'Basler', 'ace acA1600-60gc', 'e2v EV76C570', (1600, 1200), 4.5, '1/1.8"',
              60.0, interface='GigE (1000BASE-T)', url='https://docs.baslerweb.com/aca1600-60gc', shutter='global',
              temp=(0, 50), size=(29.0, 29.0, 42.0), weight=90.0, power=2.7, sync=True, ip='IP30',
              note='The camera of the nuScenes dataset (six of them, cropped to 1600 × 900, 12 Hz, triggered as '
                   'the lidar sweeps each camera\'s centre). Global or rolling shutter (selectable; nuScenes ran it '
                   'global). 2.7 W typical over PoE (2.1 W at 12–24 V). 29 × 29 × 42 mm without the lens mount '
                   '(60.3 mm with it), under 90 g, housing 0–50 °C. C- or CS-mount; dynamic range not stated.'),
        _vmod('flir_fl2_14s3c', 'FLIR (Point Grey)', 'Flea2 FL2-14S3C', 'Sony ICX267 CCD', (1384, 1032), 4.65,
              '1/2"', 15.0, interface='IEEE 1394b', url='https://flir.netx.net/file/asset/13085/original/attachment/',
              shutter='global', temp=(0, 45), size=(29.0, 29.0, 30.0), weight=58.0, power=2.5, sync=True,
              note='The colour camera of the KITTI dataset (a stereo pair, triggered by the lidar at 10 Hz, cropped '
                   'to 1392 × 512 there). Discontinued. Under 2.5 W (the bound is used). 29 × 29 × 30 mm without the '
                   'lens holder. C-mount; dynamic range not stated. FireWire: no automotive cable limit is known.'),
        _vmod('flir_fl2_14s3m', 'FLIR (Point Grey)', 'Flea2 FL2-14S3M', 'Sony ICX267 CCD', (1384, 1032), 4.65,
              '1/2"', 15.0, interface='IEEE 1394b', url='https://flir.netx.net/file/asset/13085/original/attachment/',
              shutter='global', temp=(0, 45), size=(29.0, 29.0, 30.0), weight=58.0, power=2.5, sync=True,
              chroma='monochrome',
              note='The greyscale camera of the KITTI dataset (a stereo pair). Discontinued. Under 2.5 W (the bound '
                   'is used). 29 × 29 × 30 mm without the lens holder. C-mount.'),
        _vmod('flir_bfs_pge_31s4c', 'Teledyne FLIR', 'Blackfly S BFS-PGE-31S4C', 'Sony IMX265', (2048, 1536), 3.45,
              '1/1.8"', 35.0, interface='GigE (1000BASE-T)',
              url='https://www.teledynevisionsolutions.com/products/blackfly-s-gige/?model=BFS-PGE-31S4C-C',
              shutter='global', dr_db=72.0, temp=(0, 50), size=(29.0, 29.0, 30.0), weight=36.0, power=2.5,
              sync=True,
              note='35 fps (51 with lossless compression), 72 dB linear, hardware trigger and PTP, PoE. Under 2.5 W '
                   '(the bound is used). C-mount.'),
        _vmod('flir_bfs_u3_51s5c', 'Teledyne FLIR', 'Blackfly S BFS-U3-51S5C', 'Sony IMX250', (2448, 2048), 3.45,
              '2/3"', 75.0, interface='USB 3.1',
              url='https://www.teledynevisionsolutions.com/products/blackfly-s-usb3/?model=BFS-U3-51S5C-C',
              shutter='global', dr_db=71.5, temp=(0, 50), size=(29.0, 29.0, 30.0), weight=36.0, power=3.0,
              sync=True, note='75 fps, 71.5 dB linear, hardware trigger. 3 W maximum. C-mount.'),
        _vmod('lucid_tri054s', 'LUCID Vision Labs', 'Triton TRI054S (IP67)', 'Sony IMX490', (2880, 1860), 3.0,
              '1/1.55"', 20.8, interface='GigE (1000BASE-T)', url='https://thinklucid.com/product/triton-5-mp-imx490/',
              shutter='rolling', dr_db=123.6, temp=(-20, 55), size=(29.0, 29.0, 45.0), weight=67.0, power=3.1,
              sync=True, ip='IP67',
              note='5.4 MP HDR: 123.6 dB (EMVA 1288; 120 dB in LUCID\'s headline), 20.8 fps at full size in 8-bit '
                   '(the 24-bit HDR output runs at 2.3–6.9 fps). Hardware trigger and PTP. 3.1 W typical over PoE. '
                   '29 × 29 × 45 mm (the axes are not labelled: 45 taken as the length). IP67 only with LUCID\'s '
                   'IP67 lens tube. C-mount.'),
        _vmod('lucid_tri032s', 'LUCID Vision Labs', 'Triton TRI032S (IP67)', 'Sony IMX265', (2048, 1536), 3.45,
              '1/1.8"', 35.4, interface='GigE (1000BASE-T)', url='https://thinklucid.com/product/triton-32-mp-imx265/',
              shutter='global', dr_db=71.68, temp=(-20, 55), size=(29.0, 29.0, 45.0), weight=67.0, power=3.1,
              sync=True, ip='IP67',
              note='3.2 MP global shutter, 35.4 fps, 71.68 dB linear (EMVA 1288). Hardware trigger and PTP. 3.1 W '
                   'typical over PoE. 29 × 29 × 45 mm (45 taken as the length). IP67 only with LUCID\'s lens tube. '
                   'C-mount.'),
    ]


def half_sizes(module: Module) -> tuple:
    """Sensor half width, half height and half diagonal, mm."""
    return module.sensor_w_mm / 2, module.sensor_h_mm / 2, math.hypot(module.sensor_w_mm, module.sensor_h_mm) / 2


def _fov_label(h):
    return 'fisheye' if h >= 180 else 'wide' if h >= 100 else 'standard' if h >= 70 else 'narrow'


def _lens(lid, name, m: Module, sheet, *, where='', focus=0.0, focus_far=math.inf, circle='', extra='',
          base=None, d_at_least=False, checked=CHECKED) -> Lens:
    """A built-in lens from e-con's stated FOV (H, V, D; 0 = not stated). circle: why the stated D is the image
    circle's field rather than the sensor diagonal's ('' = it is the diagonal's): it then limits the image
    (max_half_deg) instead of being fitted, and the sensor corners beyond it are dark. d_at_least: e-con gives D as
    'at least'."""
    hs = half_sizes(m)
    fit = (sheet[0], sheet[1], 0.0) if circle else tuple(sheet)
    b, f, _ = best_base(fit, hs) if base is None else (base, focal_from_fov(fit, hs, base), 0.0)
    f = round(f, 3)                                   # µm: well inside what the FOV figures pin down
    kb = fit_sheet(f, fit, hs, base=b)
    shown = ' × '.join(f'{"≥ " if a == "D" and d_at_least else ""}{v:g}° {a}' for v, a in zip(sheet, 'HVD') if v)
    note = (f'FOV {shown} as e-con states it{" (" + where + ")" if where else ""} on {m.name}\'s page (read '
            f'{checked}). e-con does not state the focal length: {f:.3g} mm is derived from that FOV with '
            f'{_an(b)} {b} base projection, and the distortion terms are fitted to reproduce it. Aperture not stated.')
    return Lens(id=lid, name=name, label=_fov_label(sheet[0]), module_id=m.id, focal_mm=f, f_number=0.0,
                focus_near_m=focus, focus_far_m=focus_far, projection='kannala_brandt', kb=kb,
                sheet_fov=tuple(float(v) for v in sheet), max_half_deg=sheet[2] / 2 if circle else 0.0,
                builtin=True, note=' '.join(t for t in (note, circle, extra) if t))


def _an(word):
    return 'an' if word[:1] in 'aeiou' else 'a'


def _circle_reason(m: Module, h_deg, d_deg) -> str:
    """Why a stated D cannot be the sensor diagonal's field for a lens h_deg wide on this sensor."""
    hw, _, hd = half_sizes(m)
    out, deg = 100 * (hd / hw - 1), (d_deg - h_deg) / 2
    return (f'e-con\'s {d_deg:g}° D cannot be the sensor diagonal\'s field for a lens {h_deg:g}° wide (the corners '
            f'lie {out:.0f} % further out than the side edges but only {deg:g}° further off axis), so it is taken '
            f'as the image circle: the corners beyond {d_deg / 2:g}° off axis are dark.')


# What e-con's STURDeCAM31 documents add about its two lenses (Module Datasheet Rev 1.4, Lens Datasheet Rev 1.2,
# Release Notes Rev 1.15): the notes of h05r2 and h03r2 carry them. No lens part number is known.
_STURDECAM31_LENS_FACTS = {
    'wide': ('Made by Boowon: e-con\'s Release Notes (Rev 1.15) name its ISP data "Boowon Wide ISP boot data version '
             '3.1.2.1" (no lens part number is given). The camera weighs 45 g with this lens (Module Datasheet Rev '
             '1.4; 40 g with the narrow lens). Lens Datasheet Rev 1.2, Fig. 4 (the drawing): 25.0 mm long overall, '
             'front element Ø22.0 mm standing 2.08 mm proud of the barrel, back focal length 4.03 mm ±5 %, 0.4 mm '
             'cover glass. Thread: Table 2 says M12 × 0.4 but the drawing says M12.0 × P0.5-6g; the two disagree '
             'and neither is taken here. Focus is set at the factory (0.35 m to infinity).'),
    'narrow': ('Made by Boowon: e-con\'s Release Notes (Rev 1.15) list its ISP boot data as "Boowon Narrow …" (no lens '
               'part number is given). The camera weighs 40 g with this lens (Module Datasheet Rev 1.4; 45 g '
               'with the wide lens). Focus is set at the factory (1.28 m to infinity).'),
    'both': ('Each camera keeps factory optical-centre compensation data in its EEPROM, which e-con\'s isx031 driver '
             'does not expose: the principal point is probably near the image centre (as modelled) but must be '
             'measured (Calibrate…).'),
}


def builtin_lenses() -> list[Lens]:
    """The lenses e-con states a field of view for, each on its module (h05r2 first: the default lens), then the
    other makers' lenses (VENDOR_NOTE)."""
    M = {m.id: m for m in builtin_modules()}
    hs = half_sizes(M['sturdecam31'])
    sheets = ('as e-con\'s STURDeCAM31 Lens Datasheet (Rev 1.2) and Module Datasheet (Rev 1.4) state them; neither '
              'gives a distortion table: the distortion terms are fitted to reproduce the stated FOV')
    wide = Lens(id='h05r2', name='H05R2', label='wide', module_id='sturdecam31', focal_mm=2.62, f_number=2.0,
                focus_near_m=0.35, projection='kannala_brandt', sheet_fov=(128.7, 98.7, 170.1), builtin=True,
                maker='Boowon', module_weight_g=45.0,
                note=f'FOV 128.7° H × 98.7° V × 170.1° D as e-con states it for the wide lens (on request) on '
                     f'STURDeCAM31\'s pages (read {CHECKED}). Focal length 2.62 mm, aperture F2.0 and focus 0.35 m '
                     f'to infinity {sheets}. {_STURDECAM31_LENS_FACTS["wide"]} {_STURDECAM31_LENS_FACTS["both"]}')
    wide.kb = fit_kb_to_fov(2.62, wide.sheet_fov, hs, base='equisolid')
    narrow = Lens(id='h03r2', name='H03R2', label='narrow', module_id='sturdecam31', focal_mm=5.5, f_number=2.0,
                  focus_near_m=1.28, projection='kannala_brandt', sheet_fov=(54.04, 42.86, 70.17), builtin=True,
                  maker='Boowon', module_weight_g=40.0,
                  note=f'e-con\'s default STURDeCAM31 lens (70° DFOV): FOV 54.04° H × 42.86° V × 70.17° D as e-con '
                       f'states it (read {CHECKED}). Focal length 5.5 mm, aperture F2.0 and focus 1.28 m to infinity '
                       f'{sheets} (refitted in 2026-10: within 0.5°). {_STURDECAM31_LENS_FACTS["narrow"]} '
                       f'{_STURDECAM31_LENS_FACTS["both"]}')
    narrow.kb = fit_sheet(5.5, narrow.sheet_fov, hs, base='equisolid')
    return [
        wide, narrow,
        _lens('sturdecam31fsh_heated', 'Heated fisheye', M['sturdecam31fsh'], (196.0, 155.0, 210.0),
              where='default heated lens', focus=0.5, circle=_circle_reason(M['sturdecam31fsh'], 196.0, 210.0)),
        _lens('sturdecam34_h01r1', 'H01R1', M['sturdecam34'], (64.62, 51.28, 83.5), where='kit lens H01R1',
              focus=1.7),
        _lens('sturdecam39_option1', 'Lens option 1', M['sturdecam39'], (196.7, 155.1, 200.0), where='default lens',
              focus=0.5, d_at_least=True,
              circle='The model limits the image to a 200° circle, so the corners may see a little more than it '
                     'counts.'),
        _lens('sturdecam39_option2', 'Lens option 2', M['sturdecam39'], (121.0, 96.7, 164.5), where='lens option 2'),
        _lens('sturdecam25_std', '133° DFOV', M['sturdecam25'], (111.1, 68.3, 132.8), where='lens provided by e-con',
              focus=1.0),
        _lens('sturdecam29_std', '131° DFOV', M['sturdecam29'], (93.0, 74.0, 131.0), where='standard lens'),
        _lens('sturdecam57_std', '148° DFOV', M['sturdecam57'], (114.76, 85.92, 148.32), where='kit lens',
              focus=0.5, focus_far=2.0, extra='Focus 0.5 m to 2 m (driver and occupant monitoring).'),
        _lens('sturdecam81_std', '123° DFOV', M['sturdecam81'], (106.3, 57.1, 122.6), where='lens provided by e-con'),
        _lens('sturdecam88_h02r1', 'H02R1', M['sturdecam88'], (68.23, 38.83, 80.22), where='narrow kit lens H02R1'),
        _lens('sturdecam88_h04r1', 'H04R1', M['sturdecam88'], (120.12, 67.04, 137.36), where='wide kit lens H04R1'),
        _lens('sturdecam20_std', '117° DFOV', M['sturdecam20'], (98.5, 53.5, 116.5), where='lens provided by e-con',
              focus=1.0),
        _lens('sturdecam21_std', '114° DFOV', M['sturdecam21'], (98.22, 50.34, 113.83),
              where='lens provided by e-con', focus=1.0),
        _lens('nilecam81_std', '120° DFOV', M['nilecam81'], (104.8, 58.7, 120.0), where='lens provided by e-con'),
        _lens('nilecam85_std', '131° DFOV', M['nilecam85'], (113.0, 61.0, 131.0), where='lens provided by e-con'),
        _lens('nilecam130_std', '110° DFOV', M['nilecam130'], (86.0, 64.0, 110.0), where='lens provided by e-con'),
        _lens('nilecam210_std', '132° DFOV', M['nilecam210'], (113.0, 61.0, 132.0), where='lens provided by e-con'),
        _lens('neducam25_std', '128° DFOV', M['neducam25'], (104.6, 61.6, 128.2), where='lens provided by e-con'),
        _lens('nedu4cam57_std', '148° DFOV', M['nedu4cam57'], (114.76, 85.92, 148.32), where='standard lens',
              focus=0.5, focus_far=2.0, extra='Focus 0.5 m to 2 m (driver and occupant monitoring).'),
        _lens('sturdecam84_std', '140° DFOV', M['sturdecam84'], (121.2, 67.2, 140.1), where='default lens',
              checked=VENDOR_CHECKED),
        _lens('nedu4cam88_h02r1', 'H02R1', M['nedu4cam88'], (68.23, 38.83, 80.22), where='narrow lens',
              checked=VENDOR_CHECKED),
        _lens('nedu4cam88_h04r1', 'H04R1', M['nedu4cam88'], (120.12, 67.04, 137.36), where='wide lens',
              checked=VENDOR_CHECKED),
        _lens('neducam81_std', '120° DFOV', M['neducam81'], (104.8, 58.7, 120.0), where='lens provided by e-con',
              checked=VENDOR_CHECKED),
        _lens('nilecam21_std', '130° DFOV', M['nilecam21'], (110.65, 61.16, 129.7), where='lens provided by e-con',
              checked=VENDOR_CHECKED),
        _lens('nilecam56_std', '113° DFOV', M['nilecam56'], (85.64, 72.25, 113.0), where='lens provided by e-con',
              checked=VENDOR_CHECKED),
    ] + _vendor_lenses(M) + _modality_library('lenses') + _proxy_library('lenses')


def _stated_base(focal, sheet, hs) -> str:
    """The base projection that, at the stated focal length, comes closest to the stated FOV angles."""
    def err(b):
        return sum((2 * math.degrees(float(theta_of_r(h, focal, b))) - v) ** 2 for v, h in zip(sheet, hs) if v)
    wide = max(sheet) / 2 >= 80
    return min((b for b in FIT_BASES if not (wide and b == 'rectilinear')), key=err)


def _vlens(lid, name, m: Module, *, url, basis, sheet=(0.0, 0.0, 0.0), focal=0.0, fno=0.0, focus=0.0,
           focus_far=math.inf, label='', circle=False) -> Lens:
    """A lens from another maker. With a stated FOV the distortion terms are fitted to it (on the stated focal
    length when there is one, else on one derived from the FOV, as for e-con's lenses); with a focal length only
    (a machine-vision C-mount lens) it is modelled as rectilinear at that focal length."""
    hs = half_sizes(m)
    sheet = tuple(float(v or 0.0) for v in sheet)
    if circle:                               # a fisheye whose image circle is inside the sensor: the FOV is the circle's
        lens = Lens(id=lid, name=name, label=label or 'fisheye', module_id=m.id, focal_mm=float(focal),
                    f_number=float(fno), focus_near_m=focus, focus_far_m=focus_far, projection='equidistant',
                    sheet_fov=sheet, max_half_deg=sheet[0] / 2, builtin=True)
        r = float(r_of_theta(math.radians(sheet[0] / 2), focal, 'equidistant'))
        lens.note = (f'FOV {sheet[0]:g}° and focal length {focal:g} mm as stated. At {focal:g} mm a {sheet[0]:g}° '
                     f'field is an image circle {2 * r:.2f} mm across, inside the {2 * hs[0]:.2f} × {2 * hs[1]:.2f} mm '
                     'sensor: modelled as an equidistant fisheye limited to that circle (the image outside it is '
                     f'dark). {basis} Source: {url} (read {VENDOR_CHECKED}).')
        return lens
    if any(sheet):
        b, f0, _ = best_base(sheet, hs)
        if focal:
            b = _stated_base(float(focal), sheet, hs)
        f = round(float(focal) if focal else f0, 3)
        # a field the maker does not state (V, D) follows the base projection, so the curve keeps rising out to the
        # sensor's corner instead of folding back past the stated angles
        fit = tuple(v if v else min(2 * math.degrees(float(theta_of_r(h, f, b))), 190.0) for v, h in zip(sheet, hs))
        kb = fit_sheet(f, fit, hs, base=b)
        shown = ' × '.join(f'{v:g}° {a}' for v, a in zip(sheet, 'HVD') if v)
        gaps = ' and '.join(a for v, a in zip(sheet, 'HVD') if not v)
        how = (f'FOV {shown}{", focal length " + f"{focal:g} mm" if focal else ""} as stated; '
               + ('' if focal else f'the focal length ({f:.3g} mm) is derived from the FOV with {_an(b)} {b} base '
                                   'projection; ')
               + 'the distortion terms are fitted to reproduce the FOV'
               + (f' ({gaps} not stated: there the {b} projection is followed).' if gaps else '.'))
        lens = Lens(id=lid, name=name, label=label or _fov_label(sheet[0] or 90.0), module_id=m.id, focal_mm=f,
                    f_number=float(fno), focus_near_m=focus, focus_far_m=focus_far, projection='kannala_brandt',
                    kb=kb, sheet_fov=sheet, builtin=True,
                    # a stated diagonal past 186° reaches beyond the app's default 95° image limit: it is the limit
                    max_half_deg=sheet[2] / 2 if sheet[2] / 2 > 93.0 else 0.0)
    else:
        how = (f'Focal length {focal:g} mm as stated, modelled as a rectilinear lens (a low-distortion '
               'machine-vision lens); its field on this sensor follows from the focal length.')
        lens = Lens(id=lid, name=name, label=label, module_id=m.id, focal_mm=float(focal), f_number=float(fno),
                    focus_near_m=focus, focus_far_m=focus_far, projection='rectilinear', builtin=True)
        lens.label = label or _fov_label(model_fov(m, lens)[0])
    lens.note = f'{how} {basis} Source: {url} (read {VENDOR_CHECKED}).'
    return lens


# KITTI's lens as its cameras were calibrated, not as the paper names it. The paper (Geiger et al. 2013, Sec. II) says
# "Edmund Optics lenses, 4 mm, opening angle ~90°"; the set-up page lists a 4-8 mm varifocal (NT59-917), set by hand.
# The dataset's own calibration (raw data, 2011-09-26, calib_cam_to_cam.txt: K_00..K_03, D_00..D_03 on the 1392 × 512
# images; https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_calib.zip) gives the four units' focal
# lengths as 984.2, 989.5 (grey), 959.8 and 903.8 px (colour): 4.58, 4.60, 4.46 and 4.20 mm on the 4.65 µm pixels, so
# 4.2 to 4.6 mm, with barrel distortion k1 −0.364…−0.373, k2 0.179…0.204, k3 −0.053…−0.072 (tangential terms under
# 0.0025). With that distortion the horizontal field over 1392 px is 82.6° to 91.2°: the paper's "~90°" is the
# horizontal opening angle. A 4 mm distortion-free lens (this entry up to 0.10.0) gave 78.0° and a focal length 5 to
# 13 % short. Each entry is the mean setting of its two cameras and the rounded mean radial curve of the four, written
# as Kannala-Brandt terms (the model every part of Vantage reads), out to the corner of the calibrated image: beyond
# it the calibration says nothing, and the model's image ends there.
KITTI_LENS = {'grey_mm': 4.59, 'colour_mm': 4.33, 'range_mm': (4.20, 4.60), 'radial': (-0.37, 0.19, -0.06),
              'image_px': (1392, 512), 'h_field_deg': (82.6, 91.2)}
_KITTI_CALIB = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_calib.zip'


def _kitti_lens(lid, m: Module, focal, cams) -> Lens:
    """KITTI's lens from the dataset's calibration (KITTI_LENS): the focal length its two cameras of this kind were
    set to (their mean), the four cameras' mean radial curve as Kannala-Brandt terms, the image limited to the
    calibrated field."""
    k = KITTI_LENS['radial']
    w, h = KITTI_LENS['image_px']
    corner = math.hypot(w / 2, h / 2) * m.pixel_um * 1e-3 / focal            # the calibrated image's corner, r/f
    reach = round(math.degrees(float(theta_of_r(corner, 1.0, 'rectilinear', radial=k))), 1)
    kb, err = radial_as_kb(k, math.radians(reach))
    lo, hi = KITTI_LENS['range_mm']
    lens = Lens(id=lid, name='KITTI lens as calibrated (Edmund Optics 4–8 mm)', module_id=m.id, focal_mm=focal,
                f_number=0.0, focus_near_m=0.0, projection='kannala_brandt', kb=kb, max_half_deg=reach, builtin=True)
    hf = model_fov(replace(m, width_px=w, height_px=h), lens)[0]
    lens.label = _fov_label(hf)
    lens.note = (f'KITTI\'s lens as the dataset\'s own calibration gives it (raw data, 2011-09-26, K and D of the four '
                 f'cameras): a 4–8 mm varifocal set by hand, calibrated between {lo:g} and {hi:g} mm; {focal:g} mm is '
                 f'the mean of {cams}. The paper\'s "4 mm" is its nominal short end and its "opening angle ~90°" the '
                 f'horizontal field: this model gives {hf:.1f}° over the 1392 px image (calibrated: '
                 f'{KITTI_LENS["h_field_deg"][0]:g}° to {KITTI_LENS["h_field_deg"][1]:g}°). Barrel distortion: the four '
                 f'cameras\' mean radial terms (k1 {k[0]:g}, k2 {k[1]:g}, k3 {k[2]:g}) as Kannala-Brandt terms, within '
                 f'{err * focal / (m.pixel_um * 1e-3):.2f} px; the image ends {reach:g}° off axis, the corner of the '
                 f'calibrated 1392 × 512 image (the sensor\'s corners beyond it are not calibrated). One car on one '
                 f'day; aperture and focus not stated. Source: {_KITTI_CALIB} (the calibration: the figures the '
                 f'validation check public_rigs.kitti_focal compares with) and '
                 f'https://www.cvlibs.net/publications/Geiger2013IJRR.pdf (the paper, read {VENDOR_CHECKED}).')
    return lens


def _vendor_lenses(M) -> list[Lens]:
    li = 'https://leopardimaging.com/wp-content/uploads/'
    d3 = 'https://www.d3embedded.com/product/'
    li390, li728 = li + 'pdf/LI-IMX390-GMSL2-xxxH_Datasheet.pdf', li + '2025/11/LI-IMX728-GM2B-xxxH-xx-AA_Datasheet.pdf'
    li490 = li + '2025/07/LI-IMX490-GMSL2-xxxH_Datasheet.pdf'
    fuji = 'https://www.fujifilm.com/de/en/business/optical-devices/mvlens/hfxa5m'
    computar = 'https://computarganz.s3.amazonaws.com/Computar+Active+Resources/M0814-MP2+spec.pdf'
    return [
        _vlens('leopard_imx390_060h', '060H', M['leopard_imx390_gmsl2'], sheet=(60.6, 36.1, 74.5), focal=6.0,
               url=li390, basis='Leopard\'s ordering table (aperture not stated).'),
        _vlens('leopard_imx390_120h', '120H', M['leopard_imx390_gmsl2'], sheet=(122.0, 74.0, 148.0), focal=2.8,
               url=li390, basis='Leopard\'s ordering table (aperture not stated).'),
        _vlens('leopard_imx390_200h', '200H fisheye', M['leopard_imx390_gmsl2'], sheet=(200.0, 0.0, 0.0),
               focal=0.95, url=li390, basis='Leopard states only the horizontal FOV and the 0.95 mm EFL (lens '
                                            'E7393E-R8); aperture not stated.', label='fisheye', circle=True),
        _vlens('leopard_imx728_030h', '030H', M['leopard_imx728_gmsl2'], sheet=(30.0, 17.0, 34.4), focal=15.34,
               fno=1.6, url=li728, basis='Leopard\'s lens table.'),
        _vlens('leopard_imx728_070h', '070H', M['leopard_imx728_gmsl2'], sheet=(70.0, 39.3, 80.1), focal=6.6,
               fno=1.6, url=li728, basis='Leopard\'s lens table.'),
        _vlens('leopard_imx728_120h', '120H', M['leopard_imx728_gmsl2'], sheet=(120.0, 65.0, 140.0), focal=4.01,
               fno=1.6, url=li728, basis='Leopard\'s lens table.'),
        _vlens('leopard_imx490_030h', '030H', M['leopard_imx490_gmsl2'], sheet=(30.0, 19.5, 35.5), focal=16.37,
               fno=1.6, url=li490, basis='Leopard\'s lens table (rev 2.1).'),
        _vlens('leopard_imx490_065h', '065H', M['leopard_imx490_gmsl2'], sheet=(65.0, 37.0, 74.0), focal=7.9,
               fno=2.0, url=li490, basis='Leopard\'s lens table (rev 2.1).'),
        _vlens('leopard_imx490_090h', '090H', M['leopard_imx490_gmsl2'], sheet=(90.0, 0.0, 0.0), focal=5.39,
               fno=2.6, url=li490, basis='Leopard\'s lens table (rev 2.1) states the horizontal FOV only.'),
        _vlens('leopard_imx490_120h', '120H', M['leopard_imx490_gmsl2'], sheet=(120.0, 73.2, 0.0), focal=4.49,
               fno=1.6, url=li490,
               basis='Leopard\'s lens table (rev 2.1) also gives 154.9° D, which a lens 120° × 73.2° cannot reach '
                     'on this sensor\'s diagonal (it is likely the image circle\'s): fitted to H and V. The 040H '
                     'lens is left out: its stated FOV and focal length disagree on this sensor.'),
        _vlens('leopard_imx490_160h', '160H', M['leopard_imx490_gmsl2'], sheet=(160.0, 0.0, 0.0), focal=3.0,
               fno=2.8, url=li490, basis='Leopard\'s lens table (rev 2.1) states the horizontal FOV only.'),
        _vlens('sekonix_na1262', 'NA1262 (120°)', M['sekonix_sf3324_101'], sheet=(120.0, 73.0, 146.0), url=_SEKONIX,
               basis='Sekonix\'s lens table (focal length and aperture not stated).'),
        _vlens('sekonix_na6062', 'NA6062 (60°)', M['sekonix_sf3325_101'], sheet=(60.0, 38.0, 70.0), url=_SEKONIX,
               basis='Sekonix\'s lens table (focal length and aperture not stated).'),
        _vlens('d3_imx390_wide', 'Wide', M['d3_imx390_gmsl2'], sheet=(180.0, 101.0, 207.0), focal=1.83, fno=2.3,
               focus=0.14, url=d3 + 'imx390-wide-fov-gmsl2-sealed/', basis='D3\'s product page and datasheet.',
               label='fisheye'),
        _vlens('d3_imx390_medium', 'Medium', M['d3_imx390_gmsl2'], sheet=(98.0, 62.0, 107.0), focal=2.8, fno=2.8,
               focus=0.27, url=d3 + 'imx390-medium-fov-gmsl2-sealed/', basis='D3\'s product page and datasheet.'),
        _vlens('d3_imx390_narrow', 'Narrow', M['d3_imx390_gmsl2'], sheet=(65.0, 37.0, 75.0), focal=5.05, fno=2.6,
               focus=0.97, url=d3 + 'imx390-narrow-fov-gmsl2-sealed/', basis='D3\'s product page and datasheet.'),
        _vlens('d3_imx728_medium', 'Medium', M['d3_imx728_gmsl2'], sheet=(121.0, 67.0, 140.0), focal=3.9, fno=1.6,
               focus=1.2, url=d3 + 'imx728-medium-fov-gmsl2-sealed/', basis='D3\'s product page and datasheet.'),
        _vlens('d3_imx728_narrow', 'Narrow', M['d3_imx728_gmsl2'], sheet=(55.0, 33.0, 62.0), focal=7.8, fno=2.0,
               focus=3.8, url=d3 + 'imx728-narrow-fov-gmsl2-sealed/', basis='D3\'s product page and datasheet.'),
        _vlens('nuscenes_5_5mm', 'nuScenes 5.5 mm', M['basler_aca1600_60gc'], focal=5.5,
               url='https://arxiv.org/abs/2512.02448',
               basis='The front and side lens of nuScenes: 5.5 mm (nuScenes Revisited, Fong et al.); the nuScenes '
                     'paper gives a 70° FOV without its axis. The lens model is not named.'),
        # (the ids keep their "4mm": projects and the reference rig name them)
        _kitti_lens('kitti_4mm', M['flir_fl2_14s3c'], KITTI_LENS['colour_mm'],
                    'the two colour cameras (4.46 and 4.20 mm)'),
        _kitti_lens('kitti_4mm_mono', M['flir_fl2_14s3m'], KITTI_LENS['grey_mm'],
                    'the two greyscale cameras (4.58 and 4.60 mm)'),
        _vlens('computar_m0814_mp2_bfs', 'Computar M0814-MP2 (8 mm)', M['flir_bfs_pge_31s4c'], focal=8.0, fno=1.4,
               focus=0.1, url=computar,
               basis='A 2/3" C-mount lens for this 1/1.8" camera (a suggestion, not the maker\'s kit); Computar states '
                     'its angles for 2/3" and 1/2" sensors only.'),
        _vlens('computar_m0814_mp2_tri032', 'Computar M0814-MP2 (8 mm)', M['lucid_tri032s'], focal=8.0, fno=1.4,
               focus=0.1, url=computar,
               basis='A 2/3" C-mount lens for this 1/1.8" camera (a suggestion, not the maker\'s kit).'),
        _vlens('fujinon_hf6xa_5m_bfs', 'Fujinon HF6XA-5M (6 mm)', M['flir_bfs_u3_51s5c'], focal=6.0, fno=1.9,
               url=fuji,
               basis='A 2/3" C-mount lens (a suggestion, not the maker\'s kit): Fujifilm states 74.7° × 58.1° on a '
                     '2/3" sensor and −2.88 % TV distortion.'),
        _vlens('fujinon_hf6xa_5m_tri054', 'Fujinon HF6XA-5M (6 mm)', M['lucid_tri054s'], focal=6.0, fno=1.9,
               url=fuji,
               basis='A 2/3" C-mount lens covering this 1/1.55" sensor (a suggestion, not the maker\'s kit).'),
    ]


def builtin_module(mid: str) -> Module | None:
    return next((m for m in builtin_modules() if m.id == mid), None)


def builtin_lens(lid: str) -> Lens | None:
    return next((l for l in builtin_lenses() if l.id == lid), None)


def merge_builtins(modules: dict, lenses: dict) -> tuple[dict, dict]:
    """A project's library with every built-in entry it lacks added after its own (a saved entry always wins: the
    user may have edited it). Lets projects saved before a library entry existed offer it."""
    mods = dict(modules)
    for m in builtin_modules():
        saved = mods.setdefault(m.id, m)
        if saved is not m and saved.builtin and not saved.modes and m.modes:
            saved.modes = [replace(x) for x in m.modes]      # a library copy saved before modes existed gains them
    lns = dict(lenses)
    for l in builtin_lenses():
        saved = lns.setdefault(l.id, l)
        if saved is not l and saved.builtin:                # likewise the lens maker and the per-lens weight
            saved.maker = saved.maker or l.maker
            saved.module_weight_g = saved.module_weight_g or l.module_weight_g
    return mods, lns


# ---------------------------------------------------------------- proxies (round 19, core.mast360)
# A proxy is not a product: no maker, no datasheet, every figure assumed and said so in its note. It stands in for a
# class of device the rig may carry (a consumer back-to-back 360 camera on a mast) so that its view and its bulk can
# be studied before a model is chosen. The user edits its figures in the module editor like any other entry.
PROXY360_MODULE = 'proxy360'
PROXY360_LENS = 'proxy360_fisheye'
PROXY360_PX_PER_DEG = 16.0            # about a 5.7K equirectangular video (5760 px / 360°): a typical consumer figure
PROXY360_FIELD_DEG = 200.0            # each lens's circular field (back to back, the two overlap by 20° in all)
PROXY360_SIZE_MM = (46.0, 120.0, 24.0)    # body width × height × thickness (both lenses), assumed
PROXY360_LENS_SHARE_MM = (46.0, 50.0, 12.0)   # one lens's share round its lens (its housing stays inside the body)
PROXY360_MASS_G = 180.0               # the whole camera, assumed; each lens record carries half (counted once)
PROXY_WORD = 'PROXY'                  # every proxy note starts with it


def proxy360_module(px_per_deg: float = PROXY360_PX_PER_DEG, field_deg: float = PROXY360_FIELD_DEG) -> Module:
    """One lens of a consumer back-to-back 360 camera, as a square sensor that holds the lens's image circle."""
    n = int(math.ceil(float(field_deg) * float(px_per_deg) - 1e-9))
    return Module(id=PROXY360_MODULE, name='Consumer 360 camera (proxy)', vendor='', sensor='proxy (no datasheet)',
                  width_px=n, height_px=n, pixel_um=1.0, interface='USB / Wi-Fi', fps=30.0, hw_sync=False,
                  size_mm=PROXY360_LENS_SHARE_MM, weight_g=PROXY360_MASS_G / 2, builtin=True,
                  note=f'{PROXY_WORD}, not a product: one lens of a consumer back-to-back 360 camera, modelled as a '
                       f'{n} px square sensor holding a {field_deg:g}° image circle at {px_per_deg:g} px/deg (the '
                       'pixel pitch of 1 µm is a placeholder that only scales the focal length). Assumed: the body '
                       f'{PROXY360_SIZE_MM[0]:g} × {PROXY360_SIZE_MM[1]:g} × {PROXY360_SIZE_MM[2]:g} mm (width × '
                       f'height × thickness, both lenses), {PROXY360_MASS_G:g} g for the camera (half on each '
                       'lens record), 30 fps, no hardware frame sync. The size here is one lens\'s share of the body '
                       '(half its thickness, 25 mm above and below the lens): the whole body is the 360 mast\'s '
                       '"360 camera body" rig part. Replace them with your camera\'s figures.')


def proxy360_lens(px_per_deg: float = PROXY360_PX_PER_DEG, field_deg: float = PROXY360_FIELD_DEG) -> Lens:
    """The proxy 360 camera's fisheye: equidistant r = f·θ with f = px_per_deg · 180/π pixels, a circular field."""
    f_px = float(px_per_deg) * 180.0 / math.pi
    return Lens(id=PROXY360_LENS, name='360 fisheye (proxy)', label='fisheye', module_id=PROXY360_MODULE,
                focal_mm=f_px * 1e-3, f_number=0.0, focus_near_m=0.0, projection='equidistant',
                sheet_fov=(float(field_deg),) * 3, max_half_deg=float(field_deg) / 2, builtin=True,
                note=f'{PROXY_WORD}: equidistant r = f·θ, f = {f_px:.1f} px ({px_per_deg:g} px/deg), a '
                     f'{field_deg:g}° circular field; two of them back to back, 0.03 m apart, make the camera. Not '
                     'from any datasheet: a typical consumer 360 camera, assumed.')


def is_proxy(entry) -> bool:
    """A proxy library entry (a module or lens that stands for no product)?"""
    return str(getattr(entry, 'note', '') or '').startswith(PROXY_WORD)


def _proxy_library(what) -> list:
    return [proxy360_module()] if what == 'modules' else [proxy360_lens()]
