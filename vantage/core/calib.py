"""Per-unit lens calibration.

Every physical camera differs a little from its lens datasheet: the focal length by a percent or two, the principal
point by tens of pixels. A unit calibration is that camera's own intrinsics, measured from checkerboard images
(Kannala-Brandt, the cv::fisheye model) or read from a calibration file made elsewhere (OpenCV YAML/XML, ROS
camera_info, Kalibr camchain, JSON). It is stored on the camera (Camera.calib) and replaces the library lens wherever
the lens model is used: the analysis, synthetic captures, the installation check, the remap tables and the exports.

Records use OpenCV pixel coordinates (pixel centre at integer i) at the resolution the calibration was made at;
unit_lens() converts them to the sensor's own coordinates (pixel centre at i + 0.5, full sensor resolution).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .cache import ResultCache
from .lens import Intrinsics, Lens, Module, resolve

SCHEMA = 'vantage.unit_calib/1'
KEYS = ('width', 'height', 'fx', 'fy', 'cx', 'cy', 'k')
MAX_CALIB_FILE = 32 << 20              # bytes: a calibration file is a few kB (a stitcher project a few hundred)
_cache = ResultCache(256, 'unit lenses')


# ---------------------------------------------------------------- records
def make_record(width, height, fx, fy, cx, cy, k, rms_px=0.0, serial='', source='', views=0, date=None,
                temp_c=None, unit_id=None) -> dict:
    """temp_c: the camera's temperature while the calibration images were taken (°C), stored only when given (the
    thermal curves, core.thermal_intrinsics, fit records taken at several temperatures). unit_id: the unit id on the
    camera's printed label (core.camera_labels; every STURDeCAM31 reports the same placeholder serial, so the label
    ties a calibration to a unit), stored only when given."""
    k = [float(x) for x in list(k)[:4]]
    rec = {'model': 'kannala_brandt', 'width': int(width), 'height': int(height), 'fx': float(fx), 'fy': float(fy),
           'cx': float(cx), 'cy': float(cy), 'k': k + [0.0] * (4 - len(k)), 'rms_px': float(rms_px),
           'serial': str(serial or ''), 'source': str(source or ''), 'views': int(views),
           'date': date or time.strftime('%Y-%m-%d')}
    t = _temp(temp_c)
    if t is not None:
        rec['temp_c'] = t
    u = clean_unit_id(unit_id)
    if u:
        rec['unit_id'] = u
    return rec


UNIT_ID_MAX = 24


def clean_unit_id(v) -> str:
    """A label's unit id as stored: printable, no spaces at the ends, at most UNIT_ID_MAX characters ('' for none)."""
    if v is None:
        return ''
    s = ''.join(ch for ch in str(v) if ch.isprintable()).strip()
    return s[:UNIT_ID_MAX]


# a calibration file's temperature field, by the names calibration tools and camera metadata use
TEMP_KEYS = ('temp_c', 'temperature_c', 'temperature', 'sensor_temp_c', 'sensor_temperature', 'calibration_temp_c')


def _temp(v) -> float | None:
    """A temperature in °C, or None when v is not a finite number in −100 … 300 °C."""
    try:
        t = float(v)
    except (TypeError, ValueError):
        return None
    return t if math.isfinite(t) and -100.0 <= t <= 300.0 else None


def temperature_of(d) -> float | None:
    """The temperature (°C) a mapping states under one of TEMP_KEYS, or None."""
    if not isinstance(d, dict):
        return None
    for k in TEMP_KEYS:
        if k in d:
            t = _temp(d[k])
            if t is not None:
                return t
    return None


def clean_record(rec: dict) -> dict:
    """A record with only the stored keys (drops import hints such as 'hint' and 'file'). 'temp_c' and a fitted
    'thermal' curve (core.thermal_intrinsics) are kept when present."""
    keep = ('model', 'width', 'height', 'fx', 'fy', 'cx', 'cy', 'k', 'rms_px', 'serial', 'source', 'views', 'date',
            'temp_c', 'thermal', 'unit_id')
    return {k: rec[k] for k in keep if k in rec}


def _finite(v, default: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def record_numbers_ok(rec) -> bool:
    """Whether a record's numbers can make a lens: width, height, fx and fy positive and finite, cx and cy finite,
    k at least four finite numbers (a record from a damaged or hand-edited file may hold anything)."""
    try:
        nums = [float(rec[k]) for k in ('width', 'height', 'fx', 'fy', 'cx', 'cy')]
        k = [float(x) for x in rec['k'][:4]]
    except (KeyError, TypeError, ValueError, IndexError):
        return False
    return len(k) == 4 and all(math.isfinite(v) for v in nums + k) and min(nums[:4]) > 0


def unit_lens(base: Lens, module: Module, rec: dict) -> Lens:
    """The library lens with a unit calibration applied, at the module's full resolution. A record whose numbers
    cannot make a lens (record_numbers_ok) leaves the library lens, as one that fits neither the camera's mode nor its
    full frame does; calib.problems says why."""
    if not isinstance(rec, dict) or not record_numbers_ok(rec):
        return base
    key = (base.id, base.name, base.focal_mm, base.max_half_deg, tuple(base.sheet_fov), base.f_number, base.focus_near_m,
           base.focus_far_m, module.width_px, module.height_px, module.pixel_um, tuple(getattr(module, 'window', ())),
           json.dumps(rec, sort_keys=True))
    hit = _cache.get(key)
    if hit is not None:
        return hit
    from .sensor_modes import RecordSizeError, record_on_full_frame
    try:            # on the full frame (a record made in the camera's crop mode goes through its window)
        fx, fy, cx, cy, W, H, pm = record_on_full_frame(rec, module)
    except RecordSizeError:
        return base                                   # fits neither the mode nor the full frame: sensor_modes.issues
    tag = rec.get('serial') or 'unit'
    lens = replace(base, name=f'{base.name} · {tag}', label='unit', focal_mm=fx * pm, projection='kannala_brandt',
                   kb=tuple(float(x) for x in rec['k'][:4]), pp_offset_px=(cx - W / 2, cy - H / 2),
                   aspect=fy / fx, measured=[], fit_rms_px=_finite(rec.get('rms_px'), 0.0), builtin=False)
    _cache.put(key, lens)
    return lens


def nominal_record(module: Module, lens: Lens) -> dict:
    """The library lens expressed as a record (sensor resolution, OpenCV pixel coordinates)."""
    from .exporters import kb_coefficients
    intr = resolve(module, lens)
    k, _ = kb_coefficients(intr)
    return make_record(intr.width, intr.height, intr.f_px, intr.f_px * intr.aspect, intr.cx - 0.5, intr.cy - 0.5, k,
                       source='library', date='')


def problems(rec: dict, module: Module, base: Lens | None = None) -> list[str]:
    """Reasons a record does not fit this camera (empty when it looks right)."""
    out = []
    missing = [k for k in KEYS if k not in rec]
    if missing:
        return [f'missing {", ".join(missing)}']
    if not record_numbers_ok(rec):
        return ['resolution and focal length must be positive numbers, the centre and k1–k4 finite ones']
    w, h = float(rec['width']), float(rec['height'])
    if w <= 0 or h <= 0 or rec['fx'] <= 0 or rec['fy'] <= 0:
        return ['resolution and focal length must be positive']
    from . import sensor_modes as SM
    why = SM.fit_message(rec, module)                 # a crop mode: the record must fit it or the full frame
    if why:
        return [why]
    rec = SM.recast(rec, module)
    w, h = float(rec['width']), float(rec['height'])
    if abs(w / h - module.width_px / module.height_px) > 0.005 * module.width_px / module.height_px:
        out.append(f'{int(w)} × {int(h)} does not have the {module.width_px} × {module.height_px} sensor\'s aspect '
                   '(a cropped or binned mode?)')
    if abs(rec['fy'] / rec['fx'] - 1) > 0.03:
        out.append(f'fy/fx = {rec["fy"] / rec["fx"]:.3f}; expected square pixels')
    s = module.width_px / w
    off = math.hypot((rec['cx'] + 0.5) * s - module.width_px / 2, (rec['cy'] + 0.5) * module.height_px / h - module.height_px / 2)
    if off > 0.08 * module.width_px:
        out.append(f'principal point is {off:.0f} px from the sensor centre')
    if base is not None:
        f_nom = resolve(module, base).f_px
        f_rec = rec['fx'] * s
        if abs(f_rec / f_nom - 1) > 0.12:
            out.append(f'focal length {f_rec:.0f} px is {100 * (f_rec / f_nom - 1):+.0f} % from {base.name} ({f_nom:.0f} px)')
    return out


def fatal_problems(rec: dict, module: Module) -> list[str]:
    """The problems that make a record unusable for this camera (as opposed to ones worth a look)."""
    out = [m for m in problems(rec, module) if m.startswith(('missing', 'resolution and')) or 'aspect' in m
           or 'fits neither' in m]
    return out


def model_difference(a: Intrinsics, b: Intrinsics, n: int = 48, max_theta: float | None = None) -> dict:
    """How far apart two lens models put the same ray, over b's image: max / rms pixels and max degrees.
    Rays are taken from b (the measured unit) and projected with a (e.g. the nominal lens); max_theta (radians)
    limits the comparison to the field a calibration covered."""
    us = (np.arange(n) + 0.5) / n * b.width
    vs = (np.arange(n) + 0.5) / n * b.height
    U, V = np.meshgrid(us, vs)
    d, th = b.unproject(U.ravel(), V.ravel())
    keep = th <= min(b.max_theta, math.radians(89.5) if b.projection == 'rectilinear' else b.max_theta,
                     max_theta if max_theta else math.inf)
    d, U, V = d[keep], U.ravel()[keep], V.ravel()[keep]
    if not len(d):
        return {'max_px': 0.0, 'rms_px': 0.0, 'max_deg': 0.0, 'centre_px': 0.0}
    ua, va, _, _ = a.project_dirs(d)
    e = np.hypot(ua - U, va - V)
    da, _ = a.unproject(U, V)
    ang = np.degrees(np.arccos(np.clip(np.sum(da * d, axis=1), -1, 1)))
    centre = np.hypot(a.cx - b.cx, a.cy - b.cy)
    return {'max_px': float(e.max()), 'rms_px': float(np.sqrt(np.mean(e ** 2))), 'max_deg': float(ang.max()),
            'centre_px': float(centre)}


def compare_rows(module: Module, base: Lens, rec: dict) -> list[tuple]:
    """[(parameter, nominal, unit, difference text)] for display."""
    nom = nominal_record(module, base)
    from .sensor_modes import recast
    rec = recast(rec, module)                         # (a crop mode's camera: the record in its own image)
    s = module.width_px / rec['width']
    u = dict(rec, fx=rec['fx'] * s, fy=rec['fy'] * module.height_px / rec['height'],
             cx=(rec['cx'] + 0.5) * s - 0.5, cy=(rec['cy'] + 0.5) * module.height_px / rec['height'] - 0.5)
    rows = []
    for k, lab, dp in (('fx', 'fx px', 2), ('fy', 'fy px', 2), ('cx', 'cx px', 2), ('cy', 'cy px', 2)):
        d = u[k] - nom[k]
        extra = f' ({100 * d / nom[k]:+.2f} %)' if k in ('fx', 'fy') else ''
        rows.append((lab, f'{nom[k]:.{dp}f}', f'{u[k]:.{dp}f}', f'{d:+.{dp}f}{extra}'))
    for i in range(4):
        rows.append((f'k{i + 1}', f'{nom["k"][i]:+.5f}', f'{u["k"][i]:+.5f}', f'{u["k"][i] - nom["k"][i]:+.5f}'))
    return rows


# ---------------------------------------------------------------- board detection
def board_points(pattern, square_mm) -> np.ndarray:
    """(N, 3) board-frame coordinates (metres) of the inner corners, row-major, pattern = (columns, rows)."""
    cols, rows = pattern
    sq = square_mm / 1000.0
    X, Y = np.meshgrid(np.arange(cols) * sq, np.arange(rows) * sq)
    return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)


def _gray(img):
    import cv2
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def _sb(gray, pattern, exhaustive=False):
    import cv2
    from .install import find_sb      # repeatable: the same corners whatever ran before
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY | (cv2.CALIB_CB_EXHAUSTIVE if exhaustive else 0)
    ok, c = find_sb(gray, pattern, flags)
    return c.reshape(-1, 2).astype(np.float64) if ok else None


# The board pre-check: a cheap test that a frame can hold a chessboard at all, so a frame with none is turned away
# in tens of milliseconds instead of running the detector's searches (seconds to minutes on an empty, noisy frame).
# It looks for the board's inner corners as saddle points of the image (Hessian determinant < 0) on an image pyramid
# and keeps those that (1) stand above the noise, (2) have some contrast (the saddle's response over that of an ideal
# sharp corner per grey level of local mean brightness, so independent of exposure and gain: a sharp black-on-white
# print gives 0.8–1.8; blur, haze and flare lower it), (3) have two nearby saddles of the opposite polarity (dark and
# bright squares swapped, as at the next corner along an edge) in two different directions, and (4) form, linked to
# such neighbours, one connected two-dimensional group. A frame passes when some pyramid level has a group of at
# least PRE_FRAC of the board's inner corners. The thresholds are heuristics chosen to keep the boards the detectors
# find (rendered lens and lidar boards through the library lenses and the sample's cameras: distance, tilt, fisheye
# edge, blur, noise, exposure, gamma, haze, clipping; of 419 found, one blurred by ~0.4 of a square was turned away)
# with margin, which lets many cluttered board-free scenes through; for those the groups' places at least narrow the
# searches: a rectified view that holds no group's worth of corners is skipped (board_groups, groups_in_view). The
# measurements are summarised in tests/test_board_reject.py.
PRE_SIGMA = 1.0          # px at each pyramid level: the derivative scale
PRE_NOISE_K = 8.0        # a saddle's response must exceed this many robust σ of the image's mixed derivative
PRE_CONTRAST = 0.15      # minimum contrast (2)
PRE_FRAC = 0.5           # the group must hold this share of the board's inner corners
PRE_MAX_SIDE = 2000      # px: larger frames are looked at downscaled to this
_pre_unit: dict = {}


def _pre_derivs(f, sigma):
    import cv2
    b = cv2.GaussianBlur(f, (0, 0), sigma)
    return (cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3),
            cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3))


def _pre_unit_response(sigma) -> float:
    """Saddle response per grey level of step at the centre of an ideal, sharp chessboard corner."""
    if sigma not in _pre_unit:
        n = 64
        y, x = np.mgrid[0:n, 0:n] + 0.5 - n / 2
        f = (np.sign(x) * np.sign(y) * 50 + 100).astype(np.float32)
        a, c, b = _pre_derivs(f, sigma)
        _pre_unit[sigma] = float(np.sqrt(np.maximum(b * b - a * c, 0)).max()) / 100.0
    return _pre_unit[sigma]


def _lattice_group(f, contrast=PRE_CONTRAST, sigma=PRE_SIGMA, k=10, near=2.0, sep_deg=25.0, d_min=3.0,
                   min_group=6, spread=0.5, groups=None) -> int:
    """Size of the largest two-dimensional group of chessboard-like saddle points in one pyramid level f (float32
    grey); 0 when there is none. groups: a list that receives every such group's points (n, 2), level pixels."""
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    a, c, b = _pre_derivs(f, sigma)
    r = np.sqrt(np.maximum(b * b - a * c, 0))
    noise = float(np.median(np.abs(b))) * 1.4826 + 1e-6
    ys, xs = np.nonzero((r >= cv2.dilate(r, np.ones((5, 5), np.uint8))) & (r > PRE_NOISE_K * noise))
    if len(xs) < min_group:
        return 0
    mu = cv2.GaussianBlur(f, (0, 0), 3.0)[ys, xs]
    keep = r[ys, xs] / _pre_unit_response(sigma) / np.maximum(mu, 4.0) >= contrast
    xs, ys = xs[keep], ys[keep]
    n = len(xs)
    if n < min_group:
        return 0
    A, B, C = (m[ys, xs].astype(np.float64) for m in (a, b, c))
    phi = 0.5 * np.arctan2(2 * B, A - C)                     # each saddle's direction of positive curvature
    xy = np.c_[xs, ys].astype(np.float64)
    d, idx = cKDTree(xy).query(xy, k=min(k + 1, n))
    d, idx = d[:, 1:], idx[:, 1:]
    v = xy[idx] - xy[:, None]
    ang = np.arctan2(v[..., 1], v[..., 0])
    cp, sp = np.cos(phi), np.sin(phi)
    # opposite polarity: the neighbour's curvature along this saddle's positive direction is negative
    ok = (A[idx] * (cp * cp)[:, None] + 2 * B[idx] * (cp * sp)[:, None] + C[idx] * (sp * sp)[:, None] < 0) & \
        (d >= d_min)
    dn = np.min(np.where(ok, d, np.inf), 1)
    ok &= d <= near * dn[:, None]
    rows = np.arange(n)
    a0 = ang[rows, np.argmin(np.where(ok, d, np.inf), 1)]
    other = ok & (np.abs((ang - a0[:, None] + math.pi / 2) % math.pi - math.pi / 2) >= math.radians(sep_deg))
    good = ok.any(1) & other.any(1)
    link = ok & good[:, None] & good[idx]
    ii, kk = np.nonzero(link)
    if len(ii) < min_group:
        return 0
    _, lab = connected_components(coo_matrix((np.ones(len(ii)), (ii, idx[ii, kk])), shape=(n, n)), directed=False)
    lab = np.where(good, lab, -1)
    sizes = np.bincount(lab[lab >= 0])
    best = 0
    for g in np.nonzero(sizes >= min_group)[0]:
        if sizes[g] <= best and groups is None:
            continue
        P = xy[lab == g]
        step = float(np.median(d[ii, kk][lab[ii] == g]))
        minor = math.sqrt(max(float(np.linalg.eigvalsh(np.cov((P - P.mean(0)).T))[0]), 0.0))
        if minor >= spread * step:                           # two-dimensional, not a chain along one edge
            best = max(best, len(P))
            if groups is not None:
                groups.append(P)
    return best


def board_lattice(img, need: int | None = None, max_side=PRE_MAX_SIDE, groups=None) -> int:
    """Largest group of chessboard-like corners in the image over its pyramid levels (see PRE_*), coarse levels
    first; with need given, stops at the first level that reaches it, unless groups (a list) is given: it then
    receives every group of at least need points, as OpenCV pixel coordinates of img (n, 2)."""
    import cv2
    g = _gray(img)
    h, w = g.shape[:2]
    if min(h, w) < 48:
        return 0
    f = g.astype(np.float32)
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        f = cv2.resize(f, (max(int(round(w * s)), 1), max(int(round(h * s)), 1)), interpolation=cv2.INTER_AREA)
    levels = [f]
    while min(levels[-1].shape) >= 96:
        p = levels[-1]
        levels.append(cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2), interpolation=cv2.INTER_AREA))
    best = 0
    for f in reversed(levels):
        if min(f.shape) < 48:
            continue
        found = [] if groups is not None else None
        best = max(best, _lattice_group(f, groups=found))
        if found:
            k = np.array([w / f.shape[1], h / f.shape[0]])
            groups += [(P + 0.5) * k - 0.5 for P in found if len(P) >= (need or 0)]
        elif need is not None and best >= need:
            break
    return best


def board_groups(img, pattern) -> list:
    """The image's groups of chessboard-like corners large enough for a board of pattern = (columns, rows): a list of
    (n, 2) OpenCV pixel coordinates, empty when board_possible is False. A board the detector finds anywhere lies
    round one of them."""
    cols, rows = pattern
    out = []
    board_lattice(img, int(math.ceil(PRE_FRAC * cols * rows)), groups=out)
    return out


def groups_in_view(rays, Rv, tan_half, pattern) -> bool:
    """Whether a virtual pinhole view (axes Rv, columns in the optical frame; half-width tan_half) holds at least
    half of a board's worth (PRE_FRAC × corners / 2) of the points of one group (rays: list of (n, 3) unit rays)."""
    need = 0.5 * PRE_FRAC * pattern[0] * pattern[1]
    for r in rays:
        loc = r @ Rv
        z = np.maximum(loc[:, 2], 1e-9)
        inside = (loc[:, 2] > 0) & (np.abs(loc[:, 0] / z) <= tan_half) & (np.abs(loc[:, 1] / z) <= tan_half)
        if inside.sum() >= need:
            return True
    return False


def group_rays(groups, intr: Intrinsics, sx, sy) -> list:
    """board_groups' points (pixels of an image scaled sx, sy from the sensor) as unit rays in the optical frame."""
    out = []
    for P in groups:
        d, _ = intr.unproject((P[:, 0] + 0.5) / sx, (P[:, 1] + 0.5) / sy)
        d = np.asarray(d, np.float64)
        ok = np.all(np.isfinite(d), axis=1)
        out.append(d[ok] / np.linalg.norm(d[ok], axis=1, keepdims=True))
    return out


def board_possible(img, pattern) -> bool:
    """False when the image cannot hold a chessboard of pattern = (columns, rows) inner corners: the pre-check run
    before the detector's searches. It never decides where the board is; when it passes the detector runs as before."""
    cols, rows = pattern
    need = int(math.ceil(PRE_FRAC * cols * rows))
    return board_lattice(img, need) >= need


def _view_dirs():
    """Directions of the virtual pinhole views tried when the board is not found in the raw fisheye image."""
    out = [(0.0, 0.0)]
    for off in (38.0, 66.0):
        for az in range(0, 360, 45):
            out.append((off, float(az)))
    return out


def find_board(img, pattern, intr: Intrinsics | None = None) -> np.ndarray | None:
    """Inner corners (N, 2) of a chessboard in a camera image, in OpenCV pixel coordinates of that image; None when
    not found. pattern = (columns, rows) of inner corners. With the lens model (intr) given, a board the raw fisheye
    image distorts too much is looked for in rectified pinhole views and its corners mapped back exactly. A frame the
    pre-check (board_possible) finds no chessboard-like corners in is turned away first."""
    import cv2
    from .install import _virtual_basis
    g = _gray(img)
    if not board_possible(g, pattern):
        return None
    c = _sb(g, pattern)
    if c is not None:
        return c
    if intr is None:
        return _sb(g, pattern, exhaustive=True)
    h, w = g.shape
    sx, sy = w / intr.width, h / intr.height
    n = 900
    half = math.radians(48)
    f = (n / 2) / math.tan(half)
    rays = group_rays(board_groups(g, pattern), intr, sx, sy)
    for off, az in _view_dirs():
        t, a = math.radians(off), math.radians(az)
        z = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
        Rv = _virtual_basis(z)
        if not groups_in_view(rays, Rv, math.tan(half), pattern):     # no board-like corners in this view
            continue
        xs = (np.arange(n) + 0.5 - n / 2) / f
        X, Y = np.meshgrid(xs, xs)
        rv = np.stack([X, Y, np.ones_like(X)], -1).reshape(-1, 3)
        ro = rv @ Rv.T
        u, v, th, ok = intr.project_dirs(ro)
        mx = np.where(ok, u * sx - 0.5, -1).reshape(n, n).astype(np.float32)
        my = np.where(ok, v * sy - 0.5, -1).reshape(n, n).astype(np.float32)
        patch = cv2.remap(g, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if not board_possible(patch, pattern):
            continue
        det = _sb(patch, pattern)
        if det is None:
            continue
        rv = np.c_[(det - n / 2 + 0.5) / f, np.ones(len(det))]
        ro = rv @ Rv.T
        u, v, _, okd = intr.project_dirs(ro)
        if not okd.all():
            continue
        return np.stack([u * sx - 0.5, v * sy - 0.5], -1)
    return None


# ---------------------------------------------------------------- ChArUco boards
# A ChArUco board is a chessboard with an ArUco marker in each white square: every inner corner carries its own id, so
# a board cut off by the image border still gives its corners (and their place on the board). That is what reaches the
# image corners of a fisheye, where the distortion is strongest and a whole chessboard never fits. The dictionary and
# the layout are fixed (recorded in the spec): OpenCV's DICT_5X5_1000 and its current (not legacy) layout, the square at
# the board's top-left corner black. Corner id i sits at column i % (squares_x − 1), row i // (squares_x − 1) of the
# inner corners, (column + 1, row + 1) squares from the board's top-left edge (board frame: x right, y down, metres).
CHARUCO_DICT = 'DICT_5X5_1000'
CHARUCO_MARKER_RATIO = 0.75            # marker side over square side (room for the white border around the marker)
CHARUCO_MIN_CORNERS = 8                # a view with fewer corners (or all on one line) is not used
CHARUCO_REFINE = 0.11                  # corner refinement half-window over the square (inside the markers' border)


@dataclass(frozen=True)
class CharucoSpec:
    """A ChArUco board: squares across and down, the square and marker sides in mm, the ArUco dictionary."""
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float = 0.0             # 0: CHARUCO_MARKER_RATIO of the square
    dictionary: str = CHARUCO_DICT
    legacy: bool = False               # OpenCV's pre-4.6 layout (boards with an even number of rows differ)

    def __post_init__(self):
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError('a ChArUco board needs at least 3 × 3 squares')
        if not (self.square_mm > 0 and math.isfinite(self.square_mm)):
            raise ValueError('the square size must be a positive number of mm')
        if self.marker_mm <= 0:
            object.__setattr__(self, 'marker_mm', CHARUCO_MARKER_RATIO * float(self.square_mm))
        if self.marker_mm >= self.square_mm:
            raise ValueError('the marker must be smaller than the square')
        if self.dictionary not in _ARUCO_DICTS:
            raise ValueError(f'unknown ArUco dictionary {self.dictionary!r}: {", ".join(_ARUCO_DICTS)}')
        n = (self.squares_x * self.squares_y) // 2
        if n > _ARUCO_DICTS[self.dictionary]:
            raise ValueError(f'{self.squares_x} × {self.squares_y} squares need {n} markers; {self.dictionary} has '
                             f'{_ARUCO_DICTS[self.dictionary]}')

    @property
    def inner(self) -> tuple:
        """(columns, rows) of inner corners."""
        return self.squares_x - 1, self.squares_y - 1

    @property
    def n_corners(self) -> int:
        return (self.squares_x - 1) * (self.squares_y - 1)

    def object_points(self, ids=None) -> np.ndarray:
        """(n, 3) board-frame coordinates (metres) of the inner corners with these ids (all, in id order, by default)."""
        cols = self.squares_x - 1
        ids = np.arange(self.n_corners) if ids is None else np.asarray(ids, int).ravel()
        sq = self.square_mm / 1000.0
        return np.stack([(ids % cols + 1) * sq, (ids // cols + 1) * sq, np.zeros(len(ids))], 1)

    def size_mm(self) -> tuple:
        return self.squares_x * self.square_mm, self.squares_y * self.square_mm

    def to_dict(self) -> dict:
        return {'type': 'charuco', 'squares_x': int(self.squares_x), 'squares_y': int(self.squares_y),
                'square_mm': float(self.square_mm), 'marker_mm': float(self.marker_mm), 'dictionary': self.dictionary,
                'legacy': bool(self.legacy)}

    @staticmethod
    def from_dict(d: dict) -> 'CharucoSpec':
        """A spec from to_dict's mapping (ValueError on a bad one: a file a user gives is untrusted)."""
        if not isinstance(d, dict):
            raise ValueError('a ChArUco spec is a mapping')
        try:
            return CharucoSpec(int(d['squares_x']), int(d['squares_y']), float(d['square_mm']),
                               float(d.get('marker_mm', 0.0) or 0.0), str(d.get('dictionary', CHARUCO_DICT)),
                               bool(d.get('legacy', False)))
        except (KeyError, TypeError) as e:
            raise ValueError(f'ChArUco spec: {e}') from None

    def text(self) -> str:
        return (f'ChArUco {self.squares_x} × {self.squares_y} squares of {self.square_mm:.3f} mm, markers '
                f'{self.marker_mm:.3f} mm, {self.dictionary}')

    def board(self):
        """The OpenCV CharucoBoard (sides in metres)."""
        import cv2
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        b = cv2.aruco.CharucoBoard((int(self.squares_x), int(self.squares_y)), self.square_mm / 1000.0,
                                   self.marker_mm / 1000.0, d)
        b.setLegacyPattern(bool(self.legacy))
        return b

    def image(self, square_px: int, margin_px: int = 0) -> np.ndarray:
        """The board as a grey uint8 image, every square exactly square_px pixels (whole pixels: the edges of the
        squares fall between pixels), with a white margin of margin_px."""
        sq = int(square_px)
        if sq < 1:
            raise ValueError('square_px must be at least 1')
        w, h = self.squares_x * sq, self.squares_y * sq
        if w * h > 80_000_000:
            raise ValueError(f'a {w} × {h} board image is too large')
        img = self.board().generateImage((w, h), marginSize=0, borderBits=1)
        if margin_px:
            img = np.pad(img, int(margin_px), constant_values=255)
        return img


# the dictionaries a spec may name, with their marker counts
_ARUCO_DICTS = {'DICT_4X4_250': 250, 'DICT_4X4_1000': 1000, 'DICT_5X5_250': 250, 'DICT_5X5_1000': 1000,
                'DICT_6X6_250': 250, 'DICT_6X6_1000': 1000, 'DICT_APRILTAG_36h11': 587}


def is_charuco(pattern) -> bool:
    return isinstance(pattern, CharucoSpec)


def parse_board(text: str, square_mm: float, marker_mm: float = 0.0):
    """A board from its short text: 'COLSxROWS' (a chessboard's inner corners) -> (cols, rows); 'charuco:SXxSY'
    (squares across and down) or 'charuco:SXxSY:DICT' -> CharucoSpec with the square (and marker) side in mm.
    ValueError with the accepted forms otherwise."""
    t = str(text or '').strip().lower()
    try:
        if t.startswith('charuco:'):
            parts = t.split(':')
            sx, sy = (int(x) for x in parts[1].split('x'))
            d = parts[2].upper() if len(parts) > 2 and parts[2] else CHARUCO_DICT
            d = next((k for k in _ARUCO_DICTS if k.upper() == d or k.upper() == f'DICT_{d}'), d)
            return CharucoSpec(sx, sy, float(square_mm), float(marker_mm or 0.0), d)
        cols, rows = (int(x) for x in t.split('x'))
        if cols < 3 or rows < 3:
            raise ValueError
        return cols, rows
    except (ValueError, IndexError):
        raise ValueError(f'board {text!r}: give a chessboard\'s inner corners as COLSxROWS (e.g. 9x6) or a ChArUco '
                         f'board\'s squares as charuco:SXxSY (e.g. charuco:12x9, dictionary {CHARUCO_DICT})') from None


def board_to_dict(pattern, square_mm: float) -> dict:
    """A board (chessboard pattern or CharucoSpec) as JSON."""
    if is_charuco(pattern):
        return pattern.to_dict()
    return {'type': 'chessboard', 'inner_corners': [int(pattern[0]), int(pattern[1])], 'square_mm': float(square_mm)}


def _charuco_detector(spec: CharucoSpec):
    import cv2
    cp = cv2.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    dp = cv2.aruco.DetectorParameters()
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE    # the ChArUco corners get their own sub-pixel step
    return cv2.aruco.CharucoDetector(spec.board(), cp, dp)


def _charuco_raw(gray, spec: CharucoSpec):
    det = _charuco_detector(spec)
    cc, ci, _, _ = det.detectBoard(gray)
    if ci is None or cc is None or not len(ci):
        return np.zeros((0, 2)), np.zeros(0, int)
    c, ids = _refine_saddles(gray, cc.reshape(-1, 2).astype(np.float64), ci.ravel().astype(int))
    return c, ids


def _refine_saddles(gray, corners, ids):
    """The corners refined on the image's own saddle points (cv2.cornerSubPix, OpenCV pixel coordinates), each with a
    half-window of CHARUCO_REFINE of its distance to the nearest other corner (about a square). OpenCV 4.13's ChArUco
    detector returns its corners half a pixel off (+0.5 in x and y, measured on sharp and blurred rendered boards; cornerSubPix on the same
    images agrees with the true corner to 0.01 px), so its own refinement is not used as it stands. The window stays
    inside the white border round the markers (an eighth of the square at CHARUCO_MARKER_RATIO), so a marker's edges
    do not pull the corner. A corner the refinement moves by more than half its window is dropped (no saddle there:
    glare, a marker edge)."""
    import cv2
    if len(corners) < 2:
        return corners, ids
    d = np.linalg.norm(corners[:, None] - corners[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    half = np.clip(np.round(d.min(1) * CHARUCO_REFINE), 2, 10).astype(int)
    out = corners.copy()
    keep = np.ones(len(corners), bool)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 60, 1e-3)
    g = gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)
    for hw in np.unique(half):
        sel = np.nonzero(half == hw)[0]
        pts = corners[sel].astype(np.float32).reshape(-1, 1, 2)
        ref = cv2.cornerSubPix(g, pts.copy(), (int(hw), int(hw)), (-1, -1), crit).reshape(-1, 2)
        out[sel] = ref
        keep[sel] = np.linalg.norm(ref - corners[sel], axis=1) <= 0.5 * hw + 0.6
    return out[keep], ids[keep]


def _spread_ok(corners, ids, spec: CharucoSpec, min_corners) -> bool:
    """At least min_corners corners, not all on one row or one column of the board."""
    if len(ids) < min_corners:
        return False
    cols = spec.squares_x - 1
    return len(np.unique(ids % cols)) >= 2 and len(np.unique(ids // cols)) >= 2


def find_charuco(img, spec: CharucoSpec, intr: Intrinsics | None = None,
                 min_corners: int = CHARUCO_MIN_CORNERS) -> tuple | None:
    """The inner corners of a ChArUco board in a camera image, whole or partly outside the image: (corners (n, 2) in
    OpenCV pixel coordinates of that image, ids (n,) ascending), or None when fewer than min_corners (or only one
    row or column of them) are found. Works on raw fisheye images (each marker is small enough to look square); with
    the lens model (intr) given, rectified pinhole views through it add corners the raw search missed where the
    distortion is strongest, mapped back exactly."""
    g = np.ascontiguousarray(_gray(img))
    corners, ids = _charuco_raw(g, spec)
    if intr is not None and len(ids) < spec.n_corners:
        corners, ids = _charuco_rectified(g, spec, intr, corners, ids)
    if not _spread_ok(corners, ids, spec, min_corners):
        return None
    o = np.argsort(ids)
    return corners[o], ids[o]


def _charuco_rectified(g, spec, intr, corners, ids):
    """Add corners found in rectified views towards the image's edges and corners (where the raw search loses markers)
    to those of the raw image; a corner found in both keeps the raw image's position."""
    import cv2
    from .install import _virtual_basis
    h, w = g.shape
    sx, sy = w / intr.width, h / intr.height
    n = 900
    half = math.radians(40)
    f = (n / 2) / math.tan(half)
    have = {int(i): c for c, i in zip(corners, ids)}
    xs = (np.arange(n) + 0.5 - n / 2) / f
    X, Y = np.meshgrid(xs, xs)
    rv0 = np.stack([X, Y, np.ones_like(X)], -1).reshape(-1, 3)
    lim = intr.max_theta
    for off, az in _view_dirs()[1:]:
        if math.radians(off) > lim:
            continue
        t, a = math.radians(off), math.radians(az)
        z = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
        Rv = _virtual_basis(z)
        u, v, _, ok = intr.project_dirs(rv0 @ Rv.T)
        mx = np.where(ok, u * sx - 0.5, -1).reshape(n, n).astype(np.float32)
        my = np.where(ok, v * sy - 0.5, -1).reshape(n, n).astype(np.float32)
        patch = cv2.remap(g, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        pc, pi = _charuco_raw(patch, spec)
        new = [k for k, i in enumerate(pi) if int(i) not in have]
        if not new:
            continue
        rv = np.c_[(pc[new] - n / 2 + 0.5) / f, np.ones(len(new))]
        u, v, _, okd = intr.project_dirs(rv @ Rv.T)
        for k, uu, vv, o in zip(new, u, v, okd):
            if o:
                have[int(pi[k])] = np.array([uu * sx - 0.5, vv * sy - 0.5])
    if not have:
        return corners, ids
    keys = sorted(have)
    return np.array([have[k] for k in keys], float), np.array(keys, int)


def detect_board(img, pattern, intr: Intrinsics | None = None) -> tuple | None:
    """One detector for both boards: (corners (n, 2) OpenCV pixels of img, ids (n,)) or None. A chessboard's ids are
    0..n−1 in board_points' order (the whole board or nothing); a ChArUco board's the corners found."""
    if is_charuco(pattern):
        return find_charuco(img, pattern, intr)
    c = find_board(img, pattern, intr)
    return None if c is None else (c, np.arange(len(c)))


def frames_from_video(path: str, every_s: float = 1.0, max_frames: int = 120, start_s: float = 0.0) -> list:
    """[(name, RGB frame)] from a video file: one frame every every_s seconds (at the file's own frame rate; every
    30th frame when it states none), at most max_frames. Names carry the time ('t0012.0s'). ValueError when the file
    does not open."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f'cannot open the video {os.path.basename(path)}')
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and 1 <= fps <= 1000 else 30.0
        step = max(1, int(round(every_s * fps)))
        first = int(round(max(0.0, start_s) * fps))
        out, i = [], 0
        while len(out) < max_frames:
            ok = cap.grab()
            if not ok:
                break
            if i >= first and (i - first) % step == 0:
                ok, f = cap.retrieve()
                if ok and f is not None:
                    if f.ndim == 3:
                        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                    out.append((f't{i / fps:07.1f}s', f))
            i += 1
        return out
    finally:
        cap.release()


# ---------------------------------------------------------------- corner coverage (where corners are still missing)
COVER_GRID = (10, 8)                   # (columns, rows) of the coverage grid over the image
_REGIONS = (('top-left corner', 0, 0), ('top-right corner', 0, 1), ('bottom-left corner', 1, 0),
            ('bottom-right corner', 1, 1))


def corner_coverage(corner_sets, intr: Intrinsics, w: int, h: int, grid=COVER_GRID) -> dict:
    """Where the views' corners fall on a w × h image of this lens: {'counts' (rows, cols), 'inside' (rows, cols):
    the cells inside the lens's image circle, 'frac': the share of those with a corner, 'missing': the regions with
    none, image corners first ('top-left corner' …, then 'top edge' …, 'centre'), 'text': one line for the user}."""
    gx, gy = grid
    pts = [np.asarray(c, float).reshape(-1, 2) for c in corner_sets if c is not None and len(c)]
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    cov, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=(gy, gx), range=((0, h), (0, w)))
    cu = (np.arange(gx) + 0.5) / gx * intr.width
    cv_ = (np.arange(gy) + 0.5) / gy * intr.height
    CU, CV = np.meshgrid(cu, cv_)
    _, th = intr.unproject(CU.ravel(), CV.ravel())
    inside = (th <= intr.max_theta * 0.95).reshape(gy, gx)
    frac = float(((cov > 0) & inside).sum() / max(1, inside.sum()))
    has = (cov > 0) | ~inside
    missing = []
    k = 2                                  # a corner region: the 2 × 2 cells at that corner of the image
    for name, r, c in _REGIONS:
        blk = has[(slice(0, k) if r == 0 else slice(gy - k, gy)), (slice(0, k) if c == 0 else slice(gx - k, gx))]
        if not blk.any():
            missing.append(name)
    edges = (('top edge', has[0, k:gx - k]), ('bottom edge', has[gy - 1, k:gx - k]), ('left edge', has[k:gy - k, 0]),
             ('right edge', has[k:gy - k, gx - 1]), ('centre', has[gy // 2 - 1:gy // 2 + 1, gx // 2 - 1:gx // 2 + 1]))
    for name, cells in edges:
        if cells.size and not cells.all():
            missing.append(name)
    if not len(pts):
        text = 'No corners yet: show the board in the middle of the image first.'
    elif not missing:
        text = f'Corners cover {100 * frac:.0f} % of the image, every corner and edge included.'
    else:
        text = f'Corners cover {100 * frac:.0f} % of the image; still missing: {", ".join(missing)}.'
    return {'counts': cov, 'inside': inside, 'frac': frac, 'missing': missing, 'text': text}


def coach_status(views, board, intr: Intrinsics, w: int, h: int, sigma_px: float = 0.3, need_deg: float = 0.1,
                 grid=COVER_GRID, square_mm: float = 60.0) -> dict:
    """How firmly the views pin the lens, by the live calibration coach's model (core.calib_coach: the Fisher
    information of each view's corners through the Kannala–Brandt model, the board's pose marginalised per view),
    here for views of any board, whole or partial. views: [(corners (n, 2) OpenCV pixels of the w × h image, ids)]
    as detect_board gives them; board: a CharucoSpec, or a chessboard's (columns, rows) with its square_mm. Returns
    corner_coverage's keys plus 'ray_deg' (rows, cols): the 1σ ray-angle error left in each cell, 'worst_deg',
    'need_deg', 'locked' (worst ≤ need) and 'views' (the views with a pose)."""
    import cv2
    from . import calib_coach as CC
    cov = corner_coverage([c for c, _ in views], intr, w, h, grid)
    p = CC.lens_params(intr)                    # sensor resolution, OpenCV pixel coordinates
    s = np.array([intr.width / w, intr.height / h])
    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
    D = p[4:].reshape(4, 1)
    info = np.zeros((8, 8))
    used = 0
    for corners, ids in views:
        if corners is None or len(corners) < 6:
            continue
        obj = board.object_points(ids) if is_charuco(board) else board_points(board, square_mm)[np.asarray(ids, int)]
        uv = (np.asarray(corners, float) + 0.5) * s - 0.5
        und = cv2.fisheye.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), und, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        I, _ = CC.lens_view_info(p, obj, R[None], tvec.reshape(1, 3), sigma_px)
        if np.all(np.isfinite(I)):
            info += I[0]
            used += 1
    gx, gy = grid
    U, V = np.meshgrid((np.arange(gx) + 0.5) / gx * intr.width - 0.5, (np.arange(gy) + 0.5) / gy * intr.height - 0.5)
    Dj = CC.ray_jacobian(p, U.ravel(), V.ravel())
    eff = np.maximum(np.linalg.norm(Dj, axis=1).max(0), 1e-12)
    Sigma = np.linalg.inv(info + np.diag((eff / CC.PRIOR_RAD) ** 2))
    a = np.einsum('gi,ij,gj->g', Dj[:, 0], Sigma, Dj[:, 0])
    b = np.einsum('gi,ij,gj->g', Dj[:, 0], Sigma, Dj[:, 1])
    c = np.einsum('gi,ij,gj->g', Dj[:, 1], Sigma, Dj[:, 1])
    lam = (a + c) / 2 + np.sqrt(np.maximum(((a - c) / 2) ** 2 + b * b, 0.0))
    ray = np.degrees(np.sqrt(np.maximum(lam, 0))).reshape(gy, gx)
    ray = np.where(cov['inside'], ray, np.nan)
    worst = float(np.nanmax(ray)) if np.isfinite(ray).any() else math.inf
    return dict(cov, ray_deg=ray, worst_deg=worst, need_deg=float(need_deg), locked=bool(worst <= need_deg),
                views=used)


# ---------------------------------------------------------------- calibration
@dataclass
class CalibView:
    name: str
    size: tuple                       # (w, h)
    corners: np.ndarray | None = None
    rms: float = float('nan')
    used: bool = False
    note: str = ''
    ids: np.ndarray | None = None     # the corners' ids on the board (a ChArUco board's; a chessboard's 0..n−1)


@dataclass
class CalibResult:
    record: dict | None
    views: list
    pattern: tuple                    # a chessboard's (columns, rows) of inner corners, or a CharucoSpec
    square_mm: float
    width: int = 0
    height: int = 0
    rms: float = float('nan')
    coverage: np.ndarray | None = None     # (rows, cols) corner counts over the image
    coverage_frac: float = 0.0             # share of the image-circle cells with corners
    ok: bool = False
    message: str = ''
    advice: list = field(default_factory=list)


def _initial(intr: Intrinsics, w, h):
    from .exporters import kb_coefficients
    s = w / intr.width
    t = h / intr.height
    K = np.array([[intr.f_px * s, 0, intr.cx * s - 0.5], [0, intr.f_px * intr.aspect * t, intr.cy * t - 0.5], [0, 0, 1]])
    k, _ = kb_coefficients(intr)
    return K, np.array(k, float).reshape(4, 1)


def _fisheye(obj, pts, size, K0, D0):
    import cv2
    # OpenCV 5 dropped the fisheye-only flags for the general CALIB_* ones, with different values
    fl = (lambda n: getattr(cv2.fisheye, n)) if hasattr(cv2.fisheye, 'CALIB_FIX_SKEW') else (lambda n: getattr(cv2, n))
    flags = fl('CALIB_USE_INTRINSIC_GUESS') | fl('CALIB_RECOMPUTE_EXTRINSIC') | fl('CALIB_FIX_SKEW')
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-10)
    o = [x.reshape(1, -1, 3).astype(np.float64) for x in obj]      # (1, N, 3): OpenCV 5 rejects (N, 1, 3) here
    p = [x.reshape(1, -1, 2).astype(np.float64) for x in pts]
    rms, K, D, rv, tv = cv2.fisheye.calibrate(o, p, size, K0.copy(), D0.copy(), flags=flags, criteria=crit)
    errs = []
    for oo, pp, r, t in zip(o, p, rv, tv):
        proj, _ = cv2.fisheye.projectPoints(oo, r, t, K, D)
        errs.append(np.linalg.norm(proj.reshape(-1, 2) - pp.reshape(-1, 2), axis=1))
    return K, D, errs


def calibrate(images, pattern, square_mm, module: Module, lens: Lens, progress=None, serial='', source='',
              unit_id='') -> CalibResult:
    """Unit calibration from board images. images: [(name, uint8 image)], all the same size. pattern = (columns,
    rows) of a chessboard's inner corners (the whole board in every view), or a CharucoSpec (any part of the board in
    a view: each view's object points are the corners it shows; square_mm is then the spec's). lens: the nominal lens
    (initial guess and rectified search). unit_id: the camera label's unit id, stored in the record when given."""
    charuco = is_charuco(pattern)
    if charuco:
        square_mm = pattern.square_mm
    res = CalibResult(None, [], pattern if charuco else tuple(pattern), float(square_mm))
    if not images:
        res.message = 'No images.'
        return res
    h, w = images[0][1].shape[:2]
    res.width, res.height = w, h
    from .sensor_modes import module_for_images
    module = module_for_images(module, w, h)          # full-frame images of a crop-mode camera: calibrate the frame
    sensor = module.width_px / module.height_px
    if abs(w / h - sensor) > 0.005 * sensor:
        res.message = (f'The images are {w} × {h}, not the {module.width_px} × {module.height_px} sensor\'s aspect: a crop '
                       'or another sensor mode moves the principal point, so the result would not fit this camera. '
                       'Capture at the full field (any resolution with the sensor\'s aspect).')
        return res
    intr = resolve(module, lens)
    obj = None if charuco else board_points(pattern, square_mm)
    found = []
    for i, (name, img) in enumerate(images):
        v = CalibView(name, (img.shape[1], img.shape[0]))
        res.views.append(v)
        if img.shape[:2] != (h, w):
            v.note = f'{img.shape[1]} × {img.shape[0]}, not {w} × {h}'
        else:
            try:
                if charuco:
                    det = find_charuco(img, pattern, intr)
                    v.corners, v.ids = det if det is not None else (None, None)
                else:
                    v.corners = find_board(img, pattern, intr)
                    v.ids = None if v.corners is None else np.arange(len(v.corners))
            except Exception as e:      # unreadable image
                v.note = str(e)
            if v.corners is None and not v.note:
                v.note = 'board not found'
            elif v.corners is not None:
                found.append(v)
        if progress:
            progress((i + 1) / len(images) * 0.8, f'{name}: ' + ('board found' if v.corners is not None else v.note))
    if len(found) < 4:
        res.message = f'The board was found in {len(found)} image(s); at least 4 are needed, 10 or more spread over the image is better.'
        return res
    K0, D0 = _initial(intr, w, h)
    use = list(found)
    K = D = None

    def obj_of(v):                      # a view's object points: the whole chessboard, or the ChArUco corners it shows
        return pattern.object_points(v.ids) if charuco else obj
    for attempt in range(5):
        try:
            K, D, errs = _fisheye([obj_of(v) for v in use], [v.corners for v in use], (w, h), K0, D0)
        except Exception as e:
            # an ill-conditioned view (board nearly edge-on or tiny) stops cv::fisheye; drop the worst by spread
            spread = [np.ptp(v.corners, axis=0).prod() for v in use]
            if len(use) <= 4:
                res.message = f'Calibration did not converge: {str(e).splitlines()[-1][:120]}'
                return res
            use.pop(int(np.argmin(spread)))
            continue
        per = [float(np.sqrt(np.mean(e ** 2))) for e in errs]
        for v, r in zip(use, per):
            v.rms = r
        med = float(np.median(per))
        bad = [i for i, r in enumerate(per) if r > max(3 * med, 1.0)]
        if not bad or len(use) - len(bad) < 4 or attempt == 4:
            break                       # the result always comes from a solve over exactly the views kept
        for i in sorted(bad, reverse=True):
            use[i].note = f'dropped: {per[i]:.2f} px'
            use.pop(i)
        K0, D0 = K, D
    if K is None:
        res.message = 'Calibration did not converge.'
        return res
    for v in use:
        v.used = True
    allerr = np.concatenate([np.linalg.norm(_reproject(v, obj_of(v), K, D) - v.corners, axis=1) for v in use])
    res.rms = float(np.sqrt(np.mean(allerr ** 2)))
    res.record = make_record(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], D.ravel(), res.rms, serial, source, len(use),
                             unit_id=unit_id)
    pts = np.concatenate([v.corners for v in use])
    gy, gx = 8, 10
    cov, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=(gy, gx), range=((0, h), (0, w)))
    res.coverage = cov
    # cells inside the image circle (the measured model)
    ui = resolve(module, unit_lens(lens, module, res.record))
    cu = (np.arange(gx) + 0.5) / gx * ui.width
    cv_ = (np.arange(gy) + 0.5) / gy * ui.height
    CU, CV = np.meshgrid(cu, cv_)
    _, th = ui.unproject(CU.ravel(), CV.ravel())
    inside = (th <= ui.max_theta * 0.95).reshape(gy, gx)
    res.coverage_frac = float(((cov > 0) & inside).sum() / max(1, inside.sum()))
    res.ok = True
    res.advice = []
    if res.rms > 0.6:
        res.advice.append(f'RMS {res.rms:.2f} px is high: check focus, motion blur and that the board is flat.')
    if res.coverage_frac < 0.55:
        res.advice.append(f'Corners cover {100 * res.coverage_frac:.0f} % of the image: add views with the board near '
                          'the edges and corners, where the distortion is strongest.')
    if len(use) < 8:
        res.advice.append(f'{len(use)} views used: 10 to 20 give a steadier result.')
    res.message = (f'{len(use)} of {len(images)} views · RMS {res.rms:.3f} px · corners cover '
                   f'{100 * res.coverage_frac:.0f} % of the image')
    if progress:
        progress(1.0, res.message)
    return res


def _reproject(v, obj, K, D):
    import cv2
    ok, rvec, tvec = _pose_fisheye(v.corners, obj, K, D)
    proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)
    return proj.reshape(-1, 2)


def _pose_fisheye(corners, obj, K, D):
    import cv2
    und = cv2.fisheye.undistortPoints(corners.reshape(-1, 1, 2).astype(np.float64), K, D)
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), und.reshape(-1, 2), np.eye(3), None,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        rvec, tvec = cv2.solvePnPRefineLM(obj.astype(np.float64), und.reshape(-1, 2), np.eye(3), None, rvec, tvec)
    return ok, rvec, tvec


# ---------------------------------------------------------------- synthetic calibration sets
def simulated_unit(module: Module, lens: Lens, seed=0, f_pct=1.5, pp_px=15.0, k_pct=1.0, aspect_pct=0.1, serial=None) -> dict:
    """A plausible unit-to-unit variation of the library lens, as a record at sensor resolution."""
    from .exporters import kb_coefficients
    intr = resolve(module, lens)
    k, _ = kb_coefficients(intr)
    rng = np.random.default_rng(seed)
    fx = intr.f_px * (1 + rng.uniform(-f_pct, f_pct) / 100)
    fy = fx * (1 + rng.uniform(-aspect_pct, aspect_pct) / 100)
    cx = intr.cx - 0.5 + rng.uniform(-pp_px, pp_px)
    cy = intr.cy - 0.5 + rng.uniform(-pp_px, pp_px)
    kk = [float(x) * (1 + rng.uniform(-k_pct, k_pct) / 100) for x in k]
    return make_record(intr.width, intr.height, fx, fy, cx, cy, kk, serial=serial or f'SIM{seed:04d}', source='simulated')


def _random_poses(intr: Intrinsics, pattern, square_mm, n, rng, w, h):
    """Board poses spread over the whole image: a target pixel is drawn (more often near the edges, where the
    distortion is strongest), the board is centred on its ray at a distance that fits it, then tilted and spun."""
    from .mathutil import rot_x, rot_y, rot_z
    cols, rows = pattern
    sq = square_mm / 1000
    bw, bh = (cols + 1) * sq, (rows + 1) * sq
    obj = board_points(pattern, square_mm) - np.array([(cols - 1) * sq / 2, (rows - 1) * sq / 2, 0])
    corners = np.array([[-bw / 2, -bh / 2, 0], [bw / 2, -bh / 2, 0], [bw / 2, bh / 2, 0], [-bw / 2, bh / 2, 0]])
    lim = min(intr.max_theta - math.radians(3), math.radians(84))
    m = 0.015 * intr.width
    out = []
    tries = 0
    while len(out) < n and tries < n * 600:
        tries += 1
        if not out:
            u, v = intr.width / 2, intr.height / 2
        elif rng.uniform() < 0.6:                       # outer band
            e = rng.uniform(0.04, 0.2)
            side = rng.integers(4)
            t = rng.uniform(0, 1)
            u, v = [(e * intr.width, t * intr.height), ((1 - e) * intr.width, t * intr.height),
                    (t * intr.width, e * intr.height), (t * intr.width, (1 - e) * intr.height)][side]
        else:
            u, v = rng.uniform(0.1, 0.9) * intr.width, rng.uniform(0.1, 0.9) * intr.height
        d, th = intr.unproject(np.array([u]), np.array([v]))
        d = d[0]
        if th[0] > lim:
            continue
        half = math.radians(rng.uniform(9, 24))         # angular half-size of the board
        dist = (bw / 2) / math.tan(half)
        C = d * dist
        zb = -d
        xb = np.cross([0, 1.0, 0], zb)
        if np.linalg.norm(xb) < 1e-6:
            xb = np.array([1.0, 0, 0])
        xb /= np.linalg.norm(xb)
        yb = np.cross(zb, xb)
        Rb = np.stack([xb, yb, zb], 1) @ rot_z(rng.uniform(-math.pi, math.pi)) @ rot_x(rng.uniform(-0.6, 0.6)) @ \
            rot_y(rng.uniform(-0.6, 0.6))
        allp = np.vstack([obj @ Rb.T + C, corners @ Rb.T + C])
        dirs = allp / np.linalg.norm(allp, axis=1, keepdims=True)
        pu, pv, pth, ok = intr.project_dirs(dirs)
        if not ok.all() or (pth > lim).any():
            continue
        if (pu < m).any() or (pu > intr.width - m).any() or (pv < m).any() or (pv > intr.height - m).any():
            continue
        if abs(float(Rb[:, 2] @ (-C / np.linalg.norm(C)))) < math.cos(math.radians(62)):
            continue
        out.append((Rb, C))
    return out


def render_board(intr: Intrinsics, Rb, C, pattern, square_mm, w, h, seed=0, noise=2.0) -> np.ndarray:
    """Grey image of a chessboard (board-to-optical rotation Rb, centre C in metres) seen through intr."""
    from .synth import pixel_rays, _checker
    from .project import Target
    cols, rows = pattern
    d, th = pixel_rays(intr, w, h)
    n = Rb[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (C @ n) / (d @ n)
    hit = (th <= intr.max_theta) & (t > 0) & np.isfinite(t)
    P = d * np.where(hit, t, 0)[:, None] - C
    lx, ly = P @ Rb[:, 0], P @ Rb[:, 1]
    inc = np.clip(np.abs(d @ n), 0.1, 1.0)
    pix = intr.pixel_mm / intr.f_mm * (intr.width / w)
    fw = np.where(hit, t * pix / inc, 1.0)
    tgt = Target(name='cal', x=0.0, y=0.0, yaw=0.0, rows=rows + 1, cols=cols + 1, square_mm=square_mm)
    img = np.full(len(d), 40.0)
    inside = th <= intr.max_theta
    # a softly textured room
    az = np.arctan2(d[:, 1], d[:, 0])
    img[inside] = 120 + 18 * np.sin(az[inside] * 3) * np.cos(th[inside] * 5)
    b = np.full(len(d), np.nan)
    b[hit] = _checker(lx[hit], ly[hit], [tgt], fw[hit])
    sel = ~np.isnan(b)
    img[sel] = 25 + 210 * b[sel]
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8).reshape(h, w)


def board_views(module: Module, lens: Lens, rec: dict | None, pattern=(9, 6), square_mm=60.0, n=16, seed=0,
                scale=0.5, noise=2.0, progress=None) -> list:
    """Synthetic calibration set: [(name, image)] of a hand-held board spread over the image of a camera whose true
    intrinsics are rec (the library lens when None)."""
    truth = unit_lens(lens, module, rec) if rec else lens
    intr = resolve(module, truth)
    w, h = int(round(intr.width * scale)), int(round(intr.height * scale))
    rng = np.random.default_rng(seed)
    poses = _random_poses(intr, pattern, square_mm, n, rng, w, h)
    out = []
    for i, (Rb, C) in enumerate(poses):
        out.append((f'view_{i + 1:02d}', render_board(intr, Rb, C, pattern, square_mm, w, h, seed=seed * 101 + i, noise=noise)))
        if progress:
            progress((i + 1) / len(poses), f'Rendered view {i + 1} of {len(poses)}')
    return out


def charuco_poses(intr: Intrinsics, spec: CharucoSpec, n: int, rng, partial: float = 0.4) -> list:
    """Board poses [(Rb board -> optical, centre C in metres)] over the whole image: the first in the middle, then a
    share `partial` cut off by the image border at its corners and edges (the views only a ChArUco board can use),
    the rest whole and spread over the image. The board faces the camera (its printed side towards the lens, so the
    markers are not mirrored), tilted and spun."""
    from .mathutil import rot_x, rot_y, rot_z
    bw, bh = (x / 1000.0 for x in spec.size_mm())
    obj = spec.object_points() - np.array([bw / 2, bh / 2, 0])
    lim = intr.max_theta - math.radians(1.0)
    m = 0.01 * intr.width
    out = []
    tries = 0
    while len(out) < n and tries < n * 800:
        tries += 1
        cut = bool(out) and rng.uniform() < partial
        if not out:
            u, v = intr.width / 2, intr.height / 2
        elif cut:
            e = rng.uniform(-0.02, 0.10)
            if rng.uniform() < 0.6:                       # an image corner
                cu, cv = rng.integers(2), rng.integers(2)
                u = (e if cu == 0 else 1 - e) * intr.width
                v = (e if cv == 0 else 1 - e) * intr.height
            else:                                         # an edge
                side, t = rng.integers(4), rng.uniform(0.15, 0.85)
                u, v = [(e * intr.width, t * intr.height), ((1 - e) * intr.width, t * intr.height),
                        (t * intr.width, e * intr.height), (t * intr.width, (1 - e) * intr.height)][side]
        else:
            u, v = rng.uniform(0.12, 0.88) * intr.width, rng.uniform(0.12, 0.88) * intr.height
        d, th = intr.unproject(np.array([u]), np.array([v]))
        d = d[0]
        if th[0] > lim or not np.all(np.isfinite(d)):
            continue
        half = math.radians(rng.uniform(12, 26))         # angular half-width of the board
        C = d * (bw / 2) / math.tan(half)
        xb = np.cross([0, 1.0, 0], d)
        if np.linalg.norm(xb) < 1e-6:
            xb = np.array([1.0, 0, 0])
        xb /= np.linalg.norm(xb)
        Rb = np.stack([xb, np.cross(d, xb), d], 1) @ rot_z(rng.uniform(-math.pi, math.pi)) @ \
            rot_x(rng.uniform(-0.6, 0.6)) @ rot_y(rng.uniform(-0.6, 0.6))
        if float(Rb[:, 2] @ d) < math.cos(math.radians(60)):   # facing away from the lens, at most 60° off
            continue
        P = obj @ Rb.T + C
        if (P[:, 2] <= 0.05).any():
            continue
        pu, pv, pth, ok = intr.project_dirs(P / np.linalg.norm(P, axis=1, keepdims=True))
        inside = ok & (pth <= lim) & (pu >= m) & (pu <= intr.width - m) & (pv >= m) & (pv <= intr.height - m)
        share = inside.mean()
        if (cut and not (inside.sum() >= 15 and share <= 0.85)) or (not cut and share < 1.0):
            continue
        out.append((Rb, C))
    return out


def render_charuco(intr: Intrinsics, Rb, C, spec: CharucoSpec, w, h, seed=0, noise=2.0, supersample=2) -> np.ndarray:
    """Grey image (h, w) of a ChArUco board (board -> optical rotation Rb, board centre C in metres) seen through intr:
    each pixel's ray (supersample² rays a pixel) meets the board's plane and samples the board's own image."""
    import cv2
    from .synth import pixel_rays
    ss = max(1, int(supersample))
    W, H = w * ss, h * ss
    d, th = pixel_rays(intr, W, H)
    ppsq = 64                                            # board texture pixels per square
    tex = spec.image(ppsq).astype(np.float32)
    bw, bh = (x / 1000.0 for x in spec.size_mm())
    nrm = Rb[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (C @ nrm) / (d @ nrm)
    hit = (th <= intr.max_theta) & (t > 0) & np.isfinite(t)
    P = d * np.where(hit, t, 0)[:, None] - C
    x = P @ Rb[:, 0] + bw / 2
    y = P @ Rb[:, 1] + bh / 2
    k = ppsq / (spec.square_mm / 1000.0)
    mx = np.where(hit, x * k - 0.5, -10).astype(np.float32).reshape(H, W)
    my = np.where(hit, y * k - 0.5, -10).astype(np.float32).reshape(H, W)
    board = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
    az = np.arctan2(d[:, 1], d[:, 0]).reshape(H, W)
    room = (120 + 18 * np.sin(az * 3) * np.cos(th.reshape(H, W) * 5)).astype(np.float32)
    room[(th > intr.max_theta).reshape(H, W)] = 40.0
    on = board >= 0
    img = np.where(on, 25 + 210 * board / 255.0, room)
    if ss > 1:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def charuco_views(module: Module, lens: Lens, rec: dict | None, spec: CharucoSpec, n=16, seed=0, scale=0.5,
                  noise=2.0, partial=0.4, progress=None) -> list:
    """Synthetic ChArUco calibration set: [(name, image)] of a board (a screen) held over the image of a camera whose
    true intrinsics are rec (the library lens when None), a share `partial` of the views cut off at the image's
    corners and edges."""
    truth = unit_lens(lens, module, rec) if rec else lens
    intr = resolve(module, truth)
    w, h = int(round(intr.width * scale)), int(round(intr.height * scale))
    poses = charuco_poses(intr, spec, n, np.random.default_rng(seed), partial)
    out = []
    for i, (Rb, C) in enumerate(poses):
        out.append((f'charuco_{i + 1:02d}', render_charuco(intr, Rb, C, spec, w, h, seed=seed * 101 + i, noise=noise)))
        if progress:
            progress((i + 1) / len(poses), f'Rendered view {i + 1} of {len(poses)}')
    return out


# ---------------------------------------------------------------- files
def _kb_model(model: str) -> bool:
    return (model or '').lower().replace('-', '_') in ('fisheye', 'kannala_brandt', 'equidistant', 'kb4', 'kb', '')


def _rec_from(K, D, w, h, model='', hint='', serial='', path='', temp_c=None, thermal=None, unit_id=None) -> dict:
    K = np.asarray(K, float).reshape(3, 3)
    D = [] if D is None else np.asarray(D, float).ravel().tolist()
    if not _kb_model(model):
        raise ValueError(f'distortion model “{model}” is not fisheye (Kannala-Brandt / equidistant)')
    if not model and len(D) != 4:
        # cv::calibrateCamera files name no model and carry 5+ pinhole coefficients (k1 k2 p1 p2 k3 ...)
        raise ValueError(f'no distortion model named and {len(D)} coefficients: looks like a pinhole calibration '
                         '(a fisheye one has exactly 4)')
    if len(D) < 4:
        raise ValueError(f'{len(D)} distortion coefficients; a fisheye model has 4')
    if not (w and h):
        raise ValueError('image size missing')
    r = make_record(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], D[:4], serial=serial,
                    source=os.path.basename(path) if path else 'import', temp_c=temp_c, unit_id=unit_id)
    if isinstance(thermal, dict) and thermal:
        r['thermal'] = thermal
    r['hint'] = str(hint or '')
    r['file'] = path
    return r


def _fs_array(n):
    if n.isSeq():
        # a flat list, or a list of rows ([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        parts = [_fs_array(n.at(i)).ravel() if n.at(i).isSeq() else np.array([n.at(i).real()]) for i in range(n.size())]
        return np.concatenate(parts) if parts else np.zeros(0)
    m = n.mat()
    if m is None:
        raise ValueError(f'{n.name()} is not a matrix')
    return np.asarray(m, float)


def _opencv_storage(path) -> list:
    import cv2
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError('not an OpenCV FileStorage file')
    try:
        def node(*names):
            for n in names:
                x = fs.getNode(n)
                if not x.empty():
                    return x
            return None
        Kn = node('camera_matrix', 'K', 'cameraMatrix', 'intrinsic_matrix')
        Dn = node('distortion_coefficients', 'D', 'dist_coeffs', 'distCoeffs')
        if Kn is None:
            raise ValueError('camera_matrix missing')
        K = _fs_array(Kn)
        D = _fs_array(Dn) if Dn is not None else None
        wn, hn = node('image_width', 'width'), node('image_height', 'height')
        w, h = (int(wn.real()) if wn is not None else 0), (int(hn.real()) if hn is not None else 0)
        sizen = node('image_size', 'resolution')
        if (not w or not h) and sizen is not None:
            sz = _fs_array(sizen).ravel()
            w, h = int(sz[0]), int(sz[1])
        mn = node('distortion_model', 'model')
        model = mn.string() if mn is not None else ''
        fm = node('fisheye_model')                   # the OpenCV calibration sample writes this flag instead
        if not model and fm is not None:
            model = 'fisheye' if int(fm.real()) else 'pinhole'
        name = node('camera_name', 'name', 'tag', 'camera')
        sn = node('serial', 'serial_number')
        tn = node(*TEMP_KEYS)
        temp = _temp(tn.real() if tn.isReal() or tn.isInt() else tn.string()) if tn is not None else None
        un = node('unit_id')
        return [_rec_from(K, D, w, h, model, name.string() if name is not None else '',
                          sn.string() if sn is not None else '', path, temp, _thermal_from_storage(fs),
                          un.string() if un is not None and un.isString() else None)]
    finally:
        fs.release()


def _mat(x):
    if isinstance(x, dict) and 'data' in x:
        return x['data']
    return x


def _from_mapping(d: dict, path: str, hint='') -> list:
    """Records from a parsed YAML/JSON mapping: Vantage, ROS camera_info, Kalibr camchain or generic K/D."""
    if not isinstance(d, dict):
        return []
    if d.get('schema') == SCHEMA:
        out = []
        for c in d.get('cameras', []):
            r = dict(make_record(**{k: c['calib'][k] for k in ('width', 'height', 'fx', 'fy', 'cx', 'cy', 'k')},
                                 temp_c=temperature_of(c['calib'])),
                     **{k: c['calib'][k] for k in ('rms_px', 'serial', 'source', 'views', 'date') if k in c['calib']})
            if clean_unit_id(c['calib'].get('unit_id')):
                r['unit_id'] = clean_unit_id(c['calib']['unit_id'])
            if isinstance(c['calib'].get('thermal'), dict):
                r['thermal'] = c['calib']['thermal']
            r['hint'] = c.get('tag', '')
            r['file'] = path
            out.append(r)
        return out
    cams = [(k, v) for k, v in d.items() if re.fullmatch(r'cam\d+', str(k)) and isinstance(v, dict)]
    if cams:                                                    # Kalibr camchain
        out = []
        for k, c in cams:
            if c.get('camera_model', 'pinhole') != 'pinhole':
                raise ValueError(f'{k}: camera model “{c.get("camera_model")}” is not supported (pinhole + equidistant)')
            fu, fv, pu, pv = c['intrinsics'][:4]
            w, h = c['resolution'][:2]
            K = [[fu, 0, pu], [0, fv, pv], [0, 0, 1]]
            out.append(_rec_from(K, c.get('distortion_coeffs'), w, h, c.get('distortion_model', ''),
                                 c.get('rostopic', '') or k, '', path, temperature_of(c), c.get('thermal')))
        return out
    if 'camera_matrix' in d or 'K' in d or 'k' in d and isinstance(d.get('k'), list) and len(d['k']) == 9:
        K = _mat(d.get('camera_matrix', d.get('K', d.get('k'))))
        D = _mat(d.get('distortion_coefficients', d.get('D', d.get('d', d.get('dist_coeffs')))))
        w = d.get('image_width', d.get('width'))
        h = d.get('image_height', d.get('height'))
        if (not w or not h) and isinstance(d.get('resolution'), (list, tuple)):
            w, h = d['resolution'][:2]
        return [_rec_from(K, D, w, h, d.get('distortion_model', ''), d.get('camera_name', d.get('tag', hint)),
                          d.get('serial', ''), path, temperature_of(d), d.get('thermal'), d.get('unit_id'))]
    if all(k in d for k in ('fx', 'fy', 'cx', 'cy')) and ('width' in d or 'image_width' in d):
        D = d.get('k') if isinstance(d.get('k'), list) else [d.get(f'k{i}', 0.0) for i in range(1, 5)]
        K = [[d['fx'], 0, d['cx']], [0, d['fy'], d['cy']], [0, 0, 1]]
        return [_rec_from(K, D, d.get('width', d.get('image_width')), d.get('height', d.get('image_height')),
                          d.get('model', d.get('distortion_model', '')), d.get('tag', d.get('camera', hint)),
                          d.get('serial', ''), path, temperature_of(d), d.get('thermal'), d.get('unit_id'))]
    out = []
    for key in ('cameras', 'camera'):                           # Vantage exports and similar lists
        v = d.get(key)
        if isinstance(v, list):
            for c in v:
                if isinstance(c, dict):
                    sub = c.get('intrinsics') if isinstance(c.get('intrinsics'), dict) else c
                    sub = dict(sub)
                    sub.setdefault('tag', c.get('tag', c.get('name', '')))
                    try:
                        out += _from_mapping(sub, path, sub['tag'])
                    except (KeyError, ValueError):
                        pass
    return out


def read_file(path: str) -> list:
    """Unit calibrations in a file: [record + 'hint' (camera tag, name or topic) + 'file']. A Hugin .pto or PTGui
    .pts project gives one per image (core.stitcher_lens: each image's lens converted to the KB model)."""
    ext = os.path.splitext(path)[1].lower()
    if os.path.getsize(path) > MAX_CALIB_FILE:
        raise ValueError(f'{os.path.basename(path)} is larger than {MAX_CALIB_FILE // (1 << 20)} MB: not a calibration '
                         'file')
    with open(path, 'rb') as fh:
        head = fh.read(64)
    try:
        recs = _read_records(path, ext, head)
    except RecursionError:
        raise ValueError(f'{os.path.basename(path)}: nested too deeply to be a calibration file') from None
    except UnicodeDecodeError:
        raise ValueError(f'{os.path.basename(path)}: not a text file') from None
    except Exception as e:                             # YAML's own errors (a stray control character, bad syntax)
        if type(e).__module__.split('.')[0] != 'yaml':
            raise
        raise ValueError(f'{os.path.basename(path)}: not readable YAML ({str(e).splitlines()[0][:160]})') from None
    if not recs:
        raise ValueError('no fisheye calibration found')
    stem = os.path.splitext(os.path.basename(path))[0]
    for r in recs:
        if not r.get('hint'):
            r['hint'] = stem
        r['stem'] = stem
    return recs


def _read_records(path, ext, head) -> list:
    if ext in ('.pto', '.pts'):
        from . import stitcher_lens
        recs = [{k: v for k, v in r.items() if k not in ('fit', 'index')} for r in
                stitcher_lens.records(stitcher_lens.read(path))]
    elif ext == '.xml' or head.lstrip().startswith(b'%YAML:1.0') or head.lstrip().startswith(b'%YAML 1.0'):
        recs = _opencv_storage(path)
    elif ext == '.json':
        with open(path, encoding='utf-8') as fh:
            recs = _from_mapping(json.load(fh), path)
    else:
        import yaml
        with open(path, encoding='utf-8') as fh:
            recs = _from_mapping(yaml.safe_load(fh), path)
    return recs


def _tokens(s: str) -> list:
    return [t for t in re.split(r'[^a-z0-9]+', (s or '').lower()) if t]


def match(records: list, cams: list) -> tuple[dict, list]:
    """Assign records to cameras by tag, then by serial or label unit id. Returns ({uid: record}, unmatched records)."""
    def contains(src, tag):
        a, b = _tokens(src), _tokens(tag)
        return bool(b) and any(a[k:k + len(b)] == b for k in range(len(a) - len(b) + 1))

    scores = []
    for i, r in enumerate(records):
        for c in cams:
            tag = c.tag.lower()
            s = 0
            for src, w in ((r.get('hint', ''), 3), (r.get('stem', ''), 2)):
                if src.lower() == tag:
                    s = max(s, 20 * w)
                elif contains(src, tag):
                    s = max(s, 10 * w + len(_tokens(tag)))      # 'FL_1' beats 'FL' in 'calib_FL_1'
            if r.get('serial') and c.calib and c.calib.get('serial') == r['serial']:
                s = max(s, 70)
            if r.get('unit_id') and c.calib and c.calib.get('unit_id') == r['unit_id']:
                s = max(s, 80)                                  # the camera's label names the same unit
            if s:
                scores.append((s, i, c.uid))
    scores.sort(key=lambda t: -t[0])
    used_r, used_c, out = set(), set(), {}
    for s, i, uid in scores:
        if i in used_r or uid in used_c:
            continue
        used_r.add(i)
        used_c.add(uid)
        out[uid] = records[i]
    return out, [r for i, r in enumerate(records) if i not in used_r]


def to_json(project, cams) -> str:
    """The unit calibrations of these cameras as a Vantage JSON file (read back by read_file)."""
    rows = [{'tag': c.tag, 'module': c.module_id, 'lens': c.lens_id, 'calib': clean_record(c.calib)} for c in cams if c.calib]
    return json.dumps({'schema': SCHEMA, 'project': project.name,
                       'convention': 'OpenCV pixel coordinates (pixel centre at integer i) at width x height; '
                                     'cv::fisheye (Kannala-Brandt) k1..k4',
                       'cameras': rows}, indent=1)


def to_opencv_yaml(rec: dict, tag: str = '') -> str:
    """One unit calibration as an OpenCV FileStorage YAML (cv::fisheye)."""
    def mat(rows, cols, vals):
        return (f'!!opencv-matrix\n   rows: {rows}\n   cols: {cols}\n   dt: d\n   data: [ '
                + ', '.join(repr(float(v)) for v in vals) + ' ]')
    def q(t):
        return str(t).replace('\\', '\\\\').replace('"', '\\"')
    K = [rec['fx'], 0, rec['cx'], 0, rec['fy'], rec['cy'], 0, 0, 1]
    return ('%YAML:1.0\n---\n'
            f'camera_name: "{q(tag)}"\nserial: "{q(rec.get("serial", ""))}"\nimage_width: {int(rec["width"])}\n'
            f'image_height: {int(rec["height"])}\ndistortion_model: fisheye\n'
            f'camera_matrix: {mat(3, 3, K)}\n'
            f'distortion_coefficients: {mat(1, 4, rec["k"])}\n'
            f'rms_px: {float(rec.get("rms_px", 0))!r}\n'
            f'calibration_date: "{q(rec.get("date", ""))}"\n'
            + (f'unit_id: "{q(clean_unit_id(rec["unit_id"]))}"\n' if clean_unit_id(rec.get('unit_id')) else '')
            + (f'temperature_c: {float(rec["temp_c"])!r}\n' if _temp(rec.get('temp_c')) is not None else '')
            + _thermal_yaml(rec.get('thermal'), mat))


# ---------------------------------------------------------------- thermal curves in OpenCV files
# The fields a fitted thermal curve (core.thermal_intrinsics) adds to an OpenCV FileStorage calibration: the record's
# fx fy cx cy k1..k4 are the values at thermal_reference_c; at temperature T each parameter is its value there plus
# a1·(T − T_ref) + a2·(T − T_ref)² (thermal_coeffs, one row per parameter in thermal_params' order, px per K and
# px per K² for fx fy cx cy at the file's resolution, per K and per K² for k1..k4); thermal_sigma is each parameter's
# residual standard deviation about its curve; thermal_range_c the temperatures the curve was fitted over (it is not
# extrapolated with confidence beyond them). OpenCV readers that do not know these keys ignore them.
THERMAL_PARAMS = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4')


def _thermal_yaml(th, mat) -> str:
    if not isinstance(th, dict) or not isinstance(th.get('coeffs'), dict):
        return ''
    try:
        rows = [[float(x) for x in (list(th['coeffs'].get(p, [0.0, 0.0])) + [0.0, 0.0])[:2]] for p in THERMAL_PARAMS]
        sig = [float((th.get('sigma') or {}).get(p, 0.0)) for p in THERMAL_PARAMS]
        lo, hi = (list(th.get('range_c') or [0.0, 0.0]) + [0.0, 0.0])[:2]
        return (f'thermal_reference_c: {float(th.get("reference_c", 20.0))!r}\n'
                f'thermal_model: "{str(th.get("model", "polynomial"))}"\n'
                f'thermal_params: "{" ".join(THERMAL_PARAMS)}"\n'
                f'thermal_coeffs: {mat(len(THERMAL_PARAMS), 2, [v for r in rows for v in r])}\n'
                f'thermal_sigma: {mat(len(THERMAL_PARAMS), 1, sig)}\n'
                f'thermal_range_c: {mat(1, 2, [float(lo), float(hi)])}\n')
    except (TypeError, ValueError):
        return ''


def _thermal_from_storage(fs) -> dict | None:
    """The thermal block of an OpenCV FileStorage written by to_opencv_yaml, or None."""
    try:
        cn = fs.getNode('thermal_coeffs')
        if cn.empty():
            return None
        C = np.asarray(cn.mat(), float).reshape(len(THERMAL_PARAMS), 2)
        sn, rn = fs.getNode('thermal_sigma'), fs.getNode('thermal_range_c')
        S = np.asarray(sn.mat(), float).ravel() if not sn.empty() else np.zeros(len(THERMAL_PARAMS))
        Rg = np.asarray(rn.mat(), float).ravel() if not rn.empty() else np.zeros(2)
        refn, mn = fs.getNode('thermal_reference_c'), fs.getNode('thermal_model')
        return {'model': mn.string() if not mn.empty() else 'polynomial',
                'reference_c': float(refn.real()) if not refn.empty() else 20.0,
                'range_c': [float(Rg[0]), float(Rg[1])],
                'coeffs': {p: [float(C[i, 0]), float(C[i, 1])] for i, p in enumerate(THERMAL_PARAMS)},
                'sigma': {p: float(S[i]) for i, p in enumerate(THERMAL_PARAMS)}}
    except Exception:                   # a malformed block: the calibration itself still reads
        return None
