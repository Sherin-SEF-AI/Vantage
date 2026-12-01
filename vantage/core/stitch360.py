"""The 360 video stitch: what a rig of wide cameras gives an equirectangular panorama stitched from them.

The coverage analysis and the stitched-objects study look at the stitched BIRD'S-EYE view (the ground around the car).
A rig that records a 360 video stitches the same cameras into an equirectangular panorama (azimuth across, elevation
up and down) and needs other figures. This study works them out from the lens model of each camera (its calibrated
unit lens when it has one: Project.lens_for) and its pose, with the body, the rig parts and the housings blocking
(Engine.vehicle_geom and the occlusion cube maps), or without them.

1. Per camera: the half field of view across, up and down and to the corner, from the lens model's inverse
   (Intrinsics.unproject at the image's edge and corner); the angular sampling in pixels per degree, radial
   (dr/dθ, along a line through the image centre) and tangential (r/sin θ, round it), at chosen angles off the
   axis; and where the smaller of the two drops under the panorama's sampling (its width / 360 px per degree, the
   same along the horizon and up and down in an equirectangular image): from there out the camera under-samples the
   panorama and the stitcher interpolates.
2. Round the horizon (elevation 0, every 0.05°): which cameras see each azimuth, their overlap at each seam (width
   and centre azimuth: the seam goes in the middle of the overlap of two cameras next to each other round the car),
   the degrees seen by two or more, and gaps (azimuths no camera sees).
3. Up and down (every 0.05° of elevation, every 0.5° of azimuth): the top (sky) and bottom (road) limits of what any
   camera sees per azimuth, the lowest sky limit and the highest road limit with their azimuths, and each camera's
   span at its own centre column.
4. The sphere: the share of all directions seen by one camera or more and by two or more, from an equal-area
   (Fibonacci) set of directions.
   Items 2 to 4 are directions at infinity: a direction counts as seen by a camera when it lies in the camera's
   image (Intrinsics.project_dirs), and, with blocking, when the camera's occlusion cube map has nothing nearer than
   200 m along it (the body, a rig part or a housing). The cameras' own offsets from each other do not enter: they
   are what the seams' parallax below is about.
5. The seams. Two cameras a baseline B apart see a point at distance d in directions that differ by about
   B⊥ · |1/d − 1/D| radians, where B⊥ is the baseline's part across the line of sight at the seam and D the distance
   the stitcher sets its seams for (D = ∞: the usual far setting, 1/D = 0). That is the angular error at the join, in
   pixels of the panorama at its sampling; it falls under one pixel beyond d = B⊥ / (1 px in radians) for D = ∞, and
   between 1/(1/D + a) and 1/(1/D − a) (a = 1 px / B⊥) for a nearer D. For a rig of cameras that look outwards a
   point nearer than D falls into the gap between the two images at the seam (a slice B⊥ · (1 − d/D) wide at the
   point is lost); a point beyond D is in both (doubled). With D = ∞ the lost slice is B⊥ wide at every distance, so a
   standing object narrower than B⊥ exactly on the seam can vanish whatever its distance.
   For a standing object (a person, 1.7 m by 0.5 m by default) at the seam's azimuth from the panorama centre the
   study finds the nearest distance from which one camera sees it whole when it stands on that camera's side of the
   seam (its edge on the seam line, every sample of a grid over it in the image and, with blocking, not hidden):
   nearer than that the panorama can only show it cut. And the blind wedge near the car between two cameras: the
   ground positions in the sector between their axes, outside the body's footprint, where no camera of the rig
   sees any part of the standing object (its area, and how far from the panorama centre it reaches).
6. The panorama map: an equirectangular image of how many cameras see each direction (0 red, 1 amber, 2 or more
   green; darker where the car hides a direction a camera would otherwise see) with the seams drawn, and a map of the
   best camera's sampling in pixels per degree against the panorama's.

Limits: the error at the join is the first-order (small-angle) figure, a stitcher's blending and its seam finding
(which moves a seam away from an object) are not modelled, and nor is the stitcher's own lens model; the vertical
sampling of an equirectangular image is compared, not its horizontal stretch towards the poles (1/cos of the
elevation); the ground is flat.

Frame: the vehicle's (ISO 8855, x forward, y left, z up, metres; azimuth from x towards y, elevation up positive).
Angles in degrees, sampling in px/deg, distances in metres.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .cache import ResultCache, design_key, safe_key

SCHEMA = 'vantage.stitch360/1'
FRAME = 'vehicle (ISO 8855, rear axle); azimuth from x (forward) towards y (left), elevation up positive'
CACHE_VERSION = 1
CACHE_KEPT = 4
DEG = math.pi / 180.0

HORIZON_STEP = 0.05             # degrees of azimuth between horizon samples
EL_STEP = 0.05                  # degrees of elevation between samples up and down
AZ_STEP = 0.5                   # degrees of azimuth between the columns of the up-and-down limits
MAP_STEP = 0.5                  # degrees per pixel of the panorama maps (720 x 360)
BLOCK_M = 200.0                 # a cube-map depth nearer than this along a direction is the car (directions at infinity)
WEDGE_RADIUS_M = 10.0           # the blind wedge is looked for this far round the panorama centre …
WEDGE_CELL_M = 0.05             # … on a plan grid this fine
OBJECT_ROWS = 9                 # samples up a standing object (ground to top)
OBJECT_COLS = 5                 # samples across it
SCAN_M = np.concatenate([np.arange(0.3, 5.0, 0.05), np.arange(5.0, 20.0, 0.25), np.arange(20.0, 60.001, 1.0)])

LIMITS = {'pano_width_px': (360, 32768), 'centre_x': (-50.0, 50.0), 'centre_y': (-50.0, 50.0),
          'centre_z': (-5.0, 10.0), 'stitch_m': (0.0, 10000.0), 'near_stitch_m': (0.3, 10000.0),
          'object_height_m': (0.1, 5.0), 'object_width_m': (0.05, 5.0), 'sphere_samples': (10_000, 1_000_000),
          'sky_min_deg': (-90.0, 90.0)}
INTS = ('pano_width_px', 'sphere_samples')
LISTS = {'distances_m': (0.3, 10000.0, 12), 'angles_deg': (0.0, 89.0, 8)}       # (lowest, highest, most entries)
MAX_TAGS = 32
ASSUMPTIONS = (
    'Directions at infinity for the horizon, the up-and-down limits and the sphere: the cameras\' offsets from each '
    'other enter only through the seams\' parallax.',
    'The error at a seam is first order: the baseline across the line of sight times |1/d − 1/D|.',
    'The panorama\'s sampling is its width / 360 px per degree, along the horizon and up and down; its stretch '
    'towards the poles is not counted.',
    'A standing object is a flat upright rectangle facing the panorama centre (default 1.7 m by 0.5 m, a person), '
    'standing on flat ground.',
)
LIMITS_TEXT = (
    'A stitcher\'s blending, its seam finding (which moves a seam off an object) and its own lens model are not '
    'modelled.',
    'The camera\'s sampling is its lens model\'s along the image\'s x axis; a calibrated lens\'s aspect is not '
    'counted.',
)


# =========================================================================== settings
def _float_list(v, lo, hi, most) -> list | None:
    if not isinstance(v, (list, tuple)):
        return None
    out = []
    for x in v[:64]:
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(round(min(max(f, lo), hi), 6))
    out = sorted(set(out))[:most]
    return out or None


@dataclass
class Stitch360Settings:
    cameras: list = field(default_factory=list)          # camera tags ([]: the cameras that spread round the car)
    pano_width_px: int = 5760                            # the panorama's width (5760: 16 px per degree)
    centre_auto: bool = True                             # the panorama centre is the cameras' centroid …
    centre_x: float = 0.0                                # … else this point (vehicle frame, m)
    centre_y: float = 0.0
    centre_z: float = 0.0
    stitch_m: float = 0.0                                # where the stitcher sets its seams (0: far, at infinity)
    near_stitch_m: float = 3.0                           # the same figures with the seams set this near
    distances_m: list = field(default_factory=lambda: [5.0, 10.0, 20.0, 50.0])    # the parallax table's distances
    angles_deg: list = field(default_factory=lambda: [0.0, 45.0, 60.0])           # off-axis angles of the sampling
    object_height_m: float = 1.7                         # the standing object (a person) …
    object_width_m: float = 0.5
    blocking: bool = True                                # the body, rig parts and housings block the cameras
    sphere_samples: int = 100_000                        # directions over the sphere
    sky_min_deg: float = 30.0                            # a finding when the sky limit drops under this somewhere

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d) -> 'Stitch360Settings':
        s = Stitch360Settings()
        d = d if isinstance(d, dict) else {}
        for k, (lo, hi) in LIMITS.items():
            if k in d:
                try:
                    x = float(d[k])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x):
                    x = min(max(x, lo), hi)
                    setattr(s, k, int(round(x)) if k in INTS else x)
        for k in ('centre_auto', 'blocking'):
            if isinstance(d.get(k), bool):
                setattr(s, k, d[k])
        for k, (lo, hi, most) in LISTS.items():
            v = _float_list(d.get(k), lo, hi, most)
            if v is not None:
                setattr(s, k, v)
        tags = d.get('cameras')
        if isinstance(tags, (list, tuple)):
            s.cameras = list(dict.fromkeys(str(t).strip()[:32] for t in tags[:MAX_TAGS]
                                           if isinstance(t, str) and t.strip()))
        return s

    @property
    def pano_ppd(self) -> float:
        return self.pano_width_px / 360.0


def settings_of(project) -> Stitch360Settings:
    return Stitch360Settings.from_dict(getattr(getattr(project, 'analysis', None), 'stitch360', None) or {})


# =========================================================================== geometry helpers
def dirs(az_deg, el_deg) -> np.ndarray:
    """Unit directions (…, 3) of azimuths and elevations in degrees (vehicle frame)."""
    az, el = np.radians(np.asarray(az_deg, float)), np.radians(np.asarray(el_deg, float))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def wrap(a):
    """An azimuth in [-180, 180)."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def axis_azimuth(cam) -> float:
    """The azimuth of a camera's optical axis (its yaw unless it looks straight up or down)."""
    from .mathutil import rot_zyx
    a = rot_zyx(cam.yaw, cam.pitch, cam.roll)[:, 0]          # the body x axis is the optical axis
    if math.hypot(a[0], a[1]) < 1e-6:
        return float(wrap(cam.yaw))
    return float(math.degrees(math.atan2(a[1], a[0])))


def _variant_of(project, variant=None):
    if variant is None:
        return project.variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    return variant


def _largest_gap(azs) -> float:
    a = np.sort(np.asarray(azs, float) % 360.0)
    if len(a) < 2:
        return 360.0
    return float(np.max(np.diff(np.concatenate([a, [a[0] + 360.0]]))))


def auto_cameras(project, variant=None) -> list:
    """The default cameras: of the visible cameras grouped by module and lens, the largest group whose axes spread
    round the car (no gap of more than 180° between two neighbours' azimuths); without one, every visible camera."""
    v = _variant_of(project, variant)
    cams = [c for c in v.cameras if c.visible]
    groups: dict = {}
    for c in cams:
        groups.setdefault((c.module_id, c.lens_id), []).append(c)
    spread = [g for g in groups.values() if len(g) >= 2 and _largest_gap([axis_azimuth(c) for c in g]) <= 180.0 + 1e-6]
    if not spread:
        return [c.tag for c in cams]
    best = max(spread, key=lambda g: (len(g), -_largest_gap([axis_azimuth(c) for c in g])))
    return [c.tag for c in cams if c in best]


def cameras_of(project, variant=None, settings: Stitch360Settings | None = None) -> list:
    """The cameras the study stitches: the settings' tags that name a visible camera, else auto_cameras."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    vis = [c for c in v.cameras if c.visible]
    tags = [t for t in st.cameras if any(c.tag == t for c in vis)] or auto_cameras(project, v)
    return [c for c in vis if c.tag in tags]


def centre_of(cams, settings: Stitch360Settings) -> np.ndarray:
    if settings.centre_auto and cams:
        return np.mean([c.pos() for c in cams], axis=0)
    return np.array([settings.centre_x, settings.centre_y, settings.centre_z], float)


def sampling(intr, theta) -> tuple:
    """(radial, tangential) angular sampling in px/deg at off-axis angles theta (radians)."""
    from .lens import dr_dtheta, r_of_theta
    t = np.maximum(np.asarray(theta, float), math.radians(1e-3))
    k = intr.radial
    rad = np.asarray(dr_dtheta(t, intr.f_mm, intr.projection, intr.kb, k), float) / intr.pixel_mm * DEG
    tan = np.asarray(r_of_theta(t, intr.f_mm, intr.projection, intr.kb, k), float) / intr.pixel_mm / np.sin(t) * DEG
    return rad, tan


def half_fov(intr) -> dict:
    """Off-axis angles (deg) at the image's edges and corner, from the lens model's inverse. h, v, d are the
    left edge at the centre row, the top edge at the centre column and the top-left corner."""
    mt = math.degrees(intr.max_theta)

    def th(u, v):
        _, t = intr.unproject(np.array([u], float), np.array([v], float))
        return min(math.degrees(float(t[0])), mt)
    left, right = th(0.0, intr.cy), th(float(intr.width), intr.cy)
    up, down = th(intr.cx, 0.0), th(intr.cx, float(intr.height))
    return {'h': left, 'v': up, 'd': th(0.0, 0.0), 'left': left, 'right': right, 'up': up, 'down': down,
            'image_circle': mt}


def one_px_band(across, inv_d, ppd) -> tuple:
    """(nearest, farthest) distance at which the join's error stays under 1 px (farthest None: to infinity)."""
    if across <= 1e-12:
        return 0.0, None
    a = math.radians(1.0 / ppd) / across
    lo = 1.0 / (inv_d + a)
    hi = None if inv_d - a <= 0 else 1.0 / (inv_d - a)
    return lo, hi


def join_error(across, d, inv_d, ppd) -> dict:
    """The angular error at a seam for a point at distance d with the seams set at 1/inv_d (first order)."""
    e = across * (1.0 / d - inv_d)
    deg = math.degrees(abs(e))
    return {'distance_m': d, 'deg': deg, 'px': deg * ppd, 'slice_m': abs(e) * d,
            'kind': 'lost' if e > 1e-12 else 'doubled' if e < -1e-12 else 'none'}


class _Cam:
    """One stitched camera: its pose, lens model and (with blocking) its occlusion cube map. pose: (R body to world,
    position) to use instead of the planned one (a measured pose: core.stitch_views)."""

    def __init__(self, project, cam, cube=None, pose=None):
        from .analysis import camera_frames
        from .lens import resolve
        from .mathutil import BODY_TO_OPTICAL
        self.cam, self.tag, self.uid = cam, cam.tag, cam.uid
        self.module, self.lens = project.module_for(cam), project.lens_for(cam)
        self.intr = resolve(self.module, self.lens)
        if pose is None:
            self.R, self.W2O = camera_frames(cam)
            self.pos = np.asarray(cam.pos(), float)
            self.axis = axis_azimuth(cam)
        else:
            self.R, self.pos = np.asarray(pose[0], float), np.asarray(pose[1], float)
            self.W2O = BODY_TO_OPTICAL @ self.R.T
            a = self.R[:, 0]
            self.axis = (float(math.degrees(math.atan2(a[1], a[0]))) if math.hypot(a[0], a[1]) >= 1e-6
                         else axis_azimuth(cam))
        self.cube = cube
        th = np.linspace(0.0, max(self.intr.max_theta, 1e-3), 2048)
        rad, tan = sampling(self.intr, th)
        self.th_tab, self.ppd_tab = th, np.minimum(rad, tan)

    def field(self, D):
        """(in the image, theta) of world directions D (K, 3)."""
        _, _, th, ok = self.intr.project_dirs(D @ self.W2O.T)
        return ok, th

    def clear(self, D):
        """Directions at infinity not hidden by the car (True without a cube map)."""
        if self.cube is None:
            return np.ones(len(D), bool)
        dep, _ = self.cube.lookup(D)
        return ~(dep < BLOCK_M)

    def sees_points(self, P, block):
        """World points P (K, 3) in the image and, with block, not hidden (core.analysis.eval_points' test)."""
        d = P - self.pos
        ok, _ = self.field(d)
        if block and self.cube is not None:
            dist = np.linalg.norm(d, axis=1)
            dep, _ = self.cube.lookup(d)
            ok &= dep > dist - (0.02 + 0.01 * dist)
        return ok

    def ppd(self, th):
        return np.interp(th, self.th_tab, self.ppd_tab)


def stitch_cameras(project, engine=None, variant=None, settings: Stitch360Settings | None = None,
                   poses=None) -> tuple:
    """(cameras, vehicle geometry or None, blocking on) as the study models them, for the live panorama stitcher
    (core.stitch_views): the settings' cameras, each with its occlusion cube map when blocking is on and there is a
    vehicle model. poses: uid -> (R body to world, position) to use instead of the planned ones (measured poses)."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    sel = cameras_of(project, v, st)
    vg, block = None, bool(st.blocking)
    if sel and getattr(getattr(project, 'vehicle', None), 'mesh', None) is not None:
        from .analysis import Engine
        engine = engine or Engine()
        vg = engine.vehicle_geom(project, v)
    if vg is None:
        block = False
    poses = poses or {}
    cams = []
    for c in sel:
        pose = poses.get(c.uid)
        pos = np.asarray(pose[1], float) if pose is not None else c.pos()
        cams.append(_Cam(project, c, engine.cube(pos, vg) if block else None, pose=pose))
    return cams, vg, block


def _seen(cams, D, block) -> tuple:
    """(free, blocked) bool (ncam, K): each camera's image holds the direction; and it is not hidden by the car."""
    free = np.zeros((len(cams), len(D)), bool)
    for k, c in enumerate(cams):
        free[k] = c.field(D)[0]
    if not block:
        return free, free
    blk = free.copy()
    for k, c in enumerate(cams):
        idx = np.nonzero(free[k])[0]
        if len(idx) and c.cube is not None:
            blk[k, idx] = c.clear(D[idx])
    return free, blk


def _runs(mask, az, step) -> list:
    """Contiguous runs of True round a circle of samples az (ascending, step apart): [(first, last, width, centre)]."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return []
    if mask.all():
        return [(float(az[0]), float(az[-1]), 360.0, None)]
    k0 = int(np.argmin(mask))                      # a False sample: no run crosses the start after the roll
    m, a = np.roll(mask, -k0), np.roll(az, -k0)
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    out = []
    for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        width = (e - s) * step
        out.append((float(a[s]), float(a[e - 1]), float(width), float(wrap(a[s] + (width - step) / 2.0))))
    return out


# =========================================================================== result
@dataclass
class Stitch360Result:
    settings: Stitch360Settings
    variant: str
    variant_uid: str
    centre: tuple
    pano_ppd: float
    blocking: bool                       # the body, rig parts and housings were counted
    cams: list                           # per camera: the row described in to_doc
    horizon: dict
    vertical: dict
    sphere: dict
    seams: list
    maps: dict                           # 'count_free', 'count' (uint8 360 x 720), 'ppd' (best, float32),
    #                                      'ppd_cams' (ncam x 360 x 720), 'az', 'el' (the pixel centres)
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    seconds: float = 0.0
    finished_at: float = 0.0


_CACHE = ResultCache(CACHE_KEPT, 'stitch360')


def cache_key(project, settings: Stitch360Settings | None = None, variant=None) -> str:
    """The design (cache.design_key: cameras, modules, lenses, calibrations, body, rig, housings) and the settings."""
    st = settings or settings_of(project)
    v = _variant_of(project, variant)
    return design_key(project, v, {'schema': SCHEMA, 'v': CACHE_VERSION, 'settings': st.to_dict()})


def cached(project, settings: Stitch360Settings | None = None, variant=None) -> Stitch360Result | None:
    return _CACHE.get(safe_key(cache_key, project, settings, variant, what='stitch360'))


def clear_cache():
    _CACHE.clear()


def run(project, engine=None, settings: Stitch360Settings | None = None, variant=None, progress=None, cancel=None,
        use_cache=True) -> Stitch360Result | None:
    """The study for a variant (default the active one). None when cancelled. Cached on cache_key."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    stop = cancel or (lambda: False)
    key = safe_key(cache_key, project, st, v, what='stitch360')
    if not use_cache:
        _CACHE.pop(key)

    def compute():
        return _run(project, engine, st, v, progress, stop)
    if key is None:
        return compute()
    return _CACHE.get_or_compute(key, compute)


def _run(project, engine, st: Stitch360Settings, v, progress, stop) -> Stitch360Result | None:
    t0 = time.perf_counter()

    def prog(f, text=''):
        if progress is not None:
            try:
                progress(min(max(float(f), 0.0), 1.0), text)
            except TypeError:
                progress(min(max(float(f), 0.0), 1.0))
    notes = []
    sel = cameras_of(project, v, st)
    missing = [t for t in st.cameras if not any(c.tag == t for c in sel)]
    if st.cameras and missing:
        notes.append('Not stitched (no visible camera with that tag): ' + ', '.join(missing)
                     + ('; the cameras were picked by their spread round the car instead.'
                        if not any(c.tag in st.cameras for c in sel) else '.'))
    vg, block = None, bool(st.blocking)
    if sel and getattr(getattr(project, 'vehicle', None), 'mesh', None) is not None:
        from .analysis import Engine
        engine = engine or Engine()
        vg = engine.vehicle_geom(project, v)
    if block and vg is None:
        block = False
        notes.append('No vehicle model: nothing blocks the cameras (the figures with blocking equal the free ones).')
    cams = [_Cam(project, c, engine.cube(c.pos(), vg) if block else None) for c in sel]
    C = centre_of(sel, st)
    ppd = st.pano_ppd
    out = Stitch360Result(settings=st, variant=v.name, variant_uid=v.uid, centre=tuple(float(x) for x in C),
                          pano_ppd=ppd, blocking=block, cams=[], horizon={}, vertical={}, sphere={}, seams=[],
                          maps={}, notes=notes)
    if not cams:
        out.notes.append('No visible camera to stitch.')
        out.seconds = time.perf_counter() - t0
        out.finished_at = time.time()
        return out
    prog(0.02, 'the cameras')
    out.cams = [_camera_row(c, st) for c in cams]
    if stop():
        return None
    prog(0.08, 'the horizon')
    out.horizon = _horizon(cams, block, ppd)
    for r, c in zip(out.cams, cams):
        r['horizon_deg'] = out.horizon['per_camera'][c.tag]['free_deg']
        r['horizon_blocked_deg'] = out.horizon['per_camera'][c.tag]['blocked_deg']
    if stop():
        return None
    prog(0.15, 'up and down')
    out.vertical = _vertical(cams, block, stop, lambda f: prog(0.15 + 0.35 * f, 'up and down'))
    if out.vertical is None or stop():
        return None
    for r in out.cams:
        r['vertical'] = out.vertical['per_camera'][r['tag']]
    prog(0.5, 'the sphere')
    out.sphere = _sphere(cams, block, st.sphere_samples)
    if stop():
        return None
    prog(0.6, 'the panorama maps')
    out.maps = _maps(cams, block, stop)
    if out.maps is None or stop():
        return None
    _sampling_figures(out)
    prog(0.75, 'the seams')
    out.seams = _seams(cams, out.horizon, C, st, block, vg, stop)
    if out.seams is None:
        return None
    out.findings = _findings(out)
    if any(s['parallax'][0]['rows'] and any(r['vanishes'] for r in s['parallax'][0]['rows']) for s in out.seams):
        names = [s['pair'] for s in out.seams if any(r['vanishes'] for r in s['parallax'][0]['rows'])]
        out.notes.append(f'With the seams set {_stitch_word(st.stitch_m)} a {st.object_width_m:g} m wide object '
                         f'standing exactly on the seam can drop out of the panorama at {", ".join(names)}: the slice '
                         'lost at the join is wider than the object. A stitcher that moves its seams off objects '
                         'avoids it; a nearer stitch distance narrows the slice.')
    prog(1.0)
    out.seconds = time.perf_counter() - t0
    out.finished_at = time.time()
    return out


def _stitch_word(d) -> str:
    return 'far (at infinity)' if not d else f'at {d:g} m'


def _camera_row(c: _Cam, st: Stitch360Settings) -> dict:
    intr = c.intr
    hf = half_fov(intr)
    rows = []
    for a in st.angles_deg:
        if math.radians(a) > intr.max_theta + 1e-9:
            rows.append({'angle_deg': a, 'radial': None, 'tangential': None, 'note': 'outside the image circle'})
            continue
        rad, tan = sampling(intr, math.radians(a))
        rows.append({'angle_deg': a, 'radial': float(rad), 'tangential': float(tan)})
    th = np.radians(np.arange(0.0, min(hf['d'], hf['image_circle']) + 1e-9, 0.1))
    s = np.minimum(*sampling(intr, th))
    under = s < st.pano_ppd
    deg = np.degrees(th)
    d = np.diff(np.concatenate([[0], under.astype(np.int8), [0]]))
    spans = [[float(deg[a]), float(deg[b - 1])] for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
    return {'tag': c.tag, 'uid': c.uid, 'name': c.cam.name, 'module': c.module.name, 'lens': c.lens.name,
            'lens_id': c.cam.lens_id, 'calibrated': bool(c.cam.calib),
            'position': [float(x) for x in c.pos], 'yaw': float(c.cam.yaw), 'pitch': float(c.cam.pitch),
            'roll': float(c.cam.roll), 'axis_azimuth': c.axis,
            'image': [int(intr.width), int(intr.height)], 'f_px': float(intr.f_px), 'projection': intr.projection,
            'half_fov': hf, 'sampling': rows,
            'sampling_centre': float(s[0]) if len(s) else None,
            'under_samples_deg': spans,                     # off-axis spans [from, to] under the panorama's
            'under_samples_everywhere': bool(under.all()) if len(under) else False,
            'basis': 'the calibrated unit lens' if c.cam.calib else 'the library lens model'}


def _horizon(cams, block, ppd) -> dict:
    az = np.arange(-180.0, 180.0, HORIZON_STEP)
    D = dirs(az, np.zeros_like(az))
    free, blk = _seen(cams, D, block)
    nf, nb = free.sum(0), blk.sum(0)
    best = np.zeros(len(az))
    for k, c in enumerate(cams):
        ok, th = c.field(D)
        best = np.where(blk[k], np.maximum(best, c.ppd(th)), best)
    per = {c.tag: {'free_deg': float(free[k].sum() * HORIZON_STEP), 'blocked_deg': float(blk[k].sum() * HORIZON_STEP)}
           for k, c in enumerate(cams)}

    def gaps(n):
        return [{'from_az': r[0], 'to_az': r[1], 'width_deg': r[2], 'centre_az': r[3]}
                for r in _runs(n == 0, az, HORIZON_STEP)]
    seen = best > 0
    return {'az': az, 'free': free, 'blocked': blk, 'count_free': nf, 'count': nb, 'best_ppd': best,
            'per_camera': per,
            'two_or_more_free_deg': float((nf >= 2).sum() * HORIZON_STEP),
            'two_or_more_deg': float((nb >= 2).sum() * HORIZON_STEP),
            'min_cameras_free': int(nf.min()), 'min_cameras': int(nb.min()),
            'gaps_free': gaps(nf), 'gaps': gaps(nb),
            'best_ppd_median': float(np.median(best[seen])) if seen.any() else 0.0,
            'best_ppd_min': float(best[seen].min()) if seen.any() else 0.0,
            'under_deg': float(((best < ppd) & seen).sum() * HORIZON_STEP)}


def _limits(any_seen, el) -> tuple:
    """(top, bottom) elevation per column of a (nel, ncol) mask; NaN where nothing is seen."""
    top = np.where(any_seen, el[:, None], -np.inf).max(0)
    bot = np.where(any_seen, el[:, None], np.inf).min(0)
    top[~np.isfinite(top)] = np.nan
    bot[~np.isfinite(bot)] = np.nan
    return top, bot


def _vertical(cams, block, stop, prog) -> dict | None:
    el = np.arange(-90.0, 90.001, EL_STEP)
    per = {}
    for c in cams:
        f, b = _seen([c], dirs(np.full_like(el, c.axis), el), block)
        row = {'azimuth': c.axis}
        for name, m in (('free', f[0]), ('blocked', b[0])):
            row[name] = ({'top': float(el[m].max()), 'bottom': float(el[m].min())} if m.any()
                         else {'top': None, 'bottom': None})
        per[c.tag] = row
    cols = np.arange(-180.0, 180.0, AZ_STEP)
    tops = {'free': np.full(len(cols), np.nan), 'blocked': np.full(len(cols), np.nan)}
    bots = {'free': np.full(len(cols), np.nan), 'blocked': np.full(len(cols), np.nan)}
    chunk = 24
    for s in range(0, len(cols), chunk):
        if stop():
            return None
        cc = cols[s:s + chunk]
        AZ, EL = np.meshgrid(cc, el)
        f, b = _seen(cams, dirs(AZ.ravel(), EL.ravel()), block)
        for name, m in (('free', f), ('blocked', b)):
            t, bo = _limits(m.any(0).reshape(AZ.shape), el)
            tops[name][s:s + chunk], bots[name][s:s + chunk] = t, bo
        prog((s + chunk) / len(cols))
    out = {'az': cols, 'el_step': EL_STEP, 'az_step': AZ_STEP, 'per_camera': per}
    for name in ('free', 'blocked'):
        t, bo = tops[name], bots[name]
        ok_t, ok_b = np.isfinite(t), np.isfinite(bo)
        lo = int(np.nanargmin(t)) if ok_t.any() else None
        hi = int(np.nanargmax(bo)) if ok_b.any() else None
        out[name] = {'top': t, 'bottom': bo,
                     'lowest_sky': None if lo is None else {'el': float(t[lo]), 'az': float(cols[lo])},
                     'highest_road': None if hi is None else {'el': float(bo[hi]), 'az': float(cols[hi])},
                     'columns_unseen': int((~ok_t).sum())}
    return out


def fibonacci_sphere(n) -> np.ndarray:
    """n equal-area directions over the sphere (the golden-angle spiral)."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    ph = math.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], -1)


def _sphere(cams, block, n) -> dict:
    D = fibonacci_sphere(int(n))
    f, b = _seen(cams, D, block)
    nf, nb = f.sum(0), b.sum(0)
    return {'samples': int(n), 'seen_free': float((nf >= 1).mean()), 'two_free': float((nf >= 2).mean()),
            'seen': float((nb >= 1).mean()), 'two': float((nb >= 2).mean()),
            'per_camera': {c.tag: {'free': float(f[k].mean()), 'blocked': float(b[k].mean())}
                           for k, c in enumerate(cams)}}


def map_axes() -> tuple:
    """The panorama maps' pixel centres: azimuths left to right (+180 at the left edge: the car's left is on the
    left, forward in the middle) and elevations top to bottom."""
    az = 180.0 - MAP_STEP * (np.arange(int(360 / MAP_STEP)) + 0.5)
    el = 90.0 - MAP_STEP * (np.arange(int(180 / MAP_STEP)) + 0.5)
    return az, el


def _maps(cams, block, stop) -> dict | None:
    az, el = map_axes()
    AZ, EL = np.meshgrid(az, el)
    D = dirs(AZ.ravel(), EL.ravel())
    nf = np.zeros(len(D), np.uint8)
    nb = np.zeros(len(D), np.uint8)
    best = np.zeros(len(D), np.float32)
    per = np.zeros((len(cams), len(D)), np.float32)
    for k, c in enumerate(cams):
        if stop():
            return None
        ok, th = c.field(D)
        clear = ok.copy()
        if block and c.cube is not None:
            idx = np.nonzero(ok)[0]
            clear[idx] = c.clear(D[idx])
        nf += ok
        nb += clear
        p = np.where(clear, c.ppd(th), 0.0).astype(np.float32)
        per[k] = p
        best = np.maximum(best, p)
    shape = AZ.shape
    return {'az': az, 'el': el, 'count_free': nf.reshape(shape), 'count': nb.reshape(shape),
            'ppd': best.reshape(shape), 'ppd_cams': per.reshape((len(cams),) + shape)}


def _sampling_figures(out: Stitch360Result):
    m = out.maps
    w = np.cos(np.radians(m['el']))[:, None] * np.ones_like(m['ppd'])
    seen = m['count'] > 0
    tot = float((w * seen).sum())
    under = seen & (m['ppd'] < out.pano_ppd)
    out.sphere['under_sampled_share'] = float((w * under).sum() / tot) if tot > 0 else 0.0
    med = out.horizon['best_ppd_median']
    out.horizon['matching_width_px'] = int(round(360.0 * med / 2.0) * 2) if med > 0 else 0


# =========================================================================== seams
def seam_order(cams) -> list:
    """The cameras' indices round the car by the azimuth of their axes (anticlockwise from behind): seam k joins
    order[k] and order[k + 1]."""
    return sorted(range(len(cams)), key=lambda k: cams[k].axis)


def _seam_row(cams, hz, ia, ib) -> tuple:
    """(row, arc): where the seam between cameras ia and ib (ib next anticlockwise) goes on the horizon (the middle
    of their overlap, else of the gap between them) and the arc from ia's axis to ib's."""
    az = hz['az']
    A, B = cams[ia], cams[ib]
    arc = (B.axis - A.axis) % 360.0
    if arc < 1e-6:
        arc = 360.0
    rel = (az - A.axis) % 360.0
    inarc = rel <= arc
    sa, sb = hz['free'][ia] & inarc, hz['free'][ib] & inarc
    both = sa & sb
    row = {'pair': f'{A.tag}–{B.tag}', 'cameras': [A.tag, B.tag]}
    if both.any():
        lo, hi = float(rel[both].min()), float(rel[both].max())
        row.update(azimuth=float(wrap(A.axis + (lo + hi) / 2.0)), overlap_deg=float(both.sum() * HORIZON_STEP),
                   overlap_from_az=float(wrap(A.axis + lo)), overlap_to_az=float(wrap(A.axis + hi)), gap_deg=0.0)
    else:
        ea = float(rel[sa].max()) if sa.any() else 0.0
        eb = float(rel[sb].min()) if sb.any() else arc
        row.update(azimuth=float(wrap(A.axis + (ea + eb) / 2.0)), overlap_deg=0.0, overlap_from_az=None,
                   overlap_to_az=None, gap_deg=max(0.0, eb - ea - HORIZON_STEP))
    row['overlap_blocked_deg'] = float((hz['blocked'][ia] & hz['blocked'][ib] & inarc).sum() * HORIZON_STEP)
    return row, arc


def seam_azimuths(cams, hz) -> list:
    """[(ia, ib, azimuth deg, pair)] of every seam round the car, in seam_order: the same seams the study reports
    (from its horizon pass, hz = _horizon(...)), which the live panorama stitcher (core.stitch_views) blends across."""
    if len(cams) < 2:
        return []
    order = seam_order(cams)
    out = []
    for i in range(len(order)):
        ia, ib = order[i], order[(i + 1) % len(order)]
        row, _ = _seam_row(cams, hz, ia, ib)
        out.append((ia, ib, row['azimuth'], row['pair']))
    return out


def _seams(cams, hz, C, st: Stitch360Settings, block, vg, stop) -> list | None:
    if len(cams) < 2:
        return []
    order = seam_order(cams)
    ppd = st.pano_ppd
    cases = [st.stitch_m] + ([st.near_stitch_m] if st.near_stitch_m != st.stitch_m else [])
    out = []
    for i in range(len(order)):
        if stop():
            return None
        ia, ib = order[i], order[(i + 1) % len(order)]
        A, B = cams[ia], cams[ib]
        row, arc = _seam_row(cams, hz, ia, ib)
        u = dirs(row['azimuth'], 0.0)
        Bv = A.pos - B.pos
        across = float(np.linalg.norm(Bv - (Bv @ u) * u))
        row.update(baseline_m=float(np.linalg.norm(Bv)), across_m=across)
        row['parallax'] = []
        for D in cases:
            inv = 0.0 if not D else 1.0 / D
            lo, hi = one_px_band(across, inv, ppd)
            rows = []
            for d in st.distances_m:
                r = join_error(across, d, inv, ppd)
                r['vanishes'] = r['kind'] == 'lost' and r['slice_m'] >= st.object_width_m
                rows.append(r)
            row['parallax'].append({'stitch_m': D, 'label': _stitch_word(D), 'under_1px_from_m': lo,
                                    'under_1px_to_m': hi, 'rows': rows})
        row['object'] = _object_at_seam(cams, A, B, row['azimuth'], C, st, block)
        row['wedge'] = _wedge(cams, A, B, arc, row['azimuth'], C, st, block, vg)
        out.append(row)
    return out


def _object_points(C, u, side, d, st) -> np.ndarray:
    """Samples over a standing object at distances d along u from the centre's foot, its edge on the seam line and
    the rest on `side` (a horizontal unit vector): (len(d), rows*cols, 3)."""
    lat = np.linspace(0.0, st.object_width_m, OBJECT_COLS)
    hs = np.linspace(0.0, st.object_height_m, OBJECT_ROWS)
    L, H = np.meshgrid(lat, hs)
    base = np.array([C[0], C[1], 0.0])
    P = (base[None, None] + np.asarray(d, float)[:, None, None] * u[None, None]
         + L.ravel()[None, :, None] * side[None, None])
    P[..., 2] = H.ravel()[None, :]
    return P


def _from(ok, d) -> float | None:
    """The nearest distance from which ok stays true out to the end of the scan (None: not at its end)."""
    if not ok[-1]:
        return None
    bad = np.nonzero(~ok)[0]
    return float(d[bad[-1] + 1]) if len(bad) else float(d[0])


def _object_at_seam(cams, A, B, seam_az, C, st, block) -> dict:
    u = dirs(seam_az, 0.0)
    out = {'height_m': st.object_height_m, 'width_m': st.object_width_m}
    for cam, side_az in ((A, seam_az - 90.0), (B, seam_az + 90.0)):     # A is clockwise of the seam, B anticlockwise
        P = _object_points(C, u, dirs(side_az, 0.0), SCAN_M, st)
        ok = cam.sees_points(P.reshape(-1, 3), block).reshape(P.shape[:2]).all(1)
        out[cam.tag] = {'whole_from_m': _from(ok, SCAN_M)}
    vals = [out[c.tag]['whole_from_m'] for c in (A, B) if out[c.tag]['whole_from_m'] is not None]
    out['whole_by_one_from_m'] = min(vals) if vals else None
    return out


def _wedge(cams, A, B, arc, seam_az, C, st, block, vg) -> dict:
    """Ground positions in the sector between A's and B's axes, outside the body's footprint: where no camera sees
    any part of the standing object (the blind wedge: it is lost), and where no one camera sees all of it (it is
    cut: the panorama can only show it in pieces or not at all), with how far each reaches from the centre."""
    g = np.arange(-WEDGE_RADIUS_M, WEDGE_RADIUS_M + 1e-9, WEDGE_CELL_M)
    X, Y = np.meshgrid(C[0] + g, C[1] + g)
    dx, dy = X - C[0], Y - C[1]
    r = np.hypot(dx, dy)
    rel = (np.degrees(np.arctan2(dy, dx)) - A.axis) % 360.0
    m = (r <= WEDGE_RADIUS_M) & (rel <= arc) & (r > 0)
    lo = hi = None
    if vg is not None:
        lo, hi = vg.bbox
        m &= ~((X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1]))
    lost, cut = _pole_cells(cams, X[m], Y[m], st, block)
    rr = r[m]
    # along the seam line: from where (outside the body) a pole on it is seen at all, and seen whole by one camera
    d = np.arange(0.05, WEDGE_RADIUS_M + 1e-9, WEDGE_CELL_M)
    u = dirs(seam_az, 0.0)
    px, py = C[0] + d * u[0], C[1] + d * u[1]
    body = np.zeros(len(d), bool) if lo is None else (px >= lo[0]) & (px <= hi[0]) & (py >= lo[1]) & (py <= hi[1])
    l_lost, l_cut = _pole_cells(cams, px, py, st, block)
    first = float(d[np.nonzero(body)[0][-1] + 1]) if body.any() and not body[-1] else float(d[0])   # out of the body

    def beyond_body(x):
        return None if x is None else max(x, first)
    a = WEDGE_CELL_M ** 2
    return {'area_m2': float(lost.sum() * a), 'depth_m': float(rr[lost].max()) if lost.any() else 0.0,
            'cut_area_m2': float(cut.sum() * a), 'cut_depth_m': float(rr[cut].max()) if cut.any() else 0.0,
            'seam_seen_from_m': beyond_body(_from(~l_lost | body, d)),
            'seam_whole_from_m': beyond_body(_from(~l_cut | body, d)),
            'within_m': WEDGE_RADIUS_M}


def _pole_cells(cams, xs, ys, st, block) -> tuple:
    """(lost, cut) per ground position: an upright pole of the object's height there is seen by no camera at all,
    or seen whole by none."""
    hs = np.linspace(0.0, st.object_height_m, OBJECT_ROWS)
    P = np.stack([np.repeat(xs, len(hs)), np.repeat(ys, len(hs)), np.tile(hs, len(xs))], -1)
    anyp = np.zeros(len(xs), bool)
    whole = np.zeros(len(xs), bool)
    for c in cams:
        ok = c.sees_points(P, block).reshape(len(xs), len(hs))
        anyp |= ok.any(1)
        whole |= ok.all(1)
    return ~anyp, ~whole


# =========================================================================== findings and issues
def _findings(out: Stitch360Result) -> list:
    st, hz, found = out.settings, out.horizon, []
    uids = [r['uid'] for r in out.cams]
    for g in hz['gaps_free']:
        found.append({'severity': 'serious', 'kind': 'gap', 'uids': uids,
                      'message': (f'360 video: no camera sees the horizon from azimuth {g["from_az"]:+.1f}° to '
                                  f'{g["to_az"]:+.1f}° ({g["width_deg"]:.1f}°): the panorama has a hole there. '
                                  'Turn the cameras next to it towards it or add one.')})
    if out.blocking:
        free_set = {(round(g['from_az'], 1), round(g['to_az'], 1)) for g in hz['gaps_free']}
        for g in hz['gaps']:
            if (round(g['from_az'], 1), round(g['to_az'], 1)) in free_set:
                continue
            found.append({'severity': 'warning', 'kind': 'gap_blocked', 'uids': uids,
                          'message': (f'360 video: the body, a rig part or a housing hides the horizon from azimuth '
                                      f'{g["from_az"]:+.1f}° to {g["to_az"]:+.1f}° ({g["width_deg"]:.1f}°) from every '
                                      'camera that would see it.')})
    vk = 'blocked' if out.blocking else 'free'
    sky = out.vertical[vk]['lowest_sky']
    if sky is not None and sky['el'] < st.sky_min_deg:
        found.append({'severity': 'warning', 'kind': 'sky', 'uids': uids,
                      'message': (f'360 video: the sky is seen only up to {sky["el"]:+.1f}° at azimuth '
                                  f'{sky["az"]:+.1f}°, under the {st.sky_min_deg:g}° asked for; above it the panorama '
                                  'is empty (a camera looking up, e.g. a 360 camera on a mast, fills it).')})
    med = hz['best_ppd_median']
    if 0 < med < out.pano_ppd:
        found.append({'severity': 'warning', 'kind': 'under_sampled', 'uids': uids,
                      'message': (f'360 video: a {st.pano_width_px} px wide panorama asks for {out.pano_ppd:.1f} px '
                                  f'per degree; round the horizon the best camera gives {med:.1f} (median, lowest '
                                  f'{hz["best_ppd_min"]:.1f}), and {100 * out.sphere["under_sampled_share"]:.0f} % of '
                                  f'what the rig sees is under-sampled. About {hz["matching_width_px"]} px wide matches '
                                  'the cameras; wider only interpolates.')})
    return found


def issues(project, vg=None) -> list:
    """For the Issues list, from the cached result only (nothing when the study has not run for this design)."""
    from .rules import Issue
    v = project.variant
    if not any(c.visible for c in v.cameras):
        return []
    res = cached(project, None, v)
    if res is None:
        return []
    tags = ', '.join(r['tag'] for r in res.cams) or '—'
    return [Issue(f['severity'], f['message'], tags, list(f.get('uids') or []), 'stitch360') for f in res.findings]


# =========================================================================== documents and files
def _r(v, nd=3):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, nd) if math.isfinite(f) else None


def text(res: Stitch360Result) -> str:
    if not res.cams:
        return 'No visible camera to stitch.'
    hz, sp = res.horizon, res.sphere
    vk = 'blocked' if res.blocking else 'free'
    sky, road = res.vertical[vk]['lowest_sky'], res.vertical[vk]['highest_road']
    gap = (f'{len(hz["gaps"])} gap(s) on the horizon' if hz['gaps'] else 'no gap on the horizon')
    s = (f'{len(res.cams)} cameras: {gap}, {hz["two_or_more_deg"]:.1f}° of it seen by two; '
         f'{100 * sp["seen"]:.1f} % of the sphere seen, {100 * sp["two"]:.1f} % by two or more')
    if res.blocking:
        s += f' (free of the car {100 * sp["seen_free"]:.1f} % / {100 * sp["two_free"]:.1f} %)'
    if sky is not None and road is not None:
        s += f'; sky limit down to {sky["el"]:+.1f}°, road limit up to {road["el"]:+.1f}°'
    return s + '.'


def _seam_summary(s: dict) -> dict:
    return {'pair': s['pair'], 'azimuth': _r(s['azimuth'], 2), 'overlap_deg': _r(s['overlap_deg'], 2),
            'gap_deg': _r(s['gap_deg'], 2), 'baseline_m': _r(s['baseline_m'], 3), 'across_m': _r(s['across_m'], 3),
            'parallax': [{'stitch': p['label'], 'under_1px_from_m': _r(p['under_1px_from_m'], 1),
                          'under_1px_to_m': _r(p['under_1px_to_m'], 1),
                          'px': {f'{r["distance_m"]:g} m': _r(r['px'], 1) for r in p['rows']},
                          'lost_or_doubled': {f'{r["distance_m"]:g} m': r['kind'] for r in p['rows']}}
                         for p in s['parallax']],
            'object_whole_from_m': {k: _r(v['whole_from_m'], 2) for k, v in s['object'].items()
                                    if isinstance(v, dict)},
            'blind_wedge': {k: _r(s['wedge'][k], 2) for k in ('area_m2', 'depth_m', 'cut_area_m2', 'cut_depth_m',
                                                               'seam_seen_from_m', 'seam_whole_from_m')}}


def summary(res: Stitch360Result) -> dict:
    """The compact result for the assistant and the batch's printout."""
    vk = 'blocked' if res.blocking else 'free'
    hz = res.horizon or {}
    return {
        'schema': SCHEMA, 'variant': res.variant, 'text': text(res), 'blocking': res.blocking,
        'cameras_stitched': [r['tag'] for r in res.cams], 'centre': [_r(x) for x in res.centre],
        'panorama': {'width_px': res.settings.pano_width_px, 'px_per_deg': _r(res.pano_ppd, 2),
                     'matching_width_px': hz.get('matching_width_px')},
        'cameras': [{'tag': r['tag'], 'lens': r['lens'], 'basis': r['basis'],
                     'half_fov_deg': {k: _r(r['half_fov'][k], 2) for k in ('h', 'v', 'd')},
                     'px_per_deg': [{'angle_deg': s['angle_deg'], 'radial': _r(s['radial'], 2),
                                     'tangential': _r(s['tangential'], 2)} for s in r['sampling']],
                     'under_samples_deg': [[_r(a, 1), _r(b, 1)] for a, b in r['under_samples_deg']],
                     'horizon_deg': _r(r.get('horizon_deg'), 1),
                     'vertical_at_centre_column': r.get('vertical', {}).get(vk)} for r in res.cams],
        'horizon': {'two_or_more_deg': _r(hz.get('two_or_more_deg'), 1),
                    'two_or_more_free_deg': _r(hz.get('two_or_more_free_deg'), 1),
                    'gaps': [{k: _r(v, 1) for k, v in g.items()} for g in hz.get('gaps', [])],
                    'best_px_per_deg_median': _r(hz.get('best_ppd_median'), 2)},
        'up_and_down': {k: res.vertical[k]['lowest_sky'] and {
            'lowest_sky': res.vertical[k]['lowest_sky'], 'highest_road': res.vertical[k]['highest_road']}
            for k in ('free', 'blocked')} if res.vertical else {},
        'sphere': {k: _r(v, 4) for k, v in res.sphere.items() if k in ('seen', 'two', 'seen_free', 'two_free',
                                                                          'under_sampled_share')},
        'seams': [_seam_summary(s) for s in res.seams],
        'findings': [{k: v for k, v in f.items() if k != 'uids'} for f in res.findings],
        'assumed': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT), 'notes': list(res.notes),
        'seconds': _r(res.seconds, 2)}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _r(o, 5)
    return o


def to_doc(res: Stitch360Result, project=None) -> dict:
    hz = {k: v for k, v in (res.horizon or {}).items() if not isinstance(v, np.ndarray)}
    vt = {}
    if res.vertical:
        vt = {'el_step': res.vertical['el_step'], 'az_step': res.vertical['az_step'],
              'per_camera': res.vertical['per_camera'],
              **{k: {kk: vv for kk, vv in res.vertical[k].items() if kk not in ('top', 'bottom')}
                 for k in ('free', 'blocked')}}
    return _clean({
        'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': res.variant, 'frame': FRAME,
        'units': {'angle': 'deg', 'sampling': 'px/deg', 'distance': 'm', 'share': '0..1'},
        'settings': res.settings.to_dict(), 'text': text(res), 'blocking': res.blocking,
        'centre': list(res.centre), 'pano_px_per_deg': res.pano_ppd,
        'method': __doc__.split('Frame: the vehicle')[0].strip(),
        'assumptions': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT),
        'cameras': res.cams, 'horizon': hz, 'up_and_down': vt, 'sphere': res.sphere, 'seams': res.seams,
        'findings': res.findings, 'notes': list(res.notes), 'seconds': _r(res.seconds, 2)})


def cameras_csv(res: Stitch360Result) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    angles = res.settings.angles_deg
    w.writerow(['camera', 'lens', 'basis', 'half_fov_h_deg', 'half_fov_v_deg', 'half_fov_d_deg', 'horizon_deg',
                'horizon_blocked_deg', 'top_deg', 'bottom_deg', 'under_samples_deg']
               + [f'{k}_{a:g}deg_px_per_deg' for a in angles for k in ('radial', 'tangential')])
    vk = 'blocked' if res.blocking else 'free'
    for r in res.cams:
        v = r.get('vertical', {}).get(vk) or {}
        w.writerow([r['tag'], r['lens'], r['basis'], _r(r['half_fov']['h']), _r(r['half_fov']['v']),
                    _r(r['half_fov']['d']), _r(r.get('horizon_deg')), _r(r.get('horizon_blocked_deg')),
                    _r(v.get('top')), _r(v.get('bottom')),
                    ' '.join(f'{a:.1f}-{b:.1f}' for a, b in r['under_samples_deg'])]
                   + [_r(s[k]) for s in r['sampling'] for k in ('radial', 'tangential')])
    return buf.getvalue()


def seams_csv(res: Stitch360Result) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['seam', 'azimuth_deg', 'overlap_deg', 'gap_deg', 'baseline_m', 'across_m', 'stitch', 'distance_m',
                'error_deg', 'error_px', 'lost_or_doubled', 'slice_m', 'object_vanishes', 'under_1px_from_m',
                'under_1px_to_m'])
    for s in res.seams:
        for p in s['parallax']:
            for r in p['rows']:
                w.writerow([s['pair'], _r(s['azimuth'], 2), _r(s['overlap_deg'], 2), _r(s['gap_deg'], 2),
                            _r(s['baseline_m'], 4), _r(s['across_m'], 4), p['label'], r['distance_m'],
                            _r(r['deg'], 4), _r(r['px'], 2), r['kind'], _r(r['slice_m'], 3), r['vanishes'],
                            _r(p['under_1px_from_m'], 1), _r(p['under_1px_to_m'], 1)])
    return buf.getvalue()


def horizon_csv(res: Stitch360Result) -> str:
    """Every horizon sample: how many cameras see it (free and with blocking), the best sampling, each camera."""
    buf = io.StringIO()
    w = csv.writer(buf)
    tags = [r['tag'] for r in res.cams]
    w.writerow(['azimuth_deg', 'cameras_free', 'cameras', 'best_px_per_deg'] + tags)
    hz = res.horizon
    if not hz:
        return buf.getvalue()
    for i, a in enumerate(hz['az']):
        w.writerow([round(float(a), 3), int(hz['count_free'][i]), int(hz['count'][i]), _r(hz['best_ppd'][i], 2)]
                   + [int(hz['blocked'][k, i]) for k in range(len(tags))])
    return buf.getvalue()


def vertical_csv(res: Stitch360Result) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['azimuth_deg', 'top_free_deg', 'bottom_free_deg', 'top_deg', 'bottom_deg'])
    vt = res.vertical
    if not vt:
        return buf.getvalue()
    for i, a in enumerate(vt['az']):
        w.writerow([float(a), _r(vt['free']['top'][i], 2), _r(vt['free']['bottom'][i], 2),
                    _r(vt['blocked']['top'][i], 2), _r(vt['blocked']['bottom'][i], 2)])
    return buf.getvalue()


# the coverage map's colours (BGR): no camera, one, two or more; darker where the car hides a camera's view
COUNT_COLOURS = (('seen by no camera', (60, 60, 220)), ('one camera', (40, 170, 240)),
                 ('two or more', (110, 180, 70)))
HIDDEN_SHADE = 0.55


def _col(az) -> float:
    """The map column (pixels, fractional) of an azimuth."""
    return ((180.0 - float(wrap(az))) % 360.0) / MAP_STEP


def coverage_image(res: Stitch360Result) -> np.ndarray:
    """The equirectangular map of how many cameras see each direction (BGR, 360 x 720), seams as white lines."""
    m = res.maps
    n, nf = m['count'], m['count_free']
    img = np.empty(n.shape + (3,), np.uint8)
    for k, (_, col) in enumerate(COUNT_COLOURS):
        img[np.minimum(n, 2) == k] = col
    hid = n < nf
    img[hid] = (img[hid] * HIDDEN_SHADE).astype(np.uint8)
    _grid(img)
    _seam_lines(img, res)
    return img


def ppd_image(res: Stitch360Result, camera: str | None = None) -> np.ndarray:
    """The best camera's sampling per direction (or one camera's), BGR: viridis from 0 to 1.5 x the panorama's
    px/deg, hatched where under the panorama's, black where no camera sees."""
    import cv2
    m = res.maps
    a = m['ppd']
    if camera:
        k = next((i for i, r in enumerate(res.cams) if r['tag'] == camera), None)
        if k is not None:
            a = m['ppd_cams'][k]
    top = 1.5 * res.pano_ppd
    v = np.clip(a / top * 255.0, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(v, cv2.COLORMAP_VIRIDIS)
    yy, xx = np.indices(a.shape)
    under = (a > 0) & (a < res.pano_ppd) & ((xx + yy) % 6 == 0)
    img[under] = (30, 30, 30)
    img[a <= 0] = (0, 0, 0)
    _grid(img)
    _seam_lines(img, res)
    return img


def _seam_lines(img, res):
    for s in res.seams:
        c = int(round(_col(s['azimuth'])))
        img[:, min(max(c, 0), img.shape[1] - 1)] = (255, 255, 255)


def _grid(img):
    """Faint lines every 45° of azimuth and 30° of elevation, the horizon stronger."""
    h, w = img.shape[:2]
    for a in range(-135, 181, 45):
        c = int(round(_col(a))) % w
        img[:, c] = (img[:, c] * 0.7 + 255 * 0.3).astype(np.uint8)
    for e in (-60, -30, 30, 60):
        r = int(round((90 - e) / MAP_STEP))
        img[r] = (img[r] * 0.7 + 255 * 0.3).astype(np.uint8)
    r0 = int(round(90 / MAP_STEP))
    img[r0] = (img[r0] * 0.4 + 255 * 0.6).astype(np.uint8)


def _png(img, title, legend, res) -> bytes:
    import cv2
    from .pngtext import put_text
    big = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    H, W = big.shape[:2]
    out = np.full((H + 40 + 20 * (len(legend) + 1), W, 3), 255, np.uint8)
    out[:H] = big
    font = cv2.FONT_HERSHEY_SIMPLEX
    for a in range(-180, 181, 45):
        x = min(int(round(_col(a) * 2)), W - 30) if a != -180 else W - 30
        put_text(out, f'{a:+d}', (max(x - 12, 2), H + 14), font, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
    for s in res.seams:
        x = int(round(_col(s['azimuth']) * 2))
        put_text(out, s['pair'], (min(max(x + 3, 2), W - 70), 14), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    y = H + 34
    put_text(out, title, (8, y), font, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    for k, (label, col) in enumerate(legend):
        yy = y + 20 * (k + 1)
        if col is not None:
            cv2.rectangle(out, (8, yy - 10), (20, yy + 2), col, -1)
        put_text(out, label, (28, yy), font, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    return cv2.imencode('.png', out)[1].tobytes()


def coverage_png(res: Stitch360Result) -> bytes:
    legend = [(t, c) for t, c in COUNT_COLOURS] + [
        ('darker: the body, a rig part or a housing hides it from a camera that would see it'
         if res.blocking else 'nothing blocks (blocking off)', None)]
    return _png(coverage_image(res), f'{res.variant}: cameras seeing each direction (azimuth across, +180 at the '
                f'left, forward in the middle; elevation up), seams in white', legend, res)


def ppd_png(res: Stitch360Result) -> bytes:
    legend = [(f'colour: the best camera\'s px/deg, 0 (purple) to {1.5 * res.pano_ppd:.0f} (yellow)', None),
              (f'hatched: under the panorama\'s {res.pano_ppd:.1f} px/deg ({res.settings.pano_width_px} px wide); '
               'black: no camera', None)]
    return _png(ppd_image(res), f'{res.variant}: angular sampling of the best camera per direction', legend, res)


FILE_NAMES = ('stitch360.json', 'stitch360_cameras.csv', 'stitch360_seams.csv', 'stitch360_horizon.csv',
              'stitch360_up_down.csv', 'stitch360_coverage.png', 'stitch360_px_per_deg.png')


def export_names(project, variant=None) -> list:
    v = _variant_of(project, variant)
    return list(FILE_NAMES) if any(c.visible for c in v.cameras) else []


def files(res: Stitch360Result, project=None) -> list:
    out = [(FILE_NAMES[0], json.dumps(to_doc(res, project), indent=1, ensure_ascii=False).encode('utf-8')),
           (FILE_NAMES[1], cameras_csv(res).encode('utf-8')), (FILE_NAMES[2], seams_csv(res).encode('utf-8')),
           (FILE_NAMES[3], horizon_csv(res).encode('utf-8')), (FILE_NAMES[4], vertical_csv(res).encode('utf-8'))]
    if res.maps:
        out += [(FILE_NAMES[5], coverage_png(res)), (FILE_NAMES[6], ppd_png(res))]
    return out


def export(res: Stitch360Result, project, out_dir) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, data in files(res, project):
        p = os.path.join(out_dir, name)
        with open(p, 'wb') as fh:
            fh.write(data)
        paths.append(p)
    return paths


def export_preview(files_) -> str:
    doc = json.loads(files_[0][1])
    lines = [doc.get('text', '')]
    for s in doc.get('seams') or []:
        p = (s.get('parallax') or [{}])[0]
        px = ', '.join(f'{r["distance_m"]:g} m {r["px"]:.0f} px' for r in p.get('rows') or [])
        lines.append(f'{s["pair"]} at {s["azimuth"]:+.1f}°: overlap {s["overlap_deg"]:.1f}°, join error {px} '
                     f'({p.get("label", "")})')
    lines += [f'{f["severity"]}: {f["message"]}' for f in doc.get('findings') or []]
    return '\n'.join(lines)


# =========================================================================== batch (vantage/batch18.py)
def batch(project, eng, args, helpers) -> int:
    """--stitch360 [OUT.json|DIR]. 3: an azimuth of the horizon no stitched camera sees; 2: no visible camera."""
    import sys
    from ..batch18 import write
    if not any(c.visible for c in project.variant.cameras):
        print('360 stitch: no visible camera in the variant', file=sys.stderr)
        return 2
    d = settings_of(project).to_dict()
    if getattr(args, 'stitch360_width', None) is not None:
        d['pano_width_px'] = args.stitch360_width
    if getattr(args, 'stitch360_cameras', None):
        d['cameras'] = [t.strip() for t in str(args.stitch360_cameras).split(',') if t.strip()]
    if getattr(args, 'stitch360_stitch_m', None) is not None:
        d['stitch_m'] = args.stitch360_stitch_m
    res = run(project, eng, settings=Stitch360Settings.from_dict(d), progress=helpers['progress']('360 stitch'))
    print('', file=sys.stderr)
    write(lambda: to_doc(res, project), args.stitch360, helpers, '--stitch360', lambda dst: export(res, project, dst))
    print(f'360 stitch: {text(res)}', file=sys.stderr)
    for r in res.cams:
        hf = r['half_fov']
        print(f'  {r["tag"]:<4} half FOV {hf["h"]:.2f} / {hf["v"]:.2f} / {hf["d"]:.2f}°, horizon '
              f'{r.get("horizon_deg", 0):.1f}°, centre {r["sampling_centre"]:.2f} px/deg', file=sys.stderr)
    for s in res.seams:
        p = s['parallax'][0]
        px = ' / '.join(f'{x["px"]:.0f}' for x in p['rows'])
        print(f'  {s["pair"]:<7} at {s["azimuth"]:+.1f}°: overlap {s["overlap_deg"]:.1f}°, across {s["across_m"]:.3f} m, '
              f'{px} px at {", ".join(f"{d:g}" for d in res.settings.distances_m)} m, under 1 px from '
              f'{p["under_1px_from_m"]:.0f} m', file=sys.stderr)
    for f in res.findings:
        print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    return 3 if res.horizon.get('gaps_free') else 0
