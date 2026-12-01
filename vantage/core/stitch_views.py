"""Live stitched views as remap tables: the bird's-eye view, a 360 equirectangular panorama and views of the 3D bowl
from a virtual camera (round 20).

A view is a remap table (core.stitch.StitchLUT): for every output pixel and every camera, the sensor pixel to sample
(-1 where the camera does not contribute) and a weight, the weights of all cameras summing to 1 where the view is
covered. The stitchers that exist work for every view unchanged: core.stitch.stitch (exposure gains, multi-band
blending), the runtime's view_stitch.py (numpy and OpenCV, live sources) and bev_stitch.cpp (C++, --tables).

The bird's-eye view ('bev') is core.stitch.build_lut, unchanged: the ground round the car.

The panorama ('pano') is an equirectangular image in the vehicle frame (ISO 8855: x forward, y left, z up). Column u
of W is azimuth 180 − 360·(u + 0.5)/W degrees (forward in the middle, the car's left to the left, as a viewer turning
left sees it), row v of H = W/2 is elevation 90 − 180·(v + 0.5)/H degrees. Its centre, cameras, blocking and seam
distance D are the 360 stitch study's (core.stitch360: settings_of, cameras_of, centre_of, stitch_m), and so are its
seams (stitch360.seam_azimuths, from the study's horizon pass): the study's seams and the stitcher's are the same.
The surface the panorama is projected onto (params 'surface'): 'bowl' (the default when the project has a vehicle
body) intersects each direction from C with the project's bowl (core.bowl: floor, then wall; bowl.ray_hits) and the
cameras project that point, so the ground round the car and anything at the wall's distance line up across the seams;
above the rim the distance fades over RIM_FADE_DEG of elevation to the sphere's. 'sphere' uses the study's seam
distance D: with D = 0 (far, at infinity) each camera projects the pixel's direction itself; with a finite D it
projects the point C + D·direction. A camera's sample is hidden where its occlusion cube map has the body, a rig
part or a housing nearer than the point (than 200 m at infinity), as in the study. Each camera owns the azimuth
sector after the seam before it, a linear blend blend_deg wide (4°) goes across each seam, and near the zenith and
nadir (beyond pole_deg, 80°, fading in over the 5° before it) and wherever the owner cannot see, the cameras that see
the direction take it by their angular sampling (stitch360.sampling) to the 8th power, each faded in over
FEATHER_FRAC of its image from the edge: the best camera takes nearly all of it, and where two are close they blend
rather than meet at a hard edge. The outermost EDGE_FRAC of each image (8 px of 1920) is not used, so a smaller
frame is never sampled past its border. Where every camera that has the direction in its image is
hidden, the panorama shows the body as the best of them sees it (the roof, as a real stitcher shows it; weighed the
same soft way) and marks the pixels in `body` (meta body_shown), so a runtime can paint them over instead.

A bowl view ('bowl') is what a virtual camera sees of the bowl the camera images are projected onto (core.bowl: a flat
floor round the car out to a super-ellipse, then a wall z = height·u^power over reach_m, open beyond the rim): the 3D
surround view an in-car screen shows. The virtual camera is a pinhole (or an equidistant fisheye) at a preset pose
orbiting the body centre and looking at it ('top' straight down, 'front', 'rear', 'left', 'right' on that side, the
four corners 35° down; distances scale with bowl.footprint) or a pose of the user's. Each pixel's ray is intersected
with the bowl (bowl.ray_hits: marched, then bisected, against the same shape bowl.bowl_points describes) and
stitch.lut_for_points gives the tables of the hit points, with the analysis seams and blend as the bowl's texture
has. Rays that meet the vehicle first, or land on the floor under it, are `body`; a shaded car (the full vehicle mesh
with its rig parts drawn with a numpy z-buffer, its parts' colours, glass dark, smooth corner normals as the 3D view
shades it, Lambert lit; RGBA) is made to lay over them so the view shows no hole. Rays that
miss the bowl are empty.

Tables are cached (core.cache) on the design, the view and the poses used. Exports write one folder per view in the
generic table format vantage.view_lut/1, laid out as the bird's-eye files are so the reference stitchers read them.
"""
from __future__ import annotations

import io
import json
import math
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .cache import ResultCache, design_key, digest, safe_key
from .mathutil import BODY_TO_OPTICAL, euler_zyx, rot_zyx
from .stitch import StitchLUT, build_lut, file_tags, lut_for_points

SCHEMA = 'vantage.view_lut/1'
CACHE_VERSION = 1
CACHE_KEPT = 3                      # tables are large (a 3840-wide panorama of four cameras holds about 350 MB)
KINDS = ('bev', 'pano', 'bowl')
FRAME = 'ISO 8855, rear-axle origin on the ground; x forward, y left, z up; metres'

PANO_WIDTH, PANO_MIN, PANO_MAX = 3840, 1024, 7680
BLEND_DEG = 4.0
POLE_DEG = 80.0
POLE_FADE_DEG = 5.0
EDGE_FRAC = 0.004                   # a panorama leaves this share of the image width unused at each image edge: a frame
                                    # down to 1/8 of the sensor's size never samples past its border (a dark rim)
PANO_SURFACES = ('auto', 'sphere', 'bowl')      # auto: the bowl when the project has a vehicle body
RIM_FADE_DEG = 6.0                  # above the bowl's rim the distance fades out to the sphere's over this elevation
SOFT_POWER = 8.0                    # fall-backs weigh the cameras by (px/deg)^this: the best wins, with no hard edge
FEATHER_FRAC = 0.03                 # a camera's weight fades in over this share of the image width from its edge
PANO_CONVENTION = ('equirectangular, vehicle frame: column u of W is azimuth 180 - 360 (u + 0.5) / W deg (forward in '
                   'the middle, the car\'s left to the left), row v of H = W / 2 is elevation 90 - 180 (v + 0.5) / H '
                   'deg; azimuth from x (forward) towards y (left)')

BOWL_SIZE = (1280, 720)
BOWL_SIZE_MIN, BOWL_SIZE_MAX = 64, 3840
# preset -> (azimuth of the virtual camera round the body centre, degrees down to the body centre, horizontal FOV)
BOWL_PRESETS = {'top': (0.0, 90.0, 90.0), 'front': (0.0, 30.0, 70.0), 'rear': (180.0, 30.0, 70.0),
                'left': (90.0, 30.0, 70.0), 'right': (-90.0, 30.0, 70.0), 'front_left': (45.0, 35.0, 70.0),
                'front_right': (-45.0, 35.0, 70.0), 'rear_left': (135.0, 35.0, 70.0),
                'rear_right': (-135.0, 35.0, 70.0)}
ORBIT_SCALE = 3.1                   # orbit distance to the body centre: this × the larger half-extent of the footprint
TOP_MARGIN_M = 1.0                  # the top view frames the footprint with this much floor round it
CAR_RGB = (196, 200, 206)           # the overlay car's paint, lit by occlusion.LIGHT
PROJECTIONS = ('pinhole', 'fisheye')

BEV_RES = (0.005, 0.2, 0.02)        # (lowest, highest, default) metres per pixel
DEFAULT_VIEWS = ('pano', 'bowl:top', 'bowl:front_left', 'bowl:front_right', 'bowl:rear_left', 'bowl:rear_right')
MAX_VIEWS = 16


# =========================================================================== the view model
def _num(v, lo, hi, default):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return min(max(f, lo), hi) if math.isfinite(f) else default


def _name(v, default) -> str:
    s = re.sub(r'[^A-Za-z0-9_-]+', '_', str(v or '')).strip('_')[:40]
    return s or default


@dataclass
class ViewSpec:
    """One stitched view: kind 'bev', 'pano' or 'bowl', a name (its folder and files), the output size and the kind's
    parameters (see from_dict; the bird's-eye view's size follows from the ground extent and res_m)."""
    kind: str = 'pano'
    name: str = 'pano'
    width: int = PANO_WIDTH
    height: int = PANO_WIDTH // 2
    params: dict = field(default_factory=dict)

    def to_dict(self):
        return {'kind': self.kind, 'name': self.name, 'width': self.width, 'height': self.height,
                'params': json.loads(json.dumps(self.params))}

    @staticmethod
    def from_dict(d) -> 'ViewSpec':
        """A view from a saved or hand-written dictionary, every value checked and clamped; junk falls back to the
        defaults. pano: blend_deg (0–30, 4), pole_deg (45–90, 80), stitch_m (the study's when absent), cameras (tags;
        the study's when absent). bowl: preset (BOWL_PRESETS or 'custom'), hfov_deg (20–170), projection (pinhole,
        fisheye), azimuth_deg, down_deg (0–90), distance_m (0.5–60), pose {x, y, z, yaw, pitch, roll} (a custom
        pose: replaces the orbit), car (lay the shaded car over the body). bev: res_m (0.005–0.2, 0.02)."""
        d = d if isinstance(d, dict) else {}
        kind = d.get('kind') if d.get('kind') in KINDS else 'pano'
        p = d.get('params') if isinstance(d.get('params'), dict) else {}
        out = {}
        if kind == 'pano':
            w = int(round(_num(d.get('width'), PANO_MIN, PANO_MAX, PANO_WIDTH))) // 2 * 2
            h = w // 2
            out['blend_deg'] = _num(p.get('blend_deg'), 0.0, 30.0, BLEND_DEG)
            out['pole_deg'] = _num(p.get('pole_deg'), 45.0, 90.0, POLE_DEG)
            out['surface'] = p.get('surface') if p.get('surface') in PANO_SURFACES else 'auto'
            if p.get('stitch_m') is not None:
                out['stitch_m'] = _num(p.get('stitch_m'), 0.0, 10000.0, 0.0)
            if isinstance(p.get('cameras'), (list, tuple)):
                tags = [str(t).strip()[:32] for t in p['cameras'][:32] if isinstance(t, str) and t.strip()]
                if tags:
                    out['cameras'] = list(dict.fromkeys(tags))
            name = _name(d.get('name'), 'pano')
        elif kind == 'bowl':
            preset = p.get('preset') if p.get('preset') in BOWL_PRESETS or p.get('preset') == 'custom' else 'top'
            w = int(round(_num(d.get('width'), BOWL_SIZE_MIN, BOWL_SIZE_MAX, BOWL_SIZE[0])))
            h = int(round(_num(d.get('height'), BOWL_SIZE_MIN, BOWL_SIZE_MAX, BOWL_SIZE[1])))
            out['preset'] = preset
            base = BOWL_PRESETS.get(preset, BOWL_PRESETS['front_left'])
            out['hfov_deg'] = _num(p.get('hfov_deg'), 20.0, 170.0, base[2])
            out['projection'] = p.get('projection') if p.get('projection') in PROJECTIONS else 'pinhole'
            for k, lo, hi in (('azimuth_deg', -360.0, 360.0), ('down_deg', 0.0, 90.0), ('distance_m', 0.5, 60.0)):
                if p.get(k) is not None:
                    out[k] = _num(p.get(k), lo, hi, base[0] if k == 'azimuth_deg' else base[1] if k == 'down_deg'
                                  else 8.0)
            pose = p.get('pose')
            if isinstance(pose, dict):
                lim = {'x': (-100, 100), 'y': (-100, 100), 'z': (0.05, 100), 'yaw': (-360, 360),
                       'pitch': (-90, 90), 'roll': (-180, 180)}
                out['pose'] = {k: _num(pose.get(k), lo, hi, 0.0 if k != 'z' else 3.0) for k, (lo, hi) in lim.items()}
                out['preset'] = 'custom'
            out['car'] = p.get('car') if isinstance(p.get('car'), bool) else True
            name = _name(d.get('name'), f'bowl_{out["preset"]}')
        else:
            w = h = 0
            out['res_m'] = _num(p.get('res_m'), BEV_RES[0], BEV_RES[1], BEV_RES[2])
            name = _name(d.get('name'), 'bev')
        return ViewSpec(kind=kind, name=name, width=int(w), height=int(h), params=out)


def preset(text) -> ViewSpec:
    """A view from its short name: 'pano' (3840 wide), 'pano:1920' (that wide), 'bev', 'bowl' (top), 'bowl:<preset>'
    or 'bowl_<preset>' (BOWL_PRESETS). Raises ValueError for anything else."""
    t = str(text or '').strip().lower()
    if t == 'pano' or t.startswith('pano:'):
        w = PANO_WIDTH
        if ':' in t:
            try:
                w = int(t.split(':', 1)[1])
            except ValueError:
                raise ValueError(f'{text!r}: give pano:<width>, e.g. pano:1920') from None
        return ViewSpec.from_dict({'kind': 'pano', 'name': 'pano', 'width': w})
    if t == 'bev':
        return ViewSpec.from_dict({'kind': 'bev', 'name': 'bev'})
    if t == 'bowl' or t.startswith(('bowl:', 'bowl_')):
        p = t[5:] or 'top'
        if p not in BOWL_PRESETS:
            raise ValueError(f'{text!r}: no bowl preset {p!r}; one of {", ".join(BOWL_PRESETS)}')
        return ViewSpec.from_dict({'kind': 'bowl', 'name': f'bowl_{p}', 'params': {'preset': p}})
    raise ValueError(f'{text!r}: a view is pano, pano:<width>, bev or bowl:<preset> '
                     f'({", ".join(BOWL_PRESETS)})')


def settings_of(project) -> list:
    """The views the project exports and stitches (analysis.stitch_views {'views': [ViewSpec dicts]}); the defaults
    (a 3840-wide panorama, the top bowl view and the four corners) when it has none. Names are made unique."""
    d = getattr(getattr(project, 'analysis', None), 'stitch_views', None)
    rows = d.get('views') if isinstance(d, dict) else None
    if isinstance(rows, list) and rows:
        views = [ViewSpec.from_dict(r) for r in rows[:MAX_VIEWS] if isinstance(r, dict)]
    else:
        views = [preset(t) for t in DEFAULT_VIEWS]
    seen, out = set(), []
    for v in views:
        n, k = v.name, 2
        while n.lower() in seen:
            n, k = f'{v.name}_{k}', k + 1
        seen.add(n.lower())
        v.name = n
        out.append(v)
    return out


def settings_doc(views) -> dict:
    """What analysis.stitch_views saves: {'views': [ViewSpec dicts]}."""
    return {'views': [ViewSpec.from_dict(v.to_dict() if isinstance(v, ViewSpec) else v).to_dict() for v in views]}


# =========================================================================== cache
_CACHE = ResultCache(CACHE_KEPT, 'stitch_views')


def _variant_of(project, result=None, variant=None):
    if variant is not None and not isinstance(variant, str):
        return variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    if result is not None:
        return project.variant_by_uid(result.variant_uid) or project.variant
    return project.variant


def _poses_doc(poses) -> dict:
    return {str(u): [np.round(np.asarray(R, float), 9).tolist(), np.round(np.asarray(p, float), 9).tolist()]
            for u, (R, p) in sorted((poses or {}).items())}


def _result_doc(result) -> dict:
    g = result.grid
    return {'centre': [round(float(x), 9) for x in result.centre],
            'seams': [(s.a, s.b, round(float(s.angle), 9)) for s in result.seams],
            'grid': [round(float(g.x0), 9), round(float(g.y0), 9), int(g.nx), int(g.ny), round(float(g.cell), 9)],
            'body': digest(np.packbits(np.asarray(g.body, bool)).tobytes().hex())}


def cache_key(project, result, spec: ViewSpec, poses=None, variant=None) -> str:
    """The design (cache.design_key) with the view, the poses used and what else the kind reads: the 360 study's
    settings (pano), the analysis result's seams, centre and grid and the bowl's shape (bowl), the blend (bev, bowl)."""
    from . import bowl as BW
    from . import stitch360 as SC
    v = _variant_of(project, result, variant)
    extra = {'schema': SCHEMA, 'v': CACHE_VERSION, 'spec': spec.to_dict(), 'poses': _poses_doc(poses)}
    if spec.kind == 'pano':
        extra['stitch360'] = SC.settings_of(project).to_dict()
        extra['surface'] = pano_surface(project, spec)
        if extra['surface'] == 'bowl':
            extra['result'] = _result_doc(result)
            extra['bowl'] = BW.shape_of(project).to_dict()
    else:
        extra['result'] = _result_doc(result)
        extra['blend_m'] = float(getattr(v, 'blend_m', 0.0))
        if spec.kind == 'bowl':
            extra['bowl'] = BW.shape_of(project).to_dict()
    return design_key(project, v, extra)


def clear_cache():
    _CACHE.clear()


def centre_inside_body(project, C) -> bool:
    """Whether a point (a panorama's centre) lies inside the vehicle: a ray straight up meets the body (its roof) and
    at least 6 of 8 horizontal rays meet it (its sides), against the body's mesh (the occluder's parts: body, glass,
    wheels). A body-mounted rig's centroid is inside; a roof rig's, above the roof, is not."""
    m = getattr(getattr(project, 'vehicle', None), 'mesh', None)
    if m is None or m.n_tris == 0:
        return False
    a = np.radians(np.arange(8) * 45.0)
    D = np.vstack([[0.0, 0.0, 1.0], np.stack([np.cos(a), np.sin(a), np.zeros(8)], 1)])
    t, _ = m.raycast(np.repeat(np.asarray(C, float)[None], len(D), 0), D, faces_mask=m.occluder_faces())
    return bool(np.isfinite(t[0]) and np.isfinite(t[1:]).sum() >= 6)


def _under_body(result, vg, P) -> np.ndarray:
    """Floor points P (K, 3), z = 0, under the vehicle: the analysis grid's body cells, else the body's box."""
    if result is not None:
        from . import bowl as BW
        return BW._body_mask(result, P[None])[0]
    if vg is not None:
        lo, hi = vg.bbox
        return (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
    return np.zeros(len(P), bool)


def pano_surface(project, spec: ViewSpec) -> str:
    """The surface a panorama is projected onto: 'bowl' (the project's bowl: floor and wall, then the sphere above
    the rim) or 'sphere' (the 360 study's seam distance); 'auto' is the bowl when the project has a vehicle body."""
    s = spec.params.get('surface', 'auto')
    if s == 'auto':
        return 'bowl' if getattr(getattr(project, 'vehicle', None), 'mesh', None) is not None else 'sphere'
    return s


def build(project, engine, result, spec, poses=None, variant=None, use_cache=True) -> StitchLUT:
    """The remap tables of a view for the design (cached on cache_key). spec: a ViewSpec, its dict or a preset name
    ('pano', 'bowl:front_left', 'bev'). result: the analysis result (Engine.analyse) the bird's-eye and bowl views
    take their seams, centre and footprint from (computed when None; the panorama does not need it). poses: uid ->
    (R body to world, position) to use instead of the planned poses (e.g. measured by the installation check).
    The tables' meta holds the view's conventions and build_s, the seconds the build took."""
    from .analysis import Engine
    if isinstance(spec, str):
        spec = preset(spec)
    spec = ViewSpec.from_dict(spec.to_dict() if isinstance(spec, ViewSpec) else spec)
    engine = engine or Engine()
    v = _variant_of(project, result, variant)
    if result is None and (spec.kind != 'pano' or pano_surface(project, spec) == 'bowl'):
        result = engine.analyse(project, v)
        if result is None:
            raise ValueError('no analysis result: the project has no vehicle body to analyse')
    key = safe_key(cache_key, project, result, spec, poses, v, what='stitch_views')
    if not use_cache:
        _CACHE.pop(key)

    def compute():
        t0 = time.perf_counter()
        if spec.kind == 'pano':
            lut = _build_pano(project, engine, spec, poses, v, result)
        elif spec.kind == 'bowl':
            lut = _build_bowl(project, engine, result, spec, poses, v)
        else:
            lut = _build_bev(project, engine, result, spec, poses)
        lut.meta['build_s'] = round(time.perf_counter() - t0, 3)
        return lut
    return _CACHE.get_or_compute(key, compute)


def _poses_used(lut, cams, poses):
    for c in cams:
        if poses and c.uid in poses:
            R, pos = np.asarray(poses[c.uid][0], float), np.asarray(poses[c.uid][1], float)
        else:
            R, pos = rot_zyx(c.yaw, c.pitch, c.roll), np.asarray(c.pos(), float)
        y, p, r = euler_zyx(R)
        lut.poses[c.uid] = (y, p, r, float(pos[0]), float(pos[1]), float(pos[2]))


# =========================================================================== bird's-eye
def _build_bev(project, engine, result, spec, poses) -> StitchLUT:
    """core.stitch.build_lut, unchanged (its export, bev_lut, keeps its files and names)."""
    lut = build_lut(project, engine, result, res=spec.params.get('res_m', BEV_RES[2]), poses=poses)
    spec.width, spec.height = lut.nx, lut.ny
    lut.kind = 'bev'
    lut.meta = {'kind': 'bev', 'name': spec.name, 'spec': spec.to_dict(), 'frame': FRAME,
                'resolution_m_per_px': lut.res,
                'extent_m': {'x0': lut.x0, 'y0': lut.y0, 'x1': lut.x0 + lut.nx * lut.res,
                             'y1': lut.y0 + lut.ny * lut.res},
                'image_axes': 'column 0 = x0 (rear), row 0 = y1 (left side at the top); pixel centres at +0.5',
                'body_shown': False}
    return lut


# =========================================================================== the panorama
def pano_axes(width) -> tuple:
    """(azimuths of the columns, elevations of the rows) in degrees, at the pixel centres, of a panorama width wide."""
    w = int(width)
    h = w // 2
    return 180.0 - 360.0 * (np.arange(w) + 0.5) / w, 90.0 - 180.0 * (np.arange(h) + 0.5) / h


def pano_dirs(az_deg, el_deg) -> np.ndarray:
    """Unit directions (…, 3) of azimuths and elevations in degrees (vehicle frame)."""
    az, el = np.radians(np.asarray(az_deg, float)), np.radians(np.asarray(el_deg, float))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def _wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def sector_weights(az, seams, ncam, blend_deg) -> np.ndarray:
    """(ncam, …) ownership of azimuths az (deg) by the seams [(ia, ib, azimuth, pair)] in order round the car: camera
    ib owns the sector from its seam with ia to its next seam, a linear blend blend_deg wide across each seam line."""
    az = np.asarray(az, float)
    W = np.zeros((ncam,) + az.shape, np.float32)
    if not seams:
        if ncam:
            W[0] = 1.0
        return W
    n = len(seams)
    for k, (ia, ib, s0, _) in enumerate(seams):
        s1 = seams[(k + 1) % n][2]
        span = (s1 - s0) % 360.0 or 360.0
        own = ((az - s0) % 360.0) < span
        W[ib][own] = 1.0
    half = blend_deg / 2.0
    if half > 0:
        for ia, ib, s0, _ in seams:
            dlt = _wrap(az - s0)
            zone = np.abs(dlt) < half
            wb = np.clip(0.5 + dlt / (2.0 * half), 0.0, 1.0)
            W[ia][zone] = 1.0 - wb[zone]
            W[ib][zone] = wb[zone]
    return W


def rim_of(C, az_deg, fp, shape) -> tuple:
    """Per azimuth from the point C (vehicle frame): (elevation of the bowl's rim in degrees, distance to it in
    metres). The rim is where the wall reaches its full height (u = 1), found by bisection along each azimuth."""
    from . import bowl as BW
    a = np.radians(np.asarray(az_deg, float))
    ca, sa = np.cos(a), np.sin(a)
    cx, cy, hx, hy = fp
    lo = np.zeros(len(a))
    hi = np.full(len(a), 3.0 * (math.hypot(hx, hy) + shape.floor_m + shape.reach_m) + math.hypot(C[0] - cx,
                                                                                               C[1] - cy))
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        _, u = BW.surface(C[0] + mid * ca, C[1] + mid * sa, fp, shape)
        out = u > 1.0
        hi = np.where(out, mid, hi)
        lo = np.where(out, lo, mid)
    s_rim = 0.5 * (lo + hi)
    dz = shape.height_m - C[2]
    return np.degrees(np.arctan2(dz, s_rim)), np.hypot(s_rim, dz)


def _soft(ppd, ok, feather) -> np.ndarray:
    """(ncam, K) weights of the cameras that see (ok) by their sampling to the power SOFT_POWER, faded towards each
    image's edge (feather): the best camera takes nearly all, and where two are close they blend instead of meeting
    at a hard edge. Sums to 1 where any camera sees; 0 elsewhere."""
    top = np.where(ok, ppd, 0.0).max(0)
    r = np.where(ok, ppd / np.where(top > 0, top, 1.0)[None], 0.0)
    g = r ** SOFT_POWER * np.maximum(feather, 1e-3) * ok
    tot = g.sum(0)
    return np.where(tot[None] > 0, g / np.where(tot > 0, tot, 1.0)[None], 0.0)


def _build_pano(project, engine, spec, poses, v, result=None) -> StitchLUT:
    from . import bowl as BW
    from . import stitch360 as SC
    d = SC.settings_of(project).to_dict()
    if 'stitch_m' in spec.params:
        d['stitch_m'] = spec.params['stitch_m']
    if spec.params.get('cameras'):
        d['cameras'] = list(spec.params['cameras'])
    st = SC.Stitch360Settings.from_dict(d)
    cams, vg, block = SC.stitch_cameras(project, engine, v, st, poses)
    if st.centre_auto and cams:
        C = np.mean([c.pos for c in cams], axis=0)
    else:
        C = SC.centre_of([c.cam for c in cams], st)
    hz = SC._horizon(cams, block, st.pano_ppd) if cams else None
    seams = SC.seam_azimuths(cams, hz) if cams else []
    W, H = spec.width, spec.height
    az, el = pano_axes(W)
    n = len(cams)
    lut = StitchLUT(0.0, 0.0, 0.0, W, H, [c.uid for c in cams], [c.tag for c in cams], {}, {}, {}, {},
                    np.zeros((H, W), bool), np.zeros((H, W), bool))
    for c in cams:
        lut.sensor[c.uid] = (c.intr.width, c.intr.height)
        lut.map_x[c.uid] = np.full((H, W), -1.0, np.float32)
        lut.map_y[c.uid] = np.full((H, W), -1.0, np.float32)
        lut.weight[c.uid] = np.zeros((H, W), np.float32)
    Dm = float(st.stitch_m or 0.0)
    invD = 1.0 / Dm if Dm > 0 else 0.0
    blend = float(spec.params.get('blend_deg', BLEND_DEG))
    pole = float(spec.params.get('pole_deg', POLE_DEG))
    surface = pano_surface(project, spec)
    if surface == 'bowl' and result is None:
        surface = 'sphere'                                  # (no analysis result: no footprint for the bowl)
    shape = fp = None
    if surface == 'bowl':
        shape, fp = BW.shape_of(project), BW.footprint(result)
        e_rim, d_rim = rim_of(C, az, fp, shape)
    inside = centre_inside_body(project, C)
    rows = max(1, 1_000_000 // max(W, 1))
    for r0 in range(0, H, rows):
        r1 = min(H, r0 + rows)
        AZ, EL = np.meshgrid(az, el[r0:r1])
        Dd = pano_dirs(AZ.ravel(), EL.ravel())
        m = len(Dd)
        # the inverse distance from C of the surface each direction is projected onto (0: at infinity)
        if surface == 'bowl':
            col = np.tile(np.arange(W), r1 - r0)
            T = np.full(m, np.inf)
            low = EL.ravel() <= e_rim[col] + 0.5                         # (higher up every ray passes over the rim)
            if low.any():
                T[low], _ = BW.ray_hits(C, Dd[low], fp, shape)
            f = np.clip((EL.ravel() - e_rim[col]) / RIM_FADE_DEG, 0.0, 1.0)
            inv = np.where(np.isfinite(T), 1.0 / np.where(np.isfinite(T), T, 1.0),
                           (1.0 - f) / d_rim[col] + f * invD)
        else:
            inv = np.full(m, invD)
        fin = inv > 0
        Pt = C + Dd / np.where(fin, inv, 1.0)[:, None]
        inimg = np.zeros((n, m), bool)
        vis = np.zeros((n, m), bool)
        ppd = np.zeros((n, m))
        fea = np.zeros((n, m))
        U = np.zeros((n, m), np.float32)
        V = np.zeros((n, m), np.float32)
        for k, c in enumerate(cams):
            dd = np.where(fin[:, None], Pt - c.pos, Dd)
            u, vv, th, ok = c.intr.project_dirs(dd @ c.W2O.T)
            mg = EDGE_FRAC * c.intr.width
            edge = np.minimum(np.minimum(u - mg, c.intr.width - mg - u), np.minimum(vv - mg, c.intr.height - mg - vv))
            ok &= edge >= 0
            seen = ok.copy()
            if block and c.cube is not None and ok.any():
                idx = np.nonzero(ok)[0]
                dep, _ = c.cube.lookup(dd[idx])
                dist = np.linalg.norm(dd[idx], axis=1)
                seen[idx] = np.where(fin[idx], dep > dist - (0.02 + 0.01 * dist), ~(dep < SC.BLOCK_M))
            inimg[k], vis[k] = ok, seen
            ppd[k] = np.where(ok, c.ppd(th), 0.0)
            fea[k] = np.where(ok, np.clip(edge / (FEATHER_FRAC * c.intr.width), 0.0, 1.0), 0.0)
            U[k], V[k] = u, vv
        # the owners' sectors (blended across each seam), each faded towards its image's edge; what they leave, and
        # the zenith and nadir, go to the cameras that see by their sampling (_soft)
        A = sector_weights(AZ.ravel(), seams, n, blend) * fea * vis
        G = _soft(ppd, vis, fea)
        Wt = A + np.clip(1.0 - A.sum(0), 0.0, 1.0)[None] * G
        t = np.clip((np.abs(EL.ravel()) - (pole - POLE_FADE_DEG)) / POLE_FADE_DEG, 0.0, 1.0)
        Wt = (1.0 - t)[None] * Wt + t[None] * G                                     # zenith and nadir
        body = inimg.any(0) & ~vis.any(0)                                          # every camera's view is blocked
        if body.any():
            Wt[:, body] = _soft(ppd[:, body], inimg[:, body], fea[:, body])
        if inside:                        # from inside the car, the floor under it is the car too (as a bowl view has)
            down = np.nonzero(Dd[:, 2] < -1e-9)[0]
            Pf = C + Dd[down] * (C[2] / -Dd[down, 2])[:, None]
            Pf[:, 2] = 0.0
            body[down[_under_body(result, vg, Pf)]] = True
        tot = Wt.sum(0)
        Wt = np.where(tot[None] > 0, Wt / np.where(tot > 0, tot, 1.0)[None], 0.0)
        sh = (r1 - r0, W)
        for k, c in enumerate(cams):
            valid = vis[k] | (Wt[k] > 0)
            lut.map_x[c.uid][r0:r1] = np.where(valid, U[k], -1.0).reshape(sh)
            lut.map_y[c.uid][r0:r1] = np.where(valid, V[k], -1.0).reshape(sh)
            lut.weight[c.uid][r0:r1] = Wt[k].reshape(sh)
        lut.body[r0:r1] = body.reshape(sh)
        lut.covered[r0:r1] = (tot > 0).reshape(sh)
    _poses_used(lut, [c.cam for c in cams], poses)
    lut.kind = 'pano'
    lut.meta = {'kind': 'pano', 'name': spec.name, 'spec': spec.to_dict(), 'frame': FRAME,
                'projection': 'equirectangular', 'convention': PANO_CONVENTION,
                'centre': [float(x) for x in C], 'stitch_m': Dm, 'surface': surface,
                'surface_text': ('the bowl (floor and wall, analysis.bowl) as seen from the centre; above its rim the '
                                 f'distance fades over {RIM_FADE_DEG:g}° to the sphere\'s' if surface == 'bowl' else
                                 'the sphere at stitch_m about the centre (0: directions at infinity)'),
                'bowl': shape.to_dict() if shape is not None else None,
                'stitch': 'far (at infinity): each camera projects the direction' if Dm <= 0 else
                f'at {Dm:g} m: each camera projects the point centre + {Dm:g} m along the direction',
                'blocking': bool(block), 'blend_deg': blend, 'pole_deg': pole,
                'seams': [{'pair': pr, 'cameras': [cams[ia].tag, cams[ib].tag], 'azimuth_deg': round(float(s), 3)}
                          for ia, ib, s, pr in seams],
                'cameras': [c.tag for c in cams], 'body_shown': True,
                'centre_inside_body': inside, 'paint_body': inside,
                'body': 'pixels every camera that has the direction in its image sees blocked by the body, a rig part '
                        'or a housing (and, from a centre inside the car, the floor under it): shown as the best of '
                        'them sees it where one does, marked in body_mask. paint_body, the stitchers\' default: paint '
                        'them a flat dark colour; true when the centre is inside the car, where the cameras see only '
                        'its flanks there, false when it is outside (a roof rig shows its roof)'}
    return lut


# =========================================================================== bowl views
@dataclass
class VirtualCamera:
    """The virtual camera of a bowl view: pose (R body to world, Vantage's camera convention: body x along the optical
    axis), position, image size, the focal length in pixels and the projection (pinhole: r = f tan θ; fisheye: the
    equidistant r = f θ), principal point at the image centre, pixel centres at i + 0.5."""
    pos: np.ndarray
    R: np.ndarray
    width: int
    height: int
    f_px: float
    projection: str = 'pinhole'
    hfov_deg: float = 70.0

    @property
    def W2O(self) -> np.ndarray:
        return BODY_TO_OPTICAL @ self.R.T

    def to_dict(self) -> dict:
        y, p, r = euler_zyx(self.R)
        return {'position': [round(float(x), 5) for x in self.pos], 'yaw': round(y, 4), 'pitch': round(p, 4),
                'roll': round(r, 4), 'width': self.width, 'height': self.height, 'f_px': round(self.f_px, 6),
                'cx': self.width / 2.0, 'cy': self.height / 2.0, 'projection': self.projection,
                'hfov_deg': round(self.hfov_deg, 4),
                'convention': 'pose as a Vantage camera (yaw, pitch positive down, roll; body x along the optical '
                              'axis); OpenCV optical frame x right, y down, z forward; pixel (i, j) centre at '
                              '(i + 0.5, j + 0.5); pinhole r = f tan(theta), fisheye r = f theta'}

    def rays(self) -> tuple:
        """(world unit directions (h·w, 3), optical-frame unit directions (h·w, 3)) through every pixel centre."""
        W, H = self.width, self.height
        x = (np.arange(W) + 0.5 - W / 2.0) / self.f_px
        y = (np.arange(H) + 0.5 - H / 2.0) / self.f_px
        X, Y = np.meshgrid(x, y)
        if self.projection == 'fisheye':
            r = np.hypot(X, Y)
            th = np.minimum(r, math.pi * 0.999)
            s = np.where(r > 1e-12, np.sin(th) / np.where(r > 1e-12, r, 1.0), 1.0)
            d = np.stack([X * s, Y * s, np.cos(th)], -1).reshape(-1, 3)
        else:
            d = np.stack([X, Y, np.ones_like(X)], -1).reshape(-1, 3)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
        return d @ self.W2O, d


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> tuple:
    """(yaw, pitch) in degrees of a camera at pos looking at target (pitch positive down; roll 0)."""
    d = np.asarray(target, float) - np.asarray(pos, float)
    yaw = math.degrees(math.atan2(d[1], d[0])) if math.hypot(d[0], d[1]) > 1e-9 else 0.0
    pitch = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
    return yaw, pitch


def virtual_camera(spec: ViewSpec, fp, shape, target_z=0.6) -> VirtualCamera:
    """The virtual camera of a bowl view. fp: bowl.footprint (centre x, y, half length, half width)."""
    p = spec.params
    W, H = spec.width, spec.height
    hfov = float(p.get('hfov_deg', 70.0))
    proj = p.get('projection', 'pinhole')
    if proj == 'fisheye':
        f = (W / 2.0) / math.radians(hfov / 2.0)
    else:
        f = (W / 2.0) / math.tan(math.radians(hfov / 2.0))
    cx, cy, hx, hy = fp
    pose = p.get('pose')
    if isinstance(pose, dict):
        R = rot_zyx(pose['yaw'], pose['pitch'], pose['roll'])
        pos = np.array([pose['x'], pose['y'], pose['z']], float)
        return VirtualCamera(pos, R, W, H, f, proj, hfov)
    az0, down0, _ = BOWL_PRESETS.get(p.get('preset'), BOWL_PRESETS['front_left'])
    az = float(p.get('azimuth_deg', az0))
    down = float(p.get('down_deg', down0))
    if p.get('preset') == 'top' and 'down_deg' not in p and 'azimuth_deg' not in p:
        # straight down, forward at the top of the image, high enough to frame the footprint with floor round it
        if proj == 'fisheye':                         # (framed as a 90° pinhole would be: the rest is the bowl's wall)
            half_v, half_h = (H / 2.0) / f, (W / 2.0) / f
            tv, th_ = math.tan(min(half_v, math.pi / 4)), math.tan(min(half_h, math.pi / 4))
        else:
            tv, th_ = (H / 2.0) / f, (W / 2.0) / f
        # and at least a metre over the vehicle (target_z is its middle)
        z = max((hx + TOP_MARGIN_M) / tv, (hy + TOP_MARGIN_M) / th_, 2.0 * target_z + 1.0)
        if 'distance_m' in p:
            z = float(p['distance_m'])
        return VirtualCamera(np.array([cx, cy, z], float), rot_zyx(0.0, 90.0, 0.0), W, H, f, proj, hfov)
    dist = float(p.get('distance_m', ORBIT_SCALE * max(hx, hy)))
    a, dn = math.radians(az), math.radians(down)
    pos = np.array([cx + dist * math.cos(dn) * math.cos(a), cy + dist * math.cos(dn) * math.sin(a),
                    target_z + dist * math.sin(dn)])
    yaw, pitch = look_at(pos, (cx, cy, target_z))
    return VirtualCamera(pos, rot_zyx(yaw, pitch, 0.0), W, H, f, proj, hfov)


@dataclass
class CarMesh:
    """The vehicle as the overlay draws it: triangles (T, 3, 3) world, a unit normal per corner (T, 3, 3: smooth
    across the body, kept sharp across creases, as the window's 3D view shades it) and a base colour per triangle
    (T, 3) 0..1, its part's (glass dark, wheels black)."""
    tri: np.ndarray
    normals: np.ndarray
    rgb: np.ndarray


CREASE_DEG = 40.0                   # corner normals are averaged over faces meeting at less than this
GLASS_RGB = (0.16, 0.18, 0.21)      # the overlay's glass: dark, so the greenhouse reads as windows
_CAR_MESHES = ResultCache(4, 'stitch_views car meshes')


def corner_normals(tri, face_n, crease_deg=CREASE_DEG) -> np.ndarray:
    """Per-corner normals (T, 3, 3): the area-weighted mean of the faces sharing a vertex position, except across an
    edge sharper than the crease angle, where the face's own normal is kept (the rule of ui/render_gl.py's
    vertex_normals, which the core cannot import)."""
    T = len(tri)
    if T == 0:
        return np.zeros((0, 3, 3))
    P = tri.reshape(-1, 3)
    fn = np.asarray(face_n, float)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    _, inv = np.unique(np.round(P / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    acc = np.zeros((inv.max() + 1, 3))
    np.add.at(acc, inv, np.repeat(fn * area[:, None], 3, axis=0))
    vn = acc[inv]
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    cfn = np.repeat(fn, 3, axis=0)
    keep = np.sum(vn * cfn, axis=1) >= math.cos(math.radians(crease_deg))
    return np.where(keep[:, None], vn, cfn).reshape(T, 3, 3)


def car_mesh(vg) -> CarMesh | None:
    """The overlay's car from a vehicle geometry (Engine.vehicle_geom): the full body mesh with the rig parts
    (VehicleGeom.mesh, not the simplified occluder), parts set to be ignored left out. Cached on the mesh."""
    from .mesh import ROLE_GLASS, ROLE_IGNORED, ROLE_WHEELS
    m = getattr(vg, 'mesh', None)
    if m is None or m.n_tris == 0:
        return None

    def compute():
        roles = [pt.role for pt in m.parts]
        fp = np.clip(m.face_part, 0, len(m.parts) - 1)
        role = np.array(roles, dtype=object)[fp]
        keep = (role != ROLE_IGNORED) & (m.areas > 1e-12)
        tri = m.tri[keep]
        col = np.array([pt.color for pt in m.parts], float)[fp[keep]]
        col = np.where((role[keep] == ROLE_GLASS)[:, None], np.asarray(GLASS_RGB)[None], col)
        col = np.where((role[keep] == ROLE_WHEELS)[:, None], np.minimum(col, 0.15), col)
        return CarMesh(tri, corner_normals(tri, m.normals[keep]), np.clip(col, 0.0, 1.0))
    return _CAR_MESHES.get_or_compute((id(m), m.n_tris, getattr(vg, 'version', 0)), compute)


def _as_car(car) -> CarMesh:
    if isinstance(car, CarMesh):
        return car
    tri = np.asarray(car.tri, float)                    # an occluder (VehicleGeom.occ): flat normals, one colour
    n = np.asarray(getattr(car, 'plane_n', None) if getattr(car, 'plane_n', None) is not None else
                   np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), float)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return CarMesh(tri, np.repeat(n[:, None], 3, axis=1), np.tile(np.asarray(CAR_RGB, float) / 255.0, (len(tri), 1)))


def raster_car(vc: VirtualCamera, car, near=0.05, budget=400_000) -> tuple:
    """The vehicle drawn into a pinhole virtual camera with a numpy z-buffer: (depth along the optical axis per pixel,
    inf where the car is not; RGBA uint8 (h, w, 4)). car: a CarMesh (car_mesh(vg)), or an occluder with .tri. Each
    pixel is shaded with its corner normals interpolated perspective-correctly (both faces lit), Lambert by
    occlusion.LIGHT over an ambient term, in its part's colour. Triangles reaching behind the near plane are left
    out (the virtual camera is outside the car)."""
    from .occlusion import LIGHT
    car = _as_car(car)
    W, H = vc.width, vc.height
    tri, cn, rgb = car.tri, car.normals, car.rgb
    Pc = (tri - vc.pos) @ vc.W2O.T                                          # (T, 3, 3) optical frame
    z = Pc[..., 2]
    keep = (z > near).all(1)
    Pc, tri, cn, rgb = Pc[keep], tri[keep], cn[keep], rgb[keep]
    z = Pc[..., 2]
    u = vc.f_px * Pc[..., 0] / z + W / 2.0
    v = vc.f_px * Pc[..., 1] / z + H / 2.0
    i0 = np.clip(np.ceil(u.min(1) - 0.5), 0, W).astype(np.int64)
    i1 = np.clip(np.floor(u.max(1) - 0.5), -1, W - 1).astype(np.int64)
    j0 = np.clip(np.ceil(v.min(1) - 0.5), 0, H).astype(np.int64)
    j1 = np.clip(np.floor(v.max(1) - 0.5), -1, H - 1).astype(np.int64)
    ok = (i1 >= i0) & (j1 >= j0)
    size = np.maximum(i1 - i0 + 1, j1 - j0 + 1)
    pix, dep, tid, l0s, l1s = [], [], [], [], []
    ids = np.nonzero(ok)[0]
    B = 1
    while len(ids):
        big = B > 128                       # past this, one triangle at a time over its own box
        sel = ids[size[ids] <= B] if not big else ids[:1]
        ids = ids[size[ids] > B] if not big else ids[1:]
        if len(sel):
            if big:
                t0 = sel[0]
                oy, ox = np.mgrid[0:j1[t0] - j0[t0] + 1, 0:i1[t0] - i0[t0] + 1]
            else:
                oy, ox = np.mgrid[0:B, 0:B]
            oy, ox = oy.ravel(), ox.ravel()
            step = max(1, budget // len(ox))
            for s in range(0, len(sel), step):
                t = sel[s:s + step]
                I = i0[t][:, None] + ox[None]
                J = j0[t][:, None] + oy[None]
                px, py = I + 0.5, J + 0.5
                ua, va, ub, vb, uc, vcc = u[t, 0:1], v[t, 0:1], u[t, 1:2], v[t, 1:2], u[t, 2:3], v[t, 2:3]
                area = (ub - ua) * (vcc - va) - (uc - ua) * (vb - va)
                w0 = ((ub - px) * (vcc - py) - (uc - px) * (vb - py))
                w1 = ((uc - px) * (va - py) - (ua - px) * (vcc - py))
                w2 = ((ua - px) * (vb - py) - (ub - px) * (va - py))
                sgn = np.sign(area)
                inside = ((w0 * sgn >= 0) & (w1 * sgn >= 0) & (w2 * sgn >= 0) & (np.abs(area) > 1e-12)
                          & (I <= i1[t][:, None]) & (J <= j1[t][:, None]))
                if not inside.any():
                    continue
                a = np.where(np.abs(area) > 1e-12, area, 1.0)
                q0, q1, q2 = w0 / z[t, 0:1], w1 / z[t, 1:2], w2 / z[t, 2:3]
                qs = q0 + q1 + q2                                          # (1/z) · area: perspective-correct
                rr, cc = np.nonzero(inside)
                pix.append(J[rr, cc] * W + I[rr, cc])
                dep.append(a[rr, 0] / qs[rr, cc])
                tid.append(t[rr])
                l0s.append(q0[rr, cc] / qs[rr, cc])
                l1s.append(q1[rr, cc] / qs[rr, cc])
        if not big:
            B *= 2
    depth = np.full(H * W, np.inf)
    rgba = np.zeros((H * W, 4), np.uint8)
    if pix:
        pix, dep, tid = np.concatenate(pix), np.concatenate(dep), np.concatenate(tid)
        l0, l1 = np.concatenate(l0s), np.concatenate(l1s)
        order = np.lexsort((dep, pix))
        pix, dep, tid, l0, l1 = pix[order], dep[order], tid[order], l0[order], l1[order]
        first = np.r_[True, pix[1:] != pix[:-1]]
        pix, dep, tid, l0, l1 = pix[first], dep[first], tid[first], l0[first], l1[first]
        lam = np.stack([l0, l1, 1.0 - l0 - l1], 1)
        n = np.einsum('kc,kcj->kj', lam, cn[tid])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        # the ray to each pixel (world), to light both faces: a normal facing away is turned round
        ii, jj = pix % W, pix // W
        d_opt = np.stack([(ii + 0.5 - W / 2.0) / vc.f_px, (jj + 0.5 - H / 2.0) / vc.f_px, np.ones(len(pix))], 1)
        d_w = d_opt @ vc.W2O
        n = np.where((np.einsum('kj,kj->k', n, d_w) > 0)[:, None], -n, n)
        shade = 0.30 + 0.70 * np.clip(n @ LIGHT, 0.0, 1.0)
        rgba[pix, :3] = np.clip(255.0 * rgb[tid] * shade[:, None], 0, 255).astype(np.uint8)
        rgba[pix, 3] = 255
        depth[pix] = dep                                   # along the optical axis; the caller turns it into ray t
    return depth, rgba.reshape(H, W, 4)


def raster_car_dirs(pos, dirs, car, n_face) -> tuple:
    """The car seen along world directions dirs (K, 3) from pos, for a virtual camera that is no pinhole (a
    fisheye): drawn by raster_car into the six 90° faces of a cube n_face pixels wide about pos and looked up per
    direction. (ray distance t (K,), inf where the car is not; RGBA uint8 (K, 4))."""
    from .occlusion import FACES, texel_index
    dirs = np.asarray(dirs, float)
    face, py, px = texel_index(dirs, n_face)
    t = np.full(len(dirs), np.inf)
    rgba = np.zeros((len(dirs), 4), np.uint8)
    for f, (fw, rt, up) in enumerate(FACES):
        m = face == f
        if not m.any():
            continue
        W2O = np.stack([rt, -up, fw])
        R = (BODY_TO_OPTICAL.T @ W2O).T
        vc = VirtualCamera(np.asarray(pos, float), R, n_face, n_face, n_face / 2.0, 'pinhole', 90.0)
        z, img = raster_car(vc, car)
        k = py[m] * n_face + px[m]
        zz = z[k]
        t[m] = np.where(np.isfinite(zz), zz / np.maximum(dirs[m] @ fw, 1e-9), np.inf)
        rgba[m] = img.reshape(-1, 4)[k]
    return t, rgba


def _build_bowl(project, engine, result, spec, poses, v) -> StitchLUT:
    from . import bowl as BW
    shape = BW.shape_of(project)
    fp = BW.footprint(result)
    vg = engine.vehicle_geom(project, v)
    tz = 0.6
    if vg is not None:
        lo, hi = vg.bbox
        tz = float(lo[2] + hi[2]) / 2.0
    vc = virtual_camera(spec, fp, shape, target_z=tz)
    W, H = vc.width, vc.height
    dw, dopt = vc.rays()
    T, P = BW.ray_hits(vc.pos, dw, fp, shape)
    hit = np.isfinite(T)
    tcar = np.full(len(dw), np.inf)
    car = None
    cm = car_mesh(vg) if vg is not None else None
    if cm is not None:
        if vc.projection == 'pinhole':
            zc, car = raster_car(vc, cm)
            tcar = np.where(np.isfinite(zc), zc / np.maximum(dopt[:, 2], 1e-9), np.inf)
        else:                       # a fisheye: a raster cube about the virtual camera as fine as its centre pixels
            n_face = int(min(2048, max(256, 2.0 * vc.f_px)))
            tcar, car = raster_car_dirs(vc.pos, dw, cm, n_face)
            car = car.reshape(H, W, 4)
    on_car = tcar < np.where(hit, T, np.inf)
    under = np.zeros(len(dw), bool)
    if hit.any():
        under[hit] = BW._body_mask(result, P[hit][None])[0]
    body = on_car | (hit & under)
    cx, cy = fp[0], fp[1]
    Ps = np.where(hit[:, None], P, np.array([cx, cy, 0.0])[None])
    lut = lut_for_points(project, engine, result, Ps.reshape(H, W, 3), body.reshape(H, W), poses=poses)
    empty = (~hit & ~body).reshape(H, W)
    for u in lut.uids:
        lut.map_x[u][empty] = -1.0
        lut.map_y[u][empty] = -1.0
        lut.weight[u][empty] = 0.0
    lut.covered &= ~empty
    lut.x0 = lut.y0 = lut.res = 0.0
    lut.kind = 'bowl'
    if car is not None and spec.params.get('car', True):
        alpha = car[..., 3] > 0
        car[~(body.reshape(H, W) & alpha)] = 0                  # only where the tables leave the body
    elif car is not None:
        car = None
    lut.meta = {'kind': 'bowl', 'name': spec.name, 'spec': spec.to_dict(), 'frame': FRAME,
                'preset': spec.params.get('preset'), 'virtual_camera': vc.to_dict(), 'bowl': shape.to_dict(),
                'footprint': {'centre': [round(fp[0], 4), round(fp[1], 4)], 'half_length': round(fp[2], 4),
                              'half_width': round(fp[3], 4)},
                'image_axes': 'the virtual camera\'s image: row 0 at the top, pixel centres at +0.5',
                'body_shown': False,
                'body': 'rays that meet the vehicle (body, rig parts) before the bowl, or land on the floor under it',
                'empty': 'rays that miss the bowl (over the rim)', 'car': car}
    return lut


# =========================================================================== figures and helpers
def figures(lut: StitchLUT) -> dict:
    """The share of the view covered by a camera, shown as the body and empty (percent), per camera its share."""
    n = max(1, lut.nx * lut.ny)
    body_shown = (lut.meta or {}).get('body_shown', False)
    painted = lut.body if not body_shown else np.zeros_like(lut.body)
    cov = lut.covered & ~painted
    out = {'covered_pct': round(100.0 * float(cov.sum()) / n, 2),
           'body_pct': round(100.0 * float(lut.body.sum()) / n, 2),
           'empty_pct': round(100.0 * float((~lut.covered & ~lut.body).sum()) / n, 2),
           'cameras': {t: round(100.0 * float(lut.weight[u].sum()) / n, 2) for u, t in zip(lut.uids, lut.tags)}}
    return out


def composite_car(img: np.ndarray, lut: StitchLUT) -> np.ndarray:
    """A stitched bowl view with its shaded car laid over the body (a copy; unchanged without a car)."""
    car = (lut.meta or {}).get('car')
    if car is None:
        return img
    out = img.copy()
    a = car[..., 3:4].astype(np.float32) / 255.0
    m = a[..., 0] > 0
    out[m] = (out[m] * (1 - a[m]) + car[..., :3][m] * a[m]).astype(np.uint8)
    return out


def live_stitcher(lut: StitchLUT, cuda=False):
    """The runtime's fast stitcher (vantage/runtime/view_stitch.py View: fixed-point maps cropped to each camera's
    box, uint8 weights, sparse exposure-gain samples) on these tables, for a live preview in the window: the same
    code a car runs. Its stitch() takes {uid: frame} like core.stitch.stitch. Rebuild it when the tables change."""
    mod = _runtime_module()
    meta, arrays = _runtime_tables(lut)

    class _ByUid:
        def __init__(self):
            self.view = mod.View(meta, arrays, name=lut.meta.get('name'), cuda=cuda, car=lut.meta.get('car'))
            self.uids = list(lut.uids)

        def stitch(self, images, balance=False, estimate=True, smooth=1.0, paint_body=None, car=True):
            return self.view.stitch({u: images[u] for u in self.uids if images.get(u) is not None},
                                    balance=balance, estimate=estimate, smooth=smooth, paint_body=paint_body, car=car)

        @property
        def gains(self):
            return dict(self.view.gains)
    return _ByUid()


_RUNTIME = []


def _runtime_module():
    """vantage/runtime/view_stitch.py loaded from its file (it is not a package: exports copy it as a plain file)."""
    if not _RUNTIME:
        import importlib.util
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runtime', 'view_stitch.py')
        spec = importlib.util.spec_from_file_location('vantage_view_stitch_runtime', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RUNTIME.append(mod)
    return _RUNTIME[0]


def _runtime_tables(lut: StitchLUT) -> tuple:
    """(meta, arrays) of the tables as the runtime reads them, cameras named by uid."""
    cams, arrays = [], {'body_mask': lut.body.astype(np.uint8)}
    for k, u in enumerate(lut.uids):
        key = f'c{k}'
        arrays[f'{key}_map'] = np.stack([lut.map_x[u], lut.map_y[u]], -1).astype(np.float32)
        arrays[f'{key}_weight'] = np.round(lut.weight[u] * 255).astype(np.uint8)
        cams.append({'tag': u, 'map': f'{key}_map.bin', 'weight': f'{key}_weight.bin',
                     'sensor_width': lut.sensor[u][0], 'sensor_height': lut.sensor[u][1]})
    return {'width': lut.nx, 'height': lut.ny, 'kind': lut.kind, 'name': (lut.meta or {}).get('name'),
            'paint_body': bool((lut.meta or {}).get('paint_body', False)), 'cameras': cams}, arrays


# =========================================================================== files (vantage.view_lut/1)
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(x) for k, x in o.items() if not isinstance(x, np.ndarray) or x.ndim <= 1}
    if isinstance(o, (list, tuple)):
        return [_clean(x) for x in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def view_files(lut: StitchLUT, name=None, project=None, variant=None) -> list:
    """[(file name, bytes)] of one view in the generic table format (vantage.view_lut/1), laid out as the bird's-eye
    files are: <name>.json (kind, size, conventions, cameras with sensor size and pose used, the view's parameters),
    <name>.npz, <name>.txt (the manifest bev_stitch.cpp --tables reads), <tag>_map.bin (float32 x, y interleaved,
    row-major), <tag>_weight.bin (uint8 0..255), body_mask.bin (uint8) and, for a bowl view, car.png (RGBA)."""
    name = _name(name or (lut.meta or {}).get('name'), lut.kind)
    meta_in = dict(lut.meta or {})
    car = meta_in.pop('car', None)
    files = []
    arrays = {'body_mask': lut.body.astype(np.uint8), 'covered': lut.covered.astype(np.uint8)}
    cams = []
    names = file_tags(lut.uids, lut.tags, variant or (project.variant if project is not None else None))
    for uid, tag, safe in zip(lut.uids, lut.tags, names):
        mp = np.stack([lut.map_x[uid], lut.map_y[uid]], -1).astype(np.float32)
        wt = np.round(lut.weight[uid] * 255).astype(np.uint8)
        arrays[f'{safe}_map'] = mp
        arrays[f'{safe}_weight'] = wt
        files.append((f'{safe}_map.bin', mp.tobytes()))
        files.append((f'{safe}_weight.bin', wt.tobytes()))
        y, pi, r, x, yy, z = lut.poses.get(uid, (0, 0, 0, 0, 0, 0))
        cams.append({'tag': tag, 'tag_safe': safe, 'map': f'{safe}_map.bin', 'weight': f'{safe}_weight.bin',
                     'sensor_width': lut.sensor[uid][0], 'sensor_height': lut.sensor[uid][1],
                     'pose': {'x': round(x, 4), 'y': round(yy, 4), 'z': round(z, 4), 'yaw': round(y, 3),
                              'pitch': round(pi, 3), 'roll': round(r, 3)}})
    files.append(('body_mask.bin', lut.body.astype(np.uint8).tobytes()))
    txt = [f'# {SCHEMA} manifest for the reference stitchers (stitcher/bev_stitch.cpp --tables, stitcher/'
           f'view_stitch.py); see {name}.json', f'kind {lut.kind}', f'name {name}', f'width {lut.nx}',
           f'height {lut.ny}']
    txt += [f'camera {c["tag_safe"]} {c["map"]} {c["weight"]} {c["sensor_width"]} {c["sensor_height"]}' for c in cams]
    txt.append('body body_mask.bin')
    if 'paint_body' in meta_in:
        txt.append(f'paint_body {int(bool(meta_in["paint_body"]))}')
    if car is not None:
        txt.append('car car.png')
    for c in cams:
        c.pop('tag_safe')
    files.append((f'{name}.txt', ('\n'.join(txt) + '\n').encode('utf-8')))
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    files.append((f'{name}.npz', buf.getvalue()))
    if car is not None:
        import cv2
        ok, png = cv2.imencode('.png', np.ascontiguousarray(car[..., [2, 1, 0, 3]]))
        files.append(('car.png', png.tobytes()))
    v = variant or (project.variant if project is not None else None)
    meta = {'schema': SCHEMA, 'kind': lut.kind, 'name': name, 'project': project.name if project else '',
            'variant': v.name if v is not None else '', 'frame': FRAME, 'width': lut.nx, 'height': lut.ny,
            **{k: x for k, x in meta_in.items() if k not in ('kind', 'name', 'frame')},
            'map_format': 'float32, height x width x 2 (x, y) in SENSOR pixel coordinates (pixel centre = i + 0.5); '
                          '-1 where the camera does not contribute. Scale by (image_width / sensor_width) for other '
                          'resolutions and subtract 0.5 for cv2.remap.',
            'weight_format': 'uint8, height x width, 0..255; weights of all cameras sum to 255 where covered',
            'body_format': 'uint8, height x width, 1 = the vehicle (see body)', 'car': 'car.png' if car is not None
            else None, 'cameras': cams,
            'usage_python': 'out = sum(cv2.remap(img[c], mapx[c], mapy[c], cv2.INTER_LINEAR) * w[c]) / sum(w[c])',
            'runtime': 'stitcher/view_stitch.py --tables <this folder>; stitcher/bev_stitch.cpp --tables <this '
                       'folder>'}
    if lut.kind == 'pano':
        meta['spherical_video'] = ('an equirectangular MP4 needs spherical metadata for 360 players: add it with '
                                   'Google\'s Spatial Media Metadata Injector (see stitcher/README.md)')
    files.insert(0, (f'{name}.json', json.dumps(_clean(meta), indent=1).encode('utf-8')))
    return files


def export_view(lut: StitchLUT, out_dir, name=None, project=None, variant=None) -> list:
    """Write one view's files into out_dir; returns the paths."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for n, data in view_files(lut, name, project, variant):
        p = os.path.join(out_dir, n)
        with open(p, 'wb') as fh:
            fh.write(data)
        paths.append(p)
    return paths


# =========================================================================== export formats (core/exporters18.py)
# pano_lut uses this module's export_names / run / files / export_preview; bowl_view_lut uses core.bowl's, which call
# kind_names / kind_run / kind_files below with kind 'bowl'.
def _cams_for(project, v, kind, spec=None):
    """The cameras a view of that kind stitches (a panorama: the 360 study's, or the view's own list)."""
    from . import stitch360 as SC
    if kind == 'pano':
        st = SC.settings_of(project)
        if spec is not None and spec.params.get('cameras'):
            st = SC.Stitch360Settings.from_dict({**st.to_dict(), 'cameras': list(spec.params['cameras'])})
        return SC.cameras_of(project, v, st)
    return [c for c in v.cameras if c.visible]


def kind_names(kind, project, variant=None) -> list:
    """The files a pano_lut or bowl_view_lut export writes (relative to its folder): one folder per view of that
    kind in the settings, and the reference stitchers in stitcher/. [] without a camera to stitch."""
    from .stitch import RUNTIME_FILES
    v = _variant_of(project, None, variant)
    if kind == 'bowl' and getattr(getattr(project, 'vehicle', None), 'mesh', None) is None:
        return []
    if not _cams_for(project, v, kind):
        return []
    views = [s for s in settings_of(project) if s.kind == kind]
    if not views:
        return []
    out = []
    for s in views:
        cams = _cams_for(project, v, kind, s)
        safe = file_tags([c.uid for c in cams], [c.tag for c in cams], v)
        out += [f'{s.name}/{s.name}.json', f'{s.name}/{s.name}.npz', f'{s.name}/{s.name}.txt']
        out += [f'{s.name}/{t}_{k}.bin' for t in safe for k in ('map', 'weight')] + [f'{s.name}/body_mask.bin']
        if kind == 'bowl' and s.params.get('car', True):
            out.append(f'{s.name}/car.png')
    return out + [f'stitcher/{n}' for n in RUNTIME_FILES]


def kind_run(kind, project, engine, variant=None) -> dict | None:
    """{'variant': the variant, 'views': [(ViewSpec, StitchLUT)]} of every view of that kind in the settings."""
    from .analysis import Engine
    engine = engine or Engine()
    v = _variant_of(project, None, variant)
    views = [s for s in settings_of(project) if s.kind == kind]
    if not views:
        return None
    result = None
    if kind != 'pano':
        result = engine.analyse(project, v)
        if result is None:
            return None
    return {'variant': v, 'views': [(s, build(project, engine, result, s, variant=v)) for s in views]}


def kind_files(res, project) -> list:
    from .stitch import runtime_files
    if not res or not res.get('views'):
        return []
    out = []
    for s, lut in res['views']:
        out += [(f'{s.name}/{n}', d) for n, d in view_files(lut, s.name, project, res.get('variant'))]
    return out + [(f'stitcher/{n}', d) for n, d in runtime_files()]


def kind_preview(files_) -> str:
    lines = []
    for n, data in files_:
        parts = n.split('/')
        if len(parts) >= 2 and parts[-1] == parts[-2] + '.json':                # <view>/<view>.json
            doc = json.loads(data)
            cams = ', '.join(c['tag'] for c in doc.get('cameras') or [])
            line = f'{doc.get("name")}: {doc.get("kind")} {doc.get("width")} x {doc.get("height")} px, cameras {cams}'
            if doc.get('kind') == 'pano':
                seams = ', '.join(f'{s["pair"]} {s["azimuth_deg"]:+.1f}°' for s in doc.get('seams') or [])
                line += f'; seams {seams}; stitch {doc.get("stitch")}'
            elif doc.get('kind') == 'bowl':
                vc = doc.get('virtual_camera') or {}
                line += (f'; virtual {vc.get("projection")} camera {vc.get("hfov_deg")}° wide at '
                         f'{vc.get("position")}')
            lines.append(line)
    lines.append('Stitch them live with stitcher/view_stitch.py (Python, OpenCV) or stitcher/bev_stitch.cpp --tables.')
    return '\n'.join(lines)


def export_names(project, variant=None) -> list:
    return kind_names('pano', project, variant)


def run(project, engine=None, variant=None, **_):
    return kind_run('pano', project, engine, variant)


def files(res, project=None) -> list:
    return kind_files(res, project)


def export_preview(files_) -> str:
    return kind_preview(files_)


# =========================================================================== batch (vantage/batch18.py)
EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.pgm', '.ppm')
MAX_FRAME_BYTES = 200_000_000


def frames_from_dir(folder, cams, variant=None) -> dict:
    """{uid: RGB uint8} of the still frames in folder named after the cameras' tags or their file-safe names (any
    case, any of EXTS); a frame that cannot be read is left out."""
    import os
    import cv2
    files = {}
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if f.lower().endswith(EXTS) and os.path.isfile(p) and os.path.getsize(p) <= MAX_FRAME_BYTES:
            files.setdefault(os.path.splitext(f)[0].lower(), p)
    safe = file_tags([c.uid for c in cams], [c.tag for c in cams], variant)
    out = {}
    for c, s in zip(cams, safe):
        p = files.get(str(c.tag).lower()) or files.get(s.lower())
        if p is None:
            continue
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            out[c.uid] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return out


def batch(project, eng, args, helpers) -> int:
    """--stitch-frames DIR [--view pano|pano:W|bowl:<preset>|bev] [--out FILE]: stitch still frames (DIR/<tag>.png …)
    into a view, with the exposure gains balanced. 4: no frame matches a camera, a view or the output is not usable;
    2: no visible camera."""
    import os
    import sys
    from .stitch import stitch as do_stitch, clipped_note
    from .stitch import estimate_gains
    v = project.variant
    if not any(c.visible for c in v.cameras):
        print('stitch frames: no visible camera in the variant', file=sys.stderr)
        return 2
    try:
        spec = preset(getattr(args, 'view', None) or 'pano')
    except ValueError as e:
        print(f'stitch frames: {e}', file=sys.stderr)
        return 4
    folder = str(args.stitch_frames)
    if not os.path.isdir(folder):
        print(f'stitch frames: {folder} is not a folder', file=sys.stderr)
        return 4
    out = getattr(args, 'out', None) or f'{spec.name}.png'
    if os.path.splitext(out)[1].lower() not in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.ppm'):
        print(f'stitch frames: --out {out}: write a .png, .jpg, .bmp, .tif or .ppm', file=sys.stderr)
        return 4
    result = None if spec.kind == 'pano' else eng.analyse(project, v)
    if spec.kind != 'pano' and result is None:
        print('stitch frames: the bird\'s-eye and bowl views need the vehicle body (none in the project)',
              file=sys.stderr)
        return 4
    t0 = time.perf_counter()
    lut = build(project, eng, result, spec)
    t_build = time.perf_counter() - t0
    cams = [c for c in v.cameras if c.uid in lut.uids]
    images = frames_from_dir(folder, cams, v)
    if not images:
        print(f'stitch frames: no frame in {folder} is named after a camera of the view '
              f'({", ".join(c.tag for c in cams)})', file=sys.stderr)
        return 4
    t0 = time.perf_counter()
    gains = estimate_gains(lut, images) if len(images) > 1 else None
    img = composite_car(do_stitch(lut, images, gains=gains), lut)
    t_stitch = time.perf_counter() - t0
    import cv2
    ok, buf = cv2.imencode(os.path.splitext(out)[1], cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    try:
        if not ok:
            raise OSError('cannot encode the image')
        d = os.path.dirname(os.path.abspath(out))
        os.makedirs(d, exist_ok=True)
        buf.tofile(out)
    except OSError as e:
        print(f'stitch frames: cannot write {out}: {e}', file=sys.stderr)
        return 4
    fig = figures(lut)
    missing = [c.tag for c in cams if c.uid not in images]
    print(os.path.abspath(out))
    print(f'stitch frames: {spec.name} ({lut.kind}) {lut.nx} x {lut.ny} px from {len(images)} of {len(cams)} '
          f'cameras: {fig["covered_pct"]:.1f} % covered, {fig["body_pct"]:.1f} % body, {fig["empty_pct"]:.1f} % '
          f'empty; tables {t_build:.1f} s, stitch {t_stitch:.2f} s', file=sys.stderr)
    if missing:
        print(f'  no frame for {", ".join(missing)}: its share went to the cameras next to it', file=sys.stderr)
    if gains:
        tags = {c.uid: c.tag for c in cams}
        print('  gains ' + ', '.join(f'{tags[u]} {float(np.mean(g)):.3f}' for u, g in gains.items()), file=sys.stderr)
        note = clipped_note(gains, tags)
        if note:
            print(f'  gains clipped: {note}', file=sys.stderr)
    return 0


# =========================================================================== the assistant's and MCP tool
def tool(project, engine, view='pano', width=None, preset_name=None, variant=None, cancel=None) -> dict:
    """The stitch_views tool: build a view's tables for the design and stitch the synthetic parking world into it
    (synth.parking_world, each camera rendered through its lens model): the coverage, the seams, the pixels shown
    as the body or empty, the build and stitch times. Writes nothing."""
    from . import synth
    from .stitch import stitch as do_stitch, estimate_gains
    v = _variant_of(project, None, variant)
    if not any(c.visible for c in v.cameras):
        return {'error': 'no visible camera in the variant'}
    try:
        text = str(view or 'pano')
        if preset_name and text in ('bowl', 'bowl_view'):
            text = f'bowl:{preset_name}'
        spec = preset(text)
    except ValueError as e:
        return {'error': str(e)}
    try:
        width = None if width is None else int(width)
    except (TypeError, ValueError):
        return {'error': f'width {width!r}: give a whole number of pixels'}
    if spec.kind == 'pano' and width is None and ':' not in text:
        spec = ViewSpec.from_dict({**spec.to_dict(), 'width': 1920})          # a quick look: the preview size
    elif width is not None and spec.kind != 'bev':
        d = spec.to_dict()
        d['width'] = width
        if spec.kind == 'bowl':
            d['height'] = int(round(width * BOWL_SIZE[1] / BOWL_SIZE[0]))
        spec = ViewSpec.from_dict(d)
    if spec.kind != 'pano' and getattr(getattr(project, 'vehicle', None), 'mesh', None) is None:
        return {'error': 'the bird\'s-eye and bowl views need the vehicle body (none in the project)'}
    result = None if spec.kind == 'pano' else engine.analyse(project, v)
    if spec.kind != 'pano' and result is None:
        return {'error': 'no analysis result for the variant'}
    t0 = time.perf_counter()
    lut = build(project, engine, result, spec, variant=v)
    t_build = time.perf_counter() - t0
    if cancel is not None and cancel():
        return {'error': 'cancelled'}
    world = synth.parking_world(project)
    cams = [c for c in v.cameras if c.uid in lut.uids]
    images = {}
    for c in cams:
        w, h = project.module_for(c).width_px, project.module_for(c).height_px
        s = min(1.0, 640.0 / max(w, 1))
        images[c.uid] = synth.render_capture(project, engine, c, max(16, int(w * s)), max(16, int(h * s)),
                                             world=world, noise=0)
        if cancel is not None and cancel():
            return {'error': 'cancelled'}
    t0 = time.perf_counter()
    gains = estimate_gains(lut, images) if len(images) > 1 else None
    do_stitch(lut, images, gains=gains)
    t_stitch = time.perf_counter() - t0
    fig = figures(lut)
    out = {'schema': SCHEMA, 'view': spec.name, 'kind': lut.kind, 'variant': v.name,
           'size_px': [lut.nx, lut.ny], 'cameras': [c.tag for c in cams],
           'covered_pct': fig['covered_pct'], 'body_pct': fig['body_pct'], 'empty_pct': fig['empty_pct'],
           'share_pct_by_camera': fig['cameras'], 'build_s': round(t_build, 2), 'stitch_s': round(t_stitch, 2),
           'gains': {c.tag: round(float(np.mean(gains[c.uid])), 3) for c in cams if gains and c.uid in gains},
           'scene': 'the synthetic parking world (core.synth.parking_world), each camera rendered through its lens '
                    'model at about 640 px wide'}
    m = lut.meta or {}
    if lut.kind == 'pano':
        out.update(seams=m.get('seams'), centre=[round(x, 3) for x in m.get('centre', [])], stitch=m.get('stitch'),
                   surface=m.get('surface'), surface_text=m.get('surface_text'),
                   blocking=m.get('blocking'), convention=PANO_CONVENTION,
                   body_note='the pixels every camera sees blocked by the car show the roof as the best camera sees '
                             'it (body_pct); a runtime can paint them over')
    else:
        tag = {c.uid: c.tag for c in v.cameras}
        out['seams'] = [{'cameras': [tag.get(s.a, s.a), tag.get(s.b, s.b)], 'angle_deg': round(float(s.angle), 2),
                         'around': 'the body centre, on the ground (the analysis seams)'} for s in result.seams]
        if lut.kind == 'bowl':
            out.update(virtual_camera={k: m['virtual_camera'][k] for k in ('position', 'yaw', 'pitch', 'hfov_deg',
                                                                            'projection')}, bowl=m.get('bowl'))
    out['note'] = ('Tables only: nothing changed. The window\'s live views and File > Export > 360 panorama / 3D bowl '
                   'view remap tables (or run_batch --export DIR --formats pano_lut,bowl_view_lut) write them.')
    return out
