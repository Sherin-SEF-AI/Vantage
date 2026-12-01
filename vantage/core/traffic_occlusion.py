"""Traffic occlusion: what the rig still sees with other vehicles around it.

The coverage analysis and the perception range ask what the car's own body, its rig and its housings hide. On the
road the view is also cut by the traffic around the car. This study puts a small set of fixed, parametric traffic
scenes around the vehicle and reports, per scene, what is left: the ground the cameras (and lidars) still see, the
range at which each object class is still resolved, per camera and for the rig, and the loss against the empty road.

Scenes (data, no randomness; x forward, y left, metres, the vehicle frame; "front" and "rear" are the body's bounding
box, "middle" its centre; a lane is lane_width_m wide and the car drives in the middle of its own):
    car_ahead        one car in the car's lane, its rear speed_kmh × time_gap_s ahead of the front bumper
    truck_alongside  one truck in the lane to the left, its middle level with the car's middle
    bus_at_junction  one bus crossing ahead at right angles, its near side junction_gap_m ahead of the front bumper,
                     its middle on the car's axis
    parked_cars      six cars parked along the kerb on the right, parked_pitch_m apart, their near sides kerb_gap_m
                     outside the lane's edge, from two behind the car's middle to three ahead of it
    stop_and_go      eight cars: one ahead and one behind in the car's lane, jam_gap_m bumper to bumper, and three in
                     each neighbouring lane (level with the car, one car pitch ahead, one behind)
    custom           the project's own neighbours (analysis.traffic.neighbours: kind, x, y, yaw and, optionally,
                     length, width, height), when it has any
A neighbour is a box standing on the ground: length × width × height of its class (SIZES: core.bev_backends'
typical class sizes), turned by its yaw about the vertical.

Engine. The neighbours' boxes go into each camera's occlusion cube map the way a sensor housing does: an exact ray
test of the box at the centre of every texel inside its footprint (core.housings.layer), merged into the map the
engine hands out for the variant (core.occlusion.composite), the nearer surface kept. Everything else is the app's
own code on those maps: the ground through core.analysis.eval_points, the ranges through core.perception.analyse, a
lidar's ground through core.sensor_coverage.lidar_view. No second visibility test exists.

Objects behind neighbours are judged by their extent (core.extent, on by default here: extent_occlusion): an object
counts as seen when at least min_visible of it shows past the neighbours, and its pixel height is the visible
part's. The empty-road figures are computed the same way, so a loss is the neighbours' doing alone. With the default
settings they differ slightly from the Perception range page's, which judges an object by its centre unless its own
switch is on.

Figures per scene.
    ground      inside the map (ahead_m, behind_m, side_m about the body's middle, cell_m cells, the body's own
                bounding box left out): the area some camera sees on the empty road, the area still seen, the area
                lost, split into the ground the neighbours stand on (occupied) and the ground behind them (shadowed)
    ROI         the coverage analysis's region and height: the share covered on the empty road and in the scene
    classes     per class: the range ahead, the median over all directions, per sector the shortest range against the
                required range (the perception range's), and the share of the area in which the rig resolves the
                class on the empty road that it still resolves (cells of the azimuth × range grid weighted by their
                ground area)
    cameras     per camera: the ground it still sees and, per class, the share of its own empty-road area it keeps;
                its mounting height beside it (a camera above the neighbours' roofs keeps more)
    lidars      per lidar: the ground it reaches on the empty road and in the scene

Findings (warnings): a scene that removes more than issue_roi_loss_pct of the covered ROI; a class whose shortest
range in a sector meets the required range on the empty road and not in the scene; a sector whose required region
(out to the required range) loses more than issue_region_loss_pct of what was resolved.

Frame: the vehicle (ISO 8855, rear axle on the ground). Weather: clear (the scenes change the geometry only).
"""
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .cache import ResultCache, design_key, safe_key

SCHEMA = 'vantage.traffic_occlusion/1'
FRAME = 'vehicle (ISO 8855, rear axle)'
CACHE_VERSION = 1
CACHE_KEPT = 6

# length, width, height (m) per neighbour kind: core.bev_backends.CLASS_PRIORS' typical sizes (a test holds the two
# equal); 'box' has no size of its own
SIZES = {'car': (4.5, 1.85, 1.50), 'truck': (8.0, 2.5, 3.20), 'bus': (11.0, 2.55, 3.20),
         'motorcyclist': (2.1, 0.8, 1.50), 'cyclist': (1.8, 0.6, 1.70), 'pedestrian': (0.6, 0.6, 1.65),
         'box': (1.0, 1.0, 1.0)}
KINDS = tuple(SIZES)
SCENES = (
    ('car_ahead', 'Car ahead at a time gap'),
    ('truck_alongside', 'Truck alongside in the next lane'),
    ('bus_at_junction', 'Bus crossing at a junction'),
    ('parked_cars', 'Parked cars along the kerb'),
    ('stop_and_go', 'Dense stop-and-go traffic'),
)
SCENE_IDS = tuple(s for s, _ in SCENES)
SCENE_LABEL = dict(SCENES, custom='The project\'s own neighbours')
CUSTOM = 'custom'
MAX_NEIGHBOURS = 40
PARKED_AT = (-2, -1, 0, 1, 2, 3)        # parked cars, in pitches from the car's middle
ASSUMPTIONS = (
    'Lane width 3.5 m: assumed, a common design width (motorway lanes are 3.5 to 3.75 m in Europe, 3.6 m in the US; '
    'urban lanes are often narrower). Set lane_width_m.',
    'The car ahead follows at speed × time gap, 50 km/h × 2 s = 27.8 m by default: assumed (the two-second rule).',
    'Stop-and-go: 2 m bumper to bumper; the bus crosses 6 m ahead of the front bumper; parked cars stand 6 m apart, '
    '0.5 m outside the lane\'s edge: all assumed, all settings.',
    'A neighbour is a box of its class\'s typical length, width and height (core.bev_backends.CLASS_PRIORS) standing '
    'on the ground: no ground clearance, no windows, no wheel arches. A real car lets a low camera see under and '
    'through it a little; the box does not, so the losses are on the safe (larger) side.',
    'The neighbours stand still relative to the car: a scene is one instant.',
    'Objects are judged by their extent (core.extent): at least min_visible of the object in view, 0.5, assumed.',
)
LIMITS_TEXT = (
    'A handful of fixed scenes, not a traffic simulation: they show which cameras a typical neighbour takes away, '
    'not how often it happens. For frequencies, drive the rig in simulation (the campaign and the risk coverage).',
    'The cube maps\' texels (0.45° at a face centre) set how sharp a neighbour\'s shadow edge is: about 8 cm at 10 m.',
    'Radars are not included (a radar sees under and around vehicles by multipath, which the box model cannot say).',
    'A lidar\'s ground is its beams\' reach in its field and range past the vehicle and the neighbours; points on '
    'objects behind neighbours are not counted here.',
    'Clear weather, flat ground: the road geometry and the weather studies are not combined with the scenes.',
)
LIMITS = {'lane_width_m': (2.0, 6.0), 'speed_kmh': (0.0, 250.0), 'time_gap_s': (0.1, 10.0), 'jam_gap_m': (0.3, 20.0),
          'junction_gap_m': (0.5, 60.0), 'kerb_gap_m': (0.0, 5.0), 'parked_pitch_m': (4.6, 30.0),
          'ahead_m': (5.0, 300.0), 'behind_m': (5.0, 300.0), 'side_m': (3.0, 100.0), 'cell_m': (0.05, 2.0),
          'issue_roi_loss_pct': (0.0, 100.0), 'issue_region_loss_pct': (0.0, 100.0)}
NEIGHBOUR_LIMITS = {'x': (-500.0, 500.0), 'y': (-500.0, 500.0), 'yaw': (-360.0, 360.0), 'length': (0.05, 30.0),
                    'width': (0.05, 30.0), 'height': (0.05, 10.0)}
MAX_CELLS = 400_000


# =========================================================================== settings
@dataclass
class Neighbour:
    name: str
    kind: str
    x: float                         # the middle of its footprint, vehicle frame
    y: float
    yaw: float                       # degrees about +z; 0: heading the car's way
    length: float
    width: float
    height: float

    def to_dict(self):
        return asdict(self)

    def corners(self) -> np.ndarray:
        """The footprint's four corners (4, 2), counter-clockwise."""
        a = math.radians(self.yaw)
        f = np.array([math.cos(a), math.sin(a)])
        s = np.array([-math.sin(a), math.cos(a)])
        c = np.array([self.x, self.y])
        hl, hw = self.length / 2, self.width / 2
        return np.array([c + hl * f + hw * s, c - hl * f + hw * s, c - hl * f - hw * s, c + hl * f - hw * s])

    def inside(self, xy) -> np.ndarray:
        """Which ground points (N, 2) lie under the box."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        a = math.radians(self.yaw)
        dx, dy = xy[:, 0] - self.x, xy[:, 1] - self.y
        lx = dx * math.cos(a) + dy * math.sin(a)
        ly = -dx * math.sin(a) + dy * math.cos(a)
        return (np.abs(lx) <= self.length / 2) & (np.abs(ly) <= self.width / 2)


def clean_neighbour(d, n=0) -> Neighbour | None:
    """A neighbour from what a project file may hold; None when it is unusable (no position, a size of zero)."""
    if not isinstance(d, dict):
        return None
    kind = d.get('kind') if isinstance(d.get('kind'), str) and d['kind'] in SIZES else 'car'
    size = dict(zip(('length', 'width', 'height'), SIZES[kind]))
    vals = {}
    for k, (lo, hi) in NEIGHBOUR_LIMITS.items():
        v = d.get(k, size.get(k, 0.0 if k == 'yaw' else None))
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v):
            return None
        vals[k] = min(max(v, lo), hi)
    return Neighbour(str(d.get('name') or f'{kind} {n + 1}')[:40], kind, **vals)


@dataclass
class TrafficSettings:
    scenes: list = field(default_factory=lambda: list(SCENE_IDS))    # the preset scenes to run
    neighbours: list = field(default_factory=list)                   # the project's own: the scene 'custom'
    lane_width_m: float = 3.5           # assumed
    speed_kmh: float = 50.0             # the car ahead: its gap is speed × time gap
    time_gap_s: float = 2.0             # assumed (the two-second rule)
    jam_gap_m: float = 2.0              # stop-and-go: bumper to bumper, assumed
    junction_gap_m: float = 6.0         # the crossing bus's near side ahead of the front bumper, assumed
    kerb_gap_m: float = 0.5             # parked cars' near sides outside the lane's edge, assumed
    parked_pitch_m: float = 6.0         # parked cars, middle to middle, assumed
    extent_occlusion: str = 'on'        # objects judged by their extent (core.extent); off: by their centre
    ahead_m: float = 60.0               # the ground map: ahead of, behind and to each side of the body's middle
    behind_m: float = 30.0
    side_m: float = 15.0
    cell_m: float = 0.25
    lidars: bool = True                 # also each lidar's ground
    issue_roi_loss_pct: float = 10.0    # a finding: a scene removes more than this share of the covered ROI
    issue_region_loss_pct: float = 25.0  # a finding: … of a sector's required region that was resolved

    def to_dict(self):
        return asdict(self)

    def result_dict(self) -> dict:
        """What the result's numbers depend on (the findings' thresholds are applied on top)."""
        d = self.to_dict()
        d.pop('issue_roi_loss_pct')
        d.pop('issue_region_loss_pct')
        return d

    @staticmethod
    def from_dict(d) -> 'TrafficSettings':
        """Tolerant of junk: unknown scene ids and unusable neighbours dropped, numbers clamped to LIMITS."""
        from .extent import mode_of
        s = TrafficSettings()
        d = d if isinstance(d, dict) else {}
        sc = d.get('scenes')
        if isinstance(sc, str):
            sc = [x.strip() for x in sc.split(',')]
        if isinstance(sc, (list, tuple)):
            keep = {str(x) for x in sc}
            s.scenes = [x for x in SCENE_IDS if x in keep]
        nb = d.get('neighbours')
        if isinstance(nb, (list, tuple)):
            out = [clean_neighbour(x, i) for i, x in enumerate(list(nb)[:MAX_NEIGHBOURS])]
            s.neighbours = [n.to_dict() for n in out if n is not None]
        for k, (lo, hi) in LIMITS.items():
            if k in d:
                try:
                    x = float(d[k])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x):
                    setattr(s, k, min(max(x, lo), hi))
        if 'extent_occlusion' in d:
            s.extent_occlusion = mode_of(d['extent_occlusion'])
        if isinstance(d.get('lidars'), bool):
            s.lidars = d['lidars']
        cells = (s.ahead_m + s.behind_m) * 2 * s.side_m / s.cell_m ** 2
        if cells > MAX_CELLS:                               # at most MAX_CELLS cells in the ground map
            s.cell_m = math.sqrt((s.ahead_m + s.behind_m) * 2 * s.side_m / MAX_CELLS)
        return s

    def scene_ids(self) -> list:
        """The scenes a run evaluates: the chosen presets, then 'custom' when the project has neighbours."""
        return list(self.scenes) + ([CUSTOM] if self.neighbours else [])


def settings_of(project) -> TrafficSettings:
    return TrafficSettings.from_dict(getattr(getattr(project, 'analysis', None), 'traffic', None) or {})


# =========================================================================== the scenes
def _n(name, kind, x, y, yaw=0.0) -> Neighbour:
    return Neighbour(name, kind, float(x), float(y), float(yaw), *SIZES[kind])


def scene_neighbours(scene_id: str, settings: TrafficSettings | None = None, body=(-0.8, 3.2, 0.9)) -> list:
    """The neighbours of a scene around a body whose bounding box runs from body[0] (rear) to body[1] (front) along x
    and is body[2] wide to each side of y = 0: [Neighbour]. Unknown ids give []."""
    st = settings or TrafficSettings()
    rear, front = float(body[0]), float(body[1])
    mid = 0.5 * (rear + front)
    W = st.lane_width_m
    car_l, car_w, _ = SIZES['car']
    if scene_id == 'car_ahead':
        gap = st.speed_kmh / 3.6 * st.time_gap_s
        return [_n('car ahead', 'car', front + gap + car_l / 2, 0.0)]
    if scene_id == 'truck_alongside':
        return [_n('truck', 'truck', mid, W)]
    if scene_id == 'bus_at_junction':
        return [_n('bus', 'bus', front + st.junction_gap_m + SIZES['bus'][1] / 2, 0.0, 90.0)]
    if scene_id == 'parked_cars':
        y = -(W / 2 + st.kerb_gap_m + car_w / 2)
        return [_n(f'parked car {i + 1}', 'car', mid + k * st.parked_pitch_m, y) for i, k in enumerate(PARKED_AT)]
    if scene_id == 'stop_and_go':
        pitch = car_l + st.jam_gap_m
        out = [_n('car ahead', 'car', front + st.jam_gap_m + car_l / 2, 0.0),
               _n('car behind', 'car', rear - st.jam_gap_m - car_l / 2, 0.0)]
        for side, y in (('left', W), ('right', -W)):
            out += [_n(f'{side} car {i + 1}', 'car', mid + k * pitch, y) for i, k in enumerate((-1, 0, 1))]
        return out
    if scene_id == CUSTOM:
        return [n for n in (clean_neighbour(d, i) for i, d in enumerate(st.neighbours)) if n is not None]
    return []


def describe_scene(scene_id: str, neighbours: list) -> str:
    """The scene in words and numbers (the docs, the JSON)."""
    parts = [f'{n.name}: {n.kind} {n.length:g} × {n.width:g} × {n.height:g} m at x {n.x:.2f}, y {n.y:.2f} m'
             + (f', turned {n.yaw:g}°' if abs(n.yaw) > 1e-9 else '') for n in neighbours]
    return f'{SCENE_LABEL.get(scene_id, scene_id)}. ' + '; '.join(parts) + '.'


# =========================================================================== the neighbours as occluders
def neighbour_solids(neighbours: list, scene_id: str = '') -> list:
    """The neighbours as housing solids (core.housings.Housing boxes): what core.housings.layer ray-tests."""
    from . import housings as H
    from .mathutil import rot_z_deg
    out = []
    for i, n in enumerate(neighbours):
        c = np.array([n.x, n.y, n.height / 2])
        half = np.array([n.length / 2, n.width / 2, n.height / 2])
        R = np.asarray(rot_z_deg(n.yaw), float)
        key = ('traffic', scene_id, i, tuple(np.round(np.r_[c, half, R.ravel()], 6).tolist()))
        out.append(H.Housing('traffic', f'traffic:{scene_id}:{i}', n.name, n.name, 'traffic', c, half, R, False,
                             c.copy(), 0, key))
    return out


def empty_cube(pos, n: int | None = None):
    """A cube map with nothing in it (no vehicle: the validation's analytic scenes)."""
    from . import occlusion as OC
    n = n or OC.FACE_N
    return OC.CubeDepth(np.full((6, n, n), np.inf, np.float32), np.zeros((6, n, n), np.uint8), pos)


def scene_cube(base, solids: list):
    """The cube map base (the engine's, for the variant: body, rig and housings) with the neighbours' boxes merged
    in: each box's layer (core.housings.layer: an exact ray test at every texel centre inside its footprint) composited
    by core.occlusion.composite, and the nearer surface kept where the body, the rig or a housing lies in front."""
    from . import housings as H
    from . import occlusion as OC
    if not solids:
        return base
    n = base.depth.shape[1]
    comp = OC.composite(base, [H.layer(h, base.pos, n) for h in solids], solids)
    back = base.depth < comp.depth
    if back.any():
        comp.depth[back] = base.depth[back]
        comp.shade[back] = base.shade[back]
        comp.hid[back] = -1
    return comp


class SceneEngine:
    """The engine as the studies ask for it (vehicle_geom, cube), with a scene's neighbours in every cube map. The
    maps without the neighbours are the wrapped engine's own (and stay in its cache); the composites live here."""

    def __init__(self, engine, vg, neighbours: list, scene_id: str = ''):
        self.engine = engine
        self._vg = vg
        self.solids = neighbour_solids(neighbours, scene_id)
        self._cubes: dict = {}

    @property
    def vg(self):
        return self._vg

    def vehicle_geom(self, project=None, variant=None):
        return self._vg

    def cube(self, pos, vg=None):
        key = tuple(np.round(np.asarray(pos, float), 6).tolist())
        hit = self._cubes.get(key)
        if hit is None:
            base = self.engine.cube(pos, self._vg) if self._vg is not None else empty_cube(pos)
            hit = self._cubes[key] = scene_cube(base, self.solids)
        return hit


# =========================================================================== the result
@dataclass
class TrafficResult:
    settings: TrafficSettings
    variant: str
    variant_uid: str
    grid: dict                       # x0, y0, cell, nx, ny of the ground map
    empty: dict                      # the empty road: 'ground', 'roi', 'classes', 'cameras', 'lidars'
    scenes: list                     # per scene: the document described in to_doc
    maps: dict                       # scene id -> (ny, nx) int8: 0 not seen on the empty road, 1 still seen,
    #                                  2 shadowed, 3 occupied by a neighbour, -1 under the car
    extent: dict                     # the extent settings used (mode, min_visible, samples)
    findings: list = field(default_factory=list)       # [{'severity', 'kind', 'scene', 'message'}]
    notes: list = field(default_factory=list)
    seconds: float = 0.0
    finished_at: float = 0.0

    def scene(self, scene_id):
        return next((s for s in self.scenes if s['id'] == scene_id), None)


_CACHE = ResultCache(CACHE_KEPT, 'traffic occlusion')


def _variant_of(project, variant=None):
    if variant is None:
        return project.variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    return variant


def _perception_settings(project, st: TrafficSettings):
    """The perception range's settings with this study's extent switch."""
    from . import perception as PR
    d = dict(getattr(project.analysis, 'perception', None) or {})
    d['extent_occlusion'] = st.extent_occlusion
    return PR.PerceptionSettings.from_dict(d)


def cache_key(project, settings: TrafficSettings | None = None, variant=None) -> str:
    """The key of a design and settings: the design (cache.design_key), this study's settings, the perception
    range's (classes, required ranges, grid, extent thresholds), the ROI and the analysis grid."""
    st = settings or settings_of(project)
    a = project.analysis
    extra = {'schema': SCHEMA, 'v': CACHE_VERSION, 'settings': st.result_dict(),
             'perception': _perception_settings(project, st).to_dict(), 'roi': project.roi.to_dict(),
             'cell': round(float(a.cell_m), 6), 'obstacle_mode': a.obstacle_mode,
             'visible': [bool(c.visible) for c in _variant_of(project, variant).cameras]}
    return design_key(project, variant, extra)


def _with_thresholds(res, st: TrafficSettings):
    """The result with its findings by st's thresholds: the cache keeps the figures, which do not depend on them,
    so a result computed under other thresholds is handed out with the findings worked out again (cheap)."""
    if res is None or (res.settings.issue_roi_loss_pct, res.settings.issue_region_loss_pct) == \
            (st.issue_roi_loss_pct, st.issue_region_loss_pct):
        return res
    out = dataclasses.replace(res, settings=st)
    out.findings = _findings(out)
    return out


def cached(project, settings: TrafficSettings | None = None, variant=None) -> TrafficResult | None:
    """The result for exactly this design and these settings when it has been computed, else None (cheap)."""
    st = settings or settings_of(project)
    return _with_thresholds(_CACHE.get(safe_key(cache_key, project, st, variant, what='traffic occlusion')), st)


def clear_cache():
    _CACHE.clear()


def _r(v, nd=3):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def _pct(part, whole) -> float:
    """part as a percentage of whole (part is a subset: at most 100, whatever the sums round to)."""
    return min(100.0, 100.0 * float(part) / float(whole)) if whole > 0 else 0.0


# =========================================================================== the run
def run(project, engine=None, settings: TrafficSettings | None = None, variant=None, progress=None, cancel=None,
        use_cache=True) -> TrafficResult | None:
    """The study for a variant (default the active one). Returns None when cancelled, when the project has no
    vehicle body or the variant no visible camera. Cached on cache_key."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    key = safe_key(cache_key, project, st, v, what='traffic occlusion')
    if not use_cache:
        _CACHE.pop(key)
    res = _CACHE.get_or_compute(key, lambda: _run(project, engine, st, v, progress, cancel or (lambda: False)))
    return _with_thresholds(res, st)


class _View:
    """One evaluation (the empty road or a scene): the perception result and what each camera and lidar sees of the
    ground map and of the ROI."""

    def __init__(self, pr, cam_ground, cam_roi, lidar_ground):
        self.pr, self.cam_ground, self.cam_roi, self.lidar_ground = pr, cam_ground, cam_roi, lidar_ground


def _evaluate(p, eng, pst, cams, intrs, lidars, P_ground, P_roi, cancel) -> _View | None:
    from . import perception as PR
    from . import sensor_coverage as SC
    from .analysis import eval_points
    pr = PR.analyse(p, eng, settings=pst, cancel=cancel, weather='clear')
    if pr is None:
        return None
    cg = np.zeros((len(cams), len(P_ground)), bool)
    cr = np.zeros((len(cams), len(P_roi)), bool)
    for i, (c, intr) in enumerate(zip(cams, intrs)):
        if cancel():
            return None
        cube = eng.cube(c.pos())
        cg[i] = eval_points(P_ground, c, intr, cube)[0]
        if len(P_roi):
            cr[i] = eval_points(P_roi, c, intr, cube)[0]
    lg = np.zeros((len(lidars), len(P_ground)), bool)
    for i, s in enumerate(lidars):
        if cancel():
            return None
        lg[i] = SC.lidar_view(p, s, eng.cube(s.pos())).sees(P_ground)
    return _View(pr, cg, cr, lg)


def _area_weights(pr) -> np.ndarray:
    """(R,) the ground area of a cell of the azimuth × range grid at each range, m²."""
    r = np.asarray(pr.ranges, float)
    return r * np.gradient(r) * (2 * math.pi / len(pr.az))


def _class_rows(pr, base=None) -> dict:
    """Per class: range ahead, median, sectors; with base (the empty road's result) also what is kept."""
    from .perception import _sector_of
    w = _area_weights(pr)
    sec = _sector_of(pr.az)
    out = {}
    for k, cls in enumerate(pr.classes):
        row = {'ahead_m': float(pr.far[k, 0]), 'median_m': float(np.median(pr.far[k])),
               'passed': sum(1 for s in pr.sectors if s['classes'][cls.name]['pass']),
               'sectors': {s['name']: {'required_m': s['required_m'], 'min_m': s['classes'][cls.name]['min_m'],
                                       'pass': s['classes'][cls.name]['pass']} for s in pr.sectors}}
        if base is not None:
            was, now = base.count[k] > 0, pr.count[k] > 0
            row['kept_area_pct'] = _pct((w[None, :] * (was & now)).sum(), (w[None, :] * was).sum())
            for si, s in enumerate(pr.sectors):
                m = (sec == si)[:, None] & (pr.ranges[None, :] <= s['required_m'])
                ww = w[None, :] * (m & was)
                row['sectors'][s['name']]['region_lost_pct'] = _pct((ww * ~now).sum(), ww.sum())
                e = base.sectors[si]['classes'][cls.name]
                row['sectors'][s['name']].update(min_empty_m=e['min_m'], pass_empty=e['pass'])
            row.update(ahead_empty_m=float(base.far[k, 0]), median_empty_m=float(np.median(base.far[k])),
                       passed_empty=sum(1 for s in base.sectors if s['classes'][cls.name]['pass']))
        out[cls.name] = row
    return out


def _camera_rows(cams, view: _View, base: _View | None, cell_area: float) -> list:
    w = _area_weights(view.pr)
    rows = []
    for i, c in enumerate(cams):
        seen = float(view.cam_ground[i].sum() * cell_area)
        row = {'uid': c.uid, 'tag': c.tag, 'height_m': float(c.z), 'ground_seen_m2': seen}
        res = view.pr.resolved
        per = {}
        for k, cls in enumerate(view.pr.classes):
            now = res[i, k]
            d = {'ahead_m': float(view.pr.cam_far[i, k, 0]), 'best_m': float(view.pr.cam_far[i, k].max())}
            if base is not None:
                was = base.pr.resolved[i, k]
                d['kept_area_pct'] = _pct((w[None, :] * (was & now)).sum(), (w[None, :] * was).sum())
                d['best_empty_m'] = float(base.pr.cam_far[i, k].max())
            per[cls.name] = d
        row['classes'] = per
        if base is not None:
            was = base.cam_ground[i]
            row['ground_seen_empty_m2'] = float(was.sum() * cell_area)
            row['ground_kept_pct'] = _pct((was & view.cam_ground[i]).sum(), was.sum())
        rows.append(row)
    return rows


def _lidar_rows(lidars, view: _View, base: _View | None, cell_area: float) -> list:
    rows = []
    for i, s in enumerate(lidars):
        row = {'uid': s.uid, 'tag': s.tag, 'height_m': float(s.z),
               'ground_seen_m2': float(view.lidar_ground[i].sum() * cell_area)}
        if base is not None:
            was = base.lidar_ground[i]
            row['ground_seen_empty_m2'] = float(was.sum() * cell_area)
            row['ground_kept_pct'] = _pct((was & view.lidar_ground[i]).sum(), was.sum())
        rows.append(row)
    return rows


def _run(project, engine, st, v, progress, stop) -> TrafficResult | None:
    from .analysis import Engine
    from .lens import resolve
    from .materials import _project_for
    t0 = time.perf_counter()

    def prog(f):
        if progress is not None:
            progress(min(max(float(f), 0.0), 1.0))
    p = _project_for(project, v)
    eng = engine or Engine()
    vg = eng.vehicle_geom(p, v)
    cams = [c for c in v.cameras if c.visible]
    if vg is None or not cams:
        return None
    intrs = [resolve(p.module_for(c), p.lens_for(c)) for c in cams]

    def finite(o):
        return all(math.isfinite(float(getattr(o, k))) for k in ('x', 'y', 'z', 'yaw', 'pitch', 'roll'))
    lidars = [s for s in v.sensors if s.visible and s.kind == 'lidar' and finite(s)] if st.lidars else []
    pst = _perception_settings(p, st)
    lo, hi = vg.bbox
    body = (float(lo[0]), float(hi[0]), float(max(abs(lo[1]), abs(hi[1]))))
    mid = 0.5 * (body[0] + body[1])
    # ---- the ground map
    cell = float(st.cell_m)
    x0, y0 = mid - st.behind_m, -st.side_m
    nx, ny = int(math.ceil((st.ahead_m + st.behind_m) / cell)), int(math.ceil(2 * st.side_m / cell))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * cell, y0 + (np.arange(ny) + 0.5) * cell)
    P_ground = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    under = ((P_ground[:, 0] > lo[0]) & (P_ground[:, 0] < hi[0]) & (P_ground[:, 1] > lo[1]) & (P_ground[:, 1] < hi[1]))
    grid = {'x0': x0, 'y0': y0, 'cell': cell, 'nx': nx, 'ny': ny}
    # ---- the ROI, at the height the coverage analysis uses
    rg = eng.roi_grid(p, None, v)
    z = {'ground': 0.0, 'pole05': 0.5, 'pole10': 1.0, 'child': 0.9}.get(p.analysis.obstacle_mode, 0.0)
    P_roi = rg.points(z)[rg.roi] if rg is not None else np.zeros((0, 3))
    # ---- the empty road
    plain = SceneEngine(eng, vg, [])
    base = _evaluate(p, plain, pst, cams, intrs, lidars, P_ground, P_roi, stop)
    if base is None:
        return None
    ids = st.scene_ids()
    prog(1.0 / (len(ids) + 1))
    ca = cell * cell
    seen0 = base.cam_ground.any(axis=0) & ~under
    roi0 = base.cam_roi.any(axis=0) if len(cams) else np.zeros(len(P_roi), bool)
    lid0 = base.lidar_ground.any(axis=0) & ~under if len(lidars) else np.zeros(len(P_ground), bool)
    empty = {'ground': {'map_area_m2': float((~under).sum() * ca), 'seen_m2': float(seen0.sum() * ca)},
             'roi': {'area_m2': float(len(P_roi) * rg.cell ** 2) if rg is not None else 0.0,
                     'covered_pct': _pct(roi0.sum(), len(P_roi))},
             'classes': _class_rows(base.pr), 'cameras': _camera_rows(cams, base, None, ca),
             'lidars': _lidar_rows(lidars, base, None, ca),
             'lidar_ground_m2': float(lid0.sum() * ca),
             'passed': base.pr.metrics['passed'], 'checks': base.pr.metrics['checks']}
    scenes, maps, notes = [], {}, []
    for si, sid in enumerate(ids):
        if stop():
            return None
        nbs = scene_neighbours(sid, st, body)
        for n in nbs:                                   # a neighbour standing in the car is a user's slip: say so
            c = n.corners()
            if (c[:, 0].max() > lo[0] and c[:, 0].min() < hi[0] and c[:, 1].max() > lo[1] and c[:, 1].min() < hi[1]):
                notes.append(f'{SCENE_LABEL.get(sid, sid)}: {n.name} overlaps the car\'s own bounding box.')
        se = SceneEngine(eng, vg, nbs, sid)
        view = _evaluate(p, se, pst, cams, intrs, lidars, P_ground, P_roi, stop)
        if view is None:
            return None
        occ_g = np.zeros(len(P_ground), bool)
        occ_r = np.zeros(len(P_roi), bool)
        for n in nbs:
            occ_g |= n.inside(P_ground[:, :2])
            if len(P_roi):
                occ_r |= n.inside(P_roi[:, :2])
        seen = view.cam_ground.any(axis=0) & ~under
        lost = seen0 & ~seen
        roi = view.cam_roi.any(axis=0) if len(cams) else roi0
        rlost = roi0 & ~roi
        lid = view.lidar_ground.any(axis=0) & ~under if len(lidars) else lid0
        m = np.zeros(len(P_ground), np.int8)
        m[seen0 & seen] = 1
        m[lost] = 2
        m[lost & occ_g] = 3
        m[under] = -1
        maps[sid] = m.reshape(ny, nx)
        doc = {
            'id': sid, 'label': SCENE_LABEL.get(sid, sid), 'text': describe_scene(sid, nbs),
            'neighbours': [n.to_dict() for n in nbs],
            'ground': {'seen_empty_m2': float(seen0.sum() * ca), 'seen_m2': float((seen0 & seen).sum() * ca),
                       'lost_m2': float(lost.sum() * ca), 'lost_pct': _pct(lost.sum(), seen0.sum()),
                       'occupied_m2': float((lost & occ_g).sum() * ca),
                       'shadowed_m2': float((lost & ~occ_g).sum() * ca)},
            'roi': {'covered_empty_pct': _pct(roi0.sum(), len(P_roi)),
                    'covered_pct': _pct((roi0 & roi).sum(), len(P_roi)),
                    'lost_pct': _pct(rlost.sum(), roi0.sum()), 'occupied_pct': _pct((rlost & occ_r).sum(), roi0.sum()),
                    'shadowed_pct': _pct((rlost & ~occ_r).sum(), roi0.sum())},
            'classes': _class_rows(view.pr, base.pr),
            'cameras': _camera_rows(cams, view, base, ca),
            'lidars': _lidar_rows(lidars, view, base, ca),
            'lidar_ground': ({'seen_empty_m2': float(lid0.sum() * ca), 'seen_m2': float((lid0 & lid).sum() * ca),
                              'kept_pct': _pct((lid0 & lid).sum(), lid0.sum())} if len(lidars) else None),
            'passed': view.pr.metrics['passed'], 'passed_empty': base.pr.metrics['passed'],
            'checks': view.pr.metrics['checks']}
        scenes.append(doc)
        prog((si + 2) / (len(ids) + 1))
    ex = pst.extent()
    out = TrafficResult(st, v.name, v.uid, grid, empty, scenes, maps,
                        {'mode': ex.mode, 'min_visible': ex.min_visible, 'samples': [ex.cols, ex.rows],
                         'min_visible_status': 'assumed'},
                        notes=notes)
    if not ids:
        out.notes.append('No scene is selected and the project has no neighbours of its own: only the empty road '
                         'was evaluated.')
    if not lidars and st.lidars and any(s.kind == 'lidar' for s in v.sensors):
        out.notes.append('The variant\'s lidars are hidden: none was evaluated.')
    out.findings = _findings(out)
    out.seconds = time.perf_counter() - t0
    out.finished_at = time.time()
    return out


def _findings(res: TrafficResult) -> list:
    st = res.settings
    found = []
    for s in res.scenes:
        r = s['roi']
        if r['lost_pct'] > st.issue_roi_loss_pct:
            found.append({
                'severity': 'warning', 'kind': 'roi', 'scene': s['id'],
                'message': (f'{s["label"]}: the neighbours take away {r["lost_pct"]:.0f} % of the covered region of '
                            f'interest ({r["covered_empty_pct"]:.0f} % covered on the empty road, '
                            f'{r["covered_pct"]:.0f} % in the scene; {r["occupied_pct"]:.0f} % is ground they stand '
                            f'on, {r["shadowed_pct"]:.0f} % ground behind them). More than the '
                            f'{st.issue_roi_loss_pct:g} % this study warns at.')})
        dropped, regions = {}, {}
        for name, c in s['classes'].items():
            for sec, d in c['sectors'].items():
                if d.get('pass_empty') and not d['pass']:
                    dropped.setdefault(sec, []).append((name, d['min_empty_m'], d['min_m'], d['required_m']))
                if d.get('region_lost_pct', 0.0) > st.issue_region_loss_pct:
                    regions.setdefault(sec, []).append((name, d['region_lost_pct']))
        if dropped:
            worst = max(((sec, x) for sec, xs in dropped.items() for x in xs), key=lambda t: t[1][3] - t[1][2])
            sec, (name, was, now, req) = worst
            n = sum(len(xs) for xs in dropped.values())
            found.append({
                'severity': 'warning', 'kind': 'range', 'scene': s['id'],
                'message': (f'{s["label"]}: {n} sector and class check{"s" if n != 1 else ""} that pass on the empty '
                            f'road fail with the neighbours in place ({s["passed_empty"]} of {s["checks"]} pass on '
                            f'the empty road, {s["passed"]} in the scene), in the sector'
                            f'{"s" if len(dropped) != 1 else ""} {", ".join(sorted(dropped))}. Worst: '
                            f'{name.lower()} to the {sec}, resolved out to {was:.0f} m in every direction of the '
                            f'sector on the empty road and to {now:.0f} m in its worst direction in the scene, '
                            f'against {req:g} m required.')})
        if regions:
            sec, (name, lostp) = max(((sec, x) for sec, xs in regions.items() for x in xs), key=lambda t: t[1][1])
            found.append({
                'severity': 'warning', 'kind': 'region', 'scene': s['id'],
                'message': (f'{s["label"]}: the neighbours hide more than {st.issue_region_loss_pct:g} % of the '
                            f'required region (out to the required range) in the sector'
                            f'{"s" if len(regions) != 1 else ""} {", ".join(sorted(regions))}. Worst: '
                            f'{lostp:.0f} % of the {sec} region is lost for the class {name.lower()}.')})
    return found


# =========================================================================== issues
def issues(project, vg=None) -> list:
    """For the Issues list, from the cached result only (nothing when the study has not run for this design)."""
    from .rules import Issue
    v = project.variant
    if not any(c.visible for c in v.cameras):
        return []
    res = cached(project, None, v)
    if res is None:
        return []
    return [Issue(f['severity'], f['message'], SCENE_LABEL.get(f.get('scene'), '—'), [], 'traffic')
            for f in res.findings]


# =========================================================================== documents and files
def _text(res: TrafficResult) -> str:
    if not res.scenes:
        return 'No traffic scene was evaluated.'
    k0 = next(iter(res.empty['classes']))
    worst = max(res.scenes, key=lambda s: s['ground']['lost_pct'])
    bits = [f'{s["label"]}: {s["ground"]["lost_pct"]:.0f} % of the seen ground lost, {k0.lower()} ahead '
            f'{s["classes"][k0]["ahead_empty_m"]:.0f} → {s["classes"][k0]["ahead_m"]:.0f} m, '
            f'{s["passed"]} of {s["checks"]} sector checks pass ({s["passed_empty"]} on the empty road)'
            for s in res.scenes]
    return (f'{len(res.scenes)} traffic scene{"s" if len(res.scenes) != 1 else ""}; the most ground is lost in '
            f'"{worst["label"]}" ({worst["ground"]["lost_pct"]:.0f} %). ' + '. '.join(bits) + '.')


def _scene_summary(s: dict) -> dict:
    return {'id': s['id'], 'label': s['label'], 'text': s['text'],
            'ground': {k: _r(v, 1) for k, v in s['ground'].items()},
            'roi': {k: _r(v, 1) for k, v in s['roi'].items()},
            'passed': s['passed'], 'passed_empty': s['passed_empty'], 'checks': s['checks'],
            'classes': {n: {'ahead_m': _r(c['ahead_m'], 1), 'ahead_empty_m': _r(c['ahead_empty_m'], 1),
                            'median_m': _r(c['median_m'], 1), 'median_empty_m': _r(c['median_empty_m'], 1),
                            'kept_area_pct': _r(c['kept_area_pct'], 1),
                            'sectors_failing': sorted(k for k, d in c['sectors'].items() if not d['pass']),
                            'sectors_lost': sorted(k for k, d in c['sectors'].items()
                                                   if d['pass_empty'] and not d['pass'])}
                        for n, c in s['classes'].items()},
            'cameras': [{'tag': c['tag'], 'height_m': _r(c['height_m'], 2),
                         'ground_kept_pct': _r(c['ground_kept_pct'], 1),
                         'kept_area_pct': {n: _r(d['kept_area_pct'], 1) for n, d in c['classes'].items()}}
                        for c in s['cameras']],
            'lidars': [{'tag': x['tag'], 'height_m': _r(x['height_m'], 2),
                        'ground_kept_pct': _r(x['ground_kept_pct'], 1)} for x in s['lidars']]}


def summary(res: TrafficResult) -> dict:
    """The compact result for the assistant and the batch's printout."""
    e = res.empty
    return {'schema': SCHEMA, 'variant': res.variant, 'text': _text(res),
            'extent_occlusion': dict(res.extent),
            'empty_road': {'ground_seen_m2': _r(e['ground']['seen_m2'], 1),
                           'roi_covered_pct': _r(e['roi']['covered_pct'], 1),
                           'passed': e['passed'], 'checks': e['checks'],
                           'classes': {n: {'ahead_m': _r(c['ahead_m'], 1), 'median_m': _r(c['median_m'], 1)}
                                       for n, c in e['classes'].items()},
                           'lidar_ground_m2': _r(e['lidar_ground_m2'], 1)},
            'scenes': [_scene_summary(s) for s in res.scenes],
            'findings': [dict(f) for f in res.findings],
            'assumed': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT), 'notes': list(res.notes),
            'meaning': ('ground: the ground map some camera sees on the empty road and what the scene leaves of it '
                        '(occupied: under a neighbour, shadowed: behind one). kept_area_pct: of the area in which the '
                        'class is resolved on the empty road, the share still resolved. Ranges are from the '
                        'vehicle\'s middle, metres; a sector fails when its shortest range is below the required '
                        'range of the perception range study.'),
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
        return _r(o, 4)
    return o


def to_doc(res: TrafficResult, project=None) -> dict:
    return _clean({
        'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': res.variant, 'frame': FRAME,
        'units': {'position': 'm (vehicle frame)', 'range': 'm from the vehicle\'s middle', 'area': 'm²',
                  'angle': 'deg'},
        'settings': res.settings.to_dict(), 'extent_occlusion': res.extent, 'text': _text(res),
        'method': __doc__.split('Frame: the vehicle')[0].strip(),
        'assumptions': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT),
        'sizes': {k: list(v) for k, v in SIZES.items()},
        'grid': res.grid, 'empty_road': res.empty, 'scenes': res.scenes, 'findings': res.findings,
        'notes': list(res.notes), 'seconds': _r(res.seconds, 2)})


SCENE_COLUMNS = ('scene', 'class', 'sector', 'required_m', 'min_empty_m', 'min_m', 'pass_empty', 'pass',
                 'region_lost_pct', 'ahead_empty_m', 'ahead_m', 'median_empty_m', 'median_m', 'kept_area_pct',
                 'ground_lost_pct', 'roi_covered_empty_pct', 'roi_covered_pct')
CAMERA_COLUMNS = ('scene', 'sensor', 'kind', 'height_m', 'ground_seen_empty_m2', 'ground_seen_m2', 'ground_kept_pct',
                  'class', 'best_empty_m', 'best_m', 'kept_area_pct')


def scenes_csv(res: TrafficResult) -> str:
    """One row per scene, class and sector."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(SCENE_COLUMNS)
    for s in res.scenes:
        for name, c in s['classes'].items():
            for sec, d in c['sectors'].items():
                w.writerow([s['id'], name, sec, _r(d['required_m'], 2), _r(d['min_empty_m'], 2), _r(d['min_m'], 2),
                            int(bool(d['pass_empty'])), int(bool(d['pass'])), _r(d['region_lost_pct'], 2),
                            _r(c['ahead_empty_m'], 2), _r(c['ahead_m'], 2), _r(c['median_empty_m'], 2),
                            _r(c['median_m'], 2), _r(c['kept_area_pct'], 2), _r(s['ground']['lost_pct'], 2),
                            _r(s['roi']['covered_empty_pct'], 2), _r(s['roi']['covered_pct'], 2)])
    return buf.getvalue()


def cameras_csv(res: TrafficResult) -> str:
    """One row per scene, camera and class; one per scene and lidar."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CAMERA_COLUMNS)
    for s in res.scenes:
        for c in s['cameras']:
            for name, d in c['classes'].items():
                w.writerow([s['id'], c['tag'], 'camera', _r(c['height_m'], 3), _r(c['ground_seen_empty_m2'], 2),
                            _r(c['ground_seen_m2'], 2), _r(c['ground_kept_pct'], 2), name, _r(d['best_empty_m'], 2),
                            _r(d['best_m'], 2), _r(d['kept_area_pct'], 2)])
        for x in s['lidars']:
            w.writerow([s['id'], x['tag'], 'lidar', _r(x['height_m'], 3), _r(x['ground_seen_empty_m2'], 2),
                        _r(x['ground_seen_m2'], 2), _r(x['ground_kept_pct'], 2), '', '', '', ''])
    return buf.getvalue()


# plan-view colours (BGR)
_COLOURS = {0: ('not seen by a camera on the empty road', (205, 205, 205)),
            1: ('still seen', (150, 200, 120)),
            2: ('hidden behind a neighbour', (60, 150, 240)),
            3: ('under a neighbour', (110, 110, 110)),
            -1: ('the car', (60, 60, 60))}


def map_png(res: TrafficResult, scene_id: str, size=900) -> bytes:
    """A scene's ground map in plan view (forward up, left to the left): the ground some camera sees on the empty
    road, coloured by what the scene does to it; the neighbours outlined."""
    import cv2
    from .pngtext import put_text
    m = res.maps[scene_id]
    s = res.scene(scene_id)
    g = res.grid
    img = np.full(m.shape + (3,), 255, np.uint8)
    for k, (_, col) in _COLOURS.items():
        img[m == k] = col
    # rows are y (left positive), columns x (forward positive): turn so forward is up and left is left
    plan = np.ascontiguousarray(img.transpose(1, 0, 2)[::-1, ::-1])
    h, w = plan.shape[:2]
    k = max(1, int((size - 150) / max(h, w)))
    plan = cv2.resize(plan, (w * k, h * k), interpolation=cv2.INTER_NEAREST)

    def px(x, y):                       # vehicle frame -> the turned image
        col = (g['y0'] + g['ny'] * g['cell'] - y) / g['cell'] * k
        row = (g['x0'] + g['nx'] * g['cell'] - x) / g['cell'] * k
        return col, row
    for d in s['neighbours']:
        n = Neighbour(**d)
        pts = np.array([px(x, y) for x, y in n.corners()])
        cv2.polylines(plan, [np.round(pts * 16).astype(np.int32)], True, (30, 30, 30), 1, cv2.LINE_AA, 4)
    out = np.full((plan.shape[0] + 168, max(plan.shape[1], 720), 3), 255, np.uint8)
    out[:plan.shape[0], :plan.shape[1]] = plan
    y = plan.shape[0] + 18
    gr = s['ground']
    lines = (f'{gr["lost_pct"]:.0f} % of the ground seen on the empty road is lost ({gr["occupied_m2"]:.0f} m2 under '
             f'neighbours, {gr["shadowed_m2"]:.0f} m2 behind them)',
             f'{s["passed"]} of {s["checks"]} sector checks pass ({s["passed_empty"]} on the empty road)')
    put_text(out, f'{res.variant}: {s["label"]}', (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    for i, line in enumerate(lines):
        put_text(out, line, (8, y + 18 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
    for i, kk in enumerate((1, 2, 3, 0, -1)):
        label, col = _COLOURS[kk]
        yy = y + 56 + 18 * i
        cv2.rectangle(out, (8, yy - 10), (20, yy + 2), col, -1)
        cv2.rectangle(out, (8, yy - 10), (20, yy + 2), (90, 90, 90), 1)
        put_text(out, label, (28, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    return cv2.imencode('.png', out)[1].tobytes()


FILE_NAMES = ('traffic_occlusion.json', 'traffic_occlusion_scenes.csv', 'traffic_occlusion_cameras.csv')


def _png_name(scene_id) -> str:
    return f'traffic_occlusion_{scene_id}.png'


def export_names(project, variant=None) -> list:
    """The files an export writes for this variant ([]: no vehicle body or no visible camera)."""
    v = _variant_of(project, variant)
    mesh = getattr(getattr(project, 'vehicle', None), 'mesh', None)
    if mesh is None or not getattr(mesh, 'n_tris', 0) or not any(c.visible for c in v.cameras):
        return []
    return list(FILE_NAMES) + [_png_name(s) for s in settings_of(project).scene_ids()]


def files(res: TrafficResult, project=None) -> list:
    return [(FILE_NAMES[0], json.dumps(to_doc(res, project), indent=1, ensure_ascii=False).encode('utf-8')),
            (FILE_NAMES[1], scenes_csv(res).encode('utf-8')), (FILE_NAMES[2], cameras_csv(res).encode('utf-8'))] + \
        [(_png_name(s['id']), map_png(res, s['id'])) for s in res.scenes]


def export(res: TrafficResult, project, out_dir) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, data in files(res, project):
        pth = os.path.join(out_dir, name)
        with open(pth, 'wb') as fh:
            fh.write(data)
        paths.append(pth)
    return paths


def export_preview(files_) -> str:
    """The Export dialog's preview: the summary sentence, a line per scene, the findings."""
    doc = json.loads(files_[0][1])
    lines = [doc.get('text', '')]
    for s in doc.get('scenes') or []:
        cams = ', '.join(f'{c["tag"]} {c.get("ground_kept_pct", 0):.0f} %' for c in s.get('cameras') or [])
        lines.append(f'{s["label"]}: ground kept per camera: {cams}')
    lines += [f'{f["severity"]}: {f["message"]}' for f in doc.get('findings') or []]
    return '\n'.join(lines)


# =========================================================================== batch (vantage/batch18.py)
def batch(project, eng, args, helpers) -> int:
    """--traffic-occlusion [OUT.json|DIR]. 3: a scene gives a finding (it removes more than the stated share of the
    ROI or of a sector's required region, or drops a class's range below the required range); 2: no vehicle body, no
    visible camera, or a scene id nobody knows."""
    import sys
    from ..batch18 import write
    d = settings_of(project).to_dict()
    want = getattr(args, 'traffic_scenes', None)
    if want is not None:
        ids = [x.strip() for x in str(want).split(',') if x.strip()]
        bad = [x for x in ids if x not in SCENE_IDS]
        if bad:
            print(f'traffic occlusion: no scene {", ".join(bad)} (scenes: {", ".join(SCENE_IDS)})', file=sys.stderr)
            return 2
        d['scenes'] = ids
    if getattr(args, 'traffic_speed', None) is not None:
        d['speed_kmh'] = args.traffic_speed
    res = run(project, eng, settings=TrafficSettings.from_dict(d), progress=helpers['progress']('traffic occlusion'))
    print('', file=sys.stderr)
    if res is None:
        print('traffic occlusion: the project has no vehicle body or the variant no visible camera', file=sys.stderr)
        return 2
    write(lambda: to_doc(res, project), args.traffic_occlusion, helpers, '--traffic-occlusion',
          lambda dst: export(res, project, dst))
    e = res.empty
    print(f'traffic occlusion: empty road: {e["ground"]["seen_m2"]:.0f} m² of the ground map seen, '
          f'{e["passed"]} of {e["checks"]} sector checks pass', file=sys.stderr)
    for s in res.scenes:
        k0 = next(iter(s['classes']))
        c = s['classes'][k0]
        print(f'  {s["id"]:<16} ground lost {s["ground"]["lost_pct"]:5.1f} % · ROI covered '
              f'{s["roi"]["covered_empty_pct"]:.1f} → {s["roi"]["covered_pct"]:.1f} % · {k0.lower()} ahead '
              f'{c["ahead_empty_m"]:.0f} → {c["ahead_m"]:.0f} m, area kept {c["kept_area_pct"]:.0f} % · '
              f'{s["passed"]}/{s["checks"]} sector checks ({s["passed_empty"]} empty)', file=sys.stderr)
        print('    cameras: ' + ', '.join(f'{x["tag"]} (z {x["height_m"]:.2f} m) keeps {x["ground_kept_pct"]:.0f} %'
                                          for x in s['cameras']), file=sys.stderr)
    for f in res.findings:
        print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    return 3 if res.findings else 0
