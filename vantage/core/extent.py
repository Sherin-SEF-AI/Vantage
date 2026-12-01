"""Extent-based occlusion of targets: how much of an object a camera sees past the body, the rig and the housings
(and, in the traffic study, past the vehicles around the car), and what that leaves a detector.

Why. The perception test (core.perception.object_pixels) asks one ray: the one to the object's centre. A pedestrian
half behind the bonnet, a mirror or a rig bar is then fully seen or fully lost, and the pixel height the test
compares with the class's minimum is the whole object's, whatever hides part of it. With extent occlusion on, the
object has its size.

The target. An upright rectangle of the class's width and height, its bottom `base` above the ground, standing on the
ground point, square to the camera's horizontal line of sight: the same solid core.perception measures the pixel
height and width of, and core.critical tests its standing targets with.

Samples. cols × rows points at the centres of the cells of a regular grid over that rectangle (5 × 8 by default; no
randomness): column c at (c + ½)/cols − ½ of the width across, row r at (r + ½)/rows of the height up. A sample is
hidden when the occlusion cube map at the camera's position (core.occlusion: whatever the engine composited into it)
holds a surface nearer than the sample along the sample's direction, with the coverage analysis's tolerance:
depth ≤ distance − (0.02 m + 1 % of the distance). All samples of all objects go through one cube lookup.

Figures (per object and camera).
    visible fraction    samples not hidden / samples
    visible height      the object's pixel height × the largest share of one column's samples that is not hidden
    visible width       the object's pixel width × the largest share of one row's samples that is not hidden
The pixel height and width are core.perception's (the bottom and top, the left and right edge projected through the
lens model), so with nothing in the way the figures are exactly the old ones.

Rule (stated; the thresholds are settings).
    seen        the object's bottom and top are in the image and the lens circle (as before), and its visible
                fraction is at least min_visible (and above 0)
    resolved    seen, and its visible height in pixels is at least the class's min_px
min_visible is 0.5 by default: assumed. It is the share core.critical asks of a standing target (min_share 0.5); as
orientation, KITTI's "moderate" difficulty admits partly occluded objects and its "hard" ones that are difficult to
see (Geiger et al. 2012), and nuScenes bins an object's visibility at 40, 60 and 80 % (Caesar et al. 2020). A
detector's own figure belongs here.

Accuracy. The grid is a midpoint rule: a straight occluder edge across the object puts the visible fraction within
half a cell of the exact share (1/(2·rows) for a horizontal edge, 1/(2·cols) for a vertical one), plus what the cube
map's texels (0.45° at a face's centre) add at the edge. Only occlusion is sampled: an object partly outside the
image is judged as before, by its bottom and top.

Cost. Most objects have nothing near them in the map: a pooled copy of the cube map (the nearest depth within 1°, 4°
and 12° of every direction, on a 0.5° grid of azimuth and elevation) answers those at once, exactly (the pooled depth
beyond the object's far side means every sample is clear), and only the others are sampled.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .occlusion import face_dirs

MODES = ('off', 'on')
MIN_VISIBLE = 0.5                # assumed: the share of the object a detector needs (core.critical's min_share)
COLS, ROWS = 5, 8                # the sample grid across and up the object
LIMITS = {'min_visible': (0.0, 1.0), 'cols': (1, 64), 'rows': (1, 64)}
KEYS = {'extent_min_visible': 'min_visible', 'extent_cols': 'cols', 'extent_rows': 'rows'}   # in analysis.perception
CHUNK = 1 << 21                  # samples looked up at a time (bounds the working arrays to tens of MB)
ASSUMPTIONS = (
    f'A detector is taken to need {100 * MIN_VISIBLE:.0f} % of an object in view (min_visible): assumed, the share '
    'the critical targets ask of a standing target; set your detector\'s.',
    'The object is a flat upright rectangle square to the camera\'s line of sight; its visible height is the tallest '
    'visible column\'s, its visible width the widest visible row\'s (parts need not be joined).',
)
LIMITS_TEXT = (
    'Only occlusion is sampled: an object partly outside the image or the lens circle is judged by its bottom and '
    'top, as before.',
    'The visible share is exact to half a sample cell along an occluder edge (1/(2·rows) of the height, 1/(2·cols) '
    'of the width) plus the cube map\'s texel (0.45° at a face centre).',
    'A detector\'s response to a partly hidden object is one threshold here, not a recall curve.',
)

# the pooled map: a grid of azimuth × elevation, EQ_DEG a cell
EQ_DEG = 0.5
EQ_LEVELS_DEG = (1.0, 4.0, 12.0)         # an object within this angular radius of its centre is answered by a level
EQ_EL_MAX_DEG = 45.0                     # … when its centre is this near the horizon (azimuth cells narrow above)


# =========================================================================== settings
@dataclass
class ExtentSettings:
    mode: str = 'off'                    # off: the centre ray, as before | on: the object's extent
    min_visible: float = MIN_VISIBLE     # the visible fraction below which the object counts as not seen
    cols: int = COLS
    rows: int = ROWS

    @property
    def on(self) -> bool:
        return self.mode == 'on'

    def to_dict(self):
        return asdict(self)

    def key(self) -> tuple:
        return (self.mode, round(float(self.min_visible), 6), int(self.cols), int(self.rows))

    @staticmethod
    def from_dict(d) -> 'ExtentSettings':
        s = ExtentSettings()
        d = d if isinstance(d, dict) else {}
        s.mode = mode_of(d.get('mode'))
        for k, (lo, hi) in LIMITS.items():
            if k in d:
                try:
                    x = float(d[k])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x):
                    setattr(s, k, type(getattr(s, k))(min(max(x, lo), hi)))
        return s


def mode_of(v) -> str:
    """'on' or 'off' from what a settings file may hold ('on', True, 1, 'yes' …); anything else is 'off'."""
    if isinstance(v, str):
        return 'on' if v.strip().lower() in ('on', 'true', 'yes', '1') else 'off'
    return 'on' if v is True or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 1) else 'off'


def settings_for(project, slot: str = 'perception', mode=None) -> ExtentSettings:
    """The extent settings of a study: the switch is the study's own (project.analysis.<slot>['extent_occlusion'],
    off unless set; mode overrides it), the thresholds are the perception range's (analysis.perception:
    extent_min_visible, extent_cols, extent_rows), where the object classes are kept too."""
    a = getattr(project, 'analysis', None)
    per = getattr(a, 'perception', None)
    per = per if isinstance(per, dict) else {}
    own = getattr(a, slot, None)
    own = own if isinstance(own, dict) else {}
    d = {v: per[k] for k, v in KEYS.items() if k in per}
    d['mode'] = mode if mode is not None else own.get('extent_occlusion')
    return ExtentSettings.from_dict(d)


# =========================================================================== the pooled map (the shortcut)
_EQ_ORDER: dict = {}


def _eq_shape() -> tuple:
    return int(round(180.0 / EQ_DEG)), int(round(360.0 / EQ_DEG))


def _eq_cells(d: np.ndarray):
    """(elevation row, azimuth column, elevation in degrees) of unit-or-not directions (K, 3) on the pooled grid."""
    ne, na = _eq_shape()
    h = np.hypot(d[:, 0], d[:, 1])
    el = np.degrees(np.arctan2(d[:, 2], h))
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    ie = np.clip(np.floor((el + 90.0) / EQ_DEG).astype(np.intp), 0, ne - 1)
    ia = np.floor((az + 180.0) / EQ_DEG).astype(np.intp) % na
    return ie, ia, el


def _eq_order(n: int):
    """For a cube map with n × n texels per face: the texels sorted by the pooled-grid cell their centre falls in,
    the start of each cell's run and the cells (cached per n)."""
    got = _EQ_ORDER.get(n)
    if got is None:
        ie, ia, _ = _eq_cells(face_dirs(n).reshape(-1, 3))
        cell = ie * _eq_shape()[1] + ia
        order = np.argsort(cell, kind='stable')
        cells, starts = np.unique(cell[order], return_index=True)
        got = _EQ_ORDER[n] = (order, starts, cells)
    return got


def _windows(n: int) -> list:
    """Per level of EQ_LEVELS_DEG: (half window in elevation cells, in azimuth cells) that holds the centre of every
    texel a sample of an object of that angular radius can fall in. A sample within a of the object's centre lies in
    a texel whose centre is within b = a + the texel's half diagonal of it; such a direction differs from the centre
    by at most b in elevation and, for a centre within EQ_EL_MAX_DEG of the horizon, by asin(sin b / cos EL_MAX) in
    azimuth; one cell more for where in their cells the two fall."""
    half_diag = math.degrees(math.sqrt(2.0) / n)
    out = []
    for a in EQ_LEVELS_DEG:
        b = a + half_diag
        daz = math.degrees(math.asin(min(1.0, math.sin(math.radians(b)) / math.cos(math.radians(EQ_EL_MAX_DEG)))))
        out.append((int(math.ceil(b / EQ_DEG)) + 1, int(math.ceil(daz / EQ_DEG)) + 1))
    return out


def pooled(cube) -> tuple:
    """The cube map's pooled copies, one per level: per cell of the azimuth × elevation grid the nearest depth
    (metres, inf: nothing) among the texels whose centre lies within the level's window. Kept on the cube map."""
    got = getattr(cube, '_extent_pooled', None)
    if got is None:
        from scipy import ndimage
        n = cube.depth.shape[1]
        ne, na = _eq_shape()
        order, starts, cells = _eq_order(n)
        eq = np.full(ne * na, np.inf, np.float32)
        eq[cells] = np.minimum.reduceat(cube.depth.ravel()[order], starts)
        eq = eq.reshape(ne, na)
        got = tuple(ndimage.minimum_filter(eq, size=(2 * ke + 1, 2 * ka + 1), mode=('nearest', 'wrap'))
                    for ke, ka in _windows(n))
        try:
            cube._extent_pooled = got
        except AttributeError:               # pragma: no cover — a map that takes no attributes: nothing kept
            pass
    return got


def all_clear(cube, pos, centre: np.ndarray, radius: float) -> np.ndarray:
    """Per object (its centre (N, 3), every sample within radius metres of it): True where the pooled map shows that
    no sample can be hidden: nothing in the cube map, within the object's angular radius of its centre's direction,
    is nearer than the object's far side. False decides nothing (the object is then sampled)."""
    d = centre - np.asarray(pos, float)
    dist = np.linalg.norm(d, axis=1)
    ok = dist > radius * 1.0001
    with np.errstate(invalid='ignore', divide='ignore'):
        ang = np.degrees(np.arcsin(np.clip(radius / np.maximum(dist, 1e-12), 0.0, 1.0)))
    ie, ia, el = _eq_cells(d)
    ok &= np.abs(el) <= EQ_EL_MAX_DEG
    maps = pooled(cube)
    clear = np.zeros(len(d), bool)
    lo = -1.0
    for a_max, m in zip(EQ_LEVELS_DEG, maps):                # the smallest level that holds the object
        sel = np.flatnonzero(ok & (ang > lo) & (ang <= a_max))
        if len(sel):
            clear[sel] = m[ie[sel], ia[sel]] > dist[sel] + radius
        lo = a_max
    return clear


# =========================================================================== the visible part
@dataclass
class Visibility:
    fraction: np.ndarray             # (N,) share of the object's samples that are not hidden
    height_share: np.ndarray         # (N,) the largest share of one column's samples that is not hidden
    width_share: np.ndarray          # (N,) the largest share of one row's samples that is not hidden
    sampled: int = 0                 # objects whose samples were looked up (the others were answered by the pooled map)


def sample_grid(settings: 'ExtentSettings | None' = None):
    """(across (cols,), up (rows,)): where the samples sit, as shares of the width (−½ … ½, to the camera's left
    positive) and of the height (0 … 1 from the bottom)."""
    st = settings or ExtentSettings()
    c, r = max(1, int(st.cols)), max(1, int(st.rows))
    return (np.arange(c) + 0.5) / c - 0.5, (np.arange(r) + 0.5) / r


def sample_points(pos, ground_xy, cls, settings: 'ExtentSettings | None' = None) -> np.ndarray:
    """The samples of the object of class cls standing at each ground point, seen from pos: (N, rows, cols, 3) in
    the vehicle frame."""
    pos = np.asarray(pos, float)
    G = np.asarray(ground_xy, float).reshape(-1, 2)
    across, up = sample_grid(settings)
    los = G - pos[:2]
    L = np.maximum(np.linalg.norm(los, axis=1), 1e-9)
    perp = np.c_[-los[:, 1] / L, los[:, 0] / L]                         # unit, to the camera's left of the object
    P = np.empty((len(G), len(up), len(across), 3))
    lat = across * float(cls.width)
    P[..., 0] = (G[:, 0, None] + perp[:, 0, None] * lat[None, :])[:, None, :]
    P[..., 1] = (G[:, 1, None] + perp[:, 1, None] * lat[None, :])[:, None, :]
    P[..., 2] = (float(cls.base) + up * float(cls.height))[None, :, None]
    return P


def visibility(pos, ground_xy, cls, cube, settings: 'ExtentSettings | None' = None, shortcut: bool = True
               ) -> Visibility:
    """How much of the object of class cls (an object with height, width and base, metres) standing at each ground
    point (N, 2) the occlusion cube map leaves in view from pos. cube None: nothing hides anything. shortcut False
    samples every object (the pooled map is exact, so the result is the same: the tests hold it to that)."""
    st = settings or ExtentSettings()
    pos = np.asarray(pos, float)
    G = np.asarray(ground_xy, float).reshape(-1, 2)
    n = len(G)
    frac, hs, ws = np.ones(n), np.ones(n), np.ones(n)
    if cube is None or n == 0:
        return Visibility(frac, hs, ws, 0)
    todo = np.arange(n)
    if shortcut:
        mid = np.c_[G, np.full(n, float(cls.base) + 0.5 * float(cls.height))]
        todo = np.flatnonzero(~all_clear(cube, pos, mid, 0.5 * math.hypot(float(cls.width), float(cls.height))))
    per = max(1, int(st.cols)) * max(1, int(st.rows))
    step = max(1, CHUNK // per)
    for a in range(0, len(todo), step):
        idx = todo[a:a + step]
        d = sample_points(pos, G[idx], cls, st) - pos
        shape = d.shape[:3]
        d = d.reshape(-1, 3)
        dist = np.linalg.norm(d, axis=1)
        depth = cube.lookup(d)[0]
        vis = (depth > dist - (0.02 + 0.01 * dist)).reshape(shape)       # (m, rows, cols)
        frac[idx] = vis.mean(axis=(1, 2))
        hs[idx] = vis.mean(axis=1).max(axis=1)                           # per column, the share of its rows
        ws[idx] = vis.mean(axis=2).max(axis=1)                           # per row, the share of its columns
    return Visibility(frac, hs, ws, int(len(todo)))


def object_view(cam, intr, ground_xy, cls, cube=None, settings: 'ExtentSettings | None' = None) -> dict:
    """What a detector gets of the object standing at each ground point: {'height_px', 'width_px' (the whole object,
    core.perception's figures, 0 where it is not in the image), 'visible_fraction', 'visible_height_px',
    'visible_width_px', 'seen' (in the image and at least min_visible of it in view), 'resolved' (seen and the
    visible height at least the class's min_px)}. The rule is applied whatever settings.mode says."""
    from . import perception as PR
    st = settings or ExtentSettings()
    G = np.asarray(ground_xy, float).reshape(-1, 2)
    h, w, inview = PR.object_pixels(cam, intr, G, cls, None)
    idx = np.flatnonzero(inview)
    v = visibility(cam.pos(), G[idx], cls, cube, st)
    frac, vh, vw = np.zeros(len(G)), np.zeros(len(G)), np.zeros(len(G))
    frac[idx], vh[idx], vw[idx] = v.fraction, h[idx] * v.height_share, w[idx] * v.width_share
    seen = inview & (frac >= st.min_visible) & (frac > 0)
    return {'height_px': h, 'width_px': w, 'visible_fraction': frac, 'visible_height_px': vh,
            'visible_width_px': vw, 'seen': seen, 'resolved': seen & (vh >= float(getattr(cls, 'min_px', 0.0)))}


# =========================================================================== both ways, side by side
SCHEMA = 'vantage.extent_occlusion/1'


def compare(project, engine=None, variant=None, cancel=None) -> dict | None:
    """The perception range of a variant (default the active one) computed both ways, in clear weather: by the
    object's centre (extent occlusion off) and by its extent (on, with the project's thresholds). Per class the
    range ahead, the median and the shortest over all directions, the sector checks passed and the count of
    (direction, range) cells some camera resolves; the sectors whose shortest range or verdict changes; the time each
    way took. None when cancelled."""
    import time
    from . import perception as PR
    from .analysis import Engine
    from .materials import _project_for
    v = variant
    if isinstance(v, str):
        v = next((x for x in project.variants if v in (x.uid, x.name)), None)
    p = _project_for(project, v)
    eng = engine or Engine()
    base = dict(getattr(p.analysis, 'perception', None) or {})
    if eng.vehicle_geom(p) is not None:                  # the cube maps first, so the two times compare
        for c in p.variant.cameras:
            if c.visible:
                eng.cube(c.pos())
    runs = {}
    for mode in MODES:
        st = PR.PerceptionSettings.from_dict({**base, 'extent_occlusion': mode})
        t0 = time.perf_counter()
        pr = PR.analyse(p, eng, settings=st, cancel=cancel, weather='clear')
        if pr is None:
            return None
        runs[mode] = (pr, time.perf_counter() - t0)
    (a, ta), (b, tb) = runs['off'], runs['on']
    ex = PR.PerceptionSettings.from_dict({**base, 'extent_occlusion': 'on'}).extent()

    def row(pr, k):
        near = pr.near[k][np.isfinite(pr.near[k])]
        return {'ahead_m': round(float(pr.far[k, 0]), 2), 'median_m': round(float(np.median(pr.far[k])), 2),
                'shortest_m': round(float(pr.far[k].min()), 2),
                'median_near_m': round(float(np.median(near)), 2) if len(near) else None,
                'cells_resolved': int((pr.count[k] > 0).sum()),
                'sectors_passed': sum(1 for s in pr.sectors if s['classes'][pr.classes[k].name]['pass'])}
    classes, changed = {}, []
    for k, cls in enumerate(a.classes):
        d = np.abs(a.far[k] - b.far[k])
        classes[cls.name] = {'centre': row(a, k), 'extent': row(b, k),
                             'directions_changed': int((d > 1e-9).sum()),
                             'largest_change_m': round(float(d.max()), 2),
                             'cells_changed': int(((a.count[k] > 0) != (b.count[k] > 0)).sum())}
        for sa, sb in zip(a.sectors, b.sectors):
            x, y = sa['classes'][cls.name], sb['classes'][cls.name]
            if abs(x['min_m'] - y['min_m']) > 1e-9 or x['pass'] != y['pass']:
                changed.append({'sector': sa['name'], 'class': cls.name, 'centre_min_m': round(x['min_m'], 2),
                                'extent_min_m': round(y['min_m'], 2), 'centre_pass': x['pass'],
                                'extent_pass': y['pass']})
    same = not changed and all(c['cells_changed'] == 0 and c['directions_changed'] == 0 for c in classes.values())
    return {'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': p.variant.name,
            'settings': {'min_visible': ex.min_visible, 'samples': [ex.cols, ex.rows],
                         'min_visible_status': 'assumed'},
            'passed': {'centre': a.metrics['passed'], 'extent': b.metrics['passed'], 'checks': a.metrics['checks']},
            'classes': classes, 'sectors_changed': changed, 'identical': same,
            'seconds': {'centre': round(ta, 3), 'extent': round(tb, 3),
                        'slow_down': round(tb / ta, 2) if ta > 0 else None},
            'text': ('Judging objects by their extent gives the same perception figures as judging them by their '
                     'centre.' if same else
                     f'Judging objects by their extent changes {sum(c["cells_changed"] for c in classes.values())} '
                     f'(direction, range) cells and the shortest range of {len(changed)} sector and class '
                     f'combination{"s" if len(changed) != 1 else ""}; {a.metrics["passed"]} of '
                     f'{a.metrics["checks"]} sector checks pass by the centre, {b.metrics["passed"]} by the extent.'),
            'assumptions': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT)}


def batch(project, eng, args, helpers) -> int:
    """--extent-occlusion [OUT.json]: the perception range by the objects' centres and by their extent, side by
    side. 3: a sector check passes one way and not the other; 2: no visible camera."""
    import sys
    if not any(c.visible for c in project.variant.cameras):
        print('extent occlusion: no visible camera in the variant', file=sys.stderr)
        return 2
    doc = compare(project, eng)
    helpers['out'](doc, args.extent_occlusion)
    print(f'extent occlusion: {doc["text"]} ({doc["seconds"]["centre"]:.2f} s by the centre, '
          f'{doc["seconds"]["extent"]:.2f} s by the extent)', file=sys.stderr)
    for name, c in doc['classes'].items():
        print(f'  {name:<14} ahead {c["centre"]["ahead_m"]:.1f} → {c["extent"]["ahead_m"]:.1f} m · median '
              f'{c["centre"]["median_m"]:.1f} → {c["extent"]["median_m"]:.1f} m · shortest '
              f'{c["centre"]["shortest_m"]:.1f} → {c["extent"]["shortest_m"]:.1f} m · cells changed '
              f'{c["cells_changed"]}', file=sys.stderr)
    return 3 if any(s['centre_pass'] != s['extent_pass'] for s in doc['sectors_changed']) else 0
