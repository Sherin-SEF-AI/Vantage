"""Checks of extent-based occlusion (core.extent) and of the traffic-occlusion study's occluder path
(core.traffic_occlusion).

Every scene here is analytic and built in the check: a wall, a pole, boxes. The references are closed forms worked
out in the check (similar triangles; the convex hull of a box's corners projected from the camera onto the ground)
and exact ray casts written here (ray against triangle, Möller and Trumbore 1997; ray against a box by slabs), apart
from the code they check: the cube maps, the housings' ray test and the sample grid are not used by any reference.

What they show: that the visible fraction and the visible pixel height and width are what the geometry says, to the
sample grid's cell and the cube map's texel, and that a neighbour's box enters the cube maps where it stands. What
they do not show: that a detector needs the share of an object the study assumes, or that traffic looks like the
scenes.
"""
from __future__ import annotations

import math

import numpy as np

from .suite import Outcome, check, figure, series

MODEL_E = 'extent'
MODEL_T = 'traffic'
TEXEL = 2.0 / 256                    # a cube-map texel at a face centre, radians (occlusion.FACE_N = 256)


# ============================================================================ helpers written for the references
def _quad(a, b, c, d) -> np.ndarray:
    """Two triangles (2, 3, 3) of the quadrilateral a b c d."""
    a, b, c, d = (np.asarray(p, float) for p in (a, b, c, d))
    return np.array([[a, b, c], [a, c, d]])


def _geom(tri):
    from ..core.occlusion import OccluderGeom
    tri = np.asarray(tri, float).reshape(-1, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return OccluderGeom(tri, n / np.maximum(ln, 1e-12))


def _box_tris(c, half, yaw_deg) -> np.ndarray:
    """The 12 triangles of a box with centre c, half sizes half, turned by yaw about +z."""
    a = math.radians(yaw_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    V = np.asarray(c, float) + (s * np.asarray(half, float)) @ R.T
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.concatenate([_quad(V[i], V[j], V[k], V[m]) for i, j, k, m in faces])


def _segments_hit(O, P, tri, eps=1e-12) -> np.ndarray:
    """Whether the open segment from O (3,) to each point P (K, 3) crosses any triangle (M, 3, 3): Möller and
    Trumbore's test, every segment against every triangle, in blocks."""
    O = np.asarray(O, float)
    D = np.asarray(P, float) - O                                   # the segment: O + t D, 0 < t < 1
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    hit = np.zeros(len(D), bool)
    step = max(1, 400_000 // max(len(tri), 1))
    for a in range(0, len(D), step):
        d = D[a:a + step][:, None, :]                              # (k, 1, 3)
        h = np.cross(d, e2[None])                                  # (k, M, 3)
        det = np.einsum('mj,kmj->km', e1, h)
        ok = np.abs(det) > eps
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = (O - v0)[None]                                         # (1, M, 3)
        u = np.einsum('kmj,kmj->km', np.broadcast_to(s, h.shape), h) * inv
        q = np.cross(np.broadcast_to(s, h.shape), e1[None])
        v = np.einsum('kmj,kmj->km', np.broadcast_to(d, q.shape), q) * inv
        t = np.einsum('mj,kmj->km', e2, q) * inv
        hit[a:a + step] = (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9) & (t < 1 - 1e-9)).any(axis=1)
    return hit


def _segments_hit_box(O, P, c, half, yaw_deg) -> np.ndarray:
    """Whether the segment from O to each point P (K, 3) passes through a box (centre c, half sizes, yaw): slabs."""
    a = math.radians(yaw_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    o = (np.asarray(O, float) - np.asarray(c, float)) @ R
    d = (np.asarray(P, float) - np.asarray(O, float)) @ R
    half = np.asarray(half, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (-half - o) / d, (half - o) / d
    lo = np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2)).max(axis=1)
    hi = np.where(np.isnan(t2), np.inf, np.maximum(t1, t2)).min(axis=1)
    return (lo <= hi) & (hi > 0) & (lo < 1)


def _pinhole(f_mm=4.0, pm=0.003, w=1920, h=1536):
    from ..core.lens import Intrinsics
    return Intrinsics(width=w, height=h, pixel_mm=pm, f_mm=f_mm, projection='rectilinear', kb=(0, 0, 0, 0),
                      cx=w / 2, cy=h / 2, max_theta=math.radians(89.0), focus_near=0.0, focus_far=math.inf)


def _hull(pts) -> np.ndarray:
    """The convex hull of 2D points, counter-clockwise (Andrew's monotone chain)."""
    P = sorted(map(tuple, np.asarray(pts, float)))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out
    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


def _in_convex(poly, xy) -> np.ndarray:
    """Which points (N, 2) lie inside a counter-clockwise convex polygon."""
    inside = np.ones(len(xy), bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        inside &= (b[0] - a[0]) * (xy[:, 1] - a[1]) - (b[1] - a[1]) * (xy[:, 0] - a[0]) >= 0
    return inside


def _area(poly) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


# ============================================================================ extent occlusion
@check('extent.wall_lower_part', MODEL_E, 'A wall hiding the lower part of an object: visible fraction and height',
       'largest difference, as a share of the object, between the visible fraction and the visible pixel height '
       '(core.extent, 5 × 64 samples, through the app\'s 256-texel cube map of the wall) and the closed form, for a '
       'pinhole camera 0.5 to 2 m up, a pedestrian 4 to 8 m away and a wall between them hiding 5 to 95 % of it',
       'similar triangles: the wall\'s top at height hw and distance dw hides the object at distance D below '
       'z* = hc + (hw − hc)·D/dw; the visible fraction is (H − z*)/H and its pixel height f·(H − z*)/D',
       0.05, 'share of the object', refs=('greene1986',))
def _wall_lower_part(ctx):
    from ..core import extent as EX
    from ..core.occlusion import build_cube_zbuffer
    from ..core.perception import ObjectClass
    from ..core.project import Camera
    rng = ctx.rng('extent.wall_lower_part')
    it = _pinhole()
    ped = ObjectClass('Pedestrian', 1.7, 0.5, 24.0)
    st = EX.ExtentSettings(mode='on', cols=5, rows=64)
    worst, rows, xs, got, want = 0.0, [], [], [], []
    for k in range(12 if ctx.quick else 40):
        hc, D = float(rng.uniform(0.5, 2.0)), float(rng.uniform(4.0, 8.0))
        dw = float(rng.uniform(1.2, 0.8 * D))
        hidden = float(rng.uniform(0.05, 0.95))                    # the share of the height the wall hides
        zs = hidden * ped.height
        hw = hc + (zs - hc) * dw / D                               # the wall's top, by similar triangles
        cam = Camera(tag='T', x=0.0, y=0.0, z=hc, yaw=0.0, pitch=0.0, roll=0.0)
        wall = _quad([dw, -30, 0], [dw, 30, 0], [dw, 30, hw], [dw, -30, hw])
        cube = build_cube_zbuffer(_geom(wall), cam.pos())
        v = EX.object_view(cam, it, np.array([[D, 0.0]]), ped, cube, st)
        full = it.f_px * ped.height / D
        e = max(abs(float(v['visible_fraction'][0]) - (1 - hidden)),
                abs(float(v['visible_height_px'][0]) - it.f_px * (ped.height - zs) / D) / full,
                abs(float(v['height_px'][0]) - full) / full)
        worst = max(worst, e)
        xs.append(1 - hidden)
        got.append(float(v['visible_fraction'][0]))
        want.append(1 - hidden)
        if k < 8:
            rows.append({'camera_m': round(hc, 3), 'object_m': round(D, 2), 'wall_m': round(dw, 2),
                         'wall_top_m': round(hw, 3), 'visible_exact': round(1 - hidden, 4),
                         'visible': round(float(v['visible_fraction'][0]), 4),
                         'visible_height_px': round(float(v['visible_height_px'][0]), 2)})
    o = np.argsort(xs)
    fig = figure('A wall hiding the lower part of a pedestrian', 'visible fraction, closed form',
                 'visible fraction, core.extent', [series('cases', np.array(xs)[o], np.array(got)[o], 'points')],
                 diag=True)
    return Outcome(worst, {'cases': rows, 'bound': 'half a sample row (1/128) plus about one texel of the wall\'s '
                                                   'edge at the object\'s distance (0.45° × D / H: 3.7 % at 8 m)'},
                   fig,
                   note='Shows that the sample grid, the cube lookup and the pixel height of the visible part agree '
                        'with the geometry to the map\'s texel. The tolerance is the texel\'s, not the method\'s: a '
                        'finer map would tighten it. Does not show what share of an object a detector needs.')


@check('extent.pole_width', MODEL_E, 'A pole in front of an object: the hidden share of its width',
       'largest difference, as a share of the object, between the visible fraction and the visible pixel width '
       '(core.extent, 64 × 4 samples, through the app\'s cube map of the pole) and the closed form, for a car 4 to '
       '8 m away and a pole 0.1 to 0.5 m wide between it and the camera, anywhere across it',
       'similar triangles: a pole of width wp at distance dp and offset e hides the strip '
       '[(e − wp/2)·D/dp, (e + wp/2)·D/dp] of the object\'s plane; the hidden share is its overlap with the width',
       0.085, 'share of the object', refs=('greene1986',))
def _pole_width(ctx):
    from ..core import extent as EX
    from ..core.occlusion import build_cube_zbuffer
    from ..core.perception import ObjectClass
    from ..core.project import Camera
    rng = ctx.rng('extent.pole_width')
    it = _pinhole()
    car = ObjectClass('Car', 1.5, 1.8, 20.0)
    st = EX.ExtentSettings(mode='on', cols=64, rows=4)
    worst, rows, xs, got = 0.0, [], [], []
    for k in range(12 if ctx.quick else 40):
        D = float(rng.uniform(4.0, 8.0))
        dp = float(rng.uniform(1.0, 0.7 * D))
        wp = float(rng.uniform(0.1, 0.5))
        e = float(rng.uniform(-0.5, 0.5)) * car.width * dp / D     # the pole's offset: its shadow on or near the car
        cam = Camera(tag='T', x=0.0, y=0.0, z=1.2, yaw=0.0, pitch=0.0, roll=0.0)
        pole = _quad([dp, e - wp / 2, 0], [dp, e + wp / 2, 0], [dp, e + wp / 2, 6], [dp, e - wp / 2, 6])
        cube = build_cube_zbuffer(_geom(pole), cam.pos())
        v = EX.object_view(cam, it, np.array([[D, 0.0]]), car, cube, st)
        a, b = (e - wp / 2) * D / dp, (e + wp / 2) * D / dp
        hidden = max(0.0, min(b, car.width / 2) - max(a, -car.width / 2)) / car.width
        full = it.f_px * car.width / D
        err = max(abs(float(v['visible_fraction'][0]) - (1 - hidden)),
                  abs(float(v['visible_width_px'][0]) - full * (1 - hidden)) / full)
        worst = max(worst, err)
        xs.append(1 - hidden)
        got.append(float(v['visible_fraction'][0]))
        if k < 8:
            rows.append({'object_m': round(D, 2), 'pole_m': round(dp, 2), 'pole_width_m': round(wp, 3),
                         'offset_m': round(e, 3), 'visible_exact': round(1 - hidden, 4),
                         'visible': round(float(v['visible_fraction'][0]), 4),
                         'visible_width_px': round(float(v['visible_width_px'][0]), 2)})
    o = np.argsort(xs)
    fig = figure('A pole in front of a car', 'visible fraction, closed form', 'visible fraction, core.extent',
                 [series('cases', np.array(xs)[o], np.array(got)[o], 'points')], diag=True)
    return Outcome(worst, {'cases': rows, 'bound': 'a sample column (1/64) plus about one texel at each of the '
                                                   'pole\'s two edges (2 × 0.45° × D / W: 7 % at 8 m): 8.5 %'}, fig,
                   note='The pole\'s two edges each sit within a texel, so a thin pole\'s shadow is up to two texels '
                        'wider in the map than in the world: the visible share errs on the hidden side.')


@check('extent.samples_ray_cast', MODEL_E, 'Every sample against an exact ray cast, among boxes',
       'share of the samples (5 × 8 over each of 600 pedestrians and cars 3 to 25 m from the camera, among 14 random '
       'boxes) whose hidden-or-not verdict through the app\'s cube map differs from an exact ray cast',
       'each sample\'s segment from the camera tested against every triangle of the boxes (Möller and Trumbore)',
       0.02, 'share of samples', refs=('moller1997', 'greene1986'), cost='study')
def _samples_ray_cast(ctx):
    from ..core import extent as EX
    from ..core.occlusion import build_cube_zbuffer
    from ..core.perception import ObjectClass
    rng = ctx.rng('extent.samples_ray_cast')
    pos = np.array([0.0, 0.0, 1.1])
    tris = []
    for _ in range(14):
        r, a = float(rng.uniform(2.0, 14.0)), float(rng.uniform(0, 2 * math.pi))
        half = rng.uniform([0.2, 0.2, 0.3], [2.5, 1.2, 1.6])
        tris.append(_box_tris([r * math.cos(a), r * math.sin(a), half[2]], half, float(rng.uniform(0, 180))))
    tri = np.concatenate(tris)
    cube = build_cube_zbuffer(_geom(tri), pos)
    st = EX.ExtentSettings(mode='on')
    n = 150 if ctx.quick else 600
    diff = total = 0
    worst_frac, part = 0.0, 0
    fr_got, fr_ref = [], []
    for cls in (ObjectClass('Pedestrian', 1.7, 0.5, 24.0), ObjectClass('Car', 1.5, 1.8, 20.0)):
        r, a = rng.uniform(3.0, 25.0, n // 2), rng.uniform(0, 2 * math.pi, n // 2)
        G = np.c_[r * np.cos(a), r * np.sin(a)]
        P = EX.sample_points(pos, G, cls, st)
        ref = ~_segments_hit(pos, P.reshape(-1, 3), tri).reshape(P.shape[:3])
        v = EX.visibility(pos, G, cls, cube, st)
        v0 = EX.visibility(pos, G, cls, cube, st, shortcut=False)
        if not (np.array_equal(v.fraction, v0.fraction) and np.array_equal(v.height_share, v0.height_share)):
            return Outcome(math.inf, {'fault': 'the pooled map changed a result'}, ok=False)
        d = P - pos
        dist = np.linalg.norm(d, axis=-1)
        got = (cube.lookup(d.reshape(-1, 3))[0] > (dist - (0.02 + 0.01 * dist)).ravel()).reshape(P.shape[:3])
        diff += int((got != ref).sum())
        total += ref.size
        f_ref = ref.mean(axis=(1, 2))
        worst_frac = max(worst_frac, float(np.abs(v.fraction - f_ref).max()))
        part += int(((f_ref > 0) & (f_ref < 1)).sum())
        fr_got += v.fraction.tolist()
        fr_ref += f_ref.tolist()
    o = np.argsort(fr_ref)
    fig = figure('Visible fraction of each object: cube map against exact ray casts', 'exact ray casts',
                 'core.extent', [series('objects', np.array(fr_ref)[o], np.array(fr_got)[o], 'points')], diag=True)
    return Outcome(diff / max(total, 1),
                   {'samples': total, 'differing': diff, 'objects': n, 'partly_hidden_objects': part,
                    'largest_fraction_difference': round(worst_frac, 4), 'triangles': int(len(tri)),
                    'pooled_map': 'answers the same as sampling every object (compared here)'}, fig,
                   note='The samples that differ sit within a texel of a box\'s silhouette, where the map errs on '
                        'the hidden side. One object\'s fraction can differ by more than the average when a '
                        'silhouette runs along it (the largest is in the details).')


# ============================================================================ traffic occlusion
@check('traffic.box_shadow', MODEL_T, 'A neighbour\'s shadow on the ground',
       'share of the ground cells (5 cm) more than one texel (0.45°) from the shadow\'s outline, as the camera sees '
       'it, on which the ground the camera sees past a box neighbour (the study\'s path: the box composited into '
       'the cube map, the coverage analysis\'s ground test) differs from the closed-form shadow; for cameras 2.2 to '
       '3 m up and boxes 0.5 to 1.2 m high, 3 to 12 m away, turned at random',
       'the shadow is the convex hull of the box\'s four base corners and its four top corners projected from the '
       'camera onto the ground, T\' = C + (T − C)·hc/(hc − hT): a polygon, tested per cell centre',
       0.002, 'share of cells', refs=('greene1986',), cost='study')
def _box_shadow(ctx):
    from ..core import traffic_occlusion as TO
    from ..core.analysis import eval_points
    from ..core.lens import Intrinsics
    from ..core.project import Camera
    rng = ctx.rng('traffic.box_shadow')
    # a camera looking straight down with a 178° equidistant lens: every ground point within 57 heights is in view
    it = Intrinsics(width=2000, height=2000, pixel_mm=0.003, f_mm=1.8, projection='equidistant', kb=(0, 0, 0, 0),
                    cx=1000.0, cy=1000.0, max_theta=math.radians(89.0), focus_near=0.0, focus_far=math.inf)
    cell = 0.05
    worst, rows = 0.0, []
    ring = [(math.cos(t), math.sin(t)) for t in np.arange(8) * math.pi / 4]
    for k in range(4 if ctx.quick else 12):
        hc = float(rng.uniform(2.2, 3.0))
        r, a = float(rng.uniform(3.0, 12.0)), float(rng.uniform(0, 2 * math.pi))
        nb = TO.Neighbour('box', 'box', r * math.cos(a), r * math.sin(a), float(rng.uniform(0, 180)),
                          float(rng.uniform(1.0, 5.0)), float(rng.uniform(0.5, 2.5)), float(rng.uniform(0.5, 1.2)))
        cam = Camera(tag='T', x=0.0, y=0.0, z=hc, yaw=0.0, pitch=90.0, roll=0.0)
        C = cam.pos()
        base = nb.corners()
        top = C[:2] + (base - C[:2]) * hc / (hc - nb.height)        # the top corners, projected onto the ground
        hull = _hull(np.vstack([base, top]))
        lo, hi = hull.min(axis=0) - 1.0, hull.max(axis=0) + 1.0     # the ground around the shadow, a metre beyond it
        X, Y = np.meshgrid(np.arange(lo[0], hi[0], cell) + cell / 2, np.arange(lo[1], hi[1], cell) + cell / 2)
        P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
        cube = TO.scene_cube(TO.empty_cube(C), TO.neighbour_solids([nb]))
        vis = eval_points(P, cam, it, cube)[0]
        free = eval_points(P, cam, it, TO.empty_cube(C))[0]
        ref = _in_convex(hull, P[:, :2])
        got = free & ~vis
        # the cells within a texel of the outline as the camera sees it: those whose ray, turned by one texel in any
        # of eight directions, lands on the other side of the outline
        d = P - C
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        t1 = np.cross(d, [0.0, 0.0, 1.0])
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(d, t1)
        near = np.zeros(len(P), bool)
        for cu, cv in ring:
            dd = d + TEXEL * (cu * t1 + cv * t2)
            Q = C + dd * (hc / -dd[:, 2])[:, None]                  # where the turned ray meets the ground
            near |= _in_convex(hull, Q[:, :2]) != ref
        clear = free & ~near
        e = float(((got != ref) & clear).sum()) / max(int(clear.sum()), 1)
        worst = max(worst, e)
        n_ref = int((ref & free).sum())
        if k < 8:
            rows.append({'camera_m': round(hc, 2), 'box': [round(nb.length, 2), round(nb.width, 2),
                                                           round(nb.height, 2)],
                         'at_m': round(r, 2), 'shadow_m2_exact': round(_area(hull), 2),
                         'shadow_m2': round(float(got.sum()) * cell * cell, 2),
                         'differing_share_of_shadow': round(float(((got != ref) & free).sum()) / max(n_ref, 1), 4),
                         'cells_within_a_texel_of_outline': round(float((near & free).sum()) / max(n_ref, 1), 4)})
    return Outcome(worst, {'cases': rows, 'cell_m': cell,
                           'outline': 'a texel is 0.45° at a face centre: 8 cm across a ray at 10 m and '
                                      'd²·0.0078/hc along the ground where the ray grazes it (1.2 m at 20 m from a '
                                      'camera 2.5 m up), so the far edge of a shadow is known to that'},
                   note='Shows that a neighbour\'s box reaches the cube maps where it stands, with the right height, '
                        'and that the ground test sees past it as the geometry says: away from the outline no cell '
                        'differs. The cells that differ lie within a texel of the outline (their share of the '
                        'shadow is in the details, a few percent to a tenth): the map\'s resolution, largest on the '
                        'ground far out, where the rays graze it.')


@check('traffic.truck_hides_target', MODEL_T, 'A truck alongside hiding pedestrians',
       'share of 1500 pedestrians beyond a truck in the next lane (two cameras: one at mirror height, one on the '
       'roof) whose seen verdict (at least half of the 5 × 8 samples in view, through the study\'s cube maps) '
       'differs from the verdict of exact ray casts',
       'each sample\'s segment from the camera tested against the truck\'s box by slabs, written in the check',
       0.03, 'share of objects', refs=('greene1986',), cost='study')
def _truck_hides_target(ctx):
    from ..core import extent as EX
    from ..core import traffic_occlusion as TO
    from ..core.perception import ObjectClass
    rng = ctx.rng('traffic.truck_hides_target')
    st = TO.TrafficSettings()
    truck = TO.scene_neighbours('truck_alongside', st, (-0.8, 3.2, 0.9))[0]
    c, half = [truck.x, truck.y, truck.height / 2], [truck.length / 2, truck.width / 2, truck.height / 2]
    ped = ObjectClass('Pedestrian', 1.7, 0.5, 24.0)
    ex = EX.ExtentSettings(mode='on')
    n = 400 if ctx.quick else 1500
    G = np.c_[rng.uniform(-25.0, 30.0, n), rng.uniform(truck.y + truck.width / 2 + 0.5, 40.0, n)]
    rows, wrong, total, mean_abs = [], 0, 0, []
    for name, pos in (('mirror, 0.95 m up', np.array([1.9, 0.94, 0.95])),
                      ('roof, 3.6 m up', np.array([1.2, 0.0, 3.6]))):
        cube = TO.scene_cube(TO.empty_cube(pos), TO.neighbour_solids([truck], 'truck_alongside'))
        v = EX.visibility(pos, G, ped, cube, ex)
        Pp = EX.sample_points(pos, G, ped, ex)
        ref = (~_segments_hit_box(pos, Pp.reshape(-1, 3), c, half, truck.yaw)).reshape(Pp.shape[:3]).mean(axis=(1, 2))
        seen, seen_ref = v.fraction >= ex.min_visible, ref >= ex.min_visible
        wrong += int((seen != seen_ref).sum())
        total += n
        mean_abs.append(float(np.abs(v.fraction - ref).mean()))
        rows.append({'camera': name, 'seen_exact_pct': round(100 * float(seen_ref.mean()), 2),
                     'seen_pct': round(100 * float(seen.mean()), 2),
                     'verdicts_differing': int((seen != seen_ref).sum()),
                     'mean_fraction_difference': round(mean_abs[-1], 5),
                     'partly_hidden': int(((ref > 0) & (ref < 1)).sum())})
    return Outcome(wrong / max(total, 1), {'cameras': rows, 'truck': truck.to_dict(), 'pedestrians': n},
                   note='The camera above the truck\'s roof (3.2 m) sees the pedestrians beyond it from some distance '
                        'on; the one at mirror height does not: both as the exact ray casts say. The verdicts that '
                        'differ are pedestrians the truck\'s edge cuts close to half: from the roof the far edge '
                        'of the truck\'s top grazes them over a long stretch, where one texel (0.45°) is 14 % of a '
                        'pedestrian\'s height at 30 m.')
