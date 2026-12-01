"""Round 18, package C2: the occlusion cube maps and the plan masks are rasterised with numpy (a depth buffer, no Qt,
no lock), and the per-camera figures of the analysis are aggregated in two passes over the grid.

The QPainter rasterisers stay as build_cube_painter and Mesh._plan_mask_painter (VANTAGE_OCCLUSION=painter): the
tests here compare the two and both against exact references written for the tests."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vantage.core import analysis as AN
from vantage.core import mesh as ME
from vantage.core import occlusion as OC


# ------------------------------------------------------------------ references written for the tests
def _occluder(tris):
    tri = np.asarray(tris, float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return OC.OccluderGeom(tri, n / np.where(ln > 0, ln, 1.0))


def _first_hit(tri, pos, D):
    """Exact first hit (Möller–Trumbore) of the rays pos + t·D (K, 3) on triangles (M, 3, 3): t (inf: none)."""
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    out = np.full(len(D), np.inf)
    for a in range(0, len(D), 4096):
        d = D[a:a + 4096]
        p = np.cross(d[:, None], e2[None])                              # (k, M, 3)
        det = np.einsum('kmi,mi->km', p, e1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = np.asarray(pos, float) - v0                                 # (M, 3)
        u = np.einsum('mi,kmi->km', s, p) * inv
        q = np.cross(s, e1)                                             # (M, 3)
        v = np.einsum('ki,mi->km', d, q) * inv
        t = np.einsum('mi,mi->m', q, e2)[None] * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
        out[a:a + 4096] = np.where(hit, t, np.inf).min(axis=1)
    return out


def _soup(rng, m=60, size=0.8, spread=2.0):
    """m random triangles around the origin: they cross each other, which a painter's order cannot draw."""
    c = rng.normal(size=(m, 1, 3)) * spread
    return c + rng.normal(size=(m, 3, 3)) * size


def _touched(px, py, nx, ny, inside=False):
    """Cells whose closed square a triangle overlaps (separating axes), one triangle at a time; inside=True: cells
    whose open square it overlaps (touching the boundary alone does not count)."""
    out = np.zeros((ny, nx), bool)
    I, J = np.meshgrid(np.arange(nx), np.arange(ny))
    ge = (lambda a, b: a > b) if inside else (lambda a, b: a >= b)
    for x, y in zip(px, py):
        ok = ge(x.max(), I) & ge(I + 1, x.min()) & ge(y.max(), J) & ge(J + 1, y.min())
        area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0])
        s = -1.0 if area < 0 else 1.0
        for a in range(3):
            b = (a + 1) % 3
            A, B = -(y[b] - y[a]) * s, (x[b] - x[a]) * s
            ok &= ge(A * (I + (A > 0)) + B * (J + (B > 0)) - (A * x[a] + B * y[a]), 0)
        out |= ok
    return out


def _box(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[c[a], c[b], c[d]] for a, b, d, e in quads] + [[c[a], c[d], c[e]] for a, b, d, e in quads])


@pytest.fixture(scope='module')
def sample():
    from vantage.core.samples import tigor_sample_project
    p = tigor_sample_project()
    e = AN.Engine()
    vg = e.vehicle_geom(p)
    return p, e, vg


# ------------------------------------------------------------------ the depth buffer
def test_the_depth_buffer_stores_the_exact_first_hit_where_triangles_cross():
    """Random triangles that cut through one another: every texel whose centre ray hits holds the exact first hit
    (or a triangle whose outline crosses the texel more than OUTLINE_FRONT in front), never a farther surface. The
    painter's order stores a farther triangle in a share of the texels: it cannot order triangles that cross."""
    rng = np.random.default_rng(18)
    tri = _soup(rng)
    occ = _occluder(tri)
    pos = np.array([0.1, -0.2, 0.05])
    n = 64
    D = OC.face_dirs(n).reshape(-1, 3)
    t = _first_hit(tri, pos, D)
    hit = np.isfinite(t)
    new = OC.build_cube_zbuffer(occ, pos, n).depth.reshape(-1).astype(float)
    assert np.isfinite(new[hit]).all()                                   # nothing seen through
    rel = (new[hit] - t[hit]) / t[hit]
    assert rel.max() < 1e-5                                              # never a farther surface
    exact = np.abs(rel) < 1e-5
    assert exact.mean() > 0.97
    assert (rel[~exact] < -OC.OUTLINE_FRONT * 0.99).all()                # the rest: an outline clearly in front
    # texels covered though the centre ray misses: the outline, next to a texel that is hit
    extra = np.isfinite(new) & ~hit
    grown = hit.reshape(6, n, n).copy()
    for ax in (1, 2):
        for sh in (-1, 1):
            grown |= np.roll(hit.reshape(6, n, n), sh, axis=ax)
    assert extra.mean() < 0.08 and (extra.reshape(6, n, n) & ~grown).mean() < 0.02    # (face rims, slivers)
    old = OC.build_cube_painter(occ, pos, n).depth.reshape(-1).astype(float)
    with np.errstate(invalid='ignore'):
        behind = hit & ((old - t) / t > 1e-3)
    assert behind.mean() > 0.01                                          # the painter: a farther triangle on top


def test_a_box_seen_from_outside_and_from_inside_matches_the_closed_form():
    """An axis-aligned box: the distance to it along a ray is the slab test's. Every texel whose centre ray hits
    holds it; the texels covered beyond that are the one-texel outline."""
    lo, hi = np.array([1.0, -0.6, -0.4]), np.array([2.5, 0.7, 0.9])
    tri = _box(lo, hi)
    occ = _occluder(tri)
    n = OC.FACE_N
    D = OC.face_dirs(n).reshape(-1, 3)
    for pos in (np.zeros(3), np.array([1.6, 0.1, 0.2])):                 # outside, inside
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (lo - pos) / D, (hi - pos) / D
        tn, tf = np.minimum(t1, t2).max(axis=1), np.maximum(t1, t2).min(axis=1)
        want = np.where((tn <= tf) & (tf > 0), np.where(tn > 0, tn, tf), np.inf)
        got = OC.build_cube_zbuffer(occ, pos, n).depth.reshape(-1).astype(float)
        hit = np.isfinite(want)
        assert np.isfinite(got[hit]).all()
        assert np.abs(got[hit] - want[hit]).max() < 2e-6 * want[hit].max()
        outline = np.isfinite(got) & ~hit
        assert outline.sum() < 8 * n                                     # a line of texels around the silhouette
        if hit.all():
            assert not outline.any()                                     # from inside every ray hits


def test_a_silhouettes_rim_is_shaded_as_the_side_that_faces_the_camera():
    """The outline texels round a box seen from a corner: each takes its shade from a face the camera sees, never
    from the neighbouring face round the back (whose plane a ray past the edge meets first). A rim of the hidden
    side's shade put edges into rendered views that are not there: the aim from the body outline moved by 0.35°."""
    lo, hi = np.array([1.0, -0.6, -0.4]), np.array([2.5, 0.7, 0.9])
    tri = _box(lo, hi)
    centre = (lo + hi) / 2
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n *= np.sign(np.einsum('ij,ij->i', n, tri.mean(axis=1) - centre))[:, None]          # outwards
    occ = OC.OccluderGeom(tri, n / np.linalg.norm(n, axis=1, keepdims=True))
    pos = np.array([-0.5, -2.0, 2.2])
    facing = np.einsum('ij,ij->i', occ.plane_n, tri[:, 0] - pos) < 0
    seen, hidden = set(occ.shade[facing].tolist()), set(occ.shade[~facing].tolist())
    assert facing.sum() == 6 and hidden - seen                           # three faces seen; others shaded differently
    cube = OC.build_cube_zbuffer(occ, pos)
    t = _first_hit(tri, pos, OC.face_dirs(OC.FACE_N).reshape(-1, 3)).reshape(cube.depth.shape)
    rim = np.isfinite(cube.depth) & ~np.isfinite(t)
    assert rim.sum() > 100 and set(cube.shade[rim].tolist()) <= seen
    assert set(cube.shade[np.isfinite(t)].tolist()) == seen


def test_triangles_through_the_camera_planes_need_no_clipping():
    """Triangles that pass behind the camera, through the near plane of a face and across several faces: the edge
    tests work on the rays themselves, so the map is the exact ray cast (the painter clips each polygon first)."""
    rng = np.random.default_rng(7)
    tri = np.array([[[-30, -40, -0.3], [50, -5, -0.3], [-10, 45, -0.3]],          # a floor under the camera
                    [[0.02, -3, -2], [0.02, 3, -2], [0.02, 0, 4]],                 # a wall 2 cm ahead
                    [[-5, 0.5, -1], [6, 0.5, -1], [0.3, 0.5, 5]],                  # a wall beside it, front to back
                    [[-2, -2, 3], [3, -1, 0.5], [-1, 4, 1]]], float)               # slanted overhead
    tri = np.concatenate([tri, _soup(rng, 12, 2.0, 3.0)])
    occ = _occluder(tri)
    pos = np.zeros(3)
    n = 96
    D = OC.face_dirs(n).reshape(-1, 3)
    t = _first_hit(tri, pos, D)
    hit = np.isfinite(t)
    got = OC.build_cube_zbuffer(occ, pos, n).depth.reshape(-1).astype(float)
    assert hit.mean() > 0.6 and np.isfinite(got[hit]).all()
    rel = (got[hit] - t[hit]) / t[hit]
    assert rel.max() < 1e-5 and (np.abs(rel) < 1e-5).mean() > 0.97
    assert (np.isfinite(got) & ~hit).mean() < 0.03


def test_a_part_thinner_than_a_texel_is_never_lost_between_centre_rays():
    """A 1 mm strip 3 m away is a twentieth of a texel wide: the centre rays miss it, the texels it crosses hold it."""
    strip = [[[3.0, -1.0, 0.2000], [3.0, 1.0, 0.2000], [3.0, 1.0, 0.2010]],
             [[3.0, -1.0, 0.2000], [3.0, 1.0, 0.2010], [3.0, -1.0, 0.2010]]]
    occ = _occluder(strip)
    cube = OC.build_cube_zbuffer(occ, np.zeros(3))
    f, y, x = np.nonzero(np.isfinite(cube.depth))
    assert set(f.tolist()) == {0} and len(set(y.tolist())) <= 2
    assert x.min() <= 128 - 40 and x.max() >= 128 + 40 and len(set(x.tolist())) == x.max() - x.min() + 1
    d = cube.depth[f, y, x]
    assert d.min() >= 3.0 - 1e-6 and d.max() <= np.sqrt(9 + 1 + 0.0404) + 1e-6        # within the strip's own range
    # in front of a wall the strip still shows (it is more than OUTLINE_FRONT nearer); the wall's texels stay exact
    wall = [[[4.0, -9, -9], [4.0, 9, -9], [4.0, 0, 9]]]
    both = OC.build_cube_zbuffer(_occluder(strip + wall), np.zeros(3))
    assert (both.depth[f, y, x] < 3.5).all()
    t = _first_hit(np.array(wall, float), np.zeros(3), OC.face_dirs(OC.FACE_N).reshape(-1, 3)).reshape(both.depth.shape)
    clear = np.isfinite(t) & (both.depth > 3.5)
    assert clear.sum() > 20000 and np.allclose(both.depth[clear], t[clear], rtol=1e-6)


def test_a_part_seen_edge_on_in_the_cameras_own_plane_is_one_texel_wide():
    """A fin in the plane y = 0 seen from a camera on that plane lies exactly on the boundary between two columns of
    texels: it is in the column after the boundary (as a point on it is), one texel wide, whatever the rounding."""
    fin = [[[2.0, 0.0, -0.5], [2.0, 0.0, 0.8], [3.5, 0.0, 0.1]]]
    for pos in (np.zeros(3), np.array([0.3, 0.0, 0.2]), np.array([-1.0, 1e-13, 0.0])):
        cube = OC.build_cube_zbuffer(_occluder(fin), pos)
        f, y, x = np.nonzero(np.isfinite(cube.depth))
        assert set(f.tolist()) == {0} and set(x.tolist()) == {OC.FACE_N // 2} and len(set(y.tolist())) > 30
        assert np.array_equal(np.unique(y), np.arange(y.min(), y.max() + 1))          # an unbroken line


def test_empty_and_degenerate_geometry():
    none = OC.build_cube_zbuffer(_occluder(np.zeros((0, 3, 3))), (0, 0, 1))
    assert none.depth.shape == (6, OC.FACE_N, OC.FACE_N) and not np.isfinite(none.depth).any() and not none.shade.any()
    # a triangle with no area, one behind the camera only, one seen exactly edge-on: no error, finite or nothing
    tri = [[[1, 0, 0], [1, 0, 0], [1, 0, 0]], [[2, -1, 0], [2, 1, 0], [2, 0, 0]], [[1, -1, 0], [3, 1, 0], [2, 0.5, 0]]]
    cube = OC.build_cube_zbuffer(_occluder(tri), np.zeros(3))
    d = cube.depth[np.isfinite(cube.depth)]
    assert len(d) and d.min() >= 1.0 - 1e-6 and d.max() <= np.sqrt(10) + 1e-6
    assert (cube.shade[np.isfinite(cube.depth)] > 0).all() and not cube.shade[~np.isfinite(cube.depth)].any()


def test_build_cube_follows_the_environment(monkeypatch):
    calls = []
    monkeypatch.setattr(OC, 'build_cube_painter', lambda g, p, n=OC.FACE_N: calls.append('painter'))
    monkeypatch.setattr(OC, 'build_cube_zbuffer', lambda g, p, n=OC.FACE_N: calls.append('zbuffer'))
    monkeypatch.delenv('VANTAGE_OCCLUSION', raising=False)
    OC.build_cube(None, (0, 0, 0))
    monkeypatch.setenv('VANTAGE_OCCLUSION', 'Painter')
    OC.build_cube(None, (0, 0, 0))
    monkeypatch.setenv('VANTAGE_OCCLUSION', 'zbuffer')
    OC.build_cube(None, (0, 0, 0))
    assert calls == ['zbuffer', 'painter', 'zbuffer']


def test_maps_built_on_many_threads_at_once_are_the_serial_ones(sample):
    p, e, vg = sample
    base = vg.static.occ
    rng = np.random.default_rng(3)
    spots = [c.pos() + rng.normal(size=3) * 0.02 for c in p.variant.cameras for _ in range(2)]
    serial = [OC.build_cube_zbuffer(base, s, 128) for s in spots]
    with ThreadPoolExecutor(6) as ex:
        par = list(ex.map(lambda s: OC.build_cube_zbuffer(base, s, 128), spots))
    for a, b in zip(serial, par):
        assert np.array_equal(a.depth, b.depth) and np.array_equal(a.shade, b.shade)


def test_the_cache_hands_out_the_map_of_the_position_asked_for(sample):
    """A map built at one position does not answer for another 0.4 mm away (it did, to the millimetre, so a result
    could depend on which position was asked for first); rounding noise still shares one."""
    p, e, vg = sample
    base = vg.static.occ
    cache = OC.CubeCache(8)
    pos = p.variant.cameras[0].pos()
    a = cache.get(base, pos)
    b = cache.get(base, pos + np.array([0.0, 0.0, 4e-4]))
    assert b is not a and np.allclose(b.pos, pos + [0, 0, 4e-4], atol=0, rtol=0) and np.array_equal(a.pos, pos)
    assert cache.get(base, pos + 1e-9) is a and cache.get(base, pos) is a
    assert cache.peek(base, pos + np.array([0.0, 0.0, 4e-4])) is b and cache.peek(base, pos + 1e-3) is None


# ------------------------------------------------------------------ against the painter, on the sample
def test_the_sample_maps_differ_from_the_painters_only_at_edges(sample):
    """Every camera of the sample: the two rasterisers disagree on hit or miss in under 0.05 % of the texels (the
    outline), on the depth by more than 0.1 % in under 2 % of the texels hit, and where they do the depth buffer is
    the one that agrees with the exact ray (checked on a sample of them)."""
    p, e, vg = sample
    base = vg.static.occ
    rng = np.random.default_rng(11)
    n = OC.FACE_N
    for cam in p.variant.cameras:
        pos = cam.pos()
        new, old = OC.build_cube_zbuffer(base, pos), OC.build_cube_painter(base, pos)
        hn, ho = np.isfinite(new.depth), np.isfinite(old.depth)
        assert (hn != ho).mean() < 5e-4, cam.tag
        both = hn & ho
        with np.errstate(invalid='ignore'):
            off = both & (np.abs(new.depth - old.depth) > 1e-3 * old.depth)
        assert off.sum() < 0.02 * both.sum(), cam.tag
        idx = np.argwhere(off)
        idx = idx[rng.choice(len(idx), size=min(120, len(idx)), replace=False)]
        t = _first_hit(base.tri, pos, OC.face_dirs(n)[idx[:, 0], idx[:, 1], idx[:, 2]])
        dn = new.depth[idx[:, 0], idx[:, 1], idx[:, 2]].astype(float)
        do = old.depth[idx[:, 0], idx[:, 1], idx[:, 2]].astype(float)
        centre = np.isfinite(t)                                          # (the rest are outline texels in both)
        en, eo = np.abs(dn[centre] - t[centre]) / t[centre], np.abs(do[centre] - t[centre]) / t[centre]
        assert (en < 1e-4).mean() > 0.6 and (en < 1e-4).sum() > 3 * (eo < 1e-4).sum(), cam.tag
        assert (dn[centre] <= t[centre] * (1 + 1e-4)).all(), cam.tag     # never a farther surface than the exact one


def test_the_sample_analysis_does_not_depend_on_which_rasteriser_built_the_maps(sample, monkeypatch):
    """With the same ground grid, the analysis of every variant gives the same figures from the painter's cube maps
    and from the depth buffer's: the maps differ in a few texels at edges, the cells' visibility does not."""
    p, e, vg = sample
    keys = ('roi_area', 'cells', 'blind_m2', 'covered_pct', 'multi_pct', 'min_density', 'in_focus_pct', 'min_ok_pct',
            'target_ok_pct')
    got = {}
    for name, fn in (('new', OC.build_cube_zbuffer), ('old', OC.build_cube_painter)):
        monkeypatch.setattr(OC, 'build_cube', fn)
        eng = AN.Engine()
        got[name] = [eng.analyse(p, v) for v in p.variants]
    for a, b in zip(got['new'], got['old']):
        for k in keys:
            assert a.metrics[k] == pytest.approx(b.metrics[k], rel=1e-3, abs=0.011), k      # (≤ 4 cells of 25 cm²)
        diff = sum(int((x.vis != y.vis).sum()) for x, y in zip(a.cams, b.cams))
        assert diff <= 1e-3 * sum(int(x.vis.sum()) for x in a.cams)


# ------------------------------------------------------------------ plan masks
def test_raster_mask_marks_exactly_the_cells_that_triangles_reach_into():
    """Random triangles against the separating-axis test, one cell at a time: the mask is the cells whose inside a
    triangle overlaps, and never holds a cell that no triangle even touches."""
    rng = np.random.default_rng(5)
    nx, ny = 40, 30
    ties = cells = 0
    for size in (0.3, 2.0, 12.0):                                       # slivers inside a cell … across the grid
        cx, cy = rng.uniform(-3, nx + 3, (150, 1)), rng.uniform(-3, ny + 3, (150, 1))
        px = np.round((cx + rng.normal(size=(150, 3)) * size) * ME.RASTER_SNAP) / ME.RASTER_SNAP
        py = np.round((cy + rng.normal(size=(150, 3)) * size) * ME.RASTER_SNAP) / ME.RASTER_SNAP
        px[::7, 2], py[::7, 2] = (px[::7, 0] + px[::7, 1]) / 2, (py[::7, 0] + py[::7, 1]) / 2    # some seen edge-on
        px[::11], py[5::11] = np.round(px[::11]), np.round(py[5::11])   # some with corners and edges on grid lines
        for k in range(0, 150, 10):                                     # few at a time, so a miss is not hidden
            got = ME.raster_mask(px[k:k + 10], py[k:k + 10], nx, ny)
            assert np.array_equal(got, _touched(px[k:k + 10], py[k:k + 10], nx, ny, inside=True)), (size, k)
            most = _touched(px[k:k + 10], py[k:k + 10], nx, ny)
            assert not (got & ~most).any()
            ties += int((most & ~got).sum())
            cells += int(most.sum())
    assert cells > 5000 and 0 < ties < 0.05 * cells


def test_raster_mask_on_grid_lines_is_the_same_on_every_side():
    """A rectangle from 2 to 9 by 3 to 8 covers the cells 2..8 by 3..7 and none of the cells it only borders, on the
    low sides and the high sides alike; rounding (corners are snapped) does not decide a row."""
    rect = (np.array([[2.0, 9, 9], [2.0, 9, 2]]), np.array([[3.0, 3, 8], [3.0, 8, 8]]))
    m = ME.raster_mask(*rect, 16, 16)
    jj, ii = np.nonzero(m)
    assert (ii.min(), ii.max(), jj.min(), jj.max()) == (2, 8, 3, 7) and m.sum() == 7 * 5
    for eps in (-1e-9, 1e-9):
        assert np.array_equal(ME.raster_mask(rect[0] + eps, rect[1] + eps, 16, 16), m)
    # off the grid lines every cell it reaches into counts, however little
    m = ME.raster_mask(rect[0] + np.array([[-0.01, 0.01, 0.01], [-0.01, 0.01, -0.01]]), rect[1], 16, 16)
    assert (np.nonzero(m)[1].min(), np.nonzero(m)[1].max()) == (1, 9)
    # a wall seen edge-on is the line of cells it runs through; exactly on a grid line it is in neither side's cells
    wall = ME.raster_mask(np.array([[5.4, 5.4, 5.4]]), np.array([[2.2, 9.5, 4.0]]), 16, 16)
    assert np.array_equal(np.argwhere(wall), [[j, 5] for j in range(2, 10)])
    assert not ME.raster_mask(np.array([[5.0, 5.0, 5.0]]), np.array([[2.2, 9.5, 4.0]]), 16, 16).any()
    # outside the grid, NaN corners, nothing at all
    off = (np.array([[-9.0, -8, -7], [np.nan, 1, 2]]), np.array([[1.0, 2, 3], [1.0, 2, 3]]))
    assert not ME.raster_mask(*off, 8, 8).any()
    assert ME.raster_mask(np.zeros((0, 3)), np.zeros((0, 3)), 8, 5).shape == (5, 8)


def test_the_plan_mask_of_a_box_is_its_rectangles_cells():
    """A box body seen from above, in closed form: the cells its rectangle reaches into. On the grid the analysis
    lays out (it starts a whole number of cells before the body, so the body's low sides lie on grid lines) the
    painter's mask hung on rounding: a row or column of cells the box only borders, on some sides."""
    cell = 0.05
    for lo, hi, n_exact in (((0.013, -0.487, 0.0), (2.013, 0.513, 1.0), 40 * 20),      # sides on grid lines
                            ((0.031, -0.52, 0.0), (4.017, 0.93, 1.4), 80 * 29)):         # high sides inside cells
        tri = _box(lo, hi)
        x0, y0 = lo[0] - 0.3, lo[1] - 0.3
        m = ME.Mesh(tri.reshape(-1, 3), np.arange(len(tri) * 3).reshape(-1, 3))
        new = m.plan_mask(x0, y0, cell, 100, 50)
        jj, ii = np.nonzero(new)
        assert new.sum() == n_exact and new[jj.min():jj.max() + 1, ii.min():ii.max() + 1].all()
        assert (ii.min(), jj.min()) == (6, 6)                           # 0.3 m = 6 cells before the body: none of them
    old = ME.Mesh._plan_mask_painter(_box((0.013, -0.487, 0.0), (2.013, 0.513, 1.0)), 0.013 - 0.3, -0.487 - 0.3,
                                     cell, 100, 50)
    assert old.sum() > 40 * 20                                          # cells beyond the box's own 2 m × 1 m


def test_the_body_mask_is_what_the_body_reaches_and_the_painter_drew_past_it(sample):
    """The sample's body on the analysis grid: the numpy mask is the cells a triangle reaches into. The painter's pen
    ran a cell past some corners (square line ends): it marked cells that no triangle touches, which is why the
    region's area moved by a few cells when the masks changed."""
    p, e, vg = sample
    grid = e.roi_grid(p)
    tri = vg.body.tri
    px, py = (tri[:, :, 0] - grid.x0) / grid.cell, (tri[:, :, 1] - grid.y0) / grid.cell
    px, py = np.round(px * ME.RASTER_SNAP) / ME.RASTER_SNAP, np.round(py * ME.RASTER_SNAP) / ME.RASTER_SNAP
    touched = _touched(px, py, grid.nx, grid.ny)
    new = vg.body.plan_mask(grid.x0, grid.y0, grid.cell, grid.nx, grid.ny)
    assert np.array_equal(new, grid.body)
    assert np.array_equal(new, _touched(px, py, grid.nx, grid.ny, inside=True))
    old = ME.Mesh._plan_mask_painter(tri, grid.x0, grid.y0, grid.cell, grid.nx, grid.ny)
    assert (old & ~touched).sum() >= 5
    assert (old != new).sum() <= 0.015 * new.sum()


def test_plan_mask_follows_the_environment(sample, monkeypatch):
    p, e, vg = sample
    seen = []
    monkeypatch.setattr(ME.Mesh, '_plan_mask_painter', staticmethod(lambda *a: seen.append('painter')))
    monkeypatch.setenv('VANTAGE_OCCLUSION', 'painter')
    vg.body.plan_mask(0.0, 0.0, 0.1, 4, 4)
    monkeypatch.delenv('VANTAGE_OCCLUSION')
    assert vg.body.plan_mask(-1.0, -1.5, 0.1, 50, 30).any() and seen == ['painter']


# ------------------------------------------------------------------ no Qt in the engine
@pytest.mark.subprocess
@pytest.mark.subprocess
def test_the_analysis_runs_without_qt():
    """The sample analysed in a process where PyQt6 cannot be imported: cube maps, body mask, sensor coverage's
    outline."""
    code = (
        "import sys\n"
        "sys.modules['PyQt6'] = None\n"
        "from vantage.core.samples import tigor_sample_project\n"
        "from vantage.core.analysis import Engine\n"
        "from vantage.core import sensor_coverage as SC\n"
        "p = tigor_sample_project()\n"
        "e = Engine()\n"
        "r = e.analyse(p)\n"
        "o = SC._outline(e.vehicle_geom(p), (1.2, 0.0), 360)\n"
        "assert r.metrics['covered_pct'] > 99 and o.min() > 0.5\n"
        "assert not [m for m in sys.modules if m.startswith('PyQt6.')]\n"
        "print('ok', round(r.metrics['blind_m2'], 4))\n")
    env = dict(os.environ)
    env.pop('VANTAGE_OCCLUSION', None)
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300, env=env,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0 and out.stdout.startswith('ok'), out.stderr[-2000:]


# ------------------------------------------------------------------ aggregation
def test_top_two_gives_the_best_of_the_other_cameras():
    rng = np.random.default_rng(2)
    for n in (2, 3, 7):
        D = rng.random((n, 23, 31)).astype(np.float32)
        D[rng.random(D.shape) < 0.4] = 0.0                              # not seen: many ties at zero
        D[:, 5:9, 5:9] = 0.7                                            # ties at the top
        top, second = AN._top_two(D)
        for i in range(n):
            want = np.delete(D, i, axis=0).max(axis=0)
            got = np.where(top == i, second, D.max(axis=0))
            assert got.dtype == want.dtype and np.array_equal(got, want)


def test_per_camera_figures_equal_the_one_pass_per_camera_sums(sample):
    """The analysis' per-camera figures against the sums as they were computed until 0.10.0 (one full-grid pass per
    camera and per pair), from the same visibility and density grids: identical, bit for bit."""
    p, e, vg = sample
    rng = np.random.default_rng(9)
    for v in (p.variants[0], p.variants[3]):
        res = e.analyse(p, v)
        roi, a, mind = res.grid.roi, res.grid.cell ** 2, p.analysis.min_density
        D = np.stack([c.dens for c in res.cams])
        V = np.stack([c.vis for c in res.cams])
        assert len(res.cams) > 2
        for i, c in enumerate(res.cams):
            mine = roi & V[i]
            others = np.delete(D, i, axis=0).max(axis=0)
            ov = {f.uid: float((mine & V[j]).sum() * a) for j, f in enumerate(res.cams) if j != i
                  and (mine & V[j]).any()}
            per = res.per_cam[c.uid]
            assert per['overlaps'] == ov
            assert per['if_removed_below'] == float((roi & (others < mind)).sum() * a)
            assert per['if_removed_blind'] == float((roi & (res.count - V[i].astype(np.int8) == 0)).sum() * a)
            assert per['seen_m2'] == float(mine.sum() * a)
    # and on random grids through the same code: one camera, two, many
    grid = res.grid
    for n in (1, 2, 9):
        evals = []
        for k in range(n):
            vis = rng.random(roi.shape) < 0.5
            dens = np.where(vis, rng.random(roi.shape) * 12, 0).astype(np.float32)
            evals.append(AN.CamEval(f'u{k}', f'C{k}', 0, vis, dens, vis.copy(), dens, np.zeros((0, 2, 2))))
        out = e._aggregate(p, p.variant, grid, evals, [], 0.0)
        D = np.stack([c.dens for c in evals])
        V = np.stack([c.vis for c in evals])
        for i, c in enumerate(evals):
            others = np.delete(D, i, axis=0).max(axis=0) if n > 1 else np.zeros(roi.shape, np.float32)
            per = out.per_cam[c.uid]
            assert per['if_removed_below'] == float((roi & (others < mind)).sum() * a)
            assert per['overlaps'] == {f.uid: float((roi & V[i] & V[j]).sum() * a) for j, f in enumerate(evals)
                                       if j != i and (roi & V[i] & V[j]).any()}
