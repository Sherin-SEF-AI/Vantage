"""Round 18, package E2 (part 1): extent-based occlusion of objects (core/extent.py) in the perception test, off by
default; and the polygon ROI's fill without Qt (core/analysis._poly_mask)."""
import copy
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from vantage.core import analysis as AN
from vantage.core import extent as EX
from vantage.core import perception as PR
from vantage.core import samples
from vantage.core.analysis import Engine
from vantage.core.lens import Intrinsics, resolve
from vantage.core.occlusion import CubeDepth, OccluderGeom, build_cube_zbuffer
from vantage.core.project import Camera

TEXEL = 2.0 / 256


@pytest.fixture(scope='module')
def sample():
    p = samples.tigor_sample_project()
    eng = Engine()
    eng.vehicle_geom(p)
    return p, eng


def _pinhole():
    return Intrinsics(width=1920, height=1536, pixel_mm=0.003, f_mm=4.0, projection='rectilinear', kb=(0, 0, 0, 0),
                      cx=960.0, cy=768.0, max_theta=math.radians(89.0), focus_near=0.0, focus_far=math.inf)


def _cam(z=1.2):
    return Camera(tag='T', x=0.0, y=0.0, z=z, yaw=0.0, pitch=0.0, roll=0.0)


def _cube(quads, pos):
    """The cube map of some quadrilaterals (each four corners) seen from pos."""
    tri = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return build_cube_zbuffer(OccluderGeom(tri, n / np.linalg.norm(n, axis=1, keepdims=True)), pos)


def _wall(x, top, half=30.0):
    return ([x, -half, 0], [x, half, 0], [x, half, top], [x, -half, top])


PED = PR.ObjectClass('Pedestrian', 1.7, 0.5, 24.0)
CAR = PR.ObjectClass('Car', 1.5, 1.8, 20.0)
ON = EX.ExtentSettings(mode='on')


# ============================================================================ settings: off unless asked for
def test_the_default_is_off_and_stored_as_before():
    st = PR.PerceptionSettings()
    assert st.extent_occlusion == 'off' and not st.extent().on
    assert not [k for k in st.to_dict() if k.startswith('extent')]            # a project file keeps its old keys
    assert PR.PerceptionSettings.from_dict(st.to_dict()).to_dict() == st.to_dict()
    assert set(st.to_dict()) == {'classes', 'required', 'max_range', 'azimuths', 'samples'}
    on = PR.PerceptionSettings.from_dict({'extent_occlusion': 'on', 'extent_min_visible': 0.3, 'extent_rows': 12})
    d = on.to_dict()
    assert d['extent_occlusion'] == 'on' and d['extent_min_visible'] == 0.3 and d['extent_rows'] == 12
    assert 'extent_cols' not in d                                             # still the default: not written
    again = PR.PerceptionSettings.from_dict(json.loads(json.dumps(d)))
    assert again.extent().key() == ('on', 0.3, 5, 12) and again.to_dict() == d


def test_settings_are_tolerant_and_clamped():
    s = EX.ExtentSettings.from_dict({'mode': 'ON', 'min_visible': 7, 'cols': 1000, 'rows': 'x'})
    assert (s.mode, s.min_visible, s.cols, s.rows) == ('on', 1.0, 64, EX.ROWS)
    assert EX.ExtentSettings.from_dict(None) == EX.ExtentSettings() and EX.ExtentSettings.from_dict([1]).mode == 'off'
    assert isinstance(EX.ExtentSettings.from_dict({'cols': 3.7}).cols, int)
    for v, want in (('on', 'on'), (True, 'on'), (1, 'on'), ('yes', 'on'), ('off', 'off'), (None, 'off'), (0, 'off'),
                    ('maybe', 'off'), (2, 'off'), (float('nan'), 'off'), ({}, 'off')):
        assert EX.mode_of(v) == want, v
    st = PR.PerceptionSettings.from_dict({'extent_occlusion': 'banana', 'extent_min_visible': float('nan'),
                                          'extent_cols': -3})
    assert st.extent_occlusion == 'off' and st.extent_min_visible == 0.5 and st.extent_cols == 1


def test_a_study_reads_its_own_switch_and_the_shared_thresholds():
    p = samples.tigor_sample_project()
    assert not EX.settings_for(p).on and not EX.settings_for(p, 'risk_coverage').on
    p.analysis.perception = {'extent_min_visible': 0.25, 'extent_cols': 7}
    p.analysis.risk_coverage = {'extent_occlusion': 'on'}
    assert not EX.settings_for(p).on                                          # the perception range's own is off
    s = EX.settings_for(p, 'risk_coverage')
    assert s.on and s.min_visible == 0.25 and (s.cols, s.rows) == (7, EX.ROWS)
    assert EX.settings_for(p, mode='on').on and not EX.settings_for(p, 'risk_coverage', mode='off').on
    assert not EX.settings_for(p, 'no_such_slot').on


# ============================================================================ the sample grid
def test_the_samples_are_a_fixed_grid_over_the_upright_rectangle():
    across, up = EX.sample_grid(EX.ExtentSettings(cols=4, rows=2))
    assert np.allclose(across, [-0.375, -0.125, 0.125, 0.375]) and np.allclose(up, [0.25, 0.75])
    sign = PR.ObjectClass('Sign', 0.6, 0.6, 12.0, 2.0)
    P = EX.sample_points([0.0, 0.0, 1.0], [[10.0, 0.0], [0.0, 5.0]], sign, EX.ExtentSettings(cols=3, rows=2))
    assert P.shape == (2, 2, 3, 3)
    assert np.allclose(P[0, :, :, 0], 10.0) and np.allclose(P[0, 0, :, 1], [-0.2, 0.0, 0.2])   # square to the view
    assert np.allclose(P[0, :, 0, 2], [2.15, 2.45])                                             # base 2 m, 0.6 m tall
    assert np.allclose(P[1, :, :, 1], 5.0) and np.allclose(P[1, 0, :, 0], [0.2, 0.0, -0.2])     # to the camera's left
    a = EX.sample_points([1, 2, 3], [[4.0, 5.0]], PED, ON)
    assert np.array_equal(a, EX.sample_points([1, 2, 3], [[4.0, 5.0]], PED, ON))                # no randomness


# ============================================================================ off: nothing changes
def test_off_is_the_centre_ray_bit_for_bit(sample):
    p, eng = sample
    cam = p.variant.cameras[2]
    intr = resolve(p.module_for(cam), p.lens_for(cam))
    cube = eng.cube(cam.pos())
    rng = np.random.default_rng(3)
    G = np.c_[rng.uniform(-30, 40, 4000), rng.uniform(-30, 30, 4000)]
    ref = PR.object_pixels(cam, intr, G, PED, cube)
    for ext in (None, EX.ExtentSettings(), EX.ExtentSettings(mode='off', min_visible=0.9, rows=3)):
        got = PR.object_pixels(cam, intr, G, PED, cube, ext)
        assert all(np.array_equal(a, b) for a, b in zip(ref, got))
    # and with nothing in the map (or no map) the extent gives the same figures as the centre ray
    free = CubeDepth(np.full((6, 64, 64), np.inf, np.float32), np.zeros((6, 64, 64), np.uint8), cam.pos())
    a = PR.object_pixels(cam, intr, G, PED, None)
    for cb in (free, None):
        b = PR.object_pixels(cam, intr, G, PED, cb, ON)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_the_perception_range_is_unchanged_by_default(sample):
    p, eng = sample
    st = PR.PerceptionSettings.from_dict({'azimuths': 120, 'samples': 60})
    a = PR.analyse(p, eng, settings=st, weather='clear')
    b = PR.analyse(p, eng, settings=PR.PerceptionSettings.from_dict({**st.to_dict(), 'extent_occlusion': 'off'}),
                   weather='clear')
    for k in ('far', 'near', 'best', 'cam_far', 'count'):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert a.resolved.shape == (len(a.cams), len(a.classes), 120, 60)
    assert np.array_equal(a.resolved.sum(0), a.count)
    doc = PR.to_doc(a, p)
    assert 'extent_occlusion' not in doc and 'centre is not hidden' in doc['resolved_when']
    on = PR.analyse(p, eng, settings=PR.PerceptionSettings.from_dict({**st.to_dict(), 'extent_occlusion': 'on'}),
                    weather='clear')
    d2 = PR.to_doc(on, p)
    assert d2['extent_occlusion'] == {'mode': 'on', 'min_visible': 0.5, 'samples': [5, 8],
                                      'min_visible_status': 'assumed'}
    assert 'visible part' in d2['resolved_when']
    # on the sample the two agree on every sector verdict; what differs is next to the body
    assert all(x['classes'][n]['pass'] == y['classes'][n]['pass'] for x, y in zip(a.sectors, on.sectors)
               for n in x['classes'])
    changed = (a.count > 0) != (on.count > 0)
    assert changed.mean() < 0.01
    kk, aa, rr = np.nonzero(changed)
    assert not len(rr) or a.ranges[rr].max() < 30.0


# ============================================================================ on: the object has its size
def test_a_wall_hiding_the_lower_part():
    cam, it, D, dw = _cam(1.2), _pinhole(), 6.0, 3.0
    hidden = 0.375                                                  # the wall hides the lowest three of eight rows
    top = cam.z + (hidden * PED.height - cam.z) * dw / D
    cube = _cube([_wall(dw, top)], cam.pos())
    v = EX.object_view(cam, it, [[D, 0.0]], PED, cube, ON)
    full = it.f_px * PED.height / D
    assert v['height_px'][0] == pytest.approx(full, rel=1e-9)
    assert v['visible_fraction'][0] == pytest.approx(0.625, abs=1 / 16 + TEXEL * D / PED.height)
    assert v['visible_height_px'][0] == pytest.approx(full * v['visible_fraction'][0], rel=1e-9)
    assert v['visible_width_px'][0] == pytest.approx(v['width_px'][0], rel=1e-9)        # a full row is in view
    assert v['seen'][0] and v['resolved'][0]
    # finer rows come nearer the closed form (to the map's texel)
    fine = EX.object_view(cam, it, [[D, 0.0]], PED, cube, EX.ExtentSettings(mode='on', rows=64))
    assert fine['visible_fraction'][0] == pytest.approx(0.625, abs=1 / 128 + TEXEL * D / PED.height)
    # the centre ray sees the whole object here (the centre, 0.85 m up, is above the hidden 0.64 m)
    h, w, seen = PR.object_pixels(cam, it, [[D, 0.0]], PED, cube)
    assert seen[0] and h[0] == pytest.approx(full)
    # through object_pixels the visible height is what the size test gets
    h2, w2, seen2 = PR.object_pixels(cam, it, [[D, 0.0]], PED, cube, ON)
    assert seen2[0] and h2[0] == pytest.approx(float(v['visible_height_px'][0])) and h2[0] < 0.75 * h[0]
    tall = PR.ObjectClass('Pedestrian', 1.7, 0.5, 0.8 * full)       # a detector that needs 80 % of its height
    assert not EX.object_view(cam, it, [[D, 0.0]], tall, cube, ON)['resolved'][0]


def test_under_the_threshold_the_object_is_not_seen():
    cam, it, D, dw = _cam(1.2), _pinhole(), 6.0, 3.0
    top = cam.z + (0.7 * PED.height - cam.z) * dw / D               # 70 % hidden: the centre too
    cube = _cube([_wall(dw, top)], cam.pos())
    h, w, seen = PR.object_pixels(cam, it, [[D, 0.0]], PED, cube, ON)
    assert not seen[0] and h[0] == 0.0 and w[0] == 0.0
    lax = EX.ExtentSettings(mode='on', min_visible=0.2)
    h, w, seen = PR.object_pixels(cam, it, [[D, 0.0]], PED, cube, lax)
    assert seen[0] and 0.2 * it.f_px * PED.height / D < h[0] < 0.4 * it.f_px * PED.height / D
    # all of it hidden: not seen whatever the threshold
    cube = _cube([_wall(dw, 5.0)], cam.pos())
    zero = EX.ExtentSettings(mode='on', min_visible=0.0)
    assert not PR.object_pixels(cam, it, [[D, 0.0]], PED, cube, zero)[2][0]
    assert EX.visibility(cam.pos(), [[D, 0.0]], PED, cube, zero).fraction[0] == 0.0


def test_a_pole_over_the_centre_no_longer_loses_the_object():
    cam, it, D, dp = _cam(1.2), _pinhole(), 6.0, 2.0
    w = 0.1                                                         # shadow 0.3 m wide on a 1.8 m car: its middle
    pole = ([dp, -w / 2, 0], [dp, w / 2, 0], [dp, w / 2, 6], [dp, -w / 2, 6])
    cube = _cube([pole], cam.pos())
    assert not PR.object_pixels(cam, it, [[D, 0.0]], CAR, cube)[2][0]           # the centre ray: lost
    h, wpx, seen = PR.object_pixels(cam, it, [[D, 0.0]], CAR, cube, ON)
    full_h, full_w = it.f_px * CAR.height / D, it.f_px * CAR.width / D
    assert seen[0] and h[0] == pytest.approx(full_h)                           # some column is whole
    assert wpx[0] == pytest.approx(0.8 * full_w)                               # one of five columns is behind it
    v = EX.visibility(cam.pos(), [[D, 0.0]], CAR, cube, ON)
    assert v.fraction[0] == pytest.approx(0.8) and v.height_share[0] == 1.0 and v.width_share[0] == pytest.approx(0.8)
    fine = EX.visibility(cam.pos(), [[D, 0.0]], CAR, cube, EX.ExtentSettings(mode='on', cols=64, rows=2))
    assert fine.fraction[0] == pytest.approx(1 - 0.3 / 1.8, abs=1 / 64 + 2 * TEXEL * D / CAR.width)


def test_an_object_outside_the_image_is_judged_as_before():
    cam, it = _cam(1.2), _pinhole()
    cube = _cube([_wall(3.0, 0.4)], cam.pos())
    G = np.array([[-10.0, 0.0], [5.0, 40.0], [8.0, 0.0]])           # behind, far off to the side, ahead
    a = PR.object_pixels(cam, it, G, CAR, cube)
    b = PR.object_pixels(cam, it, G, CAR, cube, ON)
    assert not a[2][:2].any() and not b[2][:2].any() and b[2][2]
    v = EX.object_view(cam, it, G, CAR, cube, ON)
    assert not v['visible_fraction'][:2].any() and not v['visible_height_px'][:2].any()


def test_the_pooled_map_answers_exactly_what_sampling_does(sample):
    p, eng = sample
    rng = np.random.default_rng(11)
    skipped = total = 0
    for cam in p.variant.cameras[:3]:
        cube = eng.cube(cam.pos())
        r, a = rng.uniform(0.5, 120.0, 3000), rng.uniform(0, 2 * math.pi, 3000)
        G = np.c_[1.2 + r * np.cos(a), r * np.sin(a)]
        for cls in (PED, CAR, PR.ObjectClass('Sign', 0.6, 0.6, 12.0, 2.0)):
            fast = EX.visibility(cam.pos(), G, cls, cube, ON)
            slow = EX.visibility(cam.pos(), G, cls, cube, ON, shortcut=False)
            for k in ('fraction', 'height_share', 'width_share'):
                assert np.array_equal(getattr(fast, k), getattr(slow, k)), (cam.tag, cls.name, k)
            assert slow.sampled == len(G)
            skipped += len(G) - fast.sampled
            total += len(G)
    assert 0.1 * total < skipped < total                           # it answers a good share, and not everything
    assert len(EX.pooled(cube)) == len(EX.EQ_LEVELS_DEG) and EX.pooled(cube) is EX.pooled(cube)


def test_the_pooled_windows_hold_every_texel_a_sample_can_fall_in():
    """Brute force on a map with one near texel: an object is answered as clear only when no direction within its
    angular radius (plus a texel's half diagonal) of its centre reaches that texel."""
    from vantage.core.occlusion import face_dirs
    n = 256
    rng = np.random.default_rng(5)
    dirs = face_dirs(n)
    for _ in range(6):
        f, y, x = int(rng.integers(0, 4)), int(rng.integers(40, 216)), int(rng.integers(0, n))
        depth = np.full((6, n, n), np.inf, np.float32)
        depth[f, y, x] = 1.0
        cube = CubeDepth(depth, np.zeros((6, n, n), np.uint8), np.zeros(3))
        block = dirs[f, y, x]
        c = rng.normal(size=(4000, 3))
        c[:, 2] *= 0.3
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        dist = rng.uniform(3.0, 60.0, 4000)
        radius = 1.0
        clear = EX.all_clear(cube, np.zeros(3), c * dist[:, None], radius)
        ang = np.degrees(np.arccos(np.clip(c @ block, -1, 1)))
        reach = np.degrees(np.arcsin(radius / dist)) + math.degrees(math.sqrt(2) / n)
        assert not (clear & (ang <= reach)).any()                   # never clear when the texel is within reach
        el = np.abs(np.degrees(np.arcsin(c[:, 2])))
        away = (ang > 45.0) & (el <= 40.0) & (dist >= 6.0)          # far from the texel, and of a size a level takes
        assert away.any() and clear[away].all()


# ============================================================================ the studies that can switch it on
def test_risk_coverage_has_the_switch():
    from vantage.core import risk_coverage as RC
    assert 'extent_occlusion' not in RC.RiskSettings().to_dict()
    st = RC.RiskSettings.from_dict({'extent_occlusion': 'on'})
    assert st.extent_occlusion == 'on' and st.to_dict()['extent_occlusion'] == 'on'
    assert RC.RiskSettings.from_dict(st.to_dict()).extent_occlusion == 'on'
    p = samples.tigor_sample_project()
    assert RC.cache_key(p, RC.RiskSettings()) != RC.cache_key(p, st)
    k = RC.cache_key(p, st)
    p.analysis.perception = {'extent_min_visible': 0.3}
    assert RC.cache_key(p, st) != k                                 # the thresholds are in the key when it is on


def test_risk_coverage_counts_by_extent_when_on(sample):
    from vantage.core import risk_coverage as RC
    p, eng = sample
    rng = np.random.default_rng(2)
    r, a = rng.uniform(1.0, 12.0, 3000), rng.uniform(0, 2 * math.pi, 3000)
    xy = np.c_[1.2 + r * np.cos(a), r * np.sin(a)]
    off = RC.Coverage(p, eng)
    assert off.extent is None
    on = RC.Coverage(p, eng, extent=ON)
    ref = np.zeros(len(xy), int)
    for c, intr, cube in zip(off.cams, off.intr, off.cubes):
        h, _, seen = PR.object_pixels(c, intr, xy, off.classes['pedestrian'], cube)
        ref += (seen & (h >= off.classes['pedestrian'].min_px)).astype(int)
    assert np.array_equal(off.count(xy, 'pedestrian'), ref)        # off: as it always was
    want = np.zeros(len(xy), int)
    for c, intr, cube in zip(off.cams, off.intr, off.cubes):
        h, _, seen = PR.object_pixels(c, intr, xy, off.classes['pedestrian'], cube, ON)
        want += (seen & (h >= off.classes['pedestrian'].min_px)).astype(int)
    n_on = on.count(xy, 'pedestrian')
    assert np.array_equal(n_on, want)                              # on: the visible part's height against min_px
    assert (n_on != ref).mean() < 0.2                              # the two differ next to the body at most
    assert np.array_equal(on.seen_by(xy, 'vehicle')[2].any(0), on.count(xy, 'vehicle', 'seen') > 0)


def test_sensor_coverage_has_the_switch():
    from vantage.core import sensor_coverage as SC
    assert 'extent_occlusion' not in SC.CoverageSettings().to_dict()
    st = SC.CoverageSettings.from_dict({'extent_occlusion': 'on', 'grid_cell': 0.5})
    assert st.extent_occlusion == 'on' and SC.CoverageSettings.from_dict(st.to_dict()).to_dict() == st.to_dict()
    assert SC.CoverageSettings.from_dict({'extent_occlusion': 3}).extent_occlusion == 'off'


# ============================================================================ both ways, the tool, the batch option
def test_compare_gives_both_ways_side_by_side(sample):
    p, eng = sample
    q = copy.deepcopy(p)
    q.analysis.perception = {'azimuths': 120, 'samples': 60}
    doc = EX.compare(q, eng)
    assert doc['schema'] == EX.SCHEMA and doc['variant'] == q.variant.name
    assert doc['settings'] == {'min_visible': 0.5, 'samples': [5, 8], 'min_visible_status': 'assumed'}
    assert set(doc['classes']) == {'Car', 'Pedestrian', 'Cyclist', 'Traffic sign'}
    for c in doc['classes'].values():
        assert set(c['centre']) == set(c['extent']) and c['centre']['ahead_m'] > 30
        assert c['cells_changed'] >= 0 and c['largest_change_m'] >= 0
    assert doc['passed']['checks'] == 32 and doc['seconds']['centre'] > 0 and doc['seconds']['extent'] > 0
    assert doc['identical'] == (not doc['sectors_changed'] and all(
        c['cells_changed'] == 0 and c['directions_changed'] == 0 for c in doc['classes'].values()))
    json.dumps(doc)
    assert EX.compare(q, eng, cancel=lambda: True) is None
    assert q.analysis.perception == {'azimuths': 120, 'samples': 60}             # the project is not touched


def test_the_assistant_tool_reports_what_each_camera_gets(sample):
    from vantage.assistant import r18_tools as R
    from vantage.assistant import tools as T
    from vantage.mcp import service

    class TC:
        pass
    tc = TC()
    tc.project, tc.engine, tc.cancel = sample[0], sample[1], None
    assert 'get_object_visibility' in T.BY_NAME and service.HINTS['get_object_visibility'] == 'R'
    out = R.get_object_visibility(tc, x=12.0, y=1.0, object_class='pedestrian')
    assert out['object']['class'] == 'Pedestrian' and out['rule']['study_setting'] == 'off'
    assert [r['camera'] for r in out['cameras']] == [c.tag for c in tc.project.variant.cameras]
    front = out['cameras'][0]
    assert front['in_image'] and front['visible_fraction'] == 1.0 and front['by_extent'] == front['by_centre']
    assert front['visible_height_px'] == front['height_px'] > 24
    one = R.get_object_visibility(tc, x=12.0, y=1.0, camera='F')
    assert len(one['cameras']) == 1 and one['object']['class'] == 'Car'
    assert 'error' in R.get_object_visibility(tc, x=1.0, y=1.0, object_class='dragon')
    assert 'error' in R.get_object_visibility(tc, x='a', y=None)
    assert 'error' in R.get_object_visibility(tc, x=1.0, y=1.0, camera='ZZ')
    json.dumps(out)


def test_the_batch_option(sample, tmp_path, capsys):
    from vantage import batch, batch18
    from vantage.mcp import batchrun
    assert 'extent_occlusion' in batch18.ROUND18_OPTIONS and '--extent-occlusion' in batchrun.ALLOW
    p, eng = sample
    q = copy.deepcopy(p)
    q.analysis.perception = {'azimuths': 120, 'samples': 60}
    out = tmp_path / 'both.json'
    args = batch.parser().parse_args(['x.vantage', '--extent-occlusion', str(out)])
    helpers = {'out': batch._out, 'stamped': batch._stamped, 'progress': batch._progress_line}
    code = batch18.run_round18(q, eng, args, helpers)
    doc = json.loads(out.read_text('utf-8'))
    assert doc['schema'] == EX.SCHEMA
    assert code == (3 if any(s['centre_pass'] != s['extent_pass'] for s in doc['sectors_changed']) else 0)
    assert 'extent occlusion:' in capsys.readouterr().err
    for c in q.variant.cameras:
        c.visible = False
    assert batch18.run_round18(q, eng, args, helpers) == 2


def test_the_validation_checks_pass():
    from vantage.validation import suite
    res = suite.run(settings=suite.ValidationSettings.from_dict({'models': ['extent'], 'quick': True}))
    assert [c.id for c in res.checks] == ['extent.wall_lower_part', 'extent.pole_width', 'extent.samples_ray_cast']
    assert res.ok, [(c.id, c.error, c.tolerance, c.exception) for c in res.failed]
    assert all(0 < c.error <= c.tolerance for c in res.checks)      # none passes by comparing nothing


def test_the_methods_page_names_the_setting_and_the_checks():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(here, 'docs', 'extent-occlusion.md'), encoding='utf-8').read()
    for word in ('extent_occlusion', 'extent_min_visible', 'assumed', 'extent.wall_lower_part', 'extent.pole_width',
                 'extent.samples_ray_cast', '--extent-occlusion', 'get_object_visibility'):
        assert word in text, word


# ============================================================================ the polygon ROI's fill, without Qt
def test_the_polygon_fill_is_exact_on_shapes_with_known_cells():
    m = AN._poly_mask(np.array([[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]]), 0.0, 0.0, 0.5, 10, 8)
    want = np.zeros((8, 10), bool)
    want[2:4, 2:6] = True                                           # cells whose centre is inside 1..3 × 1..2
    assert np.array_equal(m, want)
    # the same polygon the other way round, and starting at another corner
    P = np.array([[1.0, 2.0], [3.0, 2.0], [3.0, 1.0], [1.0, 1.0]])
    assert np.array_equal(AN._poly_mask(P, 0.0, 0.0, 0.5, 10, 8), want)
    assert np.array_equal(AN._poly_mask(np.roll(P, 2, axis=0), 0.0, 0.0, 0.5, 10, 8), want)
    # an L: concave
    L = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]], float)
    m = AN._poly_mask(L, -1.0, -1.0, 1.0, 7, 6)
    want = np.zeros((6, 7), bool)
    want[1, 1:5] = True
    want[2:4, 1] = True
    assert np.array_equal(m, want) and m.sum() == 6                 # its area, in unit cells
    # a triangle: the cell count is its area to within its outline
    T = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 6.0]])
    m = AN._poly_mask(T, -1.0, -1.0, 0.05, 240, 160)
    assert m.sum() * 0.05 ** 2 == pytest.approx(30.0, abs=0.05 * (10 + 6 + math.hypot(10, 6)))
    # a centre exactly on the outline: in when the inside lies towards lower x or y
    m = AN._poly_mask(np.array([[2.5, 2.5], [6.5, 2.5], [6.5, 5.5], [2.5, 5.5]]), 0.0, 0.0, 1.0, 9, 8)
    want = np.zeros((8, 9), bool)
    want[3:6, 3:7] = True
    assert np.array_equal(m, want)
    # outside the grid, and a polygon larger than it
    assert not AN._poly_mask(np.array([[50.0, 50], [60, 50], [60, 60]]), 0.0, 0.0, 1.0, 5, 5).any()
    assert AN._poly_mask(np.array([[-50.0, -50], [60, -50], [60, 60], [-50, 60]]), 0.0, 0.0, 1.0, 5, 5).all()


def _qt_fill(P, x0, y0, cell, nx, ny):
    """The fill as it was until 0.10.0 (QPainter), kept here as the reference the new one is compared with."""
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QColor, QImage, QPainter, QPolygonF
    img = QImage(nx, ny, QImage.Format.Format_Grayscale8)
    img.fill(0)
    qp = QPainter(img)
    qp.setPen(Qt.PenStyle.NoPen)
    qp.setBrush(QColor(255, 255, 255))
    qp.drawPolygon(QPolygonF([QPointF((x - x0) / cell, (y - y0) / cell) for x, y in P]))
    qp.end()
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    return (np.frombuffer(ptr, np.uint8).reshape(ny, img.bytesPerLine())[:, :nx] > 127).copy()


def _outline_distance(P, x0, y0, cell, centres):
    """Distance (in cells) from cell centres (N, 2) to the polygon's outline."""
    Q = (np.asarray(P, float) - [x0, y0]) / cell
    d = np.full(len(centres), np.inf)
    for a, b in zip(Q, np.roll(Q, -1, axis=0)):
        v = b - a
        t = np.clip(((centres - a) @ v) / max(float(v @ v), 1e-30), 0, 1)
        d = np.minimum(d, np.linalg.norm(centres - (a + t[:, None] * v), axis=1))
    return d


def test_the_polygon_fill_equals_the_qt_fill_but_on_the_outline():
    """Random simple polygons, some with corners on the cell lattice or on cell centres: the numpy fill and the
    QPainter fill it replaces agree in every cell whose centre is not within 1/100 of a cell of the outline (QPainter
    rounds the outline to 1/64 of a cell); the cells that differ are a tiny share."""
    pytest.importorskip('PyQt6.QtGui')
    rng = np.random.default_rng(18)
    cells = differ = 0
    for t in range(60):
        cell = float(rng.choice([0.05, 0.1, 0.02, 0.25]))
        n = int(rng.integers(3, 40))
        a = np.sort(rng.uniform(0, 2 * math.pi, n))
        r = rng.uniform(0.5, 6.0, n)
        P = np.c_[rng.uniform(-1, 3) + r * np.cos(a), rng.uniform(-1, 1) + r * np.sin(a)]   # star-shaped: simple
        if t % 3 == 0:
            P = np.round(P / cell) * cell
        elif t % 3 == 1:
            P = (np.round(P / cell) + 0.5) * cell
        x0, y0 = P[:, 0].min() - 0.3 - (rng.uniform(0, cell) if t % 2 else 0.0), P[:, 1].min() - 0.3
        nx = int(math.ceil((P[:, 0].max() + 0.3 - x0) / cell))
        ny = int(math.ceil((P[:, 1].max() + 0.3 - y0) / cell))
        new, old = AN._poly_mask(P, x0, y0, cell, nx, ny), _qt_fill(P, x0, y0, cell, nx, ny)
        jj, ii = np.nonzero(new != old)
        cells += new.size
        differ += len(jj)
        if len(jj):
            d = _outline_distance(P, x0, y0, cell, np.c_[ii + 0.5, jj + 0.5])
            assert d.max() < 0.01, (t, float(d.max()))
    assert differ < 2e-4 * cells


def test_a_polygon_roi_covers_its_polygon(sample):
    p, eng = sample
    q = copy.deepcopy(p)
    q.roi.mode = 'polygon'
    q.roi.polygon = [[-3.0, -3.0], [6.0, -3.0], [6.0, 3.0], [2.0, 4.5], [-3.0, 3.0]]
    vg = eng.vehicle_geom(q)
    g = AN.compute_roi(vg, q.roi, 0.05)
    area = 9 * 6 + 0.5 * 9 * 1.5                                    # the rectangle and the triangle on its y = 3 side
    body = float(g.body.sum()) * 0.05 ** 2
    assert g.area == pytest.approx(area - body, abs=0.3)
    assert g.roi[g.cell_of(5.9, 0.0)[1], g.cell_of(5.9, 0.0)[0]] and not g.roi[g.cell_of(6.1, 0.0)[1],
                                                                                g.cell_of(6.1, 0.0)[0]]
    assert g.roi[g.cell_of(2.0, 4.3)[1], g.cell_of(2.0, 4.3)[0]] and not g.roi[g.cell_of(-2.5, 3.6)[1],
                                                                                g.cell_of(-2.5, 3.6)[0]]


@pytest.mark.subprocess
def test_a_polygon_roi_and_the_extent_run_without_qt():
    """The coverage analysis of a polygon ROI, the perception range by extent and the traffic study in a process
    where PyQt6 cannot be imported."""
    code = (
        "import sys\n"
        "sys.modules['PyQt6'] = None\n"
        "from vantage.core.samples import tigor_sample_project\n"
        "from vantage.core.analysis import Engine\n"
        "from vantage.core import perception as PR, traffic_occlusion as TO\n"
        "p = tigor_sample_project()\n"
        "p.roi.mode = 'polygon'\n"
        "p.roi.polygon = [[-3.0, -3.0], [6.0, -3.0], [6.0, 3.0], [-3.0, 3.0]]\n"
        "p.analysis.perception = {'azimuths': 72, 'samples': 40, 'extent_occlusion': 'on'}\n"
        "e = Engine()\n"
        "r = e.analyse(p)\n"
        "pr = PR.analyse(p, e)\n"
        "t = TO.run(p, e, settings=TO.TrafficSettings.from_dict({'scenes': ['truck_alongside'], 'cell_m': 1.0}))\n"
        "assert 40 < r.metrics['roi_area'] < 54 and pr.metrics['checks'] == 32 and len(t.scenes) == 1\n"
        "assert not [m for m in sys.modules if m.startswith('PyQt6.')]\n"
        "print('ok', round(r.metrics['roi_area'], 2))\n")
    env = dict(os.environ)
    env.pop('VANTAGE_OCCLUSION', None)
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300, env=env,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0 and out.stdout.startswith('ok'), out.stderr[-2000:]
