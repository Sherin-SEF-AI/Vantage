"""Round 18, package E3: lidar scan patterns (core/lidar_patterns.py): the pattern description on the sensor model,
the generator, points on a target against integration time, line gaps and field coverage, the long-run density the
coverage study and the calibration planner count with, the generic models; that every existing lidar figure is
unchanged; the validation checks and the wiring (batch, export, tool, registry, Issues, docs)."""
import copy
import json
import math
import os

import numpy as np
import pytest

from vantage.core import lidar_patterns as LP
from vantage.core import samples
from vantage.core import sensors as S
from vantage.core.analysis import Engine


def _model(mid):
    return next(m for m in S.builtin_sensor_models() if m.id == mid)


def _gen(mid):
    return LP.generic_model(mid)


@pytest.fixture(scope='module')
def rig():
    """The sample project with its data-rig variant (one OS1-128, five radars) active."""
    p = samples.tigor_sample_project()
    p.active_uid = next(v for v in p.variants if 'Data rig' in v.name).uid
    return p, Engine()


@pytest.fixture(scope='module')
def study(rig):
    p, eng = rig
    LP.clear_cache()
    return LP.run(p, eng)


def _with_model(p, model):
    """A copy of the project whose lidar is the given model."""
    q = copy.deepcopy(p)
    q.sensor_models[model.id] = model
    next(s for s in q.variant.sensors if s.kind == 'lidar').model_id = model.id
    return q


# ============================================================================ the description
def test_a_model_without_a_description_scans_the_default_rings():
    for m in S.builtin_sensor_models():
        if not m.is_lidar:
            assert LP.counter(m) is None
            continue
        p = LP.pattern_of(m)
        assert p.kind == 'rings' and p.default and LP.is_default(m) and LP.counter(m) is None, m.id
        assert p.frame_s == pytest.approx(1.0 / m.rate_hz) and p.integration_s == p.frame_s
        assert p.points_per_s == m.pps() and p.repeats and LP.raw_pattern(m) == {}
    assert LP.pattern_of(_model('ouster_os1_128')).describe() == 'even rings (the default)'
    assert 'standing in for a non-repetitive scan' in LP.pattern_of(_model('livox_mid360')).describe()


def test_descriptions_are_read_tolerantly():
    m = _model('velodyne_vlp16')
    for junk in (None, 'rosette', [], {'kind': 'spiral'}, {'kind': 'rosette', 'rotor_hz': [50, 50]},
                 {'kind': 'rings', 'az_offsets_deg': [1, 2]}, {'kind': 'rings', 'az_offsets_deg': [0.0] * 16}):
        q = LP.with_pattern(m, {'x': 1})
        q.params[LP.PATTERN_KEY] = junk
        assert LP.pattern_of(q).default and LP.counter(q) is None, junk
    off = LP.with_pattern(m, {'kind': 'rings', 'az_offsets_deg': [0.5 * (i % 2) for i in range(16)]})
    p = LP.pattern_of(off)
    assert not p.default and p.kind == 'rings' and len(p.az_offsets_deg) == 16 and LP.counter(off) is None
    assert LP.raw_pattern(m) == {} and LP.PATTERN_KEY not in m.params            # with_pattern copies
    r = LP.pattern_of(LP.with_pattern(m, {'kind': 'rosette', 'fov_deg': 1e9, 'rotor_hz': ['a', 3], 'duty': 7,
                                          'rotor_hz ': 1, 'points_per_s': -5, 'seed': 'x'}))
    assert r.default                                                    # no usable rates: back to the rings
    r = LP.pattern_of(LP.with_pattern(m, {'kind': 'rosette', 'fov_deg': 1e9, 'rotor_hz': [100, -63],
                                          'points_per_s': 'many', 'integration_s': 0.5, 'seed': 3}))
    assert r.kind == 'rosette' and r.fov_deg == 170.0 and r.deflection_deg == (42.5, 42.5) and r.seed == 3
    assert r.points_per_s == m.pps() and r.integration_s == 0.5 and not r.repeats
    t = LP.pattern_of(LP.with_pattern(m, {'kind': 'raster', 'lines': 'x', 'interlace': 0, 'duty': 9, 'sine': 1}))
    assert t.kind == 'raster' and t.lines == 16 and t.interlace == 1 and t.duty == 1.0 and t.sine and t.repeats
    assert set(LP.pattern_of(m).to_dict()) >= {'kind', 'default', 'description', 'repeats', 'sources'}
    assert set(json.loads(json.dumps(r.to_dict()))) >= {'fov_deg', 'rotor_hz', 'deflection_deg'}


def test_the_description_survives_the_sensor_model_and_the_project_file(tmp_path):
    g = _gen('generic_rosette70')
    back = S.SensorModel.from_dict(json.loads(json.dumps(g.to_dict())))
    assert back == g and LP.pattern_of(back).to_dict() == LP.pattern_of(g).to_dict()
    p = samples.tigor_sample_project()
    before = {k: m.to_dict() for k, m in p.sensor_models.items()}
    assert all(LP.PATTERN_KEY not in d['params'] for d in before.values())       # nothing added to existing models
    p.sensor_models[g.id] = g
    path = str(tmp_path / 'p.vantage')
    p.save(path)
    from vantage.core.project import Project
    q = Project.load(path)
    assert LP.pattern_of(q.sensor_models[g.id]).kind == 'rosette'
    assert q.sensor_models[g.id].params[LP.PATTERN_KEY]['rotor_hz'] == [120.0, -77.3]
    assert {k: m.to_dict() for k, m in q.sensor_models.items() if k != g.id} == before


# ============================================================================ the generator
def test_rings_are_where_the_channel_table_says():
    for m in (_model('velodyne_vlp16'), _model('ouster_os1_128'), _gen('generic_rings32_dense')):
        p = LP.pattern_of(m)
        D, T = LP.pattern_directions(m, 0.0, p.frame_s)
        E = m.elevations()
        assert len(T) == len(E) * m.columns() and np.allclose(np.linalg.norm(D, axis=1), 1.0)
        assert T.min() == 0.0 and T.max() < p.frame_s and np.all(np.diff(T) >= 0)
        el = np.degrees(np.arcsin(D[:, 2]))
        assert np.abs(el.reshape(-1, len(E)) - E[None, :]).max() < 1e-9          # by time, then by channel
        # the same call gives the same points; the next frame the same directions
        D2, T2 = LP.pattern_directions(m, 0.0, p.frame_s)
        assert np.array_equal(D, D2) and np.array_equal(T, T2)
        D3, T3 = LP.pattern_directions(m, p.frame_s, 2 * p.frame_s)
        assert np.allclose(D3, D) and np.allclose(T3 - p.frame_s, T)
    # half a frame holds half the columns; an empty interval nothing
    m = _model('velodyne_vlp16')
    D, T = LP.pattern_directions(m, 0.0, 0.05)
    assert len(T) == 16 * 900 and LP.pattern_directions(m, 0.2, 0.2)[0].shape == (0, 3)
    # the head turns clockwise seen from above (the azimuth falls), or the other way
    az = np.degrees(np.arctan2(D[::16, 1], D[::16, 0]))
    assert np.all(((np.diff(az) + 180) % 360 - 180) < 0)
    ccw = LP.with_pattern(m, {})
    ccw.rotation = 'ccw'
    az = np.degrees(np.arctan2(*LP.pattern_directions(ccw, 0.0, 0.05)[0][::16, [1, 0]].T))
    assert np.all(((np.diff(az) + 180) % 360 - 180) > 0)
    # per-channel azimuth offsets shift each channel's columns by its own amount
    g = _gen('generic_rings32_dense')
    D, _ = LP.pattern_directions(g, 0.0, 0.1)
    az = np.degrees(np.arctan2(D[:32, 1], D[:32, 0]))                   # the first column, lowest beam first
    assert np.allclose((np.diff(az) + 180) % 360 - 180, np.diff([1.4 if i % 2 else -1.4 for i in range(32)]))
    plain = LP.with_pattern(g, {})
    assert len(LP.pattern_directions(plain, 0.0, 0.1)[1]) == len(D) and LP.is_default(plain)
    # a window returns exactly the points whose azimuth lies in it
    full, _ = LP.pattern_directions(g, 0.0, 0.1)
    a = np.degrees(np.arctan2(full[:, 1], full[:, 0]))
    part, _ = LP.pattern_directions(g, 0.0, 0.1, window=(30.0, 4.0))
    keep = np.abs((a - 30.0 + 180) % 360 - 180) <= 4.0
    assert len(part) == keep.sum() > 0 and np.allclose(np.sort(part, axis=0), np.sort(full[keep], axis=0))


def test_a_rosette_stays_in_its_circle_and_never_repeats():
    g = _gen('generic_rosette70')
    p = LP.pattern_of(g)
    D, T = LP.pattern_directions(g, 0.0, 1.0)
    assert len(T) == 100_000 and np.allclose(np.diff(T), 1e-5) and np.allclose(np.linalg.norm(D, axis=1), 1.0)
    th = np.degrees(np.arccos(D[:, 0]))
    assert th.max() <= 35.0 + 1e-9 and th.max() > 34.9 and th.min() < 0.2          # to the rim, through the centre
    assert np.array_equal(LP.pattern_directions(g, 0.0, 1.0)[0], D)                # deterministic
    # the deflection is the sum of two rotating vectors
    y, z = LP.rosette_deflection(p, T[:5000])
    a0, b0 = LP._phases(p)
    ref = np.radians(17.5) * (np.exp(1j * (2 * np.pi * 120.0 * T[:5000] + a0))
                              + np.exp(1j * (2 * np.pi * -77.3 * T[:5000] + b0)))
    assert np.allclose(y, ref.real) and np.allclose(z, ref.imag)
    assert np.allclose(LP.deflection_dirs(y, z), D[:5000])
    # another seed starts the prisms elsewhere; stated phases override the seed
    other, _ = LP.pattern_directions(g, 0.0, 0.01, seed=99)
    assert not np.allclose(other, D[:1000])
    fixed = LP.with_pattern(g, dict(LP.raw_pattern(g), phase_deg=[0.0, 0.0]))
    first = LP.pattern_directions(fixed, 0.0, 1e-5)[0][0]
    assert np.allclose(first, [math.cos(math.radians(35.0)), math.sin(math.radians(35.0)), 0.0])
    # it never repeats: each frame adds field
    cov = LP.fov_coverage(g, (1, 2, 5, 10), 0.2)
    shares = [c['share'] for c in cov]
    assert shares == sorted(shares) and shares[0] == pytest.approx(0.072, abs=0.01)
    assert shares[-1] == pytest.approx(0.547, abs=0.02) and cov[-1]['seconds'] == pytest.approx(1.0)
    # unequal prisms leave a hole in the middle
    hole = LP.with_pattern(g, dict(LP.raw_pattern(g), deflection_deg=[25.0, 10.0]))
    th = np.degrees(np.arccos(LP.pattern_directions(hole, 0.0, 0.5)[0][:, 0]))
    assert th.min() >= 15.0 - 1e-9 and th.max() <= 35.0 + 1e-9


def test_a_raster_draws_its_lines():
    g = _gen('generic_raster120x25')
    p = LP.pattern_of(g)
    D, T = LP.pattern_directions(g, 0.0, 0.1)
    L = LP.raster_layout(g, p)
    assert L['per_line'] == 600 and len(T) == 100 * 600 and L['line_step_deg'] == pytest.approx(0.25)
    az = np.degrees(np.arctan2(D[:, 1], D[:, 0])).reshape(100, 600)
    el = np.degrees(np.arcsin(D[:, 2])).reshape(100, 600)
    assert np.allclose(el, el[:, :1]) and np.all(np.diff(el[:, 0]) < 0)             # lines, top to bottom
    assert np.all(np.diff(az[0]) > 0) and np.all(np.diff(az[1]) < 0)                # zig-zag
    assert abs(az).max() < 60.0 and el.max() < 12.5 and el.min() > -12.5
    assert np.all(np.diff(T) > 0) and T.max() < 0.1
    # the second of two interlaced frames falls between the first one's lines; the third on the first's
    e2 = np.degrees(np.arcsin(LP.pattern_directions(g, 0.1, 0.2)[0][:, 2])).reshape(100, 600)[:, 0]
    e3 = np.degrees(np.arcsin(LP.pattern_directions(g, 0.2, 0.3)[0][:, 2])).reshape(100, 600)[:, 0]
    assert np.allclose(e2 - el[:, 0], -0.125) and np.allclose(e3, el[:, 0])
    cov = [c['share'] for c in LP.fov_coverage(g, (1, 2, 5), 0.2)]
    assert cov[0] < cov[1] == cov[2] == pytest.approx(1.0)
    # one way; a sinusoidal sweep is dense at both ends; a flash unit fires a frame at once
    one = LP.with_pattern(g, dict(LP.raw_pattern(g), bidirectional=False))
    a1 = np.degrees(np.arctan2(*LP.pattern_directions(one, 0.0, 0.1)[0][:, [1, 0]].T)).reshape(100, 600)
    assert np.all(np.diff(a1[1]) > 0)
    sine = LP.with_pattern(g, dict(LP.raw_pattern(g), sine=True))
    a2 = np.degrees(np.arctan2(*LP.pattern_directions(sine, 0.0, 0.1)[0][:, [1, 0]].T)).reshape(100, 600)[0]
    assert (np.abs(a2) > 50).sum() > 2.5 * (np.abs(a2) < 10).sum()
    flash = LP.with_pattern(g, dict(LP.raw_pattern(g), flash=True))
    assert set(np.round(LP.pattern_directions(flash, 0.0, 0.25)[1], 9)) == {0.0, 0.1, 0.2}
    duty = LP.with_pattern(g, dict(LP.raw_pattern(g), duty=0.5))
    assert LP.raster_layout(duty, LP.pattern_of(duty))['per_line'] == 300


# ============================================================================ counting
def test_points_on_a_target_of_a_ring_lidar_are_the_beams_that_meet_it():
    m = _model('velodyne_vlp16')                                    # rings 2° apart at ±1°, ±3° …, 0.2° of azimuth
    # 0.5 m wide at 10 m: 2.86° of azimuth: 14 or 15 columns; 1.7 m tall: ±4.86°: the four rings at ±1° and ±3°
    n = LP.points_on_target(m, 10.0, 12.0, 0.5, 1.7)
    assert n in (4 * 14, 4 * 15)
    assert LP.points_on_target(m, 10.0, 12.0, 0.5, 1.7, integration_s=0.3) == 3 * n          # it repeats
    assert LP.points_on_target(m, 10.0, 12.0, 0.5, 0.3) == 0                                 # between two rings
    assert LP.points_on_target(m, 10.0, 12.0, 0.5, 1.7, elevation_deg=30.0) == 0             # above the field
    c, ew, eh = LP.facing_rect(10.0, 90.0)
    assert np.allclose(c, [0, 10, 0]) and np.allclose(ew, [-1, 0, 0]) and np.allclose(eh, [0, 0, 1])
    D = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.02, 1.0, 0.0], [0.03, 1.0, 0.0], [0.0, 1.0, 0.09]])
    D /= np.linalg.norm(D, axis=1)[:, None]
    assert LP.on_rect(D, c, ew, eh, 0.5, 1.7).tolist() == [True, False, True, False, False]


def test_points_against_integration_time(rig):
    p, _ = rig
    lid = next(s for s in p.variant.sensors if s.kind == 'lidar')
    rect, az, el = LP.ground_target(lid, 25.0, 0.0, 0.5, 1.7)
    assert az == pytest.approx(0.0) and el == pytest.approx(math.degrees(math.atan2(0.85 - lid.z, 25.0)))
    assert np.allclose(rect[0], [25.0, 0.0, 0.85 - lid.z]) and rect[3:] == (0.5, 1.7)
    os1 = _model('ouster_os1_128')
    rows = LP.points_vs_time(os1, rect, (0.1, 0.2, 1.0), 5)
    assert [r['integration_s'] for r in rows] == [0.1, 0.2, 1.0]
    assert rows[0]['min'] == rows[0]['max'] == rows[0]['median'] == 36         # a whole frame: every start the same
    assert rows[1]['median'] == 72 and rows[2]['median'] == 360
    half = LP.points_vs_time(os1, rect, (0.05,), 5)[0]                          # half a turn may miss it
    assert half['min'] == 0 and half['max'] == 36
    assert LP.time_to_points(os1, rect, 8) < 0.1 and LP.time_to_points(os1, rect, 100) == pytest.approx(0.25, abs=0.06)
    assert LP.time_to_points(os1, rect, 1e6) is None and LP.time_to_points(os1, rect, 0) == 0.0
    # a rosette: the count grows with time, and differs from start to start
    ros = _gen('generic_rosette70')
    rows = LP.points_vs_time(ros, rect, (0.05, 0.1, 0.5, 1.0), 5)
    med = [r['median'] for r in rows]
    assert med == sorted(med) and rows[1]['min'] < rows[1]['max']
    assert all(r['min'] <= r['median'] <= r['max'] for r in rows)
    assert med[3] == pytest.approx(10 * med[1], rel=0.1)                         # the long run is linear in time
    st = LP.start_times(ros, 5)
    assert st[0] == 0.0 and len(st) == 5 and np.array_equal(st, LP.start_times(ros, 5)) and np.all(np.diff(st) > 0)


def test_vertical_gaps():
    m = _gen('generic_rings32_dense')
    g = LP.vertical_gap(m, 50.0, bearing_deg=40.0)
    gaps = np.diff(m.elevations())
    assert g['lines'] == 32 and g['max_deg'] == pytest.approx(gaps.max()) and g['median_deg'] == pytest.approx(0.4)
    assert g['max_m'] == pytest.approx(50.0 * math.radians(gaps.max())) and g['integration_s'] == 0.1
    assert LP.ring_gaps(m, 50.0)['max_m'] == pytest.approx(g['max_m'])
    assert LP.ring_gaps(S.SensorModel('one', channels=1), 10.0)['max_deg'] is None
    ras = _gen('generic_raster120x25')
    assert LP.vertical_gap(ras, 50.0)['max_deg'] == pytest.approx(0.25)
    assert LP.vertical_gap(ras, 50.0, integration_s=0.2)['max_deg'] == pytest.approx(0.125)     # two interlaced frames
    ros = _gen('generic_rosette70')
    a, b = LP.vertical_gap(ros, 50.0), LP.vertical_gap(ros, 50.0, integration_s=1.0)
    assert a['max_deg'] > 5.0 > b['max_deg'] and b['lines'] > 5 * a['lines']       # the holes close with time
    assert LP.vertical_gap(ros, 50.0, bearing_deg=80.0)['lines'] == 0              # outside the field: no lines


def test_field_coverage_of_rings_is_the_same_every_frame():
    m = _model('velodyne_vlp16')
    cov = LP.fov_coverage(m, (1, 3, 10), 0.2)
    assert [c['frames'] for c in cov] == [1, 3, 10] and len({c['share'] for c in cov}) == 1
    # 16 rings in a 30.2° band of 0.2° cells, every azimuth cell hit: 16 of 151 rows (the columns sit on the cells'
    # edges, so rounding puts a column or two in its neighbour's cell)
    assert cov[0]['share'] == pytest.approx(16 / 151, abs=5e-4)
    cells = LP.field_cells(m, 0.2)
    assert cells['n'] == (1800, 151) and not cells['plane']
    assert LP.cell_index(cells, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])).tolist()[1] == -1
    disc = LP.field_cells(_gen('generic_rosette70'), 0.5)
    assert disc['plane'] and disc['inside'].sum() == pytest.approx(math.pi * 70 ** 2, rel=0.01)


# ============================================================================ the long-run density
def test_the_long_run_density_is_what_the_generator_puts_down():
    ros, ras = _gen('generic_rosette70'), _gen('generic_raster120x25')
    for m, T, cases in ((ros, 6.0, ((0.0, 0.0, 25.0), (12.0, 6.0, 20.0), (-25.0, -10.0, 30.0))),
                        (ras, 1.0, ((0.0, 0.0, 12.0), (-40.0, 5.0, 10.0), (20.0, -8.0, 15.0)))):
        c = LP.counter(m)
        assert c is not None and c.window_s == 0.1
        for az, el, R in cases:
            w, h = 1.8, 1.5
            n = LP.points_on_target(m, R, az, w, h, T, el)
            half = math.degrees(math.atan2(h / 2, R))
            wdeg = math.degrees(2 * math.atan2(w / 2, R)) / math.cos(math.radians(el))
            lines, pts = c.expected(np.array([az]), el - half, el + half, wdeg)
            assert pts[0] * T / c.window_s == pytest.approx(n, rel=0.06), (m.id, az, el)
            assert 0 < lines[0] <= pts[0]
    # outside the field: nothing
    c = LP.counter(ros)
    assert c.expected(np.array([60.0, 0.0]), np.array([-1.0, 40.0]), np.array([1.0, 44.0]), 2.0)[1].tolist() == [0, 0]
    assert c.per_steradian(np.array([60.0]), np.array([0.0]))[0] == 0.0
    cr = LP.counter(ras)
    assert cr.expected(np.array([0.0]), 20.0, 24.0, 2.0)[1][0] == 0.0 and cr.per_steradian(70.0, 0.0) == 0.0
    # the density integrates to the points of a frame (raster: over its box; rosette: over its disc)
    a, e = np.meshgrid(np.linspace(-59.9, 59.9, 600), np.linspace(-12.45, 12.45, 250))
    d_omega = np.radians(119.8 / 599) * np.radians(24.9 / 249) * np.cos(np.radians(e))
    assert (cr.per_steradian(a, e) * d_omega).sum() == pytest.approx(cr.per_frame, rel=0.02)
    assert cr.per_frame == 60_000 and c.per_frame == 10_000
    # the rosette's radius distribution, and the part of a circle inside a box
    assert LP.rosette_radius_cdf(np.array([0.0, 35.0]), 17.5, 17.5).tolist() == [0.0, 1.0]
    assert LP.rosette_radius_cdf(17.5 * math.sqrt(2), 17.5, 17.5) == pytest.approx(0.5)
    assert LP.arc_fraction(1.0, -2, 2, -2, 2) == pytest.approx(1.0) and LP.arc_fraction(1.0, 0, 2, 0, 2) == \
        pytest.approx(0.25)
    assert LP.arc_fraction(1.0, 0.5, 2, -2, 2) == pytest.approx(math.acos(0.5) / math.pi)
    assert LP.arc_fraction(1.0, 2, 3, -1, 1) == 0.0 and LP.arc_fraction(1.0, -2, 2, 0.5, 2) == pytest.approx(1 / 3)
    # the planner's cell: the field's solid angle per point; the default rings keep the caller's figure
    assert LP.cell_sr(_model('ouster_os1_128'), 1.23) == 1.23
    assert LP.cell_sr(ros, 1.23) == pytest.approx(2 * math.pi * (1 - math.cos(math.radians(35.0))) / 10_000)
    assert c.mean_cell_sr() * c.per_frame == pytest.approx(1.136, abs=0.01)


# ============================================================================ generic models
def test_generic_models_are_marked_and_kept_out_of_the_library():
    gs = LP.generic_models()
    assert [g.id for g in gs] == ['generic_rings16', 'generic_rings32_dense', 'generic_rosette70',
                                  'generic_raster120x25']
    lib = {m.id for m in S.builtin_sensor_models()}
    for g in gs:
        assert g.id not in lib and not g.builtin and g.vendor == 'Generic' and g.url == '' and g.is_lidar
        assert 'not a product' in g.note and 'assumed' in g.note
        raw = LP.raw_pattern(g)
        assert raw['generic'] is True and raw['sources']
        assert all(v.startswith('assumed') for v in raw['sources'].values())
        assert LP.pattern_of(g).generic and S.SensorModel.from_dict(g.to_dict()) == g
        assert set(raw) <= set(LP.PATTERN_KEYS), set(raw) - set(LP.PATTERN_KEYS)
    assert [LP.pattern_of(g).kind for g in gs] == ['rings', 'rings', 'rosette', 'raster']
    assert LP.is_default(gs[0]) and not LP.is_default(gs[1])
    assert len(gs[1].beams) == 32 and gs[1].beams == sorted(gs[1].beams) and len(set(gs[1].beams)) == 32
    assert LP.generic_model('nope') is None and LP.generic_model('generic_rings16') is not gs[0]
    doc = LP.library_doc()
    assert [d['id'] for d in doc] == [g.id for g in gs] and json.loads(json.dumps(doc)) == doc
    assert doc[2]['sensor_model']['params'][LP.PATTERN_KEY]['kind'] == 'rosette'
    # the sample project does not hold them
    assert not set(g.id for g in gs) & set(samples.tigor_sample_project().sensor_models)


# ============================================================================ settings
def test_settings_are_tolerant_and_round_trip():
    st = LP.LidarPatternSettings.from_dict({'target_width_m': 1e9, 'ranges_m': [50, 'x', 10, 10, -3],
                                            'frames': [0, 3.7], 'integration_s': 'no', 'starts': 99.9, 'as_model': 7, 'min_points': None,
                                            'coverage_cell_deg': 0})
    assert st.target_width_m == 10.0 and st.ranges_m == (0.5, 10.0, 50.0) and st.frames == (1, 3)
    assert st.integration_s == (0.05, 0.1, 0.2, 0.5, 1.0) and st.starts == 32 and st.as_model == ''
    assert st.min_points == 8.0 and st.coverage_cell_deg == 0.02
    assert LP.LidarPatternSettings.from_dict(json.loads(json.dumps(st.to_dict()))) == st
    assert LP.LidarPatternSettings.from_dict(None) == LP.LidarPatternSettings() == LP.LidarPatternSettings.from_dict(3)
    p = samples.tigor_sample_project()
    assert LP.settings_of(p) == LP.LidarPatternSettings() and p.analysis.lidar_patterns == {}
    p.analysis.lidar_patterns = {'as_model': ' generic_rosette70 ', 'ranges_m': [30]}
    assert LP.settings_of(p).as_model == 'generic_rosette70' and LP.settings_of(p).ranges_m == (30.0,)
    from vantage.core.project import AnalysisSettings
    assert AnalysisSettings.from_dict(json.loads(json.dumps(p.analysis.to_dict()))).lidar_patterns == \
        p.analysis.lidar_patterns


# ============================================================================ the study
def test_the_study_on_the_sample(rig, study):
    p, eng = rig
    r = study
    assert r is not None and r.variant == p.variant.name and len(r.lidars) == 1 and r.findings == [] and r.notes == []
    row = r.lidars[0]
    assert row['tag'] == 'L1' and row['model_id'] == 'ouster_os1_128' and row['pattern']['default']
    assert row['pattern']['kind'] == 'rings' and row['points_per_frame'] == 131072.0
    got = {t['range_m']: t for t in row['targets']}
    assert [got[k]['per_frame']['median'] for k in (10.0, 25.0, 50.0)] == [261, 36, 5]
    assert got[25.0]['lines'] == 12 and got[25.0]['long_run_per_frame'] == pytest.approx(39.1, abs=0.2)
    assert got[100.0]['within_range'] is False and got[50.0]['within_range'] is True
    assert got[25.0]['points'][0] == {'integration_s': 0.05, 'median': 24, 'min': 0, 'max': 36}
    assert [q['median'] for q in got[25.0]['points']] == [24, 36, 72, 180, 360]
    assert got[25.0]['seconds_to_min_points'] < 0.1 < got[50.0]['seconds_to_min_points']
    g = row['vertical_gap']
    assert g['lines'] == 128 and g['max_deg'] == pytest.approx(42.4 / 127, abs=1e-3) and g['max_m'] == \
        pytest.approx(0.291, abs=2e-3)
    assert row['vertical_gap_1s'] is None
    assert [c['share'] for c in row['coverage']['after']] == [pytest.approx(0.342, abs=0.002)] * 4
    assert set(r.clouds[row['uid']]) == {'frame', 'second'} and r.clouds[row['uid']]['frame'].shape[1] == 2
    assert LP._text(r) == '1 lidar: L1 even rings (the default).'
    # no lidar: nothing to report
    q = samples.tigor_sample_project()
    assert LP.lidars_of(q) == [] and LP.run(q).lidars == [] and LP.export_names(q) == [] and LP.issues(q) == []
    assert LP._text(LP.run(q)) == 'No visible lidar in the variant.'


def test_the_lidars_tried_as_another_model(rig, study):
    p, eng = rig
    before = json.dumps(p.to_json()['sensor_models'], sort_keys=True)
    ros = LP.run(p, eng, settings=LP.LidarPatternSettings(as_model='generic_rosette70'))
    row = ros.lidars[0]
    assert row['model_id'] == 'generic_rosette70' and row['pattern']['kind'] == 'rosette' and row['pattern']['generic']
    assert not row['pattern']['repeats'] and 'evaluated as if it were generic_rosette70' in ros.notes[0]
    cov = [c['share'] for c in row['coverage']['after']]
    assert cov == sorted(cov) and cov[0] < 0.1 and cov[-1] > 0.5
    assert row['vertical_gap']['max_deg'] > 5 * row['vertical_gap_1s']['max_deg']
    t25 = next(t for t in row['targets'] if t['range_m'] == 25.0)
    assert t25['per_frame']['min'] < t25['per_frame']['max'] and t25['long_run_per_frame'] > 100
    assert '1 of them never repeats its frame' in LP._text(ros)
    assert json.dumps(p.to_json()['sensor_models'], sort_keys=True) == before        # the project is unchanged
    # a sensor model of the project works too; an unknown id, or a radar's, is refused
    own = LP.run(p, eng, settings=LP.LidarPatternSettings(as_model='velodyne_vlp16'))
    assert own.lidars[0]['model_id'] == 'velodyne_vlp16'
    for bad in ('nope', 'conti_ars408_21'):
        with pytest.raises(KeyError, match='generic_rings16'):
            LP.run(p, eng, settings=LP.LidarPatternSettings(as_model=bad))


def test_findings_issues_and_cache(rig, study):
    p, eng = rig
    # 16 rings 2° apart put 3 points on a pedestrian at 50 m: under the 8 a detector is taken to need
    st = LP.LidarPatternSettings(as_model='generic_rings16', issue_range_m=50.0)
    r = LP.run(p, eng, settings=st)
    assert [f['kind'] for f in r.findings] == ['points_on_target'] and r.findings[0]['severity'] == 'warning'
    msg = r.findings[0]['message']
    assert 'puts a median of 3 points on a 0.5 × 1.7 m target 50 m away in one 100 ms frame' in msg
    assert 'It holds 8 after 0.25 s of integration' in msg and r.findings[0]['uids'] == [r.lidars[0]['uid']]
    off = LP.LidarPatternSettings(as_model='generic_rings16', issue_range_m=33.0)        # no target stands there
    assert LP.run(p, eng, settings=off).findings == []
    # the Issues list reads the cached result of the project's own settings (and only that)
    from vantage.core import rules
    q = copy.deepcopy(p)
    q.analysis.lidar_patterns = st.to_dict()
    LP.clear_cache()
    assert LP.issues(q) == [] and LP.cached(q) is None
    a = LP.run(q, eng)
    got = LP.issues(q)
    assert LP.cached(q) is a and LP.run(q, eng) is a and LP.run(q, eng, use_cache=False) is not a
    assert [i.action for i in got] == ['lidar_patterns'] and got[0].message == msg and got[0].objects == 'L1'
    assert 'lidar_patterns' in rules.ISSUES18
    assert [i for i in rules._round17_issues(q, None) if i.action == 'lidar_patterns']
    k = LP.cache_key(q)
    assert k != LP.cache_key(p) and k != LP.cache_key(q, LP.LidarPatternSettings())
    z = copy.deepcopy(q)
    next(s for s in z.variant.sensors if s.kind == 'lidar').z += 0.2
    assert LP.cache_key(z) != k
    z = copy.deepcopy(q)
    z.sensor_models['ouster_os1_128'].params[LP.PATTERN_KEY] = {'kind': 'raster', 'lines': 64}
    assert LP.cache_key(z) != k
    LP.clear_cache()
    assert LP.run(q, eng, cancel=lambda: True) is None and LP.cached(q) is None


def test_documents_and_files(rig, study, tmp_path):
    p, eng = rig
    doc = LP.to_doc(study, p)
    text = json.dumps(doc)
    assert doc['schema'] == LP.SCHEMA and json.loads(text)['variant'] == p.variant.name
    assert 'NaN' not in text and 'Infinity' not in text
    assert doc['assumptions'] and doc['limits'] and 'rosette' in doc['method'] and len(doc['lidars']) == 1
    assert doc['pattern_keys'] == LP.PATTERN_KEYS and len(doc['generic_models']) == 4
    s = LP.summary(study)
    assert s['text'] == '1 lidar: L1 even rings (the default).' and len(json.dumps(s)) < 12000
    assert s['lines'][0].startswith('L1 Ouster OS1-128 (Rev 7): even rings (the default); points on the target in '
                                    'one 100 ms frame: 261 at 10 m, 36 at 25 m, 5 at 50 m; largest vertical gap '
                                    '0.33° (0.29 m) at 50 m; field covered 34 % after 1 frame, 34 % after 10')
    assert json.loads(json.dumps(s)) == s
    paths = LP.export(study, p, str(tmp_path / 'out'))
    assert [os.path.basename(x) for x in paths] == list(LP.FILE_NAMES) == LP.export_names(p)
    rows = (tmp_path / 'out' / LP.FILE_NAMES[1]).read_text('utf-8').splitlines()
    assert rows[0].split(',') == list(LP.COLUMNS) and len(rows) == 1 + 4 * 5
    cov = (tmp_path / 'out' / LP.FILE_NAMES[2]).read_text('utf-8').splitlines()
    assert cov[0].startswith('lidar,model,pattern,frames,seconds,share_of_field') and len(cov) == 5
    png = (tmp_path / 'out' / LP.FILE_NAMES[3]).read_bytes()
    assert png[:8] == b'\x89PNG\r\n\x1a\n' and len(png) > 1500
    prev = LP.export_preview(LP.files(study, p))
    assert 'L1 Ouster OS1-128' in prev and prev.splitlines()[0] == s['text']


# ============================================================================ nothing existing changes
def test_the_samples_lidar_figures_are_byte_for_byte_what_they_were(rig, monkeypatch):
    """Lidar and radar coverage, its camera–lidar fusion and the calibration planner's point estimate on the sample's
    data rig, with the pattern hooks in place and with them taken out again: the same bytes."""
    from vantage.core import lidar_calib as LC
    from vantage.core import sensor_coverage as SC
    p, eng = rig
    lid = next(s for s in p.variant.sensors if s.kind == 'lidar')
    assert SC.lidar_view(p, lid).pattern is None                       # the default rings: the hook does nothing

    def figures():
        cr = SC.run(p, eng)
        doc = {'doc': SC.to_doc(cr, p), 'summary': SC.summary(cr), 'fusion': SC.camera_fusion(p, eng)}
        cen = np.array([[6.0, 0.5, 1.0], [12.0, -2.0, 1.2]])
        info = LC.plane_information(cen, np.tile(np.eye(3), (2, 1, 1)), np.array([1.5, 0.0, 1.9]), 1.0, 0.8,
                                    p.sensor_model_for(lid), 0.02)
        return (json.dumps(doc, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)),
                json.dumps(np.asarray(info).tolist()))
    with_hooks = figures()
    monkeypatch.setattr(LP, 'counter', lambda model: None)             # as the code was before the hooks
    monkeypatch.setattr(LP, 'cell_sr', lambda model, default: default)
    without = figures()
    assert with_hooks == without and len(with_hooks[0]) > 100_000
    # a few of the figures themselves, so that a change of both at once would show too
    s = json.loads(with_hooks[0])['summary']['lidars'][0]
    assert s['points_on_car_ahead'] == {'25 m': 129.0, '50 m': 29.3, '100 m': 0.0} and s['nearest_ring_m'] == 4.05


def test_coverage_and_the_planner_count_a_pattern_lidar_by_its_pattern(rig):
    from vantage.core import lidar_calib as LC
    from vantage.core import sensor_coverage as SC
    p, eng = rig
    G = np.array([[10.0, 0.0], [25.0, 0.0], [50.0, 0.0], [25.0, 14.0], [-20.0, 0.0]])
    q = _with_model(p, _gen('generic_rosette70'))
    lid = next(s for s in q.variant.sensors if s.kind == 'lidar')
    L = SC.lidar_view(q, lid)
    assert L.pattern is not None
    lines, pts = L.counts(G, 0.0, 1.7, 0.5)
    assert pts[4] == 0.0 and lines[4] == 0.0                           # behind a forward rosette: nothing
    assert pts[1] > 4 * pts[3] > 0                                     # dense at the centre, thin 30° off the axis
    # against counting the generated points of 4 s on the same target
    rect, _, _ = LP.ground_target(lid, 25.0 - lid.x, 0.0, 0.5, 1.7)
    n = len(LP.hit_times(_gen('generic_rosette70'), rect, 0.0, 4.0))
    assert pts[1] * 40 == pytest.approx(n, rel=0.05)
    dens = SC._lidar_density(L, np.array([[25.0, 0.0, 1.0], [25.0, 14.0, 1.0], [-20.0, 0.0, 1.0]]))
    assert dens[0] > dens[1] > 0 and dens[2] == 0.0
    # the whole study runs, and sees nothing behind the car
    s = SC.summary(SC.run(q, eng))
    assert s['sectors']['Car']['rear']['lidar_m'] == 0.0 < s['sectors']['Car']['front']['lidar_m']
    # a raster: even in azimuth, nothing above its field
    q = _with_model(p, _gen('generic_raster120x25'))
    L = SC.lidar_view(q, next(s for s in q.variant.sensors if s.kind == 'lidar'))
    lines, pts = L.counts(G, 0.0, 1.7, 0.5)
    assert pts[1] == pytest.approx(96.5, rel=0.03) and lines[1] == pytest.approx(16.2, rel=0.03) and pts[4] == 0.0
    assert L.counts(np.array([[25.0, 0.0]]), 12.0, 1.7, 0.5)[1][0] == 0.0
    # rings with azimuth offsets are counted as rings
    q = _with_model(p, _gen('generic_rings32_dense'))
    assert SC.lidar_view(q, next(s for s in q.variant.sensors if s.kind == 'lidar')).pattern is None
    # the planner's expected points on a board follow the pattern's points per frame
    facing = np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])        # the board's normal along x
    cen, Rs, at = np.array([[40.0, 0.5, 1.0]]), facing, np.array([1.5, 0.0, 1.9])
    g16, ras = _gen('generic_rings16'), _gen('generic_raster120x25')
    a = LC.plane_information(cen, Rs, at, 1.0, 0.8, g16, 0.02)
    b = LC.plane_information(cen, Rs, at, 1.0, 0.8, ras, 0.02)
    assert np.trace(b[0]) > 2 * np.trace(a[0]) > 0                     # more points on the board, more information


# ============================================================================ validation
def test_the_validation_checks_pass():
    from vantage import validation as V
    from vantage.validation import references as RF, suite as SU
    assert 'lidar_patterns' in V.MODEL_IDS and 'lidar_patterns' not in {m[0] for m in SU.MODULE_MODELS}
    assert len(SU.MODULE_MODELS) == 18 and SU.MODULE_MODELS[0][0] == 'thermal'       # the module models still last
    st = SU.ValidationSettings(models=('lidar_patterns',))
    specs = SU.specs(st)
    assert [s.id for s in specs] == ['lidar_patterns.rings', 'lidar_patterns.rosette_coverage',
                                     'lidar_patterns.points_on_target']
    ctx = SU.Ctx(None, None, None, st)
    try:
        for sp in specs:
            c = SU.run_one(sp, ctx)
            assert c.passed and not c.exception, (c.id, c.error, c.exception)
            assert c.note and all(r in RF.REFERENCES for r in c.refs)
    finally:
        ctx.close()
    assert {m[0]: m[3] for m in SU.MODELS}['lidar_patterns'] == 'lidar-scan-patterns'


# ============================================================================ wiring: registry, batch, export, tool
def test_the_study_is_in_the_registry():
    from vantage.core import studies as ST
    s = ST.get('lidar_patterns')
    assert s is not None and s is ST.get('lidar_scan_patterns') and s.tool == 'get_lidar_scan_patterns'
    assert s.missing() == () and s.slot == 'lidar_patterns' and s.page == 'lidar_patterns' and s.needs == ('engine',)
    assert 'lidar_patterns' not in ST.problems() and not ST.problems().get('')
    assert s.settings(samples.tigor_sample_project()) == LP.LidarPatternSettings()


def test_batch_option(rig, tmp_path, capsys):
    from vantage import batch, batch18
    from vantage.mcp import batchrun
    assert 'lidar_patterns' in batch18.ROUND18_OPTIONS and 'lidar_patterns' in batch.ROUND18_OPTIONS
    assert batch._GOES_WITH[('lidar_patterns_as',)] == ('lidar_patterns',)
    assert '--lidar-patterns' in batchrun.ALLOW and '--lidar-patterns-as' in batchrun.ALLOW
    args = batch.parser().parse_args(['x.vantage', '--lidar-patterns'])
    assert args.lidar_patterns == '-' and args.lidar_patterns_as is None
    with pytest.raises(SystemExit, match='goes with --lidar-patterns'):
        batch._modifiers(batch.parser().parse_args(['x.vantage', '--lidar-patterns-as', 'generic_rings16']))
    p, eng = rig
    helpers = {'out': batch._out, 'stamped': batch._stamped, 'progress': batch._progress_line}
    out = tmp_path / 'lp'
    args = batch.parser().parse_args(['x.vantage', '--lidar-patterns', str(out)])
    assert batch18.run_round18(p, eng, args, helpers) == 0
    assert sorted(os.listdir(out)) == sorted(LP.FILE_NAMES)
    assert json.loads((out / LP.FILE_NAMES[0]).read_text('utf-8'))['lidars'][0]['tag'] == 'L1'
    assert 'lidar scan patterns: 1 lidar: L1 even rings (the default).' in capsys.readouterr().err
    one = tmp_path / 'one.json'
    args = batch.parser().parse_args(['x.vantage', '--lidar-patterns', str(one), '--lidar-patterns-as',
                                      'generic_rosette70'])
    assert batch18.run_round18(p, eng, args, helpers) == 0
    doc = json.loads(one.read_text('utf-8'))
    assert doc['schema'] == LP.SCHEMA and doc['settings']['as_model'] == 'generic_rosette70'
    assert doc['lidars'][0]['pattern']['kind'] == 'rosette'
    # a finding is exit 3; an unknown model and a variant without a lidar exit 2
    q = copy.deepcopy(p)
    q.analysis.lidar_patterns = {'issue_range_m': 50.0}
    args = batch.parser().parse_args(['x.vantage', '--lidar-patterns', '--lidar-patterns-as', 'generic_rings16'])
    assert batch18.run_round18(q, eng, args, helpers) == 3
    args = batch.parser().parse_args(['x.vantage', '--lidar-patterns', '--lidar-patterns-as', 'nope'])
    assert batch18.run_round18(p, eng, args, helpers) == 2
    assert "no lidar model 'nope'" in capsys.readouterr().err
    args = batch.parser().parse_args(['x.vantage', '--lidar-patterns'])
    assert batch18.run_round18(samples.tigor_sample_project(), eng, args, helpers) == 2


def test_export_format(rig, tmp_path):
    from vantage.core import exporters as ex
    p, eng = rig
    res = eng.analyse(p)
    f = ex.format_by_id('lidar_scan_patterns')
    assert f.multi and f.filename(p, p.variant) == [f'lidar_scan_patterns/{n}' for n in LP.FILE_NAMES]
    paths = ex.export(['lidar_scan_patterns'], p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert [os.path.relpath(x, tmp_path).replace(os.sep, '/') for x in paths] == f.filename(p, p.variant)
    rel, text, size = ex.preview('lidar_scan_patterns', p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert rel.endswith('lidar_scan_patterns/lidar_scan_patterns.json') and size > 1000 and '4 files' in text
    # a variant without a lidar exports nothing
    q = samples.tigor_sample_project()
    assert f.filename(q, q.variant) == []


def test_assistant_and_mcp_tool(rig):
    from vantage.assistant import r18_tools, tools as T
    from vantage.mcp import service as SV
    p, eng = rig
    t = T.BY_NAME['get_lidar_scan_patterns']
    assert t in r18_tools.TOOLS_R18 and t.kind == 'compute' and SV.HINTS['get_lidar_scan_patterns'] == 'R'
    assert 'get_lidar_scan_patterns' in SV.BY_NAME
    tc = T.ToolContext(project=p.snapshot(), result=eng.analyse(p), engine=eng)
    out = t.fn(tc)
    assert out['schema'] == LP.SCHEMA and [r['tag'] for r in out['lidars']] == ['L1'] and 'generic_models' not in out
    assert json.loads(json.dumps(out)) == out
    lib = t.fn(tc, lidar='L1', as_model='generic_raster120x25', library=True)
    assert lib['lidars'][0]['pattern']['kind'] == 'raster' and len(lib['generic_models']) == 4 and len(lib['lines']) == 1
    assert t.fn(tc, lidar='nope')['error'].startswith('no visible lidar')
    assert t.fn(tc, as_model='nope')['error'].startswith('no lidar model')
    assert t.fn(tc, variant='nope')['error'].startswith('no variant')
    none = t.fn(tc, variant='4-cam', library=True)                      # a variant without a lidar
    assert none['error'] == 'no visible lidar in the variant' and len(none['generic_models']) == 4
    r18_tools.register(T)                                               # idempotent
    assert [x.name for x in T.TOOLS].count('get_lidar_scan_patterns') == 1


def test_docs_name_the_flags_settings_tool_and_schema():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cli = open(os.path.join(root, 'docs', 'command-line.md'), encoding='utf-8').read()
    for word in ('--lidar-patterns [OUT', '--lidar-patterns-as MODEL_ID', '`get_lidar_scan_patterns`'):
        assert word in cli, word
    fmt = open(os.path.join(root, 'docs', 'project-format.md'), encoding='utf-8').read()
    for k in LP.LidarPatternSettings().to_dict():
        assert f'`{k}`' in fmt, k
    for k in LP.PATTERN_KEYS:
        assert f'`{k}`' in fmt, k
    assert '`scan_pattern`' in fmt and '| `lidar_patterns` |' in fmt
    schema_text = open(os.path.join(root, 'docs', 'project.schema.json'), encoding='utf-8').read()
    schema = json.loads(schema_text)
    assert schema['$defs']['analysis']['properties']['lidar_patterns']['type'] == 'object'
    assert 'scan_pattern' in schema['$defs']['sensor_model']['properties']['params']['description']
    doc = open(os.path.join(root, 'docs', 'lidar-scan-patterns.md'), encoding='utf-8').read()
    for word in ('rosette', 'raster', 'az_offsets_deg', 'assumed', 'generic_rosette70', 'Marshall', 'Limits',
                 LP.SCHEMA, 'byte for byte', 'lidar_patterns.points_on_target', 'check') + tuple(LP.PATTERN_KEYS):
        assert word in doc, word
