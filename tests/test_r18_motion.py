"""Round 18, package E3: the motion-and-shutter study (core/motion_blur.py): the image velocity of the ego motion,
the MTF loss of the blur, the longest exposure and the top speed per camera, the rolling shutter's row times, skew
and lidar projection error; its validation checks and its wiring (batch, export, tool, registry, Issues, docs)."""
import copy
import dataclasses
import json
import math
import os

import numpy as np
import pytest

from vantage.core import motion_blur as MB
from vantage.core import resolution as RS
from vantage.core import samples
from vantage.core.analysis import Engine, camera_frames
from vantage.core.lens import Intrinsics, resolve
from vantage.core.project import Camera


@pytest.fixture(scope='module')
def sample():
    p = samples.tigor_sample_project()
    eng = Engine()
    return p, eng, eng.analyse(p)


@pytest.fixture(scope='module')
def study(sample):
    p, eng, res = sample
    MB.clear_cache()
    return MB.run(p, eng, res=res)


def _pinhole(f_mm=4.0, pm=0.003):
    return Intrinsics(width=1920, height=1536, pixel_mm=pm, f_mm=f_mm, projection='rectilinear', kb=(0, 0, 0, 0),
                      cx=960.0, cy=768.0, max_theta=math.radians(89.0), focus_near=0.0, focus_far=math.inf)


def _cam(x=0.0, y=0.0, z=1.2, yaw=0.0, pitch=0.0):
    c = Camera(tag='T', x=x, y=y, z=z, yaw=yaw, pitch=pitch, roll=0.0)
    return c, camera_frames(c)[1]


# ============================================================================ settings
def test_settings_are_tolerant_and_round_trip():
    st = MB.MotionSettings.from_dict({'speed_kmh': 1e9, 'yaw_rate_deg_s': 'x', 'exposure_ms': -3, 'timestamp': 'start',
                                      'exposure_scene': 'nope', 'vibration_from_study': 'yes', 'keep_pct': 0,
                                      'target_speed_kmh': float('nan')})
    assert st.speed_kmh == 300.0 and st.yaw_rate_deg_s == 0.0 and st.exposure_ms == 0.0 and st.timestamp == 'start'
    assert st.exposure_scene == '' and st.vibration_from_study is False and st.keep_pct == 1.0
    assert st.target_speed_kmh == 5.0
    assert MB.MotionSettings.from_dict(st.to_dict()) == st
    assert MB.MotionSettings.from_dict(None) == MB.MotionSettings() == MB.MotionSettings.from_dict([1])
    assert MB.MotionSettings(speed_kmh=36.0).speed_mps == pytest.approx(10.0)
    assert MB.MotionSettings(yaw_rate_deg_s=180.0).yaw_rate == pytest.approx(math.pi)
    p = samples.tigor_sample_project()
    assert MB.settings_of(p) == MB.MotionSettings() and p.analysis.motion == {}
    p.analysis.motion = {'speed_kmh': 30, 'exposure_scene': 'night'}
    assert MB.settings_of(p).speed_kmh == 30.0 and MB.settings_of(p).exposure_scene == 'night'
    from vantage.core.project import AnalysisSettings
    assert AnalysisSettings.from_dict(json.loads(json.dumps(p.analysis.to_dict()))).motion == p.analysis.motion
    from vantage.core import isp_photometrics as ISP
    assert set(MB.SCENES) == set(ISP.SCENARIO_LABEL) - {'campaign'}       # the scenes the metering study settles


# ============================================================================ the motion field
def test_a_forward_pinhole_camera_follows_the_closed_form():
    it = _pinhole()
    f = it.f_mm / it.pixel_mm
    h, pitch, V = 1.3, 10.0, 20.0
    cam, W2O = _cam(z=h, pitch=pitch)
    x = np.geomspace(3.0, 60.0, 25)
    for y in (0.0, -2.0, 3.5):
        G = np.c_[x, np.full_like(x, y), np.zeros_like(x)]
        flow = MB.image_flow(it, W2O, cam.pos(), G, MB.ego_point_velocity(G, V))
        Zc = x * math.cos(math.radians(pitch)) + h * math.sin(math.radians(pitch))
        assert np.allclose(flow[:, 0], -f * V * y * math.cos(math.radians(pitch)) / Zc ** 2, rtol=1e-10, atol=1e-9)
        assert np.allclose(flow[:, 1], f * V * h / Zc ** 2, rtol=1e-10)         # the road streams down the image
    # twice the speed, twice the flow; a point twice as far (level camera, straight ahead) a quarter
    cam, W2O = _cam(z=h)
    G = np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    a = MB.image_flow(it, W2O, cam.pos(), G, MB.ego_point_velocity(G, 10.0))
    b = MB.image_flow(it, W2O, cam.pos(), G, MB.ego_point_velocity(G, 20.0))
    assert np.allclose(b, 2 * a) and a[0, 1] == pytest.approx(4 * a[1, 1])


def test_turning_left_moves_the_image_right_whatever_the_depth():
    it = _pinhole()
    f = it.f_mm / it.pixel_mm
    cam, W2O = _cam(z=1.4)                                           # on the turning axis, level, looking ahead
    w = math.radians(30.0)
    G = np.array([[8.0, 1.0, 1.0], [8.0, -2.0, 2.0], [30.0, 5.0, 0.5]])
    flow = MB.image_flow(it, W2O, cam.pos(), G, MB.ego_point_velocity(G, 0.0, w))
    u, v, _, _ = it.project_dirs((G - cam.pos()) @ W2O.T)
    u, v = u - it.cx, v - it.cy
    assert np.allclose(flow[:, 0], w * (f + u * u / f), rtol=1e-10) and np.all(flow[:, 0] > 0)
    assert np.allclose(flow[:, 1], w * u * v / f, rtol=1e-10, atol=1e-9)
    far = cam.pos() + 5.0 * (G - cam.pos())
    assert np.allclose(MB.image_flow(it, W2O, cam.pos(), far, MB.ego_point_velocity(far, 0.0, w)), flow, rtol=1e-10)
    # the velocity itself: −V·x̂ − ω·ẑ × P
    vel = MB.ego_point_velocity([[2.0, 3.0, 1.0]], 5.0, 0.5)
    assert np.allclose(vel, [[-5.0 + 0.5 * 3.0, -0.5 * 2.0, 0.0]])
    # a camera away from the rear axle is carried sideways by the turn: its flow now depends on the depth
    cam2, W2O2 = _cam(x=3.0, z=1.4)
    near = np.array([[6.0, 0.0, 1.4]])
    f1 = MB.image_flow(it, W2O2, cam2.pos(), near, MB.ego_point_velocity(near, 0.0, w))
    f2 = MB.image_flow(it, W2O2, cam2.pos(), near + [20.0, 0, 0], MB.ego_point_velocity(near + [20.0, 0, 0], 0.0, w))
    assert f1[0, 0] == pytest.approx(w * f * 6.0 / 3.0) and f2[0, 0] == pytest.approx(w * f * 26.0 / 23.0)


def test_the_flow_is_the_derivative_of_the_fisheye_projection(sample):
    p, _, _ = sample
    V, w, dt = 12.0, math.radians(15.0), 1e-5

    def moved(G, t):
        c, s = math.cos(w * t), math.sin(w * t)
        q = G - np.array([V * t, 0.0, 0.0])
        return np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1], q[:, 2]], 1)
    rng = np.random.default_rng(5)
    for cam in p.variant.cameras[:3]:
        it = resolve(p.module_for(cam), p.lens_for(cam))
        assert it.projection != 'rectilinear'
        _, W2O = camera_frames(cam)
        C = cam.pos()
        r, a = rng.uniform(0.6, 6.0, 200), rng.uniform(-math.pi, math.pi, 200)
        G = np.c_[C[0] + r * np.cos(a), C[1] + r * np.sin(a), rng.uniform(0.0, 1.0, 200)]
        _, _, th, ok = it.project_dirs((G - C) @ W2O.T)
        G = G[ok & (th < it.max_theta - 0.05)]
        assert len(G) > 20
        got = MB.image_flow(it, W2O, C, G, MB.ego_point_velocity(G, V, w))
        ua, va, _, _ = it.project_dirs((moved(G, dt) - C) @ W2O.T)
        ub, vb, _, _ = it.project_dirs((moved(G, -dt) - C) @ W2O.T)
        ref = np.stack([ua - ub, va - vb], 1) / (2 * dt)
        assert np.abs(got - ref).max() < 1e-5 * np.linalg.norm(ref, axis=1).max()


def test_vibration_and_crossing_terms():
    it = _pinhole()
    f = it.f_mm / it.pixel_mm
    cam, W2O = _cam(z=1.0)
    on_axis = np.array([[7.0, 0.0, 1.0]])
    assert MB.vibration_flow(it, W2O, cam.pos(), on_axis)[0] == pytest.approx(f)    # px/s per rad/s: the focal length
    off = np.array([[7.0, 3.0, 1.0]])
    assert MB.vibration_flow(it, W2O, cam.pos(), off)[0] > f                            # a pinhole stretches off axis
    t = MB.crossing_tangent(cam.pos(), np.array([[5.0, 0.0, 0.5], [0.0, 4.0, 0.5], [0.0, 0.0, 0.5]]))
    assert np.allclose(t, [[0, 1, 0], [-1, 0, 0], [0, 1, 0]])       # across the line of sight (defined under the lens)
    a, b = np.array([[3.0, 4.0]]), np.array([[-3.0, -4.0]])
    assert MB.worst_sum(a, b)[0] == pytest.approx(10.0) and MB.worst_sum(a, np.array([[4.0, -3.0]]))[0] == \
        pytest.approx(math.sqrt(50.0))


# ============================================================================ rolling shutter
def test_row_times():
    assert MB.line_time_s(0.02, 1000) == pytest.approx(2e-5) and MB.row_reference(1001) == 500.0
    assert MB.row_reference(1001, 'start') == 0.0
    t = MB.row_time([0, 500, 1000], 0.02, 1001)
    assert t[1] == 0.0 and t[2] == -t[0] == pytest.approx(0.02 * 500 / 1001)
    assert np.all(MB.row_time([0, 500], 0.0, 1001) == 0)                                # a global shutter
    assert MB.row_time(1000, 0.02, 1001, 'start') == pytest.approx(0.02 * 1000 / 1001)


def test_skew_of_a_fronto_parallel_pole_is_the_closed_form():
    it = _pinhole()
    f = it.f_mm / it.pixel_mm
    cam, W2O = _cam(x=1.0, y=0.5, z=1.0, yaw=90.0)                   # looking left, the car drives along +x
    Z, H, V, T = 8.0, 1.6, 15.0, 0.025
    foot = np.array([[1.0, 0.5 + Z, 0.2]])
    head = foot + [0.0, 0.0, H]
    out = MB.rolling_skew(it, W2O, cam.pos(), foot, head, MB.ego_point_velocity(foot, V), T)
    tau = T / it.height
    assert abs(out['rows'][0]) == pytest.approx(f * H / Z) and out['inside'][0]
    assert abs(out['dt_s'][0]) == pytest.approx(f * H / Z * tau)
    assert out['skew_px'][0] == pytest.approx(f * V / Z * f * H / Z * tau, rel=1e-9)
    assert abs(out['stretch_px'][0]) < 1e-9
    # no readout, no skew; the time between the ends never exceeds the readout
    assert MB.rolling_skew(it, W2O, cam.pos(), foot, head, MB.ego_point_velocity(foot, V), 0.0)['skew_px'][0] == 0.0
    near = np.array([[1.0, 0.9, 0.0]])
    o = MB.rolling_skew(it, W2O, cam.pos(), near, near + [0, 0, 3.0], MB.ego_point_velocity(near, 60.0), T)
    assert abs(o['dt_s'][0]) <= T + 1e-12


def test_an_object_the_image_cuts_off_is_taken_as_far_as_it_is_seen():
    it = _pinhole()
    cam, W2O = _cam(z=1.0, pitch=20.0)                              # looking down: a near pole leaves the top
    foot = np.array([[3.0, 0.0, 0.0], [12.0, 0.0, 0.0], [-5.0, 0.0, 0.0]])
    h = MB.visible_top(it, W2O, cam.pos(), foot, 2.0)
    top = math.atan(768.0 / (it.f_mm / it.pixel_mm)) - math.radians(20.0)       # the image ends about 10° up
    assert h[0] == pytest.approx(1.0 + 3.0 * math.tan(top), abs=2e-3)
    assert h[1] == 2.0 and h[2] == 0.0                               # whole; behind the camera
    _, _, _, ok = it.project_dirs((foot[:1] + [0, 0, h[0] - 0.01] - cam.pos()) @ W2O.T)
    _, _, _, out = it.project_dirs((foot[:1] + [0, 0, h[0] + 0.01] - cam.pos()) @ W2O.T)
    assert ok[0] and not out[0]


def test_lidar_projection_error():
    it = _pinhole()
    cam, W2O = _cam(z=1.5, yaw=90.0)                                 # looking sideways: the scene streams across
    V, T, R = 20.0, 0.02, 30.0
    e = MB.lidar_projection_error(it, W2O, cam.pos(), R, V, 0.0, T)
    assert 0.8 * V * T / 2 * 100 < e['cm'] <= V * T / 2 * 100 + 1e-9       # the car moves V·T/2 between the middle
    assert e['px'] > 0 and abs(e['dt_ms']) == pytest.approx(T / 2 * 1000, rel=0.02)     # row and the last
    assert e['row'] in (0.5, it.height - 0.5)
    g = MB.lidar_projection_error(it, W2O, cam.pos(), R, V, 0.0, 0.0)
    assert g['px'] == 0.0 and g['cm'] == 0.0                         # a global shutter
    s = MB.lidar_projection_error(it, W2O, cam.pos(), R, V, 0.0, T, 'start')
    assert s['px'] == pytest.approx(2 * e['px'], rel=0.02)           # stamped at the first row: twice as far off
    assert MB.lidar_projection_error(it, W2O, cam.pos(), R, 2 * V, 0.0, T)['px'] == pytest.approx(2 * e['px'])
    # a yaw rate moves a far point with the range: the error in centimetres grows with it, the pixels do not
    a = MB.lidar_projection_error(it, W2O, cam.pos(), 30.0, 0.0, math.radians(20), T)
    b = MB.lidar_projection_error(it, W2O, cam.pos(), 60.0, 0.0, math.radians(20), T)
    assert b['cm'] == pytest.approx(2 * a['cm'], rel=0.05) and b['px'] == pytest.approx(a['px'], rel=0.05)


# ============================================================================ the MTF loss
def test_the_blur_table_follows_the_system_mtf(sample):
    p, _, _ = sample
    cam = p.variant.cameras[0]
    op = RS.optics_of(p.module_for(cam), p.lens_for(cam), RS.ResolutionSettings())
    fac = MB.MotionFactor(op, 0.5, 0.05, 30.0)
    d = np.full(6, 2.0)
    s = np.array([0.0, 0.3, 1.0, 3.0, 10.0, 100.0])
    r = fac.ratio(s, d)
    assert r[0] == 1.0 and np.all(np.diff(r) < 0) and np.all(r > 0)
    for k, sm in enumerate(s[1:], 1):                                # against a direct solve with the smear
        o = dataclasses.replace(op, smear_mm=sm * op.pixel_mm)
        ref = float(RS.factor_of(o.frequency_at(0.5, 2.0), op.nyquist)) / float(
            RS.factor_of(op.frequency_at(0.5, 2.0), op.nyquist))
        assert r[k] == pytest.approx(ref, rel=5e-3)
    # a long smear alone: MTF50 at 0.6034/s cycles per pixel
    still = float(RS.factor_of(op.frequency_at(0.5, 2.0), op.nyquist))
    assert r[-1] * still * 0.5 == pytest.approx(MB.box_mtf50_px() / 100.0, rel=5e-3)
    assert abs(np.sinc(MB.box_mtf50_px()) - 0.5) < 1e-5
    # the inverse: the largest smear for a share
    back = fac.smear_for(r[1:], d[1:])
    assert np.allclose(back, s[1:], rtol=1e-6)
    assert fac.smear_for(np.array([1.2]), np.array([2.0]))[0] == 0.0                       # more than still: none
    assert fac.smear_for(np.array([1e-9]), np.array([2.0]))[0] == MB.SMEAR_PX[-1]          # nothing asked: any
    # a lens without a focus range has no distance axis
    q = dataclasses.replace(op, focus_m=None)
    f2 = MB.MotionFactor(q, 0.5)
    assert f2.dd is None and f2.ratio(np.array([0.0, 2.0]))[0] == 1.0 and f2.ratio(np.array([2.0]))[0] < 1.0


# ============================================================================ inputs: datasheet or assumed
def test_inputs_say_where_they_come_from(sample):
    p, eng, _ = sample
    v = p.variant
    st = MB.MotionSettings()
    inp = MB.camera_inputs(p, v, st, eng)
    one = inp[v.cameras[0].uid]
    assert one['shutter'] == 'rolling' and one['shutter_status'] == 'datasheet (the module)'
    assert one['readout_ms'] == 20.0 and one['readout_status'].startswith('assumed: the Sync and timing')
    assert one['exposure_ms'] == 2.0 and one['exposure_status'].startswith('assumed: the Sync and timing')
    assert one['vibration_deg_s'] == 0.0 and one['vibration_status'] == 'none'
    assert one['frame_period_ms'] == pytest.approx(1000.0 / 30.0) and inp['_notes'] == []
    # the Sync and timing study's settings are the project's exposure and readout
    q = copy.deepcopy(p)
    q.analysis.timing = {'exposure_ms': 5.0, 'readout_ms': 12.0}
    one = MB.camera_inputs(q, q.variant, st, eng)[q.variant.cameras[0].uid]
    assert (one['exposure_ms'], one['readout_ms']) == (5.0, 12.0)
    # this study's own settings win, and say so
    own = MB.MotionSettings(exposure_ms=0.7, readout_ms=9.0, vibration_deg_s=3.0)
    one = MB.camera_inputs(q, q.variant, own, eng)[q.variant.cameras[0].uid]
    assert (one['exposure_ms'], one['readout_ms'], one['vibration_deg_s']) == (0.7, 9.0, 3.0)
    assert one['exposure_status'] == one['readout_status'] == one['vibration_status'] == 'set in the study\'s settings'
    # a module's own readout figure, a global shutter, a module that states no shutter, a readout past the frame
    cam = q.variant.cameras[0]
    m = q.module_for(cam)
    m.modality_params = {'readout_ms': 16.5}
    one = MB.camera_inputs(q, q.variant, st, eng)[cam.uid]
    assert one['readout_ms'] == 16.5 and 'modality_params.readout_ms' in one['readout_status']
    m.modality_params = {'readout_ms': 'junk'}
    assert MB.camera_inputs(q, q.variant, st, eng)[cam.uid]['readout_ms'] == 12.0
    m.shutter = 'global'
    one = MB.camera_inputs(q, q.variant, own, eng)[cam.uid]
    assert one['readout_ms'] == 0.0 and one['readout_status'].startswith('global shutter')
    m.shutter = ''
    one = MB.camera_inputs(q, q.variant, st, eng)[cam.uid]
    assert one['shutter'] == 'rolling' and one['shutter_status'].startswith('assumed')
    q.analysis.timing = {'readout_ms': 80.0}
    one = MB.camera_inputs(q, q.variant, st, eng)[cam.uid]
    assert one['readout_ms'] == pytest.approx(1000.0 / 30.0) and 'cut to the frame period' in one['readout_status']
    # hidden cameras are left out
    cam.visible = False
    assert cam.uid not in MB.camera_inputs(q, q.variant, st, eng)


def test_vibration_from_the_thermal_and_vibration_study(sample):
    p, eng, res = sample
    st = MB.MotionSettings(vibration_from_study=True, speed_kmh=0.0, target_speed_kmh=0.0)
    inp = MB.camera_inputs(p, p.variant, st, eng)
    from vantage.core import thermo_vib as TV
    tv = TV.run(p, eng, events=False)
    for d in tv.devices:
        if d['kind'] != 'camera':
            continue
        got = inp[d['uid']]
        assert 'Thermal and vibration study' in got['vibration_status']
        # the rate across the optical axis is never more than the study's rate about all three axes
        assert 0 < got['vibration_deg_s'] <= d['vib']['rate_deg_s_rms'] * (1 + 1e-9)
    r = MB.run(p, eng, res=res, settings=st)
    # standing still, the only blur is the vibration's: a fraction of a pixel on the sample at 2 ms
    assert 0 < r.metrics['max_blur'] < 0.5 and r.metrics['moving_ok_pct'] > 90.0
    fixed = MB.run(p, eng, res=res, settings=MB.MotionSettings(vibration_deg_s=200.0, speed_kmh=0.0))
    assert fixed.metrics['median_blur'] > 3.0 and fixed.cams[0]['top_speed_kmh'] == 0.0
    assert 'vibration alone' in fixed.cams[0]['top_speed_note']


@pytest.mark.slow
def test_the_exposure_of_the_metering_study(sample):
    p, eng, res = sample
    r = MB.run(p, eng, res=res, settings=MB.MotionSettings(exposure_scene='night'))
    ex = [c['inputs']['exposure_ms'] for c in r.cams]
    assert all('metered' in e['status'] and 'night' in e['status'] for e in ex)
    assert all(e['value'] == pytest.approx(1000.0 / 30.0, rel=1e-3) for e in ex)        # the frame period at night
    day = MB.run(p, eng, res=res, settings=MB.MotionSettings(exposure_scene='low_sun'))
    assert all(c['inputs']['exposure_ms']['value'] < 5.0 for c in day.cams)
    assert day.metrics['median_blur'] < r.metrics['median_blur']
    assert MB.cache_key(p, MB.MotionSettings(exposure_scene='night')) != MB.cache_key(p)


# ============================================================================ the study on the sample
def test_the_study_on_the_sample(sample, study):
    p, eng, res = sample
    r = study
    assert r is not None and r.variant == p.variant.name and len(r.cams) == len(res.cams) == 6
    assert r.criterion == 'mtf50' and r.threshold == 3.0 and r.roi.shape == (res.grid.ny, res.grid.nx)
    m = r.metrics
    # the headline: at 50 km/h and 2 ms nothing of a parking camera's ground still reaches 3 px/cm
    assert m['still_ok_pct'] == pytest.approx(92.3, abs=1.5) and m['moving_ok_pct'] == pytest.approx(0.0, abs=0.5)
    assert m['lost_pct'] == pytest.approx(m['still_ok_pct'] - m['moving_ok_pct'], abs=1e-6)
    assert m['median_blur'] == pytest.approx(12.5, abs=0.6) and m['max_blur'] == pytest.approx(44.0, abs=2.0)
    assert m['max_exposure_ms'] == pytest.approx(0.124, abs=0.01) and m['top_speed_kmh'] == pytest.approx(3.1, abs=0.3)
    assert m['worst_lidar_projection_px'] == pytest.approx(7.05, abs=0.3)
    assert m['worst_lidar_projection_cm'] == pytest.approx(13.9, abs=0.3)
    for row in r.cams:
        mp = r.maps[row['uid']]
        ce = res.cams[res.cam_index(row['uid'])]
        seen = np.asarray(ce.vis, bool)
        assert set(mp) == set(MB.MAP_NAMES)
        assert np.all(mp['blur'][seen] > 0) and np.all(mp['blur'][~seen] == 0)
        assert np.all(mp['density'][seen] <= mp['still'][seen] * (1 + 1e-6)) and np.all(mp['density'][seen] > 0)
        assert np.all(mp['still'][seen] <= ce.dens[seen] * (1 + 1e-6))
        assert np.all(np.abs(mp['row_dt_ms'][seen]) <= 10.0 + 1e-6)             # half the 20 ms readout
        i = row['inputs']
        assert i['shutter'] == {'value': 'rolling', 'status': 'datasheet (the module)'}
        assert i['readout_ms']['value'] == 20.0 and i['readout_ms']['status'].startswith('assumed')
        assert i['exposure_ms']['value'] == 2.0 and i['exposure_ms']['status'].startswith('assumed')
        assert i['f_number'] == {'value': 2.0, 'status': 'datasheet'}
        rt = row['row_time']
        assert rt['line_time_us'] == pytest.approx(20000.0 / 1536, rel=1e-4) and rt['timestamp_row'] == 767.5
        assert rt['last_row_ms'] == -rt['first_row_ms'] == pytest.approx(10.0 * 1535 / 1536, abs=1e-3)
        assert 0.1 < row['max_exposure_ms'] < 0.25 and 2.0 < row['top_speed_kmh'] < 6.0
        assert row['roi']['passing_moving_pct'] < 5.0 and row['roi']['blur_px']['median'] > 5.0
        assert row['skew_worst']['range_m'] >= MB.SKEW_MIN_RANGE_M and row['skew_worst']['dt_ms'] <= 20.0 + 1e-6
        assert row['lidar_projection']['range_m'] == 30.0 and 4.0 < row['lidar_projection']['worst_px'] < 8.0
    assert min(r.cams, key=lambda c: c['max_exposure_ms'])['tag'] == 'ML'


def test_standing_still_it_is_the_effective_resolution_study(sample):
    p, eng, res = sample
    rs = RS.run(p, eng, res=res)
    z = MB.run(p, eng, res=res, settings=MB.MotionSettings(speed_kmh=0.0, target_speed_kmh=0.0))
    assert np.allclose(z.best['still'], rs.best['effective'], atol=2e-6)
    assert np.allclose(z.best['density'], rs.best['effective'], atol=2e-6)
    assert z.metrics['moving_ok_pct'] == pytest.approx(rs.metrics['effective_ok_pct'], abs=1e-9)
    assert z.metrics['lost_pct'] == 0.0 and z.metrics['max_blur'] == 0.0 and z.findings == []
    assert z.metrics['max_exposure_ms'] is None and 'unlimited' in z.cams[0]['max_exposure_note']
    assert all(c['roi']['passing_moving_pct'] == 100.0 for c in z.cams)
    # the motion hook of the resolution study itself gives a uniform smear; this study's smear differs per cell
    assert z.cams[0]['top_speed_kmh'] > 0


def test_the_longest_exposure_and_the_top_speed_are_where_the_share_is_kept(sample, study):
    p, eng, res = sample
    for speed in (5.0, 20.0, 50.0):                                  # the exposure limit goes as 1/speed
        r = MB.run(p, eng, res=res, settings=MB.MotionSettings(speed_kmh=speed))
        assert r.metrics['max_exposure_ms'] * speed == pytest.approx(study.metrics['max_exposure_ms'] * 50.0, rel=1e-3)
        assert r.metrics['top_speed_kmh'] == pytest.approx(study.metrics['top_speed_kmh'], abs=0.02)
    tag = 'ML'
    row = next(c for c in study.cams if c['tag'] == tag)
    # at the camera's own limits it keeps the share asked for, and a little beyond them it does not
    at = MB.run(p, eng, res=res, settings=MB.MotionSettings(exposure_ms=row['max_exposure_ms']))
    got = next(c for c in at.cams if c['tag'] == tag)['roi']['passing_moving_pct']
    assert 89.5 <= got <= 91.0
    over = MB.run(p, eng, res=res, settings=MB.MotionSettings(exposure_ms=row['max_exposure_ms'] * 1.2))
    assert next(c for c in over.cams if c['tag'] == tag)['roi']['passing_moving_pct'] < 89.0
    top = MB.run(p, eng, res=res, settings=MB.MotionSettings(speed_kmh=row['top_speed_kmh']))
    assert 89.5 <= next(c for c in top.cams if c['tag'] == tag)['roi']['passing_moving_pct'] <= 91.0
    # a stricter share needs a shorter exposure
    strict = MB.run(p, eng, res=res, settings=MB.MotionSettings(keep_pct=99.0))
    assert next(c for c in strict.cams if c['tag'] == tag)['max_exposure_ms'] < row['max_exposure_ms']
    # nothing below 300 km/h costs the share at a very short exposure
    fast = MB.run(p, eng, res=res, settings=MB.MotionSettings(exposure_ms=0.001))
    assert all(c['top_speed_kmh'] == 300.0 and 'not limited' in c['top_speed_note'] for c in fast.cams)


def test_settings_change_the_numbers_the_way_physics_says(sample, study):
    p, eng, res = sample
    short = MB.run(p, eng, res=res, settings=MB.MotionSettings(exposure_ms=1.0))
    assert short.metrics['median_blur'] == pytest.approx(study.metrics['median_blur'] / 2, rel=1e-4)
    assert short.metrics['worst_skew_px'] == study.metrics['worst_skew_px']             # not the exposure's
    quick = MB.run(p, eng, res=res, settings=MB.MotionSettings(readout_ms=10.0))
    assert quick.metrics['worst_lidar_projection_px'] == pytest.approx(study.metrics['worst_lidar_projection_px'] / 2,
                                                                       abs=0.011)          # (rounded to 0.01 px)
    assert quick.metrics['median_blur'] == pytest.approx(study.metrics['median_blur'], rel=1e-6)    # not the readout's
    turn = MB.run(p, eng, res=res, settings=MB.MotionSettings(speed_kmh=0.0, yaw_rate_deg_s=30.0))
    assert turn.metrics['median_blur'] > 0 and all(c['top_speed_kmh'] is not None for c in turn.cams)
    # a faster crossing target costs the target's density, not the ground's
    slow = MB.run(p, eng, res=res, settings=MB.MotionSettings(speed_kmh=5.0, exposure_ms=0.3, target_speed_kmh=0.0))
    walk = MB.run(p, eng, res=res, settings=MB.MotionSettings(speed_kmh=5.0, exposure_ms=0.3, target_speed_kmh=30.0))
    assert walk.metrics['moving_ok_pct'] == slow.metrics['moving_ok_pct']
    assert walk.metrics['target_ok_pct'] < slow.metrics['target_ok_pct']
    # stamped at the first row, the last row is a whole readout late
    st = MB.run(p, eng, res=res, settings=MB.MotionSettings(timestamp='start'))
    assert st.cams[0]['row_time']['first_row_ms'] == 0.0
    assert st.cams[0]['row_time']['last_row_ms'] == pytest.approx(20.0 * 1535 / 1536, abs=1e-3)
    # a global-shutter module has no skew and no row time
    q = copy.deepcopy(p)
    for mod in q.modules.values():
        mod.shutter = 'global'
    g = MB.run(q, eng, settings=MB.MotionSettings())
    assert g.metrics['worst_skew_px'] == 0.0 and g.metrics['worst_lidar_projection_px'] == 0.0
    assert [f['kind'] for f in g.findings] == ['motion_density']
    assert g.metrics['median_blur'] == pytest.approx(study.metrics['median_blur'], rel=1e-6)


def test_findings_and_issues(sample, study):
    p, eng, res = sample
    assert [f['kind'] for f in study.findings] == ['motion_density', 'rolling_skew']
    dens, skew = study.findings
    assert dens['severity'] == skew['severity'] == 'warning' and dens['camera'] == 'ML' and len(dens['where']) == 2
    assert 'At 50 km/h 92 % of the ROI' in dens['message'] and 'no longer does' in dens['message']
    assert 'ML is the tightest' in dens['message'] and 'up to an exposure of 0.12 ms' in dens['message']
    assert '2 ms exposure (assumed)' in dens['message'] and '-0.00' not in dens['message']
    assert 'rolling shutter (readout 20 ms, assumed)' in skew['message'] and 'limit 2 px' in skew['message']
    assert 'A lidar point 30 m away' in skew['message'] and len(skew['uids']) == 6
    # the Issues list reads the cached result (and only that)
    from vantage.core import rules
    MB.clear_cache()
    assert MB.issues(p) == []
    r = MB.run(p, eng, res=res)
    got = MB.issues(p)
    assert [i.action for i in got] == ['motion', 'motion'] and got[0].message == r.findings[0]['message']
    assert got[0].severity == 'warning' and got[0].uids == r.findings[0]['uids'] and got[0].objects == 'ML'
    assert 'motion_blur' in rules.ISSUES18
    assert len([i for i in rules._round17_issues(p, None) if i.action == 'motion']) == 2
    # thresholds nothing fails: no findings
    calm = MB.MotionSettings(issue_density=0.2, skew_limit_px=1000.0)
    assert MB.run(p, eng, res=res, settings=calm).findings == []
    # a project without visible cameras has none
    q = copy.deepcopy(p)
    for c in q.variant.cameras:
        c.visible = False
    assert MB.issues(q) == [] and MB.export_names(q) == []


def test_the_result_is_cached_on_the_design_and_settings(sample):
    p, eng, res = sample
    MB.clear_cache()
    assert MB.cached(p) is None
    a = MB.run(p, eng, res=res)
    assert MB.run(p, eng, res=res) is a and MB.cached(p) is a and MB.run(p, eng) is a
    assert MB.run(p, eng, res=res, use_cache=False) is not a
    k = MB.cache_key(p)
    assert k == MB.cache_key(p, MB.MotionSettings(), p.variant, res.cell, res.z)
    assert k != MB.cache_key(p, MB.MotionSettings(speed_kmh=30.0))
    assert k != MB.cache_key(p, variant=p.variants[1])
    q = copy.deepcopy(p)
    q.variant.cameras[0].pitch += 1.0
    assert MB.cache_key(q) != k
    q = copy.deepcopy(p)
    q.analysis.timing = {'exposure_ms': 4.0}                        # the studies it reads: Sync and timing …
    assert MB.cache_key(q) != k
    q = copy.deepcopy(p)
    q.analysis.resolution = {'criterion': 'mtf10'}                   # … and the effective-resolution study's optics
    assert MB.cache_key(q) != k
    q = copy.deepcopy(p)
    q.analysis.resolution = {'motion_blur_px': 3.0}                  # that study's own smear is not this one's input
    assert MB.cache_key(q) == k
    q = copy.deepcopy(p)
    q.modules[q.variant.cameras[0].module_id].modality_params = {'readout_ms': 15.0}
    assert MB.cache_key(q) != k
    MB.clear_cache()
    assert MB.run(p, eng, res=res, cancel=lambda: True) is None and MB.cached(p) is None


def test_nothing_the_other_studies_report_changes(sample):
    """The study reads the analysis and the effective-resolution study; it writes to neither."""
    p, eng, res = sample
    before = (res.best.copy(), res.best_dens.copy(), [c.dens.copy() for c in res.cams], copy.deepcopy(res.metrics))
    RS.clear_cache()
    rs0 = json.dumps(RS.to_doc(RS.run(p, eng, res=res), p), sort_keys=True)
    def design(q):
        d = q.to_json()
        d.pop('saved_at', None)
        return json.dumps(d, sort_keys=True, default=str)
    doc0 = design(p)
    MB.clear_cache()
    MB.run(p, eng, res=res, settings=MB.MotionSettings(yaw_rate_deg_s=10.0, vibration_deg_s=5.0))
    assert np.array_equal(res.best, before[0]) and np.array_equal(res.best_dens, before[1])
    assert all(np.array_equal(c.dens, d) for c, d in zip(res.cams, before[2])) and res.metrics == before[3]
    RS.clear_cache()
    rs1 = RS.to_doc(RS.run(p, eng, res=res), p)
    rs1['seconds'] = json.loads(rs0)['seconds']
    assert json.dumps(rs1, sort_keys=True) == rs0
    assert design(p) == doc0


# ============================================================================ documents and files
def test_documents_and_files(sample, study, tmp_path):
    p, eng, res = sample
    doc = MB.to_doc(study, p)
    text = json.dumps(doc)
    assert doc['schema'] == MB.SCHEMA and json.loads(text)['variant'] == p.variant.name
    assert 'NaN' not in text and 'Infinity' not in text
    assert doc['assumptions'] and doc['limits'] and 'Jacobian' in doc['method'] and len(doc['cameras']) == 6
    assert doc['threshold_px_cm'] == 3.0 and doc['units']['blur'] == 'px' and doc['criterion'] == 'mtf50'
    s = MB.summary(study)
    assert s['text'].startswith('At 50 km/h with a 2 ms exposure 0 % of the ROI still reaches 3 px/cm on the ground '
                                '(92 % standing still')
    assert 'keeps its ground up to 0.12 ms at this speed, or up to 3 km/h at this exposure' in s['text']
    assert 'uncompensated lidar point at 30 m lands up to 7 px (14 cm) off' in s['text']
    assert len(json.dumps(s)) < 20000 and [c['tag'] for c in s['cameras']] == [c.tag for c in res.cams]
    assert 'uids' not in s['findings'][0] and json.loads(json.dumps(s)) == s
    paths = MB.export(study, p, str(tmp_path / 'out'))
    assert [os.path.basename(x) for x in paths] == list(MB.FILE_NAMES) == MB.export_names(p)
    cams = (tmp_path / 'out' / MB.FILE_NAMES[1]).read_text('utf-8').splitlines()
    assert cams[0].split(',') == list(MB.CAMERA_COLUMNS) and len(cams) == 7
    cells = (tmp_path / 'out' / MB.FILE_NAMES[2]).read_text('utf-8').splitlines()
    assert len(cells) == 1 + int(study.roi.sum()) and cells[0].startswith('x_m,y_m,analysis_camera,facing_px_cm')
    png = (tmp_path / 'out' / MB.FILE_NAMES[3]).read_bytes()
    assert png[:8] == b'\x89PNG\r\n\x1a\n' and len(png) > 2000
    prev = MB.export_preview(MB.files(study, p))
    assert 'F: blur median' in prev and 'warning:' in prev


# ============================================================================ validation
def test_the_validation_checks_pass():
    from vantage import validation as V
    from vantage.validation import suite as SU
    assert 'motion' in V.MODEL_IDS and 'motion' not in {m[0] for m in SU.MODULE_MODELS}
    st = SU.ValidationSettings(models=('motion',))
    specs = SU.specs(st)
    assert [s.id for s in specs] == ['motion.flow_translation', 'motion.flow_yaw', 'motion.flow_fisheye',
                                     'motion.blur_mtf', 'motion.rolling_skew']
    ctx = SU.Ctx(None, None, None, st)
    try:
        for sp in specs:
            c = SU.run_one(sp, ctx)
            assert c.passed and not c.exception, (c.id, c.error, c.exception)
            assert c.note and all(r in __import__('vantage.validation.references', fromlist=['x']).REFERENCES
                                  for r in c.refs)
    finally:
        ctx.close()
    anchor = {m[0]: m[3] for m in SU.MODELS}['motion']
    assert anchor == 'motion-and-shutter'


# ============================================================================ wiring: registry, batch, export, tool
def test_the_study_is_in_the_registry():
    from vantage.core import studies as ST
    s = ST.get('motion')
    assert s is not None and s is ST.get('motion_and_shutter') and s.tool == 'get_motion_and_shutter'
    assert s.missing() == () and s.slot == 'motion' and s.page == 'motion' and s.core == 'motion_blur'
    assert 'engine' in s.needs and 'analysis' in s.needs
    assert 'motion' not in ST.problems() and not ST.problems().get('')
    assert s.settings(samples.tigor_sample_project()) == MB.MotionSettings()


def test_batch_option(sample, tmp_path, capsys):
    from vantage import batch, batch18
    from vantage.mcp import batchrun
    assert 'motion' in batch18.ROUND18_OPTIONS and 'motion' in batch.ROUND18_OPTIONS
    mods = ('motion_speed', 'motion_yaw_rate', 'motion_exposure', 'motion_readout')
    assert batch._GOES_WITH[mods] == ('motion',)
    for flag in ('--motion', '--motion-speed', '--motion-yaw-rate', '--motion-exposure', '--motion-readout'):
        assert flag in batchrun.ALLOW
    args = batch.parser().parse_args(['x.vantage', '--motion'])
    assert args.motion == '-' and args.motion_speed is None
    with pytest.raises(SystemExit, match='goes with --motion'):
        batch._modifiers(batch.parser().parse_args(['x.vantage', '--motion-speed', '20']))
    p, eng, _ = sample
    out = tmp_path / 'mo'
    args = batch.parser().parse_args(['x.vantage', '--motion', str(out), '--motion-speed', '10', '--motion-exposure',
                                      '0.5', '--motion-readout', '8', '--motion-yaw-rate', '0'])
    helpers = {'out': batch._out, 'stamped': batch._stamped, 'progress': batch._progress_line}
    assert batch18.run_round18(p, eng, args, helpers) == 3            # ground lost at speed
    assert sorted(os.listdir(out)) == sorted(MB.FILE_NAMES)
    doc = json.loads((out / MB.FILE_NAMES[0]).read_text('utf-8'))
    assert doc['settings']['speed_kmh'] == 10.0 and doc['settings']['exposure_ms'] == 0.5
    assert doc['cameras'][0]['inputs']['readout_ms'] == {'value': 8.0, 'status': 'set in the study\'s settings'}
    assert doc['metrics']['moving_ok_pct'] == pytest.approx(88.3, abs=1.5)
    assert doc['metrics']['top_speed_kmh'] == pytest.approx(12.4, abs=0.5)
    err = capsys.readouterr().err
    assert 'motion and shutter: At 10 km/h with a 0.5 ms exposure 88 % of the ROI' in err and 'ML: blur median' in err
    # a JSON file; standing still nothing is lost; a variant with no visible camera
    one = tmp_path / 'one.json'
    args = batch.parser().parse_args(['x.vantage', '--motion', str(one), '--motion-speed', '0'])
    q = copy.deepcopy(p)
    q.analysis.motion = {'target_speed_kmh': 0.0, 'skew_limit_px': 5.0}
    assert batch18.run_round18(q, eng, args, helpers) == 0 and json.loads(one.read_text('utf-8'))['schema'] == MB.SCHEMA
    for c in q.variant.cameras:
        c.visible = False
    assert batch18.run_round18(q, eng, args, helpers) == 2


def test_export_format(sample, tmp_path):
    from vantage.core import exporters as ex
    p, eng, res = sample
    f = ex.format_by_id('motion_and_shutter')
    assert f.multi and f.filename(p, p.variant) == [f'motion_and_shutter/{n}' for n in MB.FILE_NAMES]
    paths = ex.export(['motion_and_shutter'], p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert [os.path.relpath(x, tmp_path).replace(os.sep, '/') for x in paths] == f.filename(p, p.variant)
    rel, text, size = ex.preview('motion_and_shutter', p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert rel.endswith('motion_and_shutter/motion_and_shutter.json') and size > 1000
    assert '4 files' in text and 'F: blur median' in text


def test_assistant_and_mcp_tool(sample):
    from vantage.assistant import r18_tools, tools as T
    from vantage.mcp import service as SV
    p, eng, res = sample
    t = T.BY_NAME['get_motion_and_shutter']
    assert t in r18_tools.TOOLS_R18 and t.kind == 'compute' and SV.HINTS['get_motion_and_shutter'] == 'R'
    assert 'get_motion_and_shutter' in SV.BY_NAME
    tc = T.ToolContext(project=p.snapshot(), result=res, engine=eng)
    out = t.fn(tc)
    assert out['schema'] == MB.SCHEMA and len(out['cameras']) == 6 and out['findings'][0]['kind'] == 'motion_density'
    assert json.loads(json.dumps(out)) == out
    one = t.fn(tc, camera='F', speed_kmh=10.0, exposure_ms=0.5, readout_ms=10.0, yaw_rate_deg_s=5.0)
    assert [c['tag'] for c in one['cameras']] == ['F'] and one['settings']['yaw_rate_deg_s'] == 5.0
    assert one['cameras'][0]['roi']['blur_px']['median'] < out['cameras'][0]['roi']['blur_px']['median']
    assert one['cameras'][0]['inputs']['readout_ms']['value'] == 10.0
    assert t.fn(tc, camera='nope')['error'].startswith('no visible camera')
    assert t.fn(tc, variant='nope')['error'].startswith('no variant')


def test_docs_name_the_flags_settings_tool_and_schema():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cli = open(os.path.join(root, 'docs', 'command-line.md'), encoding='utf-8').read()
    for word in ('--motion [OUT', '--motion-speed', '--motion-yaw-rate', '--motion-exposure', '--motion-readout',
                 '`get_motion_and_shutter`'):
        assert word in cli, word
    fmt = open(os.path.join(root, 'docs', 'project-format.md'), encoding='utf-8').read()
    for k in MB.MotionSettings().to_dict():
        assert f'`{k}`' in fmt, k
    assert '`modality_params.readout_ms`' in fmt and '| `motion` |' in fmt
    schema = json.load(open(os.path.join(root, 'docs', 'project.schema.json'), encoding='utf-8'))
    assert schema['$defs']['analysis']['properties']['motion']['type'] == 'object'
    doc = open(os.path.join(root, 'docs', 'motion-and-shutter.md'), encoding='utf-8').read()
    for word in ('Jacobian', 'rolling shutter', 'assumed', 'max_exposure_ms', 'top_speed_kmh', 'Longuet-Higgins',
                 'Boreman', 'Limits', MB.SCHEMA, 'sinc', 'readout', '0.6034', 'motion.rolling_skew'):
        assert word in doc, word
