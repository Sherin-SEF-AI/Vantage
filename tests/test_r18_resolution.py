"""Round 18, package E1: the effective-resolution study (core/resolution.py), the lens model's Jacobian and its radial
and tangential terms (core/lens.py), the KITTI library lens, the nuScenes reference rig on the template's roof."""
import copy
import json
import math
import os
import re

import numpy as np
import pytest

from vantage.core import lens as L
from vantage.core import resolution as RS
from vantage.core import samples
from vantage.core.analysis import Engine, camera_frames
from vantage.core.lens import Intrinsics, Lens, Module, resolve

KITTI_K = np.array([[984.2439, 0.0, 690.0], [0.0, 980.8141, 233.1966], [0.0, 0.0, 1.0]])
KITTI_D = [-0.3728755, 0.2037299, 0.002219027, 0.001383707, -0.07233722]
KITTI_SIZE, KITTI_PIX = (1392, 512), 4.65
ROUND_TRIP_PX = 1e-6          # the tolerance the iterative inverse is held to (lens.UNDISTORT_TOL stops well inside)


@pytest.fixture(scope='module')
def sample():
    p = samples.tigor_sample_project()
    eng = Engine()
    return p, eng, eng.analyse(p)


@pytest.fixture(scope='module')
def study(sample):
    p, eng, res = sample
    RS.clear_cache()
    return RS.run(p, eng, res=res)


def _kitti_intr(D=KITTI_D):
    ln = L.lens_from_plumb_bob('k', KITTI_K, D, KITTI_SIZE, KITTI_PIX)
    return resolve(Module(id='m', width_px=KITTI_SIZE[0], height_px=KITTI_SIZE[1], pixel_um=KITTI_PIX), ln)


def _grid(it, nu=60, nv=30):
    u, v = np.meshgrid(np.linspace(0.5, it.width - 0.5, nu), np.linspace(0.5, it.height - 0.5, nv))
    return u.ravel(), v.ravel()


# ============================================================================ nothing changes without the terms
def test_zero_terms_change_nothing_for_the_sample(sample):
    """Every lens of the sample and of the library: no radtan key is written, the resolved model has no terms, and
    the projection is, bit for bit, the formula it always was."""
    p, _, _ = sample
    for ln in list(p.lenses.values()) + L.builtin_lenses():
        d = ln.to_dict()
        assert 'radtan' not in d and Lens.from_dict(d).radtan == L.RADTAN0
        assert Lens.from_dict(json.loads(json.dumps(d))).to_dict() == d
    assert '"radtan"' not in json.dumps(p.to_json()['lenses'], default=str)
    rng = np.random.default_rng(18)
    d_opt = rng.normal(size=(4000, 3))
    d_opt[:, 2] = np.abs(d_opt[:, 2]) + 0.05
    for v in p.variants:
        for cam in v.cameras:
            it = resolve(p.module_for(cam), p.lens_for(cam))
            assert it.radtan == L.RADTAN0 and not it.distorted and it.radial is None
            u, w, th, ok = it.project_dirs(d_opt)
            x, y, z = d_opt[:, 0], d_opt[:, 1], d_opt[:, 2]              # the projection as it stood before
            rho = np.hypot(x, y)
            theta = np.arctan2(rho, z)
            r = L.r_of_theta(theta, it.f_mm, it.projection, it.kb) / it.pixel_mm
            s = np.where(rho > 1e-12, r / np.where(rho > 1e-12, rho, 1.0), 0.0)
            assert np.array_equal(u, it.cx + x * s) and np.array_equal(w, it.cy + y * s * it.aspect)
            assert np.array_equal(th, theta)
            th2 = np.maximum(theta, 1e-4)
            rad = np.maximum(L.dr_dtheta(th2, it.f_mm, it.projection, it.kb), 1e-6) / it.pixel_mm
            tan = np.maximum(L.r_of_theta(th2, it.f_mm, it.projection, it.kb), 1e-9) / it.pixel_mm / np.sin(
                np.minimum(th2, math.pi - 1e-3))
            assert np.array_equal(it.density_px_per_cm(theta, 3.0), np.sqrt(rad * tan * it.aspect) / 300.0)


def test_the_r_of_theta_functions_without_radial_terms_are_as_before():
    t = np.linspace(0.0, 1.4, 50)
    for proj in L.PROJECTIONS:
        kb = (-0.02, 0.003, -0.0004, 0.00002)
        for fn in (L.r_of_theta, L.dr_dtheta):
            assert np.array_equal(fn(t, 2.6, proj, kb), fn(t, 2.6, proj, kb, radial=(0.0, 0.0, 0.0)))
            assert np.array_equal(fn(t, 2.6, proj, kb), fn(t, 2.6, proj, kb, radial=None))
    assert np.array_equal(L.r_of_theta(t, 4.0, 'rectilinear'), 4.0 * np.tan(t))
    assert np.array_equal(L.theta_of_r(np.tan(t) * 4.0, 4.0, 'rectilinear'), np.arctan(np.tan(t)))


def test_the_analysis_of_the_sample_is_untouched_by_the_study(sample, study):
    """No headline figure of the coverage analysis changes: the study reads the result and reports beside it."""
    p, eng, res = sample
    again = Engine().analyse(samples.tigor_sample_project())
    assert again.metrics == res.metrics
    for a, b in zip(again.cams, res.cams):
        assert np.array_equal(a.dens, b.dens) and np.array_equal(a.vis, b.vis)
    # the study's facing figure is the analysis's own array, and its pass share the analysis's
    for ce in res.cams:
        assert np.array_equal(study.maps[ce.uid]['facing'], ce.dens)
    assert np.array_equal(study.best['facing'], res.best_dens)
    assert study.metrics['facing_ok_pct'] == pytest.approx(res.metrics['min_ok_pct'], abs=1e-9)
    assert study.metrics['min_facing'] == pytest.approx(res.metrics['min_density'], abs=1e-6)
    assert study.threshold == p.analysis.min_density


# ============================================================================ radial and tangential terms
def test_radtan_projection_and_its_inverse_round_trip_to_the_tested_tolerance():
    cases = [KITTI_D, [0.12, 0.05, 0.001, -0.002, 0.01], [0.3, -0.25, 0.0, 0.0, 0.02], [-0.1, 0.0, 5e-4, 3e-4, 0.0],
             [-0.28, 0.09, 0.004, -0.003, -0.012]]
    for D in cases:
        it = _kitti_intr(D)
        assert it.distorted and it.radtan == tuple(D)
        u, v = _grid(it)
        ray, th = it.unproject(u, v)
        keep = th <= it.max_theta
        assert keep.mean() > 0.95
        u2, v2, th2, ok = it.project_dirs(ray)
        assert ok[keep].all()
        assert np.hypot(u2 - u, v2 - v)[keep].max() < ROUND_TRIP_PX
        assert np.allclose(np.linalg.norm(ray, axis=1), 1.0) and np.abs(th2 - th)[keep].max() < 1e-9
        # and the other way: ray -> pixel -> ray
        back, _ = it.unproject(u2[keep], v2[keep])
        assert np.linalg.norm(back - ray[keep], axis=1).max() < 1e-10
    assert L.UNDISTORT_TOL * _kitti_intr().f_px < ROUND_TRIP_PX / 100


def test_radtan_matches_opencv_both_ways():
    cv2 = pytest.importorskip('cv2')
    rng = np.random.default_rng(3)
    for D in (KITTI_D, [0.11, 0.04, -0.001, 0.0015, 0.008]):
        it = _kitti_intr(D)
        u, v = _grid(it)
        ray, th = it.unproject(u, v)
        keep = th <= it.max_theta
        u, v, ray = u[keep], v[keep], ray[keep]
        P = ray * rng.uniform(1.0, 40.0, (len(ray), 1))
        uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), KITTI_K, np.array(D))
        uv = uv.reshape(-1, 2)
        up, vp, _, _ = it.project_dirs(P)
        assert np.hypot(up - 0.5 - uv[:, 0], vp - 0.5 - uv[:, 1]).max() < 1e-9      # OpenCV counts centres at integers
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 1000, 1e-14)
        from vantage.validation.checks_resolution import undistort_points_iter
        n = undistort_points_iter(cv2, np.c_[u - 0.5, v - 0.5].reshape(-1, 1, 2), KITTI_K, np.array(D),
                                  crit).reshape(-1, 2)
        assert np.hypot(*(ray[:, :2] / ray[:, 2:3] - n).T).max() * it.f_px < ROUND_TRIP_PX


def test_a_pixel_the_model_does_not_image_comes_back_past_the_field():
    """KITTI's curve stops rising about 51° off the axis: on the camera's full 1384 × 1032 sensor the corners lie
    beyond it. The image ends before that angle, and such a pixel is marked, not given a made-up ray."""
    big = Module(id='b', width_px=1384, height_px=1032, pixel_um=4.65)
    ln = Lens(id='z', focal_mm=4.39, projection='rectilinear', radtan=(-0.37, 0.19, 0.0, 0.0, -0.06))
    it = resolve(big, ln)
    lim = math.degrees(math.atan(L.radial_limit((-0.37, 0.19, -0.06))))
    assert 50 < lim < 52 and math.degrees(it.max_theta) == pytest.approx(lim - 0.5, abs=1e-9)
    ray, th = it.unproject(np.array([0.5, 692.0, 1383.5]), np.array([0.5, 516.0, 1031.5]))
    assert th[1] == pytest.approx(0.0, abs=1e-12) and th[0] > it.max_theta and th[2] > it.max_theta
    assert np.isfinite(ray).all()
    # a ray past the turning point is not in the image, however its folded-back pixel would fall
    far = np.array([[math.tan(math.radians(60.0)), 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 1e-12]])
    u, v, _, ok = it.project_dirs(far)
    assert not ok.any() and np.isfinite(u).all() and np.isfinite(v).all()
    h, vv, d = L.model_fov(big, ln)
    assert h == pytest.approx(86.4, abs=0.1) and d <= 2 * lim + 1e-9
    assert L.radial_limit((0.1, 0.02, 0.0)) == math.inf and L.radial_limit(None) == math.inf


def test_r_of_theta_carries_the_radial_terms():
    k = L.radial_of(KITTI_D)
    assert k == (KITTI_D[0], KITTI_D[1], KITTI_D[4])
    t = np.linspace(0.0, math.radians(49.0), 200)
    r = L.r_of_theta(t, 4.4, 'rectilinear', radial=k)
    tn = np.tan(t)
    assert np.allclose(r, 4.4 * tn * (1 + k[0] * tn ** 2 + k[1] * tn ** 4 + k[2] * tn ** 6), rtol=0, atol=1e-13)
    assert np.abs(L.theta_of_r(r, 4.4, 'rectilinear', radial=k) - t).max() < 1e-12
    h = 1e-6
    fd = (L.r_of_theta(t[1:] + h, 4.4, 'rectilinear', radial=k) - L.r_of_theta(t[1:] - h, 4.4, 'rectilinear',
                                                                               radial=k)) / (2 * h)
    assert np.abs(L.dr_dtheta(t[1:], 4.4, 'rectilinear', radial=k) / fd - 1).max() < 1e-7
    # past the turning point r stays at its top (two rays never share a pixel)
    top = L.r_of_theta(math.radians(80.0), 4.4, 'rectilinear', radial=k)
    assert top == pytest.approx(float(L.r_of_theta(math.atan(L.radial_limit(k)), 4.4, 'rectilinear', radial=k)))
    assert float(L.dr_dtheta(math.radians(80.0), 4.4, 'rectilinear', radial=k)) == 0.0
    # the other projections ignore the argument
    assert np.array_equal(L.r_of_theta(t, 2.0, 'equidistant', radial=k), 2.0 * t)


def test_lens_radtan_round_trips_and_junk_is_dropped():
    ln = Lens(id='x', projection='rectilinear', focal_mm=4.0, radtan=(-0.1, 0.02, 1e-3, -2e-3, 0.004))
    d = ln.to_dict()
    assert d['radtan'] == [-0.1, 0.02, 1e-3, -2e-3, 0.004]
    assert Lens.from_dict(json.loads(json.dumps(d))).radtan == ln.radtan
    for junk in ('abc', [1, 2], [0.1, 'x', 0, 0, 0], None, [float('nan')] * 5):
        assert Lens.from_dict(dict(d, radtan=junk)).radtan == L.RADTAN0
    # the terms belong to the rectilinear model: another projection resolves without them
    fish = resolve(Module(id='m'), Lens(id='f', projection='equidistant', focal_mm=1.6, radtan=ln.radtan))
    assert fish.radtan == L.RADTAN0 and not fish.distorted
    # an Intrinsics made before the field existed (positional, no radtan) still works
    it = Intrinsics(1920, 1536, 0.003, 4.0, 'rectilinear', (0, 0, 0, 0), 960.0, 768.0, 1.4, 0.3, math.inf)
    assert it.radtan == L.RADTAN0 and not it.distorted


def test_lens_from_plumb_bob_reads_an_opencv_calibration():
    ln = L.lens_from_plumb_bob('k0', KITTI_K, KITTI_D, KITTI_SIZE, KITTI_PIX, name='KITTI cam 0')
    assert ln.projection == 'rectilinear' and ln.radtan == tuple(KITTI_D)
    assert ln.focal_mm == pytest.approx(984.2439 * 4.65e-3) and ln.aspect == pytest.approx(980.8141 / 984.2439)
    it = _kitti_intr()
    assert (it.cx, it.cy) == pytest.approx((690.5, 233.6966))
    # a shorter D (k1 k2 p1 p2) is padded
    assert L.lens_from_plumb_bob('s', KITTI_K, KITTI_D[:4], KITTI_SIZE, KITTI_PIX).radtan == tuple(KITTI_D[:4]) + (0.0,)


# ============================================================================ exporters: the round trip
def _distorted_project():
    """The sample's 4-camera variant with one camera on a rectilinear lens that has all five terms."""
    p = copy.deepcopy(samples.tigor_sample_project())
    p.active_uid = p.variants[1].uid
    p.lenses['rt'] = Lens(id='rt', name='RT 4.4', module_id='sturdecam31', focal_mm=4.4, projection='rectilinear',
                          pp_offset_px=(6.5, -3.25), aspect=1.002, radtan=(-0.29, 0.11, 0.0011, -0.0007, -0.021))
    cam = p.variant.cameras[0]
    cam.lens_id, cam.module_id = 'rt', 'sturdecam31'
    return p, cam


def _yaml_mat(text, name):
    m = re.search(name + r':\s*\n\s*rows: (\d+)\s*\n\s*cols: (\d+)\s*\n\s*data: \[([^\]]*)\]', text)
    return np.array([float(x) for x in m.group(3).split(',')]).reshape(int(m.group(1)), int(m.group(2)))


def test_project_export_reimport_gives_the_same_pixels(tmp_path):
    """project → export → re-import → project: ROS camera_info and the nuScenes sidecar to 1e-6 px (ten digits in
    the file), KITTI's calib to its seven digits; and OpenCV agrees with the file as written."""
    from vantage.core import exporters as ex
    from vantage.core import reference_rigs as RR
    p, cam = _distorted_project()
    res = Engine().analyse(p)
    ex.export(['ros_camera_info', 'kitti_calib', 'nuscenes_calib', 'kalibr_camchain'], p, res,
              ex.ExportOptions(out_dir=str(tmp_path)))
    module = p.module_for(cam)
    it = resolve(module, p.lens_for(cam))
    assert it.distorted
    size = (module.width_px, module.height_px)
    u, v = _grid(it)
    ray, th = it.unproject(u, v)
    keep = th <= it.max_theta
    P = ray[keep] * 7.0
    u0, v0, _, ok = it.project_dirs(P)
    assert ok.all()

    def again(K, D, tol):
        it2 = resolve(module, L.lens_from_plumb_bob('re', K, D, size, module.pixel_um))
        u1, v1, _, ok1 = it2.project_dirs(P)
        assert ok1.all() and np.hypot(u1 - u0, v1 - v0).max() < tol
    # ROS camera_info
    text = (tmp_path / 'camera_info' / f'{cam.tag}.yaml').read_text('utf-8')
    assert 'distortion_model: plumb_bob' in text and 'k1 k2 p1 p2 k3' in text
    K, D = _yaml_mat(text, 'camera_matrix'), _yaml_mat(text, 'distortion_coefficients').ravel()
    assert list(D) == pytest.approx([-0.29, 0.11, 0.0011, -0.0007, -0.021], abs=1e-12)
    again(K, D, 1e-6)
    cv2 = pytest.importorskip('cv2')
    uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    assert np.hypot(u0 - 0.5 - uv[:, 0, 0], v0 - 0.5 - uv[:, 0, 1]).max() < 1e-6
    # KITTI: camera 00 is the variant's first camera
    cal = RR.read_kitti_calib(str(tmp_path / 'kitti' / 'calib_cam_to_cam.txt'))
    c0 = cal['cameras']['00']
    assert c0['model'] == 'plumb_bob' and tuple(c0['D']) == pytest.approx(it.radtan, rel=1e-6)
    again(c0['K'], c0['D'], 1e-3)
    # nuScenes: the sidecar names the model and carries the five terms
    rows = json.loads((tmp_path / 'nuscenes' / 'calibrated_sensor.json').read_text('utf-8'))
    row = next(r for r in rows if r['vantage_distortion']['camera'] == cam.tag)
    assert row['vantage_distortion']['model'] == 'plumb_bob'
    again(np.array(row['camera_intrinsic']), row['vantage_distortion']['coefficients'], 1e-6)
    others = [r['vantage_distortion']['model'] for r in rows if r['vantage_distortion']['camera'] != cam.tag]
    assert others and set(others) == {'kannala_brandt'}
    # Kalibr's radtan has four terms: with a k3 the camera is written as the best wide model or flagged, never as
    # an exact pinhole-radtan
    chain = (tmp_path / 'kalibr' / 'camchain.yaml').read_text('utf-8')
    assert 'cam0' in chain


def test_a_lens_without_terms_exports_as_before(tmp_path):
    from vantage.core import exporters as ex
    p = copy.deepcopy(samples.tigor_sample_project())
    p.lenses['pin'] = Lens(id='pin', name='Pinhole 6 mm', module_id='sturdecam31', focal_mm=6.0,
                           projection='rectilinear')
    cam = p.variant.cameras[0]
    cam.lens_id = 'pin'
    res = Engine().analyse(p)
    ex.export(['ros_camera_info', 'kitti_calib', 'nuscenes_calib', 'kalibr_camchain'], p, res,
              ex.ExportOptions(out_dir=str(tmp_path)))
    text = (tmp_path / 'camera_info' / f'{cam.tag}.yaml').read_text('utf-8')
    assert 'Pinhole lens: plumb_bob with no distortion.' in text
    assert list(_yaml_mat(text, 'distortion_coefficients').ravel()) == [0.0] * 5
    kitti = (tmp_path / 'kitti' / 'calib_cam_to_cam.txt').read_text('utf-8')
    assert 'D_00: 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00' in kitti
    rows = json.loads((tmp_path / 'nuscenes' / 'calibrated_sensor.json').read_text('utf-8'))
    row = next(r for r in rows if r['vantage_distortion']['camera'] == cam.tag)
    assert row['vantage_distortion']['model'] == 'none (pinhole)' and row['vantage_distortion']['coefficients'] == []
    chain = (tmp_path / 'kalibr' / 'camchain.yaml').read_text('utf-8')
    assert 'distortion_model: radtan' in chain and re.search(r'distortion_coeffs: \[0\.0, 0\.0, 0\.0, 0\.0\]', chain)


# ============================================================================ the Jacobian
def _fd(it, P, h=1e-6):
    J = np.zeros(P.shape[:-1] + (2, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        a, b = it.project_dirs(P + e), it.project_dirs(P - e)
        J[..., 0, k], J[..., 1, k] = (a[0] - b[0]) / (2 * h), (a[1] - b[1]) / (2 * h)
    return J


@pytest.mark.parametrize('proj', L.PROJECTIONS + ('radtan',))
def test_the_jacobian_is_the_derivative_of_the_projection(proj):
    rng = np.random.default_rng(7)
    if proj == 'radtan':
        it, reach = _kitti_intr(), 44.0
    else:
        kb = (-0.02, 0.003, -0.0004, 0.00002) if proj == 'kannala_brandt' else (0, 0, 0, 0)
        it = Intrinsics(1920, 1536, 0.003, 2.6, proj, kb, 963.2, 762.9, math.radians(100), 0.3, math.inf,
                        aspect=1.003)
        reach = 60.0 if proj in ('rectilinear', 'orthographic') else 88.0
    th, ph = rng.uniform(0, math.radians(reach), 400), rng.uniform(0, 2 * math.pi, 400)
    P = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)] * rng.uniform(0.5, 30, (400, 1))
    P = np.vstack([P, [[0.0, 0.0, 3.0], [1e-13, 0.0, 2.0]]])            # the axis: the limit, not 0/0
    J, F = it.jacobian(P), _fd(it, P)
    assert J.shape == (402, 2, 3) and np.isfinite(J).all()
    assert (np.abs(J - F).max(axis=(1, 2)) / np.abs(F).max(axis=(1, 2))).max() < 1e-6
    assert it.jacobian(P[0]).shape == (2, 3) and np.allclose(it.jacobian(P[0]), J[0])
    # a point's projection does not change along its own ray: J·X = 0
    assert np.abs(np.einsum('nij,nj->ni', J, P)).max() < 1e-6 * np.abs(J).max()


def test_on_a_facing_target_the_jacobian_gives_the_analysis_density(sample):
    p, _, _ = sample
    rng = np.random.default_rng(5)
    for cam in p.variant.cameras[:3]:
        it = resolve(p.module_for(cam), p.lens_for(cam))
        th = rng.uniform(0.01, min(it.max_theta, 1.4) - 0.02, 300)
        ph, R = rng.uniform(0, 2 * math.pi, 300), rng.uniform(0.4, 20, 300)
        d = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
        t1 = np.cross(d, [0, 0, 1.0])
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        _, _, area = RS.surface_density(it, np.eye(3), np.zeros(3), d * R[:, None], t1, np.cross(d, t1))
        assert np.abs(area / it.density_px_per_cm(th, R) - 1).max() < 1e-9


# ============================================================================ slant: the pinhole closed form
def test_ground_density_of_a_pinhole_camera_follows_the_closed_form():
    """f·h/Z² along the ground and f/Z across it, straight ahead of a camera at height h; the pitch drops out of
    the first when Z is the depth along the axis."""
    from vantage.core.project import Camera
    it = Intrinsics(1920, 1536, 0.003, 4.0, 'rectilinear', (0, 0, 0, 0), 960.0, 768.0, math.radians(89), 0.0,
                    math.inf)
    f = it.f_px
    for h, pitch in ((1.2, 0.0), (0.9, 12.0), (2.0, 35.0), (1.5, -3.0)):
        cam = Camera(tag='T', x=0.3, y=-0.2, z=h, yaw=25.0, pitch=pitch, roll=0.0)
        _, W2O = camera_frames(cam)
        x = np.linspace(2.0, 50.0, 40)
        a = math.radians(25.0)
        P = np.c_[0.3 + x * math.cos(a), -0.2 + x * math.sin(a), np.zeros_like(x)]      # ahead, along the yaw
        t_al, t_ac = RS.ground_tangents(cam.pos(), P)
        assert np.allclose(t_al, [math.cos(a), math.sin(a), 0.0]) and np.allclose(t_ac, [-math.sin(a), math.cos(a), 0])
        al, ac, area = RS.surface_density(it, W2O, cam.pos(), P, t_al, t_ac)
        Z = x * math.cos(math.radians(pitch)) + h * math.sin(math.radians(pitch))
        assert np.allclose(al, f * h / Z ** 2 / 100, rtol=1e-10)
        assert np.allclose(ac, f / Z / 100, rtol=1e-10)
        assert np.allclose(area, np.sqrt(al * ac), rtol=1e-10)                       # straight ahead: no shear
        q_al, q_ac = RS.pinhole_ground_density(f, h, pitch, x)
        assert np.allclose(q_al, al, rtol=1e-10) and np.allclose(q_ac, ac, rtol=1e-10)
        # a wall standing there, turned to the camera: f·x/Z² up it
        up = np.array([0.0, 0.0, 1.0])
        _, vz, _ = RS.surface_density(it, W2O, cam.pos(), P, t_ac, up)
        assert np.allclose(vz, f * x / Z ** 2 / 100, rtol=1e-10)
    # level camera: along/facing = sin(the angle to the ground); the cosine guess is right only for this lens
    cam = Camera(tag='T', x=0.0, y=0.0, z=1.2, yaw=0.0, pitch=0.0, roll=0.0)
    _, W2O = camera_frames(cam)
    P = np.array([[10.0, 0.0, 0.0]])
    al, ac, _ = RS.surface_density(it, W2O, cam.pos(), P, *RS.ground_tangents(cam.pos(), P))
    d = math.hypot(10.0, 1.2)
    assert al[0] / ac[0] == pytest.approx(1.2 / 10.0, rel=1e-12) and al[0] < 0.13 * ac[0]
    assert math.degrees(math.asin(1.2 / d)) == pytest.approx(6.84, abs=0.01)


def test_under_the_camera_the_tangents_are_defined():
    t_al, t_ac = RS.ground_tangents(np.array([1.0, 2.0, 1.5]), np.array([[1.0, 2.0, 0.0], [2.0, 2.0, 0.0]]))
    assert np.allclose(t_al, [[1, 0, 0], [1, 0, 0]]) and np.allclose(t_ac, [[0, 1, 0], [0, 1, 0]])


# ============================================================================ the MTF terms
def test_diffraction_mtf_is_the_circular_aperture_closed_form():
    wl, N = 0.55e-3, 2.0
    cut = 1 / (wl * N)
    assert cut == pytest.approx(909.09, abs=0.01)
    assert float(RS.mtf_diffraction(0.0, wl, N)) == 1.0
    assert float(RS.mtf_diffraction(cut / 2, wl, N)) == pytest.approx(0.39100221895577, abs=1e-12)
    assert float(RS.mtf_diffraction(cut, wl, N)) == 0.0 and float(RS.mtf_diffraction(2 * cut, wl, N)) == 0.0
    nu = np.linspace(0, cut, 200)
    m = RS.mtf_diffraction(nu, wl, N)
    assert np.all(np.diff(m) < 0)                                     # falls all the way to the cut-off
    # the autocorrelation of a disc, by counting the overlap of two sampled discs
    n = 801
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    for s in (0.1, 0.35, 0.6, 0.85):
        a = (xx - s) ** 2 + yy ** 2 <= 1.0
        b = (xx + s) ** 2 + yy ** 2 <= 1.0
        # (the grid spans one disc's bounding box shifted: count on a box that holds both)
        yy2, xx2 = np.mgrid[-1:1:n * 1j, -2:2:(2 * n) * 1j]
        a, b = (xx2 - s) ** 2 + yy2 ** 2 <= 1.0, (xx2 + s) ** 2 + yy2 ** 2 <= 1.0
        one = ((xx2 - s) ** 2 + yy2 ** 2 <= 1.0).sum()
        assert (a & b).sum() / one == pytest.approx(float(RS.mtf_diffraction(s * cut, wl, N)), abs=4e-3)


def test_pixel_motion_and_defocus_terms():
    w = 0.003
    assert float(RS.mtf_pixel(0.0, w)) == 1.0
    assert float(RS.mtf_pixel(0.5 / w, w)) == pytest.approx(2 / math.pi, abs=1e-12)      # at Nyquist
    assert float(RS.mtf_pixel(1.0 / w, w)) == pytest.approx(0.0, abs=1e-15)              # first zero
    nu = np.linspace(1.0, 900.0, 50)
    assert np.allclose(RS.mtf_pixel(nu, w), np.abs(np.sin(math.pi * nu * w) / (math.pi * nu * w)), atol=1e-15)
    assert np.allclose(RS.mtf_motion(nu, 2 * w), RS.mtf_pixel(nu, 2 * w))
    # a uniform disc: 2 J1(x)/x, first zero at x = 3.8317 (1.22/b)
    b = 0.005
    assert float(RS.mtf_defocus(0.0, b)) == 1.0 and float(RS.mtf_defocus(100.0, 0.0)) == 1.0
    assert float(RS.mtf_defocus(3.8317059702 / (math.pi * b), b)) == pytest.approx(0.0, abs=1e-9)
    assert float(RS.mtf_defocus(1e-9, b)) == pytest.approx(1.0, abs=1e-12)
    assert np.all(RS.mtf_gauss(nu, None) == 1.0) and float(RS.mtf_gauss(50.0, 50.0)) == pytest.approx(math.exp(-1))


def test_the_focus_model_agrees_with_the_lens_modules_circle_of_confusion():
    """H05R2 (2.62 mm, f/2, 0.35 m to infinity): read as a depth of field, it is focused at 0.7 m, and the blur
    circle that gives at infinity is the 5 µm circle of confusion lens.derived() uses for the hyperfocal distance."""
    assert RS.focus_distance_m(0.35, math.inf) == pytest.approx(0.7)
    assert RS.focus_distance_m(0.5, 2.0) == pytest.approx(0.8)          # harmonic mean of the limits
    assert RS.focus_distance_m(0.0, math.inf) is None and RS.focus_distance_m('x', 1) is None
    b_inf = float(RS.blur_circle_mm(2.62, 2.0, 0.7, 1e9))
    assert b_inf == pytest.approx(L.COC_MM, rel=0.03)
    assert float(RS.blur_circle_mm(2.62, 2.0, 0.7, 0.7)) == pytest.approx(0.0, abs=1e-15)
    # the near limit of the stated range has the same blur as infinity: that is what makes it the range
    assert float(RS.blur_circle_mm(2.62, 2.0, 0.7, 0.35)) == pytest.approx(b_inf, rel=0.01)


def test_mtf50_and_mtf10_against_nyquist():
    m = Module(id='m', pixel_um=3.0)
    ln = Lens(id='l', focal_mm=2.62, f_number=2.0, focus_near_m=0.35)
    op = RS.optics_of(m, ln)
    assert op.nyquist == pytest.approx(166.667, abs=1e-3) and op.cutoff == pytest.approx(909.09, abs=0.01)
    assert op.f_number_status == 'datasheet' and 'assumed (rgb band)' == op.wavelength_status
    f50, f10 = op.frequency_at(0.5), op.frequency_at(0.1)
    assert float(op.mtf(f50)) == pytest.approx(0.5, abs=1e-9) and float(op.mtf(f10)) == pytest.approx(0.1, abs=1e-9)
    # in focus the pixel aperture and f/2 diffraction put MTF50 just under Nyquist, MTF10 well beyond it
    assert f50 / op.nyquist == pytest.approx(0.9825, abs=0.002) and f10 / op.nyquist == pytest.approx(1.709, abs=0.005)
    assert float(op.mtf(op.nyquist)) == pytest.approx(0.4889, abs=0.001)
    # defocus lowers it away from the focus distance, and not at it
    d = np.array([0.35, 0.7, 2.6, 50.0])
    f = op.frequency_at(0.5, d)
    assert f.shape == (4,) and f[1] == pytest.approx(f50, rel=1e-6) and f[2] < 0.8 * f50 and f[3] < f[2]
    assert op.frequency_at(0.5, 2.6) == pytest.approx(float(f[2]), rel=1e-9)
    for dist, fr in zip(d, f):
        assert float(op.mtf(fr, dist)) == pytest.approx(0.5, abs=1e-8)
    # motion blur of two pixels halves what is resolved; a slower lens lowers the cut-off
    st = RS.ResolutionSettings(motion_blur_px=2.0)
    assert RS.optics_of(m, ln, st).frequency_at(0.5) < 0.6 * f50
    slow = RS.optics_of(m, Lens(id='s', focal_mm=2.62, f_number=8.0))
    assert slow.cutoff == pytest.approx(op.cutoff / 4) and slow.frequency_at(0.5) < 0.6 * f50
    # nothing resolves past the diffraction cut-off: a term that never reaches the level returns the cut-off
    assert RS.first_crossing(lambda nu, dd: np.ones_like(np.asarray(nu, float)), 0.5, 100.0) == 100.0


def test_inputs_say_what_is_datasheet_and_what_is_assumed():
    m = Module(id='m', pixel_um=2.1)
    stated = RS.optics_of(m, Lens(id='a', focal_mm=6.6, f_number=1.6, focus_near_m=1.2))
    assert (stated.f_number, stated.f_number_status) == (1.6, 'datasheet') and stated.focus_m == pytest.approx(2.4)
    silent = RS.optics_of(m, Lens(id='b', focal_mm=6.6, f_number=0.0, focus_near_m=0.0))
    assert (silent.f_number, silent.f_number_status) == (RS.ASSUMED_F_NUMBER, 'assumed') and silent.focus_m is None
    assert 'not given' in silent.focus_status
    st = RS.ResolutionSettings(assumed_f_number=2.8, wavelength_um=0.94, defocus=False)
    o = RS.optics_of(m, Lens(id='b', focal_mm=6.6, f_number=0.0, focus_near_m=1.0), st)
    assert o.f_number == 2.8 and o.wavelength_mm == pytest.approx(0.94e-3) and o.focus_m is None
    assert 'switched off' in o.focus_status and 'settings' in o.wavelength_status
    # a thermal sensor: 10 µm, and the Boson+ lens's datasheet MTF at Nyquist is used
    lw = {x.id: x for x in L.builtin_lenses()}.get('bosonplus640_a032')
    if lw is not None:
        mod = {x.id: x for x in L.builtin_modules()}[lw.module_id]
        o = RS.optics_of(mod, lw)
        assert o.wavelength_mm == pytest.approx(10e-3) and o.f_number_status == 'datasheet'
        assert o.lens_mtf_nyquist == pytest.approx(0.42)
        lens_only = float(RS.mtf_diffraction(o.nyquist, o.wavelength_mm, o.f_number) * RS.mtf_gauss(o.nyquist,
                                                                                                    o.lens_nu_e))
        assert lens_only == pytest.approx(0.42, abs=1e-9) and 'datasheet' in o.lens_mtf_status
    assert RS.lens_mtf_figure(Lens(id='nope')) is None


# ============================================================================ the study on the sample
def test_settings_are_tolerant_and_round_trip():
    st = RS.ResolutionSettings.from_dict({'target_height_m': 99, 'motion_blur_px': -3, 'criterion': 'mtf10',
                                          'defocus': False, 'fill_factor': 'x', 'assumed_f_number': 2.8, 'junk': 1})
    assert (st.target_height_m, st.motion_blur_px, st.criterion, st.defocus) == (3.0, 0.0, 'mtf10', False)
    assert st.fill_factor == 1.0 and st.assumed_f_number == 2.8
    assert RS.ResolutionSettings.from_dict(st.to_dict()) == st
    assert RS.ResolutionSettings.from_dict(None) == RS.ResolutionSettings() == RS.ResolutionSettings.from_dict('x')
    p = samples.tigor_sample_project()
    assert RS.settings_of(p) == RS.ResolutionSettings()
    p.analysis.resolution = {'criterion': 'mtf10'}
    assert RS.settings_of(p).criterion == 'mtf10'
    from vantage.core.project import AnalysisSettings
    assert AnalysisSettings.from_dict(json.loads(json.dumps(p.analysis.to_dict()))).resolution == {
        'criterion': 'mtf10'}


def test_the_study_on_the_sample(sample, study):
    p, eng, res = sample
    r = study
    assert r is not None and r.variant == p.variant.name and len(r.cams) == len(res.cams) == 6
    g = res.grid
    assert r.roi.shape == (g.ny, g.nx) and np.array_equal(r.roi, g.roi)
    m = r.metrics
    # the headline: nearly all of the ROI passes 3 px/cm facing the camera, under half of it along the ground
    assert m['facing_ok_pct'] == pytest.approx(99.99, abs=0.02)
    assert m['along_ok_pct'] == pytest.approx(45.3, abs=1.0)
    assert m['across_ok_pct'] == pytest.approx(m['facing_ok_pct'], abs=0.5)
    assert m['vertical_ok_pct'] == pytest.approx(96.6, abs=1.5)
    assert m['effective_ok_pct'] == pytest.approx(92.3, abs=1.5)
    assert m['facing_ok_along_not_pct'] == pytest.approx(m['facing_ok_pct'] - m['along_ok_pct'], abs=1e-6)
    assert m['min_along'] == pytest.approx(0.89, abs=0.03) and m['min_facing'] == pytest.approx(3.12, abs=0.02)
    for row in r.cams:
        mp = r.maps[row['uid']]
        ce = res.cams[res.cam_index(row['uid'])]
        seen = ce.vis
        assert np.all(mp['along'][~seen] == 0) and np.all(mp['along'][seen] > 0)
        # pixels per cm² on the ground never exceed those on a facing target (the area shrinks by the sine of the
        # angle to the ground, for any lens); one direction alone can, where the lens stretches it
        assert np.all(mp['ground'][seen] <= mp['facing'][seen] * (1 + 1e-4))
        assert np.all(mp['factor'][seen] > 0.3) and np.all(mp['factor'][seen] <= 1.0)
        e = row['roi_edge']
        assert e is not None and e['along'] < e['facing'] and e['effective'] == pytest.approx(
            e['facing'] * e['mtf_factor'], abs=2e-3)
        assert e['effective_along'] == pytest.approx(e['along'] * e['mtf_factor'], abs=2e-3)
        assert e['ground'] ** 2 == pytest.approx(e['facing'] ** 2 * math.sin(math.radians(e['ground_angle_deg'])),
                                                 rel=5e-3)
        # every sample camera is the f/2 H05R2: datasheet aperture, a focus distance derived from 0.35 m – ∞
        i = row['inputs']
        assert i['f_number'] == {'value': 2.0, 'status': 'datasheet'} and i['focus']['distance_m'] == 0.7
        assert 'assumed' in i['wavelength_um']['status'] and i['fill_factor']['status'] == 'assumed'
        assert row['centre']['mtf50_of_nyquist'] == pytest.approx(0.9825, abs=0.002)
        assert row['centre']['mtf10_of_nyquist'] == pytest.approx(1.709, abs=0.005)
        assert e['mtf50_of_nyquist'] < row['centre']['mtf50_of_nyquist']             # defocus at the ROI edge
        assert row['edge']['mtf50_cycles_per_deg'] < row['centre']['mtf50_cycles_per_deg']   # a fisheye's edge
        assert 'no off-axis MTF' in row['edge']['note']
    front = next(c for c in r.cams if c['tag'] == 'F')['roi_edge']
    assert front['facing'] == pytest.approx(3.15, abs=0.05) and front['along'] == pytest.approx(0.81, abs=0.03)
    assert front['vertical'] == pytest.approx(2.90, abs=0.06) and front['effective'] == pytest.approx(2.35, abs=0.06)
    assert front['ground_angle_deg'] == pytest.approx(13.5, abs=0.5)


def test_the_slant_figure_is_the_jacobians_not_a_cosine(sample, study):
    """At a cell of the front fisheye's footprint: along = |J·t| by finite differences of the projection, and the
    facing density times the sine of the ground angle is NOT it (the lens is not rectilinear)."""
    p, eng, res = sample
    cam = next(c for c in p.variant.cameras if c.tag == 'F')
    row = next(c for c in study.cams if c['tag'] == 'F')
    e = row['roi_edge']
    it = resolve(p.module_for(cam), p.lens_for(cam))
    _, W2O = camera_frames(cam)
    P = np.array([e['x'], e['y'], res.z])
    t = (P - cam.pos()) * [1, 1, 0]
    t /= np.linalg.norm(t)
    h = 1e-5
    a = it.project_dirs(((P + h * t) - cam.pos()) @ W2O.T)
    b = it.project_dirs(((P - h * t) - cam.pos()) @ W2O.T)
    fd = math.hypot(float(a[0] - b[0]), float(a[1] - b[1])) / (2 * h) / 100
    assert e['along'] == pytest.approx(fd, rel=2e-3)
    cosine_guess = e['facing'] * math.sin(math.radians(e['ground_angle_deg']))
    assert abs(cosine_guess - e['along']) / e['along'] > 0.05


def test_findings_and_issues(sample, study):
    p, eng, res = sample
    kinds = [f['kind'] for f in study.findings]
    assert kinds == ['ground_slant', 'mtf'] and all(f['severity'] == 'warning' for f in study.findings)
    slant = study.findings[0]
    assert 'passes the 3 px/cm minimum on a target facing the camera but not along the ground' in slant['message']
    assert re.search(r'resolved at 0\.\d\d px/cm along the ground by \w+, which it sees at \d+° to the ground',
                     slant['message'])
    assert slant['uids'] and len(slant['where']) == 2
    assert 'no measured lens MTF' in study.findings[1]['message'] and 'f/2.0, datasheet' in study.findings[1]['message']
    # the Issues list reads the cached result (and only that)
    from vantage.core import rules
    RS.clear_cache()
    assert RS.issues(p) == []
    r = RS.run(p, eng, res=res)
    got = RS.issues(p)
    assert [i.action for i in got] == ['resolution', 'resolution'] and got[0].message == r.findings[0]['message']
    assert got[0].severity == 'warning' and got[0].uids == r.findings[0]['uids'] and got[0].where == slant['where']
    assert 'resolution' in rules.ISSUES18
    assert [i for i in rules._round17_issues(p, None) if i.action == 'resolution']
    # a threshold nothing fails: no findings
    st = RS.ResolutionSettings(issue_density=0.2)
    assert RS.run(p, eng, res=res, settings=st).findings == []
    # a project without visible cameras has none
    q = copy.deepcopy(p)
    for c in q.variant.cameras:
        c.visible = False
    assert RS.issues(q) == [] and RS.export_names(q) == []


def test_the_result_is_cached_on_the_design_and_settings(sample):
    p, eng, res = sample
    RS.clear_cache()
    assert RS.cached(p) is None
    a = RS.run(p, eng, res=res)
    assert RS.run(p, eng, res=res) is a and RS.cached(p) is a and RS.run(p, eng) is a     # without res: the same key
    assert RS.run(p, eng, res=res, use_cache=False) is not a
    k = RS.cache_key(p)
    assert k == RS.cache_key(p, RS.ResolutionSettings(), p.variant, res.cell, res.z)
    assert k != RS.cache_key(p, RS.ResolutionSettings(motion_blur_px=1.0))
    assert k != RS.cache_key(p, variant=p.variants[1])
    q = copy.deepcopy(p)
    q.variant.cameras[0].pitch += 1.0
    assert RS.cache_key(q) != k
    q = copy.deepcopy(p)
    q.roi.distance = 3.0
    assert RS.cache_key(q) != k
    q = copy.deepcopy(p)
    q.lenses[q.variant.cameras[0].lens_id].f_number = 2.8
    assert RS.cache_key(q) != k
    # cancelled: nothing is returned and nothing stored
    RS.clear_cache()
    assert RS.run(p, eng, res=res, cancel=lambda: True) is None and RS.cached(p) is None


def test_settings_change_the_numbers_the_way_physics_says(sample, study):
    p, eng, res = sample
    base = study.metrics
    blur = RS.run(p, eng, res=res, settings=RS.ResolutionSettings(motion_blur_px=3.0))
    assert blur.metrics['effective_ok_pct'] < base['effective_ok_pct'] - 20
    assert blur.metrics['along_ok_pct'] == base['along_ok_pct']                 # geometry does not move
    sharp = RS.run(p, eng, res=res, settings=RS.ResolutionSettings(defocus=False))
    assert sharp.metrics['effective_ok_pct'] > base['effective_ok_pct']
    assert all(c['roi_edge']['mtf_factor'] == pytest.approx(c['centre']['factor'], abs=1e-4) for c in sharp.cams)
    m10 = RS.run(p, eng, res=res, settings=RS.ResolutionSettings(criterion='mtf10'))
    assert m10.metrics['effective_ok_pct'] >= base['effective_ok_pct']
    low = RS.run(p, eng, res=res, settings=RS.ResolutionSettings(target_height_m=0.0))
    f = next(c for c in low.cams if c['tag'] == 'F')['roi_edge']
    assert f['vertical'] > 0 and f['vertical'] != next(c for c in study.cams if c['tag'] == 'F')['roi_edge']['vertical']


def test_a_lens_without_an_aperture_is_marked_assumed(sample):
    p, eng, _ = sample
    q = copy.deepcopy(p)
    lid = q.variant.cameras[0].lens_id
    q.lenses[lid] = copy.deepcopy(q.lenses[lid])
    q.lenses[lid].f_number = 0.0
    q.lenses[lid].focus_near_m = 0.0
    r = RS.run(q, eng)
    row = r.cams[0]
    assert row['inputs']['f_number'] == {'value': 2.0, 'status': 'assumed'}
    assert row['inputs']['focus']['distance_m'] is None and row['roi_edge']['blur_circle_um'] is None
    s = RS.summary(r)
    assert s['cameras'][0]['f_number']['status'] == 'assumed' and any('f/2' in a for a in s['assumed'])


def test_documents_and_files(sample, study, tmp_path):
    p, eng, res = sample
    doc = RS.to_doc(study, p)
    text = json.dumps(doc)
    assert doc['schema'] == RS.SCHEMA and json.loads(text)['variant'] == p.variant.name
    assert 'NaN' not in text and 'Infinity' not in text
    assert doc['assumptions'] and doc['limits'] and 'Jacobian' in doc['method'] and len(doc['cameras']) == 6
    assert doc['threshold_px_cm'] == 3.0 and doc['units']['density'] == 'px/cm'
    s = RS.summary(study)
    assert s['text'].startswith('100 % of the ROI reaches 3 px/cm on a target facing the camera, 45 % along the ground')
    assert len(json.dumps(s)) < 20000 and [c['tag'] for c in s['cameras']] == [c.tag for c in res.cams]
    paths = RS.export(study, p, str(tmp_path / 'out'))
    assert [os.path.basename(x) for x in paths] == list(RS.FILE_NAMES) == RS.export_names(p)
    cams = (tmp_path / 'out' / RS.FILE_NAMES[1]).read_text('utf-8').splitlines()
    assert cams[0].split(',') == list(RS.CAMERA_COLUMNS) and len(cams) == 7
    cells = (tmp_path / 'out' / RS.FILE_NAMES[2]).read_text('utf-8').splitlines()
    assert len(cells) == 1 + int(study.roi.sum()) and cells[0].startswith('x_m,y_m,analysis_camera,facing_px_cm')
    mtf = (tmp_path / 'out' / RS.FILE_NAMES[3]).read_text('utf-8').splitlines()
    assert mtf[0] == 'camera,nu_cy_mm,nu_cy_px,diffraction,pixel,lens,motion,system' and mtf[1].endswith(',1.0')
    png = (tmp_path / 'out' / RS.FILE_NAMES[4]).read_bytes()
    assert png[:8] == b'\x89PNG\r\n\x1a\n' and len(png) > 2000
    prev = RS.export_preview(RS.files(study, p))
    assert 'F: ROI edge facing' in prev and 'warning:' in prev


# ============================================================================ wiring: registry, batch, export, tool
def test_the_study_is_in_the_registry():
    from vantage.core import studies as ST
    s = ST.get('resolution')
    assert s is not None and s is ST.get('effective_resolution') and s.tool == 'get_effective_resolution'
    assert s.missing() == () and s.slot == 'resolution' and 'engine' in s.needs and 'analysis' in s.needs
    assert 'resolution' not in ST.problems() and not ST.problems().get('')
    p = samples.tigor_sample_project()
    assert s.settings(p) == RS.ResolutionSettings()


def test_batch_option(sample, tmp_path, capsys):
    from vantage import batch, batch18
    from vantage.mcp import batchrun
    assert 'effective_resolution' in batch18.ROUND18_OPTIONS and 'effective_resolution' in batch.ROUND18_OPTIONS
    assert batch._GOES_WITH[('resolution_motion_px', 'resolution_height')] == ('effective_resolution',)
    for flag in ('--effective-resolution', '--resolution-motion-px', '--resolution-height'):
        assert flag in batchrun.ALLOW
    args = batch.parser().parse_args(['x.vantage', '--effective-resolution'])
    assert args.effective_resolution == '-' and args.resolution_motion_px is None
    with pytest.raises(SystemExit, match='goes with --effective-resolution'):
        batch._modifiers(batch.parser().parse_args(['x.vantage', '--resolution-motion-px', '2']))
    p, eng, _ = sample
    out = tmp_path / 'er'
    args = batch.parser().parse_args(['x.vantage', '--effective-resolution', str(out), '--resolution-motion-px', '1'])
    helpers = {'out': batch._out, 'stamped': batch._stamped, 'progress': batch._progress_line}
    code = batch18.run_round18(p, eng, args, helpers)
    assert code == 3                                                  # the ground-slant finding
    assert sorted(os.listdir(out)) == sorted(RS.FILE_NAMES)
    doc = json.loads((out / RS.FILE_NAMES[0]).read_text('utf-8'))
    assert doc['settings']['motion_blur_px'] == 1.0 and doc['findings'][0]['kind'] == 'ground_slant'
    err = capsys.readouterr().err
    assert 'effective resolution: 100 % of the ROI reaches 3 px/cm' in err and 'along the ground' in err
    # a JSON file, and a variant with no visible camera
    one = tmp_path / 'one.json'
    args = batch.parser().parse_args(['x.vantage', '--effective-resolution', str(one)])
    assert batch18.run_round18(p, eng, args, helpers) == 3 and json.loads(one.read_text('utf-8'))['schema'] == RS.SCHEMA
    q = copy.deepcopy(p)
    for c in q.variant.cameras:
        c.visible = False
    assert batch18.run_round18(q, eng, args, helpers) == 2


def test_export_format(sample, tmp_path):
    from vantage.core import exporters as ex
    p, eng, res = sample
    f = ex.format_by_id('effective_resolution')
    assert f.multi and f.filename(p, p.variant) == [f'effective_resolution/{n}' for n in RS.FILE_NAMES]
    paths = ex.export(['effective_resolution'], p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert [os.path.relpath(x, tmp_path).replace(os.sep, '/') for x in paths] == f.filename(p, p.variant)
    rel, text, size = ex.preview('effective_resolution', p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert rel.endswith('effective_resolution/effective_resolution.json') and size > 1000
    assert '5 files' in text and 'F: ROI edge facing' in text


def test_assistant_and_mcp_tool(sample):
    from vantage.assistant import r18_tools, tools as T
    from vantage.mcp import service as SV
    p, eng, res = sample
    t = T.BY_NAME['get_effective_resolution']
    assert t in r18_tools.TOOLS_R18 and t.kind == 'compute' and SV.HINTS['get_effective_resolution'] == 'R'
    assert 'get_effective_resolution' in SV.BY_NAME
    tc = T.ToolContext(project=p.snapshot(), result=res, engine=eng)
    out = t.fn(tc)
    assert out['schema'] == RS.SCHEMA and len(out['cameras']) == 6 and out['findings'][0]['kind'] == 'ground_slant'
    assert json.loads(json.dumps(out)) == out and 'uids' not in out['findings'][0]
    one = t.fn(tc, camera='F', motion_blur_px=2.0)
    assert [c['tag'] for c in one['cameras']] == ['F']
    assert one['cameras'][0]['in_focus']['mtf50_of_nyquist'] < out['cameras'][0]['in_focus']['mtf50_of_nyquist']
    assert t.fn(tc, camera='nope')['error'].startswith('no visible camera')
    assert t.fn(tc, variant='nope')['error'].startswith('no variant')
    r18_tools.register(T)                                              # idempotent
    assert [x.name for x in T.TOOLS].count('get_effective_resolution') == 1


def test_docs_name_the_flags_settings_tool_and_schema():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cli = open(os.path.join(root, 'docs', 'command-line.md'), encoding='utf-8').read()
    for word in ('--effective-resolution', '--resolution-motion-px', '--resolution-height',
                 '`get_effective_resolution`'):
        assert word in cli, word
    fmt = open(os.path.join(root, 'docs', 'project-format.md'), encoding='utf-8').read()
    for k in RS.ResolutionSettings().to_dict():
        assert f'`{k}`' in fmt, k
    assert '`radtan`' in fmt
    schema_text = open(os.path.join(root, 'docs', 'project.schema.json'), encoding='utf-8').read()
    schema = json.loads(schema_text)
    assert schema['$defs']['lens']['properties']['radtan']['maxItems'] == 5 and '"resolution": {"type": "object"' \
        in schema_text
    doc = open(os.path.join(root, 'docs', 'effective-resolution.md'), encoding='utf-8').read()
    for word in ('Jacobian', 'MTF50', 'MTF10', 'Nyquist', 'assumed', 'f/2.0', 'Goodman', 'Boreman', 'Limits',
                 RS.SCHEMA, 'f·h/Z²'):
        assert word in doc, word


# ============================================================================ the two rig fixes
def test_the_kitti_library_lens_is_the_calibrated_one():
    from dataclasses import replace
    mods = {m.id: m for m in L.builtin_modules()}
    lenses = {x.id: x for x in L.builtin_lenses()}
    fx = {'00': 984.2439, '01': 989.5267, '02': 959.791, '03': 903.7596}          # K_xx of 2011-09-26, px
    mm = {n: f * 4.65e-3 for n, f in fx.items()}
    assert min(mm.values()) == pytest.approx(L.KITTI_LENS['range_mm'][0], abs=0.005)
    assert max(mm.values()) == pytest.approx(L.KITTI_LENS['range_mm'][1], abs=0.005)
    assert L.KITTI_LENS['grey_mm'] == pytest.approx((mm['00'] + mm['01']) / 2, abs=0.005)
    assert L.KITTI_LENS['colour_mm'] == pytest.approx((mm['02'] + mm['03']) / 2, abs=0.005)
    for lid, cams in (('kitti_4mm_mono', ('00', '01')), ('kitti_4mm', ('02', '03'))):
        ln = lenses[lid]
        m = mods[ln.module_id]
        for n in cams:                                                # within 3.1 % of each of its two units
            assert abs(ln.focal_mm - mm[n]) / mm[n] < 0.031
        raw = replace(m, width_px=1392, height_px=512)
        h = L.model_fov(raw, ln)[0]
        assert L.KITTI_LENS['h_field_deg'][0] <= h <= L.KITTI_LENS['h_field_deg'][1]     # 78.0° before the fix
        assert 2 * math.degrees(math.atan(696 * 4.65e-3 / 4.0)) == pytest.approx(77.95, abs=0.01)
        # the Kannala-Brandt terms follow the calibrated radial curve to under a pixel over the calibrated image
        it = resolve(raw, ln)
        th = np.linspace(0.01, math.radians(ln.max_half_deg), 200)
        r_kb = L.r_of_theta(th, ln.focal_mm, 'kannala_brandt', ln.kb)
        r_rt = L.r_of_theta(th, ln.focal_mm, 'rectilinear', radial=L.KITTI_LENS['radial'])
        assert np.abs(r_kb - r_rt).max() / it.pixel_mm < 0.7
        assert L.monotonic(ln.focal_mm, ln.kb, math.radians(ln.max_half_deg))
        assert 'calibration' in ln.note and 'One car on one day' in ln.note and ln.builtin
        # the whole calibrated image is inside the model's image circle
        u, v = _grid(it)
        _, tt = it.unproject(u, v)
        assert (tt <= it.max_theta + 1e-9).all()


@pytest.mark.slow
def test_the_nuscenes_front_camera_sits_on_the_roof_and_sees():
    from vantage.core import reference_rigs as RR
    p = RR.reference_project('nuscenes')
    rig = RR.by_id()['nuscenes']
    mesh = p.vehicle.mesh
    front, ref = p.variant.cameras[0], rig.cameras[0]
    assert front.name == 'CAM_FRONT' and ref.position_m[2] == pytest.approx(1.510958)
    # the published height is under this template's roof skin; the camera is raised onto it by the body's own height
    t, f = mesh.raycast(np.array([ref.position_m]), np.array([[0.0, 0.0, 1.0]]), faces_mask=mesh.occluder_faces())
    assert f[0] >= 0 and 0 < t[0] < RR.UNDER_SKIN_REACH_M
    roof_z = ref.position_m[2] + float(t[0])
    assert front.z == pytest.approx(roof_z + RR.SKIN_STANDOFF_M, abs=1e-4)
    assert (front.x, front.y) == pytest.approx(ref.position_m[:2], abs=1e-4)
    line = next(ln for ln in p.variant.note.split('\n') if ln.startswith('C1 CAM_FRONT'))
    assert 'raised 18 mm from the published z 1.511 m' in line and 'roof skin' in line
    # the other five are above the skin already: exactly as published
    for cam, r in zip(p.variant.cameras[1:], rig.cameras[1:]):
        assert (cam.x, cam.y, cam.z) == pytest.approx(r.position_m, abs=1e-4)
        assert RR.lift_out_of_roof(mesh, r.position_m)[1] == 0.0
    # the reference data itself is untouched, and a body-less project lifts nothing
    assert rig.cameras[0].position_m == (1.700791, 0.015946, 1.510958)
    assert RR.lift_out_of_roof(None, ref.position_m) == (tuple(ref.position_m), 0.0)
    # with the body in the way the camera now has a view; at the published height it has none
    eng = Engine()
    res = eng.analyse(p)
    assert int(res.cams[0].vis.sum()) > 500
    q = copy.deepcopy(p)
    q.variant.cameras[0].z = ref.position_m[2]
    assert int(Engine().analyse(q).cams[0].vis.sum()) == 0
