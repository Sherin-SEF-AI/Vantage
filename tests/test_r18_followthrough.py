"""Round 18 follow-through: the places that did not yet use the round's new foundations.

A. a rectilinear lens's radial and tangential terms (core.lens: Lens.radtan) in the modules that had their own
   closed-form pinhole; B. the rig's computer as data (core.platforms) in the exports, the capture defaults and the
   cable routes; C. a lidar's scan pattern (core.lidar_patterns) in the maps and simulated scans; D. errors that used
   to vanish; E. vantage.core importable without the layers above it; F. the security leftovers.
"""
import copy
import json
import math
import os

import numpy as np
import pytest

from vantage.core import lens as L
from vantage.core import samples
from vantage.core.lens import Lens, resolve

# ============================================================================ A. lens distortion terms everywhere
RADTAN = (-0.29, 0.11, 0.0011, -0.0007, -0.021)


def _distorted_project(radtan=RADTAN):
    """The sample's 4-camera variant with one camera on a rectilinear lens (all five terms, or none)."""
    p = copy.deepcopy(samples.tigor_sample_project())
    p.active_uid = p.variants[1].uid
    p.lenses['rt'] = Lens(id='rt', name='RT 4.4', module_id='sturdecam31', focal_mm=4.4, projection='rectilinear',
                          pp_offset_px=(6.5, -3.25), aspect=1.002, radtan=radtan)
    cam = p.variant.cameras[0]
    cam.lens_id, cam.module_id = 'rt', 'sturdecam31'
    return p, cam


def _rays(it, n=400, seed=0, inside=0.97):
    """Optical-frame unit rays inside the lens's field and the pixels core.lens gives them (the reference)."""
    rng = np.random.default_rng(seed)
    d, th = it.unproject(rng.uniform(0, it.width, n), rng.uniform(0, it.height, n))
    d = d[th <= it.max_theta * inside]
    u, v, _, ok = it.project_dirs(d)
    assert ok.all() and len(d) > n // 2
    return d, u, v


def _plumb_bob(K, D, d):
    """OpenCV's model written out (pixel centres on whole numbers), not core.lens's code."""
    k1, k2, p1, p2, k3 = D
    x, y = d[:, 0] / d[:, 2], d[:, 1] / d[:, 2]
    r2 = x * x + y * y
    g = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (K[0][0] * (x * g + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + K[0][2],
            K[1][1] * (y * g + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + K[1][2])


@pytest.fixture(scope='module')
def bent():
    """(project, camera, its resolved lens, rays, u, v) for the lens with terms."""
    p, cam = _distorted_project()
    it = resolve(p.module_for(cam), p.lens_for(cam))
    assert it.distorted
    return (p, cam, it) + _rays(it)


def _lens_block(p, cam, **settings):
    """The camera's 'lens' block and image entry of the simulator rig (core.simrig), without the remap tables."""
    from vantage.core import simrig as SR
    st = SR.SimSettings.from_dict(settings)
    rig = SR.build(p, st, tables=False)
    return next(c for c in rig.doc['cameras'] if c['tag'] == cam.tag)


def test_viewer_and_stack_exports_carry_the_five_terms(bent, tmp_path):
    """Foxglove / Rerun calibration, the NAVSIM distortion field and the pinhole formats' sidecar hold k1 k2 p1 p2 k3,
    and OpenCV's model with them gives core.lens's pixels."""
    import yaml
    from vantage.core import stack_exports as SE
    from vantage.core import viz_bridge as VB
    p, cam, it, d, u, v = bent
    model, D, approx = VB._distortion(it)
    assert model == 'plumb_bob' and D == list(RADTAN) and approx is False
    K = [[it.f_px, 0, it.cx - 0.5], [0, it.f_px * it.aspect, it.cy - 0.5], [0, 0, 1.0]]
    uu, vv = _plumb_bob(K, D, d)
    assert np.hypot(uu + 0.5 - u, vv + 0.5 - v).max() < 1e-9

    out = SE.export_stack(p, None, str(tmp_path), targets=('navsim', 'hugsim', 'lerobot'))
    nav = json.load(open(out['navsim'][0]))
    mine = [c for c in nav['cams'].values() if c['vantage_lens'] and c['vantage_lens']['camera'] == cam.tag]
    assert len(mine) == 1
    c = mine[0]
    assert c['distortion'] == pytest.approx(list(RADTAN)) and c['vantage_lens']['exact_in_distortion'] is True
    assert c['vantage_lens']['model'].startswith('plumb_bob') and c['vantage_lens']['coefficients'] == c['distortion']
    uu, vv = _plumb_bob(c['cam_intrinsic'], c['distortion'], d)
    assert np.hypot(uu + 0.5 - u, vv + 0.5 - v).max() < 1e-3                  # (the file's six decimals of K)
    # a fisheye's slot still says zeros there and its Kannala-Brandt terms in the sidecar
    other = [x for x in nav['cams'].values() if x['vantage_lens'] and x['vantage_lens']['camera'] != cam.tag]
    assert other and all(x['distortion'] == [0.0] * 5 and x['vantage_lens']['model'].startswith('kannala')
                         for x in other)
    # HUGSIM's pinhole cannot carry the terms: its header names the camera
    text = open(out['hugsim'][0]).read()
    slot = next(n for n, t in yaml.safe_load(text)['vantage']['slots'].items() if t == cam.tag)
    assert f'# {slot}: the lens has radial/tangential terms' in text and 'undistort' in text
    side = json.load(open(next(f for f in out['lerobot'] if f.endswith('vantage_calibration.json'))))
    assert any(x['lens']['coefficients'] == pytest.approx(list(RADTAN)) for x in side['cameras'].values())


def test_usd_and_ncore_carry_the_terms_and_read_back_to_the_same_pixels(bent):
    from vantage.core import usd_export as UX
    p, cam, it, d, u, v = bent
    r = UX.run(p, None, UX.UsdSettings(body=False, rig=False, housings=False, lidars=False, radars=False, rf=False))
    cu = next(c for c in r.cameras if c.tag == cam.tag)
    assert cu.distorted and cu.radtan == RADTAN and not cu.fisheye
    chk = {c['tag']: c for c in UX.check_cameras(r, p)}
    assert chk[cam.tag]['points'] > 100 and chk[cam.tag]['max_px'] < 1e-3      # read back from the text
    prims = UX.parse_usda(r.text)
    pr = prims[f'/Vehicle/Sensors/Cameras/{cu.prim}']
    a = pr['attrs']
    assert UX.OMNI_PINHOLE_API in pr['meta'] and UX.OMNI_FISHEYE_API not in pr['meta']
    got = [a[f'{UX.OMNI_PIN_NS}:{k}'] for k in ('k1', 'k2', 'p1', 'p2', 'k3')]
    assert got == pytest.approx(list(RADTAN)) and list(a['vantage:lens:radtan']) == pytest.approx(list(RADTAN))
    assert all(a[f'{UX.OMNI_PIN_NS}:{k}'] == 0 for k in ('k4', 'k5', 'k6', 's1', 's2', 's3', 's4'))
    # ... independently: OpenCV's model with those attributes
    K = [[a[UX.OMNI_PIN_NS + ':fx'], 0, a[UX.OMNI_PIN_NS + ':cx']],
         [0, a[UX.OMNI_PIN_NS + ':fy'], a[UX.OMNI_PIN_NS + ':cy']], [0, 0, 1]]
    uu, vv = _plumb_bob(K, got, d)
    assert np.hypot(uu + 0.5 - u, vv + 0.5 - v).max() < 1e-3
    assert any(cam.tag in n and 'radial/tangential' in n for n in r.notes)
    doc = UX.to_doc(r, p)
    entry = next(c for c in doc['cameras'] if c['tag'] == cam.tag)
    assert entry['radtan'] == list(RADTAN) and entry['pinhole_api'] == UX.OMNI_PINHOLE_API
    assert all('radtan' not in c for c in doc['cameras'] if c['tag'] != cam.tag)
    # NCore's opencv-pinhole: k1 k2 k3 in radial_coeffs, p1 p2 in tangential_coeffs
    meta = json.loads(next(v for k, v in r.ncore.items() if k.endswith('.zattrs') and f'camera_{cam.tag}' in k))
    par = meta['camera_model_parameters']
    assert meta['camera_model_type'] == 'opencv-pinhole'
    assert par['radial_coeffs'] == pytest.approx([RADTAN[0], RADTAN[1], RADTAN[4], 0, 0, 0])
    assert par['tangential_coeffs'] == pytest.approx([RADTAN[2], RADTAN[3]])


@pytest.mark.slow
def test_simulator_rig_ground_truth_and_ego_layers_project_through_the_terms(bent):
    """The rig file's lens block carries the terms; the bridge's box projection (core.groundtruth.project) and the ego
    layers' inverse (sim.ego_layers.lens_unproject) follow core.lens."""
    from vantage.core import groundtruth as GT
    from vantage.sim import ego_layers as EL
    p, cam, it, d, u, v = bent
    c = _lens_block(p, cam, image_scale=0.5)
    lens = c['lens']
    assert lens['model'] == 'lens' and lens['radtan'] == list(RADTAN)
    assert c['image']['distortion_model'] == 'plumb_bob' and c['image']['D'] == pytest.approx(list(RADTAN))
    w, h = lens['image_size']
    sx, sy = w / it.width, h / it.height
    uu, vv, th, ok = GT.project(lens, d * 7.0)
    assert ok.all() and np.hypot(uu - u * sx, vv - v * sy).max() < 1e-9
    dd, th2, ok2 = EL.lens_unproject(lens, uu, vv)
    assert ok2.all() and np.abs(dd - d).max() < 1e-7
    # behind the camera and past the top of the radial curve: not imaged
    far = np.array([[0.0, 0.0, -1.0], [math.sin(1.4), 0.0, math.cos(1.4)]])
    assert not GT.project(lens, far)[3].any()
    # rectified images of that lens are a plain pinhole through K (as a fisheye's are), with zero D
    r = _lens_block(p, cam, image_scale=0.5, undistort=True)
    assert r['lens']['model'] == 'pinhole' and 'radtan' not in r['lens'] and r['image']['D'] == [0.0] * 5
    uu, vv, _, ok = GT.project(r['lens'], d)
    K = np.asarray(r['lens']['K'], float)
    assert np.allclose(uu, K[0, 0] * d[:, 0] / d[:, 2] + K[0, 2] + 0.5)


def test_the_bridges_numpy_only_copies_agree_with_the_lens_module():
    """core.groundtruth ships to CARLA's Python as a plain file (packaging/release.BRIDGE_SOURCES) and may import
    nothing of core but mathutil: its radial/tangential functions are copies of core.lens's, the same to the bit."""
    from vantage.core import groundtruth as GT
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-0.9, 0.9, 500), rng.uniform(-0.6, 0.6, 500)
    for rt in (RADTAN, (-0.37, 0.19, 0.0, 0.0, -0.06), (0.0, 0.0, 1e-3, -2e-3, 0.0), (0.05, 0.0, 0.0, 0.0, 0.0)):
        a, b = GT.radtan_distort(x, y, rt), L.radtan_distort(x, y, rt)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert GT.radtan_limit(rt) == min(L.radial_limit(L.radial_of(rt)), L._TAN_MAX)
        got, want = GT.radtan_undistort(a[0], a[1], rt), L.radtan_undistort(a[0], a[1], rt)
        assert all(np.array_equal(g, w) for g, w in zip(got, want))
    assert GT.RADTAN_TOL == L.UNDISTORT_TOL
    import ast
    tree = ast.parse(open(GT.__file__, encoding='utf-8').read())
    rel = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level]
    assert not rel, rel                                               # (numpy and the standard library alone)


def test_log_replay_camera_model_and_rasteriser_project_through_the_terms(bent):
    torch = pytest.importorskip('torch')
    from vantage.core import splat_raster as SRA
    from vantage.core import splat_reproject as SP
    p, cam, it, d, u, v = bent
    w, h = it.width // 4, it.height // 4
    m = SP.CamModel.from_intrinsics(it, w, h)
    assert m.distorted and m.radtan == RADTAN and m.scaled(w * 2, h * 2).radtan == RADTAN
    assert m.to_dict()['radtan'] == list(RADTAN)
    uu, vv, th, ok = m.project(d * 3.0)
    assert ok.all() and np.hypot(uu - u / 4, vv - v / 4).max() < 1e-9
    dd, th = m.pixel_dirs(uu, vv)
    assert np.abs(dd - d).max() < 1e-7
    proj = m.projector()
    tu, tv, tok = proj(torch.tensor(d * 3.0, dtype=torch.float64))
    assert bool(tok.all()) and np.hypot(tu.numpy() - u / 4, tv.numpy() - v / 4).max() < 1e-9
    rays, rok = SRA.projector_rays(proj, w, h, dtype=torch.float64, device='cpu')
    rays, rok = rays.numpy(), rok.numpy()
    ru, rv, _, _ = it.project_dirs(rays[rok])
    U, V = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    assert rok.mean() > 0.9 and np.hypot(ru / 4 - U.ravel()[rok], rv / 4 - V.ravel()[rok]).max() < 1e-6
    # the model built from a rig file's lens block is the same one
    m2 = SP.CamModel.from_lens_block(_lens_block(p, cam, image_scale=0.25)['lens'])
    assert m2.radtan == RADTAN and np.hypot(m2.project(d)[0] - uu, m2.project(d)[1] - vv).max() < 1e-6
    # a model without terms has no such key and takes the closed form
    plain = SP.CamModel.from_intrinsics(resolve(p.module_for(cam), Lens(id='q', focal_mm=4.4,
                                                                        projection='rectilinear')), w, h)
    assert not plain.distorted and 'radtan' not in plain.to_dict() and plain.projector().radtan is None


def test_gradient_refinement_projects_and_measures_density_through_the_terms(bent):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from vantage.core import diff_optim as DO
    from vantage.core.mathutil import BODY_TO_OPTICAL
    p, cam, it, d, u, v = bent
    T = torch
    me = SimpleNamespace(T=T, s=1.0, cdat=[{'intr': it}], B=T.tensor(BODY_TO_OPTICAL, dtype=T.float64),
                         _clear=lambda k, dirs, dist: T.ones_like(dist))
    rng = 5.0
    P = T.tensor((d * rng) @ BODY_TO_OPTICAL, dtype=T.float64)          # camera at the origin, body axes = world's
    seen, dens, tu, tv, dist = DO.Surrogate._look(me, 0, T.eye(3, dtype=T.float64), T.zeros(3, dtype=T.float64), P)
    assert np.hypot(tu.numpy() - u, tv.numpy() - v).max() < 1e-7
    th = np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])
    assert np.allclose(dens.numpy(), it.density_px_per_cm(th, rng), rtol=1e-9)
    # the torch copies of r(θ) and its slope agree with core.lens, with and without radial terms
    t = np.linspace(0.01, float(it.max_theta), 50)
    for radial in (it.radial, None):
        assert np.allclose(DO._r_t(T, T.tensor(t), it.f_mm, 'rectilinear', it.kb, radial).numpy(),
                           L.r_of_theta(t, it.f_mm, 'rectilinear', it.kb, radial))
        assert np.allclose(DO._dr_t(T, T.tensor(t), it.f_mm, 'rectilinear', it.kb, radial).numpy(),
                           L.dr_dtheta(t, it.f_mm, 'rectilinear', it.kb, radial))


def test_edge_watchdog_lens_table_carries_radial_and_tangential_terms(bent):
    from vantage.edge.config import RadialLens
    p, cam, it, d, u, v = bent
    doc = RadialLens.from_intrinsics(it)
    assert doc['tangential'] == [RADTAN[2], RADTAN[3]]
    lens = RadialLens(json.loads(json.dumps(doc)))
    uu, vv, ok = lens.project(d)
    assert ok.all() and np.hypot(uu + 0.5 - u, vv + 0.5 - v).max() < 0.02      # (256 samples, 5 decimals of r)
    dd, th = lens.unproject(uu, vv)
    assert np.degrees(np.arccos(np.clip(np.sum(dd * d, 1), -1, 1))).max() < 2e-3
    assert RadialLens(lens.to_dict()).tangential == lens.tangential
    # radial terms only: an ordinary table (no extra key), still exact
    it2 = resolve(p.module_for(cam), Lens(id='r', focal_mm=4.4, projection='rectilinear',
                                          radtan=(RADTAN[0], RADTAN[1], 0.0, 0.0, RADTAN[4])))
    d2, u2, v2 = _rays(it2)
    doc2 = RadialLens.from_intrinsics(it2)
    assert 'tangential' not in doc2
    uu, vv, ok = RadialLens(doc2).project(d2)
    assert np.hypot(uu + 0.5 - u2, vv + 0.5 - v2).max() < 0.02


def test_smaller_readers_of_the_lens_carry_the_terms(bent):
    """Ray-map metadata, the sample dataset's D, a recording's scaled intrinsics, the ray caches' keys and the
    image circle drawn on the exposure page."""
    from vantage.core import dataset as DSET
    from vantage.core import exporters as EX
    from vantage.core import exposure as XP
    from vantage.core import perf_model as PM
    from vantage.core import plucker as PL
    from vantage.core import synth
    p, cam, it, d, u, v = bent
    assert PL._intr_summary(it)['radtan'] == list(RADTAN)
    ctx = EX._context(p, None, EX.ExportOptions(frame='rear_axle'))
    cm = next(m for m in ctx.models if m.cam.uid == cam.uid)
    assert DSET._camera_setup(p, cm, 0.5, False)[3:] == ('plumb_bob', pytest.approx(list(RADTAN)))
    assert DSET._camera_setup(p, cm, 0.5, True)[3:] == ('plumb_bob', [0.0] * 5)     # rectified: an exact pinhole
    # the perception studies' pixel density reads the radial terms, as the lens's own density does
    from vantage.core import perception as PR
    th = np.linspace(0.02, float(it.max_theta) * 0.95, 40)
    assert np.allclose(PR._angular_px(it, th), it.density_px_per_cm(th, 1.0) * 100.0, rtol=1e-12)
    bare = resolve(p.module_for(cam), Lens(id='q0', focal_mm=4.4, projection='rectilinear', aspect=1.002))
    assert not np.allclose(PR._angular_px(it, th), PR._angular_px(bare, th), rtol=1e-3)
    assert bare.radial is None and np.allclose(PR._angular_px(bare, th), np.sqrt(      # the plain forms, as before
        L.dr_dtheta(th, bare.f_mm, 'rectilinear', bare.kb) / bare.pixel_mm
        * L.r_of_theta(th, bare.f_mm, 'rectilinear', bare.kb) / bare.pixel_mm / np.sin(th) * bare.aspect),
        rtol=1e-14)
    half = PM._scaled(it, it.width // 2, it.height // 2)
    assert half.radtan == RADTAN
    hu, hv, _, _ = half.project_dirs(d)
    assert np.hypot(hu * 2 - u, hv * 2 - v).max() < 1e-9
    # two lenses that differ only in their terms do not share cached rays
    plain = resolve(p.module_for(cam), Lens(id='q', focal_mm=4.4, projection='rectilinear',
                                            pp_offset_px=(6.5, -3.25), aspect=1.002))
    a, b = synth.pixel_rays(it, 64, 48)[0], synth.pixel_rays(plain, 64, 48)[0]
    assert np.abs(a - b).max() > 1e-3
    info = XP._image_info(it, np.eye(3), None)
    want = float(L.r_of_theta(it.max_theta, it.f_mm, 'rectilinear', it.kb, it.radial)) / it.pixel_mm
    flat = json.dumps(info, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    assert f'{want:.6g}'[:6] in flat or any(abs(float(x) - want) < 1e-6 for x in _numbers(info))


def _numbers(o):
    if isinstance(o, dict):
        for x in o.values():
            yield from _numbers(x)
    elif isinstance(o, (list, tuple)):
        for x in o:
            yield from _numbers(x)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield o


def test_kitti_raw_import_is_the_calibrations_own_model_with_its_tangential_terms(tmp_path):
    """reference_rigs.kitti_project(image='raw'): rectilinear with D's five terms (was a Kannala-Brandt fit of the
    radial curve to 0.3 px, the tangential terms dropped)."""
    from vantage.core import reference_rigs as RR
    K = np.array([[984.2, 0, 690.0], [0, 980.8, 233.2], [0, 0, 1.0]])
    D = np.array([-0.3728, 0.2037, 0.0022, 0.0018, -0.0723])
    cal = {'source': 'unit-test', 'calib_time': '', 'names': ['cam00'], 'velo': None,
           'cameras': {'00': {'K': K, 'D': D, 'S': np.array([1392.0, 512.0]), 'R': np.eye(3), 'T': np.zeros(3),
                              'model': 'plumb_bob', 'S_rect': None, 'R_rect': None, 'P_rect': None}},
           'velo_to_cam': {'R': np.eye(3), 'T': np.zeros(3)}}
    try:
        p = RR.kitti_project(cal, image='raw', velo_xyz=(0.0, 0.0, 0.0))
    except (KeyError, TypeError):
        pytest.skip('kitti_project needs fields this hand-made calibration lacks')
    cam = p.variant.cameras[0]
    ln = p.lens_for(cam)
    assert ln.projection == 'rectilinear' and ln.radtan == pytest.approx(tuple(D)) and 'exact' in ln.note
    it = resolve(p.module_for(cam), ln)
    d, u, v = _rays(it)
    uu, vv = _plumb_bob(K, D, d)
    assert np.hypot(uu + 0.5 - u, vv + 0.5 - v).max() < 1e-9


# ---------------------------------------------------------------------------- nothing changes without the terms
def _poison(monkeypatch):
    """Make every radial/tangential code path raise: a lens without terms must never reach one."""
    def boom(*a, **k):
        raise AssertionError('a lens without distortion terms reached the radtan code')
    for name in ('radtan_distort', 'radtan_undistort', 'radtan_jacobian', 'radial_limit'):
        monkeypatch.setattr(L, name, boom)
    from vantage.core import groundtruth as GT
    for name in ('radtan_distort', 'radtan_undistort', 'radtan_limit'):          # the bridge's own copies
        monkeypatch.setattr(GT, name, boom)


@pytest.mark.slow
def test_a_project_without_terms_takes_none_of_the_new_paths(monkeypatch, tmp_path):
    """The sample (fisheyes) and the sample with a plain rectilinear lens: every converted module gives what it gave
    before the terms existed (no new key, zeros where zeros were, the closed forms), without touching the new code."""
    import torch
    from vantage.core import groundtruth as GT
    from vantage.core import plucker as PL
    from vantage.core import splat_reproject as SP
    from vantage.core import stack_exports as SE
    from vantage.core import usd_export as UX
    from vantage.core import viz_bridge as VB
    from vantage.edge.config import RadialLens
    from vantage.sim import ego_layers as EL
    projects = (_distorted_project(radtan=L.RADTAN0), (samples.tigor_sample_project(), None))
    _poison(monkeypatch)                # (after the projects: the library's KITTI lens has radial terms of its own)
    for p, cam in projects:
        cams = [c for c in p.variant.cameras if c.visible]
        for c in cams:
            it = resolve(p.module_for(c), p.lens_for(c))
            assert not it.distorted and it.radial is None
            model, D, _ = VB._distortion(it)
            if it.projection == 'rectilinear':
                assert (model, D) == ('plumb_bob', [0.0] * 5) and all(type(x) is float for x in D)
            assert 'radtan' not in PL._intr_summary(it)
            doc = RadialLens.from_intrinsics(it)
            assert 'tangential' not in doc and 'tangential' not in RadialLens(doc).to_dict()
            m = SP.CamModel.from_intrinsics(it, 96, 64)
            assert 'radtan' not in m.to_dict() and m.projector().radtan is None
            d, th = it.unproject(np.array([it.width * 0.4]), np.array([it.height * 0.6]))
            u0, v0, _, _ = it.project_dirs(d)
            uu, vv, _, ok = m.project(d)
            assert ok.all() and abs(uu[0] - u0[0] * 96 / it.width) < 1e-9
            tu, tv, _ = m.projector()(torch.tensor(d, dtype=torch.float64))
            assert abs(float(tu[0]) - uu[0]) < 1e-6
        r = UX.run(p, None, UX.UsdSettings(body=False, rig=False, housings=False, rf=False))
        assert UX.OMNI_PINHOLE_API not in r.text and 'vantage:lens:radtan' not in r.text
        assert not any('radial/tangential' in n for n in r.notes)
        assert 'radtan' not in json.dumps(UX.to_doc(r, p)) and 'pinhole_api' not in json.dumps(UX.to_doc(r, p))
        for k, vv in r.ncore.items():
            if k.endswith('.zattrs') and b'opencv-pinhole' in vv:
                par = json.loads(vv)['camera_model_parameters']
                assert par['radial_coeffs'] == [0.0] * 6 and par['tangential_coeffs'] == [0.0, 0.0]
        out = SE.export_stack(p, None, str(tmp_path / p.variant.name.replace(' ', '_')), targets=('navsim', 'hugsim'))
        nav = json.load(open(out['navsim'][0]))
        for c in nav['cams'].values():
            if c['vantage_lens']:
                assert c['distortion'] == [0.0] * 5
                assert c['vantage_lens']['model'] in ('pinhole (no distortion)', 'kannala_brandt (cv2.fisheye k1..k4)')
        assert 'radial/tangential' not in open(out['hugsim'][0]).read()
        if cam is not None:
            c = _lens_block(p, cam, image_scale=0.25)
            assert 'radtan' not in c['lens'] and c['image']['D'] == [0.0] * 5 and c['lens']['model'] == 'lens'
            r2 = _lens_block(p, cam, image_scale=0.25, undistort=True)
            assert r2['lens']['model'] == 'lens'            # a plain rectilinear lens is its own rectified image
            it = resolve(p.module_for(cam), p.lens_for(cam))
            d, u, v = _rays(it)
            uu, vv, _, ok = GT.project(c['lens'], d)
            assert ok.all() and np.hypot(uu - u * 0.25, vv - v * 0.25).max() < 1e-9
            dd, _, ok = EL.lens_unproject(c['lens'], uu, vv)
            assert ok.all() and np.abs(dd - d).max() < 1e-9


# ============================================================================ B. compute platforms everywhere
def _jetson_doc(p, tmp_path, name='j'):
    from vantage.core import exporters as EX
    out = tmp_path / name
    paths = EX.export(['jetson_json'], p, None, EX.ExportOptions(out_dir=str(out)))
    return json.load(open(paths[0]))


def test_default_platform_exports_and_routes_as_before(tmp_path):
    """The sample (one Jetson, 2 × 4 ports): the Jetson camera config's layout, port texts, device names and cable
    estimates are the fixed ones Vantage wrote before the platform was data."""
    from vantage.core import capture as CAP
    from vantage.core import edge_daemon as ED
    from vantage.core import exporters as EX
    from vantage.core import harness as HN
    from vantage.core import power as PW
    from vantage.core import rules
    p = samples.tigor_sample_project()
    doc = _jetson_doc(p, tmp_path)
    assert list(doc) == ['schema', 'platform', 'project', 'variant', 'exported', 'ecu', 'deserializers', 'notes',
                         'cameras', 'provenance'][:len(doc)]
    assert doc['platform'] == EX.PLATFORM == 'Jetson AGX Orin'
    assert doc['deserializers'] == [{'id': 'A', 'ports': [1, 2, 3, 4]}, {'id': 'B', 'ports': [5, 6, 7, 8]}]
    assert doc['notes'] == ['device is a guess: assumes /dev/videoN enumerates in GMSL port order (port N -> '
                            '/dev/video<N-1>).', 'routed_m is the planned cable route including the service loop.']
    assert 'units' not in doc
    lay = EX.platforms.layout(p)
    for c in doc['cameras']:
        port = c['port']
        assert 'unit' not in c
        if port:
            assert (c['deserializer'], c['link']) == EX._port_parts(port) == EX._port_parts(port, lay)
            assert c['device'] == f'/dev/video{port - 1}' == CAP.default_spec(port) == CAP.default_spec(port, p)
            assert EX._port_text(port, lay) == EX._port_text(port)
    e = p.ecu
    for cam in p.variant.cameras:
        man = abs(cam.x - e.x) + abs(cam.y - e.y) + abs(cam.z - e.z)
        assert rules.route_length(p, cam, routed=False) == float(man * e.route_factor + e.service_loop_m
                                                                 + cam.route_extra_m)
        assert rules.unit_position(p, cam) == (None, (e.x, e.y, e.z))
        if cam.port:
            assert ED.source_of(p, cam, ED.EdgeSettings())[1] == f'GMSL port {cam.port}'
    res = HN.run(p, routed=False)
    assert 'units' not in res.compute and 'further_compute_units' not in HN.to_doc(res, p)
    assert EX.jetson_unavailable(p) == ''


def _two_units(p=None):
    """The sample with a second recorder in the boot (an x86 PC with 8 more ports) and one camera moved to it."""
    from vantage.core import platforms as PL
    p = p or samples.tigor_sample_project()
    e = p.ecu
    PL.add_unit(p, 'x86_ipc_gmsl2_2x4', name='Recorder 2', location='Boot', pos=(e.x - 2.5, e.y + 0.3, e.z + 0.2))
    cam = p.variant.cameras[0]
    first_port = cam.port
    cam.port = 11                                              # unit 2, deserializer 2A, link 3
    return p, cam, first_port


def test_two_units_ports_devices_and_cables_follow_the_cameras_own_unit(tmp_path):
    from vantage.core import capture as CAP
    from vantage.core import edge_daemon as ED
    from vantage.core import exporters as EX
    from vantage.core import harness as HN
    from vantage.core import platforms as PL
    from vantage.core import power as PW
    from vantage.core import rules
    p0 = samples.tigor_sample_project()
    before = {c.uid: rules.route_length(p0, c, routed=False) for c in p0.variant.cameras}
    p, cam, _ = _two_units()
    lay = PL.layout(p)
    u2 = lay.units[1]
    assert PL.device_unit(p, cam).index == 2 and PL.kind_of(u2.platform) == 'other'
    assert PL.kind_of(lay.units[0].platform) == 'jetson'
    assert EX._port_parts(11, lay) == ('2A', 3) and EX._port_text(11, lay) == '11 · 2A3'
    assert EX._port_text(40, lay) == '40 · no such port' and EX._port_parts(0, lay) == (None, None)
    assert CAP.default_spec(11, p) == '/dev/video2' and CAP.default_spec(3, p) == '/dev/video2'
    assert ED.source_of(p, cam, ED.EdgeSettings()) == ('/dev/video2', 'GMSL port 11 on Recorder 2')
    # the cable estimate runs to unit 2's position; the other cameras' are untouched
    e = p.ecu
    man = abs(cam.x - u2.pos[0]) + abs(cam.y - u2.pos[1]) + abs(cam.z - u2.pos[2])
    assert rules.route_length(p, cam, routed=False) == pytest.approx(man * e.route_factor + e.service_loop_m
                                                                     + cam.route_extra_m)
    assert rules.route_length(p, cam, routed=False) != pytest.approx(before[cam.uid])
    for c in p.variant.cameras[1:]:
        assert rules.route_length(p, c, routed=False) == before[c.uid]
    assert rules.route_text(p, cam).endswith('Recorder 2 (boot)')
    # the harness: that camera's run ends at Recorder 2, the others at the first unit
    res = HN.run(p, routed=False)
    runs = {r['uid']: r for r in res.runs if r['what'] != 'power'}
    assert runs[cam.uid]['to'] == 'Recorder 2'
    assert np.allclose(runs[cam.uid]['path'][-1], u2.pos) and not np.allclose(runs[cam.uid]['path'][-1],
                                                                             res.compute['pos'])
    other = p.variant.cameras[1]
    assert runs[other.uid]['to'] == e.name and np.allclose(runs[other.uid]['path'][-1], res.compute['pos'])
    doc = HN.to_doc(res, p)
    assert [u['name'] for u in doc['further_compute_units']] == ['Recorder 2']
    assert doc['compute_box']['name'] == e.name
    # ... routed along the body too (the whole harness, and the one-device route the Issues list asks for)
    routed = HN.run(p, routed=True)
    rr = {r['uid']: r for r in routed.runs if r['what'] != 'power'}
    assert routed.routed and rr[cam.uid]['to'] == 'Recorder 2' and np.allclose(rr[cam.uid]['path'][-1], u2.pos)
    assert np.allclose(rr[other.uid]['path'][-1], routed.compute['pos'])
    p.analysis.harness = dict(getattr(p.analysis, 'harness', None) or {}, enabled=True)
    assert rules.route_length(p, cam) == pytest.approx(rr[cam.uid]['length_m'], rel=1e-9)
    assert rules.route_text(p, cam).endswith('Recorder 2')
    p.analysis.harness = dict(p.analysis.harness, enabled=False)
    # a lidar that names unit 2 in its port text is powered and cabled from there
    v = next(v for v in p.variants if v.sensors)
    lid = next(s for s in v.sensors if s.kind == 'lidar')
    near = PW.route_length(p, lid)
    lid.port = '2:eth0'
    far = abs(lid.x - u2.pos[0]) + abs(lid.y - u2.pos[1]) + abs(lid.z - u2.pos[2])
    assert PW.route_length(p, lid) == pytest.approx(far * e.route_factor + e.service_loop_m) != pytest.approx(near)
    # the Jetson camera config: both units, devices only on the Jetson
    jd = _jetson_doc(p, tmp_path)
    assert [d['id'] for d in jd['deserializers']] == ['A', 'B', '2A', '2B']
    assert jd['deserializers'][2]['ports'] == [9, 10, 11, 12]
    assert [(u['unit'], u['jetson'], u['ports']) for u in jd['units']] == [(1, True, [1, 8]), (2, False, [9, 16])]
    row = next(c for c in jd['cameras'] if c['tag'] == cam.tag)
    assert (row['port'], row['deserializer'], row['link'], row['unit'], row['device']) == (11, '2A', 3, 2, None)
    assert any('Recorder 2' in n and 'not a Jetson' in n for n in jd['notes'])
    on1 = next(c for c in jd['cameras'] if c['unit'] == 1)
    assert on1['device'] == f'/dev/video{on1["port"] - 1}'


def test_sixteen_port_jetson_and_a_platform_that_is_not_a_jetson(tmp_path, capsys):
    from vantage.core import exporters as EX
    from vantage.core import platforms as PL
    p = samples.tigor_sample_project()
    PL.set_platform(p, 'jetson_agx_orin_gmsl2_4x4')
    cam = p.variant.cameras[0]
    cam.port = 14
    doc = _jetson_doc(p, tmp_path)
    assert doc['platform'] == 'Jetson AGX Orin' and doc['ecu']['ports'] == 16 and 'units' not in doc
    assert [(d['id'], d['ports'][0], d['ports'][-1]) for d in doc['deserializers']] == \
        [('A', 1, 4), ('B', 5, 8), ('C', 9, 12), ('D', 13, 16)]
    row = next(c for c in doc['cameras'] if c['tag'] == cam.tag)
    assert (row['deserializer'], row['link'], row['device']) == ('D', 2, '/dev/video13')
    assert EX._port_text(14, PL.layout(p)) == '14 · D2'
    # an x86 PC: the export says why it is not written, in the preview, the export call and batch mode
    q = samples.tigor_sample_project()
    PL.set_platform(q, 'x86_ipc_gmsl2_2x4')
    why = EX.jetson_unavailable(q)
    assert 'is for a Jetson' in why and 'x86 industrial PC' in why
    with pytest.raises(ValueError, match='is for a Jetson'):
        EX.export(['jetson_json'], q, None, EX.ExportOptions(out_dir=str(tmp_path / 'x')))
    assert not (tmp_path / 'x' / 'jetson_cameras.json').exists()
    with pytest.raises(ValueError, match='is for a Jetson'):       # ... and nothing else of the same call is written
        EX.export(['ros_camera_info', 'jetson_json'], q, None, EX.ExportOptions(out_dir=str(tmp_path / 'y')))
    assert not (tmp_path / 'y').exists() or not os.listdir(tmp_path / 'y')
    assert EX.preview('jetson_json', q, None, EX.ExportOptions(out_dir=str(tmp_path / 'x')))[1].startswith(
        'Not available: The Jetson camera config is for a Jetson')
    # a platform of the project's own that does not say what it is: written, with a note to check
    r = samples.tigor_sample_project()
    pid = PL.define_platform(r, {'name': 'Bench box', 'deserializers': [{'ports': 4, 'link': 'GMSL2'}]})
    PL.set_platform(r, pid)
    assert PL.kind_of(PL.find(r, pid)) == 'unknown' and EX.jetson_unavailable(r) == ''
    for c in r.variant.cameras:
        c.port = c.port if c.port <= 4 else 0
    rd = _jetson_doc(r, tmp_path, 'r')
    assert any('check that it is a Jetson' in n for n in rd['notes'])


# ============================================================================ C. lidar scan patterns everywhere
def _data_rig():
    p = samples.tigor_sample_project()
    p.active_uid = next(v for v in p.variants if 'Data rig' in v.name).uid
    return p


def _lidar_of(p):
    return next(s for s in p.variant.sensors if s.kind == 'lidar')


def _as_model(p, mid):
    """A copy of the project whose lidar is one of core.lidar_patterns' generic models."""
    from vantage.core import lidar_patterns as LP
    q = copy.deepcopy(p)
    m = LP.generic_model(mid)
    q.sensor_models[m.id] = m
    _lidar_of(q).model_id = m.id
    return q


def _dump(o):
    return json.dumps(o, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))


@pytest.mark.slow
def test_default_rings_are_counted_and_simulated_as_before_everywhere(monkeypatch):
    """The sample's data rig (an OS1-128: even rings) through every converted place, with the pattern hooks in place
    and taken out again (as tests/test_r18_lidar_patterns.py does for the first three): the same bytes."""
    from vantage.core import drivescene as DS
    from vantage.core import fmcw_lidar as FL
    from vantage.core import lidar_calib as LC
    from vantage.core import lidar_patterns as LP
    from vantage.core import occupancy as OC
    from vantage.core import research_maps as RM
    from vantage.core import sensor_coverage as SC
    from vantage.core.analysis import Engine
    p, eng = _data_rig(), Engine()
    lid = _lidar_of(p)
    m = p.sensor_model_for(lid)
    scene = DS.build_scene('urban', 30.0, 2.0, 1)

    def figures():
        cr = SC.run(p, eng)
        cov = {'doc': SC.to_doc(cr, p), 'summary': SC.summary(cr)}
        P = np.array([[8.0, 1.0, 0.6], [20.0, -3.0, 1.0], [-6.0, 0.5, 0.4]])
        occ = OC.lidar_samples(lid, m, lid.pos().astype(float), P, 0.4)
        assoc = [{k: v for k, v in row.items()} for row in RM.lidar_camera_association(p, eng)]
        D, el, C, J = FL.scan_dirs(lid, m, 4000)
        sun = FL.blinded_points_per_frame(lid, m, np.array([0.94, 0.0, 0.342]), 1e-3)
        sw = DS.LidarSim(p, eng, lid).sweep(scene, 0.3, seed=3)
        ok, margin, rings = LC._check_poses(_calib_ctx(p, eng), np.array([[6.0, 0.5, 1.0], [12.0, -2.0, 1.2]]),
                                            np.tile(np.eye(3)[[1, 2, 0]].T, (2, 1, 1)))
        return (_dump(cov), _dump(occ), _dump(assoc), _dump([D, el, C, J, sun]),
                _dump({k: v for k, v in sw.items()}), _dump([ok, margin, rings, LC._spacing(m, 10.0),
                                                           LC.off_grid(m)]))
    with_hooks = figures()
    monkeypatch.setattr(LP, 'counter', lambda model: None)             # as the code was before the hooks
    monkeypatch.setattr(LP, 'cell_sr', lambda model, default: default)
    without = figures()
    assert with_hooks == without
    assert all(len(x) > 20 for x in with_hooks) and len(with_hooks[0]) > 100_000
    assert json.loads(with_hooks[4])['rays'] == m.n_channels() * m.columns()


def _calib_ctx(p, eng):
    """The calibration planner's pose-check context for the project's first camera and lidar."""
    from vantage.core import lidar_calib as LC
    from vantage.core import sensors as S
    cam = next(c for c in p.variant.cameras if c.visible)
    lid = _lidar_of(p)
    W, H = LC.LidarCalibSettings().board_size()
    return {'W': W, 'H': H, 'C': cam.pos().astype(float), 'L': lid.pos().astype(float), 'RL': S.rotation(lid),
            'intr': resolve(p.module_for(cam), p.lens_for(cam)), 'W2O': LC.world_to_optical(cam),
            'm': p.sensor_model_for(lid), 'world': None, 'cube_c': None, 'cube_l': None}


def _ground_counts(lid, model, seconds, x0, y0, cell, n, cube=None):
    """Points per cell a lidar's generated pattern puts on the flat ground in `seconds` (cube: the vehicle's
    occlusion cube from the lidar, None = nothing in the way)."""
    from vantage.core import lidar_patterns as LP
    from vantage.core import sensor_coverage as SC
    from vantage.core import sensors as S
    D, _ = LP.pattern_directions(model, 0.0, seconds)
    Dv = D @ S.rotation(lid).T
    pos = lid.pos().astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(Dv[:, 2] < -1e-9, -pos[2] / Dv[:, 2], np.inf)
    ok = np.isfinite(t) & (t <= model.range_m) & (t >= model.range_min_m)
    if cube is not None:
        depth = cube.lookup(Dv)[0].astype(float)
        ok &= ~((depth > SC.OWN_MOUNT_M) & (depth < t))
    G = pos + Dv[ok] * t[ok, None]
    ix, iy = np.floor((G[:, 0] - x0) / cell).astype(int), np.floor((G[:, 1] - y0) / cell).astype(int)
    g = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    return np.bincount(iy[g] * n + ix[g], minlength=n * n).reshape(n, n).astype(float)


@pytest.mark.slow
def test_coverage_ground_density_and_blocked_share_follow_the_pattern():
    """A rosette and a raster lidar: each traced beam stands for the pattern's own points, so the ground density map
    agrees with binning generated points, the frame's points are the pattern's, and the blocked share weighs the
    beams by where the points go."""
    from vantage.core import lidar_patterns as LP
    from vantage.core import sensor_coverage as SC
    from vantage.core.analysis import Engine
    eng = Engine()
    for mid, tol in (('generic_rosette70', 0.12), ('generic_raster120x25', 0.08)):
        q = _as_model(_data_rig(), mid)
        lid = _lidar_of(q)
        m = q.sensor_model_for(lid)
        L = SC.lidar_view(q, lid)
        W = L.beam_points()
        pc = LP.counter(m)
        assert W is not None and W.shape == L.blocked.shape
        assert float(W.sum()) == pytest.approx(pc.per_frame, rel=0.03)     # the traced grid holds the whole frame
        res = SC.run(q, eng)
        li = res.lidars[0]
        assert li.points_per_frame == pytest.approx(pc.per_frame)
        x0, y0, cell = res.grid
        n = res.density.shape[0]
        frames = 40
        cube = eng.cube(lid.pos(), eng.vehicle_geom(q))
        cnt = _ground_counts(lid, m, frames * pc.window_s, x0, y0, cell, n, cube) / frames / cell ** 2
        # compare over blocks of cells the vehicle does not shadow: well ahead of the car, both sides
        xs = (np.arange(n) + 0.5) * cell + x0
        ys = (np.arange(n) + 0.5) * cell + y0
        ahead = (xs >= 9.0) & (xs <= 19.0)
        for side in ((ys > -4.0) & (ys < 0.0), (ys > 0.0) & (ys < 4.0)):
            a, b = float(res.density[np.ix_(side, ahead)].sum()), float(cnt[np.ix_(side, ahead)].sum())
            assert b > 50 and a == pytest.approx(b, rel=tol), (mid, a, b)
        behind = xs < -6.0
        assert float(res.density[:, behind].sum()) == 0.0 == float(cnt[:, behind].sum())
        # the weighted blocked share is a share, and is what the weights say
        assert 0.0 <= li.blocked <= 1.0
        Lc = SC.lidar_view(q, lid, cube)
        Wc = Lc.beam_points()
        assert li.blocked == pytest.approx(float((Lc.blocked * Wc).sum() / Wc.sum()))
        doc = SC.to_doc(res, q)
        assert doc['lidars'][0]['points_per_frame'] == round(pc.per_frame)
    # a rosette is dense on its axis: its blocked share is not the plain mean over the traced grid
    q = _as_model(_data_rig(), 'generic_rosette70')
    lid = _lidar_of(q)
    lid.z, lid.x, lid.pitch = 1.0, 1.2, 0.0                       # low behind the bonnet: the body is in the way
    vg = eng.vehicle_geom(q)
    L = SC._Lidar(lid, q.sensor_model_for(lid), eng.cube(lid.pos(), vg))
    W = L.beam_points()
    if L.blocked.any() and not L.blocked.all():
        b_all, per_row, bsec, baz = SC._weighted_blocked(L.blocked, W, np.zeros(L.blocked.shape, int), ['all'],
                                                         np.zeros(L.blocked.shape, int))
        assert b_all == pytest.approx(bsec['all']) and b_all != pytest.approx(float(L.blocked.mean()), abs=1e-6)
        assert np.all((per_row >= 0) & (per_row <= 1)) and baz[0] == pytest.approx(b_all)


def test_occupancy_and_the_association_map_count_a_pattern_lidar_by_its_density():
    from vantage.core import lidar_patterns as LP
    from vantage.core import occupancy as OC
    from vantage.core import research_maps as RM
    from vantage.core import sensors as S
    from vantage.core.analysis import Engine
    q = _as_model(_data_rig(), 'generic_rosette70')
    lid = _lidar_of(q)
    m = q.sensor_model_for(lid)
    pos = lid.pos().astype(float)
    P = np.array([[14.0, 0.5, 1.0], [14.0, 6.0, 1.0], [-10.0, 0.0, 1.0]])
    a = 1.0
    n = OC.lidar_samples(lid, m, pos, P, a)
    assert n[0] > n[1] > 0 and n[2] == 0.0                       # dense on the axis, thinner off it, none behind
    # against generated points through the same angular box, 6 s of them
    pc = LP.counter(m)
    D, _ = LP.pattern_directions(m, 0.0, 6.0)
    az, el = np.degrees(np.arctan2(D[:, 1], D[:, 0])), np.degrees(np.arcsin(np.clip(D[:, 2], -1, 1)))
    qs = S.to_sensor(lid, P)
    for k in (0, 1):
        r, rh = np.linalg.norm(qs[k]), math.hypot(qs[k, 0], qs[k, 1])
        azc, elc = math.degrees(math.atan2(qs[k, 1], qs[k, 0])), math.degrees(math.atan2(qs[k, 2], rh))
        phi = math.atan2(P[k, 1] - pos[1], P[k, 0] - pos[0])
        wh = a * (abs(math.cos(phi)) + abs(math.sin(phi)))
        dphi = math.degrees(wh / rh)
        delv = math.degrees((a * math.cos(math.radians(elc)) + wh * abs(math.sin(math.radians(elc)))) / r)
        inside = (np.abs(az - azc) <= dphi / 2) & (np.abs(el - elc) <= delv / 2)
        assert n[k] * 6.0 / pc.window_s == pytest.approx(float(inside.sum()), rel=0.15), k
    # the lidar-camera association map: the pattern's density on the ground, none where the rosette does not look
    rows = RM.lidar_camera_association(q, Engine())
    row = next(r for r in rows if r['tag'] == lid.tag)
    assert len(row['points']) > 50 and np.all(row['lidar_pts_m2'] > 0)
    rel = row['points'][:, :2] - pos[:2]
    bearing = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    assert np.abs(bearing).max() <= 36.0                          # inside the 70° cone's footprint
    k = int(np.argmin(np.hypot(row['points'][:, 0] - 14.0, row['points'][:, 1])))
    Pk = row['points'][k]
    t = float(np.linalg.norm(Pk - pos))
    qk = S.to_sensor(lid, Pk[None])[0]
    want = float(pc.per_steradian(math.degrees(math.atan2(qk[1], qk[0])),
                                  math.degrees(math.asin(qk[2] / t)))) * pos[2] / t ** 3
    assert row['lidar_pts_m2'][k] == pytest.approx(want, rel=1e-6)


def test_fmcw_study_and_simulated_sweeps_fire_the_patterns_own_points():
    from vantage.core import dataset as DSET
    from vantage.core import drivescene as DS
    from vantage.core import fmcw_lidar as FL
    from vantage.core import lidar_patterns as LP
    from vantage.core import sensors as S
    q = _as_model(_data_rig(), 'generic_rosette70')
    lid = _lidar_of(q)
    m = q.sensor_model_for(lid)
    pat = LP.pattern_of(m)
    axis = S.rotation(lid)[:, 0]
    half = math.radians(pat.fov_deg / 2 + 0.5)
    D, el, bands, n = FL.scan_dirs(lid, m, 3000)
    assert n == len(D) == 3000 and bands <= FL.PATTERN_BANDS + 2 and len(el) == n
    assert np.allclose(np.linalg.norm(D, axis=1), 1.0) and np.all(D @ axis >= math.cos(half))
    few, _, _, n_all = FL.scan_dirs(lid, m, 10 ** 7)
    assert n_all == len(few) == pytest.approx(pat.points_per_s * pat.integration_s, rel=0.01)
    pc = LP.counter(m)
    on_axis = FL.blinded_points_per_frame(lid, m, axis, 2e-3)
    reach = FL.SUN_HALF_RAD + 2e-3
    assert on_axis == int(round(float(pc.per_steradian(0.0, 0.0)) * math.pi * reach ** 2)) and on_axis >= 0
    assert FL.blinded_points_per_frame(lid, m, -axis, 2e-3) == 0
    # the whole FMCW study still runs on it
    res = FL.run(q, None, FL.settings_of(q) if hasattr(FL, 'settings_of') else None)
    assert res is not None
    # simulated sweeps: this sweep's own points, each with its firing time; a rosette's next sweep differs
    sim = DS.LidarSim(q, None, lid)
    assert sim.pattern is not None and sim.C == 1
    scene = DS.build_scene('urban', 30.0, 2.0, 1)
    a = sim.sweep(scene, 0.0, noise_m=0.0, seed=1)
    b = sim.sweep(scene, sim.period, noise_m=0.0, seed=1)
    assert a['rays'] == pytest.approx(pat.points_per_s * sim.period, rel=0.01) and len(a['xyz']) > 1000
    assert np.all(a['ring'] == 0) and np.all((a['t'] >= 0) & (a['t'] < sim.period)) and np.all(np.diff(a['t']) >= 0)
    da = a['xyz'] / np.linalg.norm(a['xyz'], axis=1, keepdims=True)
    assert np.all(da[:, 0] >= math.cos(half))                    # sensor frame: inside the cone about +x
    # every return lies along one of the directions the pattern fires in that sweep
    ref, T = LP.pattern_directions(m, 0.0, sim.period)
    idx = np.searchsorted(T, a['t'].astype(float) - 1e-7)
    idx = np.clip(idx, 0, len(T) - 1)
    near = np.minimum(np.linalg.norm(ref[idx] - da, axis=1),
                      np.linalg.norm(ref[np.clip(idx + 1, 0, len(T) - 1)] - da, axis=1))
    assert np.percentile(near, 99) < 1e-3
    assert len(a['xyz']) != len(b['xyz']) or not np.allclose(a['xyz'], b['xyz'])
    assert sim.C == 1 and sim._one_sweep is False                # the shared simulator is not changed by a sweep
    # ... and the same sweep again gives the same points (deterministic)
    a2 = sim.sweep(scene, 0.0, noise_m=0.0, seed=1)
    assert np.array_equal(a['xyz'], a2['xyz'])
    est = DSET.estimate(q, DSET.DatasetSettings.from_dict({'duration_s': 1.0}))
    assert est['ok'] and est['lidar_beams'] == pytest.approx(pat.points_per_s * 1.0, rel=0.15)


def test_calibration_planner_and_captures_key_on_the_pattern():
    from vantage.core import lidar_calib as LC
    from vantage.core import lidar_patterns as LP
    from vantage.core import sensors as S
    p = _data_rig()
    ring_model = p.sensor_model_for(_lidar_of(p))
    assert not LC.off_grid(ring_model)
    livox = next(m for m in S.builtin_sensor_models() if m.is_lidar and m.scan == 'nonrepetitive')
    assert LC.off_grid(livox) and LP.counter(livox) is None       # a library model without a description: its word
    ros, ras = LP.generic_model('generic_rosette70'), LP.generic_model('generic_raster120x25')
    assert LC.off_grid(ros) and LC.off_grid(ras)
    assert LC._spacing(ros, 10.0) == pytest.approx(10.0 * math.sqrt(LP.counter(ros).mean_cell_sr()))
    # the planner: a raster needs its lines across the board, a rosette only points on it
    cen = np.array([[9.0, 0.3, 1.2]])
    Rs = np.tile(np.eye(3)[[1, 2, 0]].T, (1, 1, 1))
    out = {}
    for mid in ('generic_rosette70', 'generic_raster120x25'):
        q = _as_model(p, mid)
        ctx = _calib_ctx(q, None)
        cam = next(c for c in q.variant.cameras if c.visible)
        Rs = LC._facing_many(cen, ctx['C'], (0.0, 0.0, 0.0)) if hasattr(LC, '_facing_many') else Rs
        out[mid] = LC._check_poses(ctx, cen, Rs)
    ras_m = LP.generic_model('generic_raster120x25')
    lines_per_deg = LP.pattern_of(ras_m).lines / (ras_m.v_max - ras_m.v_min)
    H = LC.LidarCalibSettings().board_size()[1]
    q = _as_model(p, 'generic_raster120x25')
    r = float(np.linalg.norm(cen[0] - _lidar_of(q).pos()))
    expect = lines_per_deg * math.degrees(2 * math.atan2(H / 2, r))
    assert out['generic_raster120x25'][2][0] == pytest.approx(expect, abs=expect * 0.25 + 1)
    assert out['generic_raster120x25'][2][0] >= LC.MIN_RINGS


@pytest.mark.slow
def test_simulated_board_captures_are_the_patterns_points():
    from vantage.core import lidar_calib as LC
    from vantage.core import lidar_patterns as LP
    from vantage.core.analysis import Engine
    q = _as_model(_data_rig(), 'generic_rosette70')
    lid = _lidar_of(q)
    m = q.sensor_model_for(lid)
    cam = next(c for c in q.variant.cameras if c.visible and c.tag == 'F') if any(
        c.tag == 'F' for c in q.variant.cameras) else next(c for c in q.variant.cameras if c.visible)
    st = LC.LidarCalibSettings.from_dict({'poses': 2})
    poses, _ = LC.plan_poses(q, cam, lid, st, Engine())
    caps = LC.simulate(q, Engine(), cam, lid, poses[:2], st)
    pat = LP.pattern_of(m)
    half = math.radians(pat.fov_deg / 2 + 1.0)
    for cap in caps:
        xyz = np.asarray(cap.points if hasattr(cap, 'points') else cap.cloud)[:, :3]
        d = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
        assert len(xyz) > 500 and np.all(d[:, 0] >= math.cos(half))
        assert len(xyz) <= pat.points_per_s * pat.integration_s * 1.01
    a, b = (np.asarray(c.points if hasattr(c, 'points') else c.cloud)[:, :3] for c in caps)
    assert len(a) != len(b) or not np.allclose(a, b)             # the second capture is a later frame of the rosette


def test_edit_project_attaches_and_clears_a_scan_pattern():
    from vantage.core import lidar_patterns as LP
    from vantage.mcp import edits as E
    p = _data_rig()
    lid = _lidar_of(p)
    builtin_id = lid.model_id
    assert p.sensor_models[builtin_id].builtin
    desc = {'kind': 'rosette', 'fov_deg': 70.0, 'rotor_hz': [120.0, -77.3], 'deflection_deg': [17.5, 17.5],
            'points_per_s': 100000, 'sources': {'rotor_hz': 'assumed: not stated by the maker'}}
    op = {'op': 'set', 'target': 'sensor_model', 'id': builtin_id, 'props': {'scan_pattern': desc}}
    touched, lines = E.apply(p, [op])
    new = f'{builtin_id}_pattern'
    assert touched == ['library'] and new in lines[0] and 'copy' in lines[0] and 'rosette' in lines[0]
    assert LP.raw_pattern(p.sensor_models[builtin_id]) == {} and p.sensor_models[builtin_id].builtin
    made = p.sensor_models[new]
    assert not made.builtin and LP.pattern_of(made).kind == 'rosette' and LP.counter(made) is not None
    assert LP.raw_pattern(made)['rotor_hz'] == [120.0, -77.3]
    # the sensor takes it in the same call or a later one; the project file keeps it
    E.apply(p, [{'op': 'set', 'target': 'sensor', 'id': lid.tag, 'props': {'model_id': new}}])
    from vantage.core.project import Project
    again = Project.from_data(json.loads(json.dumps(p.to_json(), default=str)))
    assert LP.pattern_of(again.sensor_model_for(_lidar_of(again))).kind == 'rosette'
    # a second copy gets its own id; a model of the project's own is changed in place, and cleared again
    _, lines = E.apply(p, [op])
    assert f'{builtin_id}_pattern2' in lines[0]
    ras = {'kind': 'raster', 'lines': 64, 'interlace': 2}
    touched, lines = E.apply(p, [{'op': 'set', 'target': 'sensor_model', 'id': new, 'props': {'scan_pattern': ras}}])
    assert 'copy' not in lines[0] and LP.pattern_of(p.sensor_models[new]).kind == 'raster'
    touched, lines = E.apply(p, [{'op': 'set', 'target': 'sensor_model', 'id': new, 'props': {'scan_pattern': None}}])
    assert touched == ['library'] and 'cleared' in lines[0] and LP.is_default(p.sensor_models[new])
    assert LP.PATTERN_KEY not in (p.sensor_models[new].params or {})

    def bad(ref, props, match):
        snap = copy.deepcopy(p)
        with pytest.raises(E.EditError, match=match):
            E.apply(snap, [{'op': 'set', 'target': 'sensor_model', 'id': ref, 'props': props}])
    bad(new, {'scan_pattern': None}, 'no scan-pattern description to clear')
    bad('no_such', {'scan_pattern': desc}, 'no sensor model')
    radar = next(k for k, m in p.sensor_models.items() if m.kind == 'radar')
    bad(radar, {'scan_pattern': desc}, 'only a lidar')
    bad(new, {'scan_pattern': desc, 'range_m': 500}, 'scan_pattern alone')
    bad(new, {'scan_pattern': 'rosette'}, 'an object')
    bad(new, {'scan_pattern': {'kind': 'spiral'}}, 'kind: one of')
    bad(new, {'scan_pattern': dict(desc, wobble=1)}, 'unknown key wobble')
    bad(new, {'scan_pattern': dict(desc, lines=40)}, 'lines is not a figure of a rosette')
    bad(new, {'scan_pattern': dict(desc, rotor_hz=[50, 50])}, 'not equal')
    bad(new, {'scan_pattern': {'kind': 'rosette'}}, 'rotor_hz')
    bad(new, {'scan_pattern': dict(desc, fov_deg=float('nan'))}, 'finite')
    bad(new, {'scan_pattern': dict(desc, deflection_deg=[10, -3])}, 'two positive numbers')
    bad(new, {'scan_pattern': {'kind': 'rings', 'az_offsets_deg': [0.0, 1.0]}}, 'one number per channel')
    bad(new, {'scan_pattern': dict(desc, sources={'x': 'y' * 5000})}, 'at most')
    bad(None, {'scan_pattern': desc}, 'no sensor model')


# ============================================================================ D. errors that used to vanish
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# files left out of the check (none since round 18's wave 2 gave the window's handlers their reasons too)
D_NOT_MINE = ()


def test_every_silent_handler_says_why():
    """`except Exception: pass` is allowed only with the reason on the except line (a best-effort clean-up, an
    optional library): a new one without a comment fails here."""
    import re
    bare = []
    for root, _, names in os.walk(os.path.join(REPO, 'vantage')):
        for n in names:
            if not n.endswith('.py'):
                continue
            path = os.path.join(root, n)
            rel = os.path.relpath(path, REPO).replace(os.sep, '/')
            if rel.startswith(D_NOT_MINE):
                continue
            lines = open(path, encoding='utf-8').read().split('\n')
            for i, line in enumerate(lines[:-1]):
                if re.match(r'\s*except Exception:\s*$', line) and re.match(r'\s*pass\s*$', lines[i + 1]):
                    bare.append(f'{rel}:{i + 1}')
    assert not bare, f'silent handlers without a reason: {bare}'


def test_failures_that_change_a_result_are_logged(monkeypatch, caplog):
    import logging
    from vantage.assistant import agent as AG
    from vantage.core import cleaning as CL
    from vantage.core import credentials as CR
    from vantage.core import exposure as EXP
    from vantage.core import requirements as RQ
    from vantage.core import viz_bridge as VB

    def boom(*a, **k):
        raise RuntimeError('made to fail')
    p = samples.tigor_sample_project()
    # the dirt scores: empty as before, but no longer without a word (round 20: worked out by exposure.dirt_scores,
    # the dirt alone, rather than the whole exposure study)
    monkeypatch.setattr(EXP, 'dirt_scores', boom)
    with caplog.at_level(logging.WARNING):
        assert CL.dirt_scores(p) == {}
    rec = [r for r in caplog.records if 'dirt score' in r.getMessage()]
    assert rec and rec[0].exc_info and rec[0].levelno == logging.WARNING
    caplog.clear()
    # a study whose requirements cannot be proposed: the others still are, and the log names it
    def good(project, v):
        return []
    boom.__name__ = 'failing_study'
    monkeypatch.setattr(RQ, '_EXTRA_PLAN', [boom, good])
    with caplog.at_level(logging.WARNING):
        assert RQ._plan_extras(p, p.variant) == []
    assert any('failing_study' in r.getMessage() and r.exc_info for r in caplog.records)
    caplog.clear()
    # text for a model: a password is masked even when the masking module fails
    monkeypatch.setattr(CR, 'mask', boom)
    with caplog.at_level(logging.ERROR):
        out = AG.mask('stream rtsp://admin:hunter2@10.0.0.7:554/live and https://u:p@host/x')
    assert 'hunter2' not in out and 'rtsp://admin:***@10.0.0.7:554/live' in out and 'https://u:***@host/x' in out
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)
    caplog.clear()
    # the live Foxglove server: a topic that cannot be published is reported once, the others keep going
    class Chan:
        def __init__(self, fail):
            self.fail, self.n = fail, 0

        def log(self, msg, log_time=0):
            self.n += 1
            if self.fail:
                raise ValueError('bad message')

    class Server:
        def stop(self):
            raise RuntimeError('already stopped')
    chans = {'/a': Chan(True), '/b': Chan(False)}
    with caplog.at_level(logging.DEBUG):
        live = VB.FoxgloveLive(Server(), chans, [('/a', 's', {}), ('/b', 's', {})], period_s=0.01)
        import time
        t0 = time.time()
        while chans['/b'].n < 3 and time.time() - t0 < 5:
            time.sleep(0.01)
        live.stop()
        live.thread.join(2)
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and '/a' in r.getMessage()]
    assert len(warned) == 1 and chans['/a'].n >= 3 and chans['/b'].n >= 3
    assert any(r.levelno == logging.DEBUG and 'stopping the server' in r.getMessage() for r in caplog.records)


def test_robust_perception_and_detection_failures_say_why(monkeypatch, caplog):
    """The two files the first pass could not touch: a figure that falls back is logged with its traceback, and the
    optional-library handlers take only what an absent library raises."""
    import logging
    import ssl
    import sys
    import types
    from vantage.core import detection as DT
    from vantage.core import perf_model as PM
    from vantage.core import robust_perception as RP
    from vantage.core import simcampaign as SC
    from vantage.core import thermo_vib as TV

    def boom(*a, **k):
        raise RuntimeError('made to fail')
    p = samples.tigor_sample_project()
    # the hand-set vibration: without the half-car model the pitch turns about x = 0, as before, but it is said
    monkeypatch.setattr(TV, 'half_car', boom)
    st = RP.RobustSettings(vib_from='custom')
    with caplog.at_level(logging.WARNING):
        src = RP.resolve_sources(p, st, [c.tag for c in p.variant.cameras][:1])
    assert src['vibration'].shared['cg_x'] == 0.0
    rec = [r for r in caplog.records if 'half-car' in r.getMessage()]
    assert rec and rec[0].exc_info and rec[0].levelno == logging.WARNING and rec[0].name == RP.__name__
    caplog.clear()
    # an interval that cannot be worked out: None as before, with a line in the log
    assert RP._wilson(3, 10) is not None and not caplog.records
    monkeypatch.setattr(SC, 'wilson', boom)
    with caplog.at_level(logging.WARNING):
        assert RP._wilson(3, 10) is None
    assert any('interval' in r.getMessage() and r.exc_info for r in caplog.records)
    caplog.clear()
    # the records store: one record that fails is named, the others are still stored and counted
    seen = []

    def add(doc, store=None):
        if doc['id'] == 'bad':
            raise ValueError('not a record')
        seen.append(doc['id'])
    monkeypatch.setattr(PM, 'add_record', add)
    with caplog.at_level(logging.WARNING):
        out = RP.store_records(types.SimpleNamespace(records=[{'id': 'a'}, {'id': 'bad'}, {'id': 'b'}]))
    assert out['stored'] == 2 and seen == ['a', 'b']
    rec = [r for r in caplog.records if 'bad' in r.getMessage()]
    assert len(rec) == 1 and rec[0].exc_info and rec[0].levelno == logging.WARNING
    # certifi is optional: without it the system's certificates are used; another kind of failure is not hidden
    monkeypatch.setitem(sys.modules, 'certifi', None)
    assert isinstance(DT._ssl_context(), ssl.SSLContext)
    monkeypatch.setitem(sys.modules, 'certifi', types.SimpleNamespace(where=lambda: '/nonexistent/cacert.pem'))
    assert isinstance(DT._ssl_context(), ssl.SSLContext)
    monkeypatch.setitem(sys.modules, 'certifi', types.SimpleNamespace(where=boom))
    with pytest.raises(RuntimeError):
        DT._ssl_context()


# ============================================================================ E. core without the layers above it
E_UPPER = ('vantage.ui', 'vantage.assistant', 'vantage.mcp')
# Modules of vantage.core that cannot even be IMPORTED without the layers above or without Qt. Empty: keep it so.
E_IMPORT_NEEDS_UPPER: dict = {}
# Modules of vantage.core that still import a layer above INSIDE a function (the module imports, the function does
# not run without that layer). The list may only shrink: take a module out when its import is gone.
E_LAZY_UPPER: dict = {}         # (rig_perception's region maps took the UI's colour maps: now core.colormaps)
# ... and those that use Qt inside a function (an optional use: a PDF drawn with Qt's painter, QSettings read for a
# folder the user chose, the Qt version in the provenance block). They import and compute without Qt.
E_LAZY_QT = {
    'automation',                                   # ensure_app: the watch loop's QApplication (PDF exports)
    'exporters_pdf', 'requirements', 'sotif', 'framing',                # PDFs and pictures drawn with Qt's painter
    'camera_labels',                                # the label sheet: an A4 PDF drawn with Qt's painter
    'exporters_names',                              # QSettings: whether the external detector is approved here
    'mesh', 'occlusion',                            # a silhouette rasterised with QPainter where Qt is there
    'critical_carla', 'detection_eval', 'rig_perception', 'simcampaign',     # QSettings: a folder the user chose
    'provenance',                                   # the Qt version, for the provenance block
}


def _core_modules():
    import pkgutil
    import vantage.core as C
    return sorted(m.name for m in pkgutil.iter_modules(C.__path__))


@pytest.mark.subprocess
@pytest.mark.slow
def test_every_core_module_imports_without_ui_assistant_mcp_or_qt():
    import subprocess
    import sys
    code = (
        "import importlib, json, sys\n"
        "for name in ('vantage.ui', 'vantage.assistant', 'vantage.mcp', 'PyQt6'):\n"
        "    sys.modules[name] = None\n"
        "bad = {}\n"
        "for m in json.loads(sys.argv[1]):\n"
        "    try:\n"
        "        importlib.import_module('vantage.core.' + m)\n"
        "    except BaseException as e:\n"
        "        bad[m] = f'{type(e).__name__}: {e}'\n"
        "loaded = sorted(k for k in sys.modules if k.split('.')[0] == 'PyQt6' and sys.modules[k] is not None\n"
        "                or k.startswith(('vantage.ui', 'vantage.assistant', 'vantage.mcp'))\n"
        "                and sys.modules[k] is not None)\n"
        "print(json.dumps({'bad': bad, 'loaded': loaded}))\n")
    mods = _core_modules()
    assert len(mods) > 100
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    out = subprocess.run([sys.executable, '-c', code, json.dumps(mods)], capture_output=True, text=True, timeout=600,
                         env=env, cwd=REPO)
    assert out.returncode == 0, out.stderr[-3000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got['loaded'] == [], got['loaded']
    assert set(got['bad']) == set(E_IMPORT_NEEDS_UPPER), got['bad']


@pytest.mark.slow
def test_core_imports_of_the_layers_above_are_on_the_list():
    """Every import statement in vantage/core, wherever it stands (also inside a function): one that names the UI,
    the assistant, the MCP server or Qt must be on the lists above."""
    import ast
    upper, qt = {}, set()
    for m in _core_modules():
        path = os.path.join(REPO, 'vantage', 'core', m + '.py')
        if not os.path.isfile(path):
            continue
        for node in ast.walk(ast.parse(open(path, encoding='utf-8').read())):
            names = []
            if isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level == 2:                                     # from ..x import y  ->  vantage.x
                    names = [f'vantage.{base}' if base else f'vantage.{a.name}' for a in node.names]
                elif node.level == 0:
                    names = [base]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.Call) and getattr(node.func, 'attr', getattr(node.func, 'id', '')) in (
                    'import_module', '__import__') and node.args and isinstance(node.args[0], ast.Constant):
                names = [str(node.args[0].value)]
            for n in names:
                top = '.'.join(n.split('.')[:2])
                if top in E_UPPER:
                    upper.setdefault(m, set()).add(top)
                if n.split('.')[0] == 'PyQt6':
                    qt.add(m)
    assert upper == E_LAZY_UPPER, upper
    assert qt == E_LAZY_QT, sorted(qt)


@pytest.mark.gui
def test_the_designer_and_the_watch_loop_work_through_core_alone():
    """core.rig_designer writes the design log and hashes its approval records without the assistant; the forms are
    the assistant's own (the same objects, the same hash); core.automation loads the fonts through a registered hook."""
    from vantage.assistant import copilot as CP
    from vantage.assistant import memory as MEM
    from vantage.core import automation as AU
    from vantage.core import design_log as DL
    from vantage.core import rig_designer as RD
    assert MEM.new_entry is DL.new_entry and MEM.add is DL.add and MEM.clean is DL.clean
    assert MEM.entries is DL.entries and MEM.KINDS is DL.KINDS and MEM.MAX_ENTRIES == DL.MAX_ENTRIES == 500
    opt = {'rig': {'cams': [1, 2.5, 'é'], 'x': None}, 'changes': ['add lidar L2', 'move F'], 'label': 'B'}
    body = {'rig': opt['rig'], 'changes': opt['changes'], 'label': 'B'}
    assert RD.option_sha256(opt) == CP.sha256(body) == RD._record_sha256(body)
    assert RD._record_sha256({'when': {1, 2}}) == CP.sha256({'when': {1, 2}})          # (str for what JSON cannot hold)
    import re
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', RD._utc_now()) and len(RD._utc_now()) == len(CP.utc_now())
    p = samples.tigor_sample_project()
    rec = RD.approve(p, opt)
    assert rec['sha256'] == CP.sha256(body) and RD.settings_of(p).approvals[-1]['option'] == 'B'
    # the fonts: an argument first, then what the UI registered, then core's own loader
    calls = []
    AU.ensure_app(lambda: calls.append('arg'))
    old = AU._FONT_LOADER
    try:
        AU.register_font_loader(lambda: calls.append('hook'))
        AU.ensure_app()
        AU.register_font_loader(None)
        AU.ensure_app()                                           # core's own: the files of vantage/resources/fonts
    finally:
        AU.register_font_loader(old)
    assert calls == ['arg', 'hook']
    from vantage.ui import theme
    assert AU._FONT_LOADER is theme.load_fonts or old is None     # the UI registers itself when it is imported
    # the palette and the colour maths are core's; the UI's module hands on the same objects
    from vantage.core import colormaps as CC
    from vantage.ui import colormaps as UC
    assert UC.ramp is CC.ramp and UC.BLUE is CC.BLUE and UC.DIVERGING is CC.DIVERGING and UC.hex_rgb is CC.hex_rgb
    assert np.array_equal(UC.diverging('light'), CC.ramp(CC.DIVERGING['light'], 257))
    from PyQt6.QtGui import QFontDatabase
    assert 'IBM Plex Mono' in QFontDatabase.families()


# ============================================================================ F. security leftovers
def _plan_in(p, work, monkeypatch):
    """A one-step plan (the load-case study) approved in project p; returns the record."""
    from vantage import workdir
    from vantage.assistant import copilot as CP
    from vantage.sim import server as SIM
    monkeypatch.setattr(workdir, 'default', lambda: str(work))
    monkeypatch.setattr(SIM, 'port_open', lambda *a, **k: False)
    monkeypatch.setattr(CP, 'mem_available_gb', lambda: 30.0)
    val = {'key': 'study', 'value': json.dumps('load_cases'), 'source': 'request', 'reason': 'asked'}
    plan = CP.build(p, [{'kind': 'study', 'label': 'Load cases', 'values': [val]}], 'Study', '', working_dir=str(work))
    rec, errors = CP.approve(p, plan, working_dir=str(work))
    assert rec is not None, errors
    return rec


def test_an_approval_names_its_project_file(tmp_path, monkeypatch):
    """A record approved in one project file is not an approval in another on the same computer: copied by hand, or
    the project saved under another name. It reads "approve again here" there, and approving it there binds it there."""
    import hashlib
    import hmac
    from vantage.assistant import copilot as CP
    from vantage.core.project import Project
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'cfg'))
    work = tmp_path / 'work'
    work.mkdir()
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    a = samples.tigor_sample_project()
    a.save(str(tmp_path / 'a' / 'rig.vantage'))
    rec = _plan_in(a, work, monkeypatch)
    CP.add_record(a, rec)
    a.save(a.path)                                                      # (the record is in the file now)
    assert rec['approval']['scheme'] == CP.APPROVAL_SCHEME == 'hmac-sha256/2'
    assert CP.verify(rec, a) and CP.approval_state(rec, a) == 'approved' and CP.approval_note(rec, a) == ''
    assert str(tmp_path) not in json.dumps(rec)                         # the path is signed, not written down
    # the same file through a symbolic link, or loaded again: the same project
    os.symlink(tmp_path / 'a', tmp_path / 'link')
    again = Project.load(str(tmp_path / 'link' / 'rig.vantage'))
    assert CP.verify(CP.find(again, rec['id']), again)
    # the project saved under another name (the record goes with it): not approved there
    b = Project.load(str(tmp_path / 'a' / 'rig.vantage'))
    b.save(str(tmp_path / 'b' / 'other.vantage'))
    rb = CP.find(b, rec['id'])
    assert CP.intact(rb) and not CP.verify(rb, b) and CP.approval_state(rb, b) == 'elsewhere'
    assert CP.approval_note(rb, b) == CP.ELSEWHERE
    ok, why = CP.gate(b, CP.ticket(rb, 0), 'study', rb['steps'][0]['settings'])
    assert not ok and 'another project file' in why
    assert CP.gate(a, CP.ticket(rec, 0), 'study', rec['steps'][0]['settings'])[0]
    # no project named, or one never saved: not this approval's either
    assert not CP.verify(rec) and not CP.verify(rec, samples.tigor_sample_project())
    # approving it again in b (after the user said yes) binds it to b, and to b alone
    new, errors = CP.reapprove(b, rb, working_dir=str(work))
    assert new is not None and not errors and CP.verify(new, b) and not CP.verify(new, a)
    assert CP.replace_record(b, new) and CP.gate(b, CP.ticket(new, 0), 'study', new['steps'][0]['settings'])[0]
    # a record signed by the scheme before this one (the plan alone) reads as approved elsewhere
    old = json.loads(json.dumps(rec))
    body = CP.canonical({'what': 'vantage-copilot-approval', 'id': str(old['id']), 'version': int(old['version']),
                         'approved_utc': str(old['approved_utc']), 'settings_sha256': str(old['settings_sha256']),
                         'steps': [str(s['settings_sha256']) for s in old['steps']]})
    old['approval'] = {'scheme': 'hmac-sha256/1', 'mac': hmac.new(CP.machine_key(), body, hashlib.sha256).hexdigest()}
    assert CP.approval_state(old, a) == 'elsewhere' and CP.approval_state(old) == 'elsewhere'
    # ... and a forged scheme name does not help: the signature is over the project too
    old['approval']['scheme'] = CP.APPROVAL_SCHEME
    assert CP.approval_state(old, a) == 'elsewhere'
    # a project never saved: its approvals hold while it has no file, and stop holding once it is saved
    u = samples.tigor_sample_project()
    ru = _plan_in(u, work, monkeypatch)
    assert CP.verify(ru, u) and CP.verify(ru)
    u.save(str(tmp_path / 'b' / 'late.vantage'))
    assert CP.approval_state(ru, u) == 'elsewhere'


def test_every_caller_that_may_run_a_plan_names_the_project():
    """Outside the Copilot's own module, each call that judges or makes an approval passes the project (a call
    without one would judge the record as a never-saved project's)."""
    import re
    bad = []
    for root, _, names in os.walk(os.path.join(REPO, 'vantage')):
        for n in names:
            path = os.path.join(root, n)
            if not n.endswith('.py') or path.endswith(os.path.join('assistant', 'copilot.py')):
                continue
            src = open(path, encoding='utf-8').read()
            for m in re.finditer(r'\bCP\.(verify|approval_state|approval_note|signed_here|sign|record)\(([^()]*)\)',
                                 src):
                if ',' not in m.group(2):
                    bad.append(f'{os.path.relpath(path, REPO)}: CP.{m.group(1)}({m.group(2)})')
    assert not bad, bad


class _LiveLike:
    """A window's session as vantage.mcp.service sees it: the project open in it, and the allowed folders the MCP
    process sent with the call."""
    mode = 'live'

    def __init__(self, project, roots, working_dir=''):
        self.p, self._roots, self.wd = project, roots, working_dir
        self.rendered = []

    def project(self):
        return self.p

    def roots(self):
        return list(self._roots)

    def call_roots(self):
        return list(self._roots)

    def context(self):
        from types import SimpleNamespace
        return SimpleNamespace(project=self.p, working_dir=self.wd, issues=[], engine=None, worst=None, result=None)

    def render(self, req):
        self.rendered.append(req['path'])
        return {'path': req['path']}

    def turntable(self, req):
        self.rendered.append(req['path'])
        return {'path': req['path']}


def test_a_windows_default_output_paths_stay_in_the_allowed_folders(tmp_path, monkeypatch):
    """With the server on a window, a file the window would write where it chooses (an export, a render, a turntable
    or a batch run with no path given) is held to the allowed folders, like a path that was given."""
    from vantage.mcp import batchrun as B
    from vantage.mcp import service as SV
    from vantage.mcp import session as SE
    ok = tmp_path / 'allowed'
    out = tmp_path / 'outside'
    ok.mkdir()
    out.mkdir()
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))                   # ~/Vantage: the fallback place, not allowed
    p = samples.tigor_sample_project()
    p.path = str(out / 'rig.vantage')                                    # the window's project lies outside
    s = _LiveLike(p, [str(ok)], working_dir=str(out / 'work'))
    before = sorted(os.listdir(out))
    res = SV._export(s, formats=['extrinsics_json'])
    assert 'outside the folders' in res['error'] and 'give a folder' in res['error']
    for fn in (SV._render_view, SV._turntable):
        res = fn(s)
        assert 'outside the folders' in res['error'] and 'give a path' in res['error']
    ran = []
    monkeypatch.setattr(B, 'run', lambda *a, **k: ran.append((a, k)) or {'ok': True})
    res = SV._batch(s, args=['--analyse', 'a.json'])
    assert 'outside the folders' in res['error'] and not ran
    assert sorted(os.listdir(out)) == before and s.rendered == [] and not (tmp_path / 'home').exists()
    # the same project inside an allowed folder: the defaults are used as before
    p.path = str(ok / 'rig.vantage')
    res = SV._export(s, formats=['extrinsics_json'])
    assert res['folder'] == os.path.realpath(str(ok / f'{p.name}-export')) and res['files'] == ['extrinsics.json']
    assert SV._render_view(s, inline=False)['path'].startswith(os.path.realpath(str(ok)) + os.sep)
    assert SV._turntable(s)['path'].startswith(os.path.realpath(str(ok)) + os.sep) and len(s.rendered) == 2
    SV._batch(s, args=['--analyse', 'a.json'])
    assert ran and ran[0][0][2] == os.path.realpath(str(ok)) and ran[0][1]['roots'] == [str(ok)]
    # the MCP process sends its allowed folders with every call to a window
    link = SE.LiveLink({'pid': os.getpid(), 'port': 1, 'token': 't', 'path': str(ok / 'rig.vantage')})
    sent = []
    monkeypatch.setattr(link, 'request', lambda method, **kw: sent.append((method, kw)) or {})
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(ok))
    link.call('export_files', {'formats': ['extrinsics_json']})
    assert sent[0][0] == 'call' and sent[0][1]['roots'] == link.roots() and str(ok) in sent[0][1]['roots'][0]


@pytest.mark.gui
def test_the_window_keeps_the_allowed_folders_of_each_call(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from vantage.ui import mcp_bridge as MB
    p = samples.tigor_sample_project()
    p.path = str(tmp_path / 'proj' / 'rig.vantage')
    ls = MB.LiveSession(SimpleNamespace(store=SimpleNamespace(project=p)), SimpleNamespace(call=lambda fn, **k: fn()))
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(tmp_path / 'own'))
    own = ls.roots()                                                     # nothing sent: the window's own, + project
    assert os.path.realpath(str(tmp_path / 'own')) in own and os.path.realpath(str(tmp_path / 'proj')) in own
    ls.set_call_roots([str(tmp_path / 'sent')])
    assert ls.roots() == [os.path.realpath(str(tmp_path / 'sent'))] == ls.call_roots()
    import threading
    seen = []
    th = threading.Thread(target=lambda: seen.append(ls.call_roots()))   # another call's thread: its own
    th.start()
    th.join()
    assert seen == [None]
    for junk in (None, 'x', [1], ['']):
        ls.set_call_roots(junk)
        assert ls.call_roots() is None and ls.roots() == own


def test_the_server_says_when_the_consent_changes_the_tools(tmp_path, monkeypatch):
    import io
    from vantage.mcp import consent as CN
    from vantage.mcp.server import Router, Server
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'cfg'))
    for k in (CN.ENV_READONLY, CN.ENV_ALLOW, CN.ENV_DENY):
        monkeypatch.delenv(k, raising=False)
    out = io.StringIO()
    srv = Server(Router(None, 'file'), out)

    def sent():
        return [json.loads(l) for l in out.getvalue().splitlines() if l.strip()]

    def changed():
        return [m for m in sent() if m.get('method') == 'notifications/tools/list_changed']
    init = srv.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-06-18'}})
    assert init['result']['capabilities']['tools'] == {'listChanged': True}
    try:
        CN.set_consent(read_only=True)                       # before the client knows a list: nothing to say
        assert changed() == [] and not srv.tools_changed()
        CN.set_consent(read_only=False)
        full = srv.handle({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})['result']['tools']
        names = {t['name'] for t in full}
        assert 'edit_project' in names and changed() == []
        assert not srv.tools_changed()                       # nothing changed: nothing sent
        CN.set_consent(read_only=True)                       # stored in this process: told at once
        assert len(changed()) == 1 and changed()[0] == {'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed',
                                                        'params': {}}
        fewer = {t['name'] for t in srv.handle({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/list'})['result']['tools']}
        assert fewer < names and 'edit_project' not in fewer
        # another process stores a choice (the file changes under the server): the watcher's look finds it
        with open(CN.path(), 'w', encoding='utf-8') as fh:
            json.dump({'schema': 'vantage.mcp_consent/1', 'read_only': False, 'allow': None, 'deny': ['edit_project']},
                      fh)
        os.utime(CN.path(), ns=(1, 1))                       # (a different time stamp than the file before)
        assert srv.tools_changed() and len(changed()) == 2 and not srv.tools_changed()
        last = {t['name'] for t in srv.handle({'jsonrpc': '2.0', 'id': 4, 'method': 'tools/list'})['result']['tools']}
        assert last == names - {'edit_project'}
        # a change that leaves the list as it is (denying a tool the profile does not list) is not announced
        assert srv._consent_watch is not None and srv._consent_watch.is_alive()
    finally:
        srv._stop.set()
        CN.set_consent(read_only=False, allow=None, deny=[])
