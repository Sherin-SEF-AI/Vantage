"""Live stitched views as remap tables (core/stitch_views.py): the 360 equirectangular panorama and the 3D bowl seen
from a virtual camera, with the bird's-eye view as the third kind.

The proof is exactness. For the panorama the world is a sphere of radius D about the panorama centre (D = ∞: a texture
of direction only) painted with a smooth procedural texture; each camera's image is rendered by ray–sphere
intersection through its own lens model (synth.pixel_rays) and the stitched panorama must equal the texture drawn
straight into the equirectangular image. For a bowl view the world is the textured bowl itself: the stitched view
must equal the virtual camera's direct render of it. The rig is the owner's on a stand-in body: four STURDeCAM31 with
the wide H05R2 lens round a roof frame at 1.58 m and the two narrow H03R2 cameras FN and RN."""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from vantage.core import bowl as BW
from vantage.core import stitch as ST
from vantage.core import stitch360 as SC
from vantage.core import stitch_views as SV
from vantage.core import synth
from vantage.core.lens import resolve
from vantage.core.mathutil import BODY_TO_OPTICAL, rot_zyx
from vantage.core.project import Camera, Variant
from vantage.core.samples import tigor_sample_project

WIDE = {'F': (1.700, 0.045, 1.58, 0.0, 3.6, 0.0), 'ML': (1.000, 0.560, 1.58, 90.0, 13.4, 0.0),
        'R': (0.300, -0.045, 1.58, -179.2, -5.0, 5.4), 'MR': (1.000, -0.560, 1.58, -90.0, 12.6, 0.0)}
NARROW = {'FN': (1.750, 0.0, 1.50, 0.0, 5.0, 0.0), 'RN': (0.250, 0.0, 1.50, 180.0, 5.0, 0.0)}
FRAME = (480, 384)                      # the cameras' frames: a quarter of the 1920 x 1536 sensor
SPHERE = SV.ViewSpec.from_dict({'kind': 'pano', 'name': 'pano', 'width': 1024, 'params': {'surface': 'sphere'}})


def rig(blocking=True):
    p = tigor_sample_project()
    p.name = 'stitch views test rig'
    p.obstacles = []
    v = Variant(name='Roof rig')
    for i, (t, (x, y, z, yaw, pitch, roll)) in enumerate(list(WIDE.items()) + list(NARROW.items())):
        v.cameras.append(Camera(tag=t, name=t, location='Roof rig', slot=i, x=x, y=y, z=z, yaw=yaw, pitch=pitch,
                                roll=roll, module_id='sturdecam31', lens_id='h03r2' if t in NARROW else 'h05r2',
                                port=i + 1))
    p.variants = [v]
    p.active_uid = v.uid
    if not blocking:
        p.analysis.stitch360 = {'blocking': False}
    return p


@pytest.fixture(scope='module')
def setup():
    from vantage.core.analysis import Engine
    p = rig()
    eng = Engine()
    return p, eng, eng.analyse(p)


# ============================================================================ textures and direct renders
def tex_dir(d) -> np.ndarray:
    """A smooth colour texture of direction (K, 3) -> (K, 3) grey levels: continuous round the azimuth and at the
    poles, periods of 30° and more (several pixels of every camera)."""
    d = np.asarray(d, float)
    az = np.arctan2(d[:, 1], d[:, 0])
    el = np.arcsin(np.clip(d[:, 2], -1, 1))
    ce = np.cos(el)
    r = 128 + 55 * np.sin(4 * az) * np.cos(3 * el) + 25 * np.sin(7 * el + 0.5)
    g = 128 + 45 * np.cos(5 * az + 0.3) * ce + 35 * np.sin(3 * el)
    b = 128 + 30 * np.sin(12 * az) * ce * ce + 30 * np.cos(4 * el)
    return np.stack([r, g, b], 1)


def tex_point(P) -> np.ndarray:
    """A smooth colour texture of a point on the bowl (K, 3) -> (K, 3) grey levels (periods of 2 m and more)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    r = 128 + 60 * np.sin(1.4 * x + 0.3) * np.cos(1.1 * y) + 20 * np.sin(2.5 * z)
    g = 128 + 50 * np.cos(0.9 * x - 1.3 * y) + 25 * np.cos(1.7 * z + 0.4)
    b = 128 + 45 * np.sin(1.2 * y + 0.8 * x * 0.5) * np.cos(0.6 * x)
    return np.stack([r, g, b], 1)


def cam_rays(p, c):
    """World unit rays of every pixel of a FRAME-sized image of camera c, and the camera's position."""
    intr = resolve(p.module_for(c), p.lens_for(c))
    d_opt, th = synth.pixel_rays(intr, *FRAME)
    W2O = BODY_TO_OPTICAL @ rot_zyx(c.yaw, c.pitch, c.roll).T
    return d_opt @ W2O, th <= intr.max_theta, np.asarray(c.pos(), float)


def render_sphere(p, centre, D, exposure=None) -> dict:
    """{uid: RGB uint8 FRAME image} of the sphere of radius D about centre (0: directions at infinity)."""
    out = {}
    for c in p.variant.cameras:
        dw, valid, pos = cam_rays(p, c)
        if D > 0:
            oc = pos - centre
            b = dw @ oc
            t = -b + np.sqrt(np.maximum(b * b - (oc @ oc - D * D), 0))
            q = (pos + t[:, None] * dw - centre) / D
        else:
            q = dw
        img = np.where(valid[:, None], tex_dir(q), 0.0) * ((exposure or {}).get(c.tag, 1.0))
        out[c.uid] = np.clip(np.round(img), 0, 255).astype(np.uint8).reshape(FRAME[1], FRAME[0], 3)
    return out


def render_bowl(p, fp, shape) -> dict:
    out = {}
    for c in p.variant.cameras:
        dw, valid, pos = cam_rays(p, c)
        T, P = BW.ray_hits(pos, dw, fp, shape)
        img = np.where((valid & np.isfinite(T))[:, None], tex_point(P), 0.0)
        out[c.uid] = np.clip(np.round(img), 0, 255).astype(np.uint8).reshape(FRAME[1], FRAME[0], 3)
    return out


# ============================================================================ the view model
def test_view_specs_presets_and_settings_survive_a_save(tmp_path):
    from vantage.core.project import AnalysisSettings, Project
    s = SV.ViewSpec.from_dict({'kind': 'pano', 'width': 99999, 'params': {'blend_deg': 'x', 'pole_deg': 10,
                                                                           'cameras': ['F', 3, ' ML ']}})
    assert (s.width, s.height) == (7680, 3840) and s.params['blend_deg'] == 4.0 and s.params['pole_deg'] == 45.0
    assert s.params['cameras'] == ['F', 'ML'] and 'stitch_m' not in s.params
    assert SV.ViewSpec.from_dict({'kind': 'pano', 'width': 100}).width == 1024
    assert SV.ViewSpec.from_dict({'kind': 'pano', 'width': 1921}).height == 960
    b = SV.ViewSpec.from_dict({'kind': 'bowl', 'params': {'preset': 'nope', 'projection': 'odd', 'hfov_deg': 500,
                                                          'pose': {'x': 1, 'z': -5, 'yaw': 'a'}}})
    assert b.params['preset'] == 'custom' and b.params['projection'] == 'pinhole' and b.params['hfov_deg'] == 170.0
    assert b.params['pose'] == {'x': 1.0, 'y': 0.0, 'z': 0.05, 'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0}
    assert (b.width, b.height) == SV.BOWL_SIZE and b.name == 'bowl_custom'
    assert SV.ViewSpec.from_dict(None) == SV.ViewSpec.from_dict({'kind': 'pano'})
    assert SV.ViewSpec.from_dict(b.to_dict()) == b
    assert SV.preset('pano:1920').width == 1920 and SV.preset('bowl:rear_left').params['preset'] == 'rear_left'
    assert SV.preset('bowl_top').name == 'bowl_top' and SV.preset('bev').kind == 'bev'
    for bad in ('pano:x', 'bowl:up', 'cube'):
        with pytest.raises(ValueError):
            SV.preset(bad)
    # an older file has no views: the defaults, and nothing is lost on a save and reload
    assert 'stitch_views' in AnalysisSettings.__dataclass_fields__
    assert AnalysisSettings.from_dict({'resolution': {}}).stitch_views == {}
    p = rig()
    assert [v.name for v in SV.settings_of(p)] == ['pano', 'bowl_top', 'bowl_front_left', 'bowl_front_right',
                                                   'bowl_rear_left', 'bowl_rear_right']
    p.analysis.stitch_views = SV.settings_doc([SV.preset('pano:2048'), SV.preset('bowl:left'),
                                               SV.preset('bowl:left')])
    path = str(tmp_path / 'r.vantage')
    p.save(path)
    q = Project.load(path)
    views = SV.settings_of(q)
    assert [(v.kind, v.name, v.width) for v in views] == [('pano', 'pano', 2048), ('bowl', 'bowl_left', 1280),
                                                         ('bowl', 'bowl_left_2', 1280)]
    assert json.loads(json.dumps(q.analysis.stitch_views)) == q.analysis.stitch_views


def test_panorama_axes_follow_the_documented_convention():
    az, el = SV.pano_axes(1024)
    assert len(az) == 1024 and len(el) == 512
    assert az[0] == pytest.approx(180 - 360 * 0.5 / 1024) and az[-1] == pytest.approx(-180 + 360 * 0.5 / 1024)
    assert az[511] > 0 > az[512] and abs(az[511]) < 0.2                # forward in the middle
    assert az[256] == pytest.approx(90.0, abs=0.2)                      # the car's left to the left
    assert el[0] == pytest.approx(90 - 180 * 0.5 / 512) and el[-1] == pytest.approx(-90 + 180 * 0.5 / 512)
    d = SV.pano_dirs([0.0, 90.0, 0.0], [0.0, 0.0, 90.0])
    assert np.allclose(d, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], atol=1e-12)


def test_the_panorama_seams_and_centre_are_the_studys(setup):
    p, eng, _ = setup
    lut = SV.build(p, eng, None, SV.preset('pano:1024'))
    res = SC.run(p, eng)
    assert lut.kind == 'pano' and lut.tags == [r['tag'] for r in res.cams] == ['F', 'ML', 'R', 'MR']
    assert lut.meta['centre'] == pytest.approx(list(res.centre), abs=1e-12)
    assert [(s['pair'], s['azimuth_deg']) for s in lut.meta['seams']] == \
        [(s['pair'], pytest.approx(s['azimuth'], abs=1e-3)) for s in res.seams]
    assert lut.meta['convention'] == SV.PANO_CONVENTION and lut.meta['body_shown'] is True
    assert lut.meta['surface'] == 'bowl'                       # 'auto' with a vehicle body: the bowl
    W = sum(lut.weight.values())
    assert np.allclose(W[lut.covered], 1.0, atol=1e-5) and not W[~lut.covered].any()
    # the owner of each sector: the camera the seams hand it to, forward is F's, the left ML's
    az, el = SV.pano_axes(1024)
    row = int(np.argmin(np.abs(el)))
    for a, tag in ((0.0, 'F'), (90.0, 'ML'), (179.0, 'R'), (-90.0, 'MR')):
        col = int(np.argmin(np.abs(az - a)))
        assert lut.weight[lut.uids[lut.tags.index(tag)]][row, col] == pytest.approx(1.0), tag
    # the blend: 4° across each seam, half and half on the seam line
    s = lut.meta['seams'][2]                                   # F–ML at about +45°
    cols = np.nonzero(np.abs(az - s['azimuth_deg']) < 1.9)[0]
    wf = lut.weight[lut.uids[lut.tags.index('F')]][row, cols]
    wl = lut.weight[lut.uids[lut.tags.index('ML')]][row, cols]
    assert 0.0 < wf.min() < 0.5 < wf.max() < 1.0 and np.allclose(wf + wl, 1.0, atol=1e-5)


# ============================================================================ panorama exactness
@pytest.mark.slow
@pytest.mark.parametrize('D', [0.0, 6.0])
def test_the_panorama_of_a_textured_sphere_is_exact(D):
    """The world is a sphere of radius D about the panorama centre (0: directions at infinity) with a smooth texture;
    the stitched panorama equals the texture drawn straight into the equirectangular image."""
    from vantage.core.analysis import Engine
    p = rig(blocking=False)
    p.analysis.stitch360 = {'blocking': False, 'stitch_m': D}
    eng = Engine()
    lut = SV.build(p, eng, None, SPHERE)
    assert lut.meta['stitch_m'] == D and lut.meta['surface'] == 'sphere' and not lut.body.any()
    C = np.asarray(lut.meta['centre'])
    imgs = render_sphere(p, C, D)
    got = ST.stitch(lut, imgs).astype(float)
    az, el = SV.pano_axes(1024)
    AZ, EL = np.meshgrid(az, el)
    truth = tex_dir(SV.pano_dirs(AZ.ravel(), EL.ravel())).reshape(got.shape)
    m = lut.covered
    assert m.mean() > 0.5
    err = np.abs(got - truth)[m]
    assert err.mean() <= 2.0, err.mean()
    assert np.percentile(err, 99) <= 6.0
    # no step at the seam lines: within each blend zone, and column by column across it
    for s in lut.meta['seams']:
        cols = np.nonzero(np.abs(SV._wrap(az - s['azimuth_deg'])) < 6.0)[0]
        zone = np.zeros_like(m)
        zone[:, cols] = True
        zone &= m
        e = np.abs(got - truth)[zone]
        assert e.mean() <= 2.0, (s['pair'], e.mean())
        diff = (got - truth).mean(2)
        per_col = [np.abs(diff[m[:, c], c]).mean() for c in cols if m[:, c].sum() > 20]
        assert max(per_col) <= 2.0, (s['pair'], max(per_col))


def test_a_finite_seam_distance_projects_the_point_and_infinity_the_direction(setup):
    p, eng, _ = setup
    q = copy.deepcopy(p)
    q.analysis.stitch360 = {'stitch_m': 3.0}
    near = SV.build(q, eng, None, SPHERE)
    far = SV.build(p, eng, None, SPHERE)
    assert near.meta['stitch_m'] == 3.0 and far.meta['stitch_m'] == 0.0 and 'at 3 m' in near.meta['stitch']
    uid = far.uids[0]
    c = p.variant.cameras[0]
    intr = resolve(p.module_for(c), p.lens_for(c))
    W2O = BODY_TO_OPTICAL @ rot_zyx(c.yaw, c.pitch, c.roll).T
    az, el = SV.pano_axes(1024)
    r, k = int(np.argmin(np.abs(el - 2.0))), int(np.argmin(np.abs(az - 10.0)))
    d = SV.pano_dirs(az[k], el[r])
    u, v, _, _ = intr.project_dirs((d @ W2O.T)[None])
    assert far.map_x[uid][r, k] == pytest.approx(u[0], abs=1e-3) and far.map_y[uid][r, k] == pytest.approx(v[0],
                                                                                                         abs=1e-3)
    P = np.asarray(near.meta['centre']) + 3.0 * d - c.pos()
    u, v, _, _ = intr.project_dirs((P @ W2O.T)[None])
    assert near.map_x[uid][r, k] == pytest.approx(u[0], abs=1e-3) and near.map_y[uid][r, k] == pytest.approx(v[0],
                                                                                                           abs=1e-3)


def test_where_every_camera_is_blocked_the_panorama_shows_the_roof(setup):
    """With the body blocking, the directions down onto the roof are seen by no camera free of the car: the panorama
    shows them as the best camera sees them (weights there) and marks them as body, so a runtime can paint them."""
    p, eng, _ = setup
    lut = SV.build(p, eng, None, SV.preset('pano:1024'))
    assert lut.meta['blocking'] and lut.body.any()
    _, el = SV.pano_axes(1024)
    rows = np.nonzero(lut.body.any(1))[0]
    assert el[rows].max() < 0                                   # all below the horizon: the roof under the rig
    W = np.stack([lut.weight[u] for u in lut.uids])
    assert np.allclose(W[:, lut.body].sum(0), 1.0)
    assert np.median(W[:, lut.body].max(0)) > 0.9                # the best camera's view, blended at the changes
    imgs = render_sphere(p, np.asarray(lut.meta['centre']), 0.0)
    shown = ST.stitch(lut, imgs)
    painted = ST.stitch(lut, imgs, paint_body=True)
    assert (painted[lut.body] == (38, 38, 36)).all() and not (shown[lut.body] == (38, 38, 36)).all(1).all()
    assert SV.figures(lut)['body_pct'] > 0


# ============================================================================ bowl views
def test_the_bowl_surface_and_the_ray_test_agree_with_bowl_points(setup):
    p, _, res = setup
    shape = BW.shape_of(p)
    fp = BW.footprint(res)
    P, _ = BW.bowl_points(res, shape, 96, 48)
    z, u = BW.surface(P[..., 0], P[..., 1], fp, shape)
    assert np.abs(z - P[..., 2]).max() < 1e-9 and u.max() <= 1.0 + 1e-9
    # rays from a point over the floor (solved directly when they land on it) and from one over the wall, against a
    # dense float64 march (seeded)
    rng = np.random.default_rng(20)
    ts = np.linspace(1e-4, 30.0, 15001)
    for o in (np.array([fp[0] + 3.0, fp[1] - 2.0, 3.5]), np.array([fp[0] + 5.5, fp[1] + 2.5, 3.0])):
        D = rng.normal(size=(300, 3))
        D[:, 2] = -np.abs(D[:, 2]) * rng.uniform(0.05, 1.5, 300) + rng.uniform(-0.3, 0.3, 300)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        T, H = BW.ray_hits(o, D, fp, shape)
        ref = np.full(len(D), np.inf)
        for i in range(len(D)):
            Q = o + ts[:, None] * D[i]
            zz, uu = BW.surface(Q[:, 0], Q[:, 1], fp, shape)
            below = np.nonzero(Q[:, 2] < zz)[0]
            if len(below) and uu[below[0]] <= 1.0:
                ref[i] = ts[below[0]]
        both = np.isfinite(T) & np.isfinite(ref)
        assert (np.isfinite(T) == np.isfinite(ref)).mean() > 0.99 and both.mean() > 0.5
        assert np.abs(T[both] - ref[both]).max() < 3e-3                 # the reference's own step
        zz, uu = BW.surface(H[both, 0], H[both, 1], fp, shape)
        assert np.abs(zz - H[both, 2]).max() < 1e-6 and (uu <= 1 + 1e-9).all()


@pytest.mark.slow
def test_a_bowl_view_of_the_textured_bowl_is_exact(setup):
    """The world is the bowl surface itself, textured: the stitched virtual view equals the virtual camera's direct
    render of the bowl wherever a camera covers it."""
    p, eng, res = setup
    shape = BW.shape_of(p)
    fp = BW.footprint(res)
    imgs = render_bowl(p, fp, shape)
    for name in ('bowl:front_left', 'bowl:top'):
        spec = SV.ViewSpec.from_dict({**SV.preset(name).to_dict(), 'width': 480, 'height': 270})
        lut = SV.build(p, eng, res, spec)
        got = ST.stitch(lut, imgs).astype(float)
        vc = SV.VirtualCamera(np.asarray(lut.meta['virtual_camera']['position']),
                              rot_zyx(lut.meta['virtual_camera']['yaw'], lut.meta['virtual_camera']['pitch'],
                                      lut.meta['virtual_camera']['roll']), 480, 270,
                              lut.meta['virtual_camera']['f_px'])
        dw, _ = vc.rays()
        T, P = BW.ray_hits(vc.pos, dw, fp, shape)
        truth = tex_point(P).reshape(got.shape)
        m = lut.covered & ~lut.body
        assert m.mean() > 0.4, name
        err = np.abs(got - truth)[m]
        assert err.mean() <= 2.0, (name, err.mean())
        assert np.isfinite(T.reshape(m.shape)[m]).all()


def test_bowl_presets_orbit_the_body_and_draw_the_car(setup):
    p, eng, res = setup
    fp = BW.footprint(res)
    shape = BW.shape_of(p)
    for name, (az, down, hfov) in SV.BOWL_PRESETS.items():
        spec = SV.ViewSpec.from_dict({'kind': 'bowl', 'width': 160, 'height': 90, 'params': {'preset': name}})
        vc = SV.virtual_camera(spec, fp, shape)
        axis = vc.R[:, 0]
        assert math.degrees(math.asin(-axis[2])) == pytest.approx(down, abs=1e-6), name
        if name != 'top':
            off = vc.pos[:2] - np.array(fp[:2])
            assert math.degrees(math.atan2(off[1], off[0])) == pytest.approx(az, abs=1e-6)
            assert np.hypot(*off) == pytest.approx(SV.ORBIT_SCALE * max(fp[2], fp[3]) * math.cos(math.radians(down)))
        else:
            assert vc.R[:, 2] == pytest.approx([1, 0, 0], abs=1e-9)          # forward at the top of the image
    lut = SV.build(p, eng, res, SV.ViewSpec.from_dict({'kind': 'bowl', 'width': 320, 'height': 180,
                                                        'params': {'preset': 'rear_right'}}))
    car = lut.meta['car']
    assert car.shape == (180, 320, 4) and car[..., 3].any()
    assert not car[~lut.body][..., 3].any()                             # only where the tables leave the body
    assert (car[..., 3][lut.body] > 0).mean() > 0.6                     # the car covers most of the body
    W = sum(lut.weight.values())
    assert np.allclose(W[lut.covered], 1.0, atol=1e-5) and not W[lut.body].any()
    empty = ~lut.covered & ~lut.body
    for u in lut.uids:
        assert (lut.map_x[u][empty] == -1).all()
    img = SV.composite_car(ST.stitch(lut, {}), lut)
    assert (img[car[..., 3] > 0] != (38, 38, 36)).any(1).all()
    # a fisheye virtual camera, and a custom pose
    fe = SV.build(p, eng, res, SV.ViewSpec.from_dict({'kind': 'bowl', 'width': 160, 'height': 160, 'params': {
        'preset': 'top', 'projection': 'fisheye', 'hfov_deg': 160}}))
    assert fe.meta['virtual_camera']['projection'] == 'fisheye' and fe.covered.any()
    cu = SV.build(p, eng, res, SV.ViewSpec.from_dict({'kind': 'bowl', 'width': 160, 'height': 90, 'params': {
        'pose': {'x': -3.0, 'y': 0.0, 'z': 2.5, 'yaw': 0.0, 'pitch': 20.0}}}))
    assert cu.meta['virtual_camera']['position'] == [-3.0, 0.0, 2.5] and cu.meta['preset'] == 'custom'


# ============================================================================ gains, the bird's-eye view, the cache
def test_differently_exposed_cameras_are_balanced(setup):
    p, eng, _ = setup
    lut = SV.build(p, eng, None, SPHERE)
    expo = {'F': 0.7, 'ML': 1.25, 'R': 1.0, 'MR': 0.85}
    imgs = render_sphere(p, np.asarray(lut.meta['centre']), 0.0, exposure=expo)
    warped = ST.warp(lut, imgs)
    gains = ST.estimate_gains(lut, warped=warped)
    before = ST.overlap_mismatch(lut, warped)
    after = ST.overlap_mismatch(lut, warped, gains)
    assert before > 8.0 and after < 0.3 * before, (before, after)
    g = {t: float(np.mean(gains[u])) for u, t in zip(lut.uids, lut.tags)}
    assert g['F'] / g['ML'] == pytest.approx(1.25 / 0.7, rel=0.1)
    live = SV.live_stitcher(lut)
    live.stitch(imgs, balance=True)
    lg = {t: float(np.mean(live.gains[u])) for u, t in zip(lut.uids, lut.tags)}
    assert lg['F'] / lg['ML'] == pytest.approx(g['F'] / g['ML'], rel=0.02)


def test_the_birdseye_kind_is_build_lut_and_its_files_do_not_change():
    from vantage.core import exporters as ex
    from vantage.core.analysis import Engine
    p = tigor_sample_project()
    eng = Engine()
    res = eng.analyse(p)
    lut = SV.build(p, eng, res, 'bev')
    ref = ST.build_lut(p, eng, res)
    assert lut.kind == 'bev' and (lut.nx, lut.ny) == (ref.nx, ref.ny)
    a, b = ST.lut_files(lut, p), ST.lut_files(ref, p)
    assert [n for n, _ in a] == [n for n, _ in b] and all(x == y for (_, x), (_, y) in zip(a, b))
    names = {f'bev_lut/{n}' for n, _ in a}
    assert names == set(ex.format_by_id('bev_lut').filename(p, p.variant))


def test_tables_are_cached_on_the_design_the_view_and_the_poses(setup):
    p, eng, res = setup
    spec = SV.preset('pano:1024')
    a = SV.build(p, eng, None, spec)
    assert SV.build(p, eng, None, spec) is a and a.meta['build_s'] >= 0
    q = copy.deepcopy(p)
    q.variant.cameras[0].yaw += 1.0
    assert SV.build(q, eng, None, spec) is not a
    c = p.variant.cameras[1]
    poses = {c.uid: (rot_zyx(c.yaw + 2.0, c.pitch, c.roll), c.pos())}
    b = SV.build(p, eng, None, spec, poses=poses)
    assert b is not a and b.poses[c.uid][0] == pytest.approx(c.yaw + 2.0)
    assert SV.build(p, eng, None, SV.preset('pano:1280')) is not a


# The live stitchers sample through fixed-point maps (1/32 px, cv2.convertMaps). OpenCV 4 rounds float maps to the
# same grid, so they matched ST.stitch within a grey level; OpenCV 5 samples float maps exactly, and a pixel then
# differs by up to the image's gradient / 32 (8 grey levels at a black-to-white edge; 2 to 4 seen on the rendered
# scene and on random noise). The mean difference stays under 0.01 and is what the parity checks hold.
LIVE_TOL = 8


def test_the_live_stitcher_is_the_runtimes_and_matches_the_core(setup):
    p, eng, res = setup
    for spec in (SV.preset('pano:1024'), SV.ViewSpec.from_dict({'kind': 'bowl', 'width': 320, 'height': 180,
                                                                 'params': {'preset': 'front_right'}})):
        lut = SV.build(p, eng, res, spec)
        imgs = render_sphere(p, np.asarray(SC.centre_of(SC.cameras_of(p), SC.settings_of(p))), 0.0)
        live = SV.live_stitcher(lut)
        got = live.stitch(imgs, car=False).astype(int)
        ref = ST.stitch(lut, imgs).astype(int)
        d = np.abs(got - ref)
        assert d.max() <= LIVE_TOL and d.mean() < 0.05, (spec.name, d.max(), d.mean())
        with_car = live.stitch(imgs)
        assert np.array_equal(with_car, SV.composite_car(ST.stitch(lut, imgs), lut)) or \
            np.abs(with_car.astype(int) - SV.composite_car(ST.stitch(lut, imgs), lut).astype(int)).max() <= LIVE_TOL


# ============================================================================ lead review: bowl surface, soft fall-backs, the car
@pytest.mark.slow
def test_the_panorama_projected_onto_the_bowl_is_exact(setup):
    """With the bowl as the projection surface, the world is the textured bowl (floor and wall) and, above its rim,
    a texture at infinity: wherever a panorama direction meets the bowl, the stitched panorama equals the bowl's
    texture at that point (the cameras' images rendered through their lens models, the car not blocking)."""
    from vantage.core.analysis import Engine
    p = rig(blocking=False)
    eng = Engine()
    res = eng.analyse(p)
    shape, fp = BW.shape_of(p), BW.footprint(res)
    spec = SV.ViewSpec.from_dict({'kind': 'pano', 'name': 'pano', 'width': 1024, 'params': {'surface': 'bowl'}})
    lut = SV.build(p, eng, res, spec)
    assert lut.meta['surface'] == 'bowl' and lut.meta['bowl'] == shape.to_dict()
    imgs = {}
    for c in p.variant.cameras:
        dw, valid, pos = cam_rays(p, c)
        T, P = BW.ray_hits(pos, dw, fp, shape)
        img = np.where(np.isfinite(T)[:, None], tex_point(P), tex_dir(dw)) * valid[:, None]
        imgs[c.uid] = np.clip(np.round(img), 0, 255).astype(np.uint8).reshape(FRAME[1], FRAME[0], 3)
    got = ST.stitch(lut, imgs).astype(float)
    az, el = SV.pano_axes(1024)
    AZ, EL = np.meshgrid(az, el)
    T, P = BW.ray_hits(np.asarray(lut.meta['centre']), SV.pano_dirs(AZ.ravel(), EL.ravel()), fp, shape)
    hit = np.isfinite(T).reshape(lut.ny, lut.nx)
    m = lut.covered & hit & ~lut.body
    assert m.sum() > 0.2 * m.size
    err = np.abs(got - tex_point(P).reshape(got.shape))[m]
    assert err.mean() <= 2.0, err.mean()
    # the seams below the horizon join without a step
    for s in lut.meta['seams']:
        zone = (np.abs(SV._wrap(AZ - s['azimuth_deg'])) < 2.0) & m
        assert np.abs(got - tex_point(P).reshape(got.shape))[zone].mean() <= 2.0, s['pair']


def test_the_bowl_lines_up_the_ground_near_the_car_better_than_the_sphere(setup):
    """On a flat textured ground (a world the bowl's floor matches), the two cameras at each seam sample the same
    ground below the horizon with the bowl surface; projected far (the sphere at infinity) they disagree."""
    p, eng, res = setup
    shape, fp = BW.shape_of(p), BW.footprint(res)
    imgs = {}
    for c in p.variant.cameras:
        dw, valid, pos = cam_rays(p, c)
        T, P = BW.ray_hits(pos, dw, fp, shape)
        img = np.where(np.isfinite(T)[:, None], tex_point(P), 128.0) * valid[:, None]
        imgs[c.uid] = np.clip(np.round(img), 0, 255).astype(np.uint8).reshape(FRAME[1], FRAME[0], 3)
    out = {}
    for surface in ('sphere', 'bowl'):
        lut = SV.build(p, eng, res, SV.ViewSpec.from_dict({'kind': 'pano', 'name': 'pano', 'width': 1024,
                                                            'params': {'surface': surface}}))
        warped, valid = ST.warp(lut, imgs)
        az, el = SV.pano_axes(1024)
        AZ, EL = np.meshgrid(az, el)
        diffs = []
        for s in lut.meta['seams']:
            a, b = (lut.uids[lut.tags.index(t)] for t in s['cameras'])
            zone = (np.abs(SV._wrap(AZ - s['azimuth_deg'])) < 2.0) & (EL < -2) & valid[a] & valid[b] & ~lut.body
            if zone.sum() > 20:
                diffs.append(float(np.abs(warped[a][zone] - warped[b][zone]).mean()))
        out[surface] = np.mean(diffs)
    assert out['bowl'] < 1.0 and out['sphere'] > 4 * out['bowl'], out


def test_fall_backs_blend_instead_of_meeting_at_a_hard_edge():
    """Where the owner cannot see, near the zenith and nadir and on the body, the cameras are weighed by their
    sampling (to the 8th power), faded towards their image edges: at the sample rig's nadir, where the left and right
    cameras meet at azimuth 0 by symmetry, no camera's weight jumps between neighbouring columns."""
    from vantage.core.analysis import Engine
    p = tigor_sample_project()
    eng = Engine()
    lut = SV.build(p, eng, None, SPHERE)
    az, el = SV.pano_axes(1024)
    rows = np.nonzero(el < -78)[0]
    cols = np.nonzero(np.abs(az) < 10)[0]
    W = np.stack([lut.weight[u][np.ix_(rows, cols)] for u in lut.uids])
    both = lut.covered[np.ix_(rows, cols)]
    jump = np.abs(np.diff(W, axis=2)) * (both[:, 1:] & both[:, :-1])[None]
    assert both.any() and jump.max() < 0.25, jump.max()
    g = SV._soft(np.array([[10.0, 10.0], [10.0, 5.0]]), np.ones((2, 2), bool), np.ones((2, 2)))
    assert g[:, 0] == pytest.approx([0.5, 0.5]) and g[0, 1] > 0.99 and np.allclose(g.sum(0), 1.0)


@pytest.mark.slow
def test_the_car_overlay_is_the_vehicle_mesh_drawn_exactly(setup):
    """The overlay is the vehicle mesh (not the simplified occluder) drawn with a z-buffer: pixel for pixel the same
    car and depth as a ray cast against the mesh, from the top and from a corner; a clean outline (one run of car per
    row from the top), the glass darker than the body, the shading smooth."""
    p, eng, res = setup
    vg = eng.vehicle_geom(p)
    cm = SV.car_mesh(vg)
    assert len(cm.tri) == vg.mesh.n_tris and cm.normals.shape == cm.tri.shape
    shape, fp = BW.shape_of(p), BW.footprint(res)
    for name in ('top', 'rear_left'):
        spec = SV.ViewSpec.from_dict({'kind': 'bowl', 'width': 320, 'height': 180, 'params': {'preset': name}})
        vc = SV.virtual_camera(spec, fp, shape, target_z=0.7)
        z, rgba = SV.raster_car(vc, cm)
        dw, dopt = vc.rays()
        idx = np.arange(0, len(dw), 17)
        t, _ = vg.mesh.raycast(np.repeat(vc.pos[None], len(idx), 0), dw[idx])
        tr = z[idx] / dopt[idx, 2]
        hr, hc = np.isfinite(tr), np.isfinite(t)
        assert hc.sum() > 250 and (hr == hc).mean() > 0.995, (name, (hr == hc).mean())
        both = hr & hc
        assert np.percentile(np.abs(tr[both] - t[both]), 99) < 1e-6
        mask = rgba[..., 3] > 0
        assert np.array_equal(mask.ravel(), np.isfinite(z))
        if name == 'top':
            runs = [int(np.abs(np.diff(np.r_[0, r.astype(int), 0])).sum() // 2) for r in mask]
            assert max(runs) == 1                                  # no hole and no notch across any row
            width = mask.sum(1)[mask.any(1)]
            assert np.percentile(width, 90) - np.percentile(width, 10) <= 0.1 * width.max()   # a box from above
    from vantage.core.mesh import ROLE_GLASS
    glass = np.array([vg.mesh.parts[i].role == ROLE_GLASS for i in vg.mesh.face_part])
    assert cm.rgb[glass].mean() < 0.3 < cm.rgb[~glass].max()
    # smooth: neighbouring car pixels on the top view differ little in brightness, away from the parts' borders
    spec = SV.ViewSpec.from_dict({'kind': 'bowl', 'width': 640, 'height': 360, 'params': {'preset': 'top'}})
    z, rgba = SV.raster_car(SV.virtual_camera(spec, fp, shape, target_z=0.7), cm)
    lum = rgba[..., :3].astype(float).mean(2)
    m = (rgba[..., 3] > 0)
    d = np.abs(np.diff(lum, axis=1))[m[:, 1:] & m[:, :-1]]
    assert np.median(d) <= 1.0


# ============================================================================ lead review 2: a centre inside the car
def test_a_panorama_from_inside_the_car_paints_the_body_by_default():
    """A body-mounted rig's panorama centre lies inside the car: the directions down onto the floor near and under it
    are the car's flanks as the cameras see them (and a wedge straight down no camera sees). The tables say so
    (centre_inside_body, paint_body) and every stitcher paints that region a flat dark colour by default; a roof
    rig's centre is outside, and its roof is shown."""
    from vantage.core.analysis import Engine
    p = tigor_sample_project()                                     # the 6-cam v3: cameras on the body
    eng = Engine()
    lut = SV.build(p, eng, None, SV.preset('pano:1024'))
    assert lut.meta['centre_inside_body'] is True and lut.meta['paint_body'] is True
    assert SV.centre_inside_body(p, lut.meta['centre'])
    az, el = SV.pano_axes(1024)
    assert lut.body[np.argmin(np.abs(el + 89.5))].all()           # straight down: the floor under the car
    assert not lut.covered[np.argmin(np.abs(el + 89.5))].any()     # (which no camera sees)
    rng = np.random.default_rng(5)
    imgs = {u: rng.integers(60, 200, (96, 120, 3), dtype=np.uint8) for u in lut.uids}
    body = np.array([38, 38, 36])
    out = ST.stitch(lut, imgs)
    assert (out[lut.body] == body).all()
    shown = ST.stitch(lut, imgs, paint_body=False)
    assert not (shown[lut.body & lut.covered] == body).all(1).all()
    assert (shown[lut.body & ~lut.covered] == body).all()          # no camera there: painted either way
    live = SV.live_stitcher(lut)
    assert (live.stitch(imgs)[lut.body] == body).all()
    d = np.abs(live.stitch(imgs, paint_body=False).astype(int) - shown.astype(int))
    assert d.max() <= LIVE_TOL and d.mean() < 0.3, (d.max(), d.mean())             # random noise: see LIVE_TOL
    # the owner's roof rig: the centre over the roof is outside, the roof is shown
    r = rig()
    out = SV.build(r, eng, None, SV.preset('pano:1024'))
    assert out.meta['centre_inside_body'] is False and out.meta['paint_body'] is False
    assert not SV.centre_inside_body(r, out.meta['centre'])
