"""The 360 video stitch study (core/stitch360.py), its page, batch option, export and tool.

The reference figures are a hand calculation for a roof rig of four e-con STURDeCAM31 cameras with the H05R2 lens
(F, ML, R, MR round the roof at 1.58 m) done with Vantage's own lens model and pose code: the study must reproduce
them (angles to 0.2°, shares to 0.2 %). The blocked sphere figures are for the same four cameras on the Tigor body
with a proxy 360 camera on a 25 mm mast at the rig centre (lens 0.5 m above the rig) and the housings."""
from __future__ import annotations

import copy
import json
import math
import os

import numpy as np
import pytest

from vantage.core import lens as LZ
from vantage.core import stitch360 as SC
from vantage.core.project import Camera, RigPart, Variant
from vantage.core.samples import tigor_sample_project

POSES = {'F': (1.700, 0.045, 1.58, 0.0, 3.6, 0.0), 'ML': (1.000, 0.560, 1.58, 90.0, 13.4, 0.0),
         'R': (0.300, -0.045, 1.58, -179.2, -5.0, 5.4), 'MR': (1.000, -0.560, 1.58, -90.0, 12.6, 0.0)}


def _rig() -> object:
    """The four wide cameras on the Tigor body, plus a back-to-back proxy 360 camera (not stitched by default) on a
    mast: the stand-in of the owner's rig."""
    p = tigor_sample_project()
    p.name = 'stitch360 test rig'
    p.obstacles = []
    f_px = 16 * 180 / math.pi
    p.modules['proxy360'] = LZ.Module(
        id='proxy360', name='Consumer 360 (proxy)', vendor='', sensor='', width_px=3200, height_px=3200, pixel_um=1.0,
        interface='USB', fps=30.0, hw_sync=False, size_mm=(46.0, 120.0, 24.0), weight_g=0.0, cables_m=(),
        note='PROXY for the tests')
    p.lenses['proxy360_fisheye'] = LZ.Lens(
        id='proxy360_fisheye', name='360 fisheye (proxy)', label='fisheye', module_id='proxy360',
        focal_mm=f_px * 1e-3, f_number=0.0, focus_near_m=0.0, projection='equidistant',
        sheet_fov=(200.0, 200.0, 200.0), max_half_deg=100.0, note='PROXY for the tests')
    v = Variant(name='Roof + 360 mast')
    for i, (t, (x, y, z, yaw, pitch, roll)) in enumerate(POSES.items()):
        v.cameras.append(Camera(tag=t, name=t, location='Roof rig', slot=i, x=x, y=y, z=z, yaw=yaw, pitch=pitch,
                                roll=roll, module_id='sturdecam31', lens_id='h05r2', port=i + 1))
    zl = 1.58 + 0.5
    for t, dx, yaw, slot in (('A360', 0.015, 0.0, 6), ('B360', -0.015, 180.0, 7)):
        v.cameras.append(Camera(tag=t, name=t, location='360 mast', slot=slot, x=1.0 + dx, y=0.0, z=zl, yaw=yaw,
                                module_id='proxy360', lens_id='proxy360_fisheye', standoff_mm=0.0,
                                snap_normal=False))
    p.variants = [v]
    p.active_uid = v.uid
    body_bot = zl - 0.095
    p.rig = [RigPart(name='360 mast (proxy tube)', kind='cylinder', x=1.0, y=0.0, z=(1.532 + body_bot) / 2,
                     height=body_bot - 1.532, radius=0.0125, occludes=True, mountable=True),
             RigPart(name='360 camera body (proxy)', kind='box', x=1.0, y=0.0, z=zl + (0.025 - 0.095) / 2,
                     length=0.024, width=0.046, height=0.12, occludes=True, mountable=False)]
    return p


@pytest.fixture(scope='module')
def rig():
    from vantage.core.analysis import Engine
    p = _rig()
    eng = Engine()
    return p, eng, SC.run(p, eng)


def _cam(res, tag):
    return next(r for r in res.cams if r['tag'] == tag)


# ============================================================================ the reference figures
def test_the_default_cameras_are_the_four_wide_ones(rig):
    p, _, res = rig
    assert SC.auto_cameras(p) == ['F', 'ML', 'R', 'MR']
    assert [r['tag'] for r in res.cams] == ['F', 'ML', 'R', 'MR']
    assert res.centre == pytest.approx((1.0, 0.0, 1.58), abs=1e-9)          # the cameras' centroid
    assert res.pano_ppd == 16.0


def test_each_camera_matches_the_hand_calculation(rig):
    _, _, res = rig
    for tag in POSES:
        r = _cam(res, tag)
        hf = r['half_fov']
        assert (hf['h'], hf['v'], hf['d']) == pytest.approx((64.46, 49.57, 85.07), abs=0.01)
        s = {x['angle_deg']: (x['radial'], x['tangential']) for x in r['sampling']}
        assert s[0.0] == pytest.approx((15.24, 15.24), abs=0.01)
        assert s[45.0] == pytest.approx((15.59, 17.23), abs=0.01)
        assert s[60.0] == pytest.approx((11.97, 18.35), abs=0.01)
        assert 128.5 - 0.2 <= r['horizon_deg'] <= 129.7 + 0.2
        # radial 15.24 px/deg on axis, at most 15.9 near 37°: under 16 out to about 80° (beyond, the library lens's
        # fitted curve, made from its stated fields of view with no distortion table, rises in the corner)
        assert len(r['under_samples_deg']) == 1 and r['under_samples_deg'][0][0] == 0.0
        assert 78 < r['under_samples_deg'][0][1] < 83
    vt = {t: _cam(res, t)['vertical']['free'] for t in POSES}
    ref = {'F': (45.9, -53.2), 'ML': (36.1, -63.0), 'R': (54.7, -44.8), 'MR': (36.9, -62.2)}
    for t, (top, bot) in ref.items():
        assert vt[t]['top'] == pytest.approx(top, abs=0.2) and vt[t]['bottom'] == pytest.approx(bot, abs=0.2), t


def test_horizon_up_and_down_and_sphere_free_of_the_car(rig):
    _, _, res = rig
    hz, vf, sp = res.horizon, res.vertical['free'], res.sphere
    assert hz['two_or_more_free_deg'] == pytest.approx(155.8, abs=0.2)
    assert hz['min_cameras_free'] >= 1 and hz['gaps_free'] == []
    assert vf['lowest_sky']['el'] == pytest.approx(36.1, abs=0.2) and vf['lowest_sky']['az'] == pytest.approx(81, abs=1)
    assert vf['highest_road']['el'] == pytest.approx(-44.7, abs=0.2)
    assert vf['highest_road']['az'] == pytest.approx(-178, abs=1)
    assert 100 * sp['seen_free'] == pytest.approx(77.9, abs=0.2)
    assert 100 * sp['two_free'] == pytest.approx(39.8, abs=0.2)


def test_the_body_mast_and_housings_lower_the_sphere(rig):
    p, eng, res = rig
    assert res.blocking
    sp = res.sphere
    assert 100 * sp['seen'] == pytest.approx(71.2, abs=0.2)
    assert 100 * sp['two'] == pytest.approx(27.2, abs=0.2)
    assert sp['seen'] < sp['seen_free'] and sp['two'] < sp['two_free']
    vb = res.vertical['blocked']
    assert vb['highest_road']['el'] > res.vertical['free']['highest_road']['el']      # the roof hides the road
    # blocking off: the figures are the free ones
    q = copy.deepcopy(p)
    q.analysis.stitch360 = {'blocking': False}
    free = SC.run(q, eng)
    assert not free.blocking
    assert free.sphere['seen'] == free.sphere['seen_free'] == pytest.approx(sp['seen_free'])


def test_seam_parallax_matches_the_hand_calculation(rig):
    _, _, res = rig
    seams = {s['pair']: s for s in res.seams}
    assert set(seams) == {'F–ML', 'ML–R', 'R–MR', 'MR–F'}
    ref = {'F–ML': ((158, 79, 39, 16), 788, 45), 'ML–R': ((169, 85, 42, 17), 846, 135),
           'R–MR': ((158, 79, 39, 16), 788, -135), 'MR–F': ((169, 85, 42, 17), 846, -45)}
    for pair, (px, one, az) in ref.items():
        s = seams[pair]
        assert s['azimuth'] == pytest.approx(az, abs=1.0)             # the middle of the overlap
        far = s['parallax'][0]
        assert far['stitch_m'] == 0.0 and far['under_1px_to_m'] is None
        assert [round(r['px']) for r in far['rows']] == pytest.approx(list(px), abs=1), pair
        assert far['under_1px_from_m'] == pytest.approx(one, rel=0.002), pair
        assert all(r['kind'] == 'lost' for r in far['rows'])
        assert 37 <= s['overlap_deg'] <= 41
    assert sum(s['overlap_deg'] for s in res.seams) == pytest.approx(res.horizon['two_or_more_free_deg'], abs=0.2)
    # at the hand calculation's own azimuths the first-order formula gives its figures exactly
    for (a, b, az), want in (((('F', 'ML', 45)), 787.6), ((('ML', 'R', 135)), 846.4)):
        A, B = np.array(POSES[a][:3]), np.array(POSES[b][:3])
        u = SC.dirs(az, 0.0)
        Bv = A - B
        across = float(np.linalg.norm(Bv - (Bv @ u) * u))
        assert SC.one_px_band(across, 0.0, 16.0)[0] == pytest.approx(want, abs=0.5)
        assert SC.join_error(across, 5.0, 0.0, 16.0)['px'] == pytest.approx(math.degrees(across / 5) * 16)


def test_a_nearer_stitch_distance_moves_the_join(rig):
    _, _, res = rig
    for s in res.seams:
        near = s['parallax'][1]
        assert near['stitch_m'] == 3.0
        lo, hi = near['under_1px_from_m'], near['under_1px_to_m']
        assert lo < 3.0 < hi                                           # under a pixel round the stitch distance
        assert all(r['kind'] == 'doubled' for r in near['rows'])       # beyond it: in both images
    e = SC.join_error(0.86, 2.0, 1 / 3.0, 16.0)
    assert e['kind'] == 'lost' and e['slice_m'] == pytest.approx(0.86 * (1 - 2 / 3))


def test_a_standing_person_at_the_seams(rig):
    _, _, res = rig
    for s in res.seams:
        ob, w = s['object'], s['wedge']
        a, b = s['cameras']
        assert ob[a]['whole_from_m'] is not None and ob[b]['whole_from_m'] is not None
        assert ob['whole_by_one_from_m'] == min(ob[a]['whole_from_m'], ob[b]['whole_from_m'])
        assert 1.0 < ob['whole_by_one_from_m'] < 10.0
        assert w['cut_area_m2'] > 0 and 1.0 < w['cut_depth_m'] < 10.0
        assert w['seam_whole_from_m'] is not None and w['seam_whole_from_m'] <= ob['whole_by_one_from_m'] + 0.3


# ============================================================================ gaps and findings
def test_a_gap_is_reported_when_a_camera_is_switched_off(rig):
    from vantage.core import rules
    p, eng, res = rig
    assert not [f for f in res.findings if f['kind'] in ('gap', 'gap_blocked')]
    assert [f['kind'] for f in res.findings] == ['under_sampled']      # 16 px/deg asked, about 15.5 given
    q = copy.deepcopy(p)
    q.analysis.stitch360 = {'cameras': ['F', 'ML', 'R']}
    out = SC.run(q, eng)
    gaps = out.horizon['gaps_free']
    assert len(gaps) == 1 and gaps[0]['centre_az'] == pytest.approx(-90, abs=5) and gaps[0]['width_deg'] > 30
    assert any(f['kind'] == 'gap' and f['severity'] == 'serious' for f in out.findings)
    assert len(out.seams) == 3 and any(s['gap_deg'] > 0 for s in out.seams)
    iss = SC.issues(q)                                                   # the Issues list, from the cached result
    assert any('no camera sees the horizon' in i.message for i in iss)
    assert 'stitch360' in rules.ISSUES19
    # switched off in the design (not visible): the default picks the other three, and the gap is there too
    r = copy.deepcopy(p)
    next(c for c in r.variant.cameras if c.tag == 'MR').visible = False
    assert SC.auto_cameras(r) == ['F', 'ML', 'R']
    assert SC.run(r, eng).horizon['gaps_free']


def test_sky_limit_finding_and_unknown_tags(rig):
    p, eng, _ = rig
    q = copy.deepcopy(p)
    q.analysis.stitch360 = {'sky_min_deg': 45.0, 'pano_width_px': 5000, 'cameras': ['F', 'ML', 'R', 'MR', 'nope']}
    out = SC.run(q, eng)
    kinds = [f['kind'] for f in out.findings]
    assert 'sky' in kinds and 'under_sampled' not in kinds               # 5000 px: 13.9 px/deg, under the cameras'
    assert any('nope' in n for n in out.notes)


def test_settings_are_tolerant_and_round_trip(tmp_path):
    from vantage.core.project import AnalysisSettings, Project
    st = SC.Stitch360Settings.from_dict({'pano_width_px': 1e9, 'distances_m': [50, 'x', 5, 5, -3, float('nan')],
                                         'cameras': ['F', 3, ' ML ', 'F'], 'blocking': 'no', 'sky_min_deg': 'high',
                                         'angles_deg': 'zero', 'sphere_samples': 12.6})
    assert st.pano_width_px == 32768 and st.distances_m == [0.3, 5.0, 50.0] and st.cameras == ['F', 'ML']
    assert st.blocking is True and st.sky_min_deg == 30.0 and st.angles_deg == [0.0, 45.0, 60.0]
    assert st.sphere_samples == 10_000
    assert SC.Stitch360Settings.from_dict(st.to_dict()) == st
    assert SC.Stitch360Settings.from_dict(None) == SC.Stitch360Settings()
    assert 'stitch360' in AnalysisSettings.__dataclass_fields__
    old = AnalysisSettings.from_dict({'resolution': {}})                 # a file from before: the default
    assert old.stitch360 == {}
    p = _rig()
    p.analysis.stitch360 = {'pano_width_px': 4096, 'stitch_m': 8.0}
    path = str(tmp_path / 'r.vantage')
    p.save(path)
    q = Project.load(path)
    assert SC.settings_of(q).pano_width_px == 4096 and SC.settings_of(q).stitch_m == 8.0


def test_the_result_is_cached_on_the_design_and_settings(rig):
    p, eng, _ = rig
    res = SC.run(p, eng)                     # (the other tests' runs may have pushed the fixture's out of the cache)
    assert SC.cached(p) is res and SC.run(p, eng) is res
    q = copy.deepcopy(p)
    q.variant.cameras[0].yaw += 1.0
    assert SC.cache_key(q) != SC.cache_key(p) and SC.cached(q) is None
    q = copy.deepcopy(p)
    q.analysis.stitch360 = {'pano_width_px': 4000}
    assert SC.cache_key(q) != SC.cache_key(p)


def test_cancel_returns_none(rig):
    p, eng, _ = rig
    q = copy.deepcopy(p)
    q.analysis.stitch360 = {'pano_width_px': 4321}
    assert SC.run(q, eng, cancel=lambda: True) is None


def test_no_camera_and_no_body():
    from vantage.core.project import Project
    p = Project()
    p.variant.cameras = []
    res = SC.run(p, use_cache=False)
    assert res.cams == [] and SC.text(res).startswith('No visible camera') and SC.export_names(p) == []
    q = _rig()
    q.vehicle.mesh = None
    res = SC.run(q, use_cache=False)
    assert not res.blocking and any('No vehicle model' in n for n in res.notes)
    assert res.sphere['seen'] == res.sphere['seen_free']


# ============================================================================ documents, files, registry
def test_documents_and_files(rig, tmp_path):
    p, _, res = rig
    doc = SC.to_doc(res, p)
    assert json.loads(json.dumps(doc)) == doc and doc['schema'] == SC.SCHEMA
    assert doc['sphere']['seen'] == pytest.approx(res.sphere['seen'], abs=1e-5) and len(doc['seams']) == 4
    assert 'B⊥' in doc['method'] and doc['assumptions']
    s = SC.summary(res)
    assert json.loads(json.dumps(s)) == s and s['cameras_stitched'] == ['F', 'ML', 'R', 'MR']
    assert 'uids' not in s['findings'][0]
    paths = SC.export(res, p, str(tmp_path))
    assert [os.path.basename(x) for x in paths] == list(SC.FILE_NAMES)
    for x in paths:
        if x.endswith('.png'):
            assert open(x, 'rb').read(8) == b'\x89PNG\r\n\x1a\n'
    rows = (tmp_path / 'stitch360_horizon.csv').read_text().splitlines()
    assert len(rows) == 1 + 7200 and rows[0].startswith('azimuth_deg,cameras_free,cameras,best_px_per_deg,F,ML')
    seams = (tmp_path / 'stitch360_seams.csv').read_text().splitlines()
    assert len(seams) == 1 + 4 * 2 * 4
    img = SC.coverage_image(res)
    assert img.shape == (360, 720, 3)
    az, el = SC.map_axes()
    j0 = int(np.argmin(abs(el)))
    assert (res.maps['count_free'][j0] >= 1).all()                     # the horizon is covered
    assert SC.ppd_image(res, 'F').shape == (360, 720, 3)
    text = SC.export_preview(SC.files(res, p))
    assert 'F–ML at +45' in text and 'warning' in text


def test_the_study_is_in_the_registry():
    from vantage.core import studies as ST
    s = ST.get('stitch360')
    assert s is not None and s is ST.get('stitch_360') and s.tool == 'get_stitch360' and s.page == 'stitch360'
    assert s.missing() == () and s.slot == 'stitch360' and 'engine' in s.needs
    probs = ST.problems()
    assert 'stitch360' not in probs and not [f for f in probs.get('', ()) if 'stitch360' in f]
    assert s.settings(tigor_sample_project()) == SC.Stitch360Settings()


def test_batch_option(rig, tmp_path, capsys):
    from vantage import batch, batch18
    from vantage.mcp import batchrun
    assert 'stitch360' in batch18.ROUND18_OPTIONS
    assert batch._GOES_WITH[('stitch360_width', 'stitch360_cameras', 'stitch360_stitch_m')] == ('stitch360',)
    for flag in ('--stitch360', '--stitch360-width', '--stitch360-cameras', '--stitch360-stitch-m'):
        assert flag in batchrun.ALLOW
    with pytest.raises(SystemExit, match='goes with --stitch360'):
        batch._modifiers(batch.parser().parse_args(['x.vantage', '--stitch360-width', '4096']))
    p, eng, _ = rig
    helpers = {'out': batch._out, 'stamped': batch._stamped, 'progress': batch._progress_line}
    out = tmp_path / 's'
    args = batch.parser().parse_args(['x.vantage', '--stitch360', str(out)])
    assert batch18.run_round18(p, eng, args, helpers) == 0
    assert sorted(os.listdir(out)) == sorted(SC.FILE_NAMES)
    err = capsys.readouterr().err
    assert '360 stitch: 4 cameras' in err and 'F–ML' in err
    one = tmp_path / 'one.json'
    args = batch.parser().parse_args(['x.vantage', '--stitch360', str(one), '--stitch360-cameras', 'F,ML,R',
                                      '--stitch360-width', '4096'])
    assert batch18.run_round18(p, eng, args, helpers) == 3            # the gap where MR was
    doc = json.loads(one.read_text('utf-8'))
    assert doc['settings']['pano_width_px'] == 4096 and doc['settings']['cameras'] == ['F', 'ML', 'R']
    q = copy.deepcopy(p)
    for c in q.variant.cameras:
        c.visible = False
    assert batch18.run_round18(q, eng, args, helpers) == 2


def test_export_format(rig, tmp_path):
    from vantage.core import exporters as ex
    p, eng, _ = rig
    f = ex.format_by_id('stitch360')
    assert f.multi and f.filename(p, p.variant) == [f'stitch360/{n}' for n in SC.FILE_NAMES]
    paths = ex.export(['stitch360'], p, None, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert [os.path.relpath(x, tmp_path).replace(os.sep, '/') for x in paths] == f.filename(p, p.variant)
    rel, text, size = ex.preview('stitch360', p, None, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert rel.endswith('stitch360/stitch360.json') and size > 1000 and '7 files' in text


def test_assistant_and_mcp_tool(rig):
    from vantage.assistant import r18_tools, tools as T
    from vantage.mcp import service as SV
    p, eng, _ = rig
    t = T.BY_NAME['get_stitch360']
    assert t in r18_tools.TOOLS_R18 and t.kind == 'compute' and SV.HINTS['get_stitch360'] == 'R'
    assert 'get_stitch360' in SV.BY_NAME
    tc = T.ToolContext(project=p.snapshot(), result=None, engine=eng)
    out = t.fn(tc)
    assert out['schema'] == SC.SCHEMA and out['cameras_stitched'] == ['F', 'ML', 'R', 'MR']
    assert json.loads(json.dumps(out)) == out
    one = t.fn(tc, camera='R', width_px=4096)
    assert [c['tag'] for c in one['cameras']] == ['R'] and one['panorama']['width_px'] == 4096
    assert t.fn(tc, cameras='F,ML,R')['horizon']['gaps']
    assert t.fn(tc, camera='nope')['error'].startswith('no stitched camera')
    assert t.fn(tc, variant='nope')['error'].startswith('no variant')


def test_docs_name_the_flags_settings_tool_and_schema():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cli = open(os.path.join(root, 'docs', 'command-line.md'), encoding='utf-8').read()
    for word in ('--stitch360', '--stitch360-width', '--stitch360-cameras', '--stitch360-stitch-m',
                 '`get_stitch360`'):
        assert word in cli, word
    fmt = open(os.path.join(root, 'docs', 'project-format.md'), encoding='utf-8').read()
    for k in SC.Stitch360Settings().to_dict():
        assert f'`{k}`' in fmt, k
    schema = json.loads(open(os.path.join(root, 'docs', 'project.schema.json'), encoding='utf-8').read())
    assert 'stitch360' in json.dumps(schema)
    doc = open(os.path.join(root, 'docs', 'stitch360.md'), encoding='utf-8').read()
    for word in ('equirectangular', 'radial', 'tangential', 'Fibonacci', '1/D', 'Limits', SC.SCHEMA, '155.8',
                 '71.2'):
        assert word in doc, word
    guide = open(os.path.join(root, 'docs', 'user-guide.md'), encoding='utf-8').read()
    assert '360 video stitch' in guide


# ============================================================================ the page
@pytest.mark.gui
@pytest.mark.slow
def test_the_page_builds_runs_and_exports(tmp_path):
    import time
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QApplication
    from vantage.ui.viewport3d import configure_default_format
    configure_default_format()
    app = QApplication.instance() or QApplication([])
    from vantage.ui.theme import THEME, load_fonts
    load_fonts()
    THEME.apply(app, 'dark')
    from vantage.ui import mainwindow as MW
    from vantage.ui.pages19 import PAGES
    from vantage.ui.workspaces.stitch360_ws import Stitch360Page

    def wait(cond, timeout=90.0):
        t = time.time()
        while time.time() - t < timeout:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.005)
        return False
    entry = next(x for x in PAGES if x['key'] == 'stitch360')
    assert MW.PAGE_CLASSES['stitch360'] == (entry['module'], entry['cls'])
    w = MW.MainWindow(_rig(), soft_3d=True)
    w.resize(1366, 768)
    w.show()
    try:
        assert wait(lambda: w.ctx.analysis.result is not None)
        w.set_page('stitch360')
        pg = w.page('stitch360')
        assert isinstance(pg, Stitch360Page)
        assert wait(lambda: pg.result is not None and not pg.busy and not pg.stale), (pg.status_text, pg.error)
        rows = pg.table_rows('cams')
        assert [r[0].split(' · ')[0] for r in rows] == ['F', 'ML', 'R', 'MR']
        assert rows[0][1] == '64.5 / 49.6 / 85.1°'
        assert len(pg.table_rows('seams')) == 4 and pg.pano.img is not None
        assert set(pg.cam_boxes) == {'F', 'ML', 'R', 'MR', 'A360', 'B360'} and pg.sw_auto.isChecked()
        assert not pg.cam_boxes['F'].isEnabled() and pg.cam_boxes['F'].isChecked()
        assert not pg.cam_boxes['A360'].isChecked()
        pg.seg_map.set_value('ppd')
        pg._show_map(pg.result)
        assert '16.0' in pg.map_note.text()
        from vantage.assistant import page_guide as PG
        assert PG.page_state('stitch360', w.store.project, w)['has_result']
        # a setting of the study is one undo step and makes a new result
        held = pg.result
        assert pg.set_option('pano_width_px', 4096)
        assert SC.settings_of(w.store.project).pano_width_px == 4096
        assert wait(lambda: pg.result is not None and pg.result is not held and not pg.busy and not pg.stale)
        assert pg.result.pano_ppd == pytest.approx(4096 / 360)
        assert pg.fields['centre_x'].value() == pytest.approx(1.0) and not pg.fields['centre_x'].isEnabled()
        pg.sw_centre.setChecked(False)                                   # the centre stays where it was
        st = SC.settings_of(w.store.project)
        assert not st.centre_auto and (st.centre_x, st.centre_y, st.centre_z) == pytest.approx((1.0, 0.0, 1.58))
        w.store.undo.undo()
        assert SC.settings_of(w.store.project).centre_auto
        # untick the automatic choice: the boxes take over; drop MR and the gap is found
        pg.sw_auto.setChecked(False)
        assert SC.settings_of(w.store.project).cameras == ['F', 'ML', 'R', 'MR']
        pg.cam_boxes['MR'].setChecked(False)
        assert SC.settings_of(w.store.project).cameras == ['F', 'ML', 'R']
        assert wait(lambda: pg.result is not None and len(pg.result.cams) == 3 and not pg.busy and not pg.stale)
        assert any(f['kind'] == 'gap' for f in pg.result.findings)
        paths = pg.write_export(pg.result, str(tmp_path))
        assert sorted(os.path.basename(x) for x in paths) == sorted(SC.FILE_NAMES)
        w.store.undo.undo()
        w.store.undo.undo()
        w.store.undo.undo()
        assert SC.settings_of(w.store.project) == SC.Stitch360Settings()
    finally:
        w.store.undo.setClean()
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        app.processEvents()
