"""The consumer 360 camera and its mast as parts of the rig (core.mast360, core.mast_bracket, ui/workspaces/
mast360_ws.py): the proxy library entries, the unit added and moved as one change that leaves every other camera
alone, the study's figures against the hand study of the four-camera roof rig on the Tigor body (the lead's
reference: h 0.30 / 0.47 / 0.50 / 0.80 m), the recommendation, the GNSS figures, the printable parts, the
registrations and the page."""
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vantage.core import lens as L
from vantage.core import mast360 as MS
from vantage.core import mast_bracket as MB
from vantage.core import meshing as MM
from vantage.core.project import Camera, PhotoSet, Project, Sensor, Variant
from vantage.core.samples import tigor_sample_project

# the owner's four wide roof cameras (vehicle frame; yaw left +, pitch down +), all at the rig plane z 1.58
POSES = {'F': (1.700, 0.045, 1.58, 0.0, 3.6, 0.0), 'ML': (1.000, 0.560, 1.58, 90.0, 13.4, 0.0),
         'R': (0.300, -0.045, 1.58, -179.2, -5.0, 5.4), 'MR': (1.000, -0.560, 1.58, -90.0, 12.6, 0.0)}
# the reference per h: (az: (elevation °, ground m)), hidden m², out to m, first mode Hz
REF = {0.30: ({0: (-27.6, 3.60), 45: (-29.6, 3.31), 90: (-40.1, 2.23), 135: (-30.5, 3.19), 180: (-27.9, 3.55)},
              32.1, 4.47, 172),
       0.47: ({0: (-31.0, 3.41), 45: (-34.8, 2.95), 90: (-46.6, 1.94), 135: (-37.0, 2.72), 180: (-33.2, 3.13)},
              25.0, 3.65, 67),
       0.50: ({0: (-31.6, 3.38), 45: (-35.4, 2.93), 90: (-47.8, 1.89), 135: (-37.9, 2.67), 180: (-34.2, 3.06)},
              24.2, 3.62, 59),
       0.80: ({0: (-37.1, 3.15), 45: (-43.0, 2.55), 90: (-56.1, 1.60), 135: (-46.4, 2.27), 180: (-42.1, 2.63)},
              18.5, 3.34, 24)}


def standin(h=0.47, narrow=False) -> Project:
    """The stand-in: the Tigor template body, the four wide cameras locked, the 360 unit at (1.00, 0.00) on the rig
    plane (narrow: the two narrow cameras FN and RN as well, at guessed poses)."""
    p = tigor_sample_project()
    p.photos = PhotoSet()
    p.obstacles = []
    v = Variant(name='Roof · as fitted + 360 mast')
    for i, (t, (x, y, z, yaw, pitch, roll)) in enumerate(POSES.items()):
        v.cameras.append(Camera(tag=t, name=t, slot=i, x=x, y=y, z=z, yaw=yaw, pitch=pitch, roll=roll,
                                module_id='sturdecam31', lens_id='h05r2', port=i + 1, locked=True))
    if narrow:
        v.cameras.append(Camera(tag='FN', slot=4, x=1.75, y=0.0, z=1.58, yaw=0.0, pitch=2.0, lens_id='h03r2', port=5))
        v.cameras.append(Camera(tag='RN', slot=5, x=0.25, y=0.0, z=1.58, yaw=180.0, pitch=2.0, lens_id='h03r2',
                                port=6))
    p.variants = [v]
    p.active_uid = v.uid
    if h is not None:
        MS.add_360_mast(p, v, 1.0, 0.0, 1.58, h)
    return p


@pytest.fixture(scope='module')
def reference():
    p = standin(0.47)
    st = MS.Mast360Settings.from_dict({'heights_m': [0.3, 0.47, 0.5, 0.8]})
    return p, MS.run(p, settings=st, use_cache=False)


# ============================================================================ the library's proxy
def test_the_proxy_camera_is_in_the_library_and_says_it_is_a_proxy():
    m, ln = L.builtin_module(L.PROXY360_MODULE), L.builtin_lens(L.PROXY360_LENS)
    assert m is not None and ln is not None and ln.module_id == m.id
    assert L.is_proxy(m) and L.is_proxy(ln) and not L.is_proxy(L.builtin_module('sturdecam31'))
    assert m.vendor == '' and 'assumed' in m.note.lower() and 'Not from any datasheet' in ln.note
    assert ln.projection == 'equidistant' and ln.max_half_deg == 100.0
    assert L.model_fov(m, ln, circle=True) == pytest.approx((200.0, 200.0, 200.0))
    # 16 px/deg on the equidistant curve: r(θ) = f θ with f = 16·180/π px
    it = L.resolve(m, ln)
    assert it.f_px == pytest.approx(16 * 180 / math.pi) and (m.width_px, m.height_px) == (3200, 3200)
    assert m.weight_g * 2 == L.PROXY360_MASS_G
    # an old project without the entries is offered them when it is loaded
    mods, lenses = L.merge_builtins({}, {})
    assert L.PROXY360_MODULE in mods and L.PROXY360_LENS in lenses


def test_the_proxy_lens_resolution_can_be_set():
    p = standin(None)
    MS.set_px_per_deg(p, 20.0)
    assert MS.px_per_deg_of(p) == pytest.approx(20.0)
    assert p.modules[L.PROXY360_MODULE].width_px == 4000
    assert L.builtin_lens(L.PROXY360_LENS).focal_mm == pytest.approx(16 * 180 / math.pi * 1e-3)   # library unchanged


# ============================================================================ the unit
def test_adding_the_unit_puts_two_cameras_a_mast_and_a_body_and_moves_them_together():
    p = standin(None)
    v = p.variant
    before = [c.to_dict() for c in v.cameras]
    u = MS.add_360_mast(p, v, 1.0, 0.0, 1.58, 0.47)
    assert (u.a.tag, u.b.tag) == ('360A', '360B') and (u.a.yaw, u.b.yaw) == (0.0, 180.0)
    assert (u.a.x, u.b.x) == pytest.approx((1.015, 0.985)) and u.a.z == pytest.approx(2.05)
    assert u.a.port == 0 and u.a.sync == '' and u.a.module_id == L.PROXY360_MODULE
    assert u.mast.kind == 'cylinder' and u.mast.radius == pytest.approx(0.0125)
    assert u.mast.z - u.mast.height / 2 == pytest.approx(1.58) and u.h == pytest.approx(0.47)
    assert u.mast.z + u.mast.height / 2 == pytest.approx(2.05 - 0.095)            # up to the body's underside
    assert u.body.z + u.body.height / 2 == pytest.approx(2.075) and u.top_z == pytest.approx(2.075)
    assert [c.to_dict() for c in v.cameras[:4]] == before
    uids = u.uids()
    u2 = MS.add_360_mast(p, v, h=0.8)                                              # the rest kept
    assert u2.uids() == uids and u2.a.z == pytest.approx(2.38) and u2.x == pytest.approx(1.0)
    assert len(p.rig) == 2 and len(v.cameras) == 6
    assert [c.to_dict() for c in v.cameras[:4]] == before
    with pytest.raises(ValueError, match='no room'):
        MS.add_360_mast(p, v, h=0.05)
    assert MS.remove_360_mast(p, v) and MS.find_unit(p, v) is None and p.rig == []
    assert [c.to_dict() for c in v.cameras] == before


def test_adding_the_unit_is_one_undo_step_and_leaves_the_other_cameras_alone():
    from vantage.ui.store import ProjectStore
    p = standin(None, narrow=True)
    st = ProjectStore(p)
    before = [c.to_dict() for c in st.project.variant.cameras]
    n = st.undo.count()
    st.edit(['variant', 'rig', 'library'], lambda q: MS.add_360_mast(q, None, 1.0, 0.0, 1.58, 0.47), 'place')
    assert st.undo.count() == n + 1
    assert MS.find_unit(st.project) is not None
    assert [c.to_dict() for c in st.project.variant.cameras if not c.tag.startswith('360')] == before
    st.undo.undo()
    assert MS.find_unit(st.project) is None and st.project.rig == []
    assert [c.to_dict() for c in st.project.variant.cameras] == before
    st.undo.redo()
    assert MS.find_unit(st.project).h == pytest.approx(0.47)


def test_the_unit_and_the_settings_round_trip_and_old_files_open(tmp_path):
    p = standin(0.47)
    p.analysis.mast360 = MS.Mast360Settings.from_dict({'heights_m': '0.4, 0.6', 'clearance_m': 2.3,
                                                       'frame_od_mm': 30}).to_dict()
    path = str(tmp_path / 'm.vantage')
    p.save(path)
    q = Project.load(path)
    u = MS.find_unit(q)
    assert u is not None and u.h == pytest.approx(0.47) and u.body_above == pytest.approx(0.025)
    st = MS.settings_of(q)
    assert st.heights_m == (0.4, 0.6) and st.clearance_m == 2.3 and st.frame_od_mm == 30
    assert MS.Mast360Settings.from_dict(st.to_dict()) == st
    old = tigor_sample_project()
    assert MS.settings_of(old) == MS.Mast360Settings() and MS.find_unit(old) is None
    junk = MS.Mast360Settings.from_dict({'clearance_m': 'high', 'heights_m': [0.5, 'x', -1, 99], 'x_m': None,
                                         'frame_shape': 'oval', 'clearance_matters': 'yes'})
    assert junk.clearance_m == 2.10 and junk.heights_m == (0.5,) and junk.frame_shape == 'round'
    assert junk.clearance_matters is True


# ============================================================================ the study against the reference
@pytest.mark.slow
def test_the_reference_figures_per_height(reference):
    p, res = reference
    assert res is not None and [r['h_m'] for r in res.heights] == [0.3, 0.47, 0.5, 0.8]
    for h, (limits, area, out_to, mode) in REF.items():
        r = res.at(h)
        assert r['lens_z_m'] == pytest.approx(1.58 + h) and r['top_z_m'] == pytest.approx(1.58 + h + 0.025)
        for az, (el, ground) in limits.items():
            got = r['principal'][str(az)]
            assert got['el_deg'] == pytest.approx(el, abs=0.3), (h, az)
            assert got['ground_m'] == pytest.approx(ground, abs=0.05), (h, az)
        for az in (45, 90, 135):                                  # the car is symmetric: so are the limits
            assert r['principal'][str(-az)]['el_deg'] == pytest.approx(r['principal'][str(az)]['el_deg'], abs=0.3)
        assert r['hidden_area_m2'] == pytest.approx(area, abs=0.3)
        assert r['out_to_m'] == pytest.approx(out_to, abs=0.05)
        assert r['bending']['first_mode_hz'] == pytest.approx(mode, abs=1.0)
        # no rig camera has any of the mast or the 360 body inside its lens field
        assert [c['tag'] for c in r['rig_cameras']] == ['F', 'ML', 'R', 'MR']
        assert all(c['in_field_points'] == 0 and c['image_share'] == 0 for c in r['rig_cameras'])
        assert r['rig_cameras_seeing'] == []
    assert res.at(0.47)['bending']['deflection_1g_mm'] == pytest.approx(0.06, abs=0.01)


@pytest.mark.slow
def test_the_blockers_ahead_and_behind_are_the_bonnet_and_the_boot(reference):
    _, res = reference
    r = res.at(0.47)
    ahead, behind = r['principal']['0'], r['principal']['180']
    assert ahead['blocker'].startswith('the body') and behind['blocker'].startswith('the body')
    assert ahead['hit'][0] == pytest.approx(3.17, abs=0.1) and ahead['hit'][2] == pytest.approx(0.73, abs=0.1)
    assert behind['hit'][0] < 0.0 and behind['hit'][2] > 1.0          # the boot lid, behind the rear axle
    assert all(p['blocker'] for p in r['profile']) and len(r['profile']) == 360


@pytest.mark.slow
def test_the_recommendation_is_the_highest_height_under_the_clearance(reference):
    _, res = reference
    rec = res.recommendation
    assert rec['h_m'] == pytest.approx(0.47) and rec['limited_by'] == 'clearance'
    assert rec['top_z_m'] == pytest.approx(2.075) and rec['top_z_m'] < 2.10
    assert any(t.startswith('Clearance') for t in rec['reasons'])
    assert any(t.startswith('Stiffness') for t in rec['reasons'])
    assert any('no rig camera' in t for t in rec['reasons'])
    assert res.at(0.5)['clearance']['over'] and not res.at(0.47)['clearance']['over']
    assert res.findings == []                                         # the unit at 0.47: nothing to flag
    s = MS.summary(res)
    assert s['recommendation']['h_m'] == 0.47 and len(s['heights']) == 4 and 'PROXY' not in s['text']
    json.dumps(MS.to_doc(res, None))


def test_the_recommendation_without_the_clearance_follows_the_stiffness():
    pl = {'body_mm': [46.0, 120.0, 24.0], 'body_above_m': 0.025, 'tube_od_mm': 25.0, 'base_z_m': 1.58}
    st = MS.Mast360Settings()
    assert MS.recommend_h(st, pl)['h_m'] == pytest.approx(0.47)
    free = MS.Mast360Settings.from_dict({'clearance_matters': False})
    rec = MS.recommend_h(free, pl)
    assert rec['limited_by'] == 'stiffness'
    f = MS.bending(rec['h_m'] - 0.095, 25, 2, 68.9, 2700, 0.18)['first_mode_hz']
    f_up = MS.bending(rec['h_m'] + 0.01 - 0.095, 25, 2, 68.9, 2700, 0.18)['first_mode_hz']
    assert f >= 30.0 > f_up
    low = MS.Mast360Settings.from_dict({'clearance_m': 1.6})
    assert MS.recommend_h(low, pl)['h_m'] is None and 'no mast height' in MS.recommend_h(low, pl)['why']


def test_the_bending_mode_is_the_cantilever_with_a_tip_mass():
    b = MS.bending(0.375, 25.0, 2.0, 68.9, 2700.0, 0.18)
    I = math.pi / 64 * (0.025 ** 4 - 0.021 ** 4)
    EI = 68.9e9 * I
    m = 2700 * math.pi / 4 * (0.025 ** 2 - 0.021 ** 2) * 0.375
    assert b['first_mode_hz'] == pytest.approx(math.sqrt(3 * EI / (0.375 ** 3 * (0.18 + 33 / 140 * m))) / 2 / math.pi)
    assert b['first_mode_hz'] == pytest.approx(66.8, abs=0.3)


@pytest.mark.slow
def test_a_narrow_camera_that_looks_at_the_mast_sees_it():
    p = standin(0.47, narrow=True)
    v = p.variant
    v.cameras.append(Camera(tag='UP', slot=6, x=1.6, y=0.0, z=1.70, yaw=180.0, pitch=-10.0, lens_id='h03r2', port=7))
    res = MS.run(p, settings=MS.Mast360Settings.from_dict({'heights_m': [], 'include_current': True}),
                 use_cache=False)
    r = res.at(0.47)
    rows = {c['tag']: c for c in r['rig_cameras']}
    assert set(rows) == {'F', 'ML', 'R', 'MR', 'FN', 'RN', 'UP'}
    assert rows['UP']['sees'] and rows['UP']['image_share'] > 0.005 and rows['UP']['visible_points'] > 0
    assert 'UP' in r['rig_cameras_seeing']
    assert any(f['kind'] == 'in_view' and f['camera'] == 'UP' for f in res.findings)


@pytest.mark.slow
def test_gnss_distance_and_sky_when_an_antenna_is_present():
    p = standin(0.47)
    p.variant.sensors.append(Sensor(tag='G1', name='GNSS', kind='gnss', model_id='ublox_ann_mb_00', x=0.40, y=0.0,
                                    z=1.60, pitch=0.0))
    res = MS.run(p, settings=MS.Mast360Settings.from_dict({'heights_m': [0.8], 'include_current': False}),
                 use_cache=False)
    for r in res.heights:
        (g,) = r['gnss']
        assert g['tag'] == 'G1' and g['distance_m'] == pytest.approx(0.60, abs=1e-6)
        assert g['mask_deg'] == 10.0 and 0.0 < g['sky_blocked_by_mast'] < 0.2 and g['max_el_deg'] > 10.0
    assert any(t.startswith('GNSS G1') for t in res.recommendation['reasons'])


# ============================================================================ the printable parts
def test_the_parts_are_watertight_and_a_part_without_its_figures_says_so(tmp_path):
    pr = MB.build(MB.PartsSpec(frame_od_mm=30.0, h_m=0.47, tube_length_m=0.375))
    assert [p.id for p in pr.parts] == ['top_adapter', 'base_saddle', 'base_cap']
    for part in pr.parts:
        assert part.generated and part.check['ok'] and part.check['shells'] == 1, part.id
        assert part.mass_g > 5 and min(part.size_mm) > 10
    files = dict(MB.files(pr))
    assert set(files) == set(MB.FILE_NAMES)
    V, F, _, _ = MM.read_stl(files['mast360_top_adapter.stl'])
    assert MM.check(V, F)['ok']
    doc = json.loads(files['mast360_parts.json'])
    assert doc['spec']['frame_od_mm'] == 30.0 and doc['parts'][0]['mesh']['ok']
    # the rig frame's tube is not known: no base clamp, and the parts file says what it needs
    pr = MB.build(MB.PartsSpec())
    gen = {p.id: p for p in pr.parts}
    assert gen['top_adapter'].generated and not gen['base_saddle'].generated
    assert 'frame' in gen['base_saddle'].missing[0]
    assert [n for n, _ in MB.files(pr)] == list(MB.FILE_NAMES[:2])
    sq = MB.build(MB.PartsSpec(frame_od_mm=25.0, frame_shape='square'))
    assert all(p.check['ok'] for p in sq.parts)


def test_the_top_adapter_is_keyed_to_lens_a():
    s = MB.PartsSpec()
    solid = MB.top_adapter(s)
    z_top = MB.SLEEVE_MM + MB.PLATE_MM + MB.POCKET_MM
    # the pocket runs the body's thickness along +x (lens A) and its width across: inside at (0, 20); the wall at
    # (-14.5, 0) and (0, 25)
    inside = solid(np.array([[0.0, 20.0, z_top - 0.5]]))[0]
    wall = solid(np.array([[-14.5, 0.0, z_top - 0.5], [0.0, 25.0, z_top - 0.5]])).max()
    assert inside > 0 and wall < 0
    # the notch is on the +x rim only
    hx = max((s.body_t_mm + 0.5) / 2 + s.wall_mm, s.tube_od_mm / 2 + 0.25 + s.wall_mm)
    assert solid(np.array([[hx - 0.5, 0.0, z_top - 0.5]]))[0] > 0 > solid(np.array([[-hx + 0.5, 0.0, z_top - 0.5]]))[0]


# ============================================================================ registrations, batch, tool
def test_the_study_is_registered_everywhere():
    from vantage.assistant import tools as T
    from vantage.core import exporters18, studies
    from vantage.mcp import batchrun, service
    from vantage.ui import pages19
    from vantage.assistant import page_guide19
    s = studies.get('mast360')
    assert s is not None and s.core == 'mast360' and not s.missing() and studies.get('360_mast') is s
    assert 'mast360' not in studies.problems()
    assert 'get_mast360' in T.BY_NAME and service.HINTS['get_mast360'] == 'R'
    for flag in ('--mast360', '--mast360-heights', '--mast360-clearance', '--mast360-at'):
        assert flag in batchrun.ALLOW
    assert 'mast360' in exporters18.FORMATS18
    assert any(p['key'] == 'mast360' for p in pages19.PAGES)
    G = lambda page, *a, **k: page                                                     # noqa: E731
    assert 'mast360' in page_guide19.guides(G, None, lambda *a: a, None, None)


@pytest.mark.slow
def test_the_batch_option_writes_the_files(tmp_path):
    p = standin(0.47)
    p.analysis.mast360 = {'heights_m': [0.47], 'frame_od_mm': 30.0}
    out = tmp_path / 'mast'
    args = SimpleNamespace(mast360=str(out), mast360_heights=None, mast360_clearance=None, mast360_at=None)
    stamped = []
    helpers = {'out': lambda doc, dest: None, 'stamped': lambda paths, opt, dest: stamped.extend(paths) or paths,
               'progress': lambda name: (lambda f, *a: None)}
    assert MS.batch(p, None, args, helpers) == 0
    names = sorted(os.listdir(out))
    assert names == sorted(MS.export_names(p))
    doc = json.load(open(out / 'mast360.json'))
    assert doc['recommendation']['h_m'] == 0.47 and doc['heights'][0]['profile'][0]['blocker']
    args.mast360_at = 'nope'
    assert MS.batch(p, None, args, helpers) == 2


@pytest.mark.slow
def test_the_assistant_tool_studies_a_copy():
    p = standin(None)
    tc = SimpleNamespace(project=p, engine=None)
    out = MS.tool(tc, heights='0.47', clearance_m=2.1)
    assert out['recommendation']['h_m'] == 0.47 and 'note' in out          # not placed: studied at the rig centre
    assert out['placement']['source']['x_m'].startswith('default') and out['placement']['x_m'] == pytest.approx(1.0)
    assert MS.find_unit(p) is None and p.rig == []


# ============================================================================ the page
@pytest.mark.gui
@pytest.mark.slow
def test_the_page_places_the_unit_runs_and_exports(tmp_path):
    from PyQt6.QtWidgets import QApplication
    from vantage.ui.store import ProjectStore
    from vantage.ui.workspaces.mast360_ws import Mast360Page
    app = QApplication.instance()
    store = ProjectStore(standin(None))
    store.project.analysis.mast360 = {'heights_m': [0.3, 0.8]}
    ctx = SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None)
    pg = Mast360Page(ctx)
    pg.show()
    app.processEvents()
    assert pg.b_place.text() == 'Place on the car' and not pg.b_remove.isEnabled()
    assert pg.placement()['x'] == pytest.approx(1.0) and pg.placement()['base_z'] == pytest.approx(1.58)
    n = store.undo.count()
    assert pg.place_unit({'h': 0.47})
    assert store.undo.count() == n + 1 and MS.find_unit(store.project).h == pytest.approx(0.47)
    app.processEvents()
    pg.sync_settings()
    assert pg.b_place.text() == 'Move' and pg.b_remove.isEnabled()
    assert not pg.place_unit({'h': 0.05}) and store.undo.count() == n + 1          # refused: no step
    assert pg.run_now()
    t = time.time()
    while (pg.result is None or pg.busy) and time.time() - t < 60:
        app.processEvents()
    res = pg.result
    assert res is not None and [r['h_m'] for r in res.heights] == [0.3, 0.47, 0.8]      # the current one added
    rows = pg.height_rows()
    assert [r[0] for r in rows] == ['0.3', '0.47', '0.8'] and rows[2][2] == 'over' and pg.t_az.rowCount() == 8
    assert all(pg.maps[i].isVisibleTo(pg) for i in range(3)) and not pg.maps[3].isVisibleTo(pg)
    assert 'Recommended h 0.47 m' in pg.head.text()
    paths = pg.write_export(res, str(tmp_path))
    names = {os.path.basename(x) for x in paths}
    assert {'mast360.json', 'mast360_hidden_ground.png', 'mast360_top_adapter.stl'} <= names
    assert pg.set_px_per_deg(20.0) and MS.px_per_deg_of(store.project) == pytest.approx(20.0)
    assert pg.remove_unit() and MS.find_unit(store.project) is None
    store.undo.undo()
    assert MS.find_unit(store.project) is not None
    pg.shutdown()


def test_docs_name_the_flags_settings_tool_and_method():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def read(*p):
        return open(os.path.join(root, *p), encoding='utf-8').read()
    cli = read('docs', 'command-line.md')
    for word in ('--mast360', '--mast360-heights', '--mast360-clearance', '--mast360-at', '`get_mast360`', '`mast360`'):
        assert word in cli, word
    fmt = read('docs', 'project-format.md')
    for k in MS.Mast360Settings().to_dict():
        assert f'`{k}`' in fmt, k
    assert 'mast360' in read('docs', 'project.schema.json')
    doc = read('docs', 'mast360.md')
    for word in ('PROXY', '33/140', 'Rayleigh', 'ASME B18.2.1', 'Limits', MS.SCHEMA, MB.SCHEMA, '25.0 m²', '67 Hz'):
        assert word in doc, word
    assert '### 360 camera mast' in read('docs', 'user-guide.md')
