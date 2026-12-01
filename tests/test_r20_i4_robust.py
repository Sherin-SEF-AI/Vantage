"""Round 20, I4 (simulation and data): fixes found reviewing the area.

* Saved settings that a hand edit or an old file made junk (a list where a name goes, infinity in a list of spawn
  points, a number where the factor list goes) open with defaults instead of raising.
* Outside files: a bag whose own message definitions are recursive, nuScenes tables that are not lists of records,
  JSON nested past the parser's stack: a clear ValueError, never a RecursionError, AttributeError or TypeError.
* The CARLA rig plan works out each lens's rays, views and remap tables once per build (the sample's six identical
  cameras: one, not six), with the same tables as before.
* The drive-log check's result is marked out of date when the vehicle or the rig parts change (they mask the body
  in the extrinsics check); the fleet twin offers no tolerance when nothing was measured; texts that went stale."""
import json
import os
import tempfile
import time
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('XDG_CONFIG_HOME', tempfile.mkdtemp(prefix='vantage-test-cfg-'))

import numpy as np
import pytest


# ============================================================================== saved settings
def test_settings_with_junk_values_open_with_defaults():
    from vantage.core import critical_carla as CC
    from vantage.core import detection as DT
    from vantage.core import detection_eval as DE
    from vantage.core import experiments as EX
    from vantage.core import rig_perception as RP
    for bad in ([], {}, ['yolox_s']):
        assert DT.DetectorSettings.from_dict({'model': bad}).model == DT.DetectorSettings().model
        assert DE.DetectionSettings.from_dict({'model': bad}).model == DE.DetectionSettings().model
        assert RP.RigPerceptionSettings.from_dict({'model': bad}).to_dict() == RP.RigPerceptionSettings().to_dict()
    st = CC.CriticalCarlaSettings.from_dict({'spawn_points': [float('inf'), 3, float('-inf'), 'x', 7]})
    assert st.spawn_points == [3, 7]
    assert CC.CriticalCarlaSettings.from_dict({'spawn_points': float('inf')}).spawn_points == [-1]
    for bad in (-1, 2.5, float('nan'), True, 'x'):
        s = EX.ExperimentSettings.from_dict({'factors': bad, 'responses': bad})
        assert s.factors == [] and s.responses == []
    from vantage.core import neural_replay as NR
    from vantage.core import relight as RL
    cond = next(c for c in RL.CONDITIONS if c != 'none')
    assert NR.NeuralSettings.from_dict({'relight_conditions': [{}, [], None, cond, cond]}).relight_conditions == [cond]
    # a real one still reads
    ok = EX.ExperimentSettings.from_dict({'responses': [{'metric': 'coverage.blind_m2'}]})
    assert [r['metric'] for r in ok.responses] == ['coverage.blind_m2']


# ============================================================================== outside files
def test_recursive_message_definitions_are_a_value_error():
    from vantage.core import rosbag as RB
    data = b'\x00\x01\x00\x00' + b'\x00' * 8
    types = RB._Types({'p/msg/A': 'p/B[] b\n', 'p/msg/B': 'p/A[] a\n'}, parent=RB._TYPES)
    with pytest.raises(ValueError, match='contains itself'):
        types.decode('p/msg/A', data)
    with pytest.raises(ValueError, match='contains itself'):
        types.encoder('p/msg/A')
    # a type used twice through arrays is not recursive and still decodes
    ok = RB._Types({'p/msg/A': 'p/B[] b\np/C[] c\n', 'p/msg/C': 'p/B[] b\n', 'p/msg/B': 'uint8 x\n'}, parent=RB._TYPES)
    assert ok.decode('p/msg/A', b'\x00\x01\x00\x00' + b'\x00' * 8) == {'b': [], 'c': []}
    assert not ok._building


def _nus_folder(root):
    ver = os.path.join(root, 'v1.0-test')
    os.makedirs(ver)
    rows = {'sensor': [{'token': 's1', 'channel': 'CAM_F', 'modality': 'camera'}],
            'calibrated_sensor': [{'token': 'c1', 'sensor_token': 's1'}],
            'sample_data': [{'token': 'd1', 'calibrated_sensor_token': 'c1', 'timestamp': 1000, 'filename': 'x.jpg'}],
            'ego_pose': []}
    for n, r in rows.items():
        with open(os.path.join(ver, f'{n}.json'), 'w') as fh:
            json.dump(r, fh)
    return ver


def test_nuscenes_tables_that_are_not_lists_of_records(tmp_path):
    from vantage.core import drivelog as DL
    ver = _nus_folder(str(tmp_path))
    assert DL.open_log(str(tmp_path)).topics == {'CAM_F': 'sensor_msgs/msg/CompressedImage'}
    p = os.path.join(ver, 'sample_data.json')
    with open(p, 'w') as fh:
        fh.write('{"not": "a list"}')
    with pytest.raises(ValueError, match='sample_data.json .* not a nuScenes table'):
        DL.open_log(str(tmp_path))
    with open(p, 'w') as fh:                    # junk rows are left out; the good one is read
        json.dump([1, 'x', None, {'token': 7}, {'token': 'd2', 'calibrated_sensor_token': 'c1', 'timestamp': 'x'},
                   {'token': 'd1', 'calibrated_sensor_token': 'c1', 'timestamp': 1000}], fh)
    info = DL.open_log(str(tmp_path))
    assert info.counts == {'CAM_F': 1}
    with open(p, 'w') as fh:
        fh.write('[' * 200000 + ']' * 200000)
    with pytest.raises(ValueError, match='nested too deeply'):
        DL.open_log(str(tmp_path))


def test_fleet_import_of_json_nested_too_deeply(tmp_path):
    from vantage.core import fleet as FL
    from vantage.core import samples
    p = tmp_path / 'deep.json'
    p.write_text('[' * 200000 + ']' * 200000)
    with pytest.raises(FL.FleetImportError, match='nested too deeply'):
        FL.read_file(str(p), samples.tigor_sample_project())


# ============================================================================== the CARLA rig plan
def test_rig_plan_works_each_lens_out_once_with_the_same_tables(monkeypatch):
    from vantage.core import samples
    from vantage.core import simrig as SR
    from vantage.core.lens import resolve
    p = samples.tigor_sample_project()
    st = SR.SimSettings.from_dict({'image_scale': 0.1})
    calls = []
    real = SR.output_rays

    def counted(*a, **k):
        calls.append(a[1:3])
        return real(*a, **k)
    monkeypatch.setattr(SR, 'output_rays', counted)
    rig = SR.build(p, st)
    assert len(rig.doc['cameras']) == 6 and len(calls) == 1         # six cameras of one module and lens
    monkeypatch.setattr(SR, 'output_rays', real)
    for c in rig.doc['cameras']:                                    # the tables each camera would have had alone
        cam = next(x for x in p.variant.cameras if x.tag == c['tag'])
        intr = resolve(p.module_for(cam), p.lens_for(cam))
        w, h = c['image']['width'], c['image']['height']
        d, ok = SR.output_rays(intr, w, h, None)
        views = SR.plan_views(d, ok, float(intr.f_px) * w / intr.width, st.face_oversample)
        mx, my, offs = SR.remap_tables(d, ok, views)
        assert np.array_equal(rig.remaps[c['remap']['x']], mx) and np.array_equal(rig.remaps[c['remap']['y']], my)
        assert [v['width'] for v in c['views']] == [v.width for v in views] and c['atlas']['offsets'] == offs
        bl = SR.blend_tables(d, ok, views, offs)
        if bl is not None:
            for name, arr in zip(('idx', 'x', 'y', 'w'), bl):
                assert np.array_equal(rig.remaps[c['remap']['blend'][name]], arr)
    # a second lens is worked out on its own
    calls.clear()
    monkeypatch.setattr(SR, 'output_rays', counted)
    lens2 = next(k for k, ln in p.lenses.items() if k != 'h05r2' and ln.module_id in ('', 'sturdecam31'))
    p.variant.cameras[0].lens_id = lens2
    SR.build(p, st, tables=False)
    assert len(calls) == 2


def test_sample_dataset_limits_no_longer_say_no_weather():
    from vantage.core import dataset as DSET
    from vantage.core import drivescene as DS
    assert 'no weather' not in DSET.ASSUMPTIONS and 'no weather' not in DSET.__doc__
    assert 'no weather' not in DS.__doc__


# ============================================================================== pages
@pytest.fixture(scope='module')
def app():
    from PyQt6.QtWidgets import QApplication
    a = QApplication.instance() or QApplication([])
    from vantage.ui.theme import THEME, load_fonts
    load_fonts()
    THEME.apply(a, 'dark')
    return a


def _pump(app, s=0.2):
    t = time.time()
    while time.time() - t < s:
        app.processEvents()
        time.sleep(0.005)


def _page(cls, store):
    from PyQt6.QtCore import QSettings
    ctx = SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None,
                          settings=QSettings('Vantage-test', 'r20-i4'))
    pg = cls(ctx)
    pg.resize(1366, 768)
    return pg


@pytest.mark.gui
def test_drive_log_key_follows_the_vehicle_and_the_rig_parts(app):
    from vantage.core import samples
    from vantage.core.project import RigPart
    from vantage.ui.store import ProjectStore
    from vantage.ui.workspaces.drivelog_ws import DriveLogPage
    store = ProjectStore(samples.tigor_sample_project())
    pg = _page(DriveLogPage, store)
    try:
        assert {'vehicle', 'rig'} <= {str(s) for s in pg.depends}
        k0 = pg.key()
        store.edit('rig', lambda p: p.rig.append(RigPart(name='Rack')), 'Add a rack')
        k1 = pg.key()
        assert k1 != k0
        store.undo.undo()
        assert pg.key() == k0                               # undo back to the state the result was of
        store.edit('vehicle', lambda p: None, 'Vehicle')
        assert pg.key() != k0
    finally:
        pg.deleteLater()
        _pump(app, 0.05)


@pytest.mark.gui
def test_fleet_twin_offers_no_tolerance_when_nothing_was_measured(app):
    from vantage.core import samples
    from vantage.ui.store import ProjectStore
    from vantage.ui.workspaces.fleet_twin_ws import FleetTwinPage
    store = ProjectStore(samples.tigor_sample_project())
    pg = _page(FleetTwinPage, store)
    try:
        pg.show()
        t = time.time()
        while (pg.result is None or pg.busy) and time.time() - t < 60:
            _pump(app, 0.05)
        assert pg.result is not None and not pg.result.cells
        assert pg.b_sched.isEnabled() and not pg.b_tol.isEnabled()
    finally:
        pg.hide()
        pg.deleteLater()
        _pump(app, 0.05)


@pytest.mark.gui
def test_campaign_page_says_what_an_empty_selection_means(app):
    from PyQt6.QtWidgets import QLabel
    from vantage.core import samples
    from vantage.ui.store import ProjectStore
    from vantage.ui.workspaces import campaign_ws
    store = ProjectStore(samples.tigor_sample_project())
    pg = _page(campaign_ws.CampaignPage, store)
    try:
        texts = [w.text() for w in pg.findChildren(QLabel)]
        assert 'Rig variants (none ticked: the active one)' in texts
        assert any(t.startswith('Weathers (none ticked') for t in texts)
        assert 'port below' not in campaign_ws.EMPTY
    finally:
        pg.deleteLater()
        _pump(app, 0.05)


def test_sim_page_errors_read_without_the_class_name():
    from vantage.ui.workspaces.sim_ws import first_line
    assert first_line('ValueError: Nothing to simulate: the variant has no visible camera.\nTraceback …') == \
        'Nothing to simulate: the variant has no visible camera.'
    assert first_line('RuntimeError: No CARLA server answers on port 2000') == 'No CARLA server answers on port 2000'
    assert first_line('KeyError: \'F\'\nTraceback') == "KeyError: 'F'"         # a bug stays recognisable
    assert first_line('') == 'unknown error' and first_line(None) == 'unknown error'


@pytest.mark.gui
def test_redrive_button_shows_an_ampersand_not_a_shortcut(app):
    from vantage.core import samples
    from vantage.ui.store import ProjectStore
    from vantage.ui.workspaces.splat_ws import SplatPage
    pg = _page(SplatPage, ProjectStore(samples.tigor_sample_project()))
    try:
        assert pg.b_rd_run.text() == 'Calibrate && report'          # shows 'Calibrate & report'
        assert pg.b_rd_run.toolTip().startswith('Calibrate the confidence')
    finally:
        pg.deleteLater()
        _pump(app, 0.05)


def test_experiment_spec_with_junk_factors_is_refused_not_a_traceback(tmp_path):
    from vantage.core import experiments as EX
    from vantage.core import samples
    p = samples.tigor_sample_project()
    spec = tmp_path / 'spec.json'
    spec.write_text('{"factors": 5, "responses": "x"}')
    doc, code = EX.batch(p, str(spec), str(tmp_path / 'out'))
    assert code == 4 and 'Add a factor' in doc['error']
    spec.write_text('[' * 200000 + ']' * 200000)
    doc, code = EX.batch(p, str(spec), str(tmp_path / 'out'))
    assert code == 4 and 'nested too deeply' in doc['error']


def _gt_index(root, doc):
    d = os.path.join(root, 'ground_truth')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'index.json'), 'w') as fh:
        json.dump(dict(doc, schema='vantage.ground_truth/1'), fh)


def test_ground_truth_index_with_junk_structure_reads_clean(tmp_path):
    from vantage.core import groundtruth as GT
    obj = {'id': 1, 'class': 'car', 'bbox': [1, 2, 3, 4], 'bbox_full': None,
           'box3d': {'center': [1, 2, 0.5], 'size': [4, 2, 1.5], 'yaw_deg': 3.0}}
    good = {'cameras': {'F': {'channel': 'CAM_F', 'frames': [{'timestamp': 5, 'image': 'a.jpg', 'objects': [obj]}]}},
            'lidars': {'L1': {'sweeps': [{'timestamp': 5, 'lidarseg': 'x.bin'}]}}}
    _gt_index(str(tmp_path / 'good'), good)
    doc = GT.read(str(tmp_path / 'good'))
    assert {k: doc[k] for k in good} == good                    # a well-formed index is left as it is
    objs = [1, {'id': 2}, {'id': 3, 'class': 'car', 'bbox': [1, 2], 'box3d': [1]}]
    frames = [3, {'objects': 'x'}, {'timestamp': 1, 'objects': 'x'}, {'timestamp': 2, 'objects': objs}]
    _gt_index(str(tmp_path / 'bad'), {'cameras': {'F': 5, 'R': {'frames': {'x': 1}}, 'ML': {'frames': frames}},
                                      'lidars': [1, 2]})
    doc = GT.read(str(tmp_path / 'bad'))
    assert set(doc['cameras']) == {'R', 'ML'} and doc['cameras']['R']['frames'] == [] and doc['lidars'] == {}
    assert doc['cameras']['ML']['frames'] == [
        {'objects': []}, {'timestamp': 1, 'objects': []},
        {'timestamp': 2, 'objects': [{'id': 2}, {'id': 3, 'class': 'car', 'bbox': None, 'box3d': None}]}]
    s = GT.summary(doc)
    assert s['cameras'] == {'R': 0, 'ML': 3} and s['objects'] == 2 and s['objects_by_class'] == {'?': 1, 'car': 1}
    deep = tmp_path / 'deep' / 'ground_truth'
    deep.mkdir(parents=True)
    (deep / 'index.json').write_text('[' * 200000 + ']' * 200000)
    assert GT.read(str(tmp_path / 'deep')) is None


@pytest.mark.gui
def test_ground_truth_viewer_opens_a_junk_index_without_raising(app, tmp_path):
    from vantage.ui.gtview import GroundTruthView
    _gt_index(str(tmp_path), {'cameras': {'F': {'frames': [{'timestamp': 0, 'image': 'missing.jpg', 'objects': [
        {'id': 1, 'class': 'car', 'bbox': [0, 0, 'x', 4], 'box3d': {'center': 'x'}}]}]}, 'R': 7,
        'QL': {'frames': [{'image': 'x.jpg', 'objects': [{'class': 5}]}]}}, 'lidars': {'L1': {'sweeps': 'x'}}})
    v = GroundTruthView()
    try:
        v.resize(900, 600)
        v.show()
        assert v.set_run(str(tmp_path)) and v.cameras() == ['F', 'QL']
        _pump(app, 0.2)
        v.grab()                                                 # paints the frame it cannot read without raising
        v.cam.setCurrentIndex(1)                                 # a frame without its timestamp: said, not raised
        _pump(app, 0.2)
        v.show_frame()
        assert 'does not read' in v.canvas.caption and v.canvas.img is None
        v.grab()
    finally:
        v.hide()
        v.deleteLater()
        _pump(app, 0.05)


def _open_fds_to(path):
    out = 0
    for fd in os.listdir('/proc/self/fd'):
        try:
            if os.readlink(f'/proc/self/fd/{fd}') == path:
                out += 1
        except OSError:
            pass
    return out


def test_carla_server_start_does_not_keep_its_log_open(tmp_path, monkeypatch):
    """The server writes its log through its own descriptor: the app's copy is closed after the launch, and also when
    the launch fails. (Nothing is started: Popen is a stand-in.)"""
    from vantage.sim import server as SV
    root = tmp_path / 'carla'
    (root / os.path.dirname(SV.BINARY)).mkdir(parents=True)
    (root / SV.BINARY).write_text('')
    log = str(tmp_path / 'server.log')
    monkeypatch.setattr(SV, 'port_open', lambda *a, **k: False)

    class Proc:
        pid = 0

        def poll(self):
            return None
    monkeypatch.setattr(SV.subprocess, 'Popen', lambda *a, **k: Proc())
    s = SV.Server(str(root), port=2999, log_path=log)
    s.start()
    assert s.proc is not None and _open_fds_to(log) == 0

    def fail(*a, **k):
        raise FileNotFoundError('systemd-run')
    monkeypatch.setattr(SV.subprocess, 'Popen', fail)
    s2 = SV.Server(str(root), port=2998, log_path=log)
    with pytest.raises(FileNotFoundError):
        s2.start()
    assert _open_fds_to(log) == 0
