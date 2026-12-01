"""Round 19, package A1: automatic calibration of every camera (core/auto_calib.py, its page, batch option and tool),
proved on synthetic footage through known lenses: the method decided from the frames, collection that stops at
"enough", the solve, the held-out check and the gates, apply as one undo step, the exports, crop modes."""
from __future__ import annotations

import copy
import json
import math
import os
import types

import numpy as np
import pytest

from vantage.core import auto_calib as AC, calib, samples
from vantage.core.lens import builtin_lens, builtin_module

MOD = builtin_module('sturdecam31')
WIDE = builtin_lens('h05r2')


@pytest.fixture(scope='module')
def sample():
    return samples.tigor_sample_project()


def _frames(kind, n=8, width=480, seed=0, rec=None):
    return [f for f, _ in AC.synthetic_frames(kind, MOD, WIDE, n=n, width=width, seed=seed, rec=rec)]


# =========================================================================== settings, plans, sources
def test_settings_round_trip_and_junk():
    st = AC.AutoSettings(board='charuco:12x9', square_mm=25.0, workers=3, holdout=False)
    back = AC.AutoSettings.from_dict(json.loads(json.dumps(st.to_dict())))
    assert back == st
    junk = AC.AutoSettings.from_dict({'workers': 99, 'seconds': float('nan'), 'max_side': 'big', 'board': 7,
                                      'holdout': 'yes', 'nonsense': 1})
    assert junk.workers == 8 and junk.seconds == 60.0 and junk.max_side == 1280 and junk.board == 'charuco:10x7'
    assert junk.holdout is True and AC.AutoSettings.from_dict(None) == AC.AutoSettings()
    assert calib.is_charuco(st.pattern()) and AC.AutoSettings(board='9x6').pattern() == (9, 6)


def test_default_plans_and_the_batch_spec(sample, tmp_path):
    p = copy.deepcopy(sample)
    plans = AC.default_plans(p)
    assert list(plans) == [c.tag for c in p.variant.cameras if c.visible]
    assert all(pl.source == '' and pl.method == 'auto' for pl in plans.values())
    with pytest.raises(ValueError, match='no camera stream'):
        AC.parse_spec('streams', p)
    p.streams = {'F': 'synthetic:board', 'R': 'rtsp://user:secret@10.0.0.9/cam'}
    plans = AC.default_plans(p)
    assert plans['F'].source == 'stream' and plans['ML'].source == ''
    assert set(AC.parse_spec('streams', p)) == {'F', 'R'}
    spec = AC.parse_spec('F=clip.mp4:board, ML=frames', p)
    assert (spec['F'].source, spec['F'].method) == ('clip.mp4', 'board') and spec['ML'].method == 'auto'
    pto = str(tmp_path / 'rig.pto')
    assert all(pl.method == 'stitcher' and pl.source == pto for pl in AC.parse_spec(pto, p).values())
    for bad in ('', 'F', 'ZZ=clip.mp4', 'F='):
        with pytest.raises(ValueError):
            AC.parse_spec(bad, p)
    # a consumer 360 camera (USB / Wi-Fi interface, off the platform's links) is skipped by default, said why
    from dataclasses import replace
    q = copy.deepcopy(sample)
    q.modules['usb360'] = replace(q.modules[q.variant.cameras[0].module_id], id='usb360', interface='USB 3.0')
    q.variant.cameras[0].module_id = 'usb360'
    pl = AC.default_plans(q)[q.variant.cameras[0].tag]
    assert pl.method == 'skip' and 'stitcher' in pl.note
    # a password in a stream URL never shows
    assert 'secret' not in AC.shown_source('rtsp://user:secret@10.0.0.9/cam')


def test_source_kinds(tmp_path):
    (tmp_path / 'frames').mkdir()
    (tmp_path / 'v.mp4').write_bytes(b'0')
    (tmp_path / 'b.mcap').write_bytes(b'0')
    assert AC.source_kind('') == '' and AC.source_kind('stream') == 'stream'
    assert AC.source_kind('synthetic:pan') == 'synthetic' and AC.source_kind(str(tmp_path / 'r.pto')) == 'stitcher'
    assert AC.source_kind(str(tmp_path / 'frames')) == 'folder' and AC.source_kind(str(tmp_path / 'v.mp4')) == 'video'
    assert AC.source_kind(str(tmp_path / 'b.mcap')) == 'recording'
    assert AC.source_kind('rtsp://10.0.0.9/cam') == 'live' and AC.source_kind('/dev/video0') == 'live'
    assert AC.shown_source(str(tmp_path / 'v.mp4')) == 'v.mp4' and AC.shown_source('') == 'none'


# =========================================================================== the decision
def test_the_method_is_decided_from_the_frames():
    board = AC.decide(_frames('board'), MOD, WIDE, AC.AutoSettings().pattern())
    assert board.method == 'board' and board.evidence['board_frames'] >= 6, board.text
    pan = AC.decide(_frames('pan', n=10), MOD, WIDE, AC.AutoSettings().pattern())
    assert pan.method == 'pan', (pan.text, pan.evidence)
    assert pan.evidence['rotation_share'] >= AC.ROTATION_SHARE and pan.evidence['turn_deg'] >= 1.0
    drive = AC.decide(_frames('drive'), MOD, WIDE, AC.AutoSettings().pattern())
    assert drive.method == 'pose', (drive.text, drive.evidence)
    assert drive.evidence['static_share'] >= 0.1 and 'installation check' in drive.text
    still = [_frames('drive', n=1)[0]] * 6
    none = AC.decide(still, MOD, WIDE, AC.AutoSettings().pattern())
    assert none.method == 'none' and 'hardly changes' in none.text
    assert AC.decide([], MOD, WIDE, None, 'stitcher').method == 'stitcher'
    assert AC.decide([], MOD, WIDE, None, 'recording').method == 'pose'


def test_a_drive_from_a_stream_needs_a_recording(sample):
    p = copy.deepcopy(sample)
    plans = {'F': AC.CameraPlan('F')}
    res = AC.run(p, plans, AC.AutoSettings(max_side=480), frames={'F': AC.synthetic_frames('drive', MOD, WIDE, 12)})
    r = res.row('F')
    assert r.method_used == 'pose' and r.decided == 'auto' and r.state == 'needs attention'
    assert 'recording of a drive' in r.reason and not r.accepted
    nothing = AC.run(p, {'ML': AC.CameraPlan('ML')}, AC.AutoSettings())
    assert nothing.row('ML').state == 'needs attention' and 'no source' in nothing.row('ML').reason


# =========================================================================== crop modes
def test_frames_are_calibrated_in_their_mode_and_stored_on_the_full_frame(sample):
    p = copy.deepcopy(sample)
    cam = p.variant.cameras[0]
    m, note = AC.module_for_frames(p, cam, 960, 768)
    assert (m.width_px, m.height_px) == (1920, 1536) and note == ''
    m, note = AC.module_for_frames(p, cam, 1920, 1080)              # a full-frame camera, frames of the crop mode
    assert (m.width_px, m.height_px) == (1920, 1080) and len(m.window) == 5 and '1080' in note
    with pytest.raises(ValueError, match='fit neither'):
        AC.module_for_frames(p, cam, 1000, 1000)
    cam.mode_id = '1080'                                            # the camera records the crop
    m, note = AC.module_for_frames(p, cam, 1920, 1080)
    assert (m.width_px, m.height_px) == (1920, 1080) and note == ''
    full, note = AC.module_for_frames(p, cam, 960, 768)             # full-frame footage of a crop camera
    assert (full.width_px, full.height_px) == (1920, 1536) and 'full' in note
    # a record made in the crop at half size lands on the full frame, the window's offset added
    rec = calib.make_record(960, 540, 437.0, 437.0, 479.5, 269.5, [0.01, 0, 0, 0], rms_px=0.2)
    rf = AC.full_frame_record(rec, m)
    assert (rf['width'], rf['height']) == (1920, 1536) and rf['fx'] == pytest.approx(874.0)
    assert rf['cy'] == pytest.approx(767.5) and rf['cx'] == pytest.approx(959.5) and rf['rms_px'] == pytest.approx(0.4)
    assert not calib.fatal_problems(rf, p.module_for(cam))


# =========================================================================== memory
def test_frames_are_kept_small_and_few():
    st = AC.AutoSettings(max_views=6, max_side=320)
    col = AC.BoardCollector(MOD, WIDE, st.pattern(), st.square_mm, st)
    for f in _frames('board', n=14, width=480):
        col.add(f)
    assert 4 <= len(col.views) <= 6 and col.seen == 14
    assert all(max(g.shape) <= 320 and g.dtype == np.uint8 and g.ndim == 2 for g, _, _ in col.views)
    if len(col.views) == 6:
        assert col.status()['enough'] and 'enough' in col.last['reason']
    src = AC.Source('synthetic:pan', AC.AutoSettings(max_side=200), MOD, WIDE)
    f, _ = src.next()
    src.close()
    assert max(f.shape) <= 200 and f.ndim == 2
    big = AC.prep(np.zeros((1536, 1920, 3), np.uint8), 640)
    assert big.shape == (512, 640)


# =========================================================================== end to end: two cameras at once
@pytest.fixture(scope='module')
def two(sample):
    """F looks at a board, R pans: both synthetic, collected at once, solved and checked."""
    p = copy.deepcopy(sample)
    plans = AC.default_plans(p)
    plans['F'].source = 'synthetic:board'
    plans['R'].source = 'synthetic:pan'
    plans['R'].unit_id = 'R-0042'
    s = AC.Session(plans, AC.AutoSettings(max_side=640, workers=2))
    seen = []
    res = s.run(p, tags=['F', 'R'], progress=lambda f, t='': seen.append(f))
    return p, res, s, seen


@pytest.mark.slow
def test_two_cameras_collect_until_enough_solve_and_pass_the_gates(two):
    p, res, s, seen = two
    assert [r.tag for r in res.rows] == ['F', 'R'] and seen[-1] == 1.0
    f, r = res.row('F'), res.row('R')
    assert (f.method_used, r.method_used) == ('board', 'pan') and f.decided == r.decided == 'auto'
    for row in (f, r):
        assert row.state == 'solved' and row.accepted, (row.tag, row.reason)
        assert row.live['stopped_by'] == 'enough' and row.live['enough']
        assert all(g['ok'] for g in row.gates) and {g['gate'] for g in row.gates} >= {
            'focal length', 'principal point', 'distortion curve', 'fits the camera', 'RMS', 'held-out check'}
        assert row.figures['rms_px'] < 0.6 and row.figures['vs_library']['max_px'] > 5
        h = row.figures['held_out']
        assert h['rms_px'] < 1.0 and h['library_rms_px'] > h['rms_px'], h
        assert (row.record['width'], row.record['height']) == (1920, 1536)
        # against the truth the footage was rendered through
        cam = p.variant.by_tag(row.tag)
        truth = AC.synthetic_truth(p.module_for(cam), p.nominal_lens_for(cam), cam.slot)
        assert abs(row.record['fx'] / truth['fx'] - 1) < 5e-3, (row.tag, row.record['fx'], truth['fx'])
        assert math.hypot(row.record['cx'] - truth['cx'], row.record['cy'] - truth['cy']) < 6.0
    assert f.live['kept'] < 30 and f.live['locked']                 # it stopped before the footage ran out
    assert r.live['keyframes'] >= AC.HOLDOUT_MIN and r.figures['pinned']
    assert r.unit_id == 'R-0042' and r.unit_id_from == 'user' and r.record['unit_id'] == 'R-0042'
    assert f.unit_id_from == 'default' and f.record['unit_id'] == f.unit_id
    assert 'board' in f.record['source'] and 'pan' in r.record['source']
    assert s.status()[0]['tag'] == 'F' and not s.running
    doc = AC.summary(res)
    assert doc['accepted'] == ['F', 'R'] and doc['states'] == {'solved': 2}
    json.dumps(AC.to_doc(res, p))


@pytest.mark.slow
def test_apply_is_one_undo_step_and_the_exports_are_written(two, tmp_path):
    import yaml

    from vantage.ui.store import ProjectStore
    p, res, _, _ = two
    res = copy.deepcopy(res)
    store = ProjectStore(copy.deepcopy(p))
    before = [c.calib for c in store.project.variant.cameras]
    box = {}
    store.edit(['variant'], lambda q: box.update(lines=AC.apply(q, res)), 'Automatic calibration · F, R')
    v = store.project.variant
    assert len(box['lines']) == 2 and v.by_tag('F').calib['unit_id'] == res.row('F').unit_id
    assert v.by_tag('R').calib['source'].startswith('auto calibration: lens calibration from a pan')
    assert AC.row_state(store.project, res.row('F')) == 'applied'
    store.undo.undo()
    assert [c.calib for c in store.project.variant.cameras] == before
    assert AC.row_state(store.project, res.row('F')) == 'solved'
    paths = AC.export(res, store.project, str(tmp_path / 'out'))
    names = {os.path.basename(x) for x in paths}
    assert names == {'auto_calibration.json', 'auto_calibration.pdf', 'F_opencv.yaml', 'F_camera_info.yaml',
                     'R_opencv.yaml', 'R_camera_info.yaml', 'kalibr_camchain.yaml'}
    back = calib.read_file(str(tmp_path / 'out' / 'F_opencv.yaml'))[0]
    assert back['fx'] == pytest.approx(res.row('F').record['fx']) and back['unit_id'] == res.row('F').unit_id
    ci = yaml.safe_load(open(tmp_path / 'out' / 'R_camera_info.yaml'))
    assert ci['distortion_model'] == 'equidistant' and ci['image_width'] == 1920 and len(ci['camera_matrix']['data']) == 9
    kc = yaml.safe_load(open(tmp_path / 'out' / 'kalibr_camchain.yaml'))
    assert kc['cam0']['distortion_model'] == 'equidistant' and kc['cam1']['rostopic'] == '/R/image_raw'
    assert open(tmp_path / 'out' / 'auto_calibration.pdf', 'rb').read(4) == b'%PDF'
    doc = json.load(open(tmp_path / 'out' / 'auto_calibration.json'))
    assert doc['schema'] == AC.SCHEMA and [c['tag'] for c in doc['cameras']] == ['F', 'R']
    # a camera that records the 1080 crop gets its files in the crop's image
    q = copy.deepcopy(store.project)
    q.variant.by_tag('F').mode_id = '1080'
    items = dict(AC.camera_records(q, res))
    assert (items['F']['width'], items['F']['height']) == (1920, 1080)
    assert items['F']['cy'] == pytest.approx(res.row('F').record['cy'] - (1536 - 1080) // 2)


@pytest.mark.slow
def test_a_lens_that_fails_a_gate_needs_attention_and_is_not_applied(sample):
    p = copy.deepcopy(sample)
    bad = calib.simulated_unit(MOD, WIDE, seed=5)
    bad = dict(bad, fx=bad['fx'] * 1.10, fy=bad['fy'] * 1.10)          # 10 % off the datasheet's focal length
    frames = {'F': AC.synthetic_frames('board', MOD, WIDE, n=30, width=480, seed=2, rec=bad)}
    res = AC.run(p, {'F': AC.CameraPlan('F')}, AC.AutoSettings(max_side=480), frames=frames)
    r = res.row('F')
    assert r.method_used == 'board' and r.state == 'needs attention' and not r.accepted
    assert 'focal length' in r.reason and r.figures['focal_dev_pct'] > 8
    assert any(not g['ok'] and g['gate'] == 'focal length' for g in r.gates)
    q = copy.deepcopy(p)
    assert AC.apply(q, res) == [] and not q.variant.by_tag('F').calib
    assert AC.summary(res)['findings'][0]['message'].startswith('F needs attention')


# =========================================================================== stitcher projects, labels, poses
def _pto(tmp_path, images, name='rig.pto'):
    lines = ['# hugin project file', 'p f2 w4000 h2000 v360  E0 R0 n"TIFF_m c:LZW"', 'm i0']
    for im in images:
        tok = ' '.join(f'{k}{im[k]}' for k in ('w', 'h', 'f', 'v', 'y', 'p', 'r', 'a', 'b', 'c', 'd', 'e') if k in im)
        lines.append(f'i {tok} g0 t0 Va1 Vb0 Eev0 n"{im["n"]}"')
    lines += ['', 'v v0', '*']
    path = tmp_path / name
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _rig_pto(tmp_path, off_tag='R', off=1.25):
    from vantage.core.lens import resolve
    f = resolve(MOD, WIDE).f_px
    fov = math.degrees(1920 / f)                                    # an equidistant fisheye with the library's focal
    ims = [dict(w=1920, h=1536, f=3, v=round(fov * (off if t == off_tag else 1.0), 3), d=4, e=-3, n=f'{t}.jpg')
           for t in ('F', 'R')]
    return _pto(tmp_path, ims)


def test_a_stitcher_project_is_imported_and_checked(sample, tmp_path):
    p = copy.deepcopy(sample)
    pto = _rig_pto(tmp_path)
    plans = {t: AC.CameraPlan(t, pto) for t in ('F', 'R')}         # 'auto': the file's kind decides
    res = AC.run(p, plans, AC.AutoSettings())
    f, r = res.row('F'), res.row('R')
    assert f.method_used == r.method_used == 'stitcher' and f.decided == 'auto'
    assert f.state == 'solved' and f.accepted and f.figures['stitcher_fit']['max_px'] >= 0, f.reason
    assert f.record['cx'] == pytest.approx(959.5 + 4) and f.figures['image'] == 'F.jpg'
    assert r.state == 'needs attention' and 'focal length' in r.reason      # its field of view is 25 % wider
    q = copy.deepcopy(p)
    assert len(AC.apply(q, res)) == 1 and q.variant.by_tag('F').calib and not q.variant.by_tag('R').calib


def test_the_unit_id_is_read_from_the_label_in_view(sample):
    from vantage.core import camera_labels as CL, qr
    p = copy.deepcopy(sample)
    cam = p.variant.by_tag('ML')
    img = qr.to_image(qr.encode(CL.payload(p, p.variant, cam, 'ML-7731')), scale=4)
    frame = np.full((384, 480), 200, np.uint8)
    frame[40:40 + img.shape[0], 60:60 + img.shape[1]] = img
    s = AC.Session({'ML': AC.CameraPlan('ML')})
    row = AC.CameraRow('ML', cam.uid)
    s._label([frame], p, cam, row, s.plans['ML'])
    assert (row.unit_id, row.unit_id_from) == ('ML-7731', 'label') and row.label['tag'] == 'ML'
    other = AC.CameraRow('F', p.variant.by_tag('F').uid)
    s._label([frame], p, p.variant.by_tag('F'), other, AC.CameraPlan('F'))
    assert other.unit_id_from == 'default' and 'ML' in other.advice[0]          # another camera's label: said so
    mine = AC.CameraRow('ML', cam.uid)
    s._label([frame], p, cam, mine, AC.CameraPlan('ML', unit_id='typed-1'))
    assert (mine.unit_id, mine.unit_id_from) == ('typed-1', 'user')


def test_a_measured_pose_is_applied_only_when_ticked(sample):
    p = copy.deepcopy(sample)
    cam = p.variant.by_tag('F')
    row = AC.CameraRow('F', cam.uid, state='solved', method_used='pose',
                       pose={'check': 'fitted', 'apply': True, 'correction_deg': [0.5, -0.25, 0.0],
                             'correction_m': [0.0, 0.0, 0.0]})
    res = AC.AutoCalibResult(p.name, p.variant.name, p.variant.uid, '2026-11-27', AC.AutoSettings(), [row])
    yaw = cam.yaw
    assert AC.apply(p, res) == [] and cam.yaw == yaw
    lines = AC.apply(p, res, poses={'F'})
    assert cam.yaw == pytest.approx(yaw + 0.5, abs=1e-3) and 'measured' in lines[0] and not cam.link_uid


# =========================================================================== batch, tool, registration
@pytest.mark.gui                                     # (the PDF needs the QApplication)
def test_the_batch_option_imports_a_stitcher_project(sample, tmp_path, capsys):
    p = copy.deepcopy(sample)
    pto = _rig_pto(tmp_path, off_tag='none')
    out = []
    helpers = {'out': lambda doc, dest: out.append(doc), 'progress': lambda name: (lambda f, t='': None),
               'stamped': lambda paths, option, dest: paths}
    args = types.SimpleNamespace(auto_calib=pto, auto_calib_out=str(tmp_path / 'files'))
    code = AC.batch(p, None, args, helpers)
    assert code == 6, capsys.readouterr().err               # two images for six cameras: four need attention
    assert out[0]['accepted'] == ['F', 'R'] and len(out[0]['applied']) == 2
    assert p.variant.by_tag('F').calib and os.path.isfile(tmp_path / 'files' / 'F_camera_info.yaml')
    assert AC.batch(p, None, types.SimpleNamespace(auto_calib='ZZ=x', auto_calib_out=None), helpers) == 4


def test_the_tool_never_opens_a_stream_and_confines_its_paths(sample, tmp_path, monkeypatch):
    from vantage.assistant import r18_tools as R
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(tmp_path))
    tc = types.SimpleNamespace(project=copy.deepcopy(sample), working_dir='', engine=None)
    for src in ('stream', 'rtsp://10.0.0.9/cam', 'synthetic', 'v4l2src ! appsink'):
        assert 'never opened' in R.auto_calibrate(tc, sources={'F': src})['error'], src
    assert 'outside' in R.auto_calibrate(tc, path='/etc/hostname', camera='F')['error']
    assert 'error' in R.auto_calibrate(tc) and 'error' in R.auto_calibrate(tc, path=str(tmp_path / 'x.mp4'))
    assert 'method' in R.auto_calibrate(tc, path=str(tmp_path), method='magic')['error']
    out = R.auto_calibrate(tc, path=_rig_pto(tmp_path, off_tag='none'))
    assert 'F' in out['accepted'] and out['cameras'][0]['record'] and 'Computed only' in out['note']
    assert not tc.project.variant.by_tag('F').calib                         # computes only


def test_registration():
    from vantage.assistant import page_guide as PG, tools as T
    from vantage.core import studies as ST
    from vantage.mcp import batchrun as B, service as SE
    from vantage.ui.pages19 import PAGES
    pg = next(x for x in PAGES if x['key'] == 'auto_calib')
    assert pg['menu'] == 'Calibrate' and pg['after'] == 'pan_calib' and pg['core'] == 'auto_calib'
    assert PG.GUIDES['auto_calib'].module == 'auto_calib' and PG.GUIDES['auto_calib'].long
    assert 'auto_calib' in ST.NOT_STUDIES and ST.get('auto_calib') is None
    assert 'auto_calibrate' in T.BY_NAME and SE.HINTS['auto_calibrate'] == 'R'
    assert '--auto-calib' in B.DENY and '--auto-calib-out' in B.DENY
    with pytest.raises(Exception):
        SE.confine('auto_calibrate', {'path': '/etc/passwd'}, ['/nonexistent-root'])


# =========================================================================== the page
@pytest.fixture
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _wait(app, cond, timeout=120.0):
    import time
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.gui
@pytest.mark.slow
def test_the_page_runs_a_synthetic_stream_stops_applies_and_exports(qapp, sample, tmp_path):
    from vantage.ui.store import ProjectStore
    from vantage.ui.workspaces.auto_calib_ws import AutoCalibPage
    p = copy.deepcopy(sample)
    p.streams = {'F': 'synthetic:board'}
    store = ProjectStore(p)
    msgs = []
    ctx = types.SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: msgs.append(t))
    pg = AutoCalibPage(ctx)
    try:
        pg.show()
        qapp.processEvents()
        rows = pg.table_rows()
        assert [r[0] for r in rows] == [c.tag for c in p.variant.cameras] and rows[0][2] == 'synthetic:board'
        assert pg.plans['F'].source == 'stream' and rows[1][3] == 'to do'
        for t in pg.plans:
            if t != 'F':
                assert pg.set_method(t, 'skip')
        assert pg.set_option('max_side', 640) and pg.auto_settings.max_side == 640
        assert not pg.set_option('board', 'nonsense') and pg.auto_settings.board == 'charuco:10x7'
        # the project's synthetic stream: collect, then Stop: what was kept is solved
        assert pg.run()
        assert _wait(qapp, lambda: any(r['tag'] == 'F' and r['state'] == 'collecting'
                                       for r in (pg.session.status() if pg.session else [])))
        assert pg.b_stop_all.isEnabled() and pg.stop_collecting('F')
        assert _wait(qapp, lambda: pg.result is not None and not pg.busy)
        f = pg.result.row('F')
        assert f.live['stopped_by'] == 'stopped' and f.method_used == 'board', f.live
        assert f.state in ('solved', 'needs attention') and pg.result.row('R').state == 'skipped'
        assert pg.table_rows()[1][3] == 'skipped'
        # one camera again, from a pan: solved, applied as one undo step, exported
        pg.picked = 'R'
        assert pg.set_method('R', 'auto') and pg.set_source('R', 'synthetic:pan')
        assert pg.start_camera('R')
        assert _wait(qapp, lambda: not pg.busy and pg.result is not None and pg.result.row('R').state != 'skipped')
        r = pg.result.row('R')
        assert r.state == 'solved' and r.method_used == 'pan', r.reason
        assert pg.result.row('F') is not None                                    # the other row stayed
        assert pg.b_apply.isEnabled()
        lines = pg.apply_results(['R'])
        assert lines and store.project.variant.by_tag('R').calib
        assert next(x for x in pg.table_rows() if x[0] == 'R')[3] == 'applied' and not pg.stale
        store.undo.undo()
        qapp.processEvents()
        pg.refresh()
        assert not store.project.variant.by_tag('R').calib
        assert next(x for x in pg.table_rows() if x[0] == 'R')[3] == 'solved'
        paths = pg.write_export(pg.result, str(tmp_path / 'exp'))
        assert 'R_camera_info.yaml' in {os.path.basename(x) for x in paths}
        assert pg.discard('R') and pg.result.row('R').state == 'to do'
        assert AC.summary(pg.result)['cameras'][0]['camera'] == 'F'
    finally:
        pg.shutdown()
        pg.deleteLater()
