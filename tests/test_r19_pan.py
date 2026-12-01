"""Round 19, package P1: lens calibration from a pan of distant scenery, no board (core/pan_calib.py), proved on
synthetic footage through a known lens (core/pan_synth.py); its batch option, assistant tool and dialog."""
from __future__ import annotations

import json
import math
import os
import time
import types

import numpy as np
import pytest

from vantage.core import calib, pan_calib as PC, pan_synth as PS, samples
from vantage.core.calib_coach import kb_project
from vantage.core.lens import builtin_lens, builtin_module
from vantage.core.mathutil import matrix_to_rotvec, rotvec_to_matrix

MOD = builtin_module('sturdecam31')
WIDE = builtin_lens('h05r2')
SMALL = dict(width=480, height=384)


@pytest.fixture(scope='module')
def clean():
    """A clean pan at 480 × 384 through the perturbed H05R2, read and solved once."""
    foot = PS.render(MOD, WIDE, PS.SynthSettings(frames=30, **SMALL))
    col = PC.PanCollector(MOD, WIDE)
    for img, t in zip(foot.frames, foot.times):
        col.add(img, t)
    return foot, col, col.solve()


# =========================================================================== synthetic footage
def test_truth_record_and_scaling():
    nom = calib.nominal_record(MOD, WIDE)
    t = PS.truth_record(MOD, WIDE)
    assert t['fx'] == pytest.approx(nom['fx'] * 1.015) and t['cx'] == pytest.approx(nom['cx'] + 15)
    assert t['cy'] == pytest.approx(nom['cy'] - 15) and t['k'][0] == pytest.approx(nom['k'][0] * 1.03)
    s = PS.scale_record(t, 480, 384)
    back = PS.scale_record(s, 1920, 1536)
    for k in ('fx', 'fy', 'cx', 'cy'):
        assert back[k] == pytest.approx(t[k])
    # the same ray lands on the same place, scaled
    d = np.array([[0.3, -0.2, 0.9]])
    a, _ = kb_project(PS.params(t), d)
    b, _ = kb_project(PS.params(s), d)
    assert (b[0] + 0.5) * 4 - 0.5 == pytest.approx(a[0], abs=1e-9)


def test_texture_is_seeded_and_detailed():
    a, b, c = PS.texture(512, 3), PS.texture(512, 3), PS.texture(512, 4)
    assert a.shape == (256, 512) and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.std() > 25


def test_render_is_deterministic_and_the_mask_is_static():
    st = PS.SynthSettings(width=160, height=128, frames=5, mask=True, noise=2.0, supersample=1)
    f1, f2 = PS.render(MOD, WIDE, st), PS.render(MOD, WIDE, st)
    assert all(np.array_equal(a, b) for a, b in zip(f1.frames, f2.frames))
    m = f1.mask
    assert m[-1].all() and not m[0].any()
    assert np.abs(f1.frames[0][m].astype(int) - f1.frames[1][m].astype(int)).mean() < 4    # only the noise moves
    assert np.abs(f1.frames[0][~m].astype(int) - f1.frames[1][~m].astype(int)).mean() > 10
    assert f1.rotations.shape == (5, 3, 3) and f1.record['width'] == 160


# =========================================================================== pieces of the solver
def test_ransac_rotation_finds_the_turn_among_outliers():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    R = rotvec_to_matrix(np.radians([3.0, -10.0, 1.0]))
    b = a @ R.T
    b[:50] = rng.standard_normal((50, 3))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    Rf, inl = PC.ransac_rotation(a, b, math.radians(0.5))
    assert inl[50:].all() and inl[:50].sum() < 5
    assert np.degrees(np.linalg.norm(matrix_to_rotvec(Rf.T @ R))) < 1e-6


def test_the_projection_jacobians_match_differences():
    p = PS.params(PS.truth_record(MOD, WIDE))
    P = np.array([[0.3, -0.2, 0.9], [-0.7, 0.5, 0.1], [0.01, 0.02, 1.0], [0.9, 0.1, -0.3]])
    J = PC.kb_point_jac(p, P)
    Jp = PC.kb_param_jac(p, P)
    h = 1e-6
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        num = (kb_project(p, P + d)[0] - kb_project(p, P - d)[0]) / (2 * h)
        assert np.allclose(J[:, :, k], num, rtol=1e-5, atol=1e-4)
    for i in range(8):
        q1, q2 = p.copy(), p.copy()
        step = 1e-4 * max(1.0, abs(p[i]))
        q1[i] += step
        q2[i] -= step
        num = (kb_project(q1, P)[0] - kb_project(q2, P)[0]) / (2 * step)
        assert np.allclose(Jp[:, :, i], num, rtol=1e-5, atol=1e-4)


def test_sift_offset_is_measured():
    off = PC.sift_offset()
    assert -0.6 < off < 0.6


def test_settings_round_trip():
    st = PC.PanSettings(max_side=800, ratio=0.7, readout_ms=-1)
    assert PC.PanSettings.from_dict(st.to_dict()) == st
    assert PC.PanSettings.from_dict({'max_side': 'x', 'junk': 1}) == PC.PanSettings()


# =========================================================================== the solve on perfect tracks
def test_perfect_tracks_give_the_true_lens():
    st = PS.SynthSettings(frames=20, **SMALL)
    tr, truth, _ = PS.ideal_tracks(MOD, WIDE, st, points=700, noise_px=0.2)
    res = PC.solve(tr, MOD, WIDE)
    assert res.ok, res.message
    fe = PS.field_error(truth, res.record)
    assert fe['max_px'] < 0.2 and fe['rms_px'] < 0.05
    for k in ('fx', 'fy', 'cx', 'cy'):
        assert abs(res.record[k] - truth[k]) < 5 * res.sigma[k] + 0.02, k
    assert res.rms_px == pytest.approx(0.2 * math.sqrt(2), rel=0.25)
    assert res.record['source'] == 'pan' and res.record['views'] == 20
    assert not res.parallax['moved'] and res.observability['pinned'][:4] == ['fx', 'fy', 'cx', 'cy']
    assert res.difference['max_px'] > 5                         # the library lens is not this unit
    assert not calib.fatal_problems(res.record, MOD)


def test_a_pan_about_one_axis_is_reported():
    st = PS.SynthSettings(frames=16, pitch_deg=0.0, **SMALL)
    tr, truth, _ = PS.ideal_tracks(MOD, WIDE, st, points=600)
    res = PC.solve(tr, MOD, WIDE)
    assert res.turn['tilt_deg'] < 1 and res.turn['second_axis'] < 0.15
    assert any('one axis' in a for a in res.advice)


def test_too_little_and_cancelled():
    st = PS.SynthSettings(frames=2, **SMALL)
    tr, _, _ = PS.ideal_tracks(MOD, WIDE, st, points=30)
    res = PC.solve(tr, MOD, WIDE)
    assert not res.ok and 'Too little' in res.message
    st = PS.SynthSettings(frames=8, **SMALL)
    tr, _, _ = PS.ideal_tracks(MOD, WIDE, st, points=300)
    res = PC.solve(tr, MOD, WIDE, cancel=lambda: True)
    assert not res.ok and res.message == 'cancelled'


def test_the_document_is_plain_json():
    st = PS.SynthSettings(frames=10, **SMALL)
    tr, _, _ = PS.ideal_tracks(MOD, WIDE, st, points=400)
    res = PC.solve(tr, MOD, WIDE)
    doc = PC.to_doc(res, 'F', 'pan.mp4')
    text = json.dumps(doc, allow_nan=False)
    assert doc['schema'] == PC.SCHEMA and doc['calibration']['model'] == 'kannala_brandt'
    assert 'sigma' in doc and 'observability' in doc and 'rolling_shutter' in text
    assert len(doc['compared_with_library']) == 8


# =========================================================================== the collector
def test_the_collector_keeps_turns_and_rejects_the_rest():
    foot = PS.render(MOD, WIDE, PS.SynthSettings(width=240, height=192, frames=6, supersample=1))
    col = PC.PanCollector(MOD, WIDE)
    assert col.add(foot.frames[0], 0.0)['kept']
    again = col.add(foot.frames[0], 0.1)
    assert not again['kept'] and 'turned' in again['reason']
    assert not col.add(np.zeros((192, 240), np.uint8))['kept']                  # too dark
    assert not col.add(np.zeros((100, 240), np.uint8))['kept']                  # another size
    s = col.status()
    assert s['keyframes'] == 1 and s['frames_seen'] == 4 and not s['ready'] and s['next']


def test_a_cropped_frame_is_refused():
    col = PC.PanCollector(MOD, WIDE)
    r = col.add(np.full((1080, 1920), 120, np.uint8))
    assert not r['kept'] and 'aspect' in r['reason']
    res = PC.solve(col, MOD, WIDE)
    assert not res.ok and 'aspect' in res.message


@pytest.mark.slow
def test_clean_synthetic_pan_is_well_under_a_pixel(clean):
    foot, col, res = clean
    s = col.status()
    assert s['ready'] and s['corners'] == 4 and s['coverage_frac'] > 0.9
    assert res.ok, res.message
    fe = PS.field_error(foot.record, res.record)
    assert fe['rms_px'] < 0.25 and fe['max_px'] < 1.0
    assert abs(res.record['fx'] - foot.record['fx']) < 0.15
    assert abs(res.record['cx'] - foot.record['cx']) < 0.15 and abs(res.record['cy'] - foot.record['cy']) < 0.15
    assert res.static_frac < 0.05 and not res.parallax['moved']
    # the library lens it started from is many pixels off: the pan measured the difference
    p0 = PC.start_params(MOD, WIDE, 480, 384)
    lib = dict(foot.record, fx=p0[0], fy=p0[1], cx=p0[2], cy=p0[3], k=list(p0[4:]))
    assert PS.field_error(foot.record, lib)['max_px'] > 10 * fe['max_px']


@pytest.mark.slow
def test_the_cars_body_is_found_static_and_left_out():
    foot = PS.render(MOD, WIDE, PS.SynthSettings(frames=24, mask=True, **SMALL))
    res = PC.solve(list(zip(foot.frames, foot.times)), MOD, WIDE)
    assert res.ok and res.static_frac > 0.05
    fe = PS.field_error(foot.record, res.record)
    assert fe['rms_px'] < 0.3 and fe['max_px'] < 1.2


@pytest.mark.slow
def test_a_camera_that_moves_near_scenery_is_flagged():
    foot = PS.render(MOD, WIDE, PS.SynthSettings(frames=24, translation_m=1.0, scene_m=5.0, **SMALL))
    res = PC.solve(list(zip(foot.frames, foot.times)), MOD, WIDE)
    assert res.parallax['moved'] and any('parallax' in a for a in res.advice)


@pytest.mark.slow
def test_full_resolution_clean_pan():
    """The one full-size run: 1920 × 1536 frames (downscaled to 1024 for the features), sensor pixels."""
    t0 = time.time()
    foot = PS.render(MOD, WIDE, PS.SynthSettings(width=1920, height=1536, frames=18, supersample=1))
    res = PC.solve(list(zip(foot.frames, foot.times)), MOD, WIDE, PC.PanSettings(readout_ms=-1))
    assert res.ok, res.message
    fe = PS.field_error(foot.record, res.record)
    assert fe['max_px'] < 1.5 and fe['rms_px'] < 0.4, fe
    assert res.rolling['skew_px'] == 0.0
    assert time.time() - t0 < 240


# =========================================================================== batch, tool, decisions
def _frames_folder(tmp_path, n=16):
    foot = PS.render(MOD, WIDE, PS.SynthSettings(frames=n, **SMALL))
    d = tmp_path / 'pan'
    d.mkdir()
    from vantage.core import capture
    for i, f in enumerate(foot.frames):
        capture.save_image(str(d / f'f{i:03d}.png'), f)
    return d, foot


def test_frames_from_a_folder_and_a_video(tmp_path):
    import cv2
    d, foot = _frames_folder(tmp_path, n=4)
    (d / 'notes.txt').write_text('not a frame')
    got = list(PC.frames_from(str(d)))
    assert len(got) == 4 and got[0][1] is None and got[0][0].shape[:2] == (384, 480)
    vid = tmp_path / 'pan.avi'
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*'MJPG'), 8.0, (480, 384))
    for f in foot.frames:
        for _ in range(4):
            w.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    w.release()
    got = list(PC.frames_from(str(vid)))                    # 16 frames at 8 fps: every second one
    assert len(got) == 8 and got[1][1] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        list(PC.frames_from(str(tmp_path / 'missing.mp4')))


@pytest.mark.slow
def test_batch_option(tmp_path, capsys):
    d, foot = _frames_folder(tmp_path)
    p = samples.tigor_sample_project()
    tag = p.variant.cameras[0].tag
    helpers = {'progress': lambda label: (lambda f, t='': None),
               'out': lambda doc, dest: print(json.dumps(doc))}
    out = tmp_path / 'cal.yaml'
    args = types.SimpleNamespace(pan_calib=f'{tag}={d}', pan_calib_out=str(out))
    assert PC.batch(p, None, args, helpers) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc['schema'] == PC.SCHEMA and doc['camera'] == tag and doc['ok']
    cal = p.variant.by_tag(tag).calib
    assert cal['source'] == 'pan' and cal['width'] == 480 and out.exists()
    assert PS.field_error(foot.record, cal)['max_px'] < 1.5
    assert PC.batch(p, None, types.SimpleNamespace(pan_calib='nope'), helpers) == 4
    assert PC.batch(p, None, types.SimpleNamespace(pan_calib=f'ZZ={d}'), helpers) == 4
    assert PC.batch(p, None, types.SimpleNamespace(pan_calib=f'{tag}={tmp_path / "none"}'), helpers) == 4
    assert PC.batch(p, None, types.SimpleNamespace(pan_calib=f'{tag}=stream'), helpers) == 4   # no stream set


def test_registration_and_decisions():
    from vantage import batch18
    from vantage.assistant import tools as T
    from vantage.mcp import batchrun as B
    from vantage.mcp import service as SV
    assert 'pan_calib' in batch18.ROUND18_OPTIONS
    assert '--pan-calib' in B.DENY and '--pan-calib-out' in B.DENY and '--pan-calib' not in B.ALLOW
    assert SV.HINTS['pan_calibrate'] == 'R' and 'pan_calibrate' in T.BY_NAME
    assert ('pan_calib',) in [v for v in batch18.goes_with().values()]


@pytest.mark.slow
def test_the_tool_confines_its_path(tmp_path, monkeypatch):
    from vantage.assistant import r18_tools as R
    d, foot = _frames_folder(tmp_path, n=14)
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(tmp_path))
    p = samples.tigor_sample_project()
    tc = types.SimpleNamespace(project=p, working_dir='')
    tag = p.variant.cameras[0].tag
    out = R.pan_calibrate(tc, camera=tag, path=str(d))
    assert out['ok'] and out['calibration']['source'] == 'pan' and 'Computed only' in out['note']
    json.dumps(out, allow_nan=False)
    assert not p.variant.by_tag(tag).calib                                 # computes only
    assert 'error' in R.pan_calibrate(tc, camera=tag, path='/etc')
    assert 'error' in R.pan_calibrate(tc, camera=tag, path=str(tmp_path / 'missing'))
    assert 'error' in R.pan_calibrate(tc, camera='ZZ', path=str(d))
    assert 'error' in R.pan_calibrate(tc, camera=tag)


# =========================================================================== the dialog
@pytest.fixture
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _wait(app, cond, timeout=120):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()
    assert cond()


@pytest.mark.gui
@pytest.mark.slow
def test_the_dialog_reads_solves_applies_and_saves(qapp, tmp_path):
    from PyQt6.QtWidgets import QWidget
    from vantage.ui.dialogs.lens_calib_dialog import LensCalibDialog
    from vantage.ui.jobs import JobManager
    from vantage.ui.store import ProjectStore
    store = ProjectStore(samples.tigor_sample_project())
    msgs = []

    class Win(QWidget):                     # what the dialog needs of the main window
        pass
    win = Win()
    ctx = types.SimpleNamespace(store=store, analysis=types.SimpleNamespace(request=lambda: None),
                                msg=lambda t, ms=0: msgs.append(t))
    win.ctx, win.store, win.msg, win.jobman = ctx, store, ctx.msg, JobManager(store, win)
    ctx.window = win
    cam = store.variant.cameras[0]
    lens_dlg = LensCalibDialog(ctx, cam.uid)
    d = lens_dlg.open_pan()                                             # the lens calibration dialog's button
    assert d is not None and d.cam.currentData() == cam.uid
    assert not d.b_run.isEnabled() and not d.b_apply.isEnabled()
    d.source.buttons['synthetic'].click()
    d.read_synthetic()
    _wait(qapp, lambda: d.job is None and d.col is not None and len(d.col.keyframes) > 8)
    assert d.truth is not None and d.b_run.isEnabled()
    assert d.stats['corners'].text() == '4 of 4' and d.view.cov is not None and d.view.qimg is not None
    d.solve()
    _wait(qapp, lambda: d.job is None and d.result is not None)
    assert d.result.ok, d.result.message
    assert d.ptable.rowCount() == 8 and d.otable.rowCount() == 6 and 'simulated truth' in d.diff.text()
    assert d.b_apply.isEnabled()
    d.apply()
    cal = store.variant.by_tag(cam.tag).calib
    assert cal['source'] == 'pan' and store.project.lens_for(store.variant.by_tag(cam.tag)).label == 'unit'
    assert d.save(str(tmp_path / 'F.yaml')) and (tmp_path / 'F.yaml').exists()
    assert d.export_result(str(tmp_path / 'F.json'))
    assert json.loads((tmp_path / 'F.json').read_text())['schema'] == PC.SCHEMA
    store.undo.undo()
    assert not store.variant.by_tag(cam.tag).calib
    d.close()
    lens_dlg.close()


def test_the_menu_action_is_wired():
    src = open(os.path.join(os.path.dirname(__file__), '..', 'vantage', 'ui', 'mainwindow.py'), encoding='utf-8').read()
    assert "A('pan_calib', 'Lens calibration from a pan…', self.pan_calibration" in src
    assert "a['pan_calib']" in src
