"""Round 20 · S2: the stitched views in the window (ui/stitchview.py, ui/stitchview_sources.py), the 360 stitch page's
"Stitched preview" tab and the 3D bowl sharing the views' shape, images and viewpoints (ui/bowlview.py).

The views are kept small (a 1024-wide panorama, a 480 × 270 bowl view, 160 px synthetic captures) so the builds take
about a second and little memory."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vantage.core import samples
from vantage.core import stitch_views as SV

SMALL_VIEWS = {'views': [{'kind': 'pano', 'name': 'pano', 'width': 1024},
                         {'kind': 'bowl', 'name': 'bowl_front_left', 'width': 480, 'height': 270,
                          'params': {'preset': 'front_left'}},
                         {'kind': 'bowl', 'name': 'bowl_top', 'width': 320, 'height': 240,
                          'params': {'preset': 'top'}}]}


# ============================================================================ the pure parts
def test_look_maps_follow_the_panorama_convention():
    from vantage.ui.stitchview import look_maps
    W, H = 720, 360
    mx, my = look_maps(W, H, 101, 61, 0.0, 0.0, 90.0)               # straight ahead: the panorama's middle
    assert mx[30, 50] == pytest.approx(W / 2 - 0.5, abs=0.6) and my[30, 50] == pytest.approx(H / 2 - 0.5, abs=0.6)
    assert mx[30, 0] < mx[30, 50] < mx[30, 100]                      # right of the view: right in the panorama
    assert my[0, 50] < my[60, 50]                                    # the top of the view: higher up
    assert mx[30, 100] == pytest.approx((180 - (-45)) / 360 * W - 0.5, abs=2.5)   # the right edge: 45° right
    mx, my = look_maps(W, H, 101, 61, 90.0, 30.0, 60.0)             # 90° to the left, 30° up
    u = (180 - 90) / 360 * W - 0.5
    v = (90 - 30) / 180 * H - 0.5
    assert mx[30, 50] == pytest.approx(u, abs=0.6) and my[30, 50] == pytest.approx(v, abs=0.6)
    mx, _ = look_maps(W, H, 101, 61, 180.0, 0.0, 90.0)              # backwards: across the panorama's two ends
    assert mx.min() >= 0 and mx.max() < W and (mx < W / 4).any() and (mx > 3 * W / 4).any()


def test_look_view_wraps_round_the_back_without_a_seam():
    from vantage.ui.stitchview import look_view
    W, H = 360, 180
    pano = np.zeros((H, W, 3), np.uint8)
    pano[:, :2] = 200                                                # the panorama's two ends: straight behind
    pano[:, -2:] = 200
    out = look_view(pano, 180.0, 0.0, 40.0, 81, 41)
    assert out[20, 38:43].min() > 100                               # the stripe in the middle, whole
    assert out[20, :20].max() == 0 and out[20, -20:].max() == 0


def test_window_settings_are_checked_and_views_capped():
    from vantage.ui.stitchview import PREVIEW_BOWL_W, PREVIEW_PANO_W, prefs_of, preview_spec, spec_for, view_name
    p = samples.tigor_sample_project()
    assert prefs_of(p) == {'shown': 'pano', 'balance': True, 'flat': False}
    p.analysis.stitch_views = {'window': {'shown': 'nonsense', 'balance': 'yes', 'flat': True}}
    assert prefs_of(p) == {'shown': 'pano', 'balance': True, 'flat': True}
    p.analysis.stitch_views = {'window': ['junk']}
    assert prefs_of(p)['shown'] == 'pano'
    p.analysis.stitch_views = dict(SMALL_VIEWS)
    assert spec_for(p, 'pano').width == 1024                         # the saved view
    assert spec_for(p, 'bowl:front_left').width == 480
    assert spec_for(p, 'bowl:rear').width == SV.BOWL_SIZE[0]         # a preset not saved: its default
    assert view_name('bowl:rear_right') == 'bowl_rear_right'
    big = SV.ViewSpec.from_dict({'kind': 'pano', 'name': 'pano', 'width': 7680})
    assert (preview_spec(big).width, preview_spec(big).height) == (PREVIEW_PANO_W, PREVIEW_PANO_W // 2)
    wide = SV.ViewSpec.from_dict({'kind': 'bowl', 'name': 'b', 'width': 2560, 'height': 1440,
                                  'params': {'preset': 'rear'}})
    pv = preview_spec(wide)
    assert pv.width == PREVIEW_BOWL_W and pv.height == 720 and pv.params['preset'] == 'rear' and pv.name == 'b'


def test_missing_camera_area_is_greyed():
    from vantage.core.stitch import StitchLUT
    from vantage.ui.stitchview import GREY, grey_out, missing_mask
    w = np.zeros((4, 6), np.float32)
    w[:, :3] = 1.0
    w2 = 1.0 - w
    w2[:, 2] = 0.5
    w[:, 2] = 0.5
    lut = SimpleNamespace(nx=6, ny=4, weight={'a': w, 'b': w2})
    m = missing_mask(lut, {'a'})
    assert m[:, :3].all() and not m[:, 3:].any()                     # its own pixels and the half it shares
    assert not missing_mask(lut, set()).any()
    img = np.full((4, 6, 3), 200, np.uint8)
    grey_out(img, m)
    assert img[0, 0, 0] == int(200 * 0.25 + GREY * 0.75) and img[0, 5, 0] == 200
    assert StitchLUT is not None


def test_the_stitch_worker_skips_while_busy():
    import threading
    from vantage.ui.stitchview import StitchWorker
    got, gate = [], threading.Event()
    wk = StitchWorker(got.append)

    def slow():
        gate.wait(5)
        return {'n': 1}
    assert wk.submit(slow)
    assert not wk.submit(lambda: {'n': 2}) and wk.skipped == 1      # the last one is still running: skipped
    gate.set()
    t = time.time()
    while not got and time.time() - t < 5:
        time.sleep(0.01)
    assert got == [{'n': 1}]
    t = time.time()
    while wk.busy and time.time() - t < 5:
        time.sleep(0.01)
    assert wk.submit(lambda: 1 / 0)                                  # a failing stitch is reported, not raised
    t = time.time()
    while len(got) < 2 and time.time() - t < 5:
        time.sleep(0.01)
    assert 'ZeroDivisionError' in got[1]['error']
    wk.stop()
    assert not wk.submit(lambda: {'n': 3})


def test_synthetic_captures_are_rendered_once_and_shared(monkeypatch):
    from vantage.core import synth
    from vantage.ui import stitchview_sources as SRC
    calls = []

    def fake(project, engine, cam, w, h, **kw):
        calls.append((cam.uid, w, h))
        return np.full((h, w, 3), cam.slot * 10, np.uint8)
    monkeypatch.setattr(synth, 'render_capture', fake)
    p = samples.tigor_sample_project()
    store = SimpleNamespace(project=p)
    caps = SRC.SyntheticCaptures()
    cams = [c for c in p.variant.cameras if c.visible]
    a = caps.images(p, None, cams)
    assert set(a) == {c.uid for c in cams} and len(calls) == len(cams)
    assert a[cams[0].uid].shape == (512, 640, 3)                     # 640 wide with the 1920 × 1536 sensor's aspect
    b = caps.images(p.snapshot(), None, cams)
    assert len(calls) == len(cams) and all(b[u] is a[u] for u in a)  # kept: nothing rendered again
    cams[0].yaw += 5.0                                               # one camera turned: only it is rendered again
    caps.images(p, None, cams)
    assert len(calls) == len(cams) + 1
    seen = []
    caps.images(p, None, cams[1:], cancel=lambda: len(seen) >= 2, progress=lambda f, t: seen.append(t))
    assert len(seen) == 2                                            # cancelled after two cameras
    assert SRC.synthetic_captures(store) is SRC.synthetic_captures(store)


def test_bowl_viewpoints_are_the_bowl_views_presets():
    from vantage.ui import bowlview
    for name, (preset, _) in bowlview.VIEWPOINTS.items():
        o = bowlview.orbit(name)
        az, down, _ = SV.BOWL_PRESETS[preset]
        if preset == 'top':
            az = 180.0                                               # straight down, forward at the top
        assert o['az'] == az and o['el'] == min(89.0, down)
    assert bowlview.orbit('Front left')['az'] == 45.0                # the eye at the car's front left (y left)
    assert bowlview.orbit('rear_right')['az'] == -135.0              # a preset's own name works too


# ============================================================================ the widget
def _app():
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from vantage.ui.theme import THEME, load_fonts
    load_fonts()
    return app, THEME


def _wait(app, cond, timeout=120.0):
    t = time.time()
    while time.time() - t < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return False


def _project():
    p = samples.tigor_sample_project()
    p.analysis.stitch_views = {k: list(v) for k, v in SMALL_VIEWS.items()}
    return p


@pytest.fixture()
def small_captures(monkeypatch):
    from vantage.ui import stitchview_sources as SRC
    monkeypatch.setattr(SRC, 'CAPTURE_W', 160)


def _widget(app, project=None, **kw):
    from vantage.ui.stitchview import StitchViewWidget
    from vantage.ui.store import ProjectStore
    store = ProjectStore(project or _project())
    msgs = []
    ctx = SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: msgs.append(t))
    w = StitchViewWidget(ctx, **kw)
    w.resize(1000, 600)
    w.msgs = msgs
    return w


@pytest.mark.gui
@pytest.mark.slow
def test_widget_switches_views_saves_settings_and_undoes(tmp_path, small_captures):
    app, _ = _app()
    w = _widget(app)
    store = w.ctx.store
    try:
        w.show()
        assert _wait(app, lambda: w.image is not None), (w.status_text, w.error)
        assert w.lut.kind == 'pano' and w.image.shape == (512, 1024, 3) and w.img.qimg is not None
        line = w.figures_line.text()
        for part in ('covered', 'body', 'empty', 'seams', '°', 'tables 1024 × 512', 'built in', 'stitch'):
            assert part in line, line
        pairs = [s['pair'] for s in w.lut.meta['seams']]
        assert pairs and all(p in line for p in pairs)
        assert w.img.looking() and not w.seg_fit.isEnabled()        # the panorama is looked around in by default
        cuts = w.img.cuts
        w.img.turn(dyaw=30.0)
        w.img.grab()
        assert w.img.cuts == cuts + 1 and w.img.yaw == pytest.approx(30.0)
        # flat panorama: a choice of the project, one undo step
        rev = store.revision
        assert w.set_flat(True)
        assert store.project.analysis.stitch_views['window']['flat'] is True and store.revision == rev + 1
        assert not w.img.looking() and w.seg_fit.isEnabled() and not w.sw_look.isChecked()
        w.seg_fit.buttons['one'].click()
        assert not w.img.fit and w.img.scale == 1.0
        # the projection: 'auto' is the bowl with a vehicle body; the sphere names the study's seam distance
        assert w.seg_surface.value() == 'bowl' and not w.l_seam_d.isVisible() and 'on the bowl' in line
        assert not w.set_surface('bowl')                             # already on the bowl: no edit
        assert w.set_surface('sphere')
        assert SV.settings_of(store.project)[0].params['surface'] == 'sphere'
        assert w.l_seam_d.isVisible() and 'seams set far' in w.l_seam_d.text()
        assert _wait(app, lambda: not w.is_stale() and w.image is not None and w.lut.meta.get('surface') == 'sphere')
        assert 'on the sphere' in w.figures_line.text()
        # another view: a job builds its tables; the panorama's tables are kept until it is in
        pano = w.lut
        assert w.set_view('bowl:front_left')
        assert _wait(app, lambda: w.lut is not None and w.lut.kind == 'bowl' and w.image is not None
                     and w.image.shape == (270, 480, 3)), (w.status_text, w.error)
        assert w.lut is not pano and w.bowl_box.isVisible() and not w.pano_box.isVisible()
        assert w.f_fov.value() == pytest.approx(70.0)
        # its field of view: the view is saved with it (the export's views), one undo step
        assert w.set_hfov(80.0)
        saved = {v.name: v for v in SV.settings_of(store.project)}
        assert saved['bowl_front_left'].params['hfov_deg'] == 80.0 and saved['pano'].width == 1024
        assert _wait(app, lambda: not w.is_stale() and w.image is not None and w.lut.meta['virtual_camera']
                     ['hfov_deg'] == pytest.approx(80.0)), (w.status_text, w.error)
        # a view not saved yet is added when one of its settings changes
        assert w.set_view('bowl:rear') and w.set_hfov(90.0)
        assert 'bowl_rear' in {v.name for v in SV.settings_of(store.project)}
        # Save image
        assert _wait(app, lambda: not w.is_stale() and w.image is not None and w.lut.kind == 'bowl')
        path = w.save_image(str(tmp_path / 'view'))
        import cv2
        img = cv2.imread(path)
        assert path.endswith('.png') and img.shape == w.image.shape and w.msgs
        # undo goes back through the choices; the widget follows
        store.undo.undo()                                            # the rear view's field of view
        store.undo.undo()                                            # showing the rear view
        assert w.shown == 'bowl:front_left' and w.f_fov.value() == pytest.approx(80.0)
        store.undo.undo()
        assert w.f_fov.value() == pytest.approx(70.0)
        store.undo.undo()                                            # back to the panorama
        assert w.shown == 'pano' and w.pano_box.isVisible()
        store.undo.redo()
        assert w.shown == 'bowl:front_left'
        # saved with the project and read back
        f = str(tmp_path / 'p.vantage')
        store.project.save(f)
        from vantage.core.project import Project
        q = Project.load(f)
        assert q.analysis.stitch_views == store.project.analysis.stitch_views
        from vantage.ui.stitchview import prefs_of
        assert prefs_of(q)['shown'] == 'bowl:front_left' and prefs_of(q)['flat'] is True
    finally:
        w.shutdown()
        w.deleteLater()


@pytest.mark.gui
@pytest.mark.slow
def test_widget_restitches_drops_stale_builds_and_exports(tmp_path, small_captures):
    app, _ = _app()
    w = _widget(app)
    store = w.ctx.store
    try:
        w.show()
        assert _wait(app, lambda: w.image is not None), (w.status_text, w.error)
        lut, first = w.lut, w.image
        # Balance exposure: stitched again on the worker with the same tables (no build)
        done = w.worker.done
        assert w.set_balance(False)
        assert _wait(app, lambda: w.worker.done > done and w.image is not first)
        assert w.lut is lut and w._img_balance is False
        store.undo.undo()
        assert _wait(app, lambda: w._img_balance is True) and w.lut is lut
        # the design changes while the tables are built: that result is dropped and they are built again
        cam = store.project.variant.cameras[0]
        store.set_cam(cam.uid, yaw=cam.yaw + 3.0)
        w.rebuild()
        job = w.job
        assert job is not None
        dropped = w.dropped
        store.set_cam(cam.uid, yaw=cam.yaw + 6.0)                    # (made while the job runs)
        w.timer.stop()                                               # (no new build before the first is in)
        assert _wait(app, lambda: w.dropped == dropped + 1)          # its result is of the older design: dropped
        assert w.lut is lut                                          # … never shown
        assert _wait(app, lambda: not w.is_stale() and w.job is None and w.image is not None), (w.status_text,
                                                                                                 w.error)
        assert w.lut is not lut and w.lut_key == w.current_key()
        # Cancel stops a build
        store.set_cam(cam.uid, yaw=cam.yaw + 9.0)
        assert w.rebuild()
        w.cancel()
        assert _wait(app, lambda: w.job is None)
        # Export tables: the view shown at its saved size, the reference stitchers, provenance
        job = w.export_tables(str(tmp_path / 'out'))
        assert job is not None
        assert _wait(app, lambda: w._export_job is None and w.exported), (w.status_text, w.error)
        names = {os.path.relpath(x, tmp_path / 'out').replace(os.sep, '/') for x in w.exported}
        assert {'pano/pano.json', 'pano/pano.npz', 'pano/pano.txt', 'pano/body_mask.bin',
                'stitcher/view_stitch.py'} <= names
        import json
        doc = json.loads((tmp_path / 'out' / 'pano' / 'pano.json').read_text())
        assert doc['kind'] == 'pano' and doc['width'] == 1024 and 'provenance' in json.dumps(doc)
    finally:
        w.shutdown()
        w.deleteLater()


@pytest.mark.gui
@pytest.mark.slow
def test_live_source_stitches_shows_fps_and_greys_a_dropped_stream(small_captures):
    """A fake live source (the parking scene's frames, small): the view is stitched again and again at most at the
    live rate, the frame rate is shown, and a stream that drops or stalls is named and its part greyed."""
    from vantage.ui import stitchview as SVW
    from vantage.ui import stitchview_sources as SRC
    app, _ = _app()
    p = _project()
    p.analysis.stitch_views['window'] = {'shown': 'bowl:top', 'balance': True, 'flat': False}
    frames, state = {}, {'drop': set(), 'stall': set(), 'calls': 0}

    def live():
        state['calls'] += 1
        return {u: f for u, f in frames.items() if u not in state['drop']}, sorted(state['stall'])
    w = _widget(app, p, live_frames=live)
    try:
        assert [k for k, _ in w.sources] == ['synthetic', 'captures', 'live']
        w.show()
        assert _wait(app, lambda: w.image is not None)              # first the parking scene, as a still
        frames.update(SRC.synthetic_captures(w.ctx.store).images(p, None, [c for c in p.variant.cameras
                                                                           if c.uid in w.lut.uids]))
        assert w.set_source('live')
        assert _wait(app, lambda: w.lut is not None and not w.is_stale() and w.fps is not None and
                     w._frame_n >= 4), (w.status_text, w.error)
        assert w.live_timer.isActive() and w.live_timer.interval() >= 1000 // SVW.LIVE_HZ
        assert 'fps' in w.figures_line.text() and 'stitch' in w.figures_line.text()
        assert w.fps <= SVW.LIVE_HZ * 1.5                            # no faster than the live rate (a little slack)
        full = w.image.copy()
        # one stream drops, another stalls: both named, their parts greyed, the stitch goes on
        tags = {c.uid: c.tag for c in p.variant.cameras}
        gone, slow = w.lut.uids[0], w.lut.uids[1]
        state['drop'].add(gone)
        state['stall'].add(tags[slow])
        n = w._frame_n
        assert _wait(app, lambda: w._frame_n >= n + 3 and set(w.missing) == {tags[gone], tags[slow]})
        assert _wait(app, lambda: 'no frame from' in w.figures_line.text())
        assert tags[gone] in w.figures_line.text() and tags[slow] in w.figures_line.text()
        m = SVW.missing_mask(w.lut, {gone, slow})
        assert m.any()
        grey = w.image[m].astype(int)
        assert np.abs(grey - SVW.GREY).mean() < np.abs(full[m].astype(int) - SVW.GREY).mean()
        # every stream gone: said so, nothing crashes
        state['drop'] = set(frames)
        assert _wait(app, lambda: w.img.qimg is None)
        assert 'stalled' in w.img.empty or 'No live frame' in w.img.empty
        # hidden: the live timer stops
        w.hide()
        app.processEvents()
        assert not w.live_timer.isActive()
    finally:
        w.shutdown()
        w.deleteLater()


@pytest.mark.gui
@pytest.mark.slow
def test_bowl_and_views_share_shape_and_renders(small_captures):
    """The 3D bowl and the stitched views render the parking scene once between them, and the bowl's shape is the
    one the bowl views are built on (bowl.shape_of)."""
    from vantage.core import bowl as BW
    from vantage.ui import stitchview_sources as SRC
    from vantage.ui.bowlview import BowlController
    from vantage.ui.store import AnalysisController, ProjectStore
    app, _ = _app()
    p = _project()
    p.analysis.bowl = {'height_m': 2.4}
    p.analysis.stitch_views['window'] = {'shown': 'bowl:top', 'balance': True, 'flat': False}
    store = ProjectStore(p)
    ctx = SimpleNamespace(store=store, window=None, msg=lambda t, ms=0: None)
    ctx.analysis = AnalysisController(store)
    ctl = BowlController(ctx)
    from vantage.ui.stitchview import StitchViewWidget
    w = None
    try:
        ctx.analysis.request(force=True)
        assert _wait(app, lambda: ctx.analysis.result is not None)
        assert ctl.shape.to_dict() == BW.shape_of(store.project).to_dict() and ctl.shape.height_m == 2.4
        ctl.set_active(True)
        assert _wait(app, lambda: ctl.draw is not None), ctl.status
        caps = SRC.synthetic_captures(store)
        n = caps.renders
        assert n == len([c for c in p.variant.cameras if c.visible])
        w = StitchViewWidget(ctx)
        w.resize(800, 500)
        w.show()
        assert _wait(app, lambda: w.image is not None and w.lut.kind == 'bowl'), (w.status_text, w.error)
        assert caps.renders == n                                     # the bowl's renders, not new ones
        assert w.lut.meta['bowl'] == BW.shape_of(store.project).to_dict()
        assert 'seams' in w.figures_line.text()                      # the analysis seams round the body centre
    finally:
        if w is not None:
            w.shutdown()
            w.deleteLater()
        ctl.set_active(False)


@pytest.mark.gui
@pytest.mark.slow
def test_stitch360_page_has_the_stitched_preview(small_captures):
    from vantage.ui.viewport3d import configure_default_format
    configure_default_format()
    app, THEME = _app()
    THEME.apply(app, 'dark')
    from vantage.ui import mainwindow as MW
    from vantage.ui.stitchview import StitchViewWidget
    win = MW.MainWindow(_project(), soft_3d=True)
    win.resize(1440, 900)
    win.show()
    try:
        assert _wait(app, lambda: win.ctx.analysis.result is not None)
        win.set_page('stitch360')
        pg = win.page('stitch360')
        assert isinstance(pg.preview, StitchViewWidget) and pg.tabs.tabText(1) == 'Stitched preview'
        assert _wait(app, lambda: pg.result is not None and not pg.busy)
        assert pg.preview.lut is None and pg.preview.job is None    # nothing built while its tab is hidden
        pg.tabs.setCurrentIndex(1)
        assert _wait(app, lambda: pg.preview.image is not None), (pg.preview.status_text, pg.preview.error)
        assert pg.preview.jobs is win.jobman                         # the window's job manager (its job list)
        assert any(j.title.startswith('Stitched view') for j in win.jobman.history)
        study = pg.result
        assert pg.preview.set_view('bowl:top')                       # a preview choice is not the study's
        assert _wait(app, lambda: pg.preview.image is not None and pg.preview.lut.kind == 'bowl')
        assert pg.result is study and not pg.stale
        pg.tabs.setCurrentIndex(0)
    finally:
        from PyQt6.QtCore import QCoreApplication, QEvent
        win.store.undo.setClean()                                    # (no "save changes?" on close)
        win.close()
        win.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        app.processEvents()
