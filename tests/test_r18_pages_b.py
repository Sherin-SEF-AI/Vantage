"""Round 18, wave 2, pages B: the pages moved onto the page base (ui.pagebase) and the UI bugs fixed with them.

Exposure, lidar–camera calibration, GNSS and IMU, perception range, rig check, event camera, cable harness, mount
brackets, thermal cameras, cleaning, ISP statistics, thermal and vibration, robust perception: each keeps its names
and figures; a result of another design is marked, a replaced project drops it, a run can be cancelled and a small
window scrolls. Every test builds a page or the window: gui, and slow where its own call is."""
import os
import tempfile
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QRect
from PyQt6.QtWidgets import QApplication, QScrollArea, QSizePolicy

from vantage.assistant import page_guide as PG
from vantage.core import samples
from vantage.ui.pagebase import PageBase, SyncPage
from vantage.ui.store import ProjectStore, study

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    from vantage.ui.viewport3d import configure_default_format
    configure_default_format()
    a = QApplication.instance() or QApplication([])
    from vantage.ui.theme import THEME, load_fonts
    load_fonts()
    THEME.apply(a, 'dark')
    return a


def pump(app, s=0.2):
    t = time.time()
    while time.time() - t < s:
        app.processEvents()
        time.sleep(0.005)


def wait(app, cond, timeout=30.0):
    t = time.time()
    while time.time() - t < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return False


def settle(app, w, timeout=90):
    pump(app, 0.15)
    an = w.ctx.analysis
    wait(app, lambda: not (an._busy or an.timer.isActive()), timeout)
    pump(app, 0.15)


def _delete_now(app):
    """deleteLater() only takes effect when an event loop returns; the tests have none, so deliver it by hand."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.2)


def _ctx(store):
    return SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None)


@pytest.fixture()
def store(app):
    return ProjectStore(samples.tigor_sample_project())


@pytest.fixture(scope='module')
def win(app):
    """One window for the whole file (a window per test has pushed test files over the memory cap); every test
    leaves it on the project it found: undo what it edited, back to the viewports."""
    from vantage.ui.mainwindow import MainWindow
    w = MainWindow(samples.tigor_sample_project(), soft_3d=True)
    w.resize(1366, 768)
    w.show()
    assert wait(app, lambda: w.ctx.analysis.result is not None, 90)
    settle(app, w)
    yield w
    settle(app, w)
    w.store.undo.setClean()
    w.close()
    w.deleteLater()
    _delete_now(app)


def scrolls(pg) -> bool:
    """Every main pane of a page-base page sits in a scroll area that lets it keep its minimum size."""
    return all(isinstance(pg.split.widget(i), QScrollArea) and pg.split.widget(i).widgetResizable()
               for i in range(1, pg.split.count()))


def small_window_ok(app, win, pg, size=(1024, 600)) -> bool:
    """In a small window the side panel's footer buttons stay inside the panel and do not overlap."""
    was = win.size()
    win.resize(*size)
    pump(app, 0.2)
    try:
        foot = [b for b in (pg.b_run, pg.b_cancel, pg.b_export) if b.isVisibleTo(pg)]
        rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in foot]
        apart = all(not a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])
        return apart and pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored
    finally:
        win.resize(was)
        pump(app, 0.1)


# ==== tests (below this line: only page tests and page-specific helpers, named test_<page>_… / _<page>_…)


# ============================================================================================ sun glare and dirt
@pytest.mark.slow
def test_exposure_is_built_on_the_base(app, win, tmp_path):
    from vantage.ui.workspaces.exposure_ws import ExposurePage
    st, an = win.store, win.ctx.analysis
    win.set_page('exposure')
    pg = win.page('exposure')
    assert isinstance(pg, ExposurePage) and isinstance(pg, PageBase) and win.ctx.exposure is pg
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 120)
    assert not pg.badge_shown() and 'samples' in pg.status.text() and pg.table.rowCount() == len(pg.result.items)
    assert scrolls(pg) and small_window_ok(app, win, pg)
    first = pg.result
    share = pg.table.item(0, 1).text()
    # a camera edit marks what is shown; undo back to that design clears the mark without a run
    pg.timer.setInterval(600000)                    # hold its own re-run back: look at the page in between
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.result is first and pg.stale and pg.badge_shown() and pg.badge.text.text().startswith('For ')
    assert PG.page_state('exposure', st.project, win)['status'] == 'stale'
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    # its own setting is its own section: heard as the study, no coverage analysis for it
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    assert pg._set('latitude 10', lat=10.0)
    st.changed.disconnect(heard.append)
    assert heard == [{study('exposure')}] and st.project.analysis.exposure['lat'] == 10.0
    assert pg.stale and pg.badge_shown() and pg.fields['lat'].value() == pytest.approx(10.0)
    settle(app, win)
    assert an.runs == runs
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown() and st.project.analysis.exposure == {}
    # Run by hand: a job of the window with Cancel; cancelled, the result it had stays and is still current
    pg.b_run.click()
    assert pg.busy and 'exposure' in win._jobs and not pg.b_run.isEnabled() and pg.b_cancel.isVisibleTo(pg)
    assert PG.page_state('exposure', st.project, win)['status'] == 'running'
    assert pg.cancel() and not pg.busy and pg.status.text() == 'Cancelled' and pg.b_run.isEnabled()
    pump(app, 0.3)
    assert pg.result is first and not pg.stale and pg.table.item(0, 1).text() == share
    state = PG.page_state('exposure', st.project, win)
    assert state['status'] == 'done' and state['has_result'] and not state['stale'] and not state['running']
    assert state['run'] == {'button': 'b_run', 'text': 'Run'}
    assert [os.path.basename(p) for p in pg.export(str(tmp_path))] == ['exposure.json', 'exposure.png']
    pg.timer.setInterval(pg.auto_delay_ms)
    win.set_page('viewports')
    settle(app, win)


def test_exposure_drops_its_result_with_the_project(app, store):
    from vantage.ui.workspaces.exposure_ws import ExposurePage
    ctx = _ctx(store)
    pg = ExposurePage(ctx)
    pg.resize(1024, 600)
    pg.show()
    assert ctx.exposure is pg and pg.status.text() == 'Run the study'
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    assert pg.table.rowCount() == len(store.variant.cameras) and pg.b_export.isEnabled()
    assert pg.tracks.width() >= pg.tracks.minimumWidth() and pg.heat.height() >= pg.heat.minimumHeight()
    pg.timer.setInterval(600000)
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.stale and not pg.badge_shown() and not pg.b_export.isEnabled()
    assert pg.table.rowCount() == 0 and pg.export() == []
    pg.shutdown()
    pg.deleteLater()
    _delete_now(app)


# ============================================================================================ perception range
def _perception_ready(app, win):
    win.set_page('perception')
    pg, ctl = win.page('perception'), win.ctx.perception
    assert wait(app, lambda: ctl.result is not None and not ctl.busy and not ctl.stale and pg.wres is not None
                and not pg._wbusy, 180)
    pump(app, 0.2)
    return pg, ctl


@pytest.mark.slow
def test_perception_back_to_clear_after_a_slow_condition(app, win, monkeypatch):
    """The bug: once a run had taken longer than the limit for running by itself (night and fog cost several times
    the clear run), picking Clear again left the page on the other condition's figures, marked stale, until Run."""
    import vantage.ui.perceptionview as PVW
    from vantage.core import perception as PR
    st = win.store
    pg, ctl = _perception_ready(app, win)
    assert PR._condition(ctl.result).id == 'clear'
    stored = (st.project.analysis.weather, st.project.analysis.perception)
    clear_row = [pg.verdicts.item(0, c).text() for c in range(pg.verdicts.columnCount())]
    monkeypatch.setattr(PVW, 'AUTO_MAX_S', 0.0)                 # every run counts as slow from here on
    assert not ctl._quick()
    pg.cond.setCurrentIndex(pg.cond.findData('night'))
    assert st.project.analysis.weather['condition'] == 'night' and ctl._quick()       # another condition: tried
    assert wait(app, lambda: not ctl.busy and not ctl.stale and PR._condition(ctl.result).id == 'night', 180)
    pump(app, 0.2)
    night_row = [pg.verdicts.item(0, c).text() for c in range(pg.verdicts.columnCount())]
    assert 'Night' in pg.status.text() and night_row != clear_row and not ctl._quick()
    pg.cond.setCurrentIndex(pg.cond.findData('clear'))
    assert wait(app, lambda: not ctl.busy and not ctl.stale and PR._condition(ctl.result).id == 'clear', 180)
    pump(app, 0.2)
    assert 'Night' not in pg.status.text() and 'stale' not in pg.status.text()
    assert [pg.verdicts.item(0, c).text() for c in range(pg.verdicts.columnCount())] == clear_row
    assert wait(app, lambda: not pg._wbusy and pg.wres is not None and pg.wres.selected == 'clear', 180)
    # under the same condition a slow study still waits for Run (the rule the fix keeps)
    assert ctl.set_required('front', ctl.settings.required['front'] + 5.0)
    pump(app, 0.6)
    assert ctl.stale and not ctl.busy and 'stale' in pg.status.text()
    monkeypatch.undo()
    for _ in range(3):
        st.undo.undo()
    assert (st.project.analysis.weather, st.project.analysis.perception) == stored
    assert wait(app, lambda: not ctl.busy and not ctl.stale, 180)
    win.set_page('viewports')
    settle(app, win)


@pytest.mark.slow
def test_perception_weather_is_a_job_and_the_panes_scroll(app, win, tmp_path):
    from vantage.ui.workspaces.perception_ws import PerceptionPage
    st, an = win.store, win.ctx.analysis
    pg, ctl = _perception_ready(app, win)
    assert isinstance(pg, PerceptionPage) and pg.jobs is win.jobman and pg._wjob is None
    # a small window: the panes scroll, the map keeps its size, the buttons stay inside the side panel
    assert all(isinstance(pg.split.widget(i), QScrollArea) for i in (1, 2))
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored and pg.sizeHint().width() <= 960
    win.resize(1024, 600)
    pump(app, 0.3)
    assert pg.map.width() >= 360 and pg.map.height() >= 360
    rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in (pg.b_export, pg.b_run)]
    assert not rects[0].intersects(rects[1])
    assert all(QRect(pg.side.mapTo(pg, QPoint(0, 0)), pg.side.size()).contains(r) for r in rects)
    win.resize(1366, 768)
    pump(app, 0.2)
    # the weather is its own section of the project: no coverage analysis for it; the comparison follows as a job
    settle(app, win)
    runs, heard, first = an.runs, [], pg.wres
    st.changed.connect(heard.append)
    pg.cond.setCurrentIndex(pg.cond.findData('fog'))
    assert heard == [{study('weather')}] and st.project.analysis.weather['condition'] == 'fog'
    assert wait(app, lambda: pg.wres is not first and not pg._wbusy and pg.wres.selected == 'fog' and not ctl.busy
                and not ctl.stale, 180)
    assert pg._wjob is None and pg._wkey == st.design_key(_perception_wx_depends())
    # … and so are the objects and the required ranges
    del heard[:]
    assert ctl.set_required('front', ctl.settings.required['front'] + 5.0)
    st.changed.disconnect(heard.append)
    assert heard == [{study('perception')}]
    assert wait(app, lambda: not ctl.busy and not ctl.stale and not pg._wbusy and pg._wkey == pg._weather_key(), 180)
    settle(app, win)
    assert an.runs == runs
    assert len(pg.export(str(tmp_path))) == 2 and len(pg.export_weather(str(tmp_path))) >= 3
    state = PG.page_state('perception', st.project, win)
    assert state['status'] == 'done' and state['has_result'] and not state['stale']
    st.undo.undo()
    st.undo.undo()
    assert wait(app, lambda: not ctl.busy and not ctl.stale and not pg._wbusy and pg.wres.selected == 'clear', 180)
    win.set_page('viewports')
    settle(app, win)


def _perception_wx_depends():
    from vantage.ui.workspaces.perception_ws import WX_DEPENDS
    return WX_DEPENDS


# ============================================================================================ mount brackets
@pytest.mark.slow
def test_brackets_run_as_jobs_keyed_by_the_design(app, win, tmp_path):
    from vantage.ui.workspaces.brackets_ws import DEPENDS, BracketsPage, controller
    st, an = win.store, win.ctx.analysis
    win.set_page('brackets')
    pg = win.page('brackets')
    ctl = pg.ctl
    assert isinstance(pg, BracketsPage) and ctl is controller(win.ctx) and ctl is win.ctx.brackets_ctl
    assert ctl.jobs is win.jobman
    # the fit check after the page shows: a quiet job, of the design as it is
    assert wait(app, lambda: len(ctl.pre) == len(st.variant.cameras) and ctl._pjob is None, 120)
    assert ctl._pre_key == st.design_key(DEPENDS) and pg.table.rowCount() == len(st.variant.cameras)
    # a small window: the pane scrolls, the preview keeps its size, Generate stays inside the side panel
    assert isinstance(pg.split.widget(1), QScrollArea) and pg.split.widget(1).widgetResizable()
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored and pg.sizeHint().width() <= 960
    win.resize(1024, 600)
    pump(app, 0.3)
    assert pg.view.width() >= 320 and pg.view.height() >= 260
    assert QRect(pg.side.mapTo(pg, QPoint(0, 0)), pg.side.size()).contains(
        QRect(pg.b_gen.mapTo(pg, QPoint(0, 0)), pg.b_gen.size()))
    win.resize(1366, 768)
    pump(app, 0.2)
    # the settings are their own section of the project: no coverage analysis for them
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    assert ctl.set('resolution', res_mm=1.0)
    st.changed.disconnect(heard.append)
    assert heard == [{study('brackets')}] and st.project.analysis.brackets['res_mm'] == 1.0
    assert wait(app, lambda: ctl._pre_key == ctl._key() and ctl._pjob is None, 120)
    settle(app, win)
    assert an.runs == runs and pg.fields['res_mm'].value() == 1.0
    # Generate without the job bar (as the assistant does): the result is of this design
    assert ctl.generate(quiet=True) and ctl.busy and 'brackets' not in win._jobs
    assert wait(app, lambda: not ctl.busy and ctl.result is not None, 300)
    first = ctl.result
    assert not ctl.stale and ctl._res_key == st.design_key(DEPENDS) and ctl._res_project is st.project
    assert PG.page_state('brackets', st.project, win)['status'] == 'done'
    # a camera edit marks it; an undo back to that design clears the mark without generating again
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert ctl.stale and ctl.result is first and 'stale' in pg.status.text()
    assert PG.page_state('brackets', st.project, win)['status'] == 'stale'
    st.undo.undo()
    assert not ctl.stale and 'stale' not in pg.status.text()
    assert any(p.endswith('brackets.json') for p in pg.export_all(str(tmp_path)))
    # Generate by hand: a job of the window, which Cancel stops
    pg.b_gen.click()
    assert ctl.busy and 'brackets' in win._jobs and not pg.b_gen.isEnabled()
    assert PG.page_state('brackets', st.project, win)['status'] == 'running'
    win.jobman.cancel(win.jobman.by_kind('brackets'))
    assert wait(app, lambda: not ctl.busy and 'brackets' not in win._jobs, 300)
    pump(app, 0.1)
    assert pg.b_gen.isEnabled() and (ctl.status == 'Cancelled' or ctl.result is not first) and not ctl.stale
    st.undo.undo()
    assert 'res_mm' not in st.project.analysis.brackets
    win.set_page('viewports')
    settle(app, win)


@pytest.mark.slow
def test_perception_and_brackets_drop_their_results_with_the_project(app, win):
    """Another project opened while work for the old one is in flight: the results go and the late ones are dropped.
    The window is left on a fresh sample project."""
    from vantage.ui.jobs import DONE
    st = win.store
    win.set_page('brackets')
    bc = win.page('brackets').ctl
    bc.set('resolution', res_mm=1.0)
    assert bc.generate(quiet=True) and wait(app, lambda: not bc.busy and bc.result is not None, 300)
    pg, ctl = _perception_ready(app, win)
    pg._wtimer.stop()
    pg._wkey = None                                 # as after an edit: the comparison is worked out again
    assert pg.run_weather() and pg._wbusy and pg._wjob is not None
    assert bc.generate(quiet=True) and bc.busy
    wjob, bjob = pg._wjob, bc._job
    st.set_project(samples.tigor_sample_project())
    assert pg.wres is None and pg._wjob is None and not pg._wbusy and pg.wcond.rowCount() == 0
    assert ctl.result is None and not pg.b_export.isEnabled()
    assert bc.result is None and bc.pre == [] and not bc.busy and bc._job is None and not bc.stale
    assert wait(app, lambda: not wjob.active and not bjob.active, 300)
    assert wjob.status != DONE and bjob.status != DONE
    pump(app, 0.3)
    assert bc.result is None                        # the late bracket result was not taken
    assert wait(app, lambda: win.ctx.analysis.result is not None, 120)
    settle(app, win)
    assert wait(app, lambda: ctl.result is not None and not ctl.busy and not ctl.stale and pg.wres is not None
                and not pg._wbusy, 180)
    assert ctl.result.variant == st.variant.name if hasattr(ctl.result, 'variant') else True
    win.set_page('viewports')
    settle(app, win)


_EVENT_FAST = {'duration_s': 0.03, 'render_scale': 0.06, 'max_frames': 8, 'tunnel_hz': 40, 'tunnel_scale': 0.06,
               'tunnel_pre_s': 1.0, 'tunnel_post_s': 1.5, 'supersample': 1}
_ISP_FAST = {'mask_scale': 8, 'day_step': 120, 'minutes': 90.0, 'heading_step': 90.0}


def _event_project(**analysis):
    """The sample on its data rig, with a study's (fast) settings in place before any page sees them."""
    p = samples.tigor_sample_project()
    p.active_uid = next(v for v in p.variants if v.name.startswith('Data rig')).uid
    for k, v in analysis.items():
        setattr(p.analysis, k, v)
    return p


def _event_free(app, pg):
    pg.shutdown()
    pg.close()
    pg.deleteLater()
    _delete_now(app)


def _event_follows_the_design(app, pg, store, name, slot, edit):
    """What every page on the base does, on a page that holds a current result: a camera edit marks the result
    (badge up, the page guide says stale) and undo clears the mark; its own setting is one edit of its own section;
    a run can be cancelled and leaves the result; another project drops it. edit() changes one of its settings."""
    assert isinstance(pg, PageBase) and pg.result is not None and not pg.busy
    assert not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled() and scrolls(pg)
    like = SimpleNamespace(_page_widgets={name: pg})
    assert PG.page_state(name, store.project, like)['status'] == 'done'
    first = pg.result
    pg.timer.setInterval(600000)                    # hold the page's own re-run back: look at it in between
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.result is first and pg.stale and pg.badge_shown()
    assert pg.badge.text.text().startswith(f'For {store.variant.name} before the last change')
    state = PG.page_state(name, store.project, like)
    assert state['status'] == 'stale' and state['stale'] and state['has_result']
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    assert PG.page_state(name, store.project, like)['status'] == 'done'
    heard = []
    store.changed.connect(heard.append)
    assert edit()
    store.changed.disconnect(heard.append)
    assert heard == [{study(slot)}] and pg.stale and pg.badge_shown()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown() and pg.result is first
    # cancel: the run is abandoned, what was held stays
    assert pg.run() and pg.busy and pg.b_cancel.isVisibleTo(pg)
    assert pg.cancel() and not pg.busy and 'Cancelled' in pg.status.text() and not pg.b_cancel.isVisibleTo(pg)
    pump(app, 0.3)
    assert pg.result is first and not pg.busy
    # another project: the result goes with the one it was of
    store.set_project(_event_project())
    assert pg.result is None and not pg.stale and not pg.badge_shown() and not pg.b_export.isEnabled()


def _event_no_label_touches(chart, sizes):
    """Paint the chart at each size and return the pairs of labels whose rectangles meet, and the labels that
    reach outside the chart."""
    bad = []
    for w, h in sizes:
        chart.resize(w, h)
        chart.grab()
        lab = chart.labels
        assert len(lab) > 5
        bad += [(w, a[1], b[1]) for i, a in enumerate(lab) for b in lab[i + 1:] if a[0].intersects(b[0])]
        bad += [(w, t, 'outside') for r, t in lab
                if r.left() < -1 or r.top() < -1 or r.right() > w + 1 or r.bottom() > h + 1]
    return bad


# ============================================================================================ event cameras
def test_event_chart_labels_do_not_overlap(app):
    """The tunnel chart wrote its time ticks into the row of the axis' unit ("+1.0" under "s from the portal") and
    both charts their value unit into the title's row: each kind of label has a row of its own now."""
    from vantage.core import event_camera as E
    from vantage.ui.workspaces.event_ws import RateChart, TunnelChart
    p = _event_project()
    res = E.run(p, None, E.EventSettings.from_dict(_EVENT_FAST))
    cam = res.cams[0]
    sizes = ((900, 420), (700, 320), (460, 260), (330, 240), (300, 240))
    tc = TunnelChart()
    tc.set_data(cam, res.settings)
    assert _event_no_label_touches(tc, sizes) == []
    texts = [t for _, t in tc.labels]
    assert 's from the portal' in texts and '+0.0' in texts and '100 %' in texts and '%' not in texts
    tc.resize(700, 320)
    tc.grab()
    wide = {t: r for r, t in tc.labels}
    assert {'-1.0', '+0.0', '+1.0', '+1.5'} <= set(wide)                 # every tick has room at this width
    assert wide['+1.5'].bottom() <= wide['s from the portal'].top() + 1   # the ticks' row ends above the unit's
    assert wide[tc.title].bottom() <= min(r.top() for r, t in tc.labels if t != tc.title) + 1
    rc = RateChart()
    rc.set_data(cam)
    assert _event_no_label_touches(rc, sizes[:-1] + ((300, 220),)) == []
    rate = {t: r for r, t in rc.labels}
    assert rate['Mev/s'].top() >= rate[rc.title].bottom() - 1 and 'ms' in rate
    assert any(t.startswith('cap ') for t in rate)
    rc.title += ' of the selected camera'                                 # no room beside it: the subtitle is cut
    assert _event_no_label_touches(rc, ((300, 220),)) == []
    assert rc.subtitle == '' or rc.subtitle.endswith('…')
    for c in (tc, rc):
        c.deleteLater()
    _delete_now(app)


def test_event_page_is_on_the_base(app, tmp_path):
    from vantage.ui.workspaces.event_ws import EventPage
    store = ProjectStore(_event_project(event_camera=dict(_EVENT_FAST)))
    pg = EventPage(_ctx(store))
    pg.resize(1366, 650)
    pg.show()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    assert pg.res is pg.result and pg.table.rowCount() == 1 and pg.table.item(0, 0).text() == 'F-EV *'
    assert 'virtual' in pg.status.text() and pg.b_load.isVisibleTo(pg) and pg.previews.items
    assert len(pg.export(str(tmp_path))) >= 3
    # a small window: the panes scroll, the chart keeps its height and its note stays under it
    pg.resize(760, 430)
    pump(app, 0.2)
    assert pg.tunnel_chart.height() >= 240 and pg.previews.height() >= 240
    assert pg.chart_note.height() >= pg.chart_note.heightForWidth(pg.chart_note.width()) > 20
    assert not pg.chart_note.geometry().intersects(pg.tunnel_chart.geometry())
    assert pg.head.height() >= pg.head.heightForWidth(pg.head.width())
    foot = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in (pg.b_run, pg.b_load, pg.b_export)]
    assert not any(a.intersects(b) for i, a in enumerate(foot) for b in foot[i + 1:])
    pg.resize(1366, 650)
    # a loaded drive is of the project too: it goes with it
    pg.drive = {'path': str(tmp_path), 'index': {}, 'rows': []}
    pg.refresh()
    assert tmp_path.name in pg.drive_text.text()
    _event_follows_the_design(app, pg, store, 'event_camera', 'event_camera',
                              lambda: pg.set_option('speed_kmh', 80.0))
    assert pg.drive is None and pg.drive_text.text().startswith('No drive loaded') and pg.table.rowCount() == 0
    _event_free(app, pg)


# ============================================================================================ exposure metering
def test_isp_page_is_on_the_base(app, tmp_path):
    from vantage.ui.workspaces.isp_ws import IspPage
    store = ProjectStore(_event_project(isp=dict(_ISP_FAST)))
    pg = IspPage(_ctx(store))
    pg.resize(1366, 650)
    pg.show()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    res = pg.result
    assert pg.res is res and pg.table.rowCount() == 6 and 'daylight samples' in pg.status.text()
    # the scenario shown is a setting but not an input: one edit of the study's section, drawn at once, no run
    heard = []
    store.changed.connect(heard.append)
    pg.scenario.buttons['tunnel'].click()
    store.changed.disconnect(heard.append)
    assert heard == [{'study:isp'}] and store.project.analysis.isp['scenario'] == 'tunnel'
    assert pg.result is res and not pg.stale and not pg.badge_shown() and not pg.busy and not pg.timer.isActive()
    assert pg.chart.scenario == 'tunnel' and not pg.view.isEnabled()
    assert pg.table.item(0, 5).text() == f'{res.scenarios["tunnel"]["cams"][res.cam("F")["uid"]]["exposure_ms"]:.2f}'
    store.undo.undo()
    assert pg.scenario.value() == 'campaign' and pg.chart.scenario == 'campaign' and pg.result is res
    assert pg.set_grid(8) and pg.stale and store.project.analysis.isp['grid_cols'] == 8
    store.undo.undo()
    assert not pg.stale and len(pg.export(str(tmp_path))) >= 3
    # the chart's labels (the "EV" unit sat in the title's row) and a small window
    assert _event_no_label_touches(pg.chart, ((700, 320), (420, 240), (320, 210))) == []
    pg.scenario.buttons['low_sun'].click()
    assert _event_no_label_touches(pg.chart, ((700, 320), (420, 240), (320, 210))) == []
    store.undo.undo()
    pg.resize(760, 430)
    pump(app, 0.2)
    assert pg.chart.height() >= 210 and pg.gallery.height() >= 220 and pg.grid_view.height() >= 160
    assert pg.balance.height() >= pg.balance.heightForWidth(pg.balance.width()) > 20
    assert not pg.balance.geometry().intersects(pg.chart.geometry())
    pg.resize(1366, 650)
    _event_follows_the_design(app, pg, store, 'isp', 'isp', lambda: pg.set_option('horizon_margin_deg', 6.0))
    _event_free(app, pg)


# ============================================================================================ thermal and vibration
def test_thermo_vib_page_is_on_the_base(app, tmp_path):
    from vantage.ui.workspaces.thermo_vib_ws import ThermoVibPage
    store = ProjectStore(_event_project())
    pg = ThermoVibPage(_ctx(store))
    pg.resize(1366, 650)
    pg.show()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 60)
    assert pg.dev_table.rowCount() == 12 and pg.pair_table.rowCount() == 6 and 'heading' in pg.head.text()
    assert 'out of date' not in pg.status.text()
    # the status line says "out of date" while the badge is up, as it did before there was a badge
    pg.timer.setInterval(600000)
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.stale and pg.badge_shown() and pg.status.text().endswith('out of date')
    store.undo.undo()
    assert not pg.stale and 'out of date' not in pg.status.text()
    # a study this one reads (the suspension's figures) marks it too, by what the settings hold
    store.edit_study('suspension', lambda p: setattr(p.analysis, 'suspension', dict(p.analysis.suspension or {},
                                                                                    load_kg=123.0)), 'Load')
    assert pg.stale and pg.badge_shown()
    store.undo.undo()
    assert not pg.stale
    pg.timer.setInterval(300)
    assert len(pg.export(str(tmp_path))) >= 3
    # a narrow pane: the notes beside the switches wrap instead of pushing the pane wider than the window
    pg.resize(1024, 490)
    pump(app, 0.2)
    centre = pg.split.widget(1)
    assert centre.widget().width() <= centre.viewport().width() + 1          # no sideways scrolling at 1024
    assert pg.day_chart.height() >= 170 and pg.temp_chart.height() >= 170
    pg.resize(1366, 650)
    _event_follows_the_design(app, pg, store, 'thermo_vib', 'thermo_vib', lambda: pg.set_option('road_class', 'E'))
    _event_free(app, pg)


# ============================================================================================ robust perception
@pytest.mark.slow
def test_robust_page_is_on_the_base(app, tmp_path):
    from test_robust_perception import colour_detector, make_recording
    from vantage.ui.workspaces.robust_ws import RobustPage
    rec = make_recording(str(tmp_path / 'rec'))
    store = ProjectStore(_event_project())
    pg = RobustPage(_ctx(store))
    pg.resize(1366, 650)
    pg.show()
    pg.activate()
    assert wait(app, lambda: pg._sources is not None, 120)        # the sources' figures: a job of their own
    assert not pg.auto and not pg.timer.isActive() and pg.result is None
    assert not pg.run() and 'recording' in pg.status.text().lower() and not pg.busy
    assert pg.add_recording(rec) and pg.rec_list.count() == 1
    for k, v in (('mount_from', 'custom'), ('thermal_from', 'custom'), ('vib_from', 'custom'),
                 ('calib_from', 'custom'), ('samples', 2), ('sobol_n', 8), ('oat_samples', 1), ('frame_step', 2)):
        assert pg.set_option(k, v)
    pg.detector = colour_detector
    assert pg.run() and pg.busy and not pg.b_run.isEnabled()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 240)
    assert pg.b_run.isEnabled() and pg.c_rec.count() == 1 and pg.map.cells and '1 recording' in pg.status.text()
    assert pg.b_store.isEnabled() == bool(pg.result.records)
    pg.tabs.setCurrentIndex(2)
    pg.refresh_image()
    pump(app, 0.1)
    assert pg.img.pixmap() is not None and not pg.img.pixmap().isNull()
    assert pg.img.minimumWidth() == 320                         # the picture shown does not set the pane's minimum
    assert any(p.endswith('robust_perception.json') for p in pg.export(str(tmp_path / 'out')))
    # another variant: the sources' figures are per camera, so the ones held go (and the result is marked)
    g0 = pg._src_gen
    other = next(v for v in store.project.variants if v.uid != store.project.active_uid and v.cameras)
    was = store.project.active_uid
    store.edit('variants', lambda p: setattr(p, 'active_uid', other.uid), 'Switched')
    assert pg._src_gen == g0 + 1 and pg.stale and pg.badge_shown()
    assert pg.badge.text.text().endswith('run again') and store.project.active_uid != was
    store.undo.undo()
    assert store.project.active_uid == was and not pg.stale and not pg.badge_shown()
    _event_follows_the_design(app, pg, store, 'robust_perception', 'robust_perception',
                              lambda: pg.set_option('gate_m', pg.settings.gate_m + 1.0))
    assert pg.rec_list.count() == 0 and pg._sources is None
    _event_free(app, pg)


# ============================================================================================ in the window
@pytest.mark.slow
def test_event_isp_thermo_vib_robust_pages_in_the_window(app, win):
    """In the main window: each page is the base's, keeps its own size, its setting does not run the coverage
    analysis again, nothing is drawn over anything at 1366 × 768 or 1024 × 600, and the page guide reads it."""
    from test_hardening_gui import _overlaps
    st, an = win.store, win.ctx.analysis
    settle(app, win)
    st.edit_study('event_camera', lambda p: setattr(p.analysis, 'event_camera', dict(_EVENT_FAST)), 'Fast events')
    st.edit_study('isp', lambda p: setattr(p.analysis, 'isp', dict(_ISP_FAST)), 'Fast metering')
    edits = {'event_camera': lambda pg: pg.set_option('speed_kmh', 80.0),
             'isp': lambda pg: pg.set_option('scenario', 'tunnel'),
             'thermo_vib': lambda pg: pg.set_option('road_class', 'E'),
             'robust_perception': lambda pg: pg.set_option('gate_m', pg.settings.gate_m + 1.0)}
    try:
        for name, edit in edits.items():
            win.set_page(name)
            pg = win.page(name)
            assert isinstance(pg, PageBase) and win.page_name() == name
            assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored and scrolls(pg)
            if name != 'robust_perception':                     # that one runs only from Run, on a recording
                assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 240), name
                assert PG.page_state(name, st.project, win)['status'] == 'done'
            else:
                assert pg.result is None and PG.page_state(name, st.project, win)['status'] in ('needs', 'never_run')
            settle(app, win)
            assert not _overlaps(pg), name
            assert small_window_ok(app, win, pg)
            win.resize(1024, 600)
            pump(app, 0.4)
            assert not _overlaps(pg), name
            win.resize(1366, 768)
            pump(app, 0.2)
            settle(app, win)
            runs, heard = an.runs, []
            st.changed.connect(heard.append)
            assert edit(pg)
            settle(app, win)
            st.changed.disconnect(heard.append)
            assert heard == [{study(name)}] and an.runs == runs, name
            st.undo.undo()
            settle(app, win)
            if name != 'robust_perception':
                assert wait(app, lambda: not pg.busy and not pg.stale, 240), name
    finally:
        win.set_page('viewports')
        st.undo.undo()
        st.undo.undo()
        settle(app, win)


# ============================================================================================ thermal cameras
def _thermal_open(app, win):
    win.set_page('thermal')
    pg = win.page('thermal')
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 120)
    return pg


@pytest.mark.slow
def test_thermal_page_is_on_the_base(app, win, tmp_path):
    from vantage.ui.workspaces.thermal_ws import ThermalPage
    st, an = win.store, win.ctx.analysis
    settle(app, win)
    pg = _thermal_open(app, win)
    assert isinstance(pg, ThermalPage) and isinstance(pg, PageBase) and pg.settings_key == 'thermal'
    assert not pg.badge_shown() and pg.b_export.isEnabled() and pg.b_run.isVisibleTo(pg)
    assert scrolls(pg) and small_window_ok(app, win, pg)
    state = PG.page_state('thermal', st.project, win)
    assert state['status'] == 'done' and state['has_result'] and not state['stale'] and not state['running']
    # a camera edit marks the result (its own re-run held back to look in between); undo makes it current again
    first = pg.result
    pg.timer.setInterval(600000)
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.result is first and pg.stale and pg.badge_shown()
    assert pg.badge.text.text().startswith(f'For {st.variant.name}')
    assert PG.page_state('thermal', st.project, win)['stale']
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown() and pg.result is first
    # its own setting: heard as the study's section, no coverage analysis, undoable
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    pg.crit.buttons['johnson'].click()
    settle(app, win)
    st.changed.disconnect(heard.append)
    assert heard == [{'study:thermal'}] and st.project.analysis.thermal['criteria'] == 'johnson'
    assert an.runs == runs and pg.stale and pg.badge_shown()
    st.undo.undo()
    assert not pg.stale and st.project.analysis.thermal == {} and pg.crit.value() == 'dri'
    # an edit of something the study does not read leaves the result current
    st.edit_study('power', lambda p: setattr(p.analysis, 'power', {'bus_v': 24.0}), 'Power · 24 V')
    assert not pg.stale and not pg.badge_shown()
    st.undo.undo()
    # cancel: the run is abandoned, what is held stays
    assert pg.run() and pg.busy and pg.b_cancel.isVisibleTo(pg)
    assert pg.cancel() and not pg.busy and pg.status.text() == 'Cancelled' and pg.result is first
    pump(app, 0.3)
    assert pg.result is first
    assert len(pg.export(str(tmp_path))) >= 5
    pg.timer.setInterval(pg.auto_delay_ms)
    win.set_page('viewports')
    settle(app, win)


def test_thermal_result_goes_with_the_project(app, store):
    from vantage.core.analysis import Engine
    from vantage.ui.workspaces.thermal_ws import ThermalPage
    ctx = _ctx(store)
    ctx.analysis = SimpleNamespace(engine=Engine())
    pg = ThermalPage(ctx)
    pg.resize(1024, 600)
    pg.show()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    assert not pg.stale and pg.table.rowCount() == len(pg.result.cams) * 2
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.stale and not pg.badge_shown() and pg.table.rowCount() == 0
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    pg.shutdown()
    pg.deleteLater()
    _delete_now(app)


@pytest.mark.slow
def test_thermal_chart_shows_the_thermal_camera_first(app, store):
    """The thermal camera's bars were the last of thirteen rows, below the visible part of the chart."""
    from PyQt6.QtWidgets import QScrollArea as Scroll
    from vantage.core import thermal_ir as TH
    from vantage.core.analysis import Engine
    from vantage.ui.workspaces.thermal_ws import RangeBars, row_keys
    p = store.project
    eng = Engine()
    TH.add_thermal_camera(p, engine=eng)
    res = TH.run(p, eng)
    keys = row_keys(res)
    assert keys[0][:3] == ('T', '', 'lwir') and len(keys) == 2 * len(res.cams) - 1
    assert [k[0] for k in keys[1:3]] == [res.cams[0]['tag']] * 2            # the visible cameras keep their order
    bars = RangeBars()
    bars.set_data(res, 'pedestrian', 'detection')
    sc = Scroll()
    sc.setWidgetResizable(True)
    sc.setWidget(bars)
    sc.resize(520, 300)                              # what the page gives the chart in a 1366 × 768 window
    sc.show()
    pump(app, 0.1)
    bars.grab()                                      # painted: the bars' rectangles are known
    mine = [h for h in bars._hits if h[1][0] == 0]
    assert len(mine) == len(res.conditions) and all('T · thermal' in h[2][2] for h in mine)
    view = sc.viewport().rect()
    for rect, _key, (_pt, value, _what, _why) in mine:
        top_left = bars.mapTo(sc.viewport(), rect.topLeft().toPoint())
        assert view.contains(top_left) and rect.width() > 100 and float(value.split()[0].replace(',', '')) > 100
    sc.deleteLater()
    _delete_now(app)


def test_thermal_camera_is_added_on_the_body(app):
    """"Add a thermal camera" used the body's bounding box: 28 mm ahead of the bumper where it curves back."""
    import numpy as np
    from vantage.core import thermal_ir as TH
    from vantage.core.analysis import Engine
    from vantage.core.rules import mount_info
    eng = Engine()
    for engine in (eng, None):
        p = samples.tigor_sample_project()
        cam = TH.add_thermal_camera(p, engine=engine)
        mesh = p.vehicle.mesh
        q, _fi, dist = mesh.closest_point(cam.pos(), faces_mask=mesh.occluder_faces())
        assert abs(dist * 1000 - cam.standoff_mm) < 1.0, dist       # its bracket's standoff off the skin, no more
        assert cam.z == 0.5 and abs(cam.y - 0.25) < 0.005 and cam.yaw == 0.0 and cam.pitch == 0.0
        assert cam.x < float(mesh.bbox[1][0]) and cam.x > float(q[0])    # behind the foremost point, ahead of the skin
        # the mount point (the camera less its standoff along the surface normal) lies on the body
        mi = mount_info(p, cam, eng.vehicle_geom(p))
        assert not mi.floating and abs(mi.gap_mm - cam.standoff_mm) < 1.0
        foot = cam.pos() - np.asarray(mi.normal) * cam.standoff_mm / 1000.0
        assert mesh.closest_point(foot, faces_mask=mesh.occluder_faces())[2] < 1e-3


# ============================================================================================ cleaning and de-icing
@pytest.mark.slow
def test_cleaning_page_is_on_the_base(app, win, tmp_path):
    from vantage.core import cleaning as CL
    from vantage.ui.workspaces.cleaning_ws import CleaningPage
    st, an = win.store, win.ctx.analysis
    settle(app, win)
    win.set_page('cleaning')
    pg = win.page('cleaning')
    assert isinstance(pg, CleaningPage) and isinstance(pg, PageBase) and pg.settings_key == 'cleaning'
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 120)
    assert not pg.badge_shown() and pg.b_export.isEnabled() and not pg.b_run.isVisibleTo(pg)   # it runs itself
    assert pg.power_res is not None and 'steady' in pg.power.text()
    assert scrolls(pg) and small_window_ok(app, win, pg)
    state = PG.page_state('cleaning', st.project, win)
    assert state['status'] == 'done' and state['has_result'] and not state['stale'] and not state['running']
    # a device added from the page: the study's own section, no coverage analysis; the result follows by itself
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    did = pg.add_device('washer', st.variant.cameras[0].uid, 'araymond_tele10')
    assert did == 'C1' and pg.selected == 'C1' and heard == [{'study:cleaning'}]
    assert wait(app, lambda: not pg.busy and not pg.stale and len(pg.result.devices) == 1, 120)
    settle(app, win)
    st.changed.disconnect(heard.append)
    assert an.runs == runs and pg.t_res.rowCount() == 1 and not pg.badge_shown()
    # a camera edit marks the result (its own re-run held back to look in between); undo makes it current again
    first = pg.result
    pg.timer.setInterval(600000)
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.result is first and pg.stale and pg.badge_shown()
    assert pg.badge.text.text().startswith(f'For {st.variant.name}')
    assert PG.page_state('cleaning', st.project, win)['stale']
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown() and pg.result is first
    # cancel: the run is abandoned, what is held stays
    assert pg.run() and pg.busy
    assert pg.cancel() and not pg.busy and pg.result is first
    pump(app, 0.3)
    assert pg.result is first and pg.status.text() == 'Cancelled'
    assert {p.rsplit('/', 1)[-1] for p in pg.export(str(tmp_path))} == {'cleaning.json', 'cleaning.csv',
                                                                         'cleaning.png'}
    pg.timer.setInterval(pg.auto_delay_ms)
    st.undo.undo()                                   # the washer goes again
    assert CL.settings_of(st.project).devices == [] and pg.selected is None
    assert wait(app, lambda: not pg.busy and not pg.stale and not pg.result.devices, 120)
    win.set_page('viewports')
    settle(app, win)


def test_cleaning_result_goes_with_the_project(app, store):
    from vantage.core import cleaning as CL
    from vantage.core.analysis import Engine
    from vantage.ui.workspaces.cleaning_ws import CleaningPage
    ctx = _ctx(store)
    ctx.analysis = SimpleNamespace(engine=Engine())
    pg = CleaningPage(ctx)
    pg.resize(1024, 600)
    pg.show()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    assert pg.add_device('heater', store.variant.cameras[0].uid, 'econ_5w5') == 'C1' and pg.selected == 'C1'
    assert wait(app, lambda: not pg.busy and not pg.stale and len(pg.result.devices) == 1, 120)
    assert pg.t_dev.rowCount() == 1 and pg.t_res.rowCount() == 1 and not pg.badge_shown()
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.stale and not pg.badge_shown() and pg.selected is None
    assert pg.t_dev.rowCount() == 0 and pg.t_res.rowCount() == 0 and pg.status.text() == ''
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120) and CL.settings_of(store.project).devices == []
    pg.shutdown()
    pg.deleteLater()
    _delete_now(app)


# ============================================================================================ cable harness
def _harness_fresh(app, pg):
    pump(app, 0.15)
    assert wait(app, lambda: pg.ctl.fresh() and not pg.ctl.busy and not pg.ctl.timer.isActive(), 180)
    pump(app, 0.05)


@pytest.mark.slow
def test_harness_page_scrolls_and_follows_its_controller(app, win, tmp_path, monkeypatch):
    """Not a PageBase (its study is the controller the main views' overlay shares): it keeps the base's size rules,
    and its fields follow only the sections they show."""
    from vantage.ui.widgets import ROW_H
    from vantage.ui.workspaces.harness_ws import HarnessPage
    st = win.store
    settle(app, win)
    win.set_page('harness')
    pg = win.page('harness')
    assert isinstance(pg, HarnessPage) and not isinstance(pg, PageBase) and pg.honest_size
    _harness_fresh(app, pg)
    assert pg.table.rowCount() == len(pg.ctl.result.runs) > 0 and pg.b_export.isEnabled()
    # the window leaves its size alone and the main pane scrolls: nothing is squeezed below its minimum
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored and pg.sizeHint().width() <= 960
    assert scrolls(pg)
    was = win.size()
    win.resize(1024, 600)
    pump(app, 0.2)
    assert pg.view.width() >= 360 and pg.view.height() >= 280 and pg.table.height() >= ROW_H * 6
    area = pg.split.widget(1)
    assert area.verticalScrollBar().maximum() > 0 and pg.main.height() > area.viewport().height()
    foot = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in (pg.b_defaults, pg.b_export)]
    assert not foot[0].intersects(foot[1]) and pg.rect().contains(foot[0]) and pg.rect().contains(foot[1])
    win.resize(was)
    pump(app, 0.2)
    # a camera edit marks the routing out of date (its own re-run held back); undo makes it current again
    synced = []
    monkeypatch.setattr(pg, '_sync_fields', lambda: synced.append(1))
    first = pg.ctl.result
    pg.ctl.timer.setInterval(600000)
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.ctl.stale and pg.ctl.result is first and pg.view.message == 'Routing again…'
    assert synced == []                              # the fields show no camera
    st.undo.undo()
    assert not pg.ctl.stale and pg.ctl.result is first and pg.view.message == ''
    pg.ctl.timer.stop()
    pg.ctl.timer.setInterval(200)
    # the compute box's slack is a field of the page: it follows
    assert pg.set_ecu('service_loop_m', st.project.ecu.service_loop_m + 0.1, 'Service loop')
    assert synced == [1]
    st.undo.undo()
    assert synced == [1, 1]
    monkeypatch.undo()
    pg._sync_fields()
    _harness_fresh(app, pg)
    assert len(pg.export(str(tmp_path))) >= 3
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ lidar–camera calibration
def _lidarcalib_open(app, win):
    """The page on the variant that has a lidar, three poses planned (the shortest capture there is)."""
    from vantage.ui.workspaces.lidarcalib_ws import LidarCalibPage
    st = win.store
    win.switch_variant(next(v for v in st.project.variants if v.sensors).uid)
    settle(app, win)
    win.set_page('lidar_calib')
    pg = win.page('lidar_calib')
    assert isinstance(pg, LidarCalibPage)
    return pg


@pytest.mark.slow
def test_lidarcalib_is_a_page_base_study(app, win, tmp_path):
    from vantage.ui.workspaces import lidarcalib_ws as LW
    st, an = win.store, win.ctx.analysis
    start_uid = st.project.active_uid
    pg = _lidarcalib_open(app, win)
    try:
        assert isinstance(pg, PageBase) and not isinstance(pg, SyncPage) and not pg.auto
        assert pg.settings_key == 'lidar_calib' and pg.job_kind == LW.JOB and scrolls(pg)
        assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored
        assert pg.b_run.text() == 'Capture and solve' and pg.b_run.isVisibleTo(pg) and not pg.b_export.isEnabled()
        assert pg.b_defaults.isVisibleTo(pg) and pg.status.text() == 'Plan the poses, then capture and solve.'
        assert PG.page_state('lidar_calib', st.project, win)['status'] == 'never_run'
        # its own setting: heard as the study's section, no coverage analysis for it
        settle(app, win)
        runs, heard = an.runs, []
        st.changed.connect(heard.append)
        assert pg._set('poses 3', poses=3)
        settle(app, win)
        st.changed.disconnect(heard.append)
        assert heard == [{study('lidar_calib')}] and an.runs == runs and pg.fields['poses'].value() == 3
        assert wait(app, lambda: pg.plan is not None and len(pg.plan.get('poses', [])) == 3, 120)   # planned as a job
        assert pg._plan_job is None and 'pin' in pg.plan_note.text()
        # a run can be cancelled: nothing comes in, and Run is free again once the work has really stopped
        assert pg.run() and pg.busy and pg.b_cancel.isVisibleTo(pg) and not pg.b_run.isEnabled()
        assert not pg.b_run.isVisibleTo(pg)                                      # Cancel stands in its place
        assert LW.JOB in win._jobs and not pg.run()                              # one at a time
        assert PG.page_state('lidar_calib', st.project, win)['status'] == 'running'
        pg.b_cancel.click()
        assert not pg.busy and pg.result is None and pg.status.text() == 'Cancelled'
        assert wait(app, lambda: win.jobman.by_kind(LW.JOB) is None, 120)
        pump(app, 0.1)
        assert pg.b_run.isEnabled() and pg.b_run.isVisibleTo(pg) and pg.result is None
        assert not pg.b_cancel.isVisibleTo(pg)
        # the run: the result is of the design as it is, unmarked
        pg.b_run.click()
        assert wait(app, lambda: pg.result is not None and not pg.busy, 300)
        res = pg.result
        assert not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled() and pg.table.rowCount() == 3
        assert pg.view.value() == 'overlay' and 's to solve' in pg.status.text()
        state = PG.page_state('lidar_calib', st.project, win)
        assert state['status'] == 'done' and state['has_result'] and not state['stale'] and not state['running']
        assert state['run'] == {'button': 'b_run', 'text': 'Capture and solve'}
        # a camera edit marks it (the badge, and the words the status line always had); undo clears both
        cam = st.variant.cameras[0]
        st.set_cam(cam.uid, x=cam.x + 0.05)
        assert pg.result is res and pg.stale and pg.badge_shown() and 'stale' in pg.status.text()
        assert 'before the last change' in pg.badge.text.text()
        assert PG.page_state('lidar_calib', st.project, win)['status'] == 'stale'
        st.undo.undo()
        assert not pg.stale and not pg.badge_shown() and 'stale' not in pg.status.text()
        # another variant: the result is marked with the variant it was made for
        name = st.variant.name
        other = next(v for v in st.project.variants if v.uid != st.project.active_uid)
        win.switch_variant(other.uid)
        assert pg.result is res and pg.stale and pg.badge_shown() and pg.badge.text.text().startswith(f'For {name}')
        assert not pg.b_apply.isEnabled()
        st.undo.undo()
        assert not pg.stale and not pg.badge_shown() and pg.b_apply.isEnabled()
        # a small window: the panes scroll, the footer's buttons stay apart and inside the panel
        assert small_window_ok(app, win, pg)
        assert pg.plan_view.minimumWidth() >= 360 and pg.overlay.width() >= 360
        # the export is the base's
        paths = pg.export(str(tmp_path))
        assert len(paths) == 4 and all(os.path.exists(p) for p in paths)
        # another project: the result and the plan go with the old one
        st.undo.undo()                                   # the three poses
        q = samples.tigor_sample_project()
        st.set_project(q)
        assert pg.result is None and pg.plan is None and not pg.busy and not pg.badge_shown()
        assert pg.table.rowCount() == 0 and not pg.b_export.isEnabled()
    finally:
        if st.project.active_uid != start_uid and any(v.uid == start_uid for v in st.project.variants):
            win.switch_variant(start_uid)
        win.set_page('viewports')
        settle(app, win)


def test_lidarcalib_a_late_plan_is_not_taken_after_shutdown(app, store):
    from vantage.ui.workspaces.lidarcalib_ws import LidarCalibPage
    v = next(v for v in store.project.variants if v.sensors)
    store.edit('variants', lambda p: setattr(p, 'active_uid', v.uid), 'Switch')
    pg = LidarCalibPage(_ctx(store))
    pg.resize(1024, 600)
    pg.show()
    pump(app, 0.05)
    assert pg._plan_job is not None and scrolls(pg)          # planning started with the page showing
    job = pg._plan_job
    pg.shutdown()
    assert pg._plan_job is None and job.cancelled
    wait(app, lambda: not pg.jobs.jobs, 120)
    pump(app, 0.1)
    assert pg.plan is None                                   # what the plan returned was dropped
    pg.deleteLater()
    _delete_now(app)


# ============================================================================================ GNSS and IMU
def _gnss_add(store):
    """Two antennas and a dual-antenna INS on the active variant, as one undo step."""
    from vantage.core import sensors
    from vantage.core.project import Sensor

    def add(p):
        v = p.variant
        for kind, mid in (('gnss', 'novatel_gnss850'), ('gnss', 'novatel_gnss850'), ('imu', 'oxts_rt3000_v4')):
            m = p.sensor_models[mid]
            v.sensors.append(Sensor(kind=kind, model_id=mid, tag=sensors.next_tag(kind, v.tags()),
                                    **sensors.default_pose(kind, m, p.vehicle.mesh, p.rig, v.sensors)))
    store.edit('variant', add, 'Add GNSS antennas and an INS')


@pytest.mark.slow
def test_gnss_is_a_sync_page_with_a_worker_for_a_slow_run(app, win, tmp_path, monkeypatch):
    import threading

    from vantage.core import gnss as G
    from vantage.ui.workspaces.gnss_ws import EMPTY, GnssPage
    st, an = win.store, win.ctx.analysis
    win.set_page('gnss')
    pg = win.page('gnss')
    try:
        assert isinstance(pg, GnssPage) and isinstance(pg, SyncPage) and pg.settings_key == 'gnss' and scrolls(pg)
        assert not pg.b_run.isVisibleTo(pg) and pg.b_defaults.isVisibleTo(pg)
        # nothing to study: the page says how to add it and holds nothing
        assert pg.result is None and pg.stack.currentIndex() == 1 and pg.status.text() == EMPTY
        assert not pg.b_export.isEnabled() and PG.page_state('gnss', st.project, win)['status'] == 'needs'
        _gnss_add(st)
        assert pg.busy                                           # a first run traces the sky on a worker
        assert wait(app, lambda: pg.result is not None and not pg.busy, 180)
        assert pg.stack.currentIndex() == 0 and not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled()
        assert len(pg.plots) == 2 and 'antennas' in pg.status.text()
        state = PG.page_state('gnss', st.project, win)
        assert state['status'] == 'done' and state['has_result'] and not state['running']
        # from now on an edit is worked out on the spot; its own setting is the study's section, no coverage run
        settle(app, win)
        runs, heard = an.runs, []
        st.changed.connect(heard.append)
        assert pg._set('mask 20°', mask_override=True, mask_deg=20.0)
        st.changed.disconnect(heard.append)
        assert heard == [{study('gnss')}] and not pg.busy and not pg.stale
        assert pg.result.antennas[0].mask_deg == 20.0 and pg.fields['mask_deg'].value() == 20.0
        settle(app, win)
        assert an.runs == runs
        st.undo.undo()
        assert pg.result.antennas[0].mask_deg == 10.0 and not pg.stale and st.project.analysis.gnss == {}
        assert len(pg.export(str(tmp_path))) == 3
        # hidden: nothing is worked out, the result it holds is known to be old; shown again: worked out
        win.set_page('viewports')
        cam = st.variant.cameras[0]
        held = pg.result
        st.set_cam(cam.uid, x=cam.x + 0.05)
        assert pg.result is held and pg.stale and pg._dirty
        win.set_page('gnss')
        assert pg.result is not held and not pg.stale and not pg.badge_shown()
        # a slow run (a worker): what is shown meanwhile is marked; undo back to its design clears the mark
        gate, real = threading.Event(), G.run

        def slow(*a, **kw):
            gate.wait(60)
            return real(*a, **kw)
        monkeypatch.setattr(G, 'run', slow)
        pg._estimate = None                                       # as for a body it has not traced yet
        held = pg.result
        st.set_cam(cam.uid, x=cam.x + 0.10)
        assert pg.busy and pg.result is held and pg.stale and pg.badge_shown()
        assert 'working it out again' in pg.badge.text.text()
        assert PG.page_state('gnss', st.project, win)['status'] == 'running'
        st.undo.undo()
        assert pg.result is held and not pg.stale and not pg.badge_shown()
        # … and it can be abandoned: what it returns later is not shown
        st.set_cam(cam.uid, x=cam.x + 0.10)
        assert pg.busy and pg.cancel() and not pg.busy and pg.result is held and pg.badge_shown()
        gate.set()
        wait(app, lambda: not win.jobman.of(pg), 120)
        pump(app, 0.2)
        assert pg.result is held and pg.stale
        monkeypatch.setattr(G, 'run', real)
        st.undo.undo()                                            # back to the design of what is held
        assert pg.result is held and not pg.stale and not pg.badge_shown()
        st.undo.undo()                                            # the camera where it was: worked out again
        assert wait(app, lambda: not pg.busy and not pg.stale, 180) and not pg.badge_shown()
        assert small_window_ok(app, win, pg)
        # the sensors undone away: nothing is held any more, no mark
        st.undo.undo()
        assert pg.result is None and pg.stack.currentIndex() == 1 and pg.status.text() == EMPTY
        assert not pg.badge_shown() and not pg.stale and not pg.b_export.isEnabled()
        st.undo.redo()
        assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 180)
        # another project: the result goes with the old one
        st.set_project(samples.tigor_sample_project())
        assert pg.result is None and pg.sel_uid is None and pg.stack.currentIndex() == 1 and not pg.badge_shown()
    finally:
        win.set_page('viewports')
        settle(app, win)


_GNSS_GL = r"""
import json, os, sys
os.environ['PYOPENGL_PLATFORM'] = 'egl'
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, sys.argv[1])
from gl_harness import egl_context
try:
    egl_context()
except Exception as e:
    print(json.dumps({'skip': str(e)}))
    raise SystemExit(0)
import numpy as np
from PyQt6.QtGui import QGuiApplication
app = QGuiApplication([])
from vantage.ui.render_gl import Frame, GLRenderer, Style
from vantage.ui.viewport3d import OrbitCam, PointDraw, TriDraw
r = GLRenderer()
if not r.init():
    print(json.dumps({'skip': 'no shader renderer: ' + str(r.error)[:200]}))
    raise SystemExit(0)
W, H = 320, 200
cam = OrbitCam()
cam.target, cam.dist, cam.az, cam.el = np.array([0.0, 0.0, 0.5]), 6.0, 0.0, 0.0
style = Style(shadows=False, ao=False, ground_plane=False)

def shot(**kw):
    return r.render_offscreen(Frame(cam.view(), cam.proj(W / H), W, H, target=cam.target.copy(), clear=(0, 0, 0, 0),
                                    style=style, **kw)).astype(float)
# a see-through wall facing the camera, in a sky dome's open-sky colour
quad = np.array([[[0, -1, 0], [0, 1, 0], [0, 1, 1]], [[0, -1, 0], [0, 1, 1], [0, -1, 1]]], np.float32)
col = np.tile(np.array([0.55, 0.78, 0.95, 0.5], np.float32), (2, 1))
out = {}
for name, plain in (('shaded', False), ('plain', True)):
    img = shot(tris=[TriDraw(quad, col, plain=plain)])
    px = img[H // 2 - 4:H // 2 + 4, W // 2 - 4:W // 2 + 4].reshape(-1, 4).mean(0)
    out[name] = [float(v) for v in px[:3] / max(px[3], 1.0)] + [float(px[3] / 255.0)]      # un-premultiplied, alpha
# lidar-sized point sprites, well apart: how much of each disc is drawn
pts = np.array([[0.0, y, z] for y in np.linspace(-1.5, 1.5, 7) for z in np.linspace(0.1, 0.9, 5)], np.float32)
for size in (2.5, 9.0):
    c = np.tile(np.array([0.1, 0.9, 0.2, 1.0], np.float32), (len(pts), 1))
    img = shot(points=[PointDraw(pts, c, size=size)])
    out[f'ink_{size:g}'] = float(img[..., 3].sum() / 255.0 / len(pts))        # pixels of full colour per point
    out[f'excess_{size:g}'] = float((img[..., :3] - img[..., 3:4]).max())     # premultiplied: never above 0
print(json.dumps(out))
"""


@pytest.mark.subprocess
def test_gnss_sky_domes_and_lidar_points_show_in_the_off_screen_render(tmp_path):
    """The recordings' full-frame views and render_view draw the scene with the shader renderer off screen. There a
    sky dome's cells were dimmed by the view's see-through shading until the open sky could not be told from a dark
    floor, and a 2.5 px lidar point faded from its centre outwards into a dot of about a pixel."""
    import json
    import math
    import subprocess
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    script = tmp_path / 'gnss_gl.py'
    script.write_text(_GNSS_GL)
    env = dict(os.environ)
    mesa = '/usr/share/glvnd/egl_vendor.d/50_mesa.json'
    if os.path.exists(mesa):                         # the software rasteriser where there is one: no GPU is touched
        env.update(__EGL_VENDOR_LIBRARY_FILENAMES=mesa, LIBGL_ALWAYS_SOFTWARE='1')
    r = subprocess.run([sys.executable, str(script), here], capture_output=True, text=True, timeout=600, env=env,
                       cwd=os.path.dirname(here))
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith('{')]
    assert lines, r.stderr[-2000:]
    doc = json.loads(lines[-1])
    if 'skip' in doc:
        pytest.skip(f'no headless OpenGL: {doc["skip"]}')
    # a plain draw comes out in its own colour; the same triangles shaded are clearly darker
    assert doc['plain'][:3] == pytest.approx((0.55, 0.78, 0.95), abs=0.02)
    assert doc['plain'][3] == pytest.approx(0.5, abs=0.02)
    assert all(s < 0.9 * p for s, p in zip(doc['shaded'][:3], doc['plain'][:3]))
    # a point is a disc of its stated size in full colour, with a soft rim: its ink is the disc's area
    for size in (2.5, 9.0):
        area = math.pi * (size / 2) ** 2
        assert 0.8 * area <= doc[f'ink_{size:g}'] <= 1.25 * area, (size, doc)
        assert doc[f'excess_{size:g}'] <= 1.0


def test_gnss_sky_domes_are_drawn_in_their_own_colours(app, win):
    from vantage.ui import overlays3d as O3
    from vantage.ui import sensorview as SV
    from vantage.ui.viewport3d import TriDraw
    assert TriDraw(None, None).plain is False                    # every other draw is shaded as before
    st = win.store
    SV.add_sensor(win.ctx, 'gnss')
    win.ctx.set_overlay('gnsssky', True)
    try:
        ctl = O3.controller(win.ctx)
        vp = win.viewarea.active.vp3d
        sc = vp.provider
        sc.tris_extra(vp)
        assert wait(app, lambda: not ctl.busy() and ctl.fresh_skies(), 120)
        for gl in (True, False):
            domes, rings = ctl.dome_draws(gl)
            assert len(domes) == 1 and rings and domes[0].plain and (domes[0].colors[:, 3] < 0.99).all()
        assert any(t is ctl.dome_draws(False)[0][0] for t in sc.tris_extra(vp))
        vp.grab()                                                # the software renderer draws them as given
    finally:
        win.ctx.set_overlay('gnsssky', False)
        st.undo.undo()
        settle(app, win)


# ============================================================================================ live rig
def test_rig_planned_view_is_a_job_and_the_tiles_scroll(app, win):
    from vantage.ui.jobs import DROPPED
    from vantage.ui.workspaces.rig_ws import RigPage
    st = win.store
    win.set_page('rig')
    pg = win.page('rig')
    try:
        assert isinstance(pg, RigPage) and not isinstance(pg, PageBase)          # a live tool, not a study
        assert pg.honest_size and pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored
        assert pg.sizeHint().width() <= 960 and pg.jobs is win.jobman
        split = pg.layout().itemAt(0).widget()
        centre = split.widget(1)
        assert isinstance(centre, QScrollArea) and centre.widgetResizable()
        assert pg.status.parent().parent() is split.widget(0)                    # the footer is not scrolled away
        assert split.widget(0).findChild(QScrollArea).widget().isAncestorOf(pg.mode_seg)
        # a camera's planned view is worked out as a quiet job of the window's job manager
        wait(app, lambda: not pg._drift_busy, 60)
        pg.views.clear()
        pg._drift_step()
        assert pg._drift_busy
        job = next(j for j in win.jobman.of(pg))
        assert not job.visible and job not in win.jobman.shown() and job.generation == st.generation
        assert wait(app, lambda: not pg._drift_busy and pg.views, 120)
        tag = next(iter(pg.views))
        assert pg.views[tag].key and not win.jobman.of(pg)
        # a small window: the tiles keep their size and the pane scrolls
        was = win.size()
        win.resize(1024, 600)
        pump(app, 0.2)
        assert all(t.width() >= 200 and t.height() >= 150 for t in pg.tiles.values() if t.isVisibleTo(pg))
        assert not pg.b_start.geometry().intersects(pg.b_save.geometry())
        assert pg.rect().contains(QRect(pg.b_start.mapTo(pg, QPoint(0, 0)), pg.b_start.size()))   # Start is in view
        win.resize(was)
        # another project while a view is being worked out: its job is dropped, the page is free at once
        pg.views.clear()
        pg._drift_step()
        assert pg._drift_busy
        job = next(j for j in win.jobman.of(pg))
        st.set_project(samples.tigor_sample_project())
        assert not pg._drift_busy and pg.views == {}
        assert wait(app, lambda: not job.active, 120)
        pump(app, 0.1)
        assert job.status == DROPPED and pg.views == {}
        pg._drift_step()                                         # … and the new project's views come as before
        assert wait(app, lambda: not pg._drift_busy and pg.views, 120)
    finally:
        win.set_page('viewports')
        settle(app, win)
