"""Round 18, wave 2, pages E: the largest pages moved onto the page base (ui.pagebase) or, where a page is several
tools in one, onto the window's job manager, the Section enum and scrolling panes.

Calibration observability, the clock tree, critical targets, the installation check, log replay, the CARLA page and
experiments: each keeps its names and figures; a result of another design is marked, a replaced project drops it, a
run can be cancelled and a small window scrolls. Every test here builds a page or the window: gui, and slow where its
own call is. Nothing here starts CARLA, SUMO or a download."""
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
from vantage.ui.pagebase import PageBase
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


def small_window_ok(app, win, pg, size=(1024, 600), extra=()) -> bool:
    """In a small window the side panel's footer buttons stay inside the panel and do not overlap."""
    was = win.size()
    win.resize(*size)
    pump(app, 0.2)
    try:
        foot = [b for b in (pg.b_run, pg.b_cancel, pg.b_export) + tuple(extra) if b.isVisibleTo(pg)]
        rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in foot]
        apart = all(not a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])
        return apart and pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored
    finally:
        win.resize(was)
        pump(app, 0.1)


# ==== tests (below this line: only page tests and page-specific helpers, named test_<page>_… / _<page>_…)


# ============================================================================================ calibration observability
@pytest.mark.slow
def test_observability_is_built_on_the_base(app, win, tmp_path):
    from vantage.core import observability as OB
    from vantage.ui.workspaces.observability_ws import ObservabilityPage
    st, an = win.store, win.ctx.analysis
    win.set_page('observability')
    pg = win.page('observability')
    assert isinstance(pg, ObservabilityPage) and isinstance(pg, PageBase)
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 180)
    first = pg.result
    assert not pg.badge_shown() and 'cameras within the requirement' in pg.status.text()
    assert pg.cams.rowCount() == len(first.cameras) == 6 and pg.plan.res is first and pg.b_verify.isEnabled()
    assert scrolls(pg) and small_window_ok(app, win, pg, extra=(pg.b_verify, pg.b_defaults))
    assert pg.cams.height() >= pg.cams.minimumHeight() > 0          # the pane scrolls, the table is not squeezed
    # the side panel is as wide as its settings: no field is cut off on the right
    for f in pg.fields.values():
        assert f.mapTo(pg.side, QPoint(f.width(), 0)).x() <= pg.side.width()
    # a camera edit marks what is shown; undo back to that design clears the mark without a run
    pg.timer.setInterval(600000)                    # hold its own re-run back: look at the page in between
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.result is first and pg.stale and pg.badge_shown() and pg.badge.text.text().startswith('For ')
    assert PG.page_state('observability', st.project, win)['status'] == 'stale'
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    # a variant switch marks it too (the result is of the other variant)
    other = next(v for v in st.project.variants if v.uid != st.project.active_uid)
    back = st.project.active_uid
    win.switch_variant(other.uid)
    assert pg.stale and pg.badge_shown() and first.variant_uid == back
    st.undo.undo()
    assert st.project.active_uid == back and not pg.stale and not pg.badge_shown()
    # its own setting is its own section: heard as the study, no coverage analysis for it
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    pg.fields['pixel_sigma'].set_value(0.6)
    pg.fields['pixel_sigma'].committed.emit(0.6)
    st.changed.disconnect(heard.append)
    assert heard == [{study('observability')}] and OB.settings_of(st.project).pixel_sigma == 0.6
    assert pg.stale and pg.badge_shown()
    settle(app, win)
    assert an.runs == runs
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown() and pg.fields['pixel_sigma'].value() == pytest.approx(0.3)
    # Run by hand: a job of the window with Cancel; cancelled, the result it had stays and is still current
    pg.b_run.click()
    assert pg.busy and 'observability' in win._jobs and not pg.b_run.isEnabled() and pg.b_cancel.isVisibleTo(pg)
    assert not pg.b_verify.isEnabled()
    assert PG.page_state('observability', st.project, win)['status'] == 'running'
    assert pg.cancel() and not pg.busy and pg.status.text() == 'Cancelled' and pg.b_run.isEnabled()
    pump(app, 0.3)
    assert pg.result is first and not pg.stale and pg.plan.res is first
    state = PG.page_state('observability', st.project, win)
    assert state['status'] == 'done' and state['has_result'] and not state['stale'] and not state['running']
    assert state['run'] == {'button': 'b_run', 'text': 'Run'}
    names = sorted(os.path.basename(p) for p in pg.export(str(tmp_path)))
    assert 'observability.json' in names and 'observability.csv' in names
    pg.timer.setInterval(pg.auto_delay_ms)
    win.set_page('viewports')
    settle(app, win)


@pytest.mark.slow
def test_observability_check_is_dropped_with_the_project(app, store, monkeypatch):
    """The Monte Carlo check is a job of the project it was started on: Cancel stops it, and when another project is
    opened while it runs neither its figures nor its message reach the page."""
    import threading
    from vantage.core import observability as OB
    from vantage.ui.workspaces.observability_ws import JOB_MC, ObservabilityPage
    gate, seen = threading.Event(), []

    def slow_mc(res, trials=None, progress=None, cancel=None, **kw):
        seen.append(trials)
        while not gate.wait(0.01):
            if cancel is not None and cancel():
                return None
        return {'agree': True, 'trials': trials, 'seconds': 0.0}
    monkeypatch.setattr(OB, 'monte_carlo', slow_mc)
    said = []
    ctx = _ctx(store)
    ctx.msg = lambda t, ms=0: said.append(t)
    pg = ObservabilityPage(ctx)
    pg.resize(1024, 600)
    pg.show()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 180)
    pg.timer.setInterval(600000)
    # cancelled from the page
    assert pg.verify(trials=3) and pg.mc_busy and pg.jobs.by_kind(JOB_MC) is not None
    assert pg.b_cancel.isVisibleTo(pg) and not pg.b_verify.isEnabled() and not pg.verify(trials=3)
    assert pg.cancel()
    assert wait(app, lambda: not pg.mc_busy, 20) and pg.status.text() == 'Monte Carlo cancelled'
    assert not pg.b_cancel.isVisibleTo(pg) and pg.b_verify.isEnabled()
    # another project while it runs: the check's answer is dropped
    assert pg.verify(trials=4) and pg.mc_busy
    assert wait(app, lambda: seen == [3, 4], 20)
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.mc_busy and not pg.stale and not pg.badge_shown()
    assert pg.cams.rowCount() == 0 and pg.export() == [] and not pg.b_verify.isEnabled()
    gate.set()
    assert wait(app, lambda: pg.jobs.by_kind(JOB_MC) is None, 20)
    pump(app, 0.2)
    assert pg.result is None and not any('Monte Carlo' in t for t in said) and 'Monte Carlo' not in pg.status.text()
    pg.shutdown()
    pg.deleteLater()
    _delete_now(app)


# ============================================================================================ clock tree
@pytest.mark.slow
def test_clock_tree_is_built_on_the_base(app, win, tmp_path):
    from vantage.core import clock_tree as CT
    from vantage.ui.workspaces.clock_tree_ws import ClockTreePage
    st, an = win.store, win.ctx.analysis
    st.edit_study('clock_tree', lambda p: setattr(p.analysis, 'clock_tree', {'runs': 12}), 'fewer runs')
    win.set_page('clock_tree')
    pg = win.page('clock_tree')
    assert isinstance(pg, ClockTreePage) and isinstance(pg, PageBase)
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 120)
    first = pg.result
    assert pg.res is first and first.settings.runs == 12 and not pg.badge_shown()
    assert '12 runs' in pg.status.text() and pg.nodes.rowCount() == len(first.topology.nodes)
    assert scrolls(pg) and small_window_ok(app, win, pg)
    # the tree keeps room for every level: in a small window the pane scrolls and no node is cut off
    win.resize(1024, 600)
    pump(app, 0.3)
    pg.tree.grab()
    assert pg.tree.height() >= pg.tree.minimumHeight() >= 16 + 6 * 42
    assert max(b.bottom() for b in pg.tree.boxes.values()) <= pg.tree.height()
    assert pg.head.height() >= pg.head.heightForWidth(pg.head.width())
    win.resize(1366, 768)
    pump(app, 0.2)
    # the sample has no lidar: the chart says so instead of asking for a run that has been done
    assert first.topology.lidar == '' and pg.dist.rows == [] and 'No reference lidar' in pg.dist.empty
    pg.dist_mode.changed.emit('true')
    assert pg.dist.rows and pg.dist.subtitle == 'against true time'
    pg.dist_mode.changed.emit('lidar')
    # a camera edit marks what is shown (the tree follows at once); undo back to that design clears the mark
    pg.timer.setInterval(600000)                    # hold its own re-run back: look at the page in between
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, port=0)
    assert pg.result is first and pg.stale and pg.badge_shown() and pg.badge.text.text().startswith('For ')
    assert any('has no GMSL port' in n for n in pg.topo.notes)
    assert PG.page_state('clock_tree', st.project, win)['status'] == 'stale'
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown() and not any('has no GMSL port' in n for n in pg.topo.notes)
    assert PG.page_state('clock_tree', st.project, win)['status'] == 'done'
    # an edit the study does not read (the ROI) leaves it current
    st.edit('roi', lambda p: setattr(p.roi, 'distance', p.roi.distance + 0.5), 'ROI')
    assert not pg.stale and not pg.badge_shown()
    st.undo.undo()
    # its own setting is its own section: heard as the study, no coverage analysis for it
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    assert pg.set_option('yaw_rate_dps', 10.0)
    st.changed.disconnect(heard.append)
    assert heard == [{study('clock_tree')}] and CT.settings_of(st.project).yaw_rate_dps == 10.0
    assert pg.stale and pg.badge_shown() and pg.fields['yaw_rate_dps'].value() == pytest.approx(10.0)
    settle(app, win)
    assert an.runs == runs
    st.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    # Run by hand, cancelled: the result it had stays and is still current
    pg.b_run.click()
    assert pg.busy and pg.b_cancel.isVisibleTo(pg)
    assert pg.cancel() and not pg.busy and pg.status.text() == 'Cancelled'
    pump(app, 0.3)
    assert pg.result is first and not pg.stale
    names = [os.path.basename(p) for p in pg.export(str(tmp_path))]
    assert names[:2] == ['clock_tree.json', 'clock_tree_sensors.csv']
    pg.timer.setInterval(pg.auto_delay_ms)
    st.undo.undo()                                  # the fewer runs
    win.set_page('viewports')
    settle(app, win)


@pytest.mark.slow
def test_clock_tree_shows_the_platforms_boards_and_goes_with_the_project(app, store):
    """The page takes the deserializers from the project's compute platform: four boards on a 4 × 4 platform. Another
    project drops the result."""
    from vantage.core import platforms as PF
    from vantage.ui.workspaces.clock_tree_ws import ClockTreePage
    store.edit('analysis', lambda p: setattr(p.analysis, 'clock_tree', {'runs': 6, 'duration_s': 20.0}), 'short')
    pg = ClockTreePage(_ctx(store))
    pg.resize(1024, 600)
    pg.show()
    assert pg.wait(120) and pg.res is not None
    assert [n.label for n in pg.topo.nodes if n.kind == 'deser'] == ['Deserializer A', 'Deserializer B']
    pg.timer.setInterval(600000)

    def four(p):
        PF.set_platform(p, 'jetson_agx_orin_gmsl2_4x4')
        for c, port in zip(p.variant.cameras, (1, 5, 9, 13, 14, 2)):
            c.port = port
    store.edit(['ecu', 'variant'], four, 'A 4 × 4 platform')
    assert pg.stale and pg.badge_shown()
    assert [n.label for n in pg.topo.nodes if n.kind == 'deser'] == [f'Deserializer {d}' for d in 'ABCD']
    labels = [pg.nodes.item(r, 0).text().strip() for r in range(pg.nodes.rowCount())]
    assert [t for t in labels if t.startswith('Deserializer')] == [f'Deserializer {d}' for d in 'ABCD']
    assert pg.add_event('fsync_missed') and pg.settings.events[-1]['node'] == 'deser:A'
    assert {'deser:A', 'deser:B', 'deser:C', 'deser:D'} <= {nid for nid, _ in pg._event_nodes('fsync_missed')}
    pg.run()
    assert pg.wait(120) and not pg.stale and not pg.badge_shown()
    assert [n.id for n in pg.res.topology.nodes if n.kind == 'deser'] == ['deser:A', 'deser:B', 'deser:C', 'deser:D']
    pg.tree.grab()
    assert {'deser:A', 'deser:B', 'deser:C', 'deser:D'} <= set(pg.tree.boxes)
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and pg.res is None and not pg.stale and not pg.badge_shown()
    assert not pg.b_export.isEnabled() and pg.export() == []
    assert [n.label for n in pg.topo.nodes if n.kind == 'deser'] == ['Deserializer A', 'Deserializer B']
    pg.shutdown()
    pg.deleteLater()
    _delete_now(app)


# ============================================================================================ critical targets
def _critical_ready(app, win):
    win.set_page('critical')
    pg = win.page('critical')
    ctl = win.ctx.critical
    if not ctl.settings.targets:
        ctl.add('Child 2 m ahead')
    assert wait(app, lambda: ctl.result is not None and not ctl.busy and not ctl.stale, 120)
    pump(app, 0.2)
    return pg, ctl


@pytest.mark.slow
def test_critical_runs_as_jobs_keyed_by_the_design(app, win, tmp_path):
    """The controller's runs are jobs of the window's manager and its result is kept with the design key: a camera
    edit marks it and undo makes it current again without a run; a target edit is the study's own section."""
    from vantage.ui.workspaces import critical_ws as CW
    st, an = win.store, win.ctx.analysis
    pg, ctl = _critical_ready(app, win)
    first = ctl.result
    assert ctl.jobs is win.jobman and not hasattr(CW, '_Sig') and ctl._for == ctl.key()
    assert isinstance(pg.split.widget(1), QScrollArea) and isinstance(pg.split.widget(2), QScrollArea)
    assert 'resolved' in pg.status.text() and 'stale' not in pg.status.text()
    assert PG.page_state('critical', st.project, win)['status'] == 'done'
    ctl.timer.setInterval(600000)                   # hold the controller's own re-run back
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert ctl.result is first and ctl.stale is True and 'stale' in pg.status.text()
    assert PG.page_state('critical', st.project, win)['status'] == 'stale'
    st.undo.undo()
    assert ctl.stale is False and 'stale' not in pg.status.text() and ctl.result is first
    assert PG.page_state('critical', st.project, win)['status'] == 'done'
    # an edit the study does not read leaves it current
    st.edit('roi', lambda p: setattr(p.roi, 'distance', p.roi.distance + 0.5), 'ROI')
    assert ctl.stale is False
    st.undo.undo()
    # a target edit is heard as the study's own section and does not run the coverage analysis again
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    uid = ctl.settings.targets[0]['uid']
    assert ctl.update(uid, 'taller', height=1.4)
    st.changed.disconnect(heard.append)
    assert heard == [{study('critical')}] and ctl.settings.target(uid)['height'] == 1.4 and ctl.stale is True
    settle(app, win)
    assert an.runs == runs
    st.undo.undo()
    assert ctl.stale is False and ctl.settings.target(uid)['height'] != 1.4
    # Run by hand is the window's job 'critical' and can be cancelled there: the result it had stays
    pg.b_run.click()
    assert ctl.busy and 'critical' in win._jobs and not pg.b_run.isEnabled()
    assert PG.page_state('critical', st.project, win)['status'] == 'running'
    win._jobs.get('critical')['cancel'].set()
    assert wait(app, lambda: not ctl.busy and 'critical' not in win._jobs, 60)
    assert ctl.result is not None and not ctl.stale and pg.b_run.isEnabled()
    names = [os.path.basename(p) for p in pg.export(str(tmp_path))]
    assert 'critical_targets.json' in names
    ctl.timer.setInterval(400)


@pytest.mark.slow
def test_critical_footer_stays_in_view_and_a_new_project_drops_the_result(app, win):
    pg, ctl = _critical_ready(app, win)
    # a small window: the settings scroll, the status and the buttons stay where they are, unclipped
    was = win.size()
    win.resize(1024, 600)
    pump(app, 0.3)
    try:
        assert not any(isinstance(w, QScrollArea) and w.widget() is not None and w.widget().isAncestorOf(pg.b_run)
                       for w in pg.findChildren(QScrollArea))
        for b in (pg.b_run, pg.b_export, pg.b_carla):
            r = QRect(b.mapTo(pg, QPoint(0, 0)), b.size())
            assert pg.rect().contains(r) and r.right() <= pg.side.width()
        rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in (pg.b_carla, pg.b_export, pg.b_run)]
        assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])
        assert pg.side_scroll.verticalScrollBar().maximum() > 0          # the settings are what scrolls
        assert pg.looks.height() >= pg.looks.minimumHeight() > 0
    finally:
        win.resize(was)
        pump(app, 0.1)
    # a run in progress when another project is opened: nothing of it arrives
    ctl.timer.setInterval(600000)
    gen = ctl._gen
    assert ctl.run() and ctl.busy
    project = samples.tigor_sample_project()
    win.store.set_project(project)
    assert ctl.result is None and not ctl.busy and not ctl.stale and ctl._gen > gen and ctl.sel == ''
    assert wait(app, lambda: 'critical' not in win._jobs, 60)
    pump(app, 0.3)
    assert ctl.result is None and not ctl.busy and pg.status.text().startswith('Add a critical target')
    assert not pg.b_export.isEnabled() and pg.export() == []
    ctl.timer.setInterval(400)
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ installation check
@pytest.mark.slow
def test_install_check_is_a_job_that_can_be_cancelled_and_goes_with_the_project(app, win):
    """A capture or a check is a job of the window's manager: listed, cancellable from the page, and bound to the
    project. Before round 18 a check that ended after another project was opened wrote its poses into the new one."""
    from vantage.ui.workspaces import install_ws as IW
    st = win.store
    win.set_page('install')
    pg = win.page('install')
    assert pg.jobs is win.jobman and not hasattr(IW, '_Signals') and not hasattr(pg, 'sig')
    assert isinstance(pg.split.widget(1), QScrollArea) and isinstance(pg.split.widget(2), QScrollArea)
    # at 1366 × 768 Pick corners and Clear picks are in the captures pane without scrolling its header row
    pump(app, 0.3)
    pane = pg.split.widget(1)
    for b in (pg.b_pick, pg.b_clear_picks):
        assert pane.x() <= b.mapTo(pg, QPoint(0, 0)).x() and b.mapTo(pg, QPoint(b.width(), 0)).x() <= pane.x() + \
            pane.width()
    # a small window: the settings scroll; the status, Capture and Run check stay in view and apart
    was = win.size()
    win.resize(1024, 600)
    pump(app, 0.3)
    try:
        rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in (pg.b_capture, pg.b_run)]
        assert all(pg.rect().contains(r) and r.right() <= pg.side.width() for r in rects)
        assert not rects[0].intersects(rects[1]) and pg.side_scroll.verticalScrollBar().maximum() > 0
        assert not pg.side_scroll.widget().isAncestorOf(pg.b_run)
        assert pg.table.height() >= pg.table.minimumHeight() > 0
        assert pg.split.widget(1).width() >= 350
    finally:
        win.resize(was)
        pump(app, 0.1)
    # capture: a job of kind 'install_check' with Cancel; cancelled, nothing of it is taken
    assert not pg.b_cancel.isVisibleTo(pg) and not pg.cancel()
    pg.run(check=False)
    assert pg.busy and IW.JOB in win._jobs and pg.b_cancel.isVisibleTo(pg) and not pg.b_run.isEnabled()
    assert pg.cancel() and not pg.busy and pg.status.text() == 'Cancelled' and pg.b_run.isEnabled()
    assert wait(app, lambda: IW.JOB not in win._jobs, 60)
    pump(app, 0.2)
    assert pg.images == {} and pg.results == {} and not pg.b_cancel.isVisibleTo(pg)
    # a check runs to its end as the same kind of job
    pg.run(check=True)
    assert wait(app, lambda: not pg.busy, 180) and IW.JOB not in win._jobs
    assert len(pg.results) == len(st.variant.cameras) and pg.status.text().startswith('Checked')
    assert pg.results_variant == st.project.active_uid and pg.b_report.isEnabled()
    # a check still running when another project is opened: its poses do not land in the new project's page
    pg.run(check=True)
    assert pg.busy
    st.set_project(samples.tigor_sample_project())
    assert not pg.busy and pg.results == {} and pg.images == {} and pg.status.text() == 'Not run yet'
    assert wait(app, lambda: IW.JOB not in win._jobs, 180)
    pump(app, 0.3)
    assert pg.results == {} and pg.images == {} and pg.joint is None and not pg.b_report.isEnabled()
    assert pg.status.text() == 'Not run yet' and pg.b_run.isEnabled()
    assert not any(e.kind == 'install' for e in st.project.log)        # nor into its design log
    win.set_page('viewports')
    settle(app, win)


def test_install_sections_are_the_enum(app, win):
    """The page hears the store's sections by the Section enum: a variant switch drops poses measured for the other
    variant, a stream edit reaches the live source's spec."""
    from vantage.ui.store import Section
    win.set_page('install')
    pg = win.page('install')
    st = win.store
    cam = st.variant.cameras[0]
    pg.results = {cam.uid: object()}
    pg.results_variant = 'another-variant'
    pg._on_store_changed({Section.VARIANTS})
    assert pg.results == {}
    spec = pg.sources[cam.uid]['spec']
    st.edit('streams', lambda p: p.streams.__setitem__(cam.tag, 'v4l2:/dev/video9'), 'stream')
    assert pg.sources[cam.uid]['spec'] == 'v4l2:/dev/video9' != spec
    st.undo.undo()
    assert pg.sources[cam.uid]['spec'] == spec
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ log replay
def _splat_page(app, win, monkeypatch):
    from vantage.core import splat_reproject as SP
    monkeypatch.setattr(SP, 'torch_missing', lambda: '')        # the jobs here are stand-ins: no PyTorch is touched
    win.set_page('splat')
    pg = win.page('splat')
    pump(app, 0.1)
    return pg


def test_splat_result_is_keyed_by_the_rigs_and_settings(app, win, monkeypatch):
    """An A/B result is of the rigs and the settings (store.design_key): a camera edit marks it (before round 18
    only a setting did), undo back clears the mark, and a setting is the study's own section."""
    from vantage.core import splat_reproject as SP
    from vantage.ui.workspaces import splat_ws as SW
    pg = _splat_page(app, win, monkeypatch)
    st, an = win.store, win.ctx.analysis
    assert pg.jobs is win.jobman and not hasattr(SW, '_Sig') and not hasattr(pg, 'sig')
    assert isinstance(pg.split.widget(1), QScrollArea) and not pg.side_scroll.widget().isAncestorOf(pg.b_run)
    monkeypatch.setattr(pg, '_show', lambda: None)              # no real result to draw
    pg.result, pg._for = SimpleNamespace(seconds=1.0), pg._key()
    pg.refresh()
    assert not pg.stale and 'Run again' not in pg.status.text()
    assert PG.page_state('splat', st.project, win)['stale'] is False
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.stale and 'The rigs or the settings changed since the run' in pg.status.text()
    assert PG.page_state('splat', st.project, win)['stale'] is True
    st.undo.undo()
    assert not pg.stale and 'Run again' not in pg.status.text()
    st.edit('roi', lambda p: setattr(p.roi, 'distance', p.roi.distance + 0.5), 'ROI')    # not read by the study
    assert not pg.stale
    st.undo.undo()
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    assert pg._set('instants 3', eval_instants=3)
    assert pg._rd_set('error budget 9', error_budget=9.0)
    assert pg.nr_set('walkers rigid', walkers='rigid')
    st.changed.disconnect(heard.append)
    assert heard == [{study('splat')}, {study('redrive')}, {study('neural_replay')}]
    assert SP.settings_of(st.project).eval_instants == 3 and pg.stale
    settle(app, win)
    assert an.runs == runs                                      # none of them is a coverage setting
    for _ in heard:
        st.undo.undo()
    assert not pg.stale and SP.settings_of(st.project).eval_instants != 3
    pg.result, pg._for = None, None
    monkeypatch.undo()
    pg.refresh()
    win.set_page('viewports')
    settle(app, win)


def test_splat_jobs_go_with_the_project_and_the_nudge_is_a_job(app, win, monkeypatch):
    import threading
    import numpy as np
    from vantage.core import redrive as RD
    from vantage.ui.workspaces import splat_ws as SW
    pg = _splat_page(app, win, monkeypatch)
    st = win.store
    gate = threading.Event()

    def work(progress, cancel):
        progress(0.5, 'half')
        while not gate.wait(0.01):
            if cancel():
                return None
        return {'out_dir': 'somewhere'}
    # a job whose result is of the project (the scene) is bound to it: another project stops and drops it
    pg._begin('build', 'Building the scene…')
    assert pg._start('build', 'Log replay · scene', work)
    pg.refresh()
    job = win.jobman.by_kind(SW.JOB)
    assert pg.busy == 'build' and job is not None and job.generation is not None and pg.b_cancel.isVisibleTo(pg)
    assert PG.page_state('splat', st.project, win)['running']
    assert wait(app, lambda: pg.bar.value() == 500, 20)         # the page's own bar follows the job
    st.set_project(samples.tigor_sample_project())
    assert pg.busy == '' and job.cancelled and pg.scene is None
    assert wait(app, lambda: SW.JOB not in win._jobs, 20)
    pump(app, 0.2)
    assert pg.scene is None and pg.status.text().startswith('Open a recorded drive')
    # a re-shot export is not of the project: it is not bound, Cancel stops it
    pg._begin('reshoot', 'Re-shooting the drive…')
    assert pg._start('reshoot', 'Log replay · re-shot drive', work)
    job = win.jobman.by_kind(SW.JOB)
    assert job is not None and job.generation is None
    pg.cancel()
    assert wait(app, lambda: pg.busy == '' and SW.JOB not in win._jobs, 20) and pg.status.text() == 'Cancelled'
    assert pg.rd_export is None
    # the nudge view: one job at a time, the newest request replaces those that have not started
    gate.clear()
    calls = []

    def fake_view(project, variant, cam, prepared, t, st_, scale=1.0, engine=None):
        calls.append(t)
        gate.wait(20)
        return {'rgb': np.zeros((4, 6, 3), np.uint8), 'expected': np.zeros((4, 6)), 'within_share': 1.0,
                'seconds': 0.0, 'size': (6, 4)}
    monkeypatch.setattr(RD, 'nudge_view', fake_view)
    cam = st.variant.cameras[0]
    pg.rd_prepared = {'stand-in': True}

    def ask(t):
        pg._nudge_req = (st.project, st.variant, cam, t, pg.rd_settings, 1.0, pg._nudge_gen)
        if not pg._nudge_running:
            pg._nudge_next()
    ask(1.0)
    assert pg._nudge_running and pg._nudge_job is not None and pg._nudge_job in win.jobman.jobs
    assert not pg._nudge_job.visible and pg._nudge_job.generation is not None
    ask(2.0)
    ask(3.0)
    assert wait(app, lambda: calls == [1.0], 20)
    gate.set()
    assert wait(app, lambda: not pg._nudge_running, 20) and calls == [1.0, 3.0]
    assert pg.nudge_out['t'] == 3.0 and pg.nudge_view.img is not None and cam.tag in pg.nudge_label.text()
    # another project while one renders: nothing of it is shown and the page is ready for the next
    gate.clear()
    pg.rd_prepared = {'stand-in': True}
    ask(4.0)
    assert wait(app, lambda: calls[-1] == 4.0, 20)
    st.set_project(samples.tigor_sample_project())
    assert not pg._nudge_running and pg._nudge_job is None and pg.nudge_out is None
    gate.set()
    pump(app, 0.4)
    assert pg.nudge_out is None and not pg._nudge_running
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ CARLA simulator
def _sim_page(app, win, monkeypatch):
    """The CARLA page with every way out of the process closed: no port is probed, CARLA's Python is never run, no
    server is started and the drive's work is a stand-in. (The user's own CARLA is on ports 2000-2010 and 8100.)"""
    from vantage.sim import server as SV
    calls = {'port_open': 0, 'check_client': 0}

    def port_open(*a, **k):
        calls['port_open'] += 1
        return True                                  # "a server answers": run() goes on to the stand-in work

    def check_client(py):
        calls['check_client'] += 1
        return {'ok': True, 'text': 'stand-in: CARLA\'s Python was not run'}
    monkeypatch.setattr(SV, 'port_open', port_open)
    monkeypatch.setattr(SV, 'check_client', check_client)
    monkeypatch.setattr(SV, 'check_sumo', lambda py, refresh=False: {'ok': False, 'text': 'stand-in', 'install': ''})

    def no_server(*a, **k):
        raise AssertionError('a test must never start a CARLA server')
    monkeypatch.setattr(SV.Server, 'start', no_server)
    win.store.edit_study('sim', lambda p: setattr(p.analysis, 'sim', {'port': 2300, 'tm_port': 8300}), 'test ports')
    win.set_page('sim')
    pg = win.page('sim')
    pump(app, 0.2)
    return pg, calls


@pytest.mark.slow
def test_sim_drive_is_not_taken_by_a_project_opened_while_it_ran(app, win, tmp_path, monkeypatch):
    """The CARLA drive is a job that is not bound to the project (a recording on disk; the bridge must tidy CARLA
    up). Before round 18 its on_done was not guarded: a drive that ended after another project had been opened became
    that project's run. Now the page keeps CARLA marked as in use, and takes nothing of the drive when it ends."""
    import sys
    import threading
    from vantage.ui.workspaces import sim_ws as SW
    pg, calls = _sim_page(app, win, monkeypatch)
    st, an = win.store, win.ctx.analysis
    assert pg.jobs is win.jobman and not hasattr(SW, '_Sig') and not hasattr(pg, 'sig')
    assert wait(app, lambda: pg.rig is not None, 120)            # the plan came in as a job
    # the checks of CARLA's Python are jobs too (a stand-in here)
    pg.python = sys.executable
    pg.check_client()
    assert wait(app, lambda: calls['check_client'] >= 1 and pg._check is not None and pg._check.get('ok'), 20)
    # a simulation setting is the study's own section: no coverage analysis for it
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    assert pg._set('duration 3 s', duration_s=3.0)
    st.changed.disconnect(heard.append)
    assert heard == [{study('sim')}] and pg.settings.duration_s == 3.0
    settle(app, win)
    assert an.runs == runs
    st.undo.undo()
    assert pg.settings.duration_s != 3.0
    # ---- the drive: a stand-in for the bridge that waits to be let go
    gate, started = threading.Event(), []
    doc = {'status': 'ok', 'performance': {'simulated_s': 1.0, 'wall_s': 2.0, 'realtime_factor': 0.5}}

    def fake_work(snap, st_, folder, python, extra, no_cams, progress, cancel):
        started.append(folder)
        progress(0.25, 'frame 5')
        while not gate.wait(0.01):
            if cancel():
                return None
        return dict(doc)
    monkeypatch.setattr(pg, '_work', fake_work)
    monkeypatch.setattr(SW.SimPage, 'report_text', staticmethod(lambda d: 'the report'))
    said = []
    monkeypatch.setattr(win.ctx, 'msg', lambda t, ms=0: said.append(t))
    out1 = str(tmp_path / 'drive1')
    assert pg.run(out1)
    job = win.jobman.by_kind(SW.JOB)
    assert pg.busy and job is not None and job.generation is None and not pg.b_run.isEnabled()
    assert wait(app, lambda: started == [out1] and 'Recording · 25 %' in pg.g_status.text(), 20)
    assert not pg.run(str(tmp_path / 'never'))                   # one drive at a time
    # another project is opened while it records
    st.set_project(samples.tigor_sample_project())
    st.edit_study('sim', lambda p: setattr(p.analysis, 'sim', {'port': 2300, 'tm_port': 8300}), 'test ports')
    assert pg.busy and not job.cancelled and SW.JOB in win._jobs  # the drive goes on; CARLA is still in use
    assert pg.result is None and pg.out_dir == '' and not pg.b_run.isEnabled()
    assert 'project that was open before is still recording' in pg.g_status.text()
    assert PG.page_state('sim', st.project, win)['has_result'] is False
    gate.set()
    assert wait(app, lambda: not pg.busy and SW.JOB not in win._jobs, 30)
    pump(app, 0.2)
    assert pg.result is None and pg.out_dir == '' and pg.out.toPlainText() == ''   # not the new project's run
    assert not any(e.kind == 'carla' for e in st.project.log)
    assert 'was recorded to' in pg.g_status.text() and 'drive1' in pg.g_status.text()
    assert said and 'project that was open before' in said[-1]
    assert not pg.b_drivelog.isEnabled() and PG.page_state('sim', st.project, win)['has_result'] is False
    assert wait(app, lambda: pg.rig is not None, 120) and pg.b_run.isEnabled()
    # the next drive, started and ended in this project, is its run
    gate.clear()
    out2 = str(tmp_path / 'drive2')
    assert pg.run(out2) and pg.busy
    gate.set()
    assert wait(app, lambda: not pg.busy, 30)
    assert pg.result == doc and pg.out_dir == out2 and pg.out.toPlainText() == 'the report'
    assert any(e.kind == 'carla' and 'drive2' in e.text for e in st.project.log)
    assert 'Recorded 1 s of drive' in pg.g_status.text()
    # a late answer of a run that is not the current one changes nothing
    pg._done({'status': 'ok', 'performance': {}}, (st.generation - 1, out1))
    pg._failed('RuntimeError: late', (st.generation - 1, out1))
    assert pg.result == doc and pg.out_dir == out2 and 'Recorded 1 s of drive' in pg.g_status.text()
    # cancel reaches the stand-in through the job
    gate.clear()
    assert pg.run(str(tmp_path / 'drive3')) and pg.busy
    assert wait(app, lambda: len(started) == 3, 20)
    pg.cancel()
    assert wait(app, lambda: not pg.busy, 30) and pg.g_status.text().startswith('Cancelled')
    assert pg.result is None
    st.undo.undo()
    win.set_page('viewports')
    settle(app, win)


def test_sim_shutdown_reaches_the_live_panel(app, win, monkeypatch):
    """Closing the window shuts every page down; the CARLA page passes that on to its live rig panel, whose shutdown
    ends whatever the panel started. Stand-ins only: no CARLA, no process, no port."""
    from vantage.sim import server as SV
    from vantage.ui.workspaces import sim_live as SL
    from vantage.ui.workspaces import sim_ws as SW
    monkeypatch.setattr(SV, 'port_open', lambda *a, **k: False)
    monkeypatch.setattr(SV, 'check_client', lambda py: {'ok': False, 'text': 'stand-in'})
    monkeypatch.setattr(SV, 'check_sumo', lambda py, refresh=False: {'ok': False, 'text': 'stand-in', 'install': ''})

    def no_server(*a, **k):
        raise AssertionError('a test must never start a CARLA server')
    monkeypatch.setattr(SV.Server, 'start', no_server)
    killed = []
    monkeypatch.setattr(SL, '_kill', lambda held, wait=10.0: killed.append(held))    # the panel's way of ending it
    pg = SW.SimPage(win.ctx)                         # a page of its own (never shown): the window's stays as it is
    try:
        assert isinstance(pg.live, SL.SimLivePanel) and not pg._shut and killed == []
        pg.shutdown()
        assert pg._shut and killed == [pg.live._held]            # the panel's own record of what it started
        assert not pg.timer.isActive() and not pg.srv_timer.isActive()
        pg.shutdown()                                            # twice is harmless
        assert len(killed) == 2 and killed[1] is pg.live._held
        # a page without a live panel (or one whose panel has no shutdown) closes just the same
        told = []
        pg.live = SimpleNamespace(shutdown=lambda: told.append(1), running=False)
        pg.shutdown()
        assert told == [1]
        pg.live = SimpleNamespace(running=False)
        pg.shutdown()
        pg.live = None
        pg.shutdown()
        assert len(killed) == 2
    finally:
        pg.deleteLater()
        _delete_now(app)


# ============================================================================================ experiments
def _experiment(win):
    """A two-level factorial on the front camera's pitch with one cheap response: 2 points."""
    cam = win.store.variant.cameras[0]
    return {'name': 'E', 'design': 'factorial', 'levels': 2,
            'factors': [{'id': 'f1', 'kind': 'camera', 'target': cam.uid, 'attr': 'pitch', 'lo': 20.0, 'hi': 30.0,
                         'levels': 2}],
            'responses': [{'metric': 'coverage.blind_m2'}]}


@pytest.mark.slow
def test_experiments_jobs_spec_key_and_small_window(app, win, tmp_path):
    """The run and the estimate are jobs of the window's manager, bound to the project; the spec is the study's own
    section; a result is stale when the spec or the base design differs, and current again after an undo. The worker
    count is not part of that: the figures do not depend on it (round 18: the occlusion cache's key)."""
    from vantage.core import experiments as EX
    from vantage.ui.workspaces import experiments_ws as XW
    EX.clear_session_cache()
    st, an = win.store, win.ctx.analysis
    win.set_page('experiments')
    pg = win.page('experiments')
    assert pg.jobs is win.jobman and not hasattr(XW, '_Sig') and not hasattr(pg, 'sig')
    assert isinstance(pg.split.widget(1), QScrollArea) and not pg.side_scroll.widget().isAncestorOf(pg.b_run)
    spec = _experiment(win)
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    assert pg._store(EX.ExperimentSettings.from_dict(spec), 'test spec')
    st.changed.disconnect(heard.append)
    assert heard == [{study('experiments')}] and pg.b_run.isEnabled()
    settle(app, win)
    assert an.runs == runs                          # the spec is not a coverage setting
    # a small window: the spec scrolls; the status, Estimate, Run and Export stay in view and apart
    was = win.size()
    win.resize(1024, 600)
    pump(app, 0.3)
    try:
        btns = (pg.b_import, pg.b_export, pg.b_cancel, pg.b_est, pg.b_run)
        rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in btns]
        assert all(pg.rect().contains(r) and r.right() <= pg.side.width() for r in rects)
        assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])
        assert pg.side_scroll.verticalScrollBar().maximum() > 0
    finally:
        win.resize(was)
        pump(app, 0.1)
    # the run: the estimate first, then the run, each a job of its kind
    assert pg.run()
    assert pg.est_busy and XW.JOB_EST in win._jobs and win.jobman.by_kind(XW.JOB_EST).generation is not None
    assert PG.page_state('experiments', st.project, win)['status'] in ('running', 'never_run')
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.est_busy, 240)
    res = pg.result
    assert res.n == 2 and not pg.stale and 'stale' not in pg.status.text() and pg.points.rowCount() == 2
    assert PG.page_state('experiments', st.project, win)['status'] == 'done'
    # the worker count: the estimate is of it, the result is not (the same points one at a time give the same
    # figures to the last bit, which is what lets the page keep the result current)
    import numpy as np
    EX.clear_session_cache()
    one = EX.run(st.project.snapshot(), win._shared_engine(), EX.settings_of(st.project), workers=1)
    assert (one.workers, res.workers) == (1, 2) and np.array_equal(one.Y, res.Y)
    assert pg.set_design(workers=2)
    assert not pg.stale and pg._est_for != pg._est_key() and 'stale' not in pg.status.text()
    st.undo.undo()
    assert pg._est_for == pg._est_key()
    # a camera edit and a spec edit mark the result; undo back to its design clears the mark without a run
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.result is res and pg.stale and 'stale' in pg.status.text()
    assert PG.page_state('experiments', st.project, win)['status'] == 'stale'
    st.undo.undo()
    assert not pg.stale and 'stale' not in pg.status.text()
    assert pg.set_design(levels=3) and pg.stale
    st.undo.undo()
    assert not pg.stale
    names = [os.path.basename(p) for p in pg.export(str(tmp_path))]
    assert 'experiment_spec.json' in names
    # a run in progress when another project is opened: its job is stopped and nothing of it arrives
    EX.clear_session_cache()
    assert pg.run(confirm=False) and pg.busy
    job = win.jobman.by_kind(XW.JOB)
    assert job is not None and job.generation is not None
    st.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.busy and not pg.stale and job.cancelled
    assert wait(app, lambda: XW.JOB not in win._jobs, 120)
    pump(app, 0.3)
    assert pg.result is None and not pg.busy and pg.status.text().startswith('Add factors')
    assert not any(e.kind == 'experiments' for e in st.project.log)
    win.set_page('viewports')
    settle(app, win)


def test_experiments_without_a_window_runs_on_its_own_jobs_and_cancels(app, store, monkeypatch):
    """Built without a window (a script, a test) the page has its own job manager: Cancel drops the run."""
    import threading
    from vantage.core import experiments as EX
    from vantage.ui.workspaces import experiments_ws as XW
    gate = threading.Event()

    def slow_run(project, eng, st, progress=None, cancel=None, **kw):
        progress(0.5)
        while not gate.wait(0.01):
            if cancel():
                return None
        return None
    monkeypatch.setattr(EX, 'run', slow_run)
    ctx = _ctx(store)
    ctx.analysis = SimpleNamespace(engine=SimpleNamespace(share=lambda: None))
    pg = XW.ExperimentsPage(ctx)
    pg.resize(1024, 600)
    pg.show()
    cam = store.variant.cameras[0]
    spec = {'name': 'E', 'design': 'factorial', 'levels': 2, 'responses': [{'metric': 'coverage.blind_m2'}],
            'factors': [{'id': 'f1', 'kind': 'camera', 'target': cam.uid, 'attr': 'pitch', 'lo': 20.0, 'hi': 30.0}]}
    assert pg._store(EX.ExperimentSettings.from_dict(spec), 'spec')
    assert pg.run(confirm=False) and pg.busy and pg.jobs.by_kind(XW.JOB) is not None
    assert wait(app, lambda: pg.bar.value() == 500, 20)
    pg.cancel()
    assert not pg.busy and pg.status.text().startswith('Cancelled') and pg._jobs == {}
    assert wait(app, lambda: pg.jobs.by_kind(XW.JOB) is None, 20)
    gate.set()
    pg.shutdown()
    pg.deleteLater()
    _delete_now(app)
