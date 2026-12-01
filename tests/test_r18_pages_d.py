"""Round 18, package P-D: the larger, multi-part pages on the page base (ui.pagebase) or adopting its parts, and the
UI bugs fixed on the way.

Automation, the live CARLA panel, the optimiser, the fleet twin, the design agent, the detection quality and the rig
perception pages: what each holds is marked when the design it was worked out for changes and the mark goes with an
undo, a result is dropped when the project is replaced, a job that ends without its callback leaves no button
disabled, a small window scrolls instead of squeezing. Nothing here starts CARLA, a download or the automation
command. Every test builds widgets (gui); the ones that take seconds are slow as well."""
import os
import tempfile
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication, QScrollArea, QSizePolicy

from vantage.core import samples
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


def _delete_now(app):
    """deleteLater() only takes effect when an event loop returns; the tests have none, so deliver it by hand."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.1)


def _ctx(store):
    return SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None)


@pytest.fixture()
def store(app):
    return ProjectStore(samples.tigor_sample_project())


@pytest.fixture()
def page(app, store):
    """make(PageClass) -> a page of its own on the sample project, without a window; freed after the test."""
    made = []

    def make(cls, show=True, size=(1366, 768), ctx=None):
        pg = cls(ctx or _ctx(store))
        pg.resize(*size)
        if show:
            pg.show()
            pump(app, 0.05)
        made.append(pg)
        return pg
    yield make
    for pg in made:
        if hasattr(pg, 'shutdown'):
            pg.shutdown()
        pg.close()
        pg.deleteLater()
    _delete_now(app)


def settle(app, w, timeout=90):
    pump(app, 0.15)
    an = w.ctx.analysis
    wait(app, lambda: not (an._busy or an.timer.isActive()), timeout)
    pump(app, 0.15)


@pytest.fixture(scope='module')
def win(app):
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


def _in_scroll_area(w) -> bool:
    """w is the widget of a scroll area (it keeps its minimum size there: the area scrolls instead)."""
    host = w.parentWidget().parentWidget() if w.parentWidget() is not None else None
    return isinstance(host, QScrollArea) and host.widget() is w


def _keeps_its_minimum(app, pg, panes, size=(520, 300)):
    """A window far smaller than the page needs: each pane sits in a scroll area and is not squeezed below what its
    layout needs (where its children would overlap)."""
    pg.resize(*size)
    pump(app, 0.1)
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored
    for pane in panes:
        assert _in_scroll_area(pane), pane
        need = pane.minimumSizeHint()
        assert pane.width() >= need.width() and pane.height() >= need.height(), (pane, pane.size(), need)


# ============================================================================================ automation
def test_automation_settings_are_a_study_edit_and_the_runs_pane_scrolls(app, win, monkeypatch):
    """Editing the automation's settings is heard as the study's own section: no coverage analysis, and the
    controller does not take it for a change of the design (which would start a run after the quiet period)."""
    from vantage.core import automation as AU
    from vantage.ui.workspaces.automation_ws import AutomationPage
    win.set_page('automation')
    pg = win.page('automation')
    ctl = win.ctx.automation
    assert isinstance(pg, AutomationPage) and pg.honest_size and pg.ctl is ctl
    settle(app, win)
    started = []
    monkeypatch.setattr(ctl.timer, 'start', lambda *a: started.append(a))      # no run may start from here
    monkeypatch.setattr(ctl, 'start', lambda *a, **k: started.append('run') or False)
    monkeypatch.setattr(win.store.project, 'path', '/nowhere/rig.vantage')    # a saved project: the trigger is armed
    heard = []
    win.store.changed.connect(heard.append)
    runs = win.ctx.analysis.runs
    try:
        pg.enabled.click()
        pg.trigger.changed.emit('change')
        assert heard == [{study('automation')}] * 2
        st = AU.settings_of(win.store.project)
        assert st.enabled and st.trigger == 'change' and pg.trigger.value() == 'change'
        settle(app, win)
        assert win.ctx.analysis.runs == runs and started == []                 # its own settings: not a design change
        # the same settings written as the whole analysis section (the assistant, a script) are no design change either
        win.store.edit('analysis', lambda p: p.analysis.automation.update(quiet_s=20.0), 'Automation · quiet 20 s')
        assert started == [] and pg.quiet.value() == 20.0
        # another study's settings are one, and so is a camera
        win.store.edit_study('power', lambda p: setattr(p.analysis, 'power', {'bus_v': 24.0}), 'Power · 24 V')
        assert len(started) == 1 and started[0] == (20000,)
        win.store.undo.undo()
        cam = win.store.variant.cameras[0]
        win.store.set_cam(cam.uid, x=cam.x + 0.01)
        assert len(started) == 3
        win.store.undo.undo()
        # undo takes the settings back, and the fields follow
        for _ in range(3):
            win.store.undo.undo()
        assert not AU.settings_of(win.store.project).enabled and not pg.enabled.isChecked()
        assert 'run' not in started
    finally:
        win.store.changed.disconnect(heard.append)
    settle(app, win)
    # a small window: the runs pane scrolls and keeps its minimum; the settings fit their panel (no scroll bar across)
    _keeps_its_minimum(app, pg, [pg.main])
    win.resize(1024, 600)
    pump(app, 0.2)
    assert not pg.side_scroll.horizontalScrollBar().isVisible()
    win.resize(1366, 768)
    pump(app, 0.1)


# ============================================================================================ the live CARLA panel
@pytest.fixture()
def live(app, win, monkeypatch, tmp_path):
    """The live panel on the window's project, with every way to a real CARLA closed: a server "answers" (so none is
    started), and starting a process fails the test."""
    import sys
    from vantage import workdir
    from vantage.sim import server as SV
    from vantage.ui.workspaces import sim_live as SL
    monkeypatch.setattr(SV, 'port_open', lambda *a, **k: True)
    monkeypatch.setattr(SV, 'candidate_roots', lambda *a, **k: [])

    def no_process(*a, **k):
        raise AssertionError('a test must not start the live server')
    monkeypatch.setattr(SL.subprocess, 'Popen', no_process)
    old = {k: win.ctx.settings.value(k) for k in (SL.KEY_PYTHON,)}
    win.ctx.settings.setValue(SL.KEY_PYTHON, sys.executable)
    workdir.put(win.ctx.settings, str(tmp_path / 'work'))
    pg = SL.SimLivePanel(win.ctx)
    pg.resize(900, 500)
    pg.show()
    pump(app, 0.05)
    yield pg
    pg._cancel.set()
    wait(app, lambda: not pg.running, 20)
    for k, v in old.items():
        win.ctx.settings.setValue(k, v or '')
    pg.close()
    pg.deleteLater()
    _delete_now(app)


def test_live_panel_body_toggle_is_a_study_edit_heard_either_way(app, win, live):
    """"My vehicle's body" is core.ego_composite's setting: its own study section from the panel (no coverage
    analysis), and the box still follows an edit of the whole analysis section (the main window's Composite…)."""
    from vantage.core import ego_composite as EC
    settle(app, win)
    heard = []
    win.store.changed.connect(heard.append)
    runs = win.ctx.analysis.runs
    was = EC.settings_of(win.store.project).live
    try:
        live.ego_box.setChecked(not was)
        assert heard == [{study('ego_composite')}] and EC.settings_of(win.store.project).live is (not was)
        settle(app, win)
        assert win.ctx.analysis.runs == runs
        win.store.undo.undo()
        assert live.ego_box.isChecked() is was and EC.settings_of(win.store.project).live is was
        win.store.edit('analysis', lambda p: setattr(p.analysis, 'ego_composite', {'live': not was}), 'body, whole')
        assert live.ego_box.isChecked() is (not was)
        win.store.undo.undo()
        assert live.ego_box.isChecked() is was
    finally:
        win.store.changed.disconnect(heard.append)
    settle(app, win)


def test_live_panel_start_is_a_job_that_fails_and_cancels_cleanly(app, win, live, monkeypatch):
    """The start is a job of the window (listed in the status bar, cancelled there or with Stop live). A start that
    fails says why and leaves the panel ready; one cancelled in the job list ends as a stop; nothing is left running
    and no button stays disabled."""
    from vantage.ui.workspaces import sim_live as SL
    jm = win.jobman
    assert live.jobs is jm and live.b_start.isEnabled() and not live.b_stop.isEnabled()

    def broken(*a, **k):
        raise RuntimeError('no rig for these cameras')
    monkeypatch.setattr(SL.CL, 'build_rig', broken)
    assert live.start() and live.state == 'starting' and not live.b_start.isEnabled() and live.b_stop.isEnabled()
    job = live._start_job
    assert job in jm.jobs and job.generation is None and 'CARLA live' in job.title      # not bound to the project
    assert wait(app, lambda: live.state == 'failed', 20)
    assert 'no rig for these cameras' in live.status_line.text.text() and live._start_job is None
    assert live.b_start.isEnabled() and not live.b_stop.isEnabled() and job not in jm.jobs
    # a start that waits (here: for the rig), cancelled in the status bar's job list
    def waiting(snap, st, tags, scale, cancel=None):
        while not cancel():
            time.sleep(0.01)
        return None
    monkeypatch.setattr(SL.CL, 'build_rig', waiting)
    assert live.start() and live.state == 'starting'
    assert wait(app, lambda: 'Writing the live rig' in live.status_line.text.text(), 20)
    assert not live.start()                                     # one at a time
    jm.cancel(live._start_job)
    assert wait(app, lambda: live.state == 'off', 20)
    assert 'cancelled' in live.status_line.text.text() and live.b_start.isEnabled() and not live.b_stop.isEnabled()
    # … and with Stop live; another project opened meanwhile stops it too (never dropped with its server running)
    assert live.start() and wait(app, lambda: 'Writing' in live.status_line.text.text(), 20)
    live.b_stop.click()
    assert live.state == 'stopping'
    assert wait(app, lambda: live.state == 'off', 20) and live.b_start.isEnabled()
    assert not [j for j in jm.jobs if j.owner is live]
    assert win.store.undo.count() == 0 or 'CARLA live' not in win.store.undo.undoText()     # no stream was touched


class _FakeLive:
    """A live server that is only a record: "running" until it is asked to stop over its port (or signalled)."""

    def __init__(self):
        self.returncode, self.pid, self.asked = None, 2 ** 30, []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        import subprocess
        t = time.time()
        while self.returncode is None:
            if timeout is not None and time.time() - t > timeout:
                raise subprocess.TimeoutExpired('live', timeout)
            time.sleep(0.005)
        return self.returncode

    def send_signal(self, sig):
        self.returncode = -int(sig)


@pytest.fixture()
def fake_live(live, monkeypatch):
    """The live panel with a start that "succeeds": start(gate) -> the stand-in for the live server's process. The
    start's worker reports the first frames whatever is asked of it meanwhile (as the real one does once it is past
    its last look at Stop); with a gate it waits for it first. No process, no port, no signal is real."""
    import types
    from vantage.ui.workspaces import sim_live as SL
    servers, st = {}, types.SimpleNamespace(procs=[], killed=[], adopted=[], port=45000)

    class Client:
        def __init__(self, port, timeout=None):
            self.port = port

        def stop(self):
            servers[self.port].asked.append('stop')
            servers[self.port].returncode = 0
    monkeypatch.setattr(SL.LV, 'LiveClient', Client)
    monkeypatch.setattr(SL.os, 'killpg', lambda pid, sig: st.killed.append(pid))

    def arm(panel, gate=None):
        def work(gen, snap, sts, tags, scale, folder, py, extra, args, cancel, waited, progress):
            st.port += 1
            proc, port = _FakeLive(), st.port
            servers[port] = proc
            st.procs.append(proc)
            with panel._plock:
                panel._hold(proc)
            panel._hold_port(proc, port)
            progress(0.0, 'First frames')
            if gate is not None:
                gate.wait(20)
            return 'started', {'port': port, 'tags': ['F'], 'status': {}, 'folder': folder}, proc
        monkeypatch.setattr(panel, '_work', work)
        monkeypatch.setattr(panel, '_on_started', lambda gen, info: st.adopted.append(info))
    st.arm = arm
    arm(live)
    yield st
    live.state = 'off'
    assert st.killed == []                      # every stand-in was asked to stop, none had to be signalled


def test_live_panel_stop_between_start_and_first_frames_is_honoured(app, win, live, fake_live):
    """The bug: Stop live pressed in the instant the first frames arrived was ignored (the start's answer came while
    the panel was "stopping"), the panel stayed there and the live server ran on until the app quit. Now a stop
    asked for at any moment of the start ends the session when the start completes: by the worker itself, or, when
    its answer was already on its way, by the panel. The same for another project opened in that instant."""
    import threading
    n_undo, streams = win.store.undo.count(), dict(win.store.project.streams)
    # ---- Stop while the worker is in its last wait: it ends the live server itself and reports "stopped"
    gate = threading.Event()
    fake_live.arm(live, gate)
    assert live.start() and wait(app, lambda: 'First frames' in live.status_line.text.text(), 20)
    live.b_stop.click()
    assert live.state == 'stopping'
    gate.set()
    assert wait(app, lambda: live.state == 'off', 20)
    proc = fake_live.procs[-1]
    assert proc.returncode == 0 and proc.asked == ['stop'] and live.proc is None and live._held['proc'] is None
    assert 'Stopped' in live.status_line.text.text() and live.b_start.isEnabled() and not live.b_stop.isEnabled()
    # ---- Stop when the start's answer is already on its way (not yet delivered: no event was processed since)
    fake_live.arm(live)
    assert live.start()
    time.sleep(0.4)                                             # the worker has returned "started"; nothing delivered
    assert live.state == 'starting' and fake_live.procs[-1].returncode is None
    live.b_stop.click()
    assert live.state == 'stopping'
    assert wait(app, lambda: live.state == 'off', 20)
    proc = fake_live.procs[-1]
    assert proc.returncode == 0 and proc.asked == ['stop'] and live.proc is None and live.port is None
    assert live.status_line.text.text().startswith('Stopped; CARLA tidied up') and live.b_start.isEnabled()
    assert not [j for j in win.jobman.jobs if j.owner is live]
    assert win.store.undo.count() == n_undo and win.store.project.streams == streams      # no stream was pointed
    # ---- another project opened in that instant: the same, and its streams are not touched
    assert live.start()
    time.sleep(0.4)
    assert live.state == 'starting'
    win.store.set_project(samples.tigor_sample_project())
    assert live.state == 'stopping'
    assert wait(app, lambda: live.state == 'off', 20)
    assert fake_live.procs[-1].returncode == 0 and 'the project was replaced' in live.status_line.text.text()
    assert win.store.project.streams == samples.tigor_sample_project().streams and win.store.undo.count() == 0
    # the session was never taken over in any of the three
    assert fake_live.adopted == [] and len(fake_live.procs) == 3
    assert wait(app, lambda: win.ctx.analysis.result is not None, 90)
    settle(app, win)
    win.store.undo.setClean()


def test_live_panel_never_leaves_the_live_server_behind(app, win, live, fake_live):
    """Closing the panel, the window closing (its jobs deliver nothing any more) and the panel being deleted each
    end the live server, also in the middle of a start."""
    import threading
    from vantage.ui.workspaces import sim_live as SL
    # ---- the panel closed (as a window of its own) while starting
    gate = threading.Event()
    fake_live.arm(live, gate)
    assert live.start() and wait(app, lambda: 'First frames' in live.status_line.text.text(), 20)
    live.close()
    assert live.state == 'stopping'
    gate.set()
    assert wait(app, lambda: live.state == 'off', 20) and fake_live.procs[-1].returncode == 0
    live.show()
    pump(app, 0.05)
    # ---- the window closing: the job manager delivers nothing any more, the quit handler ends what is held
    fake_live.arm(live)
    assert live.start()
    time.sleep(0.4)
    win.jobman.forget(live._start_job)                          # what JobManager.shutdown() does to every job
    pump(app, 0.2)
    proc = fake_live.procs[-1]
    assert live.state == 'starting' and proc.returncode is None and live._held['port'] == fake_live.port
    live.shutdown()
    assert proc.returncode == 0 and proc.asked == ['stop']      # asked over its port, known before the hand-over
    live._let_go()
    live._start_job = None
    live._set_state('off', '')
    # ---- the panel deleted (its window gone) with a start under way: the destroyed signal ends it
    other = SL.SimLivePanel(win.ctx)
    fake_live.arm(other)
    assert other.start()
    time.sleep(0.4)
    win.jobman.forget(other._start_job)
    proc = fake_live.procs[-1]
    assert proc.returncode is None
    other.deleteLater()
    _delete_now(app)
    assert wait(app, lambda: proc.returncode == 0, 20) and proc.asked == ['stop']
    assert fake_live.adopted == []


# ============================================================================================ optimiser
def test_optimiser_start_button_follows_its_job_and_stop_is_its_own(app, win, monkeypatch):
    """The bugs: a search that raised left the button on "Stop" with the clock running (only the done callback put it
    back), and Stop cancelled every job of the window, not the search."""
    from PyQt6.QtWidgets import QMessageBox
    from vantage.core import optimiser as OP
    from vantage.ui.workspaces.optimiser_ws import OptimiserPage
    win.set_page('optimiser')
    pg = win.page('optimiser')
    assert isinstance(pg, OptimiserPage) and pg.honest_size
    settle(app, win)
    shown = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: shown.append(a[1:]))

    def broken(self, progress=None, cancel=None):
        raise RuntimeError('the search broke')
    monkeypatch.setattr(OP.Optimiser, 'run', broken)
    pg.b_run.click()
    assert wait(app, lambda: 'optimiser' not in win._jobs and shown, 60)
    pump(app, 0.05)
    assert pg.b_run.text() == 'Start' and pg.b_run.isEnabled() and not pg.timer.isActive()
    # a search that goes on until it is told to stop, beside another job of the window
    def until_cancelled(self, progress=None, cancel=None):
        while not cancel():
            time.sleep(0.01)
    monkeypatch.setattr(OP.Optimiser, 'run', until_cancelled)
    other_done = []

    def other_work(progress, cancel):
        while not cancel():
            time.sleep(0.01)
    assert win.run_job('r18_other', 'Another job', other_work, other_done.append)
    other = win.jobman.by_kind('r18_other')
    pg.b_run.click()
    assert wait(app, lambda: 'optimiser' in win._jobs, 20) and pg.b_run.text() == 'Stop' and pg.timer.isActive()
    pg.b_run.click()                                            # Stop
    assert wait(app, lambda: 'optimiser' not in win._jobs, 30)
    pump(app, 0.05)
    assert pg.b_run.text() == 'Start' and not pg.timer.isActive()
    assert other.active and not other.cancelled                 # the window's other job goes on
    win.jobman.cancel(other)
    assert wait(app, lambda: not other.active, 20)
    win.set_page('viewports')


def test_refinement_is_bound_to_its_project_and_its_settings_are_a_study_edit(app, win, monkeypatch):
    """A refinement of a project that was replaced is dropped (neither callback is called): the Refine button is
    put right all the same. Its settings are heard as the study's own section and do not run the coverage again."""
    from vantage.core import diff_optim as DO
    win.set_page('optimiser')
    pg = win.page('optimiser')
    rp = pg.refiner
    pg.tabs.setCurrentWidget(rp)
    settle(app, win)
    heard = []
    win.store.changed.connect(heard.append)
    runs = win.ctx.analysis.runs
    try:
        w0 = DO.settings_of(win.store.project).w_blind
        rp.w['w_blind'].set_value(w0 + 0.5)
        rp.w['w_blind'].committed.emit(w0 + 0.5)
        assert heard == [{study('diff_optim')}] and DO.settings_of(win.store.project).w_blind == w0 + 0.5
        settle(app, win)
        assert win.ctx.analysis.runs == runs
        win.store.undo.undo()
        assert rp.w['w_blind'].value() == pytest.approx(w0)
        win.store.edit('analysis', lambda p: setattr(p.analysis, 'diff_optim', {'w_blind': w0 + 1.0}), 'whole section')
        assert rp.w['w_blind'].value() == pytest.approx(w0 + 1.0)
        win.store.undo.undo()
    finally:
        win.store.changed.disconnect(heard.append)
    settle(app, win)
    monkeypatch.setattr(DO, 'torch_missing', lambda: '')

    def until_cancelled(snap, eng, st, variant, progress=None, cancel=None, starts=None, live=None):
        progress(0.25)
        while not cancel():
            time.sleep(0.01)
        return None
    monkeypatch.setattr(DO, 'run', until_cancelled)
    called = []
    monkeypatch.setattr(rp, 'finished', lambda res: called.append(res))
    assert rp.start_run() and rp.b_run.text() == 'Cancel' and not rp.b_export.isEnabled()
    job = win.jobman.by_kind('diff_optim')
    assert job.generation == win.store.generation               # bound to the project open now
    assert wait(app, lambda: rp.bar.value() == 250, 20)         # the job's own progress, no private signal
    win.store.set_project(samples.tigor_sample_project())
    assert wait(app, lambda: win.jobman.by_kind('diff_optim') is None, 30)
    pump(app, 0.05)
    assert job.status == 'dropped' and called == []
    assert rp.b_run.text() == 'Refine' and rp.b_run.isEnabled() and rp.status.text() in ('', 'Stopped.')
    # cancelled by hand: the same
    assert rp.start_run() and rp.b_run.text() == 'Cancel'
    rp.b_run.click()
    assert wait(app, lambda: win.jobman.by_kind('diff_optim') is None, 30)
    pump(app, 0.05)
    assert rp.b_run.text() == 'Refine' and called == [None]
    assert wait(app, lambda: win.ctx.analysis.result is not None, 90)
    settle(app, win)
    win.store.undo.setClean()
    # a small window scrolls both tabs and the candidate views
    _keeps_its_minimum(app, pg, [rp.results, pg.right])
    pg.tabs.setCurrentIndex(0)
    _keeps_its_minimum(app, pg, [pg.centre, pg.right])
    win.resize(1366, 768)
    win.set_page('viewports')
    pump(app, 0.1)


# ============================================================================================ fleet twin
def _twin_project(n=4, records=6):
    from test_fleet_twin import fleet_of, rig_project
    return fleet_of(rig_project(), n=n, records=records, tags=('F', 'ML'))


@pytest.mark.slow
def test_fleet_twin_is_on_the_base(app, store, page, tmp_path):
    """The twin's key is the core's own digest: a setting or a fleet record that changes it marks the result (never
    stale and unmarked), undo clears the mark without a run, another project drops the result, Cancel stops a run,
    and a small window scrolls."""
    from vantage.core import fleet as FL
    from vantage.core import fleet_twin as FT
    from vantage.ui.pagebase import PageBase
    from vantage.ui.workspaces.fleet_twin_ws import JOB, FleetTwinPage
    store.set_project(_twin_project())
    pg = page(FleetTwinPage)
    assert isinstance(pg, PageBase) and pg.settings_key == 'fleet_twin' and pg.job_kind == JOB
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    res = pg.result
    assert pg.table.rowCount() == 4 and pg.sched.rowCount() == len(res.schedule) and 'sensors on 4' in pg.status.text()
    assert not pg.stale and not pg.badge_shown() and pg.b_sched.isEnabled() and pg.b_tol.isEnabled()
    pg.timer.setInterval(600000)                        # hold the page's own re-run back to look in between
    heard = []
    store.changed.connect(heard.append)
    pg.fields['horizon_days'].committed.emit(500.0)
    assert heard == [{study('fleet_twin')}] and FT.settings_of(store.project).horizon_days == 500
    assert pg.result is res and pg.stale and pg.badge_shown() and pg.summary()['stale']
    store.undo.undo()
    pump(app, 0.05)
    assert not pg.stale and not pg.badge_shown() and pg.fields['horizon_days'].value() == 365
    # a record added on the Fleet page is one of the twin's inputs too
    vid = FL.vehicles(store.project)[0]['id']
    plan = FL.plan_sensors(store.project, store.project.variant)
    rec = {'kind': 'install_check', 'date': '2027-01-05', 'source': 'late check',
           'poses': {ps['tag']: ps['pose'] for ps in plan if ps['tag'] == 'F'}}
    store.edit('fleet', lambda p: FL.add_record(p.fleet, vid, rec), 'a later record')
    assert pg.stale and pg.badge_shown()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    # the mounting tolerance stays an edit of the analysis section (the tolerance studies read it)
    del heard[:]
    assert pg.use_tolerance() is not None and heard == [{'analysis'}]
    store.undo.undo()
    # a result handed over by an approved plan's step (ui.assistant calls the page's done path in its older shape):
    # shown as the page's own and current; one of another project is not taken
    r2 = FT.run(store.project.snapshot(), None)
    pg._done(pg._gen, ((store.project, pg._inputs_key()), r2))
    assert pg.result is r2 and not pg.stale and not pg.badge_shown() and not pg.busy
    pg._done(pg._gen, ((object(), 'k'), res))
    assert pg.result is r2 and pg.take_result(res) and pg.result is res and not pg.stale
    # exports: the base's Export and the page's own schedule
    paths = pg.export(str(tmp_path))
    assert len(paths) == 5 and all(os.path.exists(x) for x in paths)
    assert open(pg.export_schedule(str(tmp_path / 's.csv'))).readline().startswith('recalibrate_by')
    # Cancel: the run is abandoned, the held result stays and the buttons are usable
    FT._CACHE.clear()
    pg._set('horizon 400', horizon_days=400.0)
    assert pg.run() and pg.busy and not pg.b_cancel.isHidden()
    assert pg.cancel() and not pg.busy and pg.b_cancel.isHidden() and pg.status_text == 'Cancelled'
    assert pg.result is res and pg.stale and pg.badge_shown() and pg.b_run.isEnabled()
    # another project: nothing of the old one stays
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.badge_shown() and pg.table.rowCount() == 0 and not pg.b_sched.isEnabled()
    assert 'Fleet page' in pg.status.text()
    store.changed.disconnect(heard.append)
    _keeps_its_minimum(app, pg, pg.panes)
    assert not pg.b_run.geometry().intersects(pg.b_sched.geometry())


def test_fleet_twin_drive_and_rig_health_of_a_replaced_project_add_nothing(app, store, page, monkeypatch, tmp_path):
    """The bug: a drive calibrated in the background (and the live streams read for rig health) came back after
    another project had been opened and was added to that project's vehicles. Both are bound jobs now: dropped."""
    import copy
    import threading
    from test_fleet_twin import _extrinsics_doc
    from vantage.core import fleet as FL
    from vantage.core import fleet_twin as FT
    from vantage.ui.workspaces.fleet_twin_ws import DRIVE_JOB, FleetTwinPage
    p = _twin_project(n=2, records=3)
    store.set_project(p)
    pg = page(FleetTwinPage)
    pg.timer.setInterval(600000)
    vid = FL.vehicles(p)[0]['id']
    obs = FT.online_observations({'schema': 'vantage.online_calib/1', 'extrinsics': _extrinsics_doc()}, vid,
                                 '2026-03-01', 'segments', drive='d1', source='d1')
    assert obs
    release, calls = threading.Event(), []

    def read_drive(project, vehicle, path, engine=None, progress=None, cancel=None, settings=None, date=''):
        calls.append(path)
        release.wait(30)                                # (it finishes its work whatever happens meanwhile)
        return {'observations': obs, 'drive': os.path.basename(path), 'id': 'x', 'date': '', 'status': 'ok',
                'message': 'read', 'seconds': 0.0}
    monkeypatch.setattr(FT, 'read_drive', read_drive)
    d1, d2 = str(tmp_path / 'd1'), str(tmp_path / 'd2')
    os.makedirs(d1)
    os.makedirs(d2)
    assert pg._read_drive(vid, d1, 'k1') and pg.reading == (vid, d1, 'k1')
    job = pg.jobs.by_kind(DRIVE_JOB)
    assert job is not None and job.generation == store.generation
    assert wait(app, lambda: calls == [d1], 20)
    # the same fleet opened as another project (the same vehicle ids) while the drive is read
    store.set_project(copy.deepcopy(p))
    assert pg.reading is None and job.cancelled
    assert not pg._read_drive(vid, d2, 'k2') and pg.reading is None     # one at a time: nothing waits on the old one
    release.set()
    assert wait(app, lambda: pg.jobs.by_kind(DRIVE_JOB) is None, 30)
    pump(app, 0.05)
    assert job.status == 'dropped' and FT.observations(store.project) == [] and store.undo.count() == 0
    # a drive of the project that is open is read and added, once, as one undo step
    assert pg._read_drive(vid, d2, 'k2')
    assert wait(app, lambda: pg.reading is None and pg.jobs.by_kind(DRIVE_JOB) is None, 30)
    assert len(FT.observations(store.project)) == len(obs) and FT.seen(store.project)[vid]['k2']['status'] == 'ok'
    assert store.undo.count() == 1 and calls == [d1, d2]
    store.undo.undo()
    assert FT.observations(store.project) == []
    # a reading that comes back for a drive the page is no longer waiting for adds nothing either
    pg.reading = (vid, d1, 'k1')
    pg._drive_done((vid, d2, 'k2', read_drive(None, vid, d2)), (vid, d2, 'k2'))
    assert pg.reading == (vid, d1, 'k1') and FT.observations(store.project) == []
    pg.reading = None
    # rig health: read for the project before, dropped; read for this one, its drift event is added
    store.edit('streams', lambda q: q.streams.update({'F': 'synthetic'}), 'stream')
    gate = threading.Event()

    def run_for(project, cams, seconds):
        gate.wait(30)
        return {'cameras': {'F': {'drift_px': 30.0}}}
    pg.sel_vehicle = vid
    assert pg.read_rig_health(0.1, run_for=run_for) and pg.health_busy
    q = copy.deepcopy(store.project)
    store.set_project(q)
    assert not pg.health_busy
    gate.set()
    assert wait(app, lambda: not pg.jobs.jobs, 30)
    pump(app, 0.05)
    assert FT.events(store.project) == [] and store.undo.count() == 0
    pg.sel_vehicle = vid
    assert pg.read_rig_health(0.1, run_for=run_for)
    assert wait(app, lambda: not pg.health_busy, 30)
    assert [e['tag'] for e in FT.events(store.project)] == ['F'] and 'rig-health' in store.undo.undoText()


# ============================================================================================ design agent
def test_designer_camera_limit_follows_the_compute_platform(app, store, page):
    """The bug: the camera-count field took its range from the default platform's 8 ports whatever the project's
    compute platform was. It is the platform's camera ports now, and follows a change of platform, an undo, an edit
    made while the page was hidden and another project."""
    from vantage.core import platforms as PL
    from vantage.core import rig_designer as RD
    from vantage.ui.pagebase import PageBase
    from vantage.ui.workspaces.designer_ws import DesignerPage
    pg = page(DesignerPage)
    assert isinstance(pg, PageBase) and not pg.auto and pg.settings_key == 'designer'
    assert pg.f_cams.maximum() == RD.max_cameras(store.project) == 8 and 'up to 8' in pg.f_cams.toolTip()
    store.edit(['ecu', 'variants'], lambda p: PL.set_platform(p, 'drive_agx_orin_devkit'), 'DRIVE AGX Orin')
    assert pg.f_cams.maximum() == 16 and 'up to 16' in pg.f_cams.toolTip()
    pg.f_cams.setValue(12)                              # typed: a constraint of the design, one undo step
    assert RD.constraint_set(pg.settings)['max_cameras']['value'] == 12 and store.undo.count() == 2
    # a platform with fewer ports: the field shows the most it allows; the stored limit is not rewritten behind the
    # user's back (the search is bounded by the platform as well)
    store.edit(['ecu', 'variants'], lambda p: PL.set_platform(p, 'x86_ipc_gmsl2_1x4'), 'Industrial PC')
    assert pg.f_cams.maximum() == 4 and pg.f_cams.value() == 4 and store.undo.count() == 3
    assert RD.constraint_set(pg.settings)['max_cameras']['value'] == 12
    store.undo.undo()
    assert pg.f_cams.maximum() == 16 and pg.f_cams.value() == 12
    store.undo.undo()
    store.undo.undo()
    assert pg.f_cams.maximum() == 8 and pg.f_cams.value() == 0
    # changed while the page is hidden: right when it shows again
    pg.hide()
    store.edit(['ecu', 'variants'], lambda p: PL.set_platform(p, 'drive_agx_orin_devkit'), 'DRIVE AGX Orin')
    pg.show()
    pump(app, 0.05)
    assert pg.f_cams.maximum() == 16
    # another project (on the default platform again)
    store.set_project(samples.tigor_sample_project())
    assert pg.f_cams.maximum() == 8


@pytest.mark.slow
def test_designer_is_on_the_base(app, store, page, monkeypatch, tmp_path):
    """The design run is the page's study: its settings are heard as the study's own section, options worked out for
    other inputs carry the badge and an undo clears it, Cancel leaves the page ready, another project drops the
    options, and a reading of the requirements for a project since replaced writes nothing into the new one."""
    import threading
    from test_rig_designer import _settings
    from vantage.assistant import designer_llm as DL
    from vantage.core import rig_designer as RD
    from vantage.ui.workspaces.designer_ws import JOB, DesignerPage
    st = _settings(store.project, evaluations=10, vary_lenses=False, vary_count=False, placement=False, budget_s=0)
    store.project.analysis.designer = st.to_dict()
    pg = page(DesignerPage)
    assert pg.req.rowCount() == 5 and pg.b_run.isEnabled() and pg.res is None and not pg.b_export.isEnabled()
    heard = []
    store.changed.connect(heard.append)
    # ---- the settings: the study's own section, typed brief merged into one undo step
    pg.s_seed.setValue(7)
    assert heard == [{study('designer')}] and RD.settings_of(store.project).seed == 7
    pg.brief.setPlainText('Pedestrians at 80 m')
    pg.brief.setPlainText('Pedestrians at 80 m forward')
    assert set(map(frozenset, heard)) == {frozenset({study('designer')})} and store.undo.count() == 2
    store.undo.undo()
    assert pg.brief.toPlainText() == '' and RD.settings_of(store.project).brief == ''
    # ---- a run that is cancelled: the page is ready again, nothing is held
    gate = threading.Event()

    def waiting(project, engine=None, settings=None, variant=None, progress=None, cancel=None):
        progress(0.3, '3 of 10 rigs')
        while not cancel() and not gate.is_set():
            time.sleep(0.01)
        return None
    real_run = RD.run
    monkeypatch.setattr(RD, 'run', waiting)
    assert pg.run() and pg.busy and not pg.b_run.isEnabled() and not pg.b_cancel.isHidden()
    assert not pg.run()                                         # one design run at a time
    assert wait(app, lambda: '3 of 10 rigs' in pg.status.text(), 20) and pg.bar.value() == 300
    assert pg.jobs.by_kind(JOB) is not None
    pg.b_cancel.click()
    assert not pg.busy and pg.status_text == 'Cancelled' and pg.res is None
    assert pg.b_run.isEnabled() and pg.b_cancel.isHidden()
    gate.set()
    # ---- a real, small run: the options, then what marks them
    monkeypatch.setattr(RD, 'run', real_run)
    assert pg.run()
    assert wait(app, lambda: pg.res is not None and not pg.busy, 600), pg.status_text
    res = pg.res
    assert len(pg.card_widgets) == len(res.options) >= 1 and pg.sel == res.options[0]['label']
    assert 'options' in pg.status.text() and not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled()
    key = pg.prices.item(0, 0).data(0x0100)                     # Qt.ItemDataRole.UserRole
    del heard[:]
    pg.set_price(key, 480.0)
    assert heard == [{study('designer')}] and pg.res is res and pg.stale and pg.badge_shown()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, pitch=cam.pitch + 3.0)               # the requirements' studies read the cameras
    assert pg.stale and pg.badge_shown() and not pg.busy        # (long work: marked, never started by itself)
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    paths = pg.export(str(tmp_path))
    assert len(paths) >= 4 and all(os.path.exists(x) for x in paths)
    # options handed over by an approved plan's step (ui.assistant's older call): the page's own, current
    pg.sel = None
    pg._done(pg._gen, (store.project, res))
    assert pg.res is res and pg.sel == res.options[0]['label'] and not pg.stale and not pg.badge_shown()
    pg._done(pg._gen, (object(), None))
    assert pg.res is res
    # ---- the requirements read for a project that is replaced meanwhile
    hold, called = threading.Event(), []

    def slow_extract(docs, project, provider=None, key=None, model=None, url=None, cancel=None):
        called.append(1)
        hold.wait(30)
        return DL.deterministic(docs, project)
    monkeypatch.setattr(DL, 'extract', slow_extract)
    store.edit_study('designer', lambda p: p.analysis.designer.update(brief='Pedestrians at 60 m forward'), 'brief')
    assert pg.read_requirements('deterministic') and pg.reading and not pg.b_read.isEnabled()
    job = pg._read_job
    assert job.generation == store.generation and wait(app, lambda: called == [1], 20)
    q = samples.tigor_sample_project()
    store.set_project(q)
    assert pg.res is None and not pg.card_widgets and pg.req.rowCount() == 0 and not pg.reading
    hold.set()
    assert wait(app, lambda: not pg.jobs.jobs, 30)
    pump(app, 0.05)
    assert RD.settings_of(store.project).requirements == [] and store.undo.count() == 0
    # … and read for the project that is open: its rows arrive as one undo step
    store.edit_study('designer', lambda p: p.analysis.designer.update(brief='Pedestrians at 60 m forward'), 'brief')
    assert pg.read_requirements('deterministic')
    assert wait(app, lambda: not pg.reading, 30)
    assert RD.settings_of(store.project).requirements and pg.req.rowCount() >= 1 and pg.b_read.isEnabled()
    store.changed.disconnect(heard.append)
    _keeps_its_minimum(app, pg, pg.panes)


# ============================================================================================ detection quality
@pytest.mark.slow
def test_detection_is_on_the_base(app, store, page, monkeypatch, tmp_path):
    """The evaluation is of the recordings and the settings, not of the design: a camera moved or another variant
    does not mark it, a setting does and undo clears the mark. The model download is a job of its own that another
    project does not drop. Nothing here downloads: the models folder is the test's and the download is a stand-in."""
    from test_detection import ColourDetector, make_recording, scene_a
    from vantage.core import detection as DT
    from vantage.core import detection_eval as DE
    from vantage.ui.pagebase import PageBase
    from vantage.ui.workspaces.detection_ws import JOB, JOB_DL, DetectionPage
    monkeypatch.setenv(DT.ENV_DIR, str(tmp_path / 'models'))
    downloads = []

    def fake_download(mid, progress=None, cancel=None):
        downloads.append(mid)
        progress(0.5, 'half of it')
        while not cancel():
            time.sleep(0.01)
        return None
    monkeypatch.setattr(DT, 'download', fake_download)
    rec = make_recording(str(tmp_path / 'a'), scene_a(False), variant='Rig A')
    pg = page(DetectionPage)
    assert isinstance(pg, PageBase) and not pg.auto and pg.settings_key == 'detection' and pg.job_kind == JOB
    assert pg.status.text().startswith('Download the detector') and not pg.b_run.isEnabled()
    heard = []
    store.changed.connect(heard.append)
    assert pg.add_recording(rec) and heard == [{study('detection')}] and pg.recs.count() == 1
    assert pg.b_run.isEnabled() and not pg.run() and 'Download' in pg.status.text()      # no model: says so
    pg.detector = ColourDetector()
    pg._set('quick', bootstrap=200, cache=False)
    # ---- a run that is cancelled
    real_run = DE.run

    def waiting(project, settings=None, progress=None, cancel=None, detector=None):
        progress(0.25, 'camera F')
        while not cancel():
            time.sleep(0.01)
        return None
    monkeypatch.setattr(DE, 'run', waiting)
    assert pg.run() and pg.busy and not pg.b_run.isEnabled() and not pg.b_cancel.isHidden()
    assert wait(app, lambda: pg.status.text() == 'camera F', 20) and pg.bar.value() == 250
    assert 'Running: camera F' in pg.cam_chart.empty
    assert pg.cancel() and not pg.busy and pg.status_text == 'Cancelled' and pg.result is None
    assert pg.b_run.isEnabled() and pg.b_cancel.isHidden()
    # ---- a real run on the synthetic drive
    monkeypatch.setattr(DE, 'run', real_run)
    assert pg.run()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 180), pg.status_text
    res = pg.result
    assert 'images in' in pg.status.text() and pg.rec_pick.count() == 1 and pg.cam_table.rowCount() > 0
    assert not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled()
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)                      # the design: not what the evaluation reads
    other = next(v for v in store.project.variants if v.uid != store.project.active_uid)
    store.edit('variants', lambda p: setattr(p, 'active_uid', other.uid), 'another variant')
    assert pg.result is res and not pg.stale and not pg.badge_shown()
    del heard[:]
    pg._set('score', score=0.4)
    assert heard == [{study('detection')}] and pg.stale and pg.badge_shown() and 'Run again' in pg.status.text()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown() and 'Run again' not in pg.status.text()
    assert any(x.endswith('detection_quality.json') for x in pg.export(str(tmp_path / 'exp')))
    # ---- the download: its own job, kept across another project, ended by Cancel
    assert pg.download() and pg.dl_busy and not pg.download()
    job = pg.jobs.by_kind(JOB_DL)
    assert job is not None and job.generation is None and not pg.b_cancel.isHidden()
    assert wait(app, lambda: downloads == [pg.settings.model], 20)
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and pg.rec_pick.count() == 0 and pg.recs.count() == 0
    assert pg.dl_busy and job.active and not job.cancelled
    assert not pg.cancel()                                      # (no run to stop: only the download)
    assert wait(app, lambda: not pg.dl_busy, 20)
    assert pg.status.text() == 'Download cancelled' and pg.b_download.isEnabled() and pg.b_cancel.isHidden()
    monkeypatch.setattr(DT, 'download', lambda mid, progress=None, cancel=None: str(tmp_path / 'models' / 'm.onnx'))
    assert pg.download() and wait(app, lambda: not pg.dl_busy, 20) and pg.status.text() == 'Downloaded m.onnx'
    store.changed.disconnect(heard.append)
    _keeps_its_minimum(app, pg, pg.panes)


# ============================================================================================ rig perception
@pytest.mark.slow
def test_rig_perception_is_on_the_base(app, store, page, monkeypatch, tmp_path):
    """The study is of the recordings, the settings and the region grid: a camera moved does not mark it, a setting
    does and undo clears the mark; the scene set's own settings are not part of it. The yield count belongs to the
    project; the scene set's drives (a stand-in here: nothing starts CARLA) are taken only by the project they were
    started on."""
    import threading
    from PyQt6.QtCore import QSettings
    from test_rig_perception import FakeDetector, make_rec
    from vantage.core import detection as DT
    from vantage.core import perception_scenes as PS
    from vantage.core import rig_perception as RP
    from vantage.ui.pagebase import PageBase
    from vantage.ui.workspaces.rig_perception_ws import JOB, JOB_DRIVE, RigPerceptionPage
    monkeypatch.setenv(DT.ENV_DIR, str(tmp_path / 'models'))
    a, b = str(tmp_path / 'rig-a'), str(tmp_path / 'rig-b')
    la = make_rec(a, 'Rig A', ('F', 'L'))
    make_rec(b, 'Rig B', ('F',))
    ctx = SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None,
                          settings=QSettings(str(tmp_path / 'user.ini'), QSettings.Format.IniFormat))
    pg = page(RigPerceptionPage, ctx=ctx)
    assert isinstance(pg, PageBase) and not pg.auto and pg.settings_key == 'rig_perception' and pg.job_kind == JOB
    assert not pg.b_run.isEnabled() and pg.status.text()
    heard = []
    store.changed.connect(heard.append)
    assert pg.add_recording(a) and heard == [{study('rig_perception')}] and pg.recs.count() == 1
    assert pg.b_run.isEnabled() and not pg.run() and 'Download it' in pg.status.text()      # no model: says so
    pg.detector = FakeDetector(la)
    pg._set('quick', bootstrap=200, min_gt=5, cache='off', block_s=0.5)
    # ---- a run that is cancelled
    real_run = RP.run

    def waiting(project=None, engine=None, settings=None, variant=None, progress=None, cancel=None, **kw):
        progress(0.25, 'instant 5')
        while not cancel():
            time.sleep(0.01)
        return None
    monkeypatch.setattr(RP, 'run', waiting)
    assert pg.run() and pg.busy and not pg.b_run.isEnabled() and not pg.b_drive.isEnabled()
    assert wait(app, lambda: pg.status.text() == 'instant 5', 20) and pg.bar.value() == 250
    assert not pg.drive() and not pg.compute_yield()            # one thing at a time
    assert pg.cancel() and not pg.busy and pg.status_text == 'Cancelled' and pg.result is None
    assert pg.b_run.isEnabled() and pg.b_drive.isEnabled() and pg.b_cancel.isHidden()
    # ---- a real run on the synthetic drive
    monkeypatch.setattr(RP, 'run', real_run)
    assert pg.run()
    assert wait(app, lambda: pg.result is not None and not pg.busy, 180), pg.status_text
    res = pg.result
    assert 'instants in' in pg.status.text() and pg.region_table.rowCount() > 0 and pg.cls_pick.count() > 0
    assert not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled()
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)                      # the design's cameras: not what the study reads
    pg._set_scene('seeds 3', seeds=[3])                         # the scene set: what to drive, not what was evaluated
    assert pg.result is res and not pg.stale and not pg.badge_shown()
    del heard[:]
    pg._set('min gt', min_gt=6)
    assert heard == [{study('rig_perception')}] and pg.stale and pg.badge_shown() and 'Run again' in pg.status.text()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    assert any(x.endswith('rig_perception.json') for x in pg.export(str(tmp_path / 'exp')))
    # a result handed over by an approved plan's step (ui.assistant's older call): the page's own, current
    r2 = RP.run(store.project.snapshot(), settings=pg.settings, detector=pg.detector)
    pg._thread_done(pg._gen, ('rig_perception', ((store.project, pg._key()), r2)))
    assert pg.result is r2 and not pg.stale and not pg.badge_shown()
    pg._thread_done(pg._gen, ('rig_perception', ((object(), 'k'), res)))
    assert pg.result is r2
    # ---- the yield: a job of this project
    assert pg.compute_yield()
    assert wait(app, lambda: pg.yield_doc is not None, 60) and pg.yield_table.rowCount() > 0
    # ---- the scene set's drives
    gate = threading.Event()

    def fake_drives(project, st, out_dir=None, progress=None, cancel=None, runner=None, python=None):
        progress(0.5, 'drive 1 of 1')
        gate.wait(30)
        return {'states': {'d1': 'ok'}, 'errors': {}, 'recordings': [{'path': b, 'rig': 'Rig B'}]}
    monkeypatch.setattr(PS, 'run', fake_drives)
    assert pg.drive() and pg.drive_busy and not pg.b_run.isEnabled() and not pg.b_cancel.isHidden()
    job = pg.jobs.by_kind(JOB_DRIVE)
    assert job is not None and job.generation is None           # the drives are folders: not bound to the project
    assert wait(app, lambda: pg.status.text() == 'drive 1 of 1', 20)
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and pg.recs.count() == 0 and pg.cls_pick.count() == 0
    assert not pg.drive_busy and pg.yield_doc is None and pg.yield_table.rowCount() == 0
    assert not pg.drive()                                       # (the old one is still driving: one at a time)
    gate.set()
    assert wait(app, lambda: not pg.jobs.jobs, 30)
    pump(app, 0.05)
    assert RP.settings_of(store.project).recordings == [] and store.undo.count() == 0
    assert pg.drive()                                           # for the project that is open: its drives are taken
    assert wait(app, lambda: not pg.drive_busy, 30)
    assert [r['path'] for r in pg.settings.recordings] == [b] and '1 of 1 drives ready' in pg.status.text()
    assert pg.recs.count() == 1 and pg.b_run.isEnabled() and store.undo.count() == 1
    store.changed.disconnect(heard.append)
    _keeps_its_minimum(app, pg, pg.panes)


# ============================================================================================ in the window
@pytest.mark.slow
def test_converted_pages_in_the_window(app, win):
    """The pages as the main window builds them: on the base (or keeping its size rules), their runs in the window's
    job list, the assistant's page guide reading done / stale off them, and nothing squeezed at 1024 × 600."""
    from vantage.assistant import page_guide as PG
    from vantage.core import fleet_twin as FT
    from vantage.ui.pagebase import PageBase
    st = win.store
    st.set_project(_twin_project())
    assert wait(app, lambda: win.ctx.analysis.result is not None, 90)
    settle(app, win)
    for name, based in (('automation', False), ('optimiser', False), ('fleet_twin', True), ('designer', True),
                        ('detection', True), ('rig_perception', True)):
        win.set_page(name)
        pump(app, 0.1)
        pg = win.page(name)
        assert isinstance(pg, PageBase) is based and pg.honest_size, name
        assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored, name
        if based:
            assert pg.jobs is win.jobman, name
        state = PG.page_state(name, st.project, win)
        assert state['opened'] and state['status'] in PG.STATUSES and not state['stale'], (name, state['status'])
        win.resize(1024, 600)
        pump(app, 0.15)
        panes = pg.panes if based else [pg.main] if name == 'automation' else [pg.centre, pg.right]
        for pane in panes:
            need = pane.minimumSizeHint()
            assert _in_scroll_area(pane) and pane.width() >= need.width() and pane.height() >= need.height(), name
        win.resize(1366, 768)
        pump(app, 0.05)
    # the fleet twin: worked out by itself while it shows, done; a setting marks it, undo clears it
    win.set_page('fleet_twin')
    pg = win.page('fleet_twin')
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 120)
    assert PG.page_state('fleet_twin', st.project, win)['status'] == 'done'
    pg.timer.setInterval(600000)
    settle(app, win)
    runs = win.ctx.analysis.runs
    pg.fields['horizon_days'].committed.emit(500.0)
    assert FT.settings_of(st.project).horizon_days == 500 and pg.badge_shown()
    state = PG.page_state('fleet_twin', st.project, win)
    assert state['status'] == 'stale' and state['stale'] and state['has_result']
    settle(app, win)
    assert win.ctx.analysis.runs == runs                        # the twin's own setting: no coverage analysis
    st.undo.undo()
    pump(app, 0.05)
    assert PG.page_state('fleet_twin', st.project, win)['status'] == 'done' and not pg.badge_shown()
    pg.timer.setInterval(pg.auto_delay_ms)
    # the pages that run only from their button say so, and are not started by showing them
    for name in ('designer', 'detection', 'rig_perception'):
        assert not win.page(name).busy and PG.page_state(name, st.project, win)['status'] in \
            ('never_run', 'needs', 'ready'), name
    win.set_page('viewports')
    settle(app, win)
    st.undo.setClean()
