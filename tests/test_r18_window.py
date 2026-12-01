"""Round 18, package W1: the window on top of the page base.

Part 1's window fixes (a cancelled tolerance study, every page's shutdown at teardown) and the window features: the
study dashboard, the job centre, side-by-side variants, the compact mode for small screens and the first-run tour.

Every test here builds a window or a widget: gui; slow where its own call takes more than about 3 s."""
import os
import tempfile
import threading
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QRect, Qt
from PyQt6.QtWidgets import QApplication, QWidget

from vantage.core import samples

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


def _window(app, size=(1366, 768)):
    from vantage.ui.mainwindow import MainWindow
    w = MainWindow(samples.tigor_sample_project(), soft_3d=True)
    w.resize(*size)
    w.show()
    assert wait(app, lambda: w.ctx.analysis.result is not None, 90)
    settle(app, w)
    return w


def _close(app, w):
    settle(app, w)
    w.cancel_jobs()
    w.store.undo.setClean()
    w.close()
    w.deleteLater()
    _delete_now(app)


@pytest.fixture(scope='module')
def win(app):
    w = _window(app)
    yield w
    _close(app, w)
    assert sip.isdeleted(w)


# ============================================================================================ part 1: window fixes
def test_a_tolerance_study_cancelled_before_its_first_sample_is_safe(app, win):
    msgs = []
    win.ctx.message.connect(msgs.append) if hasattr(win.ctx.message, 'connect') else None
    log = len(win.store.project.log)
    win._tolerance_done(None)                       # (raised on len(result.blind))
    assert win.msg_label.text() == 'Tolerance study cancelled' and len(win.store.project.log) == log


class PlainPage(QWidget):
    """A page not built on the base that starts a job of its own and stops it in shutdown()."""

    def __init__(self, win):
        super().__init__()
        self.gate = threading.Event()
        self.got = []
        self.shut = 0
        self.job = win.jobman.start('Plain page job', lambda p, c: (self.gate.wait(10), 'late')[1], self.got.append,
                                    owner=self)

    def shutdown(self):
        self.shut += 1
        self.gate.set()


@pytest.mark.slow
def test_teardown_shuts_every_page_that_has_a_shutdown(app):
    w = _window(app)
    pg = PlainPage(w)
    w.pages.addWidget(pg)
    w._page_widgets['plain'] = pg
    base = w.page('risk_coverage')
    assert wait(app, lambda: pg.job.status == 'running')
    w.store.undo.setClean()
    w.close()
    assert pg.shut == 1 and base._shut and pg.job.cancelled
    pump(app, 0.3)
    assert pg.got == []                             # the job's result was not delivered into the closing page
    w.deleteLater()
    _delete_now(app)
    assert sip.isdeleted(w) and sip.isdeleted(pg)


# ============================================================================================ A: the study dashboard
class FakeSettings:
    def __init__(self, **kv):
        self.kv = kv

    def value(self, k, default=None, type=None):
        return self.kv.get(k, default)


def _fake_win(pages=None, **ctx):
    ctx.setdefault('settings', FakeSettings())
    return SimpleNamespace(_page_widgets=pages or {}, ctx=SimpleNamespace(**ctx), _jobs={}, jobman=None)


def _gated_page():
    """A page on the base whose study waits for a gate (it stands in for a study's page)."""
    from vantage.ui.pagebase import PageBase, Section

    class Gated(PageBase):
        title = 'Gated study'
        depends = {Section.VARIANT}
        auto = False

        def init_state(self):
            self.gate = threading.Event()
            self.gate.set()

        def compute(self, snapshot, engine, progress, cancel):
            self.gate.wait(20)
            return None if cancel() else {'cams': len(snapshot.variant.cameras)}

        def describe(self, result):
            return f'{result["cams"]} cameras checked'
    return Gated


def test_one_function_decides_a_study_state_from_its_page(app):
    """The first source: a page built on the base (busy, error, result, stale)."""
    from vantage.core import studies as ST
    from vantage.ui import dashboard as D
    from vantage.ui.store import ProjectStore
    store = ProjectStore(samples.tigor_sample_project())
    pg = _gated_page()(SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None))
    win = _fake_win({'power': pg})
    power = ST.get('power')

    def state():
        return D.study_state(power, store.project, win)
    st = state()
    assert set(st) >= {'id', 'label', 'page', 'state', 'summary', 'seconds', 'source', 'error', 'needs_you',
                       'can_run', 'can_cancel', 'can_open'}
    assert (st['state'], st['source'], st['summary'], st['seconds']) == (D.NEVER, 'page', '', None)
    assert st['can_run'] and st['can_open'] and not st['needs_you'] and not st['can_cancel']
    pg.gate.clear()
    assert pg.run()
    st = state()
    assert st['state'] == D.RUNNING and st['can_cancel'] and not st['can_run']
    pg.gate.set()
    assert wait(app, lambda: not pg.busy)
    st = state()
    assert (st['state'], st['summary']) == (D.CURRENT, '6 cameras checked') and st['seconds'] is not None
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.02)
    assert state()['state'] == D.STALE and state()['summary'] == '6 cameras checked'
    store.undo.undo()
    assert state()['state'] == D.CURRENT

    def boom(snapshot, engine, progress, cancel):
        raise ValueError('no converter')
    pg.compute = boom
    assert pg.run() and wait(app, lambda: not pg.busy)
    st = state()
    assert st['state'] == D.FAILED and st['error'].startswith('ValueError: no converter') and st['can_run']
    # waiting in a lane: queued, not running
    del pg.compute
    pg.gate.clear()
    blocker = pg.jobs.start('In the lane', lambda p, c: (pg.gate.wait(20), 1)[1], lane='studies')
    assert wait(app, lambda: blocker.status == 'running')
    assert pg.run_in_lane('studies') and pg.queued() and state()['state'] == D.QUEUED
    assert 'job_lane' not in pg.__dict__ and type(pg).job_lane == ''
    pg.gate.set()
    assert wait(app, lambda: not pg.busy and not pg.jobs.jobs) and state()['state'] == D.CURRENT
    pg.shutdown()


def test_a_study_state_from_the_page_guide_the_cache_and_nothing_computed(app, monkeypatch):
    """The other sources: page_guide.page_state for a page not on the base, then the module's look-up-only cache;
    and drawing the whole list computes no study."""
    from vantage.core import harness, imaging_radar, materials
    from vantage.core import studies as ST
    from vantage.ui import dashboard as D
    project = samples.tigor_sample_project()
    # ---- the page guide: the blind volume's controller on the app context
    ctl = SimpleNamespace(result=None, busy=False, stale=False)
    win = _fake_win(volume=ctl)
    vol = ST.get('volume')
    assert D.study_state(vol, project, win)['state'] == D.NEVER
    ctl.busy = True
    st = D.study_state(vol, project, win)
    assert (st['state'], st['source']) == (D.RUNNING, 'guide') and not st['can_run']
    ctl.busy, ctl.result = False, SimpleNamespace(seconds=1.25)
    st = D.study_state(vol, project, win)
    assert (st['state'], st['source']) == (D.CURRENT, 'guide')
    ctl.stale = True
    assert D.study_state(vol, project, win)['state'] == D.STALE
    # ---- the cache: only a piece that looks up, never one that computes on a miss
    for mod, name, pure in ((harness, 'cached', False), (materials, 'cached_run', False),
                            (imaging_radar, 'cached_run', False)):
        assert D.lookup_only(getattr(mod, name)) is pure, mod.__name__
    for sid in ('sotif', 'fea', 'critical', 'resolution', 'motion', 'traffic', 'cleaning', 'lidar_patterns'):
        assert D.lookup_only(ST.get(sid).cached), sid
    traffic = ST.get('traffic')
    held = {}

    def cached(project, settings=None, variant=None):
        return held.get('result')
    monkeypatch.setitem(traffic._found, 'cached', ('cached', cached))
    monkeypatch.setitem(traffic._found, 'summary', ('summary', lambda r: {'headline': 'five traffic scenes'}))
    st = D.study_state(traffic, project, win)
    assert (st['state'], st['source'], st['can_open']) == (D.NEVER, 'none', True)    # (its page: round 18's)
    held['result'] = SimpleNamespace(seconds=4.5)
    st = D.study_state(traffic, project, win)
    assert (st['state'], st['source'], st['summary'], st['seconds']) == (D.CURRENT, 'cache', 'five traffic scenes',
                                                                         4.5)
    # ---- the whole list: no run() of any study is called, nor the caches that compute
    def never(project=None, *a, **k):
        raise AssertionError('a study was computed to draw the dashboard')
    for s in ST.all():
        monkeypatch.setitem(s._found, 'run', ('run', never))
    for mod in (harness, materials, imaging_radar):
        monkeypatch.setattr(mod, 'run', never)
    states = D.all_states(project, win)
    assert [s['id'] for s in states] == list(ST.REGISTRY) and all(s['state'] in D.STATES for s in states)
    c = D.counts(states)
    assert sum(c[k] for k in D.STATES) == len(states) and 'need you' in D.counts_text(c)
    # ---- what never starts from the dashboard, and why
    by = {s['id']: s for s in states}
    for sid, word in (('campaign', 'CARLA'), ('sim', 'CARLA'), ('drivelog', 'recorded drive'),
                      ('detection', 'recorded drive'), ('automation', 'your own commands'),
                      ('redrive', 'Log replay'), ('designer', 'paid API'), ('dataset', 'folder')):
        assert word in by[sid]['needs_you'] and not by[sid]['can_run'], sid
    assert D.needs_you(ST.get('coverage'), {'missing': [{'text': 'a lidar', 'how': 'Vehicle ▸ Add lidar'}]}) == \
        'needs a lidar (Vehicle ▸ Add lidar)'
    assert D.run_kind(ST.get('power')) == 'sync' and D.run_kind(ST.get('risk_coverage')) == 'base'
    assert D.run_kind(ST.get('suspension')) == 'generic' and D.run_kind(ST.get('redrive')) == ''
    assert D.run_kind(ST.get('traffic')) == 'base'                  # (round 18 gave it a page)
    # ---- dependency order: nothing needed, then an engine, then the coverage analysis' result
    order = D.run_order(['resolution', 'risk_coverage', 'timing', 'no_such_study', 'timing'])
    assert order == ['timing', 'risk_coverage', 'resolution']
    line = D.one_line({'cameras': 6, 'worst_px': 3.14159, 'ok': True, 'schema': 1})
    assert line == 'cameras 6 · worst px 3.14 · ok yes'
    assert D.one_line('  two\n lines ') == 'two lines' and D.one_line(None) == ''


def test_a_lane_with_a_limit_runs_a_few_at_a_time(app):
    from vantage.ui.jobs import QUEUED, RUNNING, JobManager
    jm = JobManager()
    jm.set_lane_limit('studies', 2)
    gate = threading.Event()
    done = []
    jobs = [jm.start(f'Study {i}', lambda p, c: (gate.wait(20), 1)[1], done.append, lane='studies') for i in range(4)]
    assert wait(app, lambda: sum(j.status == RUNNING for j in jobs) == 2)
    pump(app, 0.1)
    assert [j.status for j in jobs] == [RUNNING, RUNNING, QUEUED, QUEUED] and jm.lane_limit('other') == 1
    assert jm.cancel(jobs[2]) and jobs[3].status == QUEUED            # the queue keeps its order
    gate.set()
    assert wait(app, lambda: not jm.jobs) and len(done) == 4 and jm.last_of(kind='') is None
    assert jm.last_of(owner=None) is None


@pytest.mark.slow
def test_the_dashboard_lists_runs_and_cancels_studies(app, win):
    from vantage.core import studies as ST
    from vantage.ui import dashboard as D
    st, an, jm = win.store, win.ctx.analysis, win.jobman
    settle(app, win)
    runs, hist, built = an.runs, len(jm.history), set(win._page_widgets)
    dash = win.show_dashboard()
    pump(app, 0.4)
    # ---- opening it runs nothing and builds no study's page
    assert win.page_name() == 'dashboard' and dash is win.page('dashboard') and dash.isVisible()
    assert not jm.jobs and len(jm.history) == hist and an.runs == runs
    assert set(win._page_widgets) == built | {'dashboard'} and not dash.runner.pending and not dash.runner.active
    assert dash.table.rowCount() == len(ST.REGISTRY) == len(dash.states)
    assert dash.state_of('power')['state'] == D.NEVER and dash.state_of('power')['can_run']
    assert dash.state_of('campaign')['needs_you'] and not dash.b_run_stale.isEnabled() and dash.b_run_all.isEnabled()
    row = dash._row_ids.index('campaign')
    assert dash.table.item(row, 2).text().startswith('Needs you: needs a CARLA server')
    assert not dash._buttons['campaign']['run'].isEnabled() and dash._buttons['campaign']['open'].isEnabled()
    assert win.studies_btn.text().startswith('Studies') and 'Studies' in win.actions_by_id['dashboard'].text()
    # ---- a study on the spot: Run makes it current, with its summary and time
    dash._buttons['power']['run'].click()
    assert wait(app, lambda: not dash.runner.pending and not dash.runner.active, 60)
    dash.refresh()
    s = dash.state_of('power')
    assert (s['state'], s['source']) == (D.CURRENT, 'page') and s['summary'] and s['seconds'] is not None
    assert win.page_name() == 'dashboard' and 'power' in win._page_widgets
    assert dash.table.item(dash._row_ids.index('power'), 1).text() == 'Current'
    # ---- what needs the user is never queued
    assert dash.runner.queue(['campaign', 'drivelog', 'automation', 'optimiser', 'sim', 'designer']) == []
    # ---- a page on a worker, a page of milliseconds (SyncPage: on the spot), a page that reads the coverage analysis:
    #      in dependency order, the workers' through the lane (round 18 gave compute_links and resolution their pages)
    took = dash.runner.queue(['resolution', 'compute_links', 'risk_coverage'])
    assert took == ['risk_coverage', 'compute_links', 'resolution']
    dash.refresh()
    assert {dash.state_of(i)['state'] for i in took} <= {D.QUEUED, D.RUNNING, D.CURRENT}
    assert dash.b_cancel_all.isEnabled()
    assert wait(app, lambda: not dash.runner.pending and not dash.runner.active, 240)
    dash.refresh()
    assert [dash.state_of(i)['state'] for i in took] == [D.CURRENT] * 3, [dash.state_of(i) for i in took]
    assert [dash.state_of(i)['source'] for i in took] == ['page', 'page', 'page']
    assert all(dash.state_of(i)['summary'] for i in took) and not dash.runner.failed
    laned = [j for j in jm.history[hist:] if j.lane == D.LANE]
    assert len(laned) == 2 and jm.lane_limit(D.LANE) == D.LANE_LIMIT
    assert win.page('risk_coverage').job_lane == ''                    # the lane was for that run only
    # ---- an edit: what was current is out of date; Run out of date runs it again
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.03)
    settle(app, win)
    dash.refresh()
    assert dash.state_of('risk_coverage')['state'] == D.STALE and dash.state_of('power')['state'] == D.STALE
    assert dash.state_of('resolution')['state'] == D.STALE             # (its page holds the design before)
    assert dash.b_run_stale.isEnabled() and 'Run out of date (' in dash.b_run_stale.text()
    assert wait(app, lambda: 'out of date' in win.studies_btn.text(), 10)
    took = dash.run_stale()
    assert set(took) >= {'power', 'risk_coverage', 'resolution'}
    assert wait(app, lambda: not dash.runner.pending and not dash.runner.active, 240)
    dash.refresh()
    assert all(dash.state_of(i)['state'] == D.CURRENT for i in took)
    st.undo.undo()
    settle(app, win)
    # ---- Cancel: out of the queue, and a run in progress
    ev = win.page('event_camera')                   # about half a minute on the sample
    assert dash.runner.queue(['event_camera']) == ['event_camera']
    assert wait(app, lambda: ev.busy, 30)
    dash.refresh()
    s = dash.state_of('event_camera')
    assert s['state'] in (D.RUNNING, D.QUEUED) and s['can_cancel']
    assert dash._buttons['event_camera']['cancel'].isVisibleTo(dash)
    dash._buttons['event_camera']['cancel'].click()
    assert not ev.busy and not dash.runner.owns('event_camera')
    dash.runner.pending.append('sotif')
    assert dash.runner.cancel('sotif') and not dash.runner.pending
    # ---- Open goes to the study's page; the filters
    dash.set_filter('needs')
    assert 0 < dash.table.rowCount() < len(ST.REGISTRY) and 'campaign' in dash._row_ids
    assert 'power' not in dash._row_ids
    dash.set_filter('all')
    assert dash.open_study('power') and win.page_name() == 'power' and not dash.open_study('suspension')
    win.set_page('viewports')
    win.cancel_jobs()
    settle(app, win)


# ============================================================================================ B: the job centre
@pytest.mark.slow
def test_the_job_centre_lists_cancels_and_copies(app, win):
    from vantage.ui.jobs import CANCELLED, FAILED, QUEUED, RUNNING
    from vantage.ui.jobcentre import EXTERNAL
    jm = win.jobman
    win.set_page('viewports')
    settle(app, win)
    assert win.job_centre is None or not win.job_centre.isVisible()
    jc = win.show_job_centre()
    assert jc.isVisible() and win.rect().contains(jc.geometry()) and jc is win.job_centre
    power = win.page('power')
    gate = threading.Event()

    def work(progress, cancel):
        progress(0.4, 'reading the drive')
        while not gate.is_set() and not cancel():
            time.sleep(0.005)
        return None if cancel() else 1
    a = jm.start('A long job', work, owner=power, lane='centre')
    b = jm.start('Behind it', work, owner=power, lane='centre')

    def boom(progress, cancel):
        raise RuntimeError('the detector is not installed\nsecond line')
    bad = jm.start('A job that fails', boom, None, lambda m: None, kind='validation')
    assert wait(app, lambda: bad.status == FAILED and a.frac > 0.3)
    jc.refresh()
    by = {r['title']: r for r in jc.rows}
    assert by['A long job']['status'] == RUNNING and by['A long job']['page'] == 'power'
    assert by['Behind it']['status'] == QUEUED and by['A job that fails']['status'] == FAILED
    titles = [r['title'] for r in jc.rows]
    assert titles.index('A long job') < titles.index('Behind it') < titles.index('A job that fails')
    i = titles.index('A long job')
    assert jc.table.item(i, 1).text() == 'reading the drive' and jc._widgets[i]['bar'].value() == 400
    assert jc._widgets[i]['page'].text() == 'Power budget' and 'cancel' in jc._widgets[i]
    assert '1 running · 1 queued' in jc.count.text() and jc.b_cancel_all.isEnabled()
    # a failed job: its error, and Copy takes the whole of it
    f = titles.index('A job that fails')
    assert jc.table.item(f, 1).text() == 'Failed: RuntimeError: the detector is not installed'
    assert 'cancel' not in jc._widgets[f]
    jc._widgets[f]['copy'].click()
    assert QApplication.clipboard().text() == bad.error and 'second line' in bad.error and 'Traceback' in bad.error
    # Cancel per job: the queued one ends at once, the running one is told
    jc._widgets[titles.index('Behind it')]['cancel'].click()
    assert b.status == CANCELLED and a.status == RUNNING
    # the page that started it, one click away
    jc._widgets[[r['title'] for r in jc.rows].index('A long job')]['page'].click()
    assert win.page_name() == 'power'
    jc.cancel_all()
    assert wait(app, lambda: not jm.jobs) and a.status == CANCELLED
    jc.refresh()
    assert not jc.b_cancel_all.isEnabled() and {'A long job', 'Behind it'} <= {r['title'] for r in jc.rows}
    # ---- work outside the manager: listed from the flag the app keeps for it
    ctl = win.ctx.volume
    was = ctl.busy
    try:
        ctl.busy = True
        jc.refresh()
        ext = [r for r in jc.rows if r['status'] == EXTERNAL]
        assert [r['page'] for r in ext] == ['volume'] and ext[0]['job'] is None and ext[0]['title'] == 'Blind volume'
    finally:
        ctl.busy = was
    jc.refresh()
    assert not [r for r in jc.rows if r['status'] == EXTERNAL]
    # ---- the status bar: the Jobs button toggles it, a click on the job text opens it
    win.jobs_btn.click()
    assert not jc.isVisible()
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QMouseEvent
    QApplication.sendEvent(win.job_label, QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(3, 3), QPointF(3, 3),
                                                      Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                                                      Qt.KeyboardModifier.NoModifier))
    assert jc.isVisible() and QApplication.activeModalWidget() is None
    win.toggle_job_centre()
    assert not jc.isVisible()
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ C: variants side by side
def _result(count, dens, blind=0.0):
    ny, nx = count.shape
    grid = SimpleNamespace(nx=nx, ny=ny, cell=0.5, x0=0.0, y0=0.0, roi=np.ones((ny, nx), bool),
                           body=np.zeros((ny, nx), bool))
    return SimpleNamespace(grid=grid, count=count, best_dens=dens,
                           metrics={'blind_m2': blind, 'covered_pct': 100.0 - blind, 'multi_pct': 50.0,
                                    'min_density': 3.0, 'min_ok_pct': 90.0, 'target_ok_pct': 60.0,
                                    'in_focus_pct': 100.0})


import numpy as np      # noqa: E402  (used by the plain-function test below)


def test_side_by_side_figures_are_plain_functions():
    from vantage.ui import compare_pair as CP
    ca = np.array([[1, 1, 0, 0], [1, 1, 1, 0]])
    cb = np.array([[1, 0, 1, 0], [1, 1, 2, 0]])
    da = np.array([[4.0, 4.0, 0.0, 0.0], [4.0, 4.0, 4.0, 0.0]])
    db = np.array([[4.2, 0.0, 3.0, 0.0], [6.0, 2.0, 4.0, 0.0]])
    ra, rb = _result(ca, da, blind=0.75), _result(cb, db, blind=0.5)
    d = CP.diff_cells(ra, rb)
    assert d['cells'] == {'gained': 1, 'lost': 1, 'denser': 1, 'sparser': 1, 'same': 2, 'blind': 2}
    assert sum(d['cells'].values()) == d['roi_cells'] == 8 and d['m2']['gained'] == pytest.approx(0.25)
    assert d['kind']['gained'][0, 2] and d['kind']['lost'][0, 1] and d['kind']['denser'][1, 0]
    assert 'gains 0.25 m² and loses 0.25 m²' in CP.diff_text(d)
    other = _result(np.ones((3, 3), int), np.ones((3, 3)))
    assert CP.diff_cells(ra, other) is None and CP.diff_cells(None, rb) is None
    assert 'not on the same ground grid' in CP.diff_text(None)
    # ---- every headline metric, the difference and which is better (lower blind is better, higher covered is)
    p = samples.tigor_sample_project()
    va = p.variant
    vb = next(v for v in p.variants if v.uid != va.uid and v.cameras)
    rows = {r['key']: r for r in CP.metric_rows(ra, rb, (0.04,), (0.30,), va, vb)}
    assert set(rows) >= {k for k, *_ in CP.METRICS} | {'worst_single', 'cameras', 'ports'}
    assert rows['blind_m2']['better'] == 'B' and rows['blind_m2']['delta'] == pytest.approx(-0.25)
    assert rows['covered_pct']['better'] == 'B' and rows['multi_pct']['better'] == ''
    assert rows['worst_single']['better'] == 'A' and rows['worst_single']['text_delta'] == '+0.260'
    assert rows['cameras']['better'] == '' and rows['blind_m2']['text_delta'] == '−0.250'
    assert CP.metric_rows(ra, None)[0]['text_b'] == '…' and CP.metric_rows(ra, None)[0]['better'] == ''
    # ---- camera poses, matched by tag
    import copy
    v2 = copy.deepcopy(va)
    c0, c1 = v2.cameras[0], v2.cameras[1]
    c0.x += 0.030
    c0.yaw += 5.0
    c1.yaw = (c1.yaw + 350.0) % 360.0                     # the short way round: −10°
    gone = v2.cameras.pop()
    extra = copy.deepcopy(c1)
    extra.tag = 'NEW'
    v2.cameras.append(extra)
    pr = {r['tag']: r for r in CP.pose_rows(va, v2)}
    assert pr[c0.tag]['status'] == 'moved' and pr[c0.tag]['d_mm'] == pytest.approx(30.0)
    assert pr[c0.tag]['dx'] == pytest.approx(30.0) and pr[c0.tag]['d_yaw'] == pytest.approx(5.0)
    assert pr[c1.tag]['d_yaw'] == pytest.approx(-10.0) and pr[gone.tag]['status'] == 'only A'
    assert pr['NEW']['status'] == 'only B' and pr[v2.cameras[2].tag]['status'] == 'same'
    assert list(pr)[-1] == 'NEW'
    # ---- the studies: only where both variants have a result in a look-up-only cache (none here, none computed).
    # Earlier tests in the same process may have run a study on both sample variants (same uids, same cameras), so
    # the caches are emptied first.
    from vantage.core import studies as ST
    for s in ST.all():
        if s.clear_cache is not None:
            s.clear_cache()
    assert CP.study_rows(p, va, vb) == []


@pytest.mark.slow
def test_the_compare_page_shows_two_variants_side_by_side(app, win):
    st = win.store
    win.set_page('compare')
    cp = win.page('compare')
    nv = len(st.project.variants)
    assert cp.tabs.count() == 2 and cp.tabs.tabText(1) == 'Side by side' and cp.tabs.currentIndex() == 0
    assert wait(app, lambda: sum(cp.results.get(v.uid) is not None for v in st.project.variants) == nv, 300)
    assert wait(app, lambda: len(cp.worsts) == nv, 300)
    runs = win.ctx.analysis.runs
    hist = len(win.jobman.history)
    pair = cp.show_pair()
    pump(app, 0.4)
    assert cp.tabs.currentIndex() == 1 and pair.isVisible()
    assert pair.a_uid == st.project.active_uid and pair.b_uid not in (None, pair.a_uid)
    assert pair.combo_a.count() == nv == pair.combo_b.count()
    # the figures come from the results the page already holds: nothing new is computed
    assert len(win.jobman.history) == hist and not win.jobman.of(cp) and win.ctx.analysis.runs == runs
    a, b = pair.plans
    assert a.scale == pytest.approx(b.scale) and tuple(a.centre) == pytest.approx(tuple(b.centre))
    assert pair.diff is not None and pair.diff_map._img is not None
    assert sum(pair.diff['cells'].values()) == pair.diff['roi_cells'] > 0
    assert 'gains' in pair.diff_note.text() and pair.t_metrics.rowCount() == len(pair.metrics) >= 8
    ra, rb = cp.results[pair.a_uid], cp.results[pair.b_uid]
    blind = next(m for m in pair.metrics if m['key'] == 'blind_m2')
    assert blind['a'] == pytest.approx(ra.metrics['blind_m2']) and blind['b'] == pytest.approx(rb.metrics['blind_m2'])
    assert blind['better'] == ('' if abs(blind['delta']) < 5e-4 else 'A' if blind['delta'] > 0 else 'B')
    assert pair.t_poses.rowCount() == len(pair.poses) > 0 and isinstance(pair.studies, list)
    # Swap exchanges them; the difference changes sign
    gained, lost = pair.diff['cells']['gained'], pair.diff['cells']['lost']
    pair.b_swap.click()
    pump(app, 0.2)
    assert (pair.diff['cells']['gained'], pair.diff['cells']['lost']) == (lost, gained)
    assert pair.titles[0].text().startswith('A · ') and pair.diff_title.text().startswith('Difference: ')
    # another project: the tab follows (its variants, no stale uid)
    cp.tabs.setCurrentIndex(0)
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ D: the compact layout
def _panels(w):
    """The window's top-level panels that show now: the bars, the page area and the docks in front."""
    out = {'menu': w.menuBar(), 'toolbar': w.toolbar, 'status': w.statusBar(), 'page': w.pages}
    for k, d in w.docks.items():
        if not d.isHidden() and not d.isFloating() and not d.visibleRegion().isEmpty():
            out[f'dock {k}'] = d
    return out


def _clipped_or_overlapping(w):
    bad = []
    rects = {k: QRect(x.mapTo(w, QPoint(0, 0)), x.size()) for k, x in _panels(w).items()}
    for k, r in rects.items():
        if not w.rect().contains(r):
            bad.append(f'{k} {r.getRect()} leaves the window {w.rect().getRect()}')
    keys = list(rects)
    for i, k in enumerate(keys):
        for k2 in keys[i + 1:]:
            if rects[k].intersects(rects[k2]):
                bad.append(f'{k} {rects[k].getRect()} overlaps {k2} {rects[k2].getRect()}')
    return bad


@pytest.mark.slow
def test_the_window_is_usable_at_1024_by_600(app, win):
    from vantage.ui import compact as C
    from vantage.ui.pagebase import PageBase
    assert win.size().width() == 1366 and not win.compact.on and win.compact.mode == 'auto'
    assert win._search_action.isVisible() and not win.tabifiedDockWidgets(win.docks['outliner'])
    win.set_page('viewports')
    win.resize(1024, 600)
    assert wait(app, lambda: win.compact.on, 5)
    pump(app, 0.4)
    d = win.docks
    try:
        # the side panels as tabs, the analysis panels as a row of tabs, the toolbar shorter
        assert win.tabifiedDockWidgets(d['outliner']) == [d['library']]
        assert win.tabifiedDockWidgets(d['inspector']) == [d['camview']]
        assert not win._search_action.isVisible() and not win.time_label.isVisibleTo(win)
        assert win.bottom.stack.isHidden() and d['bottom'].height() <= 40 and win.bottom.tabs.isVisibleTo(win)
        for name in ('viewports', 'dashboard', 'risk_coverage', 'power', 'compare'):
            win.set_page(name)
            pump(app, 0.5)
            assert (win.width(), win.height()) == (1024, 600), name
            hint = win.minimumSizeHint()
            assert hint.width() <= 1024 and hint.height() <= 600, (name, hint.width(), hint.height())
            assert _clipped_or_overlapping(win) == [], name
            pg = win.page(name)
            assert pg.isVisible() and pg.width() <= win.pages.width() and pg.height() <= win.pages.height(), name
            if isinstance(pg, PageBase):
                # Run (where the page has one), the status line and the badge's place stay in view
                for part in ([pg.b_run] if pg.has_run else []) + [pg.status, pg.footer]:
                    r = QRect(part.mapTo(win, QPoint(0, 0)), part.size())
                    assert part.isVisibleTo(win) and win.rect().contains(r), (name, r.getRect())
                assert pg.side_scroll.width() <= pg.side.width(), name
        # the toolbar fits: nothing went into its overflow menu
        ext = win.toolbar.findChild(QWidget, 'qt_toolbar_ext_button')
        assert ext is None or not ext.isVisible()
        # ---- the analysis panels: a click on a tab opens them, a click on the open tab closes them
        win.set_page('viewports')
        pump(app, 0.3)
        tabs = win.bottom.tabs
        tabs.tabBarClicked.emit(tabs.currentIndex())
        pump(app, 0.3)
        assert win.compact.bottom_open and not win.bottom.stack.isHidden() and d['bottom'].height() > 100
        assert _clipped_or_overlapping(win) == []
        tabs.tabBarClicked.emit(tabs.currentIndex())
        pump(app, 0.3)
        assert not win.compact.bottom_open and win.bottom.stack.isHidden() and d['bottom'].height() <= 40
        win.bottom.show_tab('log' if win.bottom.keys[tabs.currentIndex()] != 'log' else 'issues')
        pump(app, 0.3)
        assert win.compact.bottom_open                  # a tab shown from elsewhere opens them too
        win.compact.set_bottom_open(False)
        # the job text in the status bar is shorter and has no bar beside it
        gate = threading.Event()
        job = win.jobman.start('A job with a long name that would not fit a small status bar', lambda p, c:
                               gate.wait(20))
        assert wait(app, lambda: win.job_label.isVisibleTo(win))
        assert not win.job_bar.isVisibleTo(win) and win.job_pct.isVisibleTo(win)
        assert _clipped_or_overlapping(win) == [] and win.minimumSizeHint().width() <= 1024
        gate.set()
        assert wait(app, lambda: not job.active)
    finally:
        win.resize(1366, 768)
    # ---- back at a full size: the full layout again
    assert wait(app, lambda: not win.compact.on, 5)
    pump(app, 0.4)
    assert not win.tabifiedDockWidgets(d['outliner']) and not win.tabifiedDockWidgets(d['inspector'])
    assert win._search_action.isVisible() and not win.bottom.stack.isHidden() and d['bottom'].height() > 100
    assert all(not d[k].isHidden() for k in ('outliner', 'library', 'inspector', 'camview'))
    assert _clipped_or_overlapping(win) == []
    # ---- View ▸ Compact layout: Always / Never, remembered in the settings
    win.actions_by_id['compact_on'].trigger()
    pump(app, 0.3)
    assert win.compact.on and win.compact.mode == 'on' and win.ctx.settings.value(C.KEY) == 'on'
    assert win.actions_by_id['compact_on'].isChecked() and not win.actions_by_id['compact_auto'].isChecked()
    assert C.CompactLayout(win).mode == 'on'            # (what a new window would read)
    win.set_compact_mode('off')
    win.resize(1024, 600)
    pump(app, 0.4)
    assert not win.compact.on                           # Never: the full layout whatever the size
    win.resize(1366, 768)
    win.set_compact_mode('auto')
    pump(app, 0.4)
    assert not win.compact.on and win.ctx.settings.value(C.KEY) == 'auto'
    with pytest.raises(ValueError):
        win.compact.set_mode('sometimes')
    settle(app, win)


# ============================================================================================ E: the first-run tour
@pytest.mark.slow
def test_the_first_run_tour(app, win):
    from vantage.ui import tour as T
    s = win.ctx.settings
    s.remove(T.SEEN_KEY)
    win.set_page('viewports')
    settle(app, win)
    assert win.tour is None                             # a window built by a test never shows it by itself
    assert 'Show the tour' == win.actions_by_id['tour'].text()
    t = win.start_tour()
    pump(app, 0.4)
    assert t is win.tour and t.active and t.index == 0 and t.step.key == 'pages'
    assert QApplication.activeModalWidget() is None     # nothing waits on it
    seen = []
    while t.active:
        step = t.step
        seen.append(step.key)
        card = QRect(t.card.mapTo(win, QPoint(0, 0)), t.card.size())
        assert t.card.isVisibleTo(win) and win.rect().contains(card), (step.key, card.getRect())
        assert t.ring.isVisibleTo(win) and t.ring.width() > 8 and t.ring.height() > 8, step.key
        assert not card.contains(t.ring.geometry()), step.key
        assert t.card.text.text() == step.text and step.text.count('.') <= 2 and len(step.text) < 230
        assert t.card.count.text() == f'{t.index + 1} of {len(T.STEPS)}'
        assert t.card.b_next.text() == ('Done' if t.index == len(T.STEPS) - 1 else 'Next')
        win.actions_by_id['undo'].isEnabled()           # the window underneath answers
        t.card.b_next.click()
        pump(app, 0.3)
    assert seen == ['pages', 'study', 'issues', 'studies', 'assistant', 'export'] and 5 <= len(seen) <= 7
    assert not t.card.isVisible() and not t.ring.isVisible()
    assert s.value(T.SEEN_KEY, False, type=bool) is True and T.seen(s)         # finished: seen
    assert win.offer_tour(delay_ms=0) is False
    pump(app, 0.2)
    assert not t.active
    # ---- the first start: offered once the window is up; Skip leaves it for the next start unless told
    s.remove(T.SEEN_KEY)
    assert win.offer_tour(delay_ms=0) is True
    assert wait(app, lambda: win.tour.active, 5)
    t.card.b_next.click()
    pump(app, 0.3)
    assert t.step.key == 'study' and win.page_name() == 'risk_coverage'       # it opened the page it talks about
    t.card.b_back.click()
    assert t.step.key == 'pages' and not t.card.b_back.isEnabled()
    t.card.b_skip.click()
    assert not t.active and not T.seen(s)
    win.start_tour()
    t.card.again.setChecked(True)
    t.card.b_skip.click()
    assert not t.active and T.seen(s)
    # ---- a step whose widget is missing is left out; a tour with nothing to point at does not start
    steps = (T.Step('gone', 'Gone', 'A widget that is not there.', lambda w: None),
             T.Step('broken', 'Broken', 'A target that raises.', lambda w: w.no_such_widget),
             T.Step('hidden', 'Hidden', 'A widget that is hidden.', lambda w: w.job_bar),
             T.Step('studies', 'Studies', 'The Studies button.', lambda w: w.studies_btn))
    t2 = T.Tour(win, steps)
    assert t2.start() and t2.step.key == 'studies' and t2.card.b_next.text() == 'Done'
    t2.back()
    assert t2.step.key == 'studies'                     # nothing before it to go back to
    t2.next()
    assert not t2.active
    assert T.Tour(win, steps[:3]).start() is False
    t2.close()
    win.set_page('viewports')
    s.remove(T.SEEN_KEY)
    settle(app, win)
