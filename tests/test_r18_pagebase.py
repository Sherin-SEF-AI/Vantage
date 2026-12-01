"""Round 18, package U1: the page foundation of the window.

The store's typed sections, per-study edits and design key; the JobManager; PageBase / SyncPage (a result of another
design is never shown unmarked); the main window on top of them (no coverage re-analysis for a study's setting, a
clean close, the job bar, the Issues row) and the three pilot pages.

Tiers: the store and job tests are in the fast tier; a test that builds a page or the window is marked gui, and slow
where its own call takes more than about 3 s."""
import os
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6 import sip
from PyQt6.QtCore import (QCoreApplication, QEvent, QObject, QPoint, QPointF, QRect, Qt, pyqtSignal,
                          qInstallMessageHandler)
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QSizePolicy

from vantage.core import samples
from vantage.ui import store as ST
from vantage.ui.jobs import CANCELLED, DONE, DROPPED, FAILED, QUEUED, RUNNING, JobManager
from vantage.ui.pagebase import PageBase, SyncPage
from vantage.ui.store import ProjectStore, Section, needs_coverage, study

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


@pytest.fixture()
def store(app):
    return ProjectStore(samples.tigor_sample_project())


# ============================================================================================ the store
def test_sections_are_the_old_strings():
    assert Section.VARIANT == 'variant' and 'variants' in {Section.VARIANTS} and Section.VARIANT in {'variant'}
    assert str(Section.ANALYSIS) == 'analysis' and f'{Section.RIG}' == 'rig' and study('power') == 'study:power'
    assert {s.value for s in Section} >= {'variant', 'variants', 'vehicle', 'rig', 'roi', 'obstacles', 'library',
                                          'targets', 'analysis', 'ecu', 'frame', 'streams', 'hardware'}
    # only what the coverage engine reads asks for the coverage analysis again
    assert needs_coverage({'variant'}) and needs_coverage({Section.VARIANTS}) and needs_coverage({'analysis'})
    assert needs_coverage({'vehicle'}) and needs_coverage({'rig'}) and needs_coverage({'roi', 'frame'})
    assert not needs_coverage({study('power')}) and not needs_coverage({'ecu', 'streams', 'frame', 'name'})
    assert needs_coverage({'something_new'})                    # an unknown name: assume it does


def test_edit_study_is_its_own_section_and_undoable(store):
    heard = []
    store.changed.connect(heard.append)
    rev = store.revision
    store.edit_study('power', lambda p: setattr(p.analysis, 'power', {'compute_w': 400}), 'Power · compute 400 W')
    assert heard == [{'study:power'}] and store.revision == rev + 1
    assert store.project.analysis.power == {'compute_w': 400} and store.undo.undoText() == 'Power · compute 400 W'
    store.undo.undo()
    assert store.project.analysis.power == {} and heard[-1] == {'study:power'}
    store.undo.redo()
    assert store.project.analysis.power == {'compute_w': 400}
    # the saved state is its own copy: changing the live settings afterwards does not reach the history
    store.project.analysis.power['compute_w'] = 1
    store.undo.undo()
    store.undo.redo()
    assert store.project.analysis.power == {'compute_w': 400}
    with pytest.raises(KeyError):
        store.edit_study('no_such_study', lambda p: None, 'x')
    # the whole-section edit of a page not converted yet works as before, beside it
    store.edit('analysis', lambda p: setattr(p.analysis, 'recording', {'hours': 2}), 'Recording · 2 h')
    assert heard[-1] == {'analysis'} and store.project.analysis.power == {'compute_w': 400}
    store.undo.undo()
    assert store.project.analysis.recording == {} and store.project.analysis.power == {'compute_w': 400}


def test_an_edit_copies_each_section_once(store, monkeypatch):
    calls = []

    class Counting:
        def __getattr__(self, name):
            import copy as real
            if name == 'deepcopy':
                def deepcopy(o, *a):
                    calls.append(type(o).__name__)
                    return real.deepcopy(o, *a)
                return deepcopy
            return getattr(real, name)
    monkeypatch.setattr(ST, 'copy', Counting())
    store.edit('analysis', lambda p: setattr(p.analysis, 'cell_m', 0.02), 'Cell 2 cm')
    assert calls == []                      # Project.section('analysis') is a copy already: none on top of it
    store.edit_study('power', lambda p: setattr(p.analysis, 'power', {'bus_v': 24.0}), 'Power · 24 V bus')
    assert calls == ['dict', 'dict']        # the study's settings before and after, nothing else
    store.undo.undo()
    store.undo.undo()
    assert store.project.analysis.cell_m == 0.05 and store.project.analysis.power == {}


def test_design_key_follows_the_sections_named(store):
    cam = store.variant.cameras[0]
    k_var = store.design_key({Section.VARIANT})
    k_roi = store.design_key({Section.ROI})
    k_pow = store.design_key({study('power')})
    k_all = store.design_key(None)
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert store.design_key({Section.VARIANT}) != k_var and store.design_key(None) != k_all
    assert store.design_key({Section.ROI}) == k_roi and store.design_key({study('power')}) == k_pow
    store.undo.undo()                       # back on the state the first key was taken on: the same key again
    assert store.design_key({Section.VARIANT}) == k_var and store.design_key(None) != k_all
    store.undo.redo()
    k_var2 = store.design_key({'variant'})
    assert k_var2 != k_var
    # a study's section is told by its content: a whole-'analysis' edit elsewhere leaves it, its own edit moves it
    store.edit('analysis', lambda p: setattr(p.analysis, 'recording', {'hours': 2}), 'Recording')
    assert store.design_key({study('power')}) == k_pow and store.design_key({Section.ANALYSIS}) != \
        ST.ProjectStore(samples.tigor_sample_project()).design_key({Section.ANALYSIS})
    store.edit_study('power', lambda p: setattr(p.analysis, 'power', {'bus_v': 24.0}), 'Power')
    assert store.design_key({study('power')}) != k_pow and store.design_key({'variant'}) == k_var2
    # another variant: the key of 'variant' is that variant's (the variant list changed and the active one with it)
    other = next(v for v in store.project.variants if v.uid != store.project.active_uid)
    store.edit('variants', lambda p: setattr(p, 'active_uid', other.uid), 'Switched')
    assert store.design_key({'variant'}) != k_var2
    store.undo.undo()
    assert store.design_key({'variant'}) == k_var2
    gen = store.generation
    store.set_project(samples.tigor_sample_project())
    assert store.generation == gen + 1 and store.design_key({'roi'}) != k_roi


# ============================================================================================ jobs
class FakeStore(QObject):
    project_replaced = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.generation = 0

    def replace(self):
        self.generation += 1
        self.project_replaced.emit()


def test_jobs_run_report_and_keep_a_history(app):
    jm = JobManager(FakeStore())
    got, moved, failed = [], [], []
    main = threading.get_ident()

    def work(progress, cancel):
        progress(0.5, 'half')
        return threading.get_ident()
    job = jm.start('A study', work, lambda r: got.append((r, threading.get_ident())),
                   on_progress=lambda f, t: moved.append((f, t)), kind='study')
    assert job.status == RUNNING and jm.by_kind('study') is job and jm.kinds() == {'study': job}
    assert job['cancel'] is job.cancel_event and job['state'][0] == 'study' and job.get('title') == 'A study'
    assert jm.start('Again', work, kind='study', exclusive=True) is None          # one of a kind when asked
    assert wait(app, lambda: got)
    assert got[0][0] != main and got[0][1] == main and moved == [(0.5, 'half')]   # worked off the main thread
    assert job.status == DONE and jm.jobs == [] and jm.history[-1] is job and jm.by_kind('study') is None

    def boom(progress, cancel):
        raise ValueError('no lidar')
    bad = jm.start('Broken', boom, got.append, failed.append)
    assert wait(app, lambda: failed)
    assert bad.status == FAILED and failed[0].splitlines()[0] == 'ValueError: no lidar' and len(got) == 1


def test_jobs_of_a_lane_queue_and_each_cancels_alone(app):
    jm = JobManager(FakeStore())
    gate = threading.Event()
    order, done = [], []

    def make(name):
        def work(progress, cancel):
            order.append(name)
            while not gate.is_set() and not cancel():
                time.sleep(0.005)
            return None if cancel() else name
        return work
    a = jm.start('A', make('a'), done.append, lane='heavy')
    b = jm.start('B', make('b'), done.append, lane='heavy')
    c = jm.start('C', make('c'), done.append, lane='heavy')
    free = jm.start('Free', make('free'), done.append)                             # no lane: at once
    assert wait(app, lambda: len(order) == 2)
    assert a.status == RUNNING and b.status == QUEUED and c.status == QUEUED and free.status == RUNNING
    assert jm.shown() == [a, free, b, c] and 'queued' in b.label()
    assert jm.cancel(b) and b.status == CANCELLED and done == [None]              # a queued job ends at once
    gate.set()
    assert wait(app, lambda: len(done) == 4)
    assert order == ['a', 'free', 'c'] and sorted(d for d in done if d) == ['a', 'c', 'free']
    assert [j.status for j in (a, c, free)] == [DONE] * 3 and jm.jobs == []
    # a running job cancelled on its own: its owner hears on_done(None)
    gate.clear()
    out = []
    d = jm.start('D', make('d'), out.append)
    e = jm.start('E', make('e'), out.append)
    assert wait(app, lambda: order[-2:] == ['d', 'e'] or order[-2:] == ['e', 'd'])
    jm.cancel(d)
    assert wait(app, lambda: out == [None]) and d.status == CANCELLED and e.status == RUNNING
    gate.set()
    assert wait(app, lambda: out == [None, 'e'])


def test_a_late_result_for_a_replaced_project_is_dropped(app):
    st = FakeStore()
    jm = JobManager(st)
    gate = threading.Event()
    got, failed, seen_cancel = [], [], []

    def work(progress, cancel):
        gate.wait(10)
        seen_cancel.append(cancel())
        return 'a result for the old project'
    job = jm.start('Slow', work, got.append, failed.append)
    queued = jm.start('Behind it', work, got.append, failed.append, lane='x')
    free = jm.start('Not bound', lambda p, c: (gate.wait(10), 'kept')[1], got.append, bound=False)
    assert wait(app, lambda: job.status == RUNNING)
    st.replace()                                    # File ▸ Open while it runs
    assert job.cancelled                            # told to stop …
    gate.set()
    assert wait(app, lambda: job.status == DROPPED and free.status == DONE)
    pump(app, 0.1)
    assert got == ['kept'] and failed == []         # … and what it returned went nowhere
    assert seen_cancel and all(seen_cancel) and queued.status in (DROPPED, CANCELLED)
    assert 'another project' in job.error and job in jm.history
    # a job started on the new project is delivered
    jm.start('New', lambda p, c: 'new', got.append)
    assert wait(app, lambda: got == ['kept', 'new'])
    # after shutdown nothing starts and nothing is delivered
    gate.clear()
    late = jm.start('Late', lambda p, c: (gate.wait(10), 'late')[1], got.append)
    jm.shutdown()
    gate.set()
    pump(app, 0.2)
    assert late.cancelled and got == ['kept', 'new'] and jm.start('After', lambda p, c: 1) is None


def test_a_quiet_job_is_listed_only_once_it_lasts(app, monkeypatch):
    import vantage.ui.jobs as J
    jm = JobManager(FakeStore())
    gate = threading.Event()
    job = jm.start('Following an edit', lambda p, c: gate.wait(10), quiet=True)
    assert wait(app, lambda: job.status == RUNNING) and jm.shown() == []
    monkeypatch.setattr(J, 'QUIET_SHOWN_AFTER_S', 0.0)
    assert jm.shown() == [job]
    gate.set()
    assert wait(app, lambda: not jm.jobs)


# ============================================================================================ PageBase
class DemoPage(PageBase):
    title = 'Demo study'
    blurb = 'A page for the tests.'
    depends = {Section.VARIANT}
    settings_key = 'power'
    auto = False

    def init_state(self):
        self.gate = threading.Event()
        self.gate.set()
        self.synced = 0
        self.drawn = []

    def build_side(self, lay):
        self.note = QLabel('settings')
        lay.addWidget(self.note)

    def build_main(self):
        self.out = QLabel('')
        self.out.setMinimumSize(400, 300)
        return self.out

    def sync_settings(self):
        self.synced += 1

    def compute(self, snapshot, engine, progress, cancel):
        progress(0.5)
        self.gate.wait(10)
        if cancel():
            return None
        return {'variant': snapshot.variant.name, 'x': snapshot.variant.cameras[0].x,
                'bus': (snapshot.analysis.power or {}).get('bus_v', 12.0)}

    def show_result(self, result):
        self.drawn.append(result)
        self.out.setText('' if result is None else f'{result["variant"]} {result["x"]:.3f}')

    def describe(self, result):
        return f'{result["variant"]}: done'

    def write_export(self, result, folder):
        p = os.path.join(folder, 'demo.txt')
        with open(p, 'w') as f:
            f.write(result['variant'])
        return [p]


def _ctx(store):
    msgs = []
    return SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: msgs.append(t), msgs=msgs)


def _held_unmarked(pg) -> bool:
    """The invariant: whenever the page holds a result that is not of the project as it is, the badge is up."""
    return pg.result is not None and pg.is_stale() and not pg.badge_shown()


def _run(app, pg):
    assert pg.run()
    assert wait(app, lambda: not pg.busy)


@pytest.mark.gui
@pytest.mark.gui
def test_page_never_shows_a_stale_result_unmarked(app, store, tmp_path):
    ctx = _ctx(store)
    pg = DemoPage(ctx)
    pg.resize(1200, 700)
    pg.show()
    pump(app, 0.05)
    assert pg.result is None and not pg.stale and not pg.badge_shown() and not pg.b_export.isEnabled()
    assert pg.export(str(tmp_path)) == []
    name = store.variant.name
    _run(app, pg)
    assert pg.result['variant'] == name and pg.stale is False and not pg.badge_shown()
    assert pg.status.text() == f'{name}: done' and pg.b_export.isEnabled() and pg.out.text().startswith(name)
    assert pg.export(str(tmp_path)) == [str(tmp_path / 'demo.txt')]
    # a camera edit
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.stale is True and pg.badge_shown() and not _held_unmarked(pg)
    assert pg.badge.text.text() == f'For {name} before the last change: run again'
    assert pg.result['x'] == pytest.approx(cam.x - 0.05)          # still the old result: marked, not replaced
    # undo: the design it was worked out for again
    store.undo.undo()
    assert pg.stale is False and not pg.badge_shown()
    store.undo.redo()
    assert pg.badge_shown()
    _run(app, pg)
    assert not pg.stale and not pg.badge_shown() and pg.result['x'] == pytest.approx(cam.x)
    # its own setting, as its own section
    synced = pg.synced
    assert pg.edit_settings({'bus_v': 24.0}, 'Demo · 24 V')
    assert store.project.analysis.power == {'bus_v': 24.0} and pg.badge_shown() and pg.synced == synced + 1
    _run(app, pg)
    assert pg.result['bus'] == 24.0 and not pg.badge_shown()
    # what it does not read does not wake it: another study, the frame, the ROI
    synced, drawn = pg.synced, len(pg.drawn)
    store.edit_study('recording', lambda p: setattr(p.analysis, 'recording', {'hours': 3}), 'Recording · 3 h')
    store.edit('frame', lambda p: setattr(p, 'units', 'mm'), 'Units')
    store.edit('roi', lambda p: setattr(p.roi, 'distance', p.roi.distance + 0.5), 'ROI')
    assert pg.synced == synced and len(pg.drawn) == drawn and not pg.stale and not pg.badge_shown()
    # a whole-'analysis' edit by a page not converted yet: looked at, and stale only if its own settings changed
    store.edit('analysis', lambda p: setattr(p.analysis, 'recording', {'hours': 4}), 'Recording · 4 h')
    assert pg.synced == synced + 1 and not pg.stale
    store.edit('analysis', lambda p: setattr(p.analysis, 'power', {'bus_v': 48.0}), 'Power · 48 V')
    assert pg.stale and pg.badge_shown()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    # a variant switch: the badge names the variant the result is for
    other = next(v for v in store.project.variants if v.uid != store.project.active_uid)
    store.edit('variants', lambda p: setattr(p, 'active_uid', other.uid), f'Switched to {other.name}')
    assert pg.stale and pg.badge.text.text() == f'For {name}: run again' and not _held_unmarked(pg)
    _run(app, pg)
    assert pg.result['variant'] == other.name and not pg.badge_shown()
    # while hidden nothing is drawn or synchronised, but the result still says it is stale; shown again, it is marked
    pg.hide()
    synced = pg.synced
    c2 = store.variant.cameras[0]
    store.set_cam(c2.uid, y=c2.y + 0.02)
    assert pg.synced == synced and pg.stale is True
    pg.show()
    pump(app, 0.05)
    assert pg.synced == synced + 1 and pg.badge_shown() and not _held_unmarked(pg)
    # another project: the result goes with the one it was for
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.stale and not pg.badge_shown() and pg.out.text() == ''
    pg.shutdown()
    pg.deleteLater()
    pump(app, 0.05)


@pytest.mark.gui
@pytest.mark.gui
def test_page_runs_are_ordered_cancelled_and_dropped(app, store):
    pg = DemoPage(_ctx(store))
    pg.show()
    cam = store.variant.cameras[0]
    x0 = cam.x
    # a run overtaken by a newer one never lands
    pg.gate.clear()
    assert pg.run() and pg.busy and pg.b_cancel.isVisibleTo(pg)
    first = pg._job
    store.set_cam(cam.uid, x=x0 + 0.1)
    assert pg.run()
    assert first.cancelled and pg._job is not first
    pg.gate.set()
    assert wait(app, lambda: not pg.busy)
    pump(app, 0.1)
    assert pg.result['x'] == pytest.approx(x0 + 0.1) and not pg.stale and pg.jobs.jobs == []
    # the design moves on while it runs: the result that arrives is marked at once
    pg.gate.clear()
    assert pg.run()
    store.set_cam(cam.uid, x=x0 + 0.2)
    pg.gate.set()
    assert wait(app, lambda: not pg.busy)
    assert pg.result['x'] == pytest.approx(x0 + 0.1) and pg.stale and pg.badge_shown()
    # Cancel: at once on the page, and the work is told
    pg.gate.clear()
    kept = pg.result
    assert pg.run()
    job = pg._job
    assert pg.cancel() and not pg.busy and pg.status.text() == 'Cancelled' and job.cancelled
    pg.gate.set()
    pump(app, 0.2)
    assert pg.result is kept and not pg.cancel()
    # cancelled from the job list (the status bar): the page hears it
    pg.gate.clear()
    assert pg.run()
    pg.jobs.cancel(pg._job)
    pg.gate.set()
    assert wait(app, lambda: not pg.busy) and pg.status.text() == 'Cancelled' and pg.result is kept
    # another project opened while it runs: nothing of the old one arrives
    pg.gate.clear()
    assert pg.run()
    store.set_project(samples.tigor_sample_project())
    assert not pg.busy and pg.result is None
    pg.gate.set()
    pump(app, 0.3)
    assert pg.result is None and not pg.badge_shown() and pg.jobs.jobs == []
    # a failing study says so and keeps what it had
    _run(app, pg)
    kept = pg.result

    def boom(snapshot, engine, progress, cancel):
        raise RuntimeError('the lidar model is missing')
    pg.compute = boom
    assert pg.run()
    assert wait(app, lambda: not pg.busy)
    assert pg.status.text() == 'Failed: the lidar model is missing' and pg.result is kept     # (r20: no class)
    # shutdown: nothing of the store reaches the page any more, and a run in flight is let go
    del pg.compute
    pg.gate.clear()
    assert pg.run()
    synced = pg.synced
    pg.shutdown()
    pg.shutdown()
    store.set_cam(store.variant.cameras[0].uid, z=1.0)
    pg.gate.set()
    pump(app, 0.2)
    assert pg.synced == synced and pg.result is kept and not pg.busy and not pg.run()
    pg.deleteLater()
    pump(app, 0.05)


class AutoPage(DemoPage):
    auto = True
    auto_delay_ms = 20
    settings_key = ''
    study_id = 'power_budget'           # core.studies: an alias of 'power', whose settings slot is 'power'


@pytest.mark.gui
@pytest.mark.gui
def test_a_cheap_page_runs_itself_while_it_shows(app, store):
    pg = AutoPage(_ctx(store))
    assert pg.settings_key == 'power' and pg.settings_dict() is store.project.analysis.power
    pg.show()
    assert wait(app, lambda: pg.result is not None and not pg.busy)
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.03)
    assert pg.badge_shown()                                   # marked until the run it starts itself is in
    assert wait(app, lambda: not pg.stale and not pg.busy)
    assert pg.result['x'] == pytest.approx(cam.x) and not pg.badge_shown()
    pg.hide()
    n = len(pg.jobs.history)
    store.set_cam(cam.uid, x=cam.x + 0.03)
    pump(app, 0.2)
    assert pg.stale and len(pg.jobs.history) == n and not pg.busy      # hidden: nothing runs
    pg.show()
    assert wait(app, lambda: not pg.stale and not pg.busy)
    pg.shutdown()


class Quick(SyncPage):
    title = 'Quick study'
    depends = None
    settings_key = 'power'

    def init_state(self):
        self.runs = 0

    def build_main(self):
        self.out = QLabel('')
        return self.out

    def compute(self, project, engine, progress, cancel):
        self.runs += 1
        return {'n': len(project.variant.cameras), 'variant': project.variant.name}

    def show_result(self, result):
        self.out.setText('' if result is None else f'{result["variant"]}: {result["n"]} cameras')


@pytest.mark.gui
@pytest.mark.gui
def test_sync_page_computes_on_the_spot_and_only_while_it_shows(app, store):
    pg = Quick(_ctx(store))
    assert pg.result is not None and pg.runs == 1 and not pg.b_run.isVisibleTo(pg)
    pg.show()
    pump(app, 0.05)
    assert pg.runs == 1 and not pg.stale
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert pg.runs == 2 and not pg.stale and not pg.badge_shown()      # visible: follows every edit at once
    pg.hide()
    held = pg.result
    store.set_cam(cam.uid, x=cam.x + 0.01)
    store.edit_study('recording', lambda p: setattr(p.analysis, 'recording', {'hours': 3}), 'Recording')
    assert pg.runs == 2 and pg.result is held and pg.stale             # hidden: marked, not computed
    pg.show()
    pump(app, 0.05)
    assert pg.runs == 3 and pg.result is not held and not pg.stale and not pg.badge_shown()
    store.set_project(samples.tigor_sample_project())
    assert pg.runs == 4 and pg.out.text().startswith(store.variant.name)
    pg.shutdown()


@pytest.mark.gui
@pytest.mark.gui
def test_a_page_scrolls_instead_of_squeezing(app, store):
    pg = DemoPage(_ctx(store))
    pg.resize(420, 240)                              # far below what its content needs
    pg.show()
    pump(app, 0.1)
    assert pg.out.width() >= 400 and pg.out.height() >= 300          # the main pane kept its minimum: it scrolls
    assert pg.minimumSizeHint().width() < 420 + 200 and pg.sizeHint().width() <= 960
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored
    foot = [pg.b_run, pg.b_export]
    rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in foot if b.isVisibleTo(pg)]
    assert len(rects) == 2 and not rects[0].intersects(rects[1])
    assert all(pg.side.rect().contains(QRect(b.mapTo(pg.side, QPoint(0, 0)), b.size())) for b in foot)
    pg.shutdown()


# ============================================================================================ the window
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
    pump(app, 0.1)


def settle(app, w, timeout=90):
    pump(app, 0.15)
    an = w.ctx.analysis
    wait(app, lambda: not (an._busy or an.timer.isActive()), timeout)
    pump(app, 0.15)


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.gui
@pytest.mark.slow
def test_a_study_setting_does_not_run_the_coverage_analysis_again(app, win):
    st, an = win.store, win.ctx.analysis
    settle(app, win)
    runs, res = an.runs, an.result
    assert res.revision == st.revision and not an.stale
    finished = []
    an.finished.connect(finished.append)
    try:
        # a 1 A fuse on the compute circuit: a study's own setting
        st.edit_study('power', lambda p: setattr(p.analysis, 'power', {'fuses': {'compute': 1.0}}), 'Power · 1 A fuse')
        settle(app, win)
        assert an.runs == runs and an.result is res                   # the coverage result stands …
        assert res.revision == st.revision and not an.stale           # … and counts for the project as it is
        assert finished == [res]                                      # (announced once more, for whoever waits)
        assert any('fuse' in i.message.lower() for i in an.issues)    # the Issues list did follow
        st.undo.undo()
        settle(app, win)
        assert an.runs == runs and not any('1 A' in i.message for i in an.issues)
        # the ECU and the frame are not coverage inputs either
        st.edit('frame', lambda p: setattr(p, 'units', 'mm' if p.units == 'm' else 'm'), 'Units')
        settle(app, win)
        assert an.runs == runs and an.result.revision == st.revision
        st.undo.undo()
        settle(app, win)
        # a camera edit, a whole-'analysis' edit and a variant switch are
        cam = st.variant.cameras[0]
        st.set_cam(cam.uid, x=cam.x + 0.01)
        settle(app, win)
        assert an.runs == runs + 1 and an.result is not res and an.result.revision == st.revision
        st.edit('analysis', lambda p: setattr(p.analysis, 'recording', dict(p.analysis.recording)), 'Legacy edit')
        settle(app, win)
        assert an.runs == runs + 2
        st.undo.undo()
        st.undo.undo()
        settle(app, win)
        assert an.result.revision == st.revision and not an.stale
    finally:
        an.finished.disconnect(finished.append)


@pytest.mark.gui
@pytest.mark.gui
def test_run_job_sits_on_the_job_manager(app, win):
    gate = threading.Event()
    got, failed, heard = [], [], []
    win.jobs.progress.connect(lambda k, f, t: heard.append((k, round(f, 2), t)))

    def work(progress, cancel):
        progress(0.25, 'a quarter')
        while not gate.is_set() and not cancel():
            time.sleep(0.005)
        return None if cancel() else 42
    assert win.run_job('demo', 'Demo job', work, got.append, failed.append) is True
    assert win.run_job('demo', 'Demo job', work, got.append) is False              # one of a kind, as before
    assert 'demo' in win._jobs and win._jobs.get('demo')['title'] == 'Demo job'
    assert wait(app, lambda: ('demo', 0.25, 'a quarter') in heard)
    assert win.job_label.isVisibleTo(win) and 'Demo job' in win.job_label.text() and win.job_pct.text() == '25 %'
    assert 'Demo job 25 %' in win.state_btn.text()
    # a second job: both are listed, the first one leads
    assert win.run_job('demo2', 'Second job', work, got.append)
    assert wait(app, lambda: '+1 more' in win.job_label.text())
    assert 'Second job' in win.job_label.toolTip()
    win._jobs['demo2']['cancel'].set()                                            # the old way to cancel one
    assert wait(app, lambda: 'demo2' not in win._jobs) and got == [None]
    gate.set()
    assert wait(app, lambda: got == [None, 42])
    assert 'demo' not in win._jobs and not win.job_label.isVisibleTo(win) and failed == []
    # bound to the project: dropped when another one is opened meanwhile (the default leaves it to the caller)
    gate.clear()
    assert win.run_job('bound', 'Bound job', work, got.append, failed.append, bound=True)
    assert win.run_job('free', 'Free job', lambda p, c: (gate.wait(10), 'free')[1], got.append)
    assert wait(app, lambda: len(win.jobman.running()) == 2)
    win.store.set_project(samples.tigor_sample_project())
    gate.set()
    assert wait(app, lambda: not win.jobman.jobs)
    pump(app, 0.1)
    assert got == [None, 42, 'free'] and failed == []
    assert [j.status for j in win.jobman.history[-2:]].count(DROPPED) == 1
    win.cancel_jobs()
    settle(app, win)


@pytest.mark.gui
@pytest.mark.gui
@pytest.mark.slow
def test_the_tolerance_study_runs_as_a_job(app, win):
    """run_tolerance (and with it run_optimiser) moved onto run_job: the page, the bottom panel and whoever listens to
    window.jobs still hear it."""
    from vantage.core.tolerance import TolSettings
    settle(app, win)
    page = win.page('tolerance')                    # it listens to window.jobs.progress
    heard = []
    win.jobs.progress.connect(lambda k, f, t: heard.append(k))
    win.run_tolerance(TolSettings(yaw=1.0, pitch=1.0, roll=1.0, pos_mm=5.0, samples=24, seed=7))
    assert 'tolerance' in win._jobs and win._jobs['tolerance'].get('title') == 'Tolerance study'
    win.run_tolerance(TolSettings(samples=24))      # a second one while it runs: ignored, as before
    assert len(win.jobman.jobs) == 1
    assert wait(app, lambda: 'tolerance' not in win._jobs, 180)
    pump(app, 0.1)
    assert page.result is not None and len(page.result.blind) == 24 and 'tolerance' in heard
    assert '24 samples' in win.bottom.tolerance.summary.text() and page.b_run.isEnabled()
    settle(app, win)


@pytest.mark.gui
def test_issues_row_has_no_overlapping_widgets(app, win):
    assert win.width() == 1366
    settle(app, win)
    win.set_page('viewports')
    win.bottom.show_tab('issues')
    tab = win.bottom.issues
    assert wait(app, lambda: tab.t.rowCount() > 0, 60)
    pump(app, 0.2)
    t, vp = tab.t, tab.t.viewport()
    entered = []
    t.cellEntered.connect(lambda r, c: entered.append(r))

    def buttons(row):
        return t.cellWidget(row, 3).findChildren(QPushButton)

    def hover(row):
        """The pointer over a row's message (sent to the viewport itself: no window manager is in the way)."""
        at = QPointF(t.visualRect(t.model().index(row, 1)).center())
        QApplication.sendEvent(vp, QMouseEvent(QEvent.Type.MouseMove, at, QPointF(vp.mapToGlobal(at.toPoint())),
                                               Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                                               Qt.KeyboardModifier.NoModifier))
        pump(app, 0.1)
    for row in range(min(t.rowCount(), 3)):
        hover(row)
        cell = t.visualRect(t.model().index(row, 3))
        holder = t.cellWidget(row, 3)
        assert entered and entered[-1] == row, (row, entered, vp.hasMouseTracking(), vp.isVisible())
        assert tab._hover_row == row and holder.isVisibleTo(vp) and not holder.buttons.isHidden()
        btns = [b for b in buttons(row) if b.isVisibleTo(vp)]
        assert [b.text() for b in btns] == ['Ask', 'Show']
        rects = [QRect(b.mapTo(vp, QPoint(0, 0)), b.size()) for b in btns]
        assert not rects[0].intersects(rects[1])
        for b, r in zip(btns, rects):
            assert cell.contains(r), (row, b.text(), r, cell)                       # inside their own column
            assert r.width() >= b.minimumSizeHint().width()                         # and not squeezed: the text fits
        for col in (0, 1, 2):                                                       # never over the row's text
            other = t.visualRect(t.model().index(row, col))
            assert not any(r.intersects(other) for r in rects), (row, col)
        # only the row under the pointer shows its buttons
        shown = [r for r in range(t.rowCount()) if any(b.isVisibleTo(vp) for b in buttons(r))]
        assert shown == [row]
    # the view laying its rows out again (a resize) shows every cell widget: still only the hovered row's buttons
    win.resize(1365, 768)
    pump(app, 0.2)
    win.resize(1366, 768)
    pump(app, 0.2)
    assert sum(any(b.isVisibleTo(vp) for b in buttons(r)) for r in range(t.rowCount())) <= 1
    # after the list is filled again (an analysis) nothing sits at the top left over the first row's severity, and
    # the row the pointer is still on keeps its buttons
    hovered = min(t.rowCount(), 3) - 1
    tab.refresh()
    sev = t.visualRect(t.model().index(0, 0))
    for row in range(t.rowCount()):
        w = t.cellWidget(row, 3)
        assert any(b.isVisibleTo(vp) for b in buttons(row)) == (row == hovered)
        assert not w.geometry().intersects(sev) and w.geometry().left() >= t.columnViewportPosition(3) - 1
    assert t.columnWidth(3) >= sum(b.sizeHint().width() for b in buttons(0))


@pytest.mark.gui
@pytest.mark.gui
def test_stitched_advice_goes_with_a_variant_switch(app, win):
    ctl = win.ctx.stitched
    st = win.store
    heard = []
    ctl.advice_ready.connect(lambda: heard.append(1))
    ctl.advice = object()
    st.edit_study('power', lambda p: setattr(p.analysis, 'power', {}), 'Power')      # not the cameras: kept
    assert ctl.advice is not None and heard == []
    other = next(v for v in st.project.variants if v.uid != st.project.active_uid)
    st.edit('variants', lambda p: setattr(p, 'active_uid', other.uid), f'Switched to {other.name}')
    assert ctl.advice is None and heard == [1]                                       # ('variants', not 'variant')
    ctl.advice = object()
    st.undo.undo()
    assert ctl.advice is None
    ctl.advice = object()
    cam = st.variant.cameras[0]
    st.set_cam(cam.uid, x=cam.x + 0.01)
    assert ctl.advice is None
    st.undo.undo()
    st.undo.undo()
    settle(app, win)


@pytest.mark.gui
@pytest.mark.gui
@pytest.mark.slow
def test_pilot_pages_are_built_on_the_base(app, win, tmp_path):
    from vantage.ui.workspaces.fmcw_ws import FmcwPage
    from vantage.ui.workspaces.power_ws import PowerPage
    from vantage.ui.workspaces.risk_ws import RiskPage
    st, an = win.store, win.ctx.analysis
    settle(app, win)
    # ---- power: on the spot, its settings on its own section
    win.set_page('power')
    pg = win.page('power')
    assert isinstance(pg, PowerPage) and isinstance(pg, SyncPage) and win.page_name() == 'power'
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored      # the window leaves its size alone
    assert pg.result is not None and not pg.stale and pg.b_export.isEnabled() and not pg.b_run.isVisibleTo(pg)
    settle(app, win)
    runs = an.runs
    heard = []
    st.changed.connect(heard.append)
    pg.bus.buttons['48'].click()
    settle(app, win)
    assert heard == [{'study:power'}] and pg.result.settings.bus_v == 48.0 and not pg.stale
    assert an.runs == runs                                                       # no coverage analysis for it
    st.undo.undo()
    settle(app, win)
    assert pg.result.settings.bus_v == 12.0 and an.runs == runs
    st.changed.disconnect(heard.append)
    assert len(pg.export(str(tmp_path))) == 3
    # ---- risk-weighted coverage: runs itself, a variant switch marks what it shows until the new run is in
    win.set_page('risk_coverage')
    rk = win.page('risk_coverage')
    assert isinstance(rk, RiskPage) and isinstance(rk, PageBase) and rk.b_run.isVisibleTo(rk)
    assert wait(app, lambda: rk.result is not None and not rk.busy and not rk.stale, 180)
    assert not rk.badge_shown() and rk.t_cls.rowCount() == 4
    first = rk.result
    name = st.variant.name
    other = next(v for v in st.project.variants if v.uid != st.project.active_uid and v.cameras)
    rk.timer.setInterval(600000)                    # hold its own re-run back: look at the page in between
    win.switch_variant(other.uid)
    assert rk.result is first and rk.stale and rk.badge_shown()
    assert rk.badge.text.text().startswith(f'For {name}:')
    rk.timer.setInterval(20)
    rk.timer.start()
    assert wait(app, lambda: rk.result is not first and not rk.busy and not rk.stale, 180)
    assert not rk.badge_shown() and rk.result.variant == other.name
    # a threshold is not an input of the result; the page's own key is the core's cache key
    assert rk.set_threshold('pedestrian', 99)
    pump(app, 0.1)
    assert not rk.stale and st.project.analysis.risk_coverage['issue_min'] == {'pedestrian': 99.0}
    st.undo.undo()
    st.undo.undo()                                  # back on the first variant: that result's design again
    assert wait(app, lambda: not rk.busy and not rk.stale, 180)
    # the assistant's page guide reads the same names
    from vantage.assistant import page_guide as PG
    state = PG.page_state('risk_coverage', st.project, win)
    assert state['status'] == 'done' and state['has_result'] and not state['stale'] and not state['running']
    assert state['run'] == {'button': 'b_run', 'text': 'Run'} and hasattr(rk, PG.GUIDES['risk_coverage'].export)
    assert PG.page_state('power', st.project, win)['has_result']
    # ---- FMCW lidar
    win.set_page('fmcw')
    fm = win.page('fmcw')
    assert isinstance(fm, FmcwPage) and isinstance(fm, PageBase)
    assert wait(app, lambda: fm.result is not None and not fm.busy, 180)
    assert not fm.stale and not fm.badge_shown()
    fm.timer.setInterval(600000)
    assert fm.set_option('moving_mps', fm.settings.moving_mps + 0.1)
    assert fm.stale and fm.badge_shown() and st.project.analysis.fmcw
    st.undo.undo()
    assert not fm.stale and not fm.badge_shown()                                  # its key is the core's cache key
    win.set_page('viewports')
    settle(app, win)


@pytest.mark.gui
@pytest.mark.gui
def test_legacy_pages_keep_the_old_size_rule(app, win):
    win.set_page('tolerance')                       # a page with a tool of its own: not built on the base
    pg = win.page('tolerance')
    assert not isinstance(pg, PageBase)
    assert pg.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ closing
class _Watch:
    """Everything that goes wrong quietly while a window is torn down: exceptions in slots and Qt's own messages."""

    def __enter__(self):
        self.errors, self.messages = [], []
        self._hook, self._unraisable = sys.excepthook, sys.unraisablehook
        sys.excepthook = lambda t, v, tb: self.errors.append(f'{t.__name__}: {v}')
        sys.unraisablehook = lambda u: self.errors.append(f'unraisable {u.exc_type.__name__}: {u.exc_value}')
        self._prev = qInstallMessageHandler(lambda mode, ctx, msg: self.messages.append(msg))
        return self

    def __exit__(self, *exc):
        sys.excepthook, sys.unraisablehook = self._hook, self._unraisable
        qInstallMessageHandler(self._prev)

    def bad(self):
        noise = ('propagateSizeHints', 'This plugin does not support')        # the offscreen platform's own chatter
        return self.errors + [m for m in self.messages if not any(n in m for n in noise)]


def _delete_now(app):
    """deleteLater() only takes effect when an event loop returns; the tests have none, so deliver it by hand."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.2)


def _window(app, edit=True):
    from vantage.ui.mainwindow import MainWindow
    w = MainWindow(samples.tigor_sample_project(), soft_3d=True)
    w.resize(1280, 800)
    w.show()
    assert wait(app, lambda: w.ctx.analysis.result is not None, 90)
    settle(app, w)
    if edit:
        cam = w.store.variant.cameras[0]
        w.store.set_cam(cam.uid, x=cam.x + 0.01)
        w.store.edit_study('power', lambda p: setattr(p.analysis, 'power', {'bus_v': 24.0}), 'Power · 24 V')
        w.set_page('power')
        w.set_page('risk_coverage')
        settle(app, w)
    return w


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.gui
@pytest.mark.slow
def test_window_closes_cleanly_and_a_second_one_opens(app):
    import gc
    with _Watch() as watch:
        w = _window(app)
        assert w.store.parent() is w and w.ctx.parent() is w and w.jobman.parent() is w
        assert 'Undo' in w.actions_by_id['undo'].text() and 'Power · 24 V' in w.actions_by_id['undo'].text()
        risk = w.page('risk_coverage')
        w.store.undo.setClean()                     # (no "save changes?" question)
        w.close()
        assert w._torn_down and risk._shut and w.jobman.start('x', lambda p, c: 1) is None
        w.teardown()                                # once is enough; twice is harmless
        w.deleteLater()
        _delete_now(app)
        assert sip.isdeleted(w) and sip.isdeleted(risk)
        del w, risk
        gc.collect()
        pump(app, 0.2)
        # a second window after the first has gone: nothing of the first one is called
        w2 = _window(app)
        from vantage.ui.theme import THEME
        THEME.apply(app, 'light')                   # the theme outlives every window: no slot of a dead one fires
        THEME.apply(app, 'dark')
        pump(app, 0.2)
        w2.store.undo.undo()
        settle(app, w2)
        w2.store.undo.setClean()
        w2.close()
        w2.deleteLater()
        _delete_now(app)
        assert sip.isdeleted(w2)
        del w2
        gc.collect()
    assert watch.bad() == []


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.gui
@pytest.mark.slow
def test_window_deleted_without_close_and_store_first(app):
    """The undo stack empties itself while it is destroyed and announces it: with unsaved steps on it, to a window
    that was never closed, and (the crash this was) with the store going before the window."""
    import gc
    with _Watch() as watch:
        w = _window(app)                            # two unsaved steps on the stack
        assert not w.store.undo.isClean()
        w.hide()
        w.deleteLater()                             # no close(): what the self-test does
        assert w._torn_down                         # everything is stopped at once, the delete follows
        _delete_now(app)
        assert sip.isdeleted(w)
        del w
        gc.collect()
        w = _window(app)
        store = w.store
        sip.delete(store)                           # the store first, the window still up
        pump(app, 0.2)
        assert sip.isdeleted(store.undo)
        w.hide()
        w.deleteLater()
        _delete_now(app)
        assert sip.isdeleted(w)
        del w, store
        gc.collect()
        w = _window(app, edit=False)
        w.store.set_cam(w.store.variant.cameras[0].uid, z=1.2)
        sip.delete(w)                               # deleted outright, mid-analysis, dirty
        del w
        gc.collect()
        pump(app, 0.5)
    assert watch.bad() == []


# ============================================================================================ round 18, wave 2 (W1)
# what the page conversions found missing in the base
def test_design_key_is_the_same_after_an_edit_and_its_undo_for_every_section(store):
    """A variant never edited has no state entry; the edit's undo leaves one of 0 behind: both must read the same."""
    every = [{s} for s in Section] + [{study('power')}, {Section.VARIANT, Section.VARIANTS, study('power')},
                                      set(Section) | {study('power')}]
    before = [store.design_key(d) for d in every]
    cam = store.variant.cameras[0]
    other = next(v for v in store.project.variants if v.uid != store.project.active_uid)
    steps = (lambda: store.set_cam(cam.uid, x=cam.x + 0.02),
             lambda: store.edit('variants', lambda p: setattr(p, 'active_uid', other.uid), 'Switched'),
             lambda: store.edit('roi', lambda p: setattr(p.roi, 'distance', p.roi.distance + 1.0), 'ROI'),
             lambda: store.edit(['variant', 'analysis', 'frame'], lambda p: setattr(p, 'units', 'mm'), 'Three'),
             lambda: store.edit_study('power', lambda p: setattr(p.analysis, 'power', {'bus_v': 24.0}), 'Power'))
    for step in steps:
        step()
        moved = [store.design_key(d) for d in every]
        assert moved != before and moved[-1] != before[-1]
        store.undo.undo()
        assert [store.design_key(d) for d in every] == before
        store.undo.redo()
        assert [store.design_key(d) for d in every] == moved          # and the redo is the edited state again
        store.undo.undo()
    # the very case: an edit of a variant never edited before, with VARIANTS named
    k = store.design_key({Section.VARIANTS})
    store.set_cam(cam.uid, y=cam.y + 0.01)
    assert store.design_key({Section.VARIANTS}) != k
    store.undo.undo()
    assert store.design_key({Section.VARIANTS}) == k and store._rev_of.get(f'variant:{store.project.active_uid}') == 0


class WidePage(DemoPage):
    """Settings wider than side_min_width, and a long Run label."""
    title = 'Wide settings'
    run_text = 'Generate the whole plan again'
    side_min_width = 280

    def build_side(self, lay):
        self.wide = QLabel('a row of five buttons')
        self.wide.setFixedWidth(410)
        lay.addWidget(self.wide)


@pytest.mark.gui
def test_the_side_panel_is_never_narrower_than_its_settings(app, store):
    pg = WidePage(_ctx(store))
    pg.resize(900, 500)
    pg.show()
    pump(app, 0.1)
    pg.split.setSizes([280, 620])                     # the splitter asked to squeeze the panel to its old minimum
    pump(app, 0.1)
    assert pg.side_scroll.minimumWidth() >= 410 and pg.side.width() >= pg.side_scroll.minimumWidth()
    assert pg.side_scroll.width() <= pg.side.width()
    assert not pg.side_scroll.horizontalScrollBar().isVisible()
    right = pg.wide.mapTo(pg.side, QPoint(pg.wide.width(), 0)).x()
    assert right <= pg.side.width()                   # nothing is cut off on the right
    # a page whose settings are narrow keeps side_min_width
    narrow = DemoPage(_ctx(store))
    narrow.resize(900, 500)
    narrow.show()
    narrow.split.setSizes([100, 800])
    pump(app, 0.1)
    assert narrow.side.width() >= narrow.side_min_width and narrow.side_scroll.minimumWidth() >= 280
    # ---- the footer: Run keeps its width when Cancel appears beside it, and is disabled while the run goes
    need = pg.b_run.minimumSizeHint().width()
    assert pg.b_run.width() >= need and pg.b_run.isEnabled()
    pg.gate.clear()
    assert pg.run() and pg.busy
    pump(app, 0.1)
    assert pg.b_cancel.isVisibleTo(pg) and pg.b_run.width() >= need
    rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in (pg.b_run, pg.b_cancel, pg.b_export)]
    assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])
    assert not pg.b_run.isEnabled()                   # the rule: no second run from the button while one goes
    job = pg._job
    pg.b_run.click()
    pg._run_clicked()
    assert pg._job is job and not job.cancelled
    pg.gate.set()
    assert wait(app, lambda: not pg.busy)
    pump(app, 0.05)
    assert pg.b_run.isEnabled() and not pg.b_cancel.isVisibleTo(pg) and pg.b_run.width() >= need
    for p_ in (pg, narrow):
        p_.shutdown()


class Restarting(DemoPage):
    restart_on_run = True


@pytest.mark.gui
def test_a_page_that_restarts_keeps_run_enabled(app, store):
    pg = Restarting(_ctx(store))
    pg.show()
    pg.gate.clear()
    assert pg.run() and pg.busy and pg.b_run.isEnabled()
    first = pg._job
    pg.b_run.click()                                  # abandons the run in progress and starts again
    assert pg._job is not first and first.cancelled and pg.busy
    pg.gate.set()
    assert wait(app, lambda: not pg.busy) and pg.result is not None
    pg.shutdown()


class Hooked(DemoPage):
    """Every public hook, and one display-only setting."""
    settings_key = 'recording'
    display_keys = ('shown_as',)

    def init_state(self):
        super().init_state()
        self.calls = []

    def compute(self, snapshot, engine, progress, cancel):
        progress(0.25, 'reading the log')
        return super().compute(snapshot, engine, progress, cancel)

    def progress_text(self, frac, text):
        return f'{frac * 100:.0f} % · {text}' if text else None

    def on_result(self, result):
        self.calls.append(('result', self.result is result, len(self.drawn)))

    def on_current(self, result):
        self.calls.append(('current', self.result is result, len(self.drawn)))

    def on_done(self, result):
        self.calls.append(('done', self.result is result, len(self.drawn)))

    def on_project_replaced(self):
        self.calls.append(('replaced', self.result is None, self.synced))

    def on_theme_changed(self):
        self.calls.append(('theme', len(self.drawn)))


@pytest.mark.gui
def test_the_public_hooks_of_a_page(app, store):
    pg = Hooked(_ctx(store))
    pg.show()
    pump(app, 0.05)
    pg.gate.clear()
    assert pg.run()
    assert wait(app, lambda: pg.status.text() == '25 % · reading the log')     # progress_text: into the status line
    assert pg.status_text == '25 % · reading the log' and pg.progress_bar.value() in (250, 500)
    drawn = len(pg.drawn)
    pg.gate.set()
    assert wait(app, lambda: not pg.busy)
    # on_result before the result is held and drawn, on_current before it is drawn, on_done after
    assert pg.calls == [('result', False, drawn), ('current', True, drawn), ('done', True, drawn + 1)]
    # ---- a display-only setting: drawn again, not out of date; undo the same
    drawn = len(pg.drawn)
    assert pg.edit_settings({'shown_as': 'table'}, 'Demo · as a table')
    assert not pg.stale and not pg.badge_shown() and len(pg.drawn) == drawn + 1
    store.undo.undo()
    assert not pg.stale and len(pg.drawn) == drawn + 2
    assert pg.edit_settings({'hours': 3}, 'Demo · 3 h')          # a setting the result reads still marks it
    assert pg.stale and pg.badge_shown()
    store.undo.undo()
    assert not pg.stale
    # ---- drop_result: as before the first run, and a run in progress is abandoned
    pg.gate.clear()
    assert pg.run()
    job = pg._job
    pg.drop_result()
    assert pg.result is None and not pg.busy and not pg.stale and not pg.badge_shown() and job.cancelled
    assert pg.drawn[-1] is None and pg.status.text() == '' and not pg.b_export.isEnabled()
    pg.gate.set()
    pump(app, 0.2)
    assert pg.result is None                                     # what the abandoned run returned went nowhere
    _run(app, pg)
    # ---- the theme and another project
    from vantage.ui.theme import THEME
    del pg.calls[:]
    drawn = len(pg.drawn)
    THEME.apply(app, 'light')
    THEME.apply(app, 'dark')
    assert pg.calls == [('theme', drawn), ('theme', drawn + 1)]
    del pg.calls[:]
    synced = pg.synced
    store.set_project(samples.tigor_sample_project())
    assert pg.calls == [('replaced', True, synced)] and pg.synced == synced + 1    # before the fields are set again
    pg.shutdown()


class Legacy(DemoPage):
    """A page converted before the hooks existed: it overrides the private methods, which must keep working."""

    def _progress(self, gen, frac, text=''):
        super()._progress(gen, frac, text)
        if text and gen == self._gen and not self._gone():
            self.status.setText(text)

    def _done(self, gen, key, variant, res):
        mine = gen == self._gen and res is not None and not self._gone()
        super()._done(gen, key, variant, res)
        if mine:
            self.landed = res

    def _project_replaced(self, *_):
        self.landed = None
        super()._project_replaced(*_)

    def _theme_changed(self, *_):
        self.themed = getattr(self, 'themed', 0) + 1
        super()._theme_changed(*_)

    def _on_maybe_stale(self):
        self.asked = getattr(self, 'asked', 0) + 1
        super()._on_maybe_stale()


@pytest.mark.gui
def test_pages_overriding_the_private_methods_still_work(app, store):
    pg = Legacy(_ctx(store))
    pg.show()
    _run(app, pg)
    assert pg.landed is pg.result and pg.result is not None
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert pg.asked == 1 and pg.stale and pg.badge_shown()
    from vantage.ui.theme import THEME
    THEME.apply(app, 'light')
    THEME.apply(app, 'dark')
    assert pg.themed == 2
    store.set_project(samples.tigor_sample_project())
    assert pg.landed is None and pg.result is None
    pg.shutdown()


class Slowly(Quick):
    """A page on the spot whose look at an edit waits a moment (a table cell is still being committed)."""
    stale_delay_ms = 30


@pytest.mark.gui
def test_the_look_at_an_edit_can_wait_a_moment(app, store):
    pg = Slowly(_ctx(store))
    pg.show()
    pump(app, 0.05)
    runs = pg.runs
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert pg.runs == runs and pg.stale and pg.badge_shown()     # not inside the edit: marked meanwhile
    assert wait(app, lambda: pg.runs == runs + 1, 5)
    assert not pg.stale and not pg.badge_shown()
    store.set_cam(cam.uid, x=cam.x + 0.01)                       # two edits in a row: one recomputation
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert wait(app, lambda: not pg.stale, 5) and pg.runs == runs + 2
    pg.hide()
    store.set_cam(cam.uid, x=cam.x + 0.01)
    pump(app, 0.15)
    assert pg.runs == runs + 2 and pg.stale                      # hidden: nothing, as ever
    pg.shutdown()


class Fragile(Quick):
    depends = {Section.VARIANT}             # (Quick reads everything: no undo makes its result current again)

    def compute(self, project, engine, progress, cancel):
        if getattr(self, 'broken', False):
            raise ValueError('no such lens')
        return super().compute(project, engine, progress, cancel)


@pytest.mark.gui
def test_a_failure_is_shown_and_the_badge_goes_after_an_undo(app, store):
    """SyncPage: an edit whose recomputation fails leaves the old result marked, with the error in view; the undo
    makes that result current again and both the badge and the error go."""
    ctx = _ctx(store)
    pg = Fragile(ctx)
    pg.show()
    pump(app, 0.05)
    held = pg.result
    assert held is not None and not pg.badge_shown() and pg.fail_row.isHidden()
    pg.broken = True
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert pg.result is held and pg.stale and pg.badge_shown() and not _held_unmarked(pg)
    assert pg.status.text() == 'Failed: no such lens'                  # (round 20: a plain sentence, no class)
    assert not pg.fail_row.isHidden() and pg.fail_line.text.text() == 'no such lens'
    assert 'Traceback' in pg.error                                # the whole of it, for Copy
    pg.b_copy_error.click()
    assert QApplication.clipboard().text() == pg.error and ctx.msgs[-1] == 'Copied the error message'
    store.undo.undo()
    assert pg.result is held and not pg.stale and not pg.badge_shown()
    assert pg.fail_row.isHidden() and pg.error == '' and not pg.status.text().startswith('Failed')
    pg.shutdown()
    # ---- a study on a worker: the same line, until the next run
    ctx = _ctx(store)
    dp = DemoPage(ctx)
    dp.show()

    def boom(snapshot, engine, progress, cancel):
        raise RuntimeError('the lidar model is missing')
    dp.compute = boom
    assert dp.run()
    assert wait(app, lambda: not dp.busy)
    assert not dp.fail_row.isHidden() and dp.fail_line.text.text() == 'the lidar model is missing'
    assert dp.status.text() == 'Failed: the lidar model is missing' and dp.b_run.isEnabled()
    assert ctx.msgs[-1] == 'Demo study failed: the lidar model is missing'          # (round 20: no class)
    n = len(ctx.msgs)
    assert dp.run(quiet=True)                                     # the page's own run: no status-bar message
    assert dp.fail_row.isHidden()                                 # (gone while the next run goes)
    assert wait(app, lambda: not dp.busy)
    assert not dp.fail_row.isHidden() and len(ctx.msgs) == n
    del dp.compute
    _run(app, dp)
    assert dp.fail_row.isHidden() and dp.error == ''
    dp.shutdown()


def test_shared_widgets_moved_out_of_the_event_page():
    from vantage.ui import charts, widgets
    from vantage.ui.workspaces import event_ws
    assert widgets.Note is event_ws.Note and widgets.elided is event_ws.elided
    assert charts.LabelledChart is event_ws.LabelledChart is widgets.LabelledChart
    assert issubclass(charts.LabelledChart, charts.ChartBase)
    with pytest.raises(AttributeError):
        widgets.NoSuchWidget


def test_the_gnss_guide_reads_the_page_stale_flag():
    """A hidden GNSS page holding a result of an older design reported 'done'."""
    from vantage.assistant import page_guide as PG
    p = samples.tigor_sample_project()
    p.active_uid = next(v for v in p.variants if v.sensors).uid
    pg = SimpleNamespace(result=object(), busy=False, stale=True)
    win = SimpleNamespace(_page_widgets={'gnss': pg}, ctx=SimpleNamespace(settings=None), _jobs={})
    assert PG.GUIDES['gnss'].stale == 'stale'
    st = PG.page_state('gnss', p, win)
    assert st['status'] == 'stale' and st['stale'] and st['has_result']
    pg.stale = False
    assert PG.page_state('gnss', p, win)['status'] == 'done'


class Talking(DemoPage):
    """Its study says which step it is at; a second piece of work of its own that Cancel stops."""

    def init_state(self):
        super().init_state()
        self.downloading = False

    def compute(self, snapshot, engine, progress, cancel):
        progress(0.3, 'meshing the frame')
        return super().compute(snapshot, engine, progress, cancel)

    def extra_busy(self):
        return self.downloading

    def cancel(self):
        self.downloading = False
        done = super().cancel()
        self.refresh_status()
        return done


@pytest.mark.gui
def test_progress_text_shows_and_cancel_follows_other_work(app, store):
    pg = Talking(_ctx(store))
    pg.show()
    pg.gate.clear()
    assert pg.run()
    assert wait(app, lambda: pg.status.text() == 'meshing the frame')      # the base shows the step by default
    pg.gate.set()
    assert wait(app, lambda: not pg.busy) and pg.status.text().endswith(': done')
    assert not pg.b_cancel.isVisibleTo(pg)
    pg.downloading = True                           # no run, but work of the page's own: Cancel shows for it
    pg.refresh_status()
    assert pg.b_cancel.isVisibleTo(pg) and pg.b_run.isEnabled()
    pg.b_cancel.click()
    assert not pg.downloading and not pg.b_cancel.isVisibleTo(pg)
    pg.shutdown()


@pytest.mark.gui
def test_run_now_and_take_result(app, store):
    ctx = _ctx(store)
    pg = DemoPage(ctx)
    pg.show()
    # ---- run_now: here, on this thread; the result is in when it returns
    jobs = len(pg.jobs.history)
    assert pg.run_now() is True
    assert pg.result is not None and not pg.busy and not pg.stale and len(pg.jobs.history) == jobs
    assert pg.status.text().endswith(': done') and pg.last_run_s is not None and pg.out.text()
    pg.gate.clear()
    assert pg.run()                                 # a run in the background is abandoned by run_now
    job = pg._job
    pg.gate.set()
    assert pg.run_now() and job.cancelled and not pg.busy

    def boom(snapshot, engine, progress, cancel):
        raise RuntimeError('no body')
    pg.compute = boom
    assert pg.run_now() is False and pg.status.text() == 'Failed: no body' and not pg.busy
    assert not pg.fail_row.isHidden() and 'Traceback' in pg.error
    del pg.compute
    # ---- take_result: a result made elsewhere for the design as it is, shown as the page's own
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.04)
    assert pg.stale and pg.badge_shown()
    made = {'variant': store.variant.name, 'x': cam.x, 'bus': 12.0}
    drawn = len(pg.drawn)
    assert pg.take_result(None) is False and pg.stale
    assert pg.take_result(made) is True
    assert pg.result is made and not pg.stale and not pg.badge_shown() and pg.drawn[-1] is made
    assert len(pg.drawn) == drawn + 1 and pg.status.text().endswith(': done') and pg.fail_row.isHidden()
    store.set_cam(cam.uid, x=cam.x + 0.04)          # and it goes out of date like any other
    assert pg.stale and pg.badge_shown()
    pg.gate.clear()
    assert pg.run()                                 # taking a result abandons the run in progress
    job = pg._job
    newer = dict(made, x=cam.x)
    assert pg.take_result(newer) and job.cancelled and not pg.busy and pg.result is newer and not pg.stale
    pg.gate.set()
    pump(app, 0.2)
    assert pg.result is newer
    # a key given: the result is of that design, whatever the project is now
    assert pg.take_result(made, key=('some', 'other design')) and pg.stale and pg.badge_shown()
    pg.shutdown()


class Shadowing(DemoPage):
    def init_state(self):
        super().init_state()
        self._shown = False                         # (the name of a method of the base)


class ShadowingClass(DemoPage):
    refresh = None


@pytest.mark.gui
def test_a_page_attribute_with_a_reserved_name_is_refused_when_the_page_is_built(app, store):
    from vantage.ui import pagebase
    with pytest.raises(TypeError, match=r'Shadowing\._shown is set to a bool'):
        Shadowing(_ctx(store))
    with pytest.raises(TypeError, match=r'ShadowingClass\.refresh is not callable'):
        ShadowingClass(_ctx(store))
    assert {'_shown', 'run', 'refresh', 'key', 'export', 'cancel', 'compute', 'take_result'} <= set(pagebase.RESERVED)
    pg = DemoPage(_ctx(store))                      # a callable in its place is fine (the tests swap compute)
    pg.compute = lambda *a: None
    pg._check_reserved()
    pg.shutdown()


class Sometimes(AutoPage):
    """Runs by itself only while that is quick (the page decides), with a long blurb."""
    blurb = ('A long explanation of what this study works out and what it needs, which takes several lines in a '
             'narrow side panel and must not be cut off or written over the settings under it.')

    def init_state(self):
        super().init_state()
        self.quick = False

    def should_auto(self):
        return self.quick


@pytest.mark.gui
def test_a_page_decides_when_it_runs_by_itself_and_run_stops_the_pending_timer(app, store):
    pg = Sometimes(_ctx(store))
    pg.resize(700, 260)                             # a short window
    pg.show()
    pump(app, 0.2)
    assert pg.result is None and not pg.busy and not pg.timer.isActive()       # not by itself: should_auto() is False
    # the blurb and the status line ask for the height their words take at the width they have
    b = pg.blurb_label
    assert b.heightForWidth(b.width()) > b.fontMetrics().height() * 2          # (it does wrap to several lines)
    assert b.minimumSizeHint().height() >= b.heightForWidth(b.width()) and b.height() >= b.heightForWidth(b.width())
    pg.status_text = 'A status line long enough to wrap in this panel: ' + 'seven words that go on and on ' * 3
    pg.refresh_status()
    pump(app, 0.1)
    s = pg.status
    assert s.minimumSizeHint().height() >= s.heightForWidth(s.width()) > s.fontMetrics().height()
    below = pg.b_run.mapTo(pg, QPoint(0, 0)).y()
    assert s.mapTo(pg, QPoint(0, 0)).y() + s.heightForWidth(s.width()) <= below + 1    # not written over the buttons
    # ---- by itself once the page says so; a run by hand takes the place of the one that was due
    pg.quick = True
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert pg.timer.isActive()
    pg.gate.clear()
    assert pg.run() and not pg.timer.isActive()
    job = pg._job
    pump(app, 0.1)                                  # (the 20 ms the timer had left)
    assert pg._job is job                           # no second run on top of it
    pg.gate.set()
    assert wait(app, lambda: not pg.busy and pg.result is not None and not pg.stale)
    store.set_cam(cam.uid, x=cam.x + 0.01)
    assert pg.timer.isActive() and pg.run_now() and not pg.timer.isActive()
    pg.shutdown()


@pytest.mark.gui
def test_a_second_job_of_a_page_is_looked_after_by_the_base(app, store):
    ctx = _ctx(store)
    pg = DemoPage(ctx)
    pg.show()
    gate = threading.Event()
    got, failed = [], []

    def verify(progress, cancel):
        while not gate.is_set() and not cancel():
            time.sleep(0.005)
        return None if cancel() else 'verified'
    # Cancel shows while it goes, without a run; it is the page's job on the manager
    job = pg.start_extra('Verifying', verify, got.append)
    assert job is not None and job.owner is pg and pg.jobs.of(pg) == [job]
    assert pg.extra_busy() and not pg.busy and pg.b_cancel.isVisibleTo(pg) and pg.b_run.isEnabled()
    gate.set()
    assert wait(app, lambda: got == ['verified'])
    assert not pg.extra_busy() and not pg.b_cancel.isVisibleTo(pg)
    # Cancel stops it: its on_done hears None once the work has stopped
    gate.clear()
    job = pg.start_extra('Verifying', verify, got.append)
    assert wait(app, lambda: job.status == RUNNING)
    pg.b_cancel.click()
    assert job.cancelled and wait(app, lambda: got == ['verified', None])
    assert not pg.extra_busy() and not pg.b_cancel.isVisibleTo(pg)
    # a failure without a handler of the page's own: the base's error line
    def boom(progress, cancel):
        raise OSError('the file is gone')
    pg.start_extra('Reading', boom)
    assert wait(app, lambda: not pg.extra_busy())
    assert not pg.fail_row.isHidden() and pg.fail_line.text.text() == 'OSError: the file is gone'
    pg.start_extra('Reading', boom, None, failed.append)
    assert wait(app, lambda: failed) and failed[0].startswith('OSError: the file is gone')
    # another project: it is let go and never calls back; the same at shutdown
    job = pg.start_extra('Verifying', verify, got.append)
    assert wait(app, lambda: job.status == RUNNING)
    store.set_project(samples.tigor_sample_project())
    assert job.cancelled and not pg.extra_busy() and not pg.b_cancel.isVisibleTo(pg)
    job2 = pg.start_extra('Verifying', verify, got.append, bound=False)
    assert wait(app, lambda: job2.status == RUNNING)
    pg.shutdown()
    gate.set()
    pump(app, 0.3)
    assert job2.cancelled and got == ['verified', None] and pg.start_extra('Late', verify) is None
    pg.deleteLater()


@pytest.mark.gui
def test_settings_panel_keeps_its_footer_in_view(app):
    """For a page with a shell of its own: scrolling settings, as wide as they need, and a footer outside them."""
    from PyQt6.QtWidgets import QVBoxLayout, QWidget
    from vantage.ui.pagebase import scrolling, settings_panel
    body = QWidget()
    bl = QVBoxLayout(body)
    rows = []
    for i in range(30):
        row = QLabel(f'setting {i}')
        row.setFixedSize(360, 22)
        bl.addWidget(row)
        rows.append(row)
    footer = QWidget()
    fl = QVBoxLayout(footer)
    run = QPushButton('Run')
    fl.addWidget(run)
    panel = settings_panel(body, footer, min_width=300)
    assert panel.scroll.widget() is body and panel.footer is footer and panel.body is body
    panel.resize(200, 220)                          # narrower and far shorter than the settings
    panel.show()
    pump(app, 0.1)
    assert panel.scroll.minimumWidth() >= 360 and panel.minimumSizeHint().width() >= 360
    assert panel.scroll.verticalScrollBar().maximum() > 0                      # the settings scroll …
    r = QRect(run.mapTo(panel, QPoint(0, 0)), run.size())
    assert run.isVisibleTo(panel) and panel.rect().contains(r)                 # … and Run stays in view
    assert r.top() >= panel.scroll.geometry().bottom()
    assert settings_panel(QWidget()).footer is None and scrolling(QWidget()).widgetResizable()
    panel.deleteLater()
