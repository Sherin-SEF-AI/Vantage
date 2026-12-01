"""Round 18, page group C on the page base (ui.pagebase) and the job manager (ui.jobs): fleet, drive-log check,
requirements, foundation models, learned detection model, install guide, critical targets in CARLA, imaging radar,
road and body motion, as-built check, simulation campaigns, materials; and the bugs fixed on the way:

- opening Foundation models imports neither torch nor transformers (a fresh process shows it);
- the Install guide's coach reads no key (no keyring) until the user asks it something;
- Imaging radar says what it needs and offers one click to try it instead of empty panels;
- nothing on the CARLA pages runs, or starts a process, by itself.

Tiers: every test builds a page or the window (gui); slow where its own call takes more than about 3 s, subprocess
where it starts one."""
import json
import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QRect
from PyQt6.QtWidgets import QApplication, QLabel, QSizePolicy

from vantage.core import samples
from vantage.ui.jobs import JobManager
from vantage.ui.pagebase import PageBase, SyncPage
from vantage.ui.store import ProjectStore, Section, study

pytestmark = pytest.mark.gui
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ON_BASE = ('fleet', 'drivelog', 'foundation', 'critical_carla', 'imaging_radar', 'asbuilt', 'campaign')
OWN_SHELL = ('requirements', 'perf_model', 'guide', 'terrain', 'materials')        # editors, live tools, controllers
RUN_ONLY = ('drivelog', 'foundation', 'critical_carla', 'asbuilt', 'campaign')     # never by themselves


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


def wait(app, cond, timeout=60.0):
    t = time.time()
    while time.time() - t < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return False


def settle(app, w, timeout=120):
    pump(app, 0.15)
    an = w.ctx.analysis
    wait(app, lambda: not (an._busy or an.timer.isActive()), timeout)
    pump(app, 0.15)


def _delete_now(app):
    """deleteLater() only takes effect when an event loop returns; the tests have none, so deliver it by hand."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.2)


@pytest.fixture()
def store(app):
    return ProjectStore(samples.tigor_sample_project())


def _ctx(store):
    return SimpleNamespace(store=store, window=None, analysis=None, msg=lambda *a: None, settings=None)


def _data_rig(project):
    return next(v for v in project.variants if any(s.kind == 'radar' for s in v.sensors))


@pytest.fixture(scope='module')
def win(app):
    """One window for the module. No CARLA server is ever found (the port is not really probed), and nothing of
    CARLA may start while it lives: a server, a bridge or a client is refused and recorded (other short commands
    pass: the exports' provenance asks git and uname about the checkout and the machine)."""
    from vantage.sim import server as SV
    from vantage.ui.mainwindow import MainWindow
    probes, started = [], []
    real_port_open, real_popen = SV.port_open, subprocess.Popen

    def port_open(*a, **k):
        probes.append(a)
        return False

    def popen(*a, **k):
        cmd = a[0] if a else k.get('args')
        text = ' '.join(str(x) for x in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
        if not any(word in text.lower() for word in ('carla', 'systemd-run', 'bridge')):
            return real_popen(*a, **k)
        started.append(cmd)
        raise AssertionError(f'CARLA was started from a page: {cmd}')
    SV.port_open, subprocess.Popen = port_open, popen
    w = MainWindow(samples.tigor_sample_project(), soft_3d=True)
    w.probes, w.started = probes, started
    w.resize(1366, 768)
    w.show()
    assert wait(app, lambda: w.ctx.analysis.result is not None, 120)
    settle(app, w)
    yield w
    settle(app, w)
    w.store.undo.setClean()
    w.close()
    w.deleteLater()
    _delete_now(app)                                    # freed here: a window kept alive costs the next module memory
    SV.port_open, subprocess.Popen = real_port_open, real_popen


def _hold(pg, result=None):
    """Give a page a result of the project as it is without running its study (a recording, CARLA or a model would
    be needed): what the staleness, the badge and the tear-down do with a result is the base's, and is asked here."""
    v = pg.ctx.store.project.variant
    # (the few fields the pages read off a result while they follow an edit: none of them draws it)
    pg.result = result if result is not None else SimpleNamespace(
        held=True, path='', scan=None, variant_uid=v.uid, extrinsics=[], cameras=[], asbuilt=None, records=[],
        drives=[], states={})
    pg._result_key, pg._result_for = pg.current_key(), (v.uid, v.name)
    pg.refresh_status()                                 # (not refresh(): a stand-in result cannot be drawn)
    return pg.result


# ============================================================================================ foundation models
PROBE = r'''
import json, os, sys, tempfile
from types import SimpleNamespace
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from PyQt6.QtWidgets import QApplication
app = QApplication([])
from vantage.core import detection as DT, foundation_models as FM, foundation_range as FR, samples
os.environ[DT.ENV_DIR] = tempfile.mkdtemp()
os.environ[FM.ENV_DIR] = tempfile.mkdtemp()
from vantage.ui.store import ProjectStore
from vantage.ui.theme import THEME, load_fonts
load_fonts(); THEME.apply(app, 'dark')
store = ProjectStore(samples.tigor_sample_project())
ctx = SimpleNamespace(store=store, window=None, analysis=None, msg=lambda *a: None)
from vantage.ui.workspaces.foundation_ws import FoundationPage
heavy = lambda: sorted(m for m in ('torch', 'transformers') if m in sys.modules)
out = {'imported_module': heavy()}
pg = FoundationPage(ctx)
pg.show(); app.processEvents()
out['shown'] = heavy()
st = FR.settings_of(store.project)
store.edit_study('foundation', lambda p: setattr(p.analysis, 'foundation', dict(st.to_dict(), recordings=['/nowhere'])),
                 'a recording')
app.processEvents()
out['ran'] = pg.run()
out['status'] = pg.status_text
out['after_run'] = heavy()
out['model_status'] = pg.model_status.text.text()
out['device'] = pg.device_label.text()
print('PROBE ' + json.dumps(out))
'''


@pytest.mark.subprocess
@pytest.mark.slow
def test_foundation_page_opens_without_torch_or_transformers():
    """A fresh process: importing the page's module, building it, showing it, editing a setting and pressing Run
    with models that are not downloaded imports neither torch nor transformers (seconds, on the window's thread,
    before the fix), and the page still says what is missing."""
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''), CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([sys.executable, '-c', PROBE], capture_output=True, text=True, timeout=300, env=env, cwd=REPO)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith('PROBE ')), None)
    assert line, r.stderr[-2000:]
    out = json.loads(line[6:])
    assert out['imported_module'] == [] and out['shown'] == [] and out['after_run'] == [], out
    assert out['ran'] is False and 'not downloaded' in out['status']          # said without loading anything
    assert out['model_status'].startswith(('Not downloaded:', 'The foundation models need', 'Foundation'))
    assert out['device'] in ('GPU when it has memory free, else CPU', 'no torch')


def test_foundation_page_asks_find_spec_never_an_import(app, store, monkeypatch, tmp_path):
    from vantage.core import detection as DT
    from vantage.core import foundation_models as FM
    from vantage.ui.workspaces import foundation_ws as FW
    monkeypatch.setenv(DT.ENV_DIR, str(tmp_path / 'models'))
    monkeypatch.setenv(FM.ENV_DIR, str(tmp_path / 'foundation'))

    def never(*a, **k):
        raise AssertionError('the page asked core.foundation_models to import torch')
    monkeypatch.setattr(FM, 'torch_missing', never)
    monkeypatch.setattr(FM, 'device_info', never)
    pg = FW.FoundationPage(_ctx(store))
    pg.show()
    pump(app, 0.1)
    assert isinstance(pg, PageBase) and not pg.auto and not pg.busy and pg.result is None
    assert pg.b_run.text() == 'Run' and pg.b_records.text() == 'To rig model'
    # a package that is not installed: said, from find_spec alone
    monkeypatch.setattr(FW, 'PACKAGES', ('vantage_no_such_package',))
    assert FW.packages_missing() == FM.TORCH_MISSING
    pg._sync_fields()
    assert pg.model_status.text.text() == FM.TORCH_MISSING and pg.device_label.text() == 'no torch'
    pg._set('a recording', recordings=['/nowhere'])
    assert not pg.run() and pg.status_text == FM.TORCH_MISSING and not pg.busy
    # installed, the models not downloaded: Run says which, no job is made
    monkeypatch.setattr(FW, 'PACKAGES', ('json',))
    assert FW.packages_missing() is None
    pg._sync_fields()
    assert pg.model_status.text.text().startswith('Not downloaded:')
    assert pg.device_label.text() == FW.DEVICE_TEXT['auto']
    assert not pg.run() and 'not downloaded' in pg.status_text and not pg.jobs.jobs
    # its own setting is its own section, undoable; a held result is marked by a camera edit and cleared by undo
    heard = []
    store.changed.connect(heard.append)
    pg._set('iou 0.6', iou=0.6)
    assert heard == [{study('foundation')}] and pg.settings.iou == 0.6
    store.changed.disconnect(heard.append)
    _hold(pg)
    assert not pg.stale and not pg.badge_shown()
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.stale and pg.badge_shown() and 'Run again' in pg.status.text()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    pg._set('iou 0.7', iou=0.7)
    assert pg.stale and pg.badge_shown()
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.badge_shown() and pg.range_table.rowCount() == 0
    pg.shutdown()


# ============================================================================================ the install guide
def test_install_guide_reads_no_key_until_the_coach_is_asked(app, win, monkeypatch):
    """Opening the Install guide, starting a new session and the coach's own event check never look for the key
    (the system keyring in the app); the first question does, on a worker."""
    from vantage.assistant import claude as CL
    from vantage.assistant import secrets
    calls = []

    def load(provider='groq'):
        calls.append(provider)
        return None, None                               # no key: nothing is ever sent anywhere

    def keyring():
        raise AssertionError('the keyring was asked for')
    monkeypatch.setattr(secrets, 'load', load)
    monkeypatch.setattr(secrets, '_keyring', keyring)
    if CL.anthropic is None:                            # the SDK's absence would answer before the key is looked for
        monkeypatch.setattr(CL, 'anthropic', SimpleNamespace())
    assert 'guide' not in win._page_widgets             # built here, with the key store watched
    win.set_page('guide')
    pg = win.page('guide')
    pump(app, 0.3)
    assert getattr(pg, 'honest_size', False) and isinstance(pg.jobs, JobManager) and pg.jobs is win.jobman
    assert calls == [] and pg.coach is not None
    assert 'its key is read when you first ask' in pg.coach_note.text() or 'SDK' in pg.coach_note.text()
    pg.reset()                                          # a new session (another project, an edit): still nothing
    assert pg.auto_coach.isChecked()
    pg._maybe_coach()                                   # the loop's event check, On events ticked
    pump(app, 0.2)
    assert calls == [] and pg._coach_job is None
    # the user asks: now the key is looked for (and found missing), on the worker
    pg.ask_edit.setText('Where do I start?')
    pg.ask()
    assert pg._coach_job is not None and 'Where do I start?' in pg.coach_view.toPlainText()
    assert wait(app, lambda: pg._coach_job is None, 60)
    assert calls and set(calls) == {'claude'} and 'no Claude key' in pg.coach_note.text()
    n = len(calls)
    pg._maybe_coach()                                   # no key: quiet again until the next question
    pump(app, 0.2)
    assert len(calls) == n and pg._coach_job is None
    # a board plan worked out for one session is not applied to the next (and never to another project)
    done = []
    monkeypatch.setattr(pg, '_apply_plan', done.append)
    old = pg.session
    assert pg._start_job(lambda: ('plan', {'targets': [], 'stands': [], 'cameras': []}), 'test plan')
    assert pg._busy
    pg.reset()
    assert pg.session is not old and not pg._busy
    pump(app, 0.5)
    assert done == [] and not pg._busy
    pg.stop()
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ imaging radar
@pytest.mark.slow
def test_imaging_radar_says_what_it_needs_and_tries_it_in_one_click(app, store):
    """The sample opens on a variant without a radar, and its data rig's radars are zone models: instead of empty
    panels the page says so and offers the step that gives it something to draw, as one undo step."""
    from vantage.core import imaging_radar as IR
    from vantage.ui.workspaces import imaging_radar_ws as RW
    p = store.project
    rig = _data_rig(p)
    assert not any(s.kind == 'radar' for s in p.variant.sensors)
    need = RW.what_it_needs(p, IR.run(p))
    assert need['variant'] == rig.uid and need['button'] == f'Try it on {RW._short(rig.name)}'
    assert len(need['button']) <= len('Try it on ') + RW.NAME_CHARS and RW._short('4-cam') == '4-cam'
    assert need['model'] == RW.imaging_models(p)[0][0] == RW.TRY_MODELS[0] and 'no visible radar' in need['text']
    assert RW.what_it_needs(p, None) is None
    pg = RW.ImagingRadarPage(_ctx(store))
    pg.resize(1100, 700)
    pg.show()
    assert isinstance(pg, PageBase) and pg.auto
    assert wait(app, lambda: pg.result is not None and not pg.busy, 120)
    assert pg.result.radars == [] and not pg.stale
    assert pg.need_box.isVisibleTo(pg) and pg.b_try.isVisibleTo(pg) and pg.b_try.text() == need['button']
    assert pg.need.text.text() == need['text'] and pg.t_radars.rowCount() == 0
    # one click: the variant with radars, evaluated as an imaging radar; held back to look at the page in between
    pg.timer.setInterval(600000)
    n = store.undo.count()
    pg.b_try.click()
    assert store.undo.count() == n + 1 and p.active_uid == rig.uid
    assert IR.settings_of(p).swap_model == RW.TRY_MODELS[0]
    assert pg.stale and pg.badge_shown() and not pg.need_box.isVisibleTo(pg)      # a notice of another design: gone
    store.undo.undo()                                                           # the one step back
    assert p.active_uid != rig.uid and IR.settings_of(p).swap_model == ''
    assert not pg.stale and not pg.badge_shown() and pg.need_box.isVisibleTo(pg)
    store.undo.redo()
    pg.timer.setInterval(20)
    pg.timer.start()
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale and pg.result.radars, 240)
    assert all(r['swapped'] and r['beam'] is not None for r in pg.result.radars)
    assert not pg.need_box.isVisibleTo(pg) and pg.t_radars.rowCount() == len(pg.result.radars) == 5
    assert pg.cut_az.deg is not None and pg.map.img is not None and pg.lobe.tri is not None      # panels drawn
    # the radars as they are (zone models): the ranges and ghosts show, and the notice offers the what-if
    assert pg.set_option('swap_model', '')
    assert wait(app, lambda: not pg.busy and not pg.stale and pg.result.settings.swap_model == '', 240)
    assert pg.need_box.isVisibleTo(pg) and pg.b_try.text().startswith('Evaluate as ')
    assert 'zone models' in pg.need.text.text() and pg.radar()['beam'] is None
    pg.b_try.click()
    assert wait(app, lambda: not pg.busy and not pg.stale and pg.result.settings.swap_model == RW.TRY_MODELS[0], 240)
    assert not pg.need_box.isVisibleTo(pg) and pg.cut_az.deg is not None
    # a variant alone in its project without a radar: a note naming a model to add, no button
    q = samples.tigor_sample_project()
    q.variants[:] = [v for v in q.variants if not any(s.kind == 'radar' for s in v.sensors)]
    need = RW.what_it_needs(q, IR.run(q))
    assert need['button'] == '' and not need['variant'] and 'Add a radar' in need['text']
    # another project: the result goes, and the page works it out again
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.badge_shown()
    pg.shutdown()


# ============================================================================================ fleet
def test_fleet_page_is_worked_out_on_the_spot_and_follows_the_project(app, store, tmp_path):
    from vantage.core import fleet as FL
    from vantage.ui.workspaces.fleet_ws import FleetPage
    p = store.project
    pg = FleetPage(_ctx(store))
    assert isinstance(pg, SyncPage) and not pg.b_run.isVisibleTo(pg)
    pg.resize(1000, 560)
    pg.show()
    pump(app, 0.1)
    assert pg.result is not None and pg.result.vehicles == [] and not pg.stale and not pg.b_export.isEnabled()
    vid = pg.add_vehicle('V1')
    pg.import_variant(p.active_uid)
    assert len(pg.result.vehicles) == 1 and pg.vtable.rowCount() == 1 and pg.rtable.rowCount() == 1
    assert not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled()
    assert pg.status.text.text().startswith('Added ')                  # the page's own line, in the base's footer
    # hidden: nothing is worked out, what is held is marked; shown again it is of the project
    pg.hide()
    first = pg.result
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.2)
    assert pg.result is first and pg.stale
    store.undo.undo()
    assert not pg.stale                                                 # back on the design it was worked out for
    store.set_cam(cam.uid, x=cam.x + 0.2)
    pg.show()
    pump(app, 0.1)
    assert pg.result is not first and not pg.stale and not pg.badge_shown()
    assert pg.result.cell(vid, cam.tag)['verdict'] != 'ok'              # the plan moved 200 mm off the record
    # the settings are the fleet's own section; the page scrolls in a small window instead of squeezing
    heard = []
    store.changed.connect(heard.append)
    assert pg._set('position 3 mm', pos_tol_mm=3.0)
    assert heard == [{Section.FLEET}] and pg.result.settings.pos_tol_mm == 3.0
    store.changed.disconnect(heard.append)
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored and pg.sizeHint().width() <= 960
    r1, r2 = (QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in (pg.b_median, pg.b_export))
    assert not r1.intersects(r2)
    paths = pg.export(str(tmp_path))
    assert len(paths) == 3 and all(os.path.exists(x) for x in paths)
    with open(paths[0], encoding='utf-8') as fh:
        assert json.load(fh)['vehicles'][0]['name'] == 'V1'
    # another project: no vehicle of the old one is left
    store.set_project(samples.tigor_sample_project())
    pump(app, 0.1)
    assert pg.result is not None and pg.result.vehicles == [] and pg.vtable.rowCount() == 0 and pg.sel_vehicle == ''
    assert FL.vehicles(store.project) == []
    pg.shutdown()


# ============================================================================================ in the window
def test_pages_are_on_the_base_or_the_job_manager(app, win):
    """Every page of the group: built on PageBase, or (an editor, a live tool, a controller's view) on the window's
    job manager with panes that scroll; none of them is squeezed by the window any more."""
    for name in ON_BASE + OWN_SHELL:
        pg = win.page(name)
        assert getattr(pg, 'honest_size', False), name
        assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored, name
        assert pg.sizeHint().width() <= 960, name
        jobs = pg.jobs if hasattr(pg, 'jobs') else pg.ctl.jobs
        assert jobs is win.jobman, name
        assert not hasattr(pg, 'sig') and not hasattr(getattr(pg, 'ctl', None), 'sig'), name     # no private threads
        if name in ON_BASE:
            assert isinstance(pg, PageBase) and pg.b_export.text() and isinstance(pg.status, (QLabel, type(pg.status)))
            assert pg.auto == (name not in RUN_ONLY), name
        else:
            assert not isinstance(pg, PageBase), name
    assert win.page('fleet').depends == {Section.FLEET, Section.VARIANT}


@pytest.mark.slow
def test_showing_the_run_only_pages_starts_nothing(app, win):
    """Drive-log check, as-built check, foundation models, critical targets in CARLA and campaigns: showing them
    and editing the design starts no job, and nothing starts a process or a CARLA server (the window fixture fails
    on any process). The CARLA pages plan and say what a run would cost; Run refuses without what it needs."""
    from vantage.assistant import page_guide as PG
    st = win.store
    for name in RUN_ONLY:
        win.set_page(name)
        pg = win.page(name)
        pump(app, 0.4)
        assert not pg.busy and pg.result is None and not win.jobman.by_kind(pg.job_kind), name
        assert pg.b_run.isVisibleTo(pg) and not pg.b_cancel.isVisibleTo(pg) and not pg.badge_shown(), name
        state = PG.page_state(name, st.project, win)
        assert not state['has_result'] and not state['running'] and not state['stale'], name
    cam = st.variant.cameras[0]
    crit, camp = win.page('critical_carla'), win.page('campaign')
    win.set_page('critical_carla')
    st.set_cam(cam.uid, x=cam.x + 0.03)
    pump(app, 0.6)                                       # past the base's own delay: nothing follows the edit
    assert not crit.busy and not camp.busy
    assert not any(win.jobman.by_kind(win.page(n).job_kind) for n in RUN_ONLY)
    st.undo.undo()
    assert isinstance(crit.plan_lbl, QLabel) and isinstance(camp.cost, QLabel)      # the guide's estimate labels
    win.set_page('campaign')
    pump(app, 0.3)
    assert camp.cost.isVisibleTo(camp) and camp.cost.text()                     # the estimate, in the footer
    assert not crit.run() and 'Add critical targets first' in crit.status_text and not crit.busy
    assert win.started == []                             # no server, bridge or client was started
    assert all(a[:1] == ('127.0.0.1',) for a in win.probes)                     # a server is looked for at most
    # the campaign's and the comparison's own settings: their own sections, no coverage analysis for them
    settle(app, win)
    runs = win.ctx.analysis.runs
    heard = []
    st.changed.connect(heard.append)
    assert camp._set('target 0.8', target=0.8) and crit._set('weather', weather='CloudyNoon')
    settle(app, win)
    assert heard == [{study('campaign')}, {study('critical_carla')}] and win.ctx.analysis.runs == runs
    st.changed.disconnect(heard.append)
    st.undo.undo()
    st.undo.undo()
    win.set_page('viewports')
    settle(app, win)


def test_a_held_result_is_marked_by_an_edit_cleared_by_undo_and_dropped_with_the_project(app, win):
    """The run-only pages hold results that take a recording, a model or CARLA to make: with a stand-in result the
    base's promise is checked on each page's own key: a camera edit and the page's own setting mark it (badge up,
    the guide says stale), undo makes it current again, another project drops it."""
    from vantage.assistant import page_guide as PG
    st = win.store
    edits = {'drivelog': lambda pg: pg._set('tolerance', tolerance_deg=0.7),
             'asbuilt': lambda pg: pg._set('frames', frames=7),
             'foundation': lambda pg: pg._set('iou 0.6', iou=0.6),
             'critical_carla': lambda pg: pg._set('weather', weather='CloudyNoon'),
             'campaign': lambda pg: pg._set('target 0.8', target=0.8)}
    for name in RUN_ONLY:
        win.set_page(name)
        pg = win.page(name)
        pump(app, 0.2)
        _hold(pg)
        assert not pg.stale and not pg.badge_shown() and pg.b_export.isEnabled(), name
        cam = st.variant.cameras[0]
        st.set_cam(cam.uid, yaw=cam.yaw + 1.0)
        pump(app, 0.05)
        assert pg.stale and pg.badge_shown() and pg.badge.text.text().startswith('For '), name
        assert PG.page_state(name, st.project, win)['stale'], name
        st.undo.undo()
        pump(app, 0.05)
        assert not pg.stale and not pg.badge_shown(), name
        assert edits[name](pg), name
        assert pg.stale and pg.badge_shown(), name
        st.undo.undo()
        assert not pg.stale and not pg.badge_shown(), name
    held = [win.page(n) for n in RUN_ONLY]
    st.set_project(samples.tigor_sample_project())
    pump(app, 0.3)
    assert all(pg.result is None and not pg.badge_shown() and not pg.busy for pg in held)
    assert win.started == []
    win.set_page('viewports')
    settle(app, win)


@pytest.mark.slow
def test_study_edits_are_their_own_section_and_the_road_is_not(app, win, tmp_path, monkeypatch):
    """Requirements, the learned model and the materials store their settings on their own section (no coverage
    analysis for them); the road's stay an edit of 'analysis', because the coverage engine reads the road. Their
    studies run as jobs of the window's manager, bound to the project."""
    from vantage.core import perf_model as PM
    from vantage.core import terrain as TR
    monkeypatch.setenv('VANTAGE_PERF_DIR', str(tmp_path / 'perf'))
    st, an = win.store, win.ctx.analysis
    settle(app, win)
    heard = []
    st.changed.connect(heard.append)
    # ---- requirements
    win.set_page('requirements')
    rq = win.page('requirements')
    runs = an.runs
    assert rq.add_from_plan() or rq.add_template(0)
    settle(app, win)
    assert heard and all(h == {study('requirements')} for h in heard) and an.runs == runs
    assert rq.table.rowCount() >= 1 and rq.b_run.isEnabled() and rq._seen == st.design_key(None)
    win.set_page('viewports')
    st.undo.undo()                                       # hidden: evaluated again when it shows
    assert rq._seen != st.design_key(None)
    win.set_page('requirements')
    pump(app, 0.1)
    assert rq._seen == st.design_key(None) and rq.table.rowCount() == 0
    # ---- the learned model
    del heard[:]
    win.set_page('perf_model')
    pm = win.page('perf_model')
    assert pm._stale and pm.result is None and not pm.busy
    pm._set('κ 0.5', kappa=0.5)
    settle(app, win)
    assert heard == [{study('perf_model')}] and PM.settings_of(st.project).kappa == 0.5 and an.runs == runs
    st.undo.undo()
    assert pm.train() is True and pm.busy and win.jobman.by_kind('perf_model') is pm._job
    assert pm._job.generation == st.generation           # bound: another project drops it
    assert wait(app, lambda: not pm.busy, 120)
    assert pm.model is None or not pm.model.trained      # no records: nothing to train on, and it says so
    assert pm.status_text and 'Training' not in pm.status_text
    # ---- materials: the study's own section, a quiet job
    del heard[:]
    win.set_page('materials')
    mt = win.page('materials')
    assert wait(app, lambda: mt.ctl.result is not None and not mt.ctl.busy and not mt.ctl.stale, 120)
    settle(app, win)
    runs = an.runs
    mt.paint.buttons['metallic'].click()
    assert wait(app, lambda: not mt.ctl.busy and not mt.ctl.stale and mt.ctl.result.settings.paint == 'metallic', 120)
    settle(app, win)
    assert heard == [{study('materials')}] and an.runs == runs and mt.ctl.of_this_project()
    st.undo.undo()
    assert wait(app, lambda: not mt.ctl.busy and not mt.ctl.stale and mt.ctl.result.settings.paint == 'solid', 120)
    # ---- the road: the coverage engine reads it, so its settings are an edit of the analysis
    del heard[:]
    win.set_page('terrain')
    tr = win.page('terrain')
    settle(app, win)
    runs = an.runs
    assert tr.ctl.add_feature('bump')
    assert heard == [{'analysis'}] and TR.settings_of(st.project).features
    assert wait(app, lambda: an.runs > runs, 120)        # the coverage analysis follows the road
    assert tr.ctl.run() and tr.ctl.busy and not tr.ctl.quiet            # (it takes over from the page's own run)
    job = tr.ctl._job
    assert job in win.jobman.jobs and job.kind == 'terrain' and job.generation == st.generation
    assert not tr.b_run.isEnabled() and not tr.ctl.run()  # the user's run is going: not started twice
    assert wait(app, lambda: tr.ctl.result is not None and not tr.ctl.busy, 240)
    assert len(tr.ctl.result.features) == 1 and tr.b_run.isEnabled() and not tr.ctl.stale
    st.changed.disconnect(heard.append)
    st.undo.undo()
    # another project: every result of the old one goes
    st.set_project(samples.tigor_sample_project())
    assert wait(app, lambda: not tr.ctl.busy and not mt.ctl.busy, 240)
    assert rq.full is None and pm.result is None and not pm.busy
    assert tr.ctl.result is None or not tr.ctl.result.road
    win.set_page('viewports')
    settle(app, win)


def test_drive_log_and_as_built_open_no_recording_before_they_show(app, win, tmp_path):
    """A recording named in the project is opened for its streams when the page shows, not when the page is built
    (the window builds pages it never shows); Run is refused without one."""
    from vantage.ui.workspaces.asbuilt_ws import AsBuiltPage
    from vantage.ui.workspaces.drivelog_ws import DriveLogPage
    st = win.store
    folder = tmp_path / 'not-a-recording'
    folder.mkdir()
    for cls, key in ((DriveLogPage, 'drivelog'), (AsBuiltPage, 'asbuilt')):
        pg = cls(win.ctx)
        assert pg._info is None and not pg.b_run.isEnabled() and not pg.run() and not pg.busy
        st.edit_study(key, lambda p, k=key: setattr(p.analysis, k, {'path': str(folder)}), 'a folder')
        assert pg._info is None                          # hidden: the folder is not looked into
        pg2 = cls(win.ctx)                               # built with the path already there
        assert pg2._info is None and pg2.settings.path
        pg2.resize(900, 500)
        pg2.show()
        pump(app, 0.2)
        assert pg2._info is not None and pg2.b_run.isEnabled()
        assert pg2.status.text().startswith(('Cannot read', 'Ready'))
        st.undo.undo()
        for x in (pg, pg2):
            x.shutdown()
            x.hide()
            x.deleteLater()
    _delete_now(app)
    settle(app, win)


@pytest.mark.slow
def test_pages_scroll_in_a_small_window(app, win):
    """1024 × 600: no page of the group asks for more than the window has (its panes scroll), the footer's buttons
    do not overlap, and the Run button of a page on the base stays inside its side panel."""
    win.resize(1024, 600)
    pump(app, 0.2)
    try:
        for name in ON_BASE + OWN_SHELL:
            win.set_page(name)
            pg = win.page(name)
            pump(app, 0.25)
            assert pg.isVisible() and pg.width() <= win.width(), name
            assert pg.minimumSizeHint().width() <= pg.width() + 2, (name, pg.minimumSizeHint().width(), pg.width())
            if name not in ON_BASE:
                continue
            foot = [b for b in (pg.b_run, pg.b_cancel, pg.b_export) if b.isVisibleTo(pg)]
            rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in foot]
            assert all(not a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:]), name
            if pg.has_run:
                assert pg.side.rect().contains(QRect(pg.b_run.mapTo(pg.side, QPoint(0, 0)), pg.b_run.size())), name
            # the settings are not cut off: their scroll area fits its panel (and scrolls when the panel is short)
            assert pg.side_scroll.width() <= pg.side.width(), (name, pg.side_scroll.width(), pg.side.width())
    finally:
        win.set_page('viewports')
        win.resize(1366, 768)
        settle(app, win)
