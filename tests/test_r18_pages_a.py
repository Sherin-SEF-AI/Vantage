"""Round 18, package P-A: the pages moved onto the page base (ui.pagebase) and the UI bugs fixed on the way.

Each converted page: a camera edit or a variant switch marks the result it shows and undo clears the mark, a result
is dropped when the project is replaced, a small window scrolls instead of squeezing. The bug fixes have their own
tests beside them. Every test here builds widgets (gui); the ones that take seconds are slow as well."""
import os
import tempfile
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QRect
from PyQt6.QtWidgets import QApplication, QScrollArea, QSizePolicy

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

    def make(cls, show=True, size=(1366, 768)):
        pg = cls(_ctx(store))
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


def _overlaps(widgets, inside):
    """Pairs of visible widgets whose rectangles (in `inside`'s coordinates) intersect."""
    rects = [(w, QRect(w.mapTo(inside, QPoint(0, 0)), w.size())) for w in widgets if w.isVisibleTo(inside)]
    return [(a, b) for i, (a, ra) in enumerate(rects) for b, rb in rects[i + 1:] if ra.intersects(rb)]


def _scrolls_when_small(app, pg, size=(520, 300)):
    """A window far smaller than the page needs: every main pane sits in a scroll area and keeps its minimum."""
    pg.resize(*size)
    pump(app, 0.1)
    assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored
    for pane in pg.panes:
        host = pane.parentWidget().parentWidget()                # the viewport's scroll area
        assert isinstance(host, QScrollArea), pane
        need = pane.minimumSizeHint()
        assert pane.width() >= need.width() and pane.height() >= need.height(), (pane, pane.size(), need)
    foot = [b for b in (pg.b_run, pg.b_export) if b.isVisibleTo(pg)]
    assert not _overlaps(foot, pg)


def _marks_and_clears(app, store, pg, hold=True):
    """A camera edit marks the held result (never stale and unmarked) and undo clears the mark again."""
    assert pg.result is not None and not pg.stale and not pg.badge_shown()
    if hold:
        pg.timer.setInterval(600000)                             # hold the page's own re-run back to look in between
    first = pg.result
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    if isinstance(pg, SyncPage):
        assert pg.result is not first and not pg.stale and not pg.badge_shown()     # worked out on the spot
    else:
        assert pg.result is first and pg.stale and pg.badge_shown()
    store.undo.undo()
    pump(app, 0.05)
    assert not pg.stale and not pg.badge_shown()


# ============================================================================================ aerodynamics
def test_aero_is_a_sync_page_and_shows_the_vehicle_figures_it_uses(app, store, page, tmp_path):
    """The bug: Cd, frontal area and mass read 0 on the sample project (0 only means "work it out")."""
    from vantage.core import aero as AE
    from vantage.ui.workspaces.aero_ws import AeroPage
    pg = page(AeroPage)
    assert isinstance(pg, SyncPage) and pg.settings_key == 'aero' and pg.result is not None
    st, veh = AE.settings_of(store.project), pg.result.vehicle
    assert st.cd_base == 0 and st.frontal_m2 == 0 and st.mass_kg == 0             # stored: automatic
    assert pg.fields['cd_base'].value() == pytest.approx(veh['cd'], abs=1e-3) and veh['cd'] > 0.2
    assert pg.fields['frontal_m2'].value() == pytest.approx(veh['area'], abs=1e-2) and veh['area'] > 1.0
    assert pg.fields['mass_kg'].value() == pytest.approx(veh['mass'], abs=1) and veh['mass'] > 500
    assert all(pg.auto_tags[k].text() == 'auto' for k in ('cd_base', 'frontal_m2', 'mass_kg'))
    # entering a figure sets it (one study edit, heard as the study's own section); 0 goes back to the worked-out one
    heard = []
    store.changed.connect(heard.append)
    pg.fields['cd_base'].committed.emit(0.4)
    assert heard == [{study('aero')}] and AE.settings_of(store.project).cd_base == 0.4
    assert pg.result.vehicle['cd'] == 0.4 and pg.auto_tags['cd_base'].text() == '' and not pg.stale
    pg.fields['cd_base'].committed.emit(0.0)
    assert AE.settings_of(store.project).cd_base == 0 and pg.auto_tags['cd_base'].text() == 'auto'
    assert pg.fields['cd_base'].value() == pytest.approx(veh['cd'], abs=1e-3)
    # the worked-out figure entered again is not a setting
    n = len(heard)
    pg.fields['mass_kg'].committed.emit(pg.auto_value('mass_kg'))
    assert len(heard) == n and AE.settings_of(store.project).mass_kg == 0
    store.changed.disconnect(heard.append)
    _marks_and_clears(app, store, pg)
    assert any(p.endswith('aero.json') for p in pg.export(str(tmp_path)))
    _scrolls_when_small(app, pg)
    # another project: the result of the old one goes at once
    old = pg.result
    store.set_project(samples.tigor_sample_project())
    assert pg.result is not old and not pg.stale


# ============================================================================================ tolerance study
@pytest.mark.slow
def test_tolerance_run_button_follows_the_job_however_it_ends(app, win):
    """The bug: the page disabled Run and waited for a callback to enable it again; a job that never called back
    (cancelled, dropped with its project, or never started because one was running) left it disabled."""
    from vantage.core.tolerance import TolSettings
    settle(app, win)
    win.set_page('tolerance')
    pg = win.page('tolerance')
    pg.samples.set_value(4000)
    assert pg.b_run.isEnabled()
    # a job the window already runs (the bottom panel started it): the page's Run does nothing, and says so
    win.run_tolerance(TolSettings(samples=4000, seed=2))
    assert 'tolerance' in win._jobs and not pg.b_run.isEnabled()
    pg.run()
    assert len(win.jobman.jobs) == 1 and not pg.b_run.isEnabled()
    # cancelled: neither show_result nor a failure need arrive for the button to come back
    job = win.jobman.by_kind('tolerance')
    win.jobman.forget(job)                           # no callback at all, as when its owner let go of it
    assert wait(app, lambda: 'tolerance' not in win._jobs, 120)
    assert pg.b_run.isEnabled() and pg.result is None
    # a run that ends with its result
    pg.samples.set_value(12)
    pg.run()
    assert not pg.b_run.isEnabled()
    assert wait(app, lambda: 'tolerance' not in win._jobs, 180)
    pump(app, 0.1)
    assert pg.b_run.isEnabled() and pg.result is not None and len(pg.result.blind) == 12 and not pg.stale()
    # a camera edit marks it, undo clears the mark
    cam = win.store.variant.cameras[0]
    win.store.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.stale() and 'run again' in pg.last.text()
    win.store.undo.undo()
    assert not pg.stale() and pg.last.text().startswith('Last run')
    # a result that comes back for a project that has been replaced meanwhile is not shown as this one's
    first = pg.result
    pg.run()
    assert not pg.b_run.isEnabled()
    pg._started = (win.store.generation - 1,) + pg._started[1:]        # as if it had begun on the project before
    assert wait(app, lambda: 'tolerance' not in win._jobs, 180)
    pump(app, 0.1)
    assert pg.result is first and pg.b_run.isEnabled()
    pg.show_result(None)                             # a job that ended with nothing: no crash, the button stays usable
    assert pg.result is first and pg.b_run.isEnabled()
    # the settings scroll in a short window; the buttons stay in view and apart
    assert not _overlaps([pg.b_csv, pg.b_run], pg)
    win.set_page('viewports')
    settle(app, win)


# ============================================================================================ sample dataset
def test_dataset_job_of_a_replaced_project_is_not_shown_as_this_ones(app, store, tmp_path, monkeypatch):
    """The bug: Generate's callback was not guarded: a dataset finished after another project had been opened was
    shown (and held as `result`) as if it were the new project's."""
    import threading
    from PyQt6.QtCore import QSettings
    from vantage.core import dataset as DSET
    from vantage.ui.workspaces.dataset_ws import DatasetPage
    go = threading.Event()
    seen = {}

    def fake_generate(snap, eng, st, folder, progress, cancel):
        seen['project'] = snap.name
        progress(0.4, 'cameras')
        while not go.is_set() and not cancel():
            time.sleep(0.01)
        return None if cancel() else SimpleNamespace(out_dir=folder, seconds=1.0, sizes={'total': 1e6},
                                                     counts={'samples': 3})
    monkeypatch.setattr(DSET, 'generate', fake_generate)
    ctx = _ctx(store)
    ctx.analysis = SimpleNamespace(engine=SimpleNamespace(share=lambda: None))
    ctx.settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    said = []
    ctx.msg = lambda t, ms=0: said.append(t)
    pg = DatasetPage(ctx)
    assert not hasattr(pg, 'sig')                                # no private signal object, no thread of its own
    heard = []
    store.changed.connect(heard.append)
    assert pg._set('a shorter drive', duration_s=2.0)            # its own setting: the study's section, undoable
    assert heard == [{study('dataset')}] and store.project.analysis.dataset['duration_s'] == 2.0
    store.undo.undo()
    store.changed.disconnect(heard.append)
    assert store.project.analysis.dataset == {}
    out = str(tmp_path / 'ds')
    assert pg.generate(out) and pg.busy and not pg.generate(out)
    assert wait(app, lambda: pg.bar.value() == 400, 20) and 'Writing' in pg.g_status.text()
    logs = len(store.project.log) if hasattr(store.project, 'log') else None
    store.set_project(samples.tigor_sample_project())            # another project while it is being written
    assert pg.busy and pg.result is None and 'open before' in pg.g_status.text()
    assert not pg.b_generate.isEnabled()                         # one at a time, whatever project it is for
    go.set()
    assert wait(app, lambda: not pg.busy, 20)
    assert pg.result is None and pg.out.toPlainText() == '' and not pg.b_copy.isEnabled()
    assert 'open before' in pg.g_status.text() and 'was written to' in pg.g_status.text()
    if logs is not None:
        assert not any('Sample dataset written' in str(e) for e in store.project.log)
    assert pg.b_generate.isEnabled()
    # the same for a cancel: the job is the manager's, and Cancel on the page stops it
    go.clear()
    assert pg.generate(out) and pg.jobs.by_kind('dataset') is not None
    pg.cancel()
    assert wait(app, lambda: not pg.busy, 20)
    assert pg.result is None and 'Cancelled' in pg.g_status.text() and pg.b_generate.isEnabled()
    pg.close()
    pg.deleteLater()
    _delete_now(app)


# ============================================================================================ lab
def test_lab_diff_has_no_line_for_a_camera_that_did_not_change():
    """The bug (core.project_dir): the rotation between two equal poses comes out of acos as about 1e-6 degrees, not
    0, so an untouched camera counted as changed and the diff printed an empty "camera F:" line for it."""
    import re
    from vantage.core import project_dir as PD
    a = samples.tigor_sample_project()
    for seed in range(40):                       # many orientations: the noise depends on the angles
        b = a.snapshot()
        for i, c in enumerate(a.variant.cameras):
            c.yaw, c.pitch, c.roll = 37.3 * (seed + 1) + 11.1 * i, 3.7 * seed - 20.0 + i, 0.9 * seed - 7.0
            q = b.variant.cameras[i]
            q.yaw, q.pitch, q.roll = c.yaw, c.pitch, c.roll
        moved = b.variant.cameras[1]
        moved.x += 0.2
        doc = PD.diff(a, b, 'before', 'after')
        text = PD.diff_text(doc)
        assert doc['summary']['cameras_moved'] == 1, text
        lines = [ln for ln in text.splitlines() if re.match(r'\s+camera ', ln)]
        assert len(lines) == 1 and moved.tag in lines[0] and 'moved 200.0 mm' in lines[0], text
        assert not any(ln.rstrip().endswith(':') and 'camera' in ln for ln in text.splitlines()), text
    # a real turn is still reported, a turn of nothing is not
    b = a.snapshot()
    b.variant.cameras[0].yaw += 0.5
    text = PD.diff_text(PD.diff(a, b, 'before', 'after'))
    assert 'turned 0.50°' in text and text.count('  camera ') == 1
    assert PD.diff(a, a.snapshot(), 'x', 'y')['same']


# ============================================================================================ SOTIF matrix
def _whole(lab):
    """A word-wrapped label is as tall as its text needs at the width it has (nothing cut off below)."""
    return lab.height() >= lab.heightForWidth(lab.width()) - 1


@pytest.mark.slow
def test_sotif_is_on_the_base_and_nothing_is_cut_off(app, store, page):
    """The bugs: the basis and class names were cut off in the side panel, the texts right of it lost their last
    lines in a small window, and the low-sun threshold had a second name for "Low sun ahead"."""
    from vantage.core import exposure, isp_photometrics, sotif as SO
    from vantage.ui.workspaces import sotif_ws
    from vantage.ui.workspaces.sotif_ws import SotifPage
    pg = page(SotifPage)
    assert isinstance(pg, PageBase) and not isinstance(pg, SyncPage) and pg.settings_key == 'sotif'
    assert wait(app, lambda: pg.result is not None and not pg.busy, 180)
    assert not pg.stale and pg.t_mat.rowCount() == len(pg.result.rows) and pg.findings
    # one name for the condition, the one the Sun glare study, the ISP scenes and the requirement metric use
    assert SO.TRIGGER['sun_low'][1] == 'Low sun ahead' == isp_photometrics.SCENARIO_LABEL['low_sun']
    assert 'Low sun ahead' in (exposure.__doc__ or '')
    assert sotif_ws.LABEL['sun_min_share'].startswith('Low sun ahead')
    assert not any('sun share' in t.lower() for t in sotif_ws.LABEL.values())
    for size in ((1366, 768), (1024, 600), (700, 420)):
        pg.resize(*size)
        pump(app, 0.15)
        # the side panel: every choice shows its whole name
        fm = pg.basis.fontMetrics()
        assert pg.basis.count() == len(SO.BASES) and pg.basis.itemText(0) == 'Two sensor types'
        assert pg.basis.width() >= fm.horizontalAdvance(pg.basis.currentText()) + 24, size
        for name, t in pg.class_toggles.items():
            assert t.text() == name and t.width() >= t.sizeHint().width(), (size, name, t.width())
        assert not _overlaps(list(pg.class_toggles.values()), pg)
        for b in pg.segs['stop_model'].buttons.values():
            assert b.width() >= b.fontMetrics().horizontalAdvance(b.text()) + 6, (size, b.text())
        # the main pane: wrapped texts whole, the tables at a readable height, the pane scrolls
        for lab in (pg.disclaimer, pg.areas, pg.req):
            assert _whole(lab), (size, lab.text()[:40], lab.height(), lab.heightForWidth(lab.width()))
        assert all(_whole(w.text) for w in pg.findings), size
        assert not _overlaps(pg.findings, pg.panes[0])
        assert pg.t_mat.height() >= 200 and pg.t_odd.height() >= 140
    _scrolls_when_small(app, pg)
    pg.resize(1366, 768)
    # a setting of its own is one study edit; the result is marked until the new one is in
    heard = []
    store.changed.connect(heard.append)
    pg.timer.setInterval(600000)
    assert pg.set_option('basis', 'any') and heard == [{study('sotif')}]
    assert pg.stale and pg.badge_shown() and pg.basis.currentData() == 'any'
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown() and pg.basis.currentData() == 'two'
    store.changed.disconnect(heard.append)
    _marks_and_clears(app, store, pg)
    # cancel: the run is abandoned, what was shown stays and stays marked
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    first = pg.result
    assert pg.run() and pg.busy and pg.b_cancel.isVisibleTo(pg)
    assert pg.cancel() and not pg.busy and pg.status.text() == 'Cancelled'
    pump(app, 0.3)
    assert pg.result is first and pg.stale and pg.badge_shown()
    # another project: the old result goes
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and not pg.stale and pg.t_mat.rowCount() == 0


# ============================================================================================ trigger firmware
def test_trigger_firmware_column_scrolls_and_the_plans_worst_says_why(app, store, page, monkeypatch):
    """The bugs: in a window shorter than the page needs the tables, the files and the findings were squeezed over
    each other, and "Plan's worst" was a column of dashes on a variant without a lidar (nothing said why)."""
    from vantage.core import trigger_firmware as FW
    from vantage.ui.workspaces.trigger_fw_ws import NO_LIDAR, TriggerFirmwarePage
    pg = page(TriggerFirmwarePage)
    assert isinstance(pg, PageBase) and not pg.auto and pg.settings_key == 'trigger_fw' and pg.job_kind == 'trigger_fw'
    assert pg.b_run.text() == 'Generate and check' and pg.result is None and not pg.b_export.isEnabled()
    assert pg.plan is not None and pg.plan.lidar is None and pg.lines_table.rowCount() == len(pg.plan.lines) >= 1
    for r in range(pg.lines_table.rowCount()):
        it = pg.lines_table.item(r, 5)
        assert it.text() == NO_LIDAR[0] and 'no spinning lidar' in it.toolTip()
    assert 'trigger line' in pg.status.text()
    # with a lidar on the variant the plan has the figure
    rig = next(v for v in store.project.variants if any(s.kind == 'lidar' for s in v.sensors))
    store.edit('variants', lambda p: setattr(p, 'active_uid', rig.uid), 'Data rig')
    pump(app, 0.1)
    assert pg.plan.lidar is not None and pg.lines_table.rowCount() >= 1
    assert all(pg.lines_table.item(r, 5).text().endswith(' ms') for r in range(pg.lines_table.rowCount()))
    store.undo.undo()
    pump(app, 0.1)
    assert pg.plan.lidar is None
    # a result with many long findings (the host checks themselves need gcc: not run here)
    res = FW.run(store.project, simulate=False)
    res.findings = [{'severity': ('warning', 'note', 'serious')[i % 3],
                     'message': f'Finding {i}: ' + 'the line fires later than the plan asks; ' * (2 + 2 * (i % 3))}
                    for i in range(8)]
    monkeypatch.setattr(FW, 'run', lambda *a, **k: res)
    assert pg.start() and pg.busy and not pg.start()
    assert wait(app, lambda: pg.result is res and not pg.busy, 60)
    assert pg.res_table.rowCount() == 4 and pg.file_list.count() > 5 and len(pg.findings) == 8
    assert 'projects proved' in pg.status.text() and pg.b_export.isEnabled() and not pg.stale
    pane = pg.panes[0]
    blocks = [pg.chart, pg.lines_table, pg.res_table, pg.file_list.parentWidget(), pg.find_host]
    for size in ((1366, 768), (1366, 520), (1024, 600), (900, 420), (760, 360)):
        pg.resize(*size)
        pump(app, 0.15)
        assert not _overlaps(blocks, pane), size                         # nothing runs into its neighbour
        assert not _overlaps(pg.findings, pane) and all(_whole(w.text) for w in pg.findings), size
        assert pg.file_list.parentWidget().height() >= 220 and pg.res_table.height() >= 4 * 22, size
    _scrolls_when_small(app, pg)
    pg.resize(1366, 768)
    # the target is only what the page shows: picking another does not make the result old; a setting does
    assert pg._set('target STM32', target='stm32f411') and not pg.stale and not pg.badge_shown()
    assert pg._set('pulse width 250 µs', width_us=250.0) and pg.stale and pg.badge_shown()
    store.undo.undo()
    assert not pg.stale and not pg.badge_shown()
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.stale and pg.badge_shown() and pg.result is res        # auto is off: marked until the user runs it
    store.undo.undo()
    assert not pg.stale
    store.set_project(samples.tigor_sample_project())
    assert pg.result is None and pg.res_table.rowCount() == 0 and pg.plan is not None


# ============================================================================================ recording budget
def test_recording_is_a_sync_page(app, store, page, tmp_path):
    from vantage.ui.workspaces.recording_ws import RecordingPage
    pg = page(RecordingPage)
    assert isinstance(pg, SyncPage) and pg.settings_key == 'recording' and not pg.b_run.isVisibleTo(pg)
    res = pg.result
    assert res is not None and not pg.stale and pg.table.rowCount() == len(res.rows) + 3
    assert len(pg.findings) == len(res.findings) and pg.status.text().startswith(res.variant)
    heard = []
    store.changed.connect(heard.append)
    pg.cam_fmt.buttons['h265'].click()
    assert heard == [{study('recording')}] and pg.result.settings.camera_format == 'h265' and not pg.stale
    store.undo.undo()
    assert pg.result.settings.camera_format == 'raw' and pg.cam_fmt.value() == 'raw'
    pg.fields['raw_bpp'][0].committed.emit(12.0)                  # the ECU's pixel format: the ECU's section
    assert heard[-1] == {'ecu'} and store.project.ecu.bpp == 12 and pg.fields['raw_bpp'][0].value() == 12
    store.undo.undo()
    store.changed.disconnect(heard.append)
    _marks_and_clears(app, store, pg)
    assert len(pg.export(str(tmp_path))) >= 2
    for size in ((1366, 768), (1024, 600), (700, 400)):
        pg.resize(*size)
        pump(app, 0.15)
        assert all(_whole(w.text) for w in pg.findings) and not _overlaps(pg.findings, pg.panes[0]), size
        assert pg.table.height() >= 9 * 22
    _scrolls_when_small(app, pg)
    # a hidden page works nothing out; what it holds is marked and replaced when it shows again
    pg.hide()
    held = pg.result
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.05)
    assert pg.result is held and pg.stale
    pg.show()
    pump(app, 0.1)
    assert pg.result is not held and not pg.stale
    store.set_project(samples.tigor_sample_project())
    assert pg.result is not None and pg.result is not held and not pg.stale


# ============================================================================================ frame, frame modes
def _fit_roof_rig(store):
    from vantage.core.rig import apply_fit, fit_plan

    def fit(p):
        p.active_uid = next(v for v in p.variants if v.sensors).uid
        for k in ('roof_rack', 'sensor_mast'):
            apply_fit(p, fit_plan(p, k))
    store.edit(['rig', 'variants'], fit, 'fit a rack and a mast')


@pytest.mark.slow
def test_framing_is_a_sync_page(app, store, page):
    from vantage.core import framing as FR
    from vantage.ui.workspaces.framing_ws import FramingPage
    pg = page(FramingPage)
    assert isinstance(pg, SyncPage) and pg.settings_key == 'framing'
    assert pg.result is not None and not pg.result.members            # nothing on the sample's roof
    assert not pg.b_export.isEnabled() and not pg.b_apply.isEnabled()
    _fit_roof_rig(store)
    assert pg.result.members and pg.b_export.isEnabled() and pg.b_apply.isEnabled() and not pg.stale
    assert pg.t_cut.rowCount() == len(pg.result.cut_list) and pg._layers
    heard = []
    store.changed.connect(heard.append)
    other = next(k for k in FR.PROFILES if k != pg.settings.main_profile)
    assert pg._set(f'members profile {other}', main_profile=other)
    assert heard == [{study('framing')}] and pg.result.settings.main_profile == other and not pg.stale
    assert pg.combos['main_profile'].currentData() == other
    store.undo.undo()
    assert pg.result.settings.main_profile != other
    store.changed.disconnect(heard.append)
    _scrolls_when_small(app, pg)
    store.set_project(samples.tigor_sample_project())
    assert pg.result is not None and not pg.result.members and not pg.b_export.isEnabled()


def test_frame_modes_runs_only_from_its_button(app, store, page, monkeypatch):
    from vantage.core import fea as FE
    from vantage.ui.workspaces.fea_ws import FEAPage
    seen = []

    def fake_run(project, progress=None, cancel=None, convergence=False, wind=None):
        seen.append((project is not store.project, convergence, wind))
        progress(0.5)
        return None
    monkeypatch.setattr(FE, 'run', fake_run)
    pg = page(FEAPage)
    assert isinstance(pg, PageBase) and not isinstance(pg, SyncPage) and not pg.auto and pg.settings_key == 'fea'
    assert pg.anim_timer is not pg.timer and pg.b_run.isVisibleTo(pg)
    pump(app, 0.6)
    assert not seen and pg.result is None and not pg.busy              # showing the page starts nothing
    heard = []
    store.changed.connect(heard.append)
    assert pg.set_option('zeta', 0.03) and heard == [{study('fea')}] and FE.settings_of(store.project).zeta == 0.03
    store.undo.undo()
    store.changed.disconnect(heard.append)
    pump(app, 0.6)
    assert not seen                                                     # nor does an edit
    pg.sw_wind.setChecked(False)
    pg.sw_conv.setChecked(True)
    assert pg.run() and pg.busy
    assert wait(app, lambda: not pg.busy, 30)
    assert seen == [(True, True, None)] and pg.status.text() == 'Cancelled' and pg.result is None
    _scrolls_when_small(app, pg)


# ============================================================================================ sync and timing
def test_timing_is_a_sync_page_and_keeps_its_names(app, store, page, tmp_path):
    from vantage.core import timing as TM
    from vantage.ui.workspaces.timing_ws import TimingPage
    rig = next(v for v in store.project.variants if any(s.kind == 'lidar' for s in v.sensors))
    store.edit('variants', lambda p: setattr(p, 'active_uid', rig.uid), 'Data rig')
    pg = page(TimingPage)
    assert isinstance(pg, SyncPage) and pg.settings_key == 'timing'
    assert pg.res is pg.result is not None and not pg._dirty and pg.res.lidar is not None
    assert pg.table.rowCount() == len(pg.res.cams) and pg.status.text().startswith('Worked out in')
    first = pg.res
    heard = []
    store.changed.connect(heard.append)
    assert pg.set_option('speed_kmh', pg.settings.speed_kmh + 10)
    assert heard == [{study('timing')}]
    assert wait(app, lambda: pg.res is not first and not pg._dirty, 10)       # a moment later, not inside the edit
    assert pg.res.settings.speed_kmh == TM.TimingSettings.from_dict(store.project.analysis.timing).speed_kmh
    store.undo.undo()
    store.changed.disconnect(heard.append)
    assert wait(app, lambda: not pg._dirty, 10)
    # an edit made in the table's own cell (a camera's trigger line) is worked out after the cell has been committed
    cam = next(c for c in pg.res.cams if c['hw_sync'])
    row = next(r for r in range(pg.table.rowCount()) if pg.table.item(r, 1).data(0x0100) == cam['uid'])
    shown = pg.res
    pg.table.item(row, 1).setText('H')
    assert store.cam(cam['uid']).sync == 'H' and pg.res is shown and pg.stale and pg.badge_shown()
    assert wait(app, lambda: pg.res is not shown and not pg.stale, 10) and not pg.badge_shown()
    assert pg.table.item(row, 1).text() == 'H'
    store.undo.undo()
    assert wait(app, lambda: not pg._dirty, 10)
    # hidden: nothing is worked out, what is held is marked; shown again: worked out
    pg.hide()
    held = pg.res
    c0 = store.variant.cameras[0]
    store.set_cam(c0.uid, yaw=c0.yaw + 5.0)
    pump(app, 0.2)
    assert pg.res is held and pg._dirty
    pg.show()
    pump(app, 0.2)
    assert pg.res is not held and not pg._dirty
    assert any(p.endswith('.json') for p in pg.export(str(tmp_path)))
    _scrolls_when_small(app, pg)


# ============================================================================================ thermal intrinsics
def test_thermal_sweep_of_a_replaced_project_is_dropped(app, store, page, monkeypatch):
    """The simulated sweep writes the camera's calibrations into the project: it is a job bound to the project, so
    one that comes back after another project was opened is not written into the new one."""
    import threading
    from vantage.core import calib as CL
    from vantage.core import thermal_intrinsics as TI
    from vantage.ui.workspaces.thermal_intrinsics_ws import ThermalIntrinsicsPage
    go = threading.Event()

    def fake_sweep(m, lens, st, base_rec=None, progress=None, cancel=None, serial=''):
        progress(0.5, 'calibrating at 20 °C')
        while not go.is_set() and not cancel():
            time.sleep(0.01)
        if cancel():
            return None
        recs = [dict(CL.make_record(m.width_px, m.height_px, 870 + t / 50, 870 + t / 50, m.width_px / 2,
                                    m.height_px / 2, [0.01, 0.1, -0.2, 0.05], temp_c=float(t)),
                     source='simulated') for t in (-10, 20, 50, 80)]
        return {'records': recs}
    monkeypatch.setattr(TI, 'simulate_sweep', fake_sweep)
    pg = page(ThermalIntrinsicsPage)
    assert isinstance(pg, SyncPage) and pg.settings_key == 'thermal_intrinsics'
    assert pg.result is not None and not pg.result.curves and not pg.b_export.isEnabled() and not pg.busy
    heard = []
    store.changed.connect(heard.append)
    pg.fields['warn_px'].committed.emit(0.7)
    assert heard == [{study('thermal_intrinsics')}] and pg.result.settings.warn_px == 0.7
    store.undo.undo()
    store.changed.disconnect(heard.append)
    assert pg.simulate() and pg.busy and not pg.simulate() and not pg.b_sim.isEnabled()
    assert wait(app, lambda: 'calibrating' in pg.status.text(), 20)
    store.set_project(samples.tigor_sample_project())                 # another project while the sweep runs
    assert not pg.busy and pg.b_sim.isEnabled()
    go.set()
    pump(app, 0.5)
    assert not TI.sweeps_of(store.project) and pg.recs.rowCount() == 0 and store.undo.count() == 0
    # on the project it was started for it is written, as one undo step, and the curve follows at once
    assert pg.simulate() and pg.busy
    assert wait(app, lambda: not pg.busy, 20)
    uid = pg.cam_uid
    assert len(TI.sweeps_of(store.project)[uid]) == 4 and pg.recs.rowCount() == 4 and store.undo.count() == 1
    assert pg.result.curve(uid) is not None and pg.b_export.isEnabled() and not pg.stale
    assert 'simulated' in pg.headline.text() and pg.table.rowCount() == len(TI.PARAMS)
    for size in ((1366, 768), (1024, 600)):
        pg.resize(*size)
        pump(app, 0.15)
        assert all(_whole(w.text) for w in pg.findings) and not _overlaps(pg.findings, pg.panes[0]), size
    _scrolls_when_small(app, pg)
    store.undo.undo()
    assert pg.recs.rowCount() == 0 and not pg.result.curves


@pytest.fixture()
def lab(tmp_path):
    """The lab server in this process on localhost (a free port), as tests/test_lab_server.py runs it: no real
    server is ever contacted."""
    from vantage.lab import client as LC
    from vantage.lab import server as LS
    srv = LS.make_server(str(tmp_path / 'lab'), '127.0.0.1', 0, quiet=True)
    th = LS.serve_in_thread(srv)
    st = srv.store
    toks = {'alice': st.add_token('alpha', 'member', 'alice')['token'],
            'bob': st.add_token('alpha', 'member', 'bob')['token']}
    yield srv, toks, {k: LC.LabClient(srv.url, v) for k, v in toks.items()}
    srv.shutdown()
    srv.server_close()
    th.join(5)


def _lab_page(app, store, tmp_path, srv, token):
    from PyQt6.QtCore import QSettings
    from vantage.ui.workspaces.lab_ws import LabPage
    ctx = _ctx(store)
    ctx.settings = QSettings(str(tmp_path / 'lab-page.ini'), QSettings.Format.IniFormat)
    ctx.said = []
    ctx.msg = lambda t, ms=0: ctx.said.append(t)
    pg = LabPage(ctx)
    pg.url.setText(srv.url)
    pg.token.setText(token)
    pg.b_connect.click()
    assert wait(app, lambda: pg.who is not None and not pg.busy, 20), pg.status_text
    return pg


def _moved(project, tag, dx):
    q = project.snapshot()
    next(c for c in q.variant.cameras if c.tag == tag).x += dx
    return q


@pytest.mark.slow
def test_lab_publish_never_overwrites_a_newer_version_silently(app, store, lab, tmp_path, monkeypatch):
    """The bug: a copy that was never synced published "onto whatever the head is now", so a colleague's version
    published since the page last fetched was replaced as the head without a word."""
    srv, toks, c = lab
    pg = _lab_page(app, store, tmp_path, srv, toks['alice'])
    assert not hasattr(pg, 'sig')                                    # no private thread: jobs of the JobManager
    asked = []
    answer = ['cancel']
    pg.ask_moved = lambda pid, parent, head, newer: asked.append((pid, parent, head, [v['number'] for v in newer])) \
        or answer[0]
    pg.new_name.setText('rig')
    pg.b_register.click()
    assert wait(app, lambda: pg.pid == 'alpha/rig' and not pg.busy, 20)
    pg.message.setText('first')
    pg.b_publish.click()
    assert wait(app, lambda: pg.history.rowCount() == 1 and not pg.busy, 30), pg.status_text
    assert not asked and pg.known_head() == 1 and 'Published version 1' in pg.status_text
    assert pg.project_box.currentText() == 'alpha/rig · 1 version(s)'          # the picker follows the publish
    # a colleague publishes version 2 (a camera moved) while this page still shows version 1 as the newest
    bob = _moved(store.project, 'R', 0.3)
    assert c['bob'].publish(bob, 'alpha/rig', 'bob moved R', parent=1)['number'] == 2
    cam = store.variant.cameras[0]
    store.set_cam(cam.uid, x=cam.x + 0.1)
    pg.message.setText('mine')
    pg.b_publish.click()
    assert wait(app, lambda: len(asked) == 1 and not pg.busy, 30), pg.status_text
    assert asked == [('alpha/rig', 1, 2, [2])]
    head = c['bob'].version('alpha/rig', 'head')
    assert head['number'] == 2 and head['message'] == 'bob moved R'             # nothing was published over it
    assert 'Nothing was published' in pg.status_text and pg.history.rowCount() == 2
    assert 'bob moved R' in pg.diff_text.toPlainText() and 'alpha/bob' in pg.diff_text.toPlainText()
    assert pg.message.text() == 'mine'                                           # the message is kept for the retry
    # asked again, and told to publish anyway: it builds on the head that was shown
    answer[0] = 'publish'
    pg.b_publish.click()
    assert wait(app, lambda: pg.history.rowCount() == 3 and not pg.busy, 30), pg.status_text
    assert len(asked) == 2 and asked[1][1:3] == (1, 2)
    v3 = c['bob'].version('alpha/rig', 'head')
    assert v3['number'] == 3 and v3['parent'] == 2 and v3['message'] == 'mine'
    assert 'Published version 3' in pg.status_text and pg.message.text() == ''
    # the page's own question: a dialog that says what happened and offers the three choices, Sync by default
    from PyQt6.QtWidgets import QMessageBox
    from vantage.ui.workspaces.lab_ws import LabPage
    shown = {}

    def fake_exec(box):
        shown.update(text=box.text(), more=box.informativeText(), buttons=[b.text() for b in box.buttons()],
                     default=box.defaultButton().text())
        next(b for b in box.buttons() if b.text() == shown['pick']).click()
        return 0
    monkeypatch.setattr(QMessageBox, 'exec', fake_exec)
    newer = [{'number': 2, 'author': 'alpha/bob'}]
    for pick, want in (('Sync', 'sync'), ('Publish anyway', 'publish'), ('Cancel', 'cancel')):
        shown['pick'] = pick
        assert LabPage.ask_moved(pg, 'alpha/rig', 1, 2, newer) == want
    assert 'version 2' in shown['text'] and 'alpha/bob' in shown['text'] and 'version 1' in shown['text']
    assert shown['default'] == 'Sync' and {'Sync', 'Publish anyway', 'Cancel'} <= set(shown['buttons'])
    assert 'not in the newest version' in shown['more']
    pg.close()
    pg.deleteLater()
    _delete_now(app)


@pytest.mark.slow
def test_lab_publish_of_a_synced_copy_asks_and_sync_merges(app, lab, tmp_path):
    from vantage.core import project_dir as PD
    from vantage.core.project import Project
    from vantage.lab import client as LC
    srv, toks, c = lab
    path = str(tmp_path / 'mine.vantage.d')
    samples.tigor_sample_project().save(path)
    store = ProjectStore(Project.load(path))
    pg = _lab_page(app, store, tmp_path, srv, toks['alice'])
    asked = []
    pg.ask_moved = lambda pid, parent, head, newer: asked.append((parent, head)) or 'sync'
    pg.new_name.setText('synced')
    pg.b_register.click()
    assert wait(app, lambda: pg.pid == 'alpha/synced' and not pg.busy, 20)
    pg.b_publish.click()
    assert wait(app, lambda: pg.history.rowCount() == 1 and not pg.busy, 30), pg.status_text
    assert LC.sync_state(store.project)['version'] == 1
    bob = _moved(c['bob'].pull('alpha/synced', 1), 'R', 0.3)
    assert c['bob'].publish(bob, 'alpha/synced', 'bob moved R', parent=1)['number'] == 2
    cam = next(x for x in store.variant.cameras if x.tag == 'F')
    x0 = cam.x
    store.set_cam(cam.uid, x=x0 + 0.1)
    store.project.save(path)
    pg.b_publish.click()                                              # refused, asked, answered Sync: merged
    assert wait(app, lambda: asked and not pg.busy and pg.history.rowCount() == 3, 60), pg.status_text
    assert asked == [(1, 2)] and 'Merged with the lab and published version 3' in pg.status_text
    merged = store.project
    assert next(x for x in merged.variant.cameras if x.tag == 'F').x == pytest.approx(x0 + 0.1)
    assert next(x for x in merged.variant.cameras if x.tag == 'R').x == pytest.approx(
        next(x for x in bob.variant.cameras if x.tag == 'R').x)
    text = PD.diff_text(PD.diff(c['bob'].pull('alpha/synced', 2), c['bob'].pull('alpha/synced', 3), 'v2', 'v3'))
    assert 'camera F: moved 100.0 mm' in text and 'camera R' not in text    # only what changed is listed
    # a sync that comes back after another project was opened does not replace it (or get saved over its file)
    gen = store.generation
    other = samples.tigor_sample_project()
    store.set_project(other)
    pg._gen += 1
    pg.busy = True
    pg._done(pg._gen, 'sync', ({'status': 'pulled', 'project': merged, 'version': 3, 'conflicts': []}, [], []), None,
             gen)
    assert store.project is other and not pg.busy and 'another project was opened' in pg.status_text
    pg.close()
    pg.deleteLater()
    _delete_now(app)


def test_lab_project_picker_follows_the_server(app, store, lab, tmp_path):
    """The bug: the picker listed the lab's projects as they were at Connect; a project registered since (or a
    version published since) only showed after connecting again."""
    from vantage.ui.workspaces import lab_ws
    srv, toks, c = lab
    c['bob'].register('first')
    pg = _lab_page(app, store, tmp_path, srv, toks['alice'])
    names = lambda: [pg.project_box.itemData(i) for i in range(pg.project_box.count())]      # noqa: E731
    assert names() == ['', 'alpha/first'] and pg.b_refresh.isEnabled()
    pg._select_pid('alpha/first')
    assert wait(app, lambda: not pg.busy and pg.pinfo is not None, 20)
    c['bob'].register('second')                                       # added on the server by a colleague
    c['bob'].publish(samples.tigor_sample_project(), 'alpha/first', 'v1', parent=0)
    assert names() == ['', 'alpha/first']                             # (the page cannot know yet)
    pg.b_refresh.click()
    assert wait(app, lambda: not pg.busy and 'alpha/second' in names(), 20), pg.status_text
    assert pg.pid == 'alpha/first' and pg.project_box.currentData() == 'alpha/first'      # the pick is kept
    assert pg.project_box.currentText() == 'alpha/first · 1 version(s)'
    # the page fetches the list by itself when it is shown again after a while
    c['bob'].register('third')
    pg._projects_at -= lab_ws.PROJECTS_MAX_AGE_S + 1
    pg.activate()
    assert wait(app, lambda: not pg.busy and 'alpha/third' in names(), 20)
    n = len(names())
    pg.activate()                                                     # … but not on every visit
    assert not pg.busy and len(names()) == n
    pg.close()
    pg.deleteLater()
    _delete_now(app)


# ============================================================================================ in the window
@pytest.mark.slow
def test_converted_pages_in_the_window(app, win):
    """The pages as the window opens them: built on the base (or, for the tools, on the window's JobManager), a
    setting of their own does not run the coverage analysis again, and the assistant's page guide reads them."""
    from vantage.assistant import page_guide as PG
    from vantage.ui.workspaces.sotif_ws import SotifPage
    st, an = win.store, win.ctx.analysis
    settle(app, win)
    # ---- recording, aerodynamics, timing: worked out on the spot when shown
    for name in ('recording', 'aero', 'timing', 'framing'):
        win.set_page(name)
        pg = win.page(name)
        pump(app, 0.2)
        assert isinstance(pg, SyncPage) and win.page_name() == name, name
        assert pg.result is not None and not pg.stale and not pg.badge_shown(), name
        assert pg.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored, name
        state = PG.page_state(name, st.project, win)
        assert state['has_result'] and not state['stale'] and not state['running'], (name, state['status'])
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    win.set_page('recording')
    win.page('recording').cam_fmt.buttons['jpeg'].click()
    win.set_page('aero')
    win.page('aero').fields['air_c'].committed.emit(25.0)
    settle(app, win)
    assert heard == [{study('recording')}, {study('aero')}] and an.runs == runs      # no coverage analysis for them
    st.undo.undo()
    st.undo.undo()
    st.changed.disconnect(heard.append)
    settle(app, win)
    # ---- SOTIF: runs itself in the background, a variant switch marks it until the new result is in
    win.set_page('sotif')
    so = win.page('sotif')
    assert isinstance(so, SotifPage) and isinstance(so, PageBase) and so.jobs is win.jobman
    assert wait(app, lambda: so.result is not None and not so.busy and not so.stale, 240)
    assert PG.page_state('sotif', st.project, win)['status'] == 'done'
    first, name = so.result, st.variant.name
    other = next(v for v in st.project.variants if v.uid != st.project.active_uid and v.cameras)
    so.timer.setInterval(600000)
    win.switch_variant(other.uid)
    assert so.result is first and so.stale and so.badge_shown() and so.badge.text.text().startswith(f'For {name}')
    assert PG.page_state('sotif', st.project, win)['stale']
    st.undo.undo()
    assert not so.stale and not so.badge_shown()
    so.timer.setInterval(500)
    settle(app, win)
    # ---- the pages that run only from their button
    for name, cls_auto in (('trigger_fw', False), ('fea', False), ('online_calib', False)):
        win.set_page(name)
        pg = win.page(name)
        pump(app, 0.3)
        assert isinstance(pg, PageBase) and pg.auto is cls_auto and pg.result is None and not pg.busy, name
        assert PG.page_state(name, st.project, win)['status'] in ('never_run', 'needs', 'ready'), name
    assert not win.page('online_calib').b_run.isEnabled()              # no drive open
    assert win.page('trigger_fw').b_run.text() == 'Generate and check'
    # ---- the tools: their workers are the window's jobs
    win.set_page('compare')
    cp = win.page('compare')
    assert cp.jobs is win.jobman and not hasattr(cp, 'sig')
    nv = len(st.project.variants)
    assert wait(app, lambda: sum(1 for v in st.project.variants if cp.results.get(v.uid) is not None) == nv, 300)
    assert wait(app, lambda: len(cp.worsts) == nv, 300) and not win.jobman.of(cp)
    assert cp.table.rowCount() == nv and '…' not in cp.table.item(0, 2).text()
    win.set_page('edge')
    ed = win.page('edge')
    assert ed.jobs is win.jobman and wait(app, lambda: ed.cfg is not None, 120)
    settle(app, win)
    runs, heard = an.runs, []
    st.changed.connect(heard.append)
    assert ed._set('knock check off', knock_enabled=False)
    settle(app, win)
    assert heard == [{study('edge_daemon')}] and an.runs == runs and not ed.stale
    st.undo.undo()
    st.changed.disconnect(heard.append)
    for name in ('volume', 'coverage', 'camviews', 'photo', 'dataset', 'lab', 'tolerance'):
        win.set_page(name)
        pg = win.page(name)
        pump(app, 0.3)
        assert win.page_name() == name and pg.isVisible(), name
        cam = st.variant.cameras[0]
        st.set_cam(cam.uid, x=cam.x + 0.01)                             # every listener is a bound slot that works
        pump(app, 0.2)
        st.undo.undo()
        pump(app, 0.2)
    win.set_page('viewports')
    settle(app, win)
