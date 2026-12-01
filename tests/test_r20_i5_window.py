"""Round 20, I5: the window and the shared UI.

Locked cameras against the menu commands, the analysis results of a project that is no longer open, the start window
on a small screen, the palette and the export dialog at a larger UI scale, the preferences that were saved and never
read, Save as that fails, the history and log tabs, the legend card in a short pane, Esc in a field, dialogs freed
when they close, model loads in order, target names and their CSV, a drag's camera images, the page base's cancel
and export failures, and a grid map of no cells.

Every test here builds a widget: gui; slow where its own call takes more than about 3 s."""
import os
import tempfile
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication, QMessageBox

from vantage.core import samples

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    from vantage.ui.viewport3d import configure_default_format
    configure_default_format()
    a = QApplication.instance() or QApplication([])
    from vantage.ui.theme import THEME, load_fonts
    load_fonts()
    THEME.apply(a, 'dark', 1.0)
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
    w.cancel_jobs()
    w.store.undo.setClean()
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.2)
    assert sip.isdeleted(w)


def _pose(c):
    return (c.x, c.y, c.z, c.yaw, c.pitch, c.roll)


# ============================================================================================ locked cameras
def test_a_locked_camera_keeps_its_pose_against_every_command(app, win):
    from vantage.ui import ops
    st = win.store
    cams = {c.tag: c for c in st.variant.cameras}
    f = cams['F']
    ops.set_lock(win.ctx, [f.uid], True)
    before = _pose(st.cam(f.uid))
    n = st.undo.count()
    ops.level_roll(win.ctx, [f.uid])
    ops.aim_at(win.ctx, f.uid, (6.0, 1.0, 0.0))
    ops.aim_along_normal(win.ctx, f.uid)
    ops.snap_to_surface(win.ctx, [f.uid])
    assert _pose(st.cam(f.uid)) == before and st.undo.count() == n      # (no empty undo steps either)
    assert 'F locked' in win.msg_label.text()
    st.undo.undo()                                  # the lock itself
    assert not st.cam(f.uid).locked
    ops.level_roll(win.ctx, [f.uid])                # unlocked: the command works again
    assert st.cam(f.uid).roll == 0.0
    win.store.undo.setIndex(0)
    settle(app, win)


def test_mirror_and_link_leave_a_locked_partner_where_it_is(app, win):
    from vantage.ui import ops
    st = win.store
    ml = next(c for c in st.variant.cameras if c.tag == 'ML')
    mr = st.cam(ml.link_uid)
    assert mr is not None
    st.set_cam(ml.uid, yaw=ml.yaw + 7.0)            # mirrored onto MR while MR is free
    ops.set_lock(win.ctx, [mr.uid], True)
    st.set_cam(ml.uid, yaw=st.cam(ml.uid).yaw + 3.0)        # (the store keeps a locked partner: as before)
    held = _pose(st.cam(mr.uid))
    n = st.undo.count()
    assert ops.mirror_to_other_side(win.ctx, [ml.uid]) == []
    assert _pose(st.cam(mr.uid)) == held and st.undo.count() == n
    assert 'MR locked' in win.msg_label.text()
    ops.toggle_link(win.ctx, ml.uid)                # unlink
    assert not st.cam(ml.uid).link_uid
    ops.toggle_link(win.ctx, ml.uid)                # link again: MR is locked, so it is linked and not moved
    assert st.cam(ml.uid).link_uid == mr.uid and _pose(st.cam(mr.uid)) == held
    assert 'locked, not moved' in st.undo.text(st.undo.index() - 1)
    win.store.undo.setIndex(0)
    settle(app, win)


# ============================================================================================ the analysis
def test_the_analysis_of_a_project_no_longer_open_is_never_announced(app):
    from vantage.ui.store import AnalysisController, ProjectStore
    st = ProjectStore(samples.blank_project())
    an = AnalysisController(st)
    got, side = [], []
    an.finished.connect(got.append)
    an.secondary.connect(lambda k, v: side.append(k))
    old = st.generation
    st.set_project(samples.blank_project())          # another project is opened while the old one's run finishes
    marker = SimpleNamespace(cams=[], metrics={'cells': 0}, cell=0.05, ms=1.0, revision=st.revision)
    an._on_ran(marker, old)
    an._on_side('issues', [], old)
    assert got == [] and side == [] and an.result is None
    an._on_ran(marker, st.generation)
    an._on_side('issues', [], st.generation)
    assert got == [marker] and side == ['issues'] and an.result is marker
    # a whole run of the old project (here on this thread: its signals are delivered at once)
    got.clear()
    an._run(st.project.snapshot(), 1, st.revision, generation=old)
    assert got == []
    an._run(st.project.snapshot(), 2, st.revision, generation=st.generation)
    assert len(got) == 1


# ============================================================================================ the start window
def test_the_start_window_fits_a_1366_by_768_screen(app):
    from PyQt6.QtCore import QSettings
    from vantage.ui.dialogs.start import TEMPLATES, StartWindow
    s = QSettings(os.path.join(tempfile.mkdtemp(), 'v.ini'), QSettings.Format.IniFormat)
    d = StartWindow(s)
    d.ensurePolished()
    need = d.minimumSizeHint()
    assert need.height() <= 768 - 40 - 32 and need.width() <= 1366 - 32    # (it needed 1163 px of height)
    assert len(TEMPLATES) > 8 and d.templates.widget().minimumSizeHint().height() > d.templates.minimumHeight()
    d.resize(1300, 690)
    d.show()
    pump(app, 0.1)
    assert d.empty.isVisible() and not d.list.isVisible()          # no recent projects: the line at the top
    assert d.empty.geometry().top() < d.height() // 3
    d.filter.setText('nothing like this')
    assert 'No recent project matches' in d.empty.text()
    d.close()


# ============================================================================================ scale
def test_the_palette_and_the_export_list_follow_the_ui_scale(app, win):
    from vantage.ui.dialogs.export_dialog import ExportDialog
    from vantage.ui.dialogs.palette import CommandPalette
    from vantage.ui.theme import THEME
    try:
        THEME.apply(app, 'dark', 1.5)
        pal = CommandPalette(win.ctx, win)
        assert pal.width() == THEME.px(660) and pal.shortcut_w > 0
        pal.edit.setText('save')
        img = pal.grab()                              # the rows paint (cut to fit) without an error
        assert not img.isNull()
        pal.reject()
        d = ExportDialog(win.ctx, win)
        d.show()
        pump(app, 0.2)
        assert d.format_scroll.width() >= THEME.px(430)
        d.reject()
    finally:
        THEME.apply(app, 'dark', 1.0)
    d = ExportDialog(win.ctx, win)
    d.show()
    pump(app, 0.2)
    sc = d.format_scroll
    assert sc.horizontalScrollBar().maximum() == 0          # the file types beside the names stay in view
    for r in d.rows.values():
        t = r.t
        fits = t.fontMetrics().horizontalAdvance(t.full) <= t.width()
        # a name is shown whole, or cut with … and whole in its tooltip (it was cut off with no mark)
        assert t.text() == t.full if fits else (t.text().endswith('…') and t.toolTip() == t.full), t.full
    d.reject()


# ============================================================================================ preferences
def test_view_theme_keeps_system_and_follows_preferences(app, win):
    from vantage.ui.theme import THEME
    s = win.ctx.settings
    try:
        s.setValue('ui/theme', 'system')
        THEME.apply(app, 'system')
        assert win.actions_by_id['theme_system'].isChecked()
        s.setValue('ui/theme', 'light')               # as Preferences ▸ Apply does: saved, then applied
        THEME.apply(app, 'light')
        assert win.actions_by_id['theme_light'].isChecked()
    finally:
        s.setValue('ui/theme', 'dark')
        THEME.apply(app, 'dark')
    assert win.actions_by_id['theme_dark'].isChecked()


@pytest.mark.slow
def test_new_projects_take_the_default_units(app, win, monkeypatch):
    from vantage.ui.mainwindow import new_project_prefs
    s = win.ctx.settings
    s.setValue('units/default', 'mm')
    try:
        assert new_project_prefs(samples.blank_project(), s).units == 'mm'
        win.store.undo.setClean()
        win.new_project()
        assert win.store.project.units == 'mm'
        win.new_from_template('tigor')
        assert win.store.project.units == 'mm'
    finally:
        s.setValue('units/default', 'm')
    win.store.set_project(samples.tigor_sample_project())
    settle(app, win)
    assert win.store.project.units == 'm'


def test_save_as_that_fails_keeps_the_project_on_its_file(app, win, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QFileDialog
    p = win.store.project
    was = (p.path, p.name)
    bad = str(tmp_path / 'no-such-folder' / 'deeper' / 'x.vantage')
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (bad, 'Vantage project (*.vantage)')))
    shown = []
    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(lambda *a, **k: shown.append(a[1])))
    assert win.save_as() is False
    assert shown == ['Could not save'] and (p.path, p.name) == was


def test_start_window_model_cancelled_at_save_keeps_the_project(app, win, monkeypatch):
    from vantage.ui.dialogs import start as SW
    win.store.edit('name', lambda pj: setattr(pj, 'name', pj.name + ' x'), 'Renamed')     # unsaved changes
    monkeypatch.setattr(SW.StartWindow, 'exec', lambda self: (setattr(self, 'choice', ('model', '/x/car.glb')), 1)[1])
    monkeypatch.setattr(QMessageBox, 'question', staticmethod(lambda *a, **k: QMessageBox.StandardButton.Cancel))
    imported = []
    monkeypatch.setattr(win, 'import_vehicle', lambda **k: imported.append(k))
    gen = win.store.generation
    win.show_start()
    assert imported == [] and win.store.generation == gen
    win.store.undo.undo()
    win.store.undo.setClean()


# ============================================================================================ bottom panels
def test_the_history_is_listed_when_shown_and_the_log_follows_a_trimmed_log(app, win):
    from vantage.core.project import LogEntry
    from vantage.ui.bottom.panels import LogTab
    from vantage.ui.bottom.panels import HistoryTab
    h = win.bottom.findChildren(HistoryTab)[0]
    if h.isVisible():
        h.hide()
    calls = []
    real = h.refresh
    h.refresh = lambda: (calls.append(1), real())
    st = win.store
    cam = st.variant.cameras[0]
    for k in range(5):                                # a drag: one merged undo step, an index signal each move
        st.set_cam(cam.uid, merge=True, x=cam.x + 0.001 * (k + 1))
    assert calls == [] and h._dirty
    h.show()
    pump(app, 0.05)
    assert calls and not h._dirty and h.count() == st.undo.count() + 1
    del h.refresh
    st.undo.setIndex(0)
    settle(app, win)
    lt = LogTab(win.ctx)
    log = st.project.log
    del log[:]
    log.extend(LogEntry(float(i), 'edit', f'old {i}') for i in range(1501))
    lt.refresh()
    assert 'old 1500' in lt.toPlainText()
    for i in range(500):                              # 2001 entries are cut to 1501: the same length as shown
        st.project.add_log('edit', f'new {i}')
    assert len(log) == 1501
    lt.refresh()
    assert 'new 499' in lt.toPlainText()
    lt.deleteLater()


# ============================================================================================ widgets
def test_the_image_circle_of_a_module_without_a_sensor_size_draws_nothing(app):
    from vantage.ui.widgets import ImageCircleDiagram
    d = ImageCircleDiagram(detailed=True)
    d.resize(120, 100)
    d.set(0.0, 0.0, 0.0, 0.0, 0, 0)                   # (ZeroDivisionError in paintEvent, every repaint)
    assert not d.grab().isNull()
    d.set(5.6, 4.5, 3.5, 65.0, 1920, 1536)
    assert not d.grab().isNull()


# ============================================================================================ the 3D view
def test_the_legend_card_stays_below_the_view_bar_in_a_short_pane(app, win):
    win.ctx.settings.setValue('view/hud_open', True)
    pane = win.viewarea.panes[0]
    sc, vp = pane.scene, pane.vp3d
    try:
        win.set_split('quad')
        win.resize(1366, 768)
        pump(app, 0.3)
        assert vp.height() < 330                         # (the open card with its legend is ~190 px tall)
        vp.repaint()
        head = sc._hud_head
        assert head is not None and head.top() >= 40     # it grew up over the view bar, its title cut off
    finally:
        win.set_split('single')
        pump(app, 0.3)
    vp.repaint()
    assert sc._hud_head is not None and sc._hud_head.top() >= 40


def test_esc_in_a_page_field_leaves_the_field_then_the_page(app, win):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QLineEdit
    win.set_page('risk_coverage')
    pg = win.page('risk_coverage')
    le = QLineEdit(pg)
    le.show()
    win.activateWindow()
    le.setFocus()
    pump(app, 0.1)
    assert QApplication.focusWidget() is le
    QTest.keyClick(le, Qt.Key.Key_Escape)             # (it went back to the 3D view, mid-typing)
    assert win.page_name() == 'risk_coverage' and not le.hasFocus()
    QTest.keyClick(win, Qt.Key.Key_Escape)
    assert win.page_name() == 'viewports'
    le.deleteLater()


# ============================================================================================ dialogs and targets
def test_a_closed_dialog_is_deleted_with_its_contents(app, win, monkeypatch):
    from vantage.ui.dialogs.palette import CommandPalette
    from vantage.ui.dialogs.misc import AboutDialog
    monkeypatch.setattr(CommandPalette, 'exec', lambda self: 0)
    monkeypatch.setattr(AboutDialog, 'exec', lambda self: 0)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    before = (len(win.findChildren(CommandPalette)), len(win.findChildren(AboutDialog)))   # (other tests' own)
    for _ in range(3):
        win.command_palette()                         # (every Ctrl+K left one behind, a child of the window)
    win.about()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.05)
    assert (len(win.findChildren(CommandPalette)), len(win.findChildren(AboutDialog))) == before


def test_an_older_model_load_never_replaces_a_newer_one(app, win):
    from vantage.ui.dialogs.import_wizard import ImportWizard
    wiz = ImportWizard(win.ctx, win)
    got = []
    wiz.sig.failed.connect(got.append)
    wiz._load_n = 2                                   # a second file was dropped while the first still loaded
    wiz._load_ended(1, None, 'the first file')
    assert got == []
    wiz._load_ended(2, None, 'the second file')
    assert got == ['the second file'] and 'the second file' in wiz.err_line.text.text()
    wiz.deleteLater()


def test_new_targets_take_a_free_name_and_the_csv_keeps_odd_ones(app, win, monkeypatch, tmp_path):
    import csv
    from PyQt6.QtWidgets import QFileDialog
    from vantage.ui import ops
    st = win.store
    names = [t.name for t in st.project.targets]
    assert len(names) >= 3
    st.edit('targets', lambda p: setattr(p, 'targets', [t for t in p.targets if t.name != names[1]]), 'Deleted')
    assert ops.free_target_name(st.project) == names[1]          # (len + 1 named a second T8)
    win._add_target('checkerboard')
    assert sorted(t.name for t in st.project.targets) == sorted(names)
    first = st.project.targets[0].uid
    st.edit('targets', lambda p: setattr(next(t for t in p.targets if t.uid == first), 'name', 'Front, left'),
            'Renamed')
    out = tmp_path / 'targets.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'CSV (*.csv)')))
    win.inspector.pages['targets']._export()
    with open(out, encoding='utf-8', newline='') as fh:
        rows = list(csv.reader(fh))
    assert rows[0][0] == 'name' and len({len(r) for r in rows}) == 1
    assert 'Front, left' in [r[0] for r in rows[1:]]
    st.undo.setIndex(0)
    settle(app, win)


# ============================================================================================ camera images
def test_a_drag_reuses_the_camera_image_occlusion_map_then_draws_it_exactly(app, win, monkeypatch):
    st = win.store
    cam = st.variant.cameras[0]
    st.select_cams([cam.uid])
    view = win.camdock.view
    pump(app, 0.3)
    eng = win.ctx.analysis.engine
    built = []
    real = eng.cube
    monkeypatch.setattr(eng, 'cube', lambda pos, vg=None: (built.append(tuple(pos)), real(pos, vg))[1])
    st.dragging = True
    try:
        for k in range(4):                            # four steps of 4 mm: within reach of the map of the first
            st.set_cam(cam.uid, merge=True, x=round(cam.x + 0.004 * (k + 1), 4))
            view._render()
        assert len(built) <= 1                        # (a new map at every step: ~26 ms each)
        assert view._key[-1] is True
    finally:
        st.dragging = False
    view._drag_check()                                # the drag is over: drawn again with the map of where it is
    assert wait(app, lambda: view._key is not None and view._key[-1] is False, 5)
    assert built and np_close(built[-1], st.cam(cam.uid).pos())
    st.undo.setIndex(0)
    settle(app, win)


def np_close(a, b, tol=1e-9):
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def test_an_emptied_camera_name_in_the_outliner_comes_back(app, win):
    from vantage.ui.outliner import ROLE_ID, ROLE_KIND
    ol = win.outliner
    cam = win.store.variant.cameras[0]
    rows = [ol.topLevelItem(i) for i in range(ol.topLevelItemCount())]
    items = [g.child(k) for g in rows for k in range(g.childCount())]
    it = next(x for x in items if x.data(0, ROLE_KIND) == 'camera' and x.data(0, ROLE_ID) == cam.uid)
    n = win.store.undo.count()
    it.setText(0, '   ')                              # (the row stayed blank until something rebuilt the tree)
    assert it.text(0) == cam.name and win.store.undo.count() == n


# ============================================================================================ the page base
def test_a_run_cancelled_from_the_job_list_reads_cancelled_not_failed(app, win):
    import threading
    from PyQt6.QtWidgets import QLabel
    from vantage.ui.pagebase import PageBase, Section

    class Raising(PageBase):
        title = 'Raising study'
        depends = {Section.VARIANT}
        auto = False

        def init_state(self):
            self.gate = threading.Event()

        def build_main(self):
            return QLabel('')

        def compute(self, snapshot, engine, progress, cancel):
            self.gate.wait(10)
            if cancel():
                raise RuntimeError('stopped')          # (some studies stop by raising their own Cancelled)
            return {'ok': True}

    pg = Raising(win.ctx)
    try:
        assert pg.run()
        job = pg._job
        assert wait(app, lambda: job.status == 'running', 5)
        win.jobman.cancel(job)                         # the job centre's or the status bar's Cancel
        pg.gate.set()
        assert wait(app, lambda: not pg.busy, 10)
        assert pg.error == '' and pg.status_text == 'Cancelled' and not pg.fail_row.isVisibleTo(pg)
        pg.gate.clear()
        assert pg.run()                                # the next run is an ordinary one
        pg.gate.set()
        assert wait(app, lambda: not pg.busy, 10)
        assert pg.result == {'ok': True} and pg.error == ''
    finally:
        pg.shutdown()
        pg.deleteLater()


def test_a_grid_map_of_no_cells_draws_its_empty_text(app):
    import numpy as np
    from PyQt6.QtCore import QPointF
    from vantage.ui.gridmap import GridMap
    m = GridMap('Nothing to show')
    m.resize(320, 320)
    m.set_values(np.zeros((0, 0), np.float32), {'x0': 0.0, 'y0': 0.0, 'cell': 0.5, 'nx': 0, 'ny': 0}, unit='px')
    assert not m.grab().isNull() and m.cell_at(QPointF(100, 100)) is None     # (ZeroDivisionError in each paint)
    m.set_values(np.ones((4, 6), np.float32), {'x0': -1.0, 'y0': -1.0, 'cell': 0.5, 'nx': 6, 'ny': 4}, unit='px')
    assert not m.grab().isNull() and m._drawable()


def test_an_export_that_fails_says_so_on_the_page(app, win, tmp_path):
    from PyQt6.QtWidgets import QLabel
    from vantage.ui.pagebase import Section, SyncPage

    class Writes(SyncPage):
        title = 'Writing study'
        depends = {Section.VARIANT}

        def build_main(self):
            return QLabel('')

        def compute(self, project, engine, progress, cancel):
            return {'n': len(project.variant.cameras)}

        def write_export(self, result, folder):
            raise PermissionError(13, 'Permission denied', folder)

    pg = Writes(win.ctx)
    try:
        pg.run()
        assert pg.result is not None
        pg.export = lambda folder=None, _real=pg.export: _real(str(tmp_path))      # (no folder dialog)
        pg.b_export.click()                           # (nothing happened: the error went to the terminal)
        assert pg.error.startswith('Export failed: PermissionError') and pg.fail_row.isVisibleTo(pg)
        assert 'Export failed' in win.msg_label.text()
    finally:
        pg.shutdown()
        pg.deleteLater()


def test_the_export_preview_runs_off_the_ui_thread_and_only_the_newest_shows(app, win, monkeypatch):
    import threading
    from vantage.core import exporters as ex
    from vantage.ui.dialogs.export_dialog import ExportDialog
    gate = threading.Event()
    seen = []

    def slow_preview(fid, project, result, opts):
        seen.append((fid, threading.current_thread() is threading.main_thread(), project is win.store.project))
        if fid == 'extrinsics_yaml':
            gate.wait(10)                             # (a study worked out to preview it: 5 to 37 s on the UI thread)
        return f'{fid}.out', f'text of {fid}', 42

    monkeypatch.setattr(ex, 'preview', slow_preview)
    d = ExportDialog(win.ctx, win)
    d.timer.stop()
    d.current = 'extrinsics_yaml'
    t = time.perf_counter()
    d._refresh_preview()
    assert time.perf_counter() - t < 1.0              # it returns at once …
    assert d.preview.toPlainText().startswith('Preparing the preview of')     # … and says so
    assert wait(app, lambda: seen, 5) and seen[0] == ('extrinsics_yaml', False, False)   # a worker, a snapshot
    d.current = 'extrinsics_csv'                      # another format asked for while the first still works
    d._refresh_preview()
    gate.set()
    assert wait(app, lambda: d.preview.toPlainText() == 'text of extrinsics_csv', 10)
    pump(app, 0.3)
    assert d.preview.toPlainText() == 'text of extrinsics_csv'     # the older one never overwrote it
    assert d.path_lbl.text() == 'extrinsics_csv.out'
    n = len(seen)
    d._refresh_preview()                              # the same preview again: from what is kept, no new job
    assert d._preview_job is None and len(seen) == n and d.preview.toPlainText() == 'text of extrinsics_csv'

    def broken(fid, project, result, opts):
        raise ValueError('no such frame')
    monkeypatch.setattr(ex, 'preview', broken)
    d.current = 'extrinsics_json'
    d._refresh_preview()
    assert wait(app, lambda: d.preview.toPlainText().startswith('Preview failed: no such frame'), 10)
    gate.clear()
    monkeypatch.setattr(ex, 'preview', slow_preview)
    d.current = 'extrinsics_yaml'
    d.frame.setCurrentIndex((d.frame.currentIndex() + 1) % d.frame.count())       # (a new key: not kept)
    d.timer.stop()
    d._refresh_preview()
    job = d._preview_job
    assert job is not None
    d.reject()                                        # closed while it works: let go, never shown
    gate.set()
    assert wait(app, lambda: not job.active, 10)
    assert d.preview.toPlainText().startswith('Preparing the preview of')
    d.deleteLater()


def test_a_page_failure_reads_as_a_sentence(app, win):
    from PyQt6.QtWidgets import QLabel
    from vantage.ui.pagebase import Section, SyncPage, first_line
    assert first_line('ValueError: no such lens\nTraceback …') == 'no such lens'
    assert first_line('RuntimeError: No CARLA server answers') == 'No CARLA server answers'
    assert first_line("KeyError: 'F'") == "KeyError: 'F'"       # (a bare 'F' says nothing)
    assert first_line('') == 'unknown error'

    class Failing(SyncPage):
        title = 'Failing study'
        depends = {Section.VARIANT}

        def build_main(self):
            return QLabel('')

        def compute(self, project, engine, progress, cancel):
            raise ValueError('the variant has no lens of that name')

    pg = Failing(win.ctx)
    try:
        assert pg.status.text() == 'Failed: the variant has no lens of that name'
        assert pg.fail_line.text.text() == 'the variant has no lens of that name'
        assert pg.error.startswith('ValueError: the variant has no lens') and 'Traceback' in pg.error   # (Copy)
    finally:
        pg.shutdown()
        pg.deleteLater()


def test_an_error_a_slot_does_not_catch_leaves_the_window_running(app, win, monkeypatch):
    import sys
    from PyQt6.QtCore import QTimer
    from vantage.ui.mainwindow import install_excepthook
    passed = []
    monkeypatch.setattr(sys, 'excepthook', lambda *a: passed.append(a[0]))
    hook = install_excepthook(win)
    try:
        assert sys.excepthook is hook

        def broken():
            raise ZeroDivisionError('division by zero')
        QTimer.singleShot(0, broken)                  # a slot that raises (it could end the app under PyQt6)
        pump(app, 0.2)
        assert win.isVisible() and 'Unexpected error: ZeroDivisionError: division by zero' in win.msg_label.text()
        assert win.store.project.log[-1].kind == 'error' and 'Traceback' in win.last_unhandled
        assert passed == []
        hook(KeyboardInterrupt, KeyboardInterrupt(), None)          # these keep the behaviour they had
        hook(SystemExit, SystemExit(0), None)
        assert passed == [KeyboardInterrupt, SystemExit]
    finally:
        sys.excepthook = hook.previous


def test_tolerance_charts_and_the_target_planner_fit_their_room(app, win):
    from PyQt6.QtGui import QFontMetricsF
    from vantage.ui.charts import Histogram, Tornado
    h = Histogram(log=True)
    h.title = 'Blind area in ROI · 200 samples'
    h.resize(525, 264)
    h.set_data([0.01, 0.02, 0.05, 0.055], markers=[(0.05, 'P95', True), (0.055, 'P99', True), (0.055, 'max', False)])
    assert not h.grab().isNull()                      # (the labels were stacked up over the title row)
    t = Tornado()
    t.title = 'Sensitivity · one parameter at a time'
    t.set_rows([('F θ', 0.01, -0.002), ('R x', -0.004, 0.003)])
    t.resize(260, 286)
    assert t._top() > Tornado.TOP                     # narrow: the legend takes two lines (it ran together)
    assert not t.grab().isNull()
    t.resize(700, 286)
    assert t._top() == Tornado.TOP
    win.set_page('targets')
    pump(app, 0.2)
    pg = win.inspector.pages['targets']
    cb = pg.pattern
    need = QFontMetricsF(cb.font()).horizontalAdvance('Checkerboard')
    assert cb.width() > need                          # (it read "Che")
    lab = pg.cpt.parentWidget().label
    assert lab.width() >= QFontMetricsF(lab.font()).horizontalAdvance('Cameras per target')
    win.set_page('viewports')


def test_a_long_footer_widens_the_side_panel_instead_of_scrolling(app, win):
    from PyQt6.QtWidgets import QLabel
    from vantage.ui.pagebase import SIDE_CAP, PageBase, Section
    from vantage.ui.widgets import button

    class LongFooter(PageBase):
        title = 'Long footer'
        depends = {Section.VARIANT}
        auto = False

        def build_main(self):
            return QLabel('')

        def build_footer(self, row):
            for t in ('Stop collecting', 'Apply accepted', 'Discard all'):
                row.addWidget(button(t))

        def compute(self, snapshot, engine, progress, cancel):
            return {}

    pg = LongFooter(win.ctx)
    try:
        pg.resize(1100, 600)
        pg.show()
        pump(app, 0.2)
        need = pg._foot_bar.minimumWidth()
        assert need > 300 and pg.side.width() >= min(need, SIDE_CAP)      # (its last buttons sat behind a bar)
        assert not pg._foot_scroll.horizontalScrollBar().isVisible()
        w0 = pg.side.width()
        pg.busy = True                                 # Cancel shows during a run: the panel keeps its width
        pg.refresh_status()
        pump(app, 0.1)
        assert not pg.b_cancel.isHidden() and pg.side.width() == w0
        pg.busy = False
        pg.refresh_status()
    finally:
        pg.shutdown()
        pg.deleteLater()


def test_an_export_gives_the_freed_memory_back(app, monkeypatch):
    import ctypes
    from vantage.ui.dialogs import export_dialog as ED
    trimmed = []

    class Libc:
        def malloc_trim(self, pad):
            trimmed.append(pad)
    monkeypatch.setattr(ctypes, 'CDLL', lambda name: Libc())
    ED.release_memory()                               # (900 MB stayed with the allocator after exporting everything)
    assert trimmed == [0]
