"""Round 18's pages for the five studies that had none (ui/pages18.py: effective resolution, motion and shutter,
traffic occlusion, lidar scan patterns, compute and links), and the window's controls for what round 18 added
(extent occlusion on three pages, MCP consent, plans delivered to pages built on the base, the Studies button, the
compact layout's legend card, a camera's default device per compute unit, approvals made elsewhere).

Every page in one window on the sample's data rig (cameras, a roof lidar, radars), freed at the end."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication

from vantage.core import samples

pytestmark = pytest.mark.gui

PAGES = ('resolution', 'motion', 'traffic', 'lidar_patterns', 'compute_links')
# a setting of each page's own study: (key, value) through the page's set_option
OWN = {'resolution': ('target_height_m', 0.6), 'motion': ('yaw_rate_deg_s', 5.0), 'traffic': ('lane_width_m', 3.2),
       'lidar_patterns': ('min_points', 10.0), 'compute_links': ('warn', 0.7)}
SLOT = {'resolution': 'resolution', 'motion': 'motion', 'traffic': 'traffic', 'lidar_patterns': 'lidar_patterns',
        'compute_links': 'compute_links'}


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


def settle(app, w, timeout=90):
    pump(app, 0.15)
    an = w.ctx.analysis
    wait(app, lambda: not (an._busy or an.timer.isActive()), timeout)
    pump(app, 0.15)


def _delete_now(app):
    """deleteLater() only takes effect when an event loop returns; the tests have none, so deliver it by hand."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.2)


def _data_rig():
    p = samples.tigor_sample_project()
    p.active_uid = next(v for v in p.variants if v.sensors).uid
    return p


@pytest.fixture(scope='module')
def win(app):
    from vantage.ui.mainwindow import MainWindow
    w = MainWindow(_data_rig(), soft_3d=True)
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


def _open(app, win, pid, timeout=60):
    """The page shown, with a result of the design as it is."""
    win.set_page(pid)
    pg = win.page(pid)
    if pg.has_run and not pg.should_auto() and pg.result is None:
        pg.run()
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, timeout), (pid, pg.status_text,
                                                                                                pg.error)
    pump(app, 0.1)
    return pg


# ======================================================================= the table and its wiring
def test_the_table_registers_each_page_once():
    from vantage.core import studies as ST
    from vantage.ui import mainwindow as MW
    from vantage.ui.pages18 import PAGES as P18
    assert [p['key'] for p in P18] and {p['key'] for p in P18} == set(PAGES)
    for p in P18:
        assert MW.PAGE_CLASSES[p['key']] == (p['module'], p['cls'])
        s = ST.get(p['key'])
        assert s.page == p['key'] and s.core == p['core'] and s.label == p['label'], p['key']
        assert MW.MainWindow.PAGE_DOCKS[p['key']] == ()


# ======================================================================= the standard set, every page
@pytest.mark.slow
@pytest.mark.parametrize('pid', PAGES)
def test_each_page_runs_marks_a_camera_edit_and_undo_clears_it(app, win, pid):
    from vantage.assistant import page_guide as PG
    from vantage.core import studies as ST
    from vantage.ui import dashboard as DB
    from vantage.ui.pagebase import PageBase, SyncPage
    pg = _open(app, win, pid)
    assert isinstance(pg, PageBase) and pg.study_id == pid and pg.settings_key == SLOT[pid]
    assert pg.status_text and not pg.badge_shown() and not pg.error
    st = PG.page_state(pid, win.store.project, win)
    assert st['status'] == 'done' and st['has_result'], st
    d = DB.study_state(ST.get(pid), win.store.project, win)
    assert d['state'] == DB.CURRENT and d['source'] == 'page' and d['summary'] and d['can_run'], d
    held = pg.result
    sync = isinstance(pg, SyncPage)
    if sync:
        win.set_page('viewports')                    # (shown, a SyncPage works the edit out on the spot)
    else:
        pg.timer.setInterval(600000)                 # hold the page's own re-run back to look in between
    cam = win.store.variant.cameras[0]
    win.store.set_cam(cam.uid, x=cam.x + 0.05)
    pump(app, 0.1)
    try:
        assert pg.stale and pg.result is held
        if not sync:
            assert pg.badge_shown()
        assert PG.page_state(pid, win.store.project, win)['status'] == 'stale'
        assert DB.study_state(ST.get(pid), win.store.project, win)['state'] == DB.STALE
        win.store.undo.undo()
        pump(app, 0.1)
        assert not pg.stale and pg.result is held and not pg.badge_shown()
    finally:
        pg.timer.setInterval(pg.auto_delay_ms)
    settle(app, win)


@pytest.mark.slow
@pytest.mark.parametrize('pid', PAGES)
def test_each_pages_own_setting_is_a_study_edit_without_a_coverage_run(app, win, pid):
    pg = _open(app, win, pid)
    heard = []
    win.store.changed.connect(heard.append)
    runs = win.ctx.analysis.runs
    key, value = OWN[pid]
    try:
        assert pg.set_option(key, value)
        pump(app, 0.2)
    finally:
        win.store.changed.disconnect(heard.append)
    assert [set(map(str, h)) for h in heard] == [{f'study:{SLOT[pid]}'}], heard
    assert win.ctx.analysis.runs == runs
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 60)
    win.store.undo.undo()
    settle(app, win)
    assert wait(app, lambda: not pg.busy and not pg.stale, 60)


@pytest.mark.slow
@pytest.mark.parametrize('pid', PAGES)
def test_each_page_exports_its_files(app, win, pid, tmp_path):
    pg = _open(app, win, pid)
    paths = pg.export(str(tmp_path))
    assert paths and all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in paths), paths
    assert any(p.endswith('.json') for p in paths)


@pytest.mark.slow
def test_the_results_go_when_another_project_is_opened(app, win):
    from vantage.ui.pagebase import SyncPage
    pages = [_open(app, win, pid) for pid in PAGES]
    held = [pg.result for pg in pages]
    win.set_page('viewports')
    win.store.set_project(_data_rig())
    pump(app, 0.2)
    try:
        for pg, old in zip(pages, held):
            assert pg.result is not old, type(pg).__name__           # nothing of the old project is held …
            if isinstance(pg, SyncPage):                             # … a cheap page has the new one's already
                assert pg.result is not None and not pg.is_stale()
            else:
                assert pg.result is None and not pg.badge_shown() and pg.status_text == ''
    finally:
        settle(app, win)
    for pid in PAGES:                                # each page works out the new project when it shows
        _open(app, win, pid)


@pytest.mark.slow
def test_each_page_scrolls_in_a_small_window(app, win):
    from PyQt6.QtCore import QPoint, QRect
    win.resize(1024, 600)
    try:
        for pid in PAGES:
            pg = _open(app, win, pid)
            pump(app, 0.3)
            for pane in pg.panes:                     # the main panes keep their minimum: their scroll area scrolls
                assert pane.width() >= pane.minimumSizeHint().width() - 2 or pane.width() >= pane.minimumWidth(), pid
            foot = [b for b in (pg.b_run, pg.b_export) if b.isVisibleTo(pg)]
            rects = [QRect(b.mapTo(pg, QPoint(0, 0)), b.size()) for b in foot]
            assert all(not a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:]), pid
            assert all(pg.rect().contains(r) for r in rects), pid           # the footer stays in view
    finally:
        win.resize(1366, 768)
        pump(app, 0.3)


# ======================================================================= what each page adds
@pytest.mark.slow
def test_the_platform_picker_changes_the_camera_limit_and_undoes_in_one_step(app, win):
    from vantage.core import platforms as PL
    pg = _open(app, win, 'compute_links')
    p = win.store.project
    assert PL.max_cameras(p) == 8 and len(pg.unit_rows) == 1
    trial = pg.try_platform(1, 'jetson_agx_orin_gmsl2_4x4')                 # a what-if: the project is unchanged
    assert trial is not None and trial.totals['max_cameras'] == 16 and PL.max_cameras(p) == 8
    assert 'up to 16 cameras (now 8)' in pg.trial_note.text() and pg.b_use.isVisibleTo(pg)
    depth = win.store.undo.index()
    combo = pg.unit_rows[0][0]
    combo.setCurrentIndex(combo.findData('jetson_agx_orin_gmsl2_4x4'))
    pump(app, 0.2)
    assert PL.max_cameras(win.store.project) == 16 and win.store.undo.index() == depth + 1
    assert pg.result.totals['ports'] == 16 and not pg.stale
    assert 'assumed' in [r[2] for r in pg.figure_rows()] and 'datasheet' in [r[2] for r in pg.figure_rows()]
    win.store.undo.undo()
    pump(app, 0.2)
    assert PL.max_cameras(win.store.project) == 8 and pg.result.totals['ports'] == 8
    assert pg.add_unit('x86_ipc_gmsl2_1x4')
    pump(app, 0.2)
    assert len(PL.layout(win.store.project).units) == 2 and pg.result.totals['ports'] == 12
    assert pg.remove_unit(2)
    pump(app, 0.2)
    assert len(PL.layout(win.store.project).units) == 1
    win.store.undo.undo()
    win.store.undo.undo()
    pump(app, 0.2)
    assert win.store.undo.index() == depth and PL.max_cameras(win.store.project) == 8


def test_the_compute_inspector_links_to_the_page(app, win):
    from vantage.ui.inspector import EcuPage
    ip = next(w for w in win.findChildren(EcuPage))
    assert 'platform' in ip.b_platform.text().lower()
    ip.b_platform.click()
    pump(app, 0.1)
    assert win.page_name() == 'compute_links'
    win.set_page('viewports')


@pytest.mark.slow
def test_a_scan_pattern_is_attached_and_cleared_in_one_undo_step_each(app, win):
    from vantage.core import lidar_patterns as LP
    pg = _open(app, win, 'lidar_patterns')
    lidar = next(s for s in win.store.variant.sensors if s.kind == 'lidar')
    model0 = lidar.model_id
    pts0 = pg.result.lidars[0]['targets'][1]['per_frame']['median']
    desc = {k: v for k, v in LP.raw_pattern(LP.generic_model('generic_rosette70')).items() if k != 'generic'}
    depth = win.store.undo.index()
    assert pg.attach_pattern(desc)
    assert win.store.undo.index() == depth + 1
    lidar = next(s for s in win.store.variant.sensors if s.kind == 'lidar')
    m = win.store.project.sensor_models[lidar.model_id]
    assert lidar.model_id != model0 and LP.pattern_of(m).kind == 'rosette' and not m.builtin   # a copy of a built-in
    assert 'now uses its copy' in pg.attach_line.text.text()
    assert wait(app, lambda: not pg.busy and not pg.stale and pg.result.lidars[0]['pattern']['kind'] == 'rosette', 30)
    assert pg.result.lidars[0]['targets'][1]['per_frame']['median'] != pts0
    assert not pg.attach_pattern({'kind': 'rosette', 'rotor_hz': [10, 10]})          # checked: nothing stored
    assert win.store.undo.index() == depth + 1 and 'rotor_hz' in pg.attach_line.text.text()
    assert pg.clear_pattern()                                                         # the copy is the project's
    assert LP.raw_pattern(win.store.project.sensor_models[lidar.model_id]) == {}
    win.store.undo.undo()
    win.store.undo.undo()
    pump(app, 0.2)
    assert next(s for s in win.store.variant.sensors if s.kind == 'lidar').model_id == model0
    assert win.store.undo.index() == depth
    settle(app, win)


@pytest.mark.slow
def test_the_lidar_page_says_what_it_needs_and_switches_in_one_click(app, win):
    pg = win.page('lidar_patterns')
    win.set_page('lidar_patterns')
    data = win.store.project.active_uid
    plain = next(v for v in win.store.project.variants if not v.sensors)
    win.store.edit(['variants'], lambda p: setattr(p, 'active_uid', plain.uid), 'test: a variant without a lidar')
    assert wait(app, lambda: pg.result is not None and not pg.busy and not pg.stale, 30)
    assert pg.need.isVisibleTo(pg) and 'has no visible lidar' in pg.need.text.text()
    assert pg.need.button.isVisibleTo(pg)
    pg.need.button.click()
    pump(app, 0.2)
    assert win.store.project.active_uid == data and not pg.need.isVisibleTo(pg)
    win.store.undo.undo()
    win.store.undo.undo()
    settle(app, win)


@pytest.mark.slow
def test_a_neighbour_of_your_own_changes_the_traffic_result(app, win):
    pg = _open(app, win, 'traffic', 90)
    from vantage.core import traffic_occlusion as TO
    assert [s['id'] for s in pg.result.scenes] == list(TO.SCENE_IDS)
    depth = win.store.undo.index()
    assert pg.add_neighbour('truck', 8.0, 0.0)
    assert win.store.undo.index() == depth + 1
    assert wait(app, lambda: not pg.busy and not pg.stale and pg.result.scene('custom') is not None, 90)
    s = pg.result.scene('custom')
    assert s['neighbours'][0]['kind'] == 'truck' and s['neighbours'][0]['length'] == 8.0
    assert s['ground']['lost_pct'] > 5.0
    pg.c_scene.setCurrentIndex(pg.c_scene.findData('custom'))
    pump(app, 0.1)
    assert pg.scene_id == 'custom' and 'truck' in [n for _, n in pg.map.boxes][0]
    assert pg.set_neighbour(0, 'kind', 'bus')                                     # the class's size comes with it
    assert pg.settings.neighbours[0]['kind'] == 'bus' and pg.settings.neighbours[0]['length'] == 11.0
    assert pg.remove_neighbour(0)
    assert pg.settings.neighbours == []
    for _ in range(3):
        win.store.undo.undo()
    assert win.store.undo.index() == depth
    settle(app, win)
    assert wait(app, lambda: not pg.busy, 90)


def test_the_traffic_neighbours_show_in_the_3d_view_when_asked(app, win):
    from vantage.ui.workspaces.traffic_ws import OVERLAY, scene_lines
    pg = _open(app, win, 'traffic', 90)
    was = win.ctx.overlays.get(OVERLAY, False)
    try:
        pg.sw_3d.setChecked(True)
        assert win.ctx.overlays[OVERLAY] and scene_lines(win.ctx)
    finally:
        win.ctx.set_overlay(OVERLAY, was)


@pytest.mark.slow
def test_the_motion_page_is_neutral_until_the_speed_and_exposure_are_chosen(app, win):
    from vantage.core import motion_blur as MB
    from vantage.ui.workspaces import motion_ws as MW
    p = win.store.project
    assert p.analysis.motion in (None, {}) and MW.inputs_chosen(p) == {'speed': False, 'exposure': False}
    pg = _open(app, win, 'motion')
    # neutral: the figures are there, no finding and no colour of alarm, and the notice says what is assumed
    assert pg.is_preview() and pg.findings.lines == [] and 'nobody chose' in pg.findings.empty.text()
    assert pg.notice.isVisibleTo(pg) and 'Nobody has chosen these yet' in pg.notice.text.text()
    assert pg.b_confirm.text() == 'Use 50 km/h and 2 ms'
    assert pg.tile_exposure.sev is None and pg.tile_exposure.value not in ('', '—')
    assert pg.tags['speed_kmh'].text() == 'default' and pg.tags['exposure_ms'].text() == 'assumed'
    assert pg.tags['readout_ms'].text() == 'assumed' and pg.readout_note.isVisibleTo(pg)
    assert 'assumed' in [r[2] for r in pg.input_rows()]
    assert MB.issues(win.store.project) == []                                     # not in the Issues list either
    # one click makes them the user's: one undo step, findings from then on
    depth = win.store.undo.index()
    pg.b_confirm.click()
    assert win.store.undo.index() == depth + 1
    assert win.store.project.analysis.motion == {'speed_kmh': 50.0, 'exposure_ms': 2.0}
    assert wait(app, lambda: not pg.busy and not pg.stale and not pg.is_preview(), 30)
    assert not pg.notice.isVisibleTo(pg) and pg.findings.severities()[:2] == ['warning', 'warning']
    assert pg.tile_exposure.sev == 'warning'                     # 0.12 ms is far below the 2 ms exposure
    assert pg.tags['speed_kmh'].text() == 'yours' and pg.tags['readout_ms'].text() == 'assumed'
    assert len(MB.issues(win.store.project)) == 2
    win.store.undo.undo()
    assert wait(app, lambda: not pg.busy and not pg.stale and pg.is_preview(), 30)
    # typing a speed makes the speed the user's; the exposure still assumed: still neutral
    assert pg.set_option('speed_kmh', 30.0)
    assert MW.inputs_chosen(win.store.project) == {'speed': True, 'exposure': False}
    assert wait(app, lambda: not pg.busy and not pg.stale, 30) and pg.is_preview()
    assert 'exposure is the Sync and timing page' in pg.notice.text.text()
    assert 'the speed is the default' not in pg.notice.text.text()
    win.store.undo.undo()
    settle(app, win)


@pytest.mark.slow
def test_the_resolution_page_marks_assumed_inputs_and_draws_the_mtf(app, win):
    pg = _open(app, win, 'resolution')
    rows = pg.input_rows()
    assert [r[0] for r in rows][:3] == ['Pixel pitch', 'Aperture', 'Wavelength']
    assert rows[0][2] == 'datasheet' and rows[2][2] == 'assumed'
    assert pg.mtf.series and pg.mtf.series[-1][0] == 'System'
    for mode in ('facing', 'along', 'vertical', 'effective', 'limits'):
        pg.seg_map.set_value(mode)
        pg._map_chosen()
        assert pg.map.arr is not None and pg.map.kind == ('classes' if mode == 'limits' else 'values'), mode
    assert pg.findings.lines                                         # the sample's findings: slant and MTF


# ======================================================================= extent occlusion on three pages
@pytest.mark.slow
def test_the_extent_switch_on_perception_risk_and_coverage(app, win):
    st = win.store
    win.set_page('perception')
    pe = win.page('perception')
    pump(app, 0.2)
    assert not pe.sw_extent.isChecked() and pe.min_visible_tag.text() == 'assumed'
    assert not pe.min_visible.isEnabled()
    pe.sw_extent.setChecked(True)
    pump(app, 0.1)
    assert st.project.analysis.perception.get('extent_occlusion') == 'on' and pe.min_visible.isEnabled()
    assert wait(app, lambda: pe.ctl.result is not None and not pe.ctl.busy and
                pe.ctl.result.settings.extent_occlusion == 'on', 90)
    pump(app, 0.2)
    pe.refresh()
    assert 'judged by their extent (50 % visible)' in pe.status.text()
    st.undo.undo()
    pump(app, 0.1)
    assert not pe.sw_extent.isChecked()
    # risk-weighted coverage: its own switch, the share is the perception range's
    rk = _open(app, win, 'risk_coverage', 90)
    assert not rk.sw_extent.isChecked() and 'assumed' in rk.extent_note.text()
    rk.sw_extent.setChecked(True)
    assert RC_on(st.project, 'risk_coverage')
    assert wait(app, lambda: not rk.busy and not rk.stale and rk.result.settings.extent_occlusion == 'on', 120)
    assert 'judged by extent' in rk.status_text
    st.undo.undo()
    settle(app, win)
    # lidar and radar coverage (camera–lidar fusion)
    win.set_page('coverage')
    cv = win.page('coverage')
    pump(app, 0.2)
    assert not cv.sw_extent.isChecked() and 'Off by default' in cv.extent_note.text()
    cv.sw_extent.setChecked(True)
    assert RC_on(st.project, 'sensor_coverage')
    assert wait(app, lambda: cv.ctl.result is not None and not cv.ctl.busy and
                cv.ctl.result.settings.extent_occlusion == 'on', 120)
    cv.refresh()
    assert 'judged objects by their extent' in cv.status.text()
    st.undo.undo()
    settle(app, win)


def RC_on(project, slot) -> bool:
    return (getattr(project.analysis, slot, None) or {}).get('extent_occlusion') == 'on'


# ======================================================================= MCP consent in Preferences
def test_mcp_consent_round_trip_in_a_temporary_config(app, tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    for k in ('VANTAGE_MCP_READONLY', 'VANTAGE_MCP_ALLOW', 'VANTAGE_MCP_DENY'):
        monkeypatch.delenv(k, raising=False)
    from vantage.mcp import consent as CN
    from vantage.ui.mcp_consent_prefs import McpConsentPrefs
    assert CN.path().startswith(str(tmp_path)) and not os.path.exists(CN.path())
    w = McpConsentPrefs()
    try:
        assert not w.read_only.isChecked() and all(cb.isChecked() for cb in w.boxes.values())
        assert set(w.boxes) == set(CN.GROUPS)
        assert all(CN.GROUP_ABOUT[g] in cb.text() for g, cb in w.boxes.items())
        assert w.in_force.text().startswith('Every tool is allowed')
        w.boxes['run'].setChecked(False)
        w.boxes['export'].setChecked(False)
        assert 'Groups allowed: read, simulate, edit' in w.in_force.text() and 'Not stored yet' in w.in_force.text()
        assert not os.path.exists(CN.path())                    # nothing written before OK
        w.apply()
        assert CN.stored().allow == ('read', 'simulate', 'edit') and not CN.stored().read_only
        w.read_only.setChecked(True)
        assert not w.boxes['edit'].isEnabled() and w.boxes['read'].isEnabled()
        w.apply()
        assert CN.consent().read_only and 'Read-only' in w.in_force.text()
        # the server's flags are stricter still: the line says what this process was started with
        monkeypatch.setenv('VANTAGE_MCP_DENY', 'export_files')
        w.load()
        assert 'started with flags of its own' in w.in_force.text() and 'export_files' in w.in_force.text()
        w2 = McpConsentPrefs()                                  # read back from the file
        assert w2.read_only.isChecked() and not w2.boxes['run'].isChecked() and w2.boxes['read'].isChecked()
        w2.deleteLater()
        w.read_only.setChecked(False)
        for cb in w.boxes.values():
            cb.setChecked(True)
        w.apply()
        assert CN.stored().open
    finally:
        w.deleteLater()
        _delete_now(app)


def test_preferences_has_the_consent_tab(app, tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    from PyQt6.QtCore import QSettings
    from vantage.ui.dialogs.misc import PreferencesDialog
    s = QSettings(str(tmp_path / 'prefs.ini'), QSettings.Format.IniFormat)
    d = PreferencesDialog(None, settings=s, tab='mcp')
    try:
        assert d.tabs.currentWidget() is d.mcp_consent and d.tabs.tabText(2) == 'Claude (MCP)'
    finally:
        d.deleteLater()
        _delete_now(app)


# ======================================================================= plans delivered to pages built on the base
@pytest.mark.slow
def test_a_plans_result_shows_as_current_on_a_page_built_on_the_base(app, win):
    from vantage.ui.assistant_runner import BASE_KINDS, PlanRunner
    from vantage.ui.pagebase import PageBase
    runner = SimpleNamespace(ctx=win.ctx, id='P1')
    # a real result of the risk page, taken away, then delivered as a plan step's
    rk = _open(app, win, 'risk_coverage', 120)
    res = rk.result
    rk.drop_result()
    assert rk.result is None
    PlanRunner._deliver(runner, 'risk_coverage', SimpleNamespace(result=res, fleet_slot=None))
    assert rk.result is res and not rk.stale and not rk.badge_shown() and rk.status_text
    # stand-in results on the other pages of the base: held with the key of the design as it is (no badge)
    for kind, page in (('robust_perception', 'robust_perception'), ('foundation_range', 'foundation'),
                       ('rig_perception', 'rig_perception'), ('design', 'designer')):
        assert kind in BASE_KINDS
        pg = win.page(page)
        assert isinstance(pg, PageBase)
        shown = []
        pg.show_result = lambda r, shown=shown: shown.append(r)
        pg.describe = lambda r: 'a stand-in'
        pg.on_current = pg.on_done = lambda r: None
        stand_in = SimpleNamespace(kind=kind, source='stand-in', fits=[], records=[], sources={}, options=[],
                                   recordings=[], rigs=[], backend={})
        try:
            PlanRunner._deliver(runner, kind, SimpleNamespace(result=stand_in, fleet_slot=None))
            assert pg.result is stand_in and not pg.stale and shown[-1] is stand_in, kind
            assert pg.status_text == 'a stand-in'
        finally:
            for n in ('show_result', 'describe', 'on_current', 'on_done'):
                pg.__dict__.pop(n, None)
            pg.drop_result()


# ======================================================================= the two visual nits
def test_the_studies_button_is_short_and_says_it_all_in_its_tooltip(app, win):
    win._studies_counted({'stale': 2, 'failed': 1})
    b = win.studies_btn
    assert b.text() == 'Studies · 2 out of date, 1 ✕'
    assert 'Studies: 2 out of date, 1 failed' in b.toolTip()
    assert b.minimumWidth() >= b.fontMetrics().horizontalAdvance(b.text())
    win._studies_counted({'stale': 0, 'failed': 0})
    assert b.text() == 'Studies'


def test_the_legend_card_starts_folded_in_the_compact_layout_and_comes_back(app, win):
    from vantage.ui.scene import MainScene
    sc = win.viewarea.panes[0].scene
    assert isinstance(sc, MainScene)
    s = win.ctx.settings
    s.setValue('view/hud_open', True)
    s.remove('view/hud_open_compact')
    mode = win.compact.mode
    try:
        win.compact.set_mode('on')
        assert win.compact.on and not sc._hud_open()            # folded: the car stays in view
        s.setValue(sc._hud_key()[0], True)                     # the user opens it …
        assert sc._hud_open()
        win.compact.set_mode('off')
        assert not win.compact.on and sc._hud_open()            # the full layout's own state
        s.setValue('view/hud_open', False)
        win.compact.set_mode('on')
        assert sc._hud_open()                                   # … and compact remembers its own
    finally:
        win.compact.set_mode(mode)
        s.setValue('view/hud_open', True)
        s.remove('view/hud_open_compact')
        win.resize(1366, 768)
        pump(app, 0.2)


# ======================================================================= the lead's follow-ups
def test_a_cameras_default_device_counts_per_compute_unit(app, win):
    from vantage.core import platforms as PL

    def two_units(p):
        PL.add_unit(p, 'jetson_agx_orin_gmsl2_2x4')
        next(c for c in p.variant.cameras).port = 9                # the second unit's first port
    win.store.edit(['ecu', 'variants'], two_units, 'test: a second unit')
    try:
        cam = win.store.variant.cameras[0]
        assert cam.port == 9
        win.set_page('install')
        assert win.page('install')._stream_spec(cam) == '/dev/video0'
        win.set_page('rig')
        rig = win.page('rig')
        rig.set_kind(cam.uid, 'stream')
        assert win.store.project.streams.get(cam.tag) == '/dev/video0'
        win.store.undo.undo()
    finally:
        win.store.undo.undo()
        win.set_page('viewports')
        settle(app, win)


def test_a_plan_approved_elsewhere_says_so_with_approve_here(app, monkeypatch):
    from vantage.assistant import copilot as CP
    from vantage.ui.assistant_cards import ELSEWHERE_TEXT
    from vantage.ui.assistant_dialogs import PlansDialog
    rec = {'id': 'P9', 'version': 1, 'title': 'A plan', 'steps': [], 'status': 'approved', 'approved_utc': 'today'}
    state = {'P9': 'elsewhere'}
    monkeypatch.setattr(CP, 'approval_state', lambda r, project=None: state[r['id']])
    monkeypatch.setattr(CP, 'approval_note', lambda r, project=None: CP.STATE_NOTE[state[r['id']]])
    calls = []

    class Ctl:
        def records(self):
            return [rec]

        def project(self):
            return None

        def approve_here(self, pid, version):
            calls.append(pid)
            state[pid] = 'approved'
            return ''

        def run_record(self, *a, **k):
            calls.append('run')
            return ''
    dlg = PlansDialog(Ctl())
    try:
        dlg.show()
        pump(app, 0.1)
        assert dlg.t.item(0, 3).text() == 'approved · approved elsewhere: approve again here'
        assert dlg.b_here.isVisible() and dlg.info.text().startswith(ELSEWHERE_TEXT)
        dlg.confirm_here = lambda r, run=True: True
        assert dlg.approve_here() == '' and calls == ['P9']                 # signed here, nothing run
        assert not dlg.b_here.isVisible() and 'is approved on this computer' in dlg.info.text()
    finally:
        dlg.deleteLater()
        _delete_now(app)
