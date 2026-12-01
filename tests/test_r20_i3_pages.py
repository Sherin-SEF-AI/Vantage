"""Round 20, I3: the sensor and physical-study pages fixed on the way: units in the table headers, tables that kept
their first column readable, the frame modes page on a rig with no frame, the clock tree's labels, the learned model's
Train button without records and the 360 mast's height table. Every test builds widgets (gui)."""
import os
import tempfile
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication, QHeaderView

from vantage.core import samples
from vantage.ui.store import ProjectStore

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


def _ctx(store):
    return SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None)


@pytest.fixture()
def rig_store(app):
    p = samples.tigor_sample_project()
    p.active_uid = p.variants[4].uid                 # the data rig: six cameras, a roof lidar and five radars
    return ProjectStore(p)


@pytest.fixture()
def page(app):
    made = []

    def make(cls, store, size=(1440, 900)):
        pg = cls(_ctx(store))
        pg.resize(*size)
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
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.05)


def _heads(t):
    return [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())]


# =========================================================================== units in the headers
def test_the_tables_name_their_units(app, rig_store, page):
    from vantage.ui.workspaces import isp_ws, mast360_ws, timing_ws
    from vantage.ui.workspaces.brackets_ws import BracketsPage
    from vantage.ui.workspaces.timing_ws import TimingPage
    assert [h for h, _ in timing_ws.CAM_COLS][3:] == ['Cross ms', 'Trigger ms', 'Off ms', 'Travel cm', 'Blur px',
                                                       'Max exp ms', 'Skew px']
    assert [h for h, _ in mast360_ws.HEIGHT_COLS] == ['h m', 'Top m', 'Clear m', 'Hidden m²', 'Out to m', 'Mode Hz',
                                                      '1 g mm', 'Seen by']
    assert {'Removed %', 'Body %', 'Gain dB', 'Veil %', 'HDR %'} <= {h for h, _ in isp_ws.CAM_COLS}
    pg = page(TimingPage, rig_store)
    assert _heads(pg.table)[3] == 'Cross ms' and pg.table.rowCount() == 6
    br = page(BracketsPage, rig_store)
    assert _heads(br.table)[-1] == 'Standoff mm'


# =========================================================================== tables that squeezed their names
def test_the_fmcw_and_foundation_tables_keep_their_names_readable(app, rig_store, page):
    """A stretched column was squeezed to '…' when the other columns needed the pane: the lidar's tag and the
    models' names were gone. Every column now takes its contents' width and the last one the room left."""
    from vantage.ui.workspaces.fmcw_ws import FmcwPage
    from vantage.ui.workspaces.foundation_ws import FoundationPage
    fm = page(FmcwPage, rig_store)
    fo = page(FoundationPage, rig_store, size=(1440, 900))
    for t in (fm.t_lid, fm.t_obj, fo.model_table, fo.class_table):
        hh = t.horizontalHeader()
        assert all(hh.sectionResizeMode(c) == QHeaderView.ResizeMode.ResizeToContents
                   for c in range(t.columnCount() - 1)) and hh.stretchLastSection()
    assert fo.model_table.rowCount() > 0
    name = fo.model_table.item(0, 1)
    assert name is not None and name.text()
    fm_w = fo.model_table.fontMetrics().horizontalAdvance(name.text())
    assert fo.model_table.columnWidth(1) >= fm_w                  # the whole name fits its column
    assert _heads(fm.t_obj)[1] == 'Speed m/s' and _heads(fm.t_obj)[-1] == 'Own v_r m/s'


# =========================================================================== frame modes without a frame
def test_the_frame_modes_page_says_there_is_no_frame(app, rig_store, page):
    """The data rig has no rig parts: the run returned no modes and the page said "0 modes, 0 DOFs" under a view still
    asking to run."""
    from vantage.ui.workspaces import fea_ws
    pg = page(fea_ws.FEAPage, rig_store)
    assert pg.view.message == fea_ws.RUN_TEXT
    assert pg.run_now()
    assert pg.result is not None and not pg.result.modes
    assert pg.status.text().endswith('no frame to analyse')
    assert pg.view.message.startswith('Nothing on the roof to analyse')


# =========================================================================== the clock tree's node labels
def test_the_clock_tree_gives_its_upper_nodes_room(app, rig_store, page):
    from vantage.ui.workspaces.clock_tree_ws import ClockTreePage
    pg = page(ClockTreePage, rig_store)
    assert wait(app, lambda: pg.result is not None and not pg.busy, 60)
    tree = pg.tree
    tree._layout()
    boxes = tree.boxes
    topo = tree.topo
    leaves = {n.id for n in topo.nodes} - {n.parent for n in topo.nodes}
    upper = [n.id for n in topo.nodes if n.id not in leaves]
    leaf_w = min(boxes[i].width() for i in leaves)
    assert upper and max(boxes[i].width() for i in upper) > leaf_w        # the time server, switch … are wider
    # no two boxes of a row overlap
    rows = {}
    for nid, r in boxes.items():
        rows.setdefault(round(r.top()), []).append(r)
    for rs in rows.values():
        rs.sort(key=lambda r: r.left())
        assert all(a.right() <= b.left() + 1e-6 for a, b in zip(rs, rs[1:]))
        assert all(r.left() >= 0 and r.right() <= tree.width() for r in rs)


# =========================================================================== the learned model without records
def test_train_waits_for_records(app, rig_store, page, monkeypatch, tmp_path):
    from vantage.core import perf_model as PM
    from vantage.ui.workspaces.perf_model_ws import PerfModelPage
    monkeypatch.setenv('VANTAGE_PERF_DIR', str(tmp_path))
    pg = page(PerfModelPage, rig_store)
    pump(app, 0.2)
    if PM.store_summary(pg.store().records())['records']:
        pytest.skip('the record store is not empty here')
    pg.refresh()
    assert not pg.b_train.isEnabled() and 'No perception records' in pg.b_train.toolTip()


# =========================================================================== a bad spec sheet
def test_a_bad_spec_sheet_is_said_in_the_dialog(app, rig_store, tmp_path):
    """Load spec sheet… raised out of the slot on a file that is not a spec sheet (nothing shown) and read any size."""
    from vantage.ui.dialogs.hardware_dialog import SHEET_MAX_BYTES, HardwareDialog
    d = HardwareDialog(_ctx(rig_store), None, kind='lidar')
    bad = {'broken.json': '{"kind": "lidar", "spec": {', 'list.json': '[1, 2, 3]', 'text.json': '"lidar"'}
    for name, text in bad.items():
        (tmp_path / name).write_text(text)
        assert d.load_sheet(str(tmp_path / name)) is False and d.msg.text().startswith(f'Could not read {name}')
    big = tmp_path / 'big.json'
    big.write_bytes(b' ' * (SHEET_MAX_BYTES + 1))
    assert d.load_sheet(str(big)) is False and 'not a spec sheet' in d.msg.text()
    assert d.load_sheet(str(tmp_path / 'missing.json')) is False
    d.close()
    d.deleteLater()


def test_an_imported_lens_is_read_as_the_library_reads_it(app, rig_store, tmp_path):
    """The module editor set a file's lens figures raw: text where a number belongs raised out of the import later."""
    import json
    from vantage.ui.dialogs.module_editor import ModuleEditor
    c = rig_store.project.variant.cameras[0]
    d = ModuleEditor(_ctx(rig_store), c.module_id, c.lens_id, None)
    path = tmp_path / 'm.json'
    path.write_text(json.dumps({'lens': {'kb': ['x', 1], 'aspect': 'wide'}}))
    d._import_json(str(path))
    assert len(d.lens.kb) == 4 and all(isinstance(k, float) for k in d.lens.kb) and d.lens.aspect == 1.0
    d.write_fields()
    d.update_all()                                                   # draws without raising
    path.write_text(json.dumps({'lens': {'focal_mm': 'abc'}}))
    with pytest.raises(ValueError, match='focal_mm'):               # import_file shows it in its message box
        d._import_json(str(path))
    d.close()
    d.deleteLater()


def test_a_required_figure_with_a_default_takes_it(app, rig_store):
    """The form showed "Horizontal field * … 360" in grey and still listed it as required."""
    from vantage.core import hardware as HW
    from vantage.ui.dialogs.hardware_dialog import HardwareDialog
    d = HardwareDialog(_ctx(rig_store), None, kind='lidar')
    assert d.values()['h_fov'] == 360.0
    errs, _ = HW.validate('lidar', d.values())
    assert errs and not any('Horizontal field' in e for e in errs) and 'Horizontal field' not in d.msg.text()
    assert d.values()['range_max_m'] is None                  # an optional figure left empty stays unstated
    d.set_kind('compute')
    v = d.values()
    assert (v['ports'], v['link_gbps']) == (8, 6.0)
    d.close()
    d.deleteLater()


def test_the_module_editor_shows_the_principal_point_as_opencv_writes_it(app, rig_store):
    """The intrinsics row showed cx 960.0 for a centred 1920-wide image (the lens model's edge-based figure) where the
    calibration records, the imports and OpenCV have 959.5: half a pixel off whatever a user copies."""
    from vantage.ui.dialogs.module_editor import ModuleEditor
    c = rig_store.project.variant.cameras[0]
    d = ModuleEditor(_ctx(rig_store), c.module_id, c.lens_id, None)
    d.update_all()
    w, h = d.mod.width_px, d.mod.height_px
    ox, oy = d.lens.pp_offset_px
    assert float(d.kb.item(0, 6).text()) == pytest.approx(w / 2 + ox - 0.5, abs=0.05)
    assert float(d.kb.item(0, 7).text()) == pytest.approx(h / 2 + oy - 0.5, abs=0.05)
    d.kb.item(0, 6).setText(f'{w / 2 - 0.5 + 2.0:.1f}')               # 2 px right of the centre, OpenCV's way
    assert d.lens.pp_offset_px[0] == pytest.approx(2.0)
    assert d.der_v['Principal point'][1].text().startswith(f'{w / 2 - 0.5 + 2.0:.1f}')
    d.close()
    d.deleteLater()


# =========================================================================== the traffic side, in the window
@pytest.fixture(scope='module')
def win(app):
    from vantage.ui.mainwindow import MainWindow
    w = MainWindow(samples.tigor_sample_project(), soft_3d=True)
    w.resize(1440, 900)
    w.show()
    assert wait(app, lambda: w.ctx.analysis.result is not None, 90)
    pump(app, 0.3)
    yield w
    w.store.undo.setClean()
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.1)


def test_the_traffic_side_is_set_on_the_perception_page_and_followed(app, win):
    """The traffic side was a setting no page showed. Set to left on the Perception page's weather section, the thermal
    study's pedestrian and the wipers' default drive side follow it; an edit of another wiper or thermal setting does
    not save the derived default; undo goes back."""
    from vantage.core import thermal_ir as TH
    from vantage.core import wipers as W
    st = win.store
    win.set_page('perception')
    pg = win.page('perception')
    pump(app, 0.3)
    assert pg.traffic.value() == 'right'
    win.set_page('materials')
    mp = win.page('materials')
    pump(app, 0.3)
    assert mp.drive.value() == 'lhd' and mp.drive_note.text() == 'Assumed: left-hand drive.'
    pg.traffic.buttons['left'].click()
    pump(app, 0.3)
    assert W.settings_for(st.project)[0].drive == 'rhd' and TH.settings_of(st.project).lateral_m == 1.5
    assert mp.drive.value() == 'rhd' and mp.drive_note.text().startswith('From the traffic side')
    mp.layout_seg.buttons['opposed'].click()                    # another wiper setting: the drive stays unsaved
    pump(app, 0.2)
    assert st.project.analysis.materials['wipers']['layout'] == 'opposed'
    assert 'drive' not in st.project.analysis.materials['wipers']
    win.set_page('thermal')
    tp = win.page('thermal')
    pump(app, 0.3)
    tp.clothing.buttons['dark'].click()                         # a thermal edit: the kerb side stays unsaved
    pump(app, 0.2)
    assert st.project.analysis.thermal.get('clothing') == 'dark' and 'lateral_m' not in st.project.analysis.thermal
    for _ in range(3):
        st.undo.undo()
    pump(app, 0.3)
    assert W.settings_for(st.project)[0].drive == 'lhd' and TH.settings_of(st.project).lateral_m == -1.5
