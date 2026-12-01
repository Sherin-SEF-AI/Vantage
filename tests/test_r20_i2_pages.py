"""Round 20 (I2): the calibration pages' states. The Live rig page's frame buttons wait for a frame, its tiles never
keep an old frame when a new preview reuses an id, the online self-calibration says what its empty plot area is for,
and the installation check's capture tiles cut a long source line with an ellipsis. Built offscreen on the sample."""
from __future__ import annotations

import os
import tempfile
import time
from types import SimpleNamespace

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ.setdefault('XDG_CONFIG_HOME', tempfile.mkdtemp(prefix='vantage-test-cfg-'))

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from vantage.core import samples
from vantage.ui.store import ProjectStore

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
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
        time.sleep(0.01)
    return False


def _ctx(store):
    return SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None)


def test_live_rig_frame_buttons_wait_for_a_frame(app):
    from vantage.ui.workspaces.rig_ws import RigPage
    st = ProjectStore(samples.template_project('sedan'))
    pg = RigPage(_ctx(st))
    pg.resize(1200, 800)
    pg.show()
    pump(app)
    try:
        assert not pg.b_save.isEnabled() and not pg.b_check.isEnabled() and pg.b_start.isEnabled()
        tag = st.variant.cameras[0].tag
        st.edit('streams', lambda p: p.streams.update({tag: 'synthetic:15'}), 'Streams')
        pg.start()
        assert wait(app, lambda: pg.monitor.preview(tag) is not None, 60)
        pump(app, 0.3)
        assert pg.b_save.isEnabled() and pg.b_check.isEnabled()
        pg.stop()
        pump(app, 0.2)
        assert pg.b_save.isEnabled()                       # the last frames can still be saved after Stop
    finally:
        pg.stop()
        pg.coach.shutdown()
        pg.close()


def test_a_live_tile_shows_every_new_preview_even_when_its_id_is_reused(app, monkeypatch):
    """The tile cached its pixmap by id(preview): a new preview at a freed array's address kept the old frame up."""
    from vantage.ui.workspaces import rig_ws
    st = ProjectStore(samples.template_project('sedan'))
    tag = st.variant.cameras[0].tag
    st.edit('streams', lambda p: p.streams.update({tag: 'synthetic'}), 'Streams')
    pg = rig_ws.RigPage(_ctx(st))
    pg.resize(900, 700)
    pg.show()
    pump(app)
    try:
        tile = next(t for t in pg.tiles.values() if t.tag == tag)
        frames = [np.full((48, 64, 3), v, np.uint8) for v in (30, 200)]
        cur = {'f': frames[0]}
        monkeypatch.setattr(pg.monitor, 'preview', lambda key: cur['f'] if key == tag else None)
        monkeypatch.setattr(rig_ws, 'id', lambda o: 1234, raising=False)     # every array at the same address
        tile.repaint()
        first = tile._pix.toImage().pixelColor(tile._pix.width() // 2, tile._pix.height() // 2).red()   # noqa: SLF001
        cur['f'] = frames[1]
        tile.repaint()
        second = tile._pix.toImage().pixelColor(tile._pix.width() // 2, tile._pix.height() // 2).red()  # noqa: SLF001
        assert first < 60 and second > 150
    finally:
        pg.coach.shutdown()
        pg.close()


def test_online_calibration_says_what_its_plot_area_is_for(app):
    from vantage.ui.workspaces.online_calib_ws import OnlineCalibPage
    st = ProjectStore(samples.template_project('sedan'))
    pg = OnlineCalibPage(_ctx(st))
    pg.resize(1200, 800)
    pg.show()
    pump(app)
    try:
        assert pg.plots_empty.isVisible() and 'Run the calibration' in pg.plots_empty.text()
        pg._fill_plots(None)                                                                    # noqa: SLF001
        assert pg.plots_empty.isVisible()
    finally:
        pg.close()


def test_install_tiles_cut_a_long_source_line_with_an_ellipsis(app, monkeypatch):
    from PyQt6.QtGui import QPainter
    from vantage.ui.workspaces import install_ws
    st = ProjectStore(samples.template_project('sedan'))
    pg = install_ws.InstallPage(_ctx(st))
    pg.resize(1000, 700)
    pg.show()
    pump(app)
    drawn = []

    # a recording painter for the install page alone: replacing QPainter.drawText on the PyQt class itself (as this test
    # first did) changed every painter made meanwhile, and the next test then aborted in ~QPainter about 2 runs in 3
    class Recording(QPainter):
        def drawText(self, *a):
            if len(a) == 3 and isinstance(a[2], str):
                drawn.append((a[0].width(), self.fontMetrics().horizontalAdvance(a[2]), a[2]))
            return super().drawText(*a)

    try:
        tile = next(iter(pg.tiles.values()))
        tile.resize(190, 160)
        monkeypatch.setattr(install_ws, 'QPainter', Recording)
        tile.repaint()
        monkeypatch.undo()
        w, need, text = next(d for d in drawn if d[2].startswith('Synth'))
        assert need <= w + 1, f'{text!r} needs {need} px in a {w} px box: clipped'
    finally:
        pg.close()


def test_a_deleted_live_rig_page_stops_its_readers(app):
    """Its destroyed slot was the coach panel's shutdown, a method of a child already deleted when the page announces
    it; the slot now holds the monitor and the pool only, and stops the readers too."""
    from PyQt6.QtCore import QCoreApplication, QEvent
    from vantage.ui.workspaces.rig_ws import RigPage
    st = ProjectStore(samples.template_project('sedan'))
    tag = st.variant.cameras[0].tag
    st.edit('streams', lambda p: p.streams.update({tag: 'synthetic:10'}), 'Streams')
    pg = RigPage(_ctx(st))
    pg.show()
    pg.set_mode('coach')
    pg.start()
    assert wait(app, lambda: pg.monitor.preview(tag) is not None, 60)
    mon, pool = pg.monitor, pg.coach.pool
    pg.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.2)
    assert not mon.running and pool._shutdown                                                  # noqa: SLF001
    assert wait(app, lambda: not any(s.source.running for s in mon.streams.values()), 10)
