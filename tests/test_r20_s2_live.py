"""Round 20 · S2: the Live rig page's Stitched mode (ui/workspaces/rig_ws.py with ui/stitchview.py) and the window's
own live feed (ui/stitchview_sources.LiveFeed). Built offscreen on the template project; the bird's-eye view keeps the
tables small."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from vantage.core import samples

pytestmark = pytest.mark.gui


def _app():
    from PyQt6.QtWidgets import QApplication
    a = QApplication.instance() or QApplication([])
    from vantage.ui.theme import THEME, load_fonts
    load_fonts()
    THEME.apply(a, 'dark')
    return a


def wait(app, cond, timeout=60.0):
    t = time.time()
    while time.time() - t < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def _store(view='bev', streams=None):
    from vantage.ui.store import ProjectStore
    p = samples.template_project('sedan')
    p.analysis.stitch_views = {'window': {'shown': view, 'balance': True, 'flat': True}}
    if streams:
        cams = [c for c in p.variant.cameras if c.visible]
        p.streams = {c.tag: streams for c in cams[:2]}
    return ProjectStore(p)


def _ctx(store):
    return SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: None)


@pytest.mark.slow
def test_stitched_mode_stitches_the_pages_frames_and_greys_a_dropped_stream(monkeypatch):
    """A stand-in for the page's monitor: every camera's 'preview', one dropped, one stalled later."""
    from vantage.ui import stitchview as SVW
    from vantage.ui.workspaces import rig_ws
    app = _app()
    st = _store()
    pg = rig_ws.RigPage(_ctx(st))
    pg.resize(1440, 900)
    pg.show()
    try:
        assert [k for k, _ in rig_ws.MODES][-1] == 'stitched'
        cams = [c for c in st.variant.cameras if c.visible]
        rng = np.random.default_rng(3)
        frames = {c.tag: rng.integers(20, 230, (96, 120, 3), dtype=np.uint8) for c in cams}
        state = {'drop': set(), 'old': set()}

        def latest(keys=None, preview=False):
            assert preview                                           # the 640 px previews, never the full frames
            now = time.monotonic()
            return {t: (f, now - (9.0 if t in state['old'] else 0.0)) for t, f in frames.items()
                    if t not in state['drop']}
        monkeypatch.setattr(pg.monitor, 'latest_frames', latest)
        sv = pg.stitch
        assert not sv.isVisible() and pg.tile_host.isVisible()
        pg.set_mode('stitched')
        assert sv.isVisible() and not pg.tile_host.isVisible() and pg.stitch_box.isVisible()
        assert not pg.health_box.isVisible() and not pg.coach.isVisible()
        assert [k for k, _ in sv.sources] == ['live'] and not sv.cb_source.isVisible()
        assert wait(app, lambda: sv.lut is not None and sv.fps is not None and sv._frame_n >= 4), (sv.status_text,
                                                                                                   sv.error)
        assert sv.lut.kind == 'bev' and 'fps' in sv.figures_line.text() and sv.missing == []
        assert sv.live_timer.interval() >= 1000 // SVW.LIVE_HZ
        full = sv.image.copy()
        gone, slow = cams[0], cams[1]
        state['drop'].add(gone.tag)
        state['old'].add(slow.tag)
        n = sv._frame_n
        assert wait(app, lambda: sv._frame_n >= n + 3 and set(sv.missing) == {gone.tag, slow.tag})
        assert wait(app, lambda: gone.tag in sv.figures_line.text() and slow.tag in sv.figures_line.text())
        m = SVW.missing_mask(sv.lut, {gone.uid, slow.uid})
        assert m.any()
        assert np.abs(sv.image[m].astype(int) - SVW.GREY).mean() < np.abs(full[m].astype(int) - SVW.GREY).mean()
        # a calibration changes: the tables are built again (a job), the stream goes on
        lut = sv.lut
        st.set_cam(cams[2].uid, yaw=cams[2].yaw + 2.0)
        assert wait(app, lambda: sv.lut is not lut and not sv.is_stale() and sv.image is not None)
        # back to the tiles: the stitched view stops pulling frames
        pg.set_mode('health')
        app.processEvents()
        assert not sv.isVisible() and pg.tile_host.isVisible() and not sv.live_timer.isActive()
    finally:
        pg.stop()
        pg.shutdown()
        pg.coach.shutdown()
        pg.close()


@pytest.mark.slow
def test_stitched_mode_with_real_synthetic_streams_and_teardown():
    """Two cameras streaming the synthetic parking scene through the page's own monitor: the stitched view shows them;
    the others are named; a deleted page stops the stitch worker with the readers."""
    from PyQt6.QtCore import QCoreApplication, QEvent
    from vantage.ui.workspaces.rig_ws import RigPage
    app = _app()
    st = _store(streams='synthetic:5')
    pg = RigPage(_ctx(st))
    pg.resize(1200, 800)
    pg.show()
    pg.set_mode('stitched')
    pg.start()
    sv = pg.stitch
    with_stream = [c.tag for c in st.variant.cameras if st.project.streams.get(c.tag)]
    assert wait(app, lambda: sv.image is not None and sv.fps is not None, 120), (sv.status_text, sv.error)
    assert set(with_stream).isdisjoint(sv.missing) and sv.missing                 # the cameras with no stream
    worker, mon = sv.worker, pg.monitor
    pg.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    app.processEvents()
    assert worker._stop and not mon.running                                        # noqa: SLF001


def test_window_live_feed_reads_the_streams_and_frees_them(monkeypatch):
    """ui.stitchview_sources.LiveFeed: a monitor of its own on the project's streams, set up again when they change,
    stopped by release() (the Live rig page releases it before opening the devices itself)."""
    from vantage.core import rig_health as rh
    from vantage.ui import stitchview_sources as SRC
    made = []

    class Mon:
        def __init__(self):
            self.running, self.streams, self.configured = False, {}, 0
            made.append(self)

        def configure(self, project, cams, engine_factory=None):
            self.configured += 1
            self.streams = {c.tag: 1 for c in cams if project.streams.get(c.tag)}

        def start(self):
            self.running = True

        def stop(self, wait=True):
            self.running = False

        def poll(self):
            pass

        def latest_frames(self, keys=None, preview=False):
            return {t: (np.zeros((8, 10, 3), np.uint8), time.monotonic()) for t in self.streams}
    monkeypatch.setattr(rh, 'RigMonitor', Mon)
    st = _store(streams='synthetic')
    ctx = _ctx(st)
    feed = SRC.live_feed(ctx)
    assert SRC.live_feed(ctx) is feed
    frames, stalled = feed()
    assert len(frames) == 2 and stalled == [] and feed.running and made[0].configured == 1
    feed()
    assert made[0].configured == 1                                   # the same streams: not set up again
    tag = st.variant.cameras[2].tag
    st.edit('streams', lambda p: p.streams.update({tag: 'synthetic'}), 'Streams')
    frames, _ = feed()
    assert len(frames) == 3 and made[0].configured == 2
    SRC.release_live_feed(ctx)
    assert not feed.running
