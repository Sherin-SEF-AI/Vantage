"""Round 20, I1: the design and analysis pages' states fixed this round (controls that could not work were enabled,
labels that did not say what a figure is), in one window on the sample's data rig, freed at the end."""
from __future__ import annotations

import os
import tempfile
import time

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ.setdefault('XDG_CONFIG_HOME', tempfile.mkdtemp(prefix='vantage-test-cfg-'))

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication

from vantage.core import samples

pytestmark = [pytest.mark.gui, pytest.mark.slow]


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


@pytest.fixture(scope='module')
def win(app):
    from vantage.ui.mainwindow import MainWindow
    p = samples.tigor_sample_project()
    p.active_uid = next(v for v in p.variants if v.sensors).uid
    w = MainWindow(p, soft_3d=True)
    w.resize(1440, 900)
    w.show()
    assert wait(app, lambda: w.ctx.analysis.result is not None, 90)
    settle(app, w)
    yield w
    settle(app, w)
    w.store.undo.setClean()
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    pump(app, 0.2)


def test_optimiser_preview_and_apply_wait_for_a_candidate(app, win):
    """Preview in 3D and Apply as new variant were enabled before any search, and did nothing when pressed."""
    from vantage.core.optimiser import Optimiser, OptSettings
    win.set_page('optimiser')
    pg = win.page('optimiser')
    pump(app, 0.1)
    assert not pg.b_prev.isEnabled() and not pg.b_apply.isEnabled()
    opt = Optimiser(win.ctx.analysis.engine, win.store.project.snapshot(),
                    OptSettings(generations=2, population=8, under_tolerance=False, cell=0.2))
    opt.run()
    pg.opt = opt
    pg.finished(opt)
    pump(app, 0.1)
    assert pg.cands and pg.sel == 0 and pg.b_prev.isEnabled() and pg.b_apply.isEnabled()
    pg._clear()
    assert not pg.b_prev.isEnabled() and not pg.b_apply.isEnabled()


def test_compare_make_active_is_off_for_the_active_variant(app, win):
    win.set_page('compare')
    pg = win.page('compare')
    pump(app, 0.2)
    p = win.store.project
    pg.ref_uid = p.active_uid
    pg.refresh()
    assert not pg.b_active.isEnabled()
    pg.ref_uid = next(v.uid for v in p.variants if v.uid != p.active_uid)
    pg.refresh()
    assert pg.b_active.isEnabled()
    pg.ref_uid = p.active_uid
    pg.refresh()


def test_requirements_open_the_study_waits_for_a_selection(app, win):
    win.set_page('requirements')
    pg = win.page('requirements')
    pump(app, 0.1)
    assert pg.sel_id is None and not pg.b_open.isEnabled()


def test_designer_says_why_run_is_off(app, win):
    win.set_page('designer')
    pg = win.page('designer')
    pump(app, 0.1)
    if not any(r.get('accepted', True) for r in pg.settings.requirements):
        assert not pg.b_run.isEnabled() and 'No requirements yet' in pg.status.text()


def test_volume_says_the_height_of_its_lowest_level(app, win):
    """'Blind on the ground' was the blind area at the lowest level, the middle of the first slab (2.5 cm up), so it
    differed from the coverage analysis's blind area at the ground without saying why."""
    win.set_page('volume')
    pg = win.page('volume')
    pg.ctl.run()
    assert wait(app, lambda: pg.ctl.result is not None, 120)
    pump(app, 0.2)
    vr = pg.ctl.result
    assert pg.metric['ground'].text() == f'{vr.metrics["ground_blind_m2"]:.3f} m² at {float(vr.z[0]) * 100:.1f} cm'
