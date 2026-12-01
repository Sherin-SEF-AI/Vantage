"""Round 18's page wiring: one table (ui/pages18.py) read by the main window (PAGE_CLASSES, the actions, the menus,
PAGE_DOCKS), the assistant (its page labels, its study tables), the page guide (assistant/page_guide18.py), the study
registry (core/studies.py: each study's page) and the packaging's page list. The pages themselves are tested in
tests/test_r18_pages18.py."""
from __future__ import annotations

import importlib
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.gui
def test_pages_table_guides_and_assistant_labels():
    from vantage.assistant import page_guide as PG
    from vantage.core import studies as ST
    from vantage.ui import mainwindow as MW
    from vantage.ui.assistant import PAGES as LABELS
    from vantage.ui.icon_data import ICONS
    from vantage.ui.pages17 import PAGES as P17
    from vantage.ui.pages18 import PAGES
    keys = [p['key'] for p in PAGES]
    assert len(keys) == len(set(keys)) and not set(keys) & {p['key'] for p in P17}
    for pg in PAGES:
        assert MW.PAGE_CLASSES[pg['key']] == (pg['module'], pg['cls'])
        mod = importlib.import_module(f'vantage.ui.workspaces.{pg["module"]}')
        assert hasattr(mod, pg['cls']), pg['key']
        assert getattr(mod, pg['cls']).study_id == pg['key']
        assert pg['icon'] in ICONS and pg['menu'] == 'Analysis' and pg['tip'] and pg['text'].endswith('…'), pg
        g = PG.GUIDES[pg['key']]
        assert g.label == pg['label'] == LABELS[pg['key']] == ST.get(pg['key']).label
        assert g.module == pg['core'] and callable(importlib.import_module(f'vantage.core.{pg["core"]}').summary)
        assert ST.get(pg['key']).page == pg['key'] and ST.get(pg['key']).core == pg['core']


def test_the_assistants_study_tables_read_the_new_pages():
    from vantage.ui.assistant_controller import AssistantController
    from vantage.ui.pages18 import PAGES
    for pg in PAGES:
        assert AssistantController._STUDY_PAGES[pg['key']] == ('result', pg['core'])


@pytest.mark.gui
def test_each_page_has_its_action_in_its_menu_where_a_user_would_look():
    from PyQt6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vantage.core import samples
    from vantage.ui.mainwindow import MainWindow
    from vantage.ui.pages18 import PAGES
    w = MainWindow(samples.tigor_sample_project(), soft_3d=True)
    try:
        menus = {a.menu().title().replace('&', ''): a.menu() for a in w.menuBar().actions() if a.menu() is not None}
        for pg in PAGES:
            act = w.actions_by_id[pg['key']]
            acts = menus[pg['menu']].actions()
            assert act in acts and act.toolTip() and act.text() == pg['text'], pg['key']
            prev = w.actions_by_id[pg['after']]
            assert acts.index(act) > acts.index(prev), (pg['key'], pg['after'])
        an = menus['Analysis'].actions()
        # beside what it belongs with: the lidar page after the lidar and radar coverage, compute after the budgets
        assert an.index(w.actions_by_id['lidar_patterns']) == an.index(w.actions_by_id['sensor_coverage']) + 1
        assert an.index(w.actions_by_id['compute_links']) == an.index(w.actions_by_id['power_budget']) + 1
        assert an.index(w.actions_by_id['motion']) == an.index(w.actions_by_id['resolution']) + 1
    finally:
        w.store.undo.setClean()
        w.close()
        w.deleteLater()


def test_packaging_finds_every_round18_page():
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'packaging'))
    try:
        import release
    finally:
        sys.path.pop(0)
    from vantage.ui.pages18 import PAGES
    mods = release.page_modules(ROOT)
    assert all(f'vantage.ui.workspaces.{p["module"]}' in mods for p in PAGES)


def test_no_round18_study_is_left_without_a_page():
    from vantage.core import studies as ST
    for sid in ('resolution', 'motion', 'traffic', 'lidar_patterns', 'compute_links'):
        assert ST.get(sid).page == sid
