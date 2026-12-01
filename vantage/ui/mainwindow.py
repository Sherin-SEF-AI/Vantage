"""Main window: menus, toolbar, docks, status bar, workspaces and background jobs."""
from __future__ import annotations

import logging
import importlib
import json
import math
import os
import threading
import time
import traceback

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import Qt, QSize, QTimer, pyqtSignal, QObject, QByteArray, QBuffer, QIODevice, QPoint
from PyQt6.QtGui import QAction, QActionGroup, QKeySequence, QIcon, QImage, QGuiApplication, QPixmap, QShortcut
from PyQt6.QtWidgets import (QMainWindow, QDockWidget, QToolBar, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QComboBox,
                             QLineEdit, QToolButton, QMenu, QStatusBar, QStackedWidget, QFileDialog, QMessageBox,
                             QProgressBar, QSizePolicy, QApplication, QWidgetAction, QCheckBox, QPushButton)

from ..core.project import Project, Variant, FRAME_PRESETS, MAX_CAMERAS, new_uid, Obstacle, Sensor
from ..core import samples
from . import icons, ops
from .context import AppContext, OVERLAYS, HEATMAPS, TOOLS
from .jobs import JobManager
from .stitchedview import StitchedController
from .store import ProjectStore, needs_coverage, _silencer
from .theme import THEME, mono, sans, STATUS
from .widgets import DockTitle, SegmentedControl, tool_button, label, button, hline
from .viewarea import ViewArea
from .outliner import Outliner, LibraryPanel
from .inspector import Inspector
from .bottom.panels import CameraDock, BottomPanel
from .dialogs.base import run_modal


class JobSignals(QObject):
    """The jobs that have a kind, announced by it (the tolerance page listens): what MainWindow.jobs was before the
    JobManager (ui/jobs.py), kept for the code written against it."""
    progress = pyqtSignal(str, float, str)
    done = pyqtSignal(str, object)
    failed = pyqtSignal(str, str)


JOB_LABEL_W = 420           # px: the status bar's job label, cut in the middle past this
JOB_LABEL_W_COMPACT = 200   # … in the compact layout (ui/compact.py)

# page name -> (module in ui/workspaces, class): built on first use
PAGE_CLASSES = {
    'camviews': ('camviews', 'CamViewsPage'), 'tolerance': ('tolerance_ws', 'TolerancePage'),
    'optimiser': ('optimiser_ws', 'OptimiserPage'), 'compare': ('compare_ws', 'ComparePage'),
    'photo': ('photo_ws', 'PhotoPage'), 'targets': ('targets_ws', 'TargetsPage'), 'install': ('install_ws', 'InstallPage'),
    'volume': ('volume_ws', 'VolumePage'), 'perception': ('perception_ws', 'PerceptionPage'), 'rig': ('rig_ws', 'RigPage'),
    'coverage': ('coverage_ws', 'SensorCoveragePage'), 'timing': ('timing_ws', 'TimingPage'),
    'recording': ('recording_ws', 'RecordingPage'), 'power': ('power_ws', 'PowerPage'), 'gnss': ('gnss_ws', 'GnssPage'),
    'exposure': ('exposure_ws', 'ExposurePage'), 'fleet': ('fleet_ws', 'FleetPage'),
    'brackets': ('brackets_ws', 'BracketsPage'), 'dataset': ('dataset_ws', 'DatasetPage'),
    'drivelog': ('drivelog_ws', 'DriveLogPage'), 'requirements': ('requirements_ws', 'RequirementsPage'),
    'lidar_calib': ('lidarcalib_ws', 'LidarCalibPage'), 'asbuilt': ('asbuilt_ws', 'AsBuiltPage'),
    'critical': ('critical_ws', 'CriticalPage'), 'materials': ('materials_ws', 'MaterialsPage'),
    'automation': ('automation_ws', 'AutomationPage'), 'terrain': ('terrain_ws', 'TerrainPage'),
    'harness': ('harness_ws', 'HarnessPage'), 'observability': ('observability_ws', 'ObservabilityPage'),
    'experiments': ('experiments_ws', 'ExperimentsPage'), 'sim': ('sim_ws', 'SimPage'),
    'detection': ('detection_ws', 'DetectionPage'), 'campaign': ('campaign_ws', 'CampaignPage'),
    'critical_carla': ('critical_carla_ws', 'CriticalCarlaPage'), 'clock_tree': ('clock_tree_ws', 'ClockTreePage'),
    'isp': ('isp_ws', 'IspPage'), 'thermo_vib': ('thermo_vib_ws', 'ThermoVibPage'),
    'splat': ('splat_ws', 'SplatPage'), 'online_calib': ('online_calib_ws', 'OnlineCalibPage'),
    'fleet_twin': ('fleet_twin_ws', 'FleetTwinPage'), 'perf_model': ('perf_model_ws', 'PerfModelPage'),
    'designer': ('designer_ws', 'DesignerPage'), 'robust_perception': ('robust_ws', 'RobustPage'),
    'risk_coverage': ('risk_ws', 'RiskPage'), 'rig_perception': ('rig_perception_ws', 'RigPerceptionPage'),
    'foundation': ('foundation_ws', 'FoundationPage'), 'guide': ('guide_ws', 'GuidePage'),
}
from .pages17 import PAGES as _PAGES17                     # noqa: E402  (round 17's pages, one table)
PAGE_CLASSES.update({p['key']: (p['module'], p['cls']) for p in _PAGES17})
from .pages18 import PAGES as _PAGES18                     # noqa: E402  (round 18's pages, one table)
PAGE_CLASSES.update({p['key']: (p['module'], p['cls']) for p in _PAGES18})
from .pages19 import PAGES as _PAGES19                     # noqa: E402  (round 19's pages, one table)
PAGE_CLASSES.update({p['key']: (p['module'], p['cls']) for p in _PAGES19})
NEW_MENUS17 = {'Embedded': 'Simulate'}                    # round 17's new top-level menus: the menu each follows
# pages of the window itself, not of one study (module in ui/, class): built on first use like the others, but not
# in PAGE_CLASSES (the page guide, the study registry and the packaging check walk that table for study pages)
WINDOW_PAGES = {'dashboard': ('dashboard', 'DashboardPage')}


class MainWindow(QMainWindow):
    def __init__(self, project: Project, soft_3d=False):
        super().__init__()
        self.soft_3d = soft_3d
        self._torn_down = False
        self._last_rites = []                                 # what a window deleted outright still stops (teardown)
        self.store = ProjectStore(project)
        self.ctx = AppContext(self.store)
        self.ctx.window = self
        self.ctx.stitched = StitchedController(self.ctx)      # objects in the stitched view, kept up to date
        from .assistant import AssistantController
        self.ctx.assistant = AssistantController(self.ctx)    # the chat about the design (Preferences ▸ Assistant)
        from .workspaces.automation_ws import AutomationController
        self.ctx.automation = AutomationController(self.ctx)  # Export ▸ Automation: triggers work before the page opens
        from .mcp_bridge import Bridge
        self.ctx.mcp = Bridge(self.ctx)                       # Claude over MCP works in this window (mcp_bridge.py)
        self.actions_by_id: dict[str, QAction] = {}
        self.palette_extra = []
        self._photo_cache = {}
        self.jobman = JobManager(self.store, self)            # every background job of this window (ui/jobs.py)
        self.jobman.changed.connect(self._jobs_changed)
        self.jobs = JobSignals(self)                          # … and the older per-kind announcements of them
        self._study_runner = None                             # ui.dashboard.StudyRunner, made when first asked for
        self.job_centre = None                                # ui.jobcentre.JobCentre, built when first opened
        self.tour = None                                      # ui.tour.Tour, made when first shown
        self.compact = None                                   # ui.compact.CompactLayout (after the docks and bars)
        self._maximised_state = None
        self.setWindowTitle('Vantage')
        self.setAcceptDrops(True)
        self.resize(1920, 1080)
        self.setDockNestingEnabled(True)
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.BottomDockWidgetArea)

        self._build_central()
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_statusbar()
        from .compact import CompactLayout
        self.compact = CompactLayout(self)                    # the small-screen layout (View ▸ Compact layout)
        self._sync_compact_menu()
        self._wire()
        self.set_project_meta()
        # the context and the store belong to the window and go with it, after its widgets (children are deleted in
        # the order they were given): nothing of the window ever looks at a store that is already gone
        self.ctx.setParent(self)
        self.store.setParent(self)
        # … and what is not a child of the window (the automation's command, the MCP bridge, the analysis) is
        # stopped even when the window is deleted without close() or deleteLater()
        self._last_rites += [self.ctx.automation.shutdown, self.ctx.mcp.stop, _silencer(self.ctx.analysis)]
        self.destroyed.connect(_teardown_of(self._last_rites))
        QTimer.singleShot(0, self._first_run)

    @property
    def _jobs(self) -> dict:
        """{kind: job} of the running and queued jobs that have a kind; a job reads like the dict it used to be
        (job['cancel'] is its threading.Event, job['state'] = (kind, fraction, text), job.get('title'))."""
        return self.jobman.kinds()

    # ------------------------------------------------------------------ layout
    def _build_central(self):
        self.pages = QStackedWidget()
        # pages can be squeezed; without this the stack takes the largest page minimum (hidden pages too)
        self.pages.setMinimumSize(360, 260)
        self.viewarea = ViewArea(self.ctx)
        self.pages.addWidget(self.viewarea)
        self._page_widgets = {'viewports': self.viewarea}
        self.setCentralWidget(self.pages)

    def page(self, name):
        if name in self._page_widgets:
            return self._page_widgets[name]
        if name in WINDOW_PAGES:
            mod, cls = WINDOW_PAGES[name]
            w = getattr(importlib.import_module(f'.{mod}', __package__), cls)(self.ctx)
        else:
            mod, cls = PAGE_CLASSES[name]
            w = getattr(importlib.import_module(f'.workspaces.{mod}', __package__), cls)(self.ctx)
        self.pages.addWidget(w)
        self._page_widgets[name] = w
        return w

    def page_name(self):
        cur = self.pages.currentWidget()
        for k, w in self._page_widgets.items():
            if w is cur:
                return k
        return 'viewports'

    PAGE_DOCKS = {
        'viewports': ('outliner', 'library', 'inspector', 'camview', 'bottom'),
        'camviews': ('bottom',),
        'tolerance': ('bottom',),
        'optimiser': ('bottom',),
        'compare': (),
        'photo': ('outliner', 'library', 'inspector', 'bottom'),
        'targets': ('outliner', 'library', 'inspector', 'bottom'),
        'install': (),
        'guide': (),
        'volume': (),
        'perception': (),
        'rig': (),
        'coverage': (),
        'timing': (),
        'recording': (),
        'power': (),
        'gnss': (),
        'exposure': (),
        'fleet': (),
        'brackets': (),
        'dataset': (),
        'drivelog': (),
        'requirements': (),
        'lidar_calib': (),
        'asbuilt': (),
        'critical': (),
        'materials': (),
        'automation': (),
        'terrain': (),
        'thermo_vib': (),
        'harness': (),
        'observability': (),
        'experiments': (),
        'sim': (),
        'detection': (),
        'campaign': (),
        'critical_carla': (),
        'clock_tree': (),
        'isp': (),
        'splat': (),
        'online_calib': (),
        'fleet_twin': (),
        'perf_model': (),
        'designer': (),
        'robust_perception': (),
        'risk_coverage': (),
        'rig_perception': (),
        'foundation': (),
    }

    def set_page(self, name):
        prev = self.page_name()
        if name == prev:
            return
        w = self.page(name)
        if not getattr(w, 'honest_size', False):
            # a page not yet built on ui.pagebase.PageBase: squeezed to whatever the window gives it (its layout can
            # then go below its minimum); a PageBase page scrolls instead and keeps its own size policy
            w.setMinimumSize(0, 0)
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.pages.setCurrentWidget(w)
        want = self.PAGE_DOCKS.get(name, ())
        for k, d in self.docks.items():
            if k != 'assistant':                            # the conversation stays open across pages
                d.setVisible(k in want)
        QTimer.singleShot(30, self._restore_dock_sizes)
        if name == 'targets':
            self.store.select_obj(('targets',))
            self.ctx.set_overlay('targets', True)
        if name == 'photo':
            self.store.select_obj(('photos',))
        if hasattr(w, 'activate'):
            w.activate()
        self.sync_view_buttons()

    def _dock(self, key, title, widget, area, right=''):
        d = QDockWidget(title, self)
        d.setObjectName(f'dock_{key}')
        body = QWidget()
        body.setObjectName('dockBody')
        l = QVBoxLayout(body)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(0)
        l.addWidget(widget)
        d.setWidget(body)
        tb = DockTitle(d, title, right)
        d.setTitleBarWidget(tb)
        d.title_widget = tb
        d.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable | QDockWidget.DockWidgetFeature.DockWidgetMovable |
                      QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(area, d)
        self.docks[key] = d
        return d

    def _build_docks(self):
        self.docks = {}
        self.outliner = Outliner(self.ctx)
        self.library = LibraryPanel(self.ctx)
        self.inspector = Inspector(self.ctx)
        self.camdock = CameraDock(self.ctx)
        self.bottom = BottomPanel(self.ctx)
        L, R, B = Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea, Qt.DockWidgetArea.BottomDockWidgetArea
        self._dock('outliner', 'Outliner', self.outliner, L)
        self._dock('library', 'Library', self.library, L)
        self._dock('inspector', 'Inspector', self.inspector, R, 'Camera')
        self._dock('camview', 'Camera view', self.camdock, R)
        bd = self._dock('bottom', 'Analysis', self.bottom, B)
        bd.setTitleBarWidget(QWidget())
        from .assistant import AssistantPanel
        from .terminal import SidePanel, TerminalPanel
        self.assistant_panel = AssistantPanel(self.ctx)
        self.terminal_panel = TerminalPanel(self.ctx)       # Claude Code in a shell (terminal.py)
        self.terminal_panel.attach(self.assistant_panel.recommender, self.assistant_panel)   # its calls to action
        self.side_panel = SidePanel(self.ctx, self.assistant_panel, self.terminal_panel)
        ad = self._dock('assistant', 'Assistant', self.side_panel, R)
        self.addDockWidget(R, ad, Qt.Orientation.Horizontal)  # a full-height column of its own, not under the inspector
        ad.setTitleBarWidget(QWidget())                      # the panel has its own header
        ad.setMinimumWidth(300)
        ad.visibilityChanged.connect(lambda on: on and self.side_panel.mode() == 'claude' and self.side_panel.activate())
        ad.hide()
        self.splitDockWidget(self.docks['outliner'], self.docks['library'], Qt.Orientation.Vertical)
        self.splitDockWidget(self.docks['inspector'], self.docks['camview'], Qt.Orientation.Vertical)
        self.resizeDocks([self.docks['outliner'], self.docks['inspector']], [250, 312], Qt.Orientation.Horizontal)
        self.resizeDocks([self.docks['outliner'], self.docks['library']], [560, 240], Qt.Orientation.Vertical)
        self.resizeDocks([self.docks['inspector'], self.docks['camview']], [600, 200], Qt.Orientation.Vertical)
        self.resizeDocks([bd], [210], Qt.Orientation.Vertical)
        self.inspector.titleChanged.connect(lambda t: self.docks['inspector'].title_widget.right.setText(t))
        self.camdock.titleChanged.connect(lambda t: self.docks['camview'].title_widget.right.setText(t))

    def _restore_dock_sizes(self):
        vis = [k for k in ('outliner', 'inspector') if self.docks[k].isVisible()]
        left, right = self.compact.dock_widths() if self.compact is not None else (250, 312)
        if vis:
            self.resizeDocks([self.docks[k] for k in vis], [left if k == 'outliner' else right for k in vis],
                             Qt.Orientation.Horizontal)

    def set_dock_count(self, key, text):
        d = self.docks.get(key)
        if d is not None:
            d.title_widget.right.setText(text)

    # ------------------------------------------------------------------ actions
    def act(self, aid, text, slot=None, shortcut=None, icon=None, checkable=False, category='', tip='', checked=False):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        if icon:
            a.setIcon(icons.icon(icon, 16))
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
        if slot is not None:
            if checkable:
                a.toggled.connect(slot)
            else:
                a.triggered.connect(lambda _=False, s=slot: s())
        a.setData({'id': aid, 'category': category, 'icon': icon, 'tip': tip})
        sc = f'  {QKeySequence(shortcut).toString(QKeySequence.SequenceFormat.NativeText)}' if shortcut else ''
        a.setToolTip(f'{text.replace("…", "").replace("&", "")}{sc}' + (f'\n{tip}' if tip else ''))
        self.addAction(a)
        self.actions_by_id[aid] = a
        return a

    def _step_text(self, aid, word, text):
        """Edit ▸ Undo and Redo say which step they take back or redo (a change Claude made over MCP reads
        "Undo Claude · camera F: x 3.23 → 3.26"); plain Undo and Redo when there is none. The text comes with the
        signal: the undo stack is never asked (it announces its last change while it is being destroyed)."""
        a = self.actions_by_id.get(aid)
        if a is None or self._torn_down or sip.isdeleted(a):
            return
        t = ' '.join(str(text or '').split())
        a.setText(f'{word} {t[:57] + "…" if len(t) > 58 else t}' if t else word)

    def _undo_text_changed(self, text=''):
        self._step_text('undo', 'Undo', text)

    def _redo_text_changed(self, text=''):
        self._step_text('redo', 'Redo', text)

    def _build_actions(self):
        A = self.act
        c = self.ctx
        st = self.store
        # file
        A('new', 'New project', self.new_project, 'Ctrl+N', 'plus', category='File')
        A('open', 'Open…', self.open_project, 'Ctrl+O', 'folder', category='File')
        A('save', 'Save', self.save, 'Ctrl+S', 'file', category='File')
        A('saveas', 'Save as…', self.save_as, 'Ctrl+Shift+S', category='File')
        A('open_folder', 'Open project folder…', self.open_folder, None, 'folder', category='File',
          tip='Open a project saved as a folder of text files (name.vantage.d) that git can diff and merge')
        A('to_folder', 'Convert to project folder…', self.convert_to_folder, None, category='File',
          tip='Save this project as a folder of text files (name.vantage.d) beside its file, and work on the folder')
        A('import_vehicle', 'Vehicle model…', self.import_vehicle, 'Ctrl+I', 'import', category='File ▸ Import')
        A('import_photos', 'Reference photo set…', self.load_photos, None, 'photo-spin', category='File ▸ Import')
        A('import_module', 'Camera module…', self.import_module, None, 'camera-wide', category='File ▸ Import')
        A('import_layout', 'Layout from CSV/JSON…', self.import_layout, None, 'report', category='File ▸ Import')
        A('project_settings', 'Project settings…', self.project_settings, category='File')
        A('prefs', 'Preferences…', self.preferences, 'Ctrl+,', 'gear', category='File')
        A('assistant', 'Assistant', self.toggle_assistant, 'Ctrl+J', 'sparkle', category='Window',
          tip='Ask questions about this design; changes are proposed, you apply them')
        A('terminal', 'Claude Code (terminal)', self.toggle_terminal, 'Ctrl+`', 'keyboard', category='Window',
          tip='Claude Code in a terminal in the side panel: it works on this project over MCP (changes are undo steps)')
        A('start', 'Start window…', self.show_start, category='File')
        A('quit', 'Quit', self.close, 'Ctrl+Q', category='File')
        # edit
        A('undo', 'Undo', st.undo.undo, 'Ctrl+Z', 'undo', category='Edit')
        A('redo', 'Redo', st.undo.redo, 'Ctrl+Shift+Z', 'redo', category='Edit')
        st.undo.undoTextChanged.connect(self._undo_text_changed)     # Edit ▸ Undo names the step ("Undo Claude …")
        st.undo.redoTextChanged.connect(self._redo_text_changed)
        A('duplicate', 'Duplicate', lambda: ops.duplicate_cameras(c, list(st.sel_cams)), 'Ctrl+D', 'copy', category='Edit')
        A('delete', 'Delete', self.delete_selection, 'Del', 'trash', category='Edit')
        A('mirror', 'Mirror to other side', lambda: ops.mirror_to_other_side(c, list(st.sel_cams)), 'Ctrl+M', 'mirror', category='Edit')
        A('link', 'Link / unlink L–R pair', lambda: ops.toggle_link(c, st.selected.uid) if st.selected else None, None, 'link', category='Edit')
        A('sel_all', 'All cameras', lambda: st.select_cams([x.uid for x in st.variant.cameras]), 'Ctrl+A', category='Edit ▸ Select')
        A('sel_left', 'Left side', lambda: st.select_cams([x.uid for x in st.variant.cameras if x.y > 0.05]), category='Edit ▸ Select')
        A('sel_right', 'Right side', lambda: st.select_cams([x.uid for x in st.variant.cameras if x.y < -0.05]), category='Edit ▸ Select')
        A('sel_invert', 'Invert', lambda: st.select_cams([x.uid for x in st.variant.cameras if x.uid not in st.sel_cams]), category='Edit ▸ Select')
        A('find', 'Find object…', lambda: self.command_palette('obj '), 'Ctrl+F', 'search', category='Edit')
        A('palette', 'Command palette', self.command_palette, 'Ctrl+K', 'search', category='Edit')
        # view
        A('split1', 'Single', lambda: self.set_split('single'), None, 'split-1', True, 'View ▸ Viewport layout', checked=True)
        A('split2', 'Side by side', lambda: self.set_split('side'), None, 'split-2', True, 'View ▸ Viewport layout')
        A('split4', '2×2', lambda: self.set_split('quad'), None, 'split-4', True, 'View ▸ Viewport layout')
        g = QActionGroup(self)
        for k in ('split1', 'split2', 'split4'):
            self.actions_by_id[k].toggled.disconnect()
            g.addAction(self.actions_by_id[k])
        self.actions_by_id['split1'].triggered.connect(lambda: self.set_split('single'))
        self.actions_by_id['split2'].triggered.connect(lambda: self.set_split('side'))
        self.actions_by_id['split4'].triggered.connect(lambda: self.set_split('quad'))
        A('view_persp', 'Perspective', lambda: self.set_view('persp'), None, 'cube', True, 'View ▸ Camera', tip='Orbit view of the vehicle')
        A('view_top', 'Top', lambda: self.set_view('top'), None, 'car-top', True, 'View ▸ Camera', tip='Plan view with coverage maps')
        A('view_front', 'Front', lambda: self.set_view('front'), None, 'car-front', True, 'View ▸ Camera')
        A('view_side', 'Side', lambda: self.set_view('side'), None, 'car-side', True, 'View ▸ Camera')
        A('view_rear', 'Rear', lambda: self.set_view('rear'), None, None, True, 'View ▸ Camera')
        A('view_through', 'Through selected camera', lambda: self.set_view('through'), None, 'through', True, 'View ▸ Camera',
          tip='Simulated image of the selected camera')
        g2 = QActionGroup(self)
        for k in ('view_persp', 'view_top', 'view_front', 'view_side', 'view_rear', 'view_through'):
            a = self.actions_by_id[k]
            a.toggled.disconnect()
            g2.addAction(a)
        for k, v in (('view_persp', 'persp'), ('view_top', 'top'), ('view_front', 'front'), ('view_side', 'side'),
                     ('view_rear', 'rear'), ('view_through', 'through')):
            self.actions_by_id[k].triggered.connect(lambda _=False, v=v: self.set_view(v))
        A('look_through', 'Look through', lambda: self.set_view('through'), 'Ctrl+0', 'through', category='Camera')
        A('parking', 'Parking guidelines…', self.open_parking, None, 'axle', category='Camera',
          tip='Turn the parking guidelines on and open the camera views at the steering bar: width lines, the bumper '
              'corners\' trajectories and the swept path while parking, through every camera\'s lens')
        A('camviews', 'Camera views, bird’s-eye, bowl', lambda: self.set_page('camviews'), 'Ctrl+Shift+B', 'bev', category='View')
        A('render_image', 'Render image…', self.render_image, 'Ctrl+Shift+R', 'photo-spin', category='View',
          tip='Save the active 3D view at up to 4× its size')
        A('turntable', 'Turntable video…', self.turntable, None, 'rotate', category='View',
          tip='Orbit the active 3D view once around the vehicle and save it as a video')
        A('back', 'Back to viewports', lambda: self.set_page('viewports'), category='View')
        for i, (key, text, ic, _) in enumerate(OVERLAYS):
            sc = {'frustums': 'Alt+1', 'footprints': 'Alt+2', 'camlight': 'Alt+3', 'shadows': 'Alt+0', 'occlusion': 'Alt+4',
                  'seams': 'Alt+5', 'roi': 'Alt+6', 'targets': 'Alt+7', 'dimensions': 'Alt+8', 'grid': 'Alt+9',
                  'guidelines': 'Alt+G', 'rings': 'Alt+R'}.get(key)
            A(f'ov_{key}', text, lambda on, k=key: c.set_overlay(k, on), sc, ic, True, 'View ▸ Overlays', checked=c.overlays[key])
        for key, text in HEATMAPS:
            A(f'heat_{key}', text, None, None, None, True, 'View ▸ Overlays ▸ Heatmap', checked=key == 'none')
        g3 = QActionGroup(self)
        for key, _ in HEATMAPS:
            a = self.actions_by_id[f'heat_{key}']
            g3.addAction(a)
            a.triggered.connect(lambda _=False, k=key: self.set_heatmap(k))
        for key, text in (('solid', 'Solid'), ('wire', 'Wire'), ('xray', 'X-ray'), ('photo', 'Photo-matched')):
            A(f'shade_{key}', text, None, None, None, True, 'View ▸ Shading', checked=key == 'solid')
        g4 = QActionGroup(self)
        for key in ('solid', 'wire', 'xray', 'photo'):
            a = self.actions_by_id[f'shade_{key}']
            g4.addAction(a)
            a.triggered.connect(lambda _=False, k=key: self.set_shading(k))
        A('photo_prev', 'Previous matched photo', lambda: self.photo_step(-1), '[', None, category='View ▸ Shading')
        A('photo_next', 'Next matched photo', lambda: self.photo_step(1), ']', None, category='View ▸ Shading')
        A('frame_sel', 'Frame selection', self.frame_selection, 'F', 'frame', category='View')
        A('frame_all', 'Frame all', self.frame_all, 'Home', 'maximise', category='View')
        A('units_m', 'm', lambda: self.set_units('m'), None, None, True, 'View ▸ Units', checked=True)
        A('units_mm', 'mm', lambda: self.set_units('mm'), None, None, True, 'View ▸ Units')
        g5 = QActionGroup(self)
        for k in ('units_m', 'units_mm'):
            self.actions_by_id[k].toggled.disconnect()
            g5.addAction(self.actions_by_id[k])
        self.actions_by_id['units_m'].triggered.connect(lambda: self.set_units('m'))
        self.actions_by_id['units_mm'].triggered.connect(lambda: self.set_units('mm'))
        g6 = QActionGroup(self)
        for k, v in FRAME_PRESETS.items():
            a = A(f'frame_{k}', v.replace('…', '') + ('…' if k == 'custom' else ''), None, None, None, k != 'custom', 'View ▸ Coordinate frame')
            if k != 'custom':
                g6.addAction(a)
                a.triggered.connect(lambda _=False, k=k: self.set_frame(k))
            else:
                a.triggered.connect(self.custom_frame)
        for k, t in (('dark', 'Dark'), ('light', 'Light'), ('system', 'System')):
            A(f'theme_{k}', t, None, None, None, True, 'View ▸ Theme', checked=k == self._theme_choice())
        g7 = QActionGroup(self)
        for k in ('dark', 'light', 'system'):
            a = self.actions_by_id[f'theme_{k}']
            g7.addAction(a)
            a.triggered.connect(lambda _=False, k=k: self.set_theme(k))
        A('maximise', 'Maximise viewport', self.toggle_maximise, 'Ctrl+Space', 'maximise', category='View')
        from .compact import MODE_TEXT
        g11 = QActionGroup(self)
        for k, t in MODE_TEXT.items():
            a = A(f'compact_{k}', t, None, None, None, True, 'View ▸ Compact layout',
                  tip={'auto': 'Compact when the window is smaller than 1280 × 720',
                       'on': 'The side panels as tabs, the analysis panels as a row of tabs, a shorter toolbar',
                       'off': 'The full layout at any size'}[k])
            g11.addAction(a)
            a.triggered.connect(lambda _=False, k=k: self.set_compact_mode(k))
        # tools
        g8 = QActionGroup(self)
        for key, text, ic, sc in TOOLS:
            a = A(f'tool_{key}', text, None, sc, ic, True, 'Tools', checked=key == 'select',
                  tip={'select': 'Select cameras, targets and ground points.',
                       'move': 'Drag the gizmo axes, or drag a camera along the body.',
                       'rotate': 'Drag the rings to change yaw and pitch.',
                       'place': 'Click the body to place. Alt-click places a mirrored L/R pair.',
                       'measure': 'Click two points on the body or ground.',
                       'probe': 'Click the ground to pin a pedestrian (right-click: a car or a ChArUco board): its rays '
                                'to every camera that sees it, its box in pixels, incidence, dr/dθ and the shift a '
                                '0.2° extrinsic drift makes.'}[key])
            g8.addAction(a)
            a.triggered.connect(lambda _=False, k=key: c.set_tool(k))
        # vehicle
        A('veh_replace', 'Replace model…', self.import_vehicle, None, 'import', category='Vehicle')
        A('new_hardware', 'New custom hardware…', lambda: self.new_hardware(), None, 'plus', category='Vehicle',
          tip='A camera, lens, lidar, radar, GNSS/INS, IMU or rig hardware (compute, recorder, switch, time server, '
              'DC-DC) with every figure Vantage reads')
        A('new_camera_module', 'New custom camera module…', lambda: self.new_hardware('camera_module'), None, 'lens',
          category='Camera', tip='A camera module from its datasheet: the fields Vantage reads, checked as you type')
        A('veh_align', 'Align, scale & origin…', lambda: self.import_vehicle(step=1, reuse=True), None, 'axes', category='Vehicle')
        A('veh_wheels', 'Pick wheel centres', lambda: self.import_vehicle(step=2, reuse=True), None, 'axle', category='Vehicle')
        A('veh_ground', 'Ground plane…', lambda: self.import_vehicle(step=2, reuse=True), None, 'ground', category='Vehicle')
        A('zone_allow', 'Paint allowed', lambda: self.import_vehicle(step=3, reuse=True, paint='allowed'), None, 'mount-zone', category='Vehicle ▸ Mount zones')
        A('zone_forbid', 'Paint forbidden', lambda: self.import_vehicle(step=3, reuse=True, paint='forbidden'), None, 'blind', category='Vehicle ▸ Mount zones')
        A('zone_glass', 'Auto-detect glass', self.auto_glass, None, None, category='Vehicle ▸ Mount zones')
        A('zone_clear', 'Clear', self.clear_zones, None, None, category='Vehicle ▸ Mount zones')
        A('occ_full', 'Full mesh', lambda: self.set_occluder(10 ** 7), None, None, category='Vehicle ▸ Occluder')
        A('occ_hull', 'Simplified hull', lambda: self.set_occluder(8000), None, None, category='Vehicle ▸ Occluder')
        A('occ_level', 'Simplification level…', lambda: self.store.select_obj(('vehicle',)), None, None, category='Vehicle ▸ Occluder')
        A('photo_load', 'Load spin set…', self.load_photos, None, 'photo-spin', category='Vehicle ▸ Reference photos')
        A('photo_cal', 'Calibrate…', self.calibrate_photos, None, None, category='Vehicle ▸ Reference photos')
        A('photo_pane', 'Show photo pane', lambda: self.show_photo_page(True), None, None, category='Vehicle ▸ Reference photos')
        A('spec', 'Spec check…', self.spec_check, None, 'report', category='Vehicle')
        from ..core.rig import PRESETS as RIG_PRESETS
        from .rigview import add_preset
        for k, t in RIG_PRESETS:
            A(f'rig_{k}', t, lambda _=False, k=k: add_preset(self.ctx, k), None, 'cylinder' if k == 'sensor_mast' else 'cube',
              category='Vehicle ▸ Add rig part')
        from .sensorview import add_sensor
        A('add_lidar', 'Add lidar', lambda: add_sensor(self.ctx, 'lidar'), None, 'sensor', category='Vehicle',
          tip='A lidar on the highest rig part or the roof (Ouster OS1-128 by default; pick another in the Inspector)')
        A('add_radar', 'Add radar', lambda: add_sensor(self.ctx, 'radar'), None, 'sensor', category='Vehicle',
          tip='A radar in the middle of the front bumper, facing forward')
        A('add_gnss', 'Add GNSS antenna', lambda: add_sensor(self.ctx, 'gnss'), None, 'sensor', category='Vehicle',
          tip='A GNSS antenna on the roof: the first near its rear edge, the second near its front edge for the longest '
              'heading baseline')
        A('add_imu', 'Add IMU', lambda: add_sensor(self.ctx, 'imu'), None, 'sensor', category='Vehicle',
          tip='An IMU or GNSS/INS unit on the cabin floor above the rear axle (a dual-antenna GNSS/INS by default)')
        # camera
        A('add_cam', 'Add from library…', self.add_from_library, 'Shift+A', 'plus', category='Camera')
        A('place', 'Place on surface', lambda: self.set_tool('place'), None, 'place', category='Camera')
        A('aim_ground', 'At ground point…', self.start_aim, None, 'target', category='Camera ▸ Aim')
        A('aim_normal', 'Along surface normal', lambda: [ops.aim_along_normal(c, u) for u in list(st.sel_cams)], None, None, category='Camera ▸ Aim')
        A('aim_level', 'Level roll', lambda: ops.level_roll(c, list(st.sel_cams)), None, None, category='Camera ▸ Aim')
        A('lock', 'Lock transform', lambda: ops.set_lock(c, list(st.sel_cams)), 'Ctrl+L', 'lock', category='Camera')
        A('hide', 'Hide', lambda: ops.set_visible(c, list(st.sel_cams), False), 'H', 'eye-off', category='Camera')
        A('unhide', 'Show all', lambda: ops.set_visible(c, [x.uid for x in st.variant.cameras], True), 'Alt+H', 'eye', category='Camera')
        A('isolate', 'Isolate', self.toggle_isolate, '/', 'isolate', category='Camera')
        A('assign_port', 'Assign GMSL port…', self.assign_port_dialog, None, 'cable', category='Camera')
        A('library', 'Camera library…', lambda: self.docks['library'].show(), None, 'lens', category='Camera')
        A('edit_module', 'Edit module…', lambda: self.edit_module(*(st.selected.module_id, st.selected.lens_id) if st.selected else (None, None)), None, 'sensor', category='Camera')
        A('copy_pose', 'Copy pose as JSON', self.copy_pose, 'Ctrl+Shift+C', 'copy', category='Camera')
        A('snap_surface', 'Snap to surface', lambda: ops.snap_to_surface(c, list(st.sel_cams)), None, 'snap-surface', category='Camera')
        # layout
        A('var_new', 'New variant', self.new_variant, None, 'plus', category='Layout')
        A('var_dup', 'Duplicate variant', self.duplicate_variant, None, 'copy', category='Layout')
        A('var_rename', 'Rename', lambda: self.store.select_obj(('variant',)), None, None, category='Layout')
        A('var_delete', 'Delete', self.delete_variant, None, 'trash', category='Layout')
        for n in (4, 6, 8):
            A(f'preset_{n}', f'{n} cameras', lambda n=n: self.apply_preset(n), None, 'camera-wide', category='Layout ▸ Presets')
        A('preset_6f', '6 front-heavy', lambda: self.apply_preset('6f'), None, 'camera-wide', category='Layout ▸ Presets')
        A('compare', 'Compare variants…', lambda: self.set_page('compare'), None, 'compare', category='Layout')
        A('optimise', 'Optimise placement…', lambda: self.set_page('optimiser'), None, 'optimise', category='Layout',
          tip='Evolutionary search over mounts and aim (Pareto front), then refine the result with gradients and check '
              'it with the exact engine')
        # analysis
        A('run', 'Run now', self.ctx.analysis.run_now, 'F5', 'refresh', category='Analysis')
        A('live', 'Live analysis', self.set_live, None, None, True, 'Analysis', checked=self.store.project.analysis.live)
        A('roi', 'Region of interest…', lambda: self.focus_roi(), None, 'roi', category='Analysis')
        from ..core import housings as HS
        A('housings', 'Housings block cameras', self.set_housings, None, 'occlusion', True, 'Analysis',
          tip='Sensor housings and the other cameras\' modules block each camera (ground coverage, blind area, images, '
              'camera light). Off: only the body and the rig block.',
          checked=HS.settings_of(self.store.project).enabled)
        for cm in (5, 2, 1):
            A(f'res_{cm}', f'{cm} cm', None, None, None, True, 'Analysis ▸ Ground resolution', checked=cm == 5)
        g9 = QActionGroup(self)
        for cm in (5, 2, 1):
            a = self.actions_by_id[f'res_{cm}']
            g9.addAction(a)
            a.triggered.connect(lambda _=False, cm=cm: self.set_cell(cm / 100))
        for k, t in (('ground', 'Ground only'), ('pole05', 'Vertical poles 0.5 m'), ('pole10', 'Vertical poles 1.0 m'), ('child', 'Child cylinder')):
            A(f'obs_{k}', t, None, None, None, True, 'Analysis ▸ Obstacles', checked=k == 'ground')
        g10 = QActionGroup(self)
        for k in ('ground', 'pole05', 'pole10', 'child'):
            a = self.actions_by_id[f'obs_{k}']
            g10.addAction(a)
            a.triggered.connect(lambda _=False, k=k: self.set_obstacle_mode(k))
        A('obs_add', 'Add pole', self.add_pole, None, 'pole', category='Analysis ▸ Obstacles')
        A('thresholds', 'Density thresholds…', lambda: self.focus_roi(), None, 'density', category='Analysis')
        A('tolerance', 'Tolerance study…', lambda: self.set_page('tolerance'), None, 'tolerance', category='Analysis')
        A('sensitivity', 'Sensitivity…', lambda: self.set_page('tolerance'), None, 'tolerance', category='Analysis')
        A('load_cases', 'Load cases…', self.load_cases, None, 'axle', category='Analysis',
          tip='Suspension, loads and load cases: corner drops, pitch and roll, every camera\'s move against the '
              'calibration load, and the ground figures')
        A('terrain', 'Road and body motion…', lambda: self.set_page('terrain'), None, 'ground', category='Analysis',
          tip='Put the car on a road (ramp, crest, garage ramp, speed bump, kerb, crowned road): what the cameras see on '
              'it against flat ground, how far ahead the road stays in view, when a bump or kerb is first seen and '
              'whether the body clears it; and brake dive, squat and cornering roll with each camera\'s horizon shift')
        A('thermo_vib', 'Thermal and vibration drift…', lambda: self.set_page('thermo_vib'), None, 'sun',
          category='Analysis',
          tip='How the midday sun warps the rig and the road shakes it: every camera\'s and sensor\'s drift from its '
              'calibration hour by hour, camera-lidar and stereo pairs in pixels, each mount\'s first mode against '
              'the body and wheel-hop bands, the shaking and blur on an ISO 8608 road, and a speed bump')
        A('blind_volume', 'Blind volume…', lambda: self.set_page('volume'), None, 'blind', category='Analysis',
          tip='Where around the vehicle something can stand unseen by every camera, in 3D')
        A('perception_range', 'Perception range…', lambda: self.set_page('perception'), None, 'target',
          category='Analysis', tip='How far out the rig resolves cars, pedestrians, cyclists and signs in each direction')
        A('sensor_coverage', 'Lidar and radar coverage…', lambda: self.set_page('coverage'), None, 'sensor',
          category='Analysis', tip='Where the lidars and radars reach, what they hit on the vehicle, how far they detect '
                                   'each object, and how much of each camera image they cover')
        A('sync_plan', 'Sync and timing…', lambda: self.set_page('timing'), None, 'sync', category='Analysis',
          tip='Camera trigger offsets against the lidar sweep, trigger groups, motion blur and rolling shutter at speed')
        A('clock_tree', 'Clock tree and time sync…', lambda: self.set_page('clock_tree'), None, 'sync',
          category='Analysis',
          tip='The rig\'s clock distribution from GNSS through the grandmaster, the switch and the deserializers to every '
              'sensor; PPS dropout, grandmaster loss, link asymmetry and missed FSYNC pulses as a Monte Carlo; each '
              'sensor\'s timestamp error and how far it moves lidar points in the camera images')
        A('recording_budget', 'Recording budget…', lambda: self.set_page('recording'), None, 'ecu', category='Analysis',
          tip='Data rate of every sensor, the network and storage it needs, and hours of driving per disk set')
        A('power_budget', 'Power budget…', lambda: self.set_page('power'), None, 'bolt', category='Analysis',
          tip='What every device draws, the DC-DC converter, fuses and power cables, the alternator margin and the '
              'engine-off runtime on the auxiliary battery')
        A('cable_harness', 'Cable harness…', lambda: self.set_page('harness'), None, 'cable', category='Analysis',
          tip='Every camera\'s and sensor\'s cable routed along the body to an entry point and the compute box: '
              'lengths against each link\'s limit, GNSS cable loss, power-pair drop, and the harness sheet')
        A('gnss_imu', 'GNSS and IMU…', lambda: self.set_page('gnss'), None, 'axes', category='Analysis',
          tip='The sky each GNSS antenna sees, the dual-antenna heading baseline, the INS lever arms and how well each '
              'sensor\'s pose will be known')
        A('sun_dirt', 'Sun glare and dirt…', lambda: self.set_page('exposure'), None, 'sun', category='Analysis',
          tip='When the sun shines into each camera over a campaign (by month, hour and heading), flare risk, and how '
              'exposed each lens, lidar window and radar is to dirt and spray')
        A('isp', 'Exposure metering and HDR seams…', lambda: self.set_page('isp'), None, 'seam', category='Analysis',
          tip='Auto-exposure metering masks per camera (no body, rig, housings or sky), the grid and AE rectangles for '
              'the ISP, and the exposure step across each stitch seam over the campaign, at low sun, a tunnel exit '
              'and night')
        A('mount_brackets', 'Mount brackets…', lambda: self.set_page('brackets'), None, 'bracket', category='Analysis',
          tip='A 3D-printable bracket per camera that holds it at its planned position and angles on the surface: '
              'STL, checks for the image, the walls and the lever arm')
        A('critical_targets', 'Critical targets…', lambda: self.set_page('critical'), None, 'target', category='Analysis',
          tip='Objects the rig must resolve at known places (a child in front of the bumper, a traffic light, a kerb, '
              'a lane marking): which cameras resolve them, and how far each camera\'s mount may be off before they '
              'are lost')
        A('weather', 'Weather and night…', self.open_weather, None, 'weather', category='Analysis',
          tip='Rain, fog, snow and night: how far each camera, lidar and radar still sees, every condition compared; '
              'the sample dataset renders the same condition')
        A('materials', 'Materials, glass and wipers…', lambda: self.set_page('materials'), None, 'layers',
          category='Analysis',
          tip='What each radar looks through (loss, range, multipath risk), the cameras behind glass (light, shift, '
              'dashboard glare), the windscreen wipers\' sweep, and the material of every part')
        A('sample_dataset', 'Sample dataset…', lambda: self.set_page('dataset'), None, 'dataset', category='Export',
          tip='A short synthetic drive recorded by exactly this rig (cameras, lidars, radars, GNSS, IMU), written as a '
              'nuScenes version folder and a ROS 2 bag to test ingestion, labelling tools and loaders')
        A('requirements', 'Requirements scorecard…', lambda: self.set_page('requirements'), None, 'checklist',
          category='Analysis', tip='The programme\'s requirements as pass/fail checks on the studies: one verdict, '
                                   'the evidence behind each value, and the design-review pack (PDF)')
        A('experiments', 'Experiments…', lambda: self.set_page('experiments'), None, 'filter', category='Analysis',
          tip='Vary design inputs (poses, lenses, sensor models, mount offsets, ROI, load case, weather) over a designed '
              'set of points and compute any scorecard metric at each: Sobol indices, Morris screening, main effects, '
              'response surfaces, the Pareto front and the best design (Add as variant), and Monte Carlo uncertainty')
        A('an_settings', 'Settings…', self.preferences, None, 'gear', category='Analysis')
        A('automation', 'Automation…', lambda: self.set_page('automation'), None, 'refresh', category='Export',
          tip='Regenerate the exports and run your own checks when the design changes (on save, after changes or by '
              'hand), with each run\'s output, exit code and changed files; GitHub Actions and GitLab CI templates')
        # calibrate
        A('targets', 'Target planner…', lambda: self.set_page('targets'), None, 'checker', category='Calibrate')
        for k, t in (('checkerboard', 'Checkerboard'), ('charuco', 'ChArUco'), ('aprilgrid', 'AprilGrid')):
            A(f'target_{k}', t, lambda k=k: self._add_target(k), None, 'checker', category='Calibrate ▸ Add target')
        A('target_auto', 'Auto-place targets', lambda: (self.set_page('targets'), self.inspector.pages['targets']._auto()), None, None, category='Calibrate')
        A('target_check', 'Check visibility', lambda: (self.set_page('targets'), self.inspector.pages['targets']._check()), None, None, category='Calibrate')
        A('target_export', 'Export target positions…', lambda: self.inspector.pages['targets']._export(), None, 'export', category='Calibrate')
        A('observability', 'Calibration observability…', lambda: self.set_page('observability'), None, 'checker',
          category='Calibrate', tip='How firmly the planned boards pin each camera\'s pose (1σ per axis, the weakest '
                                    'direction, what moving or adding a board gains), the lidar–camera pairs and '
                                    'radars, a Monte Carlo check, and the camera–lidar fusion density')
        A('install', 'Installation check…', lambda: self.set_page('install'), 'Ctrl+Shift+I', 'target', category='Calibrate')
        A('install_guide', 'Install guide…', lambda: self.set_page('guide'), None, 'camera-wide', category='Calibrate',
          tip='Fit the rig to a car from its live streams: ports, aim, boards, poses with their uncertainty, '
              'coverage and independent checks, stage by stage, with Claude as a coach')
        A('live_rig', 'Live rig…', lambda: self.set_page('rig'), None, 'camera-wide', category='Calibrate',
          tip='Every camera\'s stream at once: frame rate, drops, exposure, sharpness, sync and drift from the plan')
        A('calib_coach', 'Calibration coach…', lambda: (self.set_page('rig'), self.page('rig').set_mode('coach')), None,
          'target', category='Calibrate',
          tip='Guide a hand-held board in front of a live camera until its lens (or its lidar) calibration is pinned')
        A('lidar_calib', 'Lidar–camera calibration…', lambda: self.set_page('lidar_calib'), None, 'sensor',
          category='Calibrate', tip='Where a lidar sits relative to a camera, measured from a checkerboard both see at '
                                    'several poses; against the plan')
        A('drive_log', 'Drive-log check…', lambda: self.set_page('drivelog'), None, 'timeline', category='Calibrate',
          tip='Check a recorded drive (ROS 2 bag or nuScenes folder) against the plan: streams and drops, data rate, '
              'sync against the lidar sweep, and each camera\'s rotation from lidar-image edge alignment')
        A('asbuilt', 'As-built check…', lambda: self.set_page('asbuilt'), None, 'compare', category='Calibrate',
          tip='Check a recording of the real rig against the plan: each camera\'s view of the vehicle against the '
              'simulated one, the pose correction that lines them up, and whether the plan\'s coverage still holds')
        A('online_calib', 'Online self-calibration…', lambda: self.set_page('online_calib'), None, 'history',
          category='Calibrate',
          tip='Follow every camera\'s rotation relative to the lidar through a whole recorded drive, window by window, '
              'and tell a knock that stays from flex that comes and goes with speed, braking or turning; export the '
              'calibration over time (JSON, nuScenes, ROS 2 /tf)')
        A('fleet', 'Fleet…', lambda: self.set_page('fleet'), None, 'fleet', category='Calibrate',
          tip='The same rig on every vehicle: measured poses against the plan, drift over months, and the vehicles '
              'that differ from the rest of the fleet')
        A('fleet_twin', 'Fleet twin…', lambda: self.set_page('fleet_twin'), None, 'timeline', category='Calibrate',
          tip='Every vehicle\'s sensors over time: drift with its uncertainty, the date each will leave its limit, '
              'knocks, watch folders and the measured drift as tolerance inputs')
        A('lens_calib', 'Lens calibration…', self.lens_calibration, 'Ctrl+Shift+L', 'lens', category='Calibrate')
        A('pan_calib', 'Lens calibration from a pan…', self.pan_calibration, None, 'camera-wide', category='Calibrate',
          tip='A camera\'s own lens model without a board: turn it slowly at scenery 30 m or more away')
        A('calib_import', 'Import unit calibrations…', self.import_calibrations, None, 'file', category='Calibrate')
        A('calib_stitcher', 'Import lenses from a 360 stitcher…', self.import_stitcher, None, 'import',
          category='Calibrate', tip='Each image\'s lens from a Hugin (.pto) or PTGui (.pts) project as a unit '
                                    'calibration, with the stitcher\'s angles between the cameras against the plan')
        A('exp_camera_labels', 'Camera labels…', self.camera_labels, None, None, category='Export',
          tip='A label per camera (tag, lens, port, unit id, QR code) to print in place of serial numbers')
        A('calib_export', 'Export unit calibrations…', self.export_calibrations, None, 'export', category='Calibrate')
        A('calib_clear', 'Clear unit calibration', self.clear_calibration, None, None, category='Calibrate')
        # simulate
        A('carla', 'CARLA…', lambda: self.set_page('sim'), None, 'car-front', category='Simulate',
          tip='Run the planned rig in the CARLA simulator and record a nuScenes folder and a ROS 2 bag, with ground '
              'truth, faults with known answers, scenarios or an actors scene')
        A('carla_live', 'CARLA live rig…', self.open_carla_live, None, 'play', category='Simulate',
          tip='Drive the planned cameras in CARLA in real time, watch them on the Live rig page and inject faults')
        A('detection', 'Detection quality…', lambda: self.set_page('detection'), None, 'eye', category='Simulate',
          tip='How well an off-the-shelf detector finds the objects in each camera\'s images of a CARLA drive with '
              'ground truth, per camera, class and range, and rig against rig')
        A('splat', 'Log replay…', lambda: self.set_page('splat'), None, 'history', category='Simulate',
          tip='Re-render a recorded drive through a proposed rig: the street scene rebuilt as 3D Gaussians from the '
              'drive\'s lidar and images (or a 3DGS .ply), seen through each rig\'s lenses, body and lidars, and '
              'detection compared on the same moments')
        A('campaign', 'Simulation campaigns…', lambda: self.set_page('campaign'), None, 'tolerance',
          category='Simulate',
          tip='Many CARLA drives with known faults, weathers or rigs, checked by Vantage\'s own checks: what each check '
              'finds, how small, how often it cries wolf')
        A('critical_carla', 'Critical targets in CARLA…', lambda: self.set_page('critical_carla'), None, 'target',
          category='Simulate',
          tip='Stand the critical targets in CARLA as walkers, cars and props and compare what each camera sees with '
              'the critical-targets study')
        # export
        A('neural_replay', 'Neural replay…', self.open_neural_replay, None, 'sparkle', category='Simulate',
          tip='Exact-lens (3DGUT) projection, articulated pedestrians, traffic-light states and relighting for the log '
              'replay, measured against it')
        A('ego_composite', 'Composite my body into a drive…', self.composite_drive, None, 'car-side',
          category='Simulate',
          tip='Paint the project\'s own body, rig and housings into a recorded CARLA drive (images, lidar, ground '
              'truth) in place of CARLA\'s car, then run the as-built check and the drift indicator on the copy')
        A('export', 'Export…', self.export_dialog, 'Ctrl+E', 'export', category='Export')
        for fid, text in (('mount_sheet_pdf', 'Mount sheet (PDF)'), ('report_html', 'Report (HTML)'), ('report_pdf', 'Report (PDF)'),
                          ('extrinsics_json', 'JSON'), ('extrinsics_yaml', 'YAML'), ('extrinsics_csv', 'CSV'),
                          ('opencv_yaml', 'OpenCV calibration YAML'), ('ros2', 'ROS 2 URDF + static TF'), ('jetson', 'Jetson camera config'),
                          ('img_viewport', 'Viewport'), ('img_bev', 'Bird’s-eye'), ('img_cams', 'All camera views'),
                          ('dxf', 'DXF'), ('step', 'STEP')):
            cat = 'Export ▸ Extrinsics' if fid.startswith('extrinsics') else 'Export ▸ Images' if fid.startswith('img') else \
                'Export ▸ Mount points' if fid in ('dxf', 'step') else 'Export'
            A(f'exp_{fid}', text, lambda f=fid: self.export_dialog(preselect=f), None, None, category=cat)
        # research and AV-stack exports, the scene to Rerun / Foxglove, rig comparison
        from ..core import exporters as EXF
        for f in EXF.FORMATS:
            if f.group in ('Research', 'AV stack'):
                A(f'exp_{f.id}', f'{f.label}…', lambda fid=f.id: self.export_dialog(preselect=fid), None, None,
                  category=f'Export ▸ {f.group}')
        A('stream_foxglove', 'Save the scene for Foxglove (MCAP)…', self.stream_foxglove, None, None,
          category='Export ▸ Stream to Rerun / Foxglove',
          tip='Frustums, footprints, lidar rings, radar fields, the blind volume, ego masks and the TF tree as one '
              'MCAP file to open in Foxglove')
        A('stream_foxglove_live', 'Live Foxglove server', self.stream_foxglove_live, None, None,
          category='Export ▸ Stream to Rerun / Foxglove', tip='Needs the foxglove-sdk package (pip install foxglove-sdk)')
        A('stream_rerun', 'Send to Rerun', self.stream_rerun, None, None, category='Export ▸ Stream to Rerun / Foxglove',
          tip='Needs the rerun-sdk package (pip install rerun-sdk): opens the Rerun viewer with the scene')
        A('compare_rigs', 'Compare rigs…', self.compare_rigs, None, None, category='Analysis',
          tip='Cross-rig domain gap between two variants, a reference rig or a nuScenes/KITTI calibration folder')
        A('perf_model', 'Learned detection model…', lambda: self.set_page('perf_model'), None, 'sparkle',
          category='Analysis',
          tip='Predict each rig\'s detection per class and region from its geometry, with checked uncertainty, and '
              'pick which rigs to simulate for real')
        A('designer', 'Design agent…', lambda: self.set_page('designer'), None, 'optimise', category='Analysis',
          tip='Requirements in (typed or read from documents), a Pareto set of complete rigs out, each explained and '
              'critiqued; nothing changes until you create one')
        A('risk_coverage', 'Risk-weighted coverage…', lambda: self.set_page('risk_coverage'), None, 'critical',
          category='Analysis',
          tip='Coverage weighted by where hazards appear before a crash (NHTSA pre-crash scenarios, Euro NCAP tests)')
        A('rig_perception', 'Rig perception…', lambda: self.set_page('rig_perception'), None, 'bev',
          category='Simulate',
          tip='3D detection of each class in each region around the car, per rig, on the same CARLA scenes; rig against '
              'rig with paired intervals; drive a perception scene set')
        A('foundation', 'Foundation models…', lambda: self.set_page('foundation'), None, 'sparkle',
          category='Simulate',
          tip='How far a modern detector finds each class with each camera, and how far monocular depth is usable, '
              'measured on CARLA frames beside the geometric range')
        A('robust_perception', 'Robust perception…', lambda: self.set_page('robust_perception'), None, 'tolerance',
          category='Simulate',
          tip='Tolerances (mounting, thermal, vibration, calibration) carried to detection: recall, BEV error and '
              'ghosts per region with the band over builds')
        # window
        A('ws_placement', 'Placement', lambda: self.workspace('placement'), None, None, category='Window ▸ Workspaces')
        A('ws_analysis', 'Analysis', lambda: self.workspace('analysis'), None, None, category='Window ▸ Workspaces')
        A('ws_review', 'Review', lambda: self.workspace('review'), None, None, category='Window ▸ Workspaces')
        A('ws_save', 'Save current…', self.save_workspace, None, None, category='Window ▸ Workspaces')
        A('ws_reset', 'Reset layout', lambda: self.workspace('placement'), None, None, category='Window')
        A('copilot_plans', 'Copilot plans…', self.show_copilot_plans, None, None, category='Window')
        A('dashboard', 'Studies…', self.show_dashboard, 'Ctrl+Shift+D', 'checklist', category='Window',
          tip='Every study and whether its result is of the design as it is now: what is out of date, what needs '
              'you, and Run for the rest')
        A('job_centre', 'Jobs', self.toggle_job_centre, 'Ctrl+Shift+J', 'history', category='Window',
          tip='Running, queued and recent background jobs: progress, Cancel, and a failed job\'s error')
        # help
        A('shortcuts', 'Keyboard shortcuts', self.shortcuts, '?', 'keyboard', category='Help')
        A('help_frames', 'Coordinate frames', lambda: self.help_topic('frames'), None, 'axes', category='Help')
        A('help_lens', 'Lens projection models', lambda: self.help_topic('lens'), None, 'lens', category='Help')
        A('validate_models', 'Validate the models…', self.validate_models, None, 'checklist', category='Help',
          tip='Check every model against independent references (closed forms, OpenCV, ITU-R tables, published '
              'examples, exact ray casting, Monte Carlo) and open the report')
        A('tour', 'Show the tour', self.start_tour, None, 'play', category='Help',
          tip='Six steps round the window: the pages, Run and the out-of-date mark, Issues, Studies, the assistant '
              'and the exports')
        A('about', 'About Vantage', self.about, None, 'app', category='Help')
        for pg in _PAGES17 + _PAGES18 + _PAGES19:          # round 17-19's pages (ui/pages17.py … pages19.py)
            A(pg['key'], pg['text'], lambda k=pg['key']: self.set_page(k), None, pg.get('icon'),
              category=pg['menu'], tip=pg.get('tip', ''))

    def _build_menus(self):
        mb = self.menuBar()
        a = self.actions_by_id

        def menu(title):
            return mb.addMenu(title)

        def sub(parent, title, ids):
            m = parent.addMenu(title)
            for i in ids:
                if i == '-':
                    m.addSeparator()
                else:
                    m.addAction(a[i])
            return m
        f = menu('File')
        f.addActions([a['new']])
        self.tpl_menu = f.addMenu('New from template')
        from ..core import vehicles as VL
        self.tpl_menu.addAction('Tata Tigor EV (photo-measured)', lambda: self.new_from_template('tigor'))
        self.tpl_menu.addSeparator()
        for lv in VL.library():                    # the vehicle library: stated dimensions on the family's body
            self.tpl_menu.addAction(f'{lv.title} · {lv.generation}', lambda k=lv.id: self.new_from_template(k))
        from ..core import reference_rigs as RR
        rm = self.tpl_menu.addMenu('Reference rigs (published AV sensor layouts)')
        for rig in RR.library():
            act = rm.addAction(f'{rig.company} · {rig.name}', lambda k=rig.id: self.new_from_template(f'ref:{k}'))
            counts = ', '.join(f'{v} {k}' for k, v in (rig.counts or {}).items() if v)
            act.setToolTip(f'{counts or "counts not published"} · layout: {rig.layout}'
                           + ('' if rig.placed else ' (no published positions: not placed)'))
            act.setEnabled(bool(rig.placed))
        rm.setToolTipsVisible(True)
        f.addActions([a['open'], a['open_folder']])
        self.recent_menu = f.addMenu('Open recent')
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        f.addSeparator()
        f.addActions([a['save'], a['saveas'], a['to_folder']])
        f.addSeparator()
        sub(f, 'Import', ['import_vehicle', 'import_photos', 'import_module', 'import_layout'])
        sub(f, 'Export', ['export', '-', 'exp_mount_sheet_pdf', 'exp_report_html', 'exp_extrinsics_json', 'exp_ros2'])
        f.addSeparator()
        f.addActions([a['project_settings'], a['prefs'], a['start']])
        f.addSeparator()
        f.addAction(a['quit'])
        e = menu('Edit')
        e.addActions([a['undo'], a['redo']])
        e.addSeparator()
        e.addActions([a['duplicate'], a['delete']])
        e.addSeparator()
        e.addActions([a['mirror'], a['link']])
        sub(e, 'Select', ['sel_all', 'sel_left', 'sel_right', 'sel_invert'])
        e.addSeparator()
        e.addActions([a['find'], a['palette']])
        v = menu('View')
        sub(v, 'Viewport layout', ['split1', 'split2', 'split4'])
        sub(v, 'Camera', ['view_persp', 'view_top', 'view_front', 'view_side', 'view_rear', 'view_through'])
        sub(v, 'Shading', ['shade_solid', 'shade_wire', 'shade_xray', 'shade_photo', '-', 'photo_prev', 'photo_next'])
        ov = v.addMenu('Overlays')
        for key, _, _, _ in OVERLAYS[:2]:
            ov.addAction(a[f'ov_{key}'])
        hm = ov.addMenu('Heatmap')
        for key, _ in HEATMAPS:
            hm.addAction(a[f'heat_{key}'])
        for key, _, _, _ in OVERLAYS[2:]:
            ov.addAction(a[f'ov_{key}'])
        v.addSeparator()
        v.addActions([a['camviews'], a['back']])
        v.addSeparator()
        v.addActions([a['render_image'], a['turntable']])
        v.addSeparator()
        v.addActions([a['frame_sel'], a['frame_all']])
        v.addSeparator()
        sub(v, 'Units', ['units_m', 'units_mm'])
        sub(v, 'Coordinate frame', [f'frame_{k}' for k in FRAME_PRESETS])
        sub(v, 'Theme', ['theme_dark', 'theme_light', 'theme_system'])
        sub(v, 'Compact layout', ['compact_auto', 'compact_on', 'compact_off'])
        v.addSeparator()
        v.addAction(a['maximise'])
        ve = menu('Vehicle')
        ve.addActions([a['veh_replace'], a['veh_align'], a['veh_wheels'], a['veh_ground'], a['new_hardware']])
        sub(ve, 'Mount zones', ['zone_allow', 'zone_forbid', 'zone_glass', 'zone_clear'])
        sub(ve, 'Occluder', ['occ_full', 'occ_hull', 'occ_level'])
        sub(ve, 'Reference photos', ['photo_load', 'photo_cal', 'photo_pane'])
        sub(ve, 'Add rig part', ['rig_roof_rack', 'rig_sensor_mast', 'rig_enclosure', 'rig_bar'])
        from ..core.sensors import KINDS as SENSOR_KINDS, KIND_NOUN
        for kind in SENSOR_KINDS:
            sm = ve.addMenu(f'Add {KIND_NOUN[kind]}')
            sm.setIcon(icons.icon('sensor'))
            sm.aboutToShow.connect(lambda sm=sm, kind=kind: self._fill_sensor_menu(sm, kind))
        ve.addSeparator()
        ve.addAction(a['spec'])
        ca = menu('Camera')
        ca.addActions([a['add_cam'], a['place'], a['new_camera_module']])
        self.mod_menu = ca.addMenu('Change module')
        self.lens_menu = ca.addMenu('Change lens')
        self.mod_menu.aboutToShow.connect(lambda: self._fill_lens_menu(self.mod_menu, True))
        self.lens_menu.aboutToShow.connect(lambda: self._fill_lens_menu(self.lens_menu, False))
        sub(ca, 'Aim', ['aim_ground', 'aim_normal', 'aim_level'])
        ca.addAction(a['parking'])
        ca.addSeparator()
        ca.addActions([a['lock'], a['hide'], a['unhide'], a['isolate'], a['snap_surface'], a['assign_port']])
        ca.addSeparator()
        ca.addActions([a['library'], a['edit_module'], a['copy_pose']])
        la = menu('Layout')
        la.addActions([a['var_new'], a['var_dup'], a['var_rename'], a['var_delete']])
        self.var_menu = la.addMenu('Switch to')
        self.var_menu.aboutToShow.connect(self._fill_variants)
        sub(la, 'Presets', ['preset_4', 'preset_6', 'preset_6f', 'preset_8'])
        la.addSeparator()
        la.addActions([a['compare'], a['optimise']])
        an = menu('Analysis')
        an.addActions([a['run'], a['live'], a['housings']])
        an.addSeparator()
        an.addAction(a['dashboard'])
        an.addSeparator()
        an.addAction(a['roi'])
        sub(an, 'Ground resolution', ['res_5', 'res_2', 'res_1'])
        sub(an, 'Obstacles', ['obs_ground', 'obs_pole05', 'obs_pole10', 'obs_child', '-', 'obs_add'])
        an.addSeparator()
        an.addActions([a['thresholds'], a['tolerance'], a['sensitivity'], a['load_cases'], a['terrain'],
                       a['thermo_vib'], a['blind_volume'], a['perception_range'], a['weather'], a['critical_targets']])
        an.addSeparator()
        an.addActions([a['sensor_coverage'], a['sync_plan'], a['clock_tree'], a['recording_budget'],
                       a['power_budget'], a['cable_harness'], a['gnss_imu'], a['sun_dirt'], a['isp'],
                       a['materials'], a['mount_brackets']])
        an.addSeparator()
        an.addActions([a['requirements'], a['experiments'], a['compare_rigs'], a['risk_coverage']])
        an.addSeparator()
        an.addActions([a['designer'], a['perf_model']])
        an.addSeparator()
        an.addAction(a['an_settings'])
        cb = menu('Calibrate')
        cb.addAction(a['targets'])
        sub(cb, 'Add target', ['target_checkerboard', 'target_charuco', 'target_aprilgrid'])
        cb.addActions([a['target_auto'], a['target_check'], a['target_export'], a['observability']])
        cb.addSeparator()
        cb.addActions([a['lens_calib'], a['pan_calib'], a['calib_import'], a['calib_stitcher'], a['calib_export'],
                       a['calib_clear']])
        cb.addSeparator()
        cb.addActions([a['install_guide'], a['install'], a['lidar_calib'], a['live_rig'], a['calib_coach'], a['drive_log'], a['asbuilt'],
                       a['online_calib'], a['fleet'], a['fleet_twin']])
        si = menu('Simulate')
        si.addActions([a['carla'], a['carla_live']])
        si.addSeparator()
        si.addActions([a['detection'], a['splat'], a['neural_replay'], a['campaign'], a['critical_carla'],
                       a['ego_composite']])
        si.addSeparator()
        si.addActions([a['rig_perception'], a['foundation'], a['robust_perception']])
        ex = menu('Export')
        ex.addAction(a['export'])
        ex.addSeparator()
        ex.addActions([a['exp_mount_sheet_pdf'], a['exp_report_html'], a['exp_report_pdf'], a['exp_camera_labels']])
        sub(ex, 'Extrinsics', ['exp_extrinsics_json', 'exp_extrinsics_yaml', 'exp_extrinsics_csv'])
        ex.addActions([a['exp_opencv_yaml'], a['exp_ros2'], a['exp_jetson']])
        sub(ex, 'Images', ['exp_img_viewport', 'exp_img_bev', 'exp_img_cams'])
        sub(ex, 'Mount points', ['exp_dxf', 'exp_step'])
        from ..core import exporters as EXF
        sub(ex, 'Research', [f'exp_{f.id}' for f in EXF.FORMATS if f.group == 'Research'])
        sub(ex, 'AV research stack', [f'exp_{f.id}' for f in EXF.FORMATS if f.group == 'AV stack'])
        sub(ex, 'Stream to Rerun / Foxglove', ['stream_foxglove', 'stream_foxglove_live', 'stream_rerun'])
        ex.addSeparator()
        ex.addAction(a['sample_dataset'])
        ex.addSeparator()
        ex.addAction(a['automation'])
        w = menu('Window')
        self.win_menu = w
        w.aboutToShow.connect(self._fill_window_menu)
        h = menu('Help')
        h.addActions([a['tour'], a['shortcuts'], a['help_frames'], a['help_lens']])
        h.addSeparator()
        h.addAction(a['validate_models'])
        h.addSeparator()
        h.addAction(a['about'])
        menus = {act.menu().title().replace('&', ''): act.menu() for act in mb.actions() if act.menu() is not None}
        for title in dict.fromkeys(pg['menu'] for pg in _PAGES17):     # round 17's pages, at the end of their menus
            m = menus.get(title)
            if m is None and title in NEW_MENUS17:           # a menu of its own (Embedded), after the one it follows
                after = menus.get(NEW_MENUS17[title])
                nxt = mb.actions()[mb.actions().index(after.menuAction()) + 1] if after is not None else None
                m = QMenu(title, mb)
                if nxt is not None:
                    mb.insertMenu(nxt, m)
                else:
                    mb.addMenu(m)
                menus[title] = m
            if m is not None:
                acts = [a[pg['key']] for pg in _PAGES17 if pg['menu'] == title]
                if a['quit'] in m.actions():             # File: before the separator above Quit
                    i = m.actions().index(a['quit'])
                    m.insertActions(m.actions()[i - 1], acts)   # … Start window, ─, Lab…, ─, Quit
                    m.insertSeparator(acts[0])
                else:
                    m.addSeparator()
                    m.addActions(acts)
        for pg in _PAGES18 + _PAGES19:                     # round 18's and 19's pages: each after its action
            m, act = menus.get(pg['menu']), a[pg['key']]
            if m is None:
                continue
            acts = m.actions()
            prev = a.get(pg.get('after'))
            nxt = acts[acts.index(prev) + 1] if prev in acts and acts.index(prev) + 1 < len(acts) else None
            if nxt is not None:
                m.insertAction(nxt, act)
            else:
                m.addAction(act)
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 10, 0)
        cl.setSpacing(8)
        self.file_label = QLabel('')
        self.file_label.setFont(mono(11))
        self.file_label.setProperty('ink2', True)
        self.saved_label = QLabel('')
        self.saved_label.setFont(mono(11))
        self.saved_label.setProperty('muted', True)
        cl.addWidget(self.file_label)
        cl.addWidget(self.saved_label)
        mb.setCornerWidget(corner, Qt.Corner.TopRightCorner)

    def _build_toolbar(self):
        tb = QToolBar('Tools')
        tb.setObjectName('toolbar')
        tb.setIconSize(QSize(16, 16))
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        tb.setFixedHeight(32)
        a = self.actions_by_id
        for k, *_ in TOOLS:
            tb.addAction(a[f'tool_{k}'])
        tb.addSeparator()
        for k in ('view_persp', 'view_top', 'view_side', 'view_through'):
            tb.addAction(a[k])
        tb.addSeparator()
        # ego motion: the footprints and lidar rings where they are sampled at this speed and yaw rate
        from PyQt6.QtWidgets import QDoubleSpinBox
        self.motion_speed, self.motion_yaw = QDoubleSpinBox(), QDoubleSpinBox()
        for w_, lo, hi, step, suf, tip in ((self.motion_speed, 0.0, 60.0, 1.0, ' m/s', 'Ego speed: the 3D view warps '
                                            'each camera footprint and lidar ring to where it is sampled (trigger '
                                            'time, rolling shutter, sweep). 0 = parked'),
                                           (self.motion_yaw, -45.0, 45.0, 1.0, ' °/s', 'Ego yaw rate (left positive) '
                                            'for the warped footprints')):
            w_.setRange(lo, hi)
            w_.setSingleStep(step)
            w_.setDecimals(1)
            w_.setSuffix(suf)
            w_.setToolTip(tip)
            w_.setFixedWidth(84)
            w_.setKeyboardTracking(False)
            tb.addWidget(w_)
        self.motion_speed.valueChanged.connect(lambda v: self.ctx.set_motion(speed_mps=v))
        self.motion_yaw.valueChanged.connect(lambda v: self.ctx.set_motion(yaw_rate_dps=v))
        tb.addSeparator()
        # shading menu button
        sb = QToolButton()
        sb.setIcon(icons.icon('shading', 16))
        sb.setToolTip('Shading\nSolid, wire, X-ray or photo-matched')
        sb.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        sm = QMenu(sb)
        for k in ('solid', 'wire', 'xray', 'photo'):
            sm.addAction(a[f'shade_{k}'])
        sb.setMenu(sm)
        sb.setFixedWidth(36)
        tb.addWidget(sb)
        ob = QToolButton()
        ob.setIcon(icons.icon('layers', 16))
        ob.setToolTip('Overlays\nFrustums, footprints, heatmap, seams, ROI…')
        ob.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        om = QMenu(ob)
        wa = QWidgetAction(om)
        wa.setDefaultWidget(self._overlay_popover())
        om.addAction(wa)
        ob.setMenu(om)
        ob.setFixedWidth(36)
        self.overlay_button = ob
        tb.addWidget(ob)
        tb.addSeparator()
        for k in ('split1', 'split2', 'split4'):
            tb.addAction(a[k])
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        # variant combo
        vw = QWidget()
        vl = QHBoxLayout(vw)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)
        self.variant_combo = QComboBox()
        self.variant_combo.setFixedWidth(160)
        self.variant_combo.setToolTip('Layout variant')
        self.variant_combo.activated.connect(self._variant_chosen)
        vl.addWidget(self.variant_combo)
        tb.addWidget(vw)
        tb.addWidget(QLabel('  '))
        # analysis state
        self.state_btn = QToolButton()
        self.state_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.state_btn.setFont(sans(12))
        self.state_btn.setToolTip('Analysis state\nClick to run now (F5). Right-click for settings.')
        self.state_btn.clicked.connect(self.ctx.analysis.run_now)
        self.state_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.state_btn.customContextMenuRequested.connect(lambda pos: self._state_menu(pos))
        self.state_btn.setProperty('text-button', True)
        tb.addWidget(self.state_btn)
        tb.addWidget(QLabel(' '))
        tb.addAction(self.actions_by_id['assistant'])
        tb.addWidget(QLabel(' '))
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search')
        self.search.setFixedWidth(180)
        self.search.addAction(icons.icon('search', 12), QLineEdit.ActionPosition.LeadingPosition)
        hint = QAction('Ctrl K', self.search)
        self.search.setToolTip('Command palette  Ctrl+K')
        self.search.installEventFilter(self)
        self._search_action = tb.addWidget(self.search)     # (the compact layout hides it: Ctrl+K stays)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self.toolbar = tb
        # 2 px progress line under the toolbar
        self.progress_line = QProgressBar(self)
        self.progress_line.setTextVisible(False)
        self.progress_line.setRange(0, 1000)
        self.progress_line.hide()

    def _overlay_popover(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(300)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)
        lay.addWidget(label('Heatmap · one at a time', muted=True, small=True))
        self.heat_seg = SegmentedControl(HEATMAPS, self.ctx.heatmap)
        self.heat_seg.changed.connect(self.set_heatmap)
        lay.addWidget(self.heat_seg)
        lay.addSpacing(4)
        self.ov_checks = {}
        for key, text, ic, _ in OVERLAYS:
            row = QHBoxLayout()
            cb = QCheckBox(text)
            cb.setChecked(self.ctx.overlays[key])
            cb.toggled.connect(lambda on, k=key: self.actions_by_id[f'ov_{k}'].setChecked(on))
            il = QLabel()
            il.setPixmap(icons.pixmap(ic, THEME.tok['ink2'], 12))
            sc = QLabel(self.actions_by_id[f'ov_{key}'].shortcut().toString())
            sc.setFont(mono(11))
            sc.setProperty('muted', True)
            row.addWidget(cb)
            row.addStretch(1)
            row.addWidget(sc)
            lay.addLayout(row)
            self.ov_checks[key] = cb
        return w

    def _build_statusbar(self):
        sb = QStatusBar()
        sb.setSizeGripEnabled(False)
        self.setStatusBar(sb)
        self.frame_btn = QToolButton()
        self.frame_btn.setIcon(icons.icon('axes', 12))
        self.frame_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.frame_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        fm = QMenu(self.frame_btn)
        for k in FRAME_PRESETS:
            fm.addAction(self.actions_by_id[f'frame_{k}'])
        fm.addSeparator()
        fm.addAction(self.actions_by_id['units_m'])
        fm.addAction(self.actions_by_id['units_mm'])
        self.frame_btn.setMenu(fm)
        self.coord_label = QLabel('')
        self.coord_label.setFont(mono(11))
        self.coord_label.setMinimumWidth(200)
        self.snap_btn = QToolButton()
        self.snap_btn.setIcon(icons.icon('snap-surface', 12))
        self.snap_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.snap_btn.setToolTip('Snapping while dragging cameras: surface → grid 0.05 m → off')
        self.snap_btn.clicked.connect(self._cycle_snap)
        self.sel_label = QLabel('')
        for w in (self.frame_btn, self.coord_label, self.snap_btn, self.sel_label):
            sb.addPermanentWidget(w) if False else sb.addWidget(w)
            sep = QLabel()
            sep.setFixedSize(1, 14)
            sep.setStyleSheet(f'background: {THEME.tok["hair"]};')
            sb.addWidget(sep)
        self.job_label = QLabel('')
        self.job_label.setMaximumWidth(JOB_LABEL_W + 8)
        self.job_label.setCursor(Qt.CursorShape.PointingHandCursor)      # a click opens the job centre
        self.job_label.installEventFilter(self)
        self.job_bar = QProgressBar()
        self.job_bar.setProperty('inline', True)
        self.job_bar.setFixedWidth(120)
        self.job_bar.setTextVisible(False)
        self.job_bar.setRange(0, 1000)
        self.job_pct = QLabel('')
        self.job_pct.setFont(mono(11))
        self.job_cancel = tool_button('close', 'Cancel', size=16, icon_size=12)
        self.job_cancel.clicked.connect(self.cancel_jobs)
        for w in (self.job_label, self.job_bar, self.job_pct, self.job_cancel):
            sb.addPermanentWidget(w)
            w.hide()
        self.time_label = QLabel('')
        self.time_label.setFont(mono(11))
        sb.addPermanentWidget(self.time_label)
        # the study dashboard and the job centre, one click away on every page
        self.studies_btn = QToolButton()
        self.studies_btn.setText('Studies')
        self.studies_btn.setIcon(icons.icon('checklist', 12))
        self.studies_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.studies_btn.setToolTip('Studies\nWhat is out of date, what needs you, and Run for the rest  Ctrl+Shift+D')
        self.studies_btn.clicked.connect(self.show_dashboard)
        self.jobs_btn = QToolButton()
        self.jobs_btn.setText('Jobs')
        self.jobs_btn.setIcon(icons.icon('history', 12))
        self.jobs_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.jobs_btn.setToolTip('Jobs\nRunning, queued and recent background jobs  Ctrl+Shift+J')
        self.jobs_btn.clicked.connect(self.toggle_job_centre)
        sb.addPermanentWidget(self.studies_btn)
        sb.addPermanentWidget(self.jobs_btn)
        self._studies_timer = QTimer(self)              # the Studies button's count, a moment after the last change
        self._studies_timer.setSingleShot(True)
        self._studies_timer.setInterval(800)
        self._studies_timer.timeout.connect(self._count_studies)
        self.msg_label = QLabel('')
        sb.insertWidget(0, self.msg_label)
        self.msg_label.hide()
        self._msg_timer = QTimer(self)
        self._msg_timer.setSingleShot(True)
        self._msg_timer.timeout.connect(self.msg_label.hide)
        self._job_timer = QTimer(self)                  # while jobs run: a quiet one is listed once it has lasted
        self._job_timer.setInterval(500)
        self._job_timer.timeout.connect(self._jobs_changed)

    def open_parking(self):
        """Camera ▸ Parking guidelines…: the overlay on (View ▸ Overlays, Alt+G) and the camera views open with the
        steering slider focused."""
        if not self.ctx.overlays.get('guidelines'):
            self.ctx.set_overlay('guidelines', True)
        self.set_page('camviews')
        bar = getattr(self.page('camviews'), 'guide_bar', None)
        if bar is not None:
            bar.slider.setFocus()

    def open_weather(self):
        """Analysis ▸ Weather and night…: the perception range page with its weather comparison and the condition
        picker focused."""
        self.set_page('perception')
        pg = self.page('perception')
        pg.wtabs.setCurrentIndex(0)
        pg.cond.setFocus()

    def _wire(self):
        # bound slots only: each is disconnected when the window is deleted (a lambda would keep firing into it).
        # The analysis is asked for by _on_changed alone: every step of the undo stack (a new edit, undo, redo, a
        # jump in the history) announces the sections it changed, so the stack's index is not listened to
        st = self.store
        c = self.ctx
        st.changed.connect(self._on_changed)
        st.project_replaced.connect(self._on_project_replaced)
        st.selection_changed.connect(self._on_selection)
        st.dirty_changed.connect(self._on_dirty)
        c.analysis.started.connect(self._on_analysis_started)
        c.analysis.finished.connect(self._on_analysis_done)
        c.analysis.stale_changed.connect(self._on_analysis_stale)
        c.analysis.failed.connect(self._on_analysis_failed)
        c.cursor_world.connect(self._cursor)
        c.message.connect(self.msg)
        c.tool_changed.connect(self._sync_tool)
        c.overlays_changed.connect(self._sync_overlay_ui)
        THEME.changed.connect(self._theme_changed)      # a bound slot: disconnected when the widget goes

    def _theme_changed(self, *_):
        self._retheme()

    def _on_dirty(self, *_):
        self.set_project_meta()

    def _on_analysis_stale(self, *_):
        self._update_state()

    def _on_analysis_failed(self, m):
        self.msg(f'Analysis failed: {m.splitlines()[0]}', 8000)
        print(m)

    def _first_run(self):
        self._fill_variant_combo()
        self.sync_view_buttons()
        self.ctx.analysis.request(force=True)
        self._update_state()
        self._on_selection()
        self.viewarea.frame_all()
        from .mcp_bridge import enabled
        if enabled(self.ctx.settings):
            self.ctx.mcp.start()
        self.set_project_meta()
        self._cycle_snap(init=True)

    # ------------------------------------------------------------------ events
    def eventFilter(self, obj, e):
        from PyQt6.QtCore import QEvent
        if obj is self.search and e.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn):
            QTimer.singleShot(0, lambda: (self.search.clearFocus(), self.command_palette()))
            return True
        if obj is getattr(self, 'job_label', None) and e.type() == QEvent.Type.MouseButtonRelease:
            self.show_job_centre()
            return True
        return super().eventFilter(obj, e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_progress()
        if self.job_centre is not None and self.job_centre.isVisible():
            self.job_centre.place()
        if self.compact is not None:
            self.compact.later()                    # the compact layout follows the window's size (when automatic)

    def dragEnterEvent(self, e):
        from ..core.loaders import SUPPORTED_EXTS
        if e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(SUPPORTED_EXTS + ('.vantage',))
                                          for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        from ..core.loaders import SUPPORTED_EXTS
        for u in e.mimeData().urls():
            path = u.toLocalFile()
            if path.lower().endswith('.vantage'):
                self.open_project(path)
                return
            if path.lower().endswith(SUPPORTED_EXTS):
                QTimer.singleShot(0, lambda p=path: self.import_vehicle(path=p))
                return

    def _place_progress(self):
        tb = self.toolbar
        y = tb.geometry().bottom() - 1
        self.progress_line.setGeometry(0, y, self.width(), 2)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape and getattr(self, '_preview_restore', None):
            self._preview_restore()
            self._preview_restore = None
            self.set_page('optimiser')
            return
        if e.key() == Qt.Key.Key_Escape and self.page_name() != 'viewports':
            fw = QApplication.focusWidget()
            if fw is not None and self.isAncestorOf(fw) and _text_field(fw):
                fw.clearFocus()             # Esc in a page's field leaves the field (it left the page, mid-typing)
                return
            self.set_page('viewports')
            return
        if e.key() == Qt.Key.Key_0 and e.modifiers() & Qt.KeyboardModifier.KeypadModifier:
            self.set_view('through')
            return
        super().keyPressEvent(e)

    def closeEvent(self, e):
        if not self.store.undo.isClean():
            r = QMessageBox.question(self, 'Unsaved changes', 'Save changes to this project before closing?',
                                     QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
                                     QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
            if r == QMessageBox.StandardButton.Cancel:
                e.ignore()
                return
            if r == QMessageBox.StandardButton.Save and not self.save():
                e.ignore()
                return
        self.ctx.settings.setValue('window/state', self.saveState())
        self.teardown()
        e.accept()

    def deleteLater(self):
        """The window is on its way out without close() (the self-test, the tests): everything stops now; the delete
        itself waits for the event loop, as ever."""
        self.teardown()
        super().deleteLater()

    def teardown(self):
        """Everything that must stop before the window's widgets go, once: from closeEvent and from deleteLater().
        After it nothing is announced to the window any more: the jobs are told to stop and deliver nothing, the
        pages built on PageBase drop their connections, and the store, its undo stack, the analysis and the context
        are silent. (A window deleted outright gets neither call; its destroyed signal then stops what is not its
        child, see _teardown_of, and the store silences its undo stack by itself.)"""
        if self._torn_down:
            return
        self._torn_down = True
        del self._last_rites[:]                     # all of it is done here
        import sys
        hook = getattr(self, '_excepthook', None)
        if hook is not None and sys.excepthook is hook:
            sys.excepthook = hook.previous          # the error hook goes with the window it reports to
        steps = [self._window_parts_shutdown,
                 self.jobman.shutdown,
                 self.ctx.automation.shutdown,      # never leave the user's command running
                 self.ctx.mcp.stop,                 # Claude's calls go to the file (or another window) from now on
                 self.terminal_panel.shutdown]      # the shell and what runs in it end with the window
        for name, stop in (('install', 'stop_live'), ('rig', 'stop'), ('guide', 'stop')):
            if name in self._page_widgets:
                steps.append(getattr(self._page_widgets[name], stop))
        # every page that has a shutdown(): the ones built on PageBase, and a plain page that starts jobs or
        # threads of its own and stops them there (its callbacks must not fire into widgets that are going)
        steps += [w.shutdown for w in self._page_widgets.values() if callable(getattr(w, 'shutdown', None))]
        for step in steps:
            try:
                step()
            except Exception:                       # noqa: BLE001 — one part failing must not keep the rest running
                traceback.print_exc()
        # the undo stack and the analysis would keep announcing while the child widgets are torn down
        self.store.teardown()
        for obj in (self.ctx.analysis, self.ctx):
            obj.blockSignals(True)

    def _window_parts_shutdown(self):
        """The study runner, the job centre and the Studies count stop with the window."""
        self._studies_timer.stop()
        if self.tour is not None:
            self.tour.close()
        if self._study_runner is not None:
            self._study_runner.shutdown()
        if self.job_centre is not None:
            self.job_centre.shutdown()

    # ------------------------------------------------------------------ studies and jobs
    @property
    def study_runner(self):
        """What starts the studies the dashboard is asked to run (ui.dashboard.StudyRunner), made on first use."""
        if self._study_runner is None:
            from .dashboard import StudyRunner
            self._study_runner = StudyRunner(self)
        return self._study_runner

    def show_dashboard(self):
        """Window ▸ Studies… (the status bar's Studies button): the study dashboard. Opening it runs nothing."""
        self.set_page('dashboard')
        return self.page('dashboard')

    def _count_studies(self):
        """The Studies button says how many held results are out of date: read off the pages that are built on the
        base (cheap: each compares its key), never computed. The dashboard itself counts every study."""
        if self._torn_down or self.store.dragging:
            return
        from .pagebase import PageBase
        stale = failed = 0
        for w in self._page_widgets.values():
            if isinstance(w, PageBase) and not w.busy:
                try:
                    old = w.stale() if callable(w.stale) else w.stale
                except Exception:                   # noqa: BLE001 — a key that cannot be made counts as stale
                    old = w.result is not None
                stale += bool(old)
                failed += bool(w.error)
        self._studies_counted({'stale': stale, 'failed': failed})

    def _studies_counted(self, c):
        """The count on the Studies button (from _count_studies, or the dashboard's full list when it refreshes)."""
        if self._torn_down:
            return
        bits = ([f'{c["stale"]} out of date'] if c.get('stale') else []) + \
               ([f'{c["failed"]} ✕'] if c.get('failed') else [])           # (short: the status bar is crowded)
        full = ([f'{c["stale"]} out of date'] if c.get('stale') else []) + \
               ([f'{c["failed"]} failed'] if c.get('failed') else [])
        btn = self.studies_btn
        btn.setText('Studies' + (' · ' + ', '.join(bits) if bits else ''))
        btn.setToolTip('Studies' + (': ' + ', '.join(full) if full else '') +
                       '\nWhat is out of date, what needs you, and Run for the rest  Ctrl+Shift+D')
        # the width its text needs, with the icon and the button's padding: the status bar squeezed a minimum taken from
        # sizeHint alone and the text was elided in the middle ("Stud…iled")
        need = btn.fontMetrics().horizontalAdvance(btn.text()) + btn.iconSize().width() + 24
        btn.setMinimumWidth(max(btn.sizeHint().width(), need))

    def show_job_centre(self):
        """Window ▸ Jobs (the status bar's Jobs button, a click on the running job's text): the job centre."""
        if self.job_centre is None:
            from .jobcentre import JobCentre
            self.job_centre = JobCentre(self)
            self._style_job_centre()
        self.job_centre.open()
        return self.job_centre

    def toggle_job_centre(self):
        if self.job_centre is not None and self.job_centre.isVisible():
            self.job_centre.hide()
            return None
        return self.show_job_centre()

    # ------------------------------------------------------------------ compact layout and the tour
    def set_compact_mode(self, mode):
        """View ▸ Compact layout: 'auto' (below 1280 × 720), 'on' or 'off'; kept in the settings."""
        self.compact.set_mode(mode)
        self._sync_compact_menu()

    def set_compact(self, on: bool):
        """Compact on or off, whatever the window's size."""
        self.set_compact_mode('on' if on else 'off')

    def _sync_compact_menu(self):
        a = self.actions_by_id.get(f'compact_{self.compact.mode}')
        if a is not None and not a.isChecked():
            a.setChecked(True)

    def start_tour(self):
        """Help ▸ Show the tour: the first-run tour (ui/tour.py), from its first step. Nothing waits on it."""
        if self.tour is None:
            from .tour import Tour
            self.tour = Tour(self)
        self.tour.start()
        return self.tour

    def offer_tour(self, delay_ms=700) -> bool:
        """The app's first start: show the tour once the window is up, unless it has been seen (tour/seen in the
        settings). Called by vantage.app only: a window built by a test, the self-test or a script never shows it."""
        from .tour import seen
        if seen(self.ctx.settings):
            return False
        QTimer.singleShot(delay_ms, self._offered_tour)
        return True

    def _offered_tour(self):
        if not self._torn_down and not sip.isdeleted(self) and self.isVisible():
            self.start_tour()

    def _style_job_centre(self):
        if self.job_centre is not None:
            self.job_centre.setStyleSheet(f'QFrame#jobCentre {{ background: {THEME.tok["panel"]}; border: 1px solid '
                                          f'{THEME.tok["strong"]}; border-radius: 6px; }}')

    # ------------------------------------------------------------------ state sync
    def _on_changed(self, sections):
        # the coverage analysis runs again only when one of its inputs changed (store.COVERAGE_SECTIONS); after any
        # other change (a study's own settings, the ECU, the streams …) its result stands and only the Issues list,
        # which reads every study, is collected again
        if needs_coverage(sections):
            self.ctx.analysis.request()
        else:
            self.ctx.analysis.request_issues()
        self.set_project_meta()
        if 'variants' in sections or 'variant' in sections:
            self._fill_variant_combo()
        if 'frame' in sections:
            self._sync_frame()
        if 'analysis' in sections:
            self._sync_analysis_menu()
        self._studies_timer.start()

    def _sync_analysis_menu(self):
        """Radio items that mirror project settings follow undo, redo and opening a project."""
        an = self.store.project.analysis
        cm = min((5, 2, 1), key=lambda k: abs(k / 100 - an.cell_m))
        for key in (f'res_{cm}', f'obs_{an.obstacle_mode}'):
            a = self.actions_by_id.get(key)
            if a is not None and not a.isChecked():
                a.setChecked(True)
        if self.actions_by_id['live'].isChecked() != an.live:
            self.actions_by_id['live'].setChecked(an.live)
        from ..core import housings as HS
        on = HS.settings_of(self.store.project).enabled
        if self.actions_by_id['housings'].isChecked() != on:
            self.actions_by_id['housings'].blockSignals(True)
            self.actions_by_id['housings'].setChecked(on)
            self.actions_by_id['housings'].blockSignals(False)

    def _on_project_replaced(self):
        self.ctx.isolate.clear()
        self._photo_cache.clear()
        self._fill_variant_combo()
        self.set_project_meta()
        self._sync_frame()
        self._sync_analysis_menu()
        self.ctx.analysis.result = None
        self.ctx.analysis.request(force=True)
        self._studies_timer.start()
        QTimer.singleShot(50, self.viewarea.frame_all)

    def _on_selection(self):
        st = self.store
        cams = st.selected_cams()
        if cams:
            t = ', '.join(c.tag for c in cams)
            self.sel_label.setText(f'{len(st.variant.cameras)} cameras · {t} selected')
        elif st.sel_obj:
            names = {'roi': 'ROI selected', 'target': 'target selected', 'vehicle': 'vehicle selected', 'photos': 'reference photos',
                     'targets': f'{len(st.project.targets)} targets', 'ecu': 'compute', 'variant': 'variant'}
            o = st.sel_obj
            if o[0] == 'target':
                t = next((t for t in st.project.targets if t.uid == o[1]), None)
                self.sel_label.setText(f'{len(st.project.targets)} targets · {t.name if t else ""} selected')
            else:
                self.sel_label.setText(names.get(o[0], o[0]))
        else:
            self.sel_label.setText(f'{len(st.variant.cameras)} cameras')
        has = bool(cams)
        for k in ('duplicate', 'mirror', 'lock', 'hide', 'isolate', 'copy_pose', 'snap_surface', 'look_through'):
            self.actions_by_id[k].setEnabled(has)

    def _on_analysis_started(self):
        self._update_state(running=True)

    def _on_analysis_done(self, res):
        self._update_state()
        if res is not None:
            self.time_label.setText(f'analysed {res.ms:.0f} ms')

    def _update_state(self, running=False):
        live = self.store.project.analysis.live
        a = self.ctx.analysis
        jobs = self.jobman.shown()
        if jobs:
            job = jobs[0]
            dot, txt, rest = STATUS['good'], 'Running', f'{job.title} {job.frac * 100:.0f} %'
        elif running:
            dot, txt, rest = STATUS['warning'], 'Analysing', ''
        elif a.stale:
            dot, txt, rest = STATUS['warning'], 'Stale', 'F5 to run'
        else:
            ms = a.result.ms if a.result else 0
            dot, txt, rest = (STATUS['good'] if live else THEME.tok['muted']), ('Live' if live else 'Manual'), f'{ms:.0f} ms'
        self.state_btn.setIcon(icons.icon('dot', 8, dot) if 'dot' in icons.ICONS else _dot_icon(dot))
        self.state_btn.setText(f'{txt}  {rest}')

    def _state_menu(self, pos):
        m = QMenu(self)
        a = self.actions_by_id
        m.addActions([a['run'], a['live']])
        m.addSeparator()
        m.addAction(a['roi'])
        r = m.addMenu('Ground resolution')
        r.addActions([a['res_5'], a['res_2'], a['res_1']])
        o = m.addMenu('Obstacles')
        o.addActions([a['obs_ground'], a['obs_pole05'], a['obs_pole10'], a['obs_child']])
        m.addSeparator()
        m.addActions([a['thresholds'], a['tolerance'], a['an_settings']])
        m.exec(self.state_btn.mapToGlobal(pos))

    def _cursor(self, w):
        if w is None:
            self.coord_label.setText('')
            return
        p = self.store.project
        o = p.origin_offset()
        k = 1000 if p.units == 'mm' else 1
        dp = 0 if p.units == 'mm' else 3
        x, y, z = (w[0] - o[0]) * k, (w[1] - o[1]) * k, (w[2] - o[2]) * k
        self.coord_label.setText(f'x {x:.{dp}f}  y {y:.{dp}f}  z {z:.{dp}f}'.replace('-', '−'))

    def _cycle_snap(self, init=False):
        order = ['surface', 'grid', 'off']
        if not init:
            self.ctx.snap = order[(order.index(self.ctx.snap) + 1) % 3]
        self.snap_btn.setText({'surface': 'snap: surface', 'grid': 'snap: grid 0.05 m', 'off': 'snap: off'}[self.ctx.snap])
        self.snap_btn.setIcon(icons.icon('snap-surface' if self.ctx.snap == 'surface' else 'snap-grid', 12))

    def _sync_frame(self):
        p = self.store.project
        self.frame_btn.setText(f'{p.frame_label} · {p.units}')
        a = self.actions_by_id.get(f'frame_{p.frame}')
        if a and a.isCheckable():
            a.setChecked(True)
        self.actions_by_id['units_mm' if p.units == 'mm' else 'units_m'].setChecked(True)

    def _sync_overlay_ui(self):
        for key, *_ in OVERLAYS:
            a = self.actions_by_id[f'ov_{key}']
            if a.isChecked() != self.ctx.overlays[key]:
                a.blockSignals(True)
                a.setChecked(self.ctx.overlays[key])
                a.blockSignals(False)
            cb = self.ov_checks.get(key)
            if cb and cb.isChecked() != self.ctx.overlays[key]:
                cb.blockSignals(True)
                cb.setChecked(self.ctx.overlays[key])
                cb.blockSignals(False)
        self.heat_seg.set_value(self.ctx.heatmap)
        self.actions_by_id[f'heat_{self.ctx.heatmap}'].setChecked(True)

    def sync_view_buttons(self):
        pane = self.viewarea.active
        k = pane.kind if self.page_name() == 'viewports' else ''
        aid = {'persp': 'view_persp', 'top': 'view_top', 'front': 'view_front', 'side': 'view_side', 'rear': 'view_rear',
               'through': 'view_through'}.get(k)
        for x in ('view_persp', 'view_top', 'view_front', 'view_side', 'view_rear', 'view_through'):
            self.actions_by_id[x].setChecked(x == aid)
        m = self.viewarea.mode
        self.actions_by_id[{'single': 'split1', 'side': 'split2', 'quad': 'split4'}[m]].setChecked(self.page_name() == 'viewports')

    def set_project_meta(self):
        p = self.store.project
        name = os.path.basename(p.path) if p.path else f'{p.name}.vantage'
        self.file_label.setText(name)
        dirty = not self.store.undo.isClean()
        if p.path and not dirty and p.saved_at:
            self.saved_label.setText('saved ' + time.strftime('%H:%M', time.localtime(p.saved_at)))
        else:
            self.saved_label.setText('unsaved' if dirty or not p.path else '')
        self.setWindowTitle(f'Vantage — {p.name}' + (' •' if dirty else ''))
        mcp = getattr(self.ctx, 'mcp', None)
        if mcp is not None and mcp.running:
            mcp._publish()                          # the file it has open, for Claude's MCP server to find
        self._sync_frame()

    def _fill_variant_combo(self):
        cb = self.variant_combo
        cb.blockSignals(True)
        cb.clear()
        p = self.store.project
        for v in p.variants:
            # "Variant  Variant 1" on every new project: the word once
            cb.addItem(v.name if v.name.lower().startswith('variant') else f'Variant  {v.name}', v.uid)
        cb.setCurrentIndex(max(0, cb.findData(p.active_uid)))
        cb.blockSignals(False)

    def _variant_chosen(self, i):
        uid = self.variant_combo.itemData(i)
        self.switch_variant(uid)

    def switch_variant(self, uid):
        p = self.store.project
        if uid == p.active_uid:
            return
        name = p.variant_by_uid(uid).name
        self.store.edit('variants', lambda pj: setattr(pj, 'active_uid', uid), f'Switched to {name}')
        cams = p.variant.cameras
        self.store.select_cams([cams[0].uid] if cams else [])
        self._fill_variant_combo()

    def _theme_choice(self) -> str:
        """The theme the user chose: 'system' stays 'system' (THEME.name is then the dark or light it resolved to, so
        View ▸ Theme ticked Dark or Light instead of System)."""
        k = str(self.ctx.settings.value('ui/theme', THEME.name) or THEME.name)
        return k if k in ('dark', 'light', 'system') else THEME.name

    def _retheme(self):
        a = self.actions_by_id.get(f'theme_{self._theme_choice()}')
        if a is not None and not a.isChecked():         # a theme set in Preferences: View ▸ Theme follows
            a.setChecked(True)
        for key, act in self.actions_by_id.items():
            d = act.data() or {}
            if d.get('icon'):
                act.setIcon(icons.icon(d['icon'], 16))
        self.frame_btn.setIcon(icons.icon('axes', 12))
        self._cycle_snap(init=True)
        self.overlay_button.setIcon(icons.icon('layers', 16))
        self.studies_btn.setIcon(icons.icon('checklist', 12))
        self.jobs_btn.setIcon(icons.icon('history', 12))
        self._style_job_centre()
        if self.tour is not None:
            self.tour.card.restyle()
        self._update_state()
        self.update()

    def report_unhandled(self, etype, value, text):
        """An error that escaped a slot (install_excepthook): said in the status bar and the Log tab, without a
        dialog; the window goes on. The whole traceback is in last_unhandled (and the log)."""
        if self._torn_down or sip.isdeleted(self):
            return
        from .pagebase import first_line
        line = first_line(f'{getattr(etype, "__name__", "Error")}: {value}')
        self.last_unhandled = text
        self.store.project.add_log('error', f'Unexpected error: {line}')
        self.msg(f'Unexpected error: {line} · the window carries on (Window ▸ Log)', 12000)

    def msg(self, text, ms=3000):
        self.msg_label.setText(text)
        self.msg_label.show()
        self._msg_timer.start(ms)

    # ------------------------------------------------------------------ view commands
    def set_split(self, mode):
        if self.page_name() != 'viewports':
            self.set_page('viewports')
        self.viewarea.set_mode(mode)
        self.sync_view_buttons()
        QTimer.singleShot(30, self.viewarea.frame_all)

    def leave_photo_view(self):
        """Back from a photo-matched view to a free one: photo, label and shading all go."""
        self.photo_unmatch_view()
        if self.ctx.shading == 'photo':
            self.ctx.set_shading('solid')
            self.actions_by_id['shade_solid'].setChecked(True)

    def set_view(self, kind):
        if self.ctx.shading == 'photo':
            self.leave_photo_view()
        if self.page_name() != 'viewports':
            self.set_page('viewports')
        pane = self.viewarea.active
        pane.set_kind(kind)
        if kind in ('persp',):
            pane.vp3d.frame_box(*self.viewarea._bbox())
        self.sync_view_buttons()

    def set_tool(self, t):
        self.ctx.set_tool(t)

    def _sync_tool(self, t):
        a = self.actions_by_id.get(f'tool_{t}')
        if a is not None:
            a.setChecked(True)

    def start_aim(self):
        cams = self.store.selected_cams()
        if not cams:
            self.msg('Select the camera to aim first.')
            return
        if self.page_name() != 'viewports':
            self.set_page('viewports')
        self.ctx.set_tool('aim')
        self.msg(f'Click the ground to aim {", ".join(c.tag for c in cams)} there · Esc cancels', 8000)

    def set_heatmap(self, k):
        self.ctx.set_heatmap(k)
        if k != 'none' and self.page_name() == 'viewports' and self.viewarea.mode == 'single' and self.viewarea.active.kind == 'persp':
            pass
        for p in self.viewarea.panes:
            p._labels()

    def set_shading(self, k):
        if k == 'photo':
            if not self.photo_match_view():
                self.actions_by_id[f'shade_{self.ctx.shading}'].setChecked(True)
                return
        else:
            self.photo_unmatch_view()
        self.ctx.set_shading(k)

    def photo_match_view(self, k=None) -> bool:
        """Look through the calibrated reference photo in the active 3D view, the model drawn translucent over it."""
        from ..core import photos as ph
        from .workspaces.photo_ws import gl_from_photo
        ps = self.store.project.photos
        if not ps.frames:
            self.msg('Load a reference photo set first (Vehicle ▸ Reference photos).', 6000)
            return False
        order = [ps.current if k is None else k] + list(range(len(ps.frames)))
        m = None
        for j in order:
            m = gl_from_photo(ps, j)
            if m is not None:
                k = j
                break
        if m is None:
            self.msg('No photo has a solved pose yet. Add landmarks and press Calibrate on the photo page.', 6000)
            return False
        ps.current = k
        if self.page_name() != 'viewports':
            self.set_page('viewports')
        pane = self.viewarea.active
        if pane.stack.currentWidget() is not pane.vp3d:
            pane.set_kind('persp')
        pane.scene.photo_frame = k
        pane.vp3d.cam.custom = m
        self.ctx.photo_shading = True
        pane.scene.label_prefix = (f'Perspective · matched to photo {k:02d} / {len(ps.frames)} · '
                                   f'f {ph.photo_focal_35mm(ps):.0f} mm (35 mm eq.) · [ ] step · choose a view to leave')
        pane.vp3d.update()
        return True

    def photo_unmatch_view(self):
        for pane in self.viewarea.panes:
            if pane.scene.photo_frame is not None or pane.vp3d.cam.custom is not None:
                pane.scene.photo_frame = None
                pane.vp3d.cam.custom = None
                pane.scene.label_prefix = ''
                pane.vp3d.update()

    def photo_step(self, d):
        ps = self.store.project.photos
        if self.ctx.shading != 'photo' or not ps.frames:
            return
        n = len(ps.frames)
        for i in range(1, n + 1):
            j = (ps.current + d * i) % n
            if ps.frames[j].pose is not None and self.photo_match_view(j):
                return

    def frame_selection(self):
        cams = self.store.selected_cams()
        if not cams:
            return self.frame_all()
        P = np.array([c.pos() for c in cams])
        lo, hi = P.min(axis=0) - 0.9, P.max(axis=0) + 0.9
        lo[2] = 0
        for pane in self.viewarea.visible_panes():
            pane.vp3d.frame_box(lo, hi, 1.1)
            pane.plan.fit((lo[0], lo[1], hi[0], hi[1]))

    def frame_point(self, xy):
        x, y = xy
        lo, hi = np.array([x - 1.2, y - 1.2, 0]), np.array([x + 1.2, y + 1.2, 0.5])
        for pane in self.viewarea.visible_panes():
            pane.vp3d.frame_box(lo, hi, 1.1)
            pane.plan.fit((lo[0], lo[1], hi[0], hi[1]))
            pane.plan.pinned_marker = (x, y)

    def frame_all(self):
        self.viewarea.frame_all()

    def toggle_maximise(self):
        if self._maximised_state is None:
            self._maximised_state = {k: d.isVisible() for k, d in self.docks.items()}
            for d in self.docks.values():
                d.hide()
        else:
            for k, d in self.docks.items():
                d.setVisible(self._maximised_state.get(k, True))
            self._maximised_state = None

    def toggle_isolate(self):
        if self.ctx.isolate:
            self.ctx.isolate.clear()
        else:
            self.ctx.isolate.update(self.store.sel_cams)
        self.ctx.overlays_changed.emit()

    def set_units(self, u):
        self.store.edit('frame', lambda p: setattr(p, 'units', u), f'Units set to {u}')

    def set_frame(self, k):
        self.store.edit('frame', lambda p: setattr(p, 'frame', k), f'Frame set to {FRAME_PRESETS[k]}')

    def set_theme(self, k):
        THEME.apply(QApplication.instance(), k)
        self.ctx.settings.setValue('ui/theme', k)

    def set_live(self, on):
        self.store.project.analysis.live = on
        self._update_state()
        if on:
            self.ctx.analysis.request(force=True)

    def set_housings(self, on):
        from ..core import housings as HS
        if HS.settings_of(self.store.project).enabled == bool(on):
            return
        d = dict(self.store.project.analysis.housings or {}, enabled=bool(on))
        self.store.edit('analysis', lambda p: setattr(p.analysis, 'housings', d),
                        'Housings block cameras' if on else 'Housings do not block cameras')
        self.ctx.analysis.request(force=True)

    def set_cell(self, cell):
        self.store.edit('analysis', lambda p: setattr(p.analysis, 'cell_m', cell), f'Ground resolution {cell * 100:.0f} cm')
        self.ctx.analysis.request(force=True)

    def set_obstacle_mode(self, k):
        self.store.edit('analysis', lambda p: setattr(p.analysis, 'obstacle_mode', k), 'Obstacle test mode')

    def set_occluder(self, n):
        self.store.edit('vehicle', lambda p: setattr(p.vehicle, 'occluder_target', n), f'Occluder target {n} tris')

    def focus_roi(self):
        if self.page_name() != 'viewports':
            self.set_page('viewports')
        self.store.select_obj(('roi',))
        self.docks['inspector'].show()

    def edit_roi_on_map(self, on):
        if on:
            if self.store.project.roi.mode != 'polygon':
                self.inspector.pages['roi']._mode('polygon')
            self.viewarea.active.set_kind('top')
        for p in self.viewarea.panes:
            p.plan.edit_polygon = on
            p.plan.update()
        self.sync_view_buttons()

    def set_target_suggestions(self, sugg):
        if 'targets' in self._page_widgets:
            self._page_widgets['targets'].plan.suggestions = sugg
            self._page_widgets['targets'].plan.update()
        for p in self.viewarea.panes:
            p.plan.suggestions = sugg
            p.plan.update()

    # ------------------------------------------------------------------ menus for views
    def camera_menu(self, uids, gpos):
        st = self.store
        cams = [st.cam(u) for u in uids if st.cam(u)]
        if not cams:
            return
        c = cams[0]
        a = self.actions_by_id
        m = QMenu(self)
        m.addAction(a['frame_sel'])
        m.addAction(a['isolate'])
        m.addAction(a['hide'])
        m.addAction(a['lock'])
        m.addSeparator()
        m.addAction(a['mirror'])
        if c.link_uid and st.cam(c.link_uid):
            m.addAction(f'Unlink from {st.cam(c.link_uid).tag}', lambda: ops.toggle_link(self.ctx, c.uid))
        else:
            m.addAction('Link with mirror camera', lambda: ops.toggle_link(self.ctx, c.uid))
        m.addAction(a['duplicate'])
        m.addSeparator()
        aim = m.addMenu('Aim')
        aim.addActions([a['aim_normal'], a['aim_level']])
        lm = m.addMenu('Change lens')
        self._fill_lens_menu(lm, False)
        pm = m.addMenu('Assign GMSL port')
        p = st.project
        for k in range(1, p.ecu.total_ports() + 1):
            other = next((x.tag for x in p.variant.cameras if x.port == k and x.uid != c.uid), '')
            act = pm.addAction(f'Port {k}' + (f' (swap with {other})' if other else ''), lambda k=k: ops.assign_port(self.ctx, c.uid, k))
            act.setCheckable(True)
            act.setChecked(c.port == k)
        m.addAction(a['snap_surface'])
        m.addSeparator()
        m.addAction(a['look_through'])
        m.addAction(a['copy_pose'])
        m.addAction(a['edit_module'])
        m.addSeparator()
        m.addAction(a['delete'])
        m.exec(gpos)

    def ground_menu(self, g, gpos):
        m = QMenu(self)
        st = self.store
        if g is not None:
            o = st.project.origin_offset()
            hdr = m.addAction(f'Ground {g[0] - o[0]:.3f}, {g[1] - o[1]:.3f} m')
            hdr.setEnabled(False)
            if st.sel_cams:
                m.addAction('Aim selected here', lambda: [ops.aim_at(self.ctx, u, g) for u in list(st.sel_cams)])
            m.addAction('Add pole here', lambda: self.add_pole(g))
            m.addAction('Add target here', lambda: self._add_target('checkerboard', g))
            sc = self.viewarea.active.scene if hasattr(self.viewarea.active, 'scene') else None
            if sc is not None and hasattr(sc, 'add_probe'):
                pm = m.addMenu('Pin a probe here')
                for kind, text in (('pedestrian', 'Pedestrian (0.5 × 1.75 m)'), ('box', 'Car (4.5 × 1.8 × 1.5 m)'),
                                   ('board', 'ChArUco board (0.8 × 0.6 m)')):
                    pm.addAction(text, lambda k=kind: (setattr(self.ctx, 'probe_kind', k), sc.add_probe(g, k)))
                if getattr(sc, 'probes', None):
                    m.addAction(f'Clear probes ({len(sc.probes)})', sc.clear_probes)
            m.addSeparator()
        m.addAction(self.actions_by_id['frame_all'])
        m.addAction(self.actions_by_id['add_cam'])
        m.addAction(self.actions_by_id['roi'])
        m.exec(gpos)

    def object_menu(self, kind, ident, gpos):
        m = QMenu(self)
        a = self.actions_by_id
        if kind in ('vehicle-part', 'group') and ident in ('vehicle', 'wheels', 'zones'):
            m.addActions([a['veh_replace'], a['veh_align'], a['veh_wheels'], a['spec']])
        elif ident == 'photos':
            m.addActions([a['photo_load'], a['photo_cal'], a['photo_pane']])
        elif kind == 'group' and ident == 'cameras':
            m.addActions([a['add_cam'], a['sel_all'], a['unhide']])
            pm = m.addMenu('Presets')
            pm.addActions([a['preset_4'], a['preset_6'], a['preset_6f'], a['preset_8']])
        elif kind in ('group',) and ident == 'targets' or kind == 'target':
            m.addActions([a['targets'], a['target_auto'], a['target_check'], a['target_export']])
            if kind == 'target':
                m.addSeparator()
                m.addAction('Delete target', lambda: self._delete_target(ident))
        elif kind == 'roi':
            m.addActions([a['roi'], a['thresholds']])
        elif kind in ('obstacle', 'group2'):
            m.addAction(a['obs_add'])
            if kind == 'obstacle':
                m.addAction('Delete obstacle', lambda: self.inspector.pages['obstacle']._delete())
        elif kind == 'ecu':
            m.addAction(a['assign_port'])
        elif kind == 'sensor' or (kind == 'group' and ident == 'sensors'):
            m.addActions([a['add_lidar'], a['add_radar'], a['add_gnss'], a['add_imu']])
            if kind == 'sensor':
                from .sensorview import delete_sensors
                m.addSeparator()
                m.addAction('Delete sensor', lambda: delete_sensors(self.ctx, [ident]))
        elif kind == 'rig' or (kind == 'group' and ident == 'rig'):
            m.addActions([a['rig_roof_rack'], a['rig_sensor_mast'], a['rig_enclosure'], a['rig_bar']])
            if kind == 'rig':
                from .rigview import delete_parts
                m.addSeparator()
                m.addAction('Delete rig part', lambda: delete_parts(self.ctx, [ident]))
        else:
            return
        m.exec(gpos)

    def _fill_sensor_menu(self, menu, kind):
        """Vehicle ▸ Add lidar / radar / GNSS antenna / IMU: every model of that kind in the project's library."""
        from .sensorview import add_sensor
        menu.clear()
        for mid, m in self.store.project.sensor_models.items():
            if m.kind == kind:
                act = menu.addAction(f'{m.vendor} {m.name}'.strip(), lambda mid=mid: add_sensor(self.ctx, kind, mid))
                act.setToolTip(m.summary())
        menu.setToolTipsVisible(True)

    def _fill_lens_menu(self, menu, modules=False):
        menu.clear()
        st = self.store
        p = st.project
        c = st.selected
        if modules:
            for mid, mo in p.modules.items():
                act = menu.addAction(mo.name, lambda mid=mid: self.inspector.pages['camera']._module(self.inspector.pages['camera'].module.findData(mid)))
                act.setCheckable(True)
                act.setChecked(bool(c and c.module_id == mid))
                act.setEnabled(bool(c))
            return
        # each module's lenses in a submenu (a lens for any module sits under the selected camera's module)
        here = c.module_id if c else next(iter(p.modules))
        for mo_id, mo in p.modules.items():
            mine = [(lid, l) for lid, l in p.lenses.items() if (l.module_id or here) == mo_id]
            if not mine:
                continue
            sub = menu.addMenu(f'{mo.name} · {mo.sensor}'.strip(' ·'))
            sub.setToolTipsVisible(True)
            for lid, l in mine:
                act = sub.addAction(f'{l.name} · {l.label}' if l.label else l.name,
                                    lambda mid=mo_id, lid=lid: ops.set_lens(self.ctx, list(st.sel_cams), mid, lid))
                act.setToolTip(l.summary())
                act.setCheckable(True)
                act.setChecked(bool(c and c.lens_id == lid and c.module_id == mo_id))
                act.setEnabled(bool(st.sel_cams))
        menu.addSeparator()
        menu.addAction('Edit module…', lambda: self.edit_module(c.module_id, c.lens_id) if c else None)

    def _fill_recent(self):
        self.recent_menu.clear()
        for path in self.recent_files():
            self.recent_menu.addAction(path, lambda p=path: self.open_project(p))
        if not self.recent_files():
            a = self.recent_menu.addAction('No recent projects')
            a.setEnabled(False)

    def _fill_variants(self):
        self.var_menu.clear()
        p = self.store.project
        for v in p.variants:
            a = self.var_menu.addAction(v.name, lambda u=v.uid: self.switch_variant(u))
            a.setCheckable(True)
            a.setChecked(v.uid == p.active_uid)

    def _fill_window_menu(self):
        w = self.win_menu
        w.clear()
        names = {'outliner': 'Outliner', 'library': 'Library', 'inspector': 'Inspector', 'camview': 'Camera view',
                 'bottom': 'Analysis panels', 'assistant': 'Assistant'}
        for k, d in self.docks.items():
            a = w.addAction(names[k])
            a.setCheckable(True)
            a.setChecked(d.isVisible())
            a.toggled.connect(lambda on, d=d: d.setVisible(on))
        w.addSeparator()
        for key, title in (('coverage', 'Coverage'), ('cameras', 'Cameras'), ('tolerance', 'Tolerance'), ('issues', 'Issues'),
                           ('history', 'History'), ('log', 'Log')):
            w.addAction(title, lambda k=key: (self.docks['bottom'].show(), self.bottom.show_tab(k)))
        w.addAction(self.actions_by_id['copilot_plans'])
        w.addAction(self.actions_by_id['terminal'])
        w.addSeparator()
        w.addActions([self.actions_by_id['dashboard'], self.actions_by_id['job_centre']])
        w.addSeparator()
        ws = w.addMenu('Workspaces')
        ws.addActions([self.actions_by_id['ws_placement'], self.actions_by_id['ws_analysis'], self.actions_by_id['ws_review'],
                       self.actions_by_id['ws_save']])
        for name in self.ctx.settings.value('workspaces/names', [], type=list) or []:
            ws.addAction(name, lambda n=name: self.workspace(n))
        w.addAction(self.actions_by_id['ws_reset'])

    def show_copilot_plans(self):
        """Window ▸ Copilot plans…: the assistant dock with its list of plans (drafts, approved, run)."""
        self.side_panel.set_mode('assistant', start=False)
        self.docks['assistant'].show()
        self.assistant_panel.show_plans()

    def workspace(self, name):
        if name == 'placement':
            self.set_page('viewports')
            for k, d in self.docks.items():
                if k != 'assistant':
                    d.show()
            self.set_split('single')
            self.set_view('persp')
        elif name == 'analysis':
            self.set_page('viewports')
            for k, d in self.docks.items():
                if k != 'assistant':
                    d.show()
            self.set_split('quad')
            self.bottom.show_tab('coverage')
        elif name == 'review':
            self.set_page('compare')
        else:
            st = self.ctx.settings.value(f'workspaces/{name}')
            if st is not None:
                self.restoreState(st)

    def save_workspace(self):
        from .dialogs.misc import ask_text
        name = ask_text(self, 'Save workspace', 'Name', 'My workspace')
        if not name:
            return
        names = self.ctx.settings.value('workspaces/names', [], type=list) or []
        if name not in names:
            names.append(name)
        self.ctx.settings.setValue('workspaces/names', names)
        self.ctx.settings.setValue(f'workspaces/{name}', self.saveState())
        self.msg(f'Saved workspace {name}')

    # ------------------------------------------------------------------ edit commands
    def delete_selection(self):
        st = self.store
        if st.sel_cams:
            ops.delete_cameras(self.ctx, list(st.sel_cams))
        elif st.sel_obj and st.sel_obj[0] == 'target':
            self._delete_target(st.sel_obj[1])
        elif st.sel_obj and st.sel_obj[0] == 'obstacle':
            self.inspector.pages['obstacle']._delete()
        elif st.sel_obj and st.sel_obj[0] == 'rig' and len(st.sel_obj) > 1:
            from .rigview import delete_parts
            delete_parts(self.ctx, [st.sel_obj[1]])
        elif st.sel_obj and st.sel_obj[0] == 'sensor' and len(st.sel_obj) > 1:
            from .sensorview import delete_sensors
            delete_sensors(self.ctx, [st.sel_obj[1]])

    def _delete_target(self, uid):
        self.store.edit('targets', lambda p: setattr(p, 'targets', [t for t in p.targets if t.uid != uid]), 'Deleted target')
        self.store.select_obj(('targets',))

    def _add_target(self, kind, at=None):
        from ..core.project import Target
        p = self.store.project
        st = p.target_settings
        name = ops.free_target_name(p)
        x, y = (at[0], at[1]) if at is not None else (p.vehicle.measured().get('front_x', 3) + 1.0, 0.0)

        def fn(pj):
            pj.targets.append(Target(name=name, x=round(float(x), 3), y=round(float(y), 3), pattern=kind, rows=st.rows,
                                     cols=st.cols, square_mm=st.square_mm))
        self.store.edit('targets', fn, f'Added target {name}')
        self.ctx.set_overlay('targets', True)

    def add_pole(self, at=None):
        p = self.store.project
        n = len(p.obstacles) + 1
        x, y = (at[0], at[1]) if at is not None else (p.vehicle.measured().get('front_x', 3) + 0.8, 1.0)
        self.store.edit('obstacles', lambda pj: pj.obstacles.append(Obstacle(name=f'Pole {n}', x=round(float(x), 3), y=round(float(y), 3), height=1.0)),
                        'Added pole')

    def copy_pose(self):
        c = self.store.selected
        if c:
            QGuiApplication.clipboard().setText(ops.pose_json(c, self.store.project))
            self.msg(f'Copied {c.tag} pose as JSON')

    def assign_port_dialog(self):
        c = self.store.selected
        if not c:
            self.msg('Select a camera first.')
            return
        self.store.select_cams([c.uid])
        self.docks['inspector'].show()
        pg = self.inspector.pages['camera']
        pg.s_link.set_expanded(True)
        pg.port.showPopup()

    def add_from_library(self):
        self.docks['library'].show()
        self.library.kind.setCurrentIndex(0)
        self.ctx.set_tool('place')
        mid, lid = self.ctx.place_lens
        self.msg(f'Click the body to place {self.store.project.lenses[lid].name}. Alt-click places a mirrored pair.', 5000)

    def auto_glass(self):
        from .dialogs.import_wizard import detect_glass
        m = self.store.project.vehicle.mesh
        if m is None:
            return

        def fn(p):
            detect_glass(p.vehicle.mesh)
        self.store.edit('vehicle', fn, 'Auto-detected glass')

    def clear_zones(self):
        if self.store.project.vehicle.mesh is None:
            self.msg('There is no vehicle model.')
            return

        def fn(p):
            mesh = p.vehicle.mesh
            mesh.zones = []
            mesh.face_zone = np.full(mesh.n_tris, -1, np.int16)
        self.store.edit('vehicle', fn, 'Cleared mount zones')

    # ------------------------------------------------------------------ variants
    def new_variant(self):
        n = len(self.store.project.variants) + 1

        def fn(p):
            v = Variant(name=f'Variant {n}')
            p.variants.append(v)
            p.active_uid = v.uid
        self.store.edit('variants', fn, f'New variant {n}')
        self._fill_variant_combo()

    def duplicate_variant(self):
        import copy
        cur = self.store.project.variant

        def fn(p):
            v = Variant.from_dict(cur.to_dict())
            v.uid = new_uid()
            base = cur.name
            import re
            mo = re.match(r'(.*?)(\d+)$', base)
            v.name = f'{mo.group(1)}{int(mo.group(2)) + 1}' if mo else f'{base} copy'
            uid_map = {}
            for c in v.cameras:
                nu = new_uid()
                uid_map[c.uid] = nu
                c.uid = nu
            for c in v.cameras:
                c.link_uid = uid_map.get(c.link_uid, '')
            # the hand-set seam angles go with the cameras they sit between (as the assistant's new variants do)
            v.seams = {'|'.join(uid_map.get(u, u) for u in k.split('|')): a for k, a in cur.seams.items()}
            p.variants.append(v)
            p.active_uid = v.uid
        self.store.edit('variants', fn, f'Duplicated variant {cur.name}')
        self.store.select_cams([self.store.variant.cameras[0].uid] if self.store.variant.cameras else [])
        self._fill_variant_combo()

    def delete_variant(self):
        p = self.store.project
        if len(p.variants) <= 1:
            self.msg('A project needs at least one variant.')
            return
        from .dialogs.misc import confirm
        v = p.variant
        if not confirm(self, f'Delete variant {v.name}', f'The variant and its {len(v.cameras)} cameras are removed. '
                                                          'You can undo this from History.', 'Delete variant'):
            return

        def fn(pj):
            pj.variants = [x for x in pj.variants if x.uid != v.uid]
            pj.active_uid = pj.variants[0].uid
        self.store.edit('variants', fn, f'Deleted variant {v.name}')
        self._fill_variant_combo()

    def apply_preset(self, n):
        p = self.store.project
        m = p.vehicle.mesh
        if m is None:
            self.msg('Import a vehicle first.')
            return
        from ..core.bodygen import template_spec
        if p.vehicle.template == 'tigor' and n in (4, 6, '6f'):
            vs = samples.tigor_variants(m)
            v = {6: vs[0], 4: vs[1], '6f': vs[3]}[n]
            cams = v.cameras
        else:
            spec = template_spec(p.vehicle.template) or _spec_from_vehicle(p.vehicle)
            nn = 6 if n == '6f' else n
            cams = samples.template_layout(m, spec, nn)
        vv = Variant(name=f'{len(cams)}-cam preset')
        vv.cameras = cams
        vv.sensors = [Sensor.from_dict(x.to_dict()) for x in self.store.variant.sensors]   # the lidars and radars stay
        samples.link_pairs(vv)

        def fn(pj):
            pj.variants.append(vv)
            pj.active_uid = vv.uid
        self.store.edit('variants', fn, f'Added preset {vv.name}')
        self.store.select_cams([cams[0].uid])
        self._fill_variant_combo()

    # ------------------------------------------------------------------ files
    def recent_files(self):
        r = self.ctx.settings.value('recent', [], type=list) or []
        return [x for x in r if os.path.exists(x)]

    def add_recent(self, path):
        r = [x for x in (self.ctx.settings.value('recent', [], type=list) or []) if x != path]
        r.insert(0, path)
        self.ctx.settings.setValue('recent', r[:12])

    def _maybe_save(self):
        if self.store.undo.isClean():
            return True
        r = QMessageBox.question(self, 'Unsaved changes', 'Save changes to the current project first?',
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                                 QMessageBox.StandardButton.Save)
        if r == QMessageBox.StandardButton.Cancel:
            return False
        if r == QMessageBox.StandardButton.Save:
            return self.save()
        return True

    def new_project(self):
        if not self._maybe_save():
            return
        self.store.set_project(new_project_prefs(samples.blank_project(), self.ctx.settings))
        self.msg('New project. Import a vehicle model (Ctrl+I) or start from a template.', 6000)

    def new_from_template(self, key):
        if not self._maybe_save():
            return
        self.store.set_project(new_project_prefs(samples.template_project(key), self.ctx.settings))

    def open_project(self, path=None):
        if not self._maybe_save():          # every route here (dialog, recent menu, start window, drop) replaces the project
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, 'Open project', self.ctx.settings.value('dir/projects', os.path.expanduser('~')),
                                                  'Vantage project (*.vantage)')
            if not path:
                return
        try:
            p = Project.load(path)
        except Exception as e:
            QMessageBox.critical(self, 'Could not open project', f'{os.path.basename(path)}: {e}')
            return
        self.ctx.settings.setValue('dir/projects', os.path.dirname(path))
        self.store.set_project(p)
        self.add_recent(path)
        self.msg(f'Opened {os.path.basename(path)}')

    def open_folder(self):
        """File ▸ Open project folder…: a project saved as a folder (core.project_dir)."""
        path = QFileDialog.getExistingDirectory(self, 'Open project folder',
                                                self.ctx.settings.value('dir/projects', os.path.expanduser('~')))
        if path and self._open_ok(path):
            self.open_project(path)                  # asks to save the current project first

    def _open_ok(self, path) -> bool:
        from ..core import project_dir as PD
        if PD.is_project_dir(path):
            return True
        QMessageBox.warning(self, 'Not a project folder', f'{os.path.basename(path)} holds no Vantage project '
                                                          '(no project.json written by Vantage).')
        return False

    def convert_to_folder(self):
        """File ▸ Convert to project folder…: the project as name.vantage.d beside its file; the window then works
        on the folder (the file stays as it was)."""
        from ..core import project_dir as PD
        p = self.store.project
        start = PD.default_dir_for(p.path) if p.path else os.path.join(
            self.ctx.settings.value('dir/projects', os.path.expanduser('~')), f'{p.name}{PD.DIR_SUFFIX}')
        path, _ = QFileDialog.getSaveFileName(self, 'Convert to project folder', start,
                                              f'{PD.DIALOG_TEXT} (*.vantage.d)')
        if not path:
            return False
        path = PD.default_dir_for(path)
        why = PD.check_folder(path)
        if why:
            QMessageBox.warning(self, 'Cannot use that folder', why)
            return False
        was = (p.path, p.name)
        p.path = path
        p.name = PD.name_from_path(path)
        self.ctx.settings.setValue('dir/projects', os.path.dirname(path))
        if self.save():
            return True
        p.path, p.name = was                    # the folder was not written: the project stays on its file
        self.set_project_meta()
        return False

    def open_neural_replay(self):
        """Simulate ▸ Neural replay…: the Log replay page on its Neural replay tab."""
        self.set_page('splat')
        pg = getattr(self, '_page_widgets', {}).get('splat')
        tabs = getattr(pg, 'tabs', None)
        if tabs is not None:
            for i in range(tabs.count()):
                if tabs.tabText(i) == 'Neural replay':
                    tabs.setCurrentIndex(i)

    def composite_drive(self):
        """Simulate ▸ Composite my body into a drive…: core.ego_composite on a recorded CARLA drive with ground
        truth, as a background job; the copy goes next to it (<drive>-ego) and is checked (as-built with the exact
        body, the drift indicator). The drive and the copy are remembered in the project (one undo step)."""
        from ..core import ego_composite as EC
        p = self.store.project
        st = EC.settings_of(p)
        start = st.drive or self.ctx.settings.value('dir/projects', os.path.expanduser('~'))
        drive = QFileDialog.getExistingDirectory(self, 'A recorded CARLA drive (with ground truth)', start)
        if not drive:
            return False
        d = st.to_dict()
        d.update(drive=drive, out_dir='')
        run_st = EC.EgoSettings.from_dict(d)
        snap, eng = p.snapshot(), self._shared_engine()

        def work(progress, cancel):
            return EC.run(snap, eng, run_st, progress=progress, cancel=cancel, check=True)

        def done(res):
            if res is None:
                self.msg('Compositing cancelled')
                return
            s = EC.summary(res)

            def fn(pj):
                pj.analysis.ego_composite = dict(d, out_dir=s.get('out_dir') or '')
            self.store.edit('analysis', fn, f'Composited my body into {os.path.basename(drive)}')
            chk = (s.get('check') or {}).get('cameras') or {}
            def deg(v):
                if isinstance(v, (list, tuple)):
                    return ', fitted yaw/pitch/roll ' + ' / '.join(f'{x:+.2f}°' for x in v)
                return f', fitted {v:+.2f}°' if isinstance(v, (int, float)) else ''
            lines = [f'{t}: {str(c.get("verdict")).replace("_", " ")}{deg(c.get("fit_deg"))}' for t, c in chk.items()]
            QMessageBox.information(self, 'Body composited',
                                    f'The composited drive is in\n{s.get("out_dir")}\n\n'
                                    + ('\n'.join(lines) if lines else 'No check was run.')
                                    + '\n\nOpen it on Calibrate ▸ As-built check (Exact body outline on).')

        def failed(message):
            QMessageBox.warning(self, 'Could not composite the drive', message.split('\n')[0])
        # bound: done() edits the project, so a drive finished after another project was opened is dropped
        return self.run_job('ego_composite', 'Compositing my body into the drive', work, done, failed, bound=True)

    def thumbnail_png(self) -> bytes:
        from .planview import PlanView
        try:
            pv = PlanView(self.ctx, 'coverage', interactive=False)
            pv.legend = False
            pv.show_tooltip = False
            pv.resize(240, 180)
            pv.fit()
            img = pv.grab().toImage()
            pv.deleteLater()
            buf = QBuffer()
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            img.save(buf, 'PNG')
            return bytes(buf.data())
        except Exception:                       # noqa: BLE001 — the project is saved without a thumbnail: logged
            logging.getLogger(__name__).warning('the project thumbnail could not be drawn', exc_info=True)
            return b''

    def save(self):
        p = self.store.project
        if not p.path:
            return self.save_as()
        try:
            p.save(p.path, self.thumbnail_png())
        except Exception as e:
            QMessageBox.critical(self, 'Could not save', str(e))
            return False
        self.store.undo.setClean()
        self.ctx.automation.on_saved(p.path)        # also a save of an unchanged project (deduplicated by saved time)
        self.add_recent(p.path)
        self.set_project_meta()
        self.msg(f'Saved {os.path.basename(p.path)}')
        return True

    def save_as(self):
        p = self.store.project
        start = p.path or os.path.join(self.ctx.settings.value('dir/projects', os.path.expanduser('~')), f'{p.name}.vantage')
        from ..core import project_dir as PD
        folder_filter = f'{PD.DIALOG_TEXT} (*.vantage.d)'
        path, chosen = QFileDialog.getSaveFileName(self, 'Save project as', start,
                                                   f'Vantage project (*.vantage);;{folder_filter}')
        if not path:
            return False
        if chosen == folder_filter or PD.wants_dir(path):
            path = PD.default_dir_for(path[:-len('.vantage')] if path.endswith('.vantage') else path)
        elif not path.endswith('.vantage'):
            path += '.vantage'
        was = (p.path, p.name)
        p.path = path
        p.name = PD.name_from_path(path)
        self.ctx.settings.setValue('dir/projects', os.path.dirname(path))
        if self.save():
            return True
        p.path, p.name = was                    # nothing was written there: Save keeps going to the file it had
        self.set_project_meta()
        return False

    def import_layout(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Import layout', os.path.expanduser('~'), 'Layouts (*.csv *.json)')
        if not path:
            return
        from .dialogs.misc import import_layout_file
        try:
            cams = import_layout_file(path, self.store.project)
        except Exception as e:
            QMessageBox.critical(self, 'Could not import layout', str(e))
            return
        v = Variant(name=os.path.splitext(os.path.basename(path))[0])
        v.cameras = cams
        samples.link_pairs(v)

        def fn(pj):
            pj.variants.append(v)
            pj.active_uid = v.uid
        self.store.edit('variants', fn, f'Imported layout {v.name} ({len(cams)} cameras)')
        self._fill_variant_combo()

    def project_settings(self):
        from .dialogs.misc import ProjectSettingsDialog
        run_modal(ProjectSettingsDialog(self.ctx, self))

    def toggle_assistant(self):
        d = self.docks['assistant']
        if d.isVisible() and self.side_panel.mode() == 'assistant' and self.assistant_panel.composer.edit.hasFocus():
            d.hide()
            return
        self.show_assistant()

    def toggle_terminal(self):
        """Ctrl+`: Claude Code in the side panel (its terminal), or back to the window when it has focus."""
        d = self.docks['assistant']
        v = self.terminal_panel.view
        if d.isVisible() and self.side_panel.mode() == 'claude' and v is not None and v.hasFocus():
            d.hide()
            return
        if not d.isVisible():
            d.show()
        d.raise_()
        self.side_panel.set_mode('claude')

    def show_assistant(self):
        d = self.docks['assistant']
        self.side_panel.set_mode('assistant', start=False)
        if not d.isVisible():
            d.show()
            self.resizeDocks([d], [420], Qt.Orientation.Horizontal)
        d.raise_()
        self.assistant_panel.composer.edit.setFocus()

    def ask_assistant(self, text):
        """Open the assistant and ask (from the Issues list, the command palette)."""
        self.show_assistant()
        self.assistant_panel.ask(text)

    def preferences(self):
        from .dialogs.misc import PreferencesDialog
        run_modal(PreferencesDialog(self.ctx, self))

    def show_start(self):
        from .dialogs.start import StartWindow
        w = StartWindow(self.ctx.settings, parent=self)
        if run_modal(w) and w.choice:
            kind, val = w.choice
            if kind == 'open':
                self.open_project(val)
            elif kind == 'template':
                self.new_from_template(val)
            elif kind == 'new':
                self.new_project()
            elif kind == 'model':
                gen = self.store.generation
                self.new_project()
                if self.store.generation != gen:        # Cancel at "Save changes first?" keeps the project as it was
                    self.import_vehicle(path=val)

    # ------------------------------------------------------------------ vehicle / modules / dialogs
    def import_vehicle(self, path=None, step=0, reuse=False, paint=None, library=None):
        from .dialogs.import_wizard import ImportWizard
        wiz = ImportWizard(self.ctx, self, path=path, step=step, reuse=reuse, paint=paint, library=library)
        run_modal(wiz)                              # (a loaded mesh is large: the wizard goes with it)

    def download_vehicle_model(self, key, ask=True, done=None):
        """Download a library vehicle's 3D model from its publisher (after the user agrees to its licence and the
        download), then open it in the import wizard with the vehicle's stated dimensions for the spec check."""
        from ..core import vehicles as VL
        lv = VL.resolve(key)
        if lv is None or lv.model3d is None:
            self.msg('That vehicle has no 3D model Vantage may download.')
            return
        m3 = lv.model3d
        if ask:
            r = QMessageBox.question(
                self, 'Download 3D model',
                f'Download the {lv.title} model ({m3.size_mb:.0f} MB) from\n{m3.url}?\n\nLicence: {m3.licence}\n'
                f'{m3.attribution}\n\n{m3.note}\n\nThe licence grants no trademark right. The file is kept in '
                f'{VL.cache_dir()} and opened in the import wizard.')
            if r != QMessageBox.StandardButton.Yes:
                return
        def work(progress, cancel):
            return VL.download_model(lv)

        def got(path):
            if path is None:                            # cancelled in the job centre
                self.msg(f'The download of the {lv.title} model was cancelled.', 4000)
                return
            self.msg(f'Downloaded the {lv.title} model.', 4000)
            if done is not None:
                done(path)
            else:
                self.import_vehicle(path, library=lv)

        def failed(message):                            # DownloadError, OSError: shown, nothing changed
            why = message.splitlines()[0].split(': ', 1)[-1]
            self.msg(f'Could not download the {lv.title} model: {why}', 8000)
            QMessageBox.warning(self, 'Download 3D model', f'Could not download the {lv.title} model:\n{why}')
        # a job of the window (it is in the job centre), not bound to the project: the file is kept either way
        self.jobman.start(f'Downloading the {lv.title} model', work, got, failed, kind='vehicle_download')
        self.msg(f'Downloading the {lv.title} model…', 120000)

    def spec_check(self):
        from .dialogs.misc import SpecDialog
        run_modal(SpecDialog(self.ctx, self))

    def edit_module(self, mid, lid):
        if not mid or not lid:
            self.msg('Select a camera or a library lens first.')
            return
        from .dialogs.module_editor import ModuleEditor
        run_modal(ModuleEditor(self.ctx, mid, lid, self))

    # ------------------------------------------------------------------ renders
    def _render_target(self):
        page = self.page_name()
        if page == 'camviews' and 'camviews' in self._page_widgets:
            return self._page_widgets['camviews'].bowl
        pane = self.viewarea.active
        return pane.vp3d if pane is not None else None

    def render_image(self, path=None, scale=None, transparent=False):
        vp = self._render_target()
        if vp is None:
            self.msg('No 3D view to render.')
            return None
        if scale is None:
            from PyQt6.QtWidgets import QInputDialog
            items = [f'{k}× · {vp.width() * k} × {vp.height() * k} px' for k in (1, 2, 3, 4)]
            ch, ok = QInputDialog.getItem(self, 'Render image', 'Size', items, 1, False)
            if not ok:
                return None
            scale = items.index(ch) + 1
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Render image', f'{self.store.project.name}-3d.png',
                                                  'PNG (*.png);;JPEG (*.jpg)')
        if not path:
            return None
        img = vp.render_image(scale, transparent=transparent)
        if not img.save(path):
            QMessageBox.critical(self, 'Render image', f'Could not write {path}')
            return None
        self.msg(f'Rendered {img.width()} × {img.height()} px to {path}', 6000)
        return path

    def turntable(self, path=None, frames=None, scale=1.0, fps=30, progress=None):
        """Orbit the active 3D view once around its target and write the frames as an MP4 (with ffmpeg) or PNGs."""
        import shutil
        import subprocess
        import tempfile
        vp = self._render_target()
        if vp is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Turntable video', f'{self.store.project.name}-turntable.mp4',
                                                  'MP4 video (*.mp4);;PNG frames (folder) (*)')
        if not path:
            return None
        n = int(frames or 8 * fps)
        cam0 = vp.cam.copy()
        vp.cam.custom = None
        tmp = tempfile.mkdtemp(prefix='vantage-turntable-', dir=os.path.dirname(os.path.abspath(path)))
        try:
            for i in range(n):
                vp.cam.az = cam0.az + 360.0 * i / n
                img = vp.render_image(scale)
                w, h = img.width() // 2 * 2, img.height() // 2 * 2       # even sizes for H.264
                img.copy(0, 0, w, h).save(os.path.join(tmp, f'f{i:05d}.png'))
                if progress:
                    progress((i + 1) / n)
                QApplication.processEvents()
            from ..sysenv import system_env
            ff = shutil.which('ffmpeg')
            if path.lower().endswith('.mp4') and ff:
                r = subprocess.run([ff, '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(tmp, 'f%05d.png'),
                                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-movflags', '+faststart', path],
                                   capture_output=True, text=True, env=system_env())
                if r.returncode != 0:
                    raise RuntimeError(r.stderr.strip()[-300:])
                out = path
            else:
                out = os.path.splitext(path)[0] + '-frames'
                if os.path.exists(out):
                    shutil.rmtree(out)
                shutil.move(tmp, out)
                tmp = None
        except Exception as e:
            QMessageBox.critical(self, 'Turntable video', str(e))
            return None
        finally:
            vp.cam = cam0
            vp.update()
            if tmp and os.path.isdir(tmp):
                shutil.rmtree(tmp, ignore_errors=True)
        self.msg(f'Wrote {out} ({n} frames)', 6000)
        return out

    # ------------------------------------------------------------------ unit lens calibration
    def lens_calibration(self, uid=None):
        from .dialogs.lens_calib_dialog import LensCalibDialog
        if not self.store.variant.cameras:
            self.msg('This variant has no cameras.')
            return None
        d = LensCalibDialog(self.ctx, uid, self)
        d.show()
        self._calib_dialog = d
        return d

    def pan_calibration(self, uid=None):
        from .dialogs.pan_calib_dialog import open_pan_calibration
        return open_pan_calibration(self, uid)

    def import_calibrations(self, paths=None):
        from .dialogs.lens_calib_dialog import ImportCalibDialog
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, 'Import unit calibrations', os.path.expanduser('~'),
                                                    'Calibration files (*.yaml *.yml *.xml *.json *.pto *.pts);;'
                                                    'All files (*)')
        if not paths:
            return None
        d = ImportCalibDialog(self.ctx, paths, self)
        d.show()
        self._import_calib_dialog = d
        return d

    def import_stitcher(self, path=None):
        from .dialogs.lens_calib_dialog import open_stitcher_import
        return open_stitcher_import(self, path)

    def camera_labels(self):
        from .dialogs.lens_calib_dialog import open_camera_labels
        return open_camera_labels(self)

    def export_calibrations(self, path=None):
        from ..core.calib import to_json
        cams = [c for c in self.store.variant.cameras if c.calib]
        if not cams:
            self.msg('No camera in this variant has a unit calibration.')
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Export unit calibrations', 'unit-calibrations.json', 'JSON (*.json)')
        if not path:
            return None
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(to_json(self.store.project, cams))
        self.msg(f'Wrote {len(cams)} unit calibration(s) to {path}')
        return path

    def clear_calibration(self):
        from .dialogs.lens_calib_dialog import apply_calibrations
        cams = [c for c in self.store.selected_cams() if c.calib] if self.store.selected else []
        if not cams:
            self.msg('Select a camera that has a unit calibration.')
            return
        apply_calibrations(self.ctx, {c.uid: {} for c in cams},
                           f'Cleared the unit calibration of {", ".join(c.tag for c in cams)}')
        self.msg(f'{", ".join(c.tag for c in cams)} use the library lens again')

    def import_module(self):
        from .dialogs.module_editor import ModuleEditor
        p = self.store.project
        mid = next(iter(p.modules))
        lid = next(iter(p.lenses))
        dlg = ModuleEditor(self.ctx, mid, lid, self, start_import=True)
        run_modal(dlg)

    def delete_lens(self, lid):
        p = self.store.project
        used = [c.tag for v in p.variants for c in v.cameras if c.lens_id == lid]
        if used:
            self.msg(f'In use by {", ".join(used[:6])}. Change those cameras first.')
            return
        self.store.edit('library', lambda pj: pj.lenses.pop(lid, None), 'Deleted lens')

    def edit_route(self, uid):
        from .dialogs.misc import RouteDialog
        run_modal(RouteDialog(self.ctx, uid, self))

    def custom_frame(self):
        from .dialogs.misc import CustomFrameDialog
        run_modal(CustomFrameDialog(self.ctx, self))

    def new_hardware(self, kind=None, spec=None):
        """Vehicle ▸ New custom hardware… (Camera ▸ New custom camera module…): the spec-sheet dialog."""
        from .dialogs.hardware_dialog import open_hardware_dialog
        return open_hardware_dialog(self, kind, spec)

    def compare_rigs(self):
        from .dialogs.rig_gap_dialog import RigGapDialog
        run_modal(RigGapDialog(self.ctx, self))

    def stream_foxglove(self, path=None):
        """Export ▸ Stream to Rerun / Foxglove ▸ Save the scene for Foxglove (MCAP)."""
        from ..core import viz_bridge as VB
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Save the scene for Foxglove', 'vantage_scene.mcap',
                                                  'MCAP (*.mcap)')
            if not path:
                return None
        out = VB.export_foxglove_mcap(self.store.project, self.ctx.analysis.engine, path,
                                      result=self.ctx.analysis.result)
        self.msg(f'Saved the scene for Foxglove: {os.path.basename(out)}', 6000)
        return out

    def stream_foxglove_live(self):
        """Start (or stop) a live Foxglove server with the scene (foxglove-sdk); says what to install otherwise."""
        from ..core import viz_bridge as VB
        live = getattr(self, '_foxglove_live', None)
        if live is not None:
            live.stop()
            self._foxglove_live = None
            self.msg('Stopped the Foxglove server.', 4000)
            return 'stopped'
        live, status = VB.serve_foxglove(self.store.project, self.ctx.analysis.engine, result=self.ctx.analysis.result)
        self._foxglove_live = live
        self.msg(status, 8000)
        return status

    def stream_rerun(self):
        """Send the scene to the Rerun viewer (rerun-sdk); says what to install otherwise."""
        from ..core import viz_bridge as VB
        status = VB.stream_rerun(self.store.project, self.ctx.analysis.engine, mode='spawn',
                                 result=self.ctx.analysis.result)
        self.msg(status, 8000)
        return status

    def export_dialog(self, preselect=None):
        from .dialogs.export_dialog import ExportDialog
        run_modal(ExportDialog(self.ctx, self, preselect=preselect))

    def open_carla_live(self):
        """Simulate ▸ CARLA live rig: the CARLA page, its live panel in view."""
        self.set_page('sim')
        pg = self.page('sim')
        live = getattr(pg, 'live', None)
        if live is not None:
            pg.show_live()
        return live

    def carla_user(self, asking: str = '') -> str:
        """What uses the CARLA server now, in words ('' when nothing): the CARLA page's recording or its live rig, a
        simulation campaign, critical targets in CARLA. A synchronous CARLA world takes one client stepping it, so
        each of them refuses to start while another runs (asking: the one asking, left out)."""
        pw = self._page_widgets
        sim = pw.get('sim')
        if asking != 'sim' and sim is not None and getattr(sim, 'busy', False):
            return 'A CARLA recording is running (Simulate ▸ CARLA): start when it is done.'
        live = getattr(sim, 'live', None) if sim is not None else None
        if asking != 'live' and live is not None and live.running:
            return 'The CARLA live rig is streaming: stop it first (Simulate ▸ CARLA ▸ Stop live).'
        for name, what in (('campaign', 'A simulation campaign is running'),
                           ('critical_carla', 'Critical targets in CARLA are running'),
                           ('experiments', 'A designed experiment with detection responses is running')):
            pg = pw.get(name)
            if asking != name and pg is not None and getattr(pg, 'busy', False) and \
                    (name != 'experiments' or getattr(pg, 'uses_carla', False)):
                return f'{what} on the CARLA server: start when it is done, or cancel it.'
        return ''

    def command_palette(self, prefix=''):
        from .dialogs.palette import CommandPalette
        run_modal(CommandPalette(self.ctx, self, prefix))

    def shortcuts(self):
        from .dialogs.misc import ShortcutsDialog
        run_modal(ShortcutsDialog(self, self))

    def help_topic(self, topic):
        from .dialogs.misc import HelpDialog
        run_modal(HelpDialog(topic, self))

    def about(self):
        from .dialogs.misc import AboutDialog
        run_modal(AboutDialog(self))

    def validate_models(self, folder=None, open_report=True, quick=False, models=()):
        """Help ▸ Validate the models: the validation suite (vantage.validation) in the background on a copy of the
        project (its vehicle and exports are checked too), the report into the working folder, then opened."""
        from .. import workdir
        from .. import validation as VA
        from ..core import provenance as PV
        project = self.store.project.snapshot()
        if folder is None:
            folder = workdir.project_dir(project, workdir.get(self.ctx.settings), 'validation',
                                         time.strftime('%Y%m%d-%H%M%S'))
        eng = self._shared_engine()
        st = VA.ValidationSettings.from_dict({'quick': bool(quick), 'models': list(models)})

        def work(progress, cancel):
            res = VA.run(project, eng, settings=st, progress=lambda f: progress(f, f'{f * 100:.0f} % of the checks'),
                         cancel=cancel)
            paths = PV.stamp_paths(VA.export(res, project, folder), project, folder)
            return res, paths

        def done(out):
            res, paths = out
            self.validation_report = os.path.join(folder, 'validation.html')
            text = (f'{res.passed} of {len(res.checks)} checks passed' + (' (cancelled)' if res.cancelled else '')
                    + f' · report in {folder}')
            self.store.project.add_log('validation', text)
            self.msg(text, 8000)
            if open_report and not res.cancelled and QGuiApplication.platformName() != 'offscreen':
                from PyQt6.QtCore import QUrl
                from PyQt6.QtGui import QDesktopServices
                QDesktopServices.openUrl(QUrl.fromLocalFile(self.validation_report))
        started = self.run_job('validation', 'Validating the models', work, done)
        if not started:
            self.msg('The models are being validated already', 4000)
        return started

    # ------------------------------------------------------------------ photos
    def load_photos(self):
        from ..core import photos as ph
        path = QFileDialog.getExistingDirectory(self, 'Choose a folder of photos (Cancel to pick a .zip)', os.path.expanduser('~'))
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, 'Choose a .zip of photos', os.path.expanduser('~'), 'Zip archives (*.zip)')
        if not path:
            return
        try:
            names = ph.list_frames(path)
        except Exception as e:
            QMessageBox.critical(self, 'Could not read photos', str(e))
            return
        if not names:
            QMessageBox.warning(self, 'No photos', 'No images (.jpg .png .bmp .webp .tif) were found there.')
            return
        data = ph.read_frame_bytes(path, names[0])
        img = QImage.fromData(data) if data else QImage()
        from ..core.project import PhotoSet, PhotoFrame

        def fn(p):
            old = p.photos
            ps = PhotoSet(source=path, width=img.width(), height=img.height(), f_px=1.2 * max(img.width(), 1), cx=img.width() / 2,
                          cy=img.height() / 2, method='', landmarks=dict(old.landmarks) or {k: list(v) for k, v in p.vehicle.landmarks.items()})
            same = [f.name for f in old.frames] == names
            ps.frames = old.frames if same and old.frames else [PhotoFrame(n) for n in names]
            if same:
                ps.f_px, ps.cx, ps.cy, ps.k1, ps.rms, ps.method, ps.solved_at = old.f_px, old.cx, old.cy, old.k1, old.rms, old.method, old.solved_at
            p.photos = ps
        self.store.edit('photos', fn, f'Loaded {len(names)} reference photos')
        self._photo_cache.clear()
        self.show_photo_page(True)

    def photo_image(self, k) -> QImage | None:
        from ..core import photos as ph
        ps = self.store.project.photos
        if not ps.frames or not (0 <= k < len(ps.frames)) or not ps.source:
            return None
        key = (ps.source, ps.frames[k].name)
        if key in self._photo_cache:
            return self._photo_cache[key]
        data = ph.read_frame_bytes(ps.source, ps.frames[k].name)
        img = QImage.fromData(data) if data else QImage()
        if len(self._photo_cache) > 40:
            self._photo_cache.clear()
        self._photo_cache[key] = img if not img.isNull() else None
        return self._photo_cache[key]

    def calibrate_photos(self):
        from ..core import photos as ph
        ps = self.store.project.photos
        if not ps.frames:
            self.msg('Load a photo spin set first.')
            return
        img = self.photo_image(ps.current)
        size = (img.width(), img.height()) if img is not None else None

        def fn(p):
            return ph.calibrate(p.photos, size)
        try:
            msg = self.store.edit('photos', fn, 'Calibrated reference photos')
        except Exception as e:
            QMessageBox.critical(self, 'Calibration failed', str(e))
            return
        self.msg(msg, 6000)

    def show_photo_page(self, on):
        if on:
            self.set_page('photo')
        elif self.page_name() == 'photo':
            self.set_page('viewports')

    def add_landmark(self):
        if self.page_name() != 'photo':
            self.set_page('photo')
        self.page('photo').start_landmark_pick()

    def load_cases(self):
        from .dialogs.loadcases_dialog import LoadCasesDialog
        d = LoadCasesDialog(self.ctx, self)
        d.show()
        self._load_dialog = d
        return d

    # ------------------------------------------------------------------ jobs (tolerance / optimiser)
    def run_tolerance(self, settings):
        from ..core.tolerance import run_monte_carlo
        if self.jobman.by_kind('tolerance') is not None:
            return
        project = self.store.project.snapshot()
        eng = self._shared_engine()

        def work(progress, cancel):
            return run_monte_carlo(eng, project, settings, progress=lambda f: progress(f, ''), cancel=cancel)
        self.run_job('tolerance', 'Tolerance study', work, self._tolerance_done)

    def _tolerance_done(self, result):
        if result is None:                          # cancelled before the first sample: nothing to show or log
            self.msg('Tolerance study cancelled')
            return
        self.page('tolerance').show_result(result)
        self.bottom.tolerance.show_result(result)
        n = len(result.blind)
        if getattr(result, 'cancelled', False):
            total = getattr(getattr(result, 'settings', None), 'samples', None) or '?'
            text = f'Tolerance study cancelled after {n} of {total} samples'
        else:
            text = f'Tolerance study finished · {n} samples in {result.seconds:.1f} s'
        self.store.project.add_log('tolerance', f'{text} · max {result.blind.max():.3f} m²')
        self.msg(text, 6000)

    def run_optimiser(self, settings, on_progress):
        from ..core.optimiser import Optimiser
        if self.jobman.by_kind('optimiser') is not None:
            return None
        project = self.store.project.snapshot()
        eng = self._shared_engine()
        opt = Optimiser(eng, project, settings)

        def work(progress, cancel):
            def prog(o):
                progress(o.generation / max(settings.generations, 1),
                         f'generation {o.generation} / {settings.generations}')
            opt.run(progress=prog, cancel=cancel)
            return opt

        def moved(frac, text=''):
            if on_progress:
                on_progress(opt)
        self.run_job('optimiser', 'Optimiser', work, self._optimiser_done, on_progress=moved)
        return opt

    def _optimiser_done(self, result):
        self.page('optimiser').finished(result)
        self.store.project.add_log('optimiser', f'{result.evals} evaluations · {len(result.front)} on the Pareto front')
        self.msg(f'Optimiser finished · {result.evals} layouts evaluated', 6000)

    def run_job(self, kind, title, fn, on_done, on_failed=None, *, on_progress=None, bound=False, lane='',
                owner=None):
        """A background job with the job bar and Cancel: fn(progress, cancel) -> result runs on a thread, then
        on_done(result) here (on_failed(message) when it raised). False, and nothing starts, while a job of this kind
        is running. It runs on the window's JobManager (self.jobman, ui/jobs.py). bound=True: the job belongs to the
        project open now; when another is opened it is cancelled and its result dropped (neither callback is
        called). The default leaves that to the caller, as before: a job whose on_done touches the project must pass
        it. lane: jobs of one lane run one at a time; on_progress(fraction, text) follows it here."""
        jobs = self.jobs

        def done(res):
            self._jobs_changed()                    # the job bar is put right before on_done (it may open a dialog)
            if on_done:
                on_done(res)
            jobs.done.emit(kind, res)

        def failed(m):
            self._jobs_changed()
            if on_failed:
                on_failed(m)
            jobs.failed.emit(kind, m)
            if job is not None and job.cancelled:
                self.msg(f'{title} cancelled')      # a cancel before the first sample is not a failure
            else:
                print(m)
                QMessageBox.critical(self, f'{title} failed', m.splitlines()[0])

        def moved(frac, text=''):
            jobs.progress.emit(kind, frac, text)
            if on_progress:
                on_progress(frac, text)
        job = self.jobman.start(title, fn, done, failed, kind=kind, owner=owner, on_progress=moved, lane=lane,
                                bound=bound, exclusive=True)
        return job is not None

    def _shared_engine(self):
        e = self.ctx.analysis.engine.share()
        e.vehicle_geom(self.store.project)      # built here (or found), so the worker thread starts on it
        return e

    def _jobs_changed(self):
        """The status bar's job list follows the JobManager: the first running job with its progress (the others
        counted beside it and named in the tooltip), the thin line under the toolbar, the state button."""
        if self._torn_down:
            return
        jobs = self.jobman.shown()
        if not self.jobman.jobs:
            self._job_timer.stop()
            self._studies_timer.start()             # a run has ended: the Studies count may have moved
        elif not self._job_timer.isActive():
            self._job_timer.start()
        if not jobs:
            for w in (self.job_label, self.job_bar, self.job_pct, self.job_cancel):
                w.hide()
            self.progress_line.hide()
            self._update_state()
            return
        job = jobs[0]
        more = len(jobs) - 1
        compact = self.compact is not None and self.compact.on
        full = job.label() + (f'  (+{more} more)' if more else '')
        self.job_label.setText(self.job_label.fontMetrics().elidedText(
            full, Qt.TextElideMode.ElideMiddle, JOB_LABEL_W_COMPACT if compact else JOB_LABEL_W))
        # the whole list, its label cut to fit the status bar
        self.job_label.setToolTip('\n'.join(f'{j.label()} · {j.frac * 100:.0f} %' for j in jobs))
        self.job_bar.setValue(int(job.frac * 1000))
        self.job_pct.setText(f'{job.frac * 100:.0f} %')
        self.job_cancel.setToolTip('Cancel' if not more else f'Cancel all {len(jobs)} jobs (each page has its own '
                                                             'Cancel)')
        for w in (self.job_label, self.job_bar, self.job_pct, self.job_cancel):
            w.show()
        if compact:
            self.job_bar.hide()                     # the percentage beside it says the same in less room
        self.progress_line.show()
        self.progress_line.raise_()
        self._place_progress()
        self.progress_line.setValue(int(job.frac * 1000))
        self._update_state()

    def cancel_jobs(self):
        self.jobman.cancel_all()


def install_excepthook(window):
    """The window keeps running after an error nobody caught (a slot or an event handler that raised): the whole
    traceback goes to the log (stderr), a line to the project's Log tab and the status bar, and nothing is asked.
    KeyboardInterrupt and SystemExit keep the behaviour they had (the hook that was there before). Returns the hook;
    the window puts the previous one back when it closes."""
    import sys
    import threading
    import weakref
    prev = sys.excepthook
    ref = weakref.ref(window)

    def hook(etype, value, tb):
        if etype is not None and issubclass(etype, (KeyboardInterrupt, SystemExit)):
            return prev(etype, value, tb)
        text = ''.join(traceback.format_exception(etype, value, tb))
        logging.getLogger('vantage').error('Unexpected error (the window keeps running):\n%s', text.rstrip())
        w = ref()
        if w is not None and threading.current_thread() is threading.main_thread():
            try:
                w.report_unhandled(etype, value, text)
            except Exception:                       # noqa: BLE001 — the hook itself must never raise
                pass
        return None
    hook.previous = prev
    sys.excepthook = hook
    window._excepthook = hook
    return hook


def _text_field(w) -> bool:
    """A widget the user types into: Esc there means "leave the field", not "leave the page"."""
    from PyQt6.QtWidgets import QAbstractSpinBox, QPlainTextEdit, QTextEdit
    if isinstance(w, (QLineEdit, QAbstractSpinBox)):
        return True
    if isinstance(w, (QTextEdit, QPlainTextEdit)):
        return not w.isReadOnly()
    return isinstance(w, QComboBox) and w.isEditable()


def new_project_prefs(project, settings):
    """A new project (blank, or from a template) with what Preferences says new projects get: the default units
    (Preferences ▸ Default units, saved as units/default, was never applied). A project opened from a file keeps its
    own."""
    u = str(settings.value('units/default', 'm') or 'm') if settings is not None else 'm'
    if u in ('m', 'mm'):
        project.units = u
    return project


def _teardown_of(steps):
    """The destroyed slot of a window: for one deleted without close() or deleteLater() (teardown() empties the list
    otherwise) it stops what is not a child of the window. Its widgets, its store and its jobs are gone by the time
    destroyed is announced, and they silence themselves (store._silencer). Holds the list, never the window."""
    def last(*_):
        while steps:
            try:
                steps.pop(0)()
            except Exception:                       # noqa: BLE001 — each of the rest still gets its turn
                traceback.print_exc()
    return last


def _dot_icon(color):
    from PyQt6.QtGui import QPainter, QColor
    pm = QPixmap(8, 8)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(1, 1, 6, 6)
    p.end()
    return QIcon(pm)


def _spec_from_vehicle(v):
    from ..core.bodygen import template_spec
    s = template_spec('sedan')
    m = v.measured()
    s.length = m.get('Length', s.length)
    s.width = m.get('Width', s.width)
    s.height = m.get('Height', s.height)
    s.rear_overhang = -m.get('rear_x', -s.rear_overhang)
    return s


MainWindow.PAGE_DOCKS.update({p['key']: tuple(p.get('docks', ())) for p in _PAGES17 + _PAGES18 + _PAGES19})
MainWindow.PAGE_DOCKS.update({k: () for k in WINDOW_PAGES})
