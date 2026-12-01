"""The window's compact layout, for a small screen (a laptop in a vehicle: 1024 × 600).

At that size the full layout leaves the 3D view a strip: two columns of docks beside it, the analysis panels under it
and a toolbar wider than the window. The compact layout keeps everything reachable and gives the room back:

- the Outliner and the Library share one column as tabs, and so do the Inspector and the Camera view (narrower too);
- the analysis panels under the view collapse to their row of tabs: a click on a tab opens them, a click on the open
  tab closes them again (anything that shows a tab from elsewhere, like an Issues row's Show, opens them as well);
- the toolbar's search field goes (the command palette is still Ctrl+K and Edit ▸ Command palette), the variant
  picker narrows, and the status bar drops what it says twice (the analysis time, the job's progress bar);
- the 3D view's "Legend and live metrics" card starts folded (open it with a click on its title): compact has a
  state of its own for it (view/hud_open_compact), and the full layout's comes back when compact ends.

A study page needs nothing changed: its Run, status line and out-of-date badge sit in the footer of its side panel,
outside what scrolls, so they stay in view at any height.

View ▸ Compact layout chooses Automatic (below AUTO_W × AUTO_H), Always or Never; the choice is kept in the settings
(ui/compact). The window calls apply() when it is resized."""
from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal

AUTO_W, AUTO_H = 1280, 720      # automatic: compact when the window is narrower or lower than this
MODES = ('auto', 'on', 'off')
MODE_TEXT = {'auto': 'Automatic', 'on': 'Always', 'off': 'Never'}
KEY = 'ui/compact'
LEFT_W, RIGHT_W = 200, 270      # the dock columns' widths when compact (250 and 312 otherwise)
BOTTOM_OPEN_H = 190
VARIANT_W = (160, 130)          # the variant picker's width: full, compact
QWIDGETSIZE_MAX = 16777215


class CompactLayout(QObject):
    changed = pyqtSignal(bool)              # the layout went compact (True) or back

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        mode = str(window.ctx.settings.value(KEY, 'auto') or 'auto')
        self.mode = mode if mode in MODES else 'auto'
        self.on = False
        self.bottom_open = False            # compact: the analysis panels are open (else only their tabs show)
        self._timer = QTimer(self)          # apply() once the resize that asked for it is over
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.apply)
        tabs = window.bottom.tabs
        tabs.tabBarClicked.connect(self._tab_clicked)
        tabs.currentChanged.connect(self._tab_changed)

    # ------------------------------------------------------------------ the choice
    def wanted(self) -> bool:
        if self.mode == 'on':
            return True
        if self.mode == 'off':
            return False
        w = self.win
        return w.width() < AUTO_W or w.height() < AUTO_H

    def set_mode(self, mode):
        """'auto', 'on' or 'off' (View ▸ Compact layout), kept in the settings."""
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.win.ctx.settings.setValue(KEY, mode)
        self.apply()

    def later(self):
        """From the window's resizeEvent: looked at once the resize is done."""
        if not self._timer.isActive():
            self._timer.start()

    def apply(self) -> bool:
        """Go compact or back when the choice and the window's size say so; True when the layout changed."""
        w = self.win
        if sip.isdeleted(w) or getattr(w, '_torn_down', False):
            return False
        want = self.wanted()
        if want == self.on:
            return False
        self.on = want
        if want:
            self._enter()
        else:
            self._leave()
        w._jobs_changed()                   # the status bar's job list has a compact form
        for pane in getattr(getattr(w, 'viewarea', None), 'panes', ()):     # the 3D view's card folds or unfolds
            vp = getattr(pane, 'vp3d', None)
            if vp is not None:
                vp.update()
        self.changed.emit(want)
        return True

    # ------------------------------------------------------------------ the two layouts
    def dock_widths(self) -> tuple:
        return (LEFT_W, RIGHT_W) if self.on else (250, 312)

    def _enter(self):
        w, d = self.win, self.win.docks
        w.tabifyDockWidget(d['outliner'], d['library'])
        w.tabifyDockWidget(d['inspector'], d['camview'])
        for k in ('outliner', 'inspector'):         # the tab in front: the one used most
            if not d[k].isHidden():
                d[k].raise_()
        w._search_action.setVisible(False)
        w.variant_combo.setFixedWidth(VARIANT_W[1])
        w.time_label.hide()
        w.coord_label.setMinimumWidth(150)
        self.bottom_open = False
        self._bottom()
        w._restore_dock_sizes()

    def _leave(self):
        w, d = self.win, self.win.docks
        V, H = Qt.Orientation.Vertical, Qt.Orientation.Horizontal
        vis = {k: not d[k].isHidden() for k in ('outliner', 'library', 'inspector', 'camview')}
        # out of the tabs: a dock split off a tabbed one only becomes another tab, so the second one of each pair
        # is taken out of the window and put back under the first
        for first, second, area in (('outliner', 'library', Qt.DockWidgetArea.LeftDockWidgetArea),
                                    ('inspector', 'camview', Qt.DockWidgetArea.RightDockWidgetArea)):
            w.removeDockWidget(d[second])
            w.addDockWidget(area, d[second])
            w.splitDockWidget(d[first], d[second], V)
        for k, on in vis.items():
            d[k].setVisible(on)
        w._search_action.setVisible(True)
        w.variant_combo.setFixedWidth(VARIANT_W[0])
        w.time_label.show()
        w.coord_label.setMinimumWidth(200)
        w.bottom.stack.setVisible(True)
        bd = d['bottom']
        bd.setMaximumHeight(QWIDGETSIZE_MAX)
        w.resizeDocks([d['outliner'], d['inspector']], [250, 312], H)
        w.resizeDocks([d['outliner'], d['library']], [560, 240], V)
        w.resizeDocks([d['inspector'], d['camview']], [600, 200], V)
        w.resizeDocks([bd], [210], V)

    # ------------------------------------------------------------------ the analysis panels as a row of tabs
    def set_bottom_open(self, on):
        """Compact: open the analysis panels under the view, or leave only their tabs."""
        self.bottom_open = bool(on)
        if self.on:
            self._bottom()

    def _bottom(self):
        w = self.win
        bd, panel = w.docks['bottom'], w.bottom
        panel.stack.setVisible(self.bottom_open)
        if self.bottom_open:
            bd.setMaximumHeight(QWIDGETSIZE_MAX)
            w.resizeDocks([bd], [BOTTOM_OPEN_H], Qt.Orientation.Vertical)
        else:
            bd.setMaximumHeight(max(panel.tabs.sizeHint().height(), 22) + 2)

    def _tab_clicked(self, index):
        if not self.on or index < 0:
            return
        tabs = self.win.bottom.tabs
        if not self.bottom_open:
            self.set_bottom_open(True)
        elif index == tabs.currentIndex():
            self.set_bottom_open(False)             # a click on the open tab closes the panels

    def _tab_changed(self, index):
        if self.on and not self.bottom_open:
            self.set_bottom_open(True)              # a tab shown from elsewhere (an Issues row, the Window menu)
