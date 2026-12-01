"""The first-run tour: six steps that point at the real widgets of the window, one sentence each.

Shown once on the first start (the app asks MainWindow.offer_tour(); a window built by a test, the self-test, a batch
run or the MCP server never shows it), and again from Help ▸ Show the tour. It does not block anything: the card is a
child of the window (no dialog, no event loop of its own), the highlighted widget stays usable, and Skip, Esc on the
card or a click on its close button ends it. A step whose widget is not there (a hidden dock, a page that cannot be
built) is left out.

The setting tour/seen is written when the tour is finished, or skipped with "Do not show again" ticked."""
from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QVBoxLayout, QWidget

from .theme import STATUS, THEME
from .widgets import button, label

SEEN_KEY = 'tour/seen'
CARD_W = 340


class Step:
    """One step: where it points and what it says. target(window) -> a widget, or (widget, QRect in it), or None when
    there is nothing to point at (the step is left out); prepare(window) runs first (opens the page it talks
    about)."""

    def __init__(self, key, title, text, target, prepare=None):
        self.key, self.title, self.text, self.target, self.prepare = key, title, text, target, prepare


def _menu_rect(win, title):
    mb = win.menuBar()
    for act in mb.actions():
        if act.text().replace('&', '') == title:
            return mb, mb.actionGeometry(act)
    return None


def _pages_target(win):
    """The menus that open the pages: Analysis to Simulate, as one rectangle."""
    mb = win.menuBar()
    rects = [mb.actionGeometry(a) for a in mb.actions() if a.text().replace('&', '') in ('Analysis', 'Calibrate',
                                                                                         'Simulate')]
    if not rects:
        return None
    r = rects[0]
    for x in rects[1:]:
        r = r.united(x)
    return mb, r


def _open_study(win):
    win.set_page('risk_coverage')


def _study_target(win):
    pg = win._page_widgets.get('risk_coverage')
    return getattr(pg, 'footer', None)


def _open_issues(win):
    win.set_page('viewports')
    win.docks['bottom'].show()
    win.bottom.show_tab('issues')
    compact = getattr(win, 'compact', None)
    if compact is not None and compact.on:
        compact.set_bottom_open(True)


def _issues_target(win):
    return win.docks.get('bottom')


def _assistant_target(win):
    return win.toolbar.widgetForAction(win.actions_by_id['assistant'])


STEPS = (
    Step('pages', 'Pages', 'Every study has a page of its own: the Analysis, Calibrate and Simulate menus open them, '
                           'and Esc comes back to the 3D view.', _pages_target),
    Step('study', 'Run and the out-of-date mark',
         'On a study page the settings are on the left and Run works the study out; a yellow line under the status '
         'says when the result is older than the design.', _study_target, _open_study),
    Step('issues', 'Issues', 'The Issues tab lists what the checks found in the design, the most serious first; '
                             'Show goes to the place.', _issues_target, _open_issues),
    Step('studies', 'Studies', 'Studies lists every study, says which results are out of date and runs the ones '
                               'that need nothing from you; Jobs beside it shows what is running.',
         lambda win: win.studies_btn),
    Step('assistant', 'Assistant', 'The assistant answers questions about this design and proposes changes, which '
                                   'you apply or discard (Ctrl+J).', _assistant_target),
    Step('export', 'Exports', 'Export writes the mount sheet, the report and the calibration files into a folder '
                              'you choose; each study page has an Export… button for its own result.',
         lambda win: _menu_rect(win, 'Export')),
)


class Ring(QWidget):
    """The highlight around the widget a step points at: drawn over the window, never in the way of the mouse."""

    def __init__(self, window):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.hide()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(QColor(STATUS['warning']), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 4, 4)
        p.end()


class Card(QFrame):
    """The step's text with Back / Next / Skip."""

    def __init__(self, window):
        super().__init__(window)
        self.setObjectName('tourCard')
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        self.setFixedWidth(CARD_W)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        top = QHBoxLayout()
        self.title = label('', bold=True)
        self.count = label('', muted=True, small=True)
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.count)
        lay.addLayout(top)
        self.text = label('', wrap=True)
        lay.addWidget(self.text)
        self.again = QCheckBox('Do not show again')
        self.again.setToolTip('Help ▸ Show the tour brings it back at any time')
        lay.addWidget(self.again)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.b_skip = button('Skip', 'ghost', None, 'End the tour')
        self.b_back = button('Back')
        self.b_next = button('Next', 'primary')
        row.addWidget(self.b_skip)
        row.addStretch(1)
        row.addWidget(self.b_back)
        row.addWidget(self.b_next)
        lay.addLayout(row)
        self.restyle()
        self.hide()

    def restyle(self):
        self.setStyleSheet(f'QFrame#tourCard {{ background: {THEME.tok["raised"]}; border: 1px solid '
                           f'{THEME.tok["strong"]}; border-radius: 6px; }}')


class Tour(QObject):
    """The tour of one window. start() shows the first step that has something to point at; active says whether it
    is up; step is the Step shown (None when it is not)."""

    def __init__(self, window, steps=STEPS):
        super().__init__(window)
        self.win = window
        self.steps = tuple(steps)
        self.index = -1
        self.active = False
        self.card = Card(window)
        self.ring = Ring(window)
        self.card.b_next.clicked.connect(self.next)
        self.card.b_back.clicked.connect(self.back)
        self.card.b_skip.clicked.connect(self.skip)
        self._where = None                  # (widget, rect) of the step shown
        self._placing = False
        self._settle = QTimer(self)         # a page just opened is laid out a moment later: placed again then
        self._settle.setSingleShot(True)
        self._settle.setInterval(150)
        self._settle.timeout.connect(self.place)
        window.installEventFilter(self)

    @property
    def step(self):
        return self.steps[self.index] if self.active and 0 <= self.index < len(self.steps) else None

    # ------------------------------------------------------------------ moving
    def start(self) -> bool:
        """Show the tour from its first step; False when no step has anything to point at."""
        self.active = True
        self.card.again.setChecked(False)
        if not self._show(0, +1):
            self._end()
            return False
        return True

    def next(self):
        if not self.active:
            return
        if not self._show(self.index + 1, +1):
            self.finish()

    def back(self):
        if self.active:
            self._show(self.index - 1, -1)

    def skip(self):
        """End the tour now. It comes back on the next start unless "Do not show again" is ticked."""
        if self.card.again.isChecked():
            self._seen()
        self._end()

    def finish(self):
        """The last step's Done: the tour has been seen."""
        self._seen()
        self._end()

    def _seen(self):
        self.win.ctx.settings.setValue(SEEN_KEY, True)

    def _end(self):
        self.active = False
        self.index = -1
        self._where = None
        self._settle.stop()
        for w in (self.card, self.ring):
            if not sip.isdeleted(w):
                w.hide()

    def close(self):
        """The window is going."""
        self._end()
        try:
            self.win.removeEventFilter(self)
        except RuntimeError:
            pass

    # ------------------------------------------------------------------ one step
    def _resolve(self, step):
        """(widget, rect in it or None for the whole of it) the step points at, or None: a missing, deleted or
        hidden widget leaves the step out."""
        try:
            if step.prepare is not None:
                step.prepare(self.win)
            t = step.target(self.win)
        except Exception:                                        # noqa: BLE001 — a step that cannot be shown
            return None
        if t is None:
            return None
        w, r = t if isinstance(t, tuple) else (t, None)
        if w is None or sip.isdeleted(w) or not w.isVisibleTo(self.win):
            return None
        whole = r if r is not None else w.rect()
        return (w, r) if whole.isValid() and not whole.isEmpty() else None

    def _show(self, index, direction) -> bool:
        """Show the step at index, or the next one in that direction that has a target; False past either end."""
        while 0 <= index < len(self.steps):
            where = self._resolve(self.steps[index])
            if where is not None:
                self.index, self._where = index, where
                self._draw()
                return True
            index += direction
        return False

    def _draw(self):
        step = self.steps[self.index]
        c = self.card
        c.title.setText(step.title)
        c.text.setText(step.text)
        c.count.setText(f'{self.index + 1} of {len(self.steps)}')
        c.b_back.setEnabled(self.index > 0)
        c.b_next.setText('Done' if self.index == len(self.steps) - 1 else 'Next')
        c.adjustSize()
        self.place()
        self.ring.show()
        self.ring.raise_()
        c.show()
        c.raise_()
        self._settle.start()

    def place(self):
        """The ring round the target and the card beside it (under it, else over it, else inside it), in the
        window."""
        if not self.active or self._where is None or self._placing:
            return
        w, r = self._where
        if sip.isdeleted(w):
            self.next()
            return
        self._placing = True
        try:
            self._place(w, r)
        finally:
            self._placing = False

    def _place(self, w, r):
        win = self.win
        r = r if r is not None else w.rect()    # the whole widget: its size as it is now
        top_left = w.mapTo(win, r.topLeft())
        target = QRect(top_left, r.size()).intersected(win.rect())
        ring = target.adjusted(-3, -3, 3, 3).intersected(win.rect())
        self.ring.setGeometry(ring)
        card = self.card
        cw, ch = card.width(), card.sizeHint().height()
        card.resize(cw, ch)
        x = min(max(target.left(), 8), max(win.width() - cw - 8, 8))
        if target.bottom() + 10 + ch <= win.height() - 8:
            y = target.bottom() + 10
        elif target.top() - 10 - ch >= 8:
            y = target.top() - 10 - ch
        else:                                   # a target as tall as the window: the card inside it, at its top
            y = max(target.top() + 10, 8)
            x = min(max(target.right() - cw - 10, 8), max(win.width() - cw - 8, 8))
        card.move(QPoint(x, y))

    def eventFilter(self, obj, e):
        if self.active and obj is self.win and e.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self.place()
        return False


def seen(settings) -> bool:
    return bool(settings.value(SEEN_KEY, False, type=bool))
