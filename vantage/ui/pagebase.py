"""The base of a study page: one place for the shell, the run, the staleness and the tear-down that every page of
ui/workspaces used to write for itself.

A page says what it reads and how to work its result out; the base does the rest:

    class MyPage(PageBase):
        title = 'My study'
        blurb = 'One or two plain sentences under the title.'
        depends = {Section.VARIANT, Section.LIBRARY}       # the project sections the result reads
        settings_key = 'my_study'                          # project.analysis.my_study: the study's own settings

        def build_side(self, lay): ...                     # the settings (ui.widgets.Section rows) into the side panel
        def build_main(self): return widget                # everything right of it (or a list: one splitter pane each)
        def compute(self, snapshot, engine, progress, cancel): return MY.run(snapshot, engine, ...)   # worker thread
        def show_result(self, result): ...                 # main thread; result is None before the first run
        def write_export(self, result, folder): return MY.export(result, self.ctx.store.project, folder)

The base owns:
- the shell: a splitter with a side panel (heading, the settings in a scroll area that never cuts content off, and a
  footer with the progress, the status line, the out-of-date badge, Run, Cancel and Export that stays in view) and the
  main area in a scroll area, so a small window scrolls instead of squeezing widgets over each other;
- the key of a result: store.design_key(depends) and the study's settings (or the page's own key(), e.g. the core's
  cache_key). A result is kept with the key it was worked out for; when the key of the project as it is differs, the
  result is out of date and the badge shows ("For Variant A: run again"): a result of another design is never shown
  unmarked. `stale` and is_stale() say so (the assistant's page guide reads `stale`, `busy`, `result`, `b_run`,
  `b_export`);
- the run: a snapshot of the project, compute() on a worker thread through the window's JobManager (ui.jobs: it is in
  the status bar's job list, can be cancelled there and on the page, and its result is dropped when another project
  was opened meanwhile), a generation counter so an older run never overwrites a newer one, and for a cheap study
  (auto = True) a run by itself when the page shows and after edits while it shows;
- project_replaced (the result goes, the fields follow), the theme (the result is drawn again), and listen(signal,
  slot): connections that shutdown() disconnects, so nothing fires into a page whose window has closed.

A page may also write (all optional): progress_text(frac, text) (the status line while it runs), on_result(result)
(arrived, not yet held or drawn), on_done(result) (held and drawn), on_project_replaced(), on_theme_changed(); and
call drop_result() to forget what it holds. `display_keys` names the settings that only change how the result is
drawn; `stale_delay_ms` lets the look at an edit wait a moment; `restart_on_run` keeps Run enabled while a run is in
progress (otherwise Run is disabled until the run ends or is cancelled). A failed run shows a red line with the error
and a Copy button above the buttons, on every page.

SyncPage is the same for a study of a few milliseconds: compute() runs on the spot, on the live project, whenever
the page shows something older than the project.

See round7-notes/briefs18/pagebase-howto.md for converting a page."""
from __future__ import annotations

import time
import traceback

from PyQt6 import sip
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QProgressBar, QScrollArea, QSizePolicy,
                             QSplitter, QVBoxLayout, QWidget)

from .jobs import JobManager
from .store import Section, _frozen, is_study, study
from .theme import THEME
from .widgets import Note, StatusLine, button, fit_width, hline, hscroll, label

__all__ = ['PageBase', 'SyncPage', 'Section', 'study', 'scrolling', 'settings_panel', 'first_line']

SIDE_CAP = 560                  # px: a side panel grows to what its settings need up to this; past it, it scrolls
PLAIN_ERRORS = ('ValueError: ', 'RuntimeError: ')   # errors whose message is written for the user: shown without the class


def first_line(msg) -> str:
    """A failure as a page shows it: the first line of the error, without the class name of the errors that carry
    a message written for the user ('Nothing to simulate: …', not 'ValueError: Nothing to simulate: …'; the rule of
    the CARLA page, sim_ws.first_line). Other errors keep their class (a bare "'F'" says nothing without KeyError).
    The whole message and traceback stay in `error`, the tooltip and Copy."""
    first = str(msg).splitlines()[0] if msg and str(msg).strip() else 'unknown error'
    for k in PLAIN_ERRORS:
        if first.startswith(k) and len(first) > len(k):
            return first[len(k):]
    return first
RESERVED: tuple = ()            # the base's method names (filled in below): a page attribute must not take one


def scrolling(w: QWidget) -> QScrollArea:
    """w in a scroll area that gives it the whole viewport, and scroll bars once the viewport is smaller than w's
    layout allows: its children are never squeezed below their minimum, where they would overlap."""
    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.Shape.NoFrame)
    sc.setWidget(w)
    return sc


def settings_panel(body: QWidget, footer: QWidget | None = None, min_width: int = 280, cap: int = SIDE_CAP):
    """The side panel of a page that is not built on PageBase, as the base builds its own: `body` (the settings) in
    a scroll area that is as wide as they need (ui.widgets.fit_width: never cut off left or right, a scroll bar
    past `cap`) and at least `min_width`, and `footer` (the status line, Run, Export) under it, outside what
    scrolls, so it stays in view however short the window is. Returns the panel; its parts are panel.scroll,
    panel.body and panel.footer."""
    panel = QWidget()
    panel.setObjectName('panel')
    lay = QVBoxLayout(panel)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.Shape.NoFrame)
    sc.setWidget(body)
    sc.setMinimumWidth(min_width)
    fit_width(sc, cap)
    lay.addWidget(sc, 1)
    if footer is not None:
        lay.addWidget(footer)
    panel.scroll, panel.body, panel.footer = sc, body, footer
    return panel


class PageBase(QWidget):
    # ---- what a page declares
    title = ''                  # the side panel's heading
    subtitle = ''               # a few muted words to the right of it
    blurb = ''                  # one or two sentences under it
    depends = None              # {Section, study(key), …}: what the result reads; None = everything in the project
    settings_key = ''           # project.analysis.<settings_key>: the study's own settings ('' = none)
    study_id = ''               # the study's id in core.studies: settings_key is its slot there when not given here
    auto = True                 # works itself out when the page shows and after edits while it shows (cheap studies)
    auto_delay_ms = 400         # … this long after the last edit
    job_title = ''              # its name in the status bar's job list (default: title)
    job_kind = ''               # a name other code can ask the JobManager for ('' = none)
    job_lane = ''               # '' = runs at once; a lane name queues it behind the other jobs of that lane
    run_text, run_tip = 'Run', 'Run the study now'
    export_tip = ''
    export_caption = ''         # the folder dialog's title ("Export the power budget into")
    exported_text = ''          # the status-bar message after an export, with {folder}
    stale_suffix = ''           # words added to the status line while the result is out of date (the pages said
                                # "out of date" there before the badge; set it where a test or a habit wants it kept)
    has_run = True              # a Run button (and Cancel, and the progress line)
    has_export = True
    restart_on_run = False      # False: Run is disabled while a run is in progress (Cancel is beside it). True: Run
                                # stays enabled and a click abandons the run in progress and starts again
    stale_delay_ms = 0          # > 0: after an edit while the page shows, the look at the result (and a SyncPage's
                                # recomputation) waits this long, so whatever made the edit (a table cell still being
                                # committed) is done first; the fields and the badge follow at once
    display_keys = ()           # keys of the study's settings that only change how the result is drawn: changing one
                                # redraws and does not mark the result out of date (default key() only, with `depends`)
    side_min_width = 280        # the side panel is never narrower than this, nor than its content needs
    split_sizes = None          # the splitter's pane widths, side panel first
    scroll_main = True          # the main panes scroll when the window is too small for them
    honest_size = True          # the main window leaves this page's size policy and minimum alone

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self._check_reserved(instance=False)        # (before the first of those methods is called)
        self.ctx = ctx
        self.result = None
        self.busy = False
        self.status_text = ''
        self.error = ''                     # the last failure, whole (the status line shows its first line)
        self._gen = 0                       # bumped by every run, cancel and project replacement
        self._result_key = None             # the key the result was worked out for
        self._result_for = ('', '')         # … and the variant (uid, name), for the badge
        self._running_key = None
        self._job = None
        self._key_cache = None              # (store revision, key)
        self._fields_dirty = False          # an edit arrived while hidden: the fields follow when the page shows
        self._syncing = False               # the fields are being set from the project: their signals are not edits
        self._conns = []
        self._shut = False
        self._quiet_run = False             # the run in progress was started by the page itself
        self._extras = []                   # the jobs started with start_extra() that have not ended
        self.last_run_s = None              # how long the last run that returned a result took (the dashboard)
        self._run_t0 = 0.0
        self._display_seen = None           # the display-only settings as last drawn (display_keys)
        if self.study_id and not self.settings_key:             # the registry knows where the settings live
            from ..core import studies
            known = studies.get(self.study_id)
            self.settings_key = getattr(known, 'slot', None) or ''
        win = getattr(ctx, 'window', None)
        self.jobs = getattr(win, 'jobman', None) or JobManager(getattr(ctx, 'store', None), self)
        self.init_state()
        self.setObjectName('base')
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._build_shell()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(self.auto_delay_ms)
        self.timer.timeout.connect(self._auto_run)
        self._stale_timer = QTimer(self)    # stale_delay_ms: the look at an edit, a moment after it
        self._stale_timer.setSingleShot(True)
        self._stale_timer.timeout.connect(self._stale_check)
        self.listen(ctx.store.changed, self._store_changed)
        self.listen(ctx.store.project_replaced, self._project_replaced)
        self.listen(THEME.changed, self._theme_changed)
        self._sync()
        self.refresh()
        try:
            self._check_reserved()
        except TypeError:
            self.shutdown()                 # nothing of the store reaches a page that was refused
            raise

    def _check_reserved(self, instance=True):
        """A page attribute with the name of one of the base's methods (`self._shown = False`) would be called by
        the base and fail far from its cause (a TypeError printed from showEvent, and a page that never runs): say
        so here, where the page is built. The names are every method of PageBase and SyncPage (see the how-to)."""
        mine = set(dir(type(self)))
        for name in RESERVED:
            if name not in mine:
                continue                             # (a SyncPage method, and this is not one)
            if instance and name in self.__dict__ and not callable(self.__dict__[name]):
                raise TypeError(f'{type(self).__name__}.{name} is set to a {type(self.__dict__[name]).__name__}, '
                                f'but {name}() is a method of the page base (ui/pagebase.py): give the attribute '
                                f'another name')
            if hasattr(type(self), name) and not callable(getattr(type(self), name)):
                raise TypeError(f'{type(self).__name__}.{name} is not callable, but {name}() is a method of the '
                                f'page base (ui/pagebase.py): give the class attribute another name')

    # ================================================================== what a page writes
    def init_state(self):
        """Attributes the builders below need: called first, before any widget exists."""

    def build_side(self, lay: QVBoxLayout):
        """Add the settings to the side panel's scrolling layout (ui.widgets.Section rows; no margins are set)."""

    def build_main(self):
        """The page right of the side panel: a widget, or a list of widgets (one splitter pane each)."""
        return QWidget()

    def build_footer(self, row: QHBoxLayout):
        """More buttons for the footer, between Run / Cancel and Export."""

    def sync_settings(self):
        """Set the fields from the project's settings (after an edit, an undo, another project)."""

    def compute(self, snapshot, engine, progress, cancel):
        """The study, on a worker thread: snapshot is the project as it was when the run started (never the live
        one), engine a coverage engine of its own (engine_for), progress(fraction, text='') and cancel() -> bool.
        Touch no widget here and read nothing off the store. Return the result; None when cancel() stopped it."""
        raise NotImplementedError

    def show_result(self, result):
        """Draw the result (main thread). None: nothing has been worked out yet."""

    def write_export(self, result, folder) -> list:
        """Write the result's files into folder; the paths written."""
        return []

    def describe(self, result) -> str:
        """The status line once a result is in."""
        return ''

    def running_text(self, snapshot) -> str:
        return 'Working…'

    def on_current(self, result):
        """A result that is of the project as it is has just come in (before it is drawn)."""

    def progress_text(self, frac, text):
        """The status line while the run reports progress(frac, text): a string to show, or None to leave what is
        there. By default the text the study reports (which step it is at), when it reports one."""
        return text or None

    def extra_busy(self) -> bool:
        """Other work of this page that Cancel should stop (a download, a drive, a reading of a file) is going:
        Cancel shows while this or a run is. By default: a job started with start_extra() is queued or running. A
        page with work of another kind returns True for it and stops it in its cancel()."""
        return any(j.active for j in self._extras)

    def should_auto(self) -> bool:
        """Does the page run its study by itself now (when it shows, after an edit while it shows)? By default the
        class's `auto`. A page whose study is only sometimes quick enough answers here (auto while the last run took
        under a second, say); `auto` as a property works too."""
        return bool(self.auto)

    def on_result(self, result):
        """A run of this page has returned a result (never None): called before it is held, described and drawn,
        whether or not the design moved on meanwhile. For state the drawing needs (a scan kept for the next run)."""

    def on_done(self, result):
        """A run's result is held and drawn (after on_current and show_result). For what follows a run: a message,
        a view switched to the new result."""

    def on_project_replaced(self):
        """Another project was opened: the base has dropped the result; drop the page's own state of the old project
        here (called before the fields are set from the new one and the page is drawn empty)."""

    def on_theme_changed(self):
        """The theme changed: drop what was rendered in the old colours (called before the result is drawn again)."""

    def engine_for(self, snapshot):
        """The coverage engine compute() gets, made on the main thread: the window's shared one (its occlusion maps
        are reused), else a share of the analysis engine; None when neither can be had."""
        win = getattr(self.ctx, 'window', None)
        try:
            if win is not None and hasattr(win, '_shared_engine'):
                return win._shared_engine()
            return self.ctx.analysis.engine.share()
        except Exception:                                        # noqa: BLE001 — the study makes its own
            return None

    def key(self):
        """Everything the result depends on, as a value to compare: by default the design key of `depends` and the
        study's settings. A page whose core module has a cache key returns that instead (it is then looked at after
        every edit while the page shows, whatever `depends` says)."""
        return (self.ctx.store.design_key(self.depends), _frozen(self._input_settings()))

    # ================================================================== settings
    def settings_dict(self):
        """The study's stored settings (project.analysis.<settings_key>), as they are."""
        if not self.settings_key:
            return None
        return getattr(self.ctx.store.project.analysis, self.settings_key, None)

    def _input_settings(self):
        """The stored settings without the display-only ones (display_keys): what the default key() compares."""
        d = self.settings_dict()
        if self.display_keys and isinstance(d, dict):
            return {k: v for k, v in d.items() if k not in self.display_keys}
        return d

    def _display_state(self):
        d = self.settings_dict()
        d = d if isinstance(d, dict) else {}
        return _frozen({k: d.get(k) for k in self.display_keys})

    def edit_settings(self, new, text) -> bool:
        """Store new settings (a dict) as one undo step on this study's own section: the coverage analysis does not
        run again and only the pages that read this study follow. False while the fields are being synchronised."""
        if self._syncing or not self.settings_key:
            return False
        key = self.settings_key

        def fn(p):
            setattr(p.analysis, key, new)
        self.ctx.store.edit_study(key, fn, text)
        return True

    def _depends(self):
        """`depends` and the study's own settings, as section names; None = everything."""
        if self.depends is None:
            return None
        d = {str(s) for s in self.depends}
        if self.settings_key:
            d.add(study(self.settings_key))
        return d

    def _sync(self):
        self._fields_dirty = False
        was, self._syncing = self._syncing, True
        try:
            self.sync_settings()
        finally:
            self._syncing = was
        if self.display_keys:                        # a display-only setting moved (an edit, an undo): draw again
            seen, before = self._display_state(), self._display_seen
            self._display_seen = seen
            if before is not None and seen != before and self.result is not None and not self._shut:
                self.show_result(self.result)

    # ================================================================== shell
    def _build_shell(self):
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setHandleWidth(2)
        # ---- the side panel: heading, scrolling settings, footer
        self.side = QWidget()
        self.side.setObjectName('panel')
        # no explicit minimum on the panel itself: one would override what its layout asks for, and the splitter
        # could then squeeze it narrower than the settings need (they were cut off on the right). The minimum is the
        # scroll area's: side_min_width, or what fit_width finds the content needs
        ol = QVBoxLayout(self.side)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(0)
        if self.title or self.blurb:
            head = QWidget()
            hl = QVBoxLayout(head)
            hl.setContentsMargins(8, 6, 8, 4)
            hl.setSpacing(4)
            top = QHBoxLayout()
            self.heading = label(self.title)
            top.addWidget(self.heading)
            if self.subtitle:
                top.addStretch(1)
                top.addWidget(label(self.subtitle, muted=True, small=True))
            hl.addLayout(top)
            hl.addWidget(hline())
            if self.blurb:
                # a Note asks for the height its words need at the panel's width: a plain wrapped label reports a
                # line or two, and in a short window the last lines were cut off or written over what follows
                self.blurb_label = Note(self.blurb, muted=True, small=True)
                hl.addWidget(self.blurb_label)
            ol.addWidget(head)
        self.side_body = QWidget()
        self.side_body.setObjectName('panel')
        self.side_lay = QVBoxLayout(self.side_body)
        self.side_lay.setContentsMargins(0, 0, 0, 0)
        self.side_lay.setSpacing(0)
        self.build_side(self.side_lay)
        self.side_lay.addStretch(1)
        self.side_scroll = QScrollArea()
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.side_scroll.setWidget(self.side_body)
        self.side_scroll.setMinimumWidth(max(self.side_min_width, min(self._rows_need(), SIDE_CAP)))
        fit_width(self.side_scroll, SIDE_CAP)                 # as wide as its content needs, a scroll bar past the cap
        ol.addWidget(self.side_scroll, 1)
        ol.addWidget(self._build_footer())
        self.split.addWidget(self.side)
        # ---- the main panes
        main = self.build_main()
        self.panes = list(main) if isinstance(main, (list, tuple)) else [main]
        for w in self.panes:
            self.split.addWidget(scrolling(w) if self.scroll_main else w)
        for i in range(1, self.split.count()):
            self.split.setStretchFactor(i, 1)
        if self.split_sizes:
            self.split.setSizes(list(self.split_sizes))
        lay.addWidget(self.split)

    def _rows_need(self) -> int:
        """The width the settings' rows need. A ui.widgets.Section row does not pass its minimum on (its size policy
        is Ignored, so that fields shrink with the panel), which hid what cannot shrink: a five-way switch was cut
        off in a 300 px panel. Each row's own layout knows: the widest of them, with the margins around it and the
        scroll bar's width."""
        need = 0
        for w in self.side_body.findChildren(QWidget):
            lay = w.layout()
            if lay is None or w.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Ignored:
                continue
            width = lay.minimumSize().width()
            up = w.parentWidget()
            while up is not None and up is not self.side:
                m = up.layout().contentsMargins() if up.layout() is not None else None
                width += (m.left() + m.right()) if m is not None else 0
                up = up.parentWidget() if up is not self.side_body else None
            need = max(need, width)
        if not need:
            return 0
        st = self.style()
        return need + st.pixelMetric(st.PixelMetric.PM_ScrollBarExtent) + 2

    def _build_footer(self):
        self.footer = QWidget()
        fl = QVBoxLayout(self.footer)
        fl.setContentsMargins(8, 4, 8, 8)
        fl.setSpacing(4)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setVisible(self.has_run)
        fl.addWidget(self.progress_bar)
        self.status = Note('', muted=True, small=True)     # (wrapped, at its full height: see the blurb)
        fl.addWidget(self.status)
        self.badge = StatusLine('warning', '')
        self.badge.setToolTip('What is shown was worked out for another state of the design')
        self.badge.setVisible(False)
        fl.addWidget(self.badge)
        # a failed run: the error in the error colour, with Copy (the whole message and traceback), until the next run
        self.fail_row = QWidget()
        fr = QHBoxLayout(self.fail_row)
        fr.setContentsMargins(0, 0, 0, 0)
        fr.setSpacing(6)
        self.fail_line = StatusLine('critical', '')
        self.fail_line.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        fr.addWidget(self.fail_line, 1)
        self.b_copy_error = button('Copy', 'ghost', 'copy', 'Copy the whole error message')
        self.b_copy_error.clicked.connect(self._copy_error_clicked)
        fr.addWidget(self.b_copy_error, 0, Qt.AlignmentFlag.AlignTop)
        self.fail_row.setVisible(False)
        fl.addWidget(self.fail_row)
        bar = QWidget()
        self._foot_bar = bar
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.b_run = button(self.run_text, 'primary', 'play', self.run_tip)
        self.b_run.clicked.connect(self._run_clicked)
        self.b_cancel = button('Cancel', 'ghost', None, 'Stop the run')
        self.b_cancel.clicked.connect(self._cancel_clicked)
        self.b_cancel.setVisible(False)
        self.b_run.setVisible(self.has_run)
        row.addWidget(self.b_run)
        row.addWidget(self.b_cancel)
        self.build_footer(row)
        row.addStretch(1)
        self.b_export = button('Export…', None, 'export', self.export_tip or None)
        self.b_export.clicked.connect(self._export_clicked)
        self.b_export.setVisible(self.has_export)
        row.addWidget(self.b_export)
        self._foot_scroll = hscroll(bar)            # more buttons than the panel can be wide: they scroll, never overlap
        fl.addWidget(self._foot_scroll)
        self._fit_foot_scroll()
        return self.footer

    def _fit_foot_scroll(self):
        """The side panel is at least as wide as its button row (up to SIDE_CAP, past which the row scrolls): a page
        with a long footer (Run, Cancel, Apply accepted, Export…: 460 px in a 290 px panel) had its last buttons
        behind a scroll bar."""
        sc = getattr(self, '_foot_scroll', None)
        if sc is None:
            return
        need = self._foot_bar.minimumWidth()
        if self.has_run and self.b_cancel.isHidden():    # room for Cancel too: the panel keeps its width during a run
            need += self.b_cancel.sizeHint().width() + self._foot_bar.layout().spacing()
        want = min(need + 2 * sc.frameWidth(), SIDE_CAP)
        if sc.minimumWidth() != want:
            sc.setMinimumWidth(want)

    def fit_footer(self):
        """The button row's minimum width follows the buttons that show now (hscroll fixes it once, when Cancel is
        still hidden: Run was squeezed when Cancel appeared). A page that shows or hides a footer button of its own
        calls this."""
        lay = self._foot_bar.layout()
        lay.invalidate()
        need = lay.minimumSize().width()
        if self._foot_bar.minimumWidth() != need:
            self._foot_bar.setMinimumWidth(need)
        self._fit_foot_scroll()

    def sizeHint(self):
        # a modest hint: the window's layout (the docks beside the page stack) must not follow the widest hidden page
        return QSize(960, 600)

    # ================================================================== connections
    def listen(self, signal, slot):
        """Connect a signal of something that outlives this page (the store, the analysis, the theme, a controller on
        the context) to a bound method of it; shutdown() disconnects it. Never connect a lambda to such a signal: it
        keeps the page alive and fires into its deleted widgets."""
        signal.connect(slot)
        self._conns.append((signal, slot))

    def shutdown(self):
        """The window is closing (or the page is being dropped): the run is abandoned, the timer stops and every
        listen() connection goes. Safe to call twice."""
        if self._shut:
            return
        self._shut = True
        self._gen += 1
        self.busy = False
        for t in (self.timer, self._stale_timer):
            try:
                t.stop()
            except RuntimeError:
                pass
        if self._job is not None:
            self.jobs.forget(self._job)
            self._job = None
        self._drop_extras()
        for signal, slot in self._conns:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):       # already gone with its sender
                pass
        self._conns = []

    # ================================================================== staleness
    def current_key(self):
        """key() of the project as it is, worked out once per store revision."""
        rev = getattr(self.ctx.store, 'revision', None)
        hit = self._key_cache
        if hit is not None and rev is not None and hit[0] == rev:
            return hit[1]
        k = self.key()
        self._key_cache = (rev, k)
        return k

    def is_stale(self) -> bool:
        """A result is held and it is not of the project as it is now."""
        if self.result is None:
            return False
        try:
            return self._result_key != self.current_key()
        except Exception:                                        # noqa: BLE001 — a key that cannot be made: say stale
            return True

    @property
    def stale(self) -> bool:
        return self.is_stale()

    def stale_text(self) -> str:
        uid, name = self._result_for
        v = self.ctx.store.project.variant
        what = f'For {name}' if uid != v.uid else f'For {name} before the last change'
        if self.busy:
            return f'{what}: working it out again…'
        return f'{what}: run again' if self.has_run else f'{what}: not yet worked out again'

    def badge_shown(self) -> bool:
        """The out-of-date badge is up (whether or not the page itself is on screen)."""
        return not self.badge.isHidden()

    def _concerned(self, sections) -> bool:
        """Can a change to these sections change key()? Exactly known for the default key; a page with its own key
        is asked every time."""
        if type(self).key is not PageBase.key:
            return True
        dep = self._depends()
        if dep is None:
            return True
        names = {str(s) for s in sections or ()}
        if not names or names & dep:
            return True
        if 'analysis' in names and any(is_study(d) for d in dep):
            return True                              # the whole analysis section: any study's settings may differ
        return 'variants' in names and 'variant' in dep

    def _store_changed(self, sections=None):
        if self._shut or not self._concerned(sections):
            return
        self._key_cache = None
        if not self.isVisible():
            self._fields_dirty = True                # hidden: nothing is worked out until it shows or is asked
            return
        self._sync()
        if self.stale_delay_ms > 0:
            self.refresh_status()                    # the badge at once: never stale and unmarked meanwhile
            self._stale_timer.start(self.stale_delay_ms)
        else:
            self._on_maybe_stale()

    def _stale_check(self):
        if not self._shut and self.isVisible():
            self._on_maybe_stale()

    def _on_maybe_stale(self):
        """The project changed while the page shows: mark the result, and for a cheap study run again."""
        self.refresh_status()
        if self.should_auto() and (self.result is None or self.is_stale()):
            self.timer.start()

    def _project_replaced(self, *_):
        if self._shut:
            return
        self._gen += 1
        if self._job is not None:
            self.jobs.forget(self._job)
            self._job = None
        self.result, self._result_key, self._result_for = None, None, ('', '')
        self.busy, self._running_key, self._key_cache = False, None, None
        self.status_text, self.error = '', ''
        self.progress_bar.setValue(0)
        self._stale_timer.stop()
        self._drop_extras()
        self.on_project_replaced()
        self._sync()
        self.refresh()
        if self.isVisible() and self.should_auto():
            self.timer.start()

    def _theme_changed(self, *_):
        if not self._shut:
            self.on_theme_changed()
            self.refresh()

    # ================================================================== showing
    def showEvent(self, e):
        super().showEvent(e)
        self._shown()

    def _shown(self):
        if self._fields_dirty:
            self._sync()
        self.refresh_status()
        if self.should_auto() and (self.result is None or self.is_stale()):
            self.timer.start()

    def activate(self):
        """The main window has just switched to this page."""
        if self._fields_dirty:
            self._sync()
        if self.should_auto() and (self.result is None or self.is_stale()):
            self._auto_run()

    def refresh_status(self):
        """The status line, the badge and the buttons. The badge is up exactly when a result is held that is not of
        the project as it is: every path that can change either calls this."""
        stale = self.is_stale()
        if stale:
            self.badge.set('warning', self.stale_text())
        self.badge.setVisible(stale)
        text = self.status_text
        if stale and self.stale_suffix and not self.busy:
            text = (text + ' · ' if text else '') + self.stale_suffix
        self.status.setText(text)
        failed = bool(self.error) and not self.busy
        if failed:
            self.fail_line.set('critical', first_line(self.error))
            self.fail_line.setToolTip(self.error)
        self.fail_row.setVisible(failed)
        self.b_export.setEnabled(self.result is not None)
        # one rule for Run while a run is in progress: disabled (Cancel is beside it), unless the page restarts
        self.b_run.setEnabled(self.restart_on_run or not self.busy)
        cancel = (self.has_run and self.busy) or bool(self.extra_busy())
        if cancel == self.b_cancel.isHidden():       # Cancel comes or goes: the row's minimum width with it
            self.b_cancel.setVisible(cancel)
            self.fit_footer()

    def refresh(self):
        """Draw what is held again (the result, the status, the badge)."""
        self.refresh_status()
        self.show_result(self.result)

    # ================================================================== running
    def _run_clicked(self, *_):
        if self.busy and not self.restart_on_run:
            return                                   # (the button is disabled then; a click that was on its way)
        self.run()

    def _copy_error_clicked(self, *_):
        QApplication.clipboard().setText(self.error or '')
        self.ctx.msg('Copied the error message', 3000)

    def _cancel_clicked(self, *_):
        self.cancel()

    def _export_clicked(self, *_):
        try:
            self.export()
        except Exception as e:                                   # noqa: BLE001 — shown on the page, not lost
            # a folder that cannot be written (permissions, a full disk): the click did nothing before, the error went
            # to the terminal only. The page's error line says it (with Copy) and so does the status bar
            self.error = f'Export failed: {first_line(f"{type(e).__name__}: {e}")}\n{traceback.format_exc()}'
            self.refresh_status()
            self.ctx.msg(f'Export failed: {e}', 8000)

    def _auto_run(self):
        if self._shut:
            return
        if self.busy and self._running_key == self.current_key():
            return                                   # this very design is being worked out already
        if self.result is not None and not self.is_stale():
            return
        self.run(quiet=True)

    def run(self, quiet=False) -> bool:
        """Work the study out for the project as it is now, on a worker thread. A run in progress is abandoned (its
        result is never shown). quiet: started by the page itself, not by the user."""
        if self._shut:
            return False
        self.timer.stop()                            # a run of its own that was due: this one is it
        store = self.ctx.store
        snapshot = store.project.snapshot()
        key = self.current_key()
        v = store.project.variant
        self._gen += 1
        gen = self._gen
        if self._job is not None:
            self.jobs.forget(self._job)
        self.busy, self._running_key = True, key
        self._quiet_run = bool(quiet)
        self._run_t0 = time.time()
        self.error = ''
        self.status_text = self.running_text(snapshot)
        self.progress_bar.setValue(0)
        self.refresh_status()
        engine = self.engine_for(snapshot)
        page = self

        def work(progress, cancel):
            return page.compute(snapshot, engine, progress, lambda: cancel() or gen != page._gen)

        def done(res):
            page._done(gen, key, (v.uid, v.name), res)

        def failed(msg):
            page._failed(gen, msg)

        def moved(frac, text=''):
            page._progress(gen, frac, text)
        self._job = self.jobs.start(self.job_title or self.title or type(self).__name__, work, done, failed,
                                    kind=self.job_kind, owner=self, on_progress=moved, lane=self.job_lane,
                                    quiet=quiet)
        if self._job is None:                        # the manager is shut: the window is closing
            self.busy = False
            return False
        return True

    def run_now(self) -> bool:
        """The study worked out here, on the main thread, returning once its result is in: for a test or a script
        that wants the result now (the window does not answer meanwhile). A run in progress is abandoned. True
        when a result came in."""
        if self._shut:
            return False
        self.timer.stop()
        store = self.ctx.store
        snapshot = store.project.snapshot()
        key, v = self.current_key(), store.project.variant
        self._gen += 1
        gen = self._gen
        if self._job is not None:
            self.jobs.forget(self._job)
            self._job = None
        self.busy, self._running_key, self._quiet_run = True, key, True
        self._run_t0 = time.time()
        self.error = ''
        self.status_text = self.running_text(snapshot)
        page = self

        def moved(frac, text=''):
            page._progress(gen, frac, text)
        try:
            res = self.compute(snapshot, self.engine_for(snapshot), moved, lambda: gen != page._gen)
        except Exception as e:                                   # noqa: BLE001 — shown, like a failed run
            self._failed(gen, f'{type(e).__name__}: {e}\n{traceback.format_exc()}')
            return False
        self._done(gen, key, (v.uid, v.name), res)
        return res is not None and self.result is res

    def take_result(self, res, key=None) -> bool:
        """Show a result that was worked out elsewhere (a step of a plan the assistant ran, an MCP job) for the
        project as it is now as this page's own: held with the key of the design as it is (or the one given), so
        no out-of-date badge shows, described and drawn as if Run had made it. A run in progress is abandoned.
        False when there is nothing to take."""
        if res is None or self._gone():
            return False
        self._gen += 1
        if self._job is not None:
            self.jobs.forget(self._job)
            self._job = None
        self.error = ''
        v = self.ctx.store.project.variant
        self._done(self._gen, self.current_key() if key is None else key, (v.uid, v.name), res)
        return True

    def run_in_lane(self, lane: str, **kw) -> bool:
        """run() with its job in a lane of the JobManager, queued behind that lane's other jobs (the study
        dashboard's "Run all" gives its lane a small limit so the machine is not swamped). The page is busy from
        now; its design is the one of this moment."""
        had = self.__dict__.get('job_lane', None)
        self.job_lane = lane
        try:
            return bool(self.run(**kw))
        finally:
            if had is None:
                self.__dict__.pop('job_lane', None)
            else:
                self.job_lane = had

    def queued(self) -> bool:
        """The run in progress is still waiting in its lane."""
        return self.busy and self._job is not None and self._job.status == 'queued'

    def start_extra(self, title, fn, on_done=None, on_failed=None, *, on_progress=None, kind='', lane='',
                    bound=True, quiet=False):
        """A second piece of background work of this page, beside its run (a verification, a download, the reading
        of a file): fn(progress, cancel) -> result as a job of the window's JobManager, owned by the page. The base
        looks after it: Cancel shows while it goes and stops it (on_done(None) is then called), shutdown() and
        another project being opened let it go without calling back, and it is in the job centre. on_done(result)
        and on_failed(message) are called on the main thread (without on_failed, the page's error line shows the
        failure). The Job, or None when the page is shut."""
        if self._shut:
            return None
        page, box = self, {}

        def ended():
            job = box.get('job')
            if job in page._extras:
                page._extras.remove(job)
            return not page._gone()

        def done(res):
            if ended():
                if on_done is not None:
                    on_done(res)
                page.refresh_status()

        def failed(msg):
            if not ended():
                return
            if on_failed is not None:
                on_failed(msg)
            else:
                page.error = msg or 'unknown error'
                page.status_text = 'Failed: ' + first_line(page.error)
            page.refresh_status()
        job = self.jobs.start(title, fn, done, failed, kind=kind, owner=self, on_progress=on_progress, lane=lane,
                              bound=bound, quiet=quiet)
        if job is not None:
            box['job'] = job
            self._extras.append(job)
            self.refresh_status()
        return job

    def cancel_extra(self) -> bool:
        """Stop the work started with start_extra() (each one's on_done(None) follows when it has stopped)."""
        jobs = [j for j in self._extras if j.active]
        for job in jobs:
            self.jobs.cancel(job)
        return bool(jobs)

    def _drop_extras(self):
        """Let the extra jobs go without a call back (the page is closing, or its project has gone)."""
        for job in self._extras:
            self.jobs.forget(job)
        self._extras = []

    def cancel(self) -> bool:
        """Abandon the run in progress (its work is told to stop; whatever it returns is not shown), and stop the
        work started with start_extra()."""
        stopped = self.cancel_extra()
        if not self.busy:
            if stopped:
                self.refresh_status()
            return stopped
        self._gen += 1
        if self._job is not None:
            self.jobs.forget(self._job)
            self._job = None
        self.busy, self._running_key = False, None
        self.status_text = 'Cancelled'
        self.refresh_status()
        return True

    def drop_result(self, redraw=True):
        """Forget the result that is held and the design it was for, and abandon a run in progress: the page is as
        it was before its first run (drawn empty unless redraw is False). For a result that no longer means anything
        for a reason the key cannot see (its inputs were removed)."""
        self._gen += 1
        if self._job is not None:
            self.jobs.forget(self._job)
            self._job = None
        self.busy, self._running_key = False, None
        self.result, self._result_key, self._result_for = None, None, ('', '')
        self.status_text, self.error = '', ''
        if self._gone():
            return
        self.progress_bar.setValue(0)
        if redraw:
            self.refresh_status()
            self.show_result(None)

    def _gone(self) -> bool:
        """Shut down, or deleted with its window: nothing may be drawn any more."""
        return self._shut or sip.isdeleted(self)

    def _progress(self, gen, frac, text=''):
        if gen == self._gen and not self._gone():
            self.progress_bar.setValue(int(frac * 1000))
            shown = self.progress_text(frac, text)
            if shown:
                self.status_text = shown
                self.status.setText(shown)

    def _done(self, gen, key, variant, res):
        if gen != self._gen or self._gone():
            return                                   # an older run, or the page has gone
        job = self._job
        self.busy, self._running_key, self._job = False, None, None
        if res is None:
            self.status_text = 'Cancelled'
            self.refresh_status()
            return
        if job is not None and job.started:  # the job's own time: without its wait in a lane's queue
            self.last_run_s = job.seconds()
        else:                                # worked out here (run_now), or elsewhere (take_result: not known)
            self.last_run_s = time.time() - self._run_t0 if self._run_t0 else None
        self._run_t0 = 0.0
        self.on_result(res)
        self.result, self._result_key, self._result_for = res, key, variant
        self.status_text = self.describe(res)
        self.progress_bar.setValue(1000)
        stale = self.is_stale()
        if not stale:
            self.on_current(res)
        self.refresh()
        self.on_done(res)
        if stale and self.should_auto() and self.isVisible():
            self.timer.start()                       # the design moved on while it ran

    def _failed(self, gen, msg):
        if gen != self._gen or self._gone():
            return
        job = self._job
        if job is not None and job.cancelled:
            # cancelled from the job list or the status bar, and the study raised on its way out (some stop that way):
            # a cancelled run, not a red failure line
            self.busy, self._running_key, self._job = False, None, None
            self.status_text = 'Cancelled'
            self.refresh_status()
            return
        self.busy, self._running_key, self._job = False, None, None
        self.error = msg or 'unknown error'
        self.status_text = 'Failed: ' + first_line(self.error)
        self.refresh_status()
        if not self._quiet_run:                      # asked for by hand: said in the window's status bar too
            self.ctx.msg(f'{self.job_title or self.title or "The study"} failed: {first_line(self.error)}', 8000)

    # ================================================================== export
    def export(self, folder=None) -> list:
        """Write the result's files into folder (asked for when None); the paths written, [] when there is no
        result or no folder was chosen."""
        res = self.result
        if res is None:
            return []
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, self.export_caption or f'Export {self.title} into')
            if not folder:
                return []
        paths = self.write_export(res, folder)
        if self.exported_text:
            self.ctx.msg(self.exported_text.format(folder=folder), 5000)
        return paths


class SyncPage(PageBase):
    """A study cheap enough (a few milliseconds) to work out on the spot: compute(project, engine, progress, cancel)
    runs on the main thread with the live project whenever the page shows something older than it, and after every
    edit while the page shows. No Run button, no job. While the page is hidden nothing is computed: the result it
    holds is marked out of date and replaced when the page shows again."""
    has_run = False

    def engine_for(self, snapshot):
        return None

    def run(self, quiet=True) -> bool:
        if self._shut:
            return False
        self.timer.stop()
        store = self.ctx.store
        key = self.current_key()
        v = store.project.variant
        self._gen += 1
        t0 = time.time()
        try:
            res = self.compute(store.project, self.engine_for(store.project), lambda f, text='': None, lambda: False)
        except Exception as e:                                   # noqa: BLE001 — shown, like a failed run
            self.error = f'{type(e).__name__}: {e}\n{traceback.format_exc()}'
            self.status_text = f'Failed: {first_line(self.error)}'
            self.refresh_status()
            return False
        self.last_run_s = time.time() - t0
        self.on_result(res)
        self.result, self._result_key, self._result_for = res, key, (v.uid, v.name)
        self.error = ''
        self.status_text = self.describe(res)
        self.on_current(res)
        self.refresh_status()
        self.show_result(res)
        self.on_done(res)
        return True

    def _fresh(self):
        """Work it out when what is held is not of the project as it is."""
        if self.result is None or self.is_stale():
            self.run()

    def _on_maybe_stale(self):
        self._fresh()
        if self.error and self.result is not None and not self.is_stale():
            # an undo back to the design of what is held, after a failure on another: that failure is not this
            # result's
            self.error, self.status_text = '', self.describe(self.result)
        self.refresh_status()                # no run was needed: the badge goes

    def _shown(self):
        if self._fields_dirty:
            self._sync()
        self._fresh()
        self.refresh_status()

    def activate(self):
        self._shown()

    def _auto_run(self):
        if not self._shut and self.isVisible():
            self._fresh()

    def _project_replaced(self, *_):
        if self._shut:
            return
        self._gen += 1
        self.result, self._result_key, self._result_for, self._key_cache = None, None, ('', ''), None
        self.status_text, self.error = '', ''
        self._stale_timer.stop()
        self._drop_extras()
        self.on_project_replaced()
        self._sync()
        if self.isVisible():
            self.run()
        else:
            self.refresh()

    def refresh(self):
        """Draw the result again; worked out first when there is none yet (the old pages' refresh() did both)."""
        if self.result is None and not self._shut:
            self.run()
            return
        super().refresh()


RESERVED = tuple(sorted({n for c in (PageBase, SyncPage) for n, f in vars(c).items()
                         if callable(f) and not n.startswith('__')}))
