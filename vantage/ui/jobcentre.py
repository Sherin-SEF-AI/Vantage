"""The job centre: every background job of the window in one panel.

Opened from the status bar (the Jobs button, or a click on the running job's text) and Window ▸ Jobs. It lists what
the JobManager (ui.jobs) runs, has queued and ran lately: progress, time, the page that started it (a click goes
there), Cancel per job and Cancel all, and for a failed job its error with Copy. Work that pages still start outside
the manager is listed too where the app keeps a flag for it (ExternalJobs: the coverage analysis, the controllers on
the app context and the pages' own `busy`), without progress.

The panel floats over the window's bottom right corner; it is not a dock (the pages decide which docks show) and not
a dialog (nothing waits on it)."""
from __future__ import annotations

import time

from PyQt6 import sip
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QFrame, QHBoxLayout, QHeaderView, QProgressBar,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import icons
from .jobs import CANCELLED, DONE, DROPPED, FAILED, QUEUED, QUIET_SHOWN_AFTER_S, RUNNING
from .theme import mono
from .widgets import ROW_H, button, hline, label, tool_button

RECENT_SHOWN = 15
STATUS_TEXT = {QUEUED: 'Queued', RUNNING: 'Running', DONE: 'Done', FAILED: 'Failed', CANCELLED: 'Cancelled',
               DROPPED: 'Dropped'}
COLS = ('Job', 'State', 'Progress', 'Time', 'Page', '')
EXTERNAL = 'external'           # a row's status: work the JobManager does not run


def fmt_time(s) -> str:
    s = max(float(s or 0.0), 0.0)
    if s < 60:
        return f'{s:.0f} s'
    return f'{int(s // 60)}:{int(s % 60):02d}'


def page_of(window, job) -> str:
    """The page a job belongs to: its owner when that is a page of the window, else the page its kind names (a
    study's page, core.studies), else ''."""
    pages = getattr(window, '_page_widgets', None) or {}
    owner = getattr(job, 'owner', None)
    for name, w in pages.items():
        if w is owner:
            return name
    if owner is not None and owner is getattr(window, '_study_runner', None):
        return 'dashboard'
    kind = getattr(job, 'kind', '') or ''
    if not kind:
        return ''
    if kind in getattr(window, 'PAGE_DOCKS', {}):
        return kind
    from ..core import studies as ST
    s = ST.get(kind)
    return s.page if s is not None and s.page else ''


def page_label(window, page) -> str:
    if not page:
        return ''
    if page == 'dashboard':
        return 'Studies'
    if page == 'viewports':
        return '3D and top views'
    try:
        from ..assistant import page_guide as PG
        g = PG.GUIDES.get(page)
        if g is not None:
            return g.label
    except Exception:                                            # noqa: BLE001 — no guide for the page: its own name
        pass
    return str(page)


class ExternalJobs:
    """Work started outside the JobManager, found by the flags the app keeps for it: the coverage analysis, and every
    page the assistant's page guide can tell is running (a controller on the app context, the page's own `busy`)
    that has no job on the manager. A small adapter, polled while the job centre shows: a row has no progress, and
    Cancel only where the controller or the page has a cancel()."""

    def __init__(self, window):
        self.win = window
        self.since: dict[str, float] = {}

    def poll(self) -> list:
        """[{'key', 'title', 'page', 'seconds', 'cancel': callable or None}] of what runs now."""
        win = self.win
        found = {}
        an = getattr(win.ctx, 'analysis', None)
        if an is not None and getattr(an, '_busy', False):
            found['analysis'] = ('Coverage analysis', 'viewports', None)
        try:
            from ..assistant import page_guide as PG
            from .pagebase import PageBase
            pages = win._page_widgets
            on_manager = {page_of(win, j) for j in win.jobman.jobs}     # (a controller's run_job is listed already)
            for page, g in PG.GUIDES.items():
                pg = pages.get(page)
                if isinstance(pg, PageBase):
                    continue                                 # its runs are jobs of the manager
                spec = '|'.join(p for p in (g.busy or '').split('|') if p and not p.startswith('job:')
                                and p != 'ctx:analysis._busy')
                if not spec or not PG._flag(spec, pg, win):
                    continue
                if page in on_manager or (pg is not None and win.jobman.of(pg)):
                    continue                                 # the page did start it on the manager
                found[page] = (g.label, page, self._canceller(spec, pg))
        except Exception:                                        # noqa: BLE001 — the list is a courtesy
            pass
        now = time.time()
        self.since = {k: self.since.get(k, now) for k in found}
        return [{'key': k, 'title': t, 'page': p, 'seconds': now - self.since[k], 'cancel': c}
                for k, (t, p, c) in found.items()]

    def _canceller(self, spec, pg):
        for part in spec.split('|'):
            if part.startswith('ctx:'):
                ctl = getattr(self.win.ctx, part[4:].split('.')[0], None)
                if callable(getattr(ctl, 'cancel', None)):
                    return ctl.cancel
        if pg is not None and callable(getattr(pg, 'cancel', None)):
            return pg.cancel
        return None


class JobCentre(QFrame):
    """The panel. rows: what is listed now, as dicts {'key', 'title', 'status', 'frac', 'seconds', 'page', 'error',
    'job' (a ui.jobs.Job or None), 'cancel' (callable or None)}."""
    W, H = 640, 330

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.jobman = window.jobman
        self.external = ExternalJobs(window)
        self.rows: list[dict] = []
        self._sig = None
        self._widgets: list[dict] = []
        self.setObjectName('jobCentre')
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        self.setProperty('popover', True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(label('Jobs'))
        self.count = label('', muted=True, small=True)
        top.addWidget(self.count)
        top.addStretch(1)
        self.b_cancel_all = button('Cancel all', 'ghost', None, 'Stop every running job and empty the queues')
        self.b_cancel_all.clicked.connect(self.cancel_all)
        top.addWidget(self.b_cancel_all)
        self.b_close = tool_button('close', 'Close', size=20, icon_size=12)
        self.b_close.clicked.connect(self.hide)
        top.addWidget(self.b_close)
        lay.addLayout(top)
        lay.addWidget(hline())
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(list(COLS))
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(ROW_H + 6)
        self.table.horizontalHeader().setFixedHeight(ROW_H)
        self.table.setShowGrid(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 3, 4, 5):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(2, 90)
        lay.addWidget(self.table, 1)
        self.empty = label('Nothing is running. Jobs that ran lately are listed here.', muted=True, small=True)
        lay.addWidget(self.empty)
        self.timer = QTimer(self)                   # the times, and the work outside the manager, while it shows
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        self.jobman.changed.connect(self._changed)
        self.hide()

    # ------------------------------------------------------------------ showing
    def place(self):
        """Over the window's bottom right corner, above the status bar; smaller in a small window."""
        win = self.win
        sb = win.statusBar()
        w = min(self.W, max(win.width() - 16, 240))
        h = min(self.H, max(win.height() - sb.height() - 80, 160))
        self.setGeometry(win.width() - w - 8, win.height() - sb.height() - h - 6, w, h)

    def open(self):
        self.place()
        self.show()
        self.raise_()
        self.refresh()
        self.timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.timer.stop()

    def shutdown(self):
        self.timer.stop()
        try:
            self.jobman.changed.disconnect(self._changed)
        except (TypeError, RuntimeError):
            pass

    def _changed(self):
        if self.isVisible() and not sip.isdeleted(self):
            self.refresh()

    # ------------------------------------------------------------------ the list
    def collect(self) -> list:
        """Running (the manager's, then the work outside it), queued, then the last that ended, newest first."""
        win, jm = self.win, self.jobman
        rows = []

        def row(job):
            return {'key': job.id, 'title': job.title, 'status': job.status, 'frac': job.frac, 'text': job.text,
                    'seconds': job.seconds(), 'page': page_of(win, job), 'error': job.error, 'job': job,
                    'cancel': None}
        rows += [row(j) for j in jm.running() if j.visible]
        for x in self.external.poll():
            rows.append({'key': 'x:' + x['key'], 'title': x['title'], 'status': EXTERNAL, 'frac': None, 'text': '',
                         'seconds': x['seconds'], 'page': x['page'], 'error': '', 'job': None,
                         'cancel': x['cancel']})
        rows += [row(j) for j in jm.queued() if j.visible]
        recent = [j for j in reversed(jm.history) if j.visible and not (
            j.quiet and j.status in (DONE, CANCELLED) and j.seconds() < QUIET_SHOWN_AFTER_S)]
        rows += [row(j) for j in recent[:RECENT_SHOWN]]
        return rows

    def refresh(self):
        if sip.isdeleted(self):
            return
        self.rows = rows = self.collect()
        active = [r for r in rows if r['status'] in (RUNNING, QUEUED, EXTERNAL)]
        running = sum(r['status'] in (RUNNING, EXTERNAL) for r in rows)
        queued = sum(r['status'] == QUEUED for r in rows)
        self.count.setText(f'{running} running' + (f' · {queued} queued' if queued else ''))
        self.b_cancel_all.setEnabled(bool(active))
        self.empty.setVisible(not rows)
        self.table.setVisible(bool(rows))
        sig = tuple((r['key'], r['status'], r['page']) for r in rows)
        if sig != self._sig:
            self._sig = sig
            self._build(rows)
        for i, r in enumerate(rows):
            self._fill(i, r)

    def _build(self, rows):
        t = self.table
        t.setRowCount(0)
        t.setRowCount(len(rows))
        self._widgets = []
        for i, r in enumerate(rows):
            for c in (0, 1, 3):
                it = QTableWidgetItem('')
                if c == 3:
                    it.setFont(mono(11))
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                t.setItem(i, c, it)
            w = {}
            if r['status'] in (RUNNING, QUEUED, EXTERNAL):
                bar = QProgressBar()
                bar.setProperty('inline', True)
                bar.setTextVisible(False)
                bar.setRange(0, 1000 if r['frac'] is not None and r['status'] == RUNNING else 0)
                holder = QWidget()
                hl = QHBoxLayout(holder)
                hl.setContentsMargins(4, 8, 4, 8)
                hl.addWidget(bar)
                t.setCellWidget(i, 2, holder)
                w['bar'] = bar
            if r['page']:
                b = button(page_label(self.win, r['page']), 'ghost', None, 'Open the page that started it')
                b.setFixedHeight(ROW_H)
                b.clicked.connect(lambda _=False, p=r['page']: self.open_page(p))
                t.setCellWidget(i, 4, b)
                w['page'] = b
            cell = QWidget()
            hl = QHBoxLayout(cell)
            hl.setContentsMargins(4, 1, 4, 1)
            hl.setSpacing(4)
            if r['status'] in (RUNNING, QUEUED) or (r['status'] == EXTERNAL and r['cancel'] is not None):
                b = button('Cancel', 'ghost', None, 'Stop this job')
                b.setFixedHeight(ROW_H)
                b.clicked.connect(lambda _=False, k=r['key']: self.cancel(k))
                hl.addWidget(b)
                w['cancel'] = b
            if r['status'] == FAILED and r['error']:
                b = button('Copy', 'ghost', 'copy', 'Copy the whole error message')
                b.setFixedHeight(ROW_H)
                b.clicked.connect(lambda _=False, k=r['key']: self.copy_error(k))
                hl.addWidget(b)
                w['copy'] = b
            t.setCellWidget(i, 5, cell)
            self._widgets.append(w)

    def _fill(self, i, r):
        t = self.table
        name, state, secs = t.item(i, 0), t.item(i, 1), t.item(i, 3)
        if name is None:
            return
        name.setText(r['title'])
        status = r['status']
        if status == FAILED:
            first = r['error'].splitlines()[0] if r['error'] else 'unknown error'
            state.setText(f'Failed: {first}')
            state.setToolTip(r['error'])
            state.setIcon(icons.status_icon('critical', 12))
            name.setToolTip(f'{r["title"]}\n{r["error"]}')
        elif status == EXTERNAL:
            state.setText('Running (started by its page)')
            state.setToolTip('This work does not run on the job manager: no progress is known, and it is cancelled '
                             'on its page unless Cancel shows here')
        else:
            job = r['job']
            text = STATUS_TEXT.get(status, status)
            if status == RUNNING and job is not None and job.cancelled:
                text = 'Stopping…'
            elif status == RUNNING and r['text']:
                text = r['text']
            elif status in (DROPPED, CANCELLED) and r['error']:
                state.setToolTip(r['error'])
            state.setText(text)
        secs.setText(fmt_time(r['seconds']) if status != QUEUED else '')
        w = self._widgets[i] if i < len(self._widgets) else {}
        bar = w.get('bar')
        if bar is not None and status == RUNNING and r['frac'] is not None:
            if bar.maximum() == 0:
                bar.setRange(0, 1000)
            bar.setValue(int(r['frac'] * 1000))

    # ------------------------------------------------------------------ acting
    def _row(self, key):
        return next((r for r in self.rows if r['key'] == key), None)

    def cancel(self, key) -> bool:
        r = self._row(key)
        if r is None:
            return False
        if r['job'] is not None:
            done = self.jobman.cancel(r['job'])
        elif r['cancel'] is not None:
            r['cancel']()
            done = True
        else:
            done = False
        self.refresh()
        return done

    def cancel_all(self):
        self.jobman.cancel_all()
        for r in list(self.rows):
            if r['job'] is None and r['cancel'] is not None:
                r['cancel']()
        runner = getattr(self.win, '_study_runner', None)
        if runner is not None:
            runner.cancel_all()                     # what the dashboard still had queued behind them
        self.refresh()

    def copy_error(self, key) -> str:
        r = self._row(key)
        text = r['error'] if r is not None else ''
        QApplication.clipboard().setText(text)
        self.win.msg('Copied the error message')
        return text

    def open_page(self, page):
        self.win.set_page(page)
