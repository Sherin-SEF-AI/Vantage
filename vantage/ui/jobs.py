"""Background jobs of a window: one place that starts them, shows them, cancels them and decides whether a result that
comes back late may still be delivered.

A job is fn(progress, cancel) -> result on a worker thread; on_done(result) (or on_failed(message)) is called on the
main thread. A job is bound to the project it was started on (ProjectStore.generation): when another project is
opened meanwhile it is asked to stop and whatever it returns is dropped, never delivered. Jobs in a named lane run one
at a time, in the order they were started (the others wait as 'queued'), or a few at a time in a lane given a limit
(set_lane_limit: the study dashboard's "Run all" lane); jobs without a lane start at once. Every job can be cancelled
on its own; the last ones that ended are kept as a short history.

The main window owns one JobManager (window.jobman) and its status bar lists what it runs; a page built on
ui.pagebase.PageBase registers its runs with it. MainWindow.run_job() is the older entry on top of it."""
from __future__ import annotations

import threading
import time
import traceback
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QObject, pyqtSignal

QUEUED, RUNNING, DONE, FAILED, CANCELLED, DROPPED = 'queued', 'running', 'done', 'failed', 'cancelled', 'dropped'
ACTIVE = (QUEUED, RUNNING)
HISTORY_KEPT = 40
QUIET_SHOWN_AFTER_S = 1.5       # a run a page started by itself is listed only once it has taken this long
DROPPED_TEXT = 'another project was opened while this ran: its result was dropped'


class Job:
    """One background job. Read its fields; change it only through cancel()."""

    def __init__(self, jid, title, kind='', owner=None, lane='', generation=None, visible=True, quiet=False):
        self.id = jid
        self.title = title
        self.kind = kind                    # a name for "is one of these running" ('' = none)
        self.owner = owner                  # the page or controller that started it (never called by the manager)
        self.lane = lane                    # '' = starts at once; jobs of one lane run one at a time
        self.generation = generation        # the project generation it belongs to (None: not bound to a project)
        self.visible = visible              # listed in the status bar
        self.quiet = quiet                  # … but only once it has run for a while (a page's own short re-run)
        self.status = QUEUED
        self.frac = 0.0
        self.text = ''
        self.error = ''
        self.created = time.time()
        self.started = None
        self.ended = None
        self.cancel_event = threading.Event()
        self._fn = self._on_done = self._on_failed = self._on_progress = None

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def cancel(self):
        """Ask the job to stop: its work sees cancel() turn true. A queued job never starts."""
        self.cancel_event.set()

    def seconds(self) -> float:
        if self.started is None:
            return 0.0
        return (self.ended or time.time()) - self.started

    def label(self) -> str:
        if self.status == QUEUED:
            return f'{self.title} · queued'
        if self.status == RUNNING and self.cancelled:
            return f'{self.title} · stopping…'      # asked to stop; its work has not looked yet
        return self.title + (f' · {self.text}' if self.text else '')

    # the main window kept its jobs as dicts ({'cancel': Event, 'state': (kind, frac, text), 'title': …}); code
    # written against that (win._jobs[kind]['cancel'].set()) reads a Job the same way
    def _legacy(self):
        return {'cancel': self.cancel_event, 'state': (self.kind, self.frac, self.text), 'title': self.title,
                'on_done': self._on_done, 'on_failed': self._on_failed, 'job': self}

    def __getitem__(self, key):
        return self._legacy()[key]

    def get(self, key, default=None):
        return self._legacy().get(key, default)

    def __contains__(self, key):
        return key in self._legacy()

    def __repr__(self):
        return f'<Job {self.id} {self.title!r} {self.status} {self.frac * 100:.0f} %>'


class _Relay(QObject):
    """Where the worker threads send progress and results: one object for the whole application, never deleted, so a
    worker never emits on a JobManager the main thread may be destroying at that moment (a page or a window deleted
    while its job still ran: a race no RuntimeError guard can catch, and a crash). It hands each one on to its manager
    on the main thread while that manager is still there and open."""
    progress = pyqtSignal(object, int, float, str)      # (weakref to the manager, id, fraction, text)
    ended = pyqtSignal(object, int, object, str)        # (weakref to the manager, id, result, error text or '')

    def __init__(self):
        super().__init__()
        self.progress.connect(self._progress)
        self.ended.connect(self._ended)

    @staticmethod
    def _open(ref):
        m = ref()
        if m is None or m._closed:
            return None
        try:
            if sip.isdeleted(m) or m.signalsBlocked():
                return None
        except RuntimeError:
            return None
        return m

    def _progress(self, ref, jid, frac, text):
        m = self._open(ref)
        if m is not None:
            m._on_progress(jid, frac, text)

    def _ended(self, ref, jid, result, error):
        m = self._open(ref)
        if m is not None:
            m._on_ended(jid, result, error)


_RELAY: _Relay | None = None


def _relay() -> _Relay:
    """The relay, made by the first JobManager (on the main thread, so it delivers there)."""
    global _RELAY
    if _RELAY is None:
        _RELAY = _Relay()
    return _RELAY


class JobManager(QObject):
    changed = pyqtSignal()                  # the list of jobs, or one's progress, changed
    started = pyqtSignal(object)            # Job: its work begins
    progressed = pyqtSignal(object)         # Job: frac and text moved
    finished = pyqtSignal(object)           # Job: ended (status done | failed | cancelled | dropped), callbacks called

    def __init__(self, store=None, parent=None):
        super().__init__(parent)
        self.store = store                  # a ProjectStore (its generation binds the jobs), or None
        self.jobs: list[Job] = []           # queued and running, oldest first
        self.history: list[Job] = []        # ended, oldest first, the last HISTORY_KEPT
        self.lane_limits: dict[str, int] = {}       # lane -> how many of its jobs run at once (default 1)
        self._next = 0
        self._closed = False
        self._relay = _relay()              # the workers report through it (see _Relay), never to this object
        self._ref = weakref.ref(self)
        if store is not None:
            store.project_replaced.connect(self._project_replaced)

    # ------------------------------------------------------------------ starting
    def generation(self):
        return getattr(self.store, 'generation', None) if self.store is not None else None

    def start(self, title, fn, on_done=None, on_failed=None, *, kind='', owner=None, on_progress=None, lane='',
              bound=True, exclusive=False, visible=True, quiet=False) -> Job | None:
        """Start (or queue, in a lane that is busy) fn(progress, cancel) -> result. progress(frac, text='') and
        cancel() -> bool are safe to call from the worker. On the main thread, later: on_done(result) when it
        returned, on_failed(message) when it raised (the message's first line is the error; the traceback follows),
        on_progress(frac, text) as it moves. A bound job (the default) belongs to the project open now: when another
        is opened it is cancelled and neither callback is called. exclusive: None is returned, and nothing starts,
        while a job of the same kind is queued or running. quiet: a run nobody asked for by hand (a page following
        an edit): it is listed only once it has taken QUIET_SHOWN_AFTER_S."""
        if self._closed:
            return None
        if exclusive and kind and self.by_kind(kind) is not None:
            return None
        self._next += 1
        job = Job(self._next, title, kind, owner, lane, self.generation() if bound else None, visible, quiet)
        job._fn, job._on_done, job._on_failed, job._on_progress = fn, on_done, on_failed, on_progress
        self.jobs.append(job)
        self._pump()
        self.changed.emit()
        return job

    def set_lane_limit(self, lane: str, limit: int):
        """Let up to `limit` jobs of a lane run at once (1, the default, is one at a time)."""
        self.lane_limits[lane] = max(1, int(limit))
        self._pump()
        self.changed.emit()

    def lane_limit(self, lane: str) -> int:
        return self.lane_limits.get(lane, 1)

    def _pump(self):
        """Start every queued job whose lane has room."""
        busy: dict[str, int] = {}
        for j in self.jobs:
            if j.status == RUNNING and j.lane:
                busy[j.lane] = busy.get(j.lane, 0) + 1
        for job in list(self.jobs):
            if job.status != QUEUED:
                continue
            if job.cancelled:                               # cancelled while it waited: it never starts
                self._finish(job, CANCELLED, deliver='done')
                continue
            if job.lane and busy.get(job.lane, 0) >= self.lane_limit(job.lane):
                continue
            if job.lane:
                busy[job.lane] = busy.get(job.lane, 0) + 1
            job.status, job.started = RUNNING, time.time()
            threading.Thread(target=self._work, args=(job,), daemon=True, name=f'vantage-job-{job.id}').start()
            self.started.emit(job)

    def _work(self, job):
        # runs on the worker thread: it touches only the relay (never deleted) and a weak reference to this manager
        jid, relay, ref = job.id, self._relay, self._ref

        def progress(frac, text=''):
            try:
                relay.progress.emit(ref, jid, float(frac), str(text or ''))
            except RuntimeError:                            # the application is ending
                pass
        try:
            res = job._fn(progress, job.cancel_event.is_set)
            out = (jid, res, '')
        except Exception as e:                              # noqa: BLE001 — reported through on_failed
            out = (jid, None, f'{type(e).__name__}: {e}\n{traceback.format_exc()}')
        try:
            relay.ended.emit(ref, *out)
        except RuntimeError:
            pass

    # ------------------------------------------------------------------ main thread
    def _job(self, jid):
        return next((j for j in self.jobs if j.id == jid), None)

    def _stale(self, job) -> bool:
        return job.generation is not None and job.generation != self.generation()

    def _on_progress(self, jid, frac, text):
        job = self._job(jid)
        if job is None or job.status != RUNNING:
            return
        job.frac, job.text = min(max(frac, 0.0), 1.0), text
        if job._on_progress is not None and not self._stale(job):
            job._on_progress(job.frac, text)
        self.progressed.emit(job)
        self.changed.emit()

    def _on_ended(self, jid, result, error):
        job = self._job(jid)
        if job is None:
            return
        if self._stale(job):                                # the project it worked on is no longer the one open
            self._finish(job, DROPPED, error=DROPPED_TEXT)
        elif error:
            self._finish(job, CANCELLED if job.cancelled else FAILED, error=error, deliver='failed')
        elif job.cancelled and result is None:              # stopped early: the owner hears on_done(None)
            self._finish(job, CANCELLED, deliver='done')
        else:
            job.frac = 1.0
            self._finish(job, DONE, result=result, deliver='done')
        self._pump()
        self.changed.emit()

    def _finish(self, job, status, error='', result=None, deliver=''):
        """Move a job to the history and call its owner back: deliver 'done' -> on_done(result) (None for a job that
        was cancelled), 'failed' -> on_failed(error), '' -> neither (dropped)."""
        job.status, job.ended, job.error = status, time.time(), error
        if job in self.jobs:
            self.jobs.remove(job)
        self.history.append(job)
        del self.history[:-HISTORY_KEPT]
        done, failed = job._on_done, job._on_failed
        job._fn = job._on_done = job._on_failed = job._on_progress = None     # the callbacks pin a page: let go
        try:
            if deliver == 'done' and done is not None:
                done(result)
            elif deliver == 'failed' and failed is not None:
                failed(error)
        finally:
            self.finished.emit(job)

    def _project_replaced(self, *_):
        for job in list(self.jobs):
            if self._stale(job):
                job.cancel()
                if job.status == QUEUED:
                    self._finish(job, DROPPED, error=DROPPED_TEXT)
        self._pump()
        self.changed.emit()

    # ------------------------------------------------------------------ asking and cancelling
    def running(self) -> list[Job]:
        return [j for j in self.jobs if j.status == RUNNING]

    def queued(self) -> list[Job]:
        return [j for j in self.jobs if j.status == QUEUED]

    def shown(self) -> list[Job]:
        """What the status bar lists: the running jobs, then the queued ones (a quiet one once it has lasted)."""
        def listed(j):
            return j.visible and (not j.quiet or j.seconds() >= QUIET_SHOWN_AFTER_S)
        return [j for j in self.running() if listed(j)] + [j for j in self.queued() if listed(j)]

    def by_kind(self, kind) -> Job | None:
        return next((j for j in self.jobs if j.kind == kind), None) if kind else None

    def of(self, owner) -> list[Job]:
        return [j for j in self.jobs if j.owner is owner]

    def last_of(self, owner=None, kind='') -> Job | None:
        """The newest ended job of an owner (or of a kind) still in the history."""
        for j in reversed(self.history):
            if (owner is not None and j.owner is owner) or (kind and j.kind == kind):
                return j
        return None

    def kinds(self) -> dict:
        """{kind: Job} of the queued and running jobs that have a kind (the main window's old _jobs)."""
        return {j.kind: j for j in self.jobs if j.kind}

    def cancel(self, job) -> bool:
        """Cancel one job (a Job or its id). A queued one ends at once; a running one when its work next looks."""
        job = job if isinstance(job, Job) else self._job(job)
        if job is None or not job.active:
            return False
        job.cancel()
        if job.status == QUEUED:
            self._finish(job, CANCELLED, deliver='done')
            self._pump()
        self.changed.emit()
        return True

    def cancel_all(self):
        for job in list(self.jobs):
            self.cancel(job)

    def cancel_owner(self, owner):
        for job in self.of(owner):
            self.cancel(job)

    def forget(self, job):
        """Cancel a job and never call its callbacks (its owner is going, or started the same work again)."""
        job = job if isinstance(job, Job) else self._job(job)
        if job is None:
            return
        job._on_done = job._on_failed = job._on_progress = None
        self.cancel(job)

    def shutdown(self):
        """The window is closing: every job is asked to stop and nothing is delivered any more."""
        self._closed = True
        for job in list(self.jobs):
            job._on_done = job._on_failed = job._on_progress = None
            job.cancel()
        try:
            self.blockSignals(True)
        except RuntimeError:
            pass
