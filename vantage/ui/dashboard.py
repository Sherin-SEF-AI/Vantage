"""The study dashboard: what is out of date, and run it.

One page (Window ▸ Studies, the status bar's Studies button) lists every study of core.studies.REGISTRY with its state
for the design as it is now (never run, current, out of date, queued, running, failed), a one-line summary of the
result it has, how long its last run took, and Open / Run / Cancel. "Run out of date" and "Run all" start the studies
that can run without the user, a few at a time, in dependency order; the others are listed as "needs you" with the
reason (a CARLA server, a recording, a download, the user's own command …) and never start from here.

Nothing is computed to draw the page, and opening it starts nothing:

- study_state() reads what the app already holds: the study's page when it is built on ui.pagebase.PageBase (`busy`,
  `error`, `result`, `stale`), else the assistant's page guide (page_guide.page_state: the controllers on the app
  context, the window's jobs), else the study module's `cached` piece when that is a pure look-up (lookup_only), else
  what a run from this page left with the StudyRunner.
- StudyRunner starts the runs: a PageBase page's own run() in the JobManager lane 'studies' (LANE_LIMIT at a time, so
  the machine is not swamped; each is in the job list and cancels there), a page computed on the spot in turn, a page
  not yet on the base through its own Run button (only the ones in LEGACY_RUN), and a study without a page through the
  registry (Study.call('run', …)) as a job of the same lane.

A new study appears here by being in core.studies._TABLE; with `page=<its page id>` and that page in
ui.mainwindow.PAGE_CLASSES (built on PageBase), Open goes there and its state, summary and Run are the page's."""
from __future__ import annotations

import importlib
import time

from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QSizePolicy, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from ..core import studies as ST
from . import icons
from .jobs import QUEUED as JOB_QUEUED
from .theme import THEME, mono
from .widgets import ROW_H, SegmentedControl, button, hline, hscroll, label

NEVER, CURRENT, STALE, QUEUED, RUNNING, FAILED = 'never', 'current', 'stale', 'queued', 'running', 'failed'
STATES = (NEVER, CURRENT, STALE, QUEUED, RUNNING, FAILED)
STATE_TEXT = {NEVER: 'Never run', CURRENT: 'Current', STALE: 'Out of date', QUEUED: 'Queued', RUNNING: 'Running',
              FAILED: 'Failed'}
STATE_ICON = {CURRENT: 'good', STALE: 'warning', FAILED: 'critical'}
LANE = 'studies'                # the JobManager lane of the runs started here
LANE_LIMIT = 2                  # … of which this many run at once
AHEAD = 2                       # … and this many more wait in the lane (each holds a snapshot of the project)

# what a run needs from outside (core.studies: Study._needs), as the reason it does not start from here
NEED_TEXT = {'carla': 'needs a CARLA server: start it on its page',
             'recording': 'needs a recorded drive that you choose on its page',
             'torch': 'needs PyTorch and the GPU: start it on its page',
             'detector': 'needs a detector model (a download): start it on its page'}
BLOCKING = tuple(NEED_TEXT)
# studies that never start from here whatever their page says, and why
NEEDS_YOU = {
    'automation': 'runs your own commands: start it on its page',
    'dataset': 'writes a dataset into a folder that you choose',
    'optimiser': 'a search of minutes that you steer on its page',
    'experiments': 'a designed experiment of many runs: start it on its page',
    'perf_model': 'trains a model: start it on its page',
    'designer': 'a design search that you steer (reading documents uses the assistant\'s paid API)',
    'brackets': 'generates printable parts: start it on its page',
    'lidar_calib': 'needs captures of a board from the real rig',
    'trigger_fw': 'builds firmware projects with the toolchains on this computer',
    'edge': 'writes the in-car watchdog\'s configuration: start it on its page',
    'sim': 'drives CARLA: start it on its page',
    'fleet': 'needs the fleet\'s measured poses, which you import on its page',
    'fleet_twin': 'needs the fleet\'s measurements, which you import on its page',
}
# pages not built on PageBase whose Run button starts a plain computation on the design: pressed from here
LEGACY_RUN = ('tolerance', 'volume', 'perception', 'coverage', 'critical', 'terrain', 'requirements')
_COMPUTES = frozenset({'run', 'get_or_compute', 'compute', 'put'})


# =========================================================================================== reading what is held
def lookup_only(fn) -> bool:
    """Is a study's `cached` piece a pure look-up? Some modules' cached() work the study out when nothing is held
    (harness.cached, materials.cached_run): those are never called to draw the dashboard. Told from the names the
    function (and the lambdas in it) refers to, which a frozen build has too."""
    code = getattr(fn, '__code__', None)
    if code is None:
        return False
    names, todo = set(), [code]
    while todo:
        c = todo.pop()
        names.update(c.co_names)
        todo += [k for k in c.co_consts if hasattr(k, 'co_names')]
    return not (names & _COMPUTES)


def one_line(summary, limit=150) -> str:
    """A study's summary (a dict, a string or a list, as its module gives it) as one line."""
    if summary is None:
        return ''
    if isinstance(summary, str):
        text = summary
    elif isinstance(summary, dict):
        text = ''
        for k in ('headline', 'verdict_text', 'message', 'text', 'summary', 'verdict'):
            v = summary.get(k)
            if isinstance(v, str) and v.strip():
                text = v
                break
        if not text:
            bits = []
            for k, v in summary.items():
                if k in ('schema', 'variant', 'variant_uid', 'seconds', 'ms', 'study', 'settings') or v is None:
                    continue
                if isinstance(v, bool):
                    v = 'yes' if v else 'no'
                elif isinstance(v, float):
                    v = f'{v:.3g}'
                elif isinstance(v, (list, tuple, dict)):
                    if not v:
                        continue
                    v = f'{len(v)}'
                elif not isinstance(v, (int, str)):
                    continue
                bits.append(f'{str(k).replace("_", " ")} {v}')
                if len(bits) == 4:
                    break
            text = ' · '.join(bits)
    elif isinstance(summary, (list, tuple)):
        text = one_line(summary[0], limit) if summary else ''
    else:
        text = str(summary)
    text = ' '.join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def _seconds_of(result):
    """How long a result says it took (the modules keep it as .seconds, .metrics['seconds'] or .ms), or None."""
    for get in (lambda r: r.seconds, lambda r: r.metrics['seconds'], lambda r: r.ms / 1000.0):
        try:
            v = float(get(result))
        except Exception:                                        # noqa: BLE001 — not kept that way
            continue
        if v == v and v >= 0:
            return v
    return None


_SUMMARIES: dict = {}            # study id -> (the result object, its line): a summary is made once per result


def summary_line(study, result) -> str:
    """Study.call('summary', result) as one line ('' when the module has none or it does not take this result)."""
    hit = _SUMMARIES.get(study.id)
    if hit is not None and hit[0] is result:
        return hit[1]
    try:
        line = one_line(study.call('summary', result))
    except Exception:                                            # noqa: BLE001 — an odd result never breaks the list
        line = ''
    _SUMMARIES[study.id] = (result, line)
    return line


def _guide_state(study, project, window):
    """The page guide's state of the study's page (cheap: it reads what the app holds), or None."""
    if not study.page or study.page != study.id:
        return None
    try:
        from ..assistant import page_guide as PG
        if study.page not in PG.GUIDES:
            return None
        return PG.page_state(study.page, project, window)
    except Exception:                                            # noqa: BLE001 — the guide is a courtesy here
        return None


def _is_base(pg) -> bool:
    from .pagebase import PageBase
    return isinstance(pg, PageBase)


_PAGE_KIND: dict = {}            # page id -> 'base' | 'sync' | 'legacy' (its class, looked up once)


def page_kind(page) -> str:
    """'base' (built on PageBase, runs on a worker), 'sync' (SyncPage: on the spot), 'legacy' (its own shell), or ''
    when there is no such page. Read off the class, without building the page."""
    if not page:
        return ''
    hit = _PAGE_KIND.get(page)
    if hit is None:
        from .mainwindow import PAGE_CLASSES
        from .pagebase import PageBase, SyncPage
        if page not in PAGE_CLASSES:
            return ''
        mod, cls = PAGE_CLASSES[page]
        try:
            c = getattr(importlib.import_module(f'.workspaces.{mod}', __package__), cls)
            hit = 'sync' if issubclass(c, SyncPage) else 'base' if issubclass(c, PageBase) else 'legacy'
        except Exception:                                        # noqa: BLE001 — a page that does not import
            hit = 'legacy'
        _PAGE_KIND[page] = hit
    return hit


def run_kind(study) -> str:
    """How a run of the study is started from the dashboard: 'base' / 'sync' (its page's run()), 'legacy' (its
    page's own Run button), 'generic' (Study.call('run', project, …) as a job), or '' (not from here)."""
    if study.page:
        if study.page != study.id:
            return ''
        kind = page_kind(study.page)
        if kind == 'legacy':
            return 'legacy' if study.id in LEGACY_RUN else ''
        return kind
    try:
        return 'generic' if study.accepts('run')[:1] == ('project',) else ''
    except Exception:                                            # noqa: BLE001 — a module that does not import
        return ''


def needs_you(study, guide=None) -> str:
    """Why the study does not start from the dashboard ('' when it can): it needs CARLA, a recording, a download,
    hardware, a paid API or a choice only the user can make. guide: its page_state, when it has one."""
    why = NEEDS_YOU.get(study.id)
    if why:
        return why
    if study.page and study.page != study.id:
        owner = ST.get(study.page)
        return f'part of the {owner.label if owner is not None else study.page} page: run it there'
    for n in BLOCKING:
        if n in getattr(study, '_needs', ()):
            return NEED_TEXT[n]
    if guide:
        if guide.get('long'):
            return f'long work ({guide["long"]}): start it on its page'
        if guide.get('missing'):
            m = guide['missing'][0]
            return f'needs {m.get("text", "an input")}' + (f' ({m["how"]})' if m.get('how') else '')
    kind = run_kind(study)
    if not kind:
        if not study.page:
            return 'runs where it is used (it has no page of its own)'
        if guide and guide.get('auto') and not guide.get('run'):
            return 'works itself out while its page is open: open it'
        return 'runs from its own page'
    return ''


def study_state(study, project, window, runner=None) -> dict:
    """The one place that decides a study's state for the design as it is now. Nothing is computed: it reads the
    study's page (built on PageBase: busy, error, result, stale), else the page guide's page_state, else the module's
    look-up-only `cached` piece, else what a run from the dashboard left with the runner.

    {'id', 'label', 'page', 'state' (STATES), 'summary' (one line, '' without a result), 'seconds' (the last run's,
    or None), 'source' ('page' | 'guide' | 'cache' | 'runner' | 'none'), 'error', 'needs_you' (why it does not start
    from here, or ''), 'can_run', 'can_cancel', 'can_open'}."""
    pages = getattr(window, '_page_widgets', None) or {}
    own = bool(study.page) and study.page == study.id
    pg = pages.get(study.page) if own else None
    out = {'id': study.id, 'label': study.label, 'page': study.page, 'state': NEVER, 'summary': '', 'seconds': None,
           'source': 'none', 'error': '', 'needs_you': '', 'can_run': False, 'can_cancel': False,
           'can_open': bool(study.page)}
    guide = _guide_state(study, project, window)
    result = None
    if pg is not None and _is_base(pg):
        out['source'] = 'page'
        result = pg.result
        stale = pg.stale() if callable(pg.stale) else pg.stale
        if pg.busy:
            out['state'] = QUEUED if pg.queued() else RUNNING
        elif pg.error:
            out['state'], out['error'] = FAILED, pg.error
        elif result is None:
            out['state'] = NEVER
        else:
            out['state'] = STALE if stale else CURRENT
        out['seconds'] = pg.last_run_s
        if result is not None:
            line = pg.status_text if not pg.busy and not pg.error else ''
            out['summary'] = one_line(line) or summary_line(study, result)
    elif guide is not None and guide.get('status') in ('running', 'stale', 'done'):
        out['source'] = 'guide'
        out['state'] = {'running': RUNNING, 'stale': STALE, 'done': CURRENT}[guide['status']]
        if guide.get('has_result'):
            found = guide.get('findings') or []
            out['summary'] = (one_line(found[0].get('message') if found else '') or one_line(guide.get('summary'))
                              or one_line(guide.get('headline')))
            job = _last_job(window, pg, study)
            out['seconds'] = job.seconds() if job is not None else _seconds_of_summary(guide.get('summary'))
    if out['source'] == 'none':
        fn = None
        try:
            fn = study.cached
        except Exception:                                        # noqa: BLE001 — a module that does not import
            pass
        if fn is not None and lookup_only(fn):
            try:
                result = fn(project)
            except Exception:                                    # noqa: BLE001 — too little of a project to key
                result = None
            if result is not None:
                out.update(source='cache', state=CURRENT, summary=summary_line(study, result),
                           seconds=_seconds_of(result))
    if runner is not None:
        runner.overlay(study, out)
    why = needs_you(study, guide)
    out['needs_you'] = why
    idle = out['state'] not in (RUNNING, QUEUED)
    out['can_run'] = not why and idle
    out['can_cancel'] = not idle and (out['source'] == 'page' or runner is not None and runner.owns(study.id))
    return out


def _seconds_of_summary(summary):
    try:
        v = float((summary or {}).get('seconds'))
        return v if v >= 0 else None
    except (TypeError, ValueError):
        return None


def _last_job(window, pg, study):
    jm = getattr(window, 'jobman', None)
    if jm is None or not hasattr(jm, 'last_of'):
        return None
    return jm.last_of(pg, kind=study.id) if pg is not None else jm.last_of(kind=study.id)


def all_states(project, window, runner=None) -> list:
    """study_state of every study of the registry, in its order."""
    return [study_state(s, project, window, runner) for s in ST.all()]


def counts(states) -> dict:
    out = {s: 0 for s in STATES}
    out['needs_you'] = 0
    for st in states:
        out[st['state']] += 1
        if st['needs_you']:
            out['needs_you'] += 1
    return out


def counts_text(c: dict) -> str:
    bits = [f'{c[CURRENT]} current', f'{c[STALE]} out of date', f'{c[NEVER]} never run']
    if c[RUNNING] or c[QUEUED]:
        bits.append(f'{c[RUNNING]} running' + (f', {c[QUEUED]} queued' if c[QUEUED] else ''))
    if c[FAILED]:
        bits.append(f'{c[FAILED]} failed')
    bits.append(f'{c["needs_you"]} need you')
    return ' · '.join(bits)


def run_order(ids) -> list:
    """The studies in dependency order, as far as the registry knows it (Study.needs): the ones that need nothing
    first, then the ones that need a coverage engine, then the ones that read the coverage analysis' result; the
    table's order within each."""
    index = {s.id: i for i, s in enumerate(ST.all())}

    def rank(sid):
        s = ST.get(sid)
        try:
            needs = s.needs
        except Exception:                                        # noqa: BLE001 — a module that does not import: last
            needs = ()
        return (2 if 'analysis' in needs else 1 if 'engine' in needs else 0, index.get(sid, 999))
    return sorted(dict.fromkeys(i for i in ids if ST.get(i) is not None), key=rank)


# =========================================================================================== running
class StudyRunner(QObject):
    """Starts the studies the dashboard is asked to run, a few at a time, and knows what it started."""
    changed = pyqtSignal()                  # the queue, or one of its studies' state, changed

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.pending: list[str] = []        # study ids waiting to be started, in the order they will be
        self.active: dict[str, dict] = {}   # id -> {'kind', 't0', 'pg' | 'job'}
        self.failed: dict[str, str] = {}    # id -> why its last run from here failed or did not start
        self.held: dict[str, tuple] = {}    # id -> (key, result): a generic run's result its module does not cache
        self.seconds: dict[str, float] = {}     # id -> how long its last run from here took
        self._asked_analysis = False
        self._shut = False
        self.timer = QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self._tick)
        window.jobman.set_lane_limit(LANE, LANE_LIMIT)

    # ------------------------------------------------------------------ what study_state asks
    def owns(self, sid) -> bool:
        return sid in self.pending or sid in self.active

    def key_of(self, study):
        """What a generic result is for: the module's cache key of the project, else the store's revision."""
        store = self.win.store
        try:
            if study.cache_key is not None:
                return ('key', study.call('cache_key', store.project))
        except Exception:                                        # noqa: BLE001 — a key that cannot be made
            pass
        return ('rev', store.generation, store.revision)

    def overlay(self, study, out: dict):
        """Lay what this runner knows over a state read elsewhere: queued and running from here, a held result, the
        last run's time and failure."""
        sid = study.id
        if out['source'] == 'none' and sid in self.held:
            key, res = self.held[sid]
            out.update(source='runner', state=CURRENT if key == self.key_of(study) else STALE,
                       summary=summary_line(study, res))
        if out['seconds'] is None and sid in self.seconds:
            out['seconds'] = self.seconds[sid]
        if sid in self.pending:
            out['state'] = QUEUED
        elif sid in self.active and out['state'] not in (RUNNING, QUEUED):
            job = self.active[sid].get('job')
            out['state'] = QUEUED if job is not None and job.status == JOB_QUEUED else RUNNING
        elif sid in self.failed and out['state'] in (NEVER, STALE):
            out['state'], out['error'] = FAILED, self.failed[sid]

    # ------------------------------------------------------------------ asking
    def queue(self, ids) -> list:
        """Queue these studies (the ones that can start from here and are not queued or running already), in
        dependency order. The ids queued."""
        if self._shut:
            return []
        project = self.win.store.project
        took = []
        for sid in run_order(ids):
            study = ST.get(sid)
            if self.owns(sid):
                continue
            st = study_state(study, project, self.win, self)
            if not st['can_run']:
                continue
            self.failed.pop(sid, None)
            self.pending.append(sid)
            took.append(sid)
        if took:
            self._asked_analysis = False
            self.timer.start()
            self.changed.emit()
        return took

    def cancel(self, sid) -> bool:
        """Take a study out of the queue, or stop its run."""
        if sid in self.pending:
            self.pending.remove(sid)
            self.changed.emit()
            return True
        info = self.active.pop(sid, None)
        study = ST.get(sid)
        pg = (info or {}).get('pg') or self.win._page_widgets.get(study.page if study is not None else '')
        done = False
        if info is not None and info.get('job') is not None:
            done = self.win.jobman.cancel(info['job'])
        elif pg is not None and _is_base(pg):
            done = bool(pg.cancel())
        elif info is not None and info['kind'] == 'legacy':
            done = _cancel_legacy(self.win, sid)
        self.changed.emit()
        return done

    def cancel_all(self):
        del self.pending[:]
        for sid in list(self.active):
            self.cancel(sid)
        self.changed.emit()

    def shutdown(self):
        self._shut = True
        del self.pending[:]
        self.active.clear()
        try:
            self.timer.stop()
        except RuntimeError:
            pass

    # ------------------------------------------------------------------ the queue
    def _analysis_current(self) -> bool:
        an = self.win.ctx.analysis
        return an.result is not None and not an.stale and not an._busy and not an.timer.isActive()

    def _tick(self):
        if self._shut or sip.isdeleted(self.win):
            return
        moved = self._reap()
        moved = self._start_next() or moved
        if not self.pending and not self.active:
            self.timer.stop()
        if moved:
            self.changed.emit()

    def _reap(self) -> bool:
        """Take the studies that have ended out of `active`."""
        moved = False
        for sid, info in list(self.active.items()):
            kind = info['kind']
            if kind == 'base':
                pg = info['pg']
                if sip.isdeleted(pg) or not pg.busy:
                    if not sip.isdeleted(pg) and pg.error:
                        self.failed[sid] = pg.error
                    del self.active[sid]
                    moved = True
            elif kind == 'generic':
                if not info['job'].active:
                    del self.active[sid]
                    moved = True
            elif time.time() - info['t0'] > 0.6 and not _legacy_busy(self.win, sid):
                self.seconds[sid] = time.time() - info['t0']
                del self.active[sid]
                moved = True
        return moved

    def _start_next(self) -> bool:
        """Start one study of the queue per tick (building a page takes a moment): the first that may start now."""
        laned = sum(1 for i in self.active.values() if i['kind'] in ('base', 'generic'))
        legacy = any(i['kind'] == 'legacy' for i in self.active.values())
        for sid in list(self.pending):
            study = ST.get(sid)
            kind = run_kind(study)
            try:
                wants_analysis = 'analysis' in study.needs
            except Exception:                                    # noqa: BLE001 — its module does not import
                wants_analysis = False
            if wants_analysis and not self._analysis_current():
                if not self._asked_analysis:                     # the coverage analysis first, once
                    self._asked_analysis = True
                    self.win.ctx.analysis.request(force=True)
                continue
            if kind in ('base', 'generic') and laned >= LANE_LIMIT + AHEAD:
                continue
            if kind == 'legacy' and legacy:
                continue
            self.pending.remove(sid)
            try:
                self._start(study, kind)
            except Exception as e:                               # noqa: BLE001 — one study failing to start
                self.failed[sid] = f'{type(e).__name__}: {e}'
            return True
        return False

    def _start(self, study, kind):
        win, sid = self.win, study.id
        if kind in ('base', 'sync'):
            pg = win.page(study.page)
            if kind == 'sync' or not hasattr(pg, 'run_in_lane'):
                ok = pg.run()
            else:
                ok = pg.run_in_lane(LANE)
            if pg.busy:
                self.active[sid] = {'kind': 'base', 'pg': pg, 't0': time.time()}
            elif pg.error:
                self.failed[sid] = pg.error
            elif not ok and pg.result is None:
                self.failed[sid] = 'It did not start: ' + (pg.status.text() or 'open its page to see why')
        elif kind == 'legacy':
            from ..assistant import page_guide as PG
            g = PG.GUIDES.get(study.page)
            pg = win.page(study.page)
            btn = getattr(pg, g.run, None) if g is not None and g.run else None
            if btn is None or not btn.isEnabled():
                self.failed[sid] = 'Its Run button is not available now: open its page'
                return
            btn.click()
            self.active[sid] = {'kind': 'legacy', 'pg': pg, 't0': time.time()}
        elif kind == 'generic':
            self._start_generic(study)
        else:
            self.failed[sid] = 'It does not start from here: open its page'

    def _start_generic(self, study):
        """A study without a page: its module's run(project, …) as a job of the lane, on a snapshot."""
        win, sid = self.win, study.id
        snap = win.store.project.snapshot()
        key = self.key_of(study)
        engine = win._shared_engine()
        an = win.ctx.analysis
        res = an.result if self._analysis_current() else None
        cached = study.cached is not None and lookup_only(study.cached)
        runner = self

        def work(progress, cancel):
            return study.call('run', snap, engine=engine, res=res, cancel=_Cancel(cancel),
                              progress=lambda f, *a: progress(f, a[0] if a and isinstance(a[0], str) else ''))

        def done(result):
            job = runner.active.get(sid, {}).get('job')
            if job is not None:
                runner.seconds[sid] = job.seconds()
            if result is None:
                return
            if not cached:
                runner.held[sid] = (key, result)

        def failed(msg):
            runner.failed[sid] = msg
        job = win.jobman.start(study.label, work, done, failed, kind=sid, owner=self, lane=LANE, bound=True)
        if job is None:
            self.failed[sid] = 'A run of it is going already'
            return
        self.active[sid] = {'kind': 'generic', 'job': job, 't0': time.time()}


class _Cancel:
    """The job's cancel as the modules take it: most call it, a few ask it like a threading.Event."""

    def __init__(self, fn):
        self._fn = fn

    def __call__(self) -> bool:
        return bool(self._fn())

    def is_set(self) -> bool:
        return bool(self._fn())


def _legacy_busy(win, sid) -> bool:
    from ..assistant import page_guide as PG
    g = PG.GUIDES.get(sid)
    return bool(g is not None and PG._flag(g.busy, win._page_widgets.get(sid), win))


def _cancel_legacy(win, sid) -> bool:
    """Stop a page's own run where the app has a handle on it: a window job of its kind, or its controller."""
    from ..assistant import page_guide as PG
    g = PG.GUIDES.get(sid)
    done = False
    for part in (g.busy if g is not None else '').split('|'):
        if part.startswith('job:'):
            job = win.jobman.by_kind(part[4:])
            done = bool(job is not None and win.jobman.cancel(job)) or done
        elif part.startswith('ctx:'):
            ctl = getattr(win.ctx, part[4:].split('.')[0], None)
            if callable(getattr(ctl, 'cancel', None)):
                ctl.cancel()
                done = True
    return done


# =========================================================================================== the page
FILTERS = (('all', 'All'), ('todo', 'To run'), ('needs', 'Needs you'), ('done', 'Current'))
COLS = ('Study', 'State', 'Summary', 'Last run', '')


def _fmt_seconds(s) -> str:
    if s is None:
        return ''
    if s < 0.1:
        return f'{s * 1000:.0f} ms'
    if s < 60:
        return f'{s:.1f} s'
    return f'{int(s // 60)} min {int(s % 60):02d} s'


class DashboardPage(QWidget):
    """Window ▸ Studies: every study's state for the design as it is now, and Run for what is out of date."""
    honest_size = True          # the main window leaves this page's size policy and minimum alone

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.win = ctx.window
        self.runner = self.win.study_runner
        self.states: list[dict] = []
        self.filter = 'all'
        self._shut = False
        self._row_ids: list[str] = []
        self._buttons: dict[str, dict] = {}
        self.setObjectName('base')
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        top = QHBoxLayout()
        self.heading = label('Studies')
        top.addWidget(self.heading)
        top.addStretch(1)
        self.count_label = label('', muted=True, small=True)
        top.addWidget(self.count_label)
        lay.addLayout(top)
        lay.addWidget(hline())
        lay.addWidget(label('Every study and whether its result is of the design as it is now. Nothing runs by '
                            'opening this page. Run out of date and Run all start the studies that need nothing from '
                            'you, a few at a time; the others say what they need.', muted=True, small=True, wrap=True))
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.b_run_stale = button('Run out of date', 'primary', 'play',
                                  'Run again every study whose result is older than the design')
        self.b_run_stale.clicked.connect(lambda: self.run_stale())
        self.b_run_all = button('Run all', None, 'play',
                                'Run every study that is not current and needs nothing from you')
        self.b_run_all.clicked.connect(lambda: self.run_all())
        self.b_cancel_all = button('Cancel all', 'ghost', None, 'Empty the queue and stop the runs started here')
        self.b_cancel_all.clicked.connect(lambda: self.runner.cancel_all())
        self.seg = SegmentedControl(FILTERS, 'all')
        self.seg.changed.connect(self.set_filter)
        for w in (self.b_run_stale, self.b_run_all, self.b_cancel_all):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.seg)
        lay.addWidget(hscroll(bar))
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(list(COLS))
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(ROW_H + 6)
        self.table.horizontalHeader().setFixedHeight(ROW_H)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setMinimumHeight(160)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hh.setMinimumSectionSize(60)
        self.table.cellDoubleClicked.connect(self._double_clicked)
        lay.addWidget(self.table, 1)
        self._timer = QTimer(self)              # a refresh a moment after the last change (never per progress tick)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.refresh)
        self._conns = []
        for sig in (ctx.store.changed, ctx.store.project_replaced, self.win.jobman.changed, self.runner.changed,
                    ctx.analysis.finished, THEME.changed):
            sig.connect(self._later)
            self._conns.append(sig)

    # ------------------------------------------------------------------ following the app
    def _later(self, *_):
        if not self._shut and self.isVisible() and not self._timer.isActive():
            self._timer.start()

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    def activate(self):
        self.refresh()

    def shutdown(self):
        """The window is closing: nothing of the store or the jobs reaches this page any more."""
        if self._shut:
            return
        self._shut = True
        self._timer.stop()
        for sig in self._conns:
            try:
                sig.disconnect(self._later)
            except (TypeError, RuntimeError):
                pass
        self._conns = []

    # ------------------------------------------------------------------ the list
    def set_filter(self, key):
        self.filter = key
        self.seg.set_value(key)
        self.refresh()

    def _shown_states(self):
        f = self.filter
        if f == 'todo':
            return [s for s in self.states if s['state'] in (NEVER, STALE, FAILED, QUEUED, RUNNING)
                    and not s['needs_you']]
        if f == 'needs':
            return [s for s in self.states if s['needs_you']]
        if f == 'done':
            return [s for s in self.states if s['state'] == CURRENT]
        return list(self.states)

    def state_of(self, sid) -> dict | None:
        return next((s for s in self.states if s['id'] == sid), None)

    def refresh(self):
        """Read every study's state again and show it. Nothing is computed and nothing starts."""
        if self._shut or sip.isdeleted(self):
            return
        self.states = all_states(self.ctx.store.project, self.win, self.runner)
        c = counts(self.states)
        self.count_label.setText(counts_text(c))
        stale = [s for s in self.states if s['state'] == STALE and s['can_run']]
        todo = [s for s in self.states if s['state'] in (NEVER, STALE, FAILED) and s['can_run']]
        self.b_run_stale.setEnabled(bool(stale))
        self.b_run_stale.setText(f'Run out of date ({len(stale)})' if stale else 'Run out of date')
        self.b_run_all.setEnabled(bool(todo))
        self.b_run_all.setText(f'Run all ({len(todo)})' if todo else 'Run all')
        self.b_cancel_all.setEnabled(bool(self.runner.pending or self.runner.active))
        shown = self._shown_states()
        ids = [s['id'] for s in shown]
        if ids != self._row_ids:
            self._build_rows(shown)
        for r, st in enumerate(shown):
            self._fill_row(r, st)
        if hasattr(self.win, '_studies_counted'):
            self.win._studies_counted(c)

    def _build_rows(self, shown):
        t = self.table
        t.setRowCount(0)
        t.setRowCount(len(shown))
        self._row_ids = [s['id'] for s in shown]
        self._buttons = {}
        for r, st in enumerate(shown):
            sid = st['id']
            for c in range(4):
                it = QTableWidgetItem('')
                if c == 3:
                    it.setFont(mono(11))
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                t.setItem(r, c, it)
            cell = QWidget()
            h = QHBoxLayout(cell)
            h.setContentsMargins(4, 1, 4, 1)
            h.setSpacing(4)
            b_open = button('Open', 'ghost', None, 'Open the study\'s page')
            b_open.clicked.connect(lambda _=False, s=sid: self.open_study(s))
            b_run = button('Run', None, None, '')
            b_run.clicked.connect(lambda _=False, s=sid: self.run_study(s))
            b_cancel = button('Cancel', 'ghost', None, 'Take it out of the queue, or stop its run')
            b_cancel.clicked.connect(lambda _=False, s=sid: self.runner.cancel(s))
            for b in (b_open, b_run, b_cancel):
                b.setFixedHeight(ROW_H)
                h.addWidget(b)
            # Run and Cancel take the same place: one of them shows
            self._buttons[sid] = {'open': b_open, 'run': b_run, 'cancel': b_cancel}
            t.setCellWidget(r, 4, cell)

    def _fill_row(self, r, st):
        t = self.table
        name, state, summ, secs = (t.item(r, c) for c in range(4))
        name.setText(st['label'])
        name.setToolTip(st['label'] + (f' · page {st["page"]}' if st['page'] else ' · no page of its own'))
        text = STATE_TEXT[st['state']]
        state.setText(text)
        sev = STATE_ICON.get(st['state'])
        if sev:
            state.setIcon(icons.status_icon(sev, 12))
        elif st['state'] in (RUNNING, QUEUED):
            state.setIcon(icons.icon('play', 12))
        else:
            state.setIcon(QIcon())
        if st['state'] == FAILED:
            line = 'Failed: ' + (st['error'].splitlines()[0] if st['error'] else 'see its page')
            tip = st['error']
        elif st['summary']:
            line, tip = st['summary'], st['summary']
            if st['needs_you']:
                tip += '\nTo run it again: ' + st['needs_you']
        elif st['needs_you']:
            line = 'Needs you: ' + st['needs_you']
            tip = line
        else:
            line, tip = '', ''
        summ.setText(line)
        summ.setToolTip(tip)
        muted = THEME.color('muted')
        summ.setForeground(muted if (not st['summary'] and st['state'] != FAILED) else THEME.color('ink'))
        secs.setText(_fmt_seconds(st['seconds']))
        b = self._buttons.get(st['id'])
        if b is None:
            return
        b['open'].setEnabled(st['can_open'])
        busy = st['state'] in (RUNNING, QUEUED)
        b['run'].setVisible(not busy)
        b['cancel'].setVisible(busy)
        b['cancel'].setEnabled(st['can_cancel'])
        b['run'].setEnabled(st['can_run'])
        b['run'].setToolTip('Run it now' if st['can_run'] else (st['needs_you'] or 'It is running'))

    # ------------------------------------------------------------------ acting
    def _double_clicked(self, r, c):
        if 0 <= r < len(self._row_ids):
            self.open_study(self._row_ids[r])

    def open_study(self, sid) -> bool:
        study = ST.get(sid)
        if study is None or not study.page:
            return False
        self.win.set_page(study.page)
        return True

    def run_study(self, sid) -> bool:
        took = self.runner.queue([sid])
        self.refresh()
        return bool(took)

    def run_stale(self) -> list:
        """Run again every study whose result is older than the design (and that needs nothing from the user)."""
        self.states = all_states(self.ctx.store.project, self.win, self.runner)
        took = self.runner.queue([s['id'] for s in self.states if s['state'] == STALE and s['can_run']])
        self.refresh()
        return took

    def run_all(self) -> list:
        """Run every study that is not current (never run, out of date, failed) and needs nothing from the user."""
        self.states = all_states(self.ctx.store.project, self.win, self.runner)
        took = self.runner.queue([s['id'] for s in self.states
                                  if s['state'] in (NEVER, STALE, FAILED) and s['can_run']])
        self.refresh()
        return took


__all__ = ['DashboardPage', 'StudyRunner', 'study_state', 'all_states', 'needs_you', 'run_kind', 'run_order',
           'lookup_only', 'one_line', 'counts', 'counts_text', 'STATES', 'LANE', 'LANE_LIMIT', 'NEEDS_YOU',
           'LEGACY_RUN']
