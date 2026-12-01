"""Project store (undoable edits, selection, signals) and the background analysis controller."""
from __future__ import annotations

import logging
import copy
import json
import threading
import time
import traceback
from enum import Enum

from PyQt6.QtCore import QObject, pyqtSignal, QTimer
from PyQt6.QtGui import QUndoCommand, QUndoStack

from ..core.analysis import Engine
from ..core.project import Project, Camera, Variant, mirror_props  # noqa: F401  (re-exported for the UI)
from ..core import rules

_MERGE_ID = 4242


class Section(str, Enum):
    """The parts of a project an edit can change: what ProjectStore.changed carries and ProjectStore.edit takes. Each
    member is its old string ('variant' == Section.VARIANT, and a set of one holds the other), so code written with
    the bare strings keeps working. A study's own settings are a section each, named by study(key)."""
    VARIANT = 'variant'                # the active variant: its cameras and sensors
    VARIANTS = 'variants'              # the list of variants and which one is active
    VEHICLE = 'vehicle'
    RIG = 'rig'
    ROI = 'roi'
    OBSTACLES = 'obstacles'
    LIBRARY = 'library'                # camera modules, lenses, sensor models
    TARGETS = 'targets'
    ANALYSIS = 'analysis'              # the whole of project.analysis (coverage settings and every study's)
    ECU = 'ecu'
    FRAME = 'frame'
    NAME = 'name'
    PHOTOS = 'photos'
    STREAMS = 'streams'
    FLEET = 'fleet'
    HARDWARE = 'hardware'
    INSTALL_GUIDE = 'install_guide'

    __hash__ = str.__hash__            # (a str-Enum on Python 3.10 hashes by its name otherwise)

    def __str__(self):
        return self.value

    def __format__(self, spec):
        return format(self.value, spec)


STUDY_PREFIX = 'study:'


def study(key: str) -> str:
    """The section of one study's settings (project.analysis.<key>): 'study:power'. ProjectStore.edit_study emits it
    instead of 'analysis', so only what reads that study follows the edit."""
    return STUDY_PREFIX + str(key)


def is_study(section) -> bool:
    return str(section).startswith(STUDY_PREFIX)


# What the coverage analysis reads (core.analysis.Engine.analyse, and the mounts, targets and worst-camera figures the
# controller works out after it): the cameras and their lenses, the body and its occluder, the rig parts, the ROI, the
# obstacles, the calibration targets, and of project.analysis the cell, the obstacle mode, the densities, the housings
# and the road. A change to any other section (the ECU, the streams, the fleet, a study's own settings …) leaves the
# coverage result as it is: only the Issues list, which reads every study, is collected again.
COVERAGE_SECTIONS = frozenset({Section.VARIANT, Section.VARIANTS, Section.VEHICLE, Section.RIG, Section.ROI,
                               Section.OBSTACLES, Section.LIBRARY, Section.TARGETS, Section.ANALYSIS})
_KNOWN = frozenset(s.value for s in Section)

# Project.section() builds these from scratch (dataclasses.asdict or its own deepcopy): no second copy is needed
_FRESH = frozenset({'analysis', 'roi', 'ecu', 'obstacles', 'rig', 'targets', 'fleet', 'hardware', 'install_guide',
                    'name'})


def _frozen(o) -> str:
    """Settings as one comparable string."""
    try:
        return json.dumps(o, sort_keys=True, default=repr)
    except (TypeError, ValueError):
        return repr(o)


def needs_coverage(sections) -> bool:
    """Does a change to these sections call for the coverage analysis again? A name this module does not know counts
    as one that does."""
    for s in sections or ():
        s = str(s)
        if s in COVERAGE_SECTIONS or (s not in _KNOWN and not is_study(s)):
            return True
    return False


class EditCommand(QUndoCommand):
    def __init__(self, store, keys, before, after, text, merge_key=None, rev_before=None, rev_after=None):
        super().__init__(text)
        self.store = store
        self.keys = keys
        self.before = before
        self.after = after
        self.rev_before = rev_before or {}     # the state id of each section before and after: undo goes back to
        self.rev_after = rev_after or {}       # the very id a result was worked out on, so it is current again
        self.merge_key = merge_key
        self.first = True
        self.t = time.time()
        self.gesture = store.gesture

    def id(self):
        return _MERGE_ID if self.merge_key else -1

    def mergeWith(self, other):
        if other.merge_key is None or other.merge_key != self.merge_key or other.keys != self.keys:
            return False
        if other.gesture != self.gesture:      # a new drag is a new undo step, however soon it follows
            return False
        if other.t - self.t > 2.5:
            return False
        self.after = other.after
        self.rev_after = other.rev_after
        self.t = other.t
        self.setText(other.text())
        return True

    def redo(self):
        if self.first:
            self.first = False
            return
        self.store._restore(self.keys, self.after, self.rev_after)
        self.store.project.add_log('redo', self.text())

    def undo(self):
        self.store._restore(self.keys, self.before, self.rev_before)
        self.store.project.add_log('undo', self.text())     # the log keeps the edit's entry; this one follows it


class ProjectStore(QObject):
    changed = pyqtSignal(set)              # sections changed
    project_replaced = pyqtSignal()
    selection_changed = pyqtSignal()
    status = pyqtSignal(str, int)          # transient message, ms
    dirty_changed = pyqtSignal(bool)

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.undo = QUndoStack(self)
        self.undo.cleanChanged.connect(self._clean_changed)
        # ~QUndoStack clears itself and announces it (indexChanged, undoTextChanged …) to whatever still listens,
        # with its Python wrapper already gone: from the moment the store is being destroyed the stack is silent
        self.destroyed.connect(_silencer(self.undo))
        self.sel_cams: list[str] = []
        self.sel_obj: tuple = ()           # ('roi',) ('target', uid) ('vehicle',) ...
        self.gesture = 0                   # bumped when a drag starts
        self.revision = 0                  # bumped by every change to the project (edits, undo, redo, replace)
        self.generation = 0                # bumped when the project is replaced (File ▸ New / Open): a job started
                                           # on an earlier one must not deliver its result
        self._serial = 0                   # the last state id handed out
        self._rev_of: dict[str, int] = {}  # section key ('variant:<uid>', 'analysis', 'study:power' …) -> state id
        self._dragging = False

    def _clean_changed(self, clean):
        self.dirty_changed.emit(not clean)

    def teardown(self):
        """The window is closing: nothing more is announced (the undo stack empties itself while it is destroyed)."""
        for o in (self.undo, self):
            try:
                o.blockSignals(True)
            except RuntimeError:           # already destroyed
                pass

    @property
    def dragging(self):
        return self._dragging

    @dragging.setter
    def dragging(self, on):
        if on and not self._dragging:
            self.gesture += 1
        self._dragging = bool(on)

    # ------------------------------------------------------------------ project
    def set_project(self, project: Project):
        self.revision += 1
        self.generation += 1
        self._rev_of.clear()
        self.project = project
        self.undo.clear()
        self.sel_cams = [project.variant.cameras[0].uid] if project.variant.cameras else []
        self.sel_obj = ()
        self.project_replaced.emit()
        self.selection_changed.emit()

    @property
    def variant(self) -> Variant:
        return self.project.variant

    def cam(self, uid) -> Camera | None:
        return self.project.variant.cam(uid)

    @property
    def selected(self) -> Camera | None:
        for u in self.sel_cams:
            c = self.cam(u)
            if c:
                return c
        return None

    def selected_cams(self) -> list[Camera]:
        return [c for c in (self.cam(u) for u in self.sel_cams) if c]

    # ------------------------------------------------------------------ selection
    def select_cams(self, uids, add=False):
        uids = [u for u in uids if self.cam(u)]
        if add:
            for u in uids:
                if u in self.sel_cams:
                    self.sel_cams.remove(u)
                else:
                    self.sel_cams.append(u)
        else:
            self.sel_cams = list(uids)
        if self.sel_cams:
            self.sel_obj = ()
        self.selection_changed.emit()

    def select_obj(self, obj: tuple):
        self.sel_obj = obj
        if obj:
            self.sel_cams = []
        self.selection_changed.emit()

    # ------------------------------------------------------------------ edits
    def _state(self, k):
        """A copy of one section as it is now, for the undo history: a study's settings, the vehicle (its mesh shared
        by reference: immutable once built), or what Project.section() gives (copied once, never twice)."""
        if k.startswith(STUDY_PREFIX):
            return copy.deepcopy(getattr(self.project.analysis, k[len(STUDY_PREFIX):]))
        if k == 'vehicle':
            return {'meta': copy.deepcopy(self.project.vehicle.meta()), 'vehicle': copy.copy(self.project.vehicle)}
        st = self.project.section(k)
        return st if k in _FRESH else copy.deepcopy(st)

    def edit(self, keys, fn, text: str, merge_key=None, sections=None):
        """Run fn(project) as one undoable step covering the given section keys."""
        if isinstance(keys, str):
            keys = [keys]
        keys = [str(k) for k in keys]
        keys = [k if k != 'variant' else f'variant:{self.project.active_uid}' for k in keys]
        before = {k: self._state(k) for k in keys}
        rev_before = {k: self._rev_of.get(k, 0) for k in keys}
        result = fn(self.project)
        self.revision += 1
        after = {k: self._state(k) if k != 'vehicle' else None for k in keys}
        if 'vehicle' in keys:
            after['vehicle'] = {'meta': copy.deepcopy(self.project.vehicle.meta()), 'vehicle': self.project.vehicle}
        rev_after = {}
        for k in keys:
            self._serial += 1
            rev_after[k] = self._rev_of[k] = self._serial
        cmd = EditCommand(self, keys, before, after, text, merge_key, rev_before, rev_after)
        self.undo.push(cmd)
        self.project.add_log('edit', text)
        self.changed.emit(set(sections or self._sections(keys)))
        return result

    def edit_study(self, key: str, fn, text: str, merge_key=None):
        """One undoable step that changes a single study's settings, project.analysis.<key> (fn(project) must touch
        nothing else: only that is saved for undo). Listeners hear study(key), not 'analysis': the coverage analysis
        does not run again, and only the pages that read this study follow."""
        if not hasattr(self.project.analysis, key):
            raise KeyError(key)
        return self.edit(study(key), fn, text, merge_key)

    def design_key(self, depends=None) -> tuple:
        """A value that changes exactly when something the named sections hold changes, for "is this result still of
        this design?": the project generation, the active variant, and the state id of each section in `depends`
        (Section members, study(key) names). An undo back to the state a result was worked out on gives the same key
        again. None: everything (the store's revision: any edit, undo or redo).

        'variant' is the active variant (and counts the variant list, which can replace it); 'variants' is every
        variant; a study's section is told by what its settings hold (an edit of the whole 'analysis' section, by a
        page not yet using edit_study, may or may not have changed them)."""
        p = self.project
        if depends is None:
            return (self.generation, p.active_uid, self.revision)
        rev = self._rev_of
        out = [self.generation, p.active_uid]
        for n in sorted({str(d) for d in depends}):
            if is_study(n):
                out.append((n, _frozen(getattr(p.analysis, n[len(STUDY_PREFIX):], None))))
            elif n == 'variant':
                out.append((n, rev.get(f'variant:{p.active_uid}', 0), rev.get('variants', 0)))
            elif n == 'variants':
                # a variant never edited has no entry and counts as state 0; an edit and its undo leave an entry
                # of 0 behind, which must read the same: entries of 0 are left out
                each = tuple(sorted((k, r) for k, r in rev.items() if k.startswith('variant:') and r))
                out.append((n, rev.get(n, 0), each))
            else:
                out.append((n, rev.get(n, 0)))
        return tuple(out)

    def _sections(self, keys):
        out = set()
        for k in keys:
            out.add('variant' if k.startswith('variant:') else k)
        return out

    def _restore(self, keys, state, revs=None):
        for k in keys:
            if k == 'vehicle':
                v = state[k]['vehicle']
                self.project.restore('vehicle', {'meta': state[k]['meta'], 'vehicle': v})
            elif k.startswith(STUDY_PREFIX):
                setattr(self.project.analysis, k[len(STUDY_PREFIX):], copy.deepcopy(state[k]))
            else:
                self.project.restore(k, copy.deepcopy(state[k]))
            if revs is not None and k in revs:
                self._rev_of[k] = revs[k]              # the state it had then: a result of that state is current
            else:
                self._serial += 1
                self._rev_of[k] = self._serial
        self.revision += 1
        # drop selection of removed cameras
        self.sel_cams = [u for u in self.sel_cams if self.cam(u)]
        self.changed.emit(self._sections(keys))
        self.selection_changed.emit()

    def cancel_gesture(self) -> bool:
        """Undo the edits of the drag in progress and drop them from the history (Esc during a drag); False when the
        drag has not changed anything yet."""
        i = self.undo.index()
        cmd = self.undo.command(i - 1) if i > 0 else None
        if not self._dragging or cmd is None or getattr(cmd, 'gesture', None) != self.gesture or i != self.undo.count():
            return False
        cmd.undo()                         # restore, then let the stack delete it rather than keep it for redo
        cmd.setObsolete(True)
        self.undo.undo()
        return True

    def set_cam(self, uid, merge=False, text=None, **props):
        """Set camera properties (and its linked partner, mirrored)."""
        cam = self.cam(uid)
        if cam is None:
            return
        def fn(p):
            c = p.variant.cam(uid)
            for k, v in props.items():
                setattr(c, k, v)
            if c.link_uid:
                partner = p.variant.cam(c.link_uid)
                if partner is not None and not partner.locked:      # a locked camera stays where it is
                    mirror_props(c, partner, props.keys())
        partner = self.cam(cam.link_uid) if cam.link_uid else None
        label = text or f"{'Moved' if set(props) & {'x', 'y', 'z'} else 'Changed'} {cam.tag}" + (
            f' to {cam.x if "x" not in props else props["x"]:.3f}, {props.get("y", cam.y):.3f}, {props.get("z", cam.z):.3f}'
            if set(props) & {'x', 'y', 'z'} else '') + (
            (f' · {partner.tag} locked, not mirrored' if partner.locked else f' · {partner.tag} mirrored') if partner else '')
        self.edit('variant', fn, label, merge_key=(uid, tuple(sorted(props))) if merge else None)


def _silencer(obj):
    """A slot that stops obj announcing anything; it holds only obj (never the object whose destroyed signal calls
    it)."""
    def silence(*_):
        try:
            obj.blockSignals(True)
        except RuntimeError:               # already gone
            pass
    return silence


def _closed(e) -> bool:
    """A signal emitted from a worker after its Qt object was deleted (the window closed meanwhile)."""
    return isinstance(e, RuntimeError) and 'has been deleted' in str(e)


class AnalysisController(QObject):
    """Runs the coverage analysis on a worker thread, debounced and serialised."""
    started = pyqtSignal()
    finished = pyqtSignal(object)          # AnalysisResult
    secondary = pyqtSignal(str, object)    # ('issues', list) ('worst', tuple) ('mounts', dict) ('targets', list)
    failed = pyqtSignal(str)
    stale_changed = pyqtSignal(bool)
    _rerun = pyqtSignal()                  # from the worker: a run was asked for while it was busy
    _still_good = pyqtSignal(object, int)  # from the worker: (result, revision) the result holds for that revision too
    _ran = pyqtSignal(object, int)         # from the worker: (result, project generation) -> finished
    _side = pyqtSignal(str, object, int)   # from the worker: (kind, value, project generation) -> secondary

    def __init__(self, store: ProjectStore, parent=None):
        super().__init__(parent)
        self.store = store
        self.engine = Engine()
        self.result = None
        self.issues = []
        self.mounts = {}
        self.worst = None
        self.targets = []
        self.stale = False
        self._pending = False
        self._busy = False
        self._want_full = False                # a run that is due must analyse the coverage (not only the issues)
        self._quiet = False                    # finished is announcing a result that was only confirmed, not made
        self.runs = 0                          # coverage analyses started (the tests count them)
        self._gen = 0
        self._lock = threading.Lock()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._kick)
        self.finished.connect(self._on_finished)
        self.secondary.connect(self._on_secondary)
        self._rerun.connect(self._kick)        # queued into the main thread (a Python thread has no Qt timers)
        self._still_good.connect(self._on_still_good)
        self._ran.connect(self._on_ran)        # the worker's results reach finished / secondary through these, on the
        self._side.connect(self._on_side)      # main thread, only while their project is still the one open
        self._qlock = threading.Lock()

    def request(self, force=False):
        self._want_full = True
        if not force and not self.store.project.analysis.live:
            self.set_stale(True)
            return
        if self.store.dragging and not force:
            self.set_stale(True)
            ms = self.drag_live_ms()
            if ms is not None and not self.timer.isActive():
                self.timer.start(max(120, int(2 * ms)))    # a fast analysis keeps up during a drag, throttled
            return
        self.timer.start(30)

    def request_issues(self):
        """After a change no coverage input saw (a study's own settings, the ECU, the streams …; see
        COVERAGE_SECTIONS): the coverage result still holds, so only the Issues list, which reads every study, is
        collected again, and the result is marked as covering the project as it is now (finished announces the same
        result once more, so whatever waits for an up-to-date analysis is served). In manual mode, during a drag and
        before the first result this is request()."""
        if self.result is None or self.stale or not self.store.project.analysis.live or self.store.dragging:
            self.request()
            return
        if not self.timer.isActive():
            self.timer.start(30)

    DRAG_LIVE_MS = 300.0

    def drag_live_ms(self):
        """The last analysis's time (ms) when it is quick enough to rerun during a drag (the legend's live metrics
        and the seam badge follow the drag), else None: a slow one waits for the release."""
        ms = getattr(self.result, 'ms', None)
        return float(ms) if ms is not None and ms < self.DRAG_LIVE_MS else None

    def set_stale(self, s):
        if s != self.stale:
            self.stale = s
            self.stale_changed.emit(s)

    def _kick(self):
        with self._qlock:
            if self._busy:
                self._pending = True
                return
            self._busy = True
        full = self._want_full or self.result is None
        self._want_full = False
        self._gen += 1
        gen = self._gen
        project = self.store.project.snapshot()
        pgen = self.store.generation
        if not full:                    # the coverage inputs are as they were: the result holds, the issues may not
            threading.Thread(target=self._run, args=(project, gen, self.store.revision, self.result, dict(self.mounts),
                                                     pgen), daemon=True).start()
            return
        self.runs += 1
        self.started.emit()
        threading.Thread(target=self._run, args=(project, gen, self.store.revision, None, None, pgen),
                         daemon=True).start()

    def _on_ran(self, res, generation):
        """A worker's result, on the main thread: announced unless another project was opened while it ran (it would
        draw the old project's coverage, mounts and issues over the new one until the new run ends)."""
        if generation == self.store.generation:
            self.finished.emit(res)

    def _on_side(self, kind, val, generation):
        if generation == self.store.generation:
            self.secondary.emit(kind, val)

    def _run(self, project, gen, revision=0, held=None, mounts=None, generation=None):
        """A coverage analysis and what follows it; with `held` (the result that still holds) only what follows it
        that a study's settings can change: the Issues list and the risk-weighted coverage it reads. `generation` is
        the store's project generation when it started: what it finds is dropped once another project is open."""
        pgen = self.store.generation if generation is None else generation

        def secondary(kind, val):
            self._side.emit(kind, val, pgen)
        try:
            if held is None:
                with self._lock:
                    res = self.engine.analyse(project)
                if res is not None:
                    res.revision = revision
                self._ran.emit(res, pgen)
                if res is None:
                    return
                vg = self.engine.vg
                mounts = {}
                for c in project.variant.cameras:
                    try:
                        mounts[c.uid] = rules.mount_info(project, c, vg)
                    except Exception:                    # noqa: BLE001 — that camera has no mount figures: logged
                        logging.getLogger(__name__).warning('mount figures of camera %s failed', c.tag, exc_info=True)
                secondary('mounts', mounts)
            else:
                res = held
                with self._lock:
                    vg = self.engine.vehicle_geom(project)      # the geometry in use on this thread (found, not built)
                self._still_good.emit(res, revision)
            issues = rules.collect_issues(project, res, vg, mounts, self.engine)
            secondary('issues', issues)
            if project.targets and held is None:
                from ..core.targets import evaluate_targets
                with self._lock:
                    secondary('targets', evaluate_targets(self.engine, project))
            if not self._pending and held is None:
                from ..core.tolerance import worst_single_camera
                with self._lock:
                    w = worst_single_camera(self.engine, project, project.analysis.tol_deg, project.analysis.tol_mm / 1000.0,
                                            cell=max(project.analysis.cell_m, 0.05))
                secondary('worst', (gen, w))
            if not self._pending:                 # risk-weighted coverage (~1 s) for the Issues list, cached on the design
                from ..core import risk_coverage as RC
                if RC.wants_prime(project):
                    with self._lock:
                        got = RC.prime(project, self.engine, cancel=lambda: self._pending)
                    if got is not None and not self._pending:
                        secondary('issues', RC.merge_issues(issues, project, vg))
        except Exception as e:
            if _closed(e):              # the window closed while this run was finishing
                return
            try:
                self.failed.emit(f'{type(e).__name__}: {e}\n{traceback.format_exc()}')
            except RuntimeError:
                pass
        finally:
            with self._qlock:
                self._busy = False
                again, self._pending = self._pending, False
            if again:
                try:
                    self._rerun.emit()
                except RuntimeError:
                    pass

    def _on_still_good(self, res, revision):
        """The issues were collected again for a change that left the coverage inputs alone: the result in hand covers
        that revision too. Announced as finished (the same object), without a line in the log."""
        if res is None or res is not self.result or self._want_full:
            return                          # replaced meanwhile, or a coverage input changed since: a full run follows
        res.revision = max(getattr(res, 'revision', 0), revision)
        self._quiet = True
        try:
            self.finished.emit(res)
        finally:
            self._quiet = False

    def _on_finished(self, res):
        self.result = res
        # an older run finishing after an edit (manual mode) is not up to date
        self.set_stale(res is not None and getattr(res, 'revision', self.store.revision) != self.store.revision)
        if res is not None and not self._quiet:
            self.store.project.add_log('analysis', f'{len(res.cams)} cameras · {res.metrics["cells"]:,} cells at '
                                                   f'{res.cell * 100:.0f} cm · {res.ms:.0f} ms'.replace(',', ' '))

    def _on_secondary(self, kind, val):
        if kind == 'issues':
            self.issues = val
        elif kind == 'mounts':
            self.mounts = val
        elif kind == 'worst':
            gen, w = val
            self.worst = w
        elif kind == 'targets':
            self.targets = val

    def run_now(self):
        self.request(force=True)
