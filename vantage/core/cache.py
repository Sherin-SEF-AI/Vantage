"""One result cache for the studies (round 18).

Every study used to carry its own copy of the same few lines: a module-level dict, sometimes a lock, a sha256 of the
inputs and a loop that drops the oldest entries. The copies differed in the details that matter (some had no lock, one
read its two fields in two steps so another thread could clear between them), so they live here once:

    ResultCache(keep=N)   a thread-safe store of the last N results, least recently used dropped first, with an
                          atomic get-or-compute that never runs the same key twice at once
    digest(doc)           the sha256 the studies already used for their keys (sorted JSON, str for the rest)
    design_key(project)   a key of the design a study reads (variant, modules, lenses, sensor models, body, rig,
                          housings), for studies that have no key of their own
    safe_key(fn, …)       a key computation that may fail on a half-built project: None then, and the failure is
                          logged (logger 'vantage.cache', debug, with the traceback) instead of vanishing

Each study keeps its own cache_key(): what it hashed before it hashes now, so no result goes stale differently.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import OrderedDict

log = logging.getLogger('vantage.cache')
_MISSING = object()


def digest(doc) -> str:
    """sha256 of doc as sorted JSON (anything JSON cannot hold goes through str): the studies' key idiom."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


def log_key_error(what='', exc: BaseException | None = None):
    """Log a failed key computation (debug, with the traceback). Call it from an except block, or pass exc."""
    log.debug('cache key failed%s', f' ({what})' if what else '',
              exc_info=(type(exc), exc, exc.__traceback__) if exc is not None else True)


def safe_key(fn, *args, what='', **kw):
    """fn(*args, **kw), or None when it raises: a half-built project has no key, so nothing is cached for it. The
    failure is logged rather than swallowed, so a bug in a key shows up with VANTAGE's debug logging on."""
    try:
        return fn(*args, **kw)
    except Exception as e:                                       # noqa: BLE001 — any failure means "no key"
        log_key_error(what or getattr(fn, '__qualname__', ''), e)
        return None


class _Pending:
    """One computation in flight: the thread that runs it and what the waiting threads need afterwards."""
    __slots__ = ('done', 'owner', 'value', 'ok')

    def __init__(self):
        self.done = threading.Event()
        self.owner = threading.get_ident()
        self.value = None
        self.ok = False


class ResultCache:
    """The last `keep` results by key, least recently used dropped first. Safe to use from several threads.

    get/put/pop/clear are single atomic steps. get_or_compute(key, compute) returns the stored result or runs
    compute() once: other threads asking for the same key meanwhile wait for that run instead of starting their own
    (different keys run side by side; the cache's lock is never held while computing).

    It also answers `key in cache`, `len(cache)`, `cache[key]` and `cache[key] = value`, so code that treated the old
    module dictionaries as dictionaries keeps working."""

    def __init__(self, keep: int = 8, name: str = ''):
        self.keep = max(1, int(keep))
        self.name = name
        self._lock = threading.RLock()
        self._items: OrderedDict = OrderedDict()
        self._pending: dict = {}

    # ------------------------------------------------------------ single steps
    def get(self, key, default=None, touch: bool = True):
        """The stored result, else default. touch=False leaves its age alone (it is dropped in the order stored)."""
        if key is None:
            return default
        with self._lock:
            v = self._items.get(key, _MISSING)
            if v is _MISSING:
                return default
            if touch:
                self._items.move_to_end(key)
            return v

    def put(self, key, value):
        """Store value as the newest entry and drop the oldest beyond `keep`. A None key stores nothing."""
        if key is None:
            return value
        with self._lock:
            self._items.pop(key, None)
            self._items[key] = value
            while len(self._items) > self.keep:
                self._items.popitem(last=False)
        return value

    def pop(self, key, default=None):
        with self._lock:
            return self._items.pop(key, default)

    def clear(self):
        with self._lock:
            self._items.clear()

    def keys(self) -> list:
        """The keys, oldest first (a copy)."""
        with self._lock:
            return list(self._items)

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._items

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __getitem__(self, key):
        v = self.get(key, _MISSING)
        if v is _MISSING:
            raise KeyError(key)
        return v

    def __setitem__(self, key, value):
        self.put(key, value)

    def __repr__(self):
        return f'<ResultCache {self.name or "?"}: {len(self)} of {self.keep}>'

    # ------------------------------------------------------------ get or compute
    def get_or_compute(self, key, compute, store_none: bool = False):
        """The stored result for key, else compute() (called with no arguments), stored and returned.

        Two threads asking for the same key run compute() once: the second waits and gets the first one's result.
        When compute() raises, the error goes to the thread that ran it and a waiting thread computes for itself.
        A None key is never stored (compute() just runs). A None result is not stored unless store_none (a cancelled
        study returns None and must not be remembered as its answer). The same thread asking again for a key it is
        computing (a study that reads itself) computes directly instead of waiting for itself."""
        if key is None:
            return compute()
        while True:
            with self._lock:
                v = self._items.get(key, _MISSING)
                if v is not _MISSING:
                    self._items.move_to_end(key)
                    return v
                p = self._pending.get(key)
                if p is None:
                    p = self._pending[key] = _Pending()
                    mine = True
                elif p.owner == threading.get_ident():
                    return compute()
                else:
                    mine = False
            if not mine:
                p.done.wait()
                if p.ok:
                    return p.value
                continue                                         # its run failed or stored nothing: try ourselves
            try:
                v = compute()
                p.value = v
                p.ok = v is not None or store_none
                if p.ok:
                    self.put(key, v)
                return v
            finally:
                with self._lock:
                    self._pending.pop(key, None)
                p.done.set()


# =========================================================================== the design a study reads
def _variant(project, variant=None):
    if variant is None:
        return project.variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    return variant


def design_doc(project, variant=None) -> dict:
    """What the studies' own keys hash of a design, in one document: the variant (cameras, sensors, poses), each
    camera's module, lens and calibration, each sensor's model, the body mesh's contents, the rig parts that are
    shown, the housings, the obstacles and the occluder setting. Analysis settings are not in it: a study adds the
    ones it reads through design_key's extra."""
    from . import housings as H
    from .experiments import _mesh_key
    from .rig import rig_key
    v = _variant(project, variant)
    veh = getattr(project, 'vehicle', None)
    return {'variant': v.to_dict(),
            'cams': [H._cam_key(project, c) for c in v.cameras],
            'sensors': [project.sensor_model_for(s).to_dict() for s in v.sensors],
            'mesh': _mesh_key(getattr(veh, 'mesh', None)),
            'occluder': getattr(veh, 'occluder_target', None),
            'rig': rig_key([r for r in getattr(project, 'rig', ()) or () if r.visible]),
            'housings': repr(H.key(project, v)),
            'obstacles': [[o.x, o.y, o.radius, o.height] for o in getattr(project, 'obstacles', ()) or ()]}


def design_key(project, variant=None, extra=()) -> str:
    """A stable sha256 of the design (design_doc) and of extra: the study's schema, its settings as a dictionary, the
    settings of the studies it reads, in any JSON-like shape. Stable across sessions (the mesh is hashed by content,
    not by identity). variant: a Variant, its uid or name, or None for the active one."""
    return digest({'design': design_doc(project, variant), 'extra': extra})
