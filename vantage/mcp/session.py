"""Where Claude's tool calls go: a Vantage window that is open (LiveLink, through the window's bridge) or a project file
(FileSession, here in the MCP process).

A window that lets Claude in (Preferences ▸ General ▸ Claude, on by default) listens on 127.0.0.1 only and writes
<config>/mcp/<pid>.json (readable by the user alone) with its port and a random token; every request carries the
token. Without a window, FileSession opens the .vantage file, analyses it as the app does, applies each change as an
undoable step and saves it, after copying the file as it was to <name>.vantage.bak the first time.

Where a path argument may point (docs/security.md): inside the folders of mcp_roots() only: the user's home and the
system's temporary folder by default, or the folders of VANTAGE_MCP_ROOTS / `vantage --mcp --root DIR` when given,
plus the folder of the project being worked on. resolve_in_roots() follows symbolic links first (os.path.realpath),
so a link inside an allowed folder cannot lead out of it. On a file the tools check here (service.confine); for a
window the MCP process checks before it passes the call on (LiveLink.call)."""
from __future__ import annotations

import copy
import json
import os
import shutil
import socket
import itertools
import threading
import sys
import tempfile
import time

from ..assistant.secrets import config_dir

ROOTS_ENV = 'VANTAGE_MCP_ROOTS'
_EXTRA_ROOTS = []                 # folders the user named when starting the server (the folder of --mcp-project)


class PathRefused(ValueError):
    """A path argument that points outside the folders Claude may use, or that does not exist when it must."""


def allow_root(folder: str):
    """One more allowed folder for this process: what the user named on the server's command line."""
    if folder:
        r = os.path.realpath(os.path.abspath(os.path.expanduser(str(folder))))
        if r not in _EXTRA_ROOTS:
            _EXTRA_ROOTS.append(r)


def mcp_roots() -> list:
    """The folders an MCP path argument may point into, as real paths: VANTAGE_MCP_ROOTS (separated like PATH) when
    set, else the user's home and the system's temporary folder; and what allow_root() added."""
    env = os.environ.get(ROOTS_ENV, '')
    named = [r for r in env.split(os.pathsep) if r.strip()]
    out = []
    for r in (named or [os.path.expanduser('~'), tempfile.gettempdir()]) + _EXTRA_ROOTS:
        r = os.path.realpath(os.path.abspath(os.path.expanduser(r.strip())))
        if r not in out:
            out.append(r)
    return out


def resolve_in_roots(path, roots=None, must_exist=False) -> str:
    """The real path of path (~ expanded, symbolic links followed) when it lies inside one of roots (default
    mcp_roots()); PathRefused otherwise, or when must_exist and nothing is there. Use the returned path, not the
    one given: it is the one that was checked."""
    try:
        p = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
    except (ValueError, OSError):
        raise PathRefused(f'{str(path)[:200]!r} is not a path') from None
    rs = mcp_roots() if roots is None else [os.path.realpath(os.path.abspath(str(r))) for r in roots if r]
    for r in rs:
        try:
            if os.path.commonpath([p, r]) == r:
                break
        except ValueError:                           # another drive
            continue
    else:
        raise PathRefused(f'{path} is outside the folders Claude may use here ({", ".join(rs) or "none"}): the user '
                          f'allows another with `vantage --mcp --root DIR` or {ROOTS_ENV}')
    if must_exist and not os.path.exists(p):
        raise PathRefused(f'{path} does not exist')
    return p


def save_target(path: str, live: bool = False) -> str:
    """The file or folder save_project writes for path: a name without .vantage gets it (in the window always; on a
    file a .vantage.d project folder is kept), before the path is checked, so the check is of what is written."""
    from ..core import project_dir as PD
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not path.lower().endswith('.vantage') and (live or not PD.wants_dir(path)):
        path += '.vantage'
    return path


def bridge_dir() -> str:
    return os.path.join(config_dir(), 'mcp')


def consent():
    """What a client may use here, as the user chose it (vantage.mcp.consent.consent): a Consent with read_only,
    allow (groups; None = every group) and deny (tools and groups). The stored choice lives beside this folder, in
    <settings>/mcp-consent.json, and the window holds it for every call made in it."""
    from . import consent as CN
    return CN.consent()


def set_consent(**kw):
    """Store the user's choice: set_consent(read_only=bool, allow=[groups] | None, deny=[tools and groups]); a field
    left out stays as it is. Returns what is stored now (vantage.mcp.consent.set_consent)."""
    from . import consent as CN
    return CN.set_consent(**kw)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform.startswith('win'):
        return True                                  # a dead window's port refuses the connection instead
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def windows() -> list:
    """The open Vantage windows that let Claude in, newest first."""
    out = []
    try:
        names = os.listdir(bridge_dir())
    except OSError:
        return out
    for n in names:
        if not n.endswith('.json'):
            continue
        f = os.path.join(bridge_dir(), n)
        try:
            with open(f, encoding='utf-8') as fh:
                d = json.load(fh)
            if not _alive(int(d.get('pid', 0))):
                os.remove(f)
                continue
            out.append(d)
        except (OSError, ValueError, TypeError):
            continue
    return sorted(out, key=lambda d: -float(d.get('started', 0)))


def same_file(a: str, b: str) -> bool:
    try:
        return bool(a) and bool(b) and os.path.samefile(a, b)
    except OSError:
        return os.path.abspath(a) == os.path.abspath(b)


# =========================================================================== the window
class LinkError(Exception):
    pass


_CALLS = itertools.count(1)


class LiveLink:
    """Requests to one window's bridge: one JSON line each way, on a small pool of connections so that calls can run
    side by side and a cancel reaches the window while a call is still running."""
    mode = 'live'

    def __init__(self, info: dict, timeout=900.0):
        self.info = info
        self.timeout = timeout
        self._free = []                      # idle connections: [socket, buffer]
        self._lock = threading.Lock()
        self._n = 0

    @property
    def pid(self) -> int:
        return int(self.info.get('pid', 0))

    def _take(self):
        with self._lock:
            if self._free:
                return self._free.pop()
        try:
            sock = socket.create_connection(('127.0.0.1', int(self.info['port'])), timeout=10)
        except OSError as e:
            raise LinkError(f'the Vantage window (pid {self.pid}) does not answer: {e}') from None
        sock.settimeout(self.timeout)
        return [sock, b'']

    def _give(self, conn):
        with self._lock:
            if len(self._free) < 4:
                self._free.append(conn)
                return
        try:
            conn[0].close()
        except OSError:
            pass

    def request(self, method: str, **params) -> dict:
        conn = self._take()
        with self._lock:
            self._n += 1
            n = self._n
        msg = {'token': self.info['token'], 'id': n, 'method': method, **params}
        sock = conn[0]
        try:
            sock.sendall((json.dumps(msg) + '\n').encode('utf-8'))
            while b'\n' not in conn[1]:
                chunk = sock.recv(1 << 20)
                if not chunk:
                    raise OSError('the window closed the connection')
                conn[1] += chunk
        except OSError as e:
            try:
                sock.close()
            except OSError:
                pass
            raise LinkError(f'lost the Vantage window (pid {self.pid}): {e}') from None
        line, conn[1] = conn[1].split(b'\n', 1)
        self._give(conn)
        doc = json.loads(line.decode('utf-8'))
        if 'error' in doc:
            raise LinkError(str(doc['error']))
        return doc.get('result') or {}

    def call(self, name, args, cancel=None) -> dict:
        """A tool call in the window; cancel (a threading.Event) set while it runs is passed on to the window. Path
        arguments are checked here first (the allowed folders are this process's: its --root flags and environment)
        and go on as the real paths that were checked."""
        from . import service as SV
        try:
            args = SV.confine(name, args or {}, self.roots(), live=True)
        except PathRefused as e:                     # an answer, not a lost window: the link stays
            return SV.text({'error': str(e)}, True)
        cid = f'{os.getpid()}-{next(_CALLS)}'          # unique at the window: this process and its count
        # the allowed folders go with the call: a path the window chooses itself (an export or a render with no
        # path given) is checked against them there, as the paths given were checked here
        roots = self.roots()
        if cancel is None:
            return self.request('call', name=name, args=args or {}, call_id=cid, roots=roots)
        stop = threading.Event()

        def watch():
            while not stop.is_set():
                if cancel.wait(0.2):
                    # tell the window until it confirms (a busy window can drop or delay one request); stop trying
                    # once the call has returned
                    while not stop.is_set():
                        try:
                            if self.request('cancel', call_id=cid).get('cancelled'):
                                return
                        except LinkError:
                            pass
                        stop.wait(0.5)
                    return
        th = threading.Thread(target=watch, daemon=True)
        th.start()
        try:
            return self.request('call', name=name, args=args or {}, call_id=cid, roots=roots)
        finally:
            stop.set()

    def roots(self) -> list:
        """The allowed folders for this window's calls: mcp_roots() and the folder of the project open in it."""
        path = str((getattr(self, 'info', None) or {}).get('path') or '')
        return mcp_roots() + ([os.path.dirname(os.path.realpath(path))] if path else [])

    def revision(self):
        """(project path, a number that changes with every change to the project) for resource subscriptions."""
        r = self.request('ping')
        return r.get('path') or r.get('project'), (int(r.get('revision', 0)), int(r.get('undo_index', 0)))

    def close(self):
        with self._lock:
            conns, self._free = self._free, []
        for c in conns:
            try:
                c[0].close()
            except OSError:
                pass


# =========================================================================== a file
class FileSession:
    """A project file worked on without the window: the same tools, edits as undoable steps, saved as they are made."""
    mode = 'file'

    def __init__(self):
        self.p = None
        self.undo_stack, self.redo_stack = [], []
        self.rev = 0
        self._an = None
        self._studies = {}                     # run_study results of the current revision ({'rev': n, name: result})
        self._mtime = 0.0
        self._backed_up = set()
        self._dirty = False
        self._lock = threading.RLock()        # one call at a time on the file (the analysis and the undo stack)

    # ---------------------------------------------------------------- opening
    def open(self, path=None, sample=False, template=None) -> dict:
        from ..core import samples
        from ..core.project import Project
        if path:
            try:
                path = resolve_in_roots(path)       # the real path, inside the allowed folders
            except PathRefused as e:
                return {'error': str(e)}
            from ..core import project_dir as PD
            if not (path.lower().endswith('.vantage') and os.path.isfile(path)) and not PD.is_project_dir(path):
                return {'error': f'{path} is not a .vantage project file or a project folder'}
            open_in = [w for w in windows() if same_file(w.get('path', ''), path)]
            if open_in:
                return {'error': f'{os.path.basename(path)} is open in a Vantage window (pid {open_in[0]["pid"]}): Claude '
                                 'works on it there'}
            import zipfile
            try:
                p = Project.load(path)
            except zipfile.BadZipFile:                  # a damaged or foreign file named .vantage
                return {'error': f'cannot open {path}: not a Vantage project (not a zip file)'}
            except (OSError, ValueError, KeyError) as e:
                return {'error': f'cannot open {path}: {e}'}
            self._mtime = PD.mtime(path)
        elif sample:
            p = samples.tigor_sample_project()
        elif template:
            try:
                p = samples.template_project(template)
            except (KeyError, ValueError) as e:
                from ..core import vehicles as VH
                names = sorted(VH.ALIASES) + ['tigor'] + sorted(VH.by_id())
                return {'error': f'no template {template!r} ({e}); templates: {", ".join(names)}; or "ref:<rig>" for a '
                                 'published AV rig'}
        else:
            return {'error': 'give path (a .vantage file), sample: true or template'}
        self.p = p
        self.undo_stack, self.redo_stack, self.rev, self._an, self._dirty = [], [], 0, None, False
        self._studies = {}
        return {'opened': p.path or f'{p.name} (not saved yet: save_project with a path keeps it)',
                'variant': p.variant.name, 'variants': [v.name for v in p.variants]}

    def _need(self):
        if self.p is None:
            raise RuntimeError('no project: open the Vantage app (Claude then works in its window) or call '
                               'open_project with a path, sample: true or a template')

    # ---------------------------------------------------------------- the session interface
    def project(self):
        self._need()
        return self.p.snapshot()

    def where(self) -> str:
        return f'project file {self.p.path}' if self.p is not None and self.p.path else 'an unsaved project in memory'

    def roots(self) -> list:
        """The allowed folders for this session's path arguments: mcp_roots() and the open project's own folder."""
        path = self.p.path if self.p is not None else ''
        return mcp_roots() + ([os.path.dirname(os.path.realpath(path))] if path else [])

    def unsaved(self) -> bool:
        return self._dirty

    def context(self):
        from ..assistant import tools as T
        from ..assistant.evals import _analysed
        from .. import workdir
        self._need()
        if self._an is None or self._an[0] != self.rev:
            self._an = (self.rev, _analysed(self.p))
        a = self._an[1]
        rev = self.rev
        kept = self._studies if self._studies.get('rev') == rev else {}

        def keep(name, result):                     # run_study's result, for get_studies, until the next change
            if self.rev == rev:
                if self._studies.get('rev') != rev:
                    self._studies = {'rev': rev}
                self._studies[name] = result
        return T.ToolContext(self.p.snapshot(), a['result'], a['engine'].share(), list(a['issues']), dict(a['mounts']),
                             a['worst'], volume=kept.get('volume'), revision=rev,
                             brief=self.p.analysis.assistant.get('brief', ''), working_dir=workdir.default(),
                             provider='claude', model='mcp', on_study=keep)

    def edit(self, keys, fn, text):
        self._need()
        self._check_disk()
        p = self.p
        keys = [k if k != 'variant' else f'variant:{p.active_uid}' for k in keys]     # as the window's store does
        before = {k: _state(p, k) for k in keys}
        try:
            fn(p)
        except Exception:
            for k, st in before.items():
                p.restore(k, _copy(k, st))
            raise
        after = {k: _state(p, k) for k in keys}
        self.undo_stack.append((text, before, after))
        self.redo_stack.clear()
        p.add_log('edit', text)
        self._changed()

    def _changed(self):
        self.rev += 1
        self._dirty = True
        if self.p.path:
            self._write(self.p.path)

    def _check_disk(self):
        path = self.p.path
        from ..core import project_dir as PD
        if path and os.path.exists(path) and self._mtime and abs(PD.mtime(path) - self._mtime) > 1e-3:
            raise RuntimeError(f'{os.path.basename(path)} changed on disk since Claude opened it: open_project it again '
                               'before changing it (nothing was changed)')
        if path and any(same_file(w.get('path', ''), path) for w in windows()):
            raise RuntimeError(f'{os.path.basename(path)} is now open in a Vantage window: Claude works on it there '
                               '(nothing was changed here)')

    def _write(self, path):
        from ..core import project_dir as PD
        if os.path.exists(path):
            if path not in self._backed_up:
                PD.backup(path)                     # <name>.vantage.bak, or a folder's files in <name>.vantage.d.bak/
                self._backed_up.add(path)
        self.p.save(path)
        self._mtime = PD.mtime(path)
        self._dirty = False

    def undo(self) -> str:
        self._need()
        if not self.undo_stack:
            return 'nothing to undo'
        self._check_disk()
        text, before, after = self.undo_stack.pop()
        for k, st in before.items():
            self.p.restore(k, _copy(k, st))
        self.redo_stack.append((text, before, after))
        self.p.add_log('undo', text)                 # as the window does: the edit's entry stays, this one follows it
        self._changed()
        return f'undid: {text}'

    def redo(self) -> str:
        self._need()
        if not self.redo_stack:
            return 'nothing to redo'
        self._check_disk()
        text, before, after = self.redo_stack.pop()
        for k, st in after.items():
            self.p.restore(k, _copy(k, st))
        self.undo_stack.append((text, before, after))
        self.p.add_log('redo', text)
        self._changed()
        return f'redid: {text}'

    def save(self, path=None) -> str:
        self._need()
        if path:
            from ..core import project_dir as PD
            try:
                path = resolve_in_roots(save_target(path), self.roots())
            except PathRefused as e:
                return f'not saved: {e}'
            if any(same_file(w.get('path', ''), path) for w in windows()):
                return f'{os.path.basename(path)} is open in a Vantage window: not overwritten'
            os.makedirs(os.path.dirname(path), exist_ok=True)        # a new folder for it, as a save dialog would
            self.p.path = path
            self.p.name = PD.name_from_path(path)
            self._mtime = PD.mtime(path) if os.path.exists(path) else 0.0
        if not self.p.path:
            return 'not saved: the project has no file yet; give path'
        self._write(self.p.path)
        return f'saved {self.p.path}'

    def activity(self, limit=20) -> dict:
        self._need()
        steps = [{'text': t, 'by': 'claude' if t.startswith('Claude ·') else 'user', 'state': 'done'}
                 for t, _, _ in self.undo_stack[-limit:]]
        log = [{'kind': e.kind, 'text': e.text, 'time': time.strftime('%Y-%m-%d %H:%M', time.localtime(e.t))}
               for e in self.p.log[-limit:]]
        return {'where': self.where(), 'steps_this_session': steps, 'project_log': log,
                'unsaved_changes': self._dirty}

    def show(self, req):
        raise _needs()

    proposal = plan = log = view = render = turntable = show

    def revision(self):
        """(project path or name, a number that changes with every change) for resource subscriptions."""
        if self.p is None:
            return None, (-1, 0)
        return self.p.path or self.p.name, (self.rev, id(self.p))

    def call(self, name, args, cancel=None) -> dict:
        from . import service as SV
        with self._lock:
            return SV.call(self, name, args, cancel=cancel)


def _state(p, k):
    """A section's state for undo. The vehicle keeps its mesh by reference (a mesh is never changed in place: an import
    or an edit replaces it), as the window's store keeps it; everything else is copied."""
    if k == 'vehicle':
        return {'meta': copy.deepcopy(p.vehicle.meta()), 'vehicle': copy.copy(p.vehicle)}
    return copy.deepcopy(p.section(k))


def _copy(k, st):
    return st if k == 'vehicle' else copy.deepcopy(st)


def _needs():
    from .service import NeedsWindow
    return NeedsWindow('this shows in the Vantage window, and none is open')
