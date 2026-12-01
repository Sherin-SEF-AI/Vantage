"""What a client of the MCP server may use (round 18): read-only mode and consent by group of tools.

Two places say it, and the stricter of the two holds:

- the server's own start: `vantage --mcp --read-only`, `--allow GROUP[,GROUP]`, `--deny TOOL_OR_GROUP[,…]`, or the
  environment (VANTAGE_MCP_READONLY=1, VANTAGE_MCP_ALLOW, VANTAGE_MCP_DENY); the flags are put into the environment
  of the server's process, so there is one place to read;
- the user's stored choice: <settings folder>/mcp-consent.json (readable by the user alone), beside the window
  bridge's folder (mcp/) and the app's other Claude settings. The window reads it for every call Claude makes in it,
  so it holds whatever flags the MCP process was started with. set_consent() writes it; a later settings page ticks
  boxes through it; `vantage --mcp --save-consent …` writes it from a terminal.

    consent()                       the Consent in force: read_only, allow (groups, None = every group), deny
    set_consent(read_only=…, allow=…, deny=…)     store the user's choice (a field left out stays as it is)
    stored() / from_env()           the two sources on their own

A tool's group (read, simulate, edit, run, export) comes from vantage.mcp.service.group(): from the tool's HINTS entry
and the assistant's catalogue, never from a list kept here. What is refused and with which words is
service.refusal(): a refused call is an ordinary tool error."""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass

from ..assistant.secrets import config_dir

GROUPS = ('read', 'simulate', 'edit', 'run', 'export')
GROUP_ABOUT = {
    'read': 'reads the design, the analysis and results already there; changes and runs nothing',
    'simulate': 'computes on a copy of the design: what-ifs, the optimisers, the design agent, comparisons',
    'edit': 'changes the project, the window\'s view, or shows a proposal, a plan or a log entry for you to accept',
    'run': 'runs studies, the validation suite, batch jobs and background jobs',
    'export': 'writes files beside the project: exports, rendered images, videos'}
ENV_READONLY, ENV_ALLOW, ENV_DENY = 'VANTAGE_MCP_READONLY', 'VANTAGE_MCP_ALLOW', 'VANTAGE_MCP_DENY'
FILE = 'mcp-consent.json'
_lock = threading.Lock()
_cache = {}                       # path -> (mtime_ns, size, Consent)


def _names(v) -> tuple:
    """A list of tool or group names from a list or a comma-separated string: trimmed, in order, each once."""
    if v is None:
        return ()
    items = v.split(',') if isinstance(v, str) else list(v) if isinstance(v, (list, tuple, set, frozenset)) else []
    out = []
    for x in items:
        x = str(x).strip()
        if x and x not in out:
            out.append(x)
    return tuple(out)


def _on(v) -> bool:
    return str(v or '').strip().lower() in ('1', 'true', 'yes', 'on')


@dataclass(frozen=True)
class Consent:
    """read_only: only tools that read. allow: the groups a client may use (None: every group). deny: tool names and
    groups it may not, whatever allow says."""
    read_only: bool = False
    allow: tuple | None = None
    deny: tuple = ()

    def to_dict(self) -> dict:
        return {'read_only': self.read_only, 'allow': None if self.allow is None else list(self.allow),
                'deny': list(self.deny)}

    @staticmethod
    def from_dict(d) -> 'Consent':
        d = d if isinstance(d, dict) else {}
        allow = d.get('allow')
        return Consent(bool(d.get('read_only')) if not isinstance(d.get('read_only'), str) else _on(d['read_only']),
                       None if allow is None else tuple(g for g in _names(allow) if g in GROUPS),
                       _names(d.get('deny')))

    @property
    def open(self) -> bool:
        """Nothing is restricted."""
        return not self.read_only and self.allow is None and not self.deny

    def both(self, other: 'Consent') -> 'Consent':
        """The stricter of the two in every respect."""
        if self.allow is None or other.allow is None:
            allow = self.allow if other.allow is None else other.allow
        else:
            allow = tuple(g for g in self.allow if g in other.allow)
        return Consent(self.read_only or other.read_only, allow,
                       self.deny + tuple(x for x in other.deny if x not in self.deny))


def path() -> str:
    return os.path.join(config_dir(), FILE)


def stored() -> Consent:
    """The user's stored choice; everything allowed when there is no file or it cannot be read as one (a damaged file
    never locks the user out of their own window: the server's flags are the hard switch)."""
    f = path()
    try:
        st = os.stat(f)
    except OSError:
        return Consent()
    key = (st.st_mtime_ns, st.st_size)
    with _lock:
        hit = _cache.get(f)
        if hit is not None and hit[0] == key:
            return hit[1]
    try:
        with open(f, encoding='utf-8') as fh:
            c = Consent.from_dict(json.load(fh))
    except (OSError, ValueError):
        c = Consent()
    with _lock:
        _cache.clear()
        _cache[f] = (key, c)
    return c


def from_env(env=None) -> Consent:
    """What the server's flags and environment say."""
    env = os.environ if env is None else env
    allow = env.get(ENV_ALLOW)
    return Consent(_on(env.get(ENV_READONLY)),
                   tuple(g for g in _names(allow) if g in GROUPS) if allow is not None and allow.strip() else None,
                   _names(env.get(ENV_DENY)))


def consent() -> Consent:
    """The consent in force for this process: the stored choice and the server's own, the stricter of each."""
    return stored().both(from_env())


_KEEP = object()
_listeners = []                 # weak references to callables told when this process stores a new choice


def on_change(fn):
    """Call fn() after set_consent() in this process stored a new choice (the MCP server tells its client that the
    list of tools changed). Held weakly: a listener that is gone is dropped."""
    import weakref
    ref = weakref.WeakMethod(fn) if hasattr(fn, '__self__') else weakref.ref(fn)
    with _lock:
        _listeners.append(ref)


def _changed():
    with _lock:
        live = [(r, r()) for r in _listeners]
        _listeners[:] = [r for r, f in live if f is not None]
    for _, f in live:
        if f is not None:
            try:
                f()
            except Exception:           # noqa: BLE001 — a listener's error must not undo the stored choice
                import logging
                logging.getLogger(__name__).warning('a consent listener failed', exc_info=True)


def set_consent(read_only=_KEEP, allow=_KEEP, deny=_KEEP) -> Consent:
    """Store the user's choice (a field left out keeps its stored value) and return what is stored now. allow: a list
    of groups, or None for every group; deny: tool names and groups. ValueError for a group that is none. The file is
    written whole and swapped in, readable by the user alone."""
    cur = stored()
    if allow is not _KEEP and allow is not None:
        bad = [g for g in _names(allow) if g not in GROUPS]
        if bad:
            raise ValueError(f'allow: {", ".join(bad)} is not a group ({", ".join(GROUPS)})')
    new = Consent(cur.read_only if read_only is _KEEP else bool(read_only),
                  cur.allow if allow is _KEEP else (None if allow is None else _names(allow)),
                  cur.deny if deny is _KEEP else _names(deny))
    f = path()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f'{f}.{os.getpid()}.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        json.dump({'schema': 'vantage.mcp_consent/1', **new.to_dict()}, fh, indent=1)
    os.replace(tmp, f)
    with _lock:
        _cache.clear()
    _changed()
    return new


def describe(c: Consent | None = None) -> str:
    """The consent in a sentence, for a status line or a terminal."""
    c = consent() if c is None else c
    if c.open:
        return 'every tool is allowed'
    bits = []
    if c.read_only:
        bits.append('read-only (only tools that read)')
    if c.allow is not None:
        bits.append('groups allowed: ' + (', '.join(c.allow) or 'none'))
    if c.deny:
        bits.append('denied: ' + ', '.join(c.deny))
    return '; '.join(bits)
