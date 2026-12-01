"""The design log's entries: what was decided, rejected, required and noted about the design, kept in the project
file (project.analysis.assistant_log, a list of plain dicts). This is the data and its two writers; what the assistant
does with the log (its prompt text, matching a suggestion against a rejected change) is vantage.assistant.memory, which
re-exports everything here under its old names.

It lives in core because core writes the log too: accepting a design option (core.rig_designer.accept) records the
brief, the options considered and the one accepted. Core must be importable without the assistant.

An entry: {id, kind: decision | rejected | constraint | note, text, about: [camera or sensor uids], date: YYYY-MM-DD,
source: user | assistant, changes: [{camera, prop, delta | after}] (optional)}. No Qt here, no network."""
from __future__ import annotations

import math
import re
import time
import uuid

KINDS = ('decision', 'rejected', 'constraint', 'note')
SOURCES = ('user', 'assistant')
TEXT_MAX = 400
MAX_ENTRIES = 500
PROPS = ('x', 'y', 'z', 'yaw', 'pitch', 'roll', 'lens', 'module', 'visible')


# ====================================================================================================== entries
def clean(d, tags_to_uid=None) -> dict | None:
    """One entry, made safe: known kind and source, text trimmed, about a list of strings, a date; None when junk."""
    if not isinstance(d, dict):
        return None
    kind = d.get('kind') if d.get('kind') in KINDS else 'note'
    text = ' '.join(str(d.get('text') or '').split())[:TEXT_MAX]
    if not text:
        return None
    about = d.get('about') if isinstance(d.get('about'), (list, tuple)) else []
    about = [str(a) for a in about if str(a).strip()][:24]
    if tags_to_uid:
        about = [tags_to_uid.get(a.lower(), a) for a in about]
    date = str(d.get('date') or '')[:10]
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', date):
        date = time.strftime('%Y-%m-%d')
    src = d.get('source') if d.get('source') in SOURCES else 'user'
    out = {'id': str(d.get('id') or '')[:40] or uuid.uuid4().hex[:12], 'kind': kind, 'text': text, 'about': about,
           'date': date, 'source': src}
    ch = []
    for c in d.get('changes') or [] if isinstance(d.get('changes'), list) else []:
        if isinstance(c, dict) and c.get('camera') and c.get('prop') in PROPS:
            e = {'camera': str(c['camera']), 'prop': c['prop']}
            for k in ('delta', 'after'):
                if k in c and c[k] is not None:
                    v = c[k]
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        if math.isfinite(float(v)):
                            e[k] = float(v)
                    else:
                        e[k] = str(v)[:80]
            ch.append(e)
    if ch:
        out['changes'] = ch[:12]
    return out


def entries(project) -> list:
    """The log, cleaned (a damaged or hand-edited file never breaks the panel), oldest first."""
    raw = getattr(getattr(project, 'analysis', None), 'assistant_log', None)
    out, seen = [], set()
    for d in raw if isinstance(raw, list) else []:
        e = clean(d)
        if e is not None and e['id'] not in seen:
            seen.add(e['id'])
            out.append(e)
    return out


def new_entry(kind, text, about=(), source='user', changes=None, date=None) -> dict | None:
    return clean({'kind': kind, 'text': text, 'about': list(about or []), 'source': source,
                  'changes': changes or [], 'date': date or time.strftime('%Y-%m-%d')})


# the mutators run inside store.edit('analysis', fn, text): one undo step each
def add(project, entry: dict) -> dict | None:
    e = clean(entry)
    if e is None:
        return None
    log = entries(project)
    if any(x['id'] == e['id'] for x in log):
        e['id'] = uuid.uuid4().hex[:12]
    log.append(e)
    project.analysis.assistant_log = log[-MAX_ENTRIES:]
    return e
