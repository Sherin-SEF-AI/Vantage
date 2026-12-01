"""Paging for tool results (round 18): one helper for the assistant's tools and the MCP server's.

A tool used to cut a long list to its first N rows, and a long result was thinned until it fitted, with nothing that
said how to read the rest. Now:

    rows, meta = page(all_rows, cursor, limit, default=40)      a list-shaped result
    doc = paged(doc, 'checks', all_rows, cursor, limit, 40)     … put into a result as doc['checks'], doc['total'],
                                                                doc['next_cursor']
    PARAMS(40)                                                  the two arguments' schema, for the tool's params
    text_page(text, cursor, limit, default=200, unit='lines')   a text result, by lines or characters
    keep(text) / more(cursor)                                   a whole result kept for the read_more tool, when it
                                                                was too long for one answer

Rules every paged tool follows: the order is deterministic (the tool sorts, or keeps the project's own order), the
same arguments give the same pages, `total` counts every row, `next_cursor` is the string to pass as `cursor` for the
next page and is null on the last one. A cursor is the offset of the next row as text ('40'); it carries nothing
else, so a client may also jump. A page size is the tool's own default, close to what it returned before paging, and
at most MAX_LIMIT.

A result that is too long as a whole (assistant.tools.dump) is kept here for a while: its note names a cursor
('more:3'), and read_more(cursor) returns the text piece by piece. The store is small and in memory: a cursor of a
result that has been pushed out says so, and the tool is called again."""
from __future__ import annotations

import threading

from ..core.cache import ResultCache

MAX_LIMIT = 500
KEPT = 12                       # whole results kept for read_more (the oldest is dropped first)
MORE_PREFIX = 'more:'
_store = ResultCache(keep=KEPT, name='tool-results')
_lock = threading.Lock()
_count = [0]


class CursorError(ValueError):
    """A cursor or a limit that is not one."""


def PARAMS(default: int, what: str = 'rows') -> dict:
    """The schema of the two paging arguments, for a tool's params ({**PARAMS(40), …})."""
    return {'cursor': {'type': 'string', 'description': f'the next_cursor of the page before (default: the first '
                                                        f'{what})'},
            'limit': {'type': 'integer', 'description': f'{what} per page (default {default}, at most {MAX_LIMIT})'}}


def _offset(cursor) -> int:
    if cursor is None or cursor == '':
        return 0
    try:
        off = int(str(cursor).strip())
    except ValueError:
        raise CursorError(f'cursor: {str(cursor)[:40]!r} is not a next_cursor of this tool (leave it out for the '
                          'first page)') from None
    if off < 0:
        raise CursorError('cursor: not a next_cursor of this tool')
    return off


def _size(limit, default, maximum=MAX_LIMIT) -> int:
    if limit is None or limit == '':
        return int(default)
    try:
        n = int(limit)
    except (TypeError, ValueError):
        raise CursorError(f'limit: a whole number from 1 to {maximum}') from None
    if isinstance(limit, bool) or n < 1:
        raise CursorError(f'limit: a whole number from 1 to {maximum}')
    return min(n, maximum)


def window(cursor=None, limit=None, default: int = 50, maximum: int = MAX_LIMIT) -> tuple:
    """(offset, size) of the page a cursor and a limit ask for, for a tool whose rows are costly to make (it makes
    only those of the page). CursorError for a cursor or limit that is not one."""
    return _offset(cursor), _size(limit, default, maximum)


def page(rows, cursor=None, limit=None, default: int = 50, maximum: int = MAX_LIMIT) -> tuple:
    """(the page's rows, {'total', 'next_cursor'}) of rows (any sequence, already in its final order). CursorError
    for a cursor or limit that is not one; a cursor past the end gives an empty page, not an error."""
    rows = list(rows)
    off, n = window(cursor, limit, default, maximum)
    end = off + n
    return rows[off:end], {'total': len(rows), 'next_cursor': str(end) if end < len(rows) else None}


def paged(doc: dict, key: str, rows, cursor=None, limit=None, default: int = 50) -> dict:
    """doc with doc[key] = the page of rows and 'total' and 'next_cursor' beside it; {'error': …} for a bad cursor
    (a tool returns it as it is)."""
    try:
        part, meta = page(rows, cursor, limit, default)
    except CursorError as e:
        return {'error': str(e)}
    out = dict(doc)
    out[key] = part
    out.update(meta)
    if meta['next_cursor'] is not None:
        out['more'] = (f'{meta["total"] - int(meta["next_cursor"])} more {key.replace("_", " ")}: call again with '
                       f'cursor="{meta["next_cursor"]}"')
    return out


def text_page(text: str, cursor=None, limit=None, default: int = 200, unit: str = 'lines',
              maximum: int | None = None) -> dict:
    """A piece of text by lines or characters: {'text', 'total' (lines or characters of the whole), 'unit',
    'next_cursor'}; {'error': …} for a bad cursor."""
    text = str(text or '')
    try:
        if unit == 'lines':
            parts = text.splitlines()
            part, meta = page(parts, cursor, limit, default, maximum or 5000)
            body = '\n'.join(part)
        else:
            off, n = _offset(cursor), _size(limit, default, maximum or 200_000)
            body = text[off:off + n]
            meta = {'total': len(text), 'next_cursor': str(off + n) if off + n < len(text) else None}
    except CursorError as e:
        return {'error': str(e)}
    return {'text': body, 'unit': unit, **meta}


# =========================================================================== a whole result, for read_more
def keep(text: str) -> str:
    """Keep a result's whole text and return the cursor that reads it ('more:7'). Cursors count up in this process:
    the same sequence of calls gives the same cursors."""
    with _lock:
        _count[0] += 1
        cur = f'{MORE_PREFIX}{_count[0]}'
    _store.put(cur, str(text))
    return cur


def more(cursor, limit=None, default: int = 12_000) -> dict:
    """The next piece of a kept result: {'text', 'offset', 'total', 'next_cursor'}. cursor: 'more:7' (the start) or
    'more:7:12000' (from that character on), as the note of the cut result or the piece before gave it."""
    cur = str(cursor or '').strip()
    bits = cur.split(':')
    if len(bits) not in (2, 3) or bits[0] != MORE_PREFIX[:-1] or not bits[1].isdigit() or \
            (len(bits) == 3 and not bits[2].isdigit()):
        return {'error': f'cursor: {cur[:40]!r} is not one this tool gave (a cut result names its cursor in its note)'}
    key = f'{MORE_PREFIX}{bits[1]}'
    text = _store.get(key)
    if text is None:
        return {'error': f'the result behind {key} is no longer kept (the last {KEPT} long results are): call the '
                         'tool that gave it again'}
    try:
        n = _size(limit, default, 200_000)
    except CursorError as e:
        return {'error': str(e)}
    off = int(bits[2]) if len(bits) == 3 else 0
    end = off + n
    return {'text': text[off:end], 'offset': off, 'total': len(text), 'unit': 'characters',
            'next_cursor': f'{key}:{end}' if end < len(text) else None,
            'note': 'a piece of the whole result as JSON text: read the pieces in order'}


def clear():
    """Forget every kept result (tests)."""
    _store.clear()
