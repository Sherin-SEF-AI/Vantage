"""The assistant's cost ledger (round 18): every paid API call written down, a month's spend added up, and an
optional monthly cap that stops further calls before they are sent.

Where things are:

- the ledger: <data folder>/assistant-ledger.jsonl (core.detection.data_dir: $XDG_DATA_HOME/Vantage), one JSON line
  per call, appended in one write under a lock; a line that cannot be read (a crash half-way, an edit by hand) is
  skipped and counted, never fatal;
- the cap and the user's Groq prices: <settings folder>/assistant-ledger.json;
- the prices: vantage.assistant.providers.PRICES and nowhere else, with PRICES_AS_OF, the day they were read.

What a line holds: the UTC time and month, provider, model, the input, output, cache-write and cache-read tokens the
provider reported, and cost_usd: an ESTIMATE from the price table (or the user's Groq prices), or null when the model
has no price here. An unknown model is never priced by a guess: its tokens are recorded and its cost is unknown.
What it does not hold: any text of a question or an answer, a key, a project's name or path.

The cap (off by default; Preferences ▸ Assistant, or set_cap): check() refuses a call when the month's estimated
spend has reached it, before anything is sent, and warning() speaks at 80 %. It is a guard on this app's own calls
on this computer, from this ledger's estimates: it is not the provider's bill (docs/security.md says what it does
not protect against).

Recorded by: the chat (agent.Session, claude.ClaudeSession), the design agent's document reader (designer_llm) and
the install coach (install_coach). A dry-run eval sends nothing and records nothing."""
from __future__ import annotations

import datetime as _dt
import json
import os
import threading

from . import providers as PR
from .client import ApiError
from .secrets import config_dir

FILE = 'assistant-ledger.jsonl'
SETTINGS = 'assistant-ledger.json'
SCHEMA = 'vantage.assistant_ledger/1'
WARN_AT = 0.8                        # of the cap: a warning from here on
ESTIMATE = ('an estimate from the tokens each call reported and the price table '
            f'({PR.PRICE_SOURCE[PR.CLAUDE]}; Groq: your own prices); your provider\'s invoice is what you pay')
_lock = threading.Lock()


class BudgetReached(ApiError):
    """The monthly cap is reached: the call was not sent."""

    def __init__(self, message):
        super().__init__('budget', message)


# =========================================================================== where
def path() -> str:
    from ..core.detection import data_dir
    return os.path.join(data_dir(), FILE)


def settings_path() -> str:
    return os.path.join(config_dir(), SETTINGS)


def _now(now=None) -> _dt.datetime:
    if isinstance(now, _dt.datetime):
        return now.astimezone(_dt.timezone.utc) if now.tzinfo else now.replace(tzinfo=_dt.timezone.utc)
    return _dt.datetime.now(_dt.timezone.utc)


def month_of(now=None) -> str:
    """'2026-11': the UTC month of now (default: this moment)."""
    return _now(now).strftime('%Y-%m')


# =========================================================================== settings: the cap, the user's prices
def settings() -> dict:
    """{'cap_usd': float | None, 'groq_prices': {'input', 'output'} | None}; the defaults when there is no file or
    it cannot be read."""
    out = {'cap_usd': None, 'groq_prices': None}
    try:
        with open(settings_path(), encoding='utf-8') as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return out
    if not isinstance(d, dict):
        return out
    cap = d.get('cap_usd')
    if isinstance(cap, (int, float)) and not isinstance(cap, bool) and cap > 0 and cap == cap and cap != float('inf'):
        out['cap_usd'] = float(cap)
    gp = d.get('groq_prices')
    if isinstance(gp, dict):
        try:
            i, o = float(gp.get('input') or 0), float(gp.get('output') or 0)
            if i > 0 and o > 0:
                out['groq_prices'] = {'input': i, 'output': o}
        except (TypeError, ValueError):
            pass
    return out


def _save(d: dict):
    f = settings_path()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f'{f}.{os.getpid()}.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        json.dump({'schema': SCHEMA, **d}, fh, indent=1)
    os.replace(tmp, f)


def cap() -> float | None:
    """The monthly cap in USD, None when it is off (the default)."""
    return settings()['cap_usd']


def set_cap(usd) -> float | None:
    """Set the monthly cap (USD); None, 0 or less turns it off. Returns the cap now."""
    d = settings()
    try:
        v = float(usd) if usd is not None else 0.0
    except (TypeError, ValueError):
        raise ValueError('the cap is an amount in USD (0 or nothing: no cap)') from None
    d['cap_usd'] = v if v > 0 and v == v and v != float('inf') else None
    _save(d)
    return d['cap_usd']


def set_groq_prices(prices) -> dict | None:
    """The user's Groq prices ({'input', 'output'}, USD per million tokens; None: not known), so the ledger can
    estimate Groq calls: Groq's prices are not bundled (providers.PRICE_SOURCE)."""
    d = settings()
    ok = isinstance(prices, dict) and (prices.get('input') or 0) > 0 and (prices.get('output') or 0) > 0
    d['groq_prices'] = {'input': float(prices['input']), 'output': float(prices['output'])} if ok else None
    _save(d)
    return d['groq_prices']


# =========================================================================== writing
def record(provider, model, input_tokens=0, output_tokens=0, cache_write=0, cache_read=0, source='chat',
           now=None) -> dict:
    """Write one call down and return its line. Tokens as the provider reported them (Claude: input_tokens excludes
    the cache's; Groq: prompt and completion tokens). Never raises: a ledger that cannot be written must not take an
    answer down (the line is returned with 'written': False)."""
    t = _now(now)

    def n(v):
        try:
            return max(0, int(v or 0))
        except (TypeError, ValueError):
            return 0
    i, o, w, r = n(input_tokens), n(output_tokens), n(cache_write), n(cache_read)
    groq = settings()['groq_prices'] if provider == PR.GROQ else None
    cost = PR.estimate_cost(provider, str(model or ''), i, o, w, r, groq)
    line = {'t': t.strftime('%Y-%m-%dT%H:%M:%SZ'), 'month': t.strftime('%Y-%m'), 'provider': str(provider),
            'model': str(model or ''), 'input_tokens': i, 'output_tokens': o, 'cache_write_tokens': w,
            'cache_read_tokens': r, 'cost_usd': None if cost is None else round(cost, 6), 'estimate': True,
            'prices': None if cost is None else ('user' if provider == PR.GROQ else PR.PRICES_AS_OF),
            'source': str(source)}
    data = (json.dumps(line, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    ok = True
    try:
        f = path()
        with _lock:
            os.makedirs(os.path.dirname(f), exist_ok=True)
            # one write on a file opened for appending: a whole line or nothing, also beside another process
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                if os.fstat(fd).st_size:              # a last line cut short (a crash): start on a line of our own
                    with open(f, 'rb') as fh:
                        fh.seek(-1, os.SEEK_END)
                        if fh.read(1) != b'\n':
                            data = b'\n' + data
                os.write(fd, data)
            finally:
                os.close(fd)
    except OSError:
        ok = False
    return {**line, 'written': ok}


def record_usage(provider, model, usage, source='chat', now=None) -> dict | None:
    """record() from a provider's usage object or dict: Anthropic's (input_tokens, output_tokens,
    cache_creation_input_tokens, cache_read_input_tokens) or the OpenAI-style one Groq sends (prompt_tokens,
    completion_tokens). None when there is nothing to record."""
    if usage is None:
        return None

    def g(k):
        return (usage.get(k) if isinstance(usage, dict) else getattr(usage, k, None)) or 0
    i, o = g('input_tokens') or g('prompt_tokens'), g('output_tokens') or g('completion_tokens')
    w, r = g('cache_creation_input_tokens'), g('cache_read_input_tokens')
    if not (i or o or w or r):
        return None
    return record(provider, model, i, o, w, r, source, now)


# =========================================================================== reading
def read(month=None) -> tuple:
    """(the lines of a month ('2026-11'; None: every line), how many lines could not be read), in the file's order."""
    lines, bad = _parsed()
    return [dict(d) for d in lines if month is None or d['month'] == month], bad


_parse_cache = {}                    # the ledger's path -> ((mtime_ns, size), lines, bad): the panel asks often


def _parsed() -> tuple:
    """(every readable line, how many were not), read again only when the file changed."""
    out, bad = [], 0
    f = path()
    try:
        st = os.stat(f)
        key = (st.st_mtime_ns, st.st_size)
        hit = _parse_cache.get(f)
        if hit is not None and hit[0] == key:
            return hit[1], hit[2]
        with open(f, 'rb') as fh:
            raw = fh.read()
    except OSError:
        return out, bad
    for ln in raw.split(b'\n'):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln.decode('utf-8'))
            if not isinstance(d, dict) or not isinstance(d.get('month'), str) or 'provider' not in d:
                raise ValueError
            for k in ('input_tokens', 'output_tokens', 'cache_write_tokens', 'cache_read_tokens'):
                d[k] = max(0, int(d.get(k) or 0))
            c = d.get('cost_usd')
            d['cost_usd'] = float(c) if isinstance(c, (int, float)) and not isinstance(c, bool) and c >= 0 else None
        except (ValueError, TypeError, UnicodeDecodeError):
            bad += 1
            continue
        out.append(d)
    _parse_cache.clear()
    _parse_cache[f] = (key, out, bad)
    return out, bad


def by_model(month=None, now=None) -> list:
    """A month's calls per provider and model (default: this UTC month), most expensive first, then by name: rows
    {'provider', 'model', 'calls', the four token sums, 'cost_usd' (None when no call of the model has a price),
    'unpriced_calls'}."""
    rows = {}
    for d in read(month or month_of(now))[0]:
        k = (str(d['provider']), str(d.get('model') or ''))
        r = rows.setdefault(k, {'provider': k[0], 'model': k[1], 'calls': 0, 'input_tokens': 0, 'output_tokens': 0,
                                'cache_write_tokens': 0, 'cache_read_tokens': 0, 'cost_usd': None,
                                'unpriced_calls': 0})
        r['calls'] += 1
        for f in ('input_tokens', 'output_tokens', 'cache_write_tokens', 'cache_read_tokens'):
            r[f] += d[f]
        if d['cost_usd'] is None:
            r['unpriced_calls'] += 1
        else:
            r['cost_usd'] = (r['cost_usd'] or 0.0) + d['cost_usd']
    out = sorted(rows.values(), key=lambda r: (-(r['cost_usd'] or 0.0), r['provider'], r['model']))
    for r in out:
        if r['cost_usd'] is not None:
            r['cost_usd'] = round(r['cost_usd'], 6)
    return out


def month_total(month=None, now=None) -> dict:
    """A month's spend (default: this UTC month): calls, tokens, the estimated cost of the calls that have a price,
    how many have none, the cap and where the spend stands against it ('off', 'ok', 'warning' from 80 %,
    'reached'), and the per-model rows."""
    m = month or month_of(now)
    lines, bad = read(None)
    rows = by_model(m)
    priced = [r['cost_usd'] for r in rows if r['cost_usd'] is not None]
    cost = round(sum(priced), 6)
    c = cap()
    state = 'off' if c is None else 'reached' if cost >= c else 'warning' if cost >= WARN_AT * c else 'ok'
    return {'month': m, 'calls': sum(r['calls'] for r in rows),
            **{f: sum(r[f] for r in rows) for f in ('input_tokens', 'output_tokens', 'cache_write_tokens',
                                                    'cache_read_tokens')},
            'cost_usd': cost, 'unpriced_calls': sum(r['unpriced_calls'] for r in rows),
            'cap_usd': c, 'cap_state': state, 'cap_used_share': None if c is None else round(cost / c, 4),
            'by_model': rows, 'months': sorted({d['month'] for d in lines}), 'unreadable_lines': bad,
            'estimate': ESTIMATE, 'prices_as_of': PR.PRICES_AS_OF}


def _usd(v) -> str:
    return f'${v:.3f}' if v < 1 else f'${v:,.2f}'


# =========================================================================== the cap
def check(provider='', model='', now=None):
    """Raise BudgetReached when the monthly cap is set and this month's estimated spend has reached it: called
    before a request is sent, so nothing leaves and nothing is billed. Costs nothing when the cap is off."""
    c = cap()
    if c is None:
        return
    t = month_total(now=now)
    if t['cost_usd'] >= c:
        raise BudgetReached(
            f'The monthly cap for the assistant is reached: about {_usd(t["cost_usd"])} of {_usd(c)} estimated for '
            f'{t["month"]} (UTC). Nothing was sent. Raise or clear the cap in Preferences ▸ Assistant ▸ Monthly cap, '
            'or wait for the next month.')


def warning(now=None) -> str:
    """A sentence once the month's estimated spend is at 80 % of the cap or more ('' below it, or with no cap)."""
    c = cap()
    if c is None:
        return ''
    t = month_total(now=now)
    if t['cost_usd'] >= c:
        return f'The monthly cap is reached: about {_usd(t["cost_usd"])} of {_usd(c)} (estimate) in {t["month"]}.'
    if t['cost_usd'] >= WARN_AT * c:
        return (f'About {_usd(t["cost_usd"])} of the {_usd(c)} monthly cap is used ({100 * t["cost_usd"] / c:.0f} %, '
                f'an estimate) in {t["month"]}.')
    return ''


def month_line(now=None) -> str:
    """'this month ≈ $1.24 of $20.00 (estimate)' for the panel's usage line; '' when nothing was recorded this
    month and no cap is set."""
    t = month_total(now=now)
    if not t['calls'] and t['cap_usd'] is None:
        return ''
    text = f'this month ≈ {_usd(t["cost_usd"])}'
    if t['cap_usd'] is not None:
        text += f' of {_usd(t["cap_usd"])}'
    text += ' (estimate'
    if t['unpriced_calls']:
        text += f'; {t["unpriced_calls"]} call{"s" * (t["unpriced_calls"] != 1)} without a price'
    return text + ')'


# =========================================================================== as text, for the batch option
def table(month=None, now=None) -> str:
    """The month's ledger as a plain-text table."""
    t = month_total(month, now)
    L = [f'Assistant spend, {t["month"]} (UTC): about {_usd(t["cost_usd"])} in {t["calls"]} call'
         f'{"s" * (t["calls"] != 1)}  [ESTIMATE]']
    if t['cap_usd'] is not None:
        L.append(f'Monthly cap: {_usd(t["cap_usd"])} ({100 * (t["cap_used_share"] or 0):.0f} % used, '
                 f'{t["cap_state"]})')
    else:
        L.append('Monthly cap: off')
    if t['by_model']:
        L.append('')
        L.append(f'{"provider":<8} {"model":<28} {"calls":>6} {"input":>11} {"output":>10} {"cache write":>12} '
                 f'{"cache read":>11} {"est. USD":>10}')
        for r in t['by_model']:
            cost = '      unknown' if r['cost_usd'] is None else f'{r["cost_usd"]:>10.4f}' + \
                ('*' if r['unpriced_calls'] else '')
            L.append(f'{r["provider"]:<8} {r["model"][:28]:<28} {r["calls"]:>6} {r["input_tokens"]:>11,} '
                     f'{r["output_tokens"]:>10,} {r["cache_write_tokens"]:>12,} {r["cache_read_tokens"]:>11,} '
                     f'{cost}')
        if t['unpriced_calls']:
            L.append(f'unknown / *: {t["unpriced_calls"]} call(s) of a model with no price here; their tokens are '
                     'counted, their cost is not in the total')
    if t['unreadable_lines']:
        L.append(f'{t["unreadable_lines"]} line(s) of the ledger could not be read and were skipped')
    L.append('')
    L.append(f'The figures are {t["estimate"]}.')
    L.append(f'Ledger: {path()}')
    return '\n'.join(L) + '\n'


def batch(project, engine, args, helpers) -> int:
    """`--assistant-ledger [MONTH|OUT.json]`: print the month's ledger (default this UTC month; 'YYYY-MM' another),
    or write it as JSON. Exit 0; 3 when the monthly cap is reached."""
    dest = getattr(args, 'assistant_ledger', None) or '-'
    month = dest if len(str(dest)) == 7 and str(dest)[4] == '-' and str(dest).replace('-', '').isdigit() else None
    t = month_total(month)
    if month is None and str(dest).lower().endswith('.json'):
        helpers['out']({'schema': SCHEMA, **t}, dest)
    else:
        print(table(month), end='')
    return 3 if t['cap_state'] == 'reached' else 0
