"""The assistant's cost ledger and monthly cap (vantage/assistant/ledger.py, round 18): what a call's line holds, the
one price table, months in UTC, a damaged file, the cap that refuses a call before it is sent and warns at 80 %, the
conversations and the document reader that record into it, the batch option, the read tool and the preferences field.

No real API call anywhere: the conversations talk to tests/fake_groq.py and tests/fake_anthropic.py on 127.0.0.1, and
every ledger is in a throw-away data folder."""
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import types

import pytest

from fake_groq import FakeGroq
from vantage.assistant import agent as A
from vantage.assistant import designer_llm as DL
from vantage.assistant import ledger as LG
from vantage.assistant import providers as PR
from vantage.assistant import tools as T
from vantage.core import samples

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = dt.datetime(2026, 11, 20, 9, 30, tzinfo=dt.timezone.utc)
OCT = dt.datetime(2026, 10, 31, 23, 59, tzinfo=dt.timezone.utc)
OPUS, SONNET = 'claude-opus-5-5', 'claude-sonnet-5-5'


@pytest.fixture(autouse=True)
def _own_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'data'))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'cfg'))
    monkeypatch.setenv('VANTAGE_NO_KEYRING', '1')


@pytest.fixture()
def groq(monkeypatch):
    s = FakeGroq().start()
    monkeypatch.setenv('VANTAGE_ASSISTANT_URL', s.url)
    yield s
    s.stop()


def _tc():
    return T.ToolContext(samples.tigor_sample_project(), None, None)


def _turn(session, text='How many cameras are there?'):
    ev = []
    session.run_turn(text, _tc(), ev.append, threading.Event())
    return ev


# ============================================================================================ the lines
def test_a_call_is_one_line_with_its_month_tokens_and_an_estimated_cost(tmp_path):
    assert LG.read() == ([], 0) and LG.month_total(now=NOV)['calls'] == 0          # no file yet: an empty ledger
    line = LG.record(PR.CLAUDE, OPUS, input_tokens=1000, output_tokens=500, cache_write=200, cache_read=4000,
                     now=NOV)
    f = tmp_path / 'data' / 'Vantage' / LG.FILE
    assert LG.path() == str(f) and f.is_file() and (f.stat().st_mode & 0o777) == 0o600
    assert line['written'] and line['t'] == '2026-11-20T09:30:00Z' and line['month'] == '2026-11'
    # $4 in, $20 out, $5 cache write, $0.20 cache read per million tokens (providers.PRICES, read 2026-11-25)
    assert line['cost_usd'] == pytest.approx((1000 * 4 + 500 * 20 + 200 * 5 + 4000 * 0.2) / 1e6)
    assert line['estimate'] is True and line['prices'] == PR.PRICES_AS_OF == '2026-11-25'
    on_disk = [json.loads(x) for x in f.read_text().splitlines()]
    assert on_disk == [{k: v for k, v in line.items() if k != 'written'}]
    assert set(on_disk[0]) == {'t', 'month', 'provider', 'model', 'input_tokens', 'output_tokens',
                               'cache_write_tokens', 'cache_read_tokens', 'cost_usd', 'estimate', 'prices', 'source'}
    LG.record(PR.CLAUDE, SONNET, 2_000_000, 100_000, now=NOV, source='coach')
    t = LG.month_total(now=NOV)
    assert t['month'] == '2026-11' and t['calls'] == 2 and t['input_tokens'] == 2_001_000
    assert t['cost_usd'] == pytest.approx(0.0158 + 2 * 2 + 0.1 * 10, abs=1e-4) and t['unpriced_calls'] == 0
    assert [r['model'] for r in t['by_model']] == [SONNET, OPUS]                   # most expensive first
    assert t['by_model'] == LG.by_model('2026-11') and t['cap_usd'] is None and t['cap_state'] == 'off'
    assert 'estimate' in t['estimate'] and 'invoice' in t['estimate'] and t['prices_as_of'] == '2026-11-25'


def test_the_price_table_is_in_one_place_and_an_unknown_model_is_never_priced():
    # the usage line and the ledger compute a cost with the same function from the same table
    u = PR.Usage(provider=PR.CLAUDE, model=OPUS)
    u.add_claude(OPUS, 1000, 500, 200, 4000)
    assert u.cost() == pytest.approx(PR.estimate_cost(PR.CLAUDE, OPUS, 1000, 500, 200, 4000))
    assert PR.price_of(PR.CLAUDE, OPUS) is PR.PRICES[OPUS] and PR.PRICES_AS_OF in PR.PRICE_SOURCE[PR.CLAUDE]
    # a model without a price: its tokens are recorded, its cost is unknown (not a similar model's price)
    for model in ('claude-opus-9', 'claude-opus-5-5-20270101', ''):
        assert PR.price_of(PR.CLAUDE, model) is None and PR.estimate_cost(PR.CLAUDE, model, 10 ** 6, 10 ** 6) is None
    line = LG.record(PR.CLAUDE, 'claude-opus-9', 5000, 700, now=NOV)
    assert line['cost_usd'] is None and line['prices'] is None and line['input_tokens'] == 5000
    # Groq's prices are not bundled: unknown until the user gives theirs
    assert LG.record(PR.GROQ, 'openai/gpt-oss-120b', 1200, 85, now=NOV)['cost_usd'] is None
    assert LG.set_groq_prices({'input': 0.15, 'output': 0.75}) == {'input': 0.15, 'output': 0.75}
    line = LG.record(PR.GROQ, 'openai/gpt-oss-120b', 1_000_000, 100_000, now=NOV)
    assert line['cost_usd'] == pytest.approx(0.15 + 0.075) and line['prices'] == 'user'
    t = LG.month_total(now=NOV)
    assert t['calls'] == 3 and t['unpriced_calls'] == 2 and t['cost_usd'] == pytest.approx(0.225)
    rows = {(r['provider'], r['model']): r for r in t['by_model']}
    assert rows[(PR.CLAUDE, 'claude-opus-9')]['cost_usd'] is None
    assert rows[(PR.GROQ, 'openai/gpt-oss-120b')]['unpriced_calls'] == 1
    assert rows[(PR.GROQ, 'openai/gpt-oss-120b')]['input_tokens'] == 1_001_200     # the tokens count either way
    assert LG.set_groq_prices(None) is None and LG.set_groq_prices({'input': 0, 'output': 1}) is None
    assert 'unknown' in LG.table('2026-11') and '[ESTIMATE]' in LG.table('2026-11')


def test_months_are_utc(monkeypatch):
    LG.record(PR.CLAUDE, OPUS, 1000, 100, now=OCT)
    LG.record(PR.CLAUDE, OPUS, 2000, 100, now=NOV)
    # 1 November 04:00 in India is still 31 October in UTC
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    assert LG.month_of(dt.datetime(2026, 11, 1, 4, 0, tzinfo=ist)) == '2026-10'
    line = LG.record(PR.CLAUDE, OPUS, 4000, 100, now=dt.datetime(2026, 11, 1, 4, 0, tzinfo=ist))
    assert line['month'] == '2026-10' and line['t'] == '2026-10-31T22:30:00Z'
    assert LG.month_total('2026-10')['input_tokens'] == 5000 and LG.month_total('2026-11')['input_tokens'] == 2000
    assert LG.month_total(now=NOV)['months'] == ['2026-10', '2026-11']
    assert LG.month_total('2025-01')['calls'] == 0
    assert len(LG.read()[0]) == 3 and len(LG.read('2026-10')[0]) == 2


def test_a_damaged_line_is_skipped_and_counted_never_fatal():
    LG.record(PR.CLAUDE, OPUS, 1000, 100, now=NOV)
    with open(LG.path(), 'ab') as f:
        f.write(b'{"t": "2026-11-20T10:00:00Z", "month": "2026-11", "provi')    # a crash half-way: no line end
    LG.record(PR.CLAUDE, OPUS, 2000, 100, now=NOV)                       # starts on a line of its own
    with open(LG.path(), 'ab') as f:
        f.write(b'not json at all\n[1, 2, 3]\n\xff\xfe\n{"month": 2026}\n\n')
    LG.record(PR.CLAUDE, SONNET, 3000, 100, now=NOV)
    lines, bad = LG.read()
    assert [d['input_tokens'] for d in lines] == [1000, 2000, 3000] and bad == 5
    t = LG.month_total(now=NOV)
    assert t['calls'] == 3 and t['unreadable_lines'] == 5 and '5 line(s)' in LG.table('2026-11')
    # a line with nonsense in its numbers still reads, as zeros and an unknown cost
    with open(LG.path(), 'a', encoding='utf-8') as f:
        f.write(json.dumps({'month': '2026-11', 'provider': 'claude', 'model': OPUS, 'input_tokens': -5,
                            'cost_usd': 'free'}) + '\n')
    last = LG.read('2026-11')[0][-1]
    assert last['input_tokens'] == 0 and last['cost_usd'] is None


def test_lines_from_several_threads_stay_whole():
    def work(k):
        for i in range(40):
            LG.record(PR.CLAUDE, OPUS, k * 1000 + i, 1, now=NOV)
    ths = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    lines, bad = LG.read()
    assert bad == 0 and len(lines) == 320
    assert sorted(d['input_tokens'] for d in lines) == sorted(k * 1000 + i for k in range(8) for i in range(40))


def test_a_ledger_that_cannot_be_written_never_takes_an_answer_down(tmp_path, monkeypatch):
    (tmp_path / 'data').write_text('a file where the folder should be')
    line = LG.record(PR.CLAUDE, OPUS, 1000, 100, now=NOV)
    assert line['written'] is False and line['cost_usd'] is not None
    assert LG.read() == ([], 0) and LG.month_total(now=NOV)['calls'] == 0


# ============================================================================================ the cap
def test_the_cap_is_off_by_default_warns_at_80_percent_and_refuses_when_reached(tmp_path):
    assert LG.cap() is None and LG.settings() == {'cap_usd': None, 'groq_prices': None}
    LG.record(PR.CLAUDE, OPUS, 10_000_000, 1_000_000, now=NOV)           # $60: nothing is refused without a cap
    LG.check(PR.CLAUDE, OPUS, now=NOV)
    assert LG.warning(now=NOV) == '' and 'this month ≈ $60.00 (estimate)' == LG.month_line(now=NOV)
    assert LG.set_cap(100) == 100.0 and LG.cap() == 100.0
    f = tmp_path / 'cfg' / 'Vantage' / LG.SETTINGS
    assert json.loads(f.read_text())['cap_usd'] == 100.0 and (f.stat().st_mode & 0o777) == 0o600
    LG.check(PR.CLAUDE, OPUS, now=NOV)                                   # 60 %: fine, and no warning yet
    assert LG.warning(now=NOV) == '' and LG.month_total(now=NOV)['cap_state'] == 'ok'
    assert LG.month_line(now=NOV) == 'this month ≈ $60.00 of $100.00 (estimate)'
    LG.record(PR.CLAUDE, OPUS, 5_000_000, 0, now=NOV)                    # $80: the warning starts at 80 %
    LG.check(PR.CLAUDE, OPUS, now=NOV)
    assert LG.month_total(now=NOV)['cap_state'] == 'warning' and LG.month_total(now=NOV)['cap_used_share'] == 0.8
    assert '$80.00 of the $100.00 monthly cap is used (80 %, an estimate)' in LG.warning(now=NOV)
    LG.record(PR.CLAUDE, OPUS, 5_000_000, 0, now=NOV)                    # $100: reached
    with pytest.raises(LG.BudgetReached) as e:
        LG.check(PR.CLAUDE, OPUS, now=NOV)
    assert e.value.kind == 'budget' and isinstance(e.value, A.ApiError)
    assert 'Nothing was sent' in e.value.message and '$100.00 of $100.00' in e.value.message
    assert 'Preferences ▸ Assistant ▸ Monthly cap' in e.value.message and '2026-11' in e.value.message
    assert 'reached' in LG.warning(now=NOV) and LG.month_total(now=NOV)['cap_state'] == 'reached'
    LG.check(PR.CLAUDE, OPUS, now=OCT)                                   # another month has its own spend
    LG.check(PR.CLAUDE, OPUS, now=dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc))
    for off in (0, None, -5):                                            # 0, nothing or less: no cap
        assert LG.set_cap(off) is None
        LG.check(PR.CLAUDE, OPUS, now=NOV)
    with pytest.raises(ValueError):
        LG.set_cap('a lot')
    f.write_text('{broken')                                              # settings that cannot be read: the defaults
    assert LG.cap() is None
    f.write_text(json.dumps({'cap_usd': 'NaN'}))
    assert LG.cap() is None
    # a call without a price cannot count towards the cap: the line says so
    LG.record(PR.CLAUDE, 'claude-opus-9', 10 ** 9, 10 ** 9, now=NOV)
    assert '1 call without a price' in LG.month_line(now=NOV)


# ============================================================================================ what records into it
def test_a_groq_conversation_is_recorded_and_refused_at_the_cap_before_it_is_sent(groq):
    s = A.Session('test-key', A.Settings('openai/gpt-oss-120b'))
    ev = _turn(s)
    assert ev[-1].data['ok'] and len(groq.requests) == 2                 # a tool call, then the answer
    lines, bad = LG.read()
    assert bad == 0 and [(d['provider'], d['model'], d['input_tokens'], d['output_tokens'], d['source'])
                         for d in lines] == [('groq', 'openai/gpt-oss-120b', 1200, 85, 'chat')] * 2
    assert all(d['cost_usd'] is None for d in lines)                     # no Groq prices: tokens, no cost
    assert not any('cameras' in json.dumps(d) for d in lines)            # figures only: nothing of the question
    # with the user's prices and a cap this month's spend has reached, the next question is not sent
    LG.set_groq_prices({'input': 1.0, 'output': 2.0})
    groq.script.append(groq.answer('Six.'))
    _turn(s)
    spent = LG.month_total()['cost_usd']
    assert len(groq.requests) == 3 and spent == pytest.approx(1200 / 1e6 + 85 * 2 / 1e6)
    LG.set_cap(spent)
    sent = len(groq.raw)
    ev = _turn(s, 'And the blind area?')
    assert len(groq.raw) == sent                                         # nothing left the app
    err = next(e for e in ev if e.kind == 'error')
    assert err.data['kind'] == 'budget' and 'Nothing was sent' in err.data['message']
    assert not ev[-1].data['ok'] and len(LG.read()[0]) == 3              # and nothing was recorded for it
    assert [m['role'] for m in s.messages].count('user') == 2            # the refused turn left nothing behind
    LG.set_cap(None)
    groq.script.append(groq.answer('0.3 m².'))
    assert _turn(s)[-1].data['ok']


def test_a_claude_conversation_is_recorded_with_its_cache_tokens_and_refused_at_the_cap(monkeypatch):
    pytest.importorskip('anthropic', reason='the anthropic SDK is not installed in this Python')
    from fake_anthropic import FakeAnthropic
    from vantage.assistant import claude as CL
    srv = FakeAnthropic(key='sk-ant-test-key').start()
    monkeypatch.setenv('VANTAGE_CLAUDE_URL', srv.url)
    try:
        s = CL.ClaudeSession('sk-ant-test-key', A.Settings(OPUS))
        srv.script.append(srv.reply('Six cameras.', usage={'input_tokens': 900, 'output_tokens': 40,
                                                         'cache_read_input_tokens': 7000,
                                                         'cache_creation_input_tokens': 300}))
        ev = _turn(s)
        assert ev[-1].data['ok'], [e.data for e in ev if e.kind == 'error']
        (line,), bad = LG.read()
        assert (line['provider'], line['model'], line['source']) == ('claude', OPUS, 'chat')
        assert (line['input_tokens'], line['output_tokens'], line['cache_write_tokens'], line['cache_read_tokens']) \
            == (900, 40, 300, 7000)
        assert line['cost_usd'] == pytest.approx((900 * 4 + 40 * 20 + 300 * 5 + 7000 * 0.2) / 1e6)
        assert line['cost_usd'] == pytest.approx(s.usage.cost())         # the usage line's own figure
        LG.set_cap(0.000001)
        sent = len(srv.requests)
        ev = _turn(s, 'And the blind area?')
        assert len(srv.requests) == sent and next(e for e in ev if e.kind == 'error').data['kind'] == 'budget'
        assert len(LG.read()[0]) == 1
    finally:
        srv.stop()


def test_the_document_reader_records_and_is_refused_too(groq):
    from vantage.core import docs_ingest as DI
    docs = [DI.from_text('The rig shall have at most 6 cameras.')]
    p = samples.tigor_sample_project()
    groq.script.append(groq.tool_call(DL.TOOL, {'requirements': [], 'constraints': [], 'not_checkable': []}))
    ex = DL.extract(docs, p, 'groq', 'test-key', 'openai/gpt-oss-120b')
    (line,), _ = LG.read()
    assert (line['provider'], line['source'], line['input_tokens']) == ('groq', 'designer', 1200) and ex.usage
    LG.set_groq_prices({'input': 1.0, 'output': 1.0})
    LG.record(PR.GROQ, 'openai/gpt-oss-120b', 1_000_000, 0)
    LG.set_cap(0.5)
    sent = len(groq.raw)
    with pytest.raises(LG.BudgetReached):
        DL.extract(docs, p, 'groq', 'test-key', 'openai/gpt-oss-120b')
    assert len(groq.raw) == sent


@pytest.mark.slow
def test_a_dry_run_eval_records_nothing(tmp_path):
    from vantage.assistant import evals as E
    LG.set_cap(0.000001)                                                 # even a reached cap does not stop a dry run:
    LG.set_groq_prices({'input': 1.0, 'output': 1.0})                    # it sends nothing
    LG.record(PR.GROQ, 'x', 10 ** 6, 0)
    rec = E.run_question(E.BY_ID['facts.cameras'], E.DRY, working_dir=str(tmp_path / 'w'))
    assert rec['status'] == 'ok' and rec['score'] == 1.0 and len(LG.read()[0]) == 1


# ============================================================================================ reading it
def test_the_batch_option_prints_the_month(tmp_path, capsys):
    from vantage import batch18
    assert 'assistant_ledger' in batch18.ROUND18_OPTIONS
    LG.record(PR.CLAUDE, OPUS, 1_000_000, 50_000, now=dt.datetime.now(dt.timezone.utc))
    LG.record(PR.CLAUDE, 'claude-opus-9', 10, 10, now=dt.datetime.now(dt.timezone.utc))
    LG.record(PR.CLAUDE, OPUS, 2_000_000, 0, now=dt.datetime(2025, 3, 3, tzinfo=dt.timezone.utc))
    written = {}
    helpers = {'out': lambda doc, dest: written.update({dest: doc})}
    assert LG.batch(None, None, types.SimpleNamespace(assistant_ledger='-'), helpers) == 0
    text = capsys.readouterr().out
    assert 'Assistant spend, ' + LG.month_of() in text and '[ESTIMATE]' in text and 'Monthly cap: off' in text
    assert OPUS in text and '5.0000' in text and 'unknown' in text and 'invoice' in text and LG.path() in text
    assert LG.batch(None, None, types.SimpleNamespace(assistant_ledger='2025-03'), helpers) == 0
    assert 'Assistant spend, 2025-03' in capsys.readouterr().out
    out = str(tmp_path / 'ledger.json')
    assert LG.batch(None, None, types.SimpleNamespace(assistant_ledger=out), helpers) == 0
    doc = written[out]
    assert doc['schema'] == LG.SCHEMA and doc['calls'] == 2 and doc['cost_usd'] == pytest.approx(5.0)
    LG.set_cap(4)
    assert LG.batch(None, None, types.SimpleNamespace(assistant_ledger='-'), helpers) == 3     # the cap is reached
    assert 'reached' in capsys.readouterr().out


@pytest.mark.subprocess
@pytest.mark.slow
def test_the_batch_option_needs_no_project(tmp_path):
    env = dict(os.environ, PYTHONPATH=ROOT, QT_QPA_PLATFORM='offscreen', XDG_DATA_HOME=str(tmp_path / 'data'),
               XDG_CONFIG_HOME=str(tmp_path / 'cfg'))
    LG.record(PR.CLAUDE, SONNET, 500_000, 0, now=dt.datetime.now(dt.timezone.utc))
    r = subprocess.run([sys.executable, '-m', 'vantage', '--assistant-ledger'], capture_output=True, text=True,
                       timeout=300, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-800:]
    assert 'Assistant spend' in r.stdout and SONNET in r.stdout and '1.0000' in r.stdout


def test_the_read_tool_gives_the_figures():
    LG.record(PR.CLAUDE, OPUS, 1_000_000, 0, now=dt.datetime.now(dt.timezone.utc))
    LG.set_cap(10)
    body, ok, _ = T.run_full(_tc(), 'assistant_spend', {})
    doc = json.loads(body)
    assert ok and doc['cost_usd'] == pytest.approx(4.0) and doc['cap_usd'] == 10.0 and doc['cap_state'] == 'ok'
    assert doc['by_model'][0]['model'] == OPUS and 'estimate' in doc['estimate']
    body, ok, _ = T.run_full(_tc(), 'assistant_spend', {'month': '2025-01'})
    assert ok and json.loads(body)['calls'] == 0
    body, ok, _ = T.run_full(_tc(), 'assistant_spend', {'month': 'last month'})
    assert not ok and 'YYYY-MM' in json.loads(body)['error']
    assert T.BY_NAME['assistant_spend'].kind == 'read'


@pytest.mark.gui
def test_the_preferences_hold_the_monthly_cap(tmp_path):
    from PyQt6.QtCore import QSettings
    from vantage.ui.assistant import AssistantPrefs, Notice
    st = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    w = AssistantPrefs(st)
    assert w.month_cap.value() == 0 and LG.cap() is None                 # off by default
    w.month_cap.set_value(25.0)
    w.price_in.set_value(0.15)
    w.price_out.set_value(0.75)
    w.apply()
    assert LG.cap() == 25.0 and LG.settings()['groq_prices'] == {'input': 0.15, 'output': 0.75}
    assert AssistantPrefs(st).month_cap.value() == 25.0
    w.month_cap.set_value(0)
    w.apply()
    assert LG.cap() is None
    # the refusal shows as a warning with a way to the settings and no Retry
    n = Notice('budget', 'The monthly cap for the assistant is reached.')
    from PyQt6.QtWidgets import QAbstractButton
    assert [b.text() for b in n.findChildren(QAbstractButton)] == ['Settings…']
