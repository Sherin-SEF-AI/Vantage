"""The Vantage MCP server: Claude (Claude Code, Claude Desktop or any MCP client) reads and changes rig designs.

    vantage --mcp [--mcp-project FILE.vantage] [--mcp-mode auto|live|file] [--root DIR] [--read-only]
                  [--allow GROUP,…] [--deny TOOL_OR_GROUP,…] [--tools compact|all]
    python -m vantage.mcp ...

It speaks MCP over stdio (JSON-RPC 2.0, one message per line) with the Python standard library only. Each tool call
goes to the Vantage window that is open (live: the change shows there as an undo step "Claude · …"), or, with no
window, to the project file (file mode: analysed here, saved after each change, the original kept as .bak).

What it offers (MCP 2024-11-05 to 2025-11-25):

- tools: about a hundred listed by default and some thirty more callable (vantage.mcp.service: the compact profile
  reads plain study results through get_studies; --tools all lists every one), annotated (read-only, destructive,
  idempotent), with structured content for every JSON result and pictures where a tool draws one; --read-only,
  --allow and --deny (vantage.mcp.consent) choose what a client may use; long lists are paged (cursor, limit,
  next_cursor, total);
- background jobs: start_job runs any tool in the background, get_job / cancel_job / list_jobs follow it;
- cancellation (notifications/cancelled) of any call: a batch run is stopped at once, a study at its next check;
- progress (notifications/progress, every PROGRESS_S seconds while a call runs, when the client gives a token);
- resources and resource templates (vantage.mcp.catalog), with subscriptions: a subscribed client is told when the
  project changes, in the window or on the file;
- prompts for the common workflows, and argument completion for prompts and resource templates;
- logging (notifications/message, once the client sets a level with logging/setLevel);
- notifications/tools/list_changed when the user's consent changes what tools/list answers while the server runs
  (mcp-consent.json stored again, by this process or another: looked at every WATCH_S seconds once the client has
  asked for the list).

Calls run on worker threads in the order they arrive: reads run side by side, a call that changes something waits
for every call before it and holds back the ones after it, so a client that sends an edit and then a read gets the
read after the edit.

Register it with Claude Code once:

    claude mcp add --scope user vantage -- vantage --mcp
    (from source: claude mcp add --scope user vantage -- python3 /path/to/run_vantage.py --mcp)"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback

from .. import __version__
from . import catalog as CT
from . import service as SV
from .jobs import Jobs
from .session import FileSession, LinkError, LiveLink, same_file, windows

VERSIONS = ('2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05')
LEVELS = ('debug', 'info', 'notice', 'warning', 'error', 'critical', 'alert', 'emergency')
PROGRESS_S = 2.0                 # a progress notification this often while a call with a progress token runs
WATCH_S = 1.5                    # how often subscriptions look for a change of the project
JOB_TOOLS = ('start_job', 'get_job', 'cancel_job', 'list_jobs')


class Router:
    """Which session a call goes to: the open window (newest, or the one with --mcp-project open), else the file."""

    def __init__(self, project=None, mode='auto'):
        self.mode = mode
        self.project = project
        self.file = FileSession()
        self.link = None
        self.sticky_file = mode == 'file'
        self._tried = False
        self._lock = threading.RLock()
        self.jobs = None                          # set by the Server

    def session(self):
        with self._lock:
            if not self.sticky_file:
                ws = windows()
                if ws:
                    here = os.environ.get('VANTAGE_MCP_PID', '')  # started in a window's Terminal panel: that window
                    pick = next((w for w in ws if here and str(w['pid']) == here), None) or \
                        next((w for w in ws if self.project and same_file(w.get('path', ''), self.project)), None) or \
                        next((w for w in ws if self.link is not None and int(w['pid']) == self.link.pid), None) or ws[0]
                    if self.link is None or self.link.pid != int(pick['pid']):
                        if self.link is not None:
                            self.link.close()
                        self.link = LiveLink(pick)
                    else:
                        self.link.info = pick
                    return self.link
                if self.mode == 'live':
                    raise LinkError('no Vantage window is open with Claude allowed in (Preferences ▸ General ▸ Claude)')
            if self.file.p is None and self.project and not self._tried:
                self._tried = True
                r = self.file.open(path=self.project)
                if 'error' in r:
                    print(f'vantage mcp: {r["error"]}', file=sys.stderr)
            return self.file

    def open(self, args) -> dict:
        with self._lock, self.file._lock:
            if not any(args.get(k) for k in ('path', 'sample', 'template')):
                self.sticky_file = self.mode == 'file'
                ws = windows()
                return {'result': 'working in the Vantage window again' if ws and not self.sticky_file else
                        'no Vantage window is open: give path, sample or template to work on a file'}
            r = self.file.open(path=args.get('path'), sample=bool(args.get('sample')), template=args.get('template'))
            if 'error' not in r:
                self.sticky_file = True
                r['note'] = ('Claude works on this file now, even with the Vantage window open; open_project without '
                             'arguments goes back to the window')
            return r

    def call(self, name, args, cancel=None) -> dict:
        args = args if isinstance(args, dict) else {}
        why = SV.refused(name, args)               # the user's consent (mcp/consent.py): before anything is done,
        if why:                                    # for the window, the file, open_project and the job tools alike
            return SV.text({'error': why, 'changed': 'nothing'}, True)
        if (name == 'open_project' or name in JOB_TOOLS) and name in SV.BY_NAME:
            # the tools run here are checked against their schemas as the session checks its own (null: not given)
            problems = SV.validate_native(SV.BY_NAME[name], {k: v for k, v in args.items() if v is not None})
            if problems:
                return SV.text({'error': 'the input does not match the tool: ' + '; '.join(problems[:6])}, True)
        if name == 'open_project':
            out = self.open(args)
            return SV.text(out, 'error' in out)
        if name in JOB_TOOLS:
            return self._job_tool(name, args)
        try:
            s = self.session()
        except LinkError as e:
            return SV.text({'error': str(e)}, True)
        if isinstance(s, LiveLink):
            try:
                return s.call(name, args, cancel)
            except LinkError as e:
                with self._lock:
                    self.link = None
                return SV.text({'error': f'{e}. Call the tool again to use whatever is open now.'}, True)
        return s.call(name, args, cancel)

    # ---------------------------------------------------------------- background jobs
    def _job_tool(self, name, args) -> dict:
        jobs = self.jobs
        if jobs is None:
            return SV.text({'error': 'background jobs run only in the MCP server'}, True)
        if name == 'start_job':
            tool = str(args.get('tool') or '')
            t = SV.BY_NAME.get(tool)
            if t is None and tool != 'open_project':
                return SV.text({'error': f'no tool {tool!r}'}, True)
            if tool in JOB_TOOLS:
                return SV.text({'error': 'a job runs a tool, not another job tool'}, True)
            a = args.get('arguments') or {}
            if not isinstance(a, dict):
                return SV.text({'error': 'arguments: an object (the tool\'s arguments)'}, True)
            why = SV.refused(tool, a)              # told now, not when the job reaches its turn
            if why:
                return SV.text({'error': why, 'changed': 'nothing'}, True)
            return SV.text(jobs.start(tool, a, str(args.get('label') or '')))
        if name == 'list_jobs':
            return SV.text({'jobs': jobs.list()})
        if name == 'cancel_job':
            out = jobs.cancel(args.get('job_id'))
            return SV.text(out, 'error' in out)
        job = jobs.get(args.get('job_id'), args.get('wait_s') or 0)
        if job is None:
            return SV.text({'error': f'no job {args.get("job_id")!r} (list_jobs lists them)'}, True)
        return job_result(job)

    # ---------------------------------------------------------------- for subscriptions and completion
    def revision(self):
        try:
            s = self.session()
            return s.revision()
        except Exception:                          # noqa: BLE001 — no window, no file: nothing to watch
            return None

    def lookup(self, kind) -> list:
        if kind == 'jobs':
            return self.jobs.ids() if self.jobs is not None else []
        try:
            r = self.call('vantage_status' if kind in ('cameras', 'variants', 'camera_ports') else 'get_issues', {})
        except Exception:                          # noqa: BLE001
            return []
        st = r.get('structuredContent') or {}
        if kind == 'camera_ports':                 # how many cameras the project's compute units have ports for
            return [st['camera_ports']] if st.get('camera_ports') else []
        if kind == 'cameras':
            return list(st.get('cameras', [])) + list(st.get('sensors', []))
        if kind == 'variants':
            return list(st.get('variants', []))
        if kind == 'issues':
            items = st.get('issues', st.get('items', []))
            return [i.get('message', str(i)) if isinstance(i, dict) else str(i) for i in items]
        return []


def job_result(job) -> dict:
    """get_job's result: the job's state, and when it has ended, the tool's own result (its pictures too)."""
    summ = job.summary()
    content = [{'type': 'text', 'text': json.dumps(summ, ensure_ascii=False)}]
    out = {'content': content, 'isError': False, 'structuredContent': {'job': summ}}
    if job.result is not None:
        content.extend(job.result.get('content', []))
        if 'structuredContent' in job.result:
            out['structuredContent']['result'] = job.result['structuredContent']
    return out


class _Order:
    """Arrival order for calls: a read starts once every earlier write has finished; a write starts once every
    earlier call has."""

    def __init__(self):
        self._c = threading.Condition()
        self._n = 0
        self._open = {}                            # ticket -> 'r' | 'w' (not finished)

    def enter(self, write: bool) -> int:
        with self._c:
            t = self._n
            self._n += 1
            self._open[t] = 'w' if write else 'r'
            while any(k < t and (write or v == 'w') for k, v in self._open.items()):
                self._c.wait()
            return t

    def leave(self, t):
        with self._c:
            self._open.pop(t, None)
            self._c.notify_all()


class Server:
    def __init__(self, router: Router, out):
        self.router = router
        self.out = out
        self._wlock = threading.Lock()
        self.level = None                          # no log messages until the client sets a level
        self.inflight = {}                         # request id -> cancel event
        self.threads = []
        self.order = _Order()
        self.subs = set()
        self._subs_lock = threading.Lock()
        self._watch = None
        self._stop = threading.Event()
        self.client = {}
        self.jobs = Jobs(lambda tool, args, cancel: self._run_tool(tool, args, cancel), on_done=self._job_done)
        router.jobs = self.jobs
        self._tools_sent = None                    # the tool names of the last tools/list (None: never asked)
        self._tools_lock = threading.Lock()
        self._consent_watch = None
        SV.CN.on_change(self.tools_changed)        # a choice stored in this process: told at once

    # ---------------------------------------------------------------- output
    def send(self, doc):
        line = json.dumps(doc, ensure_ascii=False, default=str) + '\n'
        with self._wlock:
            try:
                self.out.write(line)
                self.out.flush()
            except (OSError, ValueError):          # the client went away
                pass

    def notify(self, method, params):
        self.send({'jsonrpc': '2.0', 'method': method, 'params': params})

    def log(self, level, data):
        if self.level is not None and LEVELS.index(level) >= LEVELS.index(self.level):
            self.notify('notifications/message', {'level': level, 'logger': 'vantage', 'data': data})

    # ---------------------------------------------------------------- running tools
    def _run_tool(self, name, args, cancel):
        t = SV.BY_NAME.get(name)
        write = t is not None and not t.read_only and name not in ('get_job', 'list_jobs', 'cancel_job', 'start_job')
        ticket = self.order.enter(write) if name not in JOB_TOOLS else None
        t0 = time.time()
        try:
            self.log('debug', {'tool': name, 'event': 'start'})
            res = self.router.call(name, args, cancel)
        finally:
            if ticket is not None:
                self.order.leave(ticket)
        dt = time.time() - t0
        if res.get('isError'):
            body = next((c.get('text', '') for c in res.get('content', []) if c.get('type') == 'text'), '')
            self.log('warning', {'tool': name, 'event': 'error', 'seconds': round(dt, 2), 'error': body[:500]})
        else:
            self.log('info', {'tool': name, 'event': 'done', 'seconds': round(dt, 2)})
        return res

    def _job_done(self, job):
        self.log('notice', {'job': job.id, 'tool': job.tool, 'state': job.state})
        uri = f'vantage://job/{job.id}'
        with self._subs_lock:
            if uri in self.subs:
                self.notify('notifications/resources/updated', {'uri': uri})

    # ---------------------------------------------------------------- the list of tools
    def _tool_names(self) -> tuple:
        return tuple(t.name for t in SV.listed(SV.profile(), SV.CN.consent()))

    def tools_changed(self) -> bool:
        """Tell the client that tools/list would now answer differently (notifications/tools/list_changed), when it
        would: the user's consent changed while the server runs (mcp-consent.json was stored again, here or by
        another process such as the window or `vantage --mcp --save-consent`). Nothing is sent before the client
        has asked for the list once. True when the notification went out."""
        with self._tools_lock:
            if self._tools_sent is None:
                return False
            now = self._tool_names()
            if now == self._tools_sent:
                return False
            self._tools_sent = now
        self.notify('notifications/tools/list_changed', {})
        self.log('notice', {'event': 'tools list changed', 'tools': len(now)})
        return True

    def _consent_watcher(self):
        while not self._stop.wait(WATCH_S):         # (a look at the consent file's time stamp: cheap)
            self.tools_changed()

    def _tools_list(self) -> dict:
        tools = SV.listing(SV.profile(), SV.CN.consent())
        with self._tools_lock:
            self._tools_sent = tuple(t['name'] for t in tools)
            if self._consent_watch is None or not self._consent_watch.is_alive():
                self._consent_watch = threading.Thread(target=self._consent_watcher, daemon=True)
                self._consent_watch.start()
        return {'tools': tools}

    def _heartbeat(self, token, name, done, t0):
        n = 0
        while not done.wait(PROGRESS_S):
            n += 1
            el = time.time() - t0
            self.notify('notifications/progress', {'progressToken': token, 'progress': round(el, 1),
                                                   'message': f'{name}: running for {el:.0f} s'})

    def _threaded(self, mid, fn, progress=None, label=''):
        ev = threading.Event()
        self.inflight[mid] = ev

        def run():
            done = threading.Event()
            if progress is not None:
                threading.Thread(target=self._heartbeat, args=(progress, label, done, time.time()),
                                 daemon=True).start()
            try:
                result = fn(ev)
                reply = {'jsonrpc': '2.0', 'id': mid, 'result': result}
            except CT.NotFound as e:
                reply = {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32002, 'message': str(e)}}
            except (ValueError, TypeError) as e:
                reply = {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': str(e)}}
            except Exception as e:                 # noqa: BLE001 — the server keeps running
                traceback.print_exc(file=sys.stderr)
                reply = {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32603, 'message': f'{type(e).__name__}: {e}'}}
            finally:
                done.set()
                self.inflight.pop(mid, None)
            if not ev.is_set():                    # a cancelled request gets no answer
                self.send(reply)
        th = threading.Thread(target=run, daemon=True)
        self.threads.append(th)
        self.threads = [t for t in self.threads if t.is_alive() or t is th]
        th.start()

    # ---------------------------------------------------------------- resources
    def _read(self, uri, cancel):
        kind, *rest = CT.resolve(uri)
        if kind == 'doc':
            return {'contents': CT.doc_contents(uri, rest[0])}
        if kind == 'job':
            job = self.jobs.get(rest[0])
            if job is None:
                raise CT.NotFound(f'no job {rest[0]!r}')
            r = job_result(job)
            return {'contents': CT.contents_from_result(uri, r)}
        name, args = rest
        res = self._run_tool(name, args, cancel)
        if res.get('isError'):
            body = next((c.get('text', '') for c in res.get('content', []) if c.get('type') == 'text'), '')
            raise CT.NotFound(f'{uri}: {body[:400]}')
        return {'contents': CT.contents_from_result(uri, res)}

    def _subscribe(self, uri, on):
        CT.resolve(uri)                            # NotFound for an unknown URI
        with self._subs_lock:
            (self.subs.add if on else self.subs.discard)(uri)
            if self.subs and (self._watch is None or not self._watch.is_alive()):
                self._watch = threading.Thread(target=self._watcher, daemon=True)
                self._watch.start()
        return {}

    def _watcher(self):
        last = self.router.revision()
        while not self._stop.wait(WATCH_S):
            with self._subs_lock:
                subs = [u for u in self.subs if not u.startswith(('vantage://docs/', 'vantage://job/',
                                                                  'vantage://camera-library',
                                                                  'vantage://validation-checks',
                                                                  'vantage://export-formats',
                                                                  'vantage://batch-options'))]
                if not self.subs:
                    return
            now = self.router.revision()
            if now != last and now is not None:
                last = now
                for u in subs:
                    self.notify('notifications/resources/updated', {'uri': u})

    # ---------------------------------------------------------------- the protocol
    def handle(self, msg):
        if not isinstance(msg, dict) or msg.get('jsonrpc') != '2.0':
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'invalid request'}}
        mid, method, params = msg.get('id'), msg.get('method'), msg.get('params') or {}
        if 'method' not in msg:                   # a response to something we sent (we send no requests): ignore
            return None
        if not isinstance(params, dict) or isinstance(mid, (dict, list)):
            # by-position params (a list) or an id that is not a string or number: nothing here reads them, and
            # reading them as an object took the whole server down
            if mid is None or isinstance(mid, (dict, list)):
                return None if mid is None else {'jsonrpc': '2.0', 'id': None,
                                                 'error': {'code': -32600, 'message': 'invalid request: the id must '
                                                                                      'be a string or a number'}}
            return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': 'params: an object'}}
        if mid is None:                           # a notification: nothing to answer
            if method == 'notifications/cancelled':
                rid = params.get('requestId')
                ev = self.inflight.get(rid) if isinstance(rid, (str, int, float)) else None
                if ev is not None:
                    ev.set()
            return None
        meta = params.get('_meta') or {}
        token = meta.get('progressToken') if isinstance(meta, dict) else None
        try:
            if method == 'initialize':
                want = params.get('protocolVersion')
                self.client = params.get('capabilities') or {}
                result = {'protocolVersion': want if want in VERSIONS else VERSIONS[0],
                          'capabilities': {'tools': {'listChanged': True},      # (the consent can change: below)
                                           'resources': {'subscribe': True, 'listChanged': False},
                                           'prompts': {'listChanged': False},
                                           'completions': {}, 'logging': {}},
                          'serverInfo': {'name': 'vantage', 'title': 'Vantage', 'version': __version__,
                                         'websiteUrl': 'https://sherin-sef-ai.github.io/Vantage/'},
                          'instructions': SV.PROTOCOL_NOTE + INSTRUCTIONS}
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = self._tools_list()
            elif method == 'tools/call':
                name, args = params.get('name', ''), params.get('arguments') or {}
                if not isinstance(name, str):
                    raise ValueError('name: the tool\'s name, a string')
                self._threaded(mid, lambda ev: self._run_tool(name, args, ev), token, name)
                return None
            elif method == 'resources/list':
                result = {'resources': CT.resource_list()}
            elif method == 'resources/templates/list':
                result = {'resourceTemplates': CT.TEMPLATES}
            elif method == 'resources/read':
                uri = str(params.get('uri', ''))
                self._threaded(mid, lambda ev: self._read(uri, ev), token, uri)
                return None
            elif method in ('resources/subscribe', 'resources/unsubscribe'):
                result = self._subscribe(str(params.get('uri', '')), method.endswith('/subscribe'))
            elif method == 'prompts/list':
                result = {'prompts': CT.PROMPTS}
            elif method == 'prompts/get':
                result = CT.prompt_messages(params.get('name', ''), params.get('arguments') or {},
                                            hidden=SV.folded() if SV.profile() == 'compact' else ())
            elif method == 'completion/complete':
                ref, arg = params.get('ref') or {}, params.get('argument') or {}
                self._threaded(mid, lambda ev: {'completion': self._complete(ref, arg)})
                return None
            elif method == 'logging/setLevel':
                lv = params.get('level')
                if lv not in LEVELS:
                    return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602,
                                                                   'message': f'level: one of {", ".join(LEVELS)}'}}
                self.level = lv
                result = {}
            else:
                return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': f'no method {method}'}}
        except CT.NotFound as e:
            return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32002, 'message': str(e)}}
        except ValueError as e:
            return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': str(e)}}
        except Exception as e:                    # noqa: BLE001 — the server keeps running
            traceback.print_exc(file=sys.stderr)
            return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32603, 'message': f'{type(e).__name__}: {e}'}}
        return {'jsonrpc': '2.0', 'id': mid, 'result': result}

    def _complete(self, ref, arg):
        every = CT.complete_all(ref, arg, self.router.lookup)
        vals = every[:CT.COMPLETE_MAX]             # the protocol carries at most 100: say how many there are
        return {'values': vals, 'total': len(every), 'hasMore': len(every) > len(vals)}

    def serve(self, inp):
        for raw in inp:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.send({'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'parse error'}})
                continue
            for m in (msg if isinstance(msg, list) else [msg]):
                try:
                    reply = self.handle(m)
                except Exception as e:             # noqa: BLE001 — one bad message never ends the server
                    traceback.print_exc(file=sys.stderr)
                    reply = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32603,
                                                                     'message': f'{type(e).__name__}: {e}'}}
                if reply is not None:
                    self.send(reply)
        for th in list(self.threads):              # the input ended: answer what is still running first
            th.join()
        self._stop.set()


INSTRUCTIONS = (' Long work (run_batch, design_rig, optimise_rig, run_validation …) can run in the background: '
                'start_job, then get_job. Resources give the project by URI (vantage://overview, vantage://camera/F, '
                'vantage://study/power_budget …) and can be subscribed to; prompts give the common workflows. '
                'CARLA runs, downloads and the automation command never start from here: a plan the user approves '
                'in the window runs them (propose_plan). A list longer than a page comes with total and '
                'next_cursor: pass next_cursor as cursor for the next page; a result that was cut names the '
                'read_more cursor that returns all of it. A tool the user has not allowed answers with how they '
                'allow it: do not try another way around it.')


def _consent_args(ap, args):
    """The consent and profile flags: checked, then put into this process's environment (one place to read them:
    consent.from_env, service.profile). --save-consent and --show-consent do their work and give the exit code;
    None otherwise (the server starts)."""
    CN = SV.CN
    allow = None if args.allow is None else [g.strip() for g in args.allow.split(',') if g.strip()]
    deny = None if args.deny is None else [g.strip() for g in args.deny.split(',') if g.strip()]
    bad = [g for g in allow or [] if g not in CN.GROUPS]
    if bad:
        ap.error(f'--allow: {", ".join(bad)} is not a group (groups: {", ".join(CN.GROUPS)})')
    bad = [x for x in deny or [] if x not in CN.GROUPS and x not in SV.BY_NAME]
    if bad:
        ap.error(f'--deny: {", ".join(bad)} is neither a tool nor a group (groups: {", ".join(CN.GROUPS)})')
    if args.save_consent:
        c = CN.set_consent(read_only=bool(args.read_only), allow=allow, deny=deny or [])
        print(f'stored in {CN.path()}: {CN.describe(c)}')
        return 0
    if args.read_only:
        os.environ[CN.ENV_READONLY] = '1'
    if allow is not None:
        os.environ[CN.ENV_ALLOW] = ','.join(allow) or 'none'
    if deny is not None:
        os.environ[CN.ENV_DENY] = ','.join(deny)
    if args.tools:
        os.environ[SV.ENV_TOOLS] = args.tools
    if args.show_consent:
        c = CN.consent()
        tools = SV.listed(SV.profile(), c)
        doc = {'stored': CN.stored().to_dict(), 'this_start': CN.from_env().to_dict(), 'in_force': c.to_dict(),
               'summary': CN.describe(c), 'profile': SV.profile(), 'tools_listed': len(tools),
               'tools_callable': sum(1 for t in SV.TOOLS if SV.refusal(t.name, None, c) is None),
               'tools_in_all': len(SV.TOOLS),
               'groups': {g: sorted(t.name for t in SV.TOOLS if SV.group(t.name) == g) for g in CN.GROUPS}}
        print(json.dumps(doc, indent=1, ensure_ascii=False))
        return 0
    return None


def _painting_app():
    """The Qt application a project file worked on here needs, made once on the main thread (Qt's rule; the tools run
    on worker threads): the PDF documents and the figures of the exports are painted with Qt, as in batch mode, which
    makes the same application with the same fonts. Its platform is offscreen whatever the environment says: the
    server never opens a window or talks to a display. None when PyQt6 is not installed."""
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        return None
    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0] if sys.argv else 'vantage', '-platform', 'offscreen'])
    try:
        from ..ui.theme import load_fonts
        load_fonts()
    except Exception:                               # noqa: BLE001 — the default fonts then; the exports still work
        pass
    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='vantage --mcp', description='Vantage MCP server (stdio)')
    ap.add_argument('--mcp', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--mcp-project', '--project', dest='project', help='a .vantage file for when no window is open')
    ap.add_argument('--mcp-mode', '--mode', dest='mode', choices=('auto', 'live', 'file'), default='auto')
    ap.add_argument('--root', action='append', metavar='DIR',
                    help='a folder path arguments may point into (repeatable; default: your home and the temporary '
                         'folder, or VANTAGE_MCP_ROOTS)')
    ap.add_argument('--read-only', action='store_true',
                    help=f'offer and run only tools that read (also {SV.CN.ENV_READONLY}=1)')
    ap.add_argument('--allow', metavar='GROUP[,GROUP]',
                    help=f'the groups of tools a client may use: {", ".join(SV.CN.GROUPS)} (default: all; also '
                         f'{SV.CN.ENV_ALLOW})')
    ap.add_argument('--deny', metavar='TOOL_OR_GROUP[,…]',
                    help=f'tools or groups a client may not use, whatever --allow says (also {SV.CN.ENV_DENY})')
    ap.add_argument('--tools', choices=SV.PROFILES,
                    help=f'which tools are listed: compact (default: plain study readers are read through '
                         f'get_studies) or all (also {SV.ENV_TOOLS}=all); every tool stays callable in both')
    ap.add_argument('--save-consent', action='store_true',
                    help='store --read-only, --allow and --deny as your standing choice (the window holds it for '
                         'every client) and exit; with none of them, clear it')
    ap.add_argument('--show-consent', action='store_true',
                    help='print what a client may use (the stored choice and this command\'s) and exit')
    args, _ = ap.parse_known_args(argv)
    code = _consent_args(ap, args)
    if code is not None:
        return code
    from . import session as SS
    if args.root:                                     # the flag replaces the environment's list (session.mcp_roots)
        os.environ[SS.ROOTS_ENV] = os.pathsep.join(os.path.abspath(os.path.expanduser(r)) for r in args.root)
    if args.project:                                  # the project the user named is theirs to work on, and its folder
        SS.allow_root(os.path.dirname(os.path.abspath(os.path.expanduser(args.project))))
    out = sys.stdout
    sys.stdout = sys.stderr                           # only protocol messages may reach stdout
    try:
        out.reconfigure(encoding='utf-8')
        sys.stdin.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        pass
    # a file (file mode, or auto with no window open) is worked on in this process: its exports paint with Qt
    app = _painting_app() if args.mode != 'live' else None      # noqa: F841  (kept alive while the server runs)
    Server(Router(args.project, args.mode), out).serve(sys.stdin)
    return 0
