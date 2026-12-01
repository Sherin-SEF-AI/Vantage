"""The Assistant's controller: the conversation and the Copilot behind the dock (split out of assistant.py in round
18; assistant.py re-exports AssistantController).

AssistantController owns the chat with the provider (worker thread, streaming, tools and their consent), the
proposals and plans a model makes, the kept conversations and the design log, and starts a PlanRunner for an
approved plan. It is a QObject without widgets: the panel and the cards (assistant.py, assistant_cards.py ...) only
listen to its signals and call it.
"""
from __future__ import annotations

import copy
import json
import math
import threading
import time

from PyQt6.QtCore import QObject, pyqtSignal

from .. import workdir
from ..assistant import agent as A
from ..assistant import client as C
from ..assistant import copilot as CP
from ..assistant import memory as M
from ..assistant import providers as PR
from ..assistant import routing as RT
from ..assistant import secrets as K
from ..assistant import tools as T
from .pages17 import PAGES as _PAGES17
from .pages18 import PAGES as _PAGES18
from .pages19 import PAGES as _PAGES19
from .assistant_text import KIND_WORD, PAGES
from .assistant_runner import PlanRunner


# ============================================================================================ controller
class AssistantController(QObject):
    """Settings, the conversation and its worker thread, the proposals (applied on the UI thread) and the Copilot's
    plans (approved, recorded and run on the UI thread)."""
    event = pyqtSignal(object)          # agent.Event, on the UI thread, for the current conversation only
    changed = pyqtSignal()              # set-up, model or busy state
    reset = pyqtSignal()                # a new conversation started
    proposal_state = pyqtSignal(int)    # a proposal was applied, discarded, undone or measured
    plan_state = pyqtSignal(str)        # a plan was edited, approved, rejected, or one of its steps moved on
    agent_changed = pyqtSignal(bool)
    log_changed = pyqtSignal()          # the design log or a proposed entry changed
    cta = pyqtSignal(object)            # a recommendation was clicked (a card's or a turn's chip): the panel acts on it
    _raw = pyqtSignal(object)           # (thread id, Event) from the worker
    _ui_req = pyqtSignal(object)        # (thread id, request) from a show_in_app call

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.s = ctx.settings
        self.keys = {p: K.load(p) for p in PR.PROVIDERS}
        self.session: A.BaseSession | None = None
        self.busy = False
        self.status = ''
        self.proposals: dict = {}       # id -> {'p': Proposal, 'state': str, 'undo_index': int}
        self.log_proposals: dict = {}   # entry id -> {'entry': dict, 'state': 'pending' | 'accepted' | 'discarded'}
        self.plans: dict = {}           # plan id -> {'plan': the latest copilot.Plan, 'versions': {n: Plan}}
        self.current_plan: CP.Plan | None = None    # the plan on screen a follow-up revises
        self.runner: PlanRunner | None = None
        self.hooks: dict = {}           # stand-ins a study step passes to its module (tests: fake detectors, carla)
        self.last_question = ''
        self._tid = 0
        self._cancel = None
        self._mark = 0
        self._started = 0.0
        self.agent_mode = False
        self.agent_running = False
        self.last_route: RT.Route | None = None
        self._pending_handover = ''
        self._retired = []              # Usage of conversations handed over to the other provider (still counted)
        self._retired_md = []           # ... and their transcripts (Save conversation keeps the whole of it)
        self._said = set()              # fallback notes already shown once
        self.chat_id = None             # this conversation in the chat history (assistant/chats.py)
        self.chat_title = ''
        self.chat_started = 0.0
        self._resume = None             # (transcript, provider) of a past conversation the next one continues
        self.recommender = None
        self._raw.connect(self._on_raw)
        self._ui_req.connect(self._do_ui)
        ctx.store.project_replaced.connect(self.new_chat)

    # ---------------------------------------------------------------- settings
    @property
    def provider(self) -> str:
        v = str(self.s.value('assistant/provider', PR.GROQ) or PR.GROQ)
        return v if v in PR.PROVIDERS else PR.GROQ

    @property
    def key(self) -> str | None:
        return self.keys.get(self.provider, (None, None))[0]

    @property
    def key_source(self) -> str | None:
        return self.keys.get(self.provider, (None, None))[1]

    @property
    def enabled(self) -> bool:
        return self.s.value('assistant/enabled', False, type=bool)

    @property
    def available(self) -> bool:
        """The provider can be used here (Claude needs the anthropic SDK)."""
        return self.provider != PR.CLAUDE or PR.claude_available()

    @property
    def ready(self) -> bool:
        if self.auto:
            return self.enabled and any(RT.usable(self._keys(), PR.claude_available()).values())
        return self.enabled and bool(self.key) and self.available

    # ---------------------------------------------------------------- automatic model choice
    def _keys(self) -> dict:
        return {p: self.keys.get(p, (None, None))[0] for p in PR.PROVIDERS}

    @property
    def auto(self) -> bool:
        """Automatic model choice (Preferences ▸ Assistant): off for existing users unless they turn it on; a new
        installation starts with it on when both keys exist."""
        if self.s.contains('assistant/auto'):
            return self.s.value('assistant/auto', False, type=bool)
        fresh = not self.s.contains('assistant/provider')
        return RT.default_auto(fresh, self._keys())

    def route_for(self, text: str, agent: bool | None = None, force: RT.Route | None = None) -> RT.Route | None:
        """Who answers this request: the forced route (a "re-ask with …" chip), the automatic choice, or the provider
        and model chosen in Preferences."""
        if force is not None:
            return force
        agent = self.agent_mode if agent is None else agent
        planning = CP.is_plan_request(text) or (self.current_plan is not None and self.current_plan.status == 'draft')
        if self.auto:
            return RT.route(text, agent, planning, self._keys(), PR.claude_available())
        tier, reason = RT.classify(text, agent, planning)
        note = 'Pictures need Claude: on Groq the assistant answers from the figures alone.' \
            if reason == 'image' and self.provider == PR.GROQ else ''
        return RT.Route(self.provider, self.model, tier, 'manual', note=note)

    def alternative(self, r: RT.Route | None) -> RT.Route | None:
        if r is None or not self.auto and r.reason != 'reask':
            return None
        return RT.alternative(r, self._keys(), PR.claude_available())

    @property
    def model(self) -> str:
        if self.provider == PR.CLAUDE:
            m = str(self.s.value('assistant/claude_model', PR.CLAUDE_DEFAULT) or PR.CLAUDE_DEFAULT)
            return m if m in PR.CLAUDE_MODELS else PR.CLAUDE_DEFAULT
        return str(self.s.value('assistant/model', C.DEFAULT_MODEL) or C.DEFAULT_MODEL)

    @property
    def effort(self) -> str:
        return str(self.s.value('assistant/effort', 'medium') or 'medium')

    @property
    def show_reasoning(self) -> bool:
        return self.s.value('assistant/show_reasoning', True, type=bool)

    @property
    def fallbacks(self) -> bool:
        return self.s.value('assistant/claude_fallbacks', True, type=bool)

    @property
    def daily_cap(self) -> int:
        try:
            return max(0, int(self.s.value('assistant/daily_cap', 0) or 0))
        except (TypeError, ValueError):
            return 0

    def groq_prices(self) -> dict | None:
        try:
            i = float(self.s.value('assistant/groq_price_in', 0) or 0)
            o = float(self.s.value('assistant/groq_price_out', 0) or 0)
        except (TypeError, ValueError):
            return None
        return {'input': i, 'output': o} if i > 0 and o > 0 else None

    def info(self, model=None):
        return PR.model_info(self.provider, model or self.model)

    def models(self) -> list:
        if self.provider == PR.CLAUDE:
            return list(PR.CLAUDE_MODELS)
        v = self.s.value('assistant/models', [])
        ids = [v] if isinstance(v, str) else list(v or [])
        ids = [i for i in ids if i]
        if not ids:
            ids = [m for m in C.KNOWN]
        if self.model not in ids:
            ids.insert(0, self.model)
        return sorted(dict.fromkeys(ids), key=lambda i: (C.model_info(i).rank, i))

    def set_option(self, **kw):
        for k, v in kw.items():
            if k == 'model' and self.provider == PR.CLAUDE:
                k = 'claude_model'
            self.s.setValue(f'assistant/{k}', v)
        if self.session is not None and not self.auto:
            if self.session.provider != self.provider:
                self.new_chat()
            else:
                self.session.settings = self._settings()
        self.changed.emit()

    def reload(self):
        """After Preferences: re-read the keys, the provider and the model (another provider: a new conversation)."""
        self.keys = {p: K.load(p) for p in PR.PROVIDERS}
        if self.session is not None:
            prov = self.session.provider
            if self.session.provider != self.provider and not self.auto:
                self.new_chat()
            elif prov == PR.GROQ:
                self.session.client = C.Client(self.keys.get(prov, (None, None))[0] or '')
                if not self.auto:
                    self.session.settings = self._settings()
            else:
                self.session = None          # a new client with the new key; the history stays with the old one
        self.changed.emit()

    def _settings(self, agent=False, planning=False, model=None) -> A.Settings:
        return A.Settings(model or self.model, self.effort, self.show_reasoning, agent=agent, planning=planning,
                          fallbacks=self.fallbacks)

    def set_agent(self, on: bool):
        if on != self.agent_mode:
            self.agent_mode = bool(on)
            self.agent_changed.emit(self.agent_mode)

    # ---------------------------------------------------------------- consent and the daily cap
    def consented(self, provider=None) -> bool:
        return self.s.value(f'assistant/consent_{provider or self.provider}', False, type=bool)

    def give_consent(self, provider=None):
        self.s.setValue(f'assistant/consent_{provider or self.provider}', True)
        self.changed.emit()

    def tokens_today(self, provider=None) -> int:
        day = time.strftime('%Y-%m-%d')
        if str(self.s.value('assistant/day', '')) != day:
            return 0
        if provider is None:
            return sum(self.tokens_today(p) for p in PR.PROVIDERS)
        try:
            return int(self.s.value(f'assistant/day_tokens_{provider}', 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _count_tokens(self, provider, n):
        day = time.strftime('%Y-%m-%d')
        if str(self.s.value('assistant/day', '')) != day:
            self.s.setValue('assistant/day', day)
            for p in PR.PROVIDERS:
                self.s.setValue(f'assistant/day_tokens_{p}', 0)
        self.s.setValue(f'assistant/day_tokens_{provider}', self.tokens_today(provider) + int(n))

    def blocked(self, provider=None) -> str:
        """Why a question cannot be sent now ('' when it can): consent not given (to the provider that would answer
        it), the daily cap reached."""
        if not self.consented(provider):
            return 'consent'
        cap = self.daily_cap
        if cap and self.tokens_today() >= cap:
            return 'cap'
        return ''

    # ---------------------------------------------------------------- project brief (saved with the project)
    def brief(self) -> str:
        return str((self.ctx.store.project.analysis.assistant or {}).get('brief', ''))

    def set_brief(self, text: str):
        text = text.strip()
        if text == self.brief():
            return

        def fn(p):
            p.analysis.assistant = dict(p.analysis.assistant or {}, brief=text)
        self.ctx.store.edit('analysis', fn, 'Assistant · project brief')
        self.changed.emit()

    # ---------------------------------------------------------------- conversation
    def ask(self, text: str, agent: bool | None = None, force: RT.Route | None = None) -> bool:
        """Send one request. The route (automatic, forced or the Preferences choice) picks the provider and model;
        consent and the daily cap are checked for that provider. A request for the other provider than the
        conversation's starts a new conversation with a hand-over summary (the two history formats never mix)."""
        text = text.strip()
        if not text or self.busy or not self.ready:
            return False
        agent = self.agent_mode if agent is None else agent
        r = self.route_for(text, agent, force)
        if r is None or self.blocked(r.provider):
            return False
        planning = CP.is_plan_request(text) or self.current_plan is not None and self.current_plan.status == 'draft'
        key = self.keys.get(r.provider, (None, None))[0]
        old = self.session
        if self.chat_id is None:
            from ..assistant import chats as CH
            self.chat_id, self.chat_started = CH.new_id(), time.time()
            self.chat_title = self.chat_title or CH.title_of(text)
        if old is None or old.provider != r.provider:
            try:
                new = A.new_session(r.provider, key, self._settings(agent, planning, r.model))
            except C.ApiError as e:
                self._fail_now(e)
                return False
            if old is None and self._resume is not None:       # continuing a past conversation (Chat history)
                md, prov = self._resume
                new.handover = RT.handover_text(md, prov or r.provider)
                self._resume = None
            if old is not None:
                md = old.transcript_markdown()
                if md.strip():
                    new.handover = RT.handover_text(md, old.provider)
                    self._retired_md.append(md)
                self._retired.append(old.usage)
            self.session = new
        self.session.settings = self._settings(agent, planning, r.model)
        announce = bool(r.fallback) and r.fallback not in self._said
        self._said.add(r.fallback)
        self.last_route = r
        self._pending_handover = self.session.handover
        self.event.emit(A.Event('route', {**r.to_dict(), 'announce': announce, 'auto': self.auto,
                                          'handover': bool(self.session.handover)}))
        self.agent_running = agent
        tc = self._context()
        tc.provider, tc.model = r.provider, r.model
        tc.agent = agent
        tc.request = text
        tid_next = self._tid + 1
        tc.on_ui = lambda req: self._post_ui(tid_next, req)
        self.last_question = text
        self._mark = len(self.session.messages)
        self._cancel = threading.Event()
        self._tid += 1
        tid, session, cancel = self._tid, self.session, self._cancel
        self.busy, self.status, self._started = True, '', time.perf_counter()
        self._tokens0 = session.usage.tokens
        self.changed.emit()

        def work():
            session.run_turn(text, tc, lambda ev: self._post(tid, ev), cancel)
        threading.Thread(target=work, daemon=True, name='assistant').start()
        return True

    def _fail_now(self, e):
        self.event.emit(A.Event('error', {'kind': e.kind, 'message': e.message}))
        self.event.emit(A.Event('done', {'ok': False}))

    def _post(self, tid, ev):
        try:
            self._raw.emit((tid, ev))
        except RuntimeError:            # the window closed while the model was answering
            pass

    def _post_ui(self, tid, req):
        try:
            self._ui_req.emit((tid, req))
        except RuntimeError:
            pass

    def _do_ui(self, item):
        """A show_in_app request, on the UI thread. Never changes the design."""
        tid, req = item
        w = self.ctx.window
        if tid != self._tid or w is None:
            return
        st, a = self.ctx.store, req.get('action')
        try:
            if a in ('frame_point', 'frame_all', 'heatmap', 'select_cameras') and w.page_name() not in ('viewports',):
                w.set_page('viewports')
            if a == 'select_cameras':
                uids = [c.uid for c in st.project.variant.cameras if c.tag in req.get('cameras', [])]
                if uids:
                    st.select_cams(uids)
                    w.frame_selection()
            elif a == 'frame_point':
                w.frame_point((req['x'], req['y']))
            elif a == 'frame_all':
                w.frame_all()
            elif a == 'heatmap':
                w.set_heatmap(req['heatmap'])
            elif a == 'overlay':
                from .context import OVERLAYS
                if req.get('overlay') in {k for k, *_ in OVERLAYS}:
                    self.ctx.set_overlay(req['overlay'], bool(req.get('on', True)))
            elif a == 'open_page':
                if req.get('page') in w.PAGE_DOCKS:
                    w.set_page(req['page'])
            elif a == 'propose_requirements':
                w.set_page('requirements')
                w.page('requirements').show_proposals(req.get('items', []))
        except Exception as e:          # showing something must never break the conversation
            print('assistant show_in_app failed:', e)

    def _on_raw(self, item):
        tid, ev = item
        if tid != self._tid:
            return                      # from a stopped or replaced conversation
        if ev.kind == 'proposal':
            p = ev.data['proposal']
            self.proposals[p.id] = {'p': p, 'state': 'pending', 'undo_index': -1}
        elif ev.kind == 'copilot':
            self._add_plan(ev.data['plan'])
        elif ev.kind == 'log_proposal':
            self.log_proposals[ev.data['entry']['id']] = {'entry': ev.data['entry'], 'state': 'pending'}
        elif ev.kind == 'status':
            self.status = ev.data['text']
        elif ev.kind == 'done':
            self.busy, self.status = False, ''
            self.save_chat()
            ev.data['seconds'] = time.perf_counter() - self._started
            if self.session is not None:
                self._count_tokens(self.session.provider, max(0, self.session.usage.tokens -
                                                              getattr(self, '_tokens0', 0)))
        self.event.emit(ev)
        if ev.kind == 'done':
            self.changed.emit()

    def stop(self):
        """Stop at once: the conversation continues from before this question (the old thread winds down alone)."""
        if not self.busy:
            return
        self._cancel.set()
        old = self.session
        try:
            fresh = A.new_session(old.provider, self.keys.get(old.provider, (None, None))[0],
                                  self._settings(model=old.settings.model))
        except C.ApiError:
            fresh = None
        if fresh is not None:
            fresh.messages = list(old.messages[:self._mark])
            fresh.usage = old.usage
            fresh.handover = self._pending_handover or old.handover     # the stopped question carried it
        self.session = fresh
        self._tid += 1
        self.busy, self.status = False, ''
        self.event.emit(A.Event('done', {'ok': False, 'stopped': True, 'usage': old.usage,
                                         'seconds': time.perf_counter() - self._started}))
        self.changed.emit()

    # ---------------------------------------------------------------- chat history
    def save_chat(self):
        """Keep this conversation in the chat history (after every answer); never fails the conversation."""
        if self.chat_id is None:
            return None
        try:
            from ..assistant import chats as CH
            p = self.ctx.store.project
            return CH.save(self.chat_id, title=self.chat_title, markdown=self.transcript(), project=p.name,
                           project_path=p.path, provider=self.provider, model=self.model, started=self.chat_started)
        except (OSError, ValueError) as e:
            print('assistant: the chat history could not be saved:', e)
            return None

    def continue_chat(self, cid) -> dict | None:
        """Start a new conversation that carries a past one as a hand-over summary (the next question sends it)."""
        from ..assistant import chats as CH
        rec = CH.load(cid)
        if rec is None:
            return None
        self.new_chat()
        self._resume = (rec.get('markdown', ''), rec.get('provider', ''))
        self.chat_title = f'↪ {rec.get("title", "")}'[:CH.TITLE_MAX]
        return rec

    def new_chat(self, *_):
        if self.chat_id is not None and not self.busy:
            self.save_chat()
        self.chat_id, self.chat_title, self._resume = None, '', None
        if self.busy:
            self._cancel.set()
            self._tid += 1
            self.busy = False
        self.session = None
        self._retired = []
        self._retired_md = []
        self.last_route = None
        self.proposals.clear()
        self.log_proposals.clear()
        self.plans.clear()
        self.current_plan = None
        self.last_question = ''
        self.reset.emit()
        self.changed.emit()

    def transcript(self) -> str:
        cur = self.session.transcript_markdown() if self.session is not None else ''
        return '\n'.join([t for t in self._retired_md if t.strip()] + ([cur] if cur.strip() else []))

    def usage(self):
        return self.session.usage if self.session is not None else None

    def usages(self) -> dict:
        """provider -> Usage of this conversation, the parts handed over to the other provider included."""
        out = {}
        for u in self._retired + ([self.session.usage] if self.session is not None else []):
            if u is None or not u.requests:
                continue
            m = out.get(u.provider)
            if m is None:
                m = out[u.provider] = PR.Usage(provider=u.provider, model=u.model)
            for f in ('prompt', 'completion', 'reasoning', 'cache_read', 'cache_write', 'requests'):
                setattr(m, f, getattr(m, f) + getattr(u, f))
            m.seconds += u.seconds
            for k, row in u.by_model.items():
                cur = m.by_model.setdefault(k, [0, 0, 0, 0])
                for i in range(4):
                    cur[i] += row[i]
        return out

    def usage_line(self) -> str:
        us = self.usages()
        if not us:
            return ''
        if len(us) == 1:
            return next(iter(us.values())).line(self.groq_prices())
        return ' · '.join(f'{PR.LABEL[p]}: {u.line(self.groq_prices())}' for p, u in us.items())

    def last_sent(self) -> str:
        """The last request's payload as it was sent, masked (keys are never in it; machine paths shown as ~)."""
        s = self.session
        if s is None or s.last_payload is None:
            return ''
        return A.mask(json.dumps(s.last_payload, indent=1, ensure_ascii=False, default=str))

    def _context(self) -> T.ToolContext:
        ctx, st, an = self.ctx, self.ctx.store, self.ctx.analysis
        w = ctx.window
        page = w.page_name() if w is not None and hasattr(w, 'page_name') else ''
        so = getattr(ctx, 'stitched', None)
        vol = getattr(ctx, 'volume', None)
        return T.ToolContext(st.project.snapshot(), an.result, an.engine.share(), list(an.issues), dict(an.mounts),
                             an.worst, getattr(so, 'result', None), getattr(so, 'advice', None),
                             getattr(vol, 'result', None), self._guidelines(), [c.tag for c in st.selected_cams()],
                             PAGES.get(page, page), st.revision, brief=self.brief(), rig_health=self._rig_health(),
                             drive_log=self._drive_log(), asbuilt=self._asbuilt(), experiment=self._experiment(),
                             detection=self._page_summary('detection'), campaign=self._page_summary('campaign'),
                             critical_carla=self._page_summary('critical_carla'), carla_live=self._carla_live(),
                             splat=self._page_summary('splat'), online_calib=self._page_summary('online_calib'),
                             working_dir=workdir.get(self.ctx.settings), plan=self.current_plan,
                             provider=self.provider, model=self.model, studies=self._studies(),
                             page_context=self._page_context(page))

    def _page_context(self, page) -> dict | None:
        """The open page for the model (assistant/page_guide.py): what it is for, what it needs, its state and the
        actions the panel recommends there (titles and kinds only). No paths, no keys; None without a page."""
        if not page:
            return None
        from ..assistant import page_guide as PG
        try:
            pc = PG.page_state(page, self.ctx.store.project, self.ctx.window)
        except Exception:                                    # noqa: BLE001 — a question never fails on the page
            return None
        pc.pop('ms', None)
        panel = getattr(self.ctx.window, 'assistant_panel', None)
        rc = getattr(panel, 'recommender', None)
        recs = [r for r in (getattr(rc, 'recs', None) or []) if ('page', page) in {tuple(a) for a in r.about}]
        pc['recommended'] = [{'title': r.title, 'kind': r.kind, 'why': r.why} for r in recs[:6]]
        return pc

    def _rig_health(self):
        w = self.ctx.window
        rig = getattr(w, '_page_widgets', {}).get('rig') if w is not None else None
        return rig.health() if rig is not None else None

    def _drive_log(self):
        w = self.ctx.window
        pg = getattr(w, '_page_widgets', {}).get('drivelog') if w is not None else None
        return pg.summary() if pg is not None else None

    def _asbuilt(self):
        w = self.ctx.window
        pg = getattr(w, '_page_widgets', {}).get('asbuilt') if w is not None else None
        return pg.summary() if pg is not None else None

    def _experiment(self):
        w = self.ctx.window
        pg = getattr(w, '_page_widgets', {}).get('experiments') if w is not None else None
        return pg.summary() if pg is not None else None

    def _page_summary(self, name):
        """A page's last result in brief (its summary(): no paths), or None when the page was never opened."""
        w = self.ctx.window
        pg = getattr(w, '_page_widgets', {}).get(name) if w is not None else None
        return pg.summary() if pg is not None and hasattr(pg, 'summary') else None

    # the round-14 pages: page name -> (attribute of its last result, core module whose summary() reads it)
    _STUDY_PAGES = {'rig_perception': ('result', 'rig_perception'), 'foundation': ('result', 'foundation_range'),
                    'robust_perception': ('result', 'robust_perception'), 'risk_coverage': ('result', 'risk_coverage'),
                    'designer': ('res', 'rig_designer'), 'perf_model': ('result', 'perf_model'),
                    'fleet_twin': ('result', 'fleet_twin'), 'redrive': ('rd_result', 'redrive'),
                    **{p['key']: (p.get('result', 'result'), p['core']) for p in _PAGES17 + _PAGES18 + _PAGES19
                       if p.get('core')}}

    def _studies(self) -> dict:
        """The round-14 pages' last results in brief (their module's summary(): no paths), for the assistant's
        study tools; a page never opened or never run is left out."""
        import importlib
        w = self.ctx.window
        pages = getattr(w, '_page_widgets', {}) if w is not None else {}
        out = {}
        for name, (attr, mod) in self._STUDY_PAGES.items():
            pg = pages.get('splat' if name == 'redrive' else name)
            res = getattr(pg, attr, None) if pg is not None else None
            if res is None:
                continue
            try:
                out[name] = importlib.import_module(f'vantage.core.{mod}').summary(res)
            except Exception:                           # noqa: BLE001 — a page's result never breaks a question
                continue
        return out

    def _carla_live(self):
        w = self.ctx.window
        pg = getattr(w, '_page_widgets', {}).get('sim') if w is not None else None
        live = getattr(pg, 'live', None)
        return live.summary() if live is not None else None

    def _guidelines(self):
        try:
            from . import guides
            if not guides.enabled(self.ctx):
                return {'shown': False, 'note': 'turned off (View ▸ Overlays ▸ Parking guidelines, Alt+G)'}
            gc = guides.controller(self.ctx)
            gs = gc.ground()
            return {'shown': True, 'direction': gs.direction, 'road_wheel_angle_deg': round(gs.angle_deg, 1),
                    'turn_radius_m': round(gs.radius, 2) if math.isfinite(gs.radius) else None,
                    'path_m': gs.settings.path_m,
                    'obstacles_in_swept_path': [{'name': ob.name, 'touched_after_m': round(s, 2)} for ob, s in gs.hits]}
        except Exception:
            return None

    # ---------------------------------------------------------------- proposals
    def check(self, pid) -> str:
        """'' when the proposal can be applied as proposed, else why not ('missing', 'locked', 'stale')."""
        e = self.proposals.get(pid)
        if e is None:
            return 'missing'
        p = self.ctx.store.project
        prop = e['p']
        if prop.variant_uid and prop.variant_uid != p.active_uid and (prop.targets or prop.seams):
            return 'missing'
        for k, v in prop.seams_before.items():
            if k in p.variant.seams and abs(p.variant.seams[k] - v) > 1e-6:
                return 'stale'
        for k, v in prop.settings_before.items():
            if abs(float(T.SETTINGS[k][2](p)) - float(v)) > 1e-9:
                return 'stale'
        adds = [u for u, props in prop.targets.items() if '__add__' in props and p.variant.cam(u) is None]
        if adds and len(p.variant.cameras) + len(adds) > p.max_cameras():
            return 'full'
        for uid, props in e['p'].before.items():
            c = p.variant.cam(uid)
            if c is None:
                return 'missing'
            if c.locked:
                return 'locked'
            for k, v in props.items():
                now = getattr(c, k)
                if (now != v) if isinstance(v, (str, bool)) else abs(float(now) - float(v)) > 1e-9:
                    return 'stale'
        return ''

    def apply(self, pid, force=False, as_variant=False) -> str:
        why = self.check(pid)
        if why in ('missing', 'locked', 'full') or (why == 'stale' and not force):
            return why
        e = self.proposals[pid]
        prop = e['p']
        st = self.ctx.store
        if as_variant:
            if prop.settings:
                return 'settings'
            self._apply_as_variant(prop)
        else:
            def fn(p):
                from ..core.project import Camera
                for uid, props in prop.targets.items():
                    if '__add__' in props:          # a new camera (add_camera_options)
                        if p.variant.cam(uid) is None:
                            p.variant.cameras.append(Camera.from_dict(props['__add__']))
                        continue
                    c = p.variant.cam(uid)
                    if c is not None:
                        for k, v in props.items():
                            setattr(c, k, v)
                for k, ang in prop.seams.items():
                    if ang is None:                 # back to the automatic placement
                        p.variant.seams.pop(k, None)
                    else:
                        p.variant.seams[k] = ang
                for k, v in prop.settings.items():
                    T.SETTINGS[k][3](p, v)
            keys = (['variant'] if prop.targets or prop.seams else []) + \
                   (['analysis'] if {'min_density', 'target_density'} & set(prop.settings) else []) + \
                   (['roi'] if 'roi_distance' in prop.settings else [])
            st.edit(keys, fn, f'Assistant · {prop.title}')
        e['state'], e['undo_index'], e['as_variant'] = 'applied', st.undo.index(), as_variant
        e.pop('measured', None)
        self.proposal_state.emit(pid)
        self._measure(pid)
        return ''

    def _apply_as_variant(self, prop):
        from ..core.project import Variant, new_uid
        st = self.ctx.store
        cur = st.project.variant

        def fn(p):
            from ..core.project import Camera
            v = Variant.from_dict(cur.to_dict())
            v.uid = new_uid()
            v.name = f'{cur.name} · {prop.title}'[:64]
            for uid, props in prop.targets.items():     # new cameras go in with their own (remapped) uids
                if '__add__' in props and v.cam(uid) is None:
                    v.cameras.append(Camera.from_dict(props['__add__']))
            remap = {}
            for c in v.cameras:
                remap[c.uid] = new_uid()
                c.uid = remap[c.uid]
            for c in v.cameras:
                c.link_uid = remap.get(c.link_uid, '')
            rk = lambda k: '|'.join(remap.get(u, u) for u in k.split('|'))
            v.seams = {rk(k): a for k, a in cur.seams.items()}
            for uid, props in prop.targets.items():
                c = v.cam(remap.get(uid, ''))
                if c is not None and '__add__' not in props:
                    for k, val in props.items():
                        setattr(c, k, val)
            for k, ang in prop.seams.items():
                if ang is None:
                    v.seams.pop(rk(k), None)
                else:
                    v.seams[rk(k)] = ang
            p.variants.append(v)
            p.active_uid = v.uid
        st.edit('variants', fn, f'Assistant · new variant: {prop.title}')
        w = self.ctx.window
        if w is not None and hasattr(w, '_fill_variant_combo'):
            w._fill_variant_combo()

    def _measure(self, pid):
        """After applying: the next analysis result, next to what was predicted."""
        an = self.ctx.analysis

        def done(res, pid=pid):
            try:
                an.finished.disconnect(done)
            except TypeError:
                pass
            e = self.proposals.get(pid)
            if e is None or res is None or e['state'] != 'applied':
                return
            e['measured'] = {k: float(res.metrics.get(k, 0.0)) for k in ('blind_m2', 'covered_pct', 'multi_pct',
                                                                        'min_density', 'min_ok_pct', 'in_focus_pct')}
            self.proposal_state.emit(pid)
        an.finished.connect(done)
        an.request(force=True)

    def discard(self, pid):
        """Discard a proposal; the design log records it as rejected (one undo step), so the assistant does not offer
        the same change again."""
        if pid in self.proposals:
            e = self.proposals[pid]
            e['state'] = 'discarded'
            entry = M.rejected_entry(e['p'])
            if entry is not None:
                known = set(M.tag_to_uid(self.ctx.store.project).values())
                entry['about'] = [u for u in entry['about'] if u in known]     # a camera it would have added: none
                self.ctx.store.edit('analysis', lambda p: M.add(p, entry), f'Design log · {entry["text"][:60]}')
                e['log_id'] = entry['id']
            self.proposal_state.emit(pid)

    # ---------------------------------------------------------------- the design log (kept in the project)
    def log(self) -> list:
        return M.entries(self.ctx.store.project)

    def add_log(self, kind, text, about=(), source='user', changes=None) -> dict | None:
        """Write an entry (one undo step); None when it is empty."""
        e = M.new_entry(kind, text, about, source, changes)
        if e is None:
            return None
        self.ctx.store.edit('analysis', lambda p: M.add(p, e), f'Design log · {KIND_WORD.get(e["kind"], "")} '
                                                               f'{e["text"][:50]}')
        self.log_changed.emit()
        return e

    def edit_log(self, eid, **fields) -> bool:
        if not any(e['id'] == eid for e in self.log()):
            return False
        ok = [False]

        def fn(p):
            ok[0] = M.update(p, eid, **fields)
        self.ctx.store.edit('analysis', fn, 'Design log · edit entry')
        self.log_changed.emit()
        return ok[0]

    def delete_log(self, eid) -> bool:
        if not any(e['id'] == eid for e in self.log()):
            return False
        self.ctx.store.edit('analysis', lambda p: M.remove(p, eid), 'Design log · delete entry')
        self.log_changed.emit()
        return True

    def accept_log(self, eid) -> bool:
        """The user accepts an entry the model proposed: written with source 'assistant' (proposed and accepted)."""
        lp = self.log_proposals.get(eid)
        if lp is None or lp['state'] != 'pending':
            return False
        e = dict(lp['entry'], source='assistant')
        self.ctx.store.edit('analysis', lambda p: M.add(p, e), f'Design log · {e["text"][:60]}')
        lp['state'] = 'accepted'
        self.log_changed.emit()
        return True

    def discard_log(self, eid):
        lp = self.log_proposals.get(eid)
        if lp is not None and lp['state'] == 'pending':
            lp['state'] = 'discarded'
            self.log_changed.emit()

    def can_undo(self, pid) -> bool:
        e = self.proposals.get(pid)
        try:
            return bool(e) and e['state'] == 'applied' and self.ctx.store.undo.index() == e['undo_index']
        except RuntimeError:            # the window is closing
            return False

    def undo(self, pid):
        if self.can_undo(pid):
            self.ctx.store.undo.undo()
            self.proposals[pid]['state'] = 'pending'
            self.proposal_state.emit(pid)

    # ---------------------------------------------------------------- the Copilot's plans
    def _add_plan(self, plan: CP.Plan):
        e = self.plans.setdefault(plan.id, {'versions': {}})
        e['versions'][plan.version] = plan
        e['plan'] = plan
        if plan.parent is not None and plan.parent in e['versions']:
            old = e['versions'][plan.parent]
            if old.status == 'draft':
                old.status = 'superseded'
                self.plan_state.emit(plan.id)
        self.current_plan = plan

    def plan_of(self, pid, version=None) -> CP.Plan | None:
        e = self.plans.get(pid)
        if e is None:
            return None
        return e['versions'].get(version) if version is not None else e.get('plan')

    def _engine(self):
        try:
            return self.ctx.analysis.engine.share()
        except Exception:                                   # noqa: BLE001
            return None

    def edit_plan(self, plan: CP.Plan, step: int, key: str, value):
        """The user changed a value on the plan card: a new version (an approved plan never changes), checked by the
        page's own rules; (the new plan, '') or (None, why not)."""
        try:
            new = CP.edit_value(self.ctx.store.project.snapshot(), plan, step, key, value,
                                workdir.get(self.ctx.settings), self._engine())
        except (IndexError, KeyError, ValueError) as e:
            return None, str(e)
        new.provider, new.model = plan.provider, plan.model
        if plan.status == 'draft':
            plan.status = 'superseded'
        self._add_plan(new)
        self.plan_state.emit(plan.id)
        return new, ''

    def reject_plan(self, plan: CP.Plan):
        if plan.status == 'draft':
            plan.status = 'rejected'
            if self.current_plan is plan:
                self.current_plan = None
            self.plan_state.emit(plan.id)

    def plan_offline(self, text: str) -> CP.Plan | None:
        """A plan from Vantage's own deterministic planner (no model, nothing sent anywhere) for a request it knows
        (the study kinds), shown like any plan and approved the same way; None when it does not know it."""
        t = text.strip()
        if t.lower().startswith('/plan'):
            t = t[5:].strip()
        if not t:
            return None
        try:
            plan = CP.offline_plan(self.ctx.store.project.snapshot(), t, workdir.get(self.ctx.settings),
                                   self._engine())
        except Exception as e:                              # noqa: BLE001 — said, never raised into the panel
            self.ctx.msg(f'The plan could not be made: {type(e).__name__}: {e}', 6000)
            return None
        if plan is None:
            return None
        self._add_plan(plan)
        self.plan_state.emit(plan.id)
        return plan

    def _apply_step(self, rec_or_plan, i, text):
        """Write a step's settings into its page's slot of the project as one undo step (nothing runs)."""
        steps = rec_or_plan['steps'] if isinstance(rec_or_plan, dict) else [s.to_dict() for s in rec_or_plan.steps]
        s = steps[i]
        if s['kind'] in CP.STUDY_KINDS:
            st = copy.deepcopy(s['settings'])

            def fn_study(p, kind=s['kind']):
                CP.apply_study_settings(p, kind, st)
            self.ctx.store.edit('analysis', fn_study, text)
            return True
        slot = CP.KIND_SLOT.get(s['kind'])
        if slot is None:
            return False
        settings = copy.deepcopy(s['settings'])

        def fn(p):
            setattr(p.analysis, slot, settings)
        self.ctx.store.edit('analysis', fn, text)
        return True

    def open_on_page(self, plan: CP.Plan, step: int = 0) -> bool:
        """Fill the step's page with its settings as one undo step and show the page; runs nothing."""
        if not 0 <= step < len(plan.steps):
            return False
        s = plan.steps[step]
        page = CP.KIND_PAGE.get(s.kind)
        self._apply_step(plan, step, f'Copilot · {plan.title} · on its page')
        w = self.ctx.window
        if page and w is not None:
            w.set_page(page)
            if s.kind == 'carla_live':
                live = getattr(w.page('sim'), 'live', None)
                if live is not None:
                    live.set_cameras(s.settings.get('cameras') or [])
                    live.scale.set_value(100.0 * float(s.settings.get('scale', CP.LIVE_SCALE)))
        self.ctx.msg(f'{CP.KIND_LABEL[s.kind]} filled in from the plan (Edit ▸ Undo reverts it); nothing was run.', 6000)
        return True

    def approve_plan(self, plan: CP.Plan) -> str:
        """Approve and run: validated again now, the approval record written into the project (with the first step's
        settings, one undo step; undo never removes the record), then the steps run through their pages' own Run.
        '' when it started, else why not."""
        if self.runner is not None and self.runner.running:
            return 'Another plan is running: wait for it or stop it first.'
        p = self.ctx.store.project
        rec, errors = CP.approve(p.snapshot(), plan, plan.provider or self.provider, plan.model or self.model,
                                 workdir.get(self.ctx.settings), self._engine())
        if rec is None:
            return ' '.join(errors[:3])

        def fn(pj):
            CP.add_record(pj, rec)
        self.ctx.store.edit('analysis', fn, f'Copilot · approved plan {rec["id"]} v{rec["version"]}')
        plan.status = 'approved'
        self.plan_state.emit(plan.id)
        return self.run_record(rec['id'], rec['version'], via='app')

    def run_record(self, pid, version, via='rerun') -> str:
        """Run a plan from its approval record (the stored settings; the model is not asked)."""
        if self.runner is not None and self.runner.running:
            return 'Another plan is running: wait for it or stop it first.'
        rec = CP.find(self.ctx.store.project, pid, version)
        if rec is not None and CP.approval_state(rec, self.ctx.store.project) == 'elsewhere':
            return f'Plan {pid} v{version} was {CP.ELSEWHERE} (Copilot ▸ Plans ▸ Run again asks).'
        if rec is None or not CP.verify(rec, self.ctx.store.project):
            return 'No intact approval record of that plan in this project.'
        self.runner = PlanRunner(self, pid, int(version), via)
        self.runner.progress.connect(lambda pid=pid: self.plan_state.emit(pid))
        self.runner.finished.connect(lambda _st, pid=pid: self.plan_state.emit(pid))
        self.runner.start()
        return ''

    def project(self):
        """The open project (the Plans window checks each approval against it: an approval names its project)."""
        return self.ctx.store.project

    def approve_here(self, pid, version) -> str:
        """The user approved, on this computer, a plan that was approved elsewhere (another computer, another project
        file, or before approvals named their project): its record is validated again and signed here for this
        project. '' when done, else why not."""
        rec = CP.find(self.ctx.store.project, pid, version)
        if rec is None:
            return 'No approval record of that plan in this project.'
        new, errors = CP.reapprove(self.ctx.store.project.snapshot(), rec, workdir.get(self.ctx.settings),
                                   self._engine())
        if new is None:
            return ' '.join(errors[:3])
        self.ctx.store.edit('analysis', lambda pj: CP.replace_record(pj, new),
                            f'Copilot · approved plan {pid} v{version} on this computer')
        return ''

    def stop_plan(self):
        if self.runner is not None and self.runner.running:
            self.runner.cancel()

    def records(self) -> list:
        return list(reversed(CP.records(self.ctx.store.project)))
