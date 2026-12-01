"""The Assistant dock: a chat about the open design with a cloud model (Groq or Claude, chosen in Preferences ▸
Assistant), and the Copilot: plans for runs that the user approves before anything runs.

The model reads the design only through vantage.assistant.tools (text summaries, and with Claude the pictures the look
tool draws from the analysis; never the vehicle model file, photos, recordings, point clouds or files) and can only
*propose*: camera changes (each shows its predicted effect, and the
user applies it as one undo step or discards it) and plans (the plan card shows every value with where it came from,
the warnings and the estimate; Approve and run writes an approval record into the project and runs each step through
the page's own Run, which refuses a plan without its record). The API keys are set in Preferences ▸ Assistant."""
from __future__ import annotations

# (Since the round 18 split the panel uses only some of the imports below. The others are kept on purpose: each was
# reachable as vantage.ui.assistant.<name>, and the parts import the same modules anyway.)
import copy
import hashlib
import html
import json
import math
import os
import re
import threading
import time

from PyQt6 import sip
from PyQt6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QFont, QFontMetricsF, QPainter, QPen, QTextOption
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
                             QHBoxLayout, QLabel, QLayout, QLineEdit, QMenu, QPlainTextEdit, QPushButton, QScrollArea,
                             QSizePolicy, QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from .. import workdir
from ..assistant import agent as A
from ..assistant import client as C
from ..assistant import copilot as CP
from ..assistant import memory as M
from ..assistant import providers as PR
from ..assistant import recommend as RC
from ..assistant import routing as RT
from ..assistant import secrets as K
from ..assistant import tools as T
from . import icons
from .theme import THEME, mono, sans
from .widgets import ScrubSpinBox, SegmentedControl, button, label, tool_button

# Round 18 split this module by what changes together. It stays the public face of the Assistant dock: every name that
# lived here is still importable from here (the window, Preferences and the tests use `vantage.ui.assistant.<name>`).
# Lowest first (each part imports only from the ones above it, none imports this module): the words and Markdown,
# running an approved plan, the controller, the shared small widgets, recommendations, the cards, the dialogs, the
# chat's turns and composer, and Preferences ▸ Assistant. Here remains AssistantPanel, the dock itself.
from .assistant_text import (  # noqa: F401
    SUGGESTIONS, AGENT_GOALS, SLASH, expand_slash, KIND_WORD, PAGES, _INLINE, _LIST, _RULE, _SEP, _inline, _cells,
    md_to_html,
)
from .assistant_runner import PlanRunner, SR_port  # noqa: F401
from .assistant_controller import AssistantController  # noqa: F401
from .assistant_widgets import _css, Spinner, Rich, _qss_frame, _cam_dot, _num, open_settings  # noqa: F401
from .assistant_recs import (  # noqa: F401
    KIND_ICON, _metrics_of, ContextTracker, Recommender, RecRow, RecList, LiveStrip, NextSteps, plan_chips,
    STUDY_FOLLOW_UP, RecPopup, FlowChips,
)
from .assistant_cards import (  # noqa: F401
    PlanCard, ProposalCard, SOURCE_LABEL, STATUS_LABEL, _sections, _field_labels, _label_of, _fmt, change_lines,
    plan_rows, CopilotCard, ConsentCard, LogProposalCard, Notice,
)
from .assistant_dialogs import (  # noqa: F401
    SentDialog, PlansDialog, ChatHistoryDialog, DesignLogDialog, edit_brief,
)
from .assistant_chat import (  # noqa: F401
    Thinking, _arg_summary, ToolRow, _pixmap, PictureThumb, PictureDialog, UserTurn, AssistantTurn, Composer,
    SlashPopup,
)
from .assistant_prefs import AssistantPrefs  # noqa: F401
from .pages17 import PAGES as _PAGES17                                     # noqa: F401  (round 17's pages)


# ============================================================================================ panel
class AssistantPanel(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.ctl: AssistantController = ctx.assistant
        self.setObjectName('panel')
        self.cur: AssistantTurn | None = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        # header
        head = QWidget()
        head.setObjectName('panel')
        head.setFixedHeight(34)
        h = QHBoxLayout(head)
        h.setContentsMargins(12, 0, 6, 0)
        h.setSpacing(4)
        self.dot = QLabel()
        h.addWidget(self.dot)
        self.title = QLabel('')
        self.title.setFont(sans(11))
        h.addWidget(self.title, 1)
        self.b_recs = QPushButton('Recommended')
        self.b_recs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_recs.setFont(sans(10))
        self.b_recs.setToolTip('Recommended actions for this design, worked out on this machine (nothing is sent)')
        self.b_recs.clicked.connect(self.show_recommended)
        h.addWidget(self.b_recs)
        self.b_brief = QPushButton('Brief')
        self.b_brief.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_brief.setFont(sans(10))
        self.b_brief.clicked.connect(lambda: edit_brief(self.ctl, self))
        h.addWidget(self.b_brief)
        self.b_hist = QPushButton('History')
        self.b_hist.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_hist.setFont(sans(10))
        self.b_hist.setToolTip('Past conversations about this project, kept on this computer: read, copy, continue')
        self.b_hist.clicked.connect(self.show_history)
        h.addWidget(self.b_hist)
        self.b_log = QPushButton('Log')
        self.b_log.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_log.setFont(sans(10))
        self.b_log.clicked.connect(self.show_log)
        h.addWidget(self.b_log)
        self.log_dialog = None
        self.b_new = tool_button('plus', 'New conversation', size=24, icon_size=14)
        self.b_new.clicked.connect(self.ctl.new_chat)
        self.b_more = tool_button('more', 'More', size=24, icon_size=14)
        m = QMenu(self.b_more)
        m.addAction(icons.icon('report', 16), 'Project brief…', lambda: edit_brief(self.ctl, self))
        m.addAction(icons.icon('history', 16), 'Design log…', self.show_log)
        self.a_export = m.addAction(icons.icon('export', 16), 'Save conversation…', self._export)
        self.a_plans = m.addAction(icons.icon('report', 16), 'Copilot plans…', self.show_plans)
        self.a_sent = m.addAction(icons.icon('eye', 16), 'What was sent…', self.show_sent)
        m.addSeparator()
        m.addAction(icons.icon('gear', 16), 'Assistant settings…', lambda: open_settings(self.ctx))
        self.b_more.setMenu(m)
        self.b_more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.b_more.setStyleSheet('QToolButton::menu-indicator { image: none; width: 0; }')
        for b in (self.b_new, self.b_more):
            h.addWidget(b)
        v.addWidget(head)
        line = QFrame()
        line.setFixedHeight(1)
        line.setObjectName('hairline')
        v.addWidget(line)
        self.hairline = line
        # what the user is doing now: 1–3 recommendations about it
        self.strip = LiveStrip()
        self.strip.act.connect(self.run_cta)
        self.strip.dismiss.connect(lambda r: self.recommender.dismiss(r))
        v.addWidget(self.strip)
        # transcript
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body.setObjectName('panel')
        self.col = QVBoxLayout(self.body)
        self.col.setContentsMargins(14, 14, 14, 14)
        self.col.setSpacing(16)
        self.col.addStretch(1)
        self.body.setMinimumWidth(0)
        self.area.setWidget(self.body)
        self.area.verticalScrollBar().rangeChanged.connect(self._range)
        v.addWidget(self.area, 1)
        # composer and footer
        bottom = QWidget()
        bottom.setObjectName('panel')
        b = QVBoxLayout(bottom)
        b.setContentsMargins(10, 6, 10, 8)
        b.setSpacing(5)
        self.composer = Composer(self.ctl)
        self.composer.send.connect(self._send)
        self.composer.stop.connect(self.ctl.stop)
        b.addWidget(self.composer)
        self.composer.popup = SlashPopup(self)
        self.foot = label('', muted=True, small=True, wrap=True)
        b.addWidget(self.foot)
        v.addWidget(bottom)
        self._stick = True
        self.empty = None
        self.empty_list: RecList | None = None
        self.consent = None
        self.popup = None
        self._empty_ready = None
        self.recommender = Recommender(ctx, self.ctl, self)
        self.ctl.recommender = self.recommender
        self.recommender.updated.connect(self._recs_updated)
        self.ctl.cta.connect(self.run_cta)
        self.ctl.event.connect(self._event)
        self.ctl.changed.connect(self._sync)
        self.ctl.reset.connect(self._clear)
        self.ctl.agent_changed.connect(lambda *_: self._show_empty() if self.empty is not None else None)
        self.ctx.store.changed.connect(lambda *_: self._brief_btn())
        self.ctx.store.project_replaced.connect(self._brief_btn)
        self.ctl.log_changed.connect(self._brief_btn)
        THEME.changed.connect(self._theme_changed)      # a bound slot: disconnected when the widget goes
        self._restyle()
        self._clear()
        self._recs_updated()

    # ---------------------------------------------------------------- state

    def _theme_changed(self, *_):
        self._restyle()
    def _restyle(self):
        t = THEME.tok
        self.hairline.setStyleSheet(f'background: {t["hair"]};')
        self.strip._restyle()
        self._recs_chip()
        self.area.setStyleSheet(f'QScrollArea {{ background: {t["panel"]}; }}')
        self._sync()

    def _sync(self):
        c = self.ctl
        info = c.info()
        who = PR.LABEL[c.provider]
        if c.auto:
            ok = RT.usable(c._keys(), PR.claude_available())
            who = ' + '.join(PR.LABEL[p] for p in PR.PROVIDERS if ok[p]) or who
            name = 'Automatic'
        else:
            name = info.label
        if not c.ready:
            col, text = THEME.tok['muted'], 'Not set up' if c.available else f'{who}: the SDK is not installed'
        elif c.busy:
            r = c.last_route
            col, text = THEME.color('warning').name(), (f'{PR.model_info(r.provider, r.model).label}' if r is not None
                                                        else name) + ' · working…'
        else:
            col, text = THEME.color('good').name(), f'{name} · {who}'
        self.dot.setText(f'<span style="color:{col}">●</span>')
        self.title.setText(text)
        self.a_export.setEnabled(bool(c.transcript()))
        self.a_sent.setEnabled(bool(c.last_sent()))
        self._brief_btn()
        line = c.usage_line()
        cap = c.daily_cap
        today = f' · today {c.tokens_today() / 1000:.1f}k of {cap / 1000:.0f}k tokens' if cap else ''
        try:                                # the cost ledger's month (assistant/ledger.py): an estimate, said so
            from ..assistant import ledger as LG
            month = LG.warning() or LG.month_line()
        except Exception:                   # noqa: BLE001 — a ledger that cannot be read never takes the panel down
            month = ''
        today += f' · {month}' if month else ''
        self.foot.setText((f'Answers are computed from Vantage\'s analysis by a model hosted by {who} and can be wrong; '
                           'check a proposal\'s effect before applying it, and a plan before approving it.' if c.ready
                           else PR.INSTALL if not c.available else
                           f'The assistant is off until you add a {who} API key in Preferences ▸ Assistant.')
                          + (f' · {line}' if line else '') + today)
        if self.empty is not None and self._empty_ready != c.ready:
            self._show_empty()              # set up, or the key was removed: swap the welcome for the other one

    @staticmethod
    def _drop(w):
        w.hide()                            # deleteLater waits for the event loop; hide it now
        w.setParent(None)
        w.deleteLater()

    def _brief_btn(self, *_):
        t = THEME.tok
        has = bool(self.ctl.brief())
        self.b_brief.setToolTip(('Project brief (saved with the project):\n' + self.ctl.brief()[:400]) if has else
                                'Write a project brief: requirements the assistant takes into account')
        self.b_brief.setStyleSheet(f'QPushButton {{ border: 1px solid {t["strong"] if has else t["hair"]}; '
                                   f'border-radius: 10px; padding: 1px 9px; min-height: 18px; '
                                   f'color: {t["ink"] if has else t["muted"]}; background: transparent; }}'
                                   f'QPushButton:hover {{ border-color: {t["ink"]}; }}')
        self.b_brief.setText('Brief ✓' if has else 'Brief')
        n = len(self.ctl.log())
        self.b_log.setText(f'Log ({n})' if n else 'Log')
        self.b_log.setToolTip('Design log: decisions, rejected ideas, constraints and notes kept with the project; '
                              'the assistant reads it with every question')
        self.b_log.setStyleSheet(f'QPushButton {{ border: 1px solid {t["strong"] if n else t["hair"]}; '
                                 f'border-radius: 10px; padding: 1px 9px; min-height: 18px; '
                                 f'color: {t["ink"] if n else t["muted"]}; background: transparent; }}'
                                 f'QPushButton:hover {{ border-color: {t["ink"]}; }}')

    def _clear(self):
        while self.col.count() > 1:
            w = self.col.takeAt(0).widget()
            if w is not None:
                self._drop(w)
        self.cur = None
        self.empty = None
        self._show_empty()
        self._sync()

    def _show_empty(self):
        if self.empty is not None:
            self.col.removeWidget(self.empty)
            self._drop(self.empty)
        self.empty_list = None
        self._empty_ready = self.ctl.ready
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 18, 4, 4)
        v.setSpacing(10)
        ico = QLabel()
        ico.setPixmap(icons.pixmap('sparkle', THEME.tok['ink2'], 28))
        v.addWidget(ico)
        if self.ctl.ready and self.ctl.agent_mode:
            t = QLabel('Give the agent a goal')
            t.setFont(sans(15, QFont.Weight.DemiBold))
            v.addWidget(t)
            v.addWidget(label('It plans the work, reads the figures, runs studies, searches camera poses and checks '
                              'each option, then proposes the best change with its measured effect. You stay in '
                              'charge: nothing changes until you apply a proposal, and Esc stops it.', ink2=True,
                              wrap=True))
            chips = FlowChips(AGENT_GOALS)
            chips.picked.connect(self._send)
            v.addSpacing(4)
            v.addWidget(chips)
        elif self.ctl.ready:
            t = QLabel('Ask about this design')
            t.setFont(sans(15, QFont.Weight.DemiBold))
            v.addWidget(t)
            s = label('The assistant reads Vantage\'s own analysis (coverage, density, seams, the studies), runs '
                      'studies and checks what a change would do. It proposes changes; nothing changes until you '
                      'apply one. Ask for a run and the Copilot plans it: nothing runs until you approve the plan. '
                      'Type / for commands, or switch on Agent for goals.', ink2=True, wrap=True)
            v.addWidget(s)
            recs = self.recommender.recs if getattr(self, 'recommender', None) is not None else []
            v.addSpacing(4)
            if recs:
                v.addWidget(label('Recommended for this design', bold=True))
                self.empty_list = RecList(RC.SHOWN)
                self.empty_list.act.connect(self.run_cta)
                self.empty_list.dismiss.connect(lambda r: self.recommender.dismiss(r))
                self.empty_list.set_recs(self._below_strip())
                v.addWidget(self.empty_list)
            else:                               # the static starters, when nothing is recommended
                n = len(self.ctx.analysis.issues)
                items = [(f'Explain the {n} issue' + ('s' if n != 1 else ''), prompt) if text == 'Explain the issues'
                         else (text, prompt) for text, prompt in SUGGESTIONS if n or text != 'Explain the issues']
                chips = FlowChips(items)
                chips.picked.connect(self._send)
                v.addWidget(chips)
        else:
            t = QLabel('Connect the assistant')
            t.setFont(sans(15, QFont.Weight.DemiBold))
            v.addWidget(t)
            who = PR.LABEL[self.ctl.provider]
            v.addWidget(label('Ask questions about this design in plain language: why ground is blind, which camera '
                              'matters most, what a change would do; or ask for a run ("a 10 s drive in Town10 at '
                              'dusk in rain") and the Copilot plans it for your approval. The assistant runs on a '
                              f'cloud model, Groq or Claude (Preferences ▸ Assistant), with your own API key.',
                              ink2=True, wrap=True))
            v.addWidget(label(f'When you ask a question, sensor poses, lens, module and sensor model names, analysis '
                              f'figures, plan settings, the fleet\'s vehicle names and offsets (no VINs) and your '
                              f'requirements and the design log are sent to {who}; with Claude also the pictures the '
                              f'assistant draws from the analysis. The vehicle model file, photos, recordings, point '
                              f'clouds, keys, stream passwords and files are never sent.', muted=True, small=True, wrap=True))
            if not self.ctl.available:
                v.addWidget(label(PR.INSTALL, small=True, wrap=True))
            b = button('Set up…', 'primary', 'key')
            b.clicked.connect(lambda: open_settings(self.ctx))
            r = QHBoxLayout()
            r.addWidget(b)
            r.addStretch(1)
            v.addSpacing(4)
            v.addLayout(r)
        v.addStretch(1)
        self.empty = w
        self.col.insertWidget(self.col.count() - 1, w)
        self._stick = False                     # the welcome reads from its top; an answer sticks to the bottom again
        self.area.verticalScrollBar().setValue(0)

    # ---------------------------------------------------------------- conversation
    def ask(self, text: str):
        """Ask from outside (the Issues list, the command palette)."""
        self._send(text)

    def _send(self, text, agent=None, force=None):
        text = text.strip()
        if not text:
            return
        if not self.ctl.ready:
            if not self.ctl.busy and (text.lower().startswith('/plan ') or CP.match_kind(text)) and \
                    self._plan_offline(text):
                return
            open_settings(self.ctx)
            return
        if self.ctl.busy:
            return
        prompt, slash_agent, local = expand_slash(text)
        agent = slash_agent if agent is None else agent
        route = self.ctl.route_for(prompt or text, agent, force) if local is None else None
        why = self.ctl.blocked(route.provider if route is not None else None) if local is None else ''
        if why == 'consent':
            if self.consent is None or not self.consent.isVisible() or self.consent.provider != route.provider:
                if self.consent is not None and self.consent.isVisible():
                    self.consent.hide()
                self.consent = ConsentCard(self.ctl, lambda t=text, a=agent, f=force: self._send(t, a, f),
                                           provider=route.provider)
                self._add(self.consent)
            return
        if why == 'cap':
            n = Notice('cap', f'Today\'s token cap ({self.ctl.daily_cap:,} tokens, Preferences ▸ Assistant) is used up: '
                              'nothing was sent.')
            n.settings.connect(lambda: open_settings(self.ctx))
            self._add(n)
            return
        if local is not None:
            self.composer.take()
            if self.composer.popup is not None:
                self.composer.popup.hide()
            if local == 'new':
                self.ctl.new_chat()
            elif local == 'brief':
                edit_brief(self.ctl, self)
            elif local == 'agent':
                self.ctl.set_agent(True)
            return
        if not prompt:
            return
        if self.empty is not None:
            self.col.removeWidget(self.empty)
            self._drop(self.empty)
            self.empty = None
            self.empty_list = None
        if self.composer.edit.toPlainText().strip() == text:
            self.composer.take()
        self._add(UserTurn(text))
        turn = AssistantTurn(self.ctl)
        turn.retry.connect(lambda: self._send(self.ctl.last_question))
        turn.settings.connect(lambda: open_settings(self.ctx))
        turn.reask.connect(lambda r, t=text, a=agent: self._send(t, a, r))
        self._add(turn)
        self.cur = turn
        self._stick = True
        if self.composer.popup is not None:
            self.composer.popup.hide()
        if not self.ctl.ask(prompt, agent=agent, force=force):
            turn.on(A.Event('error', {'kind': 'internal', 'message': 'The assistant is busy or not set up.'}))
            turn.on(A.Event('done', {'ok': False}))
            self.cur = None

    def _plan_offline(self, text) -> bool:
        """No model is set up: a request for one of the study kinds is planned by Vantage's own planner (nothing is
        sent anywhere) and shown as a plan card to approve, edit or reject."""
        plan = self.ctl.plan_offline(text)
        if plan is None:
            return False
        if self.empty is not None:
            self.col.removeWidget(self.empty)
            self._drop(self.empty)
            self.empty = None
            self.empty_list = None
        if self.composer.edit.toPlainText().strip() == text:
            self.composer.take()
        self._add(UserTurn(text))
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        v.addWidget(label('Planned on this computer by Vantage\'s own planner (no model is set up; nothing was sent). '
                          'Check the values, then approve, edit or reject it.', ink2=True, small=True, wrap=True))
        card = CopilotCard(self.ctl, plan)
        v.addWidget(card)
        self._add(box)
        self.offline_cards = getattr(self, 'offline_cards', []) + [card]
        self._stick = True
        return True

    def _add(self, w):
        self.col.insertWidget(self.col.count() - 1, w)

    def show_from_claude(self, kind: str, data):
        """A card Claude put here over MCP (vantage.ui.mcp_bridge): a proposal, a Copilot plan or a design-log entry,
        under a 'Claude · via MCP' line. The user acts on it as on the assistant's own: apply, approve, accept."""
        if self.empty is not None:
            self.col.removeWidget(self.empty)
            self._drop(self.empty)
            self.empty = None
            self.empty_list = None
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        v.addWidget(label('Claude · via MCP', ink2=True, small=True))
        if kind == 'proposal':
            v.addWidget(ProposalCard(self.ctl, data))
        elif kind == 'copilot':
            v.addWidget(CopilotCard(self.ctl, data))
        else:
            v.addWidget(LogProposalCard(self.ctl, data))
        self._add(box)
        self._stick = True
        return box

    # ---------------------------------------------------------------- recommendations
    def _recs_chip(self):
        t = THEME.tok
        rc = getattr(self, 'recommender', None)
        n = len(rc.recs) if rc is not None else 0
        self.b_recs.setText(f'Recommended ({n})' if n else 'Recommended')
        self.b_recs.setStyleSheet(f'QPushButton {{ border: 1px solid {t["strong"] if n else t["hair"]}; '
                                  f'border-radius: 10px; padding: 1px 9px; min-height: 18px; '
                                  f'color: {t["ink"] if n else t["muted"]}; background: transparent; }}'
                                  f'QPushButton:hover {{ border-color: {t["ink"]}; }}')

    def _recs_updated(self):
        rc = self.recommender
        self._recs_chip()
        items = rc.strip()
        self.strip.set_items(items, RC.context_label(rc.context, items))
        self.strip.set_page_line(rc.page_line() if items else '')
        if self.empty_list is not None and not rc.recs:
            self._show_empty()                  # every one dismissed: the static starters again
        elif self.empty_list is not None:
            self.empty_list.set_recs(self._below_strip())
        elif self.empty is not None and self.ctl.ready and not self.ctl.agent_mode and rc.recs:
            self._show_empty()                  # the first recommendations replace the starters
        if self.popup is not None and self.popup.isVisible():
            self.popup.list.set_recs(rc.recs)

    def _below_strip(self) -> list:
        """The list under the strip leaves out what the strip already shows (the header's list keeps every one)."""
        rc = self.recommender
        shown = {r.id for r in rc.strip()} if self.strip.isVisible() or rc.strip() else set()
        return [r for r in rc.recs if r.id not in shown]

    def show_recommended(self):
        """The header chip: every recommendation, any time (mid-conversation too)."""
        self.recommender.refresh()
        if self.popup is None:
            self.popup = RecPopup(self)
            self.popup.list.act.connect(lambda r: (self.popup.hide(), self.run_cta(r)))
            self.popup.list.dismiss.connect(lambda r: self.recommender.dismiss(r))
        self.popup.list.set_recs(self.recommender.recs)
        self.popup.open_at(self.b_recs)
        return self.popup

    def run_cta(self, rec: RC.Recommendation):
        """What a recommendation's button does: ask and goal send its prompt as typing would (consent and the daily cap
        apply), plan sends a planning request (the plan card needs approval), open navigates. Nothing runs by itself."""
        if rec.kind == 'open':
            return self.open_target(rec.target or {})
        if rec.kind not in ('ask', 'goal', 'plan') or not rec.prompt:
            return False
        w = self.ctx.window
        if w is not None and hasattr(w, 'show_assistant') and not self.isVisible():
            w.show_assistant()
        self._send(rec.prompt, agent=rec.kind == 'goal')
        return True

    def open_target(self, t: dict) -> bool:
        """Open a page, a panel or a plan card, or point at a button: shows, never runs or changes anything."""
        w = self.ctx.window
        if not isinstance(t, dict) or w is None:
            return False
        if t.get('plan'):
            for turn in self.findChildren(AssistantTurn):
                for card in turn.copilot_cards:
                    if card.plan.id == t['plan'] and card.isVisible():
                        self.area.ensureWidgetVisible(card, 0, 40)
                        self._stick = False
                        return True
            self.show_plans()
            return True
        if t.get('undo') is not None:
            st = self.ctx.store
            if hasattr(w, 'docks') and hasattr(w, 'bottom'):
                w.docks['bottom'].show()
                w.bottom.show_tab('history')
            what = st.undo.undoText() or t.get('text', '')
            self.ctx.msg(f'Edit ▸ Undo (Ctrl+Z) would undo: {what}. Nothing was undone.', 8000)
            return True
        page = t.get('page')
        if page and hasattr(w, 'set_page'):
            w.set_page(page)
            pg = w.page(page) if hasattr(w, 'page') else None
            run = t.get('run')
            if run and pg is not None and hasattr(pg, 'open_run') and not pg.busy and \
                    os.path.normpath(pg.out_dir or '') != os.path.normpath(run):
                pg.open_run(run)                # shows the recorded drive (reads its run.json); runs nothing
            foc = getattr(pg, t['focus'], None) if t.get('focus') and pg is not None else None
            if foc is not None:
                foc.setFocus(Qt.FocusReason.OtherFocusReason)
                self.ctx.msg(f'{foc.text()}: the page\'s own button does it when you click it.', 6000)
        if t.get('point') == 'analysis':
            b = getattr(w, 'state_btn', None)
            if b is not None:
                b.setFocus(Qt.FocusReason.OtherFocusReason)
            self.ctx.msg('The analysis is out of date: press F5 (Analysis ▸ Run now) to update it.', 6000)
        if t.get('camera'):
            c = self.ctx.store.project.variant.by_tag(t['camera'])
            if c is not None:
                self.ctx.store.select_cams([c.uid])
        return True

    def _event(self, ev):
        if self.cur is not None:
            self.cur.on(ev)
            if ev.kind == 'done':
                self.cur = None
        self._sync() if ev.kind in ('usage', 'done') else None

    def _range(self, lo, hi):
        if self._stick:
            self.area.verticalScrollBar().setValue(hi)

    def show_plans(self):
        d = PlansDialog(self.ctl, self)
        d.show()
        return d

    def show_sent(self):
        d = SentDialog(self.ctl, self)
        d.show()
        return d

    def show_history(self):
        """Chat history: the past conversations (this project's, or all), to read, copy, delete or continue."""
        d = ChatHistoryDialog(self.ctl, self)
        d.show()
        return d

    def note_continued(self, rec: dict):
        """After Continue in the chat history: say which conversation the next question carries on."""
        if self.empty is not None:
            self.col.removeWidget(self.empty)
            self._drop(self.empty)
            self.empty = None
            self.empty_list = None
        self._add(label(f'Continuing “{rec.get("title", "")}” ({time.strftime("%d %b %H:%M", time.localtime(rec.get("updated", 0)))}): '
                        'your next question sends a summary of it along.', ink2=True, small=True, wrap=True))

    def show_log(self):
        """The design log view (list, add, edit, delete)."""
        if self.log_dialog is None:
            self.log_dialog = DesignLogDialog(self.ctl, self)
        self.log_dialog.refresh()
        self.log_dialog.show()
        self.log_dialog.raise_()
        return self.log_dialog

    def _export(self):
        text = self.ctl.transcript()
        if not text:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Save conversation', 'assistant.md', 'Markdown (*.md)')
        if path:
            log = M.to_markdown(self.ctx.store.project)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(f'# Vantage assistant · {self.ctx.store.project.name}\n\n{text}' + (f'\n{log}' if log else ''))
