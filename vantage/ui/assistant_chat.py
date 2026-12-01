"""What a conversation is drawn with (split out of assistant.py in round 18; assistant.py re-exports every name).

The parts of a message (Thinking, ToolRow with its argument summary, the pictures a model saw: PictureThumb and
PictureDialog), the turns (UserTurn, AssistantTurn, which lays out text, tool rows and cards as they stream in), and
where the user writes: Composer with its SlashPopup. The panel (assistant.py) owns the list of turns.
"""
from __future__ import annotations

import html
import json
import re
import time
from typing import TYPE_CHECKING

from PyQt6.QtCore import QSize, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QFontMetricsF, QTextOption
from PyQt6.QtWidgets import (QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPlainTextEdit, QPushButton,
                             QScrollArea, QToolButton, QVBoxLayout, QWidget)

from ..assistant import providers as PR
from ..assistant import recommend as RC
from ..assistant import routing as RT
from ..assistant import tools as T
from . import icons
from .theme import THEME, mono, sans
from .widgets import button, label, tool_button
from .assistant_text import SLASH
from .assistant_widgets import Rich, Spinner, _cam_dot, _qss_frame, open_settings
from .assistant_recs import NextSteps
from .assistant_cards import CopilotCard, LogProposalCard, Notice, PlanCard, ProposalCard

if TYPE_CHECKING:                       # names in annotations only: the controller imports this module's parts
    from ..assistant import agent as A
    from .assistant_controller import AssistantController


# ============================================================================================ message parts
class Thinking(QWidget):
    """The model's reasoning: collapsed by default, with how long it thought."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.t0 = time.perf_counter()
        self.text = ''
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        self.head = QToolButton()
        self.head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.head.setCursor(Qt.CursorShape.PointingHandCursor)
        self.head.setFont(sans(11))
        self.head.setIconSize(QSize(10, 10))
        self.head.clicked.connect(self.toggle)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.spin = Spinner(10)
        row.addWidget(self.head)
        row.addWidget(self.spin)
        row.addStretch(1)
        v.addLayout(row)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.setFont(sans(11))
        self.body.setObjectName('thinkBody')
        self.body.hide()
        v.addWidget(self.body)
        self.open = False
        self.done = False
        self._restyle()
        self._label()

    def _restyle(self):
        t = THEME.tok
        self.head.setStyleSheet(f'QToolButton {{ color: {t["muted"]}; padding: 0; border: none; }}'
                                f'QToolButton:hover {{ color: {t["ink2"]}; }}')
        self.body.setStyleSheet(f'QLabel#thinkBody {{ color: {t["muted"]}; border-left: 2px solid {t["hair"]}; '
                                f'padding: 2px 0 2px 10px; }}')

    def _label(self):
        secs = time.perf_counter() - self.t0
        text = (f'Thought for {secs:.0f} s' if secs >= 1 else 'Thought briefly') if self.done else 'Thinking'
        self.head.setText(text)
        self.head.setIcon(icons.icon('chev-d' if self.open else 'chev-r', 10, THEME.tok['muted']))

    def add(self, text):
        self.text += text
        if self.open:
            self.body.setText(self.text.strip())

    def finish(self):
        if not self.done:
            self.done = True
            self.spin.stop()
            self._label()

    def toggle(self):
        self.open = not self.open
        self.body.setText(self.text.strip())
        self.body.setVisible(self.open)
        self._label()


def _arg_summary(name, args):
    if not isinstance(args, dict):
        return ''
    if name == 'get_camera':
        return str(args.get('camera', ''))
    if name == 'run_study':
        return str(args.get('study', '')).replace('_', ' ')
    if name == 'optimise_camera':
        bits = [str(args.get('camera', ''))]
        if args.get('vary'):
            bits.append(', '.join(map(str, args['vary'])))
        if args.get('objective'):
            bits.append(f'for {args["objective"]}')
        return ' · '.join(b for b in bits if b)
    if name == 'compare_variants':
        return ', '.join(map(str, args.get('variants') or [])) or 'all variants'
    if name == 'show_in_app':
        a = str(args.get('action', '')).replace('_', ' ')
        extra = args.get('cameras') or args.get('heatmap') or args.get('overlay') or args.get('page') or ''
        if args.get('action') == 'frame_point':
            try:
                extra = f'({float(args.get("x")):.2f}, {float(args.get("y")):.2f})'
            except (TypeError, ValueError):
                extra = ''
        return f'{a} {", ".join(extra) if isinstance(extra, list) else extra}'.strip()
    if name == 'explain_point':
        try:
            return f'({float(args.get("x", 0)):.2f}, {float(args.get("y", 0)):.2f}, {float(args.get("z", 0) or 0):.2f}) m'
        except (TypeError, ValueError):
            return ''
    if name in ('simulate_changes', 'propose_changes'):
        bits = []
        for ch in (args.get('changes') or [])[:3]:
            if not isinstance(ch, dict):
                continue
            parts = []
            for k, v in ch.items():
                if k in ('camera', 'mirror_partner'):
                    continue
                base = T.DELTAS.get(k, k)
                try:
                    f = float(v)
                    if base in ('x', 'y', 'z'):
                        txt = f'{f * 1000:+.0f} mm' if k in T.DELTAS else f'{f:.3f} m'
                    elif base in ('yaw', 'pitch', 'roll'):
                        txt = f'{f:+.1f}°' if k in T.DELTAS else f'{f:.1f}°'
                    else:
                        txt = str(v)
                except (TypeError, ValueError):
                    txt = str(v)
                parts.append(f'{base} {txt}'.replace('-', '−'))
            bits.append(f'{ch.get("camera", "?")} {", ".join(parts)}')
        return ' · '.join(bits)
    return ''


class ToolRow(QFrame):
    """One tool call: what it did, and on click exactly what the model asked and what was sent back to the model."""
    KIND_ICON = {'read': 'search', 'simulate': 'play', 'propose': 'sparkle', 'compute': 'tolerance', 'ui': 'frame',
                 'plan': 'check', 'copilot': 'sparkle', 'look': 'eye'}
    NAME_ICON = {'optimise_camera': 'optimise', 'compare_variants': 'compare', 'run_study': 'report'}

    def __init__(self, data, parent=None):
        super().__init__(parent)
        self.setObjectName('toolRow')
        self.name = data['name']
        self.args = data.get('args') or {}
        self.result = ''
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(4)
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        self.ico = QLabel()
        self.ico.setPixmap(icons.pixmap(self.NAME_ICON.get(self.name) or self.KIND_ICON.get(data.get('kind'), 'search'),
                                        THEME.tok['ink2'], 12))
        h.addWidget(self.ico)
        summ = _arg_summary(self.name, self.args)
        self.title = QLabel(f'{html.escape(data["label"])}' + (f'<span style="color:{THEME.tok["muted"]}">'
                                                                 f' · {html.escape(summ)}</span>' if summ else ''))
        self.title.setTextFormat(Qt.TextFormat.RichText)     # always: an escaped label alone (no span) is not auto-detected
        self.title.setFont(sans(11))
        self.title.setWordWrap(True)
        self.title.setMinimumWidth(60)
        h.addWidget(self.title, 1)
        self.spin = Spinner(10)
        h.addWidget(self.spin)
        self.meta = QLabel('')
        self.meta.setFont(mono(10))
        h.addWidget(self.meta)
        self.chev = QLabel()
        self.chev.setPixmap(icons.pixmap('chev-r', THEME.tok['muted'], 10))
        h.addWidget(self.chev)
        v.addLayout(h)
        self.progress = QLabel('')
        self.progress.setFont(sans(10))
        self.progress.setWordWrap(True)
        self.progress.hide()
        v.addWidget(self.progress)
        self.detail = QLabel()
        self.detail.setFont(mono(10))
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.hide()
        v.addWidget(self.detail)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip('Click to see what the model asked for and what Vantage sent back')
        self._restyle()

    def _restyle(self):
        t = THEME.tok
        self.setStyleSheet(_qss_frame('toolRow', t['panel'], t['hair'], 5) +
                           f'QFrame#toolRow:hover {{ border-color: {t["strong"]}; }}')
        self.meta.setStyleSheet(f'color: {t["muted"]};')
        self.progress.setStyleSheet(f'color: {t["muted"]};')
        self.detail.setStyleSheet(f'color: {t["ink2"]};')

    def set_progress(self, text):
        self.progress.setText(text)
        self.progress.setVisible(bool(text))

    def finish(self, data):
        self.result = data.get('result', '')
        self.spin.stop()
        self.progress.hide()
        ok = data.get('ok', True)
        size = len(self.result.encode('utf-8'))
        self.meta.setText((f'{size / 1024:.1f} kB sent' if size >= 1024 else f'{size} B sent') if ok else 'failed')
        if not ok:
            self.meta.setStyleSheet(f'color: {THEME.color("serious").name()};')

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(e)
        open_ = not self.detail.isVisible()
        if open_:
            try:
                res = json.dumps(json.loads(self.result), indent=1, ensure_ascii=False) if self.result else ''
            except ValueError:
                res = self.result
            if len(res) > 4000:
                res = res[:4000] + '\n…'
            a = json.dumps(self.args, ensure_ascii=False) if self.args else '(no arguments)'
            mut = THEME.tok['muted']
            self.detail.setText(f'<span style="color:{mut}">The model asked</span><br/>{html.escape(a)}<br/><br/>'
                                f'<span style="color:{mut}">Sent back to the model</span><br/>'
                                f'<pre style="white-space: pre-wrap">{html.escape(res)}</pre>')
        self.detail.setVisible(open_)
        self.chev.setPixmap(icons.pixmap('chev-d' if open_ else 'chev-r', THEME.tok['muted'], 10))


# ============================================================================================ pictures the model saw
def _pixmap(data: bytes):
    from PyQt6.QtGui import QPixmap
    pm = QPixmap()
    pm.loadFromData(data)
    return pm


class PictureThumb(QFrame):
    """A picture the model looked at (the look tool), as a thumbnail under its tool row; a click enlarges it."""
    THUMB = 220

    def __init__(self, pic, parent=None):
        super().__init__(parent)
        self.pic = pic
        self.setObjectName('thumb')
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(4)
        self.img = QLabel()
        pm = _pixmap(pic.data)
        self.ok = not pm.isNull()
        if self.ok:
            self.img.setPixmap(pm.scaled(self.THUMB, self.THUMB, Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))
        self.img.setCursor(Qt.CursorShape.PointingHandCursor)
        v.addWidget(self.img, 0, Qt.AlignmentFlag.AlignLeft)
        kb = len(pic.data) / 1024
        self.meta = label(f'What the model saw · {pic.width}×{pic.height} px, {kb:.0f} kB, ≈ {pic.tokens:,} image '
                          f'tokens · click to enlarge', muted=True, small=True, wrap=True)
        v.addWidget(self.meta)
        self.setToolTip(pic.caption)
        self.dialog = None
        t = THEME.tok
        self.setStyleSheet(_qss_frame('thumb', t['panel'], t['hair'], 5))

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.enlarge()
        else:
            super().mousePressEvent(e)

    def enlarge(self):
        self.dialog = PictureDialog(self.pic, self.window())
        self.dialog.show()
        return self.dialog


class PictureDialog(QDialog):
    """The picture at full size with its caption: exactly what was sent to the model."""

    def __init__(self, pic, parent=None):
        super().__init__(parent)
        self.setWindowTitle('What the model saw')
        self.resize(min(pic.width + 60, 1100), min(pic.height + 160, 900))
        v = QVBoxLayout(self)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        self.img = QLabel()
        self.img.setPixmap(_pixmap(pic.data))
        self.img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sc.setWidget(self.img)
        v.addWidget(sc, 1)
        self.caption = label(pic.caption, ink2=True, small=True, wrap=True)
        self.caption.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.caption)
        v.addWidget(label(f'{pic.media_type}, {pic.width}×{pic.height} px, {len(pic.data) / 1024:.0f} kB, ≈ '
                          f'{pic.tokens:,} image tokens. Drawn from the analysis on this machine and sent to the model '
                          f'inside your question, like any tool result.', muted=True, small=True, wrap=True))
        b = QHBoxLayout()
        b.addStretch(1)
        ok = button('Close', 'primary')
        ok.clicked.connect(self.accept)
        b.addWidget(ok)
        v.addLayout(b)


# ============================================================================================ turns
class UserTurn(QWidget):
    def __init__(self, text, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(36, 0, 0, 0)
        h.addStretch(1)
        self.bubble = QFrame()
        self.bubble.setObjectName('userBubble')
        b = QVBoxLayout(self.bubble)
        b.setContentsMargins(11, 7, 11, 7)
        self.lbl = QLabel(html.escape(text).replace('\n', '<br/>'))
        self.lbl.setWordWrap(True)
        self.lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl.setFont(sans(12))
        b.addWidget(self.lbl)
        h.addWidget(self.bubble)
        t = THEME.tok
        self.bubble.setStyleSheet(_qss_frame('userBubble', t['sel'], t['sel'], 9))


class AssistantTurn(QWidget):
    """One answer: reasoning, tool calls and text in the order they came, then a footer with copy and figures. The
    header names the model that answered and why it was chosen; the footer can re-ask the question with the other
    model."""
    retry = pyqtSignal()
    settings = pyqtSignal()
    reask = pyqtSignal(object)          # routing.Route: ask the same question again with that model

    def __init__(self, ctl: AssistantController, parent=None):
        super().__init__(parent)
        self.ctl = ctl
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(0, 0, 0, 0)
        self.v.setSpacing(7)
        head = QHBoxLayout()
        head.setSpacing(6)
        ico = QLabel()
        ico.setPixmap(icons.pixmap('sparkle', THEME.tok['ink'], 14))
        head.addWidget(ico)
        name = QLabel('Assistant')
        name.setFont(sans(11, QFont.Weight.DemiBold))
        head.addWidget(name)
        self.model_lbl = label(f'{ctl.info().label} · {PR.LABEL[ctl.provider]}', muted=True, small=True)
        head.addWidget(self.model_lbl)
        head.addStretch(1)
        self.prog = label('', muted=True, small=True)
        head.addWidget(self.prog)
        self.working = Spinner(12)
        head.addWidget(self.working)
        self.v.addLayout(head)
        self.plan: PlanCard | None = None
        self._running: ToolRow | None = None
        self.thinking: Thinking | None = None
        self.text_w: Rich | None = None
        self.tools = {}
        self.texts = []
        self.copilot_cards = []
        self.next_items = []            # the model's suggest_next items (recommend.Recommendation)
        self.next_steps: NextSteps | None = None
        self.route: dict | None = None
        self.pictures = []              # PictureThumb widgets: what the model looked at
        self.log_cards = []
        self.b_reask = None
        self._pending = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._render)
        self.status = label('', muted=True, small=True)
        self.status.hide()
        self.v.addWidget(self.status)
        self.footer = QWidget()
        f = QHBoxLayout(self.footer)
        f.setContentsMargins(0, 0, 0, 0)
        f.setSpacing(4)
        self.stats = label('', muted=True, small=True)
        f.addWidget(self.stats, 1)
        self.b_reask = QPushButton('')
        self.b_reask.setFont(sans(10))
        self.b_reask.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_reask.hide()
        self.b_reask.clicked.connect(self._reask)
        f.addWidget(self.b_reask)
        self.b_copy = tool_button('copy', 'Copy the answer as Markdown', size=22, icon_size=12)
        self.b_copy.clicked.connect(self._copy)
        f.addWidget(self.b_copy)
        self.footer.hide()
        self._n_tools = 0

    def _insert(self, w):
        self.v.insertWidget(self.v.indexOf(self.status), w)

    def on(self, ev: A.Event):
        k, d = ev.kind, ev.data
        if k == 'route':
            self.route = dict(d)
            self.model_lbl.setText(d['label'] if d.get('auto') or d.get('reason') == 'reask' else
                                   f'{PR.model_info(d["provider"], d["model"]).label} · {PR.LABEL[d["provider"]]}')
            self.model_lbl.setToolTip(('Chosen automatically on this machine from the request: ' if d.get('auto') else
                                       '') + f'{PR.LABEL[d["provider"]]} · {d["model"]}')
            notes = []
            if d.get('fallback') and d.get('announce'):
                notes.append(d['fallback'])
            if d.get('note'):
                notes.append(d['note'])
            if d.get('handover'):
                notes.append(f'A new conversation with {PR.LABEL[d["provider"]]}: a short summary of this one so far '
                             f'goes with the question.')
            if notes:
                self._insert(label(' '.join(notes), muted=True, small=True, wrap=True))
            return
        if k == 'reasoning':
            if self.thinking is None or (self.text_w is not None and self.v.indexOf(self.text_w) > self.v.indexOf(self.thinking)):
                self.thinking = Thinking()
                self._insert(self.thinking)
            self.thinking.add(d['text'])
        elif k == 'content':
            if self.thinking is not None:
                self.thinking.finish()
            if self.text_w is None or self._last_is_tool():
                self.text_w = Rich()
                self.texts.append('')
                self._insert(self.text_w)
            self.texts[-1] += d['text']
            self._schedule()
        elif k == 'tool_start':
            if self.thinking is not None:
                self.thinking.finish()
            if d['name'] == 'suggest_next':         # shown as chips under the answer
                return
            self._n_tools += 1
            if d['name'] == 'update_plan':          # the plan card shows it
                return
            row = ToolRow(d)
            self.tools[d['id']] = row
            self._running = row
            self._insert(row)
        elif k == 'tool_done':
            row = self.tools.get(d['id'])
            if row is not None:
                row.finish(d)
            self._running = None
            for pic in d.get('pictures') or []:
                th = PictureThumb(pic)
                self.pictures.append(th)
                self._insert(th)
        elif k == 'log_proposal':
            card = LogProposalCard(self.ctl, d['entry'])
            self.log_cards.append(card)
            self._insert(card)
        elif k == 'tool_status':
            if self._running is not None:
                self._running.set_progress(d['text'])
        elif k == 'plan':
            if self.plan is None:
                self.plan = PlanCard()
                self.v.insertWidget(1, self.plan)
            self.plan.set_steps(d['steps'])
        elif k == 'progress':
            if d.get('agent'):
                self.prog.setText(f'· agent · step {d["round"] + 1} of {d["max"]} · {d["elapsed"]:.0f} s')
        elif k == 'next_steps':
            self.next_items = list(d.get('items') or [])[:RC.NEXT_MAX]
        elif k == 'proposal':
            self._insert(ProposalCard(self.ctl, d['proposal']))
        elif k == 'copilot':
            card = CopilotCard(self.ctl, d['plan'])
            self.copilot_cards.append(card)
            self._insert(card)
        elif k == 'status':
            self.status.setText(d['text'])
            self.status.show()
        elif k == 'error':
            n = Notice(d['kind'], d['message'])
            n.retry.connect(self.retry.emit)
            n.settings.connect(self.settings.emit)
            self._insert(n)
        elif k == 'done':
            self._finish(d)

    def _last_is_tool(self):
        i = self.v.indexOf(self.status) - 1
        w = self.v.itemAt(i).widget() if i >= 0 else None
        return w is not self.text_w

    def _schedule(self):
        if not self._timer.isActive():
            self._timer.start()

    def _render(self):
        if self.text_w is not None:
            self.text_w.set_markdown(self.texts[-1])

    def _finish(self, d):
        self._timer.stop()
        self._render()
        if self.thinking is not None:
            self.thinking.finish()
        for row in self.tools.values():
            row.spin.stop()
        self.working.stop()
        self.status.hide()
        if self.prog.text():
            self.prog.setText(self.prog.text().split(' · step')[0] + (f' · {d["seconds"]:.0f} s' if d.get('seconds') else ''))
        if d.get('stopped'):
            self._insert(label('Stopped. The conversation continues from before this question.', muted=True, small=True))
        bits = []
        if self._n_tools:
            bits.append(f'{self._n_tools} lookup' + ('s' if self._n_tools != 1 else ''))
        if d.get('seconds'):
            bits.append(f'{d["seconds"]:.1f} s')
        self.stats.setText(' · '.join(bits))
        self.b_copy.setVisible(any(t.strip() for t in self.texts))
        alt = self._alternative()
        if alt is not None and d.get('ok') is not None:
            self._alt = alt
            self.b_reask.setText(f'Re-ask with {PR.model_info(alt.provider, alt.model).label}')
            self.b_reask.setToolTip(f'Ask the same question again with {PR.model_info(alt.provider, alt.model).label} '
                                    f'on {PR.LABEL[alt.provider]} (a new answer below; consent and the daily cap '
                                    f'apply)')
            t = THEME.tok
            self.b_reask.setStyleSheet(f'QPushButton {{ border: 1px solid {t["hair"]}; border-radius: 9px; '
                                       f'padding: 0 8px; min-height: 18px; color: {t["ink2"]}; background: '
                                       f'transparent; }} QPushButton:hover {{ border-color: {t["ink"]}; }}')
            self.b_reask.show()
        if d.get('ok') and not d.get('stopped'):
            self._add_next_steps()
        self.v.addWidget(self.footer)
        self.footer.show()

    def _add_next_steps(self):
        """The model's next steps, then the local recommendations worked out again on the new state (the ones about
        what the user is doing first), without duplicates; at most five chips."""
        model = list(self.next_items)
        local = []
        rc = getattr(self.ctl, 'recommender', None)
        if rc is not None:
            rc.refresh()
            norm = lambda x: re.sub(r'\W+', ' ', str(x).lower()).strip()
            taken = {norm(r.title) for r in model} | {norm(r.prompt) for r in model}
            pool = rc.strip() + [r for r in rc.recs if r.base >= RC.SEVERITY['info'] * 0.6]
            for r in pool:
                if r.id not in {x.id for x in local} and norm(r.title) not in taken and norm(r.prompt or '-') not in taken:
                    local.append(r)
                if len(local) >= 2:
                    break
        items = (model + local)[:5]
        if not items:
            return
        self.next_steps = NextSteps(items)
        self.next_steps.act.connect(self.ctl.cta.emit)
        self.v.addWidget(self.next_steps)

    def _alternative(self):
        if not self.route:
            return None
        r = RT.Route(self.route['provider'], self.route['model'], self.route['tier'], self.route['reason'])
        return self.ctl.alternative(r) if self.route.get('auto') or self.route.get('reason') == 'reask' else None

    def _reask(self):
        alt = getattr(self, '_alt', None)
        if alt is not None:
            self.reask.emit(alt)

    def _copy(self):
        QApplication.clipboard().setText('\n\n'.join(t.strip() for t in self.texts if t.strip()))
        self.stats.setText('Copied')


# ============================================================================================ composer
class Composer(QFrame):
    send = pyqtSignal(str)
    stop = pyqtSignal()

    def __init__(self, ctl: AssistantController, parent=None):
        super().__init__(parent)
        self.ctl = ctl
        self.setObjectName('composer')
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 8, 6)
        v.setSpacing(4)
        self.edit = QPlainTextEdit()
        self.edit.setFrameShape(QFrame.Shape.NoFrame)
        self.edit.setPlaceholderText('Ask about this design…')
        self.edit.setFont(sans(12))
        self.edit.setTabChangesFocus(True)
        self.edit.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.edit.document().setDocumentMargin(2)
        self.edit.textChanged.connect(self._grow)
        self.edit.installEventFilter(self)
        v.addWidget(self.edit)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.agent = QPushButton('Agent')
        self.agent.setCheckable(True)
        self.agent.setCursor(Qt.CursorShape.PointingHandCursor)
        self.agent.setFont(sans(10))
        self.agent.setToolTip('Agent mode: describe a goal. The assistant plans, runs studies and searches on its '
                              'own, then proposes the best change it found. Larger budget; Esc stops it.')
        self.agent.toggled.connect(ctl.set_agent)
        row.addWidget(self.agent)
        self.ctx_lbl = QLabel('')
        self.ctx_lbl.setFont(sans(10))
        row.addWidget(self.ctx_lbl, 1)
        self.model_btn = QToolButton()
        self.model_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.model_btn.setFont(sans(10))
        self.model_btn.setToolTip('Model and reasoning effort')
        self.model_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.model_btn.setMenu(QMenu(self.model_btn))
        self.model_btn.menu().aboutToShow.connect(self._fill_menu)
        row.addWidget(self.model_btn)
        self.go = QToolButton()
        self.go.setFixedSize(26, 26)
        self.go.setIconSize(QSize(14, 14))
        self.go.setCursor(Qt.CursorShape.PointingHandCursor)
        self.go.clicked.connect(self._go)
        row.addWidget(self.go)
        v.addLayout(row)
        self.popup: SlashPopup | None = None
        self._grow()
        ctl.changed.connect(self.sync)
        ctl.agent_changed.connect(self._agent_changed)
        ctl.ctx.store.selection_changed.connect(self.sync)
        self.sync()

    def _agent_changed(self, on):
        self.agent.blockSignals(True)
        self.agent.setChecked(on)
        self.agent.blockSignals(False)
        self.sync()

    def eventFilter(self, obj, e):
        from PyQt6.QtCore import QEvent
        if obj is self.edit and e.type() == QEvent.Type.KeyPress:
            k, mods = e.key(), e.modifiers()
            pop = self.popup
            if pop is not None and pop.isVisible():
                if k in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                    pop.step(-1 if k == Qt.Key.Key_Up else 1)
                    return True
                if k in (Qt.Key.Key_Tab, Qt.Key.Key_Return, Qt.Key.Key_Enter) and pop.current():
                    self.edit.setPlainText(pop.current())
                    self.edit.moveCursor(self.edit.textCursor().MoveOperation.End)
                    pop.hide()
                    if not pop.current().endswith(' ') and k != Qt.Key.Key_Tab:
                        self._go()
                    return True
                if k == Qt.Key.Key_Escape:
                    pop.hide()
                    return True
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not mods & Qt.KeyboardModifier.ShiftModifier:
                self._go()
                return True
            if k == Qt.Key.Key_Escape and self.ctl.busy:
                self.stop.emit()
                return True
            if k == Qt.Key.Key_Up and not self.edit.toPlainText() and self.ctl.last_question:
                self.edit.setPlainText(self.ctl.last_question)
                self.edit.moveCursor(self.edit.textCursor().MoveOperation.End)
                return True
        return super().eventFilter(obj, e)

    def _go(self):
        if self.ctl.busy:
            self.stop.emit()
            return
        text = self.edit.toPlainText().strip()
        if text:
            self.send.emit(text)

    def take(self) -> str:
        t = self.edit.toPlainText()
        self.edit.clear()
        return t

    def _offline_text(self) -> bool:
        """/plan without a model set up: Vantage's own planner takes the study kinds."""
        return self.edit.toPlainText().lstrip().lower().startswith('/plan ')

    def _grow(self):
        fm = QFontMetricsF(self.edit.font())
        lines = max(1, min(8, int(self.edit.document().size().height())))
        self.edit.setFixedHeight(int(lines * fm.lineSpacing() + 10))
        if self.popup is not None:
            t = self.edit.toPlainText()
            self.popup.filter(t if t.startswith('/') and ' ' not in t and '\n' not in t else None)
        self.sync()

    def _fill_menu(self):
        m = self.model_btn.menu()
        m.clear()
        cur = self.ctl.model
        auto = self.ctl.auto
        a = m.addAction('Automatic    quick questions to a fast model, goals, plans and pictures to Claude Opus')
        a.setCheckable(True)
        a.setChecked(auto)
        a.triggered.connect(lambda on: self.ctl.set_option(auto=bool(on)))
        m.addSeparator()
        for mid in self.ctl.models():
            info = self.ctl.info(mid)
            a = m.addAction(f'{info.label}    {info.note}' if info.note else info.label)
            a.setCheckable(True)
            a.setChecked(mid == cur and not auto)
            a.triggered.connect(lambda _=False, x=mid: self.ctl.set_option(model=x, auto=False))
        info = self.ctl.info(cur)
        if info.efforts and self.ctl.provider == PR.CLAUDE:
            m.addSeparator()
            hdr = m.addAction('Thinking: adaptive · effort high when planning, medium for questions')
            hdr.setEnabled(False)
        elif info.efforts:
            m.addSeparator()
            hdr = m.addAction('Reasoning effort')
            hdr.setEnabled(False)
            for e in info.efforts:
                a = m.addAction('    ' + e.capitalize())
                a.setCheckable(True)
                a.setChecked(e == (self.ctl.effort if self.ctl.effort in info.efforts else info.default_effort))
                a.triggered.connect(lambda _=False, x=e: self.ctl.set_option(effort=x))
        m.addSeparator()
        a = m.addAction('Show the model\'s reasoning')
        a.setCheckable(True)
        a.setChecked(self.ctl.show_reasoning)
        a.toggled.connect(lambda on: self.ctl.set_option(show_reasoning=on))
        m.addAction('Assistant settings…', lambda: open_settings(self.ctl.ctx))

    def sync(self, *_):
        t = THEME.tok
        busy = self.ctl.busy
        self.go.setIcon(icons.icon('stop' if busy else 'send', 14, t['panel']))
        self.go.setToolTip('Stop  Esc' if busy else 'Send  Enter  (Shift+Enter for a new line)')
        has = bool(self.edit.toPlainText().strip())
        en = busy or (has and (self.ctl.ready or self._offline_text()))
        self.go.setEnabled(en)
        bg = t['ink'] if en else t['sel']
        self.go.setStyleSheet(f'QToolButton, QToolButton:disabled {{ background: {bg}; border: none; '
                              f'border-radius: 13px; min-width: 26px; min-height: 26px; }}'
                              f'QToolButton:hover {{ background: {t["ink2"]}; }}')
        info = self.ctl.info()
        eff = self.ctl.effort if self.ctl.effort in info.efforts else info.default_effort
        claude = self.ctl.provider == PR.CLAUDE
        if self.ctl.auto:
            self.model_btn.setText('Automatic  ▾')
            self.model_btn.setToolTip('Automatic model choice: each answer names the model that wrote it and why')
        else:
            self.model_btn.setText(info.label + (f' · {eff}' if info.efforts and not claude else '') + '  ▾')
            self.model_btn.setToolTip('Model and reasoning effort')
        self.model_btn.setStyleSheet(f'QToolButton {{ color: {t["ink2"]}; border: none; padding: 2px 4px; '
                                     f'border-radius: 3px; }} QToolButton:hover {{ background: {t["sel"]}; }}'
                                     f'QToolButton::menu-indicator {{ image: none; width: 0; }}')
        sel = self.ctl.ctx.store.selected_cams()
        if sel:
            dots = ' '.join(_cam_dot(c.slot, c.tag) for c in sel[:3]) + (' …' if len(sel) > 3 else '')
            self.ctx_lbl.setText(f'<span style="color:{t["muted"]}">Context</span>&nbsp; {dots}')
            self.ctx_lbl.setToolTip('The selected cameras are mentioned with your question')
        else:
            self.ctx_lbl.setText('')
        self.edit.setEnabled(True)
        on = self.ctl.agent_mode
        self.edit.setPlaceholderText(('Describe a goal, e.g. “no blind ground, at least 4 px/cm”…' if on else
                                      'Ask about this design…   / for commands') if self.ctl.ready
                                     else 'Set up the assistant first, or /plan a study (planned on this computer)')
        self.agent.setStyleSheet(
            f'QPushButton {{ border: 1px solid {t["ink"] if on else t["strong"]}; border-radius: 10px; padding: 1px 9px; '
            f'min-height: 18px; color: {t["panel"] if on else t["ink2"]}; background: {t["ink"] if on else "transparent"}; }}'
            f'QPushButton:hover {{ border-color: {t["ink"]}; }}')
        self.setStyleSheet(f'QFrame#composer {{ background: {t["raised"]}; border: 1px solid {t["strong"]}; '
                           f'border-radius: 8px; }} QPlainTextEdit {{ background: transparent; border: none; '
                           f'font-family: "IBM Plex Sans"; }}')


class SlashPopup(QFrame):
    """Commands that match what is typed after '/'."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName('slash')
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(0)
        self.items = []
        self.idx = 0
        self.labels = []
        for cmd, what, _ in SLASH:
            l = QLabel()
            l.setFont(sans(11))
            l.setTextFormat(Qt.TextFormat.RichText)
            l.setWordWrap(True)
            v.addWidget(l)
            self.labels.append(l)
        self.hide()

    def filter(self, text):
        if text is None:
            self.hide()
            return
        self.items = [x for x in SLASH if x[0].startswith(text.lower())]
        if not self.items:
            self.hide()
            return
        self.idx = min(self.idx, len(self.items) - 1)
        self._paint()
        self.show()
        self.raise_()

    def step(self, d):
        if self.items:
            self.idx = (self.idx + d) % len(self.items)
            self._paint()

    def current(self):
        return self.items[self.idx][2] if self.items and self.isVisible() else ''

    def _paint(self):
        t = THEME.tok
        self.setStyleSheet(_qss_frame('slash', t['raised'], t['strong'], 6))
        for i, l in enumerate(self.labels):
            if i < len(self.items):
                cmd, what, _ = self.items[i]
                bg = t['sel'] if i == self.idx else 'transparent'
                l.setText(f'<table width="100%" cellpadding="3" style="background:{bg}"><tr><td><b>{cmd}</b> '
                          f'<span style="color:{t["muted"]}">{html.escape(what)}</span></td></tr></table>')
                l.show()
            else:
                l.hide()
        self.adjustSize()
        par = self.parentWidget()
        comp = par.composer
        w = comp.width()
        self.setFixedWidth(w)
        self.adjustSize()
        pos = comp.mapTo(par, comp.rect().topLeft())
        self.move(pos.x(), pos.y() - self.height() - 4)
