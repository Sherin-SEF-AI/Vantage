"""Preferences ▸ Assistant (split out of assistant.py in round 18; assistant.py re-exports AssistantPrefs).

The provider, each provider's API key (kept in the system keyring, tested from here), the model, routing and the
spending limits. It is the one part of the Assistant that the Preferences dialog shows, and it changes with the
providers, so it lives apart from the dock.
"""
from __future__ import annotations

import html
import threading

from PyQt6.QtCore import QUrl, Qt, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLineEdit, QWidget

from ..assistant import client as C
from ..assistant import providers as PR
from ..assistant import routing as RT
from ..assistant import secrets as K
from .theme import THEME, mono
from .widgets import ScrubSpinBox, SegmentedControl, button, label, tool_button


# ============================================================================================ preferences
class AssistantPrefs(QWidget):
    """Preferences ▸ Assistant: turn it on, the provider (Groq or Claude), each provider's API key (tested), its model,
    the reasoning, Claude's refusal fallback, a daily token cap and the prices the cost estimate uses."""
    _tested = pyqtSignal(object)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.s = settings
        self.keys = {p: K.load(p) for p in PR.PROVIDERS}
        self.new_keys = {p: None for p in PR.PROVIDERS}      # None: unchanged, '': remove
        self.chosen_models = {PR.GROQ: str(self.s.value('assistant/model', C.DEFAULT_MODEL) or C.DEFAULT_MODEL),
                              PR.CLAUDE: str(self.s.value('assistant/claude_model', PR.CLAUDE_DEFAULT) or
                                             PR.CLAUDE_DEFAULT)}
        prov = str(self.s.value('assistant/provider', PR.GROQ) or PR.GROQ)
        self.prov = prov if prov in PR.PROVIDERS else PR.GROQ
        g = QGridLayout(self)
        g.setContentsMargins(14, 12, 14, 12)
        g.setVerticalSpacing(7)
        g.setHorizontalSpacing(10)
        r = 0

        def row(text, w, span=1):
            nonlocal r
            a = label(text, ink2=True)
            a.setFixedWidth(110)
            g.addWidget(a, r, 0, Qt.AlignmentFlag.AlignTop if span > 1 else Qt.AlignmentFlag.AlignVCenter)
            g.addWidget(w, r, 1, 1, 2)
            r += 1
        self.on = QCheckBox('Use the assistant')
        self.on.setChecked(self.s.value('assistant/enabled', False, type=bool))
        row('Assistant', self.on)
        self.provider = SegmentedControl([(PR.GROQ, 'Groq'), (PR.CLAUDE, 'Claude')], self.prov)
        self.provider.setToolTip('The cloud model the assistant and the Copilot use; each has its own key and models')
        self.provider.changed.connect(self._provider_changed)
        row('Provider', self.provider)
        self.sdk = label('', small=True, wrap=True)
        g.addWidget(self.sdk, r, 1, 1, 2)
        r += 1
        self.fresh = not self.s.contains('assistant/provider') and not self.s.contains('assistant/auto')
        self.auto = QCheckBox('Automatic: choose the model for each request')
        self.auto.setChecked(self.s.value('assistant/auto', False, type=bool) if self.s.contains('assistant/auto')
                             else RT.default_auto(self.fresh, {p: k[0] for p, k in self.keys.items()}))
        self._auto_touched = False
        self.auto.toggled.connect(self._auto_toggled)
        row('Model choice', self.auto)
        self.auto_note = label('Quick questions go to a fast model (GPT-OSS 120B on Groq, or Claude Sonnet 5.5 without '
                               'a Groq key); goals, Copilot plans, whole-rig optimisation and questions that need a '
                               'picture go to Claude Opus 5.5 (or the best model you have a key for, said once). '
                               'Decided on this machine from the request; each answer names its model and why, and '
                               'can be re-asked with the other. Each provider\'s key, consent and the daily cap apply '
                               'to each request; switching provider mid-conversation sends a short summary of it, '
                               'never the other provider\'s history.', muted=True, small=True, wrap=True)
        g.addWidget(self.auto_note, r, 1, 1, 2)
        r += 1
        kw = QWidget()
        kh = QHBoxLayout(kw)
        kh.setContentsMargins(0, 0, 0, 0)
        kh.setSpacing(6)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setFont(mono(11))
        self.key_edit.textEdited.connect(self._edited)
        self.eye = tool_button('eye', 'Show the key', checkable=True, size=24, icon_size=14)
        self.eye.toggled.connect(lambda on: self.key_edit.setEchoMode(QLineEdit.EchoMode.Normal if on else
                                                                      QLineEdit.EchoMode.Password))
        self.test = button('Test', None, None, 'Check the key with the provider and load the models it may use')
        self.test.clicked.connect(self._test)
        kh.addWidget(self.key_edit, 1)
        kh.addWidget(self.eye)
        kh.addWidget(self.test)
        row('API key', kw)
        self.key_note = label('', muted=True, small=True, wrap=True)
        self.key_note.setTextFormat(Qt.TextFormat.RichText)
        g.addWidget(self.key_note, r, 1, 1, 2)
        r += 1
        self.status = label('', small=True, wrap=True)
        g.addWidget(self.status, r, 1, 1, 2)
        r += 1
        self.model = QComboBox()
        self.model.setMinimumWidth(260)
        self.model.currentIndexChanged.connect(self._model_changed)
        row('Model', self.model)
        self.effort = SegmentedControl([('low', 'Low'), ('medium', 'Medium'), ('high', 'High')],
                                       str(self.s.value('assistant/effort', 'medium')))
        self.effort_row = r
        row('Reasoning', self.effort)
        self.effort_note = label('', muted=True, small=True, wrap=True)
        g.addWidget(self.effort_note, r, 1, 1, 2)
        r += 1
        self.show_r = QCheckBox("Show the model's reasoning in the answers")
        self.show_r.setChecked(self.s.value('assistant/show_reasoning', True, type=bool))
        g.addWidget(self.show_r, r, 1, 1, 2)
        r += 1
        self.fallbacks = QCheckBox('When Claude declines a request, retry it on Anthropic\'s recommended model '
                                   '(server-side fallback)')
        self.fallbacks.setChecked(self.s.value('assistant/claude_fallbacks', True, type=bool))
        self.fallbacks.setToolTip('fallbacks: "default" (beta server-side-fallback-2026-07-01): a request a safety '
                                  'classifier declines is re-run on the model Anthropic recommends for that category')
        g.addWidget(self.fallbacks, r, 1, 1, 2)
        r += 1
        cw = QWidget()
        ch = QHBoxLayout(cw)
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(6)
        self.cap = ScrubSpinBox('', 'plain', 0, 'k tokens', step=10.0, width=130)
        self.cap.setRange(0, 100000)
        try:
            cap = int(self.s.value('assistant/daily_cap', 0) or 0)
        except (TypeError, ValueError):
            cap = 0
        self.cap.set_value(cap / 1000.0)
        ch.addWidget(self.cap)
        ch.addWidget(label('a day, all providers (0: no cap)', muted=True, small=True), 1)
        row('Daily cap', cw)
        from ..assistant import ledger as LG
        mw = QWidget()
        mh = QHBoxLayout(mw)
        mh.setContentsMargins(0, 0, 0, 0)
        mh.setSpacing(6)
        self.month_cap = ScrubSpinBox('', 'plain', 2, '$', step=1.0, width=130)
        self.month_cap.setRange(0, 100000)
        self.month_cap.set_value(float(LG.cap() or 0.0))
        self.month_cap.setToolTip('When the estimated spend of the UTC month reaches this, further questions are '
                                  'refused before they are sent; a warning from 80 %. An estimate from the cost '
                                  'ledger, not your provider\'s bill.')
        mh.addWidget(self.month_cap)
        mh.addWidget(label('a month, estimated (0: no cap). ' + (LG.month_line() or 'Nothing recorded this month.'),
                           muted=True, small=True), 1)
        row('Monthly cap', mw)
        pw = QWidget()
        ph = QHBoxLayout(pw)
        ph.setContentsMargins(0, 0, 0, 0)
        ph.setSpacing(6)
        self.price_in = ScrubSpinBox('', 'plain', 3, '$ in', step=0.01, width=110)
        self.price_out = ScrubSpinBox('', 'plain', 3, '$ out', step=0.01, width=110)
        for w, k in ((self.price_in, 'assistant/groq_price_in'), (self.price_out, 'assistant/groq_price_out')):
            w.setRange(0, 1000)
            try:
                w.set_value(float(self.s.value(k, 0) or 0))
            except (TypeError, ValueError):
                w.set_value(0.0)
            ph.addWidget(w)
        ph.addWidget(label('per million tokens, for the cost line (0: not estimated)', muted=True, small=True), 1)
        row('Groq prices', pw)
        self.price_note = label('Claude\'s prices are built in: ' + '; '.join(
            f'{PR.CLAUDE_MODELS[m].label} ${p["input"]:g} in, ${p["output"]:g} out, cache reads ${p["cache_read"]:g}'
            for m, p in PR.PRICES.items()) + f' per million tokens ({PR.PRICE_SOURCE[PR.CLAUDE]}).',
            muted=True, small=True, wrap=True)
        g.addWidget(self.price_note, r, 1, 1, 2)
        r += 1
        g.addWidget(label('What is sent', ink2=True), r, 0, Qt.AlignmentFlag.AlignTop)
        self.sent_note = label('', muted=True, small=True, wrap=True)
        g.addWidget(self.sent_note, r, 1, 1, 2)
        r += 1
        g.setRowStretch(r, 1)
        g.setColumnStretch(1, 1)
        self._tested.connect(self._on_tested)
        self._provider_changed(self.prov)

    def _auto_toggled(self, on):
        self._auto_touched = True

    # ---------------------------------------------------------------- the provider shown
    @property
    def key(self):
        return self.keys[self.prov][0]

    @property
    def source(self):
        return self.keys[self.prov][1]

    @property
    def _new_key(self):
        return self.new_keys[self.prov]

    def _provider_changed(self, prov):
        if self.model.count():
            self.chosen_models[self.prov] = self.model.currentData() or self.chosen_models[self.prov]
        self.prov = prov if prov in PR.PROVIDERS else PR.GROQ
        claude = self.prov == PR.CLAUDE
        self.key_edit.clear()
        self.key_edit.setPlaceholderText(PR.KEY_HINT[self.prov])
        self.status.setText('')
        ok = PR.claude_available()
        self.sdk.setVisible(claude)
        self.sdk.setText(('<span style="color:%s">●</span> Anthropic\'s Python SDK is installed.' %
                          THEME.color('good').name()) if ok else
                         ('<span style="color:%s">●</span> %s' % (THEME.color('warning').name(), html.escape(PR.INSTALL))))
        self.fallbacks.setVisible(claude)
        self.test.setEnabled(not claude or ok)
        who = PR.LABEL[self.prov]
        pics = ('With Claude also the pictures the assistant draws from the analysis with its look tool (the coverage '
                'map, a camera\'s synthetic view; shown in the conversation as what the model saw), inside a '
                'question you send, like any other tool result. ') if claude else \
            ('Pictures need Claude: Groq\'s models here do not take images, so on Groq the assistant works from '
             'the figures. ')
        self.sent_note.setText(f'With each question: your words, camera poses, lens and module names, plan settings, '
                               f'the design log and the analysis figures the assistant looks up (each lookup is shown '
                               f'in the conversation; the panel\'s More ▸ What was sent shows the last request). '
                               f'{pics}Never the vehicle model file, photos, recordings, point clouds, keys, stream '
                               f'passwords, the automation command or this computer\'s folders. {who} processes them '
                               f'under its own terms; the first question to each provider asks once.')
        self._fill_models()
        self._key_ui()

    def _key_ui(self):
        a = f'style="color:{THEME.tok["ink2"]}"'
        link = f'<a {a} href="{PR.KEYS_URL[self.prov]}">Create a key ({PR.LABEL[self.prov]}) ↗</a>'
        env = K.env_name(self.prov)
        if self._new_key == '':
            self.key_edit.clear()
            self.key_note.setText('The key will be removed when you apply. · ' + link)
        elif self.source == 'environment':
            self.key_edit.setPlaceholderText(f'Set by {env}: {K.mask(self.key)}')
            self.key_note.setText(f'The {env} environment variable takes precedence over a saved key. · ' + link)
        elif self.key and self._new_key is None:
            self.key_edit.setPlaceholderText(f'Saved: {K.mask(self.key)}  (type to replace)')
            self.key_note.setText(f'Saved {K.sources(self.prov).get(self.source, "")}. · '
                                  f'<a {a} href="remove">Remove the key</a> · ' + link)
        else:
            self.key_edit.setPlaceholderText(PR.KEY_HINT[self.prov])
            self.key_note.setText('Stored in the system keyring when there is one, otherwise in a private file in '
                                  'your settings folder; never in projects. · ' + link)
        self.key_note.setOpenExternalLinks(False)
        try:
            self.key_note.linkActivated.disconnect()
        except TypeError:
            pass
        self.key_note.linkActivated.connect(self._link)

    def _link(self, href):
        if href == 'remove':
            self.new_keys[self.prov] = ''
            self._key_ui()
        else:
            QDesktopServices.openUrl(QUrl(href))

    def _edited(self, text):
        self.new_keys[self.prov] = K.clean(text) or None
        self.status.setText('')

    def current_key(self):
        if self._new_key == '':
            return None
        return self._new_key or self.key

    def _fill_models(self, ids=None):
        cur = self.chosen_models[self.prov]
        if self.prov == PR.CLAUDE:
            ids = ids or list(PR.CLAUDE_MODELS)
        else:
            v = self.s.value('assistant/models', [])
            ids = ids or ([v] if isinstance(v, str) else list(v or [])) or list(C.KNOWN)
        if cur not in ids and (self.prov == PR.GROQ or cur in PR.CLAUDE_MODELS):
            ids = [cur] + list(ids)
        ids = sorted(dict.fromkeys(ids), key=lambda i: (PR.model_info(self.prov, i).rank, i))
        self.model.blockSignals(True)
        self.model.clear()
        for i in ids:
            info = PR.model_info(self.prov, i)
            self.model.addItem(f'{info.label}  —  {info.note}' if info.note else info.label, i)
        self.model.setCurrentIndex(max(0, self.model.findData(cur)))
        self.model.blockSignals(False)
        self._model_changed()

    def _model_changed(self, *_):
        mid = self.model.currentData() or PR.default_model(self.prov)
        self.chosen_models[self.prov] = mid
        info = PR.model_info(self.prov, mid)
        claude = self.prov == PR.CLAUDE
        opts = [(e, e.capitalize()) for e in info.efforts] if info.efforts and not claude else [('medium', 'Medium')]
        cur = self.effort.value()
        lay = self.layout()
        new = SegmentedControl(opts, cur if cur in dict(opts) else (info.default_effort or opts[0][0]))
        lay.replaceWidget(self.effort, new)
        self.effort.hide()
        self.effort.setParent(None)
        self.effort.deleteLater()
        self.effort = new
        new.setEnabled(bool(info.efforts) and not claude)
        new.setVisible(not claude)
        new.setToolTip('' if info.efforts else 'This model does not take a reasoning effort')
        self.effort_note.setVisible(claude)
        self.effort_note.setText('Adaptive thinking (always on): effort high when the Copilot plans a run, medium '
                                 'for questions.')

    def _test(self):
        key = self.current_key()
        if not key:
            self.status.setText('Enter a key first.')
            return
        self.test.setEnabled(False)
        prov = self.prov
        self.status.setText(f'Checking the key with {PR.LABEL[prov]}…')

        def work():
            try:
                if prov == PR.CLAUDE:
                    import anthropic
                    from ..assistant import claude as CL
                    cl = anthropic.Anthropic(api_key=key, base_url=CL.base_url(), timeout=20.0, max_retries=0)
                    ids = [m.id for m in cl.models.list()]
                    ids = [i for i in ids if i in PR.CLAUDE_MODELS] or ids
                else:
                    ids = C.Client(key, timeout=20).models()
                self._emit(('ok', prov, ids))
            except C.ApiError as e:
                self._emit(('err', prov, e.message))
            except Exception as e:
                msg = str(e)
                try:
                    from ..assistant import claude as CL
                    msg = CL.map_error(e).message if CL.anthropic is not None and \
                        isinstance(e, CL.anthropic.AnthropicError) else msg
                except Exception:                           # noqa: BLE001 — the error's own text is shown instead
                    pass
                self._emit(('err', prov, msg))
        threading.Thread(target=work, daemon=True).start()

    def _emit(self, v):
        try:
            self._tested.emit(v)
        except RuntimeError:
            pass

    def _on_tested(self, v):
        self.test.setEnabled(True)
        kind, prov, val = v
        if prov != self.prov:
            return
        if kind == 'ok':
            col = THEME.color('good').name()
            self.status.setText(f'<span style="color:{col}">●</span> Connected · {len(val)} chat models available')
            if val and prov == PR.GROQ:
                self.s.setValue('assistant/models', val)
                self._fill_models(val)
            elif val:
                self._fill_models([i for i in val if i in PR.CLAUDE_MODELS] or None)
        else:
            col = THEME.color('critical').name()
            self.status.setText(f'<span style="color:{col}">●</span> {html.escape(val)}')

    def apply(self):
        self.chosen_models[self.prov] = self.model.currentData() or self.chosen_models[self.prov]
        self.s.setValue('assistant/enabled', self.on.isChecked())
        if self._auto_touched or self.s.contains('assistant/auto'):
            auto = self.auto.isChecked()
        else:                              # untouched on a new installation: on when both keys exist after this
            after = {p: (None if self.new_keys[p] == '' else self.new_keys[p] or self.keys[p][0])
                     for p in PR.PROVIDERS}
            auto = RT.default_auto(self.fresh, after)
        self.s.setValue('assistant/auto', bool(auto))
        self.s.setValue('assistant/provider', self.prov)
        self.s.setValue('assistant/model', self.chosen_models[PR.GROQ] or C.DEFAULT_MODEL)
        self.s.setValue('assistant/claude_model', self.chosen_models[PR.CLAUDE] or PR.CLAUDE_DEFAULT)
        if self.prov == PR.GROQ:
            self.s.setValue('assistant/effort', self.effort.value())
        self.s.setValue('assistant/show_reasoning', self.show_r.isChecked())
        self.s.setValue('assistant/claude_fallbacks', self.fallbacks.isChecked())
        self.s.setValue('assistant/daily_cap', int(round(self.cap.value() * 1000)))
        self.s.setValue('assistant/groq_price_in', float(self.price_in.value()))
        self.s.setValue('assistant/groq_price_out', float(self.price_out.value()))
        from ..assistant import ledger as LG       # the cost ledger: the monthly cap, and Groq's prices to estimate with
        LG.set_cap(float(self.month_cap.value()))
        pi, po = float(self.price_in.value()), float(self.price_out.value())
        LG.set_groq_prices({'input': pi, 'output': po} if pi > 0 and po > 0 else None)
        for p, k in self.new_keys.items():
            if k == '':
                K.delete(p)
            elif k:
                K.save(k, p)
