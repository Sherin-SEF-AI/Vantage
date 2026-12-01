"""The cards a model's proposals appear as in the chat (split out of assistant.py in round 18; re-exported there).

PlanCard and ProposalCard (a camera change with its predicted effect: apply or discard), CopilotCard (a plan with
every value and where it came from, warnings, estimate, Approve and run; plan_rows and change_lines make its text),
ConsentCard (what is sent to the provider, before the first message), LogProposalCard (a design-log entry to keep)
and Notice. Each card talks to the controller; none knows the panel.
"""
from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QVBoxLayout,
                             QWidget)

from ..assistant import copilot as CP
from ..assistant import memory as M
from ..assistant import providers as PR
from . import icons
from .theme import THEME, mono, sans
from .widgets import ScrubSpinBox, button, label
from .assistant_widgets import _cam_dot, _num, _qss_frame
from .assistant_recs import NextSteps, plan_chips

if TYPE_CHECKING:                       # names in annotations only: the controller imports this module's parts
    from ..assistant import tools as T
    from .assistant_controller import AssistantController


class PlanCard(QFrame):
    """The agent's plan as a live checklist."""
    MARK = {'pending': ('○', 'muted'), 'in_progress': ('◐', 'ink'), 'done': ('✓', 'good'), 'skipped': ('–', 'muted')}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('plan')
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(10, 8, 10, 8)
        self.v.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(6)
        t = QLabel('Plan')
        t.setFont(sans(11, QFont.Weight.DemiBold))
        head.addWidget(t)
        self.count = label('', muted=True, small=True)
        head.addWidget(self.count, 1)
        self.v.addLayout(head)
        self.rows = []
        tok = THEME.tok
        self.setStyleSheet(_qss_frame('plan', tok['panel'], tok['strong'], 6))

    def set_steps(self, steps):
        for r in self.rows:
            r.hide()
            r.setParent(None)
            r.deleteLater()
        self.rows = []
        tok = THEME.tok
        for st in steps:
            mark, col = self.MARK.get(st['status'], self.MARK['pending'])
            colour = THEME.color(col).name() if col in ('good',) else tok[col]
            text = html.escape(st['step'])
            if st['status'] == 'skipped':
                text = f'<s>{text}</s>'
            weight = 'font-weight:600;' if st['status'] == 'in_progress' else ''
            ink = tok['muted'] if st['status'] in ('done', 'skipped') else tok['ink']
            w = QLabel(f'<table cellspacing="0" cellpadding="0"><tr><td width="16" style="color:{colour}">{mark}</td>'
                       f'<td style="color:{ink};{weight}">{text}</td></tr></table>')
            w.setWordWrap(True)
            w.setFont(sans(11))
            self.v.addWidget(w)
            self.rows.append(w)
        done = sum(1 for st in steps if st['status'] in ('done', 'skipped'))
        self.count.setText(f'{done} of {len(steps)}')


class ProposalCard(QFrame):
    """A proposed change with its predicted effect; Apply makes it one undo step."""

    def __init__(self, ctl: AssistantController, prop: T.Proposal, parent=None):
        super().__init__(parent)
        self.ctl, self.prop = ctl, prop
        self.setObjectName('proposal')
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        ico = QLabel()
        ico.setPixmap(icons.pixmap('sparkle', THEME.tok['ink'], 14))
        head.addWidget(ico)
        t = QLabel(html.escape(prop.title))
        t.setFont(sans(12, QFont.Weight.DemiBold))
        t.setWordWrap(True)
        head.addWidget(t, 1)
        self.badge = QLabel('Proposal')
        self.badge.setFont(sans(10, QFont.Weight.DemiBold))
        head.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(head)
        if prop.rationale:
            r = QLabel(html.escape(prop.rationale))
            r.setWordWrap(True)
            r.setFont(sans(11))
            r.setProperty('ink2', True)
            v.addWidget(r)
        # the changes
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(3)
        for c, text in enumerate(('Camera', 'Change', 'Now', 'Proposed')):
            h = label(text, muted=True, small=True)
            g.addWidget(h, 0, c, Qt.AlignmentFlag.AlignRight if c >= 2 else Qt.AlignmentFlag.AlignLeft)
        for i, r in enumerate(prop.rows, 1):
            kind = r.get('kind', 'camera')
            cam = QLabel(_cam_dot(r['slot'], r['camera']) if kind in ('camera', 'add') else
                         f'<b>{html.escape(r["label"] if kind == "seam" else "Project")}</b>')
            cam.setFont(sans(11))
            g.addWidget(cam, i, 0)
            what = r['prop'] + (f'  ·  mirrors {r["mirrored_from"]}' if r.get('mirrored_from') else '')
            wl = label(what, ink2=True, small=True, wrap=True)
            wl.setMinimumWidth(40)
            g.addWidget(wl, i, 1)
            for c, val in ((2, r['before']), (3, r['after'])):
                if isinstance(val, (int, float)) and r['unit'] == 'm':
                    text = f'{val:.3f} m'
                elif isinstance(val, (int, float)) and r['unit'] == '°':
                    text = f'{val:.1f}°'
                elif isinstance(val, (int, float)) and r['unit']:
                    text = f'{val:g} {r["unit"]}'
                else:
                    text = str(val)
                w = QLabel(text)
                w.setFont(mono(11))
                g.addWidget(w, i, c, Qt.AlignmentFlag.AlignRight)
            if isinstance(r['before'], (int, float)) and isinstance(r['after'], (int, float)) and r['unit']:
                d = r['after'] - r['before']
                dt = (f'{d * 1000:+.0f} mm' if r['unit'] == 'm' and r.get('kind', 'camera') == 'camera' else
                      f'{d:+.2f} m' if r['unit'] == 'm' else f'{d:+.1f}°' if r['unit'] == '°' else f'{d:+g}')
                dl = QLabel(dt)
                dl.setFont(mono(10))
                dl.setProperty('muted', True)
                g.addWidget(dl, i, 4, Qt.AlignmentFlag.AlignRight)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        v.addWidget(self._hair())
        # predicted effect
        e = QGridLayout()
        e.setHorizontalSpacing(12)
        e.setVerticalSpacing(3)
        e.addWidget(label('Predicted effect', muted=True, small=True), 0, 0)
        for c, text in ((1, 'Now'), (2, 'After')):
            e.addWidget(label(text, muted=True, small=True), 0, c, Qt.AlignmentFlag.AlignRight)
        row = 1
        for ef in prop.effects:
            if ef['better'] is None and ef['key'] not in ('blind_m2', 'min_density'):
                continue
            el = label(ef['label'], ink2=True, small=True, wrap=True)
            el.setMinimumWidth(60)
            e.addWidget(el, row, 0)
            for c, val in ((1, ef['before']), (2, ef['after'])):
                w = QLabel(_num(val, ef['unit']))
                w.setFont(mono(11))
                e.addWidget(w, row, c, Qt.AlignmentFlag.AlignRight)
            if ef['better'] is not None:
                col = THEME.color('good' if ef['better'] else 'critical').name()
                arrow = '▲' if ef['after'] > ef['before'] else '▼'
                m = QLabel(f'<span style="color:{col}">{arrow}</span>')
                e.addWidget(m, row, 3)
            row += 1
        if prop.issues_before != prop.issues_after:
            e.addWidget(label('Issues', ink2=True, small=True), row, 0)
            for c, val in ((1, prop.issues_before), (2, prop.issues_after)):
                w = QLabel(str(val))
                w.setFont(mono(11))
                e.addWidget(w, row, c, Qt.AlignmentFlag.AlignRight)
            col = THEME.color('good' if prop.issues_after < prop.issues_before else 'critical').name()
            e.addWidget(QLabel(f'<span style="color:{col}">{"▼" if prop.issues_after < prop.issues_before else "▲"}'
                               f'</span>'), row, 3)
        e.setColumnStretch(0, 1)
        v.addLayout(e)
        # actions
        self.note = label('', small=True, wrap=True)
        self.note.hide()
        v.addWidget(self.note)
        self.measured = label('', small=True, wrap=True)
        self.measured.hide()
        v.addWidget(self.measured)
        b = QHBoxLayout()
        b.setSpacing(6)
        self.state_lbl = label('', muted=True, small=True)
        b.addWidget(self.state_lbl, 1)
        self.b_discard = button('Discard', 'ghost')
        self.b_discard.clicked.connect(lambda: ctl.discard(prop.id))
        self.b_apply = button('Apply', 'primary')
        self.b_apply.setToolTip('Apply these changes as one step (Edit ▸ Undo reverts it)')
        self.b_apply.clicked.connect(self._apply)
        self.b_variant = button('As new variant', None, 'copy',
                                'Apply to a copy of this variant and switch to it; the original stays as it is '
                                '(Analysis ▸ Compare shows them side by side)')
        self.b_variant.clicked.connect(lambda: self._apply(as_variant=True))
        self.b_undo = button('Undo', 'ghost', 'undo')
        self.b_undo.clicked.connect(lambda: ctl.undo(prop.id))
        for w in (self.b_undo, self.b_discard, self.b_variant, self.b_apply):
            b.addWidget(w)
        v.addLayout(b)
        self._force = False
        ctl.proposal_state.connect(self._sync)
        ctl.ctx.store.undo.indexChanged.connect(lambda *_: self._sync(prop.id))
        self._restyle()
        self._sync(prop.id)

    def _show_measured(self, m):
        if not m:
            self.measured.hide()
            return
        pred = {ef['key']: ef['after'] for ef in self.prop.effects}
        tok = THEME.tok
        parts, off = [], []
        for key, lab, unit, tol in (('blind_m2', 'blind ground', 'm²', 0.003), ('min_density', 'minimum density', 'px/cm', 0.05),
                                    ('covered_pct', 'covered', '%', 0.05)):
            if key in m:
                parts.append(f'{lab} {_num(m[key], unit)}')
                if key in pred and abs(m[key] - pred[key]) > tol:
                    off.append(f'{lab} predicted {_num(pred[key], unit)}')
        ok = not off
        col = THEME.color('good' if ok else 'warning').name()
        verdict = 'as predicted' if ok else 'differs: ' + ', '.join(off)
        self.measured.setText(f'<span style="color:{col}">{"✓" if ok else "!"}</span> '
                              f'<span style="color:{tok["ink2"]}">Measured after applying: {", ".join(parts)} · '
                              f'{verdict}</span>')
        self.measured.show()

    @staticmethod
    def _hair():
        f = QFrame()
        f.setFixedHeight(1)
        f.setStyleSheet(f'background: {THEME.tok["hair"]};')
        return f

    def _restyle(self):
        t = THEME.tok
        self.setStyleSheet(_qss_frame('proposal', t['raised'], t['strong'], 6))
        self.badge.setStyleSheet(f'color: {t["ink2"]}; border: 1px solid {t["strong"]}; border-radius: 3px; '
                                 f'padding: 0 5px;')

    def _apply(self, as_variant=False):
        why = self.ctl.apply(self.prop.id, force=self._force, as_variant=as_variant)
        if why == 'stale':
            self._force = True
            self.note.setText('The design changed since this was proposed. Apply sets the proposed values anyway.')
            self.note.show()
            self.b_apply.setText('Apply anyway')
        elif why == 'locked':
            self.note.setText('A camera in this proposal is locked. Unlock it to apply.')
            self.note.show()
        elif why == 'missing':
            self.note.setText('A camera in this proposal is not in the current variant.')
            self.note.show()
        elif why == 'full':
            self.note.setText('The rig already has as many cameras as the recorder takes; remove one to add this.')
            self.note.show()

    def _sync(self, pid):
        if pid != self.prop.id:
            return
        try:
            self._sync_now(pid)
        except RuntimeError:            # the window is closing
            pass

    def _sync_now(self, pid):
        st = self.ctl.proposals.get(pid, {}).get('state', 'discarded')
        pending = st == 'pending'
        e = self.ctl.proposals.get(pid, {})
        self.b_apply.setVisible(pending)
        self.b_discard.setVisible(pending)
        self.b_variant.setVisible(pending and not self.prop.settings and bool(self.prop.targets or self.prop.seams))
        self.b_undo.setVisible(st == 'applied' and self.ctl.can_undo(pid))
        self._show_measured(e.get('measured') if st == 'applied' else None)
        if st == 'applied':
            self.state_lbl.setText('Applied as a new variant' if e.get('as_variant') else 'Applied · one undo step')
            self.badge.setText('Applied')
            self.note.hide()
        elif st == 'discarded':
            self.state_lbl.setText('Discarded')
            self.badge.setText('Discarded')
        else:
            self.state_lbl.setText('Nothing changes until you apply it.')
            self.badge.setText('Proposal')
            self.b_apply.setText('Apply anyway' if self._force else 'Apply')
        self.setEnabled(True)


# ============================================================================================ the Copilot's plan card
SOURCE_LABEL = {'request': 'your request', 'default': 'default', 'copilot': 'chosen by the Copilot',
                'limit': 'forced by a limit', 'unused': 'not used'}
# an approval belongs to this computer and this project file (copilot.approval_state): said plainly when it does not
ELSEWHERE_TEXT = ('Approved elsewhere: on another computer, for another project file (this one was copied, moved or '
                  'saved under a new name since), or before approvals named their project. Nothing of it runs until '
                  'you approve it again here.')
STATUS_LABEL = {'draft': 'Plan · needs your approval', 'approved': 'Approved', 'running': 'Running', 'done': 'Done',
                'failed': 'Failed', 'cancelled': 'Stopped', 'rejected': 'Rejected', 'superseded': 'Superseded'}


def _sections(kind):
    """[(section, [keys or key prefixes])] for the plan card's table (the CARLA page's own groups for a drive)."""
    if kind == 'carla_run':
        from .workspaces.sim_ws import FIELDS, TOGGLES
        groups = {}
        for g, key, *_ in FIELDS:
            groups.setdefault(g, []).append(key)
        for g, rows in TOGGLES.items():
            groups.setdefault(g, []).extend(k for k, *_ in rows)
        groups.setdefault('Cameras', []).extend(['camera_rate', 'exposure', 'channel_names'])
        groups.setdefault('Server', []).extend(['quality', 'timeout_s'])
        out = [('World', ['town', 'weather', 'vehicle'])]
        out += [('Scenario', groups.pop('Scenario', []) + ['scenario.', 'actors'])]
        out += [('Faults', ['faults']), ('Ground truth', ['ground_truth.'])]
        out += [(g, ks) for g, ks in groups.items()]
        return out
    if kind in CP.STUDY_KINDS:                       # the plan-only options first: where the inputs come from
        return [('Plan', list(CP.STUDY_EXTRAS[kind])), ('Settings', [])]
    return [('Settings', [])]


def _field_labels(kind) -> dict:
    """{flat key: (label, unit, scale)}: the page's own labels and units where it has them."""
    if kind == 'carla_run':
        from ..sim import carla_bridge as CB
        from .workspaces.sim_ws import FIELDS, GT_TOGGLES, SCENARIO_LABELS, TOGGLES
        out = {key: (label, unit, scale) for _g, key, label, unit, _d, _st, scale, *_ in FIELDS}
        for rows in TOGGLES.values():
            for key, label, *_ in rows:
                out[key] = (label, '', 1.0)
        for key, label, _tip in GT_TOGGLES:
            out[f'ground_truth.{key}'] = (label, '', 1.0)
        for _name, (_lab, _about, params) in CB.SCENARIOS.items():
            for k, spec in params.items():
                out.setdefault(f'scenario.params.{k}', (SCENARIO_LABELS.get(k, CP._human(k).capitalize()),
                                                        spec[4] if spec[0] == 'num' else '', 1.0))
        out.update({'town': ('Town', '', 1.0), 'weather': ('Weather', '', 1.0), 'vehicle': ('Vehicle', '', 1.0),
                    'scenario.name': ('Scenario', '', 1.0), 'faults': ('Faults', '', 1.0),
                    'actors': ('Actors', '', 1.0)})
        return out
    if kind == 'experiment':
        from .workspaces.experiments_ws import DESIGN_FIELDS
        out = {key: (label, '', 1.0) for key, label, *_ in DESIGN_FIELDS}
        out.update({'name': ('Name', '', 1.0), 'variant': ('Variant', '', 1.0), 'factors': ('Factors', '', 1.0),
                    'responses': ('Responses', '', 1.0), 'design': ('Design', '', 1.0)})
        return out
    if kind == 'carla_live':
        return {'cameras': ('Cameras', '', 1.0), 'scale': ('Render', '%', 100.0), 'duration_s': ('Duration', 's', 1.0),
                'faults': ('Faults', '', 1.0)}
    return {}


def _label_of(labels, key):
    return labels.get(key, (key.split('.')[-1].replace('_', ' ').capitalize(), '', 1.0))


def _fmt(v, unit='', scale=1.0, kind='', key='', project=None) -> str:
    """A value as the card shows it: in words (copilot.value_text), never raw JSON."""
    return CP.value_text(kind, key, v, project, unit, scale)


def change_lines(plan: CP.Plan, project=None) -> list:
    """One line per changed setting in words ('Traffic 30 → 20 vehicles'; for a list, what was added or removed)."""
    out = []
    many = len(plan.steps) > 1
    for d in plan.diff:
        pre = f'Step {d["step"] + 1} · ' if many else ''
        if 'added' in d:
            out.append(f'Step {d["step"] + 1} added: {CP.KIND_LABEL.get(d["added"], d["added"])}')
            continue
        if 'removed' in d:
            out.append(f'Step {d["step"] + 1} removed: {CP.KIND_LABEL.get(d["removed"], d["removed"])}')
            continue
        st = plan.steps[d['step']] if d['step'] < len(plan.steps) else None
        kind = st.kind if st is not None else ''
        lab, unit, scale = _label_of(_field_labels(kind), d['key'])
        u = CP.unused_of(d['key'], CP.unused(kind, st.settings, project)) if st is not None else None
        out.append(pre + CP.change_text(kind, d['key'], d['before'], d['after'], project, lab, unit, scale)
                   + (f' ({u[0]})' if u else ''))
    return out


def plan_rows(step: CP.Step, project=None) -> list:
    """[(section, key, label, value text, source, reason)] grouped by section, the page's own labels where it has
    them, every value in words. Settings the step does not use (another design's, a free drive's traffic in a
    scenario) come last, in their own section, with source 'unused' and why."""
    flat = CP.flatten(step.settings)
    if step.kind == 'carla_run':
        from ..sim import carla_bridge as CB
        sc = step.settings.get('scenario') or {}
        full = CB.clean_scenario(sc.get('name'), sc.get('params'))[0]['params']
        for k, v in full.items():
            flat.setdefault(f'scenario.params.{k}', v)
        flat.pop('scenario.params', None)
    labels = _field_labels(step.kind)
    secs = _sections(step.kind)
    used, rows = set(), []
    for sec, keys in secs:
        for k in sorted(flat, key=lambda x: (next((i for i, kk in enumerate(keys) if x == kk or (kk.endswith('.') and
                                                                                             x.startswith(kk))), 99), x)):
            if k in used or not any(k == kk or (kk.endswith('.') and k.startswith(kk)) for kk in keys):
                continue
            used.add(k)
            rows.append((sec, k, flat[k]))
    for k in flat:
        if k not in used:
            sec = k.split('.')[0].replace('_', ' ').capitalize() if '.' in k else 'Settings'
            rows.append((sec, k, flat[k]))
    out, later = [], []
    un = CP.unused(step.kind, step.settings, project)
    for sec, k, v in rows:
        lab, unit, scale = _label_of(labels, k)
        src = step.sources.get(k) or step.sources.get(k.split('.')[0]) or {'source': 'default', 'reason': ''}
        text = _fmt(v, unit, scale, step.kind, k, project)
        u = CP.unused_of(k, un)
        if u is not None:
            later.append((u[0][:1].upper() + u[0][1:], k, lab, text, 'unused', u[1]))
        else:
            out.append((sec, k, lab, text, src.get('source', 'default'), src.get('reason', '')))
    return out + sorted(later, key=lambda r: r[0])


class CopilotCard(QFrame):
    """A plan: the summary, the steps, every value with where it came from (editable in place, the page's own rules
    checking it), the warnings and the estimate, the changes from the previous version; Approve and run, Open on its
    page, Reject."""

    def __init__(self, ctl: AssistantController, plan: CP.Plan, parent=None):
        super().__init__(parent)
        self.ctl, self.plan = ctl, plan
        self.setObjectName('copilot')
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(12, 10, 12, 10)
        self.v.setSpacing(7)
        head = QHBoxLayout()
        head.setSpacing(8)
        ico = QLabel()
        ico.setPixmap(icons.pixmap('sparkle', THEME.tok['ink'], 14))
        head.addWidget(ico)
        self.title = QLabel('')
        self.title.setFont(sans(12, QFont.Weight.DemiBold))
        self.title.setWordWrap(True)
        head.addWidget(self.title, 1)
        self.badge = QLabel('')
        self.badge.setFont(sans(10, QFont.Weight.DemiBold))
        head.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignTop)
        self.v.addLayout(head)
        self.body = QWidget()
        self.bv = QVBoxLayout(self.body)
        self.bv.setContentsMargins(0, 0, 0, 0)
        self.bv.setSpacing(6)
        self.v.addWidget(self.body)
        self.note = label('', small=True, wrap=True)
        self.note.hide()
        self.v.addWidget(self.note)
        b = QHBoxLayout()
        b.setSpacing(6)
        self.state_lbl = label('', muted=True, small=True, wrap=True)
        b.addWidget(self.state_lbl, 1)
        self.b_reject = button('Reject', 'ghost')
        self.b_reject.clicked.connect(self.reject)
        self.b_open = button('Open on its page', 'ghost', None, 'Fill the page\'s fields with this plan as one undo '
                                                             'step; nothing runs')
        self.b_open.clicked.connect(self.open_on_page)
        self.b_stop = button('Stop', 'ghost', 'stop')
        self.b_stop.clicked.connect(ctl.stop_plan)
        self.b_approve = button('Approve and run', 'primary', None, 'Check it again, record your approval in the '
                                                                     'project and run each step on its page')
        self.b_approve.clicked.connect(self.approve)
        self.b_here = button('Approve here', 'primary', None, 'Check the plan again and record your approval on this '
                                                               'computer, for this project file; nothing runs yet')
        self.b_here.clicked.connect(self.approve_here)
        self.b_here.hide()
        for w in (self.b_reject, self.b_open, self.b_stop, self.b_here, self.b_approve):
            b.addWidget(w)
        self.v.addLayout(b)
        self.chips_box = QWidget()
        self.chips_lay = QVBoxLayout(self.chips_box)
        self.chips_lay.setContentsMargins(0, 0, 0, 0)
        self.chips_box.hide()
        self.v.addWidget(self.chips_box)
        self.chips: NextSteps | None = None
        self._chips_sig = None
        self.tables = []
        ctl.plan_state.connect(self._sync)
        self._restyle()
        self.set_plan(plan)

    # ---------------------------------------------------------------- contents
    def set_plan(self, plan: CP.Plan):
        self.plan = plan
        while self.bv.count():
            it = self.bv.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.tables = []
        self.title.setText(html.escape(plan.title or 'Plan') + f'  <span style="color:{THEME.tok["muted"]}">'
                           f'{plan.id} · v{plan.version}</span>')
        if plan.rationale:
            r = label(plan.rationale, ink2=True, small=True, wrap=True)
            self.bv.addWidget(r)
        if plan.diff:
            lines = change_lines(plan, self._project())
            more = [f'… and {len(lines) - 14} more'] if len(lines) > 14 else []
            self.change_items = lines
            dl = QLabel(f'Changed from v{plan.parent}:' + ''.join(f'<br>· {html.escape(x)}' for x in lines[:14] + more))
            dl.setTextFormat(Qt.TextFormat.RichText)
            dl.setWordWrap(True)
            dl.setFont(sans(10))
            dl.setToolTip(json.dumps(plan.diff, indent=1, ensure_ascii=False, default=str)[:4000])
            dl.setObjectName('diff')
            self.diff_lbl = dl
            self.bv.addWidget(dl)
        else:
            self.diff_lbl = None
            self.change_items = []
        tok = THEME.tok
        for i, st in enumerate(plan.steps):
            h = QLabel(f'<b>{i + 1} · {html.escape(CP.KIND_LABEL.get(st.kind, st.kind))}</b>'
                       + (f' · {html.escape(st.label)}' if st.label and st.label != CP.KIND_LABEL.get(st.kind) else ''))
            h.setFont(sans(11))
            h.setWordWrap(True)
            self.bv.addWidget(h)
            if st.estimate.get('text'):
                e = label('Estimate: ' + st.estimate['text'] + (f' ({st.estimate["basis"]})' if st.estimate.get('basis')
                                                                 else ''), muted=True, small=True, wrap=True)
                self.bv.addWidget(e)
            for txt, sev in [(x, 'critical') for x in st.errors] + [(x, 'warning') for x in st.warnings]:
                col = THEME.color(sev).name()
                m = QLabel(f'<span style="color:{col}">{"✕" if sev == "critical" else "!"}</span> '
                           f'<span style="color:{tok["ink2"]}">{html.escape(txt)}</span>')
                m.setWordWrap(True)
                m.setFont(sans(10))
                self.bv.addWidget(m)
            for txt in st.notes[:6]:
                self.bv.addWidget(label(txt, muted=True, small=True, wrap=True))
            self.bv.addWidget(self._table(i, st))
        self._sync(plan.id)

    def _table(self, i, st):
        from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem
        rows = plan_rows(st, self._project())
        flat = CP.flatten(st.settings)
        t = QTableWidget(0, 4)
        t.setHorizontalHeaderLabels(['Setting', 'Value', 'From', 'Why'])
        t.verticalHeader().hide()
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        t.setWordWrap(False)
        t.setFont(sans(10))
        keys = []
        last = None
        tok = THEME.tok
        for sec, key, lab, val, src, why in rows:
            if sec != last:
                r = t.rowCount()
                t.insertRow(r)
                it = QTableWidgetItem(sec)
                it.setFont(sans(10, QFont.Weight.DemiBold))
                it.setFlags(Qt.ItemFlag.ItemIsEnabled)
                t.setItem(r, 0, it)
                t.setSpan(r, 0, 1, 4)
                keys.append(None)
                last = sec
            r = t.rowCount()
            t.insertRow(r)
            cells = (lab, val, SOURCE_LABEL.get(src, src), why)
            raw = CP.get_path(st.settings, key, flat.get(key))
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c == 1 and isinstance(raw, (list, dict)):          # in words, then as the settings hold it
                    it.setToolTip(f'{key}: {text}\n\n' + json.dumps(raw, indent=1, ensure_ascii=False,
                                                                     default=str)[:4000])
                else:
                    it.setToolTip(f'{key}: {text}' if c < 2 else text)
                if src == 'unused':                                  # greyed: not a decision of the plan
                    it.setForeground(QColor(tok['muted']))
                elif c == 2 and src != 'default':
                    it.setForeground(QColor(THEME.color('warning' if src == 'limit' else 'good').name()))
                if c == 1:
                    it.setFont(mono(10))
                t.setItem(r, c, it)
            keys.append(key)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        t.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        t.resizeColumnToContents(1)                 # values in words: as wide as they need, within reason
        t.setColumnWidth(1, min(max(t.columnWidth(1), 120), 320))
        t.verticalHeader().setDefaultSectionSize(20)
        t.setMinimumHeight(min(260, 26 + 20 * max(t.rowCount(), 1)))
        t.setMaximumHeight(260)
        t.keys = keys
        t.step = i
        t.cellDoubleClicked.connect(lambda r, c, t=t: self._edit_cell(t, r))
        t.setToolTip('Double-click a value to change it (a new version of the plan, checked by the page\'s rules)')
        self.tables.append(t)
        return t

    def _project(self):
        try:
            return self.ctl.ctx.store.project
        except AttributeError:
            return None

    def _edit_cell(self, t, r):
        key = t.keys[r] if 0 <= r < len(t.keys) else None
        if key is None or self.plan.status not in ('draft', 'approved', 'done', 'failed', 'cancelled'):
            return None
        st = self.plan.steps[t.step]
        cur = CP.get_path(st.settings, key, CP.flatten(st.settings).get(key))
        if cur is None and key.startswith('scenario.params.'):
            from ..sim import carla_bridge as CB
            sc = st.settings.get('scenario') or {}
            cur = CB.clean_scenario(sc.get('name'), sc.get('params'))[0]['params'].get(key.split('.')[-1])
        ed = self.editor_for(t.step, st.kind, key, cur)
        t.setCellWidget(r, 1, ed)
        ed.setFocus()
        return ed

    def editor_for(self, step, kind, key, cur):
        """The page's own kind of field for a value: a number field, a choice, a switch or JSON text."""
        from ..assistant import copilot_tools as CT
        choices = CT._choices(kind, key)
        lim = CT._limits(kind).get(key)
        if isinstance(cur, bool):
            w = QCheckBox()
            w.setChecked(cur)
            w.toggled.connect(lambda on, k=key: self.edit(step, k, bool(on)))
            return w
        if isinstance(cur, (int, float)):
            w = ScrubSpinBox('', 'plain', 0 if isinstance(cur, int) else 3, '')
            if lim:
                w.setRange(float(lim[0]), float(lim[1]))
            w.set_value(float(cur))
            w.committed.connect(lambda v, k=key, ints=isinstance(cur, int):
                                self.edit(step, k, int(round(v)) if ints else float(v)))
            return w
        if isinstance(cur, str) and choices:
            w = QComboBox()
            w.setEditable(True)
            for c in choices:
                w.addItem(str(c))
            w.setCurrentText(cur)
            w.activated.connect(lambda _i, w=w, k=key: self.edit(step, k, w.currentText()))
            return w
        w = QLineEdit(json.dumps(cur, ensure_ascii=False) if not isinstance(cur, str) else cur)
        w.setFont(mono(10))

        def commit(w=w, k=key, was_text=isinstance(cur, str)):
            txt = w.text()
            val = txt if was_text else CP.parse_value(txt)
            self.edit(step, k, val)
        w.returnPressed.connect(commit)
        return w

    def edit(self, step: int, key: str, value) -> bool:
        """Change one value: a new version of the plan (approval again), shown here with what changed."""
        new, why = self.ctl.edit_plan(self.plan, step, key, value)
        if new is None:
            self.note.setText(why)
            self.note.show()
            return False
        self.note.hide()
        self.set_plan(new)
        return True

    # ---------------------------------------------------------------- actions
    def approve(self):
        why = self.ctl.approve_plan(self.plan)
        if why:
            self.note.setText(why)
            self.note.show()
        self._sync(self.plan.id)

    def approve_here(self) -> str:
        """The plan was approved elsewhere (another computer, another project file): approve it again here, for this
        project. '' when done, else why not (shown under the plan)."""
        why = self.ctl.approve_here(self.plan.id, self.plan.version)
        if why:
            self.note.setText(why)
            self.note.show()
        else:
            self.note.hide()
        self._sync(self.plan.id)
        return why

    def reject(self):
        self.ctl.reject_plan(self.plan)

    def open_on_page(self):
        self.ctl.open_on_page(self.plan, 0)

    def _record(self):
        return CP.find(self.ctl.ctx.store.project, self.plan.id, self.plan.version)

    def _sync(self, pid):
        if pid != self.plan.id:
            return
        try:
            self._sync_now()
        except RuntimeError:            # the window is closing
            pass

    def _sync_now(self):
        rec = self._record() if self.plan.status not in ('draft', 'rejected', 'superseded') else None
        status = rec['status'] if rec is not None else self.plan.status
        running = self.ctl.runner is not None and self.ctl.runner.running and self.ctl.runner.id == self.plan.id \
            and self.ctl.runner.version == self.plan.version
        self.badge.setText(STATUS_LABEL.get(status, status) if self.plan.ok or status != 'draft' else 'Invalid')
        draft = status == 'draft'
        self.b_approve.setVisible(draft)
        self.b_approve.setEnabled(self.plan.ok)
        self.b_approve.setToolTip('' if self.plan.ok else 'Not valid: the errors above must be fixed first')
        self.b_reject.setVisible(draft)
        self.b_open.setVisible(status not in ('rejected', 'superseded'))
        self.b_stop.setVisible(running)
        elsewhere = rec is not None and not running and CP.approval_state(rec, self._project()) == 'elsewhere'
        self.b_here.setVisible(elsewhere)
        if elsewhere:
            self.state_lbl.setText(ELSEWHERE_TEXT)
        elif rec is not None and rec.get('runs'):
            run = rec['runs'][-1]
            parts = []
            for i, s in enumerate(run['steps']):
                parts.append(f'{i + 1} {s["status"]}' + (f' ({s["message"]})' if s.get('message') else ''))
            self.state_lbl.setText(f'Approved {rec["approved_utc"]} · recorded in the project · ' + '; '.join(parts))
        elif draft:
            self.state_lbl.setText('Nothing runs until you approve it. Double-click a value to change it.'
                                   if self.plan.ok else 'This plan is not valid and cannot be approved.')
        elif status == 'superseded':
            self.state_lbl.setText('A newer version of this plan replaces it.')
        elif status == 'rejected':
            self.state_lbl.setText('Rejected: nothing was run.')
        else:
            self.state_lbl.setText('')
        self._sync_chips(rec)

    def _sync_chips(self, rec):
        """Revisions while it waits (from its own warnings), the checks that fit it once it ran; clicked, a revision is
        a follow-up to the Copilot (a new version, approval again), a check opens or asks."""
        recs = plan_chips(self.plan, rec) if self.plan.status not in ('rejected', 'superseded') else []
        sig = [(r.id, r.title) for r in recs]
        if sig == self._chips_sig:
            return
        self._chips_sig = sig
        if self.chips is not None:
            self.chips.hide()
            self.chips.setParent(None)
            self.chips.deleteLater()
            self.chips = None
        if recs:
            self.chips = NextSteps(recs, 'Revise it' if self.plan.status == 'draft' else 'Next')
            self.chips.act.connect(self.ctl.cta.emit)
            self.chips_lay.addWidget(self.chips)
        self.chips_box.setVisible(bool(recs))

    def _restyle(self):
        t = THEME.tok
        self.setStyleSheet(_qss_frame('copilot', t['raised'], t['strong'], 6))
        self.badge.setStyleSheet(f'color: {t["ink2"]}; border: 1px solid {t["strong"]}; border-radius: 3px; '
                                 f'padding: 0 5px;')


class ConsentCard(QFrame):
    """The first question to a provider asks once, naming it and what is sent."""

    def __init__(self, ctl: AssistantController, on_ok, parent=None, provider=None):
        super().__init__(parent)
        self.ctl = ctl
        self.provider = provider or ctl.provider
        self.setObjectName('consent')
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(6)
        who = PR.LABEL[self.provider]
        t = QLabel(f'Send this question to {who}?')
        t.setFont(sans(12, QFont.Weight.DemiBold))
        v.addWidget(t)
        pics = (' With Claude, the pictures the assistant draws from the analysis (the coverage map, a camera\'s '
                'synthetic view) go too, inside the question.') if self.provider == PR.CLAUDE else ''
        v.addWidget(label(f'Your question, the plan settings, the design log and small tool results (camera poses, '
                          f'lens and module names, analysis figures, run summaries) go to {who} under its terms, with '
                          f'your own API key.{pics} Never sent: photos, recordings, point clouds, the vehicle model '
                          f'file, keys, stream passwords, the automation command or this computer\'s folders (shown '
                          f'as ~). Asked once for {who}.', ink2=True, small=True, wrap=True))
        r = QHBoxLayout()
        r.addStretch(1)
        self.b_no = button('Not now', 'ghost')
        self.b_ok = button(f'Allow {who}', 'primary')
        r.addWidget(self.b_no)
        r.addWidget(self.b_ok)
        v.addLayout(r)
        self.b_ok.clicked.connect(lambda: (ctl.give_consent(self.provider), self.hide(), on_ok()))
        self.b_no.clicked.connect(self.hide)
        tk = THEME.tok
        self.setStyleSheet(_qss_frame('consent', tk['raised'], tk['strong'], 6, THEME.color('warning').name()))


# ============================================================================================ the design log
class LogProposalCard(QFrame):
    """A design-log entry the model proposes: Accept writes it into the project (one undo step), Discard drops it."""

    def __init__(self, ctl: AssistantController, entry: dict, parent=None):
        super().__init__(parent)
        self.ctl, self.entry = ctl, entry
        self.setObjectName('logprop')
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 8)
        v.setSpacing(5)
        head = QHBoxLayout()
        head.setSpacing(6)
        ico = QLabel()
        ico.setPixmap(icons.pixmap('history', THEME.tok['ink'], 14))
        head.addWidget(ico)
        t = label(f'Add to the design log: {M.KIND_LABEL[entry["kind"]].lower()}', bold=True)
        head.addWidget(t, 1)
        v.addLayout(head)
        tags = M.about_tags(ctl.ctx.store.project, entry)
        self.text = label(html.escape(entry['text']) + (f'<span style="color:{THEME.tok["muted"]}"> · about '
                                                        f'{html.escape(", ".join(tags))}</span>' if tags else ''),
                          wrap=True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.text)
        b = QHBoxLayout()
        self.state = label('Kept with the project when you accept it.', muted=True, small=True)
        b.addWidget(self.state, 1)
        self.b_no = button('Discard', 'ghost')
        self.b_ok = button('Accept', 'primary')
        self.b_no.clicked.connect(lambda: ctl.discard_log(entry['id']))
        self.b_ok.clicked.connect(lambda: ctl.accept_log(entry['id']))
        b.addWidget(self.b_no)
        b.addWidget(self.b_ok)
        v.addLayout(b)
        ctl.log_changed.connect(self._sync)
        t_ = THEME.tok
        self.setStyleSheet(_qss_frame('logprop', t_['raised'], t_['strong'], 6))
        self._sync()

    def _sync(self):
        try:
            st = self.ctl.log_proposals.get(self.entry['id'], {}).get('state', 'discarded')
            self.b_ok.setVisible(st == 'pending')
            self.b_no.setVisible(st == 'pending')
            self.state.setText({'pending': 'Kept with the project when you accept it.',
                                'accepted': 'Added to the design log (Edit ▸ Undo removes it).',
                                'discarded': 'Discarded.'}.get(st, ''))
        except RuntimeError:            # the window is closing
            pass


class Notice(QFrame):
    """An error or a note inside a turn, with what to do about it."""
    settings = pyqtSignal()
    retry = pyqtSignal()

    def __init__(self, kind, message, parent=None):
        super().__init__(parent)
        self.setObjectName('notice')
        h = QHBoxLayout(self)
        h.setContentsMargins(10, 8, 10, 8)
        h.setSpacing(8)
        sev = 'warning' if kind in ('rate', 'rounds', 'network', 'overloaded', 'refusal', 'cap', 'truncated',
                                    'budget') else 'critical'
        ico = QLabel()
        ico.setPixmap(icons.status_icon(sev, 14).pixmap(14, 14))
        h.addWidget(ico, 0, Qt.AlignmentFlag.AlignTop)
        m = QLabel(message)
        m.setTextFormat(Qt.TextFormat.PlainText)         # the API's words as they are (never markup)
        m.setWordWrap(True)
        m.setFont(sans(11))
        h.addWidget(m, 1)
        if kind in ('auth', 'model', 'permission', 'unavailable', 'billing', 'cap', 'budget'):
            b = button('Settings…', 'ghost')
            b.clicked.connect(self.settings.emit)
            h.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        if kind not in ('auth', 'cancelled', 'refusal', 'unavailable', 'billing', 'cap', 'budget'):
            b = button('Retry', 'ghost', 'refresh')
            b.clicked.connect(self.retry.emit)
            h.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        t = THEME.tok
        self.setStyleSheet(_qss_frame('notice', t['raised'], t['hair'], 5, THEME.color(sev).name()))
