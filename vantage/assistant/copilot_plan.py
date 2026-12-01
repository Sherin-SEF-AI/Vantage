"""A plan and its steps as data (split out of copilot.py in round 18; copilot.py re-exports every name).

Step and Plan with the SHA-256 of their settings (step_sha256, plan_sha256: what an approval signs), a new plan's id,
the difference between two versions of a plan, the reason a limit forced a value, and what the model is shown of a
plan (for_model). Building and checking a plan (build, resolve_step, check_step) stay in copilot.py with the
approvals, because tests replace the machine readings those read there.
"""
from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field

from .copilot_base import PLAN_SCHEMA, STUDY_KINDS, _cut, _g, flatten, get_path, same, set_path, sha256
from .copilot_study import study_for_model, study_limits
from .copilot_values import _changed_text, _scenario_label, unused, unused_of


# =========================================================================== steps and plans
@dataclass
class Step:
    kind: str
    label: str = ''
    settings: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)      # flat key -> {'source', 'reason'}
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    estimate: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {'kind': self.kind, 'label': self.label, 'settings': copy.deepcopy(self.settings),
                'sources': copy.deepcopy(self.sources), 'errors': list(self.errors), 'warnings': list(self.warnings),
                'notes': list(self.notes), 'estimate': copy.deepcopy(self.estimate),
                'settings_sha256': step_sha256(self.kind, self.settings)}

    @staticmethod
    def from_dict(d) -> 'Step':
        d = d if isinstance(d, dict) else {}
        return Step(str(d.get('kind') or ''), str(d.get('label') or ''), copy.deepcopy(d.get('settings') or {}),
                    copy.deepcopy(d.get('sources') or {}), list(d.get('errors') or []), list(d.get('warnings') or []),
                    list(d.get('notes') or []), copy.deepcopy(d.get('estimate') or {}))


def step_sha256(kind, settings) -> str:
    return sha256({'kind': kind, 'settings': settings})


def plan_sha256(steps) -> str:
    return sha256([{'kind': s.kind if isinstance(s, Step) else s['kind'],
                    'settings': s.settings if isinstance(s, Step) else s['settings']} for s in steps])


@dataclass
class Plan:
    id: str
    version: int = 1
    title: str = ''
    rationale: str = ''
    request: list = field(default_factory=list)     # the user's words that led to it, in order
    steps: list = field(default_factory=list)       # Step
    status: str = 'draft'
    provider: str = ''
    model: str = ''
    created_utc: str = ''
    parent: int | None = None                       # the version it revises
    diff: list = field(default_factory=list)        # against the parent: [{'step', 'key', 'before', 'after'} | ...]

    @property
    def ok(self) -> bool:
        return bool(self.steps) and all(s.ok for s in self.steps)

    @property
    def errors(self) -> list:
        return [f'Step {i + 1}: {e}' for i, s in enumerate(self.steps) for e in s.errors] + \
            ([] if self.steps else ['The plan has no steps.'])

    def settings_sha256(self) -> str:
        return plan_sha256(self.steps)

    def to_dict(self) -> dict:
        return {'schema': PLAN_SCHEMA, 'id': self.id, 'version': self.version, 'title': self.title,
                'rationale': self.rationale, 'request': list(self.request), 'status': self.status,
                'provider': self.provider, 'model': self.model, 'created_utc': self.created_utc,
                'parent': self.parent, 'diff': copy.deepcopy(self.diff),
                'steps': [s.to_dict() for s in self.steps], 'settings_sha256': self.settings_sha256()}

    @staticmethod
    def from_dict(d) -> 'Plan':
        d = d if isinstance(d, dict) else {}
        return Plan(str(d.get('id') or new_id()), int(d.get('version') or 1), str(d.get('title') or ''),
                    str(d.get('rationale') or ''), list(d.get('request') or []),
                    [Step.from_dict(s) for s in d.get('steps') or []], str(d.get('status') or 'draft'),
                    str(d.get('provider') or ''), str(d.get('model') or ''), str(d.get('created_utc') or ''),
                    d.get('parent'), copy.deepcopy(d.get('diff') or []))


def new_id() -> str:
    return 'P' + uuid.uuid4().hex[:7].upper()


def _limit_reason(kind, key, asked, got, project=None, changes=None) -> str:
    if changes and (isinstance(asked, (list, dict)) or isinstance(got, (list, dict))):
        return _cut('the page changed ' + _changed_text(kind, key, changes, asked, got, project), 240)
    lim = None
    if key.startswith('scenario.params.'):
        from ..sim import carla_bridge as CB
        spec = next((sp[2].get(key.split('.')[-1]) for sp in CB.SCENARIOS.values()
                     if key.split('.')[-1] in sp[2] and sp[2][key.split('.')[-1]][0] == 'num'), None)
        if spec is not None:
            return f'asked {_g(asked)}; the scenario allows {_g(spec[2])}–{_g(spec[3])}, so {_g(got)}'
    try:
        if kind == 'carla_run':
            from ..core import simrig as SR
            lim = SR.LIMITS.get(key)
        elif kind == 'sample_dataset':
            from ..core import dataset as DSET
            lim = DSET.LIMITS.get(key)
        elif kind == 'critical_carla':
            from ..core import critical_carla as CC
            lim = CC.LIMITS.get(key)
        elif kind == 'detection':
            from ..core import detection_eval as DE
            lim = DE.LIMITS.get(key)
        elif kind == 'experiment':
            from ..core import experiments as EX
            lim = EX.LIMITS.get(key)
        elif kind == 'campaign':
            from ..core import simcampaign as SC
            lim = SC.LIMITS.get(key)
        elif kind == 'carla_live':
            from ..core import simrig as SR
            lim = {'scale': (SR.LIMITS['image_scale'][0], 1.0), 'duration_s': (0.0, 3600.0)}.get(key)
        elif kind in STUDY_KINDS:
            lim = study_limits(kind).get(key)
    except Exception:                       # noqa: BLE001 — a reason is a nicety
        lim = None

    def say(v):
        return _g(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else json.dumps(v, default=str)[:80]
    a, g = say(asked), say(got)
    if lim is not None:
        return f'asked {a}; the page allows {_g(lim[0])}–{_g(lim[1])}, so {g}'
    return f'asked {a}; the page keeps {g}'


def _scenario_traffic(raw, asked, sources):
    """A CARLA drive's traffic asked for with a scenario: a scenario has its own Other traffic (the page's Traffic is a
    free drive's, and the bridge uses the scenario's), so the request's number goes there unless that was asked too."""
    from ..sim import carla_bridge as CB
    if 'traffic' not in asked or 'scenario.params.traffic' in asked or raw.get('actors'):
        return
    name = get_path(raw, 'scenario.name') or 'free_drive'
    if 'traffic' not in CB.SCENARIOS.get(name, ('', '', {}))[2]:
        return
    val = asked['traffic']
    set_path(raw, 'scenario.params.traffic', val)
    asked['scenario.params.traffic'] = val
    src = sources.get('traffic', {}).get('source', 'copilot')
    sources['scenario.params.traffic'] = {'source': src, 'reason': f'the traffic asked for: a '
                                          f'{_scenario_label(name).lower()} has its own Other traffic'}


def diff(a: Plan, b: Plan) -> list:
    """What changed from version a to version b: [{'step': i, 'key', 'before', 'after'}], steps added or removed as
    {'step': i, 'added' | 'removed': kind}."""
    out = []
    for i in range(max(len(a.steps), len(b.steps))):
        sa = a.steps[i] if i < len(a.steps) else None
        sb = b.steps[i] if i < len(b.steps) else None
        if sa is None:
            out.append({'step': i, 'added': sb.kind, 'label': sb.label})
            continue
        if sb is None:
            out.append({'step': i, 'removed': sa.kind, 'label': sa.label})
            continue
        if sa.kind != sb.kind:
            out += [{'step': i, 'removed': sa.kind, 'label': sa.label}, {'step': i, 'added': sb.kind,
                                                                          'label': sb.label}]
            continue
        fa, fb = flatten(sa.settings), flatten(sb.settings)
        for k in sorted(set(fa) | set(fb)):
            if k not in fa or k not in fb or not same(fa[k], fb[k]):
                out.append({'step': i, 'key': k, 'before': fa.get(k), 'after': fb.get(k)})
    return out


# =========================================================================== for the model
def for_model(plan: Plan, working_dir='') -> dict:
    """The plan as the model is told it: no machine paths (recordings shown as the catalogue does)."""
    from ..core import provenance as PV
    from .. import workdir
    steps = []
    for i, s in enumerate(plan.steps):
        st = copy.deepcopy(s.settings)
        if s.kind == 'detection':
            st['recordings'] = [workdir.display(r, working_dir or None) for r in st.get('recordings') or []]
        if s.kind in STUDY_KINDS:
            st = study_for_model(s.kind, st, working_dir)
        if s.kind == 'campaign' and st.get('out_dir'):
            st['out_dir'] = workdir.display(st['out_dir'], working_dir or None)
        un = unused(s.kind, s.settings, None)
        chosen = {k: v for k, v in s.sources.items() if v.get('source') != 'default' and not unused_of(k, un)}
        steps.append({'step': i + 1, 'kind': s.kind, 'label': s.label, 'ok': s.ok, 'errors': s.errors,
                      'warnings': s.warnings, 'notes': s.notes, 'estimate': s.estimate,
                      'values_set': {k: {'value': get_path(st, k, flatten(st).get(k)), **v} for k, v in
                                     chosen.items()},
                      'not_used': {k: f'{lab}: {why}' for k, (lab, why) in un.items()
                                   if k in flatten(s.settings) or any(x.startswith(k + '.') for x in
                                                                     flatten(s.settings))}})
    return PV.scrub({'plan': plan.id, 'version': plan.version, 'status': plan.status, 'title': plan.title,
                     'ok': plan.ok, 'steps': steps, 'changed_from_previous_version': plan.diff[:60]})
