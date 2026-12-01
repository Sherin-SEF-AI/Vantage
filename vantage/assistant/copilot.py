"""The Copilot: plans for runs, approved by the user before anything runs.

The user says what they want ("a 10 s drive in Town10 at dusk in rain, 30 cars, ground truth on, half-size images");
the model answers through tools only, and its one writing tool, propose_plan, hands the app a Plan: one or more steps,
each a kind of run with the full settings of the page that runs it. Every value says where it came from (the user's
request, the page's default, chosen by the Copilot, forced by a limit) and why; every step is checked with its
settings class's own from_dict and the app's validation (the render budget, the memory free, the port, the detector
model), carries the documented limits that apply as warnings, and an estimate from the app's own estimators.

Nothing runs until the user approves. Approving writes an approval record into the project (analysis.copilot): the
plan, the request, the provider and model, the resolved settings and their SHA-256, the time and the status. The app
then runs each step through the page's own Run code path; a page's Run reached from a plan calls gate() first, which
refuses unless the project holds an approved, intact record whose step settings are exactly what the page is about to
run. An approved plan is immutable: an edit makes a new version that needs approval again. Re-running a plan from its
record uses the stored settings and calls no model.

An approval is this computer's: the record carries an HMAC-SHA256 of what was approved, keyed by a secret made on
first use in the user's settings folder (copilot-approval.key, readable by the user alone; never in a project). A
project file is only data: whoever can write it can write a record whose hashes agree, but not one this computer
signed, so verify() refuses it. The signature also names the project file the plan was approved in (its real path;
project_ref()), so a record copied into another project file on the same computer is not an approval there. A record
signed on another computer, for another project file, or written before approvals named their project, is intact()
but "approved elsewhere: approve again here" (reapprove(), after the user confirms it); nothing runs from it until
then.

No Qt here: the panel (ui/assistant.py) shows the plans and runs them; batch --run-plan runs an approved one."""
from __future__ import annotations

import copy
import datetime as _dt  # noqa: F401  (not used here since the round 18 split; kept as part of the old face)
import hashlib
import hmac
import json
import math  # noqa: F401  (as _dt)
import os
import re  # noqa: F401  (as _dt)
import uuid  # noqa: F401  (as _dt)
from dataclasses import dataclass, field  # noqa: F401  (as _dt)

from ..core import studies as _ST  # noqa: F401  the study registry: pages, slots, modules and settings classes

# Round 18 split this module by what changes together. It stays the public face of the Copilot: every name that lived
# here is still importable from here, and the panel, batch --run-plan, the MCP server and the tests keep using
# `copilot.<name>`. Lowest first (each part imports only from the ones above it): the fixed tables and helpers, round
# 14's studies as plan kinds, a step's settings in values and words, Plan and Step, the checks and estimates, running
# the steps, and the deterministic planner. Here remain building and checking a step (resolve_step, build, edit_value,
# check_step, revalidate), this computer's approvals (machine_key, sign, signed_here, intact, approval_state, verify,
# record, reapprove, approve), the gate, run_study_kind and offline_plan: tests replace mem_available_gb, _key_path and
# _carla_root_found on this module, so every function that reads them at call time, and every function that calls
# one of those, is kept here with them.
from .copilot_base import (  # noqa: F401
    PLAN_SCHEMA, RECORD_SCHEMA, RUN_SCHEMA, SLOT, MAX_RECORDS, EXIT_REFUSED, STUDY_KINDS, KINDS, KIND_LABEL,
    _NOT_A_STUDY, KIND_PAGE, KIND_SLOT, SOURCES, STATUSES, RESERVED_PORTS, LIVE_SCALE, STUDIES, IMAGE_FORMATS,
    ASSUMPTIONS, LIMITS_DOC, utc_now, canonical, sha256, flatten, set_path, get_path, same, parse_value, _tags,
    _working, _resolve_recording, _num, TEXT_MAX, _g, _cut, _human,
)
from .copilot_study import (  # noqa: F401
    STUDY_SLOT, STUDY_MODULE, STUDY_EXTRAS, STUDY_EXTRA_CHOICES, STUDY_EXTRA_LIMITS, STUDY_EXCLUDE, NAMED_KEYS,
    STUDY_EMPTY_TEXT, STUDY_ABOUT, COST_SCENE_SET_DRIVE_S, COST_SWEEP_DRIVE_S, COST_FOUNDATION_EVAL_S, COST_REDRIVE_S,
    COST_RESHOOT_S, COST_RESHOOT_MB, COST_DESIGN_S_PER_RIG, COST_DESIGN_SETUP_S, COST_RISK_S, COST_FLEET_S,
    COST_TRAIN_S_PER_RECORD, DISK_MB, LIDAR_HZ, _study_mod, _study_cls, study_part, study_defaults, study_limits,
    find_variant, _variant_uids, _bool, _clean_extras, _read_brief, clean_study, _base, _req_text, study_item_texts,
    study_value_text, VIEW_KEYS, SWEEP_KEYS, study_unused, study_sources, study_for_model, apply_study_settings,
)
from .copilot_values import (  # noqa: F401
    defaults, _fix_experiment, clean, _clean_live, _clean_study, _clean_export, allowed_keys, generic_text,
    weather_text, _tag_of, factor_text, response_text, _AXES, carla_fault_text, live_fault_text, fault_set_text,
    actor_text, _scenario_label, _item_texts, value_text, change_text, DESIGN_USES, STUDY_USES, CAMPAIGN_EVALUATOR_OF,
    DETECTION_VIEW_KEYS, _and, unused, unused_of, _empty, _same_scalar, _compare, _factor_ignore, _response_ignore,
    meaning, _changed_text,
)
from .copilot_plan import (  # noqa: F401
    Step, step_sha256, plan_sha256, Plan, new_id, _limit_reason, _scenario_traffic, diff, for_model,
)
from .copilot_checks import (  # noqa: F401
    _port_open, _check_ports, _weather_warnings, _carla_rig, PROBE_SCALE, _render_mpx, _fit_scale, _measured_run_rate,
    _hm, _check_campaign, _check_detection, _check_critical, _check_live, _check_experiment, _check_dataset,
    _detector_ok, _instants, _needs, _rec_errors, _chk_robust, _chk_redrive, _chk_design, _store_count, _chk_train,
    _campaign_candidates, _chk_risk, _chk_fleet,
)
from .copilot_runs import (  # noqa: F401
    ticket, start_run, finish_run, run_folder, write_run_file, stamp_outputs, STUDY_EXIT, STUDY_FINDINGS, StudyRun,
    _sub, _stamped, sector_named, _focus, _run_rig_perception, _run_foundation, _run_robust, _run_redrive, _run_design,
    _run_train, _jsonable, _run_campaign, _run_risk, _run_fleet, _STUDY_RUN,
)
from .copilot_planner import (  # noqa: F401
    _PLAN_WORDS, is_plan_request, _KIND_PATTERNS, _KIND_RX, CLASS_WORDS, SECTOR_WORDS, match_kind, _words,
    _named_variants, _camera_tags, _V, _recordings_of, offline_steps, _offline_rig_perception,
    _offline_foundation_range, _offline_robust_perception, _offline_redrive, _offline_design, _offline_perf_model_train,
    _offline_perf_model_campaign, _offline_risk_coverage, _offline_fleet_twin,
)


# =========================================================================== steps and plans
def resolve_step(project, kind, values=(), label='', base=None, base_sources=None, working_dir='',
                 engine=None, check=True) -> Step:
    """A step from the model's values [{'key', 'value', 'source', 'reason'}] over base (the previous version's
    settings, else the page's): each value parsed, set and cleaned by the page's settings class; a value the class
    changes is marked forced by a limit; a key the kind does not have is an error."""
    if kind not in KINDS:
        return Step(kind, label or kind, {}, {}, [f'Unknown step kind {kind!r} (one of {", ".join(KINDS)}).'])
    start = copy.deepcopy(base) if base is not None else defaults(kind, project)
    sources = copy.deepcopy(base_sources) if base_sources is not None else {}
    errors = []
    raw = copy.deepcopy(start)
    asked = {}
    expanded = set()                    # keys inside an object the request gave whole
    keys = allowed_keys(kind, start)
    vals = list(values or [])
    # a campaign template first: its design is the base the other values change
    for v in list(vals):
        if kind == 'campaign' and isinstance(v, dict) and v.get('key') == 'template':
            from ..core import simcampaign as SC
            name = parse_value(v.get('value'))
            if name in SC.TEMPLATES:
                raw = SC.template(name, project).to_dict()
                for k in flatten(raw):
                    sources[k] = {'source': v.get('source') if v.get('source') in ('request', 'copilot') else
                                  'copilot', 'reason': f'from the {SC.TEMPLATES[name][0]} template'}
                asked['template'] = name
            else:
                errors.append(f'No campaign template {name!r} (one of {", ".join(SC.TEMPLATES)}).')
            vals.remove(v)
    for v in vals:
        if not isinstance(v, dict):
            errors.append('A value is not an object {key, value, source, reason}.')
            continue
        key = str(v.get('key') or '').strip()
        if not key:
            errors.append('A value has no key.')
            continue
        if key not in keys:
            errors.append(f'{KIND_LABEL[kind]} has no setting {key!r} (get_plan_settings lists them).')
            continue
        val = parse_value(v.get('value'))
        if kind == 'carla_run' and key == 'weather' and isinstance(val, str):
            from ..core.weather import IDS as WEATHER_IDS
            if val in WEATHER_IDS:
                val = f'vantage:{val}'                  # a Vantage condition named bare
        if kind == 'carla_run' and key == 'scenario' and isinstance(val, str):
            val = {'name': val, 'params': {}}
        if kind == 'carla_run' and key == 'scenario.name' and val != get_path(raw, 'scenario.name'):
            set_path(raw, 'scenario.params', {})        # another scenario: its own parameters
        set_path(raw, key, val)
        src = v.get('source') if v.get('source') in ('request', 'copilot') else 'copilot'
        why = str(v.get('reason') or '').strip()[:240]
        if isinstance(val, dict) and val and key not in ('actors',):
            # an object (the scenario, the ground truth …): each of its values is the request's, checked on its own
            for fk, fv in flatten(val, key + '.').items():
                asked[fk] = fv
                sources[fk] = {'source': src, 'reason': why}
                expanded.add(fk)
        asked[key] = val
        sources[key] = {'source': src, 'reason': why}
    if kind == 'carla_run':
        _scenario_traffic(raw, asked, sources)
    settings, problems = clean(kind, raw, project, working_dir)
    errors += problems
    flat = flatten(settings)
    not_used = unused(kind, settings, project)
    for key, val in asked.items():
        if key == 'template':
            continue
        if kind == 'detection' and key == 'recordings' or (kind, key) in NAMED_KEYS:
            continue                    # named as the catalogue shows them, kept as full paths (variants as uids)
        got = get_path(settings, key, flat.get(key))
        if key.startswith('scenario.params.') and got is None:
            from ..sim import carla_bridge as CB
            got = CB.clean_scenario(settings['scenario']['name'], settings['scenario'].get('params'))[0][
                'params'].get(key.split('.')[-1])
        if isinstance(val, dict) and val and key in sources and any(k.startswith(key + '.') for k in asked):
            continue                    # its values are checked one by one
        if got is None and key in expanded:
            continue                    # a part of the object the page does not keep (it ignores unknown keys)
        if got is None and not isinstance(val, (dict, list)) and val is not None:
            errors.append(f'{key}: {json.dumps(val, default=str)[:60]} is not accepted by the page.')
            continue
        if unused_of(key, not_used):
            continue                    # a setting this design does not use: never "forced", whatever it holds
        m = meaning(kind, key, val, got, project)
        if m['changed']:
            sources[key] = {'source': 'limit', 'reason': _limit_reason(kind, key, val, got, project, m['changed'])}
        elif m['ignored'] and key in sources:
            names = ', '.join(dict.fromkeys(k.split('.')[-1].split('[')[0] for k in m['ignored']))
            r = sources[key].get('reason', '')
            sources[key]['reason'] = _cut((r + ' · ' if r else '') + f'the page does not use {names}', 240)
    for k in flatten(settings):
        sources.setdefault(k, {'source': 'default', 'reason': 'as set on the page' if getattr(
            project.analysis, KIND_SLOT.get(kind) or '_', None) else 'Vantage\'s default'})
    for k in list(sources):
        if k not in flatten(settings) and k not in ('faults', 'actors', 'factors', 'responses', 'recordings',
                                                     'fault_sets', 'formats', 'cameras', 'seeds', 'weathers',
                                                     'scenarios', 'evaluators') and \
                not k.startswith('scenario.params.') and k != 'template':
            sources.pop(k)
    if kind in STUDY_KINDS:
        study_sources(kind, settings, asked, sources, project)
    st = Step(kind, (label or KIND_LABEL[kind]).strip()[:120], settings, sources, errors)
    if check:
        check_step(project, st, working_dir=working_dir, engine=engine)
    return st


def build(project, raw_steps, title='', rationale='', prev: Plan | None = None, request='', provider='', model='',
          working_dir='', engine=None, revise=False) -> Plan:
    """A plan from propose_plan's steps. revise (a follow-up): each step starts from the previous version's step at
    the same place when it is of the same kind, so the values only say what changes; the new version keeps the id."""
    steps = []
    for i, rs in enumerate(raw_steps or []):
        rs = rs if isinstance(rs, dict) else {}
        kind = str(rs.get('kind') or '')
        base = base_src = None
        if revise and prev is not None and i < len(prev.steps) and prev.steps[i].kind == kind:
            base, base_src = prev.steps[i].settings, prev.steps[i].sources
        st = resolve_step(project, kind, rs.get('values') or [], rs.get('label') or
                          (prev.steps[i].label if base is not None else ''), base, base_src, working_dir, engine)
        steps.append(st)
    if prev is not None and (revise or prev.status == 'draft'):
        pid, ver = prev.id, prev.version + 1
        req = list(prev.request) + ([request] if request and request not in prev.request else [])
    else:
        pid, ver, req = new_id(), 1, ([request] if request else [])
    p = Plan(pid, ver, (title or (prev.title if prev is not None and revise else '') or 'Plan').strip()[:120],
             (rationale or (prev.rationale if prev is not None and revise else '')).strip()[:600], req, steps,
             'draft', provider, model, utc_now(), prev.version if prev is not None and pid == prev.id else None)
    if prev is not None and pid == prev.id:
        p.diff = diff(prev, p)
    return p


def edit_value(project, plan: Plan, step: int, key: str, value, working_dir='', engine=None) -> Plan:
    """The user changed one value on the plan card: a new version (an approved plan is never changed), the value
    from the user (source request), cleaned and checked by the page's own rules."""
    if not 0 <= step < len(plan.steps):
        raise IndexError(step)
    s = plan.steps[step]
    vals = [{'key': key, 'value': json.dumps(value), 'source': 'request', 'reason': 'you changed it on the plan'}]
    ns = resolve_step(project, s.kind, vals, s.label, s.settings, s.sources, working_dir, engine)
    steps = [Step.from_dict(x.to_dict()) for x in plan.steps]
    steps[step] = ns
    for i, x in enumerate(steps):
        if i != step:
            check_step(project, x, working_dir=working_dir, engine=engine)
    p = Plan(plan.id, plan.version + 1, plan.title, plan.rationale, list(plan.request), steps, 'draft', plan.provider,
             plan.model, utc_now(), plan.version)
    p.diff = diff(plan, p)
    return p


# =========================================================================== checks and estimates
def mem_available_gb() -> float | None:
    """MemAvailable from /proc/meminfo (Linux), GB; None elsewhere."""
    try:
        with open('/proc/meminfo', encoding='ascii') as fh:
            for ln in fh:
                if ln.startswith('MemAvailable:'):
                    return int(ln.split()[1]) / 1e6 * 1.024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _check_memory(need_gb, server_gb, will_start, errors, warnings):
    free = mem_available_gb()
    if free is None:
        return
    total = need_gb + (server_gb if will_start else 0.0)
    if free < need_gb:
        errors.append(f'MemAvailable is {free:.1f} GB; the bridge alone needs about {need_gb:.1f} GB: close other '
                      'programs or lower the image scale.')
    elif free < total:
        warnings.append(f'MemAvailable is {free:.1f} GB; the run needs about {total:.1f} GB with the server '
                        f'({server_gb:g} GB cap) the page starts.')


def check_step(project, st: Step, working_dir='', engine=None, budget=None):
    """Validate a step as the app will run it (errors stop approval), add the documented limits that apply
    (warnings) and its estimate."""
    k, s = st.kind, st.settings
    errors, warnings, notes = [], [], []
    est = {}
    try:
        if k == 'carla_run':
            _check_carla_run(project, st, errors, warnings, notes, est, working_dir, budget)
        elif k == 'campaign':
            _check_campaign(project, s, errors, warnings, notes, est)
        elif k == 'detection':
            _check_detection(project, s, errors, warnings, notes, est, working_dir)
        elif k == 'critical_carla':
            _check_critical(project, s, errors, warnings, notes, est)
        elif k == 'carla_live':
            _check_live(project, s, errors, warnings, notes, est)
        elif k == 'experiment':
            _check_experiment(project, s, errors, warnings, notes, est, engine)
        elif k == 'sample_dataset':
            _check_dataset(project, s, errors, warnings, notes, est)
        elif k == 'study':
            est.update(text='computes in a few seconds on a 10 cm grid (writes nothing)')
        elif k == 'export':
            from ..core import exporters as ex
            est.update(formats=len(s.get('formats') or []), text=f'{len(s.get("formats") or [])} formats into '
                       + (s.get('folder') or 'the working folder\'s exports'))
        elif k in STUDY_KINDS:
            check_study(project, st, errors, warnings, notes, est, working_dir)
    except ValueError as e:
        errors.append(str(e))
    except Exception as e:                  # noqa: BLE001 — a check that fails says so; it never passes silently
        errors.append(f'The check failed: {type(e).__name__}: {e}')
    st.errors = list(dict.fromkeys(st.errors + errors))
    st.warnings = list(dict.fromkeys(warnings))
    st.notes = list(dict.fromkeys(notes))
    st.estimate = est
    return st


def _check_carla_run(project, st, errors, warnings, notes, est, working_dir, budget):
    from ..core import dataset as DSET
    from ..core import simcampaign as SC
    from ..core import simrig as SR
    from ..sim import carla_bridge as CB
    s = st.settings
    budget = CB.RENDER_BUDGET_MPX if budget is None else budget
    scale = float(s.get('image_scale', 0.5))
    probe = None
    if scale > 2 * PROBE_SCALE:             # a big rig takes seconds to build: predict its cost from a small one first
        m0, _ = _render_mpx(project, s, PROBE_SCALE)
        probe = (PROBE_SCALE, m0)
        predicted = m0 * (scale / PROBE_SCALE) ** 2
    if probe is not None and predicted > 1.05 * budget:
        mpx, rig, sim = predicted, None, SR.SimSettings.from_dict(s)
    else:
        rig, sim = _carla_rig(project, s)
        mpx = CB.render_mpx(rig.doc, None)
    if mpx > budget:
        src = st.sources.get('image_scale', {}).get('source')
        fit, fitted = _fit_scale(project, s, budget, probe)
        if src != 'request' and fit is not None:
            was = s['image_scale']
            s['image_scale'] = fit
            st.sources['image_scale'] = {'source': 'limit', 'reason': f'image scale {fit:g}: {was:g} with ground '
                                                                      f'truth renders {mpx:.0f} Mpx a frame, over '
                                                                      f'the render budget of {budget:g}'}
            warnings.append(f'Image scale {fit:g}: at {was:g} the cameras with their ground truth exceed the render '
                            f'budget (about {mpx:.0f} of {budget:g} Mpx a frame).')
            mpx, rig = fitted
            sim = SR.SimSettings.from_dict(s)
        else:
            errors.append(f'The cameras would render about {mpx:.0f} Mpx a frame with their ground truth, over the '
                          f'render budget of {budget:g}' + (f': an image scale of {fit:g} fits.' if fit else
                                                            ': lower the image scale or the ground truth.'))
            if rig is None:
                return
    elif mpx > SR.SERVER_MPX_WARN:
        warnings.append(f'{mpx:.0f} Mpx a frame: above {SR.SERVER_MPX_WARN:g} the server may run out of memory.')
    will_start = _check_ports(project, sim.port, sim.tm_port, errors, warnings, notes, sim.memory_gb)
    need = float(rig.doc['simulation'].get('bridge_memory_gb') or 0.0)
    _check_memory(need, float(sim.memory_gb), will_start, errors, warnings)
    w = sim.weather
    if w == 'project':
        cond = (project.analysis.weather or {}).get('condition', '')
        w = f'vantage:{cond}' if cond else ''
    _weather_warnings(w, warnings)
    warnings.append(LIMITS_DOC['carla_vehicle'])
    if sim.faults:
        warnings.append('The drive is deliberately faulty: ' + LIMITS_DOC['faults'])
    gt_on = any(sim.ground_truth.values())
    # the estimate: frames from the rig's cameras, CARLA's time from measured drives, the disk from the sample
    # dataset's estimator for the same rig, duration, rates and image scale
    cams = rig.doc.get('cameras') or []
    dur = float(sim.duration_s)
    frames = 0
    for c in cams:
        hz = float((c.get('capture') or {}).get('recorded_hz') or 0.0)
        frames += int(round(dur * hz)) if hz else 0
    rate, n_runs = _measured_run_rate(project, working_dir, gt_on)
    cls = 'full' if gt_on and sim.ground_truth.get('range') else 'instance' if gt_on else 'none'
    per_s, over = (rate, SC.COST_DEFAULT[cls][1]) if rate else SC.COST_DEFAULT[cls]
    wall = over + per_s * (dur + float(sim.warmup_s))
    de = DSET.estimate(project, DSET.DatasetSettings.from_dict({'duration_s': min(dur, DSET.LIMITS['duration_s'][1]),
                                                               'image_scale': sim.image_scale,
                                                               'camera_rate': sim.camera_rate,
                                                               'keyframe_hz': sim.keyframe_hz,
                                                               'nuscenes': sim.nuscenes, 'rosbag': sim.rosbag}))
    scale_dur = dur / min(dur, DSET.LIMITS['duration_s'][1]) if dur else 1.0
    disk = float(de.get('bytes') or 0.0) * scale_dur
    gt_bytes = 0.0
    if gt_on:
        px = sum(int(c['image']['width']) * int(c['image']['height']) for c in cams)
        per_px = (1 if sim.ground_truth.get('semantic') else 0) + 2 * bool(sim.ground_truth.get('instance')) + \
            2 * bool(sim.ground_truth.get('range'))
        gt_bytes = px * per_px * (frames / max(len(cams), 1)) if cams else 0.0
    est.update(render_mpx=round(mpx, 1), frames=frames, labelled_frames=frames if gt_on else 0,
               carla_s=round(wall, 1), disk_mb=round((disk + gt_bytes) / 1e6, 1),
               basis=(f'CARLA time from {n_runs} drive' + ('s' if n_runs != 1 else '') + ' measured on this machine'
                      if rate else 'CARLA time from the development machine\'s figures (RTX 5080, measured drives '
                                   'replace them)') + '; disk from the sample dataset\'s estimator for the same rig '
                                                      '(ground truth as uncompressed PNG, an upper bound)',
               text=f'{dur:g} s drive · about {_hm(wall)} of CARLA · {frames} camera frames'
                    + (' with ground truth' if gt_on else '') + f' · about {(disk + gt_bytes) / 1e6:,.0f} MB · '
                    f'{mpx:.0f} Mpx a frame')
    for n in (rig.doc.get('notes') or [])[:4]:
        notes.append(str(n))


def revalidate(project, plan: Plan, working_dir='', engine=None) -> Plan:
    """The plan checked again now (before approval and before it runs): its settings are cleaned again; a step whose
    settings the page would no longer keep as they are is an error."""
    out = Plan.from_dict(plan.to_dict())
    for s in out.steps:
        cleaned, problems = clean(s.kind, s.settings, project, working_dir)
        s.errors = list(problems)
        if not same(cleaned, s.settings):
            s.errors.append('The settings no longer clean to themselves (the project or the app changed): propose '
                            'the plan again.')
        before = dict(s.settings)
        check_step(project, s, working_dir=working_dir, engine=engine)
        if not same(before, s.settings):
            s.errors.append('A check changed a value (e.g. the render budget): review the plan again.')
            s.settings = before
    return out


# =========================================================================== records and the gate
def records(project) -> list:
    d = getattr(project.analysis, SLOT, None) or {}
    return d.get('plans') if isinstance(d.get('plans'), list) else []


def find(project, plan_id, version=None) -> dict | None:
    rs = [r for r in records(project) if isinstance(r, dict) and r.get('id') == plan_id and
          (version is None or int(r.get('version') or 0) == int(version))]
    return rs[-1] if rs else None


# --------------------------------------------------------------------------- this computer's approvals
KEY_FILE = 'copilot-approval.key'    # in the user's settings folder (assistant.secrets.config_dir), mode 0600
APPROVAL_SCHEME = 'hmac-sha256/2'    # /2: the signature names the project file (a /1 record reads as "elsewhere")
ELSEWHERE = 'approved elsewhere: approve again here'
STATE_NOTE = {'approved': '', 'elsewhere': ELSEWHERE, 'changed': 'does not verify'}


def _key_path() -> str:
    from .secrets import config_dir
    return os.path.join(config_dir(), KEY_FILE)


def machine_key(create: bool = True) -> bytes | None:
    """The secret this computer signs plan approvals with: 256 random bits from the operating system, made on first
    use in the user's settings folder and readable by the user alone. It never leaves the folder and is in no
    project. None when there is none and create is False (nothing was ever approved here)."""
    path = _key_path()

    def read():
        try:
            with open(path, 'rb') as fh:
                k = fh.read().strip()
            return k if len(k) >= 64 else None
        except OSError:
            return None
    k = read()
    if k is not None or not create:
        return k
    import secrets as _secrets
    k = _secrets.token_hex(32).encode('ascii')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:                                        # made whole or not at all: two processes starting at once agree
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        other = read()
        if other is not None:
            return other
        tmp = f'{path}.{os.getpid()}.tmp'       # a damaged key file: replaced (its approvals read as elsewhere)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'wb') as fh:
            fh.write(k)
        os.replace(tmp, path)
        return k
    with os.fdopen(fd, 'wb') as fh:
        fh.write(k)
    return k


def project_ref(project) -> str:
    """What an approval names its project by: the real path of the project's file (links followed), '' for a project
    never saved (or none given). It goes into the signature only: the path itself is not written into the record, so
    a shared project file does not name this computer's folders."""
    path = str(getattr(project, 'path', '') or '')
    if not path:
        return ''
    try:
        return os.path.realpath(os.path.abspath(path))
    except (OSError, ValueError):
        return path


def _approval_payload(rec: dict, project=None) -> bytes:
    """What an approval covers: the plan, its version, when it was approved, every step's kind and settings (by
    their hashes) and the project file it was approved in (project_ref). The status and the runs change as the plan
    runs and are not part of it."""
    return canonical({'what': 'vantage-copilot-approval', 'id': str(rec.get('id')),
                      'version': int(rec.get('version') or 0), 'approved_utc': str(rec.get('approved_utc')),
                      'settings_sha256': str(rec.get('settings_sha256')),
                      'steps': [str(s.get('settings_sha256')) for s in rec['steps']],
                      'project': project_ref(project)})


def sign(rec: dict, project=None) -> dict:
    """Put this computer's signature on an approval record, for this project file (in place; returns it). project:
    the project the record is approved in (None: one never saved)."""
    mac = hmac.new(machine_key(), _approval_payload(rec, project), hashlib.sha256).hexdigest()
    rec['approval'] = {'scheme': APPROVAL_SCHEME, 'mac': mac}
    return rec


def signed_here(rec: dict, project=None) -> bool:
    """The record carries this computer's signature over what it holds now, made for this project file (project: the
    one the record is being used in; None: one never saved)."""
    try:
        ap = rec.get('approval')
        key = machine_key(create=False)
        if key is None or not isinstance(ap, dict) or ap.get('scheme') != APPROVAL_SCHEME:
            return False
        want = hmac.new(key, _approval_payload(rec, project), hashlib.sha256).hexdigest()
        return hmac.compare_digest(want, str(ap.get('mac') or ''))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def intact(rec: dict) -> bool:
    """The record is whole: its steps hash to the stored settings hash. This says the record was not damaged; it
    does not say who approved it (verify does). Reading a finished run's results needs no more than this."""
    try:
        return rec.get('schema') == RECORD_SCHEMA and rec.get('status') in ('approved', 'running', 'done', 'failed',
                                                                            'cancelled') and \
            bool(rec.get('approved_utc')) and plan_sha256(rec['steps']) == rec.get('settings_sha256') and \
            all(step_sha256(s['kind'], s['settings']) == s.get('settings_sha256') for s in rec['steps'])
    except (KeyError, TypeError, AttributeError):
        return False


def approval_state(rec: dict, project=None) -> str:
    """'approved' (whole, and signed by this computer for this project file: it may run), 'elsewhere' (whole, but
    signed on another computer, for another project file (the record was copied, or the project was saved under
    another name or moved since), not signed at all or by an earlier scheme, or signed with a key that is gone:
    approve again here) or 'changed' (not whole: changed after approval, or never approved). project: the project
    the record is being used in; every caller that may run something passes it."""
    if not isinstance(rec, dict) or not intact(rec):
        return 'changed'
    return 'approved' if signed_here(rec, project) else 'elsewhere'


def approval_note(rec: dict, project=None) -> str:
    """'' for a plan approved here for this project, else what to show beside it."""
    return STATE_NOTE[approval_state(rec, project)]


def verify(rec: dict, project=None) -> bool:
    """The record holds what the user approved on this computer for this project file: whole (intact) and signed
    with this computer's key over the plan and the project's path. Only such a record runs anything."""
    return approval_state(rec, project) == 'approved'


def record(plan: Plan, provider='', model='', project=None) -> dict:
    """The approval record of a plan (to store in project.analysis.copilot['plans']), signed by this computer for
    this project file."""
    d = plan.to_dict()
    return sign({'schema': RECORD_SCHEMA, 'id': plan.id, 'version': plan.version, 'title': plan.title,
                 'rationale': plan.rationale, 'request': list(plan.request), 'provider': provider or plan.provider,
                 'model': model or plan.model, 'steps': [{k: s[k] for k in ('kind', 'label', 'settings', 'sources',
                                                                            'warnings', 'notes', 'estimate',
                                                                            'settings_sha256')} for s in d['steps']],
                 'settings_sha256': d['settings_sha256'], 'approved_utc': utc_now(), 'status': 'approved',
                 'runs': []}, project)


def reapprove(project, rec: dict, working_dir='', engine=None) -> tuple[dict | None, list]:
    """The user approved, on this computer and for this project, a plan that was approved elsewhere (another
    computer, another project file, an earlier scheme): (a copy of the record signed here for this project, []) when
    its steps still validate as they are, else (None, the errors). Call it only after the user has seen the plan and
    said yes; the caller stores the result with replace_record()."""
    st = approval_state(rec, project)
    if st == 'approved':
        return copy.deepcopy(rec), []
    if st != 'elsewhere':
        return None, ['The approval record does not verify (it was changed after approval): propose the plan again.']
    plan = Plan(str(rec.get('id')), int(rec.get('version') or 1), str(rec.get('title') or ''),
                str(rec.get('rationale') or ''), list(rec.get('request') or []),
                [Step.from_dict(s) for s in rec['steps']], 'draft', str(rec.get('provider') or ''),
                str(rec.get('model') or ''))
    again = revalidate(project, plan, working_dir, engine)
    if not again.ok:
        return None, again.errors
    if again.settings_sha256() != rec.get('settings_sha256'):
        return None, ['The plan\'s settings no longer validate to themselves here: propose the plan again.']
    out = copy.deepcopy(rec)
    out['approved_utc'] = utc_now()
    return sign(out, project), []


def replace_record(project, rec: dict) -> bool:
    """Put rec in place of the stored record of the same plan and version (after reapprove()); False when the
    project holds none."""
    d = dict(getattr(project.analysis, SLOT, None) or {})
    rs = [r for r in d.get('plans') or [] if isinstance(r, dict)]
    for i in range(len(rs) - 1, -1, -1):
        if rs[i].get('id') == rec.get('id') and int(rs[i].get('version') or 0) == int(rec.get('version') or 0):
            rs[i] = copy.deepcopy(rec)
            d['plans'] = rs
            setattr(project.analysis, SLOT, d)
            return True
    return False


def approve(project, plan: Plan, provider='', model='', working_dir='', engine=None) -> tuple[dict | None, list]:
    """(the record, []) when the plan can be approved: it validates again now; else (None, the errors). The caller
    stores the record (add_record) in the same edit that applies the first step's settings."""
    if plan.status not in ('draft',):
        return None, [f'This plan is {plan.status}: an approved plan cannot be approved again (edit it for a new '
                      'version).']
    again = revalidate(project, plan, working_dir, engine)
    if not again.ok:
        return None, again.errors
    return record(again, provider, model, project), []


def add_record(project, rec: dict):
    """Store an approval record (newest last, at most MAX_RECORDS kept; earlier versions of the same plan that were
    never run are marked superseded)."""
    d = dict(getattr(project.analysis, SLOT, None) or {})
    rs = [r for r in d.get('plans') or [] if isinstance(r, dict)]
    rs.append(copy.deepcopy(rec))
    d['plans'] = rs[-MAX_RECORDS:]
    setattr(project.analysis, SLOT, d)
    return d['plans'][-1]


def gate(project, tk, kind: str, settings: dict) -> tuple[bool, str]:
    """May a page run this, reached from a plan? Only when the project holds an approved, intact record of that plan
    version whose step is of this kind with exactly these settings. (ok, why not)."""
    if not isinstance(tk, dict) or not tk.get('plan'):
        return False, 'No approved plan: a plan runs only after you approve it.'
    rec = find(project, tk.get('plan'), tk.get('version'))
    if rec is None:
        return False, f'No approval record of plan {tk.get("plan")} v{tk.get("version")} in this project.'
    st = approval_state(rec, project)
    if st == 'elsewhere':
        return False, f'Plan {rec.get("id")} v{rec.get("version")} was {ELSEWHERE} (it was approved on another ' \
                      'computer, for another project file, or before approvals named their project).'
    if st != 'approved':
        return False, f'The approval record of plan {rec.get("id")} v{rec.get("version")} does not verify (it was ' \
                      'changed after approval or never approved).'
    i = int(tk.get('step', -1))
    if not 0 <= i < len(rec['steps']):
        return False, f'Plan {rec["id"]} has no step {i + 1}.'
    s = rec['steps'][i]
    if s['kind'] != kind:
        return False, f'Step {i + 1} of plan {rec["id"]} is a {KIND_LABEL.get(s["kind"], s["kind"])}, not a ' \
                      f'{KIND_LABEL.get(kind, kind)}.'
    want = s['settings']
    have = settings
    if kind == 'carla_live':                # the page holds the cameras and the scale; the runner times the faults
        want = {k: want.get(k) for k in ('cameras', 'scale')}
        have = {k: settings.get(k) for k in ('cameras', 'scale')}
    if not same(want, have):
        fa, fb = flatten(want), flatten(have)
        keys = [k for k in sorted(set(fa) | set(fb)) if not same(fa.get(k), fb.get(k))]
        return False, (f'The page\'s settings differ from the approved plan ({", ".join(keys[:4])}): approve the '
                       'changed plan first.')
    return True, ''


# --------------------------------------------------------------------------- checks and estimates of round 14's studies
# (the ones that look for CARLA: tests replace _carla_root_found here; the others are in copilot_checks)
def _carla_root_found() -> bool:
    try:
        from ..core import simcampaign as SC
        if hasattr(SC, '_carla_root'):
            return bool(SC._carla_root())
        from ..sim import server as SV
        return bool(SV.candidate_roots())
    except Exception:                       # noqa: BLE001
        return False


def _carla_ready(project, errors, warnings, notes, port=None, tm_port=None) -> bool:
    """The CARLA a study needs: a server on the port (or a CARLA folder to start one from) and CARLA's client Python;
    errors say what is missing. True when the app starts the server."""
    from ..core import simcampaign as SC
    from ..core import simrig as SR
    sim = SR.settings_of(project)
    port, tm = int(port or sim.port), int(tm_port or sim.tm_port)
    will_start = _check_ports(project, port, tm, errors, warnings, notes, sim.memory_gb)
    if not SC.carla_python():
        errors.append('This needs CARLA, and no CARLA client Python is set: choose the CARLA folder on Simulate ▸ '
                      'CARLA (or run it on recordings you already have).')
    elif will_start and not _carla_root_found():
        errors.append(f'This needs CARLA: no server answers on port {port} and no CARLA folder is set to start one '
                      '(Simulate ▸ CARLA).')
    warnings.append(LIMITS_DOC['carla_vehicle'])
    return will_start


def check_study(project, st, errors, warnings, notes, est, working_dir=''):
    {'rig_perception': _chk_rig_perception, 'foundation_range': _chk_foundation, 'robust_perception': _chk_robust,
     'redrive': _chk_redrive, 'design': _chk_design, 'perf_model_train': _chk_train,
     'perf_model_campaign': _chk_campaign, 'risk_coverage': _chk_risk,
     'fleet_twin': _chk_fleet}[st.kind](project, st.settings, errors, warnings, notes, est, working_dir)


def _chk_rig_perception(project, s, errors, warnings, notes, est, working_dir):
    from ..core import perception_scenes as PS
    from ..core import rig_perception as RP
    from ..core import simcampaign as SC
    rs = RP.RigPerceptionSettings.from_dict(study_part('rig_perception', s))
    mode = 'keyframes' if rs.instants == 'keyframes' else 'all'
    carla, carla_s, images = False, 0.0, 0
    if s.get('source') == 'carla':
        carla = True
        ss = PS.SceneSetSettings.from_dict(rs.scene_set)
        e = PS.estimate(project, ss)
        for m in e.get('problems') or []:
            (warnings if 'only the first' in m else errors).append(m)
        if not e.get('drives'):
            errors.append('The scene set has nothing to drive for these variants.')
        _carla_ready(project, errors, warnings, notes, ss.port or None, ss.tm_port or None)
        warnings.append(LIMITS_DOC['scene_set'])
        todo = max(int(e.get('drives') or 0) - int(e.get('done') or 0), 0)
        dur = float(ss.duration_s or PS.scene_set(ss.set_id)['duration_s'])
        # simcampaign's cost model (this machine's measured drives where there are any), else bev's measured drive
        carla_s = float(e.get('remaining_s') or 0.0) or todo * COST_SCENE_SET_DRIVE_S * dur / 12.0
        vs = [v for v in project.variants if v.uid in (ss.variants or [project.variant.uid])]
        cams = sum(sum(1 for c in v.cameras if c.visible) for v in vs) / max(len(vs), 1)
        images = int(int(e.get('drives') or 0) * dur * LIDAR_HZ * cams / max(rs.frame_step, 1))
        notes.append(f'Scene set {ss.set_id}: {e.get("text", "")}')
        rigs = [v.name for v in vs]
    else:
        if not rs.recordings:
            errors.append('Name the recordings with ground truth (get_catalogue topic recordings), or set source '
                          'carla to drive a perception scene set.')
        images, _f, rigs = _rec_errors(project, [r['path'] for r in rs.recordings], errors, working_dir, mode,
                                       rs.frame_step, {r['path']: r.get('rig') or '' for r in rs.recordings})
    if len(set(rigs)) < 2:
        notes.append('One rig: its figures with intervals, no rig-against-rig comparison.')
    models = []
    if rs.backend == 'lifted':
        models.append(rs.model)
        _detector_ok(rs.model, errors)
    else:
        notes.append(f'{rs.backend[9:]}: the external detector set up on this computer (checked when it runs).')
    warnings.append(LIMITS_DOC['perception_detector'])
    if s.get('records'):
        notes.append('Its perception records are added to the learned model\'s store.')
    if s.get('focus'):
        notes.append('The answer looks at the ' + _and(s['focus']) + ' sectors; the study measures every region.')
    secs = images * SC.EVAL_COST_S['detection']
    _needs(est, carla=carla, models=models)
    est.update(images=images, seconds=round(secs, 1), carla_s=round(carla_s, 1), disk_mb=DISK_MB['rig_perception'],
               basis='detection 0.2 s per image (the campaign cost model; seconds when the 2D detections are cached)'
                     + ('; the scene set\'s drives by the campaign cost model (measured drives on this machine where '
                        'there are any; about 6.5 min per 12 s six-camera drive measured on the standard set)'
                        if carla else ''),
               text=(f'about {_hm(carla_s)} of CARLA, then ' if carla else '') +
                    f'{images:,} camera images, about {_hm(secs)} of detection · at most '
                    f'{DISK_MB["rig_perception"]:g} MB')


def _chk_foundation(project, s, errors, warnings, notes, est, working_dir):
    from ..core import detection as DT
    from ..core import foundation_models as FM
    from ..core import foundation_range as FR
    fs = FR.FoundationSettings.from_dict(study_part('foundation_range', s))
    if not fs.detectors and not fs.depth_model:
        errors.append('Choose at least one detector or a depth model.')
    models = list(fs.detectors) + ([fs.depth_model] if fs.depth_model else [])
    torch_need = any(m in FM.SPECS for m in models)
    if torch_need:
        why = FM.torch_missing()
        if why:
            errors.append(f'{why} (the foundation models need it).')
    for mid in models:
        if mid in DT.MODELS:
            _detector_ok(mid, errors, DT.status(mid).get('name') or mid)
            continue
        if mid in FM.SPECS and not FM.allowed(mid, fs.opt_in):
            errors.append(f'{FM.SPECS[mid].name}: {FM.SPECS[mid].licence_note}')
        st_ = FM.status(mid, verify=False)
        if not st_.get('present'):
            errors.append(f'{FM.model_label(mid) if hasattr(FM, "model_label") else mid} is not downloaded: '
                          + LIMITS_DOC['foundation_models'])
    carla, carla_s, images = False, 0.0, 0
    if fs.source == 'sweep':
        carla = True
        pl = FR.sweep_plan(project, fs)
        n = len(pl.get('drives') or [])
        if not n:
            errors.append('Nothing to sweep: choose sweep cameras of the variant and classes CARLA can stand in.')
        _carla_ready(project, errors, warnings, notes)
        carla_s = n * COST_SWEEP_DRIVE_S
        cams = [c for c in project.variant.cameras if c.visible and c.tag in fs.sweep_cameras]
        images = n * len(cams) * int(fs.sweep_frames)
        notes.append(f'{len(pl.get("placements") or [])} placements in {n} drives (Town {fs.town}, {fs.weather}).')
    else:
        if not fs.recordings:
            errors.append('Name the recordings with ground truth, or set source sweep to stand the classes at known '
                          'ranges in CARLA.')
        imgs, _f, _l = _rec_errors(project, fs.recordings, errors, working_dir, 'all', fs.frame_step,
                                   reader='frames')
        images = imgs
    kinds = (1 if fs.views in ('fisheye', 'both') else 0) + (len(fs.view_yaws) if fs.views in ('pinhole', 'both')
                                                               else 0)
    evals = images * max(kinds, 1) * max(len(models), 1)
    secs = evals * COST_FOUNDATION_EVAL_S
    warnings.append(LIMITS_DOC['foundation_models'])
    _needs(est, carla=carla, gpu='recommended' if torch_need else 'no', torch=torch_need, models=models)
    est.update(images=images, evaluations=evals, seconds=round(secs, 1), carla_s=round(carla_s, 1),
               disk_mb=DISK_MB['foundation_range'],
               basis='0.39 s per image and model on the RTX 5080 (the round-14 sweep study)'
                     + ('; sweep drives about 63 s each (measured: 60 drives in 63 min)' if carla else ''),
               text=(f'about {_hm(carla_s)} of CARLA, then ' if carla else '') +
                    f'{evals:,} image × model evaluations, about {_hm(secs)} on a GPU · at most '
                    f'{DISK_MB["foundation_range"]:g} MB')


def _chk_campaign(project, s, errors, warnings, notes, est, working_dir):
    from ..core import perf_model as PM
    from ..core import rig_perception as RP
    from ..core import simcampaign as SC
    from ..core import simrig as SR
    pm = PM.PerfModelSettings.from_dict(study_part('perf_model_campaign', s))
    cands = _campaign_candidates(project, s)
    if not cands:
        errors.append('No variant with a camera to evaluate.')
    rounds = int(s.get('rounds') or 1)
    n_eval = min(len(cands), pm.k * rounds)
    model = RP.RigPerceptionSettings().model
    _detector_ok(model, errors)
    _carla_ready(project, errors, warnings, notes)
    n = _store_count(project, errors)
    if n < pm.min_records:
        notes.append(f'The store has {n} records (fewer than {pm.min_records}): the first round spreads its picks over '
                     'the rigs by geometry, the model trains once there are enough.')
    sim = SR.settings_of(project)
    dur = float(s.get('duration_s') or sim.duration_s)
    per_s, over = SC.COST_DEFAULT['full']
    wall = over + per_s * (dur + float(sim.warmup_s))
    cams = sum(sum(1 for c in v.cameras if c.visible) for v in cands) / max(len(cands), 1)
    images = int(n_eval * dur * LIDAR_HZ * cams)
    ev = images * SC.EVAL_COST_S['detection']
    carla_s = n_eval * wall
    notes.append(f'{n_eval} of {len(cands)} variants evaluated: {rounds} round' + ('s' if rounds != 1 else '') +
                 f' of {pm.k}, the model retrained after each and saved.')
    warnings.append(LIMITS_DOC['perf_model'])
    _needs(est, carla=True, models=[model])
    est.update(rigs=n_eval, seconds=round(ev, 1), carla_s=round(carla_s, 1), disk_mb=DISK_MB['perf_model_campaign'],
               basis='the campaign cost model per drive (full ground truth) and 0.2 s per image of detection',
               text=f'{n_eval} rigs driven {dur:g} s each, about {_hm(carla_s)} of CARLA and {_hm(ev)} of detection')


def run_study_kind(project, kind, settings, out_dir, engine=None, ticket=None, progress=None, cancel=None,
                   hooks=None, log=None) -> StudyRun:
    """Run one approved study step headless: refused (exit 10) unless the project holds an approved, intact record
    of the ticket's plan whose step is this kind with exactly these settings (gate); then the step's page settings
    are merged into the project (apply_study_settings: pass a snapshot from a thread), the module runs, its export is
    written into out_dir and its summary() returned. hooks: stand-ins for the tests and the app ('detector',
    'backend', 'detectors', 'depth', 'runner', 'python', 'evaluator', 'coverage')."""
    if kind not in STUDY_KINDS:
        raise KeyError(kind)
    ok, why = gate(project, ticket, kind, settings)
    if not ok:
        return StudyRun(EXIT_REFUSED, why)
    hooks = hooks or {}
    stop = cancel or (lambda: False)
    say = log or (lambda m: None)
    apply_study_settings(project, kind, settings)
    os.makedirs(out_dir, exist_ok=True)
    try:
        r = _STUDY_RUN[kind](project, settings, out_dir, engine, progress, stop, hooks, say)
    except KeyboardInterrupt:
        return StudyRun(130, 'interrupted', out_dir=out_dir)
    r.out_dir = out_dir
    r.files = _stamped(project, r.files, out_dir, ticket)
    if r.summary is not None:
        from ..core import provenance as PV
        r.summary = PV.scrub(_jsonable(r.summary))
    if r.rc == 0 and stop():
        r.rc, r.message = 130, 'cancelled'
    return r


def offline_plan(project, text, working_dir='', engine=None, prev=None) -> 'Plan | None':
    """A plan from the deterministic planner (provider 'vantage', no model), or None when it does not know the
    request. It is checked and estimated like any plan and needs the same approval."""
    steps = offline_steps(project, text, working_dir)
    if not steps:
        return None
    kind = steps[0]['kind']
    return build(project, steps, KIND_LABEL[kind], f'Read on this computer from your request ({STUDY_ABOUT.get(kind, ("",))[0]}).'
                 [:600], prev=None, request=str(text or ''), provider='vantage', model='deterministic planner',
                 working_dir=working_dir, engine=engine)
