"""A step's settings: defaults, cleaning, words and meaning (split out of copilot.py in round 18; copilot.py
re-exports every name).

What a kind's settings are when the page was never changed (defaults), the page's own cleaning of a value (clean),
which keys a step may set (allowed_keys), every value in words for the plan card and the model (value_text,
change_text …), which settings a step does not use (unused), and whether a value the page changed still means the
same (meaning). These change with the pages' settings, not with the approvals or the checks.
"""
from __future__ import annotations

import copy
import math
import os
import re

from .copilot_base import (
    IMAGE_FORMATS, LIVE_SCALE, STUDIES, STUDY_KINDS, TEXT_MAX, _cut, _g, _human, _num, _resolve_recording, _tags,
    flatten,
)
from .copilot_study import (
    STUDY_EMPTY_TEXT, clean_study, study_defaults, study_item_texts, study_unused, study_value_text,
)


# =========================================================================== the kinds: a step's settings
def defaults(kind: str, project) -> dict:
    """The settings a step of this kind starts from: what the page holds now (its default when never changed)."""
    if kind == 'carla_run':
        from ..core import simrig as SR
        return SR.settings_of(project).to_dict()
    if kind == 'campaign':
        from ..core import simcampaign as SC
        return SC.settings_of(project).to_dict()
    if kind == 'detection':
        from ..core import detection_eval as DE
        return DE.settings_of(project).to_dict()
    if kind == 'critical_carla':
        from ..core import critical_carla as CC
        return CC.settings_of(project).to_dict()
    if kind == 'carla_live':
        return {'cameras': [c.tag for c in project.variant.cameras if c.visible], 'scale': LIVE_SCALE,
                'duration_s': 0.0, 'faults': []}
    if kind == 'experiment':
        from ..core import experiments as EX
        return EX.settings_of(project).to_dict()
    if kind == 'sample_dataset':
        from ..core import dataset as DSET
        return DSET.DatasetSettings.from_dict(project.analysis.dataset or {}).to_dict()
    if kind == 'study':
        return {'study': 'blind_volume', 'height': 2.0, 'object_height': 0.9, 'tolerance_deg': None,
                'tolerance_mm': None, 'condition': ''}
    if kind == 'export':
        return {'formats': [], 'folder': '', 'frame': 'rear_axle', 'units': 'm', 'angles': 'deg'}
    if kind in STUDY_KINDS:
        return study_defaults(kind, project)
    raise KeyError(kind)


def _fix_experiment(d: dict, project) -> dict:
    """Experiment factors may name their camera or sensor by tag: the settings store uids."""
    v = project.variant
    out = copy.deepcopy(d)
    for f in out.get('factors') or []:
        if not isinstance(f, dict):
            continue
        t = str(f.get('target') or '')
        if f.get('kind') == 'camera' and v.cam(t) is None:
            c = v.by_tag(t) if hasattr(v, 'by_tag') else None
            if c is not None:
                f['target'] = c.uid
        elif f.get('kind') == 'sensor' and v.sensor(t) is None:
            s = next((x for x in v.sensors if x.tag == t), None)
            if s is not None:
                f['target'] = s.uid
    return out


def clean(kind: str, d: dict, project, working_dir='') -> tuple[dict, list]:
    """(settings as the page's settings class keeps them, problems): the class's own from_dict (unknown keys dropped,
    numbers clamped, words checked), and for the parts it does not check, the app's own validators."""
    bad = []
    d = d if isinstance(d, dict) else {}
    if kind == 'carla_run':
        from ..core import simrig as SR
        from ..sim import carla_bridge as CB
        st = SR.SimSettings.from_dict(d)
        _, why = CB.clean_faults(d.get('faults'), _tags(project))
        bad += why
        sc = d.get('scenario') if isinstance(d.get('scenario'), dict) else {}
        if sc:
            _, why = CB.clean_scenario(sc.get('name'), sc.get('params'))
            bad += why
        _, why = CB.clean_actors(d.get('actors'))
        bad += why
        return st.to_dict(), bad
    if kind == 'campaign':
        from ..core import simcampaign as SC
        return SC.CampaignSettings.from_dict(d).to_dict(), bad
    if kind == 'detection':
        from ..core import detection_eval as DE
        dd = dict(d)
        if isinstance(dd.get('recordings'), list):
            dd['recordings'] = [_resolve_recording(r, project, working_dir) for r in dd['recordings'] if str(r).strip()]
        return DE.DetectionSettings.from_dict(dd).to_dict(), bad
    if kind == 'critical_carla':
        from ..core import critical_carla as CC
        return CC.CriticalCarlaSettings.from_dict(d).to_dict(), bad
    if kind == 'carla_live':
        return _clean_live(d, project)
    if kind == 'experiment':
        from ..core import experiments as EX
        return EX.ExperimentSettings.from_dict(_fix_experiment(d, project)).to_dict(), bad
    if kind == 'sample_dataset':
        from ..core import dataset as DSET
        return DSET.DatasetSettings.from_dict(d).to_dict(), bad
    if kind == 'study':
        return _clean_study(d)
    if kind == 'export':
        return _clean_export(d)
    if kind in STUDY_KINDS:
        return clean_study(kind, d, project, working_dir)
    raise KeyError(kind)


def _clean_live(d, project):
    from ..core import simrig as SR
    from ..sim import live as LV
    bad = []
    vis = [c.tag for c in project.variant.cameras if c.visible]
    cams = d.get('cameras')
    if isinstance(cams, str):
        cams = [t.strip() for t in cams.split(',') if t.strip()]
    if not isinstance(cams, list) or not cams:
        cams = list(vis)
    unknown = [str(t) for t in cams if t not in vis]
    if unknown:
        bad.append(f'No visible camera {", ".join(unknown)} (cameras: {", ".join(vis) or "none"}).')
    cams = [t for t in vis if t in cams]
    lo = SR.LIMITS['image_scale'][0]
    scale = _num(d.get('scale', LIVE_SCALE), lo, 1.0)
    dur = _num(d.get('duration_s', 0.0), 0.0, 3600.0)
    faults = []
    for i, f in enumerate(d.get('faults') or []):
        if not isinstance(f, dict):
            bad.append(f'Live fault {i + 1}: not an object.')
            continue
        at = _num(f.get('at_s'), 0.0, 3600.0)
        if at is None:
            bad.append(f'Live fault {i + 1}: at_s (seconds after the streams start) is missing.')
            continue
        raw = f.get('fault') if isinstance(f.get('fault'), dict) else {k: v for k, v in f.items() if k != 'at_s'}
        try:
            faults.append({'at_s': round(at, 3), 'fault': LV.parse_fault(raw, cams)})
        except ValueError as e:
            bad.append(f'Live fault {i + 1}: {e}')
    faults.sort(key=lambda x: x['at_s'])
    out = {'cameras': cams, 'scale': round(scale if scale is not None else LIVE_SCALE, 2),   # the page's whole percent
           'duration_s': round(dur or 0.0, 3), 'faults': faults}
    if out['duration_s'] and any(f['at_s'] >= out['duration_s'] for f in faults):
        bad.append('A live fault is scheduled after the live rig stops (duration_s).')
    return out, bad


def _clean_study(d):
    from ..core.weather import IDS as WEATHER_IDS
    bad = []
    st = d.get('study')
    if st not in STUDIES:
        bad.append(f'study must be one of {", ".join(STUDIES)}.')
        st = 'blind_volume'
    out = {'study': st, 'height': _num(d.get('height', 2.0), 0.3, 4.0) or 2.0,
           'object_height': _num(d.get('object_height', 0.9), 0.1, 2.5) or 0.9,
           'tolerance_deg': _num(d.get('tolerance_deg'), 0.0, 30.0), 'tolerance_mm': _num(d.get('tolerance_mm'), 0.0,
                                                                                          500.0),
           'condition': d.get('condition') if d.get('condition') in WEATHER_IDS else ''}
    return out, bad


def _clean_export(d):
    from ..core import exporters as ex
    bad = []
    ids = []
    for f in d.get('formats') or []:
        f = str(f).strip()
        try:
            ex.format_by_id(f)
        except (KeyError, ValueError):
            bad.append(f'No export format {f!r}.')
            continue
        if f in IMAGE_FORMATS:
            bad.append(f'{f} is rendered by the app window: export it from the Export dialog.')
            continue
        if f not in ids:
            ids.append(f)
    folder = str(d.get('folder') or '').strip().replace('\\', '/')
    if folder.startswith('/') or folder.startswith('~') or '..' in folder.split('/'):
        bad.append('The export folder is relative to the working folder (no .. and no absolute path).')
        folder = ''
    from ..core.project import FRAME_PRESETS
    frame = d.get('frame') or 'rear_axle'
    if frame not in FRAME_PRESETS:                 # refused, not swapped for the rear axle (wrong coordinates)
        bad.append(f'No export frame {frame!r}: one of {", ".join(FRAME_PRESETS)}.')
        frame = 'rear_axle'
    out = {'formats': ids, 'folder': folder[:200], 'frame': frame,
           'units': d.get('units') if d.get('units') in ('m', 'mm') else 'm',
           'angles': d.get('angles') if d.get('angles') in ('deg', 'rad') else 'deg'}
    if not ids:
        bad.append('Name at least one export format (get_catalogue topic export_formats).')
    return out, bad


def allowed_keys(kind: str, settings: dict) -> set:
    """The keys a step's values may set: every key of the kind's settings, and the chosen scenario's parameters."""
    keys = set(flatten(settings)) | set(settings)
    for k, v in list(settings.items()):
        if isinstance(v, dict):
            keys.add(k)
    if kind == 'carla_run':
        from ..sim import carla_bridge as CB
        for name, spec in CB.SCENARIOS.items():
            keys |= {f'scenario.params.{p}' for p in spec[2]}
        keys |= {'scenario', 'scenario.name', 'scenario.params', 'ground_truth'}
    if kind == 'campaign':
        keys.add('template')
    return keys


# =========================================================================== values in words
def generic_text(v, depth=0) -> str:
    """Any structured value in plain words: a list as its items, an object as 'key value' pairs."""
    if v is None or v == '':
        return '—'
    if isinstance(v, bool):
        return 'on' if v else 'off'
    if isinstance(v, (int, float)):
        return _g(v)
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        if not v:
            return 'none'
        if all(not isinstance(x, (list, dict)) for x in v):
            return ', '.join(generic_text(x) for x in v)
        return ' · '.join(generic_text(x, depth + 1) for x in v)
    if isinstance(v, dict):
        if not v:
            return 'the page\'s defaults' if depth == 0 else 'none'
        parts = []
        for k, x in v.items():
            t = generic_text(x, depth + 1)
            parts.append(f'{_human(k)} {"(" + t + ")" if isinstance(x, (list, dict)) and x else t}')
        return ', '.join(parts)
    return str(v)


def weather_text(w) -> str:
    """'HardRainSunset', 'Vantage fog', 'the project's condition'."""
    w = str(w or '')
    if w == 'project':
        return 'the project\'s condition'
    if w.startswith('vantage:'):
        from ..core import weather as WX
        cid = w.split(':', 1)[1]
        name = next((c.name for c in WX.PRESETS if c.id == cid), cid.replace('_', ' '))
        return f'Vantage {name[:1].lower()}{name[1:]}'
    return w or '—'


def _tag_of(project, uid):
    if project is None:
        return uid
    v = project.variant
    c = v.cam(uid) if hasattr(v, 'cam') else None
    if c is not None:
        return c.tag
    s = v.sensor(uid) if hasattr(v, 'sensor') else None
    return s.tag if s is not None else uid


def factor_text(d, project=None, raw=False) -> str:
    """'F pitch 25–45° (5 levels)', 'F lens h05r2, h03r2', 'All cameras z offset ±0.05 m', 'Weather fog, clear'.
    raw: the numbers as asked (before the page's limits), to say what a limit changed."""
    from ..core import experiments as EX
    if isinstance(d, dict) and project is not None:
        d = _fix_experiment({'factors': [d]}, project)['factors'][0]
    f = EX.Factor.from_dict(d)
    if f is None:
        return generic_text(d, 1)
    if raw and not f.categorical:
        for k in ('lo', 'hi', 'levels', 'mean', 'sd'):
            x = EX._num(d.get(k))
            if x is not None:
                setattr(f, k, int(x) if k == 'levels' else x)
    name = EX.factor_label(f, project) if project is not None else (f.name or f'{f.target or f.kind} {f.attr}')
    if f.categorical:
        return f'{name} {", ".join(f.choices) or "(no levels)"}'
    u = f.unit
    sp = '' if u in ('°', '') else ' '
    if f.mode == 'offset' and math.isclose(f.lo, -f.hi):
        rng = f'±{_g(f.hi)}{sp}{u}'
    else:
        rng = f'{_g(f.lo)}–{_g(f.hi)}{sp}{u}'
    extra = []
    if f.levels:
        extra.append(f'{f.levels} levels')
    if f.dist != 'uniform':
        extra.append(f'{EX.DIST_LABEL[f.dist].lower()} {_g(f.mean)} ± {_g(f.sd)}{sp}{u}')
    return f'{name} {rng}' + (f' ({", ".join(extra)})' if extra else '')


def response_text(d, project=None) -> str:
    """'Blind ground in the ROI (m²), less is better', with its parameters and target when it has them."""
    from ..core import experiments as EX
    r = EX.clean_response(d) if isinstance(d, dict) else None
    if r is None:
        return generic_text(d, 1)
    rr = EX.resolve_response(r, project)
    t = rr.label + (f' ({rr.unit})' if rr.unit else '')
    if rr.better in ('<=', '<'):
        t += ', less is better'
    elif rr.better in ('>=', '>'):
        t += ', more is better'
    if rr.target is not None and rr.op:
        t += f', target {EX.RQ.OP_TEXT.get(rr.op, rr.op)} {_g(rr.target)}' + (f' {rr.unit}' if rr.unit else '')
    return t


_AXES = {'deg': ('yaw', 'pitch', 'roll'), 'm': ('x', 'y', 'z')}


def carla_fault_text(f) -> str:
    """A CARLA drive's fault: 'F turned pitch +1°', 'L1 range bias +5 cm', 'R drops 5 %', 'F frozen 2–3 s'."""
    if not isinstance(f, dict) or 'kind' not in f:
        return generic_text(f, 1)
    tag, k = f.get('tag', '?'), f['kind']
    try:
        if k == 'rotation':
            bits = [f'{n} {float(v):+g}°' for n, v in zip(_AXES['deg'], f['deg']) if v]
            return f'{tag} turned ' + (', '.join(bits) or '0°')
        if k == 'translation':
            bits = [f'{n} {100 * float(v):+g} cm' for n, v in zip(_AXES['m'], f['m']) if v]
            return f'{tag} moved ' + (', '.join(bits) or '0 cm')
        if k == 'clock_offset':
            return f'{tag} stamped {float(f["ms"]):+g} ms'
        if k == 'range_bias':
            return f'{tag} range bias {100 * float(f["m"]):+g} cm'
        if k == 'drop':
            if 'frames' in f:
                fr = list(f['frames'])
                return f'{tag} drops frames ' + ', '.join(str(x) for x in fr[:8]) + (' …' if len(fr) > 8 else '')
            return f'{tag} drops {100 * float(f["rate"]):g} %'
        if k == 'freeze':
            return f'{tag} frozen {_g(f["from_s"])}–{_g(f["to_s"])} s'
    except (KeyError, TypeError, ValueError):
        pass
    return generic_text(f, 1)


def live_fault_text(item) -> str:
    """A live-rig fault on its schedule: 'at 2 s: F turned pitch +1° for 3 s'."""
    if not isinstance(item, dict) or not isinstance(item.get('fault'), dict):
        return generic_text(item, 1)
    from ..sim import live as LV
    f = item['fault']
    try:
        what = LV.describe_fault(f)
    except (KeyError, TypeError, ValueError):
        what = generic_text(f, 1)
    return f'at {_g(item.get("at_s", 0))} s: {f.get("tag", "?")} {what}'


def fault_set_text(fs) -> str:
    """A campaign's fault set: 'rotation of F, ML by 0.1, 0.2, 0.5° (yaw, pitch, roll; signs alternate)'."""
    if not isinstance(fs, dict) or 'kind' not in fs:
        return generic_text(fs, 1)
    from ..core import simcampaign as SC
    k = fs['kind']
    unit = SC.FAULT_UNIT.get(k, '')
    mags = ', '.join(_g(m) for m in fs.get('magnitudes') or [])
    t = f'{SC.FAULT_LABEL.get(k, k).lower()} of {", ".join(fs.get("tags") or []) or "every sensor"}'
    if mags:
        t += f' by {mags}{"" if unit in ("°", "%") else " "}{unit}'
    extra = []
    if fs.get('axes'):
        extra.append(', '.join(fs['axes']))
    if fs.get('signs'):
        extra.append(f'signs {fs["signs"]}')
    return t + (f' ({"; ".join(extra)})' if extra else '')


def actor_text(a) -> str:
    """An actors scene's actor: 'child at 12, −2 m', 'car at 20, 3.5 m facing 90°'."""
    if not isinstance(a, dict) or 'kind' not in a:
        return generic_text(a, 1)
    p = a.get('pose') or {}
    t = f'{a["kind"].replace("blueprint:", "")} at {_g(p.get("x", 0))}, {_g(p.get("y", 0))} m'
    if p.get('z'):
        t += f' (z {_g(p["z"])} m)'
    if p.get('yaw'):
        t += f' facing {_g(p["yaw"])}°'
    return t


def _scenario_label(name) -> str:
    from ..sim import carla_bridge as CB
    return CB.SCENARIOS.get(name, (str(name),))[0]


def _item_texts(kind, key, value, project=None, raw=False) -> list | None:
    """The items of a list setting in words (None: not a list this module knows)."""
    base = key.split('.')[-1]
    if not isinstance(value, list):
        return None
    if kind == 'experiment' and key == 'factors':
        return [factor_text(f, project, raw) for f in value]
    if kind == 'experiment' and key == 'responses':
        return [response_text(r, project) for r in value]
    if key == 'faults' and kind == 'carla_live':
        return [live_fault_text(f) for f in value]
    if base == 'faults':
        return [carla_fault_text(f) for f in value]
    if base == 'actors':
        return [actor_text(a) for a in value]
    if kind == 'campaign' and key == 'fault_sets':
        return [fault_set_text(f) for f in value]
    if kind == 'campaign' and key == 'scenarios':
        return [_scenario_label(s.get('name')) + (f' ({generic_text(s["params"], 1)})' if s.get('params') else '')
                if isinstance(s, dict) else _scenario_label(s) for s in value]
    if kind == 'campaign' and key == 'weathers':
        return [weather_text(w) for w in value]
    if kind == 'campaign' and key == 'evaluators':
        from ..core import simcampaign as SC
        return [SC.EVALUATOR_LABEL.get(e, e) for e in value]
    if kind == 'campaign' and key == 'variants' and project is not None:
        return [next((v.name for v in project.variants if v.uid == u), u) for u in value]
    if kind in ('detection', 'foundation_range', 'robust_perception') and key == 'recordings':
        return [os.path.basename(str(r).rstrip('/\\')) or str(r) for r in value]
    if kind in STUDY_KINDS:
        t = study_item_texts(kind, key, value, project)
        if t is not None:
            return t
    if kind == 'export' and key == 'formats':
        from ..core import exporters as ex
        out = []
        for f in value:
            try:
                out.append(ex.format_by_id(f).label)
            except (KeyError, ValueError):
                out.append(str(f))
        return out
    return [generic_text(x, 1) for x in value]


def value_text(kind, key, value, project=None, unit='', scale=1.0) -> str:
    """A setting's value in words, as the plan card shows it (unit and scale: the page's own, for a number)."""
    base = key.split('.')[-1]
    if isinstance(value, bool):
        return 'on' if value else 'off'
    if isinstance(value, (int, float)):
        if kind == 'critical_carla' and key == 'spawn_points':
            return _g(value)
        return f'{_g(value * scale)} {unit}'.strip()
    if isinstance(value, str):
        if base == 'weather' or (kind == 'campaign' and key == 'base.weather'):
            return weather_text(value)
        if kind == 'experiment' and key == 'variant':
            if not value:
                return 'the active variant'
            v = next((v for v in project.variants if v.uid == value), None) if project is not None else None
            return v.name if v is not None else value
        if kind == 'experiment' and key == 'design':
            from ..core import experiments as EX
            return EX.DESIGN_LABEL.get(value, value)
        if base == 'name' and key.startswith(('scenario.', 'base.scenario.')):
            return _scenario_label(value)
        if kind in STUDY_KINDS:
            t = study_value_text(kind, key, value, project)
            if t is not None:
                return t
        return value if value else '—'
    if value is None:
        return '—'
    if isinstance(value, list):
        if not value and kind in STUDY_KINDS and (kind, key) in STUDY_EMPTY_TEXT:
            return STUDY_EMPTY_TEXT[(kind, key)]
        if not value:
            return {'cameras': 'every camera', 'variants': 'the active variant',
                    'weathers': 'the base drive\'s weather', 'scenarios': 'the base drive\'s scenario',
                    'faults': 'none', 'actors': 'none', 'recordings': 'none'}.get(base, 'none')
        if kind == 'critical_carla' and key == 'spawn_points':
            return 'chosen by the seed' if value == [-1] else 'points ' + ', '.join(_g(x) for x in value)
        if kind == 'detection' and key == 'range_edges':
            e = [_g(x) for x in value]
            return ', '.join(f'{a}–{b}' for a, b in zip(['0'] + e, e)) + f', {e[-1]}+ m'
        if kind == 'detection' and key in ('height_edges',):
            return ', '.join(_g(x) for x in value) + ' px'
        if kind == 'detection' and key == 'view_yaws':
            return ', '.join(f'{_g(x)}°' for x in value)
        items = _item_texts(kind, key, value, project)
        return _cut(' · '.join(items) if any(' ' in t for t in items) else ', '.join(items))
    if isinstance(value, dict):
        if kind == 'critical_carla' and key == 'actors':
            names = {}
            if project is not None:
                from ..core import critical as CR
                names = {t['uid']: t['name'] for t in CR.settings_of(project).targets}
            return _cut(', '.join(f'{names.get(u, u)}: {c}' for u, c in value.items()) or 'each target\'s own kind')
        return _cut(generic_text(value))
    return _cut(generic_text(value))


def change_text(kind, key, before, after, project=None, label='', unit='', scale=1.0) -> str:
    """One changed setting in words: 'Traffic 30 → 20 vehicles', 'Weather HardRainSunset → Vantage fog'; a list
    setting as what was added or removed ('Factors: added F lens h05r2, h03r2')."""
    label = label or _human(key).capitalize()
    if isinstance(before, list) or isinstance(after, list):
        a = before if isinstance(before, list) else []
        b = after if isinstance(after, list) else []
        ta, tb = _item_texts(kind, key, a, project) or [], _item_texts(kind, key, b, project) or []
        if kind == 'carla_live' and key == 'cameras' or key.split('.')[-1] in ('cameras', 'classes', 'seeds',
                                                                               'evaluators', 'formats', 'weathers'):
            added = [t for t in tb if t not in ta]
            removed = [t for t in ta if t not in tb]
        elif len(a) == len(b):
            pairs = [(x, y) for x, y in zip(ta, tb) if x != y]
            if pairs and len(pairs) <= 2:
                return f'{label}: ' + '; '.join(f'{x} → {y}' for x, y in pairs)
            added, removed = [t for t in tb if t not in ta], [t for t in ta if t not in tb]
        else:
            added, removed = [t for t in tb if t not in ta], [t for t in ta if t not in tb]
        bits = []
        if added:
            bits.append('added ' + ' · '.join(added))
        if removed:
            bits.append('removed ' + ' · '.join(removed))
        return _cut(f'{label}: ' + ('; '.join(bits) if bits else 'reordered'), 2 * TEXT_MAX)
    num = isinstance(before, (int, float)) and isinstance(after, (int, float)) and not isinstance(before, bool) \
        and not isinstance(after, bool)
    if num:
        return f'{label} {_g(before * scale)} → {_g(after * scale)}' + (f' {unit}' if unit else '')
    tb_ = value_text(kind, key, before, project, unit, scale) if before is not None else 'not set'
    ta_ = value_text(kind, key, after, project, unit, scale) if after is not None else 'not set'
    return _cut(f'{label} {tb_} → {ta_}', 2 * TEXT_MAX)


# =========================================================================== settings a step does not use
# The experiment page shows a design's own fields only (ui/workspaces/experiments_ws.DESIGN_FIELDS; a test keeps the
# two in step): a value for another design's field is not used by this one.
DESIGN_USES = {'samples': ('lhs', 'montecarlo'), 'sobol_n': ('sobol',), 'morris_r': ('morris',),
               'levels': ('factorial', 'oat'), 'morris_levels': ('morris',),
               'seed': ('lhs', 'sobol', 'morris', 'montecarlo')}
STUDY_USES = {'height': ('blind_volume',), 'object_height': ('stitched_objects',),
              'tolerance_deg': ('mounting_tolerance',), 'tolerance_mm': ('mounting_tolerance',),
              'condition': ('weather',)}
CAMPAIGN_EVALUATOR_OF = {'drivelog': 'drivelog', 'health': 'rig_health', 'detection': 'detection'}
DETECTION_VIEW_KEYS = ('view_fov_deg', 'view_pitch_deg', 'view_yaws', 'view_width', 'view_aspect')


def _and(names) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]


def unused(kind, settings, project=None) -> dict:
    """{flat key or key prefix: (label, why)} for the settings this step's design, scenario or study does not use. They
    are shown greyed as 'not used', are never 'forced by a limit' and are not decisions of the plan."""
    s = settings if isinstance(settings, dict) else {}
    out = {}
    if kind == 'experiment':
        from ..core import experiments as EX
        d = s.get('design', 'lhs')
        dl = EX.DESIGN_LABEL.get(d, d)
        for k, designs in DESIGN_USES.items():
            if d not in designs:
                out[k] = ('not used by this design', f'{dl} does not use it ({_and(EX.DESIGN_LABEL[x] for x in designs)}'
                                                     f' {"does" if len(designs) == 1 else "do"})')
        fs = [f for f in (EX.Factor.from_dict(x) for x in s.get('factors') or []) if f is not None]
        if d in DESIGN_USES['levels'] and fs and all(f.categorical or f.levels for f in fs):
            out['levels'] = ('not used by this design', 'every factor sets its own levels')
    elif kind == 'carla_run':
        sc = (s.get('scenario') or {}).get('name') or 'free_drive'
        if s.get('actors'):
            out['traffic'] = ('not used with an actors scene', 'an actors scene has no other traffic')
            out['walkers'] = ('not used with an actors scene', 'an actors scene has no walkers')
        elif sc == 'parked':
            out['traffic'] = ('not used by this scenario', 'the ego stands still with no traffic')
            out['walkers'] = ('not used by this scenario', 'the ego stands still with no walkers')
        elif sc != 'free_drive':
            out['traffic'] = ('not used by this scenario', f'a {_scenario_label(sc).lower()} has its own Other '
                                                           'traffic (scenario.params.traffic)')
        if float(s.get('tick_hz') or 0) > 0:
            for k in ('min_tick_hz', 'max_tick_hz'):
                out[k] = ('not used with a fixed step rate', f'the step rate is set to {_g(s["tick_hz"])} Hz')
        if project is not None and not any(x.kind == 'lidar' and x.visible for x in project.variant.sensors):
            out['ground_truth.lidar_labels'] = ('not used by this rig', 'the rig has no lidar')
    elif kind == 'campaign':
        ev = s.get('evaluators') or []
        for k, e in CAMPAIGN_EVALUATOR_OF.items():
            if e not in ev:
                from ..core import simcampaign as SC
                out[k] = ('not used by this campaign', f'the {SC.EVALUATOR_LABEL[e]} is not among its checks')
    elif kind == 'detection':
        if s.get('views', 'fisheye') == 'fisheye':
            for k in DETECTION_VIEW_KEYS:
                out[k] = ('not used with fisheye images', 'no pinhole views are cut from the images')
    elif kind == 'study':
        st = s.get('study', '')
        for k, studies in STUDY_USES.items():
            if st not in studies:
                out[k] = ('not used by this study', f'{st.replace("_", " ")} does not take it')
    elif kind in STUDY_KINDS:
        out.update(study_unused(kind, s, project))
    return out


def unused_of(key: str, un: dict):
    """(label, why) when the flat key is not used (itself or under a key prefix), else None."""
    if key in un:
        return un[key]
    for k, v in un.items():
        if key.startswith(k + '.'):
            return v
    return None


# =========================================================================== a value the page changed
def _empty(v) -> bool:
    return v is None or v == '' or (isinstance(v, (list, dict, tuple)) and not v)


def _same_scalar(a, g) -> bool:
    if isinstance(a, str) and isinstance(g, bool):          # the settings classes read 'true', 'on', 'yes' as on
        return (a.strip().lower() in ('1', 'true', 'yes', 'on')) == g
    if isinstance(a, bool) or isinstance(g, bool):
        return bool(a) == bool(g) if isinstance(a, (bool, int)) and isinstance(g, (bool, int)) else False
    if isinstance(a, (int, float)) and isinstance(g, (int, float)):
        return math.isclose(float(a), float(g), rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(a, str) and isinstance(g, (int, float)):
        try:
            return math.isclose(float(a), float(g), rel_tol=1e-9, abs_tol=1e-9)
        except ValueError:
            return False
    return a == g or str(a) == str(g)


def _compare(a, g, path, out, ignore_of=None):
    """Walk what was asked (a) against what the page keeps (g): out['changed'] gets [(path, asked, kept)] where a value
    the request gave is not kept (clamped, replaced, items dropped), out['ignored'] the keys the page does not know,
    out['filled'] the ones the page added. Empty values (None, '', [], {}) are all the same: nothing given."""
    if _empty(a):
        if not _empty(g):
            out['filled'].append(path)
        return
    if isinstance(a, dict):
        if not isinstance(g, dict):
            out['changed'].append((path, a, g))
            return
        skip = ignore_of(a, g) if ignore_of else ()
        for k, v in a.items():
            if k in skip:
                continue
            if k not in g:
                out['ignored'].append(f'{path}.{k}' if path else k)
                continue
            _compare(v, g[k], f'{path}.{k}' if path else k, out)
        out['filled'] += [f'{path}.{k}' if path else k for k in g if k not in a]
        return
    if isinstance(a, (list, tuple)):
        if not isinstance(g, list) or len(a) != len(g):
            out['changed'].append((path, a, g))
            return
        for i, (x, y) in enumerate(zip(a, g)):
            _compare(x, y, f'{path}[{i + 1}]', out, ignore_of)
        return
    if not _same_scalar(a, g):
        out['changed'].append((path, a, g))


def _factor_ignore(a, g):
    """What the experiment page derives in a factor (its id kept unique, a categorical factor's range and levels from
    its choices, the mirror of a camera only): asking for it changes nothing."""
    from ..core import experiments as EX
    skip = {'id'}
    if EX.is_categorical(g.get('kind'), g.get('attr')):
        skip |= {'lo', 'hi', 'levels', 'dist', 'mean', 'sd', 'mode'}
    if g.get('kind') != 'camera':
        skip.add('mirror')
    return skip


def _response_ignore(a, g):
    return {'op'} if g.get('target') is None else set()


def meaning(kind, key, asked, kept, project=None) -> dict:
    """Did the page keep what was asked? {'changed': [(path, asked, kept)], 'ignored': [keys], 'filled': [keys]}:
    'changed' empty means the page kept the request's meaning (it may have filled in its defaults or written it its own
    way, e.g. a camera tag as its uid)."""
    out = {'changed': [], 'ignored': [], 'filled': []}
    a, ign = copy.deepcopy(asked), None
    if kind == 'experiment' and key == 'factors' and isinstance(a, list) and project is not None:
        a = _fix_experiment({'factors': a}, project)['factors']
        ign = _factor_ignore
    elif kind == 'experiment' and key == 'responses':
        ign = _response_ignore
    elif kind == 'carla_live' and key == 'cameras':
        if isinstance(a, str):
            a = [t.strip() for t in a.split(',') if t.strip()]
        if isinstance(a, list) and isinstance(kept, list) and set(map(str, a)) == set(map(str, kept)):
            return out                       # the page keeps the rig's order
    elif kind == 'carla_live' and key == 'faults' and isinstance(a, list):
        a = [dict(at_s=f.get('at_s'), fault=f['fault'] if isinstance(f.get('fault'), dict) else
                  {k: v for k, v in f.items() if k != 'at_s'}) if isinstance(f, dict) else f for f in a]
        try:
            a.sort(key=lambda f: float(f['at_s']))
        except (TypeError, ValueError, KeyError):
            pass
    _compare(a, kept, '', out, ign)
    return out


def _changed_text(kind, key, changes, asked=None, kept=None, project=None) -> str:
    """What the page changed in a structured value, in words: 'F pitch 25–95° → F pitch 25–90°' (an item of a
    list, as asked and as kept), 'kept 1 of 2' (items it could not use), 'speed kmh 200 → 90' (a part of an object)."""
    bits, items = [], []
    for path, a, g in changes:
        m = re.match(r'\[(\d+)\]', path)
        if m and isinstance(asked, list) and isinstance(kept, list):
            i = int(m.group(1)) - 1
            if i not in items and i < len(asked) and i < len(kept):
                items.append(i)
                ta = (_item_texts(kind, key, [asked[i]], project, raw=True) or [generic_text(asked[i], 1)])[0]
                tg = (_item_texts(kind, key, [kept[i]], project) or [generic_text(kept[i], 1)])[0]
                bits.append(f'{ta} → {tg}' if ta != tg else f'{ta} ({path.split("]", 1)[1].lstrip(".") or "item"} '
                            f'{generic_text(a, 1)} → {generic_text(g, 1)})')
        elif not path:
            if isinstance(a, list) and isinstance(g, list):
                bits.append(f'kept {len(g)} of {len(a)} (the page drops what it cannot use)')
            else:
                bits.append(f'{value_text(kind, key, a, project)} → {value_text(kind, key, g, project)}')
        else:
            bits.append(f'{_human(path.replace("[", ".").replace("]", ""))} {generic_text(a, 1)} → '
                        f'{generic_text(g, 1)}')
    more = f' and {len(bits) - 3} more' if len(bits) > 3 else ''
    return '; '.join(bits[:3]) + more
