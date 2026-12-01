"""The deterministic planner: plan steps from a request without a model (split out of copilot.py in round 18;
copilot.py re-exports every name).

Whether a message asks for a plan at all (is_plan_request), which study kind a request names (match_kind, by word
patterns), and one function per kind that reads the request's variants, cameras, classes and sectors into that
step's settings (offline_steps looks them up by name, _offline_<kind>, so they live together here). offline_plan,
which builds the plan from these steps, stays in copilot.py with build.
"""
from __future__ import annotations

import json
import os
import re

from .copilot_study import _base
from .copilot_values import _and


# =========================================================================== does a message ask for a plan
_PLAN_WORDS = re.compile(
    r'(^\s*/plan\b)|\b(drive|drives|driving|run|runs|record|recording|campaign|sweep|detection|carla|live rig|'
    r'experiment|dataset|generate|export|simulate|simulation|critical targets?|scenario|seeds?|faults?)\b',
    re.IGNORECASE)


def is_plan_request(text: str) -> bool:
    """Does the message ask for something to be run or written (a Copilot turn: thinking effort high)? Also every
    request the deterministic planner maps to a study kind ("how far can F see a cyclist")."""
    return bool(_PLAN_WORDS.search(text or '')) or bool(match_kind(text))


# =========================================================================== the deterministic planner (no model)
# Natural requests for the study kinds, read with patterns on this computer: what the Copilot plans when no model is
# set up (the panel), and the draft get_catalogue('plan_kinds') hands the model for the request it is answering. Each
# value it sets says it came from the request (with the words it read) or was chosen, and why.
_KIND_PATTERNS = (
    ('perf_model_campaign', r'\b(which|what)\s+(rigs?|variants?|designs?)\s+(should|to|do|would)\b.*\b(simulat\w*|'
                            r'evaluat\w*|drive|test|try)\b|\bsimulate\s+next\b|\bactive[- ]learning\b|'
                            r'\blearned[- ]model\s+campaign\b'),
    ('perf_model_train', r'\b(train|retrain|re-train|fit|refit)\b.{0,40}\b(model|learned|predictor|gaussian)\b'),
    ('design', r'\bdesign\s+(me\s+)?(a\s+|the\s+|new\s+)*(rigs?|sensor\s+rigs?|layouts?)\b|\bdesign\s+agent\b|'
               r'\brigs?\s+for\s+(this|the|my|our)\s+brief\b'),
    ('redrive', r'\b(re-?use|re-?drive|re-?shoot|re-?render)\w*\b.{0,60}\b(drives?|logs?|data|recordings?|rigs?)\b|'
                r'\b(drives?|logs?|data|recordings?)\b.{0,40}\b(with|through|on)\s+the\s+new\s+rig\b'),
    ('robust_perception', r'\b(mounts?|mounting|brackets?)\b.{0,40}\b(off|out|wrong|error|shifted|tolerance|slip\w*)\b|'
                          r'\brobust\s+perception\b|\btolerances?\b.{0,40}\b(detection|recall|perception)\b'),
    ('foundation_range', r'\bhow\s+far\b.{0,40}\b(see|sees|detect\w*|find\w*|spot\w*|recogni[sz]\w*)\b|'
                         r'\bfoundation[- ]models?\b|\bdetection\s+range\b|\bmonocular\s+depth\b'),
    ('rig_perception', r'\b(compare|comparing|versus|vs\.?|against|better)\b.{0,80}\b(detect\w*|recall|perception|'
                       r'mAP)\b|\b(detect\w*|recall|perception)\b.{0,60}\brigs?\b.{0,20}\b(and|vs\.?|versus|or)\b|'
                       r'\brig\s+perception\b'),
    ('risk_coverage', r'\brisk[- ]weighted\b|\brisk\s+coverage\b|\b(pre-?crash|crash\w*|ncap)\b.{0,40}\bcover\w*\b|'
                      r'\bcover\w*\b.{0,40}\b(pre-?crash|crash\w*|ncap)\b'),
    ('fleet_twin', r'\bfleet\s+twin\b|\b(drift\w*|recalibrat\w*|knock\w*)\b.{0,40}\b(fleet|vehicles?|cars?)\b|'
                   r'\b(fleet|vehicles?|cars?)\b.{0,40}\b(drift\w*|recalibrat\w*|knock\w*)\b|'
                   r'\bwatch\s+(the\s+)?(fleet|vehicles?|folders?)\b'),
)
_KIND_RX = [(k, re.compile(rx, re.IGNORECASE)) for k, rx in _KIND_PATTERNS]
CLASS_WORDS = (('motorcyclist', r'motorcyclists?|motorbikes?|motorcycles?'),
               ('cyclist', r'cyclists?|bicycles?|bikes?|bicyclists?'),
               ('pedestrian', r'pedestrians?|people|persons?|walkers?|children|child|kids?'),
               ('truck', r'trucks?|lorr(?:y|ies)'), ('bus', r'bus(?:es)?'), ('car', r'cars?'),
               ('vehicle', r'vehicles?'))
SECTOR_WORDS = (('front-left', r'front[- ]left'), ('front-right', r'front[- ]right'), ('rear-left', r'rear[- ]left'),
                ('rear-right', r'rear[- ]right'), ('front', r'front|ahead|forward'), ('rear', r'rear|behind|back'),
                ('left', r'left'), ('right', r'right'))


def match_kind(text) -> str:
    """The study kind a request asks for ('' when none): the deterministic planner's first reading."""
    t = str(text or '')
    for k, rx in _KIND_RX:
        if rx.search(t):
            return k
    return ''


def _words(text, table) -> list:
    out, t = [], ' ' + str(text or '').lower() + ' '
    for name, rx in table:
        m = re.search(rf'\b({rx})\b', t)
        if m:
            out.append(name)
            t = t[:m.start()] + ' ' * (m.end() - m.start()) + t[m.end():]   # 'front-left' is not also 'left'
    return out


def _named_variants(project, text) -> list:
    """Variants the request names: by their full name, or as 'rig A and B' (a variant named A or ending in ' A')."""
    t = str(text or '')
    low = t.lower()
    out = []
    for v in sorted(project.variants, key=lambda v: -len(v.name)):
        if len(v.name) > 2 and v.name.lower() in low and v not in out:
            out.append(v)
    toks = []
    for m in re.finditer(r'\b(?:rigs?|variants?)\s+([A-Za-z0-9]{1,12}(?:\s*(?:,|&|and|vs\.?|versus|or)\s*'
                         r'(?:rig\s+)?[A-Za-z0-9]{1,12})*)', t):
        toks += [x for x in re.split(r'\s*(?:,|&|\band\b|\bvs\.?|\bversus\b|\bor\b|\brig\b)\s*', m.group(1)) if x]
    for tok in toks:
        tl = tok.lower()
        v = next((v for v in project.variants if v.name.lower() == tl or v.name.lower().endswith(' ' + tl)
                  or v.name.lower() == f'rig {tl}'), None)
        if v is not None and v not in out:
            out.append(v)
    order = {v.uid: i for i, v in enumerate(project.variants)}
    pos = {v.uid: (low.find(v.name.lower()) if v.name.lower() in low else 10 ** 6 + order[v.uid]) for v in out}
    for tok in toks:
        for v in out:
            if v.name.lower() == tok.lower() or v.name.lower().endswith(' ' + tok.lower()):
                pos[v.uid] = min(pos[v.uid], low.find(tok.lower()))
    return sorted(out, key=lambda v: pos[v.uid])


def _camera_tags(project, text) -> list:
    tags = {c.tag for c in project.variant.cameras if c.visible}
    out = []
    for m in re.finditer(r'\b([A-Z][A-Z0-9]{0,3})\b', str(text or '')):
        if m.group(1) in tags and m.group(1) not in out:
            prev = str(text)[max(0, m.start() - 8):m.start()].lower()
            if re.search(r'\b(rig|rigs|variant|and)\s*$', prev) and m.group(1) not in ('F', 'B'):
                continue
            out.append(m.group(1))
    return out


def _V(key, value, source='request', reason=''):
    return {'key': key, 'value': json.dumps(value), 'source': source, 'reason': reason}


def _recordings_of(project, variants, working_dir='') -> dict:
    """{variant uid: (path, name as the catalogue shows it)}: each variant's newest CARLA drive with ground truth (the
    rig perception page's recordings first)."""
    from ..core import rig_perception as RP
    from . import copilot_tools as CT
    out = {}
    names = {v.name: v.uid for v in variants}
    for r in RP.settings_of(project).recordings:
        u = names.get(r.get('rig') or '')
        if u and u not in out and os.path.isdir(r['path']):
            out[u] = (r['path'], _base(r['path']))
    for r in CT.find_runs(project, working_dir, gt_only=True):
        u = names.get(r.get('variant') or '')
        if u and u not in out and r.get('status') == 'ok':
            out[u] = (r['path'], r['name'])
    return out


def offline_steps(project, text, working_dir='') -> list:
    """The steps the deterministic planner reads from a request ([] when it does not know it): propose_plan's input,
    [{'kind', 'label', 'values'}]."""
    kind = match_kind(text)
    if not kind:
        return []
    t = str(text or '')
    fn = globals()[f'_offline_{kind}']
    st = fn(project, t, working_dir)
    return [st] if st else []


def _offline_rig_perception(p, t, wd):
    vs = _named_variants(p, t) or [p.variant]
    cls = _words(t, CLASS_WORDS)
    sec = _words(t, SECTOR_WORDS)
    vals = []
    if cls:
        from ..core import bev_backends as BB
        want = [c for c in BB.BEV_CLASSES if c in cls or (c in ('car', 'truck', 'bus') and 'vehicle' in cls)]
        if want:
            vals.append(_V('classes', want, 'request', f'you asked about {_and(cls)}'))
    if sec:
        vals.append(_V('focus', sec, 'request', f'you asked about the {_and(sec)}'))
    have = _recordings_of(p, vs, wd)
    if all(v.uid in have for v in vs):
        vals.append(_V('source', 'recordings', 'copilot', 'every rig has a drive with ground truth already'))
        vals.append(_V('recordings', [{'path': have[v.uid][1], 'rig': v.name} for v in vs], 'copilot',
                       'the newest drive with ground truth of ' + _and(v.name for v in vs)))
    else:
        missing = [v.name for v in vs if v.uid not in have]
        vals.append(_V('source', 'carla', 'copilot', f'no drive with ground truth of {_and(missing)} yet: a perception '
                                                     'scene set drives the same scenes for every rig (paired)'))
        vals.append(_V('scene_set.variants', [v.name for v in vs], 'request' if _named_variants(p, t) else 'copilot',
                       'the rigs you named' if _named_variants(p, t) else 'the active variant'))
        if re.search(r'\bquick\b', t, re.I):
            vals.append(_V('scene_set.set_id', 'quick', 'request', 'you asked for a quick look'))
    if len(vs) < 2:
        label = f'{vs[0].name} detection'
    else:
        label = ' vs '.join(v.name for v in vs[:3]) + ' detection'
    return {'kind': 'rig_perception', 'label': label[:80], 'values': vals}


def _offline_foundation_range(p, t, wd):
    from ..core import foundation_range as FR
    from . import copilot_tools as CT
    cams = _camera_tags(p, t)
    cls = [c for c in _words(t, CLASS_WORDS) if c in [x['name'] for x in FR.DEFAULT_CLASSES]]
    if 'vehicle' in _words(t, CLASS_WORDS) and 'car' not in cls:
        cls.append('car')
    vals = []
    runs = [r for r in CT.find_runs(p, wd, gt_only=True) if r.get('status') == 'ok']
    sweep = bool(cls) or not runs
    if sweep:
        vals.append(_V('source', 'sweep', 'copilot', 'a range sweep stands the class at known ranges in CARLA, so '
                                                     'R50 and R90 are measured where they are'))
        if cams:
            vals.append(_V('sweep_cameras', cams, 'request', f'you named {_and(cams)}'))
        if cls:
            vals.append(_V('sweep_classes', cls, 'request', f'you asked about {_and(cls)}'))
    else:
        vals.append(_V('source', 'recordings', 'copilot', 'the newest drive with ground truth'))
        vals.append(_V('recordings', [runs[0]['name']], 'copilot', 'the newest drive with ground truth'))
        if cams:
            vals.append(_V('cameras', cams, 'request', f'you named {_and(cams)}'))
    if not re.search(r'\bdepth\b', t, re.I):
        vals.append(_V('depth_model', '', 'copilot', 'you asked about detection range, not depth'))
    what = (_and(cls) if cls else 'objects')
    return {'kind': 'foundation_range', 'label': f'How far {_and(cams) if cams else "the cameras"} see {what}'[:80],
            'values': vals}


def _offline_robust_perception(p, t, wd):
    from . import copilot_tools as CT
    vals = []
    mm = re.search(r'(\d+(?:\.\d+)?)\s*(mm|millimet\w*)\b', t, re.I)
    cm = re.search(r'(\d+(?:\.\d+)?)\s*(cm|centimet\w*)\b', t, re.I)
    dg = re.search(r'(\d+(?:\.\d+)?)\s*(°|deg\w*)', t, re.I)
    if mm or cm or dg:
        vals.append(_V('mount_from', 'custom', 'request', 'you gave the mounting error'))
        x_mm = float(mm.group(1)) if mm else (10.0 * float(cm.group(1)) if cm else 0.0)
        vals.append(_V('mount_mm', x_mm, 'request' if (mm or cm) else 'copilot',
                       f'"{(mm or cm).group(0)}"' if (mm or cm) else 'you gave only an angle'))
        vals.append(_V('mount_deg', float(dg.group(1)) if dg else 0.0, 'request' if dg else 'copilot',
                       f'"{dg.group(0)}"' if dg else 'you gave only an offset: no rotation'))
        for k in ('thermal', 'vibration', 'calibration'):
            vals.append(_V(k, False, 'copilot', 'only the mounting varies, so the result says what that error does'))
    runs = [r for r in CT.find_runs(p, wd, gt_only=True) if r.get('status') == 'ok']
    mine = [r for r in runs if r.get('variant') == p.variant.name] or runs
    if mine:
        vals.append(_V('recordings', [mine[0]['name']], 'copilot', 'the newest drive with ground truth'
                       + (f' of {p.variant.name}' if mine[0].get('variant') == p.variant.name else '')))
    return {'kind': 'robust_perception', 'label': 'Mounting error carried to detection', 'values': vals}


def _offline_redrive(p, t, wd):
    from ..core import splat_reproject as SP
    from . import copilot_tools as CT
    vals = []
    vs = _named_variants(p, t)
    if not SP.settings_of(p).drive:
        runs = [r for r in CT.find_runs(p, wd) if r.get('status') == 'ok']
        if runs:
            vals.append(_V('drive', runs[0]['name'], 'copilot', 'the newest recorded drive in the project\'s runs '
                                                               'folder (the log replay has none chosen)'))
    if vs:
        vals.append(_V('variant', vs[0].name, 'request', f'you named {vs[0].name}'))
    elif re.search(r'\bnew\s+rig\b', t, re.I) and len(p.variants) > 1:
        vals.append(_V('variant', p.variants[-1].name, 'copilot', 'the newest variant, as "the new rig"'))
    if re.search(r'\b(re-?shoot|re-?shot|export|dataset)\b', t, re.I):
        vals.append(_V('reshoot', True, 'request', 'you asked for the re-shot drive'))
    return {'kind': 'redrive', 'label': 'Can the drive be reused', 'values': vals}


def _offline_design(p, t, wd):
    from ..core import rig_designer as DSG
    vals = []
    m = re.search(r'(?:brief|requirements?)\s*[:—–-]\s*(.+)$', t, re.I | re.S)
    brief = m.group(1).strip() if m and len(m.group(1).strip()) > 8 else ''
    src = 'request'
    if not brief:
        brief = DSG.settings_of(p).brief or str((getattr(p.analysis, 'assistant', None) or {}).get('brief', ''))
        src = 'copilot'
    have = bool(DSG.settings_of(p).items())
    if brief and (not have or src == 'request'):
        vals.append(_V('brief', brief, src, 'the brief you gave' if src == 'request' else
                       'the project\'s brief (Assistant ▸ Brief, or the design agent\'s)'))
        vals.append(_V('requirements_from', 'brief', 'copilot', 'the requirements are read from the brief by '
                                                                'Vantage\'s parser'))
    n = re.search(r'\b([3-7])\s+(options|rigs|designs)\b', t, re.I)
    if n:
        vals.append(_V('options', int(n.group(1)), 'request', f'"{n.group(0)}"'))
    return {'kind': 'design', 'label': 'Design rigs for the brief', 'values': vals}


def _offline_perf_model_train(p, t, wd):
    return {'kind': 'perf_model_train', 'label': 'Train the detection model',
            'values': [_V('save', True, 'copilot', 'a trained model is what the app and the optimiser load')]}


def _offline_perf_model_campaign(p, t, wd):
    vals = []
    n = re.search(r'\b(\d{1,2})\s+(rigs?|variants?|designs?|candidates?)\b', t, re.I)
    if n:
        vals.append(_V('k', int(n.group(1)), 'request', f'"{n.group(0)}"'))
    else:
        vals.append(_V('k', 2, 'copilot', 'two rigs a round: each is a CARLA drive and a rig perception run'))
    vs = _named_variants(p, t)
    if len(vs) > 1:
        vals.append(_V('variants', [v.name for v in vs], 'request', 'the variants you named'))
    return {'kind': 'perf_model_campaign', 'label': 'Which rigs to simulate next', 'values': vals}


def _offline_risk_coverage(p, t, wd):
    vals = []
    for w, rx in (('ncap', r'\bncap\b'), ('fatal', r'\bfatal\w*\b'), ('cost', r'\bcosts?\b'),
                  ('fyl', r'\bfunctional\s+years?\b|\bfyl\b')):
        if re.search(rx, t, re.I):
            vals.append(_V('weight', w, 'request', f'you asked for the {w} weighting'))
            break
    return {'kind': 'risk_coverage', 'label': 'Risk-weighted coverage', 'values': vals}


def _offline_fleet_twin(p, t, wd):
    watch = bool(re.search(r'\bwatch\w*\b|\bnew\s+drives?\b|\barriv\w*\b', t, re.I))
    vals = [_V('action', 'watch_once' if watch else 'run', 'request' if watch else 'copilot',
               'you asked to read the new drives' if watch else 'fit the twin on the records there are')]
    return {'kind': 'fleet_twin', 'label': 'Fleet twin', 'values': vals}
