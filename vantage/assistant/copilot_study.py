"""Round 14's studies as plan kinds: their settings in a plan (split out of copilot.py in round 18; copilot.py
re-exports every name).

A study step's settings are the page's own (its core module's settings class, cleaned by its from_dict) plus a few
plan-only options (STUDY_EXTRAS); here are those tables, the measured costs the estimates use, and the functions
that clean, describe and apply such settings (clean_study, study_value_text, study_unused, apply_study_settings).
Their checks are in copilot_checks and copilot.py, their headless runners in copilot_runs.
"""
from __future__ import annotations

import copy
import os

from ..core import studies as _ST
from .copilot_base import STUDY_KINDS, _g, _num, _resolve_recording


# =========================================================================== round 14's studies as plan kinds
# Each study kind's settings are the page's own settings (its core module's settings class, cleaned by its from_dict)
# plus a few plan-only options (STUDY_EXTRAS: where the recordings come from, whether to hand the perception records
# to the learned model, ...). The plan keeps all of them; when the step runs, the page's part is merged into the
# page's slot (apply_study_settings, one undo step in the app) and run_study_kind runs the module headless.
# (both from the registry, core.studies: one description of each study for the pages, the Copilot and the tools)
STUDY_SLOT = {k: _ST.get(k).slot for k in STUDY_KINDS}
STUDY_MODULE = {k: (_ST.get(k).core, _ST.get(k).settings_class) for k in STUDY_KINDS}
STUDY_EXTRAS = {
    'rig_perception': {'source': 'recordings', 'records': False, 'focus': []},
    'foundation_range': {}, 'robust_perception': {},
    'redrive': {'drive': '', 'reshoot': False},
    'design': {'requirements_from': 'page'},
    'perf_model_train': {'save': True},
    'perf_model_campaign': {'variants': [], 'rounds': 1, 'duration_s': 0.0},
    'risk_coverage': {},
    'fleet_twin': {'action': 'run'},
}
STUDY_EXTRA_CHOICES = {('rig_perception', 'source'): ('recordings', 'carla'),
                       ('design', 'requirements_from'): ('page', 'brief'),
                       ('fleet_twin', 'action'): ('run', 'watch_once')}
STUDY_EXTRA_LIMITS = {'perf_model_campaign': {'rounds': (1, 5), 'duration_s': (0.0, 60.0)}}
# the designer's history and documents are the page's, never a plan's
STUDY_EXCLUDE = {'design': ('documents', 'not_checkable', 'rejected', 'extraction', 'accepted', 'approvals')}
# set by name (a recording as the catalogue shows it, a variant by its name): kept as paths and uids
NAMED_KEYS = {('rig_perception', 'recordings'), ('rig_perception', 'scene_set.variants'),
              ('foundation_range', 'recordings'), ('robust_perception', 'recordings'), ('redrive', 'drive'),
              ('redrive', 'paired_drive'), ('redrive', 'variant'), ('perf_model_campaign', 'variants')}
STUDY_EMPTY_TEXT = {('perf_model_campaign', 'variants'): 'every variant with a camera',
                    ('rig_perception', 'scene_set.variants'): 'the active variant',
                    ('rig_perception', 'focus'): 'every sector', ('design', 'requirements'): 'none',
                    ('design', 'constraints'): 'none', ('foundation_range', 'cameras'): 'every camera'}
# what each kind is for, and requests the deterministic planner maps to it (get_catalogue plan_kinds)
STUDY_ABOUT = {
    'rig_perception': ('3D detection per class and region around the car, rig against rig on the same scenes, with '
                       'intervals; on recordings with ground truth, or a perception scene set driven in CARLA '
                       '(source carla)', 'compare pedestrian detection of rig A and B on the left'),
    'foundation_range': ('how far each detector finds each class with each camera (R50, R90) and how far monocular '
                         'depth is usable; on recordings, or a range sweep in CARLA (source sweep)',
                         'how far can F see a cyclist'),
    'robust_perception': ('the mounting, thermal, vibration and calibration tolerances carried to detection: rig '
                          'recall with its band over builds, what drives the spread', 'what if the mounts are 2 mm off'),
    'redrive': ('a recorded drive re-rendered through a proposed rig: how much of the data survives per camera '
                '(reuse, partial, re-collect); optionally the re-shot drive', 'can we reuse last month\'s drive with '
                                                                               'the new rig'),
    'design': ('the design agent: 3–7 complete rigs from the accepted requirements (or the brief, read by the parser),'
               ' never applied: you create an option on its page', 'design a rig for this brief'),
    'perf_model_train': ('train the learned detection model on the perception records and save it',
                         'train the detection model'),
    'perf_model_campaign': ('active learning: the model proposes k variants, each driven in CARLA and evaluated by rig '
                            'perception, the model retrained after each round', 'which rigs should we simulate next'),
    'risk_coverage': ('coverage weighted by where crashes start (NHTSA pre-crash scenarios, Euro NCAP)',
                      'risk-weighted coverage with the NCAP weights'),
    'fleet_twin': ('the fleet twin: drift per vehicle and sensor, knocks, the recalibration schedule; or watch the '
                   'vehicles\' folders once (action watch_once)', 'which car needs recalibrating'),
}
# measured costs the estimates use (each from the round-14 report that measured it, on the development machine)
COST_SCENE_SET_DRIVE_S = 390.0       # bev: about 6.5 min of wall time per 12 s six-camera drive with ground truth
COST_SWEEP_DRIVE_S = 63.0            # foundation: 60 sweep drives in 63 min (Town01, one still frame)
COST_FOUNDATION_EVAL_S = 0.39        # foundation: 555 s for 1,440 image × model evaluations on the RTX 5080
COST_REDRIVE_S = 350.0               # redrive, 12 s drive on the GPU: scene 188 s, evidence 59, calibration 70, report 33
COST_RESHOOT_S, COST_RESHOOT_MB = 376.0, 747.0      # redrive: the re-shot export of the 12 s drive
COST_DESIGN_S_PER_RIG = 1.1          # designer: 2–3 min for 160 rigs scored on the data rig
COST_DESIGN_SETUP_S = 35.0           # copilot15: 65 s for 12 rigs with a 30 s budget on the 6-cam sample (loaded machine)
COST_RISK_S = 2.0                    # robust: about 2 s per variant
COST_FLEET_S = 5.0                   # fleettwin: 4.2–4.6 s for fleets up to 20 vehicles × 12 sensors × 24 records
COST_TRAIN_S_PER_RECORD = 0.2        # copilot15: 1.8–4.4 s for 24 records with cross-validation on this machine
# the most a study's export takes on the sample (measured by tests/test_copilot_r15.py; the estimate says "at most")
DISK_MB = {'rig_perception': 4.0, 'foundation_range': 20.0, 'robust_perception': 4.0, 'redrive': 30.0, 'design': 2.0,
           'perf_model_train': 2.0, 'perf_model_campaign': 2.0, 'risk_coverage': 3.0, 'fleet_twin': 2.0}
LIDAR_HZ = 10.0                      # the bridge's instants: the reference lidar's sweeps


def _study_mod(kind):
    import importlib
    return importlib.import_module(f'..core.{STUDY_MODULE[kind][0]}', __package__)


def _study_cls(kind):
    mod = _study_mod(kind)
    return mod, getattr(mod, STUDY_MODULE[kind][1])


def study_part(kind, settings) -> dict:
    """The page's part of a study step's settings (without the plan-only options)."""
    ex = STUDY_EXTRAS[kind]
    return {k: copy.deepcopy(v) for k, v in (settings or {}).items() if k not in ex}


def study_defaults(kind, project) -> dict:
    mod = _study_mod(kind)
    d = mod.settings_of(project).to_dict()
    for k in STUDY_EXCLUDE.get(kind, ()):
        d.pop(k, None)
    d.update(copy.deepcopy(STUDY_EXTRAS[kind]))
    return clean_study(kind, d, project)[0]


def study_limits(kind) -> dict:
    out = {}
    try:
        out.update(getattr(_study_mod(kind), 'LIMITS', {}) or {})
        if kind == 'rig_perception':
            from ..core import perception_scenes as PS
            out.update({f'scene_set.{k}': v for k, v in PS.LIMITS.items()})
    except Exception:                       # noqa: BLE001 — a range is a nicety
        pass
    out.update(STUDY_EXTRA_LIMITS.get(kind, {}))
    return out


def find_variant(project, name):
    """A variant by uid, name (any case) or 1-based index; None when there is none."""
    n = str(name or '').strip()
    if not n:
        return None
    for i, v in enumerate(project.variants):
        if n in (v.uid, v.name, str(i + 1)) or n.lower() == v.name.lower():
            return v
    return None


def _variant_uids(project, names, bad, key) -> list:
    out = []
    for n in names if isinstance(names, (list, tuple)) else [names]:
        v = find_variant(project, n)
        if v is None:
            bad.append(f'{key}: no variant {str(n)!r} (variants: {", ".join(x.name for x in project.variants)}).')
        elif v.uid not in out:
            out.append(v.uid)
    return out


def _bool(v, default):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ('1', 'true', 'yes', 'on', '0', 'false', 'no', 'off'):
        return v.strip().lower() in ('1', 'true', 'yes', 'on')
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    return default


def _clean_extras(kind, d, project, working_dir, bad) -> dict:
    out = {}
    for k, default in STUDY_EXTRAS[kind].items():
        v = d.get(k, default)
        ch = STUDY_EXTRA_CHOICES.get((kind, k))
        if ch is not None:
            if v not in ch:
                bad.append(f'{k} must be one of {", ".join(ch)}.')
                v = default
        elif isinstance(default, bool):
            v = _bool(v, default)
        elif k == 'focus':
            from ..core import regions as RG
            names = RG.default_grid(project).sector_names() if project is not None else list(RG.SECTOR_NAMES_8)
            vv = [v] if isinstance(v, str) else (v if isinstance(v, (list, tuple)) else [])
            got = []
            for x in vv:
                t = str(x).strip().lower().replace(' ', '-')
                if t in names:
                    if t not in got:
                        got.append(t)
                elif t:
                    bad.append(f'focus: no sector {str(x)!r} (sectors: {", ".join(names)}).')
            v = [n for n in names if n in got]
        elif k == 'variants':
            v = _variant_uids(project, v or [], bad, 'variants') if project is not None else []
        elif k == 'drive':
            v = _resolve_recording(v, project, working_dir) if str(v or '').strip() else ''
        elif k in ('rounds', 'duration_s'):
            lo, hi = STUDY_EXTRA_LIMITS[kind][k]
            x = _num(v, lo, hi)
            x = default if x is None else x
            v = int(round(x)) if k == 'rounds' else (0.0 if x < 2.0 else round(float(x), 3))
        out[k] = v
    return out


def _read_brief(raw, project, bad):
    """requirements_from brief: the brief read by Vantage's deterministic parser (designer_llm.deterministic), the
    rows typed on the page (origin user) kept, as the page's Read does."""
    from ..core import docs_ingest as DI
    from . import designer_llm as DL
    brief = raw.get('brief') if isinstance(raw.get('brief'), str) else ''
    if not brief.strip():
        bad.append('requirements_from brief: the brief is empty (set brief to the text to read).')
        return
    ex = DL.deterministic([DI.from_text(brief)], project)
    keep_r = [r for r in raw.get('requirements') or [] if isinstance(r, dict) and r.get('origin') == 'user']
    keep_c = [c for c in raw.get('constraints') or [] if isinstance(c, dict) and c.get('origin') == 'user']
    raw['requirements'] = keep_r + list(ex.requirements)
    raw['constraints'] = keep_c + list(ex.constraints)
    if not ex.requirements and not ex.constraints:
        bad.append('The parser read no requirement and no constraint from the brief: say what the rig must see, how '
                   'far, and its limits (cost, power, cameras), or accept requirements on Analysis ▸ Design agent.')


def clean_study(kind, d, project, working_dir='') -> tuple[dict, list]:
    """A study step's settings as its page's settings class keeps them, plus the plan-only options, and problems."""
    bad = []
    d = d if isinstance(d, dict) else {}
    _mod, cls = _study_cls(kind)
    extras = STUDY_EXTRAS[kind]
    raw = {k: copy.deepcopy(v) for k, v in d.items() if k not in extras and k not in STUDY_EXCLUDE.get(kind, ())}
    ex = _clean_extras(kind, {k: d[k] for k in extras if k in d}, project, working_dir, bad)
    if kind == 'rig_perception':
        from ..core import perception_scenes as PS
        if isinstance(raw.get('recordings'), (list, tuple)):
            recs = []
            for r in raw['recordings']:
                r = {'path': r} if isinstance(r, str) else r
                if isinstance(r, dict) and str(r.get('path') or '').strip():
                    recs.append({'path': _resolve_recording(r['path'], project, working_dir),
                                 'rig': str(r.get('rig') or '').strip()})
            raw['recordings'] = recs
        ss = dict(raw.get('scene_set')) if isinstance(raw.get('scene_set'), dict) else {}
        if 'variants' in ss and project is not None:
            ss['variants'] = _variant_uids(project, ss['variants'] or [], bad, 'scene_set.variants')
        raw['scene_set'] = PS.SceneSetSettings.from_dict(ss).to_dict()
    elif kind in ('foundation_range', 'robust_perception'):
        if isinstance(raw.get('recordings'), (list, tuple)):
            raw['recordings'] = [_resolve_recording(r, project, working_dir) for r in raw['recordings']
                                 if isinstance(r, str) and r.strip()]
    elif kind == 'redrive':
        if isinstance(raw.get('paired_drive'), str) and raw['paired_drive'].strip():
            raw['paired_drive'] = _resolve_recording(raw['paired_drive'], project, working_dir)
        if isinstance(raw.get('variant'), str) and raw['variant'].strip() and project is not None:
            uids = _variant_uids(project, [raw['variant']], bad, 'variant')
            raw['variant'] = uids[0] if uids else ''
    elif kind == 'design' and ex.get('requirements_from') == 'brief':
        _read_brief(raw, project, bad)
    out = cls.from_dict(raw).to_dict()
    for k in STUDY_EXCLUDE.get(kind, ()):
        out.pop(k, None)
    if kind == 'rig_perception':
        from ..core import perception_scenes as PS
        out['scene_set'] = PS.SceneSetSettings.from_dict(out.get('scene_set')).to_dict()
    out.update(ex)
    return out, bad


def _base(p) -> str:
    return os.path.basename(str(p).rstrip('/\\')) or str(p)


def _req_text(r) -> str:
    it = (r or {}).get('item') or {}
    if it.get('text'):
        return str(it['text'])
    return f'{it.get("metric", "?")} {it.get("op", "")} {_g(it.get("target"))}'.strip()


def study_item_texts(kind, key, value, project=None) -> list | None:
    if kind == 'rig_perception' and key == 'recordings':
        return [(_base(r.get('path', '')) + (f' as {r["rig"]}' if r.get('rig') else '')) if isinstance(r, dict)
                else _base(r) for r in value]
    if key in ('variants', 'scene_set.variants') and project is not None:
        return [next((v.name for v in project.variants if v.uid == u), str(u)) for u in value]
    if kind == 'design' and key == 'requirements':
        return [_req_text(r) for r in value]
    if kind == 'design' and key == 'constraints':
        return [str(c.get('text') or f'{c.get("kind")} {c.get("op")} {_g(c.get("value"))} {c.get("unit", "")}')
                for c in value if isinstance(c, dict)]
    return None


def study_value_text(kind, key, value, project=None) -> str | None:
    if key in ('drive', 'paired_drive', 'scene_set.out_dir') and value:
        return _base(value)
    if kind == 'redrive' and key == 'variant':
        if not value:
            return 'the log replay\'s rig B (else the active variant)'
        v = find_variant(project, value) if project is not None else None
        return v.name if v is not None else value
    return None


VIEW_KEYS = ('view_fov_deg', 'view_pitch_deg', 'view_yaws', 'view_width', 'view_aspect')
SWEEP_KEYS = ('sweep_cameras', 'sweep_classes', 'ranges_m', 'offsets_deg', 'road_lateral_m', 'seeds', 'town',
              'weather', 'image_scale', 'duration_s', 'sweep_frames')


def study_unused(kind, s, project=None) -> dict:
    out = {}
    if kind == 'rig_perception':
        if s.get('source', 'recordings') == 'recordings':
            out['scene_set'] = ('not used without a CARLA drive', 'the study runs on the recordings named')
        else:
            out['recordings'] = ('replaced by the scene set\'s drives', 'source carla drives the scene set first')
        if s.get('views', 'fisheye') == 'fisheye':
            for k in VIEW_KEYS:
                out[k] = ('not used with fisheye images', 'no pinhole views are cut from the images')
    elif kind == 'foundation_range':
        if s.get('source', 'recordings') == 'recordings':
            for k in SWEEP_KEYS:
                out[k] = ('not used without a sweep', 'the study runs on the recordings named')
        else:
            out['recordings'] = ('not used by a sweep', 'the sweep drives its own scenes in CARLA')
        if s.get('views') == 'fisheye':
            for k in VIEW_KEYS:
                out[k] = ('not used with fisheye images', 'no pinhole views are cut from the images')
    elif kind == 'redrive':
        if s.get('schedule', 'recorded') == 'recorded':
            out['rate_hz'] = ('not used with the recorded schedule', 'the drive\'s own frame times are used')
        if 'paired' not in (s.get('sources') or []):
            out['paired_drive'] = ('not used without the paired source', 'sources does not include paired')
        if 'loo' not in (s.get('sources') or []):
            out['loo_camera'] = ('not used without the leave-one-out source', 'sources does not include loo')
    elif kind == 'fleet_twin' and s.get('action', 'run') == 'run':
        out['watch_quiet_s'] = ('not used without a watch', 'action run fits the twin on the records there are')
    return out


def study_sources(kind, settings, asked, sources, project=None):
    """What the plan's sources say beyond the values asked: the requirements a brief gave."""
    if kind != 'design':
        return
    n_r, n_c = len(settings.get('requirements') or []), len(settings.get('constraints') or [])
    if settings.get('requirements_from') == 'brief':
        why = f'read from the brief by Vantage\'s parser: {n_r} requirement' + ('s' if n_r != 1 else '') + f', {n_c} constraint' + ('s' if n_c != 1 else '') + ' (approving accepts them)'
        src = sources.get('brief', {}).get('source', 'request')
        for k in ('requirements', 'constraints'):
            sources[k] = {'source': src if src in ('request', 'copilot') else 'request', 'reason': why}


def study_for_model(kind, st, working_dir=''):
    from .. import workdir
    wd = working_dir or None
    st = copy.deepcopy(st)
    if kind == 'rig_perception':
        st['recordings'] = [dict(r, path=workdir.display(r['path'], wd)) for r in st.get('recordings') or []]
        if (st.get('scene_set') or {}).get('out_dir'):
            st['scene_set']['out_dir'] = workdir.display(st['scene_set']['out_dir'], wd)
    if kind in ('foundation_range', 'robust_perception'):
        st['recordings'] = [workdir.display(r, wd) for r in st.get('recordings') or []]
    for k in ('drive', 'paired_drive'):
        if st.get(k):
            st[k] = workdir.display(st[k], wd)
    return st


def apply_study_settings(project, kind, settings):
    """Merge the page's part of a study step into the page's slot (the drive of a re-drive into the log replay's), as
    the page itself would keep it. The caller makes it one undo step."""
    part = study_part(kind, settings)
    if kind == 'fleet_twin':
        from ..core import fleet_twin as FT
        FT.set_settings(project, **part)
        return
    slot = STUDY_SLOT[kind]
    cur = getattr(project.analysis, slot, None)
    new = dict(cur) if isinstance(cur, dict) else {}
    new.update(part)
    setattr(project.analysis, slot, new)
    if kind == 'redrive' and (settings or {}).get('drive'):
        project.analysis.splat = dict(project.analysis.splat or {}, drive=settings['drive'])
