"""The Copilot's fixed tables and the small helpers every other part uses (split out of copilot.py in round 18;
copilot.py re-exports every name).

The schemas of plans, records and runs, the plan kinds with their labels, pages and slots (from the study registry,
core.studies), the documented limits plans quote (LIMITS_DOC), flat dotted keys (flatten, get_path, set_path), the
canonical JSON and SHA-256 that approvals hash, and the short helpers for numbers and words. It sits below every
other copilot_* module so that each can import it without a cycle; nothing here checks, signs or runs a plan.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os

from ..core import studies as _ST


PLAN_SCHEMA = 'vantage.copilot_plan/1'
RECORD_SCHEMA = 'vantage.copilot_record/1'
RUN_SCHEMA = 'vantage.copilot_run/1'
SLOT = 'copilot'                     # project.analysis.copilot: {'plans': [record, ...]}
MAX_RECORDS = 60
EXIT_REFUSED = 10                    # batch --run-plan: no approved, intact plan with that id, or the gate refused

# round 14's studies (round 15): each runs its core module headless (run_study_kind), in the background in the app
STUDY_KINDS = ('rig_perception', 'foundation_range', 'robust_perception', 'redrive', 'design', 'perf_model_train',
               'perf_model_campaign', 'risk_coverage', 'fleet_twin')
KINDS = ('carla_run', 'campaign', 'detection', 'critical_carla', 'carla_live', 'experiment', 'sample_dataset',
         'study', 'export') + STUDY_KINDS
KIND_LABEL = {'carla_run': 'CARLA drive', 'campaign': 'Simulation campaign', 'detection': 'Detection quality',
              'critical_carla': 'Critical targets in CARLA', 'carla_live': 'CARLA live rig',
              'experiment': 'Designed experiment', 'sample_dataset': 'Sample dataset', 'study': 'Study',
              'export': 'Export', 'rig_perception': 'Rig perception', 'foundation_range': 'Foundation-model range',
              'robust_perception': 'Robust perception', 'redrive': 'Re-drive a recorded drive',
              'design': 'Design agent', 'perf_model_train': 'Train the learned detection model',
              'perf_model_campaign': 'Learned-model campaign', 'risk_coverage': 'Risk-weighted coverage',
              'fleet_twin': 'Fleet twin'}
# A kind's page: the registry's (core.studies answers to every plan kind that is a study: 'carla_run' is the CARLA
# simulator's, 'experiment' the Experiments page's …). Only what is not a study is stated here: the live rig is a
# panel of the CARLA page, and the two generic kinds have no page of their own.
_NOT_A_STUDY = {'carla_live': 'sim', 'study': '', 'export': ''}
KIND_PAGE = {k: _NOT_A_STUDY[k] if k in _NOT_A_STUDY else _ST.get(k).page for k in KINDS}
# the project.analysis slot a kind's settings live in (what "Open on its page" and Run set), from the registry too;
# None: kept in the plan. A study kind's settings are kept in the plan (they hold plan-only options besides the
# page's settings): the runner merges the page's part into STUDY_SLOT[kind] (apply_study_settings) before it runs.
KIND_SLOT = {k: None if k in _NOT_A_STUDY or k in STUDY_KINDS else _ST.get(k).slot for k in KINDS}
SOURCES = {'request': 'from your request', 'default': 'default', 'copilot': 'chosen by the Copilot',
           'limit': 'forced by a limit'}
STATUSES = ('draft', 'approved', 'running', 'done', 'failed', 'cancelled', 'rejected', 'superseded')
RESERVED_PORTS = (2000, 2010)        # kept for a CARLA server of the user's own (allowed when the project already uses it)
LIVE_SCALE = 0.25                    # the live rig's default share of each sensor's size (ui/workspaces/sim_live.py)
# the studies a 'study' step runs: the ones run_study computes (assistant.tools.STUDIES is this same tuple), each a
# name the registry answers to
STUDIES = ('blind_volume', 'stitched_objects', 'load_cases', 'mounting_tolerance', 'perception_range',
           'sensor_coverage', 'weather')
IMAGE_FORMATS = ('viewport_png', 'bev_png', 'camera_views_png')     # rendered by the app window: not in a plan

ASSUMPTIONS = (
    'A plan states what the app will run: each value is what the page would use, after its own validation; '
    '"default" is the value set on the page now (Vantage\'s default when the page was never changed). Estimates come '
    'from the app\'s own estimators (the rig\'s render megapixels, the campaign cost model with this machine\'s '
    'measured drives where there are any, the sample dataset\'s size estimate) and are estimates. The checks before '
    'approval (render budget, memory free, port, detector model) are repeated when the plan runs.')

# documented limits the model may explain and the plans quote (each from the module that owns it)
LIMITS_DOC = {
    'render_budget': 'The bridge refuses a drive whose cameras render more than {budget:g} Mpx per frame with their '
                     'ground truth (a CARLA 0.9.16 server capped at 12 GB crashed at 306 Mpx: six 1920 × 1536 '
                     'fisheyes with ground truth); a smaller image scale or less ground truth fits.',
    'weather_sensors': 'CARLA\'s fog and rain are rendered effects of the RGB cameras only: lidar and radar returns '
                       'ignore them; CARLA\'s rain is water on the lens (contrast lost at every range), not '
                       'extinction with range; CARLA has no snow.',
    'asbuilt_carla': 'The as-built check cannot judge mounts on CARLA: CARLA drives its own car, not the project\'s '
                     'body, so the ego mask and the body outline do not match the plan.',
    'ports': 'Ports 2000–2010 (and the traffic manager\'s 8100) are kept for a CARLA server of your own; a plan uses '
             'them only when the project is already set to them.',
    'memory': 'A CARLA drive needs the bridge\'s memory (the rig\'s estimate) and, when the page starts the server, '
              'the server\'s cap besides; the check reads MemAvailable.',
    'detector': 'Detection quality runs an off-the-shelf detector (YOLOX, COCO classes) downloaded on request on '
                'Simulate ▸ Detection quality; a plan cannot download it.',
    'faults': 'A fault changes what CARLA records (the actual mount, the stamps, the delivery); the calibration '
              'outputs still state the plan, as on a real faulty rig.',
    'carla_vehicle': 'CARLA renders its own world and its own car (the nearest CARLA vehicle by size), not the '
                     'project\'s body.',
    'live': 'The live rig renders each camera in real time at a share of its size and serves MJPEG streams to the Live '
            'rig page; below real time CARLA slows the streams down.',
    'sample_dataset': 'The sample dataset is synthetic geometry for testing pipelines, not for training.',
    'experiment_carla': 'Experiment responses computed in CARLA drive the simulator once per design point.',
    'scene_set': 'A perception scene set drives every scene once per seed and per variant in CARLA (about 6.5 min of '
                 'wall time per 12 s six-camera drive with ground truth on the development machine: the standard set '
                 'for two rigs took 56 min); drives already there are reused.',
    'perception_detector': 'Rig perception lifts an off-the-shelf 2D detector (YOLOX, COCO classes) to 3D boxes on '
                           'CARLA renders: compare rigs on the same scenes, not absolute performance. A plan cannot '
                           'download the detector.',
    'foundation_models': 'Foundation models (OWLv2, Grounding DINO, Depth Anything V2) need PyTorch and transformers '
                         'and are downloaded on request on Simulate ▸ Foundation models (a plan cannot download them); '
                         'they run on the GPU when there is one. Trained on photographs, measured on renders.',
    'redrive': 'A re-drive rebuilds the recorded drive as 3D Gaussians (PyTorch; a GPU makes it minutes, the CPU much '
               'longer): moving people are rebuilt as rigid bodies, so detection of pedestrians on a re-shot drive is '
               'not valid.',
    'design_options': 'The design agent never changes the project: an option becomes a variant only when you create '
                      'it on Analysis ▸ Design agent (one undo step, written to the design log).',
    'perf_model': 'The learned model is a Gaussian process on recall from the rig\'s geometry, trained on perception '
                  'records; a new town, weather or detector is outside what it has seen. Its store and saved model '
                  'are in your data folder (or the project\'s, when it opts in).',
    'fleet_watch': 'Watching the fleet\'s folders once reads every drive that arrived and has been quiet for the '
                   'watch\'s quiet time; each drive is read once.',
}


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).strftime('%Y-%m-%dT%H:%M:%SZ')


def canonical(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str).encode('utf-8')


def sha256(o) -> str:
    return hashlib.sha256(canonical(o)).hexdigest()


# =========================================================================== flat keys
def flatten(d: dict, prefix='') -> dict:
    """{'scenario.name': 'cut_in', 'ground_truth.semantic': True, 'faults': [...]}: nested dicts as dotted keys, lists
    and other values as they are."""
    out = {}
    for k, v in (d or {}).items():
        key = f'{prefix}{k}'
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + '.'))
        else:
            out[key] = v
    return out


def set_path(d: dict, key: str, value):
    parts = key.split('.')
    cur = d
    for p in parts[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def get_path(d: dict, key: str, default=None):
    cur = d
    for p in key.split('.'):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return canonical(a) == canonical(b)


def parse_value(text):
    """A value the model wrote as JSON text ("Town10HD" quoted, 30, true, [..]); a bare word is taken as a string."""
    if not isinstance(text, str):
        return text
    t = text.strip()
    try:
        return json.loads(t)
    except ValueError:
        return t


# =========================================================================== the kinds
def _tags(project) -> dict:
    v = project.variant
    out = {c.tag: 'camera' for c in v.cameras if c.visible}
    out.update({s.tag: s.kind for s in v.sensors if s.visible})
    return out


def _working(project, working_dir=''):
    from .. import workdir
    return working_dir or workdir.default()


def _resolve_recording(name, project, working_dir='') -> str:
    """A recording named as the catalogue shows it (relative to the working folder) or by its full path."""
    p = str(name or '').strip()
    if not p:
        return ''
    cands = [p] if os.path.isabs(os.path.expanduser(p)) else []
    cands.append(os.path.join(_working(project, working_dir), p))
    if getattr(project, 'path', ''):
        cands.append(os.path.join(os.path.dirname(os.path.abspath(project.path)), p))
    for c in cands:
        c = os.path.abspath(os.path.expanduser(c))
        if os.path.isdir(c):
            return c
    return os.path.abspath(os.path.expanduser(cands[0]))         # (not there: recording_info says so)


def _num(v, lo, hi):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if isinstance(v, bool) or not math.isfinite(x):
        return None
    return min(max(x, lo), hi)


# =========================================================================== values in words
# The plan card, the change line and the model's view say a value as the page would: a factor as "F pitch 25–45°
# (5 levels)", a response as "Blind ground in the ROI (m²), less is better", a fault as "F turned pitch +1°", never as
# the JSON the settings hold (the card's tooltip keeps the JSON).
TEXT_MAX = 160


def _g(x) -> str:
    """A number as the pages print it (no trailing zeros, a real minus sign)."""
    if isinstance(x, bool):
        return 'on' if x else 'off'
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    t = f'{x:g}' if abs(x) >= 1e-3 or x == 0 else f'{x:.3g}'
    return t.replace('-', '−')


def _cut(t: str, n=TEXT_MAX) -> str:
    return t if len(t) <= n else t[:n - 1].rstrip(' ,·;') + '…'


def _human(key: str) -> str:
    return str(key).split('.')[-1].replace('_', ' ')
