"""What a CARLA run is asked to do, checked before anything is spawned (split out of carla_bridge.py in round 18).

The scenarios and actor kinds a run knows, the cleaning of a scenario, an actors scene and the ground-truth request
(clean_*: what the app, the batch mode and the bridge's own command line all call), reading sim_rig.json (load_rig),
the timing plan of the sensors (plan, schedule) and the megapixels a rig renders (render_mpx). Pure functions of
their arguments: the app imports them without CARLA. carla_bridge re-exports every name.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .record import Channel
from .carla_base import RIG_SCHEMA


# ============================================= the contracts: scenarios, actors, ground truth (faults: carla_faults.py)
SCENARIOS = {
    # name: (label, about, {param: ('num', default, lo, hi, unit, tip) | ('choice', default, options, tip)})
    'free_drive': ('Free drive', 'The ego and the traffic on the traffic manager\'s autopilot (the town\'s rules).', {}),
    'lead_vehicle_brake': (
        'Lead vehicle brakes', 'A vehicle drives ahead of the ego in its lane and brakes hard; the ego follows on the '
                               'autopilot and brakes for it.',
        {'speed_kmh': ('num', 30.0, 5.0, 90.0, 'km/h', 'Speed of both vehicles before the brake'),
         'gap_m': ('num', 20.0, 6.0, 80.0, 'm', 'Distance from the ego\'s front to the lead\'s rear at the start'),
         'brake_at_s': ('num', 4.0, 0.0, 600.0, 's', 'When the lead brakes (from the start of the recording)'),
         'traffic': ('num', 0.0, 0.0, 100.0, 'vehicles', 'Other traffic on the autopilot')}),
    'cut_in': (
        'Cut-in', 'A faster vehicle in the next lane changes into the ego\'s lane just ahead of it.',
        {'speed_kmh': ('num', 30.0, 5.0, 90.0, 'km/h', 'The ego\'s speed'),
         'cutter_speed_kmh': ('num', 45.0, 5.0, 120.0, 'km/h', 'The cutting-in vehicle\'s speed'),
         'cutter_offset_m': ('num', 10.0, -40.0, 40.0, 'm', 'Where the cutter starts along the road from the ego '
                                                              '(centre to centre; negative: behind)'),
         'cut_at_s': ('num', 2.0, 0.0, 600.0, 's', 'The cutter changes lanes from this time (from the start of the '
                                                         'recording) …'),
         'cut_gap_m': ('num', 4.0, -5.0, 60.0, 'm', '… once its rear is this far ahead of the ego\'s front'),
         'side': ('choice', 'left', ('left', 'right'), 'The lane the cutter comes from (the other one when it has '
                                                         'none)'),
         'traffic': ('num', 0.0, 0.0, 100.0, 'vehicles', 'Other traffic on the autopilot')}),
    'pedestrian_crossing': (
        'Pedestrian crossing', 'A pedestrian walks across the road ahead of the ego; the ego on the autopilot brakes '
                               'for walkers in its path.',
        {'ego_speed_kmh': ('num', 25.0, 5.0, 60.0, 'km/h', 'The ego\'s speed'),
         'distance_m': ('num', 30.0, 5.0, 120.0, 'm', 'Where the pedestrian waits ahead of the ego (along its lane)'),
         'walk_speed_mps': ('num', 1.4, 0.3, 4.0, 'm/s', 'Walking speed'),
         'start_at_s': ('num', 1.0, 0.0, 600.0, 's', 'When the pedestrian starts walking'),
         'side': ('choice', 'right', ('right', 'left'), 'The side of the road the pedestrian starts from'),
         'walker': ('choice', 'adult', ('adult', 'child'), 'Adult or child'),
         'traffic': ('num', 0.0, 0.0, 100.0, 'vehicles', 'Other traffic on the autopilot')}),
    'cyclist_crossing': (
        'Cyclist crossing', 'A cyclist rides across the road ahead of the ego at a constant speed.',
        {'ego_speed_kmh': ('num', 25.0, 5.0, 60.0, 'km/h', 'The ego\'s speed'),
         'distance_m': ('num', 35.0, 5.0, 120.0, 'm', 'Where the cyclist waits ahead of the ego (along its lane)'),
         'ride_speed_mps': ('num', 4.0, 1.0, 10.0, 'm/s', 'Riding speed'),
         'start_at_s': ('num', 1.0, 0.0, 600.0, 's', 'When the cyclist sets off'),
         'side': ('choice', 'right', ('right', 'left'), 'The side of the road the cyclist starts from'),
         'traffic': ('num', 0.0, 0.0, 100.0, 'vehicles', 'Other traffic on the autopilot')}),
    'parked': ('Parked', 'The ego stands still on a straight road with no traffic.', {}),
}
ACTOR_KINDS = ('child', 'pedestrian', 'cyclist', 'car', 'truck', 'traffic_light', 'sign', 'cone', 'barrier')
# blueprint preferences per kind (the first the server has); walkers by their 'age' attribute, chosen by the seed
ACTOR_BLUEPRINTS = {
    'cyclist': ('vehicle.diamondback.century', 'vehicle.bh.crossbike', 'vehicle.gazelle.omafiets'),
    'car': ('vehicle.toyota.prius', 'vehicle.tesla.model3', 'vehicle.audi.a2', 'vehicle.citroen.c3'),
    'truck': ('vehicle.carlamotors.carlacola', 'vehicle.carlamotors.european_hgv'),
    'traffic_light': (),                    # CARLA 0.9.16 has no traffic-light blueprint to spawn
    'sign': ('static.prop.streetsign', 'static.prop.streetsign01', 'static.prop.streetsign04'),
    'cone': ('static.prop.trafficcone01', 'static.prop.trafficcone02', 'static.prop.constructioncone'),
    'barrier': ('static.prop.streetbarrier', 'static.prop.chainbarrier'),
}
MAX_ACTORS = 200


def _num(v, lo, hi):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return min(max(x, lo), hi) if math.isfinite(x) else None


def _vec(v, n, lim):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        return None
    out = [_num(x, -lim, lim) for x in v]
    return None if any(x is None for x in out) else out


def clean_scenario(name, params=None) -> tuple[dict, list]:
    """({'name', 'params'} with every parameter of the scenario, clamped, defaults filled in; problems)."""
    bad = []
    if name not in SCENARIOS:
        if name not in (None, ''):
            bad.append(f'Unknown scenario {name!r}: free_drive.')
        name = 'free_drive'
    params = params if isinstance(params, dict) else {}
    out = {}
    for k, spec in SCENARIOS[name][2].items():
        v = params.get(k)
        if spec[0] == 'num':
            x = _num(v, spec[2], spec[3]) if v is not None and not isinstance(v, bool) else None
            out[k] = spec[1] if x is None else x
        else:
            out[k] = v if v in spec[2] else spec[1]
    for k in params:
        if k not in out:
            bad.append(f'{name}: no parameter {k!r}.')
    return {'name': name, 'params': out}, bad


def clean_actors(items) -> tuple[list, list]:
    """(actors, problems): ACTORS.json's list kept to valid entries: {'id', 'kind', 'pose': {'x', 'y', 'z', 'yaw'}}
    (metres and degrees in the ego's vehicle frame)."""
    out, bad, seen = [], [], set()
    if not isinstance(items, list):
        return out, ([] if items in (None, '', {}) else ['The actors are not a list.'])
    for i, a in enumerate(items[:MAX_ACTORS]):
        if not isinstance(a, dict):
            bad.append(f'Actor {i + 1}: not an object.')
            continue
        kind = str(a.get('kind', '')).strip()
        if kind not in ACTOR_KINDS and not (kind.startswith('blueprint:') and len(kind) > 10):
            bad.append(f'Actor {i + 1}: unknown kind {kind!r}.')
            continue
        aid = str(a.get('id', '') or f'a{i + 1}').strip()[:64]
        if aid in seen:
            bad.append(f'Actor {i + 1}: the id {aid} is used twice.')
            continue
        pose = a.get('pose') if isinstance(a.get('pose'), dict) else {}
        p = {'x': _num(pose.get('x'), -500.0, 500.0), 'y': _num(pose.get('y'), -500.0, 500.0),
             'z': _num(pose.get('z', 0.0), -20.0, 50.0), 'yaw': _num(pose.get('yaw', 0.0), -360.0, 360.0)}
        if p['x'] is None or p['y'] is None:
            bad.append(f'Actor {i + 1} ({aid}): its pose needs x and y.')
            continue
        p = {k: (0.0 if v is None else v) for k, v in p.items()}
        seen.add(aid)
        out.append({'id': aid, 'kind': kind, 'pose': p})
    if isinstance(items, list) and len(items) > MAX_ACTORS:
        bad.append(f'Only the first {MAX_ACTORS} actors are kept.')
    return out, bad


GT_KEYS = ('semantic', 'instance', 'range', 'lidar_labels')


def clean_ground_truth(d) -> dict:
    """{semantic, instance, range, lidar_labels: bool}; everything on by default."""
    d = d if isinstance(d, dict) else {}
    out = {}
    for k in GT_KEYS:
        v = d.get(k, True)
        out[k] = v.strip().lower() in ('1', 'true', 'yes', 'on') if isinstance(v, str) else bool(v)
    return out


def gt_camera_kinds(gt: dict) -> list:
    """The CARLA cameras rendered beside every RGB view for the ground truth: the instance camera carries the semantic
    tag too (measured: its red channel is the semantic camera's at every pixel), the depth camera gives the range and
    the objects' occlusion."""
    out = []
    if gt.get('instance'):
        out.append('instance_segmentation')
    elif gt.get('semantic'):
        out.append('semantic_segmentation')
    if gt.get('range') or gt.get('instance'):
        out.append('depth')
    return out


# =========================================================================== inputs
def load_rig(path: str) -> tuple[dict, dict]:
    """The rig document and its remap tables (sim_remap.npz next to it)."""
    with open(path, encoding='utf-8') as fh:
        rig = json.load(fh)
    if not isinstance(rig, dict) or rig.get('schema') != RIG_SCHEMA:
        raise ValueError(f'{path} is not a Vantage simulator rig ({RIG_SCHEMA}).')
    remaps = {}
    npz = os.path.join(os.path.dirname(os.path.abspath(path)), 'sim_remap.npz')
    if rig.get('cameras'):
        if not os.path.isfile(npz):
            raise ValueError(f'{npz} is missing: export the rig again (it holds the cameras\' remap tables).')
        with np.load(npz, allow_pickle=False) as z:
            remaps = {k: np.ascontiguousarray(z[k], np.int64 if z[k].dtype.kind in 'iu' else np.float32)
                      for k in z.files}
    return rig, remaps


def plan(rig: dict, duration: float, cameras=True, faults=(), seed=0) -> dict:
    """Every channel's planned stamps over the drive (s from the sync pulse), the keyframes and each channel's
    keyframe assignment, as core.dataset plans them; the delivery faults marked on their channels (frames dropped,
    a clock offset, a freeze, a range bias), the keyframes among the frames that are written."""
    R = float(rig['simulation']['tick_hz'])
    T = float(duration)
    N = int(round(T * R))
    chans = []
    for c in (rig['cameras'] if cameras else []):
        cap = c['capture']
        n, q = int(cap['every_ticks']), int(cap['phase_ticks'])
        ticks = np.arange(q, N + 1, n)
        chans.append(Channel('camera', c, c['channel'], ticks / R, R / n))
    for L in rig['lidars']:
        m = int(L['steps_per_rotation'])
        k = np.arange(N // m)
        chans.append(Channel('lidar', L, L['channel'], (k + 1) * m / R, R / m))
    for kind, docs in (('radar', rig['radars']), ('imu', rig['imus']), ('gnss', rig['gnss'])):
        for x in docs:
            ticks = schedule(float(x['rate_hz']), R, N)
            ch = Channel(kind, x, x['channel'] if kind == 'radar' else '', ticks / R, min(float(x['rate_hz']), R))
            ch.ticks = ticks
            chans.append(ch)
    chans = [c for c in chans if len(c.stamps)]
    by_tag = {}
    for c in chans:
        by_tag.setdefault(c.doc['tag'], []).append(c)
    for f in faults or ():
        for c in by_tag.get(f['tag'], []):
            n = len(c.stamps)
            if f['kind'] == 'drop':
                if 'frames' in f:
                    c.dropped |= {int(k) for k in f['frames'] if 0 <= int(k) < n}
                else:
                    r = np.random.default_rng([int(seed), 4241] + [ord(ch) for ch in f['tag']]).random(n)
                    c.dropped |= set(np.flatnonzero(r < float(f['rate'])).tolist())
            elif f['kind'] == 'clock_offset':
                c.offset_s += float(f['ms']) / 1000.0
            elif f['kind'] == 'freeze':
                c.freeze = (float(f['from_s']), float(f['to_s']))
            elif f['kind'] == 'range_bias':
                c.range_bias += float(f['m'])
    data = [c for c in chans if c.kind in ('camera', 'lidar', 'radar')]
    if not data:
        raise ValueError('Nothing to record: no camera, lidar or radar frame fits in the drive.')
    ref = next((c for c in data if c.kind == 'lidar'), None) or next((c for c in data if c.kind == 'camera'), None) \
        or data[0]
    kf_hz = float(rig['output']['keyframe_hz'])
    slowest = min(c.rate for c in data)
    kf = min(kf_hz, slowest, ref.rate)
    n = max(1, int(round(ref.rate / kf)))
    samples = ref.stamps[n - 1::n] if len(ref.stamps) >= n else ref.stamps[:1]
    for c in data:
        okk = np.array([k for k in range(len(c.stamps)) if k not in c.dropped], int)
        if not len(okk):
            c.keys = {}
            continue
        j = okk[np.abs(c.stamps[okk][None, :] - samples[:, None]).argmin(1)]
        seen = {}
        for i, jj in enumerate(j):
            if jj in seen:
                if abs(c.stamps[jj] - samples[i]) < abs(c.stamps[jj] - samples[seen[jj]]):
                    seen[jj] = i
            else:
                seen[jj] = i
        c.keys = {int(jj): i for jj, i in seen.items()}
    return {'chans': chans, 'samples': samples, 'keyframe_hz': ref.rate / n, 'ref': ref, 'ticks': N}


def schedule(rate: float, R: float, N: int) -> np.ndarray:
    """Steps (0..N, from the sync pulse) a sensor of this rate samples at: every n-th step when the rate divides the
    step rate, else the step nearest each 1/rate (the rate exact on average), every step when it is faster."""
    if rate <= 0 or rate >= R:
        return np.arange(0, N + 1)
    n = R / rate
    if abs(n - round(n)) < 1e-9:
        return np.arange(0, N + 1, int(round(n)))
    k = np.arange(int(math.floor(N / n)) + 1)
    return np.unique(np.minimum(np.round(k * n).astype(int), N))


def render_mpx(rig: dict, a) -> float:
    """Megapixels the run's cameras render per frame: their views, once for the image and once per ground-truth
    camera kind."""
    if getattr(a, 'no_cameras', False):
        return 0.0
    kinds = gt_camera_kinds(getattr(a, 'gt', None) or clean_ground_truth(rig.get('ground_truth', {})))
    return float(sum(c.get('render_mpx', 0.0) for c in rig.get('cameras', []))) * (1 + len(kinds))
