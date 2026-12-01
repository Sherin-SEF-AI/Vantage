"""The faults a CARLA run injects (split out of carla_bridge.py in round 18; carla_bridge re-exports the names).

The fault kinds with their limits and the cleaning of a fault list (clean_faults), and the part of Bridge that
applies them: the mounts moved before spawning (_apply_mount_faults, pose_actual), the report of what was planned
(_fault_plan_report) and dropped or frozen frames (_hold_or_keep). A new fault kind is added here; clock offsets
and range bias act where the stamps and rays are written (carla_recording.py).
"""
from __future__ import annotations

import math

import numpy as np

from . import frames as FR
from .carla_base import _wrap180, euler_zyx, pose_matrix
from .carla_inputs import _num, _vec


# ========================================================= the contract: faults (scenarios and actors: carla_inputs.py)
# A fault changes what CARLA records (the actual mount, the stamps, the delivery); the calibration outputs (nuScenes
# calibrated_sensor, tf, dataset.json, the bag) keep stating the plan, as on a real faulty rig.
FAULT_KINDS = {
    # kind: (sensor kinds it applies to, about)
    'rotation': (('camera', 'lidar', 'radar', 'imu', 'gnss'),
                 'deg [yaw, pitch, roll]: the mount turned in the sensor\'s own frame (x forward, y left, z up; '
                 'intrinsic Z-Y-X, pitch positive down)'),
    'translation': (('camera', 'lidar', 'radar', 'imu', 'gnss'), 'm [x, y, z]: the mount moved, in the vehicle frame'),
    'clock_offset': (('camera', 'lidar', 'radar', 'imu', 'gnss'),
                     'ms: data captured at t is stamped t + ms (nuScenes and bag; its ego pose is the one at the stamp)'),
    'drop': (('camera', 'lidar', 'radar', 'imu', 'gnss'), 'rate (0–0.9, seeded) or frames [k, …]: frames never written'),
    'freeze': (('camera', 'lidar', 'radar', 'imu', 'gnss'),
               'from_s, to_s: frames stamped in [from, to) repeat the last one before (stuck sensor)'),
    'range_bias': (('lidar', 'radar'), 'm: every return moved along its ray by m'),
}
FAULT_LIMITS = {'deg': 30.0, 'm': 2.0, 'ms': 1000.0, 'rate': 0.9, 's': 3600.0, 'bias': 5.0}


def clean_faults(items, sensors: dict | None = None) -> tuple[list, list]:
    """(faults, problems): the fault list kept to what is valid (numbers clamped; sensors: {tag: kind} of the rig, when
    known, to check each tag and that the kind applies to it)."""
    out, bad = [], []
    if not isinstance(items, list):
        return out, ([] if items in (None, '', {}) else ['The faults are not a list.'])
    for i, f in enumerate(items[:64]):
        if not isinstance(f, dict):
            bad.append(f'Fault {i + 1}: not an object.')
            continue
        tag, kind = str(f.get('tag', '')).strip(), str(f.get('kind', '')).strip()
        if kind not in FAULT_KINDS:
            bad.append(f'Fault {i + 1}: unknown kind {kind!r} (one of {", ".join(FAULT_KINDS)}).')
            continue
        if not tag:
            bad.append(f'Fault {i + 1}: no sensor tag.')
            continue
        if sensors is not None:
            if tag not in sensors:
                bad.append(f'Fault {i + 1}: no sensor {tag} in the rig.')
                continue
            if sensors[tag] not in FAULT_KINDS[kind][0]:
                bad.append(f'Fault {i + 1}: {kind} does not apply to {tag} (a {sensors[tag]}).')
                continue
        g = {'tag': tag, 'kind': kind}
        if kind == 'rotation':
            g['deg'] = _vec(f.get('deg'), 3, FAULT_LIMITS['deg'])
        elif kind == 'translation':
            g['m'] = _vec(f.get('m'), 3, FAULT_LIMITS['m'])
        elif kind == 'clock_offset':
            g['ms'] = _num(f.get('ms'), -FAULT_LIMITS['ms'], FAULT_LIMITS['ms'])
        elif kind == 'range_bias':
            g['m'] = _num(f.get('m'), -FAULT_LIMITS['bias'], FAULT_LIMITS['bias'])
        elif kind == 'drop':
            if isinstance(f.get('frames'), list):
                fr = sorted({int(x) for x in f['frames'][:100000] if isinstance(x, (int, float)) and
                             not isinstance(x, bool) and math.isfinite(x) and x >= 0})
                g['frames'] = fr
            else:
                g['rate'] = _num(f.get('rate'), 0.0, FAULT_LIMITS['rate'])
        elif kind == 'freeze':
            a, b = _num(f.get('from_s'), 0.0, FAULT_LIMITS['s']), _num(f.get('to_s'), 0.0, FAULT_LIMITS['s'])
            g['from_s'], g['to_s'] = a, b
            if a is not None and b is not None and b <= a:
                bad.append(f'Fault {i + 1}: a freeze ends after it starts.')
                continue
        if any(v is None for v in g.values()):
            bad.append(f'Fault {i + 1} ({kind} {tag}): a value is missing or not a number.')
            continue
        out.append(g)
    return out, bad


class BridgeFaults:
    """Bridge's fault injection (see the module docstring); state lives on Bridge."""

    def _apply_mount_faults(self):
        """Rotation and translation faults move the mounts CARLA spawns (each doc's 'carla' pose and every camera
        view's) and give the sensor a 'pose_actual'; 'pose_vehicle', the nuScenes rows and tf_static keep the plan."""
        docs = {d['tag']: (kind, d) for kind, d in self._docs()}
        for f in self.faults:
            if f['kind'] not in ('rotation', 'translation') or f['tag'] not in docs:
                continue
            kind, d = docs[f['tag']]
            pa = dict(d.get('pose_actual') or d['pose_vehicle'])
            R_plan = pose_matrix(d['pose_vehicle'])
            R_now = pose_matrix(pa)
            pos = np.array([pa['x'], pa['y'], pa['z']], float)
            if f['kind'] == 'rotation':
                R_new = R_now @ pose_matrix({'yaw': f['deg'][0], 'pitch': f['deg'][1], 'roll': f['deg'][2]})
            else:
                R_new = R_now
                pos = pos + np.asarray(f['m'], float)
            ypr = euler_zyx(R_new)
            new = {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2]), 'yaw': ypr[0], 'pitch': ypr[1],
                   'roll': ypr[2]}
            D = R_new @ R_now.T                               # vehicle-frame rotation taking the old mount to the new
            loc = FR.carla_location(pos)
            if kind == 'camera':
                for v in d['views']:
                    r = v['carla']['rotation']
                    Rv = D @ FR.vantage_matrix(r['pitch'], r['yaw'], r['roll'])
                    p_, y_, r_ = FR.carla_rotation(Rv)
                    v['carla'] = {'location': [round(x, 6) for x in loc],
                                  'rotation': {'pitch': p_, 'yaw': y_, 'roll': r_}}
            else:
                r = d['carla']['rotation']
                Rc = D @ FR.vantage_matrix(r['pitch'], r['yaw'], r['roll'])
                p_, y_, r_ = FR.carla_rotation(Rc)
                d['carla'] = {'location': [round(x, 6) for x in loc], 'rotation': {'pitch': p_, 'yaw': y_, 'roll': r_}}
            d['pose_actual'] = new
            plan = d['pose_vehicle']
            row = dict(f, sensor_kind=kind, plan_pose=dict(plan), actual_pose={k: round(v, 6) for k, v in new.items()},
                       pose_delta_deg=[round(_wrap180(new[k] - plan[k]), 6) for k in ('yaw', 'pitch', 'roll')],
                       position_delta_m=[round(new[k] - plan[k], 6) for k in 'xyz'],
                       calibration='the outputs state the plan (pose_vehicle); CARLA records the actual mount')
            if f['kind'] == 'rotation':
                row['frame'] = ('the sensor\'s own frame (x forward, y left, z up): intrinsic Z-Y-X yaw, pitch, roll, '
                                'pitch positive down; R_actual = R_plan · R(deg)')
                row['angle_deg'] = round(math.degrees(np.linalg.norm(FR.rotvec(R_new @ R_plan.T))), 6)
            else:
                row['frame'] = 'the vehicle frame (ISO 8855): position_actual = position_plan + m'
            self.faults_injected.append(row)

    def pose_actual(self, d) -> dict:
        return d.get('pose_actual') or d['pose_vehicle']

    def _fault_plan_report(self, P):
        """faults_injected rows of the delivery faults, from the plan's channels (what will be dropped or frozen)."""
        by_tag = {}
        for c in P['chans']:
            by_tag.setdefault(c.doc['tag'], []).append(c)
        for f in self.faults:
            if f['kind'] in ('rotation', 'translation'):
                continue
            row = dict(f)
            for c in by_tag.get(f['tag'], []):
                row['channel'] = c.channel or c.topic
                row['planned_frames'] = len(c.stamps)
                if f['kind'] == 'drop':
                    row['dropped_frames'] = sorted(int(k) for k in c.dropped)
                    row['dropped_stamps_s'] = [round(float(c.stamps[k]), 6) for k in row['dropped_frames']]
                elif f['kind'] == 'freeze':
                    fr = [k for k in range(len(c.stamps)) if c.frozen(k)]
                    row['frozen_frames'] = fr
                    row['held_frame'] = (fr[0] - 1) if fr and fr[0] > 0 else (fr[0] if fr else None)
                    row['ground_truth'] = 'the true scene at each frame\'s time (the image repeats an earlier one)' \
                        if c.kind == 'camera' else 'the labels of the repeated points'
                elif f['kind'] == 'clock_offset':
                    row['applies_to'] = ('every stamp of the channel (nuScenes and bag): data captured at t is stamped '
                                         't + ms; its nuScenes ego pose is the one at the stamp')
                elif f['kind'] == 'range_bias':
                    row['applies_to'] = 'every return moved along its ray by m (range + m)'
            self.faults_injected.append(row)
        if self.faults:
            self._note(f'This drive is deliberately faulty: {len(self.faults)} fault'
                       f'{"s" * (len(self.faults) != 1)} injected (run.json faults_injected); the calibration states '
                       'the plan.')

    def _hold_or_keep(self, key, ch, k, content):
        """A freeze fault: within its window the channel repeats the last content written before it (the first frame
        of the window holds itself when none came before); outside, the content is written and remembered."""
        if ch.freeze is not None and ch.frozen(k):
            if key not in self.held:
                self.held[key] = content
            return self.held[key]
        if ch.freeze is not None:
            self.held[key] = content
        return content
