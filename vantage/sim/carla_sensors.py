"""Spawning the rig's sensors in CARLA and reading what they send (split out of carla_bridge.py in round 18).

The part of Bridge that measures where the project's ego origin lies in the CARLA vehicle, checks the mounts,
attaches every sensor by its rig pose, listens to its queue (_listen, _get) and runs the event cameras. What is done
with the data once read is carla_recording.py's; the ground truth beside it carla_truth.py's.
"""
from __future__ import annotations

import queue
import time

import numpy as np

from ..core import groundtruth as GT
from . import frames as FR
from . import tonemap as TM
from .carla_base import ROLE_SENSOR, _attr_value, _loc, _m, _rot_x, _rot_y, _tf


class BridgeSensors:
    """Bridge's sensor spawning (see the module docstring); state lives on Bridge."""

    # ------------------------------------------------------------------ the ego
    def _measure_ego(self):
        ego = self.ego
        bb = ego.bounding_box
        M = _m(ego.get_transform())
        Minv = np.linalg.inv(M)
        rear_x = None
        try:
            wheels = ego.get_physics_control().wheels
            pts = np.array([[w.position.x, w.position.y, w.position.z] for w in wheels], float) / 100.0
            loc = (Minv @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
            if len(loc) >= 4:
                xs = np.sort(loc[:, 0])
                rear_x = float(np.mean(xs[:2]))
        except Exception as e:                       # noqa: BLE001 (a vehicle without wheels' data)
            self._note(f'Wheel positions not read ({type(e).__name__}); the rear axle from the rig\'s table.')
        table = (self.rig['vehicle'].get('carla') or {})
        if rear_x is None:
            rear_x = float(table.get('rear_axle_x', -bb.extent.x * 0.6))
        z0 = float(bb.location.z - bb.extent.z)
        self.O = np.array([rear_x, 0.0, z0])          # the ego origin in the actor frame, CARLA axes
        self.T_actor_ego = np.eye(4)                  # ego (Vantage axes) -> actor (Vantage axes)
        self.T_actor_ego[:3, 3] = FR.to_vantage(self.O)
        self.bb = (np.array([bb.location.x, bb.location.y, bb.location.z]), np.array([bb.extent.x, bb.extent.y,
                                                                                    bb.extent.z]))
        size = [2 * bb.extent.x, 2 * bb.extent.y, 2 * bb.extent.z]
        self.report['vehicle'] = {'blueprint': ego.type_id, 'bounding_box_lwh_m': [round(v, 4) for v in size],
                                  'ego_origin_in_actor_m': [round(v, 4) for v in self.O],
                                  'rig_choice': self.rig['vehicle'].get('blueprint'),
                                  'project': self.rig['vehicle'].get('project')}

    def _mount_check(self, world):
        """Which sensors sit inside the CARLA vehicle: inside its bounding box, and then how deep inside its body (a
        ray cast towards it from outside the box, from above for a roof sensor and else horizontally along its view,
        meets the body first: the first hit inside the box). The CARLA body is not the project's: a camera inside it
        sees the inside of the car."""
        M = _m(self.ego.get_transform())
        c, e = self.bb
        out = []
        docs = [('camera', d) for d in self.rig['cameras']] + [('lidar', d) for d in self.rig['lidars']] + \
            [('radar', d) for d in self.rig['radars']] + [('gnss', d) for d in self.rig['gnss']]
        for kind, d in docs:
            pv = self.pose_actual(d)
            loc = np.asarray(FR.carla_location([pv['x'], pv['y'], pv['z']]), float) + self.O
            inside_box = bool(np.all(np.abs(loc - c) <= e))
            row = {'tag': d['tag'], 'kind': kind, 'inside_bounding_box': inside_box, 'inside_body_m': None}
            if inside_box:
                if kind in ('lidar', 'gnss'):                  # roof sensors: from above
                    h = np.array([0.0, 0.0, 1.0])
                else:                                          # horizontally along the view
                    R_v = FR.rot_z(pv['yaw']) @ _rot_y(pv['pitch']) @ _rot_x(pv['roll'])
                    fwd = FR.to_vantage(R_v[:, 0])
                    h = np.array([fwd[0], fwd[1], 0.0])
                    if np.linalg.norm(h) < 0.2:                # looking straight up or down: outwards from the centre
                        h = np.array([loc[0] - c[0], loc[1] - c[1], 0.0])
                h /= max(np.linalg.norm(h), 1e-9)
                reach = float(2.0 * np.max(e) + 1.0)           # from outside the box
                p_w = (M @ np.r_[loc, 1.0])[:3]
                o_w = (M @ np.r_[loc + reach * h, 1.0])[:3]
                try:
                    hits = world.cast_ray(_loc(self.carla, o_w), _loc(self.carla, p_w))
                except Exception:                             # noqa: BLE001
                    hits = None
                own = []
                for hpt in (hits or []):                       # hits on the ego's own body: inside its box
                    hw = np.array([hpt.location.x, hpt.location.y, hpt.location.z])
                    ha = (np.linalg.inv(M) @ np.r_[hw, 1.0])[:3]
                    if np.all(np.abs(ha - c) <= e + 0.02):
                        own.append(hw)
                if own:
                    depth = reach - float(np.linalg.norm(own[0] - o_w))
                    row['inside_body_m'] = round(max(depth, 0.0), 4)
                    if depth > 0.005 and kind == 'camera':
                        self._note(f'{d["tag"]}: {100 * depth:.1f} cm inside the CARLA vehicle\'s body (its body is '
                                   'not the project\'s): its images show the inside of the car.')
                elif hits is not None:
                    row['inside_body_m'] = 0.0             # the ray reaches it without meeting the body
            out.append(row)
        self.report['mounts'] = out

    # ------------------------------------------------------------------ sensors
    def _attach(self, world, bp, loc_rel, rotation, role=None):
        """Spawn a sensor at a rig location (CARLA axes, relative to the ego origin) on the ego."""
        if bp.has_attribute('role_name'):
            bp.set_attribute('role_name', role or ROLE_SENSOR)  # (what tidy_server knows the bridge's sensors by)
        loc = np.asarray(loc_rel, float) + self.O
        a = world.spawn_actor(bp, _tf(self.carla, loc, rotation), attach_to=self.ego)
        self.actors.append(a)
        return a

    def _spawn_sensors(self, world, lib):
        self.queues = {}
        self.sem_lidar = {}
        for L in self.rig['lidars']:
            bp = self._bp(lib, 'sensor.lidar.ray_cast', L['blueprint'])
            act = self._attach(world, bp, L['carla']['location'], L['carla']['rotation'])
            self._listen(act, ('lidar', L['tag']))
            self.sensors.append((act, 'lidar', L, 0))
            if self.gt.get('lidar_labels'):
                # the semantic lidar: the same channels, fields, rate and steps, spawned on the same step at the same
                # mount, so it casts the very same rays (no noise, no drop-off: it has neither)
                sb = self._bp(lib, 'sensor.lidar.ray_cast_semantic', {k: L['blueprint'][k] for k in (
                    'channels', 'upper_fov', 'lower_fov', 'points_per_second', 'rotation_frequency', 'range',
                    'horizontal_fov', 'sensor_tick')})
                sa = self._attach(world, sb, L['carla']['location'], L['carla']['rotation'])
                self._listen(sa, ('lidar_sem', L['tag']))
                self.sensors.append((sa, 'lidar_sem', L, 0))
                self.sem_lidar[L['tag']] = {'slices': 0, 'points': 0, 'count_mismatch': 0, 'max_dir_err_deg': 0.0,
                                            'range_diff_sq': 0.0, 'range_diff_n': 0, 'fallback_slices': 0}
        for r in self.rig['radars']:
            for zi, z in enumerate(r['zones']):
                bp = self._bp(lib, 'sensor.other.radar', z['blueprint'])
                act = self._attach(world, bp, r['carla']['location'], r['carla']['rotation'])
                self._listen(act, ('radar', r['tag'], zi))
                self.sensors.append((act, 'radar', r, zi))
        for x in self.rig['imus']:
            sig = x['noise']['accel_sigma']
            bp = self._bp(lib, 'sensor.other.imu', {'sensor_tick': 0.0, 'noise_accel_stddev_x': sig,
                                                    'noise_accel_stddev_y': sig, 'noise_accel_stddev_z': sig,
                                                    'noise_seed': int(self.a.seed) * 31 + len(self.sensors)})
            act = self._attach(world, bp, x['carla']['location'], x['carla']['rotation'])
            self._listen(act, ('imu', x['tag']))
            self.sensors.append((act, 'imu', x, 0))
        for g in self.rig['gnss']:
            bp = self._bp(lib, 'sensor.other.gnss', dict(g['blueprint'], noise_seed=int(self.a.seed) * 37 +
                                                         len(self.sensors)))
            act = self._attach(world, bp, g['carla']['location'], g['carla']['rotation'])
            self._listen(act, ('gnss', g['tag']))
            self.sensors.append((act, 'gnss', g, 0))
        self._spawn_event_cameras(world, lib)

    def _listen(self, act, key):
        q = queue.Queue()
        self.queues[key] = q
        act.listen(q.put)

    def _spawn_camera(self, world, lib, c):
        n = int(c['capture']['every_ticks'])
        tick = n * self.dt - self.dt * 1e-4           # a hair under the period: Unreal carries the remainder over
        mode, ev = self._exposure_of(c)
        for vi, v in enumerate(c['views']):
            attrs = self._rgb_attrs(v['width'], v['height'], v['fov_deg'], tick, mode, ev)
            bp = self._bp(lib, 'sensor.camera.rgb', attrs)
            act = self._attach(world, bp, v['carla']['location'], v['carla']['rotation'])
            self._listen(act, ('camera', c['tag'], vi))
            self.sensors.append((act, 'camera', c, vi))
            for kind in self.gt_kinds:                 # the ground truth: the same view, field, pose and tick
                gb = self._bp(lib, 'sensor.camera.' + kind, {
                    'image_size_x': v['width'], 'image_size_y': v['height'], 'fov': v['fov_deg'], 'sensor_tick': tick,
                    'lens_k': 0.0, 'lens_kcube': 0.0, 'lens_circle_multiplier': 0.0, 'lens_circle_falloff': 0.0})
                ga = self._attach(world, gb, v['carla']['location'], v['carla']['rotation'])
                self._listen(ga, ('camera', c['tag'], vi, kind))
                self.sensors.append((ga, 'camera_gt', c, (vi, kind)))
        if self.gt_kinds and c['tag'] not in self.cam_gt:
            self.cam_gt[c['tag']] = GT.CameraGT(c, self.remaps)
        if not getattr(self.a, 'keep_vignette', False):
            sizes = [(v['width'], v['height']) for v in c['views']]
            offs = c['atlas']['offsets']
            layers = [TM.Devignette(TM.mask_of_remap(self.remaps[c['remap']['x']], self.remaps[c['remap']['y']],
                                                     offs, sizes))]
            bl = self._blend(c)
            if bl is not None:
                m = TM.mask_of_remap(bl[1], bl[2], offs, sizes)
                layers += [TM.Devignette(m[:, j][None, :]) for j in range(m.shape[1])]
            self.devignette[c['tag']] = layers
            self._note('Cameras: Unreal\'s vignette (intensity 0.4, in every pinhole view) taken out of each pixel in '
                       'linear light through CARLA\'s measured camera response (vantage.sim.tonemap).')

    def _get(self, key, frame, timeout):
        """The item of sensor `key` for this frame (older ones are dropped)."""
        q = self.queues[key]
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                raise RuntimeError(f'No data from {"/".join(map(str, key))} for frame {frame} within {timeout:g} s.')
            try:
                item = q.get(timeout=min(left, 0.5))
            except queue.Empty:
                self._check()
                continue
            self._alive()
            if item.frame == frame:
                return item
            if item.frame > frame:
                raise RuntimeError(f'{"/".join(map(str, key))} skipped frame {frame} (got {item.frame}).')

    # ------------------------------------------------------------------ event cameras (round 17)
    def _spawn_event_cameras(self, world, lib):
        """Each rig event camera: CARLA's DVS camera (sensor.camera.dvs, the RGB camera's post-processing as the rig's
        cameras have it, thresholds from the module) at its pose, every step; with reference_rgb an RGB view at the
        same pose, size and step, whose frames run core.event_camera's model (CARLA's algorithm, and in linear light)."""
        if not self.ev_cams:
            return
        from . import dvs_model as EC                  # (core.event_camera's model, shipped with the bridge)
        for e in self.ev_cams:
            mode, evc = self._exposure_of({'tag': e['tag']})
            attrs = dict(self._rgb_attrs(e['width'], e['height'], e['fov_deg'], 0.0, mode, evc), **e['dvs'])
            bp = self._bp(lib, 'sensor.camera.dvs', attrs)
            used = {}
            for k in sorted(e['dvs']) + ['exposure_mode', 'exposure_compensation', 'fov', 'image_size_x']:
                if bp.has_attribute(k):
                    used[k] = _attr_value(bp.get_attribute(k))
            act = self._attach(world, bp, e['carla']['location'], e['carla']['rotation'])
            self._listen(act, ('dvs', e['tag']))
            self.sensors.append((act, 'dvs', e, 0))
            st = {'doc': e, 'carla': [], 'model': [], 'linear': [], 'frames': [], 'arrays': [], 'attrs': used,
                  'blueprint_attributes': sorted(a.id for a in bp), 'sim': None, 'sim_lin': None, 'first_t': None}
            if e.get('reference_rgb'):
                rb = self._bp(lib, 'sensor.camera.rgb', self._rgb_attrs(e['width'], e['height'], e['fov_deg'], 0.0,
                                                                         mode, evc))
                ra = self._attach(world, rb, e['carla']['location'], e['carla']['rotation'])
                self._listen(ra, ('dvs_rgb', e['tag']))
                self.sensors.append((ra, 'dvs_rgb', e, 0))
                d = e['dvs']
                st['sim'] = EC.EventSim((e['height'], e['width']), EC.SimConfig.carla_dvs(d))
                st['sim_lin'] = EC.EventSim((e['height'], e['width']),
                                            EC.SimConfig(float(d['positive_threshold']), float(d['negative_threshold']),
                                                         refractory_s=float(d.get('refractory_period_ns', 0)) * 1e-9))
            self.ev[e['tag']] = st
        self._note(f'{len(self.ev_cams)} event camera(s): CARLA\'s DVS camera, events/ beside the dataset'
                   + (' (with a reference RGB view and the model\'s events on it)'
                      if any(e.get('reference_rgb') for e in self.ev_cams) else '') + '.')

    def _event_tick(self, rel, frame, snap, timeout):
        """Collect the DVS arrays that arrived; run the model on this step's reference image."""
        from . import dvs_model as EC                  # (core.event_camera's model, shipped with the bridge)
        t_now = float(snap.timestamp.elapsed_seconds)
        if rel == 0:
            self.ev_t0 = t_now
        for tag, st in self.ev.items():
            q = self.queues[('dvs', tag)]
            while True:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    break
                a = np.frombuffer(bytes(item.raw_data), EC.CARLA_DVS_DTYPE).copy()
                st['carla'].append(a)
                st['arrays'].append((int(item.frame), float(item.timestamp), len(a),
                                     int(a['t'].min()) if len(a) else None, int(a['t'].max()) if len(a) else None))
            if st['sim'] is None:
                continue
            img = self._get(('dvs_rgb', tag), frame, timeout)
            bgra = np.frombuffer(img.raw_data, np.uint8).reshape(int(img.height), int(img.width), 4)
            t_img = float(img.timestamp)
            if st['first_t'] is None:
                st['first_t'] = t_img
            st['model'].append(st['sim'].step(EC.carla_log_grey(bgra), t_img))
            st['linear'].append(st['sim_lin'].step(EC.linear_log_luminance(bgra), t_img))
            if rel >= 0 and len(st['frames']) < int(st['doc'].get('reference_frames', 0)):
                st['frames'].append((t_img - (self.ev_t0 if self.ev_t0 is not None else t_img),
                                     np.ascontiguousarray(bgra[..., :3])))

    def _event_finish(self, timeout):
        """The streams on the drive's clock (µs from t = 0), clipped to the drive, compared and written (events/)."""
        from . import dvs_model as EC                  # (core.event_camera's model, shipped with the bridge)
        end = time.monotonic() + min(float(timeout), 2.0)
        for tag, st in self.ev.items():                 # the last arrays may still be on their way
            q = self.queues[('dvs', tag)]
            while time.monotonic() < end:
                try:
                    item = q.get(timeout=0.2)
                except queue.Empty:
                    break
                a = np.frombuffer(bytes(item.raw_data), EC.CARLA_DVS_DTYPE).copy()
                st['carla'].append(a)
                st['arrays'].append((int(item.frame), float(item.timestamp), len(a),
                                     int(a['t'].min()) if len(a) else None, int(a['t'].max()) if len(a) else None))
        t0 = self.ev_t0 if self.ev_t0 is not None else 0.0
        dur_us = int(round(float(self.a.duration) * 1e6))
        chans = []
        for tag, st in self.ev.items():
            e = st['doc']
            w, h = int(e['width']), int(e['height'])
            raw = np.concatenate(st['carla']) if st['carla'] else np.zeros(0, EC.CARLA_DVS_DTYPE)
            # CARLA stamps events in ns of the simulation (episode) clock: the arrays' last event against their
            # frame's timestamp says whether that holds here
            gaps = [tmax - ts * 1e9 for _, ts, n, _, tmax in st['arrays'] if n]
            gap = float(np.median(gaps)) if gaps else None
            on_clock = gap is not None and abs(gap) <= 2e9 / self.R
            carla = EC.Events(raw['x'].astype(np.uint16), raw['y'].astype(np.uint16),
                              (raw['t'].astype(np.int64) - int(round(t0 * 1e9))) // 1000,
                              np.where(raw['pol'], 1, -1).astype(np.int8), w, h).sorted()
            carla = carla.between(0, dur_us + 1)
            out = {'carla': carla}
            if st['sim'] is not None:
                shift = int(round((st['first_t'] - t0) * 1e6))
                for k in ('model', 'linear'):
                    ev = EC.Events.concat(st[k], w, h)
                    ev.t = ev.t + shift
                    out[k] = ev.sorted().between(0, dur_us + 1)
            cmp = EC.compare_dvs(out['carla'], out['model'], w, h, 0, dur_us + 1) if 'model' in out else None
            cmp_l = EC.compare_dvs(out['carla'], out['linear'], w, h, 0, dur_us + 1) if 'linear' in out else None
            rep = {'tag': tag, 'arrays': len(st['arrays']), 'events': len(carla),
                   'time_check': {'median_last_event_minus_frame_ns': gap, 'on_simulation_clock': on_clock,
                                  'note': 'the last event of each DVS array against its frame\'s timestamp'},
                   'dvs_attributes': st['attrs'], 'blueprint_attributes': st['blueprint_attributes'],
                   'compare': cmp, 'compare_linear': cmp_l}
            if not on_clock and gap is not None:
                self._note(f'{tag}: the DVS events\' times are not on the simulation clock (median offset '
                           f'{gap / 1e6:.1f} ms): compare its timing with care.')
            chans.append(self.rec.events(e, out, st['frames'], rep, float(self.a.duration)))
        self.rec.events_index(chans)
        self.report['event_cameras'] = [{k: c[k] for k in ('tag', 'channel', 'events', 'model_events', 'arrays',
                                                           'compare', 'compare_linear', 'time_check', 'files')}
                                        for c in chans]
