"""Turning what the CARLA sensors send into the recorded drive (split out of carla_bridge.py in round 18).

The part of Bridge that makes each record: a camera frame from its pinhole views (remap, de-vignette, feather, JPEG),
a lidar sweep from the steps' slices (each point moved to the sensor's pose at its firing time), radar scans, the IMU,
and at the end the nuScenes tables, the map mask, dataset.json and run.json (_finish). The loop that calls these
stays in carla_bridge.py.
"""
from __future__ import annotations

import math
import os
import queue
import time

import numpy as np

from ..core import groundtruth as GT
from . import frames as FR
from .record import token
from .carla_base import MAP_MAX_PX, SELF_MARGIN_M, _in_box, _mirror, _rot_xy, _utc_now, _write_json, feather, fired_at


class BridgeRecording:
    """Bridge's record writing (see the module docstring); state lives on Bridge."""

    def _write_camera(self, ch, k, tt, res, T_e):
        jpeg = self._hold_or_keep(('camera', ch.doc['tag']), ch, k, res['jpeg'])
        t_w = tt + ch.offset_s
        name = self.rec.camera(ch, k, t_w, jpeg, None if ch.offset_s else T_e)
        if res.get('gt') is not None:
            self.rec.gt_camera(ch, k, t_w, res['gt'], name)

    def _sensor_world(self, M_actor, doc) -> np.ndarray:
        """4x4 (CARLA axes) world <- sensor."""
        loc = np.asarray(doc['carla']['location'], float) + self.O
        rot = doc['carla']['rotation']
        return M_actor @ FR.transform_matrix(loc, (rot['pitch'], rot['yaw'], rot['roll']))

    def _view_keys(self, c) -> list:
        """The images a camera frame is made of: (view, None) for each RGB view, (view, kind) for its ground truth."""
        return [(vi, None) for vi in range(len(c['views']))] + \
            [(vi, k) for vi in range(len(c['views'])) for k in self.gt_kinds]

    def _collect_camera(self, c, st, frame, timeout):
        """Move what the views delivered into st[frame][(view, kind)]; when frame is due, wait for all its images."""
        keys = self._view_keys(c)
        nv = len(keys)
        end = time.monotonic() + timeout
        while True:
            for vk in keys:
                q = self.queues.get(('camera', c['tag'], vk[0]) if vk[1] is None else ('camera', c['tag']) + vk)
                if q is None:
                    continue
                while True:
                    try:
                        img = q.get_nowait()
                    except queue.Empty:
                        break
                    st.setdefault(img.frame, {})[vk] = img
            if frame is None or len(st.get(frame, {})) >= nv:
                return
            if all(any(f > frame and vk in v for f, v in st.items()) for vk in keys):
                return                                 # every view moved past it: CARLA skipped this one
            if time.monotonic() > end:
                raise RuntimeError(f'Camera {c["tag"]}: frame {frame} did not arrive within {timeout:g} s.')
            self._check()
            time.sleep(0.002)

    def _blend(self, c):
        """The camera's seam feathering (idx, x, y, w from core.simrig.blend_tables), or None."""
        b = c['remap'].get('blend')
        if not b or b['idx'] not in self.remaps:
            return None
        return tuple(self.remaps[b[k]] for k in ('idx', 'x', 'y', 'w'))

    def _camera_frame(self, c, views, gtb) -> dict:
        """(a worker thread) A camera frame: the JPEG from its RGB views and, with ground truth on, its label images
        and objects."""
        out = {'jpeg': self._camera_jpeg(c, views)}
        if self.gt_kinds:
            t0 = time.perf_counter()
            out['gt'] = self._camera_gt(c, views, gtb)
            with self._lock:
                self._gt_seconds += time.perf_counter() - t0
        return out

    def _camera_jpeg(self, c, views) -> bytes:
        import cv2
        at = c['atlas']
        atlas = np.zeros((int(at['height']), int(at['width']), 3), np.uint8)
        for vi, v in enumerate(c['views']):
            img = views[(vi, None)]
            a = np.frombuffer(img.raw_data, np.uint8).reshape(int(img.height), int(img.width), 4)
            y0 = int(at['offsets'][vi])
            atlas[y0:y0 + a.shape[0], :a.shape[1]] = a[..., :3]
        out = cv2.remap(atlas, self.remaps[c['remap']['x']], self.remaps[c['remap']['y']], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        dv = self.devignette.get(c['tag'])
        if dv is not None:
            out = dv[0].apply(out)
        out = feather(out, atlas, self._blend(c), dv[1:] if dv is not None else None)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.rig['output']['jpeg_quality'])])
        if not ok:
            raise RuntimeError('JPEG encoding failed')
        return buf.tobytes()

    @staticmethod
    def _new_sweep() -> dict:
        return {'pts': [], 'int': [], 'ring': [], 't': [], 'counts': {}, 'tag': [], 'idx': [], 'static': []}

    def _sweep(self, L, st, ch) -> dict:
        """A finished sweep in firing order (column by column), with its range bias and labels."""
        xyz = np.concatenate(st['pts']) if st['pts'] else np.zeros((0, 3), np.float32)
        it = np.concatenate(st['int']) if st['int'] else np.zeros(0, np.float32)
        rg = np.concatenate(st['ring']) if st['ring'] else np.zeros(0, np.uint16)
        tp = np.concatenate(st['t']) if st['t'] else np.zeros(0, np.float32)
        order = np.lexsort((rg, tp))                   # firing order, as a lidar sends them: column by column
        out = {'xyz': xyz[order], 'int': it[order], 'ring': rg[order], 't': tp[order], 'lidarseg': None,
               'panoptic': None}
        if ch.range_bias:
            r = np.linalg.norm(out['xyz'], axis=1)
            out['xyz'] = (out['xyz'] * ((r + ch.range_bias) / np.maximum(r, 1e-6))[:, None]).astype(np.float32)
        if self.gt.get('lidar_labels') and L['tag'] in self.sem_lidar and self.rec.do_nus:
            tag = np.concatenate(st['tag'])[order] if st['tag'] else np.zeros(0, np.uint32)
            idx = np.concatenate(st['idx'])[order] if st['idx'] else np.zeros(0, np.uint32)
            stat = np.concatenate(st['static'])[order] if st['static'] else np.zeros(0, np.int32)
            out['lidarseg'], out['panoptic'] = self._point_labels(tag, idx, stat)
        return out

    def _lidar_slice(self, L, meas, st, M_actor, boxes, rel, phase_meas, M_prev=None, sem=None, static_boxes=()):
        bpd = L['blueprint']
        raw = np.frombuffer(meas.raw_data, np.float32).reshape(-1, 4)
        nch = int(bpd['channels'])
        counts = np.array([meas.get_point_count(ch) for ch in range(nch)], int)
        if counts.sum() != len(raw):
            raise RuntimeError(f'{L["tag"]}: the point counts per channel do not add up.')
        chan = np.repeat(np.arange(nch), counts)
        keep = np.asarray(L['keep'], int)
        ring = keep[chan]
        sel = ring >= 0
        P = raw[:, :3].astype(float)
        cols = int(L['columns']) * int(L['oversample'])
        hfov = float(bpd['horizontal_fov'])
        step = hfov / cols
        az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        g = np.round((az + hfov / 2.0) / step).astype(np.int64) % cols
        if int(L['oversample']) > 1:
            sel &= (g % int(L['oversample'])) == 0
        r = np.linalg.norm(P, axis=1)
        sel &= r >= float(L['range_min_m'])
        if rel == 1 and sel.any() and L['tag'] not in phase_meas:     # the first slice after the sync pulse
            phase_meas[L['tag']] = float(np.min(g[sel])) * step
        # into the planned sensor frame: mirror y, undo the mount's turn about z
        Rt = FR.rot_z(float(L['mount_turn_deg']))
        Q = FR.to_vantage(P) @ Rt.T
        if self.rig['output'].get('drop_self_hits', True):
            W_actor = FR.transform_matrix(np.asarray(L['carla']['location'], float) + self.O,
                                          (L['carla']['rotation']['pitch'], L['carla']['rotation']['yaw'],
                                           L['carla']['rotation']['roll']))
            Pa = P @ W_actor[:3, :3].T + W_actor[:3, 3]
            c, e = self.bb
            inside = np.all(np.abs(Pa - c) <= e + SELF_MARGIN_M, axis=1)
            sel &= ~inside
        tp = (g.astype(float) / cols) / float(L['rate_hz'])           # firing time from the sweep's start
        Qf = Q
        if M_prev is not None:                       # each point where the sensor was when it fired (see the doc)
            j = (rel - 1) % int(L['steps_per_rotation'])
            a = np.clip((tp - j * self.dt) / self.dt, 0.0, 1.0)
            Qf = FR.to_vantage(fired_at(P, self._sensor_world(M_prev, L), self._sensor_world(M_actor, L), a)) @ Rt.T
        st['pts'].append(Qf[sel].astype(np.float32))
        st['int'].append((255.0 * raw[sel, 3]).astype(np.float32))
        st['ring'].append(ring[sel].astype(np.uint16))
        st['t'].append(tp[sel].astype(np.float32))
        if sem is not None:
            tg, ix = self._semantic_match(L, raw, counts, sem)
            tg, ix = tg[sel], ix[sel]
            st['tag'].append(tg)
            st['idx'].append(ix)
            stat = np.zeros(len(tg), np.int32)
            cand = (ix == 0) & np.isin(tg, list(GT.VEHICLE_TAGS))
            if cand.any() and static_boxes:            # a map's parked vehicle (level mesh, no actor id): its box
                Ws = _mirror(self._sensor_world(M_actor, L))
                Rt4 = np.eye(4)
                Rt4[:3, :3] = Rt
                Pc = (self.G @ Ws @ np.linalg.inv(Rt4) @ np.c_[Q[sel][cand], np.ones(int(cand.sum()))].T).T[:, :3]
                hit = np.zeros(len(Pc), np.int32)
                for b in static_boxes:
                    if b.get('level_k') is None or np.hypot(*(b['centre'][:2] - Pc[0, :2])) > 150.0:
                        continue
                    m = (hit == 0) & _in_box(Pc, b, 0.15)
                    hit[m] = int(b['level_k']) + 1
                stat[cand] = hit
            st['static'].append(stat)
        if boxes is not None and sel.any():
            Ws = _mirror(self._sensor_world(M_actor, L))
            Rt4 = np.eye(4)
            Rt4[:3, :3] = Rt
            Pg = (self.G @ Ws @ np.linalg.inv(Rt4) @ np.c_[Q[sel], np.ones(int(sel.sum()))].T).T[:, :3]
            for b in boxes:
                n = int(_in_box(Pg, b).sum())
                if n:
                    st['counts'][b['id']] = st['counts'].get(b['id'], 0) + n

    def _radar_step(self, r, meas_list, Ws, v_rad_world, boxes, range_bias=0.0) -> dict:
        xs = []
        for zi, meas in enumerate(meas_list):
            for d in meas:
                xs.append((zi, d.depth, d.azimuth, d.altitude, d.velocity))
        if not xs:
            return {'P': np.zeros((0, 3)), 'v': np.zeros(0), 'counts': {}, 'u': np.zeros((0, 3)), 'vc': np.zeros(0)}
        A = np.array(xs, float)
        zi, dep, az, alt, vel = A[:, 0].astype(int), A[:, 1] + float(range_bias), A[:, 2], A[:, 3], A[:, 4]
        u_c = np.stack([np.cos(alt) * np.cos(az), np.cos(alt) * np.sin(az), np.sin(alt)], 1)   # CARLA axes
        u = FR.to_vantage(u_c)
        azv = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
        elv = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))
        zones = r['zones']
        ah = np.array([zones[k]['az_half_deg'] for k in zi])
        eh = np.array([zones[k]['el_half_deg'] for k in zi])
        rng = np.array([zones[k]['range'] for k in zi])
        ok = (np.abs(azv) <= ah + 1e-9) & (np.abs(elv) <= eh + 1e-9) & (dep <= rng) & (dep >= float(r['range_min_m']))
        u, dep, vel, u_c = u[ok], dep[ok], vel[ok], u_c[ok]
        P = u * dep[:, None]
        # CARLA's velocity is relative to the radar; with its own motion added back it is the target's radial speed
        u_world = u_c @ Ws[:3, :3].T
        vc = vel + u_world @ v_rad_world
        counts = {}
        if boxes is not None and len(P):
            Pw = (self.G @ _mirror(Ws) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
            for b in boxes:
                n = int(_in_box(Pw, b, 0.2).sum())
                if n:
                    counts[b['id']] = counts.get(b['id'], 0) + n
        return {'P': P, 'v': vel, 'vc': vc, 'u': u, 'counts': counts}

    @staticmethod
    def _merge_dets(steps) -> dict:
        P = np.concatenate([s['P'] for s in steps]) if steps else np.zeros((0, 3))
        u = np.concatenate([s['u'] for s in steps]) if steps else np.zeros((0, 3))
        v = np.concatenate([s['v'] for s in steps]) if steps else np.zeros(0)
        vc = np.concatenate([s['vc'] for s in steps]) if steps else np.zeros(0)
        counts = {}
        for s in steps:
            for k, n in s['counts'].items():
                counts[k] = counts.get(k, 0) + n
        n = len(P)
        return {'x': P[:, 0], 'y': P[:, 1], 'z': P[:, 2], 'v_r': v, 'rcs': np.zeros(n),
                'vx': v * u[:, 0], 'vy': v * u[:, 1], 'vx_comp': vc * u[:, 0], 'vy_comp': vc * u[:, 1],
                'dyn_prop': np.where(np.abs(vc) < 0.3, 1, 0).astype(np.int8), 'counts': counts}

    def _rate(self, hist, i) -> np.ndarray:
        """The vehicle's angular rate (Vantage body axes, rad/s) at step i: a central difference of its poses, a
        backward one at the newest step."""
        a, b, span = hist.get(i - 1), hist.get(i + 1), 2
        if b is None:
            a, b, span = hist.get(i - 1), hist.get(i), 1
        if a is None or b is None:
            return np.zeros(3)
        Ra, Rb = a[1][:3, :3], b[1][:3, :3]
        Rm = hist[i][1][:3, :3] if i in hist else Rb
        w_world = Ra @ FR.rotvec(Ra.T @ Rb) / (span * self.dt)
        return Rm.T @ w_world

    def _imu(self, x, pend, hist, ch, bias, rng):
        rel, meas, i = pend
        t = rel * self.dt
        k = ch.tick_index.get(rel)
        if k is not None and k in ch.dropped:
            return
        acc = FR.to_vantage([meas.accelerometer.x, meas.accelerometer.y, meas.accelerometer.z])
        R_m = FR.vantage_matrix(x['carla']['rotation']['pitch'], x['carla']['rotation']['yaw'],
                                x['carla']['rotation']['roll'])
        w = R_m.T @ self._rate(hist, i) + bias + rng.normal(0.0, x['noise']['gyro_sigma'], 3)
        R_or = None
        att = head = 0.0
        if int(x.get('antennas', 0)) > 0 and i in hist:
            att = math.radians(max(float(x.get('attitude_sigma_deg', 0.0)), 0.01))
            gn = self.rig['gnss']
            base = float(np.linalg.norm(np.subtract([gn[0]['pose_vehicle'][k] for k in 'xyz'],
                                                    [gn[1]['pose_vehicle'][k] for k in 'xyz']))) if len(gn) >= 2 \
                else 0.0
            hs = float(x.get('heading_sigma_deg', 0.0)) * float(x.get('heading_baseline_m', 2.0)) / base \
                if base > 0 and float(x.get('heading_sigma_deg', 0.0)) > 0 and int(x['antennas']) >= 2 else 0.5
            head = math.radians(hs)
            from_noise = FR.rot_z(math.degrees(rng.normal(0, head)))
            Rg = hist[i][1][:3, :3]
            tilt = _rot_xy(rng.normal(0, att), rng.normal(0, att))
            R_or = from_noise @ Rg @ tilt @ R_m
        if k is not None:
            acc, w, R_or = self._hold_or_keep(('imu', x['tag']), ch, k, (acc, w, R_or))
        self.rec.imu(ch, t + ch.offset_s, acc, w, R_or, att, head, x['noise'])

    # ------------------------------------------------------------------ the end
    def _map_png(self, world):
        """The drivable area (the map's lanes, World Map.generate_waypoints) at 0.1 m per pixel, its bottom-left
        pixel corner at the global origin; None when the map gives no waypoints."""
        import cv2
        try:
            wps = world.get_map().generate_waypoints(2.0)
        except Exception:                              # noqa: BLE001
            return None
        if not wps:
            return None
        pts, widths, yaws = [], [], []
        for w in wps:
            tr = w.transform
            pts.append([tr.location.x, tr.location.y])
            widths.append(float(getattr(w, 'lane_width', 3.5)))
            yaws.append(-math.radians(tr.rotation.yaw))
        P = np.array(pts, float)
        P[:, 1] *= -1.0
        P += self.offset[:2]
        hi = np.max(P, axis=0) + 20.0
        Wpx = int(min(math.ceil(max(hi[0], 1.0) / 0.1), MAP_MAX_PX))
        Hpx = int(min(math.ceil(max(hi[1], 1.0) / 0.1), MAP_MAX_PX))
        img = np.zeros((Hpx, Wpx), np.uint8)
        for (x, y), wd, yw in zip(P, widths, yaws):
            if x < -5 or y < -5 or x > Wpx * 0.1 + 5 or y > Hpx * 0.1 + 5:
                continue
            c, s = math.cos(yw), math.sin(yw)
            corners = np.array([[x + c * dx - s * dy, y + s * dx + c * dy] for dx, dy in
                                ((-1.3, -wd / 2), (1.3, -wd / 2), (1.3, wd / 2), (-1.3, wd / 2))])
            px = np.c_[corners[:, 0] / 0.1, Hpx - corners[:, 1] / 0.1]
            cv2.fillConvexPoly(img, np.round(px * 4).astype(np.int32), 255, lineType=cv2.LINE_8, shift=2)
        ok, buf = cv2.imencode('.png', img, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
        if Wpx >= MAP_MAX_PX or Hpx >= MAP_MAX_PX:
            self._note(f'The map mask is cut at {MAP_MAX_PX * 0.1:.0f} m from the global origin.')
        return buf.tobytes() if ok else None

    def _finish(self, ann_rows, instances, perf, cam_frames, phase_meas, t_wall, t_rec0):
        self._alive('finish')                         # (no server calls here: the watchdog waits)
        rec = self.rec
        inst_rows = []
        for inst, (cat, idx) in instances.items():
            for a, b in zip(idx[:-1], idx[1:]):
                ann_rows[a]['next'] = ann_rows[b]['token']
                ann_rows[b]['prev'] = ann_rows[a]['token']
            inst_rows.append({'token': inst, 'category_token': token('vantage', 'category', cat),
                              'nbr_annotations': len(idx), 'first_annotation_token': ann_rows[idx[0]]['token'],
                              'last_annotation_token': ann_rows[idx[-1]]['token']})
        self.progress(0.96, 'Writing the tables')
        bag_res = rec.close_bag()
        map_png = self._map_png(self.world) if rec.do_nus else None
        if rec.do_nus and map_png is None:
            import cv2
            ok, buf = cv2.imencode('.png', np.zeros((16, 16), np.uint8))
            map_png = buf.tobytes()
            self._note('The map gave no waypoints: an empty map mask.')
        rig = self.rig
        sim_s = float(self.a.duration)
        wall = time.perf_counter() - t_wall
        rec_wall = time.perf_counter() - t_rec0 if t_rec0 is not None else wall
        lid_rep = []
        for L in rig['lidars']:
            ph = phase_meas.get(L['tag'])
            lid_rep.append({'tag': L['tag'], 'carla_channels': L['blueprint']['channels'], 'rings': L['rings'],
                            'azimuth_step_deg': L['azimuth_step_deg'], 'oversample': L['oversample'],
                            'first_azimuth_of_rotation_deg': ph,
                            'note': 'the first kept laser of a rotation, in CARLA\'s angle from its start (0 = on '
                                    'the grid)'})
        scene = {'town': self.report.get('town'), 'carla_version': self.report.get('server_version'),
                 'weather': self.report.get('weather', {}).get('preset') or self.report.get('weather', {}).get('vantage'),
                 'duration_s': sim_s, 'traffic': self.report.get('traffic'), 'seed': int(self.a.seed),
                 'vehicle': self.report.get('vehicle', {}).get('blueprint'), 'tick_hz': self.R,
                 'warmup_ticks': rig['simulation']['warmup_ticks'], 'keyframe_hz': self.P['keyframe_hz'],
                 'samples': len(self.P['samples']), 'global_offset_m': [float(v) for v in self.offset],
                 'ego_origin_in_actor_m': self.report.get('vehicle', {}).get('ego_origin_in_actor_m')}
        lab = {}
        for tag, st in getattr(self, 'sem_lidar', {}).items():
            lab[tag] = {'slices': st['slices'], 'points': st['points'],
                        'matched_in_order_share': round(1.0 - st['fallback_slices'] / max(st['slices'], 1), 6),
                        'fallback_slices': st['fallback_slices'], 'count_mismatch_points': st['count_mismatch'],
                        'max_direction_error_deg': st['max_dir_err_deg'],
                        'range_rms_diff_m': round(math.sqrt(st['range_diff_sq'] / st['range_diff_n']), 5)
                        if st['range_diff_n'] else None,
                        'note': 'the ray-cast lidar against the semantic lidar, same rays: the range differs by the '
                                'ray-cast lidar\'s noise only'}
        parts = {}
        for name, cnt in self.part_tags.items():
            tot = int(cnt.sum())
            parts[name] = {'pixels': tot, 'carla_tags': {GT.CLASS_NAMES[k]: round(int(v) / max(tot, 1), 5)
                                                         for k, v in enumerate(cnt) if v},
                           'labelled_before': round(int(cnt[GT.CLASS_ID[name]]) / max(tot, 1), 5),
                           'labelled_after': 1.0,
                           'note': f'pixels of the {name.replace("_", " ")}s\' boxes (a light\'s heads: its '
                                   'get_light_boxes; a sign: its level box) and the light\'s own pixels next to them: '
                                   'the share CARLA had tagged ' + name + ', and after (all of them)'}
        gtr = {'settings': dict(self.gt), 'camera_kinds': list(self.gt_kinds), 'seconds': round(self._gt_seconds, 2),
               'lidar_labels': lab, 'lights_and_signs': parts, 'index': GT.INDEX if (self.gt_kinds or lab) else None}
        scen = self.scenario.report() if self.scenario is not None else \
            {'name': 'actors' if self.mode == 'actors' else self.mode, 'params': dict(self.scen['params']),
             'start': self.report.get('start'), 'actors': [], 'events': []}
        self.report.update({
            'faults_injected': self.faults_injected, 'scenario': scen, 'ground_truth': gtr,
            'actors': self.scene_actors})
        if getattr(self, 'cosim', None) is not None:   # SUMO drove the traffic: its block (only then)
            tr = self.cosim.report()
            self.report['traffic_source'] = tr
            self.report['traffic'] = tr['vehicles_spawned']
            scene['traffic'] = tr['vehicles_spawned']
        self.report.update({
            'status': 'ok', 'scene': scene, 'cameras': cam_frames, 'lidars': lid_rep,
            'performance': {'wall_s': round(wall, 2), 'recording_wall_s': round(rec_wall, 2),
                            'simulated_s': sim_s, 'steps': self.P['ticks'],
                            'steps_per_wall_s': round(self.P['ticks'] / max(rec_wall, 1e-6), 2),
                            'realtime_factor': round(sim_s / max(rec_wall, 1e-6), 4),
                            **{k: round(v, 2) for k, v in perf.items()}},
            'notes': self.notes + list(rig.get('notes', []))})
        rec.notes = list(self.notes)
        doc = rec.finish(ann_rows, inst_rows, map_png, scene, self.report, bag_res)
        self.report['counts'] = doc['counts']
        self.report['bytes'] = doc['bytes']
        self.report['channels'] = doc['channels']
        self.report['recorded_utc'] = {'start': getattr(self, 'started_utc', None), 'end': _utc_now()}
        _write_json(os.path.join(self.out_dir, 'run.json'), self.report)
        self.progress(1.0, 'Done')
