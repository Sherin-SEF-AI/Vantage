"""Ground truth and annotations of a CARLA run (split out of carla_bridge.py in round 18).

The part of Bridge that says what is where: the ground-truth request per camera (_gt_spec), a frame's semantic,
instance and range images (_camera_gt), the lidar points' labels from the semantic lidar (_point_labels,
_semantic_match), every actor's box, the map's parked vehicles, traffic lights and signs (_level_boxes,
_static_boxes), and the keyframe annotations with their visibility from camera rays. Formats are
vantage.core.groundtruth's; this module only gathers from CARLA.
"""
from __future__ import annotations

import math

import numpy as np

from ..core import groundtruth as GT
from . import frames as FR
from .record import token
from .carla_base import VIS_TOL_M, _box_points, _kb_project, _loc, _m, _mirror, _png, _rot_x, _rot_y, pose_matrix


class BridgeTruth:
    """Bridge's ground truth (see the module docstring); state lives on Bridge."""

    def _gt_spec(self) -> dict:
        """What the Recorder writes for the ground truth, with the notes index.json carries."""
        cams = bool(self.gt_kinds) and bool(self.rig['cameras']) and not self.a.no_cameras
        lid = bool(self.gt.get('lidar_labels')) and bool(self.rig['lidars'])
        notes = []
        if cams:
            notes.append('Camera labels from CARLA\'s ' + ' and '.join(k.replace('_', ' ') + ' camera' for k in
                                                                       self.gt_kinds) +
                         ' beside every pinhole view (same size, field, pose and step), read at the nearest view pixel '
                         'through the camera\'s remap (never interpolated or feathered: where faces are feathered, the '
                         'face with the higher weight).')
            if 'instance_segmentation' in self.gt_kinds:
                notes.append('The instance camera\'s red channel is the semantic tag (the same as the semantic '
                             'camera\'s at every pixel, measured on 0.9.16), green + 256 × blue the CARLA actor id; an '
                             'object is an actor the bridge spawned (by that id) or a map object (a parked vehicle, a '
                             'traffic light, a sign) whose level box holds at least half of its pixels\' 3D points.')
            if not self.gt.get('instance'):
                notes.append('No instance camera: no objects and no ego class (the ego\'s pixels are car).')
        if lid:
            notes.append('Lidar labels from a semantic lidar beside every lidar (same channels, azimuths, rate and '
                         'steps): the same rays in the same order, checked every step (points per channel and every '
                         'direction within 0.01°), else matched by azimuth and counted (run.json '
                         'ground_truth.lidar_labels); kept and ordered exactly as the recorded points.')
        if any(f['kind'] == 'freeze' for f in self.faults):
            notes.append('A frozen camera frame (frame.frozen) repeats an earlier image; its labels are the true scene '
                         'at its time.')
        return {'enabled': cams or lid, 'camera': cams, 'lidar': lid, 'notes': notes}

    def _camera_gt(self, c, views, gtb) -> dict:
        """The label images of a camera frame (core.groundtruth.CameraGT: nearest view pixel, range along each output
        pixel's ray) and its objects (tight boxes from the instance mask, full boxes and truncation from the 3D boxes
        through the lens, occlusion from the range image), from the camera's actual mount."""
        cg = self.cam_gt[c['tag']]
        at = c['atlas']
        ah, aw = int(at['height']), int(at['width'])
        packs, atl = {}, {}                            # kind -> the views' pixels as packed uint32, stacked as the atlas
        for kind in self.gt_kinds:
            a32 = np.zeros((ah, aw), np.uint32)
            for vi, v in enumerate(c['views']):
                y0 = int(at['offsets'][vi])
                img = views[(vi, kind)]
                a32[y0:y0 + int(img.height), :int(img.width)] = GT.packed(img.raw_data, img.width, img.height)
            atl[kind] = a32
            packs[kind] = cg.gather(a32)               # decoded only where an output pixel reads
        raw, tags = None, None
        if 'instance_segmentation' in packs:
            tags, raw = GT.unpack_instance(packs['instance_segmentation'])
        elif 'semantic_segmentation' in packs:
            tags = GT.unpack_instance(packs['semantic_segmentation'])[0]
        sem = GT.CLASS_OF_TAG[tags] if tags is not None else None
        h, w = cg.h, cg.w
        rng = None
        if 'depth' in atl:                             # (the instance camera tells one surface from another)
            seg = atl.get('instance_segmentation', atl.get('semantic_segmentation'))
            rng = cg.range_from_packed(atl['depth'], seg)
        pa = self.pose_actual(c)
        pose = {'R': pose_matrix(pa), 'pos': np.array([pa['x'], pa['y'], pa['z']], float)}
        objs, coco = [], []
        inst_png = None
        if raw is not None:
            gtb = gtb or {'known': {}, 'level': [], 'parts': []}
            found, sem = GT.objects_in_frame(sem, raw, rng, cg.rays, pose, c['lens'], gtb['known'], gtb['level'],
                                             int(self.ego.id), self.assoc[c['tag']], parts=gtb.get('parts', ()))
            inst = np.zeros((h, w), np.uint16)
            for f in found:
                inst.ravel()[f['pix']] = f['obj']['reg']
            for f in found:                            # what CARLA had tagged the lights' and signs' pixels
                if f.get('raw_tags') is not None:
                    name = GT.CLASS_NAMES[int(f['obj']['part_class'])]
                    with self._lock:
                        acc = self.part_tags.setdefault(name, np.zeros(GT.EGO_CLASS + 1, np.int64))
                        acc += f['raw_tags']
            for f in sorted(found, key=lambda f: f['obj']['reg']):
                o = f['obj']
                geo = GT.object_geometry(o, pose, c['lens'], w, h, cg.rays, rng, pix=f['pix'])
                Rb = np.asarray(o['R'], float)
                aid = o.get('actor_id')
                if aid is None and 'part_class' not in o:  # a map object that is an actor too (its instance id)
                    rids = [r for r in f['raw_ids'] if r in self.world_actor_ids]
                    aid = rids[0] if rids else None
                objs.append({'id': int(o['reg']), 'actor_id': aid, 'instance_token': o.get('instance_token'),
                             'category': o['category'], 'class': GT.CLASS_NAMES.get(f['class'], 'unlabelled'),
                             'bbox': f['bbox'], 'pixels': f['pixels'], **geo,
                             'box3d': {'center': [round(float(x), 4) for x in o['center']],
                                       'size': [round(float(x), 4) for x in o['size']],
                                       'yaw_deg': round(math.degrees(math.atan2(Rb[1, 0], Rb[0, 0])), 4)}})
                coco.append(GT.rle_of_pixels(f['pix'], h, w))
            inst_png = _png(inst)
        rng_png = _png(GT.range_png(rng)) if (rng is not None and self.gt.get('range')) else None
        sem_png = _png(sem.astype(np.uint8)) if sem is not None and (self.gt.get('semantic') or
                                                                     self.gt.get('instance')) else None
        return {'semantic': sem_png, 'instance': inst_png, 'range': rng_png, 'objects': objs, 'coco': coco,
                'width': w, 'height': h}

    def _point_labels(self, tag, idx, stat) -> tuple[np.ndarray, np.ndarray]:
        """(nuScenes-lidarseg index uint8, nuScenes-panoptic uint16) per point: an actor the bridge spawned gives its
        own category (a rider its two-wheeler's), the ego vehicle.ego, the rest its tag's category; things get their
        instance (a spawned actor's index, a map's parked vehicle 500 + its index), stuff instance 0."""
        tag = np.asarray(tag, np.int64)
        idx = np.asarray(idx, np.int64)
        lab = GT.NUSC_OF_TAG[np.clip(tag, 0, 255)].astype(np.int64)
        inst = np.zeros(len(tag), np.int64)
        thing_tag = np.isin(tag, list(GT.THING_TAGS))
        for aid in np.unique(idx[thing_tag & (idx > 0)]).tolist():
            cat = self.actor_cat.get(int(aid))
            if cat is None or cat not in GT.NUSC_INDEX:
                continue
            m = thing_tag & (idx == aid)
            lab[m] = GT.NUSC_INDEX[cat]
            k = self.spawn_index.get(int(aid), 0)
            inst[m] = k if 0 < k < 500 else 0
        m = (stat > 0) & (idx == 0) & thing_tag
        inst[m] = np.where(stat[m] - 1 < 499, 500 + stat[m] - 1, 0)
        ego = idx == int(self.ego.id)
        lab[ego] = GT.NUSC_INDEX['vehicle.ego']
        inst[ego] = 0
        inst[~np.isin(lab, list(GT.THING_INDICES))] = 0
        return lab.astype(np.uint8), (lab * GT.PANOPTIC_DIV + inst).astype(np.uint16)

    def _semantic_match(self, L, raw, counts, sem) -> tuple[np.ndarray, np.ndarray]:
        """(tag, object id) per point of a ray-cast lidar slice from the semantic lidar's slice: the same rays in the
        same order (checked: the same points per channel, every direction within 0.01°); else matched per channel by
        azimuth (each point takes the semantic point nearest in azimuth, within half a step) and counted."""
        S = GT.semantic_lidar(sem.raw_data)
        nch = len(counts)
        sc = np.array([sem.get_point_count(ch) for ch in range(nch)], int)
        stats = self.sem_lidar[L['tag']]
        stats['slices'] += 1
        stats['points'] += int(len(raw))
        P = raw[:, :3].astype(float)
        Q = np.c_[S['x'], S['y'], S['z']].astype(float) if len(S) else np.zeros((0, 3))
        if np.array_equal(sc, counts) and len(Q) == len(P):
            rp, rq = np.linalg.norm(P, axis=1), np.linalg.norm(Q, axis=1)
            cosang = np.sum(P * Q, axis=1) / np.maximum(rp * rq, 1e-9)
            err = float(np.degrees(np.arccos(np.clip(cosang.min(), -1.0, 1.0)))) if len(P) else 0.0
            if err <= 0.01:
                stats['max_dir_err_deg'] = max(stats['max_dir_err_deg'], err)
                stats['range_diff_sq'] += float(np.sum((rp - rq) ** 2))
                stats['range_diff_n'] += int(len(P))
                return S['tag'].astype(np.uint32), S['idx'].astype(np.uint32)
        stats['fallback_slices'] += 1
        stats['count_mismatch'] += int(abs(int(sc.sum()) - int(counts.sum())))
        tag = np.zeros(len(P), np.uint32)
        idx = np.zeros(len(P), np.uint32)
        cols = int(L['columns']) * int(L['oversample'])
        half = float(L['blueprint']['horizontal_fov']) / cols / 2.0
        a0 = np.r_[0, np.cumsum(counts)]
        b0 = np.r_[0, np.cumsum(sc)]
        for ch in range(nch):
            p_ = P[a0[ch]:a0[ch + 1]]
            q_ = Q[b0[ch]:b0[ch + 1]]
            if not len(p_) or not len(q_):
                continue
            ap = np.degrees(np.arctan2(p_[:, 1], p_[:, 0]))
            aq = np.degrees(np.arctan2(q_[:, 1], q_[:, 0]))
            o = np.argsort(aq)
            j = np.clip(np.searchsorted(aq[o], ap), 1, len(o) - 1) if len(o) > 1 else np.zeros(len(ap), int)
            cand = np.stack([o[np.maximum(j - 1, 0)], o[np.minimum(j, len(o) - 1)]], 1)
            d = np.abs(((aq[cand] - ap[:, None]) + 180.0) % 360.0 - 180.0)
            best = cand[np.arange(len(ap)), np.argmin(d, 1)]
            ok = np.min(d, 1) <= half
            sl = slice(a0[ch], a0[ch + 1])
            tag[sl] = np.where(ok, S['tag'][b0[ch]:b0[ch + 1]][best], 0)
            idx[sl] = np.where(ok, S['idx'][b0[ch]:b0[ch + 1]][best], 0)
        return tag, idx

    # ------------------------------------------------------------------ ground truth
    def _category(self, a) -> str:
        return self.actor_cat.get(int(a.id)) or GT.category_of(a.type_id, getattr(a, 'attributes', {}) or {})

    def _boxes(self, snap, T_ego, rng=None) -> list:
        """Every other actor the bridge spawned (vehicles, walkers, props) within the annotation range (or rng m):
        global centre, rotation, size, velocity."""
        out = []
        rng = float(rng if rng is not None else self.rig['output'].get('gt_range_m', 60.0))
        ex = T_ego[:3, 3]
        for a in self.actors:
            if a is self.ego or not a.type_id.startswith(('vehicle.', 'walker.', 'static.prop.')):
                continue
            s = snap.find(a.id)
            if s is None:
                continue
            M = _mirror(_m(s.get_transform()))
            bb = self._box_of(a)
            c_loc = FR.to_vantage([bb.location.x, bb.location.y, bb.location.z])
            Mg = self.G @ M
            centre = Mg[:3, :3] @ c_loc + Mg[:3, 3]
            if math.hypot(centre[0] - ex[0], centre[1] - ex[1]) > rng:
                continue
            Rg = Mg[:3, :3]
            vel = s.get_velocity()
            sid = getattr(self, 'sumo_ids', {}).get(int(a.id))
            # a SUMO vehicle carries SUMO's velocity in CARLA (sumo_cosim._place); should CARLA report none, SUMO's
            if sid is not None and math.hypot(vel.x, vel.y) < 1e-6:
                vv = self.cosim.velocity(a.id, s.get_transform().rotation.yaw) if self.cosim is not None else None
                v = FR.to_vantage(vv) if vv is not None else FR.to_vantage([vel.x, vel.y, vel.z])
            else:
                v = FR.to_vantage([vel.x, vel.y, vel.z])
            out.append({'id': int(self.gt_id.get(a.id, 100_000 + a.id)), 'actor_id': int(a.id),
                        'category': self._category(a), 'name': a.type_id, 'centre': centre,
                        'R': Rg, 'yaw': math.atan2(Rg[1, 0], Rg[0, 0]),
                        'size_lwh': [2 * bb.extent.x, 2 * bb.extent.y, 2 * bb.extent.z], 'velocity': v,
                        'moving': float(np.hypot(v[0], v[1])) > 0.3, 'static': False})
            if sid is not None:
                out[-1]['sumo_id'] = sid
        return out

    def _box_of(self, a):
        """An actor's bounding box in its own frame: CARLA's, except a static prop's, which 0.9.16 gives in the world's
        axes (a sign turned 90° reports its length and width swapped: measured): the one read when it stood
        unturned."""
        return self.local_bb.get(int(a.id)) or a.bounding_box

    # (label, nuScenes category, length range m, annotated in nuScenes): the map's level boxes the bridge reads
    LEVEL_LABELS = (('Car', 'vehicle.car', (2.5, 7.0), True), ('Truck', 'vehicle.truck', (3.5, 20.0), True),
                    ('Bus', 'vehicle.bus.rigid', (6.0, 20.0), True), ('Motorcycle', 'vehicle.motorcycle', (1.2, 3.2), True),
                    ('Bicycle', 'vehicle.bicycle', (1.0, 2.6), True), ('TrafficLight', 'static.manmade', (0.05, 8.0), False),
                    ('TrafficSigns', 'static.manmade', (0.05, 8.0), False))

    def _level_boxes(self, world) -> list:
        """The map's own objects (level geometry, not actors) from World.get_level_bbs, in CARLA's world: parked
        vehicles (annotated as vehicle.parked), traffic lights and signs (camera ground-truth objects only). Read
        before the run spawns any vehicle (the call lists the vehicles' boxes too); boxes of a vehicle's size only."""
        COL = getattr(self.carla, 'CityObjectLabel', None)
        if COL is None or not hasattr(world, 'get_level_bbs'):
            return []
        owner = {}                                     # a light head's box centre -> its traffic light's actor id
        try:
            for a in world.get_actors().filter('traffic.traffic_light'):
                for b in (a.get_light_boxes() if hasattr(a, 'get_light_boxes') else []):
                    owner[tuple(np.round([b.location.x, b.location.y, b.location.z], 2))] = int(a.id)
        except Exception:                              # noqa: BLE001 (a client that cannot list the lights' boxes:
            pass                                       # the lamps are then written without their light's actor id)
        out = []
        for label, cat, (lo, hi), annotated in self.LEVEL_LABELS:
            lab = getattr(COL, label, None)
            if lab is None:
                continue
            try:
                bbs = list(world.get_level_bbs(lab))
            except Exception:                          # noqa: BLE001
                self._note(f'Map objects ({label}) not annotated: World.get_level_bbs failed.')
                continue
            for b in bbs:
                L, W, H = 2 * b.extent.x, 2 * b.extent.y, 2 * b.extent.z
                if annotated and not (lo <= L <= hi and 0.3 <= W <= 4.0 and 0.5 <= H <= 5.0):
                    continue
                if not annotated and not (max(L, W, H) <= hi):
                    continue
                out.append({'label': label, 'category': cat, 'annotated': annotated,
                            'loc': [b.location.x, b.location.y, b.location.z],
                            'rot': (b.rotation.pitch, b.rotation.yaw, b.rotation.roll), 'size': [L, W, H],
                            'actor_id': owner.get(tuple(np.round([b.location.x, b.location.y, b.location.z], 2)))
                            if label == 'TrafficLight' else None})
        heads = sum(1 for e in out if e['label'] == 'TrafficLight')
        if heads:
            self._note(f'{heads} traffic-light heads (each light\'s TrafficLight.get_light_boxes, '
                       f'{sum(1 for e in out if e["actor_id"] is not None)} matched to their light) and '
                       f'{sum(1 for e in out if e["label"] == "TrafficSigns")} signs of the map are camera ground-truth '
                       'objects of their own: each takes the static pixels whose 3D point lies inside its box.')
        return out

    def _static_boxes(self, world) -> list:
        """The map's level boxes in the global frame: the vehicles as ground-truth boxes (vehicle.parked, ids 1 000 000 +
        their index), and every box (lights and signs too) for the cameras' ground truth (self._level_global)."""
        out = []
        self._level_global = []
        for k, e in enumerate(getattr(self, '_level', [])):
            Rr = FR.vantage_matrix(*e['rot'])
            centre = FR.to_vantage(e['loc']) + self.offset
            b = {'id': 1_000_000 + k, 'category': e['category'], 'name': f'parked {e["label"].lower()} (map)',
                 'centre': centre, 'R': Rr, 'yaw': math.atan2(Rr[1, 0], Rr[0, 0]), 'size_lwh': list(e['size']),
                 'velocity': np.zeros(3), 'moving': False, 'static': True, 'level_k': k, 'label': e['label'],
                 'actor_id': e.get('actor_id')}
            self._level_global.append(b)
            if e['annotated']:
                out.append(b)
        if out:
            self._note(f'{len(out)} parked vehicles of the map (its level boxes) annotated as vehicle.parked.')
        return out

    def _gt_boxes(self, snap, T_ego) -> dict:
        """The objects a camera's ground truth can name, in the vehicle frame at this step: {'known': {CARLA actor id:
        object} (the actors the bridge spawned), 'level': [object] (the map's level boxes within 100 m)}."""
        Ti = np.linalg.inv(T_ego)
        known = {}
        boxes = self._boxes(snap, T_ego, 250.0)        # every spawned actor a camera may see, not only near ones
        run_key = self.rec.run_key
        for b in boxes:
            aid = b['actor_id']
            known[aid] = {'key': ('actor', aid), 'actor_id': aid, 'reg': int(self.spawn_index.get(aid, 0)) or 999,
                          'category': b['category'], 'center': Ti[:3, :3] @ b['centre'] + Ti[:3, 3],
                          'R': Ti[:3, :3] @ b['R'], 'size': list(b['size_lwh']),
                          'instance_token': token('vantage', 'instance', run_key, b['id'])}
        level, parts = [], []
        ex = T_ego[:3, 3]
        for b in getattr(self, '_level_global', []):
            if math.hypot(b['centre'][0] - ex[0], b['centre'][1] - ex[1]) > 100.0:
                continue
            o = {'key': ('level', b['level_k']), 'level_label': b['label'], 'actor_id': b.get('actor_id'),
                 'reg': 1000 + int(b['level_k']), 'category': b['category'],
                 'center': Ti[:3, :3] @ b['centre'] + Ti[:3, 3], 'R': Ti[:3, :3] @ b['R'], 'size': list(b['size_lwh']),
                 'instance_token': None}
            if b['label'] in GT.PART_CLASS:            # a light's head, a sign: claims its pixels by its box
                o['part_class'] = GT.PART_CLASS[b['label']]
                parts.append(o)
            else:
                o['instance_token'] = token('vantage', 'instance', run_key, b['id'])
                level.append(o)
        return {'known': known, 'level': level, 'parts': parts}

    def _near(self, b, T_ego) -> bool:
        rng = float(self.rig['output'].get('gt_range_m', 60.0))
        return math.hypot(b['centre'][0] - T_ego[0, 3], b['centre'][1] - T_ego[1, 3]) <= rng

    def _annotate(self, si, t, boxes, T_ego, rows, instances, counts_l, counts_r):
        """sample_annotation rows of sample si (the moving actors' boxes and the parked cars near the ego)."""
        nl, nr = {}, {}
        for c in self.P['chans']:
            for k, i in c.keys.items():
                if i != si:
                    continue
                src = counts_l if c.kind == 'lidar' else counts_r if c.kind == 'radar' else None
                dst = nl if c.kind == 'lidar' else nr
                if src is None:
                    continue
                for oid, n in src.get((c.doc['tag'], k), {}).items():
                    dst[oid] = dst.get(oid, 0) + n
        run_key = self.rec.run_key
        us = self.rec.us(t)
        for b in boxes:
            vis = self._visibility(b, T_ego)
            L, W, H = b['size_lwh']
            tok = token('vantage', 'sample_annotation', run_key, b['id'], us)
            inst = token('vantage', 'instance', run_key, b['id'])
            cat = b['category']
            if cat.startswith(('vehicle.bicycle', 'vehicle.motorcycle')):
                attr = 'cycle.with_rider' if not b['static'] else 'cycle.without_rider'
            elif cat.startswith('human'):
                attr = 'pedestrian.moving' if b['moving'] else 'pedestrian.standing'
            elif not cat.startswith('vehicle.'):
                attr = None                            # movable objects carry no attribute in nuScenes
            elif b['static']:
                attr = 'vehicle.parked'
            else:
                attr = 'vehicle.moving' if b['moving'] else 'vehicle.stopped'
            if cat not in GT.NUSC_INDEX or cat.startswith(('static.', 'flat.')) or cat in ('noise', 'vehicle.ego'):
                continue                               # (a street sign the actors scene put there: no nuScenes box)
            rows.append({'token': tok, 'sample_token': self.rec.sample_tok[si], 'instance_token': inst,
                         'visibility_token': '1' if vis < 0.4 else '2' if vis < 0.6 else '3' if vis < 0.8 else '4',
                         'attribute_tokens': [token('vantage', 'attribute', attr)] if attr else [],
                         'translation': [round(float(q), 6) + 0.0 for q in b['centre']],
                         'size': [round(W, 4), round(L, 4), round(H, 4)],
                         'rotation': [round(math.cos(b['yaw'] / 2), 10), 0.0, 0.0, round(math.sin(b['yaw'] / 2), 10)],
                         'prev': '', 'next': '', 'num_lidar_pts': int(nl.get(b['id'], 0)),
                         'num_radar_pts': int(nr.get(b['id'], 0))})
            instances.setdefault(inst, (b['category'], []))[1].append(len(rows) - 1)

    def _visibility(self, b, T_ego) -> float:
        """Share of the box's face points facing the ego that a camera sees: in its image, and the first thing a ray
        from it meets (World.cast_ray) within VIS_TOL_M of the point."""
        L, W, H = b['size_lwh']
        P, N = _box_points(L, W, H)
        Pw = b['centre'] + P @ b['R'].T
        Nw = N @ b['R'].T
        ego_c = T_ego[:3, :3] @ np.array([1.2, 0.0, 1.0]) + T_ego[:3, 3]
        face = np.sum(Nw * (ego_c - Pw), axis=1) > 0
        if not face.any():
            return 0.0
        Pw, Nw = Pw[face], Nw[face]
        seen = np.zeros(len(Pw), bool)
        cams = [] if self.a.no_cameras else self.rig['cameras']
        for c in cams:
            pv = c['pose_vehicle']
            R_c = FR.rot_z(pv['yaw']) @ _rot_y(pv['pitch']) @ _rot_x(pv['roll'])
            pos_g = T_ego[:3, :3] @ np.array([pv['x'], pv['y'], pv['z']]) + T_ego[:3, 3]
            W2O = FR.BODY_TO_OPTICAL @ (T_ego[:3, :3] @ R_c).T
            Q = (Pw - pos_g) @ W2O.T
            im = c['image']
            u, v, th = _kb_project(np.array(im['K']), im['D'], im['distortion_model'], Q)
            ok = (u >= 0) & (u < im['width']) & (v >= 0) & (v < im['height']) & \
                (th <= math.radians(float(im['max_theta_deg']))) & np.isfinite(u) & ~seen
            for j in np.nonzero(ok)[0]:
                if self._clear(pos_g, Pw[j]):
                    seen[j] = True
        return float(seen.mean())

    def _clear(self, a_g, b_g) -> bool:
        if getattr(self, '_no_cast', False):
            return True
        w = self.world
        a_c = FR.to_vantage(a_g - self.offset)        # global -> CARLA world (mirror back)
        b_c = FR.to_vantage(b_g - self.offset)
        d = b_c - a_c
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return True
        start = a_c + d / dist * min(VIS_TOL_M, dist / 2)
        try:
            hits = w.cast_ray(_loc(self.carla, start), _loc(self.carla, b_c))
        except Exception:                              # noqa: BLE001 (a server without cast_ray)
            self._no_cast = True
            self._note('Visibility from the cameras\' fields only: World.cast_ray is not available.')
            return True
        if not hits:
            return True
        h = hits[0].location
        return float(np.linalg.norm(np.array([h.x, h.y, h.z]) - start)) >= dist - min(VIS_TOL_M, dist / 2) - VIS_TOL_M
