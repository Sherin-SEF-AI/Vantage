"""What drives and stands in the CARLA world during a run (split out of carla_bridge.py in round 18).

Scenario (the scripted scenes of SCENARIOS: the ego and its actors on a straight lane, their events), and the part
of Bridge that builds the scene: finding a straight lane and spawning the ego on it, placing an actors scene,
pedestrians on CARLA's walker AI, and SUMO traffic. carla_bridge re-exports Scenario and composes BridgeScene.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import frames as FR
from .carla_base import ROLE_PREFIX, ROLE_TARGET, ROLE_WALKER, _loc, _m, _mirror, _tf, _wrap180
from .carla_inputs import ACTOR_BLUEPRINTS, SCENARIOS


# =========================================================================== scenarios
class Scenario:
    """A built-in scenario (SCENARIOS), deterministic with the seed: its actors spawned at waypoints relative to the
    ego's start (a spawn point on a straight lane, chosen by the seed), driven by the traffic manager (a desired
    speed, no lane changes of its own, traffic lights ignored: a scenario plays out on its own) or directly (a brake,
    a forced lane change, a walker's control, a bicycle's constant velocity), and its events: what happened when
    (seconds from the start of the recording) and the distances then."""

    def __init__(self, bridge, world, lib, start, rng):
        self.b = bridge
        self.world, self.lib, self.start_info, self.rng = world, lib, start, rng
        self.carla = bridge.carla
        self.name = bridge.scen['name']
        self.p = dict(bridge.scen['params'])
        self.tm = bridge.tm
        self.tm_port = int(bridge.a.tm_port)
        self.events = []
        self.roles = {}
        self.info = {}
        self.done = set()
        self.meas = {}

    # ------------------------------------------------------------------ helpers
    def _event(self, t, what, **kw):
        self.done.add(what)
        self.events.append(dict({'t_s': round(float(t), 4), 'what': what},
                                **{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                   for k, v in kw.items()}))

    @staticmethod
    def _fwd(tr) -> np.ndarray:
        a = math.radians(tr.rotation.yaw)
        return np.array([math.cos(a), math.sin(a), 0.0])

    @staticmethod
    def _right(tr) -> np.ndarray:                     # CARLA's axes are left-handed: right of yaw 0 is +y
        a = math.radians(tr.rotation.yaw)
        return np.array([-math.sin(a), math.cos(a), 0.0])

    @staticmethod
    def _loc(x) -> np.ndarray:
        L = x.location if hasattr(x, 'location') else x
        return np.array([L.x, L.y, L.z], float)

    @staticmethod
    def _speed(snap_actor) -> float:
        v = snap_actor.get_velocity()
        return float(math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z))

    def _ahead(self, wp, d):
        if d < -1e-3:
            pv = wp.previous(-d)
            return pv[0] if pv else None
        if d < 1e-3:
            return wp
        nx = wp.next(d)
        return nx[0] if nx else None

    def _bp_id(self, kind):
        bid, why = self.b._actor_blueprint(self.lib, kind, self.rng)
        if bid is None:
            raise RuntimeError(f'The {self.name} scenario needs a {kind}: {why}.')
        return bid

    def _spawn(self, bid, loc, yaw, role, lift=0.3):
        carla = self.carla
        bp = self.lib.find(bid)
        if bp.has_attribute('role_name'):
            bp.set_attribute('role_name', ROLE_PREFIX + 'scenario_' + role)
        act = None
        for extra in (0.0, 0.4, 1.0):
            act = self.world.try_spawn_actor(bp, carla.Transform(
                carla.Location(x=float(loc[0]), y=float(loc[1]), z=float(loc[2]) + lift + extra),
                carla.Rotation(pitch=0.0, yaw=float(yaw), roll=0.0)))
            if act is not None:
                break
        if act is None:
            raise RuntimeError(f'The {self.name} scenario could not spawn its {role}: the place is taken.')
        self.b._own(act)
        self.roles[role] = act
        return act

    def _carriageway(self, wp) -> tuple[float, float]:
        """Lateral offsets (m, along the lane's right) of the outer edges of the road's driving lanes at wp, both
        directions: CARLA's right lane moves away from the road's centre, its left one towards it and across."""
        r = self._right(wp.transform)
        c0 = self._loc(wp.transform)
        spans = [(0.0, float(wp.lane_width))]
        seen = {wp.lane_id}
        for first in ('right', 'left'):
            cur, step = wp, first
            for _ in range(10):
                try:
                    nxt = cur.get_right_lane() if step == 'right' else cur.get_left_lane()
                except Exception:                      # noqa: BLE001
                    nxt = None
                if nxt is None or nxt.lane_id in seen or str(getattr(nxt, 'lane_type', '')).split('.')[-1] != 'Driving':
                    break
                if (nxt.lane_id > 0) != (cur.lane_id > 0):
                    step = 'right'                     # across the centre: away from it from now on
                seen.add(nxt.lane_id)
                spans.append((float((self._loc(nxt.transform) - c0) @ r), float(nxt.lane_width)))
                cur = nxt
        return min(o - w / 2 for o, w in spans), max(o + w / 2 for o, w in spans)

    def _drive(self, v, kmh):
        v.set_autopilot(True, self.tm_port)
        for fn, args in (('auto_lane_change', (v, False)), ('ignore_lights_percentage', (v, 100.0)),
                         ('ignore_signs_percentage', (v, 100.0)), ('set_desired_speed', (v, float(kmh)))):
            f = getattr(self.tm, fn, None)
            if f is not None:
                try:
                    f(*args)
                except Exception:                      # noqa: BLE001 (a traffic manager without the call or the
                    pass                               # actor: that setting is left at CARLA's own)

    # ------------------------------------------------------------------ the scenario
    def spawn(self):
        b = self.b
        wp0 = self.start_info['waypoint']
        if wp0 is None:
            raise RuntimeError(f'The {self.name} scenario needs the ego on a lane.')
        L_ego = 2.0 * float(b.ego.bounding_box.extent.x)
        if self.name == 'lead_vehicle_brake':
            bid = self._bp_id('car')
            wp = self._ahead(wp0, self.p['gap_m'] + L_ego / 2 + 2.3)
            if wp is None:
                raise RuntimeError('The lane ends before the lead vehicle\'s place.')
            lead = self._spawn(bid, self._loc(wp.transform), wp.transform.rotation.yaw, 'lead')
            d = self.p['gap_m'] + L_ego / 2 + float(lead.bounding_box.extent.x)    # its real length
            wp = self._ahead(wp0, d) or wp
            tr = wp.transform
            lead.set_transform(self.carla.Transform(self.carla.Location(x=tr.location.x, y=tr.location.y,
                                                                         z=tr.location.z + 0.3), tr.rotation))
            self.info['lead_start_m'] = round(d, 3)
        elif self.name == 'cut_in':
            adj = b._adjacent(wp0, self.p['side'], 60.0)
            if adj is None:
                raise RuntimeError('The ego\'s lane has no lane beside it in the same direction whose marking allows '
                                   'a lane change into it.')
            wpa, side = adj
            if side != self.p['side']:
                b._note(f'Cut-in: no lane on the {self.p["side"]}; the cutter comes from the {side}.')
            wpc = self._ahead(wpa, self.p['cutter_offset_m'])
            if wpc is None:
                raise RuntimeError('The next lane ends before the cutter\'s place.')
            self._spawn(self._bp_id('car'), self._loc(wpc.transform), wpc.transform.rotation.yaw, 'cutter')
            self.info.update(side=side, lane_width_m=float(wp0.lane_width))
        elif self.name in ('pedestrian_crossing', 'cyclist_crossing'):
            wpx = self._ahead(wp0, self.p['distance_m'])
            if wpx is None:
                raise RuntimeError('The lane ends before the crossing.')
            lo, hi = self._carriageway(wpx)
            side = self.p['side']
            r = self._right(wpx.transform)
            c0 = self._loc(wpx.transform)
            s0, s1 = (hi + 1.0, lo - 1.0) if side == 'right' else (lo - 1.0, hi + 1.0)
            d = r * (1.0 if s1 > s0 else -1.0)
            yaw = math.degrees(math.atan2(d[1], d[0]))
            if self.name == 'pedestrian_crossing':
                act = self._spawn(self._bp_id('child' if self.p['walker'] == 'child' else 'pedestrian'),
                                  c0 + r * s0, yaw, 'pedestrian', lift=1.0)
            else:
                act = self._spawn(self._bp_id('cyclist'), c0 + r * s0, yaw, 'cyclist')
                self.b._hold(act)
            self.info.update(origin=c0, right=r, dir=d, from_m=s0, to_m=s1, lane_width_m=float(wpx.lane_width),
                             road_m=[round(lo, 3), round(hi, 3)])
        self.report_start = {k: v for k, v in self.start_info.items() if k != 'waypoint'}

    def start(self):
        """After the first step: the vehicles on the autopilot at their speeds (the crossing actor waits)."""
        b = self.b
        p = self.p
        if self.name == 'lead_vehicle_brake':
            self._drive(b.ego, p['speed_kmh'])
            self._drive(self.roles['lead'], p['speed_kmh'])
        elif self.name == 'cut_in':
            self._drive(b.ego, p['speed_kmh'])
            self._drive(self.roles['cutter'], p['cutter_speed_kmh'])
        else:
            self._drive(b.ego, p['ego_speed_kmh'])
            for fn in ('ignore_walkers_percentage', 'ignore_vehicles_percentage'):
                f = getattr(self.tm, fn, None)
                if f is not None:
                    try:
                        f(b.ego, 0.0)
                    except Exception:                  # noqa: BLE001 (as above: a setting CARLA keeps its own of)
                        pass

    def step(self, rel, t, snap):
        """One simulation step (t seconds from the start of the recording; negative while the sensors warm up)."""
        b = self.b
        carla = self.carla
        es = snap.find(b.ego.id)
        if es is None:
            return
        tr_e = es.get_transform()
        pe, fe = self._loc(tr_e), self._fwd(tr_e)
        v_e = self._speed(es)
        L_ego = float(b.ego.bounding_box.extent.x)
        if self.name == 'lead_vehicle_brake':
            lead = self.roles['lead']
            ls = snap.find(lead.id)
            if ls is None:
                return
            gap = float((self._loc(ls.get_transform()) - pe) @ fe) - L_ego - float(lead.bounding_box.extent.x)
            if 'lead_brake' not in self.done and t >= self.p['brake_at_s']:
                lead.set_autopilot(False, self.tm_port)
                lead.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
                self._event(t, 'lead_brake', gap_m=gap, ego_speed_mps=v_e, lead_speed_mps=self._speed(ls))
            if 'lead_brake' in self.done:
                self.meas['min_gap_m'] = round(min(self.meas.get('min_gap_m', math.inf), gap), 4)
                if 'lead_stopped' not in self.done and self._speed(ls) < 0.1:
                    self._event(t, 'lead_stopped', gap_m=gap)
                if 'ego_stopped' not in self.done and v_e < 0.1:
                    self._event(t, 'ego_stopped', gap_m=gap)
        elif self.name == 'cut_in':
            cut = self.roles['cutter']
            cs = snap.find(cut.id)
            if cs is None:
                return
            pc = self._loc(cs.get_transform())
            wp_e = self.world.get_map().get_waypoint(tr_e.location)
            lat = float((pc - self._loc(wp_e.transform)) @ self._right(wp_e.transform)) if wp_e is not None else \
                float((pc - pe) @ self._right(tr_e))
            lon = float((pc - pe) @ fe)
            gap = lon - L_ego - float(cut.bounding_box.extent.x)
            if 'lane_change_ordered' not in self.done and t >= self.p['cut_at_s'] and gap >= self.p['cut_gap_m']:
                # (CARLA 0.9.16's traffic manager left forced lane changes undone on Town10HD, asked every step on a
                # lane whose marking allows them: the cutter is steered itself, then handed back)
                cut.set_autopilot(False, self.tm_port)
                self.info['target_lane'] = (wp_e.road_id, wp_e.lane_id) if wp_e is not None else None
                self._event(t, 'lane_change_ordered', longitudinal_m=lon, gap_m=gap, lateral_m=lat,
                            ego_speed_mps=v_e, cutter_speed_mps=self._speed(cs))
            if 'lane_change_ordered' in self.done and 'cut_in_complete' not in self.done:
                self._steer_cutter(cut, cs, t, lat)
            if 'lane_change_ordered' in self.done and 'cut_in' not in self.done and \
                    abs(lat) < 0.5 * self.info.get('lane_width_m', 3.5):
                self._event(t, 'cut_in', longitudinal_m=lon, gap_m=lon - L_ego - float(cut.bounding_box.extent.x),
                            ego_speed_mps=v_e, cutter_speed_mps=self._speed(cs))
            if 'cut_in' in self.done and lon > 0:
                self.meas['min_gap_m'] = round(min(self.meas.get('min_gap_m', math.inf),
                                                   lon - L_ego - float(cut.bounding_box.extent.x)), 4)
        else:
            role = 'pedestrian' if self.name == 'pedestrian_crossing' else 'cyclist'
            act = self.roles[role]
            sa = snap.find(act.id)
            if sa is None:
                return
            pa = self._loc(sa.get_transform())
            s_lat = float((pa - self.info['origin']) @ self.info['right'])
            dist = float(np.linalg.norm((pa - pe)[:2]))
            if 'start' not in self.done and t >= self.p['start_at_s']:
                d = self.info['dir']
                if role == 'pedestrian':
                    act.apply_control(carla.WalkerControl(direction=carla.Vector3D(x=float(d[0]), y=float(d[1]), z=0.0),
                                                          speed=float(self.p['walk_speed_mps'])))
                else:
                    act.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, hand_brake=False))
                    act.enable_constant_velocity(carla.Vector3D(x=float(self.p['ride_speed_mps']), y=0.0, z=0.0))
                self._event(t, 'start', distance_m=dist, ego_speed_mps=v_e)
            if 'start' in self.done and 'done' not in self.done:
                half = 0.5 * self.info['lane_width_m']
                if 'enters_ego_lane' not in self.done and abs(s_lat) < half:
                    self._event(t, 'enters_ego_lane', distance_m=dist, ego_speed_mps=v_e)
                if 'enters_ego_lane' in self.done and 'leaves_ego_lane' not in self.done and abs(s_lat) >= half:
                    self._event(t, 'leaves_ego_lane', distance_m=dist, ego_speed_mps=v_e)
                if (s_lat - self.info['to_m']) * np.sign(self.info['to_m'] - self.info['from_m']) >= 0:
                    if role == 'pedestrian':
                        act.apply_control(carla.WalkerControl(speed=0.0))
                    else:
                        act.disable_constant_velocity()
                        b._hold(act)
                    self._event(t, 'done', distance_m=dist)
                if 'ego_stopped' not in self.done and v_e < 0.1 and float((pa - pe) @ fe) > 0:
                    self._event(t, 'ego_stopped', distance_m=dist)
                self.meas['min_distance_m'] = round(min(self.meas.get('min_distance_m', math.inf), dist), 4)

    def _steer_cutter(self, cut, cs, t, lat):
        """One step of the cutter's lane change: pure pursuit of a point 6–15 m ahead on the lane beside it towards the
        ego until it is in the ego's lane, then on its own lane (the front wheels' steering limit from its physics), its
        speed held at the scenario's; back on the autopilot once it has run within 0.3 m of its lane's centre and 3° of
        its heading for half a second, or after 8 s."""
        carla = self.carla
        m = self.world.get_map()
        tr = cs.get_transform()
        p = self._loc(tr)
        wp = m.get_waypoint(tr.location)
        if wp is None:
            return
        own = wp                                       # the lane it is in (the road's segments change ids: by lane)
        if 'cut_in' not in self.done:                  # until it is in: the lane beside it, towards the ego
            go_right = self.info.get('side') == 'left'
            try:
                w2 = wp.get_right_lane() if go_right else wp.get_left_lane()
            except Exception:                          # noqa: BLE001
                w2 = None
            wp = w2 if w2 is not None and (w2.lane_id > 0) == (wp.lane_id > 0) else wp
        v = self._speed(cs)
        ld = min(max(0.6 * v + 4.0, 6.0), 15.0)
        nx = wp.next(ld)
        if not nx:
            return
        q = self._loc(nx[0].transform) - p
        h = self._fwd(tr)
        alpha = math.atan2(h[0] * q[1] - h[1] * q[0], h[0] * q[0] + h[1] * q[1])   # CARLA's axes: + to the right
        if 'max_steer' not in self.info:
            try:                                       # wheels front left, front right, rear left, rear right (cm)
                wh = cut.get_physics_control().wheels
                self.info['max_steer'] = math.radians(float(max(w.max_steer_angle for w in wh)))
                pts = np.array([[w.position.x, w.position.y] for w in wh], float) / 100.0
                self.info['wheelbase'] = float(np.linalg.norm(pts[:2].mean(0) - pts[2:4].mean(0)))
            except Exception:                          # noqa: BLE001
                self.info['max_steer'], self.info['wheelbase'] = math.radians(70.0), 2.7
        delta = math.atan(2.0 * self.info['wheelbase'] * math.sin(alpha) / ld)
        e = self.p['cutter_speed_kmh'] / 3.6 - v
        cut.apply_control(carla.VehicleControl(throttle=float(min(max(0.2 + 0.3 * e, 0.0), 1.0)) if e > -0.3 else 0.0,
                                               brake=float(min(-0.3 * e, 1.0)) if e < -1.5 else 0.0,
                                               steer=float(min(max(delta / self.info['max_steer'], -1.0), 1.0))))
        off = float((p - self._loc(own.transform)) @ self._right(own.transform))   # from its own lane's centre
        turn = abs(_wrap180(tr.rotation.yaw - own.transform.rotation.yaw))
        settled = 'cut_in' in self.done and abs(off) < 0.3 and turn < 3.0
        self.info['settled'] = self.info.get('settled', 0) + 1 if settled else 0
        lat = off if 'cut_in' in self.done else lat
        started = next(e_['t_s'] for e_ in self.events if e_['what'] == 'lane_change_ordered')
        if self.info['settled'] >= 0.5 / self.b.dt or t - started > 8.0:     # (lateral_m: from its lane's centre)
            self._drive(cut, self.p['cutter_speed_kmh'])
            self._event(t, 'cut_in_complete' if self.info['settled'] else 'cut_in_abandoned', lateral_m=lat)
            self.done.add('cut_in_complete')

    def report(self) -> dict:
        spec = SCENARIOS[self.name]
        return {'name': self.name, 'label': spec[0], 'about': spec[1], 'params': self.p,
                'start': getattr(self, 'report_start', None),
                'actors': [{'role': r, 'actor_id': int(a.id), 'blueprint': a.type_id,
                            'gt_id': int(self.b.spawn_index.get(int(a.id), 0))} for r, a in self.roles.items()],
                'geometry': {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v)
                             for k, v in self.info.items()},
                'events': self.events, 'measures': self.meas,
                'notes': ['Times from the start of the recording (t = 0, the sync pulse); the vehicles\' speeds are '
                          'the traffic manager\'s desired speeds (traffic lights and signs ignored).']}


class BridgeScene:
    """Bridge's scene building (see the module docstring); state lives on Bridge."""

    def _start_sumo(self, client, world, n, mode):
        """SUMO started as the background traffic (n vehicles at once, or the insertion period), stepped with every
        tick from here on; nothing to start when the scene has no traffic."""
        from . import sumo_cosim as SUMO
        a = self.a
        if int(getattr(a, 'walkers', 0) or 0):
            self._note(SUMO.WALKERS_NOTE)
        if n <= 0 and mode in ('actors', 'parked'):
            self._note('SUMO traffic not started: ' + ('an actors scene' if mode == 'actors' else 'the parked scene')
                       + ' has no traffic.')
            return
        if n <= 0:
            self._note('SUMO traffic not started: no traffic asked for.')
            return
        warm_s = float(a.warmup if a.warmup is not None else self.rig['scenario'].get('warmup_s', 2.0))
        horizon = warm_s + float(a.duration) + (int(self.rig['simulation']['warmup_ticks']) + 2) / self.R + 30.0

        def mine():                                    # the bridge's own CARLA vehicles, in spawn order
            return [x for x in self.actors if x.type_id.startswith('vehicle.') and int(x.id) not in self.sumo_ids]

        def spawned(actor, sid):
            self.sumo_ids[int(actor.id)] = sid
            self._own(actor)

        def gone(aid):
            self.actors = [x for x in self.actors if int(x.id) != int(aid)]
        self.progress(0.02, 'Starting SUMO')
        self.cosim = SUMO.CoSim(self.carla, client, world, a.sumo, seed=int(a.seed), dt=self.dt, vehicles=n,
                                horizon_s=horizon, work_dir=os.path.join(self.out_dir, 'sumo'),
                                cache_dir=getattr(a, 'sumo_cache', '') or '',
                                carla_root=getattr(a, 'carla_root', '') or '', on_spawn=spawned, on_destroy=gone,
                                carla_vehicles=mine, check=self._check, note=self._note)
        self.cosim.start()

    def _straight(self, m, loc, ahead: float, behind: float = 0.0):
        """(waypoint, straight metres ahead, straight metres behind) of the lane at loc: how far it runs on within 3°
        of its heading and outside junctions, up to ahead / behind."""
        wp = m.get_waypoint(loc)
        if wp is None:
            return None, 0.0, 0.0
        yaw0 = wp.transform.rotation.yaw

        def run(step_fn, limit):
            d, cur = 0.0, wp
            while d < limit:
                nx = step_fn(cur)
                if len(nx) != 1:
                    break
                cur = nx[0]
                if getattr(cur, 'is_junction', False) or abs(_wrap180(cur.transform.rotation.yaw - yaw0)) > 3.0:
                    break
                d += 2.0
            return d
        return wp, run(lambda w: w.next(2.0), ahead), run(lambda w: w.previous(2.0), behind) if behind > 0 else 0.0

    def _spawn_ego_straight(self, world, bp, spawns, rng):
        """The ego at the spawn point asked for (--spawn-point), else at one chosen by the seed among those on a lane
        straight long enough for the scenario (the straightest when none is): (actor, start info)."""
        need_a, need_b, adj = self._need_straight()
        m = world.get_map()
        n = len(spawns)
        sp_req = int(getattr(self.a, 'spawn_point', -1))
        if sp_req >= 0:
            if sp_req >= n:
                raise RuntimeError(f'Spawn point {sp_req} does not exist ({n} on this map).')
            cands = [sp_req]
        else:
            rows = []
            for i, sp in enumerate(spawns):
                wp, a_m, b_m = self._straight(m, sp.location, need_a, need_b)
                if wp is None or getattr(wp, 'is_junction', False):
                    continue
                if adj and self._adjacent(wp, self.scen['params'].get('side', 'left'), need_a) is None:
                    continue
                rows.append((i, min(a_m / need_a, 1.0) + (min(b_m / need_b, 1.0) if need_b else 1.0)))
            good = [i for i, sc in rows if sc >= 2.0 - 1e-9]
            if good:
                cands = [good[k] for k in rng.permutation(len(good))]
            else:
                cands = [i for i, _ in sorted(rows, key=lambda r: -r[1])] or list(rng.permutation(n))
                self._note(f'No spawn point has {need_a:.0f} m of straight lane ahead for the {self.mode} scene: the '
                           'straightest one is used.')
        for i in cands:
            ego = world.try_spawn_actor(bp, spawns[int(i)])
            if ego is not None:
                wp, a_m, b_m = self._straight(m, spawns[int(i)].location, need_a, need_b)
                start = {'spawn_point': int(i), 'waypoint': wp, 'straight_ahead_m': a_m, 'straight_behind_m': b_m,
                         'road_id': getattr(wp, 'road_id', None), 'lane_id': getattr(wp, 'lane_id', None),
                         'chosen': 'asked for' if sp_req >= 0 else 'by the seed on a straight lane'}
                self.report['start'] = {k: v for k, v in start.items() if k != 'waypoint'}
                return ego, start
        raise RuntimeError('No free spawn point for the ego vehicle.' if sp_req < 0 else
                           f'Spawn point {sp_req} is taken.')

    def _need_straight(self):
        """(metres of straight lane ahead, behind, whether an adjacent lane is needed) for the scene."""
        p = self.scen['params']
        warm = float(self.a.warmup if self.a.warmup is not None else self.rig['scenario'].get('warmup_s', 2.0))
        name = self.scen['name'] if self.mode != 'actors' else 'actors'
        if name == 'lead_vehicle_brake':
            return min(p['gap_m'] + p['speed_kmh'] / 3.6 * (warm + p['brake_at_s']) + 25.0, 300.0), 0.0, False
        if name == 'cut_in':                           # to the end of the lane change (about 3 s)
            return min(max(p['cutter_offset_m'], 0.0) + p['cutter_speed_kmh'] / 3.6 * (warm + p['cut_at_s'] + 3.0)
                       + 10.0, 300.0), max(-p['cutter_offset_m'], 0.0) + 10.0, True
        if name in ('pedestrian_crossing', 'cyclist_crossing'):
            return p['distance_m'] + 15.0, 0.0, False
        if name == 'actors':
            ahead = max([a['pose']['x'] for a in self.actor_list] + [0.0])
            behind = max([-a['pose']['x'] for a in self.actor_list] + [0.0])
            return max(ahead + 10.0, 20.0), behind + 5.0, False
        return 30.0, 10.0, False                       # parked, or a free drive at a given spawn point

    def _adjacent(self, wp, side='left', ahead=0.0):
        """The waypoint of the next driving lane in the same direction on that side (else the other side) whose
        marking lets a vehicle in it change into wp's lane (Waypoint.lane_change, checked every 10 m over `ahead`
        metres), or None: (waypoint, side)."""
        for sd in (side, 'right' if side == 'left' else 'left'):
            try:
                w = wp.get_left_lane() if sd == 'left' else wp.get_right_lane()
            except Exception:                          # noqa: BLE001
                w = None
            if w is None or str(getattr(w, 'lane_type', '')).split('.')[-1] != 'Driving':
                continue
            if (w.lane_id > 0) != (wp.lane_id > 0):
                continue
            back = 'Right' if sd == 'left' else 'Left'          # from that lane into wp's: the other way round
            ok, cur, d = True, w, 0.0
            while True:
                lc = str(getattr(cur, 'lane_change', 'Both')).split('.')[-1]
                if lc not in (back, 'Both'):
                    ok = False
                    break
                if d >= ahead:
                    break
                nx = cur.next(10.0)
                if not nx:
                    break
                cur, d = nx[0], d + 10.0
            if ok:
                return w, sd
        return None

    def _actor_blueprint(self, lib, kind, rng):
        """(blueprint id, problem) for an actors-scene kind."""
        if kind.startswith('blueprint:'):
            bid = kind.split(':', 1)[1]
            try:
                lib.find(bid)
            except Exception:                          # noqa: BLE001
                return None, f'no blueprint {bid} on the server'
            return bid, ''
        if kind in ('child', 'pedestrian'):
            want = 'child' if kind == 'child' else 'adult'
            ids = sorted(b.id for b in lib.filter('walker.pedestrian.*')
                         if b.has_attribute('age') and b.get_attribute('age').as_str() == want)
            if not ids:
                return None, f'no {want} walker blueprint on the server'
            return ids[int(rng.integers(len(ids)))], ''
        have = {b.id for b in lib}
        for bid in ACTOR_BLUEPRINTS.get(kind, ()):
            if bid in have:
                return bid, ''
        if kind == 'traffic_light':
            return None, 'CARLA 0.9.16 has no traffic-light blueprint that can be spawned (the map\'s own lights are ' \
                         'level actors)'
        return None, f'none of {", ".join(ACTOR_BLUEPRINTS.get(kind, ()))} on the server'

    def _place_actors(self, world, lib, rng):
        """The actors scene: every actor at its pose in the ego's vehicle frame (the ego stands still), its box's
        bottom centre on the pose and its heading the pose's yaw; walkers stand (no controller), everything else has
        its physics off so it stays exactly where it was put. Then a short settle and every actor's pose measured."""
        carla = self.carla
        M = _m(self.ego.get_transform())
        rows = []
        placed = []
        for a in self.actor_list:
            self._check()
            row = {'id': a['id'], 'kind': a['kind'], 'requested': dict(a['pose']), 'actor_id': None, 'blueprint': None}
            bid, why = self._actor_blueprint(lib, a['kind'], rng)
            if bid is None:
                row['error'] = why
                rows.append(row)
                self._note(f'Actor {a["id"]} ({a["kind"]}) not spawned: {why}.')
                continue
            bp = lib.find(bid)
            if bp.has_attribute('role_name'):
                bp.set_attribute('role_name', ROLE_TARGET)
            if bp.has_attribute('is_invincible'):
                bp.set_attribute('is_invincible', 'false')
            pose = a['pose']
            p_act = np.asarray(FR.carla_location([pose['x'], pose['y'], pose['z']]), float) + self.O
            p_w = (M @ np.r_[p_act, 1.0])[:3]
            gp = getattr(world, 'ground_projection', None)
            if gp is not None:                         # the ground under its place, before anything is there
                try:
                    hit = gp(_loc(carla, p_w + [0.0, 0.0, 3.0]), 10.0)
                    if hit is not None:
                        row['ground_gap_m'] = round(float(p_w[2] - hit.location.z), 4)
                except Exception:                      # noqa: BLE001 (a client without ground projection: the row
                    pass                               # has no ground_gap_m, which its reader treats as not measured)
            R_w = M[:3, :3] @ FR.carla_matrix(0.0, -float(pose['yaw']), 0.0)
            pit, yw, rl = FR.carla_euler(R_w)
            prop = bid.startswith('static.')
            act = None
            for lift in (0.6, 1.5, 3.0):                # (a prop unturned: 0.9.16 gives its box in world axes)
                act = world.try_spawn_actor(bp, _tf(carla, p_w + [0.0, 0.0, lift],
                                                    {'pitch': 0.0, 'yaw': 0.0, 'roll': 0.0} if prop else
                                                    {'pitch': pit, 'yaw': yw, 'roll': rl}))
                if act is not None:
                    break
            if act is None:
                row['error'] = 'the spawn collided with something at that place'
                rows.append(row)
                self._note(f'Actor {a["id"]} ({a["kind"]}) not spawned: its place is taken.')
                continue
            self._own(act)
            bb = act.bounding_box
            if prop:                                   # its own box, read unturned (see _box_of)
                self.local_bb[int(act.id)] = bb
            walker = act.type_id.startswith('walker.')
            if not walker:
                try:
                    act.set_simulate_physics(False)
                except Exception:                      # noqa: BLE001 (an actor without physics: placed all the same)
                    pass
            o = p_w - R_w @ np.array([bb.location.x, bb.location.y, bb.location.z - bb.extent.z])
            act.set_transform(_tf(carla, o, {'pitch': pit, 'yaw': yw, 'roll': rl}))
            if walker:
                try:
                    act.apply_control(carla.WalkerControl(speed=0.0))
                except Exception:                      # noqa: BLE001 (a walker that takes no control: it stands)
                    pass
            row.update(actor_id=int(act.id), blueprint=act.type_id)
            rows.append(row)
            placed.append((row, act))
        for _ in range(max(int(round(0.5 * self.R)), 3)):       # let the walkers settle on their feet
            self._check()
            self._tick(self.world)
        snap = self.world.get_snapshot()
        Mi = np.linalg.inv(_mirror(_m(self.ego.get_transform())) @ self.T_actor_ego)
        for row, act in placed:
            s_ = snap.find(act.id)
            Ma = _mirror(_m((s_ or act).get_transform()))
            bb = self._box_of(act)
            Rv = (Mi @ Ma)[:3, :3]
            c = (Mi @ Ma @ np.r_[FR.to_vantage([bb.location.x, bb.location.y, bb.location.z]), 1.0])[:3]
            bottom = c - Rv @ np.array([0.0, 0.0, bb.extent.z])
            yaw = math.degrees(math.atan2(Rv[1, 0], Rv[0, 0]))
            got = {'x': round(float(bottom[0]), 4), 'y': round(float(bottom[1]), 4), 'z': round(float(bottom[2]), 4),
                   'yaw': round(yaw, 3)}
            req = row['requested']
            row.update(pose_vehicle=got, bbox={'size_lwh': [round(2 * bb.extent.x, 4), round(2 * bb.extent.y, 4),
                                                            round(2 * bb.extent.z, 4)],
                                               'center_in_actor': [round(bb.location.x, 4), round(-bb.location.y, 4),
                                                                   round(bb.location.z, 4)]},
                       error_m=round(float(math.hypot(got['x'] - req['x'], got['y'] - req['y'])), 4),
                       error_z_m=round(got['z'] - req['z'], 4),
                       error_yaw_deg=round(_wrap180(got['yaw'] - req['yaw']), 3))
        self.scene_actors = rows
        self.report['actors'] = rows
        spawned = sum(1 for r in rows if r.get('actor_id') is not None)
        self._note(f'An actors scene: {spawned} of {len(rows)} actors spawned around the ego, which stands still; no '
                   'traffic.')

    def _spawn_walkers(self, world, lib, n, rng, seed) -> list:
        """n pedestrians at random places of the map's navigation mesh (its sidewalks and crossings), each walking to
        another on CARLA's walker AI (controller.ai.walker) at 1.0–1.6 m/s; deterministic with the seed (the server's
        pedestrian random generator seeded with it, the blueprints and speeds from the run's)."""
        carla = self.carla
        if hasattr(world, 'set_pedestrians_seed'):
            world.set_pedestrians_seed(int(seed))
        bps = sorted(lib.filter('walker.pedestrian.*'), key=lambda b: b.id)
        if not bps:
            self._note('No walker blueprint on the server: no pedestrians.')
            return []
        out, tries = [], 0
        while len(out) < n and tries < 4 * n:
            tries += 1
            loc = world.get_random_location_from_navigation()
            if loc is None:
                continue
            bp = bps[int(rng.integers(len(bps)))]
            if bp.has_attribute('is_invincible'):
                bp.set_attribute('is_invincible', 'false')
            if bp.has_attribute('role_name'):
                bp.set_attribute('role_name', ROLE_WALKER)
            w = world.try_spawn_actor(bp, carla.Transform(carla.Location(x=loc.x, y=loc.y, z=loc.z + 1.0)))
            if w is not None:
                self._own(w)
                out.append(w)
        world.tick()
        ctrl_bp = lib.find('controller.ai.walker')
        self.walker_ctrls = []
        for w in out:
            c = world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w)
            self.actors.append(c)
            self.walker_ctrls.append(c)
        world.tick()
        for c in self.walker_ctrls:
            c.start()
            c.go_to_location(world.get_random_location_from_navigation())
            c.set_max_speed(float(1.0 + 0.6 * rng.random()))
        return out
