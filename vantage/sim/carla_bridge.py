"""Run a Vantage rig in the CARLA simulator and record it as Vantage's sample dataset records a drive.

    python -m vantage.sim.carla_bridge sim_rig.json OUT --town Town10HD --weather ClearNoon --duration 20 \\
        --traffic 30 --seed 1

in CARLA's own Python environment (the carla wheel, numpy, OpenCV; the Vantage source on PYTHONPATH), against a
CARLA 0.9.16 server. sim_rig.json and sim_remap.npz come from core.simrig (Vantage ▸ Simulate ▸ CARLA, or its
export); the module doc there says what CARLA does and how the rig maps onto it.

What a run does
---------------
1. Connects (--host, --port), loads the town when another is open, puts the world and the traffic manager (--tm-port)
   in synchronous mode at the rig's step (fixed_delta_seconds = 1 / tick_hz), seeds the traffic manager and the
   spawn choices with --seed, sets the weather (a CARLA preset, or the rig's mapped Vantage condition).
2. Spawns the ego (the rig's CARLA vehicle, role 'hero') and --traffic vehicles at seeded spawn points, all on the
   traffic manager's autopilot, and lets them drive --warmup seconds.
3. Reads where the project's ego origin (the rear-axle centre on the ground) lies in the CARLA vehicle: the rear
   wheels' centre (VehiclePhysicsControl.wheels, world centimetres) and the bounding box's bottom; attaches every
   sensor there by its rig pose (cameras as their pinhole views, each radar zone as a radar).
   When the rig meters its exposure (output.exposure_meter, the default from round 15), each camera's views are first
   rendered as small probes at manual EV +3, 0 and −3 and the camera's compensation chosen so its image's mean level
   is the target (see EXPOSURE_MODES); run.json exposure says what each camera was recorded with.
4. Steps a whole number of lidar rotations of warm-up (the radar's and IMU's first steps are garbage), the sync pulse
   t = 0 falling where the lidar's angle is back at its start; each camera is spawned so its first frame lands one
   period before its planned exposure centre. Then steps --duration seconds, writing as it goes:
   * cameras: the views of a frame stacked and remapped through the rig's tables (cv2.remap, bilinear), Unreal's
     vignette taken out of every sample in linear light (vantage.sim.tonemap: else each pinhole view of a fisheye
     darkens towards its own edges; --keep-vignette keeps it), the cube faces feathered across their seams (the
     rig's blend tables: within 1.5° of a seam a pixel mixes both faces), JPEG;
   * lidar: each step's slice into the sensor's planned frame (mirror y, undo the mount's turn), the even channels
     kept on the model's beams (ring 0 the lowest), the azimuth thinned back to the model's grid when cast finer,
     points nearer than its minimum range and (optionally) inside the own vehicle's box dropped; a sweep per rotation,
     stamped at its end, each point's t its firing time from its azimuth, and the point where the sensor was then:
     CARLA casts a step's slice of the rotation at one instant, the step's end, so each point is moved into the
     sensor's pose at its firing time (its motion over the step interpolated), as a spinning lidar records it —
     else stamps and geometry disagree by up to a step (at 8 m/s 5 cm on average);
   * radar: the steps of a scan merged, detections outside the zone's azimuth × elevation dropped, the radial
     velocity compensated with the radar's own motion (from its positions, as CARLA computes the relative one);
   * IMU: CARLA's accelerometer (Unreal axes mirrored) and the angular rate from the vehicle's poses (central
     difference, into the IMU's frame; CARLA's gyroscope is not in the sensor frame), a typical MEMS noise and bias;
     a GNSS/INS also its attitude with its stated errors; GNSS: CARLA's fixes with the rig's noise;
   * /tf and /odom at 50 Hz, ground truth (every actor's box within 60 m) at each lidar sweep, keyframe annotations
     with their lidar and radar point counts and a visibility from camera rays (World.cast_ray) to the box's faces.
   * ground truth (--ground-truth, the rig's ground_truth; vantage.core.groundtruth): beside every pinhole view
     CARLA's instance camera (its red channel is the semantic tag, measured equal to the semantic camera's; green +
     256 × blue the actor id) and depth camera, same size, field, pose and step; per camera frame the semantic,
     instance and range PNGs (labels at the nearest view pixel, never mixed; the range along each output pixel's own
     ray, inverse depth interpolated within one surface) and the objects (the bridge's actors by their id, the map's
     parked vehicles by their level boxes, every traffic-light head (TrafficLight.get_light_boxes) and sign claiming
     the static pixels inside its box): tight and full boxes, truncation, occlusion, range, box3d; COCO files;
     beside every lidar a semantic lidar (the same rays, checked every step) whose labels follow the recorded points
     through the same drops and order: nuScenes-lidarseg and -panoptic; ground_truth/index.json;
   * faults (--faults, the rig's): rotation and translation move the mounts CARLA spawns, clock_offset shifts the
     stamps (the ego pose at the stamp), drop leaves frames out, freeze repeats the last frame, range_bias lengthens
     the lidar's and radar's rays; the calibration keeps stating the plan; run.json faults_injected as applied;
   * a scenario (--scenario, SCENARIOS: the ego and its actors on a straight lane chosen by the seed, events in
     run.json scenario) or an actors scene (--actors: the ego still with the actors placed around it, no traffic);
     pedestrians on CARLA's walker AI (--walkers).
   * SUMO traffic (--traffic-source sumo, the rig's traffic_source; vantage.sim.sumo_cosim): instead of the traffic
     manager's vehicles, Eclipse SUMO drives the traffic, stepped once before every synchronous tick through CARLA's
     own co-simulation package (Co-Simulation/Sumo/sumo_integration); its vehicles are CARLA actors (role
     vantage_sumo), so they have boxes, instance ids and lidar labels like any other, and they move in CARLA with
     SUMO's velocity, so CARLA's radar measures their radial velocity; the ego and a scenario's
     vehicles are mirrored into SUMO after each tick; run.json traffic_source says what SUMO did. Walkers stay on
     CARLA's walker AI.
5. Writes the nuScenes tables, dataset.json, README.md and run.json (this run's report), then tidies up in all cases:
   stops and destroys every sensor and vehicle it spawned, restores the world's settings and the traffic manager's
   asynchronous mode. A cancel (SIGINT / SIGTERM) or an error removes what was written; run.json then says why.

Progress goes to stdout as JSON lines ({"progress": f, "text": ...}) with --progress-json, else as text.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime  # noqa: F401  (not used here since the round 18 split; kept as part of the old face)
import json
import math  # noqa: F401  (not used here since the round 18 split; kept as part of the old face)
import os
import queue  # noqa: F401  (not used here since the round 18 split; kept as part of the old face)
import signal
import sys
import time

if __name__ == '__main__' and hasattr(signal, 'pthread_sigmask') and hasattr(signal, 'sigtimedwait'):
    # numpy's OpenBLAS starts its threads on import, before main() runs: block SIGINT and SIGTERM first, so that every
    # thread inherits the block and only the watchdog takes them (on such a thread a SIGTERM would end the bridge at
    # once, and a SIGINT become a KeyboardInterrupt the watchdog never sees, CARLA left untidied either way)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})

import numpy as np

from ..core import groundtruth as GT
from . import frames as FR
from . import tonemap as TM  # noqa: F401  (as datetime, math and queue above)
from .record import Channel, Recorder, token  # noqa: F401  (Channel: as above)

# Round 18 split this module by what changes together. It stays the bridge's public face and its command line
# (python -m vantage.sim.carla_bridge): every name that lived here is still importable from here. Lowest first (each
# part imports only from the ones above it, and none imports this module, which also runs as __main__): constants and
# helpers, what a run is asked to do, then the parts of Bridge as mixins with the functions each one owns: faults,
# exposure metering, the scene, the sensors, the records, the ground truth. Here remain Bridge's own state and
# flow (__init__, run, _run, _loop, _tidy), the watchdog, tidy_server and the command line.
# These imports stay below the signal block above: numpy is imported by every part.
from .carla_base import (  # noqa: F401
    RUN_SCHEMA, RIG_SCHEMA, TF_HZ, SELF_MARGIN_M, VIS_TOL_M, MAP_MARGIN_M, MAP_MAX_PX, MAX_CAMERA_JOBS, SIGNAL_GRACE_S,
    ROLE_PREFIX, ROLE_SENSOR, ROLE_TRAFFIC, ROLE_WALKER, ROLE_TARGET, ROLE_PROBE, ROLE_SUMO, TRAFFIC_SOURCES, Cancelled,
    _loc, _tf, _m, S4, _mirror, _kb_project, _sample, fired_at, feather, _attr_value, _rot_x, _rot_y, _rot_xy,
    pose_matrix, euler_zyx, _wrap180, _in_box, _box_points, _png, _utc_now, _write_json, _jsonable,
)
from .carla_inputs import (  # noqa: F401
    SCENARIOS, ACTOR_KINDS, ACTOR_BLUEPRINTS, MAX_ACTORS, _num, _vec, clean_scenario, clean_actors, GT_KEYS,
    clean_ground_truth, gt_camera_kinds, load_rig, plan, schedule, render_mpx,
)
from .carla_faults import FAULT_KINDS, FAULT_LIMITS, clean_faults, BridgeFaults  # noqa: F401
from .carla_exposure import (  # noqa: F401
    EXPOSURE_MODES, METER_TARGET, METER_PROBE_EV, METER_PROBE_PX, METER_TICKS, METER_LIMITS_EV, METER_LUMA, hdr_ln,
    mean_level, meter_ev, view_weights, probe_weights, exposure_meter, BridgeExposure,
)
from .carla_scene import Scenario, BridgeScene  # noqa: F401
from .carla_sensors import BridgeSensors  # noqa: F401
from .carla_recording import BridgeRecording  # noqa: F401
from .carla_truth import BridgeTruth  # noqa: F401

# the cameras' rendered megapixels per frame (images and ground truth) a run is refused beyond (--render-budget-mpx): a
# 0.9.16 server capped at 12 GB crashed (signal 11) at 306 Mpx, six 1920 × 1536 fisheyes with ground truth; 77 ran
# (it stays in this module, with parser() that reads it: tests and the app's notes change it here, as
# carla_bridge.RENDER_BUDGET_MPX)
RENDER_BUDGET_MPX = 200.0


class Bridge(BridgeFaults, BridgeExposure, BridgeScene, BridgeSensors, BridgeRecording, BridgeTruth):
    def __init__(self, carla, rig: dict, remaps: dict, out_dir: str, args, progress=None, cancel=None):
        self.carla = carla
        self.rig = rig
        self.remaps = remaps
        self.out_dir = os.path.abspath(out_dir)
        self.a = args
        self.progress = progress or (lambda f, text='': None)
        self.cancel = cancel or (lambda: False)
        self.notes = []
        self.timing = {}
        self.actors = []                 # everything spawned, destroyed in reverse at the end
        self.sensors = []                # (actor, kind, doc, view or zone index) of every sensor
        self.devignette = {}             # camera tag -> tonemap.Devignette per layer (the first face's, the blends')
        self.R = float(rig['simulation']['tick_hz'])
        self.dt = 1.0 / self.R
        self.rec = None
        self.report = {'schema': RUN_SCHEMA, 'status': 'starting', 'project': rig.get('project'),
                       'variant': rig.get('variant'), 'out_dir': self.out_dir}
        self.gt = getattr(args, 'gt', None) or clean_ground_truth(rig.get('ground_truth', {}))
        self.gt_kinds = gt_camera_kinds(self.gt) if not getattr(args, 'no_cameras', False) else []
        self.faults = list(getattr(args, 'fault_list', None) or [])
        self.scen = getattr(args, 'scen', None) or clean_scenario('free_drive')[0]
        self.actor_list = list(getattr(args, 'actor_list', None) or [])
        self.faults_injected = []
        self.spawn_index = {}            # CARLA actor id -> 1, 2, … in the order the bridge spawned them (not the ego)
        self.actor_cat = {}              # CARLA actor id -> nuScenes category (the actors the bridge spawned)
        self.scenario = None
        self.scene_actors = []           # the actors scene's report rows
        self.cam_gt = {}                 # camera tag -> core.groundtruth.CameraGT
        self.local_bb = {}               # actor id -> its box as measured unturned (static props)
        self.assoc = {}
        self.sem_lidar = {}
        self.world_actor_ids = set()
        self._gt_seconds = 0.0
        self.part_tags = {}              # 'traffic_light' / 'traffic_sign' -> raw CARLA tag counts of their pixels
        self.traffic_source = getattr(args, 'traffic_source', None) or 'carla'
        self.cosim = None                # vantage.sim.sumo_cosim.CoSim when SUMO drives the traffic
        self.sumo_ids = {}               # CARLA actor id -> SUMO vehicle id (the vehicles SUMO drives)
        import threading
        self._lock = threading.Lock()
        # event cameras (round 17): CARLA's DVS camera per rig event camera, with a reference RGB view whose frames
        # feed core.event_camera's model in the loop (rig event_cameras, core.event_camera.sim_event_cameras)
        self.ev_cams = [] if getattr(args, 'no_cameras', False) else list(rig.get('event_cameras') or [])
        self.ev = {}
        self.ev_t0 = None
        if self.faults:
            self.rig = rig = json.loads(json.dumps(rig))     # the mounts change: never the caller's document
            self._apply_mount_faults()

    # ---------------------------------------------------- the rig's sensors by kind (the mount faults: carla_faults.py)
    def _docs(self):
        for kind, key in (('camera', 'cameras'), ('lidar', 'lidars'), ('radar', 'radars'), ('imu', 'imus'),
                          ('gnss', 'gnss')):
            for d in self.rig.get(key, []):
                yield kind, d

    # ------------------------------------------------------------------ helpers
    def _alive(self, phase=None):
        """A sign of life for the watchdog (main): the server answered; phase: setup, run, finish, tidy."""
        life = getattr(self, 'life', None)
        if life is not None:
            life['t'] = time.monotonic()
            if phase:
                life['phase'] = phase

    def _check(self):
        self._alive()
        if self.cancel():
            raise Cancelled()

    def _note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def _bp(self, lib, bid, attrs: dict):
        bp = lib.find(bid)
        for k, v in attrs.items():
            if bp.has_attribute(k):
                bp.set_attribute(k, str(v))
        return bp

    # ----------------------------------------------- a step, with SUMO traffic when it runs (started in carla_scene.py)
    def _tick(self, world, timeout=None, recording=False):
        """One synchronous step: with SUMO traffic, SUMO steps first and its vehicles move in CARLA, and the bridge's
        own vehicles are mirrored into SUMO after it (run_synchronization.py's order)."""
        cs = getattr(self, 'cosim', None)
        if cs is not None:
            cs.before_tick()
        frame = world.tick(timeout) if timeout is not None else world.tick()
        if cs is not None:
            cs.after_tick(recording)
        return frame

    # ------------------------------------------------------------------ the run
    def run(self) -> dict:
        t_wall = time.perf_counter()
        carla = self.carla
        a = self.a
        if self.traffic_source == 'sumo':              # refused before CARLA is touched when SUMO is not there
            from . import sumo_cosim as SUMO
            self._sumo_pre = SUMO.preflight(a.sumo, getattr(a, 'carla_root', '') or '')
        client = carla.Client(a.host, int(a.port))
        client.set_timeout(float(a.timeout))
        self.report['client_version'] = client.get_client_version()
        self.report['server_version'] = client.get_server_version()
        if str(self.report['server_version']).split('-')[0] != str(self.report['client_version']).split('-')[0]:
            self._note(f'Server {self.report["server_version"]} and client {self.report["client_version"]} differ.')
        world = client.get_world()
        town = a.town or self.rig['scenario']['town']
        cur = world.get_map().name.rsplit('/', 1)[-1]
        if town and cur not in (town, town + '_Opt'):
            self.progress(0.01, f'Loading {town}')
            world = client.load_world(town)
            cur = world.get_map().name.rsplit('/', 1)[-1]
        self.report['town'] = cur
        self.world = world
        self.original = world.get_settings()
        self.tm = client.get_trafficmanager(int(a.tm_port))
        try:
            return self._run(client, world, t_wall)
        except BaseException as e:
            import traceback
            self.report['traceback'] = traceback.format_exc()
            print(f'{type(e).__name__}: {e}', file=sys.stderr, flush=True)
            raise
        finally:
            self._tidy(world)

    def _run(self, client, world, t_wall):
        carla = self.carla
        a = self.a
        rig = self.rig
        seed = int(a.seed)
        rng = np.random.default_rng([seed, 7919])
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = self.dt
        world.apply_settings(s)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(seed)
        # ---- weather
        wx = rig['weather']
        preset = a.weather or wx.get('preset') or ''
        if preset and preset != 'rig':
            if not hasattr(carla.WeatherParameters, preset):
                raise ValueError(f'Unknown CARLA weather preset {preset!r}.')
            world.set_weather(getattr(carla.WeatherParameters, preset))
            weather = {'preset': preset}
            night = preset.endswith('Night')
        else:
            p = dict(wx['params'])
            base = carla.WeatherParameters.ClearNoon
            kw = {k: getattr(base, k) for k in ('scattering_intensity', 'mie_scattering_scale',
                                                'rayleigh_scattering_scale', 'dust_storm') if hasattr(base, k)}
            kw.update(p)
            world.set_weather(carla.WeatherParameters(**kw))
            weather = {'vantage': wx.get('label'), 'params': p}
            night = bool(wx.get('night'))
        self.report['weather'] = weather
        # ---- the map's level boxes (parked vehicles, traffic lights, signs): read before any vehicle is spawned,
        # which the same call lists
        self._level = self._level_boxes(world)
        try:
            self.world_actor_ids = {int(x.id) for x in world.get_actors()}
        except Exception:                              # noqa: BLE001
            self.world_actor_ids = set()
        # ---- the ego, the scenario's actors, the traffic
        lib = world.get_blueprint_library()
        spawns = list(world.get_map().get_spawn_points())
        if not spawns:
            raise RuntimeError('The map has no spawn points.')
        order = rng.permutation(len(spawns))
        veh = rig['vehicle']['blueprint'] if a.vehicle in (None, '', 'auto') else a.vehicle
        bp = self._bp(lib, veh, {'role_name': 'hero'})
        self.mode = mode = 'actors' if self.actor_list else self.scen['name']
        tm_port = int(a.tm_port)
        start = None
        if mode == 'free_drive' and int(getattr(a, 'spawn_point', -1)) < 0:
            ego, used = None, 0
            for i in order:
                used += 1
                ego = world.try_spawn_actor(bp, spawns[i])
                if ego is not None:
                    break
            if ego is None:
                raise RuntimeError('No free spawn point for the ego vehicle.')
            free = [spawns[i] for i in order[used:]]
            n_traffic = int(a.traffic)
        else:
            ego, start = self._spawn_ego_straight(world, bp, spawns, rng)
            n_traffic = int(a.traffic) if mode == 'free_drive' else \
                0 if mode in ('actors', 'parked') else int(round(self.scen['params'].get('traffic', 0)))
            free = None
        self.actors.append(ego)
        self.ego = ego
        if mode not in ('free_drive', 'actors', 'parked'):
            self.scenario = Scenario(self, world, lib, start, rng)
            self.scenario.spawn()
        if free is None:                               # away from the ego and the scenario's actors
            keep = [self._loc_np(ego.get_transform().location)] + \
                [self._loc_np(x.get_transform().location) for x in self.actors[1:]]
            free = [spawns[i] for i in order if min(np.linalg.norm(self._loc_np(spawns[i].location) - k)
                                                      for k in keep) > 40.0]
        cars = [b for b in lib.filter('vehicle.*') if (not b.has_attribute('number_of_wheels') or
                                                        b.get_attribute('number_of_wheels').as_int() == 4)]
        traffic = []
        sumo_n = n_traffic if self.traffic_source == 'sumo' else 0
        for sp in free:
            if len(traffic) >= n_traffic or sumo_n:
                break
            b = cars[int(rng.integers(len(cars)))]
            if b.has_attribute('role_name'):
                b.set_attribute('role_name', ROLE_TRAFFIC)
            v = world.try_spawn_actor(b, sp)
            if v is not None:
                traffic.append(v)
                self._own(v)
        n_walk = int(getattr(a, 'walkers', 0) or 0) if mode not in ('actors', 'parked') else 0
        walkers = self._spawn_walkers(world, lib, n_walk, rng, seed) if n_walk else []
        if n_walk and len(walkers) < n_walk:
            self._note(f'{len(walkers)} of {n_walk} walkers found a free place on the sidewalks.')
        self.report['walkers'] = len(walkers)
        # ground-truth ids by spawn order, not CARLA's actor ids: the same seed gives the same tokens on every run
        self.gt_id = self.spawn_index
        if self.traffic_source == 'sumo':
            self._start_sumo(client, world, sumo_n, mode)
        elif len(traffic) < n_traffic:
            self._note(f'{len(traffic)} of {n_traffic} traffic vehicles found a free spawn point.')
        self._tick(world)
        for v in traffic:
            v.set_autopilot(True, tm_port)
        if mode == 'free_drive':
            ego.set_autopilot(True, tm_port)
        elif self.scenario is not None:
            self.scenario.start()
        else:
            self._hold(ego)
        if night and hasattr(carla, 'VehicleLightState'):
            VLS = carla.VehicleLightState
            flags = VLS.Position | (VLS.HighBeam if wx.get('beam') == 'high' else VLS.LowBeam)
            try:
                ego.set_light_state(VLS(flags))
            except TypeError:
                ego.set_light_state(flags)
        self.report['traffic'] = len(traffic)
        warm_s = float(a.warmup if a.warmup is not None else rig['scenario'].get('warmup_s', 2.0))
        self.progress(0.03, 'Traffic settling')
        for _ in range(int(round(warm_s * self.R))):
            self._check()
            self._tick(world)
        # ---- where the ego origin lies in the CARLA vehicle
        self._measure_ego()
        self._mount_check(world)
        if mode == 'actors':
            self._place_actors(world, lib, rng)
        # ---- the cameras' exposure: metered once here (the rig asks for it), else as the rig says
        if exposure_meter(rig) is not None and rig['cameras'] and not a.no_cameras:
            self.progress(0.035, 'Metering the cameras\' exposure')
            self._meter_exposure(world, lib, rig['cameras'])
        else:
            ex = rig['output']
            self.report['exposure'] = {'mode': ex.get('exposure', 'manual') if ex.get('exposure') in EXPOSURE_MODES
                                       else 'manual', 'exposure_ev': float(ex.get('exposure_ev', 0.0) or 0.0)}
        # ---- sensors (cameras later, at their spawn steps)
        P = plan(rig, float(a.duration), cameras=not a.no_cameras, faults=self.faults, seed=seed)
        self.P = P
        self._fault_plan_report(P)
        if a.no_cameras and rig['cameras']:
            self._note('Cameras left out (--no-cameras): every annotation\'s visibility is then "1" (0–40 %), as no '
                       'camera saw it.')
        self._spawn_sensors(world, lib)
        cam_docs = [] if a.no_cameras else rig['cameras']
        warm = int(rig['simulation']['warmup_ticks'])
        spawn_at = {}
        for c in cam_docs:
            n, q = int(c['capture']['every_ticks']), int(c['capture']['phase_ticks'])
            spawn_at.setdefault(max(warm + q - n, 1), []).append(c)
        # ---- output
        key_parts = ['vantage', 'carla', rig['project'], rig['variant'], self.report['town'], seed, float(a.duration),
                     int(a.traffic), json.dumps(weather, sort_keys=True)]
        if mode != 'free_drive' or self.faults:        # (a plain drive keeps the tokens it always had)
            key_parts.append(json.dumps({'scenario': self.scen, 'actors': self.actor_list, 'faults': self.faults},
                                        sort_keys=True))
        if getattr(self, 'cosim', None) is not None:   # (and a CARLA-traffic drive too)
            so = dict(self.a.sumo, binary=None)        # (the tokens never depend on where files lie)
            so['net'] = os.path.basename(so['net'])
            key_parts.append(json.dumps({'traffic_source': 'sumo', 'sumo': so}, sort_keys=True))
        run_key = token(*key_parts)
        nus_rows = rig['nuscenes']
        chan_names = {c.channel for c in P['chans'] if c.channel}
        extra = {'sensor_rows': [r for r in nus_rows['sensor'] if r['channel'] in chan_names],
                 'cal_rows': []}
        tok_of = {r['token'] for r in extra['sensor_rows']}
        extra['cal_rows'] = [r for r in nus_rows['calibrated_sensor'] if r['sensor_token'] in tok_of]
        self.rec = Recorder(rig, self.out_dir, P, run_key, extra, bool(rig['output']['nuscenes']),
                            bool(rig['output']['rosbag']), gt=self._gt_spec())
        self._loop(world, warm, spawn_at, cam_docs, rng, t_wall)
        return self.report

    # ---------------------------------------------------- what the bridge owns in the world (the scene: carla_scene.py)
    def _own(self, actor, cat=None):
        """Keep an actor the bridge spawned (destroyed at the end) and give it a ground-truth index (1, 2, … in spawn
        order) and its nuScenes category."""
        self.actors.append(actor)
        self.spawn_index[int(actor.id)] = len(self.spawn_index) + 1
        self.actor_cat[int(actor.id)] = cat or GT.category_of(actor.type_id, getattr(actor, 'attributes', {}) or {})

    @staticmethod
    def _loc_np(loc) -> np.ndarray:
        return np.array([loc.x, loc.y, loc.z], float)

    def _hold(self, vehicle):
        """A vehicle standing still: off the autopilot, hand brake on."""
        try:
            vehicle.apply_control(self.carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
        except Exception:                              # noqa: BLE001 (a vehicle without controls)
            pass

    def _world_of(self, p_vehicle) -> np.ndarray:
        """A point of the ego's vehicle frame in CARLA's world (CARLA axes), now."""
        M = _m(self.ego.get_transform())
        return (M @ np.r_[np.asarray(FR.carla_location(p_vehicle), float) + self.O, 1.0])[:3]

    # ------------------------------------------------------------------ the recording loop
    def _loop(self, world, warm, spawn_at, cam_docs, rng, t_wall):
        rig = self.rig
        rec = self.rec
        R, dt = self.R, self.dt
        N = self.P['ticks']
        lib = world.get_blueprint_library()
        chan_of = {(c.kind, c.doc['tag']): c for c in self.P['chans']}
        for c in self.P['chans']:
            if hasattr(c, 'ticks'):
                c.tick_index = {int(tk): k for k, tk in enumerate(c.ticks)}
        timeout = float(self.a.timeout)
        # global frame: CARLA's world mirrored, shifted so the drive starts at (MAP_MARGIN_M, MAP_MARGIN_M)
        M0 = _mirror(_m(self.ego.get_transform())) @ self.T_actor_ego
        self.offset = np.round(np.array([MAP_MARGIN_M, MAP_MARGIN_M, 0.0]) - np.array([M0[0, 3], M0[1, 3], 0.0]))
        self.G = np.eye(4)
        self.G[:3, 3] = self.offset
        # per-sensor state
        lid_state = {L['tag']: self._new_sweep() for L in rig['lidars']}
        rad_state = {r['tag']: [] for r in rig['radars']}
        cam_pending = {c['tag']: {} for c in cam_docs}
        imu_pending = {}
        imu_bias = {x['tag']: np.random.default_rng([int(self.a.seed), 991, i]).normal(
            0, x['noise']['gyro_bias'], 3) for i, x in enumerate(rig['imus'])}
        imu_rng = {x['tag']: np.random.default_rng([int(self.a.seed), 992, i]) for i, x in enumerate(rig['imus'])}
        self.held = {}                    # (kind, tag) -> the last content written (a freeze repeats it)
        ego_hist = {}
        radar_prev = {}
        frame0 = None
        pool = cf.ThreadPoolExecutor(max_workers=max(1, min(3, os.cpu_count() or 1)))
        cam_jobs = []                     # (future, chan, k, t, T_ego) in submission order
        tf_every = max(1, int(round(R / TF_HZ)))
        gt_ticks = set()
        ref = self.P['ref']
        for t in (ref.stamps if ref.kind == 'lidar' else np.arange(0, N + 1, max(1, int(round(R / 10.0)))) / R):
            gt_ticks.add(int(round(t * R)))
        sample_ticks = {int(round(t * R)): i for i, t in enumerate(self.P['samples'])}
        boxes_at = {}                     # rel tick -> boxes (for keyframe point counts)
        key_ticks = set()
        for c in self.P['chans']:
            if c.kind == 'lidar':
                m = int(c.doc['steps_per_rotation'])
                for k in c.keys:
                    key_ticks.update(range(k * m + 1, (k + 1) * m + 1))
            elif c.kind == 'radar':
                for k in c.keys:
                    end = int(c.ticks[k])
                    start = int(c.ticks[k - 1]) if k > 0 else end - max(int(round(R / float(c.doc['rate_hz']))), 1)
                    key_ticks.update(range(start + 1, end + 1))
        ann_rows, instances = [], {}
        static_boxes = self._static_boxes(world)
        counts_l, counts_r = {}, {}
        perf = {'tick_s': 0.0, 'wait_s': 0.0, 'camera_s': 0.0, 'lidar_s': 0.0, 'ground_truth_s': 0.0}
        cam_frames = {c['tag']: {'expected': 0, 'got': 0, 'unexpected': 0, 'dropped': 0} for c in cam_docs}
        phase_meas = {}
        gt_boxes_at = {}                  # absolute tick -> the objects' boxes for the cameras' ground truth
        self.assoc = {c['tag']: {} for c in cam_docs}
        total = warm + N
        t_rec0 = None
        for i in range(1, total + 1):
            self._check()
            for c in spawn_at.get(i, ()):
                self._spawn_camera(world, lib, c)
            t0 = time.perf_counter()
            self._alive('run')
            frame = self._tick(world, timeout, i >= warm)
            self._alive()
            perf['tick_s'] += time.perf_counter() - t0
            if frame0 is None:
                frame0 = frame - 1                     # tick i ran frame frame0 + i
            snap = world.get_snapshot()
            rel = i - warm
            t = rel * dt
            if rel == 0:
                t_rec0 = time.perf_counter()
            es = snap.find(self.ego.id)
            M_actor = _m(es.get_transform())
            T_ego = self.G @ _mirror(M_actor) @ self.T_actor_ego
            v_world = np.array([es.get_velocity().x, es.get_velocity().y, es.get_velocity().z])
            ego_hist[i] = (M_actor, T_ego, v_world)
            ego_hist.pop(i - 3, None)
            rec.pose(t, T_ego)
            if self.scenario is not None:
                self.scenario.step(rel, t, snap)
            t1 = time.perf_counter()
            items = {}
            for act, kind, doc, idx in self.sensors:
                if kind in ('camera', 'camera_gt', 'dvs', 'dvs_rgb'):     # (event cameras: _event_tick)
                    continue
                key = (kind, doc['tag']) if kind not in ('radar',) else (kind, doc['tag'], idx)
                items[key] = self._get(key, frame, timeout)
            perf['wait_s'] += time.perf_counter() - t1
            if self.ev:
                t4 = time.perf_counter()
                self._event_tick(rel, frame, snap, timeout)
                perf['events_s'] = perf.get('events_s', 0.0) + time.perf_counter() - t4
            boxes = None
            if rel in gt_ticks or rel in key_ticks or rel in sample_ticks:
                boxes = self._boxes(snap, T_ego) + [b for b in static_boxes if self._near(b, T_ego)]
            if boxes is not None and rel in key_ticks:
                boxes_at[rel] = boxes
            # ---- cameras: collect what arrived; wait for the frames due now
            any_due = False
            for c in cam_docs:
                st = cam_pending[c['tag']]
                n = int(c['capture']['every_ticks'])
                spawn_i = max(warm + int(c['capture']['phase_ticks']) - n, 1)
                due = i >= spawn_i and (i - spawn_i) % n == 0
                any_due |= due and 0 <= rel <= N
                if due and 0 <= rel <= N:
                    cam_frames[c['tag']]['expected'] += 1
                self._collect_camera(c, st, frame if due else None, timeout)
            if any_due and self.gt_kinds:
                gt_boxes_at[i] = self._gt_boxes(snap, T_ego)
            for c in cam_docs:
                st = cam_pending[c['tag']]
                n = int(c['capture']['every_ticks'])
                spawn_i = max(warm + int(c['capture']['phase_ticks']) - n, 1)
                nkeys = len(self._view_keys(c))
                for f in sorted(st):
                    if len(st[f]) < nkeys:
                        continue
                    views = st.pop(f)
                    ti = f - frame0
                    tt = (ti - warm) * dt
                    if ti < spawn_i or (ti - spawn_i) % n:
                        cam_frames[c['tag']]['unexpected'] += 1
                    if tt < -1e-9 or tt > float(self.a.duration) + 1e-9:
                        continue
                    ch = chan_of[('camera', c['tag'])]
                    k = int(np.argmin(np.abs(ch.stamps - tt)))
                    if abs(ch.stamps[k] - tt) > dt / 2:
                        self._note(f'{c["tag"]}: a frame at {tt:.4f} s, off its planned times (CARLA\'s schedule).')
                        continue
                    if k in ch.dropped:
                        cam_frames[c['tag']]['dropped'] += 1
                        continue
                    cam_frames[c['tag']]['got'] += 1
                    T_e = ego_hist.get(ti, (None, T_ego))[1]
                    cam_jobs.append((pool.submit(self._camera_frame, c, views, gt_boxes_at.get(ti)), ch, k, tt, T_e))
            for ti in [x for x in gt_boxes_at if x < i - 4 * max([int(c['capture']['every_ticks'])
                                                                  for c in cam_docs] + [1])]:
                gt_boxes_at.pop(ti, None)
            while len(cam_jobs) > MAX_CAMERA_JOBS:     # back-pressure: never more frames in flight than this
                fut, ch, k, tt, T_e = cam_jobs.pop(0)
                t2 = time.perf_counter()
                self._write_camera(ch, k, tt, fut.result(), T_e)
                perf['camera_s'] += time.perf_counter() - t2
            while cam_jobs and cam_jobs[0][0].done():
                fut, ch, k, tt, T_e = cam_jobs.pop(0)
                t2 = time.perf_counter()
                self._write_camera(ch, k, tt, fut.result(), T_e)
                perf['camera_s'] += time.perf_counter() - t2
            # ---- radar steps (the steps before t = 0 that belong to the first scan count too), scans
            for r in rig['radars']:
                Ws = self._sensor_world(M_actor, r)
                p_now = Ws[:3, 3]
                v_rad = (p_now - radar_prev.get(r['tag'], p_now)) / dt
                radar_prev[r['tag']] = p_now
                ch = chan_of[('radar', r['tag'])]
                first = int(ch.ticks[0]) - max(int(round(self.R / float(r['rate_hz']))), 1)
                if rel <= first or i < 3:              # CARLA's first steps after spawning are garbage
                    continue
                det = self._radar_step(r, [items[('radar', r['tag'], zi)] for zi in range(len(r['zones']))], Ws, v_rad,
                                       boxes_at.get(rel), ch.range_bias)
                rad_state[r['tag']].append(det)
                k = ch.tick_index.get(rel)
                if k is not None:
                    merged = self._merge_dets(rad_state[r['tag']])
                    rad_state[r['tag']] = []
                    if k in ch.dropped:
                        continue
                    merged = self._hold_or_keep(('radar', r['tag']), ch, k, merged)
                    rec.radar(ch, k, ch.stamps[k] + ch.offset_s, merged, None if ch.offset_s else T_ego)
                    if k in ch.keys:
                        counts_r[(r['tag'], k)] = merged['counts']
            if rel < 0:
                continue
            # ---- lidar slices
            t3 = time.perf_counter()
            for L in rig['lidars']:
                m = int(L['steps_per_rotation'])
                if rel <= 0:
                    continue
                self._lidar_slice(L, items[('lidar', L['tag'])], lid_state[L['tag']], M_actor,
                                  boxes_at.get(rel), rel, phase_meas, (ego_hist.get(i - 1) or (None,))[0],
                                  items.get(('lidar_sem', L['tag'])), static_boxes)
                if rel % m == 0:
                    k = rel // m - 1
                    ch = chan_of[('lidar', L['tag'])]
                    st = lid_state[L['tag']]
                    if k < len(ch.stamps) and k not in ch.dropped:
                        sw = self._sweep(L, st, ch)
                        sw = self._hold_or_keep(('lidar', L['tag']), ch, k, sw)
                        rec.lidar(ch, k, ch.stamps[k] + ch.offset_s, sw['xyz'], sw['int'], sw['ring'], sw['t'],
                                  None if ch.offset_s else T_ego)
                        if sw.get('lidarseg') is not None:
                            rec.gt_lidar(ch, k, sw['lidarseg'], sw['panoptic'])
                        if k in ch.keys:
                            counts_l[(L['tag'], k)] = dict(st['counts'])
                    lid_state[L['tag']] = self._new_sweep()
            perf['lidar_s'] += time.perf_counter() - t3
            # ---- IMU (one step late: the rate is a central difference), GNSS
            for x in rig['imus']:
                ch = chan_of[('imu', x['tag'])]
                pend = imu_pending.pop(x['tag'], None)
                if pend is not None:                   # the previous step's sample, now its central difference exists
                    self._imu(x, pend, ego_hist, ch, imu_bias[x['tag']], imu_rng[x['tag']])
                if rel in ch.tick_index:
                    imu_pending[x['tag']] = (rel, items[('imu', x['tag'])], i)
                    if i == total:
                        self._imu(x, imu_pending.pop(x['tag']), ego_hist, ch, imu_bias[x['tag']], imu_rng[x['tag']])
            for g in rig['gnss']:
                ch = chan_of[('gnss', g['tag'])]
                k = ch.tick_index.get(rel)
                if k is not None and k not in ch.dropped:
                    m_ = items[('gnss', g['tag'])]
                    fix = self._hold_or_keep(('gnss', g['tag']), ch, k, (m_.latitude, m_.longitude, m_.altitude))
                    rec.gnss(ch, t + ch.offset_s, fix[0], fix[1], fix[2], float(g['sigma_h_m']))
            # ---- tf, odometry, ground truth, annotations
            if rel % tf_every == 0:
                Rb = T_ego[:3, :3]
                v_body = Rb.T @ FR.to_vantage(v_world)
                rec.tf(t, T_ego, v_body, self._rate(ego_hist, i))
            if rel in gt_ticks and boxes is not None:
                rec.ground_truth(t, boxes, 1.5 / max(ref.rate, 1.0))
            if rel in sample_ticks and boxes is not None:
                self._annotate(sample_ticks[rel], t, boxes, T_ego, ann_rows, instances, counts_l, counts_r)
            if i % 4 == 0 or i == total:
                self.progress(0.05 + 0.9 * i / total, f'{max(t, 0.0):.2f} s of {float(self.a.duration):g} s')
        # ---- the rest of the cameras
        for fut, ch, k, tt, T_e in cam_jobs:
            self._write_camera(ch, k, tt, fut.result(), T_e)
        pool.shutdown(wait=True)
        perf['ground_truth_s'] = round(self._gt_seconds, 2)
        for c in cam_docs:
            if cam_pending[c['tag']]:
                self._note(f'{c["tag"]}: {len(cam_pending[c["tag"]])} frame(s) missing a view at the end.')
        if self.ev:
            self._event_finish(timeout)
        self._finish(ann_rows, instances, perf, cam_frames, phase_meas, t_wall, t_rec0)

    def _tidy(self, world):
        """Stop and destroy everything spawned and restore the settings: always, also after an error. The order
        matters: a vehicle still on the traffic manager's autopilot when it is destroyed makes the manager's thread
        touch a dead actor (CARLA then aborts the client), so the vehicles leave the autopilot first, a step lets the
        manager drop them, the sensors stop listening, everything is destroyed, a step completes that, and only then do
        the manager and the world go back to asynchronous mode."""
        dead = []
        self._alive('tidy')
        cs = getattr(self, 'cosim', None)
        if cs is not None:                             # SUMO stopped, CARLA's lights given back (never raises)
            try:
                cs.close(ok=getattr(self, 'report', {}).get('status') == 'ok')
            except Exception:                          # noqa: BLE001 (ending: the run's report is written already)
                pass

        def quiet(fn, *args):
            if dead:                                   # the server stopped answering: nothing more to ask it
                return None
            self._alive()
            try:
                return fn(*args)
            except Exception as e:                     # noqa: BLE001 (tidying up after anything)
                if 'time-out' in str(e) or 'timeout' in str(e).lower():
                    dead.append(str(e))
                return None
        sync = bool(getattr(world.get_settings(), 'synchronous_mode', False)) if quiet(world.get_settings) else False
        tm_port = int(getattr(self.a, 'tm_port', 8000))
        for a in self.actors:                          # walkers' AI controllers stop before anything is destroyed
            if a.type_id.startswith('controller.'):
                quiet(a.stop)
        for a in self.actors:
            if a.type_id.startswith('vehicle.'):
                quiet(a.set_autopilot, False, tm_port)
                if hasattr(a, 'disable_constant_velocity'):
                    quiet(a.disable_constant_velocity)
        if sync:
            quiet(world.tick)
        for act, kind, doc, idx in self.sensors:
            quiet(act.stop)
        for a in reversed(self.actors):
            quiet(a.destroy)
        self.actors = []
        self.sensors = []
        if sync:
            quiet(world.tick)
        if getattr(self, 'tm', None) is not None:
            quiet(self.tm.set_synchronous_mode, False)
        quiet(world.apply_settings, self.original)


def _watchdog(b, stop, life, sigs, timeout):
    """The bridge's watchdog thread: takes SIGINT / SIGTERM (blocked in the main thread, so they arrive even while
    a call into CARLA's client blocks it) and sets the cancel flag; ends the process when the main thread does not
    finish within SIGNAL_GRACE_S of a signal (a second signal: at once), or when the server gives no sign of life for
    twice the timeout while the run talks to it (CARLA's client then hangs in a call: seen when a server crashed).
    run.json says why; what was written is removed (exit 3 cancelled, 4 the server stopped answering)."""
    limit = 2.0 * max(float(timeout), 1.0)
    while life.get('phase') != 'done':
        got = signal.sigtimedwait(sigs, 0.5) if sigs else time.sleep(0.5)
        now = time.monotonic()
        if got is not None:
            if stop['flag']:
                stop['at'] = now - SIGNAL_GRACE_S - 1.0     # a second signal: no more waiting
            else:
                stop['flag'] = True
                stop['at'] = now
        why = None
        if stop['at'] is not None and now - stop['at'] > SIGNAL_GRACE_S:
            why = ('cancelled', 'stopped by a signal; the CARLA server did not answer while tidying up, so it may be '
                                'left in synchronous mode with the run\'s actors (carla_bridge --tidy --port P)')
        elif life.get('phase') in ('setup', 'run', 'tidy') and now - life['t'] > limit:
            why = ('failed', f'the CARLA server stopped answering (no reply for {limit:g} s): the run was aborted; the '
                             'server may be left in synchronous mode with its actors (carla_bridge --tidy --port P)')
        if why is None:
            continue
        status, msg = why
        try:
            if getattr(b, 'cosim', None) is not None:
                b.cosim.kill()
        except Exception:                              # noqa: BLE001 (stopping after a failure: SUMO may be gone)
            pass
        try:
            if b.rec is not None:
                b.rec.cleanup()
            b.report.update(status=status, error=msg, notes=b.notes, server_stopped=status == 'failed')
            _write_json(os.path.join(b.out_dir, 'run.json'), b.report)
        except Exception:                              # noqa: BLE001 (ending regardless)
            pass
        print(f'{"Cancelled" if status == "cancelled" else "Failed"}: {msg}', file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(3 if status == 'cancelled' else 4)


# =========================================================================== tidying a server after a killed bridge
def _role(actor) -> str:
    try:
        return str((getattr(actor, 'attributes', None) or {}).get('role_name', ''))
    except Exception:                                  # noqa: BLE001
        return ''


def tidy_server(carla, host: str, port: int, timeout: float = 20.0) -> dict:
    """After a bridge was killed (SIGKILL, its memory cap) the server stays in synchronous mode with its actors: this
    stops and destroys what a bridge spawned and nothing else — the sensors named ROLE_SENSOR, the vehicles, walkers
    and props whose role name starts with ROLE_PREFIX, a 'hero' only when it carries such a sensor, the AI controllers
    of those walkers — and puts the world back in asynchronous mode (variable step). Returns what it did."""
    client = carla.Client(host, int(port))
    client.set_timeout(float(timeout))
    world = client.get_world()
    # a client knows the actors from the world snapshots it is sent, and a synchronous server nobody ticks sends none:
    # measured on 0.9.16, a fresh client listed 0 of the 51 actors a killed bridge left. One step first.
    if world.get_settings().synchronous_mode:
        world.tick()
    else:
        world.wait_for_tick()
    acts = list(world.get_actors())

    def quiet(fn, *args):
        try:
            return fn(*args)
        except Exception:                              # noqa: BLE001
            return None
    sensors = [a for a in acts if a.type_id.startswith('sensor.') and _role(a) == ROLE_SENSOR]
    egos = {a.parent.id for a in sensors if getattr(a, 'parent', None) is not None and _role(a.parent) == 'hero'}
    mine = [a for a in acts if not a.type_id.startswith(('sensor.', 'controller.')) and
            (_role(a).startswith(ROLE_PREFIX) or a.id in egos)]
    walkers = {a.id for a in mine if a.type_id.startswith('walker.')}
    ctrls = [a for a in acts if a.type_id.startswith('controller.') and getattr(a, 'parent', None) is not None and
             a.parent.id in walkers]
    st = world.get_settings()
    sync = bool(st.synchronous_mode)
    for c in ctrls:
        quiet(c.stop)
    for a in mine:
        if a.type_id.startswith('vehicle.'):
            quiet(a.set_autopilot, False)
    for s in sensors:
        quiet(s.stop)
    if sync:
        quiet(world.tick)
    gone = sum(1 for a in ctrls + sensors + mine if quiet(a.destroy))
    if any(_role(a) == ROLE_SUMO for a in mine):       # a SUMO run may have frozen the lights: CARLA runs them again
        for tl in [a for a in acts if a.type_id == 'traffic.traffic_light' and hasattr(a, 'freeze')]:
            quiet(tl.freeze, False)
    if sync:
        quiet(world.tick)
    st = world.get_settings()
    st.synchronous_mode = False
    st.fixed_delta_seconds = None
    world.apply_settings(st)
    return {'destroyed': gone, 'sensors': len(sensors), 'controllers': len(ctrls),
            'vehicles': sum(1 for a in mine if a.type_id.startswith('vehicle.')), 'walkers': len(walkers),
            'props': sum(1 for a in mine if a.type_id.startswith('static.')), 'was_synchronous': sync,
            'synchronous': False}


# =========================================================================== command line
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m vantage.sim.carla_bridge',
                                 description='Run a Vantage rig (sim_rig.json from core.simrig) in CARLA and record it '
                                             'as a nuScenes folder and a ROS 2 bag.')
    ap.add_argument('rig', nargs='?', help='sim_rig.json (sim_remap.npz next to it)')
    ap.add_argument('out', nargs='?', help='output folder (nuscenes/, rosbag/, dataset.json, run.json)')
    ap.add_argument('--render-budget-mpx', type=float, default=RENDER_BUDGET_MPX, metavar='MPX',
                    help='refuse a run whose cameras render more megapixels per frame (images and ground truth) than '
                         f'this (default {RENDER_BUDGET_MPX:g}: a 0.9.16 server under 12 GB crashed at 306); 0: no limit')
    ap.add_argument('--tidy', action='store_true',
                    help='no run: after a bridge was killed, destroy what bridges spawned on the server at --port (only '
                         'those) and put it back in asynchronous mode')
    ap.add_argument('--town', default=None, help='CARLA map (default: the rig\'s)')
    ap.add_argument('--weather', default=None, help='a CARLA weather preset (ClearNoon …) or "rig" for the rig\'s '
                                                    'mapped Vantage condition (default: the rig\'s)')
    ap.add_argument('--duration', type=float, default=None, help='seconds recorded (default: the rig\'s)')
    ap.add_argument('--traffic', type=int, default=None, help='other vehicles on autopilot (default: the rig\'s)')
    ap.add_argument('--seed', type=int, default=None, help='spawn choices and the traffic manager (default: the rig\'s)')
    ap.add_argument('--vehicle', default=None, help='the ego\'s CARLA blueprint (default: the rig\'s choice)')
    ap.add_argument('--warmup', type=float, default=None, help='seconds of traffic before recording')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=None, help='the server\'s RPC port (default: the rig\'s, 2000)')
    ap.add_argument('--tm-port', type=int, default=None, help='the traffic manager\'s port (default: the rig\'s, 8100)')
    ap.add_argument('--timeout', type=float, default=60.0, help='seconds to wait for the server or a sensor')
    ap.add_argument('--no-cameras', action='store_true', help='leave the cameras out (a server without rendering)')
    ap.add_argument('--keep-vignette', action='store_true',
                    help='keep Unreal\'s vignette in every pinhole view (seams where a fisheye\'s views meet)')
    ap.add_argument('--progress-json', action='store_true', help='progress as JSON lines on stdout')
    ap.add_argument('--ground-truth', default=None, metavar='LIST',
                    help='ground truth to record: a comma list of semantic, instance, range, lidar_labels, or "none" '
                         '(default: the rig\'s, all of them)')
    ap.add_argument('--faults', default=None, metavar='FAULTS.json',
                    help='inject faults: a JSON list of {"tag", "kind", ...} (kinds: ' + ', '.join(FAULT_KINDS) +
                         '); "none" for none (default: the rig\'s)')
    ap.add_argument('--scenario', default=None, choices=list(SCENARIOS),
                    help='a built-in scenario (default: the rig\'s, free_drive)')
    ap.add_argument('--scenario-params', default=None, metavar='JSON', help='the scenario\'s parameters as a JSON '
                                                                            'object (the rest: their defaults)')
    ap.add_argument('--actors', default=None, metavar='ACTORS.json',
                    help='an actors scene: the ego still with these actors around it, no traffic (a JSON list of '
                         '{"id", "kind", "pose": {"x", "y", "z", "yaw"}} in the ego\'s vehicle frame); "none" for none')
    ap.add_argument('--walkers', type=int, default=None, metavar='N',
                    help='pedestrians walking the sidewalks on CARLA\'s walker AI (default: the rig\'s, 0; not in an '
                         'actors scene or the parked scenario)')
    ap.add_argument('--spawn-point', type=int, default=None, metavar='N',
                    help='the ego\'s spawn point (default: the rig\'s; −1: chosen by the seed, on a straight road '
                         'for a scenario or an actors scene)')
    ap.add_argument('--traffic-source', default=None, choices=list(TRAFFIC_SOURCES),
                    help='who drives the other vehicles: CARLA\'s traffic manager or SUMO co-simulated in lockstep '
                         '(default: the rig\'s, carla)')
    ap.add_argument('--sumo-net', default=None, metavar='FILE',
                    help='SUMO traffic: "auto" (CARLA\'s bundled net for Town01, 04, 05, else generated from the map), '
                         '"generate", or a .net.xml or .sumocfg (default: the rig\'s)')
    ap.add_argument('--sumo-cache', default=None, metavar='DIR',
                    help='SUMO traffic: where nets generated from a map\'s OpenDRIVE are cached (default: the working '
                         'folder\'s sumo-nets)')
    ap.add_argument('--carla-root', default=None, metavar='DIR',
                    help='SUMO traffic: the CARLA folder holding Co-Simulation/Sumo (default: found next to this '
                         'Python\'s environment)')
    return ap


def _load_json_arg(value, what):
    """A JSON argument: a file path or inline JSON."""
    if value is None:
        return None
    if isinstance(value, str) and os.path.isfile(value):
        with open(value, encoding='utf-8') as fh:
            return json.load(fh)
    try:
        return json.loads(value)
    except ValueError as e:
        raise ValueError(f'{what}: neither a file nor JSON ({e}).') from None


def resolve_args(a, rig: dict):
    """Fill the arguments left out from the rig's scenario and server settings."""
    sc = rig['scenario']
    srv = rig.get('server', {})
    a.duration = float(a.duration if a.duration is not None else sc['duration_s'])
    a.traffic = int(a.traffic if a.traffic is not None else sc['traffic'])
    a.walkers = max(0, min(int(a.walkers if a.walkers is not None else sc.get('walkers', 0)), 300))
    a.seed = int(a.seed if a.seed is not None else sc['seed'])
    a.port = int(a.port if a.port is not None else srv.get('port', 2000))
    a.tm_port = int(a.tm_port if a.tm_port is not None else srv.get('tm_port', 8100))
    if a.weather is None and sc.get('weather') and sc['weather'] not in ('project',) and \
            not str(sc['weather']).startswith('vantage:'):
        a.weather = sc['weather']
    # ground truth, faults, the scenario, an actors scene: the command line over the rig's
    gt = clean_ground_truth(rig.get('ground_truth', {}))
    if a.ground_truth is not None:
        want = {x.strip() for x in str(a.ground_truth).split(',') if x.strip()}
        unknown = want - set(GT_KEYS) - {'none', 'all'}
        if unknown:
            raise ValueError(f'--ground-truth: unknown {", ".join(sorted(unknown))} (one of {", ".join(GT_KEYS)}).')
        gt = {k: ('all' in want or k in want) and 'none' not in want for k in GT_KEYS}
    a.gt = gt
    kinds = {c['tag']: 'camera' for c in rig.get('cameras', [])}
    kinds.update({x['tag']: k for k, key in (('lidar', 'lidars'), ('radar', 'radars'), ('imu', 'imus'),
                                             ('gnss', 'gnss')) for x in rig.get(key, [])})
    if a.faults is not None and str(a.faults).strip().lower() == 'none':
        raw = []
    else:
        raw = _load_json_arg(a.faults, '--faults') if a.faults is not None else rig.get('faults', [])
    a.fault_list, bad = clean_faults(raw, kinds)
    if bad:
        raise ValueError('Faults: ' + ' '.join(bad))
    params = _load_json_arg(a.scenario_params, '--scenario-params') if a.scenario_params is not None else None
    name = a.scenario or sc.get('name', 'free_drive')
    if params is None:
        params = sc.get('params', {}) if name == sc.get('name', 'free_drive') else {}
    a.scen, bad = clean_scenario(name, params)
    if bad:
        raise ValueError('Scenario: ' + ' '.join(bad))
    if a.actors is not None and str(a.actors).strip().lower() == 'none':
        items = []
    else:
        items = _load_json_arg(a.actors, '--actors') if a.actors is not None else \
            (rig.get('actors') or {}).get('items', [])
    a.actor_list, bad = clean_actors(items)
    if bad:
        raise ValueError('Actors: ' + ' '.join(bad))
    if a.spawn_point is None:
        a.spawn_point = int((rig.get('actors') or {}).get('spawn_point', -1))
    # who drives the traffic: the rig's traffic_source block (absent: CARLA's traffic manager), the command line over it
    ts = rig.get('traffic_source') or {}
    src = getattr(a, 'traffic_source', None) or ts.get('source') or 'carla'
    if getattr(a, 'sumo_net', None) and not getattr(a, 'traffic_source', None):
        src = 'sumo'                                   # (--sumo-net alone asks for SUMO traffic)
    if src not in TRAFFIC_SOURCES:
        raise ValueError(f'Traffic source {src!r}: one of {", ".join(TRAFFIC_SOURCES)}.')
    a.traffic_source = src
    if src == 'sumo':
        from . import sumo_cosim as SUMO
        d = dict(ts.get('sumo') or {})
        if getattr(a, 'sumo_net', None):
            n = str(a.sumo_net)
            d['net'] = n if n in SUMO.NET_CHOICES else os.path.abspath(os.path.expanduser(n))
        a.sumo, bad = SUMO.clean_sumo(d)
        if bad:
            raise ValueError('SUMO: ' + '; '.join(bad) + '.')
    else:
        a.sumo = None
    return a


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.tidy:
        if a.port is None:
            print('Failed: --tidy needs --port (the server to tidy).', file=sys.stderr)
            return 2
        import carla
        try:
            res = tidy_server(carla, a.host, a.port, a.timeout)
        except Exception as e:                         # noqa: BLE001
            print(f'Failed: {type(e).__name__}: {e}', file=sys.stderr)
            return 2
        print(json.dumps(res), flush=True)
        return 0
    if not a.rig or not a.out:
        print('Failed: a rig file and an output folder are needed (or --tidy).', file=sys.stderr)
        return 2
    try:
        rig, remaps = load_rig(a.rig)
        resolve_args(a, rig)
        mpx = render_mpx(rig, a)
        if a.render_budget_mpx > 0 and mpx > a.render_budget_mpx:
            raise ValueError(f'the cameras would render {mpx:.0f} Mpx per frame (images and ground truth), over the '
                             f'budget of {a.render_budget_mpx:g} (a 0.9.16 server capped at 12 GB crashed at 306): '
                             'lower the image size, record fewer cameras\' ground truth, or raise --render-budget-mpx '
                             'for a bigger server')
    except (OSError, ValueError) as e:
        print(f'Failed: {e}', file=sys.stderr)
        return 2
    stop = {'flag': False, 'at': None}
    life = {'t': time.monotonic(), 'phase': 'setup'}
    sigs = {signal.SIGINT, signal.SIGTERM}
    waited = hasattr(signal, 'pthread_sigmask') and hasattr(signal, 'sigtimedwait')
    if waited:                                         # taken by the watchdog thread, even while CARLA's call blocks
        signal.pthread_sigmask(signal.SIG_BLOCK, sigs)  # (before carla's own threads start: they inherit it)
    else:
        def on_signal(*_):
            stop['flag'] = True
            stop['at'] = time.monotonic()
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
    last = [0.0]

    def progress(f, text=''):
        now = time.monotonic()
        if f < 1.0 and now - last[0] < 0.25:
            return
        last[0] = now
        if a.progress_json:
            print(json.dumps({'progress': round(float(f), 4), 'text': text}), flush=True)
        else:
            print(f'{100 * f:5.1f} %  {text}', flush=True)
    import carla
    b = Bridge(carla, rig, remaps, a.out, a, progress, lambda: stop['flag'])
    b.life = life
    os.makedirs(b.out_dir, exist_ok=True)
    # a start marker: a run killed from here on leaves 'running', never an earlier run's report (and the fleet twin's
    # watch folder dates drives by recorded_utc)
    b.started_utc = _utc_now()
    _write_json(os.path.join(b.out_dir, 'run.json'), {'schema': RUN_SCHEMA, 'status': 'running',
                                                      'recorded_utc': {'start': b.started_utc}})
    import threading
    threading.Thread(target=_watchdog, args=(b, stop, life, sigs if waited else None, float(a.timeout)),
                     daemon=True).start()
    try:
        rep = b.run()
    except Cancelled:
        if b.rec is not None:
            b.rec.cleanup()
        b.report.update(status='cancelled', notes=b.notes)
        _write_json(os.path.join(b.out_dir, 'run.json'), b.report)
        print('Cancelled: what was written is removed.', file=sys.stderr)
        life['phase'] = 'done'
        return 3
    except Exception as e:                             # noqa: BLE001 (reported to the caller in run.json)
        if b.rec is not None:
            b.rec.cleanup()
        b.report.update(status='failed', error=f'{type(e).__name__}: {e}', notes=b.notes)
        _write_json(os.path.join(b.out_dir, 'run.json'), b.report)
        print(f'Failed: {type(e).__name__}: {e}', file=sys.stderr)
        life['phase'] = 'done'
        return 2
    life['phase'] = 'done'
    c = rep.get('counts', {})
    gt = (f', ground truth for {c["gt_frames"]} camera frames ({c.get("gt_objects", 0)} objects) and '
          f'{c.get("lidarseg", 0)} lidar sweeps') if c.get('gt_frames') or c.get('lidarseg') else ''
    print(f'Recorded {rep["scene"]["duration_s"]:g} s: {c.get("sample_data", 0)} sample_data, '
          f'{c.get("bag_messages", 0)} bag messages, {c.get("annotations", 0)} annotations{gt} into {b.out_dir} '
          f'({rep["performance"]["wall_s"]:.0f} s).', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
