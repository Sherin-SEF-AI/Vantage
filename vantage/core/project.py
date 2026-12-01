"""Project data model and .vantage persistence (zip: project.json + mesh.npz + thumb.png)."""
from __future__ import annotations

import copy
import io
import json
import math
import numbers
import os
import time
import uuid
import zipfile
from dataclasses import dataclass, field, asdict

import numpy as np

from .lens import Module, Lens, builtin_modules, builtin_lenses, merge_builtins
from .mesh import Mesh, Part, Zone
from .sensors import SensorModel, builtin_sensor_models, KINDS as SENSOR_KINDS
from . import credentials as _credentials

FORMAT_VERSION = 2                 # the format's number: a newer one is refused, an older one goes through migrate()
MAX_CAMERAS = 8                    # the default platform's camera ports, and the colour slots; a project's own limit
                                   # is Project.max_cameras() (core.platforms: its units' ports, at most the ceiling)
HARD_MAX_CAMERAS = 32              # no variant holds more, whatever the platforms offer (core.platforms has the same)
FRAME_PRESETS = {
    'rear_axle': 'ISO 8855 · rear axle',
    'front_axle': 'ISO 8855 · front axle',
    'front_bumper': 'ISO 8855 · front bumper',
    'centre': 'ISO 8855 · vehicle centre',
    'custom': 'Custom…',
}


def new_uid() -> str:
    return uuid.uuid4().hex[:10]


def _coerce(obj, what: str, floats=(), ints=(), heal=None) -> None:
    """Make the numeric fields of a camera or sensor read from a file numbers: a number given as text ('1.25') is
    converted, anything else raises ValueError naming the entity and the field, so a hand-edited value never reaches
    the geometry as a string. heal: an object whose value replaces a field that is not finite (None: that raises
    too)."""
    for k in floats + ints:
        v = getattr(obj, k)
        t = type(v)
        if t is float:
            f = v
        elif t is int:
            f = float(v)
        elif t is str:
            try:
                f = float(v.strip())
            except ValueError:
                f = None
        elif isinstance(v, numbers.Real) and not isinstance(v, bool):      # numpy scalars and the like
            f = float(v)
        else:
            f = None
        if f is None:
            raise ValueError(f'{what} {getattr(obj, "tag", "")!r}: {k} must be a number, not {v!r}')
        if not math.isfinite(f):
            if heal is None:
                raise ValueError(f'{what} {getattr(obj, "tag", "")!r}: {k} must be a finite number, not {v!r}')
            f = float(getattr(heal, k))
        if k in ints:
            if f != int(f):
                raise ValueError(f'{what} {getattr(obj, "tag", "")!r}: {k} must be a whole number, not {v!r}')
            if t is not int:
                setattr(obj, k, int(f))
        elif t is not float or f != v:
            setattr(obj, k, f)


def _finite_number(v) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))


def _heal(obj, default, ranges: dict, choices: dict | None = None) -> None:
    """Settings read from a file, made usable: a field of ranges {name: (low, high)} (None: unbounded) that is not a
    finite number within them, or one written as text that is not, takes default's value; a number written as text
    is converted. A field of choices {name: (words, …)} that is not one of them takes the default too. Unlike
    _coerce (cameras and sensors: a wrong pose must not pass unnoticed) nothing raises: these are settings with a
    sensible default."""
    for k, (lo, hi) in ranges.items():
        v = getattr(obj, k)
        if isinstance(v, str):
            try:
                v = float(v.strip())
            except ValueError:
                v = None
        ok = _finite_number(v) and (lo is None or v >= lo) and (hi is None or v <= hi)
        setattr(obj, k, float(v) if ok and type(v) is not int else v if ok else getattr(default, k))
    for k, words in (choices or {}).items():
        if getattr(obj, k) not in words:
            setattr(obj, k, getattr(default, k))


# ---------------------------------------------------------------- entities
@dataclass
class Camera:
    uid: str = field(default_factory=new_uid)
    tag: str = 'C'
    name: str = 'Camera'
    location: str = ''
    slot: int = 0                      # colour slot 0..7 (follows the camera, never the order)
    x: float = 0.0
    y: float = 0.0
    z: float = 1.0
    yaw: float = 0.0
    pitch: float = 30.0
    roll: float = 0.0
    module_id: str = 'sturdecam31'
    lens_id: str = 'h05r2'
    port: int = 0                      # camera port, 0 = unassigned: 1..n counted through the compute units in order
                                       # (core.platforms.layout names its unit and deserializer)
    sync: str = 'A'
    cable_m: float = 3.0
    standoff_mm: float = 12.0
    bracket: str = 'Flat plate · 25 mm'
    snap_normal: bool = True
    locked: bool = False
    visible: bool = True
    link_uid: str = ''                 # mirrored partner
    route_extra_m: float = 0.0
    route_note: str = ''
    calib: dict = field(default_factory=dict)   # unit calibration (core.calib record); overrides the lens model
    mode_id: str = ''                  # the module's sensor mode it records in (core.sensor_modes), '' = full frame
    mode_y0_px: int = -1               # the mode window's first row on the full frame, -1 = the mode's own

    def pos(self):
        return np.array([self.x, self.y, self.z])

    def to_dict(self):
        d = asdict(self)
        for k, v in (('mode_id', ''), ('mode_y0_px', -1)):     # the full frame is written as it always was
            if d[k] == v:
                del d[k]
        return d

    @staticmethod
    def from_dict(d):
        """A camera from its saved fields (unknown keys are ignored). A number written as text is converted; a field
        that is not a finite number raises ValueError naming the camera and the field."""
        known = Camera.__dataclass_fields__.keys()
        c = Camera(**{k: v for k, v in d.items() if k in known})
        _coerce(c, 'Camera', _CAMERA_FLOATS, _CAMERA_INTS)
        c.mode_id = c.mode_id.strip() if isinstance(c.mode_id, str) else ''
        c.mode_y0_px = max(-1, c.mode_y0_px)
        return c


_CAMERA_FLOATS = ('x', 'y', 'z', 'yaw', 'pitch', 'roll', 'cable_m', 'standoff_mm', 'route_extra_m')
_CAMERA_INTS = ('slot', 'port', 'mode_y0_px')
_SENSOR_FLOATS = ('x', 'y', 'z', 'yaw', 'pitch', 'roll', 'phase_deg')


@dataclass
class Sensor:
    """A lidar, radar, GNSS antenna or IMU of the rig, in the vehicle frame (core.sensors has the conventions). The
    position is its optical centre (a GNSS antenna's phase centre, an IMU's axis origin); yaw/pitch/roll as a camera's,
    pitch positive down."""
    uid: str = field(default_factory=new_uid)
    tag: str = 'L1'
    name: str = 'Lidar'
    kind: str = 'lidar'                # lidar | radar | gnss | imu
    model_id: str = 'ouster_os1_128'
    x: float = 1.5
    y: float = 0.0
    z: float = 1.6
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    phase_deg: float = 0.0             # spinning lidar: sensor-frame azimuth it faces at the top of each sync period
    port: str = ''                     # network port or link on the recorder
    visible: bool = True
    locked: bool = False

    def pos(self):
        return np.array([self.x, self.y, self.z])

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        """A sensor from its saved fields (unknown keys are ignored). A number written as text is converted and a
        number that is not finite takes the default (as before); a field that is not a number at all raises
        ValueError naming the sensor and the field."""
        known = Sensor.__dataclass_fields__.keys()
        s = Sensor(**{k: v for k, v in d.items() if k in known})
        s.kind = s.kind if s.kind in SENSOR_KINDS else 'lidar'
        _coerce(s, 'Sensor', _SENSOR_FLOATS, heal=_SENSOR_DEFAULT)
        s.phase_deg %= 360.0
        if not 0.0 <= s.phase_deg < 360.0:           # -1e-20 % 360 rounds to 360.0: keep it inside [0, 360), so that
            s.phase_deg = 0.0                        # a saved sensor reads back the same
        return s


_SENSOR_DEFAULT = Sensor(uid='')


def mirror_props(src: Camera, dst: Camera, keys):
    for k in keys:
        if k == 'y':
            dst.y = -src.y
        elif k == 'yaw':
            dst.yaw = -src.yaw
        elif k == 'roll':
            dst.roll = -src.roll
        elif k in ('x', 'z', 'pitch', 'module_id', 'lens_id', 'standoff_mm', 'bracket', 'snap_normal', 'cable_m',
                   'mode_id', 'mode_y0_px'):
            # not the trigger line ('sync'): partners on opposite sides are swept at different times
            setattr(dst, k, getattr(src, k))


@dataclass
class Variant:
    uid: str = field(default_factory=new_uid)
    name: str = 'Variant'
    note: str = ''
    cameras: list = field(default_factory=list)
    sensors: list = field(default_factory=list)     # lidars, radars, GNSS antennas and IMUs (Sensor)
    seams: dict = field(default_factory=dict)       # 'uidA|uidB' -> angle deg (manual)
    blend_m: float = 0.20
    created: float = field(default_factory=time.time)

    def cam(self, uid):
        for c in self.cameras:
            if c.uid == uid:
                return c
        return None

    def by_tag(self, tag):
        for c in self.cameras:
            if c.tag == tag:
                return c
        return None

    def sensor(self, uid):
        for s in self.sensors:
            if s.uid == uid:
                return s
        return None

    def tags(self) -> set:
        """Every tag in use, cameras and sensors."""
        return {c.tag for c in self.cameras} | {s.tag for s in self.sensors}

    def free_slot(self):
        used = {c.slot for c in self.cameras}
        for i in range(MAX_CAMERAS):
            if i not in used:
                return i
        return 0

    def to_dict(self):
        return {'uid': self.uid, 'name': self.name, 'note': self.note, 'cameras': [c.to_dict() for c in self.cameras],
                'sensors': [s.to_dict() for s in self.sensors],
                'seams': dict(self.seams), 'blend_m': self.blend_m, 'created': self.created}

    @staticmethod
    def from_dict(d):
        v = Variant(uid=d.get('uid', new_uid()), name=d.get('name', 'Variant'), note=d.get('note', ''),
                    cameras=[Camera.from_dict(c) for c in d.get('cameras', [])],
                    sensors=[Sensor.from_dict(x) for x in d.get('sensors', [])], seams=dict(d.get('seams', {})),
                    blend_m=float(d.get('blend_m', 0.2)), created=float(d.get('created', time.time())))
        return v


@dataclass
class ROI:
    mode: str = 'offset'               # 'offset' | 'polygon'
    distance: float = 2.0
    measured_from: str = 'outline'     # 'outline' | 'bbox'
    corners: str = 'round'             # 'round' | 'square'
    exclude_under_body: bool = True
    polygon: list = field(default_factory=list)   # [(x, y), ...]

    def to_dict(self):
        d = asdict(self)
        d['polygon'] = [list(p) for p in self.polygon]
        return d

    @staticmethod
    def from_dict(d):
        """The ROI from its saved fields. Junk a hand-edited file can hold takes the default: a distance that is not a
        finite number of metres ≥ 0, a word that is not one of the choices; a polygon corner that is not a pair of
        numbers is dropped."""
        r = ROI(**{k: v for k, v in d.items() if k in ROI.__dataclass_fields__})
        _heal(r, ROI(), {'distance': (0.0, None)},
              {'mode': ('offset', 'polygon'), 'measured_from': ('outline', 'bbox'), 'corners': ('round', 'square')})
        r.exclude_under_body = r.exclude_under_body if isinstance(r.exclude_under_body, bool) else True
        poly = r.polygon if isinstance(r.polygon, (list, tuple)) else []
        r.polygon = [tuple(p) for p in poly if isinstance(p, (list, tuple)) and len(p) == 2
                     and all(_finite_number(x) for x in p)]
        return r


@dataclass
class Target:
    uid: str = field(default_factory=new_uid)
    name: str = 'T1'
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    pattern: str = 'checkerboard'      # checkerboard | charuco | aprilgrid
    rows: int = 6
    cols: int = 6
    square_mm: float = 100.0

    @property
    def size_m(self):
        return (self.cols * self.square_mm / 1000.0, self.rows * self.square_mm / 1000.0)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Target(**{k: v for k, v in d.items() if k in Target.__dataclass_fields__})


@dataclass
class RigPart:
    """A solid of the data-collection rig on the vehicle (roof rack, sensor mast, crossbar, enclosure), in the vehicle
    frame. It blocks cameras like the body does (occludes) and cameras can be placed on it (mountable)."""
    uid: str = field(default_factory=new_uid)
    name: str = 'Rig part'
    kind: str = 'box'                  # box | cylinder (vertical) | bar (horizontal, along y before yaw)
    x: float = 0.0                     # centre, m
    y: float = 0.0
    z: float = 1.6
    length: float = 0.4                # box: along x; bar: its length
    width: float = 0.4                 # box: along y
    height: float = 0.2                # box, cylinder: along z
    radius: float = 0.05               # cylinder, bar
    yaw: float = 0.0                   # degrees about z
    occludes: bool = True
    mountable: bool = True
    visible: bool = True

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return RigPart(**{k: v for k, v in d.items() if k in RigPart.__dataclass_fields__})


@dataclass
class Obstacle:
    uid: str = field(default_factory=new_uid)
    name: str = 'Pole'
    x: float = 0.0
    y: float = 0.0
    height: float = 1.0
    radius: float = 0.05

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Obstacle(**{k: v for k, v in d.items() if k in Obstacle.__dataclass_fields__})


@dataclass
class ECU:
    """The rig's compute: the first unit's own figures, the platform it is (core.platforms: its deserializers,
    Ethernet ports, power and storage) and any further units. With no platform named it is the default one, the
    Jetson AGX Orin with 2 × 4-port GMSL2 these figures describe."""
    name: str = 'Jetson AGX Orin'
    location: str = 'Centre console, under the rear seat'
    x: float = 1.00
    y: float = 0.0
    z: float = 0.35
    ports: int = 8                      # the first unit's camera ports (total_ports() counts every unit's)
    route_factor: float = 1.08          # routing slack over the Manhattan length
    service_loop_m: float = 0.25
    link_gbps: float = 6.0              # GMSL2 forward channel per camera link
    csi_gbps_per_deser: float = 10.0    # deserializer CSI-2 output: 4 lanes x 2.5 Gbps
    bpp: int = 16                       # YUV 4:2:2 output
    overhead: float = 1.10              # blanking and protocol overhead on the pixel payload
    platform: str = ''                  # the first unit's platform id (core.platforms); '' = the default platform
    platform_synced: str = ''           # the platform whose figures ports, link_gbps and csi_gbps_per_deser were taken
                                        # from (Vantage sets it). Equal to `platform`: a figure that differs from the
                                        # platform's is an edit and wins. Not equal (a hand-edited file, a field set on
                                        # its own): the three are stale and the platform's figures apply
    platforms: dict = field(default_factory=dict)   # the project's own platforms: id -> Platform.to_dict()
    units: list = field(default_factory=list)       # further units: [{'name', 'platform', 'location', 'x', 'y', 'z'}]

    def deserializer(self, port: int) -> str:
        """A camera port in words ('deserializer A, link 1'; with the unit's name when there are several)."""
        try:
            port = int(port)
        except (TypeError, ValueError):
            return '—'
        if port <= 0:
            return '—'
        from . import platforms
        return platforms.port_label(self, port)

    def total_ports(self) -> int:
        """Camera ports over every compute unit."""
        from . import platforms
        return platforms.total_ports(self)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        """The record from its saved fields (unknown keys are ignored). A record whose platform is not the one its
        figures were taken from (platform_synced: a hand-edited file names a platform and leaves the rest) takes ports,
        link_gbps and csi_gbps_per_deser from the platform, and its name when the record has none."""
        d = d if isinstance(d, dict) else {}
        e = ECU(**{k: v for k, v in d.items() if k in ECU.__dataclass_fields__})
        e.platform = e.platform.strip() if isinstance(e.platform, str) else ''
        e.platform_synced = e.platform_synced.strip() if isinstance(e.platform_synced, str) else ''
        e.platforms = {str(k): v for k, v in e.platforms.items() if isinstance(v, dict)} \
            if isinstance(e.platforms, dict) else {}
        e.units = [dict(u) for u in e.units if isinstance(u, dict)] if isinstance(e.units, (list, tuple)) else []
        if e.platform != e.platform_synced:
            from . import platforms
            if platforms.find(e, e.platform) is not None:      # (an unknown id stays as it is: the study reports it)
                platforms.sync_record(e, ('ports', 'link_gbps', 'csi_gbps_per_deser') + (() if 'name' in d else
                                                                                         ('name',)))
        return e


@dataclass
class AnalysisSettings:
    cell_m: float = 0.05
    min_density: float = 3.0
    target_density: float = 5.0
    live: bool = True
    heatmap: str = 'none'              # none | coverage | density | redundancy
    obstacle_mode: str = 'ground'      # ground | pole05 | pole10 | child
    tol_deg: float = 5.0
    tol_mm: float = 100.0
    load_cases: list = field(default_factory=list)   # [[name, front drop mm, rear drop mm], ...]
    bowl: dict = field(default_factory=dict)          # 3D surround-view bowl shape (core.bowl.BowlShape fields)
    volume: dict = field(default_factory=dict)        # blind volume study (core.volume.VolumeSettings fields)
    guidelines: dict = field(default_factory=dict)    # parking guidelines (core.guidelines.GuidelineSettings fields)
    stitched: dict = field(default_factory=dict)      # standing objects in the stitched view (core.stitched_objects.Settings)
    assistant: dict = field(default_factory=dict)     # the assistant's project brief: {'brief': text}
    perception: dict = field(default_factory=dict)    # perception range study (core.perception.PerceptionSettings)
    sensor_coverage: dict = field(default_factory=dict)   # lidar and radar coverage (core.sensor_coverage)
    timing: dict = field(default_factory=dict)        # sync and timing plan (core.timing)
    recording: dict = field(default_factory=dict)     # recording budget (core.recording)
    gnss: dict = field(default_factory=dict)          # GNSS and IMU study (core.gnss)
    power: dict = field(default_factory=dict)         # power budget (core.power)
    compute_links: dict = field(default_factory=dict)  # compute and links (core.platforms.ComputeLinksSettings)
    exposure: dict = field(default_factory=dict)      # sun glare and dirt exposure (core.exposure)
    brackets: dict = field(default_factory=dict)      # mount bracket generator (core.brackets)
    dataset: dict = field(default_factory=dict)       # synthetic sample dataset (core.dataset)
    lidar_calib: dict = field(default_factory=dict)   # lidar-camera calibration (core.lidar_calib)
    drivelog: dict = field(default_factory=dict)      # drive-log check (core.drivelog)
    requirements: dict = field(default_factory=dict)  # requirements scorecard (core.requirements)
    housings: dict = field(default_factory=dict)      # sensor housings as camera occluders (core.housings)
    asbuilt: dict = field(default_factory=dict)       # as-built check against a recording (core.asbuilt)
    suspension: dict = field(default_factory=dict)    # suspension and loads for the load cases (core.suspension)
    critical: dict = field(default_factory=dict)      # critical targets and mounting envelopes (core.critical)
    terrain: dict = field(default_factory=dict)       # road geometry and body motion (core.terrain)
    observability: dict = field(default_factory=dict)  # calibration observability and fusion (core.observability)
    materials: dict = field(default_factory=dict)     # surface materials, radar through fascia (core.materials)
    weather: dict = field(default_factory=dict)       # rain, fog, night (core.weather)
    harness: dict = field(default_factory=dict)       # cable routing along the body (core.harness)
    automation: dict = field(default_factory=dict)    # what to regenerate on a change (core.automation; never a command)
    sim: dict = field(default_factory=dict)           # simulator runs (core.simrig, vantage.sim: the CARLA bridge)
    experiments: dict = field(default_factory=dict)   # sweeps, sensitivity and uncertainty (core.experiments)
    detection: dict = field(default_factory=dict)     # detection quality per rig (core.detection_eval)
    campaign: dict = field(default_factory=dict)      # simulation campaigns: faults, weather sweeps (core.simcampaign)
    critical_carla: dict = field(default_factory=dict)   # critical targets as CARLA scenes (core.critical_carla)
    splat: dict = field(default_factory=dict)         # log replay through a proposed rig (core.splat_reproject)
    thermo_vib: dict = field(default_factory=dict)    # thermal warping and road vibration of the rig (core.thermo_vib)
    clock_tree: dict = field(default_factory=dict)    # PPS, gPTP and FSYNC timing and its faults (core.clock_tree)
    diff_optim: dict = field(default_factory=dict)    # gradient refinement of poses and seams (core.diff_optim)
    online_calib: dict = field(default_factory=dict)  # targetless self-calibration over a drive (core.online_calib)
    isp: dict = field(default_factory=dict)           # exposure metering masks and HDR seams (core.isp_photometrics)
    calib_coach: dict = field(default_factory=dict)   # the live calibration coach (core.calib_coach)
    rig_perception: dict = field(default_factory=dict)   # 3D detection per region around the car (core.rig_perception)
    redrive: dict = field(default_factory=dict)       # re-shot drives and data reuse for a new rig (core.redrive)
    designer: dict = field(default_factory=dict)      # requirements to trade-off rigs (core.rig_designer)
    perf_model: dict = field(default_factory=dict)    # the learned rig-performance model (core.perf_model)
    foundation: dict = field(default_factory=dict)    # open-vocabulary detection and depth range (core.foundation_range)
    robust_perception: dict = field(default_factory=dict)  # tolerances carried to detection (core.robust_perception)
    risk_coverage: dict = field(default_factory=dict)  # coverage weighted by where hazards appear (core.risk_coverage)
    fleet_twin: dict = field(default_factory=dict)    # calibration drift across the fleet over time (core.fleet_twin)
    thermal: dict = field(default_factory=dict)       # LWIR cameras: pedestrian contrast at night (core.thermal_ir)
    event_camera: dict = field(default_factory=dict)  # neuromorphic sensors: event rate, blur, tunnel exits (core.event_camera)
    fmcw: dict = field(default_factory=dict)          # coherent FMCW lidar: Doppler, sun, cross-talk (core.fmcw_lidar)
    imaging_radar: dict = field(default_factory=dict)  # 4D MIMO radar: array, sidelobes, cavity ghosts (core.imaging_radar)
    neural_replay: dict = field(default_factory=dict)  # 3DGUT, walkers, lights, relighting in log replay (core.neural_replay)
    ego_composite: dict = field(default_factory=dict)  # the user's body composited into CARLA streams (core.ego_composite)
    usd_export: dict = field(default_factory=dict)    # OpenUSD rig export settings (core.usd_export)
    framing: dict = field(default_factory=dict)       # extrusion framing, cut lists, STEP (core.framing)
    fea: dict = field(default_factory=dict)           # tetrahedral modal analysis of the roof structure (core.fea)
    aero: dict = field(default_factory=dict)          # drag, range loss, vortex shedding of the rig (core.aero)
    trigger_fw: dict = field(default_factory=dict)    # trigger-box firmware from the sync plan (core.trigger_firmware)
    edge_daemon: dict = field(default_factory=dict)   # the in-car watchdog's configuration (core.edge_daemon)
    thermal_intrinsics: dict = field(default_factory=dict)  # focal drift per °C from temperature sweeps (core.thermal_intrinsics)
    sotif: dict = field(default_factory=dict)         # ISO 21448 triggering conditions and the ODD bound (core.sotif)
    cleaning: dict = field(default_factory=dict)      # washer nozzles, air knives, heaters on the rig (core.cleaning)
    resolution: dict = field(default_factory=dict)    # effective resolution: ground slant and MTF (core.resolution)
    motion: dict = field(default_factory=dict)        # motion blur and rolling shutter (core.motion_blur)
    lidar_patterns: dict = field(default_factory=dict)  # lidar scan patterns: points on a target (core.lidar_patterns)
    traffic: dict = field(default_factory=dict)       # traffic occlusion: neighbours as occluders (core.traffic_occlusion)
    stitch360: dict = field(default_factory=dict)     # the 360 video stitch: horizon, sphere, seams (core.stitch360)
    mast360: dict = field(default_factory=dict)       # the 360 camera on its mast: height, hidden ground (core.mast360)
    stitch_views: dict = field(default_factory=dict)  # the live stitcher's panorama and bowl views (core.stitch_views)
    copilot: dict = field(default_factory=dict)       # the Copilot's approval records: {'plans': [record, ...]}
                                                      # (vantage.assistant.copilot; an audit trail: undo keeps it)
    assistant_log: list = field(default_factory=list)  # the design log: decisions, rejected ideas, constraints,
                                                       # notes (vantage.assistant.memory; older files: empty)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        """The settings from their saved fields. Junk a hand-edited file can hold takes the default: a grid cell that is
        not a positive number of metres, a density or tolerance that is not a finite number ≥ 0, a study's settings
        that are not an object (each study reads its own from a dictionary), a list that is not a list."""
        a = AnalysisSettings(**{k: v for k, v in d.items() if k in AnalysisSettings.__dataclass_fields__})
        if not isinstance(a.assistant_log, list):          # a damaged or hand-edited file: an empty log
            a.assistant_log = []
        _heal(a, _ANALYSIS_DEFAULT, {'cell_m': (1e-9, None), 'min_density': (0.0, None),
                                     'target_density': (0.0, None), 'tol_deg': (0.0, None), 'tol_mm': (0.0, None)})
        for f in AnalysisSettings.__dataclass_fields__.values():
            v = getattr(a, f.name)
            if f.type == 'dict' and not isinstance(v, dict):
                setattr(a, f.name, {})
            elif f.type == 'list' and not isinstance(v, list):
                setattr(a, f.name, [])
        a.live = a.live if isinstance(a.live, bool) else True
        return a


_ANALYSIS_DEFAULT = AnalysisSettings()


@dataclass
class TargetSettings:
    pattern: str = 'checkerboard'
    rows: int = 6
    cols: int = 6
    square_mm: float = 100.0
    cams_per_target: int = 2
    min_density: float = 3.0

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return TargetSettings(**{k: v for k, v in d.items() if k in TargetSettings.__dataclass_fields__})


@dataclass
class PhotoFrame:
    name: str
    pose: list | None = None           # 4x4 world->camera (OpenCV optical), row-major
    points: list = field(default_factory=list)   # [(landmark, u, v)]
    rms: float = 0.0

    def to_dict(self):
        return {'name': self.name, 'pose': self.pose, 'points': [list(p) for p in self.points], 'rms': self.rms}

    @staticmethod
    def from_dict(d):
        return PhotoFrame(d['name'], d.get('pose'), [tuple(p) for p in d.get('points', [])], float(d.get('rms', 0)))


@dataclass
class PhotoSet:
    source: str = ''                   # folder or .zip path
    frames: list = field(default_factory=list)
    width: int = 0
    height: int = 0
    f_px: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    k1: float = 0.0
    rms: float = 0.0
    method: str = ''
    solved_at: str = ''
    landmarks: dict = field(default_factory=dict)   # name -> [x, y, z] vehicle frame
    current: int = 0

    def to_dict(self):
        d = asdict(self)
        d['frames'] = [f.to_dict() for f in self.frames]
        return d

    @staticmethod
    def from_dict(d):
        p = PhotoSet(**{k: v for k, v in d.items() if k in PhotoSet.__dataclass_fields__ and k != 'frames'})
        p.frames = [PhotoFrame.from_dict(f) for f in d.get('frames', [])]
        return p


@dataclass
class Vehicle:
    name: str = 'Vehicle'
    spec_name: str = ''
    source: str = ''                   # file path or 'template:<key>'
    template: str = ''
    import_units: str = 'm'
    import_up: str = '+Z'
    import_forward: str = '+X'
    occluder_target: int = 8000
    wheel_centres: dict = field(default_factory=dict)   # 'FL' -> [x, y, z]
    spec: dict = field(default_factory=dict)            # datasheet dims
    landmarks: dict = field(default_factory=dict)
    mesh: Mesh | None = None
    imported_tris: int = 0

    def meta(self):
        return {'name': self.name, 'spec_name': self.spec_name, 'source': self.source, 'template': self.template,
                'import_units': self.import_units, 'import_up': self.import_up, 'import_forward': self.import_forward,
                'occluder_target': self.occluder_target, 'wheel_centres': self.wheel_centres, 'spec': self.spec,
                'landmarks': {k: list(v) for k, v in self.landmarks.items()}, 'imported_tris': self.imported_tris,
                'parts': [p.to_dict() for p in self.mesh.parts] if self.mesh else [],
                'zones': [z.to_dict() for z in self.mesh.zones] if self.mesh else [],
                # undo state only (project.json leaves it out; mesh.npz stores it): editing zones replaces this array
                # on the shared mesh, so the state keeps the one that matches its zone list
                'face_zone': self.mesh.face_zone if self.mesh else None}

    # measured dimensions from the mesh ------------------------------------------------
    def measured(self) -> dict:
        if self.mesh is None or self.mesh.n_tris == 0:
            return {}
        m = self.mesh
        body = np.array([p.name not in ('Mirrors',) and p.role != 'ignored' for p in m.parts], bool)[m.face_part]
        v = m.tri[body].reshape(-1, 3) if body.any() else m.tri.reshape(-1, 3)
        lo, hi = v.min(axis=0), v.max(axis=0)
        out = {'Length': float(hi[0] - lo[0]), 'Width': float(hi[1] - lo[1]), 'Height': float(hi[2] - lo[2])}
        wc = self.wheel_centres
        if all(k in wc for k in ('FL', 'RL')):
            out['Wheelbase'] = float(abs(wc['FL'][0] - wc['RL'][0]))
        nonwheel = np.array([p.role not in ('wheels', 'ignored') for p in m.parts], bool)[m.face_part]
        if nonwheel.any() and 'Wheelbase' in out:
            c = m.centroids[nonwheel]
            xr, xf = wc['RL'][0], wc['FL'][0]
            mid = (c[:, 0] > xr + 0.45) & (c[:, 0] < xf - 0.45)
            if mid.any():
                out['Ground clearance'] = float(m.tri[nonwheel][mid][:, :, 2].min())
        out['front_x'] = float(hi[0])
        out['rear_x'] = float(lo[0])
        return out


@dataclass
class LogEntry:
    t: float
    kind: str
    text: str


class Project:
    def __init__(self):
        self.name = 'untitled'
        self.path = ''
        self.vehicle = Vehicle()
        self.modules: dict[str, Module] = {m.id: m for m in builtin_modules()}
        self.lenses: dict[str, Lens] = {l.id: l for l in builtin_lenses()}
        self.sensor_models: dict[str, SensorModel] = {m.id: m for m in builtin_sensor_models()}
        self.variants: list[Variant] = []
        self.active_uid = ''
        self.roi = ROI()
        self.analysis = AnalysisSettings()
        self.targets: list[Target] = []
        self.target_settings = TargetSettings()
        self.obstacles: list[Obstacle] = []
        self.rig: list[RigPart] = []           # the data-collection rig mounted on the vehicle
        self.ecu = ECU()
        self.photos = PhotoSet()
        self.streams: dict[str, str] = {}               # camera tag -> stream source (URL, device, file, 'synthetic')
        self.fleet: dict = {}                           # vehicles built to this design and their calibrations (core.fleet)
        self.hardware: dict = {}                        # custom rig hardware and the selection per role (core.hardware)
        self.install_guide: dict = {}                   # boards on stands and settings of the install guide (core.install_guide)
        self.frame = 'rear_axle'
        self.custom_origin = [0.0, 0.0, 0.0]
        self.units = 'm'
        self.log: list[LogEntry] = []
        self.saved_at = 0.0
        self.created = time.time()
        self.thumb_png: bytes = b''

    # -------------------------------------------------------------- access
    def snapshot(self) -> 'Project':
        """Copy safe to hand to a worker thread (the mesh is shared; it is never mutated in place)."""
        q = copy.copy(self)
        q.vehicle = copy.copy(self.vehicle)             # its own fields (the mesh is still shared)
        for k in ('wheel_centres', 'spec', 'landmarks'):
            setattr(q.vehicle, k, copy.deepcopy(getattr(self.vehicle, k)))
        q.variants = [Variant.from_dict(v.to_dict()) for v in self.variants]
        for k in ('roi', 'analysis', 'targets', 'target_settings', 'obstacles', 'rig', 'ecu', 'lenses', 'modules',
                  'sensor_models', 'custom_origin', 'streams', 'fleet', 'hardware', 'install_guide'):
            setattr(q, k, copy.deepcopy(getattr(self, k)))
        q.photos = self.photos
        q.log = []
        return q

    @property
    def variant(self) -> Variant:
        for v in self.variants:
            if v.uid == self.active_uid:
                return v
        if self.variants:
            self.active_uid = self.variants[0].uid
            return self.variants[0]
        v = Variant(name='Variant 1')
        self.variants.append(v)
        self.active_uid = v.uid
        return v

    def variant_by_uid(self, uid):
        for v in self.variants:
            if v.uid == uid:
                return v
        return None

    def module_for(self, cam: Camera) -> Module:
        """The camera's module as it records: in its sensor mode (a crop or binned view, core.sensor_modes) when it
        has one, else the library module."""
        m = self.modules.get(cam.module_id) or next(iter(self.modules.values()))
        if getattr(cam, 'mode_id', ''):
            from .sensor_modes import apply
            return apply(m, cam.mode_id, getattr(cam, 'mode_y0_px', -1))
        return m

    def lens_for(self, cam: Camera) -> Lens:
        """The lens model in use: the camera's own unit calibration when it has one, else the library lens."""
        base = self.nominal_lens_for(cam)
        if cam.calib:
            from .calib import unit_lens
            return unit_lens(base, self.module_for(cam), cam.calib)
        return base

    def nominal_lens_for(self, cam: Camera) -> Lens:
        return self.lenses.get(cam.lens_id) or next(iter(self.lenses.values()))

    def max_cameras(self) -> int:
        """The most cameras a variant holds: the camera ports of the compute units (core.platforms), never more than
        HARD_MAX_CAMERAS. 8 for a project on the default platform."""
        from . import platforms
        return platforms.max_cameras(self)

    def sensor_model_for(self, s: Sensor) -> SensorModel:
        """The sensor's library model; a missing one falls back to the first of the same kind."""
        kind = s.kind if s.kind in SENSOR_KINDS else 'lidar'
        m = self.sensor_models.get(s.model_id)
        if m is not None and m.kind == kind:
            return m
        return next((m for m in self.sensor_models.values() if m.kind == kind), None) or \
            next(m for m in builtin_sensor_models() if m.kind == kind)

    def add_log(self, kind, text):
        self.log.append(LogEntry(time.time(), kind, text))
        if len(self.log) > 2000:
            del self.log[:500]

    # -------------------------------------------------------------- frames
    def origin_offset(self) -> np.ndarray:
        """World (rear-axle) coordinates of the display origin."""
        meas = self.vehicle.measured() if self.vehicle.mesh is not None else {}
        wc = self.vehicle.wheel_centres
        if self.frame == 'front_axle':
            return np.array([wc['FL'][0] if 'FL' in wc else 0.0, 0, 0])
        if self.frame == 'front_bumper':
            return np.array([meas.get('front_x', 0.0), 0, 0])
        if self.frame == 'centre':
            return np.array([(meas.get('front_x', 0.0) + meas.get('rear_x', 0.0)) / 2, 0, 0])
        if self.frame == 'custom':
            return np.array(self.custom_origin, float)
        return np.zeros(3)

    def to_display(self, p):
        return np.asarray(p, float) - self.origin_offset()

    def from_display(self, p):
        return np.asarray(p, float) + self.origin_offset()

    @property
    def frame_label(self):
        return FRAME_PRESETS.get(self.frame, self.frame)

    # -------------------------------------------------------------- sections for undo
    def section(self, key: str):
        if key.startswith('variant:'):
            v = self.variant_by_uid(key[8:])
            return v.to_dict() if v else None
        if key == 'variants':
            return {'variants': [v.to_dict() for v in self.variants], 'active': self.active_uid}
        if key == 'roi':
            return self.roi.to_dict()
        if key == 'analysis':
            return self.analysis.to_dict()
        if key == 'targets':
            return {'targets': [t.to_dict() for t in self.targets], 'settings': self.target_settings.to_dict()}
        if key == 'obstacles':
            return [o.to_dict() for o in self.obstacles]
        if key == 'rig':
            return [r.to_dict() for r in self.rig]
        if key == 'ecu':
            return self.ecu.to_dict()
        if key == 'library':
            return {'modules': {k: m.to_dict() for k, m in self.modules.items()},
                    'lenses': {k: l.to_dict() for k, l in self.lenses.items()},
                    'sensors': {k: m.to_dict() for k, m in self.sensor_models.items()}}
        if key == 'frame':
            return {'frame': self.frame, 'custom': list(self.custom_origin), 'units': self.units}
        if key == 'name':
            return self.name
        if key == 'photos':
            return self.photos.to_dict()
        if key == 'streams':
            return dict(self.streams)
        if key == 'fleet':
            return copy.deepcopy(self.fleet)
        if key == 'hardware':
            return copy.deepcopy(self.hardware)
        if key == 'install_guide':
            return copy.deepcopy(self.install_guide)
        if key == 'vehicle':
            # mesh is shared by reference (immutable once built); meta is deep-copied
            return {'meta': copy.deepcopy(self.vehicle.meta()), 'vehicle': self.vehicle}
        raise KeyError(key)

    def restore(self, key: str, state):
        if key.startswith('variant:'):
            uid = key[8:]
            nv = Variant.from_dict(state)
            for i, v in enumerate(self.variants):
                if v.uid == uid:
                    self.variants[i] = nv
                    return
            self.variants.append(nv)
        elif key == 'variants':
            self.variants = [Variant.from_dict(v) for v in state['variants']]
            self.active_uid = state['active']
        elif key == 'roi':
            self.roi = ROI.from_dict(state)
        elif key == 'analysis':
            keep = self.analysis.copilot           # approval records are an audit trail: undo never drops one
            self.analysis = AnalysisSettings.from_dict(state)
            self.analysis.copilot = keep
        elif key == 'targets':
            self.targets = [Target.from_dict(t) for t in state['targets']]
            self.target_settings = TargetSettings.from_dict(state['settings'])
        elif key == 'obstacles':
            self.obstacles = [Obstacle.from_dict(o) for o in state]
        elif key == 'rig':
            self.rig = [RigPart.from_dict(r) for r in state]
        elif key == 'ecu':
            self.ecu = ECU.from_dict(state)
        elif key == 'library':
            self.modules = {k: Module.from_dict(m) for k, m in state['modules'].items()}
            self.lenses = {k: Lens.from_dict(l) for k, l in state['lenses'].items()}
            if 'sensors' in state:
                self.sensor_models = {k: SensorModel.from_dict(m) for k, m in state['sensors'].items()}
        elif key == 'frame':
            self.frame, self.custom_origin, self.units = state['frame'], list(state['custom']), state['units']
        elif key == 'name':
            self.name = state
        elif key == 'photos':
            self.photos = PhotoSet.from_dict(state)
        elif key == 'streams':
            self.streams = dict(state)
        elif key == 'fleet':
            self.fleet = copy.deepcopy(state)
        elif key == 'hardware':
            self.hardware = copy.deepcopy(state)
        elif key == 'install_guide':
            self.install_guide = copy.deepcopy(state)
        elif key == 'vehicle':
            veh = state['vehicle']
            meta = state['meta']
            for k in ('name', 'spec_name', 'source', 'template', 'import_units', 'import_up', 'import_forward',
                      'occluder_target', 'wheel_centres', 'spec', 'imported_tris'):
                setattr(veh, k, copy.deepcopy(meta[k]))
            veh.landmarks = {k: tuple(v) for k, v in meta['landmarks'].items()}
            if veh.mesh is not None and meta.get('zones') is not None:
                veh.mesh.zones = [Zone.from_dict(z) for z in meta['zones']]
                veh.mesh.parts = [Part.from_dict(p) for p in meta['parts']] or veh.mesh.parts
            fz = meta.get('face_zone')
            if veh.mesh is not None and fz is not None and len(fz) == veh.mesh.n_tris:
                veh.mesh.face_zone = np.array(fz, np.int16)
            self.vehicle = veh
        else:
            raise KeyError(key)

    # -------------------------------------------------------------- persistence
    def to_json(self) -> dict:
        return {
            'format': 'vantage', 'version': FORMAT_VERSION, 'name': self.name, 'created': self.created,
            'saved_at': time.time(), 'vehicle': {k: v for k, v in self.vehicle.meta().items() if k != 'face_zone'},
            'modules': {k: m.to_dict() for k, m in self.modules.items()},
            'lenses': {k: l.to_dict() for k, l in self.lenses.items()},
            'sensor_models': {k: m.to_dict() for k, m in self.sensor_models.items()},
            'variants': [v.to_dict() for v in self.variants], 'active': self.active_uid,
            'roi': self.roi.to_dict(), 'analysis': self.analysis.to_dict(),
            'targets': [t.to_dict() for t in self.targets], 'target_settings': self.target_settings.to_dict(),
            'obstacles': [o.to_dict() for o in self.obstacles], 'rig': [r.to_dict() for r in self.rig],
            'ecu': self.ecu.to_dict(),
            'photos': self.photos.to_dict(), 'frame': self.frame, 'custom_origin': self.custom_origin,
            'units': self.units,
            # passwords in stream URLs go to the user's private store, never into the file (core/credentials.py)
            'streams': {k: _credentials.remember(v) for k, v in self.streams.items()},
            'fleet': self.fleet,
            'hardware': self.hardware,
            'install_guide': self.install_guide,
            'log': [[e.t, e.kind, e.text] for e in self.log[-400:]],
        }

    def save(self, path: str, thumb_png: bytes | None = None, text_mesh: bool | None = None):
        """Save as a .vantage file, or as a project folder when path is a folder or ends in .vantage.d
        (core.project_dir: stable text files git can diff and merge; text_mesh: the body as OBJ, None keeps the
        folder's)."""
        thumb_png = thumb_png if thumb_png is not None else self.thumb_png     # re-saving keeps the stored thumbnail
        from . import project_dir as _pdir
        if _pdir.wants_dir(path):
            _pdir.save_dir(self, path, thumb_png, text_mesh=text_mesh)
            return
        data = self.to_json()
        buf = io.BytesIO()
        m = self.vehicle.mesh
        if m is not None:
            np.savez_compressed(buf, vertices=m.vertices.astype(np.float32), faces=m.faces.astype(np.int32),
                                face_part=m.face_part, face_zone=m.face_zone)
        tmp = path + '.tmp'
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('project.json', json.dumps(data, indent=1))
            if m is not None:
                z.writestr('mesh.npz', buf.getvalue())
            if thumb_png:
                z.writestr('thumb.png', thumb_png)
                self.thumb_png = thumb_png
        import os
        os.replace(tmp, path)
        self.path = path
        self.saved_at = data['saved_at']

    @staticmethod
    def load(path: str) -> 'Project':
        """Open a .vantage file, or a project folder (core.project_dir)."""
        import os
        if os.path.isdir(path):
            from . import project_dir as _pdir
            return _pdir.load_dir(path)
        if os.path.getsize(path) > 2_000_000_000:
            raise ValueError('File is larger than 2 GB.')
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if 'project.json' not in names:
                raise ValueError('Not a Vantage project (project.json missing).')
            for name in ('project.json', 'mesh.npz', 'thumb.png'):       # what a part says it unpacks to, before it is
                if name in names and z.getinfo(name).file_size > MEMBER_MAX[name]:                    # unpacked
                    raise ValueError(f'{name} in this file unpacks to {z.getinfo(name).file_size / 1e6:,.0f} MB, more '
                                     f'than a project holds ({MEMBER_MAX[name] / 1e6:,.0f} MB): not opened.')
            data = json.loads(z.read('project.json').decode('utf-8'))
            mesh_bytes = z.read('mesh.npz') if 'mesh.npz' in names else None
            thumb = z.read('thumb.png') if 'thumb.png' in names else b''
        if not isinstance(data, dict) or data.get('format') != 'vantage':
            raise ValueError('Not a Vantage project.')
        arrays = None
        if mesh_bytes:
            with np.load(io.BytesIO(mesh_bytes), allow_pickle=False) as npz:
                inner = sum(i.file_size for i in npz.zip.infolist()) if hasattr(npz, 'zip') else 0
                if inner > MEMBER_MAX['mesh.npz']:
                    raise ValueError(f'mesh.npz in this file unpacks to {inner / 1e6:,.0f} MB, more than a project '
                                     f'holds ({MEMBER_MAX["mesh.npz"] / 1e6:,.0f} MB): not opened.')
                arrays = {k: npz[k] for k in ('vertices', 'faces', 'face_part', 'face_zone')}
        return Project.from_data(data, arrays, thumb, path)

    @staticmethod
    def from_data(data: dict, mesh: dict | None = None, thumb: bytes = b'', path: str = '') -> 'Project':
        """A project from project.json's content (as to_json writes it), the mesh arrays (vertices, faces, face_part,
        face_zone, as mesh.npz holds them; None: no body) and the thumbnail: what load does after reading the file."""
        if not isinstance(data, dict) or data.get('format') != 'vantage':
            raise ValueError('Not a Vantage project.')
        check_shape(data)
        data = migrate(data)
        try:
            return Project._from_checked(data, mesh, thumb, path)
        except (AttributeError, TypeError, KeyError, IndexError) as e:
            # a part deeper than check_shape looks (a hand-edited or damaged file): say so, never a traceback
            raise ValueError(f'project.json is damaged: {type(e).__name__}: {e}') from e

    @staticmethod
    def _from_checked(data: dict, mesh, thumb: bytes, path: str) -> 'Project':
        p = Project()
        p.path = path
        p.name = data.get('name', 'untitled')
        p.created = data.get('created', time.time())
        p.saved_at = data.get('saved_at', 0)
        vm = data.get('vehicle', {})
        veh = Vehicle()
        for k in ('name', 'spec_name', 'source', 'template', 'import_units', 'import_up', 'import_forward',
                  'occluder_target', 'wheel_centres', 'spec', 'imported_tris'):
            if k in vm:
                setattr(veh, k, vm[k])
        veh.landmarks = {k: tuple(v) for k, v in vm.get('landmarks', {}).items()}
        if mesh is not None:
            check_mesh_arrays(mesh)
            parts = [Part.from_dict(d) for d in vm.get('parts', [])] or [Part('Body')]
            zones = [Zone.from_dict(d) for d in vm.get('zones', [])]
            fp = mesh['face_part']
            fp = np.clip(fp, 0, len(parts) - 1)
            veh.mesh = Mesh(mesh['vertices'].astype(np.float64), mesh['faces'], fp, parts, mesh['face_zone'], zones)
        p.vehicle = veh
        # the built-in modules and lenses stay available in older projects; a saved entry (edited or custom) wins
        p.modules, p.lenses = merge_builtins({k: Module.from_dict(m) for k, m in (data.get('modules') or {}).items()},
                                             {k: Lens.from_dict(l) for k, l in (data.get('lenses') or {}).items()})
        # the built-in sensors stay available in older projects; a saved model (edited or custom) wins
        p.sensor_models.update({k: SensorModel.from_dict(m) for k, m in (data.get('sensor_models') or {}).items()})
        refreshed = _refresh_builtin_models(p)
        p.variants = [Variant.from_dict(v) for v in data.get('variants', [])]
        moved = _retire_generic_models(p)
        p.active_uid = data.get('active', p.variants[0].uid if p.variants else '')
        p.roi = ROI.from_dict(data.get('roi', {}))
        p.analysis = AnalysisSettings.from_dict(data.get('analysis', {}))
        p.targets = [Target.from_dict(t) for t in data.get('targets', [])]
        p.target_settings = TargetSettings.from_dict(data.get('target_settings', {}))
        p.obstacles = [Obstacle.from_dict(o) for o in data.get('obstacles', [])]
        p.rig = [RigPart.from_dict(r) for r in data.get('rig', [])]
        p.ecu = ECU.from_dict(data.get('ecu', {}))
        p.photos = PhotoSet.from_dict(data.get('photos', {}))
        p.streams = {str(k): str(v) for k, v in (data.get('streams') or {}).items() if str(v).strip()}
        p.fleet = data.get('fleet') if isinstance(data.get('fleet'), dict) else {}
        p.hardware = data.get('hardware') if isinstance(data.get('hardware'), dict) else {}
        p.install_guide = data.get('install_guide') if isinstance(data.get('install_guide'), dict) else {}
        p.frame = data.get('frame', 'rear_axle')
        p.frame = p.frame if p.frame in FRAME_PRESETS else 'rear_axle'
        p.custom_origin = data.get('custom_origin', [0, 0, 0])
        if not (isinstance(p.custom_origin, list) and len(p.custom_origin) == 3
                and all(_finite_number(x) for x in p.custom_origin)):
            p.custom_origin = [0.0, 0.0, 0.0]           # (every point shown goes through it: junk failed every view)
        p.units = data.get('units', 'm')
        p.units = p.units if p.units in ('m', 'mm') else 'm'
        # the design log: an entry that is not [time, kind, text] (a hand-edited file) is left out, not the project
        p.log = [LogEntry(*e) for e in data.get('log', []) if isinstance(e, (list, tuple)) and len(e) == 3]
        if refreshed:
            p.add_log('library', f'Library figures updated to the makers\' datasheets: {", ".join(refreshed)}.')
        for old, new, tags in moved:
            p.add_log('library', f'{old} was a generic placeholder, not a product: {", ".join(tags)} now use'
                                 f'{"s" if len(tags) == 1 else ""} the {new}. Check its figures against your unit.')
        p.thumb_png = thumb
        return p


# ---------------------------------------------------------------- the file's parts
# the most a part of a .vantage file may unpack to (a damaged or crafted file could otherwise ask for any amount of
# memory): a 5 million triangle body is about 0.2 GB of mesh arrays, a project.json with a long log and a fleet a few MB
MEMBER_MAX = {'project.json': 256_000_000, 'mesh.npz': 1_500_000_000, 'thumb.png': 32_000_000}


def check_mesh_arrays(mesh: dict) -> None:
    """Raise ValueError when the body's arrays (as mesh.npz holds them) do not make a mesh: vertices (N, 3) of finite
    numbers, faces (M, 3) of whole numbers indexing them, face_part and face_zone with one entry per face. A negative
    or too large index would otherwise wrap round or fail deep inside the geometry."""
    def bad(why):
        raise ValueError(f'mesh.npz is damaged: {why}')
    try:
        v, f = np.asarray(mesh['vertices']), np.asarray(mesh['faces'])
        fp, fz = np.asarray(mesh['face_part']), np.asarray(mesh['face_zone'])
    except (KeyError, TypeError, ValueError) as e:
        bad(f'{type(e).__name__}: {e}')
    if v.size and (v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in 'fiu'):
        bad(f'vertices must be an N × 3 array of numbers, not {v.dtype} {v.shape}')
    f = f.reshape(-1, 3) if not f.size else f                           # (an empty body: no faces of any shape)
    if f.ndim != 2 or f.shape[1] != 3 or (f.size and f.dtype.kind not in 'iu'):
        bad(f'faces must be an M × 3 array of whole numbers, not {f.dtype} {f.shape}')
    if fp.size != len(f) or fz.size != len(f) or (len(f) and (fp.dtype.kind not in 'iu' or fz.dtype.kind not in 'iu')):
        bad('face_part and face_zone must hold one whole number per face')
    if len(f) and (int(f.min()) < 0 or int(f.max()) >= len(v)):
        bad(f'a face names vertex {int(f.min()) if int(f.min()) < 0 else int(f.max())} of {len(v)}')
    if v.dtype.kind == 'f' and not np.isfinite(v).all():
        bad('a vertex is not a finite number')


# ---------------------------------------------------------------- the document's shape
_OBJECTS = ('vehicle', 'roi', 'analysis', 'target_settings', 'ecu', 'photos')        # an object when present
_OBJECTS_OR_NULL = ('modules', 'lenses', 'sensor_models', 'streams')                 # (null reads as empty)
_LISTS = ('variants', 'targets', 'obstacles', 'rig', 'log')


def _kind(v) -> str:
    return {dict: 'an object', list: 'a list', str: 'text', bool: 'true/false', type(None): 'null'}.get(
        type(v), 'a number' if isinstance(v, (int, float)) else type(v).__name__)


def check_shape(data: dict) -> None:
    """Raise ValueError naming the first part of project.json that has the wrong shape (a list where an object
    belongs, text where a list does), so a hand-edited or damaged file is refused with what to fix rather than with
    an AttributeError from deep inside. Missing parts are fine (they take their defaults)."""
    def need(value, kind, where):
        if not isinstance(value, kind):
            raise ValueError(f'project.json: {where} must be {"an object" if kind is dict else "a list"}, '
                             f'not {_kind(value)}')
    for k in _OBJECTS:
        if k in data:
            need(data[k], dict, k)
    for k in _OBJECTS_OR_NULL:
        if data.get(k) is not None:
            need(data[k], dict, k)
            for name, entry in data[k].items():
                if k != 'streams':
                    need(entry, dict, f'{k}.{name}')
    for k in _LISTS:
        if k in data:
            need(data[k], list, k)
    for k in ('targets', 'obstacles', 'rig'):
        for i, entry in enumerate(data.get(k, [])):
            need(entry, dict, f'{k}[{i}]')
    for i, v in enumerate(data.get('variants', [])):
        need(v, dict, f'variants[{i}]')
        for k in ('cameras', 'sensors'):
            if k in v:
                need(v[k], list, f'variants[{i}].{k}')
                for j, entry in enumerate(v[k]):
                    need(entry, dict, f'variants[{i}].{k}[{j}]')
        if 'seams' in v:
            need(v['seams'], dict, f'variants[{i}].seams')
    veh = data.get('vehicle', {})
    for k in ('parts', 'zones'):
        if k in veh:
            need(veh[k], list, f'vehicle.{k}')
    for k in ('landmarks', 'wheel_centres', 'spec'):
        if k in veh:
            need(veh[k], dict, f'vehicle.{k}')
    if 'frames' in data.get('photos', {}):
        need(data['photos']['frames'], list, 'photos.frames')


# ---------------------------------------------------------------- format versions
def format_version(data: dict) -> int:
    """The format number a project.json states (1 when it states none or something that is not a number: the first
    format had no reader for it)."""
    v = data.get('version', 1)
    if isinstance(v, bool):
        return 1
    try:
        return max(1, int(float(v)))
    except (TypeError, ValueError, OverflowError):
        return 1


def _v1_to_v2(data: dict) -> dict:
    """Format 2: the compute record ('ecu') names its platform and may hold the project's own platforms and further
    units; a camera's port counts through the units in order. A format 1 record is the first unit on the default
    platform with its own figures, which is what format 1 meant, so nothing a format 1 file reports changes (except
    that its `ports` now count: format 1 always laid out 8 ports on two deserializers whatever it said)."""
    ecu = dict(data['ecu']) if isinstance(data.get('ecu'), dict) else {}
    ecu.setdefault('platform', '')
    ecu.setdefault('platform_synced', ecu['platform'] if isinstance(ecu['platform'], str) else '')
    ecu.setdefault('platforms', {})
    ecu.setdefault('units', [])
    return dict(data, ecu=ecu)


# format n -> the function that makes its document a format n + 1 document (never changing the one it is given)
MIGRATIONS = {1: _v1_to_v2}


def migrate(data: dict) -> dict:
    """project.json's content brought to this version's format: an older document goes through MIGRATIONS one format
    at a time (a copy: the given one is not changed), the current one is returned as it is, and a newer one raises
    ValueError saying so, rather than being half read."""
    ver = format_version(data)
    if ver > FORMAT_VERSION:
        raise ValueError(f'This project was written by a newer Vantage (project format {ver}; this version reads up '
                         f'to format {FORMAT_VERSION}): update Vantage to open it.')
    while ver < FORMAT_VERSION:
        data = dict(MIGRATIONS[ver](data), version=ver + 1)
        ver += 1
    return data


def _refresh_builtin_models(p) -> list[str]:
    """A built-in sensor model saved in an older file (unedited: an edit saves a copy under a new id) takes this
    version's figures, so a corrected datasheet figure reaches older projects. Returns the names that changed."""
    out = []
    for m in builtin_sensor_models():
        saved = p.sensor_models.get(m.id)
        if saved is not None and saved.builtin and saved.to_dict() != m.to_dict():
            p.sensor_models[m.id] = m
            out.append(f'{m.vendor} {m.name}'.strip())
    return out


def _retire_generic_models(p) -> list[tuple[str, str, list]]:
    """Move a project off the generic library models of earlier versions (sensors.RETIRED): an unedited copy saved
    in the file is dropped and every sensor that used it takes the real model that replaced it. An edited copy is the
    user's own model (saved under a new id) and stays. Returns [(old name, new name, tags)] for the design log."""
    from .sensors import RETIRED
    out = []
    for old, new in RETIRED.items():
        saved = p.sensor_models.get(old)
        if saved is not None and not saved.builtin:
            continue                      # the user's own model under the old id: theirs to keep
        p.sensor_models.pop(old, None)
        if new not in p.sensor_models:
            continue
        tags = []
        for v in p.variants:
            for s in v.sensors:
                if s.model_id == old:
                    s.model_id = new
                    tags.append(s.tag)
        if tags:
            m = p.sensor_models[new]
            out.append((saved.name if saved is not None else old, f'{m.vendor} {m.name}'.strip(),
                        list(dict.fromkeys(tags))))
    return out


def read_thumbnail(path: str) -> tuple[bytes, dict]:
    """Cheap peek for the start window: (thumb png bytes, summary dict)."""
    if os.path.isdir(path):                       # a project folder (core.project_dir)
        from .project_dir import read_thumbnail as rt
        return rt(path)
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            data = json.loads(z.read('project.json').decode('utf-8'))
            thumb = z.read('thumb.png') if 'thumb.png' in names else b''
        var = next((v for v in data.get('variants', []) if v.get('uid') == data.get('active')), None)
        return thumb, {'vehicle': data.get('vehicle', {}).get('name', ''),
                       'cameras': len(var['cameras']) if var else 0,
                       'variants': len(data.get('variants', [])), 'template': data.get('vehicle', {}).get('template', '')}
    except Exception:
        return b'', {}
