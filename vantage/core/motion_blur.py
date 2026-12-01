"""Motion and shutter: what the pixels still resolve while the car moves, and what a rolling shutter does to them.

The coverage analysis and the effective-resolution study (core.resolution) describe a camera that stands still and
reads all its rows at one instant. On the road neither holds, and this study puts numbers on both without changing
those figures:

1. Motion blur. While the shutter is open the image of a point moves. For a point P (vehicle frame) that stands
   still in the world, its velocity relative to the vehicle that drives at V along +x and turns at the yaw rate ω
   about the rear-axle centre (the frame's origin: the point a car without side slip turns about) is

       Ṗ = −V·x̂ − ω·ẑ × P = (−V + ω·P_y, −ω·P_x, 0)                              (ego_point_velocity)

   and its image velocity is the lens's exact Jacobian ∂(u, v)/∂(X, Y, Z) (lens.Intrinsics.jacobian, through the
   camera's frames) times that: no small-angle or pinhole assumption, so a fisheye's edge is right (image_flow). For a
   pinhole camera this is the classical motion field (Longuet-Higgins and Prazdny 1980): the translational part
   falls with the depth, the rotational part does not depend on it. A crossing target adds its own speed across the
   line of sight, in the sense that makes the image move faster. Vibration is an RMS angular rate of the camera
   across its optical axis: a point's image moves at the rate times the lens's local pixels per radian, taken from
   the same Jacobian (vibration_flow), and adds in quadrature (its direction is random).

   The blur is the image velocity times the exposure time: a length in pixels and a direction in the image. Its MTF
   is that of a box, |sinc(ν·s)| (core.resolution.mtf_motion), multiplied into the system MTF of the
   effective-resolution study (core.resolution.optics_of: diffraction, pixel aperture, defocus, a datasheet lens
   figure); the frequency where the product falls to MTF50 (or MTF10: that study's criterion), against Nyquist,
   scales the pixel density facing the camera: the motion-limited density, px/cm, along the blur's direction. With
   no motion it is the effective-resolution study's own MTF-limited density.

2. Rolling shutter. A rolling-shutter sensor reads its rows top to bottom over the readout time T: row r is read
   at (r − r_ref)·T/H after the frame's timestamp (H rows; r_ref the middle row, or the first: settings.timestamp).
   An upright object that covers Δr rows has its head and foot imaged Δr·T/H apart, so the image shears by the image
   velocity across the object's own image direction times that time (rolling_skew; Δr is corrected for the motion
   along the rows, Δr/(1 − v̇·T/H); an object the image cuts off is taken as far up as the image holds it, and the
   worst case is quoted for objects at least 1 m from the lens). A ground point imaged in row r is where the frame's
   timestamp says it is only to within |Ṗ|·|r − r_ref|·T/H. And a lidar point at range R that is projected into the frame as if every row were
   taken at the timestamp lands |image velocity|·|r − r_ref|·T/H pixels off: the figure a sensor-fusion engineer needs
   when the projection is not compensated for the row time (lidar_projection_error; in centimetres across the line of
   sight too).

What users ask is the other way round: the longest exposure, and the highest speed, at which a camera still meets the
project's minimum pixel density. Per camera the study takes the ROI cells where it is the analysis's best camera and
passes the minimum when standing still (MTF counted), and gives the exposure (at the set speed) and the speed (at the
set exposure) up to which keep_pct of them (90 %) still pass.

Inputs and where they come from (each camera's row says so: `inputs`): the shutter type is the module's (datasheet;
a module that states none is taken as rolling, the worse case, marked assumed). No library module states a readout
time: it is the module's own modality_params['readout_ms'] where a user has entered one, else this study's readout_ms
setting, else the Sync and timing study's readout setting (20 ms unless changed), marked assumed, and never longer
than the frame period. The exposure time is this study's exposure_ms, else the Sync and timing study's exposure
setting (one figure for every camera, assumed), or, with exposure_scene, the exposure the metering study
(core.isp_photometrics) settles on per camera in that scene. Vibration is the setting's rate, or each camera's RMS
rate across its optical axis from the Thermal and vibration study (core.thermo_vib, road vibration at that study's
speed). The optics are the effective-resolution study's, with its statuses.

Limits (LIMITS_TEXT): the blur is a straight smear at the mid-exposure velocity (true while the exposure is short
against the turn and the vibration period); vibration is added as if it were such a smear of its RMS length; the
motion-limited density is the one along the blur (across it nothing is lost); the vehicle moves on a flat plane
without roll, pitch or side slip; rows are read top to bottom at an even rate (a sensor mounted upside down, or one
that bins or crops, differs); a target crosses at right angles to the line of sight; the lidar is taken as measuring
at the frame's timestamp (its own sweep across the image adds: the Sync and timing study gives that time).

Frame: the vehicle's (ISO 8855, x forward, y left, z up, metres, origin at the rear-axle centre on the ground). Image
velocities in px/s with u to the right and v down; blur in px; densities in px/cm.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .cache import ResultCache, design_key, safe_key

SCHEMA = 'vantage.motion_and_shutter/1'
FRAME = 'vehicle (ISO 8855, rear axle)'
CACHE_VERSION = 1
CACHE_KEPT = 8

ASSUMED_SHUTTER = 'rolling'          # a module that states no shutter type: the worse case
SCENES = ('low_sun', 'tunnel', 'night')          # the metering study's scenes (isp_photometrics.SCENARIO_LABEL)
TIMESTAMPS = ('middle', 'start')
SMEAR_PX = np.r_[0.0, np.geomspace(0.02, 400.0, 44)]     # blur lengths the MTF loss is tabulated at, pixels
TABLE_RANGES = 40                    # distances the loss is tabulated at per optics (log-spaced), interpolated
IMAGE_GRID = (41, 33)                # image samples (columns, rows) of the lidar projection error
SKEW_MIN_RANGE_M = 1.0               # the worst skew is quoted for objects at least this far from the lens
TOP_SPEED_KMH = 300.0                # the top-speed search stops here
ASSUMPTIONS = (
    'No camera module in the library states a rolling-shutter readout time: it is the Sync and timing study\'s '
    'readout setting (20 ms unless changed) unless the module carries modality_params.readout_ms or this study\'s '
    'readout_ms is set; never longer than the frame period.',
    'A module that states no shutter type is taken as rolling (the worse case).',
    'The exposure time is one figure for every camera (this study\'s, else the Sync and timing study\'s exposure '
    'setting) unless exposure_scene asks for the metering study\'s per-camera exposure.',
    'The vehicle turns about the rear-axle centre (no side slip) on a flat plane; roll and pitch rates are not '
    'modelled except as vibration.',
    'Vibration is an RMS angular rate across the optical axis, taken as a straight smear of its RMS length and added '
    'in quadrature to the ego motion\'s.',
    'The optics (aperture, wavelength, fill factor, focus distance, MTF criterion) are the effective-resolution '
    'study\'s, with its assumptions.',
)
LIMITS_TEXT = (
    'The blur is a straight smear at the mid-exposure image velocity: true while the exposure is short against the '
    'turn and the vibration period (the image velocity does not change during it).',
    'The motion-limited density is the one along the blur\'s direction; across it the still figure holds. No '
    'measured lens MTF is in the library, so the still figure is itself an upper bound (see the effective-resolution '
    'study).',
    'Rows are taken as read top to bottom at an even rate over the readout time: a sensor mounted upside down shears '
    'the other way, and a mode that crops or bins reads faster.',
    'A crossing target moves at right angles to the line of sight, in the sense that adds to the ego motion; the '
    'rolling-shutter skew is that of an object standing still.',
    'The lidar projection error takes the lidar point as measured at the frame\'s timestamp: a spinning lidar\'s own '
    'sweep across the image adds to it (the Sync and timing study gives the sweep time), and vibration is not in it.',
    'The ground is the flat plane of the coverage analysis; visibility is the ground cell\'s (the body may hide the '
    'point at the target\'s height where it does not hide the ground).',
)
LIMITS = {'speed_kmh': (0.0, 300.0), 'yaw_rate_deg_s': (-90.0, 90.0), 'vibration_deg_s': (0.0, 200.0),
          'exposure_ms': (0.0, 100.0), 'readout_ms': (0.0, 100.0), 'target_height_m': (0.0, 3.0),
          'target_speed_kmh': (0.0, 100.0), 'object_height_m': (0.1, 4.0), 'fusion_range_m': (1.0, 300.0),
          'keep_pct': (1.0, 100.0), 'skew_limit_px': (0.1, 1000.0), 'issue_density': (0.0, 100.0),
          'issue_min_pct': (0.0, 100.0)}


# =========================================================================== settings
@dataclass
class MotionSettings:
    speed_kmh: float = 50.0             # the vehicle's speed, straight ahead along +x
    yaw_rate_deg_s: float = 0.0         # turning, degrees per second (positive: to the left)
    vibration_deg_s: float = 0.0        # RMS angular rate of every camera across its optical axis (0: none)
    vibration_from_study: bool = False  # each camera's rate from the Thermal and vibration study instead
    exposure_ms: float = 0.0            # exposure time (0: the Sync and timing study's exposure setting)
    exposure_scene: str = ''            # '' or a metering scene (SCENES): the exposure that study settles on per camera
    readout_ms: float = 0.0             # rolling-shutter readout, first row to last (0: the module's, else the Sync
    #                                     and timing study's readout setting)
    target_height_m: float = 0.5        # height of the point on a standing target (as the resolution study's)
    target_speed_kmh: float = 5.0       # a target crossing the line of sight (a walking pedestrian); 0: standing
    object_height_m: float = 1.7        # the upright object whose rolling-shutter skew is quoted
    fusion_range_m: float = 30.0        # range of the lidar point of the projection error
    timestamp: str = 'middle'           # the row the frame's timestamp belongs to: middle | start
    keep_pct: float = 90.0              # a camera "still meets the minimum" while this share of the cells it passes
    #                                     when still keeps passing
    skew_limit_px: float = 2.0          # the rolling-shutter skew above which a finding is raised
    issue_density: float = 0.0          # px/cm the findings test against (0: the analysis's minimum density)
    issue_min_pct: float = 1.0          # a density finding needs at least this share of the ROI, %

    def to_dict(self):
        return asdict(self)

    def result_dict(self) -> dict:
        """What the result's numbers depend on."""
        return self.to_dict()

    @property
    def speed_mps(self) -> float:
        return self.speed_kmh / 3.6

    @property
    def yaw_rate(self) -> float:
        return math.radians(self.yaw_rate_deg_s)

    @staticmethod
    def from_dict(d) -> 'MotionSettings':
        s = MotionSettings()
        d = d if isinstance(d, dict) else {}
        for k, (lo, hi) in LIMITS.items():
            if k in d:
                try:
                    x = float(d[k])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x):
                    setattr(s, k, min(max(x, lo), hi))
        if isinstance(d.get('vibration_from_study'), bool):
            s.vibration_from_study = d['vibration_from_study']
        if d.get('exposure_scene') in SCENES + ('',):
            s.exposure_scene = d['exposure_scene']
        if d.get('timestamp') in TIMESTAMPS:
            s.timestamp = d['timestamp']
        return s


def settings_of(project) -> MotionSettings:
    return MotionSettings.from_dict(getattr(getattr(project, 'analysis', None), 'motion', None) or {})


# =========================================================================== the motion field
def ego_point_velocity(P, speed_mps: float, yaw_rate: float = 0.0) -> np.ndarray:
    """Velocity (N, 3), m/s in the vehicle frame, of points P (N, 3) that stand still in the world, relative to a
    vehicle driving at speed_mps along +x and turning at yaw_rate (rad/s, positive to the left) about the frame's
    origin, the rear-axle centre: −V·x̂ − ω·ẑ × P."""
    P = np.asarray(P, float).reshape(-1, 3)
    out = np.zeros_like(P)
    out[:, 0] = -float(speed_mps) + float(yaw_rate) * P[:, 1]
    out[:, 1] = -float(yaw_rate) * P[:, 0]
    return out


def _world_jacobian(intr, W2O, cam_pos, P):
    """(∂(u, v)/∂(world x, y, z) in px per metre (N, 2, 3), the points in the optical frame (N, 3))."""
    X = (np.asarray(P, float).reshape(-1, 3) - np.asarray(cam_pos, float)) @ W2O.T
    return intr.jacobian(X) @ W2O, X


def image_flow(intr, W2O, cam_pos, P, velocity) -> np.ndarray:
    """Image velocity (N, 2), px/s (u right, v down), of vehicle-frame points P (N, 3) moving at `velocity` (N, 3 or
    3; m/s relative to the camera's vehicle): the lens's exact Jacobian times the velocity."""
    Jw, _ = _world_jacobian(intr, W2O, cam_pos, P)
    return np.einsum('nij,nj->ni', Jw, np.broadcast_to(np.asarray(velocity, float), (Jw.shape[0], 3)))


def vibration_flow(intr, W2O, cam_pos, P) -> np.ndarray:
    """RMS image speed (N,), px/s per rad/s of RMS angular rate across the optical axis, at vehicle-frame points P:
    the camera turning at ω about an axis moves a point at −ω × X in its own frame; the rate is shared evenly between
    the optical frame's x and y axes (each ω/√2), so the mean square is (|J·(x̂ × X)|² + |J·(ŷ × X)|²)/2."""
    P = np.asarray(P, float).reshape(-1, 3)
    X = (P - np.asarray(cam_pos, float)) @ W2O.T
    J = intr.jacobian(X)
    z = np.zeros(len(X))
    ax = np.stack([z, -X[:, 2], X[:, 1]], 1)                # x̂ × X
    ay = np.stack([X[:, 2], z, -X[:, 0]], 1)                # ŷ × X
    c1 = np.einsum('nij,nj->ni', J, ax)
    c2 = np.einsum('nij,nj->ni', J, ay)
    return np.sqrt(0.5 * ((c1 * c1).sum(1) + (c2 * c2).sum(1)))


def crossing_tangent(cam_pos, P) -> np.ndarray:
    """The horizontal unit vector across the line of sight at points P (N, 3): the way a crossing target walks."""
    d = np.asarray(P, float).reshape(-1, 3)[:, :2] - np.asarray(cam_pos, float)[:2]
    n = np.linalg.norm(d, axis=1)
    ok = n > 1e-9
    ns = np.where(ok, n, 1.0)
    ax, ay = np.where(ok, d[:, 0] / ns, 1.0), np.where(ok, d[:, 1] / ns, 0.0)
    return np.stack([-ay, ax, np.zeros_like(ax)], 1)


def worst_sum(f, g) -> np.ndarray:
    """max(|f + g|, |f − g|) per row of two (N, 2) image velocities: a target that may cross either way."""
    ff, gg, fg = (f * f).sum(1), (g * g).sum(1), np.abs((f * g).sum(1))
    return np.sqrt(ff + gg + 2.0 * fg)


# =========================================================================== rolling shutter
def line_time_s(readout_s: float, rows: int) -> float:
    """Seconds between two rows of a rolling shutter that reads `rows` rows over readout_s."""
    return float(readout_s) / max(int(rows), 1)


def row_reference(rows: int, timestamp: str = 'middle') -> float:
    """The row the frame's timestamp belongs to."""
    return 0.0 if timestamp == 'start' else 0.5 * (int(rows) - 1)


def row_time(v, readout_s: float, rows: int, timestamp: str = 'middle'):
    """Time (s) at which image row v is read, after the frame's timestamp: (v − v_ref)·T/H (0 for a global
    shutter, readout_s = 0)."""
    return (np.asarray(v, float) - row_reference(rows, timestamp)) * line_time_s(readout_s, rows)


def rolling_skew(intr, W2O, cam_pos, foot, head, velocity, readout_s: float) -> dict:
    """The shear of upright objects between vehicle-frame points foot and head (N, 3 each) that move at `velocity`
    (N, 3 or 3, relative to the vehicle) while a rolling shutter reads intr.height rows over readout_s.

    The object covers Δr = v_head − v_foot rows when frozen; while the rows roll past it its image moves along the
    rows at v̇, so the readout meets its two ends Δr/(1 − v̇·τ) rows apart (τ the line time), Δt = that × τ. The image
    moves by flow × Δt between the two instants: its part across the object's own image direction is the shear, the
    part along it stretches or squeezes the object; Δt never exceeds one readout. Returns arrays (N,): 'skew_px'
    (the shear), 'stretch_px', 'rows',
    'dt_s' (signed: head minus foot), 'inside' (both ends in the image)."""
    foot = np.asarray(foot, float).reshape(-1, 3)
    head = np.asarray(head, float).reshape(-1, 3)
    C = np.asarray(cam_pos, float)
    ub, vb, _, ib = intr.project_dirs((foot - C) @ W2O.T)
    ut, vt, _, it = intr.project_dirs((head - C) @ W2O.T)
    flow = image_flow(intr, W2O, C, 0.5 * (foot + head), velocity)
    tau = line_time_s(readout_s, intr.height)
    rows = vt - vb
    den = 1.0 - flow[:, 1] * tau
    den = np.where(np.abs(den) < 0.2, 0.2 * np.where(den < 0, -1.0, 1.0), den)       # the rows nearly keep pace
    dt = np.clip(rows / den * tau, -float(readout_s), float(readout_s))     # never further apart than one readout
    ax = np.stack([ut - ub, vt - vb], 1)
    n = np.linalg.norm(ax, axis=1)
    e = ax / np.where(n > 1e-9, n, 1.0)[:, None]
    along = (flow * e).sum(1)
    across = flow - along[:, None] * e
    return {'skew_px': np.linalg.norm(across, axis=1) * np.abs(dt), 'stretch_px': along * dt, 'rows': rows,
            'dt_s': dt, 'inside': ib & it}


def visible_top(intr, W2O, cam_pos, foot, height: float, steps: int = 12) -> np.ndarray:
    """How much of an upright object `height` tall standing on vehicle-frame points foot (N, 3) the image holds:
    the largest h ≤ height (N,) whose point foot + h·ẑ is still inside the image (bisected; 0 where the foot itself is
    outside). A camera that looks down cuts a tall object off at the image's edge: the skew is quoted for the part
    it sees."""
    foot = np.asarray(foot, float).reshape(-1, 3)
    C = np.asarray(cam_pos, float)
    up = np.array([0.0, 0.0, 1.0])

    def inside(h):
        return intr.project_dirs((foot + up * np.asarray(h, float)[:, None] - C) @ W2O.T)[3]
    full = np.full(len(foot), float(height))
    lo = np.zeros(len(foot))
    hi = full.copy()
    done = inside(full)
    for _ in range(int(steps)):
        mid = 0.5 * (lo + hi)
        ok = inside(mid)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return np.where(done, full, lo) * inside(np.zeros(len(foot)))


def lidar_projection_error(intr, W2O, cam_pos, range_m, speed_mps, yaw_rate, readout_s, timestamp='middle',
                           grid=IMAGE_GRID) -> dict:
    """The worst error of projecting a lidar point range_m away into a rolling-shutter frame as if every row were
    taken at the frame's timestamp, over a grid of the image inside the lens's field: the point's image velocity
    (ego motion, a static scene) times the row's time offset, in pixels; and the same displacement across the line
    of sight in centimetres. Returns {'px', 'cm', 'row', 'u', 'dt_ms'} at the worst pixel ('px' 0.0 for a global
    shutter)."""
    gu, gv = grid
    U, V = np.meshgrid(np.linspace(0.5, intr.width - 0.5, gu), np.linspace(0.5, intr.height - 0.5, gv))
    u, v = U.ravel(), V.ravel()
    d, th = intr.unproject(u, v)
    keep = th <= intr.max_theta - 1e-6
    out = {'px': 0.0, 'cm': 0.0, 'row': None, 'u': None, 'dt_ms': 0.0}
    if not keep.any() or readout_s <= 0:
        return out
    u, v, d = u[keep], v[keep], d[keep]
    C = np.asarray(cam_pos, float)
    P = C + float(range_m) * (d @ W2O)
    vel = ego_point_velocity(P, speed_mps, yaw_rate)
    flow = image_flow(intr, W2O, C, P, vel)
    dt = row_time(v, readout_s, intr.height, timestamp)
    px = np.linalg.norm(flow, axis=1) * np.abs(dt)
    ray = (P - C) / float(range_m)
    across = vel - (vel * ray).sum(1)[:, None] * ray
    cm = np.linalg.norm(across, axis=1) * np.abs(dt) * 100.0
    k = int(np.argmax(px))
    return {'px': float(px[k]), 'cm': float(cm[k]), 'row': float(v[k]), 'u': float(u[k]),
            'dt_ms': float(dt[k] * 1000.0)}


# =========================================================================== the MTF loss of a smear
class MotionFactor:
    """The share of the still MTF-limited density a smear leaves, for one camera's optics: ratio(smear, distance) =
    ν(smear)/ν(0) of the frequency where the system MTF (core.resolution's, with its motion term) falls to the
    criterion, both capped at Nyquist. Tabulated over SMEAR_PX and, where the optics have a defocus term, over
    distance; 1 at no smear, falling as 1/smear once the smear dominates (so the table is interpolated in
    log(share) against log(smear), exact in that limit, and linearly below its first entry)."""

    def __init__(self, op, level: float, dist_lo: float = 0.3, dist_hi: float = 100.0):
        from . import resolution as RS
        self.op, self.level = op, float(level)
        self.dd = None
        dists = None
        if op.focus_m is not None:
            self.dd = np.geomspace(max(float(dist_lo), 0.05), max(float(dist_hi), 0.06), TABLE_RANGES)
            dists = self.dd
        rows = []
        for s in SMEAR_PX:
            o = dataclasses.replace(op, smear_mm=float(s) * op.pixel_mm)
            rows.append(np.atleast_1d(RS.factor_of(o.frequency_at(self.level, dists), op.nyquist)).astype(float))
        F = np.minimum.accumulate(np.array(rows), axis=0)             # (S, D or 1); never rising with the smear
        self.still = F[0].copy()
        self.R = F / np.maximum(F[0], 1e-12)[None, :]
        self.logR = np.log(np.maximum(self.R[1:], 1e-12))             # the entries with a smear
        self.logs = np.log(SMEAR_PX[1:])

    def _columns(self, dist) -> tuple:
        """The table's two neighbouring distance columns and the weight between them, per point."""
        if self.dd is None:
            z = np.zeros(np.shape(dist), int)
            return z, z, np.zeros(np.shape(dist))
        x = np.log(np.clip(np.asarray(dist, float), self.dd[0], self.dd[-1]))
        xd = np.log(self.dd)
        j = np.clip(np.searchsorted(xd, x, 'right') - 1, 0, len(xd) - 2)
        return j, j + 1, (x - xd[j]) / (xd[j + 1] - xd[j])

    def ratio(self, smear_px, dist=None):
        """The share left by smear_px (N,) at distances dist (N,; ignored without a defocus term)."""
        s = np.clip(np.asarray(smear_px, float), 0.0, SMEAR_PX[-1])
        dist = np.zeros_like(s) if dist is None else np.broadcast_to(np.asarray(dist, float), s.shape)
        j0, j1, u = self._columns(dist)
        first = SMEAR_PX[1]
        x = np.log(np.maximum(s, first))
        i = np.clip(np.searchsorted(self.logs, x, 'right') - 1, 0, len(self.logs) - 2)
        w = (x - self.logs[i]) / (self.logs[i + 1] - self.logs[i])
        lo = self.logR[i, j0] * (1 - u) + self.logR[i, j1] * u
        hi = self.logR[i + 1, j0] * (1 - u) + self.logR[i + 1, j1] * u
        out = np.exp(lo * (1 - w) + hi * w)
        r1 = self.R[1, j0] * (1 - u) + self.R[1, j1] * u                # below the first entry: linear from 1
        return np.where(s < first, 1.0 + (r1 - 1.0) * s / first, out)

    def smear_for(self, need, dist=None):
        """The largest smear (px, N,) that still leaves the share `need` (N,) at distances dist: SMEAR_PX's last
        entry where even that passes, 0 where the share asked for is above 1. The inverse of ratio()."""
        need = np.asarray(need, float)
        dist = np.zeros_like(need) if dist is None else np.broadcast_to(np.asarray(dist, float), need.shape)
        j0, j1, u = self._columns(dist)
        G = self.logR[:, j0] * (1 - u)[None, :] + self.logR[:, j1] * u[None, :]      # (S − 1, N)
        ln = np.log(np.clip(need, 1e-12, None))
        fail = G < ln[None, :]
        k = np.argmax(fail, axis=0)
        none = ~fail.any(axis=0)
        k0 = np.maximum(k - 1, 0)
        n = np.arange(len(need))
        g0, g1 = G[k0, n], G[k, n]
        t = np.where(g0 > g1, (g0 - ln) / np.where(g0 > g1, g0 - g1, 1.0), 0.0)
        s = np.exp(self.logs[k0] + np.clip(t, 0.0, 1.0) * (self.logs[k] - self.logs[k0]))
        first = SMEAR_PX[1]
        r1 = self.R[1, j0] * (1 - u) + self.R[1, j1] * u
        low = first * np.clip((1.0 - need) / np.maximum(1.0 - r1, 1e-12), 0.0, 1.0)   # before the first entry
        return np.where(need > 1.0, 0.0, np.where(none, SMEAR_PX[-1], np.where(k == 0, low, s)))


def box_mtf50_px() -> float:
    """The smear-only limit the table tends to: |sinc(ν·s)| = 0.5 at ν·s = 0.6034 cycles, so a blur of s pixels
    alone puts MTF50 at 0.6034/s cycles per pixel (1.207/s of Nyquist)."""
    return 0.603354


# =========================================================================== inputs
def camera_inputs(project, variant, st: MotionSettings, engine=None, cancel=None) -> dict:
    """Per visible camera uid: the shutter type, readout time, exposure time and vibration rate the study uses, each
    with where it comes from. Runs the metering study (exposure_scene) or the Thermal and vibration study
    (vibration_from_study) when the settings ask for them."""
    from .timing import TimingSettings
    tm = TimingSettings.from_dict(getattr(project.analysis, 'timing', None))
    metered, vib = {}, {}
    notes = []
    if st.exposure_scene:
        from . import isp_photometrics as ISP
        r = ISP.run(project, engine, variant=variant, cancel=cancel)
        if r is None:
            return {}
        sc = (r.scenarios or {}).get(st.exposure_scene) or {}
        metered = {uid: float(c['exposure_ms']) for uid, c in (sc.get('cams') or {}).items()}
        if not metered:
            notes.append(f'The metering study has no scene {st.exposure_scene!r} for this rig: the exposure setting '
                         'is used.')
    if st.vibration_from_study:
        from . import thermo_vib as TV
        r = TV.run(project, engine, variant=variant, cancel=cancel, events=False)
        if r is None:
            return {}
        exp_s = tm.exposure_ms / 1000.0
        for d in r.devices:
            v = d.get('vib') or {}
            # the study's blur is ω_rms across the optical axis × its exposure × the lens's px/rad: read ω back
            if v.get('blur_px') is not None and d.get('px_per_rad') and exp_s > 0:
                vib[d['uid']] = math.degrees(float(v['blur_px']) / (exp_s * float(d['px_per_rad'])))
    out = {'_notes': notes}
    for cam in variant.cameras:
        if not cam.visible:
            continue
        module = project.module_for(cam)
        period_ms = 1000.0 / max(float(module.fps or 0.0), 1e-6)
        if module.shutter in ('rolling', 'global'):
            shutter, sh_status = module.shutter, 'datasheet (the module)'
        else:
            shutter = ASSUMED_SHUTTER
            sh_status = 'assumed: the module states no shutter type (rolling is the worse case)'
        own = (getattr(module, 'modality_params', None) or {}).get('readout_ms')
        try:
            own = float(own)
        except (TypeError, ValueError):
            own = float('nan')
        if shutter == 'global':
            ro, ro_status = 0.0, 'global shutter: every row at once'
        elif st.readout_ms > 0:
            ro, ro_status = st.readout_ms, 'set in the study\'s settings'
        elif math.isfinite(own) and own > 0:
            ro, ro_status = own, 'the module\'s own figure (modality_params.readout_ms)'
        else:
            ro, ro_status = tm.readout_ms, ('assumed: the Sync and timing study\'s readout setting (no library module '
                                            'states a readout time)')
        if ro > period_ms:
            ro, ro_status = period_ms, ro_status + f'; cut to the frame period ({period_ms:.1f} ms)'
        if cam.uid in metered:
            ex = metered[cam.uid]
            ex_status = f'metered: the exposure the metering study settles on ({st.exposure_scene})'
        elif st.exposure_ms > 0:
            ex, ex_status = st.exposure_ms, 'set in the study\'s settings'
        else:
            ex, ex_status = tm.exposure_ms, 'assumed: the Sync and timing study\'s exposure setting, for every camera'
        if cam.uid in vib:
            vb, vb_status = vib[cam.uid], ('the Thermal and vibration study: RMS rate across the optical axis on the '
                                           'road, at that study\'s speed')
        elif st.vibration_deg_s > 0:
            vb, vb_status = st.vibration_deg_s, 'set in the study\'s settings'
        else:
            vb, vb_status = 0.0, 'none'
        out[cam.uid] = {'shutter': shutter, 'shutter_status': sh_status, 'readout_ms': float(ro),
                        'readout_status': ro_status, 'exposure_ms': float(ex), 'exposure_status': ex_status,
                        'vibration_deg_s': float(vb), 'vibration_status': vb_status, 'frame_period_ms': period_ms}
    return out


# =========================================================================== the study
@dataclass
class MotionResult:
    settings: MotionSettings
    variant: str
    variant_uid: str
    grid: dict                      # x0, y0, cell, nx, ny, z (the analysis grid)
    roi: np.ndarray                 # (ny, nx) bool
    cams: list                      # per camera: the row described in to_doc
    maps: dict                      # uid -> {'blur', 'dir', 'blur_target', 'still', 'density', 'density_target',
    #                                 'skew', 'row_dt_ms', 'ground_err_cm'} (ny, nx) float32
    best: dict                      # per cell: 'facing', 'still', 'density', 'density_target' (the best camera's of
    #                                 each), 'blur', 'skew' (the analysis's camera's) and 'cam' (its index)
    metrics: dict
    threshold: float                # px/cm the findings and the pass shares use
    criterion: str                  # the effective-resolution study's MTF criterion
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    seconds: float = 0.0
    finished_at: float = 0.0


_CACHE = ResultCache(CACHE_KEPT, 'motion')
MAP_NAMES = ('blur', 'dir', 'blur_target', 'still', 'density', 'density_target', 'skew', 'row_dt_ms', 'ground_err_cm')


def _variant_of(project, variant=None):
    if variant is None:
        return project.variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    return variant


def _optics_settings(project):
    """The effective-resolution study's settings with its own motion hook off: this study supplies the smear."""
    from . import resolution as RS
    return RS.ResolutionSettings.from_dict({**RS.settings_of(project).to_dict(), 'motion_blur_px': 0.0})


def cache_key(project, settings: MotionSettings | None = None, variant=None, cell=None, z=None) -> str:
    """The key of a design and settings: the design (cache.design_key), the ROI and the analysis grid's settings,
    the minimum density, this study's settings, and the settings of the studies it reads (the optics of the
    effective-resolution study, the exposure and readout of Sync and timing; the metering and the vibration study's
    when they are asked for)."""
    st = settings or settings_of(project)
    a = project.analysis
    if z is None:                       # the height the analysis puts the ground points at (Engine.analyse)
        z = {'ground': 0.0, 'pole05': 0.5, 'pole10': 1.0, 'child': 0.9}.get(a.obstacle_mode, 0.0)
    tm = getattr(a, 'timing', None) or {}
    extra = {'schema': SCHEMA, 'v': CACHE_VERSION, 'settings': st.result_dict(),
             'optics': _optics_settings(project).result_dict(), 'roi': project.roi.to_dict(),
             'cell': round(float(a.cell_m if cell is None else cell), 6), 'z': round(float(z), 6),
             'min_density': a.min_density, 'terrain': getattr(a, 'terrain', None),
             'timing': {k: tm.get(k) for k in ('exposure_ms', 'readout_ms')},
             'visible': [bool(c.visible) for c in _variant_of(project, variant).cameras]}
    if st.exposure_scene:
        extra['metering'] = {k: getattr(a, k, None) for k in ('isp', 'exposure', 'weather')}
    if st.vibration_from_study:
        extra['vibration'] = {k: getattr(a, k, None) for k in ('thermo_vib', 'suspension', 'brackets')}
        extra['timing'] = tm
    return design_key(project, variant, extra)


def cached(project, settings: MotionSettings | None = None, variant=None) -> MotionResult | None:
    """The result for exactly this design and these settings when it has been computed, else None (cheap)."""
    return _CACHE.get(safe_key(cache_key, project, settings, variant, what='motion'))


def clear_cache():
    _CACHE.clear()


def _r(v, nd=4):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, nd) if math.isfinite(f) else None


def run(project, engine=None, res=None, settings: MotionSettings | None = None, variant=None, progress=None,
        cancel=None, use_cache=True) -> MotionResult | None:
    """The study for a variant (default the active one). res: the coverage analysis's result for it; None: it is
    computed here. Returns None when cancelled or when the analysis has no ROI grid. Cached on cache_key."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    stop = cancel or (lambda: False)
    key = safe_key(cache_key, project, st, v, getattr(res, 'cell', None),
                   getattr(res, 'z', None) if res is not None else None, what='motion')
    if not use_cache:
        _CACHE.pop(key)

    def compute():
        return _run(project, engine, res, st, v, progress, stop)
    return _CACHE.get_or_compute(key, compute)


def _stats(x) -> dict | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {'median': _r(float(np.median(x)), 3), 'p90': _r(float(np.quantile(x, 0.9)), 3),
            'max': _r(float(x.max()), 3)}


def _camera(project, cam, ce, inp, st, res, P_all, roi, mine, thr, op, fac, level) -> tuple:
    """One camera's maps and row. mine: the ROI cells where it is the analysis's best camera."""
    from .analysis import camera_frames
    from .lens import resolve
    module, lens = project.module_for(cam), project.lens_for(cam)
    intr = resolve(module, lens)
    _, W2O = camera_frames(cam)
    C = cam.pos()
    shape = roi.shape
    vis = np.asarray(ce.vis, bool)
    facing = np.asarray(ce.dens, np.float32)
    m = {k: np.zeros(shape, np.float32) for k in MAP_NAMES}
    exp_s, ro_s = inp['exposure_ms'] / 1000.0, inp['readout_ms'] / 1000.0
    w_vib = math.radians(inp['vibration_deg_s'])
    V, om, vt = st.speed_mps, st.yaw_rate, st.target_speed_kmh / 3.6
    up = np.array([0.0, 0.0, 1.0])
    jj, ii = np.nonzero(vis)
    row = {'uid': ce.uid, 'tag': ce.tag, 'name': cam.name, 'module': module.name, 'lens': lens.name,
           'projection': intr.projection, 'rows': int(intr.height)}
    tau = line_time_s(ro_s, intr.height)
    ref = row_reference(intr.height, st.timestamp)
    row['inputs'] = {
        'shutter': {'value': inp['shutter'], 'status': inp['shutter_status']},
        'readout_ms': {'value': _r(inp['readout_ms'], 3), 'status': inp['readout_status']},
        'exposure_ms': {'value': _r(inp['exposure_ms'], 4), 'status': inp['exposure_status']},
        'vibration_deg_s': {'value': _r(inp['vibration_deg_s'], 3), 'status': inp['vibration_status']},
        'f_number': {'value': _r(op.f_number, 2), 'status': op.f_number_status},
        'wavelength_um': {'value': _r(op.wavelength_mm * 1000, 3), 'status': op.wavelength_status},
        'frame_period_ms': {'value': _r(inp['frame_period_ms'], 3), 'status': 'datasheet (the module\'s frame rate)'},
    }
    row['row_time'] = {'line_time_us': _r(tau * 1e6, 3), 'timestamp_row': _r(ref, 1),
                       'first_row_ms': _r(-ref * tau * 1000, 4),
                       'last_row_ms': _r((intr.height - 1 - ref) * tau * 1000, 4),
                       'formula': 't(row) = (row − timestamp_row) × line time, after the frame\'s timestamp'}
    lp = lidar_projection_error(intr, W2O, C, st.fusion_range_m, V, om, ro_s, st.timestamp)
    row['lidar_projection'] = {'range_m': st.fusion_range_m, 'worst_px': _r(lp['px'], 2), 'worst_cm': _r(lp['cm'], 2),
                               'at_row': _r(lp['row'], 1), 'row_dt_ms': _r(lp['dt_ms'], 3)}
    funcs = None
    if len(ii):
        P = P_all[jj, ii]
        Pt = P + up * st.target_height_m
        dist = np.linalg.norm(P - C, axis=1)
        dist_t = np.linalg.norm(Pt - C, axis=1)
        # the image velocity is linear in the speed and the yaw rate: flow = V·a + ω·b
        a = image_flow(intr, W2O, C, P, ego_point_velocity(P, 1.0, 0.0))
        b = image_flow(intr, W2O, C, P, ego_point_velocity(P, 0.0, 1.0))
        vib = vibration_flow(intr, W2O, C, P) * w_vib
        flow = V * a + om * b
        rate = np.sqrt((flow * flow).sum(1) + vib * vib)                          # px/s
        blur = rate * exp_s
        flow_t = image_flow(intr, W2O, C, Pt, ego_point_velocity(Pt, V, om))
        cross = image_flow(intr, W2O, C, Pt, crossing_tangent(C, Pt) * vt)
        _, _, _, in_t = intr.project_dirs((Pt - C) @ W2O.T)
        vib_t = vibration_flow(intr, W2O, C, Pt) * w_vib
        blur_t = np.sqrt(worst_sum(flow_t, cross) ** 2 + vib_t * vib_t) * exp_s
        # the still MTF-limited share exactly as the effective-resolution study takes it, then the smear's loss
        from . import resolution as RS
        if op.focus_m is not None:
            dd = np.geomspace(max(float(dist.min()), 0.05), max(float(dist.max()), 0.06), RS.RANGE_SAMPLES)
            still_f = np.interp(dist, dd, RS.factor_of(op.frequency_at(level, dd), op.nyquist))
        else:
            still_f = np.full(len(dist), float(RS.factor_of(op.frequency_at(level), op.nyquist)))
        f0 = facing[jj, ii]
        still = f0 * still_f
        m['blur'][jj, ii] = blur
        m['dir'][jj, ii] = np.degrees(np.arctan2(flow[:, 1], flow[:, 0]))
        m['blur_target'][jj, ii] = np.where(in_t, blur_t, 0.0)
        m['still'][jj, ii] = still
        m['density'][jj, ii] = still * fac.ratio(blur, dist)
        m['density_target'][jj, ii] = np.where(in_t, still * fac.ratio(blur_t, dist_t), 0.0)
        # rolling shutter: the cell's row, its time, the ground position error, the skew of an object standing there
        _, vrow, _, _ = intr.project_dirs((P - C) @ W2O.T)
        dt = row_time(vrow, ro_s, intr.height, st.timestamp)
        vel = ego_point_velocity(P, V, om)
        m['row_dt_ms'][jj, ii] = dt * 1000.0
        m['ground_err_cm'][jj, ii] = np.linalg.norm(vel, axis=1) * np.abs(dt) * 100.0
        seen_h = visible_top(intr, W2O, C, P, st.object_height_m)
        head = P + up * seen_h[:, None]
        sk = rolling_skew(intr, W2O, C, P, head, ego_point_velocity(0.5 * (P + head), V, om), ro_s)
        sk['inside'] = sk['inside'] & (seen_h > 0.05)
        m['skew'][jj, ii] = np.where(sk['inside'], sk['skew_px'], 0.0)
        # the cells this camera answers for: the analysis's best camera there, passing the minimum when still
        sel = (mine & vis)[jj, ii]
        scope = 'the ROI cells where this is the analysis\'s best camera'
        if not (sel & (still >= thr)).any():
            sel = (roi & vis)[jj, ii]
            scope = 'the ROI cells this camera sees (it is the best camera on none that passes)'
        ok = sel & (still >= thr)
        # the largest smear each of those cells stands, and from it the exposure and the speed
        s_max = fac.smear_for(thr / np.maximum(still[ok], 1e-9), dist[ok])
        a_ok, b_ok, vib_ok = a[ok], b[ok], vib[ok]

        def rate_at(speed):
            f = speed * a_ok + om * b_ok
            return np.sqrt((f * f).sum(1) + vib_ok * vib_ok)

        funcs = (s_max, rate_at)
        row['scope'] = scope
        seen = (roi & vis)[jj, ii]
        row['roi'] = {'seen_m2': _r(float(seen.sum()) * res.grid.cell ** 2, 3),
                      'passing_still_m2': _r(float(ok.sum()) * res.grid.cell ** 2, 3),
                      'blur_px': _stats(blur[sel]) if sel.any() else None,
                      'blur_target_px': _stats(blur_t[sel & in_t]) if (sel & in_t).any() else None,
                      'image_speed_px_s': _stats(rate[sel]) if sel.any() else None,
                      'skew_px': _stats(sk['skew_px'][sel & sk['inside']]) if (sel & sk['inside']).any() else None,
                      'ground_error_cm': _stats(m['ground_err_cm'][jj, ii][sel]) if sel.any() else None}
        if ok.any():
            row['roi']['passing_moving_pct'] = _r(100.0 * float(np.mean(blur[ok] <= s_max)), 2)
        k = np.flatnonzero(sel & sk['inside'] & (dist >= SKEW_MIN_RANGE_M))
        if not len(k):
            k = np.flatnonzero(sel & sk['inside'])
        if len(k):
            w = k[int(np.argmax(sk['skew_px'][k]))]
            row['skew_worst'] = {'x': _r(P[w, 0], 3), 'y': _r(P[w, 1], 3), 'range_m': _r(dist[w], 3),
                                 'skew_px': _r(sk['skew_px'][w], 2), 'stretch_px': _r(sk['stretch_px'][w], 2),
                                 'rows': _r(abs(sk['rows'][w]), 1), 'dt_ms': _r(abs(sk['dt_s'][w]) * 1000, 3),
                                 'object_height_m': st.object_height_m, 'height_in_image_m': _r(seen_h[w], 2)}
    else:
        row['scope'] = 'this camera sees none of the ROI'
        row['roi'] = {'seen_m2': 0.0, 'passing_still_m2': 0.0}
    row.update(_limits_of(funcs, exp_s, V, st, inp))
    return m, row


def _limits_of(funcs, exp_s, V, st, inp) -> dict:
    """The longest exposure at the set speed and the top speed at the set exposure for which keep_pct of the cells
    the camera passes when still keep passing. None: no such cell; 'unlimited': the motion never costs that share."""
    out = {'max_exposure_ms': None, 'max_exposure_note': '', 'top_speed_kmh': None, 'top_speed_note': ''}
    if funcs is None or not len(funcs[0]):
        out['max_exposure_note'] = out['top_speed_note'] = 'no ROI cell of this camera passes the minimum when still'
        return out
    s_max, rate_at = funcs
    keep = st.keep_pct / 100.0
    rate = rate_at(V)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_cell = np.where(rate > 1e-9, s_max / np.where(rate > 1e-9, rate, 1.0), np.inf)
    t = float(np.quantile(t_cell, 1.0 - keep, method='lower')) if np.isfinite(t_cell).any() else math.inf
    if not math.isfinite(t):
        out['max_exposure_note'] = 'unlimited: the image does not move at these settings'
    else:
        out['max_exposure_ms'] = _r(t * 1000.0, 4)
        if t * 1000.0 >= inp['frame_period_ms']:
            out['max_exposure_note'] = 'longer than the frame period: motion does not limit the exposure'

    def share(speed):
        return float(np.mean(rate_at(speed) * exp_s <= s_max))
    top = TOP_SPEED_KMH / 3.6
    if share(0.0) < keep:
        out['top_speed_kmh'] = 0.0
        out['top_speed_note'] = 'the yaw rate or the vibration alone costs more than the share allowed'
    elif share(top) >= keep:
        out['top_speed_kmh'] = TOP_SPEED_KMH
        out['top_speed_note'] = f'not limited below {TOP_SPEED_KMH:g} km/h'
    else:
        lo, hi = 0.0, top
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if share(mid) >= keep else (lo, mid)
        out['top_speed_kmh'] = _r(lo * 3.6, 2)
    return out


def _run(project, engine, res, st, v, progress, stop) -> MotionResult | None:
    from . import resolution as RS
    from .analysis import Engine
    t0 = time.perf_counter()

    def prog(f):
        if progress is not None:
            progress(min(max(float(f), 0.0), 1.0))
    eng = engine or Engine()
    if res is None:
        res = eng.analyse(project, v)
        if res is None:
            return None
    prog(0.05)
    inputs = camera_inputs(project, v, st, eng, stop)
    if not inputs or stop():
        return None
    notes = list(inputs.pop('_notes', []))
    prog(0.2)
    g = res.grid
    roi = np.asarray(g.roi, bool)
    shape = roi.shape
    P_all = g.points(res.z)
    by_uid = {c.uid: c for c in v.cameras}
    thr = st.issue_density if st.issue_density > 0 else float(project.analysis.min_density)
    rs_st = _optics_settings(project)
    level = RS.LEVEL[rs_st.criterion]
    if getattr(res, 'terrain', None) is not None:
        notes.append('A road profile is switched on: the analysis\'s visibility follows it, while the motion here is '
                     'that over the flat plane under the car.')
    maps, rows = {}, []
    n = len(res.cams)
    stack = {k: np.zeros((n,) + shape, np.float32) for k in ('facing', 'still', 'density', 'density_target', 'blur',
                                                             'skew')}
    tables: dict = {}
    far = float(np.linalg.norm(P_all.reshape(-1, 3)[:, :2], axis=1).max()) + 10.0
    for i, ce in enumerate(res.cams):
        if stop():
            return None
        cam = by_uid.get(ce.uid)
        if cam is None or ce.uid not in inputs:
            continue
        module, lens = project.module_for(cam), project.lens_for(cam)
        op = RS.optics_of(module, lens, rs_st)
        tk = dataclasses.astuple(op)
        if tk not in tables:                       # cameras of the same module and lens share the table
            tables[tk] = MotionFactor(op, level, 0.05, far)
        m, row = _camera(project, cam, ce, inputs[ce.uid], st, res, P_all, roi, (res.best == i) & roi, thr, op,
                               tables[tk], level)
        maps[ce.uid] = m
        rows.append(row)
        stack['facing'][i] = np.asarray(ce.dens, np.float32)
        for k in ('still', 'density', 'density_target', 'blur', 'skew'):
            stack[k][i] = m[k]
        prog(0.2 + 0.75 * (i + 1) / max(n, 1))
    best = {k: (stack[k].max(axis=0) if n else np.zeros(shape, np.float32))
            for k in ('facing', 'still', 'density', 'density_target')}
    bc = np.asarray(res.best, np.int64)
    pick = np.clip(bc, 0, max(n - 1, 0))
    for k in ('blur', 'skew'):                     # the analysis's camera's own figure at each cell
        best[k] = (np.take_along_axis(stack[k], pick[None], 0)[0] * (bc >= 0) if n else np.zeros(shape, np.float32))
    best['cam'] = np.asarray(res.best, np.int8)
    out = MotionResult(settings=st, variant=v.name, variant_uid=v.uid,
                       grid={'x0': g.x0, 'y0': g.y0, 'cell': g.cell, 'nx': g.nx, 'ny': g.ny, 'z': res.z},
                       roi=roi, cams=rows, maps=maps, best=best, metrics={}, threshold=thr, criterion=rs_st.criterion,
                       notes=notes)
    out.metrics = _metrics(out, res)
    out.findings = _findings(project, out, res)
    out.seconds = time.perf_counter() - t0
    out.finished_at = time.time()
    prog(1.0)
    return out


def _metrics(out: MotionResult, res) -> dict:
    roi, best, thr = out.roi, out.best, out.threshold
    cell = out.grid['cell']
    n = max(int(roi.sum()), 1)
    a = cell * cell
    covered = roi & (np.asarray(res.count) > 0)

    def pct(mask):
        return 100.0 * float((roi & mask).sum()) / n
    still_ok, mov_ok, tgt_ok = best['still'] >= thr, best['density'] >= thr, best['density_target'] >= thr
    m = {'threshold_px_cm': thr, 'roi_cells': int(roi.sum()), 'roi_area_m2': float(roi.sum()) * a,
         'covered_pct': pct(covered), 'facing_ok_pct': pct(best['facing'] >= thr), 'still_ok_pct': pct(still_ok),
         'moving_ok_pct': pct(mov_ok), 'target_ok_pct': pct(tgt_ok),
         'lost_pct': pct(still_ok & ~mov_ok), 'lost_m2': float((roi & still_ok & ~mov_ok).sum()) * a}
    for k in ('still', 'density', 'density_target', 'blur'):
        x = best[k][covered]
        worst = 'max' if k == 'blur' else 'min'                         # the bad end of each figure
        m[f'median_{k}'] = float(np.median(x)) if covered.any() else 0.0
        m[f'{worst}_{k}'] = float(getattr(x, worst)()) if covered.any() else 0.0
    m['median_skew'] = float(np.median(best['skew'][covered])) if covered.any() else 0.0
    # the worst skew is each camera's own worst case (objects at least SKEW_MIN_RANGE_M from the lens)
    m['worst_skew_px'] = max(((c.get('skew_worst') or {}).get('skew_px') or 0.0 for c in out.cams), default=0.0)
    ex = [c['max_exposure_ms'] for c in out.cams if c.get('max_exposure_ms') is not None]
    sp = [c['top_speed_kmh'] for c in out.cams if c.get('top_speed_kmh') is not None]
    m['max_exposure_ms'] = min(ex) if ex else None
    m['top_speed_kmh'] = min(sp) if sp else None
    m['worst_lidar_projection_px'] = max((c['lidar_projection']['worst_px'] or 0.0 for c in out.cams), default=0.0)
    m['worst_lidar_projection_cm'] = max((c['lidar_projection']['worst_cm'] or 0.0 for c in out.cams), default=0.0)
    return m


def _findings(project, out: MotionResult, res) -> list:
    """Ground that reaches the minimum density when the car stands still and loses it at the set speed; a rolling
    shutter that shears an upright object by more than the stated number of pixels."""
    from .analysis import describe_location
    st, thr, m = out.settings, out.threshold, out.metrics
    found = []
    if not out.cams:
        return found
    g = res.grid
    lost = out.roi & (out.best['still'] >= thr) & (out.best['density'] < thr)
    how = f'{st.speed_kmh:g} km/h' + (f' and {st.yaw_rate_deg_s:g}°/s of yaw' if st.yaw_rate_deg_s else '')
    if lost.any() and m['lost_pct'] >= st.issue_min_pct:
        jj, ii = np.nonzero(lost)
        k = int(np.argmax(out.best['blur'][jj, ii]))
        j, i = int(jj[k]), int(ii[k])
        x, y = round(float(g.xs[i]), 3) + 0.0, round(float(g.ys[j]), 3) + 0.0       # (no −0.00 in the text)
        ci = int(out.best['cam'][j, i])
        tight = [c for c in out.cams if c.get('max_exposure_ms') is not None]
        r = min(tight, key=lambda c: c['max_exposure_ms']) if tight else (out.cams[ci] if 0 <= ci < len(out.cams)
                                                                          else out.cams[0])
        ex = r['inputs']['exposure_ms']
        advice = ''
        if r.get('max_exposure_ms') is not None:
            advice = (f' {r["tag"]} is the tightest: it keeps {st.keep_pct:g} % of the ground it passes when still up '
                      f'to an exposure of {r["max_exposure_ms"]:.2f} ms at this speed')
            if r.get('top_speed_kmh'):
                advice += f', or up to {r["top_speed_kmh"]:.0f} km/h at {ex["value"]:g} ms'
            advice += '.'
        found.append({
            'severity': 'warning', 'kind': 'motion_density', 'camera': r['tag'], 'uids': [r['uid']],
            'where': (x, y),
            'message': (f'At {how} {m["lost_pct"]:.0f} % of the ROI ({m["lost_m2"]:.1f} m²) that reaches the '
                        f'{thr:g} px/cm minimum when the car stands still no longer does: motion blur during the '
                        f'{ex["value"]:g} ms exposure ({ex["status"].split(":")[0]}). The worst point '
                        f'({describe_location(x, y, project)}, x {x:.2f} m, y {y:.2f} m) is smeared by '
                        f'{float(out.best["blur"][j, i]):.0f} px and resolved at '
                        f'{float(out.best["density"][j, i]):.2f} px/cm along the smear.{advice}')})
    over = [c for c in out.cams if ((c.get('skew_worst') or {}).get('skew_px') or 0.0) > st.skew_limit_px]
    if over:
        r = max(over, key=lambda c: c['skew_worst']['skew_px'])
        w, lp, ro = r['skew_worst'], r['lidar_projection'], r['inputs']['readout_ms']
        others = [c['tag'] for c in over if c is not r]
        cut = w['height_in_image_m'] < st.object_height_m - 0.01
        top = f'the image\'s edge ({w["height_in_image_m"]:g} m of it is in the image)' if cut else 'its head'
        found.append({
            'severity': 'warning', 'kind': 'rolling_skew', 'camera': r['tag'], 'uids': [c['uid'] for c in over],
            'where': (w['x'], w['y']),
            'message': (f'{r["tag"]}\'s rolling shutter (readout {ro["value"]:g} ms, {ro["status"].split(":")[0]}) '
                        f'shears an upright object {st.object_height_m:g} m tall at x {w["x"]:.2f} m, y {w["y"]:.2f} m '
                        f'by {w["skew_px"]:.0f} px between its foot and {top} at {how} (limit '
                        f'{st.skew_limit_px:g} px): the two are read {w["dt_ms"]:.1f} ms apart. A lidar point '
                        f'{lp["range_m"]:g} m away projected into its frame without the row time lands up to '
                        f'{lp["worst_px"]:.0f} px ({lp["worst_cm"]:.0f} cm) off.'
                        + (f' Also over the limit: {", ".join(others)}.' if others else '')
                        + ' Compensate with each row\'s time, or use a global-shutter module.')})
    return found


# =========================================================================== issues
def issues(project, vg=None) -> list:
    """For the Issues list, from the cached result only (nothing when the study has not run for this design)."""
    from .rules import Issue
    v = project.variant
    if not any(c.visible for c in v.cameras):
        return []
    res = cached(project, None, v)
    if res is None:
        return []
    return [Issue(f['severity'], f['message'], f.get('camera') or '—', list(f.get('uids') or []), 'motion',
                  tuple(f['where']) if f.get('where') else None) for f in res.findings]


# =========================================================================== documents and files
def _text(res: MotionResult) -> str:
    m, st = res.metrics, res.settings
    if not res.cams:
        return 'No visible camera: nothing moves across a sensor.'
    ex = sorted({c['inputs']['exposure_ms']['value'] for c in res.cams})
    exs = f'{ex[0]:g} ms' if len(ex) == 1 else f'{ex[0]:g} to {ex[-1]:g} ms'
    how = f'{st.speed_kmh:g} km/h' + (f' and {st.yaw_rate_deg_s:g}°/s of yaw' if st.yaw_rate_deg_s else '')
    text = (f'At {how} with a {exs} exposure {m["moving_ok_pct"]:.0f} % of the ROI still reaches '
            f'{m["threshold_px_cm"]:g} px/cm on the ground ({m["still_ok_pct"]:.0f} % standing still, MTF counted, '
            f'{res.criterion.upper()}) and {m["target_ok_pct"]:.0f} % on a target {st.target_height_m:g} m up crossing '
            f'at {st.target_speed_kmh:g} km/h.')
    if m.get('max_exposure_ms') is not None:
        text += f' The tightest camera keeps its ground up to {m["max_exposure_ms"]:.2f} ms at this speed'
        top = m.get('top_speed_kmh')
        text += ('.' if top is None else ', and at this exposure not at any speed.' if top <= 0
                 else f', or up to {top:.0f} km/h at this exposure.')
    skew = m.get('worst_skew_px') or 0.0
    if skew > 0:
        text += (f' Rolling shutter: an upright {st.object_height_m:g} m object is sheared by up to {skew:.0f} px; an '
                 f'uncompensated lidar point at {st.fusion_range_m:g} m lands up to '
                 f'{m["worst_lidar_projection_px"]:.0f} px ({m["worst_lidar_projection_cm"]:.0f} cm) off.')
    return text


def _camera_summary(r: dict) -> dict:
    return {k: r.get(k) for k in ('tag', 'name', 'lens', 'inputs', 'row_time', 'scope', 'roi', 'max_exposure_ms',
                                  'max_exposure_note', 'top_speed_kmh', 'top_speed_note', 'skew_worst',
                                  'lidar_projection')}


def summary(res: MotionResult) -> dict:
    """The compact result for the assistant and the batch's printout."""
    st = res.settings
    return {'schema': SCHEMA, 'variant': res.variant, 'criterion': res.criterion,
            'threshold_px_cm': _r(res.threshold, 3), 'text': _text(res),
            'settings': st.to_dict(), 'metrics': {k: _r(v, 3) for k, v in res.metrics.items()},
            'cameras': [_camera_summary(r) for r in res.cams],
            'findings': [{k: (list(v) if isinstance(v, tuple) else v) for k, v in f.items() if k != 'uids'}
                         for f in res.findings],
            'assumed': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT), 'notes': list(res.notes),
            'meaning': ('still: the MTF-limited density facing the camera with nothing moving (the '
                        'effective-resolution study\'s); moving: the same with the ego motion\'s blur on the ground, '
                        'along the blur; target: with a crossing target\'s blur at the target height. max_exposure_ms '
                        'and top_speed_kmh: up to where the camera keeps keep_pct of the ground it passes when still. '
                        'px/cm, px, ms, km/h.'),
            'seconds': _r(res.seconds, 2)}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _r(o, 6)
    return o


def to_doc(res: MotionResult, project=None) -> dict:
    st = res.settings
    return _clean({
        'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': res.variant, 'frame': FRAME,
        'units': {'position': 'm (vehicle frame)', 'density': 'px/cm', 'blur': 'px', 'image_speed': 'px/s',
                  'time': 'ms', 'speed': 'km/h', 'angle': 'deg (image: from +u towards +v, v down)'},
        'settings': st.to_dict(), 'criterion': res.criterion, 'threshold_px_cm': res.threshold, 'text': _text(res),
        'method': __doc__.split('Frame: the vehicle')[0].strip(),
        'assumptions': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT),
        'grid': res.grid, 'metrics': res.metrics, 'cameras': res.cams, 'findings': res.findings,
        'notes': list(res.notes), 'seconds': _r(res.seconds, 2)})


CAMERA_COLUMNS = ('camera', 'name', 'lens', 'shutter', 'shutter_status', 'readout_ms', 'readout_status',
                  'line_time_us', 'exposure_ms', 'exposure_status', 'vibration_deg_s', 'blur_median_px',
                  'blur_p90_px', 'blur_max_px', 'target_blur_median_px', 'passing_still_m2', 'passing_moving_pct',
                  'max_exposure_ms', 'top_speed_kmh', 'skew_worst_px', 'skew_x_m', 'skew_y_m', 'skew_dt_ms',
                  'ground_error_max_cm', 'lidar_range_m', 'lidar_projection_px', 'lidar_projection_cm')


def cameras_csv(res: MotionResult) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CAMERA_COLUMNS)
    for r in res.cams:
        i, roi, sk, lp = r['inputs'], r.get('roi') or {}, r.get('skew_worst') or {}, r['lidar_projection']
        b, bt, ge = roi.get('blur_px') or {}, roi.get('blur_target_px') or {}, roi.get('ground_error_cm') or {}
        w.writerow([r['tag'], r['name'], r['lens'], i['shutter']['value'], i['shutter']['status'],
                    i['readout_ms']['value'], i['readout_ms']['status'], r['row_time']['line_time_us'],
                    i['exposure_ms']['value'], i['exposure_ms']['status'], i['vibration_deg_s']['value'],
                    b.get('median'), b.get('p90'), b.get('max'), bt.get('median'), roi.get('passing_still_m2'),
                    roi.get('passing_moving_pct'), r.get('max_exposure_ms'), r.get('top_speed_kmh'),
                    sk.get('skew_px'), sk.get('x'), sk.get('y'), sk.get('dt_ms'), ge.get('max'), lp['range_m'],
                    lp['worst_px'], lp['worst_cm']])
    return buf.getvalue()


def cells_csv(res: MotionResult) -> str:
    """Every ROI cell: the best camera's density of each kind (the cameras may differ between the columns), and the
    analysis's camera's blur, its direction in the image, the skew and the row time there."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(('x_m', 'y_m', 'analysis_camera', 'facing_px_cm', 'still_px_cm', 'moving_px_cm', 'target_px_cm',
                'blur_px', 'blur_dir_deg', 'target_blur_px', 'skew_px', 'row_dt_ms', 'ground_error_cm'))
    g, b = res.grid, res.best
    tags = [r['tag'] for r in res.cams]
    uids = [r['uid'] for r in res.cams]
    jj, ii = np.nonzero(res.roi)
    for j, i in zip(jj.tolist(), ii.tolist()):
        k = int(b['cam'][j, i])
        mp = res.maps.get(uids[k]) if 0 <= k < len(uids) else None
        own = [round(float(mp[n][j, i]), 4) for n in ('blur', 'dir', 'blur_target', 'skew', 'row_dt_ms',
                                                      'ground_err_cm')] if mp is not None else [''] * 6
        w.writerow([round(g['x0'] + (i + 0.5) * g['cell'], 4), round(g['y0'] + (j + 0.5) * g['cell'], 4),
                    tags[k] if 0 <= k < len(tags) else '']
                   + [round(float(b[n][j, i]), 4) for n in ('facing', 'still', 'density', 'density_target')] + own)
    return buf.getvalue()


# plan-view colours (BGR): what the motion costs each ROI cell
_COLOURS = (('not seen by a camera', (70, 70, 70)),
            ('below the minimum even standing still', (60, 60, 220)),
            ('passes standing still, not at this speed', (40, 150, 245)),
            ('passes on the ground at this speed, not on a crossing target', (60, 215, 240)),
            ('passes at this speed', (110, 180, 70)))


def map_png(res: MotionResult, size=720) -> bytes:
    """The ROI in plan view (x forward = up, y left = left), each cell coloured by what the motion costs it against
    the minimum density."""
    import cv2
    from .pngtext import put_text
    b, thr, st = res.best, res.threshold, res.settings
    cls = np.full(res.roi.shape, -1, np.int8)
    cls[res.roi] = 0
    cls[res.roi & (b['facing'] > 0)] = 1
    cls[res.roi & (b['still'] >= thr)] = 2
    cls[res.roi & (b['still'] >= thr) & (b['density'] >= thr)] = 3
    cls[res.roi & (b['still'] >= thr) & (b['density'] >= thr) & (b['density_target'] >= thr)] = 4
    img = np.full(cls.shape + (3,), 255, np.uint8)
    for k, (_, col) in enumerate(_COLOURS):
        img[cls == k] = col
    # rows are y (left positive), columns x (forward positive): turn so forward is up and left is left
    plan = np.ascontiguousarray(img.transpose(1, 0, 2)[::-1, ::-1])
    h, w = plan.shape[:2]
    s = max(1, int((size - 120) / max(h, w)))
    plan = cv2.resize(plan, (w * s, h * s), interpolation=cv2.INTER_NEAREST)
    out = np.full((plan.shape[0] + 120, max(plan.shape[1], 620), 3), 255, np.uint8)
    out[:plan.shape[0], :plan.shape[1]] = plan
    y0 = plan.shape[0] + 16
    put_text(out, f'{res.variant}: {st.speed_kmh:g} km/h, yaw {st.yaw_rate_deg_s:g} deg/s, against {thr:g} px/cm '
                  f'({res.criterion.upper()})', (8, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    for k, (label, col) in enumerate(_COLOURS):
        y = y0 + 18 * (k + 1)
        cv2.rectangle(out, (8, y - 10), (20, y + 2), col, -1)
        put_text(out, label, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    return cv2.imencode('.png', out)[1].tobytes()


FILE_NAMES = ('motion_and_shutter.json', 'motion_and_shutter_cameras.csv', 'motion_and_shutter_cells.csv',
              'motion_and_shutter.png')


def export_names(project, variant=None) -> list:
    """The files an export writes for this variant ([]: no visible camera, nothing to export)."""
    v = _variant_of(project, variant)
    return list(FILE_NAMES) if any(c.visible for c in v.cameras) else []


def files(res: MotionResult, project=None) -> list:
    return [(FILE_NAMES[0], json.dumps(to_doc(res, project), indent=1, ensure_ascii=False).encode('utf-8')),
            (FILE_NAMES[1], cameras_csv(res).encode('utf-8')), (FILE_NAMES[2], cells_csv(res).encode('utf-8')),
            (FILE_NAMES[3], map_png(res))]


def export(res: MotionResult, project, out_dir) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, data in files(res, project):
        p = os.path.join(out_dir, name)
        with open(p, 'wb') as fh:
            fh.write(data)
        paths.append(p)
    return paths


def _camera_line(r: dict) -> str:
    i, roi, sk = r.get('inputs') or {}, r.get('roi') or {}, r.get('skew_worst') or {}
    lp = r.get('lidar_projection') or {}
    b = roi.get('blur_px') or {}
    ex, sp = r.get('max_exposure_ms'), r.get('top_speed_kmh')
    ex_t = '—' if ex is None else f'{ex:.2f} ms'
    sp_t = '—' if sp is None else f'{sp:.0f} km/h'
    val = {k: (i.get(k) or {}).get('value') for k in ('exposure_ms', 'shutter', 'readout_ms')}
    return (f'{r.get("tag")}: blur median {b.get("median")} px (max {b.get("max")}) at {val["exposure_ms"]} ms; keeps '
            f'its ground up to {ex_t} or {sp_t}; {val["shutter"]} shutter, readout {val["readout_ms"]} ms, skew '
            f'{sk.get("skew_px", 0)} px, lidar point at {lp.get("range_m")} m off by {lp.get("worst_px")} px '
            f'({lp.get("worst_cm")} cm)')


def export_preview(files_) -> str:
    """The Export dialog's preview: the summary sentence, a line per camera, the findings."""
    doc = json.loads(files_[0][1])
    lines = [doc.get('text', '')] + [_camera_line(r) for r in doc.get('cameras') or []]
    lines += [f'{f["severity"]}: {f["message"]}' for f in doc.get('findings') or []]
    return '\n'.join(lines)


# =========================================================================== batch (vantage/batch18.py)
def batch(project, eng, args, helpers) -> int:
    """--motion [OUT.json|DIR]. 3: ground that reaches the minimum density standing still loses it at the set speed
    (the motion_density finding); 2: no visible camera."""
    import sys
    from ..batch18 import write
    if not any(c.visible for c in project.variant.cameras):
        print('motion and shutter: no visible camera in the variant', file=sys.stderr)
        return 2
    d = settings_of(project).to_dict()
    for k, a in (('speed_kmh', getattr(args, 'motion_speed', None)),
                 ('yaw_rate_deg_s', getattr(args, 'motion_yaw_rate', None)),
                 ('exposure_ms', getattr(args, 'motion_exposure', None)),
                 ('readout_ms', getattr(args, 'motion_readout', None))):
        if a is not None:
            d[k] = a
    res = run(project, eng, settings=MotionSettings.from_dict(d), progress=helpers['progress']('motion and shutter'))
    print('', file=sys.stderr)
    if res is None:
        print('motion and shutter: the analysis has no region of interest', file=sys.stderr)
        return 2
    write(lambda: to_doc(res, project), args.motion, helpers, '--motion', lambda dst: export(res, project, dst))
    print(f'motion and shutter: {_text(res)}', file=sys.stderr)
    for r in res.cams:
        print('  ' + _camera_line(r), file=sys.stderr)
    for f in res.findings:
        print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    return 3 if any(f['kind'] == 'motion_density' for f in res.findings) else 0
