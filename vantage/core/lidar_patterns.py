"""Lidar scan patterns: where a lidar's points really go, and what that means for the points on a target.

core.sensors models a lidar as even rings: every channel at its elevation, a point every h_res of azimuth, the same
points every frame. Real units differ in three ways that change the point density on a target, and this module
describes them as DATA on the sensor model (no code per vendor):

    SensorModel.params['scan_pattern'] = {'kind': 'rings' | 'rosette' | 'raster', ...}        (PATTERN_KEYS)

rings    the channels' elevations are the model's own (its `beams` table, non-uniform where the maker's is, or the
         even spread); `az_offsets_deg` shifts each channel's column in azimuth (staggered firing: lowest beam
         first, as the elevations). A model without a description is this pattern with no offsets: the default, and
         every figure of the existing studies is then what it was.
rosette  a two-prism (Risley) scanner. Each prism bends the beam by a fixed angle δ and spins at its own rate f; to
         first order (thin prisms, small angles: Marshall 1999) the beam's deflection is the sum of two rotating
         vectors, δ1·e^(i·2π·f1·t) + δ2·e^(i·2π·f2·t): a rosette inside a circle of half-angle δ1 + δ2 about the
         sensor's +x axis, dense at the centre and at the rim, that never quite repeats when f1/f2 is not a ratio of
         small integers. The points on a target therefore depend on how long the points are gathered.
raster   one beam (a MEMS mirror) or one frame of beams (a flash unit) scanning `lines` lines over the model's
         field: zig-zag or one way, a linear or a sinusoidal (resonant-mirror) sweep, optionally `interlace` frames
         whose lines fall between each other's, so the field fills over a few frames.

pattern_directions(model, t0, t1) gives the unit directions (sensor frame) and the times of every point fired in
[t0, t1): deterministic, with the rosette's start phases drawn from the pattern's seed (numpy's seeded generator;
no other randomness anywhere). From it the module counts, per lidar:

- points on a target of a given size at a given range and bearing, against the integration time (the number that
  matters for a non-repetitive scanner), over a few seeded start times (median, lowest, highest);
- the vertical gap between neighbouring scan lines at a range (median and largest, in degrees and metres);
- the share of the field covered after N frames (cells of coverage_cell_deg: a beam's footprint, assumed).

For the studies that count points on thousands of placements (core.sensor_coverage, the lidar calibration planner)
generating points is too slow, so a rosette or raster lidar is counted from its long-run point density instead
(PatternCounter): for a raster the share of the sweep's time spent over the target, in closed form; for a rosette
the density of the sum of two rotating vectors, P(ρ ≤ x) = 1 − acos((x² − δ1² − δ2²)/(2·δ1·δ2))/π, spread evenly
around the axis. The validation checks compare both with counting generated points.

Library: the app's sensor library holds real products only, each with a source that was read (tests enforce it), and
no network was available to read a maker's scan-pattern figures for this round. So the patterns ship as GENERIC
models (generic_models(): no product, every figure marked `assumed`), which a project can hold as its own sensor
model or the study can try on a project's lidars (settings.as_model); a real unit's pattern is entered from its
datasheet in the same keys.

Limits (LIMITS_TEXT): the Risley model is first order (real prisms bend a little more off axis and the pattern is
slightly non-circular); a raster's flyback and a MEMS mirror's exact drive are a duty factor and a sine; beam
divergence, multiple returns and range-dependent drop-out are not modelled; the target is a flat rectangle facing
the lidar and nothing of the vehicle is tested in between (Lidar and radar coverage does that).

Angles in degrees, sensor frame as core.sensors (x forward, y left, z up; azimuth counter-clockwise from +x).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import sensors as S
from .cache import ResultCache, design_key, safe_key

SCHEMA = 'vantage.lidar_scan_patterns/1'
CACHE_VERSION = 1
CACHE_KEPT = 8
PATTERN_KEY = 'scan_pattern'                       # in SensorModel.params
KINDS = ('rings', 'rosette', 'raster')
KIND_LABEL = {'rings': 'Rings', 'rosette': 'Rosette (two prisms)', 'raster': 'Raster'}
# every key a pattern description may hold (anything else is ignored), and which kind reads it
PATTERN_KEYS = {
    'kind': 'all', 'integration_s': 'all', 'seed': 'all', 'generic': 'all', 'sources': 'all',
    'points_per_s': 'rosette, raster', 'az_offsets_deg': 'rings', 'fov_deg': 'rosette', 'rotor_hz': 'rosette',
    'deflection_deg': 'rosette', 'phase_deg': 'rosette', 'lines': 'raster', 'bidirectional': 'raster',
    'sine': 'raster', 'interlace': 'raster', 'duty': 'raster', 'flash': 'raster'}
RADIAL_BINS = 2000                 # annuli of the rosette's density table
RING_STEPS = 32                    # rings about the axis a target's box is cut into for a rosette's points
CHUNK_S = 0.25                     # points are generated at most this long at a time (memory)
ASSUMPTIONS = (
    'A lidar without a scan-pattern description scans even rings: its channels at the model\'s elevations, a point '
    'every azimuth step, the same every frame.',
    'A frame is 1/rate_hz long unless the pattern states an integration time.',
    'The share of the field covered counts cells of coverage_cell_deg (0.2°: of the order of a beam\'s footprint, '
    'assumed) in azimuth × elevation, or in the deflection plane for a rosette.',
    'A rosette\'s start phases are drawn from the pattern\'s seed: a real unit starts wherever its prisms stand.',
)
LIMITS_TEXT = (
    'The two-prism model is first order (the deflections add as vectors): real prisms bend more off axis, so the '
    'true pattern is slightly non-circular and a little denser at the rim.',
    'A raster\'s flyback is a duty factor and a resonant mirror\'s sweep a sine; a real MEMS drive is neither '
    'exactly.',
    'Beam divergence, multiple returns, the receiver\'s range-dependent drop-out and blooming are not modelled: a '
    'point is a direction.',
    'The target is a flat rectangle facing the lidar, standing on the ground; nothing of the vehicle is tested in '
    'between (Lidar and radar coverage does that, with the pattern\'s density).',
    'The generic models are not products: every figure of theirs is assumed.',
)
LIMITS = {'target_width_m': (0.05, 10.0), 'target_height_m': (0.05, 10.0), 'bearing_deg': (-180.0, 180.0),
          'gap_range_m': (1.0, 500.0), 'coverage_cell_deg': (0.02, 5.0), 'starts': (1, 32),
          'min_points': (0.0, 10000.0), 'issue_range_m': (1.0, 500.0)}


# =========================================================================== the pattern description
@dataclass
class ScanPattern:
    """A lidar's scan pattern, read from its model (pattern_of). Angles in degrees, rates in Hz."""
    kind: str = 'rings'
    default: bool = True                 # the model carries no description: the even rings
    az_offsets_deg: tuple = ()           # rings: each channel's azimuth offset, lowest beam first
    fov_deg: float = 0.0                 # rosette: the full cone angle of the circular field
    rotor_hz: tuple = (0.0, 0.0)         # rosette: the two prisms' rotation rates (signed)
    deflection_deg: tuple = (0.0, 0.0)   # rosette: the angle each prism bends the beam by
    phase_deg: tuple = ()                # rosette: the prisms' start phases (empty: drawn from the seed)
    lines: int = 0                       # raster: scan lines per frame
    bidirectional: bool = True           # raster: zig-zag (alternate lines run back)
    sine: bool = False                   # raster: a sinusoidal sweep along each line (dense at both ends)
    interlace: int = 1                   # raster: frames after which the lines repeat
    duty: float = 1.0                    # raster: the share of the frame time the beam fires
    flash: bool = False                  # raster: every point of a frame at the frame's start
    points_per_s: float = 0.0
    frame_s: float = 0.1
    integration_s: float = 0.1           # the time one "frame" of points is gathered over
    seed: int = 0
    generic: bool = False
    sources: dict = field(default_factory=dict)      # figure -> 'datasheet: <source>' | 'assumed: <why>'
    scan: str = 'spinning'               # the model's own scan word (core.sensors.SCANS)

    @property
    def repeats(self) -> bool:
        """Whether every frame puts its points in the same places."""
        return self.kind == 'rings' or (self.kind == 'raster' and self.interlace <= 1)

    def describe(self) -> str:
        if self.kind == 'rosette':
            return (f'rosette, {self.fov_deg:g}° circular field, prisms at {self.rotor_hz[0]:g} and '
                    f'{self.rotor_hz[1]:g} Hz, {self.points_per_s:,.0f} points/s')
        if self.kind == 'raster':
            how = ('flash' if self.flash else 'zig-zag' if self.bidirectional else 'one-way') + (
                ', sinusoidal sweep' if self.sine else '')
            il = f', {self.interlace} interlaced frames' if self.interlace > 1 else ''
            return f'raster, {self.lines} lines per frame ({how}{il}), {self.points_per_s:,.0f} points/s'
        if any(abs(o) > 1e-12 for o in self.az_offsets_deg):
            return 'rings with per-channel azimuth offsets'
        if self.scan == 'nonrepetitive':                  # a library model from before patterns could be described
            return 'an even grid standing in for a non-repetitive scan (the model has no pattern description)'
        return 'even rings (the default)'

    def to_dict(self) -> dict:
        d = {'kind': self.kind, 'default': self.default, 'description': self.describe(), 'repeats': self.repeats,
             'frame_s': self.frame_s, 'integration_s': self.integration_s, 'points_per_s': self.points_per_s,
             'generic': self.generic, 'sources': dict(self.sources)}
        if self.kind == 'rings':
            d['az_offsets_deg'] = list(self.az_offsets_deg)
        elif self.kind == 'rosette':
            d.update(fov_deg=self.fov_deg, rotor_hz=list(self.rotor_hz), deflection_deg=list(self.deflection_deg),
                     phase_deg=list(self.phase_deg), seed=self.seed)
        else:
            d.update(lines=self.lines, bidirectional=self.bidirectional, sine=self.sine, interlace=self.interlace,
                     duty=self.duty, flash=self.flash)
        return d


def _num(v, default, lo=None, hi=None) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    if lo is not None:
        x = max(x, lo)
    if hi is not None:
        x = min(x, hi)
    return x


def _pair(v, default) -> tuple:
    if isinstance(v, (list, tuple)) and len(v) == 2:
        a, b = _num(v[0], None), _num(v[1], None)
        if a is not None and b is not None:
            return (a, b)
    return tuple(default)


def raw_pattern(model) -> dict:
    """The description as the model holds it ({} when it has none)."""
    d = (getattr(model, 'params', None) or {}).get(PATTERN_KEY)
    return d if isinstance(d, dict) else {}


def pattern_of(model) -> ScanPattern:
    """A model's scan pattern, tolerant of junk: a model without a description, or with one this module cannot
    read, scans the default even rings."""
    d = raw_pattern(model)
    rate = max(float(getattr(model, 'rate_hz', 10.0) or 10.0), 1e-6)
    p = ScanPattern(frame_s=1.0 / rate, integration_s=1.0 / rate, points_per_s=float(model.pps()),
                    scan=str(getattr(model, 'scan', 'spinning')))
    kind = d.get('kind')
    if kind not in KINDS:
        return p
    p.kind, p.default = kind, False
    p.integration_s = _num(d.get('integration_s'), p.frame_s, 1e-4, 60.0)
    p.seed = int(_num(d.get('seed'), 0, 0, 2 ** 31 - 1))
    p.generic = bool(d.get('generic', False))
    p.sources = {str(k): str(v) for k, v in (d.get('sources') or {}).items()} if isinstance(d.get('sources'),
                                                                                             dict) else {}
    p.points_per_s = _num(d.get('points_per_s'), p.points_per_s, 1.0, 1e8)
    if kind == 'rings':
        n = model.n_channels()
        off = d.get('az_offsets_deg')
        if isinstance(off, (list, tuple)) and len(off) == n:
            p.az_offsets_deg = tuple(_num(o, 0.0, -180.0, 180.0) for o in off)
        p.points_per_s = float(model.pps())
        p.default = not any(abs(o) > 1e-12 for o in p.az_offsets_deg)       # no offsets: the default after all
    elif kind == 'rosette':
        p.fov_deg = _num(d.get('fov_deg'), min(float(model.h_fov), 120.0), 1.0, 170.0)
        p.rotor_hz = _pair(d.get('rotor_hz'), (0.0, 0.0))
        p.deflection_deg = _pair(d.get('deflection_deg'), (p.fov_deg / 4.0, p.fov_deg / 4.0))
        p.phase_deg = _pair(d.get('phase_deg'), ()) if d.get('phase_deg') is not None else ()
        if p.rotor_hz[0] == p.rotor_hz[1]:                # two prisms turning together draw one circle: unusable
            return ScanPattern(frame_s=1.0 / rate, integration_s=1.0 / rate, points_per_s=float(model.pps()),
                               scan=p.scan)
    else:
        p.lines = int(_num(d.get('lines'), model.n_channels(), 1, 100000))
        p.bidirectional = bool(d.get('bidirectional', True))
        p.sine = bool(d.get('sine', False))
        p.interlace = int(_num(d.get('interlace'), 1, 1, 64))
        p.duty = _num(d.get('duty'), 1.0, 0.05, 1.0)
        p.flash = bool(d.get('flash', False))
    return p


def is_default(model) -> bool:
    """Whether the model scans the default even rings (no description, or rings without azimuth offsets)."""
    return pattern_of(model).default


def with_pattern(model, description: dict):
    """A copy of the model carrying the description (the model itself is not changed)."""
    m = S.SensorModel.from_dict(model.to_dict())
    m.params = dict(m.params or {})
    if description:
        m.params[PATTERN_KEY] = dict(description)
    else:
        m.params.pop(PATTERN_KEY, None)
    return m


# =========================================================================== the generator
def _phases(p: ScanPattern) -> tuple:
    """The rosette's start phases, radians: the pattern's own, else drawn from its seed (0: both zero)."""
    if len(p.phase_deg) == 2:
        return math.radians(p.phase_deg[0]), math.radians(p.phase_deg[1])
    if p.seed:
        a, b = np.random.default_rng(int(p.seed)).uniform(0.0, 2.0 * math.pi, 2)
        return float(a), float(b)
    return 0.0, 0.0


def rosette_deflection(p: ScanPattern, t) -> tuple:
    """The beam's deflection at times t (s) as two angles, radians: (towards the sensor's +y, towards its +z)."""
    t = np.asarray(t, float)
    d1, d2 = math.radians(p.deflection_deg[0]), math.radians(p.deflection_deg[1])
    a0, b0 = _phases(p)
    a = 2.0 * math.pi * p.rotor_hz[0] * t + a0
    b = 2.0 * math.pi * p.rotor_hz[1] * t + b0
    return d1 * np.cos(a) + d2 * np.cos(b), d1 * np.sin(a) + d2 * np.sin(b)


def deflection_dirs(y, z) -> np.ndarray:
    """Unit directions (N, 3) for deflections (y, z), radians, about the +x axis: the angle off the axis is the
    deflection's length, its direction around the axis the deflection's."""
    y, z = np.asarray(y, float), np.asarray(z, float)
    th = np.hypot(y, z)
    k = np.where(th > 1e-12, np.sin(th) / np.where(th > 1e-12, th, 1.0), 1.0)
    return np.stack([np.cos(th), k * y, k * z], axis=-1)


def _in_window(az, window) -> np.ndarray:
    if window is None:
        return np.ones(np.shape(az), bool)
    c, half = float(window[0]), float(window[1])
    return np.abs((np.asarray(az, float) - c + 180.0) % 360.0 - 180.0) <= half


def _rings(model, p: ScanPattern, t0, t1, window):
    az_grid = S.scan_azimuths(model)
    n = len(az_grid)
    E = model.elevations()
    off = np.asarray(p.az_offsets_deg, float) if len(p.az_offsets_deg) == len(E) else np.zeros(len(E))
    dt = p.frame_s / n
    i0, i1 = int(math.ceil(t0 / dt - 1e-9)), int(math.ceil(t1 / dt - 1e-9))
    slot = np.arange(i0, i1)
    if not len(slot):
        return np.zeros((0, 3)), np.zeros(0)
    col = slot % n
    if getattr(model, 'rotation', 'cw') == 'cw' and model.az_half() >= 180.0:
        col = n - 1 - col                                   # clockwise seen from above: the azimuth falls with time
    az = az_grid[col]
    if window is not None:                                  # only the columns a channel can put in the window
        keep = _in_window(az, (window[0], window[1] + float(np.abs(off).max()) + 1e-9))
        slot, az = slot[keep], az[keep]
    A = az[None, :] + off[:, None]                          # (channels, slots)
    e = np.radians(E)[:, None]
    a = np.radians(A)
    D = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e) * np.ones_like(a)], axis=-1)
    T = np.broadcast_to(slot[None, :] * dt, A.shape)
    D, T = D.transpose(1, 0, 2).reshape(-1, 3), T.T.reshape(-1)        # by time, then by channel
    if window is not None:
        keep = _in_window(A.T.reshape(-1), window)
        D, T = D[keep], T[keep]
    return D, T


def _rosette(model, p: ScanPattern, t0, t1, window):
    i0, i1 = int(math.ceil(t0 * p.points_per_s - 1e-9)), int(math.ceil(t1 * p.points_per_s - 1e-9))
    t = np.arange(i0, i1) / p.points_per_s
    y, z = rosette_deflection(p, t)
    D = deflection_dirs(y, z)
    if window is not None:
        keep = _in_window(np.degrees(np.arctan2(D[:, 1], D[:, 0])), window)
        D, t = D[keep], t[keep]
    return D, t


def raster_layout(model, p: ScanPattern) -> dict:
    """The raster's figures: the field, the points per line and the line and point times."""
    lo, hi = float(model.v_min), float(model.v_max)
    if hi < lo:
        lo, hi = hi, lo
    h = min(float(model.h_fov), 360.0)
    per_line = max(int(round(p.points_per_s * p.frame_s * p.duty / max(p.lines, 1))), 1)
    return {'h_fov': h, 'v_min': lo, 'v_max': hi, 'per_line': per_line, 'line_s': p.frame_s / max(p.lines, 1),
            'line_step_deg': (hi - lo) / max(p.lines, 1)}


def _raster(model, p: ScanPattern, t0, t1, window):
    L = raster_layout(model, p)
    k0, k1 = int(math.floor(t0 / p.frame_s + 1e-9)), int(math.floor(t1 / p.frame_s - 1e-9))
    Ds, Ts = [], []
    n, lines = L['per_line'], p.lines
    s = (np.arange(n) + 0.5) / n
    line = np.arange(lines)
    for k in range(k0, k1 + 1):
        shift = ((k % p.interlace) / p.interlace - 0.5 * (p.interlace - 1) / p.interlace) if p.interlace > 1 else 0.0
        el = L['v_max'] - (line + 0.5 + shift) * L['line_step_deg']                    # top to bottom
        S_ = np.broadcast_to(s[None, :], (lines, n)).copy()
        if p.bidirectional:
            S_[1::2] = 1.0 - S_[1::2]
        az = (-0.5 * L['h_fov'] * np.cos(math.pi * S_)) if p.sine else (-0.5 * L['h_fov'] + S_ * L['h_fov'])
        T = (k + line[:, None] / lines) * p.frame_s + s[None, :] * L['line_s'] * p.duty
        if p.flash:
            T = np.full_like(T, k * p.frame_s)
        az, T = az.reshape(-1), T.reshape(-1)
        e = np.radians(np.repeat(el, n))
        keep = (T >= t0 - 1e-12) & (T < t1 - 1e-12) & _in_window(az, window)
        a = np.radians(az[keep])
        e = e[keep]
        Ds.append(np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1))
        Ts.append(T[keep])
    if not Ds:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(Ds), np.concatenate(Ts)


def pattern_directions(model, t0: float, t1: float, seed=None, window=None):
    """Every point the lidar fires in [t0, t1) seconds: (unit directions (N, 3) in the sensor frame, times (N,)).

    Deterministic: the same model and times give the same points. seed: overrides the pattern's own seed (a
    rosette's start phases; the other kinds have nothing random). window: (centre azimuth, half width) in degrees,
    to get only the points whose azimuth lies in it (what counting on a target needs: far fewer points)."""
    p = pattern_of(model)
    if seed is not None:
        p.seed, p.phase_deg = int(seed), ()
    t0, t1 = float(t0), float(t1)
    if not t1 > t0:
        return np.zeros((0, 3)), np.zeros(0)
    if p.kind == 'rosette':
        return _rosette(model, p, t0, t1, window)
    if p.kind == 'raster':
        return _raster(model, p, t0, t1, window)
    return _rings(model, p, t0, t1, window)


def _chunks(t0, t1):
    t = t0
    while t < t1 - 1e-12:
        yield t, min(t + CHUNK_S, t1)
        t += CHUNK_S


# =========================================================================== counting on a target
def facing_rect(range_m, bearing_deg=0.0, elevation_deg=0.0) -> tuple:
    """(centre, width axis, height axis) of a rectangle facing the sensor at range_m along (bearing, elevation),
    sensor frame: the width axis horizontal, the height axis the up-pointing tangent."""
    a, e = math.radians(bearing_deg), math.radians(elevation_deg)
    n = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    ew = np.array([-math.sin(a), math.cos(a), 0.0])
    return float(range_m) * n, ew, np.cross(n, ew)


def on_rect(D, centre, e_w, e_h, width, height) -> np.ndarray:
    """Which rays from the origin along unit directions D (N, 3) meet the rectangle (centre, in-plane unit axes,
    sizes): bool (N,)."""
    n = np.cross(e_w, e_h)
    den = D @ n
    num = float(centre @ n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0), -1.0)
    P = D * t[:, None] - centre
    return (t > 0) & (np.abs(P @ e_w) <= width / 2.0) & (np.abs(P @ e_h) <= height / 2.0)


def _rect_window(centre, e_w, e_h, width, height) -> tuple:
    """(centre azimuth, half width), degrees, of the azimuths the rectangle spans (with a margin)."""
    c = np.array([centre + sx * width / 2 * e_w + sy * height / 2 * e_h for sx in (-1, 1) for sy in (-1, 1)])
    az0 = math.degrees(math.atan2(centre[1], centre[0]))
    d = (np.degrees(np.arctan2(c[:, 1], c[:, 0])) - az0 + 180.0) % 360.0 - 180.0
    return az0, float(np.abs(d).max()) + 0.5


def hit_times(model, rect, t0: float, t1: float, seed=None) -> np.ndarray:
    """The times (sorted) of the points fired in [t0, t1) that land on rect = (centre, e_w, e_h, width, height)."""
    centre, e_w, e_h, width, height = rect
    win = _rect_window(centre, e_w, e_h, width, height)
    out = []
    for a, b in _chunks(t0, t1):
        D, T = pattern_directions(model, a, b, seed=seed, window=win)
        if len(T):
            out.append(T[on_rect(D, centre, e_w, e_h, width, height)])
    return np.sort(np.concatenate(out)) if out else np.zeros(0)


def points_on_target(model, range_m, bearing_deg=0.0, width_m=0.5, height_m=1.7, integration_s=None,
                     elevation_deg=0.0, t0=0.0, seed=None) -> int:
    """The points the lidar puts on a width_m × height_m rectangle facing it at range_m along (bearing, elevation),
    gathered over integration_s (default: the pattern's frame) from t0: counted from the generated points."""
    T = pattern_of(model).integration_s if integration_s is None else float(integration_s)
    c, ew, eh = facing_rect(range_m, bearing_deg, elevation_deg)
    return int(len(hit_times(model, (c, ew, eh, float(width_m), float(height_m)), t0, t0 + T, seed)))


def start_times(model, n: int) -> np.ndarray:
    """n start times (s) for the statistics of a pattern that does not repeat: drawn from the pattern's seed over a
    hundred frames, the first one 0. A pattern that repeats gets them too (a frame cut anywhere holds the same
    points, give or take the target's own edge)."""
    p = pattern_of(model)
    rng = np.random.default_rng([int(p.seed), 18])
    return np.r_[0.0, np.sort(rng.uniform(0.0, 100.0 * p.frame_s, max(int(n) - 1, 0)))]


def points_vs_time(model, rect, times_s, starts: int = 5) -> list:
    """Points on rect against the integration time: [{'integration_s', 'median', 'min', 'max'}], over `starts`
    seeded start times."""
    return target_statistics(model, rect, times_s, 0, starts, 0.0)[0]


def time_to_points(model, rect, need: float, limit_s: float = 2.0, starts: int = 5) -> float | None:
    """The integration time (s) after which the target holds `need` points, the median over the start times; None
    when it does not within limit_s."""
    return target_statistics(model, rect, (), need, starts, limit_s)[1]


def target_statistics(model, rect, times_s, need: float, starts: int = 5, limit_s: float = 2.0) -> tuple:
    """points_vs_time and time_to_points from one pass over the generated points: (rows, seconds to `need` points
    or None)."""
    times_s = sorted(float(t) for t in times_s)
    need = int(math.ceil(need))
    span = max(times_s[-1] if times_s else 0.0, float(limit_s))
    counts, reach = [], []
    for t0 in start_times(model, starts):
        h = hit_times(model, rect, t0, t0 + span)
        counts.append([int(np.searchsorted(h, t0 + T - 1e-12, 'left')) for T in times_s])
        k = int(np.searchsorted(h, t0 + limit_s - 1e-12, 'left'))
        reach.append(0.0 if need <= 0 else float(h[need - 1] - t0) if k >= need else math.inf)
    C = np.array(counts).reshape(len(counts), len(times_s))
    rows = [{'integration_s': T, 'median': float(np.median(C[:, k])), 'min': int(C[:, k].min()),
             'max': int(C[:, k].max())} for k, T in enumerate(times_s)]
    t = float(np.median(reach))
    return rows, (t if math.isfinite(t) else None)


# =========================================================================== gaps and coverage
def vertical_gap(model, range_m: float, bearing_deg: float = 0.0, integration_s=None, window_deg=None, t0=0.0) -> dict:
    """The gaps in elevation between neighbouring scan lines at a bearing: the elevations of the points fired within
    window_deg of the bearing (default: one degree or two azimuth steps, whichever is wider) over integration_s
    (default: the pattern's frame), sorted; the median and the largest gap between neighbours, in degrees and as a
    height at range_m. 'lines': the distinct elevations found."""
    p = pattern_of(model)
    T = p.integration_s if integration_s is None else float(integration_s)
    half = 0.5 * (max(1.0, 2.0 * float(model.h_res)) if window_deg is None else float(window_deg))
    els = []
    for a, b in _chunks(t0, t0 + T):
        D, _ = pattern_directions(model, a, b, window=(bearing_deg, half))
        if len(D):
            els.append(np.degrees(np.arcsin(np.clip(D[:, 2], -1.0, 1.0))))
    e = np.concatenate(els) if els else np.zeros(0)
    e = np.sort(e[np.unique(np.round(e, 6), return_index=True)[1]])          # one per scan line
    out = {'range_m': float(range_m), 'bearing_deg': float(bearing_deg), 'integration_s': T, 'window_deg': 2 * half,
           'lines': int(len(e)), 'median_deg': None, 'max_deg': None, 'median_m': None, 'max_m': None}
    if len(e) > 1:
        g = np.diff(e)
        out.update(median_deg=float(np.median(g)), max_deg=float(g.max()),
                   median_m=float(range_m * math.radians(float(np.median(g)))),
                   max_m=float(range_m * math.radians(float(g.max()))))
    return out


def ring_gaps(model, range_m: float) -> dict:
    """The closed form for rings: the gaps between neighbouring channels' elevations (a height at range_m)."""
    g = np.diff(model.elevations())
    if not len(g):
        return {'median_deg': None, 'max_deg': None, 'median_m': None, 'max_m': None}
    return {'median_deg': float(np.median(g)), 'max_deg': float(g.max()),
            'median_m': float(range_m * math.radians(float(np.median(g)))),
            'max_m': float(range_m * math.radians(float(g.max())))}


def field_cells(model, cell_deg: float) -> dict:
    """The cells the field is divided into for the coverage share: for a rosette the cells of the deflection plane
    inside its circle; otherwise azimuth × elevation over the model's field."""
    p = pattern_of(model)
    c = float(cell_deg)
    if p.kind == 'rosette':
        r = 0.5 * p.fov_deg
        n = max(int(math.ceil(2 * r / c)), 1)
        x = -r + (np.arange(n) + 0.5) * (2 * r / n)
        inside = (x[:, None] ** 2 + x[None, :] ** 2) <= r * r
        return {'plane': True, 'lo': (-r, -r), 'n': (n, n), 'step': (2 * r / n, 2 * r / n), 'inside': inside}
    half = model.az_half()
    lo, hi = model.v_fov() if p.kind == 'rings' else (min(model.v_min, model.v_max), max(model.v_min, model.v_max))
    pad = 0.5 * c if p.kind == 'rings' else 0.0               # a ring at the field's edge sits inside a cell
    na = max(int(math.ceil(2 * half / c)), 1)
    ne = max(int(math.ceil((hi - lo + 2 * pad) / c)), 1)
    return {'plane': False, 'lo': (-half, lo - pad), 'n': (na, ne), 'step': (2 * half / na, (hi - lo + 2 * pad) / ne),
            'inside': np.ones((na, ne), bool)}


def cell_index(cells: dict, D) -> np.ndarray:
    """The flat index of the cell each direction falls in (−1: outside the field)."""
    D = np.asarray(D, float).reshape(-1, 3)
    if cells['plane']:
        th = np.arccos(np.clip(D[:, 0], -1.0, 1.0))
        rho = np.hypot(D[:, 1], D[:, 2])
        k = np.degrees(th) / np.where(rho > 1e-12, rho, 1.0)
        a, b = D[:, 1] * k, D[:, 2] * k
    else:
        a = np.degrees(np.arctan2(D[:, 1], D[:, 0]))
        b = np.degrees(np.arcsin(np.clip(D[:, 2], -1.0, 1.0)))
    (la, lb), (na, nb), (sa, sb) = cells['lo'], cells['n'], cells['step']
    i = np.floor((a - la) / sa).astype(np.int64)
    j = np.floor((b - lb) / sb).astype(np.int64)
    ok = (i >= 0) & (i < na) & (j >= 0) & (j < nb)
    flat = np.where(ok, i * nb + j, -1)
    ins = cells['inside'].reshape(-1)
    return np.where(ok & ins[np.clip(flat, 0, ins.size - 1)], flat, -1)


def fov_coverage(model, frames=(1, 2, 5, 10), cell_deg: float = 0.2, t0: float = 0.0) -> list:
    """The share of the field's cells that hold a point after N frames: [{'frames', 'seconds', 'share'}]. A pattern
    that repeats covers after any number of frames what it covers after one."""
    p = pattern_of(model)
    cells = field_cells(model, cell_deg)
    total = int(cells['inside'].sum())
    frames = sorted({max(int(f), 1) for f in frames})
    hit = np.zeros(cells['inside'].size, bool)
    out, done = [], 0
    for f in frames:
        if p.kind == 'rosette' or done < max(p.interlace, 1):     # rings and rasters repeat: nothing new later
            for a, b in _chunks(t0 + done * p.frame_s, t0 + f * p.frame_s):
                D, _ = pattern_directions(model, a, b)
                k = cell_index(cells, D)
                hit[k[k >= 0]] = True
            done = f
        out.append({'frames': f, 'seconds': f * p.frame_s, 'share': float(hit.sum()) / max(total, 1)})
    return out


# =========================================================================== the long-run density (no generation)
def rosette_radius_cdf(x, d1: float, d2: float):
    """P(the deflection's length ≤ x) for the sum of two vectors of lengths d1, d2 whose angle to each other is
    uniform (prisms at rates that are not in a simple ratio): ρ² = d1² + d2² + 2·d1·d2·cos ψ, ψ uniform on [0, π]."""
    x = np.asarray(x, float)
    c = np.clip((x * x - d1 * d1 - d2 * d2) / max(2.0 * d1 * d2, 1e-300), -1.0, 1.0)
    return 1.0 - np.arccos(c) / math.pi


def _overlap(a0, a1, b0, b1):
    return np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0.0, None)


def arc_fraction(rho, x0, x1, y0, y1):
    """The part of a circle of radius rho about the origin that lies inside the box [x0, x1] × [y0, y1] (arrays that
    broadcast), as a share of the whole circle. The circle's points with x in the box are two arcs mirrored in the
    x axis, those with y in the box two arcs mirrored in the y axis: the answer is the overlap of the two pairs."""
    rho = np.maximum(np.asarray(rho, float), 1e-15)
    a0 = np.arccos(np.clip(x1 / rho, -1.0, 1.0))                 # x in the box: φ in [a0, a1] and [−a1, −a0]
    a1 = np.arccos(np.clip(x0 / rho, -1.0, 1.0))
    b0 = np.arcsin(np.clip(y0 / rho, -1.0, 1.0))                 # y in the box: φ in [b0, b1] and [π − b1, π − b0]
    b1 = np.arcsin(np.clip(y1 / rho, -1.0, 1.0))
    total = 0.0
    for alo, ahi in ((a0, a1), (-a1, -a0)):
        for blo, bhi in ((b0, b1), (math.pi - b1, math.pi - b0)):
            for turn in (-2.0 * math.pi, 0.0, 2.0 * math.pi):
                total = total + _overlap(alo, ahi, blo + turn, bhi + turn)
    return np.clip(total / (2.0 * math.pi), 0.0, 1.0)


class PatternCounter:
    """A rosette or raster lidar's long-run point density, for the studies that count points on many placements
    without generating them (core.sensor_coverage, the lidar calibration planner). counter(model) gives one, or None
    for the default rings, which those studies count as they always did."""

    def __init__(self, model, pattern: ScanPattern):
        self.m, self.p = model, pattern
        self.window_s = pattern.integration_s
        self.per_frame = pattern.points_per_s * self.window_s * (pattern.duty if pattern.kind == 'raster' else 1.0)
        if pattern.kind == 'rosette':
            d1, d2 = (math.radians(abs(v)) for v in pattern.deflection_deg)
            self.d1, self.d2 = d1, d2
            self.r_lo, self.r_hi = abs(d1 - d2), d1 + d2
            edges = np.linspace(0.0, self.r_hi, RADIAL_BINS + 1)
            P = rosette_radius_cdf(edges, d1, d2)
            P[edges <= self.r_lo] = 0.0
            # the share of the points per unit of the deflection plane (per rad²), averaged over each annulus
            self.table = np.diff(P) / (math.pi * np.diff(edges * edges))
            self.edges = edges
        else:
            self.L = raster_layout(model, pattern)

    # ---- per direction
    def _plane(self, az_deg, el_deg):
        """The rosette's density per rad² of the deflection plane (share of the points) towards (az, el)."""
        a, e = np.radians(np.asarray(az_deg, float)), np.radians(np.asarray(el_deg, float))
        th = np.arccos(np.clip(np.cos(e) * np.cos(a), -1.0, 1.0))
        k = np.clip(np.floor(th / self.r_hi * RADIAL_BINS).astype(int), 0, RADIAL_BINS - 1)
        return np.where((th <= self.r_hi) & (th >= self.r_lo), self.table[k], 0.0), th

    def _az_cdf(self, az_deg):
        h = self.L['h_fov']
        x = np.clip(np.asarray(az_deg, float), -0.5 * h, 0.5 * h)
        if self.p.sine:
            return np.arccos(np.clip(-2.0 * x / h, -1.0, 1.0)) / math.pi
        return (x + 0.5 * h) / h

    def per_steradian(self, az_deg, el_deg) -> np.ndarray:
        """Points per steradian per frame towards (az, el), sensor frame (0 outside the field)."""
        az, el = np.asarray(az_deg, float), np.asarray(el_deg, float)
        if self.p.kind == 'rosette':
            d, th = self._plane(az, el)
            return self.per_frame * d * np.where(th > 1e-9, th / np.sin(np.maximum(th, 1e-9)), 1.0)
        h, lo, hi = self.L['h_fov'], self.L['v_min'], self.L['v_max']
        inside = (np.abs(az) <= 0.5 * h) & (el >= lo) & (el <= hi)
        if self.p.sine:
            pa = 1.0 / (math.pi * np.sqrt(np.maximum((0.5 * h) ** 2 - az * az, (0.005 * h) ** 2)))
        else:
            pa = np.full(np.shape(az), 1.0 / h)
        per_deg2 = self.per_frame * pa / max(hi - lo, 1e-9)
        return np.where(inside, per_deg2 * (180.0 / math.pi) ** 2 / np.maximum(np.cos(np.radians(el)), 1e-6), 0.0)

    # ---- per object
    def expected(self, az_deg, el_lo_deg, el_hi_deg, width_deg) -> tuple:
        """(scan lines, points) per frame expected on objects whose angular box is width_deg of azimuth about az_deg
        and el_lo_deg to el_hi_deg of elevation (arrays, sensor frame): the long-run mean."""
        az = np.atleast_1d(np.asarray(az_deg, float))
        lo = np.broadcast_to(np.asarray(el_lo_deg, float), az.shape)
        hi = np.broadcast_to(np.asarray(el_hi_deg, float), az.shape)
        w = np.broadcast_to(np.asarray(width_deg, float), az.shape)
        if self.p.kind == 'raster':
            vlo, vhi = self.L['v_min'], self.L['v_max']
            share_el = np.clip(np.minimum(hi, vhi) - np.maximum(lo, vlo), 0.0, None) / max(vhi - vlo, 1e-9)
            share_az = self._az_cdf(az + 0.5 * w) - self._az_cdf(az - 0.5 * w)
            frames = self.window_s / self.p.frame_s
            lines = self.p.lines * frames * share_el * (share_az > 0)
            return lines, self.per_frame * share_az * share_el
        # rosette: the box in the deflection plane; the share of the points in it is, ring by ring about the axis,
        # the share of the points in the ring (from the radius's distribution, exact through its two singular
        # ends) times the part of the ring inside the box
        a, e = np.radians(az), np.radians(0.5 * (lo + hi))
        dx, dy, dz = np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)
        th = np.arccos(np.clip(dx, -1.0, 1.0))
        rho = np.hypot(dy, dz)
        k = th / np.where(rho > 1e-12, rho, 1.0)
        yc, zc = dy * k, dz * k
        bw, bh = np.radians(w) * np.cos(e), np.radians(hi - lo)
        # a patch of solid angle Ω at θ off the axis covers Ω·θ/sin θ of the deflection plane: both sides grow by √
        grow = np.sqrt(np.where(th > 1e-9, th / np.sin(np.maximum(th, 1e-9)), 1.0))
        x0, x1, y0, y1 = yc - 0.5 * bw * grow, yc + 0.5 * bw * grow, zc - 0.5 * bh * grow, zc + 0.5 * bh * grow
        near_x = np.where((x0 <= 0) & (x1 >= 0), 0.0, np.minimum(np.abs(x0), np.abs(x1)))
        near_y = np.where((y0 <= 0) & (y1 >= 0), 0.0, np.minimum(np.abs(y0), np.abs(y1)))
        r0 = np.maximum(np.hypot(near_x, near_y), self.r_lo)
        r1 = np.minimum(np.hypot(np.maximum(np.abs(x0), np.abs(x1)), np.maximum(np.abs(y0), np.abs(y1))), self.r_hi)
        u = np.linspace(0.0, 1.0, RING_STEPS + 1)
        edges = r0[:, None] + np.maximum(r1 - r0, 0.0)[:, None] * u[None, :]            # (N, K + 1)
        dP = np.diff(rosette_radius_cdf(edges, self.d1, self.d2), axis=1)
        mid = 0.5 * (edges[:, 1:] + edges[:, :-1])
        share = (dP * arc_fraction(mid, x0[:, None], x1[:, None], y0[:, None], y1[:, None])).sum(axis=1)
        pts = self.per_frame * np.where(r1 > r0, share, 0.0)
        w1, w2 = (2.0 * math.pi * f for f in self.p.rotor_hz)
        cosr = np.clip((th * th - self.d1 ** 2 - self.d2 ** 2) / max(2 * self.d1 * self.d2, 1e-300), -1.0, 1.0)
        speed = np.sqrt(np.maximum((self.d1 * w1) ** 2 + (self.d2 * w2) ** 2 + 2 * self.d1 * self.d2 * w1 * w2 * cosr,
                                   0.0))                                      # rad/s along the path
        chord = math.pi * bw * bh / np.maximum(2.0 * (bw + bh), 1e-12)        # mean chord of the box (Cauchy)
        per_pass = np.maximum(chord * self.p.points_per_s / np.maximum(speed, 1e-9), 1.0)
        return np.minimum(pts / per_pass, pts), pts

    def object_counts(self, free_lines, crossing, az_deg, el_a_deg, el_b_deg, width_deg, in_range) -> tuple:
        """What core.sensor_coverage's lidar asks for: (scan lines, points) per frame on objects, with the vehicle's
        blocking taken from the share of the model's own channels across the object that pass it (free_lines of
        crossing; an object no channel crosses is taken as unblocked)."""
        lo, hi = np.minimum(el_a_deg, el_b_deg), np.maximum(el_a_deg, el_b_deg)
        lines, pts = self.expected(az_deg, lo, hi, width_deg)
        crossing = np.asarray(crossing, float)
        free = np.where(crossing > 0, np.asarray(free_lines, float) / np.maximum(crossing, 1.0), 1.0)
        keep = np.asarray(in_range, bool)
        return np.where(keep, lines * free, 0.0), np.where(keep, pts * free, 0.0)

    def mean_cell_sr(self) -> float:
        """The field's solid angle per point of a frame (what a planner that spreads the points evenly needs)."""
        if self.p.kind == 'rosette':
            omega = 2.0 * math.pi * (1.0 - math.cos(self.r_hi))
        else:
            omega = math.radians(self.L['h_fov']) * (math.sin(math.radians(self.L['v_max']))
                                                    - math.sin(math.radians(self.L['v_min'])))
        return omega / max(self.per_frame, 1.0)


def counter(model) -> PatternCounter | None:
    """The long-run density of a rosette or raster lidar; None for rings (with or without azimuth offsets: the
    offsets move the columns, not their number), which the studies count as before."""
    if not getattr(model, 'is_lidar', False):
        return None
    p = pattern_of(model)
    return PatternCounter(model, p) if p.kind in ('rosette', 'raster') else None


def cell_sr(model, default: float) -> float:
    """Solid angle per point of a frame: `default` (the caller's own figure for even rings) unless the model scans a
    rosette or a raster."""
    c = counter(model)
    return default if c is None else c.mean_cell_sr()


# =========================================================================== generic models
def _generic(mid, name, scan, channels, v_min, v_max, *, h_fov, h_res, pps, range_m, pattern, beams=(), what=''):
    pattern = dict(pattern, generic=True)
    return S.SensorModel(
        mid, name, 'lidar', 'Generic', scan, channels, v_min, v_max, beams=list(beams), h_fov=h_fov, h_res=h_res,
        rate_hz=10.0, range_m=range_m, range_min_m=0.5, points_per_s=pps, bytes_per_point=12.0,
        interface='1000BASE-T', time_sync='PTP', size_mm=(100.0, 100.0, 80.0), optical_z_mm=40.0, power_w=10.0,
        note=f'Generic model, not a product: {what} Every figure is assumed (typical of the class); enter your '
             'unit\'s datasheet figures before relying on a result.', url='', builtin=False,
        params={PATTERN_KEY: pattern})


# an illustrative 32-beam table: 0.4° apart from −4° to +3.6°, opening out above and below (no product's table)
_DENSE32 = (-25.0, -18.5, -13.5, -9.8, -7.2, -5.4) + tuple(round(-4.0 + 0.4 * i, 1) for i in range(20)) + (
    4.4, 5.6, 7.4, 9.8, 12.2, 15.0)
_ASSUMED = 'assumed: a generic model, typical of the class'


def generic_models() -> list:
    """Generic lidars, one per scan pattern (new instances on every call). Not products: nothing here is a
    datasheet figure, and the app's library of real products does not hold them."""
    src = {k: _ASSUMED for k in ('field', 'points_per_s', 'range_m', 'rate_hz')}
    return [
        _generic('generic_rings16', '16-channel, uniform', 'spinning', 16, -15.0, 15.0, h_fov=360.0,
                 h_res=0.2, pps=288_000, range_m=100.0, what='16 even rings 2° apart, 0.2° of azimuth at 10 Hz.',
                 pattern={'kind': 'rings', 'sources': dict(src, elevations=_ASSUMED)}),
        _generic('generic_rings32_dense', '32-channel, dense centre', 'spinning', 32, -25.0, 15.0,
                 h_fov=360.0, h_res=0.2, pps=576_000, range_m=100.0, beams=_DENSE32,
                 what='32 rings, 0.4° apart around the horizon and opening out to −25° and +15°, alternate '
                      'channels fired 1.4° of azimuth apart.',
                 pattern={'kind': 'rings', 'az_offsets_deg': [1.4 if i % 2 else -1.4 for i in range(32)],
                          'sources': dict(src, elevations='assumed: an illustrative table, no product\'s',
                                          az_offsets_deg='assumed: illustrative stagger')}),
        _generic('generic_rosette70', 'Rosette, 70° circular', 'nonrepetitive', 64, -35.0, 35.0, h_fov=70.0,
                 h_res=0.35, pps=100_000, range_m=90.0,
                 what='a two-prism scanner with a 70° circular field and 100,000 points per second.',
                 pattern={'kind': 'rosette', 'fov_deg': 70.0, 'rotor_hz': [120.0, -77.3],
                          'deflection_deg': [17.5, 17.5], 'points_per_s': 100_000, 'seed': 1,
                          'sources': dict(src, rotor_hz='assumed: of the order published for two-prism scanners '
                                                        '(Liu et al. 2021); makers do not state prism rates',
                                          deflection_deg='assumed: equal prisms, so the pattern passes the centre')}),
        _generic('generic_raster120x25', 'Raster, 120° × 25°', 'solid', 100, -12.5, 12.5, h_fov=120.0,
                 h_res=0.2, pps=600_000, range_m=150.0,
                 what='a scanning-mirror unit: 100 zig-zag lines over 120° × 25° at 10 Hz, two interlaced frames.',
                 pattern={'kind': 'raster', 'lines': 100, 'bidirectional': True, 'sine': False, 'interlace': 2,
                          'duty': 1.0, 'points_per_s': 600_000,
                          'sources': dict(src, lines=_ASSUMED, interlace=_ASSUMED)}),
    ]


def generic_model(mid: str):
    return next((m for m in generic_models() if m.id == mid), None)


def library_doc() -> list:
    """The generic models as rows for the assistant and the export: each with its pattern and the sensor-model
    document a project's `sensor_models` can hold."""
    return [{'id': m.id, 'name': m.name, 'pattern': pattern_of(m).to_dict(), 'note': m.note,
             'sensor_model': m.to_dict()} for m in generic_models()]


# =========================================================================== settings
@dataclass
class LidarPatternSettings:
    target_width_m: float = 0.5          # the target: a pedestrian-sized rectangle facing the lidar,
    target_height_m: float = 1.7         # standing on the ground
    ranges_m: tuple = (10.0, 25.0, 50.0, 100.0)      # where it stands, metres from the lidar along the bearing
    bearing_deg: float = 0.0             # … this many degrees to the left of the lidar's forward axis
    integration_s: tuple = (0.05, 0.1, 0.2, 0.5, 1.0)     # how long the points are gathered
    frames: tuple = (1, 2, 5, 10)        # the field's coverage after these many frames
    coverage_cell_deg: float = 0.2       # the cell a point covers (a beam's footprint, assumed)
    gap_range_m: float = 50.0            # the range the vertical gap is quoted at
    starts: int = 5                      # start times the statistics of a non-repeating pattern are taken over
    as_model: str = ''                   # evaluate every lidar as if it were this model (a generic model's id or a
    #                                      sensor model of the project); nothing is changed
    min_points: float = 8.0              # points a detector needs on the target (the coverage study's pedestrian)
    issue_range_m: float = 25.0          # the range the finding tests them at, in one frame

    def to_dict(self):
        d = asdict(self)
        for k in ('ranges_m', 'integration_s', 'frames'):
            d[k] = list(d[k])
        return d

    def result_dict(self) -> dict:
        return self.to_dict()

    @staticmethod
    def from_dict(d) -> 'LidarPatternSettings':
        s = LidarPatternSettings()
        d = d if isinstance(d, dict) else {}
        for k, (lo, hi) in LIMITS.items():
            if k in d:
                x = _num(d[k], None)
                if x is not None:
                    setattr(s, k, int(min(max(x, lo), hi)) if k == 'starts' else min(max(x, lo), hi))
        for k, lo, hi, cast, n in (('ranges_m', 0.5, 500.0, float, 8), ('integration_s', 0.001, 10.0, float, 8),
                                   ('frames', 1, 200, int, 8)):
            v = d.get(k)
            if isinstance(v, (list, tuple)):
                xs = sorted({cast(min(max(x, lo), hi)) for x in (_num(a, None) for a in v) if x is not None})
                if xs:
                    setattr(s, k, tuple(xs[:n]))
        if isinstance(d.get('as_model'), str):
            s.as_model = d['as_model'].strip()[:80]
        return s


def settings_of(project) -> LidarPatternSettings:
    return LidarPatternSettings.from_dict(getattr(getattr(project, 'analysis', None), 'lidar_patterns', None) or {})


# =========================================================================== the study
@dataclass
class LidarPatternResult:
    settings: LidarPatternSettings
    variant: str
    variant_uid: str
    lidars: list                      # per lidar: the row described in to_doc
    clouds: dict                      # uid -> {'frame': (az, el) of one frame's points, 'second': of a second's}
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    seconds: float = 0.0
    finished_at: float = 0.0


_CACHE = ResultCache(CACHE_KEPT, 'lidar_patterns')


def _variant_of(project, variant=None):
    if variant is None:
        return project.variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    return variant


def lidars_of(project, variant=None) -> list:
    return [s for s in _variant_of(project, variant).sensors if s.kind == 'lidar' and s.visible]


def tried_model(project, st: LidarPatternSettings):
    """The model the settings ask to try in every lidar's place (a sensor model of the project or a generic one);
    None when they ask for none. KeyError naming the generic models when no lidar model has that id."""
    if not st.as_model:
        return None
    m = project.sensor_models.get(st.as_model) or generic_model(st.as_model)
    if m is None or not m.is_lidar:
        raise KeyError(f'no lidar model {st.as_model!r}: the generic models are '
                       + ', '.join(g.id for g in generic_models()))
    return m


def cache_key(project, settings: LidarPatternSettings | None = None, variant=None) -> str:
    """The key of a design and settings: the design (cache.design_key holds the sensors and their models, patterns
    included) and this study's settings."""
    st = settings or settings_of(project)
    return design_key(project, variant, {'schema': SCHEMA, 'v': CACHE_VERSION, 'settings': st.result_dict()})


def cached(project, settings: LidarPatternSettings | None = None, variant=None) -> LidarPatternResult | None:
    return _CACHE.get(safe_key(cache_key, project, settings, variant, what='lidar_patterns'))


def clear_cache():
    _CACHE.clear()


def _r(v, nd=4):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, np.integer):
        return int(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, nd) if math.isfinite(f) else None


def ground_target(sensor, range_m, bearing_deg, width, height) -> tuple:
    """The target standing on the ground range_m from the lidar (in plan) along its heading + bearing, facing it,
    as a rectangle in the SENSOR frame: (centre, e_w, e_h, width, height), and (azimuth, elevation) of its centre."""
    R = S.rotation(sensor)
    a = math.radians(S.heading(sensor) + bearing_deg)
    c = np.array([sensor.x + range_m * math.cos(a), sensor.y + range_m * math.sin(a), 0.5 * height])
    ew = np.array([-math.sin(a), math.cos(a), 0.0])
    eh = np.array([0.0, 0.0, 1.0])
    cs = (c - sensor.pos()) @ R
    az = math.degrees(math.atan2(cs[1], cs[0]))
    el = math.degrees(math.atan2(cs[2], math.hypot(cs[0], cs[1])))
    return (cs, ew @ R, eh @ R, float(width), float(height)), az, el


def _lidar_row(sensor, model, st: LidarPatternSettings, stop) -> tuple:
    p = pattern_of(model)
    cnt = counter(model)
    row = {'uid': sensor.uid, 'tag': sensor.tag, 'name': sensor.name, 'model_id': model.id,
           'model': f'{model.vendor} {model.name}'.strip(), 'scan': model.scan, 'pattern': p.to_dict(),
           'points_per_frame': _r(p.points_per_s * p.frame_s * (p.duty if p.kind == 'raster' else 1.0), 1),
           'range_m': _r(model.range_m, 1), 'targets': []}
    for rng in st.ranges_m:
        if stop():
            return None, None
        rect, az, el = ground_target(sensor, rng, st.bearing_deg, st.target_width_m, st.target_height_m)
        dist = float(np.linalg.norm(rect[0]))
        times = sorted(set(st.integration_s) | {p.integration_s})
        stats, sec = target_statistics(model, rect, times, st.min_points, st.starts)
        t = {'range_m': rng, 'azimuth_deg': _r(az, 2), 'elevation_deg': _r(el, 2),
             'within_range': bool(model.range_min_m <= dist <= model.range_m),
             'points': [{k: _r(v, 4) for k, v in r.items()} for r in stats if r['integration_s'] in st.integration_s]}
        one = next(r for r in stats if r['integration_s'] == p.integration_s)
        t['per_frame'] = {k: _r(v, 4) for k, v in one.items()}
        half_h = math.degrees(math.atan2(0.5 * st.target_height_m, max(dist, 1e-6)))
        wdeg = math.degrees(2.0 * math.atan2(0.5 * st.target_width_m, max(dist, 1e-6)))
        if cnt is not None:
            _, pt = cnt.expected(np.array([az]), el - half_h, el + half_h, wdeg)
            t['long_run_per_frame'] = _r(float(pt[0]), 2)
        else:                                                   # rings: the closed form the coverage study uses
            E = model.elevations()
            lines = int(np.searchsorted(E, el + half_h, 'right') - np.searchsorted(E, el - half_h, 'left'))
            t['long_run_per_frame'] = _r(lines * wdeg / max(model.h_res, 1e-6) * p.integration_s / p.frame_s, 2)
            t['lines'] = lines
        t['seconds_to_min_points'] = _r(sec, 4)
        row['targets'].append(t)
    g = vertical_gap(model, st.gap_range_m, st.bearing_deg)
    row['vertical_gap'] = {k: _r(v, 4) for k, v in g.items()}
    row['vertical_gap_1s'] = ({k: _r(v, 4) for k, v in vertical_gap(model, st.gap_range_m, st.bearing_deg, 1.0).items()}
                              if not p.repeats else None)
    row['coverage'] = {'cell_deg': st.coverage_cell_deg,
                       'after': [{k: _r(v, 4) for k, v in c.items()}
                                 for c in fov_coverage(model, st.frames, st.coverage_cell_deg)]}
    # the picture: one frame's points and a second's, as (azimuth, elevation) in degrees
    cloud = {}
    for name, T in (('frame', p.frame_s), ('second', p.frame_s * max(p.interlace, 1) if p.kind != 'rosette' else 1.0)):
        D = np.concatenate([pattern_directions(model, a, b)[0] for a, b in _chunks(0.0, T)] or [np.zeros((0, 3))])
        if name == 'frame':                                      # the frame's own count, before the picture's thinning
            row['frame_points'] = int(len(D))
        if len(D) > 60000:                                       # a picture needs no more (evenly thinned)
            D = D[np.linspace(0, len(D) - 1, 60000).astype(int)]
        cloud[name] = np.stack([np.degrees(np.arctan2(D[:, 1], D[:, 0])),
                                np.degrees(np.arcsin(np.clip(D[:, 2], -1, 1)))], 1).astype(np.float32)
    return row, cloud


def run(project, engine=None, settings: LidarPatternSettings | None = None, variant=None, progress=None,
        cancel=None, use_cache=True) -> LidarPatternResult | None:
    """The study for a variant's visible lidars (default the active variant). engine is not needed (kept for the
    common signature). Returns None when cancelled; raises KeyError when settings.as_model names no lidar model.
    Cached on cache_key."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    stop = cancel or (lambda: False)
    tried = tried_model(project, st)                             # an unknown id fails before anything is computed
    key = safe_key(cache_key, project, st, v, what='lidar_patterns')
    if not use_cache:
        _CACHE.pop(key)

    def compute():
        t0 = time.perf_counter()
        rows, clouds = [], {}
        lids = lidars_of(project, v)
        for i, s in enumerate(lids):
            row, cloud = _lidar_row(s, tried or project.sensor_model_for(s), st, stop)
            if row is None:
                return None
            rows.append(row)
            clouds[s.uid] = cloud
            if progress is not None:
                progress((i + 1) / max(len(lids), 1))
        notes = []
        if st.as_model:
            notes.append(f'Every lidar is evaluated as if it were {st.as_model}: the project is unchanged.')
        out = LidarPatternResult(settings=st, variant=v.name, variant_uid=v.uid, lidars=rows, clouds=clouds,
                                 notes=notes)
        out.findings = _findings(out)
        out.seconds = time.perf_counter() - t0
        out.finished_at = time.time()
        return out
    return _CACHE.get_or_compute(key, compute)


def _findings(res: LidarPatternResult) -> list:
    """A lidar that puts fewer points than a detector needs on the target at the stated range in one frame."""
    st = res.settings
    found = []
    for r in res.lidars:
        t = min(r['targets'], key=lambda x: abs(x['range_m'] - st.issue_range_m), default=None)
        if t is None or abs(t['range_m'] - st.issue_range_m) > 1e-6 or not t['within_range']:
            continue
        got = t['per_frame']['median']
        if got >= st.min_points:
            continue
        sec = t.get('seconds_to_min_points')
        frame = r['pattern']['integration_s']
        more = (f' It holds {st.min_points:g} after {sec:.2f} s of integration.' if sec is not None and sec > frame
                else '' if sec is not None else f' It does not reach {st.min_points:g} within 2 s.')
        found.append({
            'severity': 'warning', 'kind': 'points_on_target', 'sensor': r['tag'], 'uids': [r['uid']],
            'message': (f'{r["tag"]} ({r["model"]}, {r["pattern"]["description"]}) puts a median of {got:g} points on '
                        f'a {st.target_width_m:g} × {st.target_height_m:g} m target {t["range_m"]:g} m away in one '
                        f'{frame * 1000:.0f} ms frame; a detector is taken to need {st.min_points:g}.{more}')})
    return found


# =========================================================================== issues
def issues(project, vg=None) -> list:
    """For the Issues list, from the cached result only (nothing when the study has not run for this design)."""
    from .rules import Issue
    if not lidars_of(project):
        return []
    res = cached(project, None, project.variant)
    if res is None:
        return []
    return [Issue(f['severity'], f['message'], f.get('sensor') or '—', list(f.get('uids') or []), 'lidar_patterns',
                  None) for f in res.findings]


# =========================================================================== documents and files
def _line(r: dict, st: LidarPatternSettings) -> str:
    frame = r['pattern']['integration_s']
    parts = []
    for t in r['targets']:
        if t['within_range']:
            parts.append(f'{t["per_frame"]["median"]:g} at {t["range_m"]:g} m')
    g, cov = r['vertical_gap'], r['coverage']['after']
    gap = (f'{g["max_deg"]:.2f}° ({g["max_m"]:.2f} m) at {g["range_m"]:g} m' if g.get('max_deg') is not None
           else 'no two lines at that bearing')
    return (f'{r["tag"]} {r["model"]}: {r["pattern"]["description"]}; points on the target in one '
            f'{frame * 1000:.0f} ms frame: {", ".join(parts) or "out of range"}; largest vertical gap {gap}; field '
            f'covered {100 * cov[0]["share"]:.0f} % after {cov[0]["frames"]} frame'
            + (f', {100 * cov[-1]["share"]:.0f} % after {cov[-1]["frames"]}' if len(cov) > 1 else ''))


def _text(res: LidarPatternResult) -> str:
    if not res.lidars:
        return 'No visible lidar in the variant.'
    n = sum(1 for r in res.lidars if not r['pattern']['repeats'])
    return (f'{len(res.lidars)} lidar' + ('s' if len(res.lidars) != 1 else '') + ': '
            + ('; '.join(f'{r["tag"]} {r["pattern"]["description"]}' for r in res.lidars))
            + (f'. {n} of them never repeats its frame: its points on a target grow with the integration time.'
               if n else '.'))


def summary(res: LidarPatternResult) -> dict:
    """The compact result for the assistant and the batch's printout."""
    st = res.settings
    return {'schema': SCHEMA, 'variant': res.variant, 'text': _text(res), 'settings': st.to_dict(),
            'lidars': res.lidars, 'lines': [_line(r, st) for r in res.lidars],
            'findings': [{k: v for k, v in f.items() if k != 'uids'} for f in res.findings],
            'assumed': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT), 'notes': list(res.notes),
            'meaning': ('points: on a target standing on the ground facing the lidar, counted from the generated '
                        'points, median / lowest / highest over the start times; long_run_per_frame: the mean the '
                        'coverage study counts with; vertical_gap: between neighbouring scan lines at the bearing; '
                        'coverage: the share of the field\'s cells holding a point after N frames.'),
            'seconds': _r(res.seconds, 2)}


def to_doc(res: LidarPatternResult, project=None) -> dict:
    return {'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': res.variant,
            'frame': 'each lidar\'s own (x forward, y left, z up); the target stands on the ground',
            'units': {'angle': 'deg', 'range': 'm', 'time': 's'}, 'settings': res.settings.to_dict(),
            'text': _text(res), 'method': __doc__.split('Angles in degrees, sensor frame')[0].strip(),
            'assumptions': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT), 'pattern_keys': dict(PATTERN_KEYS),
            'lidars': res.lidars, 'findings': res.findings, 'generic_models': library_doc(),
            'notes': list(res.notes), 'seconds': _r(res.seconds, 2)}


COLUMNS = ('lidar', 'model', 'pattern', 'range_m', 'within_range', 'integration_s', 'points_median', 'points_min',
           'points_max', 'long_run_per_frame', 'seconds_to_min_points')


def targets_csv(res: LidarPatternResult) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(COLUMNS)
    for r in res.lidars:
        for t in r['targets']:
            for pt in t['points']:
                w.writerow([r['tag'], r['model'], r['pattern']['kind'], t['range_m'], t['within_range'],
                            pt['integration_s'], pt['median'], pt['min'], pt['max'], t['long_run_per_frame'],
                            t['seconds_to_min_points']])
    return buf.getvalue()


def coverage_csv(res: LidarPatternResult) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(('lidar', 'model', 'pattern', 'frames', 'seconds', 'share_of_field', 'cell_deg', 'gap_range_m',
                'gap_median_deg', 'gap_max_deg', 'gap_max_m'))
    for r in res.lidars:
        g = r['vertical_gap']
        for c in r['coverage']['after']:
            w.writerow([r['tag'], r['model'], r['pattern']['kind'], c['frames'], c['seconds'], c['share'],
                        r['coverage']['cell_deg'], g['range_m'], g['median_deg'], g['max_deg'], g['max_m']])
    return buf.getvalue()


def png(res: LidarPatternResult, width=760, panel_h=320) -> bytes:
    """Each lidar's pattern in azimuth × elevation: a second's points in grey under one frame's in blue."""
    import cv2
    from .pngtext import put_text
    rows = res.lidars or [None]
    img = np.full((panel_h * len(rows), width, 3), 255, np.uint8)
    for k, r in enumerate(rows):
        y0 = k * panel_h
        if r is None:
            put_text(img, 'No visible lidar', (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
            break
        cl = res.clouds.get(r['uid']) or {}
        pts = cl.get('second')
        if pts is None or not len(pts):
            continue
        lo, hi = pts.min(0), pts.max(0)
        span = np.maximum(hi - lo, 1e-6)
        s = min((width - 40) / span[0], (panel_h - 76) / span[1])
        ox, oy = 20 + 0.5 * ((width - 40) - s * span[0]), y0 + 58 + 0.5 * ((panel_h - 76) - s * span[1])

        def px(a):
            # azimuth grows to the left (y left), elevation up
            u = np.clip((ox + (hi[0] - a[:, 0]) * s).astype(int), 0, width - 1)
            v = np.clip((oy + (hi[1] - a[:, 1]) * s).astype(int), y0, y0 + panel_h - 1)
            return v, u
        img[px(pts)] = (200, 200, 200)
        fr = cl.get('frame')
        if fr is not None and len(fr):
            img[px(fr)] = (190, 110, 30)
        put_text(img, f'{r["tag"]} {r["model"]}', (12, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1,
                 cv2.LINE_AA)
        put_text(img, r['pattern']['description'], (12, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1,
                 cv2.LINE_AA)
        put_text(img, f'azimuth {lo[0]:.0f} to {hi[0]:.0f} deg (left is left), elevation {lo[1]:.0f} to {hi[1]:.0f} '
                      'deg; blue: one frame, grey: one second (or until it repeats)', (12, y0 + 49), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                 (90, 90, 90), 1, cv2.LINE_AA)
    return cv2.imencode('.png', img)[1].tobytes()


FILE_NAMES = ('lidar_scan_patterns.json', 'lidar_scan_patterns_targets.csv', 'lidar_scan_patterns_coverage.csv',
              'lidar_scan_patterns.png')


def export_names(project, variant=None) -> list:
    """The files an export writes for this variant ([]: no visible lidar, nothing to export)."""
    return list(FILE_NAMES) if lidars_of(project, variant) else []


def files(res: LidarPatternResult, project=None) -> list:
    return [(FILE_NAMES[0], json.dumps(to_doc(res, project), indent=1, ensure_ascii=False).encode('utf-8')),
            (FILE_NAMES[1], targets_csv(res).encode('utf-8')), (FILE_NAMES[2], coverage_csv(res).encode('utf-8')),
            (FILE_NAMES[3], png(res))]


def export(res: LidarPatternResult, project, out_dir) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, data in files(res, project):
        p = os.path.join(out_dir, name)
        with open(p, 'wb') as fh:
            fh.write(data)
        paths.append(p)
    return paths


def export_preview(files_) -> str:
    """The Export dialog's preview: the summary sentence, a line per lidar, the findings."""
    doc = json.loads(files_[0][1])
    st = LidarPatternSettings.from_dict(doc.get('settings'))
    lines = [doc.get('text', '')] + [_line(r, st) for r in doc.get('lidars') or []]
    lines += [f'{f["severity"]}: {f["message"]}' for f in doc.get('findings') or []]
    return '\n'.join(lines)


# =========================================================================== batch (vantage/batch18.py)
def batch(project, eng, args, helpers) -> int:
    """--lidar-patterns [OUT.json|DIR]. 3: a lidar puts fewer points than a detector needs on the target in one
    frame (the points_on_target finding); 2: no visible lidar, or --lidar-patterns-as names no lidar model."""
    import sys
    from ..batch18 import write
    if not lidars_of(project):
        print('lidar scan patterns: no visible lidar in the variant', file=sys.stderr)
        return 2
    d = settings_of(project).to_dict()
    if getattr(args, 'lidar_patterns_as', None):
        d['as_model'] = args.lidar_patterns_as
    try:
        res = run(project, eng, settings=LidarPatternSettings.from_dict(d),
                  progress=helpers['progress']('lidar scan patterns'))
    except KeyError as e:
        print(f'lidar scan patterns: {e.args[0] if e.args else e}', file=sys.stderr)
        return 2
    print('', file=sys.stderr)
    if res is None:
        return 2
    write(lambda: to_doc(res, project), args.lidar_patterns, helpers, '--lidar-patterns',
          lambda dst: export(res, project, dst))
    print(f'lidar scan patterns: {_text(res)}', file=sys.stderr)
    for r in res.lidars:
        print('  ' + _line(r, res.settings), file=sys.stderr)
    for f in res.findings:
        print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    return 3 if res.findings else 0
