"""A consumer 360 camera on a mast: the camera and its mast as real parts of the rig, and how high to put it.

The unit. A consumer back-to-back 360 camera is two fisheye cameras of the variant, tagged 360A and 360B (lens A
faces the unit's yaw, lens B the opposite way, sep_m apart along that line, both level), on the library's proxy
module and lens (core.lens.proxy360_module / proxy360_lens: equidistant, a 200° circular field, 16 px/deg; no
product, every figure assumed). Two rig parts go with them: the mast, a vertical tube (a cylinder of the tube's outer
diameter) from the mount surface (base_z) up to the camera's body, and the camera body itself, a box that blocks the
other cameras' views and the 360 camera's own (body_mm: width × height × thickness, body_above_m of it above the lens
centres). add_360_mast() puts all four in place, or moves them together, as one change: the page makes it one undo
step, and nothing else of the variant (no other camera, its port, sync or stream) is touched. Rig parts belong to
the project, not to a variant: a project has one 360 mast.

The study (run). For each mast height h in the settings (default 0.3, 0.5 and 0.8 m, the current one, and the
recommended one), on a copy of the project with the unit at that height (lens centres at base_z + h):

- Clearance: the top of the camera (lens z + the body above the lens) against the clearance limit (default 2.10 m,
  a basement car park), with the margin the settings keep.
- The view down, per azimuth about the mast (every az_step_deg, 0 ahead, 90 to the left): scanning down from the
  horizon in el_step_deg steps, the last elevation either lens still sees (in its image circle and not blocked by the
  body, the rig parts or the housings in the engine's occlusion cube map from that lens's own position), the ground
  distance from the mast where that ray meets the ground (lens z / tan(−elevation), flat ground at z 0), and what
  blocks the next step down (the body part and where it is hit, a rig part, a housing).
- Hidden ground: a cell_m grid radius_m round the mast; a ground point is seen when either lens sees it (core.analysis
  eval_points: in the image, nothing nearer on the ray). The hidden area includes the ground under the car; "out to"
  is the farthest ground distance of the per-azimuth limit.
- The rig cameras: every other visible camera of the variant, wide or narrow. Points on the mast and the camera body
  are projected into it (in its lens field; and visible, nothing in front), and its pixel rays (a GRID_W-column
  grid over the image circle) are traced against the mast and the body: the share of its image they take, counted
  only where the cube map has nothing nearer.
- Stiffness: the mast as a cantilever clamped at base_z with the camera as a point mass on its top (the tube from
  base_z to the body's underside): first bending mode f = (1/2π)·√(3EI / (L³ (M + 33/140·m))) (Rayleigh, the tube's
  own mass m lumped by 33/140) and the deflection of the top under 1 g sideways, δ = M g L³/(3EI) + w L⁴/(8EI).
- GNSS: for each visible GNSS antenna of the variant, its horizontal distance from the mast and the share of its
  sky above the elevation mask (default 10°) the mast, the body and the two lenses' housings block (core.gnss
  sky_view, solid-angle weighted, each blocked ray given to the nearest thing it meets).

The recommendation is the highest h (to the centimetre) whose top stays under the clearance limit less the margin
(unless the settings say clearance does not matter) and whose first bending mode stays above min_mode_hz; its reasons
are listed: the clearance, the stiffness, the hidden ground against the lowest and the highest height studied, the
rig cameras, and the GNSS sky.

Frame: the vehicle frame (ISO 8855, rear axle on the ground; x forward, y left, z up), metres and degrees.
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

from .cache import ResultCache, design_key, safe_key

SCHEMA = 'vantage.mast360/1'
FRAME = 'vehicle (ISO 8855, rear axle)'
CACHE_VERSION = 1
CACHE_KEPT = 6
PREFIX = '360'                          # the unit's tags: 360A, 360B
LOCATION = '360 mast'
MAST_NAME = '360 mast'                  # the rig parts' names start with these (find_unit reads them back)
BODY_NAME = '360 camera body'
GRAVITY = 9.80665
RAYLEIGH_TIP = 33.0 / 140.0             # share of a cantilever's own mass that moves with a tip mass (Rayleigh)
MIN_TUBE_M = 0.02                       # the shortest mast: the body's underside at least this far above the base
GRID_W = 192                            # image columns sampled for a rig camera's share of the mast and body
DEFAULT_SEP_M = 0.03
DEFAULT_BODY_ABOVE_M = 0.025
DEFAULT_TUBE_OD_MM = 25.0
DEFAULT_H_M = 0.5
TUBE_SOURCE = ('aluminium 6061-T6: Young\'s modulus 68.9 GPa, density 2700 kg/m³ (typical handbook values, ASM '
               'Aerospace Specification Metals data for 6061-T6)')
PRINCIPAL = (0, 45, 90, 135, 180, -135, -90, -45)
AZ_WORD = {0: 'ahead', 45: 'front-left', 90: 'left', 135: 'rear-left', 180: 'behind', -135: 'rear-right',
           -90: 'right', -45: 'front-right'}
ASSUMPTIONS = (
    'The 360 camera is a proxy, not a product: two equidistant fisheyes with a 200° circular field at 16 px/deg, '
    '0.03 m apart, back to back and level; the body 46 × 120 × 24 mm with 25 mm of it above the lens centres, and '
    '0.18 kg, are assumed. Edit the module, the lens and the settings for your camera.',
    'The mast is a straight round tube clamped rigidly at the mount surface; the camera is a point mass on its top '
    '(its centre of mass above the tube would lower the mode a little). The tube\'s modulus and density default to '
    'aluminium 6061-T6 (handbook values).',
    'The ground is flat at z 0. The body, the rig parts and the housings block (the engine\'s occlusion cube maps, '
    'about 0.35° per texel); a rig frame that is not a rig part in the project does not.',
    'The minimum bending mode (30 Hz by default) is assumed: road and body vibration is strongest below it.')
LIMITS_TEXT = ('Only the vehicle, its rig parts and its sensors\' and cameras\' housings block: cables, the mast\'s '
               'clamp and the environment are not modelled. The limits per azimuth scan down from the horizon: '
               'ground seen again past a gap below the first blocked elevation is in the hidden-ground map, not in '
               'the limit. The stitch seam of the 360 camera itself (parallax between its two lenses) is not '
               'studied here.')
LIMITS = {'clearance_m': (0.5, 10.0), 'clearance_margin_m': (0.0, 0.5), 'body_above_m': (0.0, 0.5),
          'x_m': (-20.0, 30.0), 'y_m': (-10.0, 10.0), 'base_z_m': (0.0, 6.0), 'yaw_deg': (-360.0, 360.0),
          'sep_m': (0.0, 0.3), 'tube_od_mm': (5.0, 200.0), 'tube_wall_mm': (0.3, 50.0),
          'tube_modulus_gpa': (1.0, 400.0), 'tube_density_kg_m3': (100.0, 20000.0), 'camera_mass_kg': (0.0, 20.0),
          'min_mode_hz': (0.0, 500.0), 'gnss_mask_deg': (0.0, 45.0), 'radius_m': (1.0, 15.0),
          'cell_m': (0.02, 0.5), 'az_step_deg': (0.5, 15.0), 'el_step_deg': (0.05, 2.0),
          'frame_od_mm': (0.0, 200.0), 'frame_axis_deg': (-360.0, 360.0), 'part_wall_mm': (2.0, 12.0),
          'socket_depth_mm': (10.0, 80.0), 'pin_d_mm': (2.0, 8.0)}
PART_KEYS = ('frame_od_mm', 'frame_shape', 'frame_axis_deg', 'part_wall_mm', 'socket_depth_mm', 'clamp_bolt',
             'pin_d_mm', 'material')
FRAME_SHAPES = ('round', 'square')
CLAMP_BOLTS = ('M4', 'M5')
MATERIALS = ('ASA', 'PETG', 'PA-CF')               # core.brackets.MATERIALS
OPTIONAL = ('x_m', 'y_m', 'base_z_m', 'yaw_deg', 'sep_m', 'body_above_m', 'tube_od_mm')   # None: the unit's
MAX_HEIGHTS = 8


# =========================================================================== settings
@dataclass
class Mast360Settings:
    heights_m: tuple = (0.3, 0.5, 0.8)  # lens centre above the mount surface
    include_current: bool = True        # also the unit's own height
    clearance_m: float = 2.10           # the highest the camera may reach (a basement car park)
    clearance_matters: bool = True      # False: the recommendation ignores the clearance (still reported)
    clearance_margin_m: float = 0.02    # kept under the limit (ride height with load, the mast's sway)
    body_above_m: float | None = None   # camera body above the lens centres (None: the unit's, else 0.025, assumed)
    x_m: float | None = None            # the mast's axis and mount surface (None: the unit's, else default_place)
    y_m: float | None = None
    base_z_m: float | None = None
    yaw_deg: float | None = None        # lens A's heading (None: the unit's, else 0: ahead)
    sep_m: float | None = None          # between the two lens centres (None: the unit's, else 0.03)
    tube_od_mm: float | None = None     # the mast tube (None: the unit's mast, else 25 mm)
    tube_wall_mm: float = 2.0
    tube_modulus_gpa: float = 68.9      # 6061-T6 (TUBE_SOURCE)
    tube_density_kg_m3: float = 2700.0
    camera_mass_kg: float = 0.18        # assumed (the proxy's)
    min_mode_hz: float = 30.0           # assumed: road and body vibration is strongest below it
    gnss_mask_deg: float = 10.0
    radius_m: float = 6.0               # the hidden-ground map round the mast
    cell_m: float = 0.05
    az_step_deg: float = 1.0
    el_step_deg: float = 0.1
    # the printable parts (core.mast_bracket; they do not change the study's figures)
    frame_od_mm: float = 0.0            # the rig frame member the base clamps to (0: not known, no base clamp)
    frame_shape: str = 'round'          # round | square
    frame_axis_deg: float = 90.0        # the frame member's direction (90: across the car)
    part_wall_mm: float = 4.0
    socket_depth_mm: float = 30.0       # how far the mast goes into the base clamp's socket
    clamp_bolt: str = 'M5'
    pin_d_mm: float = 3.2               # the cross pins that key the mast's yaw (base and top)
    material: str = 'ASA'

    def to_dict(self):
        d = asdict(self)
        d['heights_m'] = list(self.heights_m)
        return d

    def result_dict(self) -> dict:
        """What the study's figures depend on (the printable parts' settings left out)."""
        d = self.to_dict()
        for k in PART_KEYS:
            d.pop(k, None)
        return d

    @staticmethod
    def from_dict(d) -> 'Mast360Settings':
        s = Mast360Settings()
        d = d if isinstance(d, dict) else {}
        for k, (lo, hi) in LIMITS.items():
            if k not in d:
                continue
            if d[k] is None and k in OPTIONAL:
                setattr(s, k, None)
                continue
            try:
                x = float(d[k])
            except (TypeError, ValueError):
                continue
            if math.isfinite(x):
                setattr(s, k, min(max(x, lo), hi))
        for k in ('include_current', 'clearance_matters'):
            if isinstance(d.get(k), bool):
                setattr(s, k, d[k])
        for k, allowed in (('frame_shape', FRAME_SHAPES), ('clamp_bolt', CLAMP_BOLTS), ('material', MATERIALS)):
            if d.get(k) in allowed:
                setattr(s, k, d[k])
        hs = d.get('heights_m')
        if isinstance(hs, str):
            hs = [t for t in hs.replace(';', ',').split(',') if t.strip()]
        if isinstance(hs, (list, tuple)):
            out = []
            for v in hs:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x) and 0.0 < x <= 5.0:
                    out.append(round(x, 4))
            s.heights_m = tuple(sorted(set(out)))[:MAX_HEIGHTS]
        return s


def settings_of(project) -> Mast360Settings:
    return Mast360Settings.from_dict(getattr(getattr(project, 'analysis', None), 'mast360', None) or {})


# =========================================================================== the unit
@dataclass
class Unit:
    """The 360 camera of a variant: its two lens cameras and the project's mast and body rig parts."""
    a: object                           # Camera 360A
    b: object                           # Camera 360B
    mast: object = None                 # RigPart (cylinder) or None
    body: object = None                 # RigPart (box) or None

    @property
    def x(self) -> float:
        return (self.a.x + self.b.x) / 2

    @property
    def y(self) -> float:
        return (self.a.y + self.b.y) / 2

    @property
    def lens_z(self) -> float:
        return float(self.a.z)

    @property
    def yaw(self) -> float:
        return float(self.a.yaw)

    @property
    def sep(self) -> float:
        return float(math.hypot(self.a.x - self.b.x, self.a.y - self.b.y))

    @property
    def base_z(self) -> float | None:
        return None if self.mast is None else float(self.mast.z - self.mast.height / 2)

    @property
    def h(self) -> float | None:
        b = self.base_z
        return None if b is None else self.lens_z - b

    @property
    def body_above(self) -> float | None:
        return None if self.body is None else float(self.body.z + self.body.height / 2 - self.lens_z)

    @property
    def tube_od_mm(self) -> float | None:
        return None if self.mast is None else float(2000.0 * self.mast.radius)

    @property
    def top_z(self) -> float:
        return self.lens_z + (self.body_above if self.body is not None else 0.0)

    def uids(self) -> list:
        return [o.uid for o in (self.a, self.b, self.mast, self.body) if o is not None]

    def as_dict(self) -> dict:
        return {'tags': [self.a.tag, self.b.tag], 'x_m': _r(self.x), 'y_m': _r(self.y), 'base_z_m': _r(self.base_z),
                'h_m': _r(self.h), 'lens_z_m': _r(self.lens_z), 'top_z_m': _r(self.top_z), 'yaw_deg': _r(self.yaw),
                'sep_m': _r(self.sep), 'body_above_m': _r(self.body_above), 'tube_od_mm': _r(self.tube_od_mm, 2),
                'mast': getattr(self.mast, 'name', None), 'body': getattr(self.body, 'name', None)}


def _variant_of(project, variant=None):
    if variant is None:
        return project.variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    return variant


def _is_part(r, name) -> bool:
    return str(getattr(r, 'name', '')).lower().startswith(name.lower())


def find_unit(project, variant=None, prefix: str = PREFIX) -> Unit | None:
    """The variant's 360 unit (its cameras <prefix>A and <prefix>B and the project's mast and body parts), or None."""
    v = _variant_of(project, variant)
    a, b = v.by_tag(prefix + 'A'), v.by_tag(prefix + 'B')
    if a is None or b is None:
        return None
    return Unit(a, b, *unit_parts(project))


def unit_parts(project) -> tuple:
    """(mast, body): the project's 360 mast and camera body rig parts (None where there is none)."""
    rig = list(getattr(project, 'rig', ()) or ())
    mast = next((r for r in rig if _is_part(r, MAST_NAME) and r.kind == 'cylinder'), None)
    body = next((r for r in rig if _is_part(r, BODY_NAME)), None)
    return mast, body


def default_place(project, variant=None) -> tuple:
    """(x, y, base_z) for a mast not placed yet: over the centroid of the variant's other cameras on their median
    height when that is a roof rig's plane (at or above the roof's top), else on the roof (or the rack part it stands
    on) at that point; with no cameras, over the middle of the roof. Cameras on the bumpers and mirrors put their
    median well below the roof: a mast standing there would have its lenses inside the body."""
    from . import rig as RG
    v = _variant_of(project, variant)
    cams = [c for c in v.cameras if c.visible and not c.tag.startswith(PREFIX)]
    xf, xr, _hw, top = RG.roof(getattr(project.vehicle, 'mesh', None))
    if cams:
        x, y = float(np.mean([c.x for c in cams])), float(np.mean([c.y for c in cams]))
        z = float(np.median([c.z for c in cams]))
        if z >= top - 0.05:
            return x, y, z
        if not xr <= x <= xf:
            x = (xf + xr) / 2
    else:
        x, y = round((xf + xr) / 2, 3), 0.0
    return x, y, float(RG.seat(getattr(project, 'rig', []) or [], x, y, DEFAULT_TUBE_OD_MM / 2000.0, top))


def _body_dims(project, cam=None, body_mm=None) -> tuple:
    """The body's (width, height, thickness) in metres: given, else the proxy's (core.lens.PROXY360_SIZE_MM)."""
    from .lens import PROXY360_SIZE_MM
    mm = body_mm if body_mm is not None else PROXY360_SIZE_MM
    w, ht, t = (max(float(x), 1.0) / 1000.0 for x in mm)
    return w, ht, t


def _ensure_library(project):
    """The proxy module and lens in the project's library (a saved, perhaps edited, entry is kept)."""
    from .lens import PROXY360_LENS, PROXY360_MODULE, proxy360_lens, proxy360_module
    if PROXY360_MODULE not in project.modules:
        project.modules[PROXY360_MODULE] = proxy360_module()
    if PROXY360_LENS not in project.lenses:
        project.lenses[PROXY360_LENS] = proxy360_lens()


def set_px_per_deg(project, px_per_deg: float):
    """Give the project's proxy lens (and its module's image) another angular resolution, field kept."""
    from .lens import PROXY360_LENS, PROXY360_MODULE
    _ensure_library(project)
    ln, m = project.lenses[PROXY360_LENS], project.modules[PROXY360_MODULE]
    ppd = min(max(float(px_per_deg), 2.0), 80.0)
    field_deg = 2 * float(ln.max_half_deg or 100.0)
    f_px = ppd * 180.0 / math.pi
    ln.focal_mm = f_px * m.pixel_um * 1e-3
    n = int(math.ceil(field_deg * ppd - 1e-9))
    m.width_px = m.height_px = n
    return ppd


def px_per_deg_of(project) -> float | None:
    from .lens import PROXY360_LENS, PROXY360_MODULE
    ln, m = project.lenses.get(PROXY360_LENS), project.modules.get(PROXY360_MODULE)
    if ln is None or m is None or ln.focal_mm <= 0:
        return None
    return ln.focal_mm / (m.pixel_um * 1e-3) * math.pi / 180.0


def add_360_mast(project, variant=None, x=None, y=None, base_z=None, h=None, *, yaw=None, sep_m=None,
                 tube_od_mm=None, body_above_m=None, body_mm=None, prefix: str = PREFIX, uids=None) -> Unit:
    """Put the 360 unit on the variant, or move the one there: lens centres at base_z + h over (x, y), lens A
    facing yaw, B the other way, sep_m apart; the mast from base_z up to the body, the body round the lenses with
    body_above_m of it above them. An argument left None keeps the unit's own value (a new unit: the defaults). Only
    the unit's two cameras, its two rig parts and the proxy library entries change. Raises ValueError for a mast
    with no room (the body's underside at or below base_z) or a figure that is not finite. Returns the unit."""
    from .project import Camera, RigPart
    v = _variant_of(project, variant)
    old = find_unit(project, v, prefix)
    px, py, pz = default_place(project, v)

    def pick(val, unit_val, default):
        out = val if val is not None else unit_val if unit_val is not None else default
        out = float(out)
        if not math.isfinite(out):
            raise ValueError('the mast\'s position, height and sizes must be finite numbers')
        return out
    x = pick(x, old.x if old else None, px)
    y = pick(y, old.y if old else None, py)
    base_z = pick(base_z, old.base_z if old else None, pz)
    h = pick(h, old.h if old else None, DEFAULT_H_M)
    yaw = pick(yaw, old.yaw if old else None, 0.0)
    sep = pick(sep_m, old.sep if old else None, DEFAULT_SEP_M)
    od = pick(tube_od_mm, old.tube_od_mm if old else None, DEFAULT_TUBE_OD_MM)
    above = pick(body_above_m, old.body_above if old else None, DEFAULT_BODY_ABOVE_M)
    w, ht, thick = _body_dims(project, None, body_mm if body_mm is not None else
                              ((old.body.width * 1000, old.body.height * 1000, old.body.length * 1000)
                               if old is not None and old.body is not None else None))
    above = min(max(above, 0.0), ht)
    lens_z = base_z + h
    bottom = lens_z - (ht - above)
    if bottom - base_z < MIN_TUBE_M - 1e-9:
        raise ValueError(f'h {h:.3f} m leaves no room for the mast: the body reaches {ht - above:.3f} m below the '
                         f'lenses, so h must be at least {ht - above + MIN_TUBE_M:.3f} m')
    _ensure_library(project)
    from .lens import PROXY360_LENS, PROXY360_MODULE
    yr = math.radians(yaw)
    ux, uy = math.cos(yr), math.sin(yr)
    yaw_b = yaw + 180.0
    if yaw_b > 180.0:
        yaw_b -= 360.0
    ids = list(uids or ())
    cams = []
    for k, (tag, s, yw) in enumerate(((prefix + 'A', 1.0, yaw), (prefix + 'B', -1.0, yaw_b))):
        c = v.by_tag(tag)
        if c is None:
            kw = {'uid': ids[k]} if len(ids) > k else {}
            c = Camera(tag=tag, name=f'360 camera, lens {tag[-1]}', location=LOCATION, slot=v.free_slot(),
                       module_id=PROXY360_MODULE, lens_id=PROXY360_LENS, port=0, sync='', standoff_mm=0.0,
                       snap_normal=False, bracket='', **kw)
            v.cameras.append(c)
        c.x, c.y, c.z = x + s * ux * sep / 2, y + s * uy * sep / 2, lens_z
        c.yaw, c.pitch, c.roll = yw, 0.0, 0.0
        cams.append(c)
    mast, body = unit_parts(project)               # (another variant's unit: the project has one mast)
    if mast is None:
        kw = {'uid': ids[2]} if len(ids) > 2 else {}
        mast = RigPart(name=f'{MAST_NAME} (tube)', kind='cylinder', occludes=True, mountable=True, **kw)
        project.rig.append(mast)
    mast.x, mast.y, mast.z, mast.height, mast.radius = x, y, (base_z + bottom) / 2, bottom - base_z, od / 2000.0
    if body is None:
        kw = {'uid': ids[3]} if len(ids) > 3 else {}
        body = RigPart(name=f'{BODY_NAME} (proxy)', kind='box', occludes=True, mountable=False, **kw)
        project.rig.append(body)
    body.x, body.y, body.z = x, y, lens_z + above - ht / 2
    body.length, body.width, body.height, body.yaw = thick, w, ht, yaw
    return Unit(cams[0], cams[1], mast, body)


def remove_360_mast(project, variant=None, prefix: str = PREFIX) -> bool:
    """Take the unit off: its two cameras from the variant and the mast and body parts from the project."""
    v = _variant_of(project, variant)
    u = find_unit(project, v, prefix)
    if u is None:
        return False
    gone = set(u.uids())
    v.cameras = [c for c in v.cameras if c.uid not in gone]
    project.rig = [r for r in project.rig if r.uid not in gone]
    return True


# =========================================================================== the mast's stiffness
def tube_section(od_mm: float, wall_mm: float) -> tuple:
    """(second moment of area m⁴, cross-section area m²) of a round tube."""
    D = od_mm / 1000.0
    d = max(D - 2 * wall_mm / 1000.0, 0.0)
    return math.pi / 64.0 * (D ** 4 - d ** 4), math.pi / 4.0 * (D ** 2 - d ** 2)


def bending(length_m, od_mm, wall_mm, modulus_gpa, density, mass_kg) -> dict:
    """First bending mode (Hz) and the top's deflection under 1 g sideways (mm) of a cantilever tube with a tip
    mass (module docstring)."""
    I, A = tube_section(od_mm, wall_mm)
    EI = modulus_gpa * 1e9 * I
    w = density * A                                     # kg/m
    L = max(float(length_m), 1e-4)
    m_tube = w * L
    meff = mass_kg + RAYLEIGH_TIP * m_tube
    f1 = math.sqrt(3 * EI / (L ** 3 * max(meff, 1e-9))) / (2 * math.pi)
    defl = (mass_kg * GRAVITY * L ** 3 / (3 * EI) + w * GRAVITY * L ** 4 / (8 * EI)) * 1000.0
    return {'first_mode_hz': f1, 'deflection_1g_mm': defl, 'tube_length_m': L, 'tube_mass_kg': m_tube,
            'EI_Nm2': EI, 'how': (f'cantilever of {L:.3f} m, EI {EI:.0f} N·m², camera {mass_kg:g} kg on top, tube '
                                  f'{m_tube:.3f} kg (33/140 of it moving with the top): f = (1/2π)√(3EI/(L³M))')}


def highest_for_mode(st: Mast360Settings, geo) -> float:
    """The highest h whose first bending mode stays at or above st.min_mode_hz (inf when it is 0)."""
    if st.min_mode_hz <= 0:
        return math.inf
    below = geo['body_h'] - geo['above']

    def f(h):
        return bending(h - below, geo['od_mm'], st.tube_wall_mm, st.tube_modulus_gpa, st.tube_density_kg_m3,
                       st.camera_mass_kg)['first_mode_hz']
    lo, hi = below + MIN_TUBE_M, below + 5.0
    if f(lo) < st.min_mode_hz:
        return lo - 1.0                                  # (none: below the shortest mast)
    if f(hi) >= st.min_mode_hz:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) >= st.min_mode_hz else (lo, mid)
    return lo


# =========================================================================== result
@dataclass
class Mast360Result:
    settings: Mast360Settings
    variant: str
    variant_uid: str
    placement: dict                     # where the unit is studied (and where each figure comes from)
    heights: list                       # per h: the figures (see to_doc)
    maps: dict                          # h (rounded, as a string) -> (ny, nx) bool, True = hidden
    grid: dict                          # x0, y0 (corner of the first cell), cell, nx, ny
    body_box: tuple | None              # (x rear, x front, half width) of the body, for drawing
    recommendation: dict
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    seconds: float = 0.0
    finished_at: float = 0.0

    def at(self, h) -> dict | None:
        return next((r for r in self.heights if abs(r['h_m'] - float(h)) < 5e-4), None)


_CACHE = ResultCache(CACHE_KEPT, 'mast360')


def cache_key(project, settings: Mast360Settings | None = None, variant=None) -> str:
    st = settings or settings_of(project)
    from .lens import PROXY360_LENS, PROXY360_MODULE
    lib = [getattr(project.modules.get(PROXY360_MODULE), 'to_dict', lambda: None)(),
           getattr(project.lenses.get(PROXY360_LENS), 'to_dict', lambda: None)()]
    gn = getattr(project.analysis, 'gnss', None)
    return design_key(project, variant, {'schema': SCHEMA, 'v': CACHE_VERSION, 'settings': st.result_dict(),
                                         'library': json.loads(json.dumps(lib, default=str)), 'gnss': gn,
                                         'housings': getattr(project.analysis, 'housings', None)})


def cached(project, settings: Mast360Settings | None = None, variant=None) -> Mast360Result | None:
    return _CACHE.get(safe_key(cache_key, project, settings, variant, what='mast360'))


def clear_cache():
    _CACHE.clear()


def dist_text(v, nd=2) -> str:
    """A ground distance for text: None means the view is blocked at the horizon (no ground limit to give)."""
    return 'none (blocked at the horizon)' if v is None else f'{v:.{nd}f} m'


def _r(v, nd=4):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, nd) if math.isfinite(f) else None


def _m(v) -> str:
    """A coordinate to the centimetre, never '-0.00'."""
    return f'{round(float(v), 2) + 0.0:.2f}'


def _dirs(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def _wrap(a):
    a = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if abs(a + 180.0) < 1e-9 else a


def placement_of(project, variant, st: Mast360Settings) -> dict:
    """Where the unit is studied: each figure from the settings, else the unit, else a default (with which)."""
    u = find_unit(project, variant)
    px, py, pz = default_place(project, variant)
    from .lens import PROXY360_SIZE_MM
    out, src = {}, {}
    for k, unit_v, dflt in (('x_m', u.x if u else None, px), ('y_m', u.y if u else None, py),
                            ('base_z_m', u.base_z if u else None, pz), ('yaw_deg', u.yaw if u else None, 0.0),
                            ('sep_m', u.sep if u else None, DEFAULT_SEP_M),
                            ('body_above_m', u.body_above if u else None, DEFAULT_BODY_ABOVE_M),
                            ('tube_od_mm', u.tube_od_mm if u else None, DEFAULT_TUBE_OD_MM)):
        s = getattr(st, k)
        if s is not None:
            out[k], src[k] = float(s), 'settings'
        elif unit_v is not None:
            out[k], src[k] = float(unit_v), 'the unit'
        else:
            out[k], src[k] = float(dflt), ('default (over the cameras, on their rig or the roof)'
                                           if k in ('x_m', 'y_m', 'base_z_m') else 'default (assumed)')
    if u is not None and u.body is not None:
        body = (u.body.width * 1000, u.body.height * 1000, u.body.length * 1000)
        src['body_mm'] = 'the unit\'s body part'
    else:
        body = PROXY360_SIZE_MM
        src['body_mm'] = 'the proxy\'s (assumed)'
    out['body_mm'] = [float(b) for b in body]
    out['current_h_m'] = u.h if u is not None else None
    out['unit'] = u.as_dict() if u is not None else None
    out['source'] = src
    return out


def clashes(project, variant, pl: dict, top_z: float) -> list:
    """The variant's visible lidars, radars, GNSS antennas and IMUs whose housing (core.sensors.body_box) the mast's
    tube runs through between its mount surface and top_z: in plan the housing comes within the tube's radius of the
    mast's axis and its height range meets the tube's. [{'uid', 'tag', 'model', 'gap_m'}] (gap_m < 0: overlap)."""
    from . import sensors as S
    r = float(pl['tube_od_mm']) / 2000.0
    x, y, z0 = float(pl['x_m']), float(pl['y_m']), float(pl['base_z_m'])
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    out = []
    for s in variant.sensors:
        if not s.visible:
            continue
        m = project.sensor_model_for(s)
        c, half, R, rnd = S.body_box(s, m)
        zs = (c + (corners * half) @ R.T)[:, 2]
        if zs.max() <= z0 + 1e-3 or zs.min() >= top_z:
            continue
        q = (np.array([x, y, c[2]]) - c) @ R                 # the axis at the housing's middle, in its own frame
        if rnd:
            gap = math.hypot(q[0], q[1]) - half[0] - r
        else:
            gap = math.hypot(max(abs(q[0]) - half[0], 0.0), max(abs(q[1]) - half[1], 0.0)) - r
        if gap < 0:
            out.append({'uid': s.uid, 'tag': s.tag, 'model': f'{m.vendor} {m.name}'.strip(), 'gap_m': round(gap, 4)})
    return out


def heights_of(st: Mast360Settings, pl: dict, rec_h) -> list:
    below = pl['body_mm'][1] / 1000.0 - pl['body_above_m']
    hs = set(round(h, 4) for h in st.heights_m)
    if st.include_current and pl.get('current_h_m') is not None:
        hs.add(round(pl['current_h_m'], 4))
    if rec_h is not None:
        hs.add(round(rec_h, 4))
    return sorted(h for h in hs if h >= below + MIN_TUBE_M - 1e-9)[:MAX_HEIGHTS + 2]


def recommend_h(st: Mast360Settings, pl: dict) -> dict:
    """The highest h to the centimetre under the clearance limit (less the margin, when clearance matters) whose
    first bending mode stays at or above the minimum; None with the reason when none can."""
    geo = {'body_h': pl['body_mm'][1] / 1000.0, 'above': pl['body_above_m'], 'od_mm': pl['tube_od_mm']}
    below = geo['body_h'] - geo['above']
    h_min = below + MIN_TUBE_M
    caps = []
    if st.clearance_matters:
        h_clear = st.clearance_m - st.clearance_margin_m - pl['base_z_m'] - pl['body_above_m']
        caps.append(('clearance', h_clear))
    h_mode = highest_for_mode(st, geo)
    caps.append(('stiffness', h_mode))
    cap_by, cap = min(caps, key=lambda t: t[1])
    if not math.isfinite(cap):
        cap_by, cap = 'none', max(st.heights_m or (DEFAULT_H_M,))
    h = math.floor(cap * 100 + 1e-6) / 100
    if h < h_min - 1e-9:
        return {'h_m': None, 'limited_by': cap_by, 'h_min_m': _r(h_min), 'caps': {k: _r(v) for k, v in caps},
                'why': (f'no mast height works: the {cap_by} allows at most h {cap:.3f} m, and the body needs h of at '
                        f'least {h_min:.3f} m (its {below:.3f} m below the lenses and {MIN_TUBE_M:g} m of tube)')}
    return {'h_m': h, 'limited_by': cap_by, 'h_min_m': _r(h_min), 'caps': {k: _r(v) for k, v in caps}}


# =========================================================================== the run
def run(project, engine=None, settings: Mast360Settings | None = None, variant=None, progress=None, cancel=None,
        use_cache=True) -> Mast360Result | None:
    """The study for a variant (default the active one), on a copy: the project is not changed. None when
    cancelled or when the project has no vehicle body. Cached on cache_key."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    stop = cancel or (lambda: False)
    key = safe_key(cache_key, project, st, v, what='mast360')
    if not use_cache:
        _CACHE.pop(key)
    return _CACHE.get_or_compute(key, lambda: _run(project, st, v, progress, stop))


def _run(project, st: Mast360Settings, v, progress, stop) -> Mast360Result | None:
    from .analysis import Engine
    t0 = time.perf_counter()

    def prog(f, text=''):
        if progress is not None:
            try:
                progress(min(max(float(f), 0.0), 1.0), text)
            except TypeError:
                progress(min(max(float(f), 0.0), 1.0))
    if getattr(project.vehicle, 'mesh', None) is None or project.vehicle.mesh.n_tris == 0:
        return None
    q = project.snapshot()
    vq = q.variant_by_uid(v.uid) or q.variant
    q.active_uid = vq.uid
    pl = placement_of(q, vq, st)
    rec = recommend_h(st, pl)
    hs = heights_of(st, pl, rec['h_m'])
    eng = Engine()                       # its own: the window's engine keeps its geometry and cube maps
    rows, maps = [], {}
    grid = body_box = None
    notes = []
    dropped = [h for h in st.heights_m if round(h, 4) not in hs]
    if dropped:
        notes.append('Left out (no room for the mast under the body): h ' + ', '.join(f'{h:g}' for h in dropped)
                     + ' m.')
    for i, h in enumerate(hs):
        if stop():
            return None
        prog(i / max(len(hs), 1), f'h {h:g} m')
        try:
            unit = add_360_mast(q, vq, pl['x_m'], pl['y_m'], pl['base_z_m'], h, yaw=pl['yaw_deg'],
                                sep_m=pl['sep_m'], tube_od_mm=pl['tube_od_mm'], body_above_m=pl['body_above_m'],
                                body_mm=pl['body_mm'], uids=('mast360a', 'mast360b', 'mast360t', 'mast360c'))
        except ValueError as e:
            notes.append(f'h {h:g} m: {e}')
            continue
        row, hidden, grid, vg = _one_height(q, vq, unit, eng, st, pl, h, stop)
        if row is None:
            return None
        if body_box is None and vg is not None:
            lo, hi = vg.bbox
            body_box = (float(lo[0]), float(hi[0]), float(max(abs(lo[1]), abs(hi[1]))))
        rows.append(row)
        maps[f'{h:g}'] = hidden
    if not rows:
        return None
    # the mast standing in a sensor (the default place, over the cameras' centre, is where a roof lidar sits too)
    pl['clashes'] = clashes(q, vq, pl, pl['base_z_m'] + max(r['h_m'] for r in rows))
    if pl['clashes'] and pl.get('current_h_m') is None:
        notes.append(f'Placed here, at ({pl["x_m"]:.2f}, {pl["y_m"]:.2f}), the mast would run through '
                     + ', '.join(f'{c["tag"]} ({c["model"]})' for c in pl['clashes'])
                     + ': set Mast at x / y first, or move the sensor.')
    prog(1.0, 'done')
    res = Mast360Result(st, v.name, v.uid, pl, rows, maps, grid, body_box, rec, notes=notes)
    res.recommendation = _reasons(res)
    res.findings = _findings(res)
    res.seconds = time.perf_counter() - t0
    res.finished_at = time.time()
    return res


def _one_height(q, vq, unit, eng, st, pl, h, stop):
    from . import rig as RG
    from .analysis import eval_points
    from .lens import resolve
    from .mathutil import BODY_TO_OPTICAL, rot_zyx
    vg = eng.vehicle_geom(q, vq)
    if vg is None:
        return None, None, None, None
    lenses = [unit.a, unit.b]
    intr = {c.uid: resolve(q.module_for(c), q.lens_for(c)) for c in lenses}
    cubes = {c.uid: eng.cube(c.pos(), vg) for c in lenses}
    W2O = {c.uid: BODY_TO_OPTICAL @ rot_zyx(c.yaw, c.pitch, c.roll).T for c in lenses}
    lens_z = unit.lens_z
    # ---- per azimuth: scan down from the horizon
    azs = np.arange(-180.0, 180.0 - 1e-9, st.az_step_deg)
    els = -np.arange(0.0, 90.0 + 1e-9, st.el_step_deg)
    A, E = len(azs), len(els)
    D = _dirs(np.repeat(azs, E), np.tile(els, A))                         # (A·E, 3), az-major
    seen_by = []
    for c in lenses:
        _, _, _, inf = intr[c.uid].project_dirs(D @ W2O[c.uid].T)
        dep, _ = cubes[c.uid].lookup(D)
        seen_by.append((inf & ~(dep < 200.0)).reshape(A, E))
    ok = seen_by[0] | seen_by[1]
    first_bad = np.where(ok.all(1), E, np.argmin(ok, axis=1))
    rig_parts = [r for r in q.rig if r.visible]
    mesh = q.vehicle.mesh
    prof = []
    for ia, az in enumerate(azs):
        k = int(first_bad[ia])
        el = 0.0 if k == 0 else float(els[k - 1]) if k < E else -90.0
        ground = lens_z / math.tan(math.radians(-el)) if el < 0 else math.inf
        prof.append({'az_deg': _r(_wrap(az), 2), 'el_deg': _r(el, 2), 'ground_m': _r(ground, 3),
                     '_k': k, '_az': float(az)})
    # what stops each azimuth's view one step further down
    for p in prof:
        k = p.pop('_k')
        az = p.pop('_az')
        if k >= E:
            p['blocker'], p['lens'] = 'nothing (the ground straight down is seen)', ''
            continue
        d = _dirs(az, float(els[k]))
        prev = [c for j, c in enumerate(lenses) if k > 0 and seen_by[j][int(np.searchsorted(azs, az)), k - 1]]
        c = prev[0] if prev else lenses[0]
        p['lens'] = c.tag
        _, _, _, inf = intr[c.uid].project_dirs((d @ W2O[c.uid].T)[None])
        if not bool(inf[0]):
            p['blocker'] = f'the edge of lens {c.tag[-1]}\'s image circle'
            continue
        dep, _, hid = cubes[c.uid].lookup_ids(d[None])
        if int(hid[0]) >= 0 and cubes[c.uid].housings:
            p['blocker'] = cubes[c.uid].housings[int(hid[0])].label
            continue
        t = float(dep[0])
        if not math.isfinite(t):
            p['blocker'] = 'nothing in the cube map (a gap in it)'
            continue
        P = c.pos() + d * t
        j = RG.contains(rig_parts, P + d * 0.01)
        if j >= 0:
            p['blocker'] = f'rig part {rig_parts[j].name}'
            p['hit'] = [_r(x, 3) for x in P]
            continue
        p['_ray'] = (c.pos(), d, P)
    pend = [p for p in prof if '_ray' in p]
    if pend and mesh is not None:
        O = np.array([p['_ray'][0] for p in pend])
        Dd = np.array([p['_ray'][1] for p in pend])
        tt, ff = mesh.raycast(O, Dd)
        for p, o, dd, t, f in zip(pend, O, Dd, tt, ff):
            _, _, P = p.pop('_ray')
            name = mesh.parts[int(mesh.face_part[f])].name if f >= 0 else 'body'
            Q = o + dd * t if f >= 0 else P             # the body's own surface; else the cube map's (one texel)
            part = 'the body' if name.lower() in ('body', '') else f'the body\'s {name.lower()}'
            p['blocker'] = f'{part} at x {_m(Q[0])}, y {_m(Q[1])}, z {_m(Q[2])}'
            p['hit'] = [_r(x, 3) for x in Q]
    for p in prof:
        p.pop('_ray', None)
    if stop():
        return None, None, None, None
    # ---- hidden ground
    R, cell = st.radius_m, st.cell_m
    g = np.arange(-R, R + 1e-9, cell)
    mx, my = unit.x, unit.y
    GX, GY = np.meshgrid(mx + g, my + g)
    P = np.stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)], -1)
    vis = np.zeros(len(P), bool)
    for c in lenses:
        vv, *_ = eval_points(P, c, intr[c.uid], cubes[c.uid])
        vis |= vv
    hidden = (~vis).reshape(GX.shape)
    grid = {'x0': float(mx + g[0] - cell / 2), 'y0': float(my + g[0] - cell / 2), 'cell': float(cell),
            'nx': int(len(g)), 'ny': int(len(g)), 'z': 0.0}
    area = float(hidden.sum() * cell * cell)
    finite = [p['ground_m'] for p in prof if p['ground_m'] is not None]
    out_to = max(finite) if finite else None
    worst = max(prof, key=lambda p: (p['ground_m'] if p['ground_m'] is not None else math.inf))   # farthest out
    principal = {}
    for a in PRINCIPAL:
        p = min(prof, key=lambda r: abs(_wrap(r['az_deg'] - a)))
        principal[str(a)] = dict(p, word=AZ_WORD[a])
    # ---- the rig cameras
    cams = _rig_cameras(q, vq, unit, eng, vg, stop)
    if cams is None:
        return None, None, None, None
    # ---- stiffness, clearance, GNSS
    above = unit.body_above
    below = unit.body.height - above
    bend = bending(h - below, pl['tube_od_mm'], st.tube_wall_mm, st.tube_modulus_gpa, st.tube_density_kg_m3,
                   st.camera_mass_kg)
    top = lens_z + above
    gn = _gnss(q, vq, unit, vg, st)
    row = {
        'h_m': _r(h), 'lens_z_m': _r(lens_z), 'top_z_m': _r(top),
        'clearance': {'limit_m': st.clearance_m, 'margin_m': st.clearance_margin_m, 'spare_m': _r(st.clearance_m - top),
                      'over': bool(top > st.clearance_m + 1e-9),
                      'within_margin': bool(top <= st.clearance_m - st.clearance_margin_m + 1e-9),
                      'how': (f'top = lens z {lens_z:.3f} + body above the lens {above:.3f} m '
                              f'({pl["source"]["body_above_m"]})')},
        'tube_length_m': _r(h - below),
        'principal': principal, 'profile': prof,
        'worst': {k: worst[k] for k in ('az_deg', 'el_deg', 'ground_m', 'blocker')},
        'hidden_area_m2': _r(area, 3), 'out_to_m': _r(out_to, 3),
        'hidden_how': (f'ground cells of {cell:g} m within {R:g} m of the mast (a square, the ground under the car '
                       'included) that neither lens sees; out to: the farthest ground distance of the per-azimuth '
                       'limit'),
        'rig_cameras': cams,
        'rig_cameras_seeing': [c['tag'] for c in cams if c['sees']],
        'bending': {k: (_r(v, 4) if isinstance(v, float) else v) for k, v in bend.items()},
        'gnss': gn,
    }
    return row, hidden, grid, vg


def _unit_solids(unit):
    """The mast and body as core.housings solids (for exact ray tests)."""
    from . import housings as HS
    from .mathutil import rot_zyx
    out = []
    m, b = unit.mast, unit.body
    if m is not None:
        out.append(HS._mk('rig', m.uid, '360', m.name, 'rig', (m.x, m.y, m.z),                  # noqa: SLF001
                          (m.radius, m.radius, m.height / 2), np.eye(3), True, (m.x, m.y, m.z)))
    if b is not None:
        out.append(HS._mk('rig', b.uid, '360', b.name, 'rig', (b.x, b.y, b.z),                  # noqa: SLF001
                          (b.length / 2, b.width / 2, b.height / 2), rot_zyx(b.yaw, 0.0, 0.0), False,
                          (b.x, b.y, b.z)))
    return out


def _surface_points(unit) -> np.ndarray:
    m, b = unit.mast, unit.body
    pts = []
    if m is not None:
        a = np.radians(np.arange(0.0, 360.0, 10.0))
        for zz in np.linspace(m.z - m.height / 2, m.z + m.height / 2, 40):
            pts += [(m.x + m.radius * math.cos(t), m.y + m.radius * math.sin(t), zz) for t in a]
    if b is not None:
        from .mathutil import rot_zyx
        R = rot_zyx(b.yaw, 0.0, 0.0)
        hx, hy, hz = b.length / 2, b.width / 2, b.height / 2
        u = np.linspace(-1, 1, 7)
        loc = []
        for s in (-1, 1):
            loc += [(s * hx, hy * p, hz * r) for p in u for r in np.linspace(-1, 1, 15)]
            loc += [(hx * p, s * hy, hz * r) for p in u for r in np.linspace(-1, 1, 15)]
            loc += [(hx * p, hy * r, s * hz) for p in u for r in u]
        pts += [tuple(np.array([b.x, b.y, b.z]) + R @ np.array(p)) for p in loc]
    return np.array(pts, float).reshape(-1, 3)


def _rig_cameras(q, vq, unit, eng, vg, stop) -> list | None:
    """Every other visible camera: the mast and body points in its field and seen, and its image share."""
    from . import housings as HS
    from .analysis import eval_points
    from .lens import resolve
    from .mathutil import BODY_TO_OPTICAL, rot_zyx
    mine = {unit.a.uid, unit.b.uid}
    pts = _surface_points(unit)
    solids = _unit_solids(unit)
    out = []
    for c in vq.cameras:
        if c.uid in mine or not c.visible:
            continue
        if stop():
            return None
        intr = resolve(q.module_for(c), q.lens_for(c))
        cube = eng.cube(c.pos(), vg)
        vis, *_ = eval_points(pts, c, intr, cube)
        Rc = rot_zyx(c.yaw, c.pitch, c.roll)
        W2O = BODY_TO_OPTICAL @ Rc.T
        _, _, _, inf = intr.project_dirs((pts - c.pos()) @ W2O.T)
        # pixel rays against the mast and the body
        gw = GRID_W
        gh = max(8, int(round(GRID_W * intr.height / max(intr.width, 1))))
        U, V = np.meshgrid((np.arange(gw) + 0.5) / gw * intr.width, (np.arange(gh) + 0.5) / gh * intr.height)
        d_opt, th = intr.unproject(U.ravel(), V.ravel())
        valid = np.isfinite(th) & (th <= intr.max_theta) & np.isfinite(d_opt).all(axis=1)
        dw = d_opt @ (BODY_TO_OPTICAL @ Rc.T)
        dw /= np.maximum(np.linalg.norm(dw, axis=1, keepdims=True), 1e-12)
        best = np.full(len(dw), np.inf)
        for s in solids:
            t = HS.ray(c.pos().astype(float), dw, s)
            best = np.minimum(best, t)
        hit = valid & np.isfinite(best)
        if hit.any():
            dep, _ = cube.lookup(dw[hit])
            tol = 0.02 + 0.01 * best[hit]
            clear = dep > best[hit] - tol
            idx = np.flatnonzero(hit)
            hit[idx[~clear]] = False
        npx = int(valid.sum())
        share = float(hit.sum()) / max(npx, 1)
        out.append({'uid': c.uid, 'tag': c.tag, 'name': c.name, 'lens': q.lens_for(c).name,
                    'points': int(len(pts)), 'in_field_points': int(inf.sum()), 'visible_points': int(vis.sum()),
                    'image_share': _r(share, 5), 'sees': bool(share > 0 or vis.any()),
                    'how': (f'{len(pts)} points on the mast and the body projected into the lens (in its field, and '
                            f'seen: nothing nearer in the cube map); its image sampled on {gw} × {gh} pixels and '
                            'each ray traced to the mast and the body')})
    return out


def _gnss(q, vq, unit, vg, st) -> list:
    from . import gnss as GN
    ants = [s for s in vq.sensors if s.kind == 'gnss' and s.visible]
    out = []
    if not ants:
        return out
    gst = GN.GnssSettings.from_dict({**(getattr(q.analysis, 'gnss', None) or {}), 'mask_override': True,
                                     'mask_deg': st.gnss_mask_deg})
    keys = {f'rig:{unit.mast.uid}', f'rig:{unit.body.uid}', f'camera:{unit.a.uid}', f'camera:{unit.b.uid}'}
    for s in ants:
        sv = GN.sky_view(q, vg, s, gst, vq)
        mine = [b for b in sv.blockers if b['key'] in keys]
        share = float(sum(b['share'] for b in mine))
        out.append({'tag': s.tag, 'uid': s.uid, 'distance_m': _r(math.hypot(s.x - unit.x, s.y - unit.y), 3),
                    'distance_3d_m': _r(float(np.linalg.norm(s.pos() - np.array([unit.x, unit.y, unit.lens_z]))), 3),
                    'top_above_antenna_m': _r(unit.top_z - s.z, 3), 'mask_deg': st.gnss_mask_deg,
                    'sky_blocked_by_mast': _r(share, 5),
                    'max_el_deg': _r(max((b['max_el'] for b in mine), default=0.0), 1),
                    'sky_visible': _r(sv.visible, 4),
                    'how': ('core.gnss sky view from the antenna\'s phase centre with the mast in place: the share of '
                            f'the sky above {st.gnss_mask_deg:g}° (solid-angle weighted) whose rays meet the mast, '
                            'the camera body or the two lenses\' housings first')})
    return out


# =========================================================================== recommendation and findings
def _reasons(res: Mast360Result) -> dict:
    st, rec = res.settings, dict(res.recommendation)
    h = rec.get('h_m')
    rows = sorted(res.heights, key=lambda r: r['h_m'])
    why = []
    if h is None:
        rec['reasons'] = [rec.get('why', 'no mast height works')]
        return rec
    r = res.at(h)
    if st.clearance_matters:
        why.append(f'Clearance: the top is at {r["top_z_m"]:.3f} m, {st.clearance_m - r["top_z_m"]:.3f} m under the '
                   f'{st.clearance_m:g} m limit (a {st.clearance_margin_m:g} m margin kept); the next centimetre up '
                   'would not keep it.' if rec['limited_by'] == 'clearance' else
                   f'Clearance: the top is at {r["top_z_m"]:.3f} m, under the {st.clearance_m:g} m limit.')
    else:
        why.append(f'Clearance does not matter (a setting): the top is at {r["top_z_m"]:.3f} m.')
    b = r['bending']
    why.append(f'Stiffness: first bending mode {b["first_mode_hz"]:.0f} Hz, {b["deflection_1g_mm"]:.2f} mm at the top '
               f'under 1 g ({st.min_mode_hz:g} Hz is the least allowed'
               + ('; it sets this height).' if rec['limited_by'] == 'stiffness' else ').'))
    lo, hi = rows[0], rows[-1]
    if hi['h_m'] > h + 1e-9:
        dh = {a: (hi['principal'][a]['ground_m'] or 0) - (r['principal'][a]['ground_m'] or 0) for a in ('0', '180')}
        why.append(f'Hidden ground: {r["hidden_area_m2"]:.1f} m² (out to {dist_text(r["out_to_m"])}); going up to '
                   f'h {hi["h_m"]:g} m would leave {hi["hidden_area_m2"]:.1f} m² and bring the limit ahead '
                   f'{-dh["0"]:.2f} m and behind {-dh["180"]:.2f} m nearer, '
                   f'with a top at {hi["top_z_m"]:.3f} m and a {hi["bending"]["first_mode_hz"]:.0f} Hz mast.')
    if lo['h_m'] < h - 1e-9:
        why.append(f'Against h {lo["h_m"]:g} m: {lo["hidden_area_m2"] - r["hidden_area_m2"]:.1f} m² less ground '
                   'hidden.')
    seeing = r['rig_cameras_seeing']
    why.append('Visibility: no rig camera sees the mast or the camera body.' if not seeing else
               f'Visibility: {", ".join(seeing)} see the mast or the camera body (see the table).')
    for g in r['gnss']:
        why.append(f'GNSS {g["tag"]}: {g["distance_m"]:.2f} m from the mast; the mast blocks '
                   f'{100 * g["sky_blocked_by_mast"]:.1f} % of its sky above {g["mask_deg"]:g}°.')
    rec['reasons'] = why
    rec['top_z_m'] = r['top_z_m']
    rec['lens_z_m'] = r['lens_z_m']
    return rec


def _f(out, sev, kind, message, uids=(), where=None, camera=''):
    out.append({'severity': sev, 'kind': kind, 'message': message, 'camera': camera, 'uids': list(uids),
                'where': where})


def _findings(res: Mast360Result) -> list:
    """About the unit as it stands (its current height); none when the variant has no unit yet."""
    st, pl = res.settings, res.placement
    cur = pl.get('current_h_m')
    out = []
    if cur is None:
        return out
    r = res.at(cur)
    u = pl.get('unit') or {}
    where = (pl['x_m'], pl['y_m'])
    for c in pl.get('clashes') or []:
        _f(out, 'serious', 'clash', f'The 360 mast at ({where[0]:.2f}, {where[1]:.2f}) runs through {c["tag"]} '
           f'({c["model"]}): move the mast or the sensor.', [c['uid']], where, c['tag'])
    if r is None:
        return out
    if r['clearance']['over']:
        _f(out, 'serious', 'clearance', f'The 360 camera\'s top is at {r["top_z_m"]:.3f} m, over the '
           f'{st.clearance_m:g} m clearance limit by {r["top_z_m"] - st.clearance_m:.3f} m.', where=where,
           camera=' '.join(u.get('tags') or []))
    for c in r['rig_cameras']:
        if c['sees']:
            _f(out, 'warning', 'in_view', f'{c["tag"]} sees the 360 mast or camera body ({100 * c["image_share"]:.2f} '
               '% of its image).', [c['uid']], where, c['tag'])
    b = r['bending']
    if st.min_mode_hz > 0 and b['first_mode_hz'] < st.min_mode_hz:
        _f(out, 'warning', 'stiffness', f'The 360 mast\'s first bending mode is {b["first_mode_hz"]:.0f} Hz, under '
           f'{st.min_mode_hz:g} Hz: road and body vibration will shake the camera. Use a shorter or stiffer tube.',
           where=where)
    for g in r['gnss']:
        if g['sky_blocked_by_mast'] > 0.01:
            _f(out, 'warning', 'gnss', f'The 360 mast blocks {100 * g["sky_blocked_by_mast"]:.1f} % of GNSS antenna '
               f'{g["tag"]}\'s sky above {g["mask_deg"]:g}° ({g["distance_m"]:.2f} m away).', [g['uid']], where,
               g['tag'])
    return out


def issues(project, vg=None) -> list:
    """For the Issues list, from the cached result only."""
    from .rules import Issue
    if find_unit(project) is None:
        return []
    res = cached(project, None, project.variant)
    if res is None:
        return []
    return [Issue(f['severity'], f['message'], f.get('camera') or '360 mast', list(f.get('uids') or []), 'mast360',
                  tuple(f['where']) if f.get('where') else None) for f in res.findings]


# =========================================================================== documents
def _text(res: Mast360Result) -> str:
    rec = res.recommendation
    if rec.get('h_m') is None:
        return rec.get('why', 'No mast height works.')
    r = res.at(rec['h_m'])
    return (f'Recommended h {rec["h_m"]:g} m (lens z {r["lens_z_m"]:.3f} m, top {r["top_z_m"]:.3f} m, set by the '
            f'{rec["limited_by"]}): {r["hidden_area_m2"]:.1f} m² of ground hidden within {res.settings.radius_m:g} m '
            f'(out to {dist_text(r["out_to_m"])}), first bending mode {r["bending"]["first_mode_hz"]:.0f} Hz.')


def _height_summary(r: dict) -> dict:
    return {'h_m': r['h_m'], 'lens_z_m': r['lens_z_m'], 'top_z_m': r['top_z_m'],
            'over_clearance': r['clearance']['over'], 'spare_m': r['clearance']['spare_m'],
            'limits': {p['word']: {'az_deg': p['az_deg'], 'el_deg': p['el_deg'], 'ground_m': p['ground_m'],
                                   'blocker': p['blocker']} for p in r['principal'].values()},
            'hidden_area_m2': r['hidden_area_m2'], 'out_to_m': r['out_to_m'],
            'rig_cameras_seeing': r['rig_cameras_seeing'],
            'rig_cameras': {c['tag']: {'in_field_points': c['in_field_points'], 'visible_points': c['visible_points'],
                                       'image_share': c['image_share']} for c in r['rig_cameras']},
            'first_mode_hz': r['bending']['first_mode_hz'], 'deflection_1g_mm': r['bending']['deflection_1g_mm'],
            'gnss': [{k: g[k] for k in ('tag', 'distance_m', 'sky_blocked_by_mast', 'max_el_deg')} for g in r['gnss']]}


def summary(res: Mast360Result) -> dict:
    """The compact result for the assistant and the batch's printout."""
    return {'schema': SCHEMA, 'variant': res.variant, 'text': _text(res),
            'placement': {k: v for k, v in res.placement.items() if k != 'unit'},
            'unit': res.placement.get('unit'),
            'recommendation': {k: v for k, v in res.recommendation.items()},
            'heights': [_height_summary(r) for r in res.heights],
            'findings': [{k: (list(v) if isinstance(v, tuple) else v) for k, v in f.items() if k != 'uids'}
                         for f in res.findings],
            'assumed': list(ASSUMPTIONS), 'limits': LIMITS_TEXT, 'notes': list(res.notes),
            'meaning': ('h: the lens centres above the mount surface (base_z). limits: per direction about the '
                        'mast, the lowest elevation either lens sees before something blocks the view, the ground '
                        'distance from the mast where that ray lands, and what blocks it. hidden_area_m2: ground '
                        'within the map\'s radius neither lens sees, the ground under the car included.'),
            'seconds': _r(res.seconds, 2)}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    if isinstance(o, (float, np.floating)):
        return _r(o, 6)
    return o


def to_doc(res: Mast360Result, project=None) -> dict:
    return _clean({
        'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': res.variant, 'frame': FRAME,
        'units': {'position': 'm (vehicle frame)', 'angle': 'deg (azimuth counter-clockwise from +x about the mast; '
                  'elevation above the horizontal)', 'area': 'm²', 'frequency': 'Hz', 'deflection': 'mm'},
        'settings': res.settings.to_dict(), 'text': _text(res),
        'method': __doc__.split('Frame: the vehicle')[0].strip(),
        'assumptions': list(ASSUMPTIONS), 'limits': LIMITS_TEXT, 'tube_material': TUBE_SOURCE,
        'placement': res.placement, 'recommendation': res.recommendation, 'grid': res.grid,
        'heights': res.heights, 'findings': res.findings, 'notes': list(res.notes), 'seconds': _r(res.seconds, 2)})


def profile_csv(res: Mast360Result) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['h_m', 'az_deg', 'el_deg', 'ground_m', 'lens', 'blocker'])
    for r in res.heights:
        for p in r['profile']:
            w.writerow([r['h_m'], p['az_deg'], p['el_deg'], p['ground_m'] if p['ground_m'] is not None else '',
                        p['lens'], p['blocker']])
    return buf.getvalue()


def maps_png(res: Mast360Result, panel=360) -> bytes:
    """The hidden ground per height side by side, in plan view (forward up, left to the left): hidden red, the
    car's box, the mast, rings every metre."""
    import cv2
    from .pngtext import put_text
    g = res.grid
    panels = []
    for r in res.heights:
        m = res.maps.get(f'{r["h_m"]:g}')
        if m is None:
            continue
        img = np.full(m.shape + (3,), 255, np.uint8)
        img[m] = (70, 70, 225)                                     # BGR: red
        plan = np.ascontiguousarray(img.transpose(1, 0, 2)[::-1, ::-1])
        plan = cv2.resize(plan, (panel, panel), interpolation=cv2.INTER_NEAREST)
        k = panel / (g['nx'] * g['cell'])

        def px(x, y):                                              # vehicle (x, y) -> pixel of the plan
            return (int(round((g['y0'] + g['ny'] * g['cell'] - y) * k)),
                    int(round((g['x0'] + g['nx'] * g['cell'] - x) * k)))
        mx, my = res.placement['x_m'], res.placement['y_m']
        for rad in range(1, int(res.settings.radius_m) + 1):
            cv2.circle(plan, px(mx, my), int(rad * k), (190, 190, 190), 1, cv2.LINE_AA)
        if res.body_box is not None:
            x0, x1, hw = res.body_box
            cv2.rectangle(plan, px(x1, hw), px(x0, -hw), (40, 40, 40), 1)
        cv2.circle(plan, px(mx, my), 3, (200, 120, 30), -1, cv2.LINE_AA)
        out = np.full((panel + 52, panel, 3), 255, np.uint8)
        out[:panel] = plan
        put_text(out, f'h {r["h_m"]:g} m, top {r["top_z_m"]:.3f} m', (6, panel + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                 (30, 30, 30), 1, cv2.LINE_AA)
        put_text(out, f'hidden {r["hidden_area_m2"]:.1f} m2, out to {dist_text(r["out_to_m"])}', (6, panel + 40),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        panels.append(out)
    if not panels:
        panels = [np.full((80, 360, 3), 255, np.uint8)]
    gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = np.hstack([row, gap, p])
    foot = np.full((40, row.shape[1], 3), 255, np.uint8)
    put_text(foot, f'{res.variant}: ground hidden from both 360 lenses (red), {res.settings.radius_m:g} m round the '
             'mast, rings every metre', (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    return cv2.imencode('.png', np.vstack([row, foot]))[1].tobytes()


FILE_NAMES = ('mast360.json', 'mast360_profile.csv', 'mast360_hidden_ground.png')


def export_names(project, variant=None) -> list:
    """The files an export writes ([] without a vehicle body)."""
    if getattr(project.vehicle, 'mesh', None) is None:
        return []
    from . import mast_bracket as MB
    return list(FILE_NAMES) + MB.file_names(settings_of(project))


def files(res: Mast360Result, project=None, parts=True) -> list:
    out = [(FILE_NAMES[0], json.dumps(to_doc(res, project), indent=1, ensure_ascii=False).encode('utf-8')),
           (FILE_NAMES[1], profile_csv(res).encode('utf-8')), (FILE_NAMES[2], maps_png(res))]
    if parts:
        from . import mast_bracket as MB
        out += MB.files(MB.build_for(res, settings_of(project) if project is not None else None))
    return out


def export(res: Mast360Result, project, out_dir, parts=True) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, data in files(res, project, parts):
        p = os.path.join(out_dir, name)
        with open(p, 'wb') as fh:
            fh.write(data)
        paths.append(p)
    return paths


def export_preview(files_) -> str:
    doc = json.loads(files_[0][1])
    lines = [doc.get('text', '')]
    for r in doc.get('heights') or []:
        lines.append(f'h {r["h_m"]:g} m: top {r["top_z_m"]:.3f} m, hidden {r["hidden_area_m2"]:.1f} m², out to '
                     f'{dist_text(r["out_to_m"])}, mode {r["bending"]["first_mode_hz"]:.0f} Hz')
    lines += [f'{f["severity"]}: {f["message"]}' for f in doc.get('findings') or []]
    return '\n'.join(lines)


# =========================================================================== batch (vantage/batch18.py)
def batch(project, eng, args, helpers) -> int:
    """--mast360 [OUT.json|DIR]. 3: the unit's top is over the clearance limit or a rig camera sees the mast; 2: no
    vehicle body."""
    import sys
    from ..batch18 import write
    d = settings_of(project).to_dict()
    hs = getattr(args, 'mast360_heights', None)
    if hs:
        d['heights_m'] = hs
    for k, a in (('clearance_m', getattr(args, 'mast360_clearance', None)),):
        if a is not None:
            d[k] = a
    at = getattr(args, 'mast360_at', None)
    if at:
        try:
            x, y, z = (float(t) for t in str(at).split(','))
        except ValueError:
            print('--mast360-at: X,Y,BASE_Z in metres', file=sys.stderr)
            return 2
        d.update(x_m=x, y_m=y, base_z_m=z)
    res = run(project, eng, settings=Mast360Settings.from_dict(d), progress=helpers['progress']('360 mast'))
    print('', file=sys.stderr)
    if res is None:
        print('360 mast: the project has no vehicle body', file=sys.stderr)
        return 2
    write(lambda: to_doc(res, project), args.mast360, helpers, '--mast360', lambda dst: export(res, project, dst))
    print(f'360 mast: {_text(res)}', file=sys.stderr)
    for r in res.heights:
        lim = ', '.join(f'{p["word"]} {p["el_deg"]:.1f}°/{dist_text(p["ground_m"])}' for p in
                        (r['principal'][a] for a in ('0', '90', '180')))
        print(f'  h {r["h_m"]:<5g} top {r["top_z_m"]:.3f} m{" (over)" if r["clearance"]["over"] else ""} · {lim} · '
              f'hidden {r["hidden_area_m2"]:.1f} m² out to {dist_text(r["out_to_m"])} · '
              f'{r["bending"]["first_mode_hz"]:.0f} Hz · seen by {", ".join(r["rig_cameras_seeing"]) or "no camera"}',
              file=sys.stderr)
    for f in res.findings:
        print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    return 3 if any(f['kind'] in ('clearance', 'in_view') for f in res.findings) else 0


# =========================================================================== the assistant's tool (r18_tools)
def tool(tc, heights=None, clearance_m=None, variant=None, cancel=None, **_):
    """get_mast360: the study on the assistant's snapshot (a few seconds); nothing changes. variant: a Variant (the
    assistant's tool resolves the name), None for the active one."""
    v = _variant_of(tc.project, variant)
    d = settings_of(tc.project).to_dict()
    if heights is not None:
        d['heights_m'] = heights if isinstance(heights, (list, str)) else [heights]
    if clearance_m is not None:
        d['clearance_m'] = clearance_m
    res = run(tc.project, tc.engine, settings=Mast360Settings.from_dict(d), variant=v, cancel=cancel)
    if res is None:
        return {'error': 'cancelled, or the project has no vehicle body'}
    out = summary(res)
    if find_unit(tc.project, v) is None:
        out['note'] = ('No 360 camera on this variant yet: studied at the settings\' place (else over the rig '
                       'centre). The 360 mast page adds it.')
    return out
