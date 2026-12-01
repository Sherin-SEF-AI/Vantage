"""Printable parts for the 360 camera's mast (core.mast360): a split clamp that holds the mast on a rig frame member,
and a top adapter that carries the camera on a 1/4"-20 bolt and keys it to lens A's heading.

Parts (millimetres, each in its own print frame, z up; the STLs print as they lie):

- Base clamp, two pieces round the frame member (a round tube or a square tube of frame_od_mm; its direction in the
  vehicle is frame_axis_deg): the saddle over the member carries a vertical socket for the mast (bore = the mast
  tube's outer diameter + clearance, socket_depth_mm deep), the cap goes under it, and two bolts through ears on
  either side close them (a hex pocket on the saddle's ears holds each nut, the bolt goes in from below). A cross
  pin hole (pin_d_mm) through the socket keys the mast's turn: drill the tube through on the same line. The rig
  frame's tube size is not known to Vantage: until the settings give it the clamp is not made, and the parts file
  says so.
- Top adapter: a sleeve that slips over the mast's top end (a cross pin hole on the line across lens A's heading,
  as at the base), and a plate with a pocket the shape of the camera body's underside (its thickness along lens A's
  heading, its width across), so the camera cannot turn on its 1/4"-20 bolt. The bolt goes up through the plate
  from a hex pocket on its underside that holds the bolt head (put the bolt in before the sleeve goes on the tube);
  a V notch on the plate's rim marks lens A's side.

Solids are core.meshing's signed distance functions, meshed into closed, consistently wound triangle meshes (each
checked with meshing.check) and written as binary STL with meshing.stl_bytes, as core.brackets does. Figures:
bolts and nuts from core.brackets.SCREWS / NUTS (ISO 4762, ISO 4032); the 1/4"-20 hex head 7/16 in across flats and
5/32 in high (ASME B18.2.1, nominal); the material's density from core.brackets.MATERIALS (typical printed-part
figures); the camera body's underside from the unit's body part (the proxy's assumed 46 × 24 mm unless edited).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from . import meshing as M

SCHEMA = 'vantage.mast360_parts/1'
CLEAR_MM = 0.25                         # radial clearance of a bore over a tube (a slip fit on a printed part)
SPLIT_GAP_MM = 1.0                      # between the clamp's saddle and cap: the bolts close it on the frame
HEX_14_20 = (11.11, 3.97)               # 1/4"-20 hex head: across flats, height, mm (ASME B18.2.1, 7/16 in, 5/32 in)
UNC_14_D = 6.35                         # 1/4"-20 nominal diameter, mm
POCKET_MM = 2.0                         # depth of the camera body's pocket on the top plate
PLATE_MM = 8.0                          # the top plate under the pocket
SLEEVE_MM = 25.0                        # how far the top adapter's sleeve goes down the tube
RES_MM = 0.5                            # mesher step
FILE_NAMES = ('mast360_parts.json', 'mast360_top_adapter.stl', 'mast360_base_saddle.stl', 'mast360_base_cap.stl')


@dataclass
class PartsSpec:
    tube_od_mm: float = 25.0
    tube_wall_mm: float = 2.0
    frame_od_mm: float = 0.0            # 0: not known
    frame_shape: str = 'round'
    frame_axis_deg: float = 90.0
    yaw_deg: float = 0.0                # lens A's heading (the parts' +x)
    body_w_mm: float = 46.0             # the camera body's underside: across lens A's heading
    body_t_mm: float = 24.0             # along it
    wall_mm: float = 4.0
    socket_mm: float = 30.0
    bolt: str = 'M5'
    pin_d_mm: float = 3.2
    material: str = 'ASA'
    h_m: float | None = None            # the mast height the tube length is given for
    tube_length_m: float | None = None
    base: tuple = (0.0, 0.0, 0.0)       # where the mast's axis meets the mount surface (vehicle frame, m)
    assumed: list = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        d['base'] = list(self.base)
        return d


@dataclass
class Part:
    id: str
    name: str
    file: str
    generated: bool
    missing: list = field(default_factory=list)       # figures it needs that are not given
    notes: list = field(default_factory=list)
    V: np.ndarray | None = None
    F: np.ndarray | None = None
    check: dict = field(default_factory=dict)
    size_mm: tuple = ()
    mass_g: float = 0.0


@dataclass
class PartsResult:
    spec: PartsSpec
    parts: list
    instructions: list


def spec_of(res, settings=None) -> PartsSpec:
    """The parts' figures from a core.mast360 result: the unit's placement, and the part fields of settings (the
    project's now: they do not change the study's figures) or else of the result's."""
    st, pl = settings or res.settings, res.placement
    rec = res.recommendation.get('h_m')
    h = rec if rec is not None else pl.get('current_h_m')
    body = pl['body_mm']
    below = body[1] / 1000.0 - pl['body_above_m']
    assumed = []
    if pl['source'].get('body_mm', '').endswith('(assumed)') or pl.get('unit') is None:
        assumed.append('the camera body\'s underside (the proxy\'s 46 × 24 mm): measure your camera')
    return PartsSpec(tube_od_mm=pl['tube_od_mm'], tube_wall_mm=st.tube_wall_mm, frame_od_mm=st.frame_od_mm,
                     frame_shape=st.frame_shape, frame_axis_deg=st.frame_axis_deg, yaw_deg=pl['yaw_deg'],
                     body_w_mm=body[0], body_t_mm=body[2], wall_mm=st.part_wall_mm, socket_mm=st.socket_depth_mm,
                     bolt=st.clamp_bolt, pin_d_mm=st.pin_d_mm, material=st.material, h_m=h,
                     tube_length_m=(h - below) if h is not None else None,
                     base=(pl['x_m'], pl['y_m'], pl['base_z_m']), assumed=assumed)


# =========================================================================== the solids
def top_adapter(s: PartsSpec) -> M.Solid:
    """The top adapter in its print frame: the plate's pocket face up at z = SLEEVE + PLATE, the sleeve's open end
    at z 0, lens A's heading along +x."""
    I = np.eye(3)
    rb = s.tube_od_mm / 2 + CLEAR_MM
    ro = rb + s.wall_mm
    z1 = SLEEVE_MM
    z2 = z1 + PLATE_MM
    z3 = z2 + POCKET_MM
    pw, pt = s.body_w_mm + 2 * CLEAR_MM, s.body_t_mm + 2 * CLEAR_MM         # the pocket (y across, x along A)
    hx, hy = max(pt / 2 + s.wall_mm, ro), max(pw / 2 + s.wall_mm, ro)
    sleeve = M.rod([0, 0, 0], [0, 0, z1 + 1.0], ro)
    plate = M.round_rect([0, 0, (z1 + z3) / 2], I, [hx, hy, (z3 - z1) / 2], corner_r=3.0)
    body = M.union(sleeve, plate)
    bore = M.rod([0, 0, -1.0], [0, 0, z1], rb)
    pocket = M.box([0, 0, z2 + POCKET_MM / 2 + 0.5], I, [pt / 2, pw / 2, POCKET_MM / 2 + 0.5])
    af, hh = HEX_14_20
    hexp = M.hex_prism([0, 0, z1 + (hh + 0.3) / 2 - 0.25], I, af + 0.3, (hh + 0.3) / 2 + 0.25)
    hole = M.rod([0, 0, z1 - 1.0], [0, 0, z3 + 1.0], (UNC_14_D + 0.4) / 2)
    pin = M.rod([0, -ro - 1, z1 / 2], [0, ro + 1, z1 / 2], s.pin_d_mm / 2)    # across lens A's heading
    nz = (z1 + z3) / 2                                                         # V notch on the +x rim (lens A)
    notch = M.hull([[hx + 0.01, -2.0, z3 + 0.01], [hx + 0.01, 2.0, z3 + 0.01], [hx - 2.5, 0.0, z3 + 0.01],
                    [hx + 0.01, -2.0, nz], [hx + 0.01, 2.0, nz], [hx - 2.5, 0.0, nz]])
    return M.subtract(body, bore, pocket, hexp, hole, pin, notch)


def _bolt(s):
    from .brackets import NUTS, SCREWS
    d = SCREWS[s.bolt][0]
    nut_s, nut_m = NUTS[s.bolt]
    return d, nut_s, nut_m


def base_clamp(s: PartsSpec) -> tuple:
    """(saddle, cap) in the print frame: the frame member along y with its axis at z 0, the split at z 0, the mast
    socket up from the saddle's top."""
    I = np.eye(3)
    rf = s.frame_od_mm / 2 + CLEAR_MM - SPLIT_GAP_MM / 2          # a little under: the bolts close it on the frame
    w = s.wall_mm
    d, nut_s, nut_m = _bolt(s)
    bd = d + 0.4
    ear = max(bd, nut_s / 0.866 + 0.4) + 2 * w
    rm = s.tube_od_mm / 2 + CLEAR_MM
    rmo = rm + w
    half_y = max(rmo, ear / 2, 12.0)
    hx = rf + w + ear
    top = rf + w
    g = SPLIT_GAP_MM / 2
    if s.frame_shape == 'square':
        bore = M.box([0, 0, 0], I, [rf + SPLIT_GAP_MM / 2, half_y + 5, rf + SPLIT_GAP_MM / 2])
    else:
        bore = M.rod([0, -half_y - 5, 0], [0, half_y + 5, 0], rf + SPLIT_GAP_MM / 2)
    xs = (-(rf + w + ear / 2), rf + w + ear / 2)
    holes = [M.rod([x, 0, -top - 1], [x, 0, top + 1], bd / 2) for x in xs]
    nuts = [M.hex_prism([x, 0, top - (nut_m + 0.3) / 2 + 0.25], I, nut_s + 0.3, (nut_m + 0.3) / 2 + 0.25) for x in xs]
    sock_top = top + s.socket_mm + 2.0
    socket = M.rod([0, 0, top - 1.0], [0, 0, sock_top], rmo)
    saddle = M.union(M.box([0, 0, (g + top) / 2], I, [hx, half_y, (top - g) / 2]), socket)
    sbore = M.rod([0, 0, top + 2.0], [0, 0, sock_top + 1.0], rm)
    pin = M.rod([0, -rmo - 1, top + 2.0 + s.socket_mm / 2], [0, rmo + 1, top + 2.0 + s.socket_mm / 2], s.pin_d_mm / 2)
    saddle = M.subtract(saddle, bore, sbore, pin, *holes, *nuts)
    cap = M.subtract(M.box([0, 0, -(g + top) / 2], I, [hx, half_y, (top - g) / 2]), bore, *holes)
    return saddle, cap


def _mesh(solid, res_mm, cancel=None):
    V, F = M.mesh(solid, res_mm, cancel=cancel)
    if V is None:
        return None, None, {}
    return V, F, M.check(V, F)


def _density(material) -> float:
    from .brackets import MATERIALS
    return float(MATERIALS.get(material, MATERIALS['ASA'])['rho'])


def _part(pid, name, file, solid, s, res_mm, cancel, notes, flip=False) -> Part | None:
    V, F, chk = _mesh(solid, res_mm, cancel)
    if V is None:
        return None
    if flip:                                    # print the cap upside down: its flat split face on the bed
        V = V * np.array([1.0, -1.0, -1.0])
    V = V - np.array([0.0, 0.0, V[:, 2].min()])
    size = tuple(float(x) for x in (V.max(0) - V.min(0)))
    mass = chk.get('volume_mm3', 0.0) / 1000.0 * _density(s.material)
    return Part(pid, name, file, True, [], notes, V.astype(np.float32), F.astype(np.int64), chk, size, mass)


def build(s: PartsSpec, res_mm: float = RES_MM, cancel=None) -> PartsResult | None:
    """Every part that can be made from the figures given; a part that needs one more says which."""
    parts = []
    yaw = s.yaw_deg
    p = _part('top_adapter', 'Top adapter (1/4"-20, keyed to lens A)', FILE_NAMES[1], top_adapter(s), s, res_mm,
              cancel, [f'Slips over the {s.tube_od_mm:g} mm tube; the V notch faces lens A (heading {yaw:g}°).',
                       f'Drill the tube {s.pin_d_mm:g} mm through, {SLEEVE_MM / 2:g} mm below its top, square to lens '
                       'A\'s heading, and pin it.',
                       'Put a 1/4"-20 hex bolt up through the plate (its head in the hex pocket) before the sleeve '
                       'goes on the tube; the camera screws onto it.'] + [f'Assumed: {a}.' for a in s.assumed])
    if p is None:
        return None
    parts.append(p)
    if s.frame_od_mm <= 0:
        for pid, name, f in (('base_saddle', 'Base clamp, saddle with the mast socket', FILE_NAMES[2]),
                             ('base_cap', 'Base clamp, cap', FILE_NAMES[3])):
            parts.append(Part(pid, name, f, False, ['the rig frame member\'s outer size (frame_od_mm): Vantage does '
                                                    'not know the frame\'s tube'],
                              ['Give the frame member\'s outer diameter (or side, for a square tube) and its '
                               'direction on the 360 mast page to make this part.']))
    else:
        saddle, cap = base_clamp(s)
        ax = s.frame_axis_deg
        common = [f'Clamps a {s.frame_shape} frame member of {s.frame_od_mm:g} mm running at {ax:g}° (vehicle frame) '
                  f'with two {s.bolt} bolts from below, nuts in the saddle\'s hex pockets.']
        sp = _part('base_saddle', 'Base clamp, saddle with the mast socket', FILE_NAMES[2], saddle, s, res_mm,
                   cancel, common + [f'The mast goes {s.socket_mm:g} mm into the socket; drill it {s.pin_d_mm:g} mm '
                                     f'through {s.socket_mm / 2:g} mm above the socket floor on the same line as at '
                                     'the top, and pin it.'])
        cp = _part('base_cap', 'Base clamp, cap', FILE_NAMES[3], cap, s, res_mm, cancel, common, flip=True)
        if sp is None or cp is None:
            return None
        parts += [sp, cp]
    ins = []
    if s.tube_length_m is not None:
        extra = s.socket_mm + 2.0 + (s.frame_od_mm / 2 + CLEAR_MM + s.wall_mm if s.frame_od_mm > 0 else 0.0)
        ins.append(f'Mast tube: {s.tube_od_mm:g} × {s.tube_wall_mm:g} mm, {s.tube_length_m * 1000:.0f} mm from the '
                   f'mount surface to the camera body for h {s.h_m:g} m; cut it about {extra:.0f} mm longer for the '
                   'base socket (measure the frame first).' if s.frame_od_mm > 0 else
                   f'Mast tube: {s.tube_od_mm:g} × {s.tube_wall_mm:g} mm, {s.tube_length_m * 1000:.0f} mm from the '
                   f'mount surface to the camera body for h {s.h_m:g} m, plus what the base takes.')
    ins.append(f'The mast\'s axis is at x {s.base[0]:.3f}, y {s.base[1]:.3f} m on the mount surface at z '
               f'{s.base[2]:.3f} m; lens A faces {s.yaw_deg:g}°.')
    ins.append(f'Print in {s.material} (core.brackets: {s.material} figures); the sleeve and the socket upright.')
    return PartsResult(s, parts, ins)


def build_for(res, settings=None, res_mm: float = RES_MM, cancel=None) -> PartsResult | None:
    return build(spec_of(res, settings), res_mm, cancel)


def file_names(settings) -> list:
    """The files an export writes for these settings (the base clamp only with the frame's size)."""
    return list(FILE_NAMES) if getattr(settings, 'frame_od_mm', 0.0) > 0 else list(FILE_NAMES[:2])


def to_doc(pr: PartsResult) -> dict:
    return {'schema': SCHEMA, 'units': 'mm (each part in its print frame, z up)', 'spec': pr.spec.to_dict(),
            'instructions': list(pr.instructions),
            'parts': [{'id': p.id, 'name': p.name, 'file': p.file if p.generated else None, 'generated': p.generated,
                       'missing': list(p.missing), 'notes': list(p.notes),
                       'size_mm': [round(x, 2) for x in p.size_mm], 'mass_g': round(p.mass_g, 1),
                       'mesh': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.check.items()}}
                      for p in pr.parts],
            'figures': {'clearance_mm': CLEAR_MM, 'split_gap_mm': SPLIT_GAP_MM, 'hex_1/4-20_mm': list(HEX_14_20),
                        'hex_source': 'ASME B18.2.1 (7/16 in across flats, 5/32 in head height, nominal)'}}


def files(pr: PartsResult | None) -> list:
    if pr is None:
        return []
    out = [(FILE_NAMES[0], (json.dumps(to_doc(pr), indent=1, ensure_ascii=False) + '\n').encode('utf-8'))]
    for p in pr.parts:
        if p.generated:
            out.append((p.file, M.stl_bytes(p.V.astype(float), p.F, f'Vantage 360 mast {p.id}: mm, print frame z up')))
    return out


def summary(pr: PartsResult) -> dict:
    return {'parts': [{'id': p.id, 'generated': p.generated, 'missing': p.missing,
                       'watertight': bool(p.check.get('ok')) if p.generated else None,
                       'size_mm': [round(x, 1) for x in p.size_mm], 'mass_g': round(p.mass_g, 1)} for p in pr.parts],
            'instructions': pr.instructions}
