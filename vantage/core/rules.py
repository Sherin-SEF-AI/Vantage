"""Cable routing, mount checks and the Issues list."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import platforms
from .project import Project, Camera, MAX_CAMERAS, HARD_MAX_CAMERAS    # noqa: F401 (MAX_CAMERAS: older importers)

SEVERITY_ORDER = {'critical': 0, 'serious': 1, 'warning': 2, 'good': 3}
EDGE_RULE_MM = 20.0
FLOAT_TOL_MM = 15.0


def route_length(project: Project, cam: Camera, routed: bool = True) -> float:
    """The camera's cable run, metres: routed along the body (core.harness) when Analysis ▸ Cable harness ▸ Use the
    routed lengths is on, else the Manhattan estimate × the routing slack + the service loop + the camera's extra.
    routed=False always gives the estimate (the optimiser's inner loop)."""
    if routed:
        from . import harness
        r = harness.routed_length(project, cam)
        if r is not None:
            return r
    e = project.ecu
    ux, uy, uz = unit_position(project, cam)[1]
    manhattan = abs(cam.x - ux) + abs(cam.y - uy) + abs(cam.z - uz)
    return float(manhattan * e.route_factor + e.service_loop_m + cam.route_extra_m)


def unit_position(project: Project, obj) -> tuple:
    """(unit, (x, y, z)) of the compute unit a camera or sensor is cabled to (core.platforms.device_unit). A project
    with one unit (every project before round 18): (None, the ECU record's own position), without building the
    layout, so its routes are what they always were and the optimiser's inner loop stays cheap."""
    e = project.ecu
    if not getattr(e, 'units', None):
        return None, (e.x, e.y, e.z)
    u = platforms.device_unit(project, obj)
    return (None, (e.x, e.y, e.z)) if u.index == 1 else (u, tuple(u.pos))


def route_text(project: Project, cam: Camera) -> str:
    if cam.route_note:
        return cam.route_note
    from . import harness
    routed = harness.route_text(project, cam)
    if routed is not None:
        return routed
    unit, (ux, _, _) = unit_position(project, cam)
    hops = [cam.tag]
    if abs(cam.y) > 0.5:
        hops.append('door sill' if cam.z < 0.8 else ('A-pillar' if cam.x > ux else 'C-pillar'))
    if cam.x > ux + 0.8:
        hops.append('engine bay grommet' if cam.z < 0.8 else 'dash')
    elif cam.x < ux - 0.8:
        hops.append('rear parcel shelf' if cam.z > 0.7 else 'boot floor')
    if unit is not None:                # a further unit: named, as its own place in the car
        hops.append(f'{unit.name} ({unit.location.lower()})' if unit.location else unit.name)
    else:
        hops.append(f'ECU ({project.ecu.location.lower()})' if project.ecu.location else 'ECU')
    return ' → '.join(hops)


def camera_gbps(project: Project, cam: Camera) -> float:
    m = project.module_for(cam)
    e = project.ecu
    return m.width_px * m.height_px * m.fps * e.bpp * e.overhead / 1e9


def link_budget(project: Project, variant=None, lay=None):
    """Per-deserializer load: list of (name, ports, cameras, used Gbps, capacity Gbps, worst link Gbps, link capacity),
    one row per deserializer of every compute unit (core.platforms.layout: 'A' and 'B' on the default platform, '2A' …
    on a second unit)."""
    lay = lay or platforms.layout(project)
    cams_all = (variant or project.variant).cameras
    rows = []
    for b in lay.boards:
        cams = [c for c in cams_all if c.port in b.ports]
        used = sum(camera_gbps(project, c) for c in cams)
        worst = max((camera_gbps(project, c) for c in cams), default=0.0)
        rows.append((b.name, b.ports_text, [c.tag for c in cams], used, b.csi_gbps, worst, b.link_gbps))
    return rows


@dataclass
class MountInfo:
    surface: str
    zone_kind: str            # 'allowed' | 'forbidden' | ''
    gap_mm: float
    edge_mm: float
    nearest: tuple
    normal: tuple
    floating: bool
    face: int


def mount_info(project: Project, cam: Camera, vg) -> MountInfo | None:
    if vg is None:
        return None
    m = vg.mesh if vg.mesh.n_tris <= 60000 else vg.occ_mesh
    q, fi, d = m.closest_point(cam.pos(), m.occluder_faces())
    if fi < 0:
        return None
    zi = int(m.face_zone[fi]) if len(m.face_zone) else -1
    if 0 <= zi < len(m.zones):
        surface, kind = m.zones[zi].name, m.zones[zi].kind
    else:
        part = m.parts[int(m.face_part[fi])] if m.parts else None
        surface, kind = part.name if part else 'Body', ''
        if part is not None and part.material == 'rig' and 'not mountable' in part.role:
            kind = 'forbidden'                                  # a rig part that must not carry cameras
    segs = m.crease_segments(35.0, m.occluder_faces())
    edge = math.inf
    if len(segs):
        a, b = segs[:, 0], segs[:, 1]
        ab = b - a
        t = np.clip(np.einsum('ij,ij->i', q - a, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-12), 0, 1)
        edge = float(np.min(np.linalg.norm(a + ab * t[:, None] - q, axis=1)))
    gap = float(d * 1000)
    floating = bool(gap > cam.standoff_mm + FLOAT_TOL_MM)
    return MountInfo(surface, kind, gap, float(edge * 1000), tuple(float(v) for v in q),
                     tuple(float(v) for v in m.normals[fi]), floating, int(fi))


@dataclass
class Issue:
    severity: str
    message: str
    objects: str
    uids: list = field(default_factory=list)
    action: str = ''          # 'cable15', 'snap', ...
    where: tuple | None = None


def largest_patch_centre(g, mask):
    """(x, y) of the largest connected patch of mask on grid g: the cell of that patch nearest its centroid, so the
    point lies in the patch (the mean of every cell can fall between separate patches, under the car)."""
    jj, ii = np.nonzero(mask)
    if not len(ii):
        return None
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if n > 1:
        k = int(np.argmax(np.bincount(lab[jj, ii])[1:])) + 1
        sel = lab[jj, ii] == k
        jj, ii = jj[sel], ii[sel]
    xs, ys = g.xs[ii], g.ys[jj]
    m = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
    return float(xs[m]), float(ys[m])


def off_link(project: Project, c) -> bool:
    """A camera that does not use the compute platform's camera links (a consumer 360 camera recording to its own card,
    on USB or Wi-Fi): no port, routed cable or link budget applies to it."""
    itf = str(getattr(project.module_for(c), 'interface', '') or '')
    return 'USB' in itf or 'Wi-Fi' in itf


def collect_issues(project: Project, result, vg, mounts: dict | None = None, engine=None) -> list[Issue]:
    out: list[Issue] = []
    v = project.variant
    cams = [c for c in v.cameras if not off_link(project, c)]       # the cameras on the platform's links
    lay = platforms.layout(project)
    n_ports = lay.total_ports
    if len(cams) > n_ports:
        kind = lay.link or lay.family                    # 'GMSL2' on the default platform
        on = (f'on the {lay.units[0].name}' if len(lay.units) == 1 else
              f'of the {len(lay.units)} compute units ({", ".join(u.name for u in lay.units)})')
        out.append(Issue('critical', f'{len(cams)} cameras exceed the {n_ports} {kind} ports {on}.', v.name))
    elif len(v.cameras) > HARD_MAX_CAMERAS:
        out.append(Issue('critical', f'{len(v.cameras)} cameras: a variant holds up to {HARD_MAX_CAMERAS}.', v.name))
    if result is not None:
        b = result.metrics['blind_m2']
        if b > 0.0005:
            g = result.grid
            blind = g.roi & (result.count == 0)
            where = largest_patch_centre(g, blind)
            from .analysis import describe_location
            loc = describe_location(*where, project) if where else ''
            out.append(Issue('critical', f'{b:.3f} m² of ground in the ROI is blind' + (f', mostly {loc}.' if loc else '.'),
                             v.name, where=where))
        mind = result.metrics['min_density']
        if result.metrics['covered_pct'] > 0 and mind < project.analysis.min_density:
            share = 100 - result.metrics['min_ok_pct']
            out.append(Issue('warning', f'Minimum density {mind:.1f} px/cm is below {project.analysis.min_density:.1f} px/cm on '
                                        f'{share:.1f} % of the ROI.', v.name))
    # a module or lens the library does not have (an imported layout, a hand-edited file, a deleted custom entry):
    # module_for / lens_for fall back to the library's first one, which no figure should silently stand on
    for c in v.cameras:
        for what, cid, lib in (('module', c.module_id, project.modules), ('lens', c.lens_id, project.lenses)):
            if cid not in lib and lib:
                used = project.module_for(c) if what == 'module' else project.nominal_lens_for(c)
                out.append(Issue('serious', f'{c.tag}: {what} {cid!r} is not in the library, so its figures are '
                                            f'those of the {used.name}. Choose its {what} in the Inspector.',
                                 c.tag, [c.uid]))
    # ports
    ports = {}
    for c in cams:
        if c.port:
            ports.setdefault(c.port, []).append(c)
    for port, cs in ports.items():
        b = lay.board_of(port)
        fam = platforms.family(b.link) if b is not None else lay.family
        if len(cs) > 1:
            out.append(Issue('serious', f'{fam} port {port} is assigned to {len(cs)} cameras.', ', '.join(c.tag for c in cs),
                             [c.uid for c in cs]))
        if b is None:                                    # a port no unit has: its camera is in no link budget
            out.append(Issue('serious', f'{", ".join(c.tag for c in cs)}: {fam} port {port} does not exist: '
                                        + (f'the {lay.units[0].name} has' if len(lay.units) == 1 else
                                           f'the {len(lay.units)} compute units have')
                                        + f' ports 1 to {n_ports}.', ', '.join(c.tag for c in cs), [c.uid for c in cs]))
    for c in cams:
        if not c.port:
            out.append(Issue('warning', f'{c.tag} has no {lay.family} port assigned.', c.tag, [c.uid]))
        rl = route_length(project, c)
        if rl > c.cable_m + 1e-6:
            alt = [x for x in project.module_for(c).cables_m if x >= rl]
            hint = f'Use the {alt[0]:g} m cable or move the deserializer.' if alt else 'Move the deserializer closer.'
            out.append(Issue('serious', f'Routed cable {rl:.2f} m is longer than the {c.cable_m:.2f} m module cable. {hint}',
                             f'{c.tag} · port {c.port}' if c.port else c.tag, [c.uid], 'cable'))
    # link budget
    move = {1: 'Lower the frame rate or the resolution.',
            2: 'Move a camera to the other deserializer or lower the frame rate.'}.get(
        len(lay.boards), 'Move a camera to another deserializer or lower the frame rate.')
    for b, (_name, _ports, tags, used, cap, worst, link) in zip(lay.boards, link_budget(project, lay=lay)):
        name = lay.title(b)                              # 'A', or 'A of <unit>' when there are several units
        if used > cap:
            out.append(Issue('serious', f'Deserializer {name} carries {used:.2f} Gbps, over its {cap:.1f} Gbps CSI-2 output. '
                                        f'{move}', ', '.join(tags)))
        if worst > link:
            out.append(Issue('serious', f'A camera on deserializer {name} needs {worst:.2f} Gbps, over the {link:.1f} Gbps '
                                        f'{b.link} link.', ', '.join(tags)))
    # mounts
    if mounts:
        edge_cams = []
        for c in v.cameras:
            mi = mounts.get(c.uid)
            if mi is None:
                continue
            if mi.floating:
                out.append(Issue('critical', f'{c.tag} is {mi.gap_mm:.0f} mm off the body. Snap it to the surface or keep it as a bracket.',
                                 c.tag, [c.uid], 'snap'))
            if mi.zone_kind == 'forbidden':
                out.append(Issue('serious', f'{c.tag} sits on a forbidden zone ({mi.surface}).', c.tag, [c.uid]))
            if mi.edge_mm < EDGE_RULE_MM and not mi.floating:
                edge_cams.append((c, mi))
        if edge_cams:
            worst = min(mi.edge_mm for _, mi in edge_cams)
            out.append(Issue('warning', f'Camera sits {worst:.0f} mm from the body edge; the clearance rule is {EDGE_RULE_MM:.0f} mm.',
                             ', '.join(c.tag for c, _ in edge_cams), [c.uid for c, _ in edge_cams]))
    out += _guarded('sensors', lambda: sensor_issues(project, vg))
    from . import (asbuilt, automation, clock_tree, critical, exposure, fleet, gnss,   # they import
                   harness, housings, materials, observability, power, recording,       # this module
                   requirements, suspension, terrain, thermo_vib, timing)
    out += _guarded('housings', lambda: housings.issues(project, vg))
    out += _guarded('recording', lambda: recording.issues(project))
    out += _guarded('power', lambda: power.issues(project))
    out += _guarded('gnss', lambda: gnss.issues(project, vg))
    out += _guarded('exposure', lambda: exposure.issues(project, vg))
    out += _guarded('fleet', lambda: fleet.issues(project))
    out += _guarded('requirements', lambda: requirements.issues(project))
    out += _guarded('suspension', lambda: suspension.issues(project, vg))
    out += _guarded('asbuilt', lambda: asbuilt.issues(project))
    # radars through the fascia, cameras behind glass, the wipers
    out += _guarded('materials', lambda: materials.issues(project, vg))
    # a mount resonating on the road, drift in full sun past the tolerance
    out += _guarded('thermo_vib', lambda: thermo_vib.issues(project, vg))
    # critical targets no camera resolves, mounts tighter than the install
    out += _guarded('critical', lambda: critical.issues(project, vg))
    # on the road: a wheel lifting, the body or a sensor touching it
    out += _guarded('terrain', lambda: terrain.issues(project, vg))
    # cables over their link's limit, GNSS RF margin, entry points
    out += _guarded('harness', lambda: harness.issues(project, vg))
    # stereo pairs and trigger lines split over two deserializers
    out += _guarded('timing', lambda: timing.issues(project, vg))
    # grandmaster holdover, free-running FSYNC, timestamp error in pixels
    out += _guarded('clock_tree', lambda: clock_tree.issues(project, vg))
    if engine is not None:                        # (its occlusion cube maps): the body filling a camera's AE metering
        from . import isp_photometrics
        out += [Issue(i['severity'], i['message'], ', '.join(c.tag for c in project.variant.cameras
                                                             if c.uid in i['uids']), list(i['uids']))
                for i in _guarded('isp_photometrics', lambda: isp_photometrics.issues(project, engine))]
    # cameras the planned boards cannot pin, radars short of reflectors
    out += _guarded('observability', lambda: observability.issues(project, vg, result))
    # dropped automation settings, the last automated run failing
    out += _guarded('automation', lambda: automation.issues(project, vg))
    from . import fleet_twin
    # sensors beyond, due or soon, knocks, outliers (its cached result only)
    out += _guarded('fleet_twin', lambda: fleet_twin.issues(project, vg))
    from . import risk_coverage
    # a road user's pre-crash exposure covered below its threshold (cached)
    out += _guarded('risk_coverage', lambda: risk_coverage.issues(project, vg))
    out += _round17_issues(project, vg)           # round 17's studies (ISSUES17)
    out.sort(key=lambda i: SEVERITY_ORDER.get(i.severity, 9))
    return out


def _guarded(name, fn) -> list:
    """One study's checks for the Issues list: a study that fails is logged and leaves the others' issues standing (a
    bug in one check, or a project it cannot read, never empties the whole list), as _round17_issues does."""
    try:
        return list(fn())
    except Exception as e:                        # noqa: BLE001 — one study's check never hides the others
        import logging
        logging.getLogger(__name__).warning('issues of %s: %s: %s', name, type(e).__name__, e, exc_info=True)
        return []


def _inside(mesh, p) -> bool:
    """Whether p is inside the closed surface: rays in the six axis directions leave it through a face (the face
    normal points along the ray) for at least five of them."""
    d = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)
    _, f = mesh.raycast(np.repeat(np.asarray(p, float)[None], 6, axis=0), d)
    hit = f >= 0
    if hit.sum() < 5:
        return False
    return int((np.einsum('ij,ij->i', mesh.normals[f[hit]], d[hit]) > 0).sum()) >= 5


RADAR_FASCIA_M = 0.15             # a radar may sit this far behind the bumper fascia (it sees through the plastic)


def _body_ahead(mesh, p, d, max_hits=32) -> float:
    """How much vehicle lies ahead along the ray p + t d: the distance to the last surface it crosses (beyond it,
    free space). A radar looks through what lies along its boresight, so this, not the nearest surface (a wheel arch
    beside it), is how deep it sits."""
    p, d = np.asarray(p, float), np.asarray(d, float) / max(float(np.linalg.norm(d)), 1e-12)
    t_total, last = 0.0, 0.0
    for _ in range(max_hits):
        t, f = mesh.raycast((p + d * t_total)[None], d[None])
        if f[0] < 0 or not np.isfinite(t[0]):
            break
        t_total += float(t[0])
        last = t_total
        t_total += 1e-4                 # step past the surface just crossed
    return last


def _noun(kind):
    from .sensors import KIND_NOUN
    return KIND_NOUN.get(kind, kind)


def sensor_issues(project: Project, vg) -> list[Issue]:
    """Lidars, radars, GNSS antennas and IMUs: a tag a camera uses too, a sensor below the ground, a lidar or a GNSS
    antenna inside the body or a rig part, a radar with more of the vehicle ahead along its boresight than a bumper
    fascia (an IMU belongs inside)."""
    out = []
    v = project.variant
    cam_tags = {c.tag.lower(): c for c in v.cameras}
    for s in v.sensors:
        c = cam_tags.get(s.tag.lower())
        if c is not None:
            out.append(Issue('warning', f'Tag {s.tag} is used by camera {c.name} and by a {_noun(s.kind)}: exported '
                                        f'frames get a suffix. Rename one.', s.tag, [s.uid, c.uid]))
    occ = vg.occ_mesh if vg is not None else None
    for s in v.sensors:
        if not s.visible:
            continue
        m = project.sensor_model_for(s)
        base = s.z - m.optical_z_mm / 1000.0
        if base < -0.005:
            out.append(Issue('critical', f'{s.tag} ({m.name}) is {-base * 1000:.0f} mm below the ground.', s.tag, [s.uid]))
            continue
        if s.kind == 'imu' or occ is None or not _inside(occ, s.pos()):
            continue                            # an IMU belongs inside the cabin or an enclosure
        if s.kind == 'gnss':
            out.append(Issue('critical', f'GNSS antenna {s.tag} sits inside the body or a rig part: it has no sky. '
                                         f'Put it on the roof or the rack (Inspector ▸ Optical centre Z).',
                             s.tag, [s.uid], where=(s.x, s.y)))
        elif s.kind == 'lidar':
            out.append(Issue('critical', f'Lidar {s.tag} sits inside the body or a rig part: its beams start inside '
                                         f'the vehicle. Raise it onto the surface (Inspector ▸ Optical centre Z).',
                             s.tag, [s.uid], where=(s.x, s.y)))
        else:
            from .sensors import rotation
            d = _body_ahead(occ, s.pos(), rotation(s)[:, 0])
            if d > RADAR_FASCIA_M:
                out.append(Issue('warning', f'Radar {s.tag} sits {d * 1000:.0f} mm behind the outer surface along its '
                                            f'boresight: a radar sees through a plastic bumper fascia, not through the '
                                            f'body.', s.tag, [s.uid], where=(s.x, s.y)))
    return out


def blocks_export(issues: list[Issue]) -> bool:
    return any(i.severity == 'critical' and i.action == 'snap' for i in issues)


# round 17's studies with an issues(project, vg) of their own: cheap, cached on their inputs
# thermal behind glass; the ODD bound; tanks, heaters, nozzles; the frame; drag; an FMCW velocity range too small;
# a trigger line the firmware cannot run; a focal length drifting with temperature
ISSUES17 = ('thermal_ir', 'sotif', 'cleaning', 'framing', 'aero', 'fmcw_lidar', 'trigger_firmware',
            'thermal_intrinsics', 'imaging_radar', 'event_camera')
# round 18's, the same way: pixels worth less along the ground or through the lens; Ethernet over a compute unit's
# ports, one of several units' disks too slow, a platform nobody defines; motion blur at speed and rolling-shutter
# skew; a lidar with too few points on a target in one frame
ISSUES18 = ('resolution', 'platforms', 'motion_blur', 'lidar_patterns', 'traffic_occlusion')
ISSUES19 = ('sensor_modes',           # round 19: a crop mode cutting a camera's field, a calibration of another size
            'stitch360')              # 360 video: horizon gaps, a low sky limit, a panorama wider than the cameras


def _round17_issues(project, vg) -> list:
    import importlib
    import logging
    out = []
    for name in ISSUES17 + ISSUES18 + ISSUES19:
        try:
            fn = importlib.import_module(f'{__package__}.{name}').issues
            out += fn(project, vg) if fn.__code__.co_argcount > 1 else fn(project)
        except Exception as e:                    # noqa: BLE001 — one study's check never hides the others
            logging.getLogger(__name__).warning('issues of %s: %s: %s', name, type(e).__name__, e)
    return out
