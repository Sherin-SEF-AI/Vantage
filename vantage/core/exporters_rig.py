"""Extrinsics, calibration and robotics files (split out of exporters.py in round 18; exporters.py re-exports every
name).

The rig as numbers for other tools: the extrinsics document (JSON, YAML, CSV) with the other sensors and the rig
parts, OpenCV FileStorage YAML, the ROS 2 URDF and static-transform launch file, and the Jetson device-tree hints.
The helpers the dataset and document writers reuse live here too (_sensors, _T_vehicle_sensor, _quat, _rig_doc).
The frame conventions are in the docstring of exporters.py.
"""
from __future__ import annotations

import csv
import io
import math
import re

import numpy as np

from . import platforms
from . import rules
from .mathutil import BODY_TO_OPTICAL, quat_from_matrix
from .exporters_base import (
    AXES_TEXT, OPTICAL_TEXT, PLATFORM, ROTATION_TEXT, SCHEMA_EXTRINSICS, SCHEMA_JETSON, SENSOR_FRAME_TEXT, CameraModel,
    _Ctx, _fn, _fs, _json, _port_parts, _safe, _sig, sensor_tags,
)


# ====================================================================== extrinsics
def _intrinsics_dict(cm: CameraModel) -> dict:
    d = {'model': 'kannala_brandt', 'width': int(cm.intr.width), 'height': int(cm.intr.height),
         'fx': _fn(cm.fx, 4), 'fy': _fn(cm.fy, 4), 'cx': _fn(cm.cx, 4), 'cy': _fn(cm.cy, 4),
         'k': [_sig(k) for k in cm.k]}
    if cm.fitted:
        d['fitted_from'] = cm.intr.projection
        d['fit_rms_px'] = _fn(cm.fit_rms_px, 4)
    cal = cm.cam.calib
    d['source'] = 'unit_calibration' if cal else 'library_lens'
    if cal:
        d['serial'] = cal.get('serial', '')
        d['calibration_date'] = cal.get('date', '')
        d['calibration_rms_px'] = _fn(float(cal.get('rms_px', 0)), 4)
    return d


def _T_world_optical(ctx: _Ctx, cm: CameraModel) -> list:
    O2W = cm.O2W
    rows = [[_fn(O2W[i, j], 6) for j in range(3)] + [_fn(cm.p[i], ctx.pdp)] for i in range(3)]
    return rows + [[0, 0, 0, 1]]


def _rig_parts(ctx: _Ctx) -> list:
    """(frame-safe link name, part) for the rig parts in the analysis (the visible ones)."""
    out, used = [], set()
    for q in getattr(ctx.project, 'rig', ()):
        if not q.visible:
            continue
        base = 'rig_' + _safe(q.name).lower()
        t, k = base, 2
        while t in used:
            t, k = f'{base}_{k}', k + 1
        used.add(t)
        out.append((t, q))
    return out


def _rig_doc(ctx: _Ctx) -> list:
    out = []
    for t, q in _rig_parts(ctx):
        size = {'box': {'length': ctx.L(q.length), 'width': ctx.L(q.width), 'height': ctx.L(q.height)},
                'cylinder': {'radius': ctx.L(q.radius), 'height': ctx.L(q.height)},
                'bar': {'radius': ctx.L(q.radius), 'length': ctx.L(q.length)}}[q.kind]
        out.append({'name': q.name, 'frame': t, 'kind': q.kind,
                    'centre': [ctx.L(q.x - ctx.origin[0]), ctx.L(q.y - ctx.origin[1]), ctx.L(q.z - ctx.origin[2])],
                    'yaw': ctx.Ap(q.yaw), **size, 'occludes': q.occludes, 'mountable': q.mountable})
    return out


def _sensors(ctx: _Ctx) -> list:
    """(safe tag, sensor, model) for the variant's lidars, radars, GNSS antennas and IMUs."""
    tags = sensor_tags(ctx.variant)
    return [(tags[s.uid], s, ctx.project.sensor_model_for(s)) for s in ctx.variant.sensors]


def _T_vehicle_sensor(ctx: _Ctx, s) -> np.ndarray:
    """4x4 mapping points in the sensor's frame (x forward, y left, z up; REP 103) into the export frame, metres."""
    from .sensors import rotation
    T = np.eye(4)
    T[:3, :3] = rotation(s)
    T[:3, 3] = s.pos() - ctx.origin
    return T


def _sensor_field(ctx: _Ctx, m) -> dict:
    if m.is_lidar:
        lo, hi = m.v_fov()
        d = {'scan': m.scan, 'channels': m.n_channels(), 'elevation_min': ctx.Ap(lo), 'elevation_max': ctx.Ap(hi),
             'horizontal_fov': ctx.Ap(m.h_fov), 'azimuth_step': ctx.Ap(m.h_res), 'rate_hz': _fn(m.rate_hz, 3),
             'range_10pct': ctx.L(m.range_m), 'range_min': ctx.L(m.range_min_m), 'points_per_s': int(m.pps())}
        if m.spinning:
            d['rotation'] = 'clockwise' if m.rotation == 'cw' else 'counter-clockwise'
        if m.beams:
            d['beam_elevations'] = [ctx.Ap(b) for b in m.elevations()]
        return d
    if m.kind == 'gnss':
        return {'position': 'phase centre', 'elevation_mask': ctx.Ap(m.mask_deg)}
    if m.kind == 'imu':
        d = {'position': 'centre of the IMU axes', 'rate_hz': _fn(m.rate_hz, 3), 'antenna_inputs': m.antennas}
        if m.heading_sigma_deg > 0:
            d.update(heading_sigma=ctx.Ap(m.heading_sigma_deg), heading_baseline=ctx.L(m.heading_baseline_m))
        return d
    return {'zones': [{'range_car': ctx.L(r), 'azimuth_half': ctx.Ap(a), 'elevation_half': ctx.Ap(e)}
                      for r, a, e in m.zones], 'rate_hz': _fn(m.rate_hz, 3), 'range_min': ctx.L(m.range_min_m)}


def _sensors_doc(ctx: _Ctx) -> list:
    out = []
    for t, s, m in _sensors(ctx):
        T = _T_vehicle_sensor(ctx, s)
        rows = [[_fn(T[i, j], 6) for j in range(3)] + [ctx.L(T[i, 3])] for i in range(3)] + [[0, 0, 0, 1]]
        d = {'tag': s.tag, 'frame': f'{t}_link', 'kind': s.kind, 'name': s.name, 'model': m.name, 'vendor': m.vendor,
             'position': [ctx.L(s.x - ctx.origin[0]), ctx.L(s.y - ctx.origin[1]), ctx.L(s.z - ctx.origin[2])],
             'yaw': ctx.Ap(s.yaw), 'pitch': ctx.Ap(s.pitch), 'roll': ctx.Ap(s.roll),
             'field': _sensor_field(ctx, m), 'T_world_sensor': rows, 'visible': s.visible}
        if m.spinning:
            d['sync_phase'] = ctx.Ap(s.phase_deg)
        if s.port:
            d['port'] = s.port
        out.append(d)
    return out


def _extrinsics_doc(ctx: _Ctx) -> dict:
    meas, spec = ctx.measured(), ctx.project.vehicle.spec or {}

    def dim(key):
        v = meas.get(key) or spec.get(key)
        return ctx.L(v) if v else None

    cams = []
    for cm in ctx.models:
        c = cm.cam
        cams.append({
            'tag': c.tag, 'name': c.location or c.name, 'gmsl_port': c.port or None,
            'module': cm.module.name, 'lens': cm.lens.name,
            'position': [ctx.L(c.x - ctx.origin[0]), ctx.L(c.y - ctx.origin[1]), ctx.L(c.z - ctx.origin[2])],
            'yaw': ctx.Ap(c.yaw), 'pitch': ctx.Ap(c.pitch), 'roll': ctx.Ap(c.roll),
            'intrinsics': _intrinsics_dict(cm),
            'T_world_optical': _T_world_optical(ctx, cm),
        })
    doc = {
        'schema': SCHEMA_EXTRINSICS,
        'project': ctx.project.name,
        'variant': ctx.variant.name,
        'exported': ctx.stamp,
        'frame': {
            'id': ctx.frame,
            'convention': 'ISO 8855',
            'origin': ctx.origin_text,
            'origin_from_rear_axle': [ctx.L(ctx.origin[0]), ctx.L(ctx.origin[1]), ctx.L(ctx.origin[2])],
            'axes': AXES_TEXT,
            'units': ctx.units,
            'angles': ctx.angles,
            'rotation': ROTATION_TEXT,
            'optical_frame': OPTICAL_TEXT,
            'T_world_optical': 'maps optical-frame points into this frame (camera pose); translation in frame units',
        },
        'vehicle': {'model': ctx.vehicle_model, 'length': dim('Length'), 'width': dim('Width'),
                    'wheelbase': dim('Wheelbase')},
        'cameras': cams,
    }
    sensors = _sensors_doc(ctx)
    if sensors:
        doc['frame']['sensor_frame'] = SENSOR_FRAME_TEXT
        doc['sensors'] = sensors    # lidars and radars: position of the optical centre, T_world_sensor its pose
    rig = _rig_doc(ctx)
    if rig:
        doc['rig'] = rig         # roof racks, masts, enclosures: centre in this frame, length along x, width along y
    return doc


def _extrinsics_json(ctx: _Ctx) -> str:
    return _json(_extrinsics_doc(ctx))


def _extrinsics_yaml(ctx: _Ctx) -> str:
    import yaml
    head = (f'# Vantage camera extrinsics ({SCHEMA_EXTRINSICS})\n'
            f'# {ctx.project.name} / {ctx.variant.name}, frame {ctx.frame_label}, {ctx.units}, {ctx.angles}\n')
    body = yaml.safe_dump(_extrinsics_doc(ctx), sort_keys=False, allow_unicode=True, default_flow_style=None,
                          width=120)
    return head + body


def _extrinsics_csv(ctx: _Ctx) -> str:
    u, a = ctx.units, ctx.angles
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(['tag', 'name', 'gmsl_port', 'module', 'lens', f'x_{u}', f'y_{u}', f'z_{u}', f'yaw_{a}', f'pitch_{a}',
                f'roll_{a}', 'width', 'height', 'fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4', 'frame'])
    for cm in ctx.models:
        c = cm.cam
        w.writerow([c.tag, c.location or c.name, c.port or '', cm.module.name, cm.lens.name,
                    ctx.Ls(c.x - ctx.origin[0]), ctx.Ls(c.y - ctx.origin[1]), ctx.Ls(c.z - ctx.origin[2]),
                    ctx.Aps(c.yaw), ctx.Aps(c.pitch), ctx.Aps(c.roll), cm.intr.width, cm.intr.height,
                    _fs(cm.fx, 4), _fs(cm.fy, 4), _fs(cm.cx, 4), _fs(cm.cy, 4)] + [repr(_sig(k)) for k in cm.k]
                   + [ctx.frame])
    for _, s, m in _sensors(ctx):             # lidars and radars: the model in 'module', the kind in 'lens'
        w.writerow([s.tag, s.name, s.port, m.name, s.kind,
                    ctx.Ls(s.x - ctx.origin[0]), ctx.Ls(s.y - ctx.origin[1]), ctx.Ls(s.z - ctx.origin[2]),
                    ctx.Aps(s.yaw), ctx.Aps(s.pitch), ctx.Aps(s.roll)] + [''] * 10 + [ctx.frame])
    return buf.getvalue()


# ====================================================================== OpenCV FileStorage YAML
def _cvnum(v) -> str:
    v = float(v)
    if abs(v) < 1e-12:
        v = 0.0
    s = f'{v + 0.0:.12g}'
    if s in ('-0',):
        s = '0'
    if not any(ch in s for ch in '.en'):
        s += '.'
    return s


def _cvmat(name: str, M) -> str:
    M = np.atleast_2d(np.asarray(M, float))
    data = ', '.join(_cvnum(v) for v in M.ravel())
    return (f'{name}: !!opencv-matrix\n   rows: {M.shape[0]}\n   cols: {M.shape[1]}\n   dt: d\n'
            f'   data: [ {data} ]\n')


def _cvstr(s: str) -> str:
    return '"' + str(s).replace('\\', '\\\\').replace('"', '\\"').replace('\n', ' ') + '"'


def _opencv_yaml(ctx: _Ctx, cm: CameraModel) -> str:
    c = cm.cam
    lines = [
        '%YAML:1.0',
        '---',
        f'# Vantage fisheye (Kannala-Brandt) calibration for camera {c.tag}, {ctx.project.name} / {ctx.variant.name}',
        f'# World frame: {ctx.frame_label} ({AXES_TEXT}), origin at the {ctx.origin_text}; units {ctx.units}.',
        '# Load with cv::FileStorage; use with cv::fisheye (projectPoints, undistortImage, ...).',
        '# rvec/tvec map world points into the camera (OpenCV optical: x right, y down, z forward):',
        '#   X_cam = R(rvec) X_world + tvec. R_world_camera = R(rvec)^T rotates camera vectors into the world.',
    ]
    if cm.fitted:
        lines.append(f'# Lens projection {cm.intr.projection} fitted to Kannala-Brandt, RMS {cm.fit_rms_px:.3f} px.')
    if c.calib:
        lines.append(f'# Intrinsics: this unit\'s own calibration ({c.calib.get("serial") or "no serial"}, '
                     f'{c.calib.get("date", "")}, RMS {float(c.calib.get("rms_px", 0)):.3f} px), not the library lens.')
    out = '\n'.join(lines) + '\n'
    out += (f'camera_name: {_cvstr(c.tag)}\n'
            f'camera_location: {_cvstr(c.location or c.name)}\n'
            f'module: {_cvstr(cm.module.name)}\n'
            f'lens: {_cvstr(cm.lens.name)}\n'
            + (f'serial: {_cvstr(c.calib.get("serial", ""))}\n' if c.calib and c.calib.get('serial') else '') +
            f'gmsl_port: {int(c.port or 0)}\n'
            f'frame: {_cvstr(ctx.frame)}\n'
            f'units: {_cvstr(ctx.units)}\n'
            f'image_width: {int(cm.intr.width)}\n'
            f'image_height: {int(cm.intr.height)}\n')
    out += _cvmat('camera_matrix', cm.K)
    out += 'distortion_model: fisheye\n'
    out += _cvmat('distortion_coefficients', np.array(cm.k)[None, :])
    out += _cvmat('rvec', cm.rvec[:, None])
    out += _cvmat('tvec', cm.tvec[:, None])
    out += _cvmat('R_world_camera', cm.O2W)
    pos = np.array([ctx.L(c.x - ctx.origin[0]), ctx.L(c.y - ctx.origin[1]), ctx.L(c.z - ctx.origin[2])], float)
    out += _cvmat('camera_position', pos[:, None])
    return out


# ====================================================================== ROS 2
def _xml_comment(s: str) -> str:
    # XML forbids '--' anywhere in a comment and a '-' right before its end
    return re.sub(r'-{2,}', '-', str(s).replace('\n', ' ')).rstrip('-')


def _urdf(ctx: _Ctx) -> str:
    o = ctx.origin
    L = [
        '<?xml version="1.0"?>',
        f'<!-- Vantage camera rig: {_xml_comment(ctx.project.name)} / {_xml_comment(ctx.variant.name)} '
        f'({_xml_comment(ctx.stamp)}) -->',
        f'<!-- base_link origin: {_xml_comment(ctx.origin_text)}. REP 103 axes ({AXES_TEXT}), metres, radians. -->',
        '<!-- <tag>_link: camera body, x along the optical axis. <tag>_optical_frame: x right, y down, z forward. -->',
        '<robot name="vantage_cameras">',
        '  <link name="base_link"/>',
    ]
    for cm in ctx.models:
        c, t = cm.cam, cm.tag
        xyz = ' '.join(_fs(v, 3) for v in (c.x - o[0], c.y - o[1], c.z - o[2]))
        rpy = ' '.join(_fs(math.radians(v), 5) for v in (c.roll, c.pitch, c.yaw))
        L += [
            '',
            f'  <!-- {_xml_comment(c.tag)}: {_xml_comment(c.location or c.name)} -->',
            f'  <link name="{t}_link"/>',
            f'  <joint name="{t}_joint" type="fixed">',
            '    <parent link="base_link"/>',
            f'    <child link="{t}_link"/>',
            f'    <origin xyz="{xyz}" rpy="{rpy}"/>',
            '  </joint>',
            f'  <link name="{t}_optical_frame"/>',
            f'  <joint name="{t}_optical_joint" type="fixed">',
            f'    <parent link="{t}_link"/>',
            f'    <child link="{t}_optical_frame"/>',
            f'    <origin xyz="0 0 0" rpy="{_fs(-math.pi / 2, 5)} 0 {_fs(-math.pi / 2, 5)}"/>',
            '  </joint>',
        ]
    for t, s, m in _sensors(ctx):
        from .sensors import body_box
        _, half, _, rnd = body_box(s, m)
        geom = (f'<cylinder radius="{_fs(half[0], 4)}" length="{_fs(2 * half[2], 4)}"/>' if rnd else
                f'<box size="{_fs(2 * half[0], 4)} {_fs(2 * half[1], 4)} {_fs(2 * half[2], 4)}"/>')
        off = f'0 0 {_fs(half[2] - m.optical_z_mm / 1000.0, 4)}'          # the housing centre above the optical centre
        xyz = ' '.join(_fs(v, 3) for v in (s.x - o[0], s.y - o[1], s.z - o[2]))
        rpy = ' '.join(_fs(math.radians(v), 5) for v in (s.roll, s.pitch, s.yaw))
        L += [
            '',
            f'  <!-- {s.kind} {_xml_comment(s.tag)}: {_xml_comment((m.vendor + " " + m.name).strip())}; frame at the '
            f'optical centre, x forward, y left, z up -->',
            f'  <link name="{t}_link">',
            f'    <visual><origin xyz="{off}" rpy="0 0 0"/><geometry>{geom}</geometry></visual>',
            f'    <collision><origin xyz="{off}" rpy="0 0 0"/><geometry>{geom}</geometry></collision>',
            '  </link>',
            f'  <joint name="{t}_joint" type="fixed">',
            '    <parent link="base_link"/>',
            f'    <child link="{t}_link"/>',
            f'    <origin xyz="{xyz}" rpy="{rpy}"/>',
            '  </joint>',
        ]
    for t, q in _rig_parts(ctx):
        geom = {'box': f'<box size="{_fs(q.length, 4)} {_fs(q.width, 4)} {_fs(q.height, 4)}"/>',
                'cylinder': f'<cylinder radius="{_fs(q.radius, 4)}" length="{_fs(q.height, 4)}"/>',
                'bar': f'<cylinder radius="{_fs(q.radius, 4)}" length="{_fs(q.length, 4)}"/>'}[q.kind]
        turn = f'{_fs(math.pi / 2, 5)} 0 0' if q.kind == 'bar' else '0 0 0'      # a bar runs along the link's y
        xyz = ' '.join(_fs(v, 3) for v in (q.x - o[0], q.y - o[1], q.z - o[2]))
        L += [
            '',
            f'  <!-- rig: {_xml_comment(q.name)} ({q.kind}{", blocks cameras" if q.occludes else ""}) -->',
            f'  <link name="{t}">',
            f'    <visual><origin xyz="0 0 0" rpy="{turn}"/><geometry>{geom}</geometry></visual>',
            f'    <collision><origin xyz="0 0 0" rpy="{turn}"/><geometry>{geom}</geometry></collision>',
            '  </link>',
            f'  <joint name="{t}_joint" type="fixed">',
            '    <parent link="base_link"/>',
            f'    <child link="{t}"/>',
            f'    <origin xyz="{xyz}" rpy="0 0 {_fs(math.radians(q.yaw), 5)}"/>',
            '  </joint>',
        ]
    L.append('</robot>')
    return '\n'.join(L) + '\n'


def _quat(R) -> tuple:
    x, y, z, w = quat_from_matrix(R)
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    return x, y, z, w


def _launch(ctx: _Ctx) -> str:
    o = ctx.origin
    q_opt = _quat(BODY_TO_OPTICAL.T)          # optical axes expressed in the body frame
    one = lambda s: str(s).replace('\n', ' ')
    L = [
        '# ROS 2 launch file: static TF for the Vantage camera rig.',
        f'# Project: {one(ctx.project.name)} / variant: {one(ctx.variant.name)} / exported {ctx.stamp}',
        f'# base_link origin: {ctx.origin_text}; REP 103 axes ({AXES_TEXT}), metres.',
        '# <tag>_link is the camera body (x along the optical axis); <tag>_optical_frame is x right, y down,',
        '# z forward. Usage: ros2 launch static_tf.launch.py',
        'from launch import LaunchDescription',
        'from launch_ros.actions import Node',
        '',
        '',
        'def _static_tf(name, xyz, quat, parent, child):',
        "    return Node(package='tf2_ros', executable='static_transform_publisher', name=name, output='log',",
        "                arguments=['--x', xyz[0], '--y', xyz[1], '--z', xyz[2],",
        "                           '--qx', quat[0], '--qy', quat[1], '--qz', quat[2], '--qw', quat[3],",
        "                           '--frame-id', parent, '--child-frame-id', child])",
        '',
        '',
        'def generate_launch_description():',
        '    return LaunchDescription([',
    ]
    for cm in ctx.models:
        c, t = cm.cam, cm.tag
        xyz = tuple(_fs(v, 3) for v in (c.x - o[0], c.y - o[1], c.z - o[2]))
        qb = tuple(_fs(v, 6) for v in _quat(cm.R))
        qo = tuple(_fs(v, 6) for v in q_opt)
        node = 'tf_' + re.sub(r'[^a-z0-9_]', '_', t.lower())         # ROS node names: letters, digits and '_'
        L.append(f'        _static_tf({node!r}, {xyz!r}, {qb!r}, {"base_link"!r}, {t + "_link"!r}),')
        L.append(f'        _static_tf({(node + "_optical")!r}, {("0", "0", "0")!r}, {qo!r}, '
                 f'{t + "_link"!r}, {t + "_optical_frame"!r}),')
    for t, s, _ in _sensors(ctx):              # lidars and radars: x forward, y left, z up at the optical centre
        T = _T_vehicle_sensor(ctx, s)
        xyz = tuple(_fs(v, 3) for v in T[:3, 3])
        qs = tuple(_fs(v, 6) for v in _quat(T[:3, :3]))
        node = 'tf_' + re.sub(r'[^a-z0-9_]', '_', t.lower())
        L.append(f'        _static_tf({node!r}, {xyz!r}, {qs!r}, {"base_link"!r}, {t + "_link"!r}),')
    L.append('    ])')
    return '\n'.join(L) + '\n'


# ====================================================================== Jetson
def jetson_unavailable(project) -> str:
    """Why the Jetson camera config cannot be written for this project ('' when it can): no compute unit is a Jetson
    (core.platforms.kind_of: an x86 PC or a DRIVE AGX is known not to be one). A platform of the project's own whose
    name does not say what it is counts as possibly one: the file is written, with a note."""
    lay = platforms.layout(project)
    kinds = [platforms.kind_of(u.platform) for u in lay.units]
    if any(k != 'other' for k in kinds):
        return ''
    names = ', '.join(f'{u.name} ({u.platform.name})' for u in lay.units)
    return (f'The Jetson camera config is for a Jetson: this project\'s compute is {names}. Its /dev/video order '
            f'and deserializer layout would be a guess for another computer, so the file is not written. The '
            f'cameras\' ports are in the wiring sheet, the BOM and the Compute and links export.')


def _jetson_json(ctx: _Ctx) -> str:
    p = ctx.project
    why = jetson_unavailable(p)
    if why:
        raise ValueError(why)
    lay = platforms.layout(p)
    kinds = {u.index: platforms.kind_of(u.platform) for u in lay.units}
    many = len(lay.units) > 1
    cams = []
    for cm in sorted(ctx.models, key=lambda m: (not m.cam.port, m.cam.port or 0, m.cam.tag)):
        c = cm.cam
        d, link = _port_parts(c.port, lay)
        unit = lay.unit_of(c.port)
        rl = rules.route_length(p, c)
        # /dev/videoN counts from 0 on each computer, in its own port order; no guess for a unit that is not a Jetson
        device = None
        if c.port and unit is not None and kinds[unit.index] != 'other':
            device = f'/dev/video{c.port - unit.first}'
        row = {
            'port': c.port or None, 'deserializer': d, 'link': link,
            'link_label': p.ecu.deserializer(c.port) if c.port else None,
            'tag': c.tag, 'name': c.location or c.name,
            'module': cm.module.name, 'sensor': cm.module.sensor, 'interface': cm.module.interface,
            'lens': cm.lens.name,
            'resolution': {'width': int(cm.module.width_px), 'height': int(cm.module.height_px)},
            'fps': _fn(cm.module.fps, 2), 'sync_group': c.sync, 'hw_sync': bool(cm.module.hw_sync),
            'device': device,
            'cable_m': _fn(c.cable_m, 2), 'routed_m': _fn(rl, 2), 'cable_ok': bool(rl <= c.cable_m + 1e-6),
        }
        if many:
            row['unit'] = unit.index if unit is not None else None
        cams.append(row)
    link_kind = lay.link or lay.family
    link_kind = 'GMSL' if link_kind.startswith('GMSL') else link_kind
    notes = [f'device is a guess: assumes /dev/videoN enumerates in {link_kind} port order (port N -> '
             f'/dev/video<N-1>).',
             'routed_m is the planned cable route including the service loop.']
    doc = {
        'schema': SCHEMA_JETSON, 'platform': lay.units[0].platform.short or PLATFORM, 'project': p.name,
        'variant': ctx.variant.name, 'exported': ctx.stamp,
        'ecu': {'name': p.ecu.name, 'location': p.ecu.location, 'ports': int(p.ecu.ports)},
        'deserializers': [{'id': b.name, 'ports': list(b.ports)} for b in lay.boards],
        'notes': notes,
        'cameras': cams,
    }
    if many:                            # (one unit: the file as it always was)
        doc['units'] = [{'unit': u.index, 'name': u.name, 'platform': u.platform.id, 'platform_name': u.platform.name,
                         'jetson': kinds[u.index] == 'jetson', 'ports': [u.first, u.first + u.n_ports - 1]
                         if u.n_ports else [], 'deserializers': [b.name for b in u.boards]} for u in lay.units]
        notes[0] = ('device is a guess: on each unit /dev/videoN is taken to enumerate in that unit\'s port order '
                    '(its first port -> /dev/video0).')
    for u in lay.units:
        k = kinds[u.index]
        if k == 'other':
            notes.append(f'{u.name} ({u.platform.name}) is not a Jetson: its cameras are listed with their ports, '
                         f'without a device.')
        elif k == 'unknown':
            notes.append(f'{u.name} ({u.platform.name}) is a platform of this project\'s own: check that it is a '
                         f'Jetson before using its device names.')
    past = [c.tag for c in ctx.variant.cameras if c.port and lay.board_of(c.port) is None]
    if past:
        notes.append(f'{", ".join(past)}: on a port no compute unit has (the units have {lay.total_ports}).')
    return _json(doc)
