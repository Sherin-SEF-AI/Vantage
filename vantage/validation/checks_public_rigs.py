"""Checks against public real rigs: KITTI's recording car and the nuScenes car, as their papers, websites and
published calibration files describe them (public_data/*.json: every figure with its source, marked 'published' or
'assumed').

Each check feeds Vantage one set of published figures and compares what it then says with a different published
figure, so the two sides do not share an input:

- the hardware a paper names (lens focal length, pixel pitch) through the lens model, against the focal lengths in
  the dataset's calibration;
- a rig rebuilt from a paper's sketch or stated mounting angles, written out with Vantage's own exporter, against
  the positions and rotations in the calibration;
- the calibration read into a project (core.reference_rigs: the importers), against the projection the dataset's
  devkit documents, and against the paper's statements about what the sensors cover;
- the lidar and radar library entries (from the makers' documents) against the figures the dataset papers give.

What none of them shows: that a prediction holds on a rig Vantage was not told about. A published calibration is one
vehicle on one day; a paper's nominal figure is rounded. The tolerances are acceptance bands for nominal data, chosen
from the rounding of the published figures, and where a band is wide (KITTI's hand-set varifocal lens) the gap is the
finding: the check's detail carries it.

With VANTAGE_PUBLIC_DATA set to a folder holding a KITTI calibration (calib_cam_to_cam.txt with
calib_velo_to_cam.txt; a drive's velodyne_points beside or below it is used too) and/or nuScenes tables
(calibrated_sensor.json with sensor.json), three more checks run on those files; without it they are not registered.
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import replace

import numpy as np

from .suite import CHECKS, Outcome, Spec, check, figure, series

MODEL = 'public_rigs'
ENV = 'VANTAGE_PUBLIC_DATA'
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'public_data')
STATUSES = ('published', 'assumed')
TOL_LAYOUT_M = 0.02          # a sketch dimensioned to the centimetre, on up to three axes, plus two rounded heights
TOL_FRAMES_DEG = 3.0         # a hand-built rig's cameras against 'level and straight ahead'
TOL_YAW_DEG = 2.0            # stated mounting directions against one vehicle's calibration
TOL_FOCAL_FIXED = 0.05       # a fixed-focal lens's nominal focal length against a unit's calibration
TOL_FOCAL_VARIFOCAL = 0.05   # a hand-set varifocal lens's library entry (the mean setting of two units) against each
                             # unit's calibration: focal length, and the horizontal field with its distortion
TOL_LIBRARY = 0.05           # a library entry (the maker's documents) against a dataset paper's rounded figure
TOL_PX = 0.01                # the same numbers through two projections
TOL_BEAM_DEG = 1.5           # a lidar's nominal beam table against one unit's scans
RINGS_M = (20.0, 40.0, 80.0)     # where the cameras' ring round the car is checked closed
_cache: dict = {}


# ----------------------------------------------------------------------------- the published figures
def load(name: str) -> dict:
    """public_data/<name>.json ('kitti', 'nuscenes'), checked: every figure is 'published' with a source the file
    lists, or 'assumed'."""
    if name not in _cache:
        with open(os.path.join(DATA_DIR, name + '.json'), encoding='utf-8') as fh:
            doc = json.load(fh)
        for key, f in doc['figures'].items():
            sourced = f.get('status') != 'published' or f.get('source') in doc['sources']
            if f.get('status') not in STATUSES or not sourced:
                raise ValueError(f'{name}.json: {key} needs a status and, when published, a listed source')
        _cache[name] = doc
    return _cache[name]


def value(name: str, key: str):
    """A figure's value, whatever its status: an input of a rebuilt rig."""
    return load(name)['figures'][key]['value']


def published(name: str, key: str):
    """A figure's value, only if a source states it: what a check may compare with. An assumed figure raises."""
    f = load(name)['figures'][key]
    if f['status'] != 'published':
        raise ValueError(f'{name}.{key} is assumed, not published: it cannot be a reference')
    return f['value']


def kitti_reference() -> dict:
    """KITTI's published calibration of 2011-09-26 (public_data/kitti.json) in core.reference_rigs.read_kitti_calib's
    layout."""
    if 'kitti_calib' not in _cache:
        cal = load('kitti')['calibration']
        shapes = {'S': (2,), 'K': (3, 3), 'D': (5,), 'R': (3, 3), 'T': (3,), 'S_rect': (2,), 'R_rect': (3, 3),
                  'P_rect': (3, 4)}
        cams = {n: dict({k: np.array(c[k], float).reshape(s) for k, s in shapes.items()}, model='plumb_bob')
                for n, c in cal['cameras'].items()}
        _cache['kitti_calib'] = {'source': '2011_09_26', 'calib_time': cal.get('calib_time', ''), 'cameras': cams,
                                 'names': [], 'velo': {'R': np.array(cal['velo_to_cam']['R'], float).reshape(3, 3),
                                                       'T': np.array(cal['velo_to_cam']['T'], float)}}
    return _cache['kitti_calib']


KITTI_CAMS = (('00', 'Cam 0 (grey)', 'flir_fl2_14s3m', 'kitti_4mm_mono'),
              ('01', 'Cam 1 (grey)', 'flir_fl2_14s3m', 'kitti_4mm_mono'),
              ('02', 'Cam 2 (colour)', 'flir_fl2_14s3c', 'kitti_4mm'),
              ('03', 'Cam 3 (colour)', 'flir_fl2_14s3c', 'kitti_4mm'))


def nominal_kitti_project():
    """KITTI's rig as its paper describes it, its layout taking nothing from its calibration: the library's Flea2
    cameras (their lens entry is the one figure set from the calibration: core.lens.KITTI_LENS) at Fig. 3's height,
    baseline and colour-camera offset, the HDL-64E behind and above them by Fig. 3's
    dimensions; every sensor level and straight ahead. The assumed figures (public_data/kitti.json) fill what the
    paper leaves open: where the rig sits along the car, the Velodyne in line with camera 0, camera 3's place."""
    from ..core.project import Camera, Project, Sensor
    vx, vy = value('kitti', 'velodyne_x_m'), value('kitti', 'velodyne_y_m')
    h, b = published('kitti', 'camera_height_m'), published('kitti', 'stereo_baseline_m')
    off = published('kitti', 'colour_offset_m')
    x = vx + published('kitti', 'velodyne_to_camera_m')
    y = {'00': vy, '01': vy - b, '02': vy + off, '03': vy - b + value('kitti', 'cam3_inboard_m')}
    p = Project()
    p.name = 'kitti-nominal'
    v = p.variant
    v.name = 'KITTI as its paper describes it'
    for k, (n, name, mid, lid) in enumerate(KITTI_CAMS):
        v.cameras.append(Camera(tag=f'C{k}', name=name, slot=k, x=x, y=y[n], z=h, yaw=0.0, pitch=0.0, roll=0.0,
                                module_id=mid, lens_id=lid, port=k + 1, snap_normal=False))
    v.sensors.append(Sensor(tag='L1', name='Velodyne', kind='lidar', model_id='velodyne_hdl64e_s2', x=vx, y=vy,
                            z=published('kitti', 'velodyne_height_m'), yaw=0.0, pitch=0.0, roll=0.0))
    return p


# ----------------------------------------------------------------------------- projections, both ways
def vantage_pixels(project, cam, P):
    """Vehicle-frame points (N, 3) through Vantage's model of a camera: pixels as OpenCV and the datasets count them
    (centres at whole numbers), and which land in the image."""
    from ..core.analysis import camera_frames
    from ..core.lens import resolve
    it = resolve(project.module_for(cam), project.lens_for(cam))
    _, W2O = camera_frames(cam)
    u, v, _, ok = it.project_dirs((np.asarray(P, float) - cam.pos()) @ W2O.T)
    return np.stack([u, v], 1) - 0.5, ok


def kitti_file_pixels(calib, n, X_velo):
    """Velodyne points into rectified image n as KITTI's devkit documents it: y = P_rect_xx R_rect_00 (R | T) X.
    Returns the pixels and the depth along the rectified camera's axis."""
    cams = calib['cameras']
    R0 = cams[sorted(cams)[0]]['R_rect']
    x0 = np.asarray(X_velo, float) @ calib['velo']['R'].T + calib['velo']['T']
    y = np.c_[x0 @ (np.eye(3) if R0 is None else R0).T, np.ones(len(x0))] @ cams[n]['P_rect'].T
    return y[:, :2] / y[:, 2:], y[:, 2]


def nuscenes_file_pixels(row, X_ego):
    """Ego-frame points into a camera's image as the nuScenes devkit does it: into the sensor frame by −translation
    then the rotation transposed (the w-first quaternion written out here), then camera_intrinsic."""
    w, x, y, z = row['rotation']
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    xs = (np.asarray(X_ego, float) - row['translation']) @ R
    h = xs @ row['K'].T
    return h[:, :2] / h[:, 2:], xs[:, 2]


def _angle_deg(R) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))))


def _wrap(a) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def radtan_half_fields(K, D, size) -> tuple:
    """The field angles (degrees, left and right of the axis) a raw image's middle row reaches, from a calibration's
    K and radial-tangential D: the radial curve r(1 + k1 r² + k2 r⁴ + k3 r⁶), r = tan θ, inverted at the two edges
    (the tangential terms, a few pixels there, left out). nan where the edge lies beyond the curve's turning point."""
    k1, k2, _, _, k3 = (float(x) for x in D)
    r = np.linspace(0.0, 2.0, 200001)
    rd = r * (1 + r * r * (k1 + r * r * (k2 + r * r * k3)))
    stop = int(np.argmax(np.diff(rd) <= 0)) or len(r) - 1
    out = []
    for edge in ((K[0, 2] + 0.5) / K[0, 0], (float(size[0]) - K[0, 2] - 0.5) / K[0, 0]):
        i = int(np.searchsorted(rd[:stop], edge))
        out.append(math.degrees(math.atan(r[i])) if i < stop else float('nan'))
    return tuple(out)


def _centres(calib) -> dict:
    """Where each camera's centre and the Velodyne's origin lie in camera 00's frame before rectification (x right,
    y down, z forward, metres), from R_xx, T_xx (X_xx = R_xx X_00 + T_xx) and the Velodyne's T."""
    out = {n: -c['R'].T @ c['T'] for n, c in calib['cameras'].items()}
    out['velodyne'] = np.asarray(calib['velo']['T'], float)
    return out


def _nominal_kitti_calib(ctx) -> dict:
    """The paper's rig written out by Vantage's KITTI exporter and read back: what Vantage says the calibration files
    of that rig hold."""
    if 'public_kitti_nominal' not in ctx.cache:
        from ..core import exporters as ex, reference_rigs as RR
        d = os.path.join(ctx.tmp(), 'public_kitti_nominal')
        ex.export(['kitti_calib'], nominal_kitti_project(), None, ex.ExportOptions(out_dir=d, engine=ctx.engine))
        ctx.cache['public_kitti_nominal'] = RR.read_kitti_calib(os.path.join(d, 'kitti'))
    return ctx.cache['public_kitti_nominal']


# ============================================================================ KITTI
@check('public_rigs.kitti_layout', MODEL, 'KITTI: the paper\'s sketch against the calibration\'s positions',
       'largest distance, in metres, between where a sensor sits relative to camera 0 in a rig rebuilt from the KITTI '
       'paper\'s set-up sketch (0.54 m baseline, colour camera 0.06 m beside, Velodyne 0.27 m behind and 1.73 − 1.65 m '
       'above; written with Vantage\'s KITTI exporter, read back) and where the dataset\'s calibration puts it: grey '
       'camera 1, colour camera 2 and the Velodyne',
       'KITTI\'s calibration of 2011-09-26 (calib_cam_to_cam.txt R, T; calib_velo_to_cam.txt T): −RᵀT per camera, '
       'written out in the check', TOL_LAYOUT_M, 'm', refs=('kitti2013', 'kitti_calib'))
def _kitti_layout(ctx):
    nom, ref = _centres(_nominal_kitti_calib(ctx)), _centres(kitti_reference())
    rows = {k: {'sketch_m': [round(float(x), 4) for x in nom[k]], 'calibration_m': [round(float(x), 4) for x in ref[k]],
                'apart_mm': round(float(np.linalg.norm(nom[k] - ref[k])) * 1000, 1)} for k in ('01', '02', '03',
                                                                                              'velodyne')}
    rows['03']['note'] = 'camera 3\'s place is assumed, not in the sketch as encoded: reported, not judged'
    P = kitti_reference()['cameras']
    f = P['00']['P_rect'][0, 0]
    detail = {'frame': 'camera 0 before rectification: x right, y down, z forward', 'sensors': rows,
              'baseline_m': {'paper': published('kitti', 'stereo_baseline_m'),
                             'calibration grey pair': round(float(np.linalg.norm(ref['01'])), 4),
                             'rectified grey pair (−P_rect_01[0,3] / f)': round(float(-P['01']['P_rect'][0, 3] / f), 4),
                             'rectified colour pair': round(float((P['02']['P_rect'][0, 3] - P['03']['P_rect'][0, 3])
                                                                  / f), 4)},
              'assumed': 'the Velodyne in line with camera 0 (the sketch gives no lateral dimension for it)'}
    err = max(float(np.linalg.norm(nom[k] - ref[k])) for k in ('01', '02', 'velodyne'))
    return Outcome(err, detail, note='Shows that a rig entered from a paper\'s sketch lands within the sketch\'s '
                                     'rounding of the measured calibration, through Vantage\'s frames and its KITTI '
                                     'writer. Does not show the calibration itself is right, or anything about a rig '
                                     'whose sketch is less careful.')


@check('public_rigs.kitti_frames', MODEL, 'KITTI: Vantage\'s exported rotations against the calibration\'s',
       'largest angle, in degrees, between a rotation Vantage\'s KITTI exporter writes for the rebuilt rig (every '
       'sensor level and straight ahead: R_01, R_02, R_03 and the Velodyne-to-camera R) and the same matrix in the '
       'dataset\'s calibration; an axis or sign convention that differed would show as 90° or more',
       'KITTI\'s calibration of 2011-09-26: R_xx of calib_cam_to_cam.txt and R of calib_velo_to_cam.txt',
       TOL_FRAMES_DEG, 'deg', refs=('kitti2013', 'kitti_calib'))
def _kitti_frames(ctx):
    nom, ref = _nominal_kitti_calib(ctx), kitti_reference()
    e = {f'R_{n}': _angle_deg(ref['cameras'][n]['R'] @ nom['cameras'][n]['R'].T) for n in ('01', '02', '03')}
    e['velo_to_cam R'] = _angle_deg(ref['velo']['R'] @ nom['velo']['R'].T)
    return Outcome(max(e.values()), {'angle_deg': {k: round(v, 3) for k, v in e.items()},
                                     'nominal velo_to_cam R': nom['velo']['R'].round(6).tolist()},
                   note='Shows that Vantage\'s camera and lidar axes and its KITTI files follow the dataset\'s '
                        'conventions (the residual is the real rig\'s mounting: its cameras toe by up to 2°). Does '
                        'not show how well a real rig holds its nominal angles.')


def _depth_error(f_px, baseline_m, z=20.0, disparity_px=0.25) -> float:
    return z * z * disparity_px / (f_px * baseline_m)


@check('public_rigs.kitti_focal', MODEL,
       'KITTI: the library lens through the lens model against the calibrated focal lengths and fields',
       'largest relative difference between what Vantage\'s lens model gives the library\'s KITTI cameras (the lens '
       'entries set from this calibration: one focal length for the two grey cameras, one for the two colour ones, '
       'and one mean radial curve, on the Flea2\'s 4.65 µm pixels) and each camera\'s own calibration: fx, fy (K_00 '
       'to K_03) and the horizontal field of the 1392 px image with its distortion (D_00 to D_03)',
       'KITTI\'s calibration of 2011-09-26 (K_xx, D_xx); the lens is a 4–8 mm varifocal set by hand (KITTI\'s set-up '
       'page), so the four units differ; the paper\'s nominal 4 mm is reported beside it', TOL_FOCAL_VARIFOCAL,
       'relative', refs=('kitti2013', 'kitti_calib', 'kitti_setup'))
def _kitti_focal(ctx):
    from ..core.lens import model_fov, resolve
    p, ref = nominal_kitti_project(), kitti_reference()
    w, h = published('kitti', 'raw_image_px')
    pm = published('kitti', 'pixel_um') * 1e-3
    rows, errs, xs, f_nom, f_cal = {}, [], [], [], []
    f_paper = published('kitti', 'lens_focal_mm') / pm          # the paper's nominal 4 mm, for the record
    for k, cam in enumerate(p.variant.cameras):
        n = KITTI_CAMS[k][0]
        m, ln = p.module_for(cam), p.lens_for(cam)
        f = float(resolve(m, ln).f_px)
        c = ref['cameras'][n]
        fx, fy = float(c['K'][0, 0]), float(c['K'][1, 1])
        left, right = radtan_half_fields(c['K'], c['D'], c['S'])
        hv = model_fov(replace(m, width_px=int(w), height_px=int(h)), ln)
        rows[f'cam {n}'] = {'model_f_px': round(f, 2), 'calibrated_fx_px': fx, 'calibrated_fy_px': fy,
                            'calibrated_focal_mm': round(fx * pm, 3), 'model_low_by': round((fx - f) / fx, 4),
                            'model_h_field_deg': round(hv[0], 2), 'calibrated_h_field_deg': round(left + right, 2),
                            'model_v_field_deg': round(hv[1], 2),
                            'paper_4mm_low_by': round((fx - f_paper) / fx, 4)}
        errs += [abs(f - fx) / fx, abs(f - fy) / fy, abs(hv[0] - (left + right)) / (left + right)]
        xs.append(k)
        f_nom.append(f)
        f_cal.append(fx)
    fr = float(ref['cameras']['00']['P_rect'][0, 0])
    wr = float(ref['cameras']['00']['S_rect'][0])
    b_cal = float(np.linalg.norm(_centres(ref)['01']))
    b_rect = float(-ref['cameras']['01']['P_rect'][0, 3] / fr)
    detail = {'cameras': rows,
              'paper': {'nominal_focal_px': round(f_paper, 2),
                        'nominal_h_field_deg': round(2 * math.degrees(math.atan(w / 2 / f_paper)), 2),
                        'opening_angle_deg': published('kitti', 'opening_angle_deg'),
                        'roi_vertical_deg': published('kitti', 'roi_vertical_deg'),
                        'lens_range_mm': published('kitti', 'lens_range_mm')},
              'rectified': {'f_px': fr, 'h_field_deg': round(2 * math.degrees(math.atan(wr / 2 / fr)), 2)},
              'stereo_depth_error_at_20m_m (0.25 px)': {
                  'paper (4 mm, paper baseline)': round(_depth_error(f_paper,
                                                                     published('kitti', 'stereo_baseline_m')), 3),
                  'model (library lens, paper baseline)': round(_depth_error(
                      f_nom[0], published('kitti', 'stereo_baseline_m')), 3),
                  'calibration, raw': round(_depth_error(f_cal[0], b_cal), 3),
                  'calibration, rectified': round(_depth_error(fr, b_rect), 3)}}
    fig = figure('KITTI: focal length, lens model against calibration', 'camera', 'focal length, px',
                 [series('library lens / 4.65 µm', xs, f_nom), series('calibration fx', xs, f_cal, 'points'),
                  series('the paper\'s 4 mm', xs, [f_paper] * len(xs))])
    return Outcome(max(errs), detail, fig,
                   note='The library lens was set from this calibration (the mean of each camera pair, one radial '
                        'curve for all four), so this is not an independent test of it: it shows how far one entry '
                        'stands from the four hand-set units (4.2 to 4.6 mm) in focal length and in the horizontal '
                        'field with its barrel distortion, and that the entry comes through the lens model unchanged. '
                        'The finding it replaces stays in the detail: the paper\'s nominal 4 mm is 5 to 13 % short '
                        'and, without distortion, 5 to 13° narrow. Does not show the model fits a lens once its unit '
                        'calibration is loaded: that is the lens checks\' job.')


@check('public_rigs.kitti_projection', MODEL, 'KITTI: the calibration read into a project projects as the devkit does',
       'largest pixel distance between where a Velodyne point lands in a rectified image through the dataset\'s '
       'calibration by the devkit\'s formula and where the project Vantage builds from the same files puts it (its '
       'cameras\' positions, yaw, pitch and roll and their lenses), all four cameras, points 4 to 80 m ahead',
       'KITTI raw data devkit: y = P_rect_xx R_rect_00 (R | T) X, written out in the check, on the calibration of '
       '2011-09-26', TOL_PX, 'px', refs=('kitti2013', 'kitti_calib'), cost='cheap')
def _kitti_projection(ctx):
    from ..core import reference_rigs as RR
    cal = kitti_reference()
    err, rows = _kitti_reprojection(cal, RR.kitti_project(cal), ctx.rng('public_rigs.kitti_projection'))
    return Outcome(err, {'px': rows, 'calib_time': cal['calib_time']},
                   note='Shows that the importer and Vantage\'s camera frames reproduce the dataset\'s own projection '
                        'on its real calibration. Both sides read the same numbers: it does not show the calibration '
                        'matches the images.')


def _kitti_reprojection(cal, project, rng, n=400):
    X = np.c_[rng.uniform(4.0, 80.0, n), rng.uniform(-1.0, 1.0, n), rng.uniform(-0.25, 0.12, n)]
    X[:, 1:] *= X[:, :1]                                    # a fan ahead of the Velodyne: ±45° across, −14° to +7°
    off = project.variant.sensors[0].pos() if project.variant.sensors else np.zeros(3)
    worst, rows = 0.0, {}
    for cam, n_id in zip(project.variant.cameras, sorted(cal['cameras'])):
        uv_file, depth = kitti_file_pixels(cal, n_id, X)
        w, h = cal['cameras'][n_id]['S_rect']
        inside = (depth > 0.5) & (uv_file[:, 0] > 0) & (uv_file[:, 0] < w - 1) & (uv_file[:, 1] > 0) & \
            (uv_file[:, 1] < h - 1)
        uv, ok = vantage_pixels(project, cam, X + off)
        if not inside.any() or not ok[inside].all():
            raise ValueError(f'camera {n_id}: points the file puts in the image are not in Vantage\'s')
        e = float(np.linalg.norm(uv[inside] - uv_file[inside], axis=1).max())
        rows[f'cam {n_id}'] = {'points': int(inside.sum()), 'largest_px': round(e, 9)}
        worst = max(worst, e)
    return worst, rows


# ============================================================================ nuScenes
NUSCENES_NARROW = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')


def _nuscenes_project(ctx):
    """The published nuScenes calibration read into a project by the importer (no body: geometry only)."""
    if 'public_nuscenes' not in ctx.cache:
        from ..core import reference_rigs as RR
        rows = RR.nuscenes_reference_rows()
        ctx.cache['public_nuscenes'] = (rows, RR.nuscenes_project(rows))
    return ctx.cache['public_nuscenes']


@check('public_rigs.nuscenes_focal', MODEL,
       'nuScenes: the 5.5 mm lens through the lens model against the calibrated focal lengths',
       'largest relative difference between the focal length in pixels Vantage\'s lens model gives the library\'s '
       'nuScenes camera (the 5.5 mm lens on the Basler acA1600-60gc\'s 4.5 µm pixels) and fx of the five front and '
       'side cameras in the dataset\'s calibration',
       'nuScenes v1.0-mini calibrated_sensor.json, first calibration set: camera_intrinsic of CAM_FRONT, '
       'CAM_FRONT_LEFT/RIGHT and CAM_BACK_LEFT/RIGHT', TOL_FOCAL_FIXED, 'relative',
       refs=('nuscenes2020', 'nuscenes_calib', 'fong2025'))
def _nuscenes_focal(ctx):
    from ..core.lens import model_fov, resolve
    from ..core.project import Project
    rows, _ = _nuscenes_project(ctx)
    p = Project()
    m, ln = p.modules['basler_aca1600_60gc'], p.lenses['nuscenes_5_5mm']
    f = float(resolve(m, ln).f_px)
    w, h = published('nuscenes', 'image_px')
    hv = model_fov(replace(m, width_px=int(w), height_px=int(h)), ln)
    out, errs, fxs = {}, [], []
    for r in rows:
        if r['channel'] not in NUSCENES_NARROW:
            continue
        fx = float(r['K'][0, 0])
        out[r['channel']] = {'calibrated_fx_px': fx, 'model_low_by': round((fx - f) / fx, 4),
                             'calibrated_h_field_deg': round(2 * math.degrees(math.atan(w / 2 / fx)), 2),
                             'calibrated_diagonal_deg': round(2 * math.degrees(math.atan(math.hypot(w, h) / 2 / fx)),
                                                              2)}
        errs.append(abs(f - fx) / fx)
        fxs.append(fx)
    back = next(r for r in rows if r['channel'] == 'CAM_BACK')
    detail = {'model_f_px': round(f, 2), 'model_h_field_deg': round(hv[0], 2), 'model_diagonal_deg': round(hv[2], 2),
              'stated_fov_deg': published('nuscenes', 'camera_fov_deg'), 'cameras': out,
              'CAM_BACK': {'calibrated_fx_px': float(back['K'][0, 0]),
                           'calibrated_h_field_deg': round(2 * math.degrees(math.atan(w / 2 / back['K'][0, 0])), 2),
                           'stated_fov_deg': published('nuscenes', 'rear_camera_fov_deg'),
                           'note': 'left out: its lens is not published, so the model has nothing to predict from'}}
    xs = list(range(len(fxs)))
    fig = figure('nuScenes: focal length, lens model against calibration', 'camera (front, front left/right, back '
                 'left/right in the file\'s order)', 'focal length, px',
                 [series('lens model (5.5 mm / 4.5 µm)', xs, [f] * len(xs)),
                  series('calibration fx', xs, fxs, 'points')])
    return Outcome(max(errs), detail, fig,
                   note='Shows a fixed lens\'s nominal focal length is within 4 % of five calibrated units (the model '
                        'is the short side: the field it gives is about 2° wide). Does not cover the rear camera, and '
                        'says nothing about distortion: the released images are already undistorted.')


@check('public_rigs.nuscenes_mounting', MODEL, 'nuScenes: the stated camera directions against the calibration\'s',
       'largest difference, in degrees, between a camera\'s stated direction (front 0°, the side cameras offset by '
       '55°: ±55° and ±110°, rear 180°) and the yaw Vantage gives it from the calibration\'s quaternion, six '
       'cameras; a left/right or handedness slip would show as 110° or more',
       'nuScenes website, camera orientation (55° offsets); calibrated_sensor.json rotations of the first '
       'calibration set', TOL_YAW_DEG, 'deg', refs=('nuscenes2020', 'nuscenes_calib'))
def _nuscenes_mounting(ctx):
    _, p = _nuscenes_project(ctx)
    want = published('nuscenes', 'camera_directions_deg')
    rows = {c.name: {'stated_deg': want[c.name], 'yaw_deg': round(c.yaw, 3), 'pitch_deg': round(c.pitch, 3),
                     'roll_deg': round(c.roll, 3), 'off_deg': round(abs(_wrap(c.yaw - want[c.name])), 3)}
            for c in p.variant.cameras}
    return Outcome(max(r['off_deg'] for r in rows.values()), {'cameras': rows, 'yaw': 'positive to the left'},
                   note='Shows that Vantage reads the dataset\'s rotations into the directions its makers state, to '
                        'within one vehicle\'s mounting (1.4°). Does not judge pitch or roll: the makers state none, '
                        'so they are only reported.')


def _ring(centre, radius, z, step=0.25):
    az = np.arange(0.0, 360.0, step)
    a = np.radians(az)
    return az, np.c_[centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a), np.full(len(a), z)]


def _runs_deg(mask, step) -> float:
    return float(np.count_nonzero(mask) * step)


@check('public_rigs.nuscenes_surround', MODEL, 'nuScenes: the six cameras close the ring round the car',
       'degrees of a ring round the car, 1 m above the road at 20, 40 and 80 m, that no camera of the calibrated '
       'nuScenes rig sees through Vantage\'s projection (each camera\'s own calibrated lens over 1600 × 900; no body), '
       'the largest of the three; the paper states a full 360° field of view',
       'Caesar et al. 2020, abstract: 6 cameras, 5 radars and 1 lidar, "all with full 360 degree field of view"',
       0.0, 'deg', refs=('nuscenes2020', 'nuscenes_calib'))
def _nuscenes_surround(ctx):
    _, p = _nuscenes_project(ctx)
    cams = p.variant.cameras
    centre = np.mean([c.pos() for c in cams], axis=0)
    step = 0.25

    def seen(radius):
        az, P = _ring(centre, radius, 1.0, step)
        return az, np.stack([vantage_pixels(p, c, P)[1] for c in cams])
    open_deg, overlap = {}, {}
    for radius in RINGS_M:
        az, s = seen(radius)
        open_deg[f'{radius:g} m'] = _runs_deg(~s.any(0), step)
    az, s = seen(40.0)
    order = sorted(range(len(cams)), key=lambda i: cams[i].yaw % 360.0)
    for a, b in zip(order, order[1:] + order[:1]):
        overlap[f'{cams[a].name} / {cams[b].name}'] = _runs_deg(s[a] & s[b], step)
    near = next((r for r in np.arange(2.0, 40.0, 0.5) if not (~seen(r)[1].any(0)).any()), None)
    nearest = float(near) if near is not None else None
    r0 = np.arange(2.0, (nearest or 40.0) + 0.5, 0.5)
    gap = [_runs_deg(~seen(r)[1].any(0), step) for r in r0]
    fig = figure('nuScenes cameras: the part of the ring no camera sees', 'distance from the middle of the cameras, m',
                 'unseen, degrees', [series('unseen', r0, gap)])
    return Outcome(max(open_deg.values()),
                   {'unseen_deg': open_deg, 'overlap_at_40m_deg': overlap, 'ring_closed_from_m': nearest,
                    'centre_m': [round(float(x), 3) for x in centre[:2]],
                    'stated': 'front and side cameras 70°, rear 110° (axis not stated); the calibrated fields are '
                              'about 65° and 89° across'},
                   fig, note='Shows Vantage\'s geometry agrees with the makers\' claim from 20 m out, with a few '
                             'degrees shared between neighbours. Closer in the ring is open: behind the rear quarters '
                             'the cameras\' fields meet only some metres from the car (ring_closed_from_m). No body is '
                             'modelled, so nothing here is about occlusion.')


@check('public_rigs.nuscenes_radar_ring', MODEL, 'nuScenes: the five radars close the ring round the car',
       'degrees of a ring round the car at 15 m, at the radars\' height, that lies in no radar\'s field by Vantage\'s '
       'sensor model: the library\'s ARS 408-21 zones (the maker\'s datasheet) at the mounting poses of the dataset\'s '
       'calibration; the paper states a full 360° field of view',
       'Caesar et al. 2020, abstract: 5 radars "with full 360 degree field of view"; calibrated_sensor.json radar '
       'poses', 0.0, 'deg', refs=('nuscenes2020', 'nuscenes_calib'))
def _nuscenes_radar_ring(ctx):
    from ..core import sensors as S
    _, p = _nuscenes_project(ctx)
    rad = [s for s in p.variant.sensors if s.kind == 'radar']
    centre = np.mean([s.pos() for s in rad], axis=0)
    step, out = 0.25, {}
    for radius in (15.0, 50.0, 100.0):
        _, P = _ring(centre, radius, float(centre[2]), step)
        s = np.stack([S.in_field(r, p.sensor_models[r.model_id], P) for r in rad])
        out[f'{radius:g} m'] = _runs_deg(~s.any(0), step)
    m = p.sensor_models[rad[0].model_id]
    return Outcome(out['15 m'], {'outside_every_field_deg': out, 'zones (range m, ± azimuth °, ± elevation °)': m.zones,
                                 'yaw_deg': {r.name: round(r.yaw, 2) for r in rad}},
                   note='Shows the claim holds inside the radar\'s ±60° short-range zone (to 20 m). Farther out '
                        'Vantage finds the ring open, as the datasheet zones say it must be: ±45° to 70 m leaves a '
                        'sliver between the front and right radars, and beyond 70 m only the ±9° beams remain '
                        '(outside_every_field_deg). No bumper, body or target size is modelled here.')


@check('public_rigs.nuscenes_projection', MODEL,
       'nuScenes: the calibration read into a project projects as the devkit does',
       'largest pixel distance between where a point lands in a camera\'s image through its calibrated_sensor row the '
       'way the nuScenes devkit does it and where the project Vantage builds from the same rows puts it (the camera\'s '
       'position, yaw, pitch and roll and its lens), six cameras, points 3 to 80 m out',
       'nuScenes devkit convention: into the sensor frame by −translation and the w-first quaternion transposed, then '
       'camera_intrinsic, written out in the check, on the first v1.0-mini calibration set', TOL_PX, 'px',
       refs=('nuscenes2020', 'nuscenes_calib'))
def _nuscenes_projection(ctx):
    rows, p = _nuscenes_project(ctx)
    err, out = _nuscenes_reprojection(rows, p, ctx.rng('public_rigs.nuscenes_projection'))
    return Outcome(err, {'px': out},
                   note='Shows that the importer and Vantage\'s camera frames reproduce the dataset\'s own projection '
                        'on its real calibration. Both sides read the same numbers: it does not show the calibration '
                        'matches the images.')


def _nuscenes_reprojection(rows, project, rng, image_size=(1600, 900), n=400):
    by = {}
    for r in rows:                                          # the project holds each channel's first row
        by.setdefault(r['channel'], r)
    worst, out = 0.0, {}
    for cam in project.variant.cameras:
        r = by[cam.name]
        size = (r['distortion'] or {}).get('image_size') or image_size
        d = rng.normal(size=(4 * n, 3))
        X = cam.pos() + d / np.linalg.norm(d, axis=1)[:, None] * rng.uniform(3.0, 80.0, 4 * n)[:, None]
        uv_file, depth = nuscenes_file_pixels(r, X)
        inside = (depth > 0.5) & (uv_file[:, 0] > 0) & (uv_file[:, 0] < size[0] - 1) & (uv_file[:, 1] > 0) & \
            (uv_file[:, 1] < size[1] - 1)
        uv, ok = vantage_pixels(project, cam, X)
        if not inside.any() or not ok[inside].all():
            raise ValueError(f'{cam.name}: points the file puts in the image are not in Vantage\'s')
        e = float(np.linalg.norm(uv[inside] - uv_file[inside], axis=1).max())
        out[cam.name] = {'points': int(inside.sum()), 'largest_px': round(e, 9)}
        worst = max(worst, e)
    return worst, out


# ============================================================================ the lidar and radar library
@check('public_rigs.sensor_library', MODEL,
       'The datasets\' lidars and radar: library entries against the papers\' figures',
       'largest relative difference between a figure of Vantage\'s sensor library (from the makers\' documents) and '
       'the same figure as the dataset\'s paper or website gives it: the HDL-64E\'s vertical field, point rate and '
       'range (KITTI); the HDL-32E\'s vertical field and its points per ring at 20 Hz, and the ARS 408-21\'s range '
       '(nuScenes)',
       'Geiger et al. 2013, Sec. II (26.8°, ~1.3 million points/s, 120 m); nuScenes website (+10° to −30°, 1080 ± 10 '
       'points per ring, radar up to 250 m)', TOL_LIBRARY, 'relative', refs=('kitti2013', 'nuscenes2020'))
def _sensor_library(ctx):
    from ..core.project import Project
    sm = Project().sensor_models
    h64, h32, ars = sm['velodyne_hdl64e_s2'], sm['velodyne_hdl32e'], sm['conti_ars408_21']
    lo, hi = published('nuscenes', 'lidar_vertical_fov_deg')
    rate = published('nuscenes', 'lidar_rate_hz')
    pairs = {
        'HDL-64E vertical field, deg': (h64.v_fov()[1] - h64.v_fov()[0], published('kitti', 'lidar_vertical_fov_deg')),
        'HDL-64E points per second': (h64.pps(), published('kitti', 'lidar_points_per_s')),
        'HDL-64E range, m': (h64.range_max_m, published('kitti', 'lidar_range_m')),
        'HDL-64E beams': (h64.n_channels(), published('kitti', 'lidar_beams')),
        'HDL-32E vertical field, deg': (h32.v_fov()[1] - h32.v_fov()[0], hi - lo),
        'HDL-32E beams': (h32.n_channels(), published('nuscenes', 'lidar_beams')),
        f'HDL-32E points per ring at {rate:g} Hz': (h32.pps() / h32.n_channels() / rate,
                                                    published('nuscenes', 'lidar_points_per_ring')),
        'ARS 408-21 range, m': (ars.max_range(), published('nuscenes', 'radar_range_m')),
    }
    rows = {k: {'library': round(float(a), 3), 'dataset': b, 'relative': round(abs(a - b) / abs(b), 4)}
            for k, (a, b) in pairs.items()}
    frame = h64.pps() / h64.rate_hz
    return Outcome(max(r['relative'] for r in rows.values()),
                   {'figures': rows,
                    'KITTI points per frame': {'library, every shot returning': round(frame),
                                               'paper, average': published('kitti', 'lidar_points_per_frame'),
                                               'share returning': round(published('kitti', 'lidar_points_per_frame')
                                                                        / frame, 3)}},
                   note='Catches a wrong library entry. The papers mostly repeat the makers\' nominal figures, so this '
                        'is a cross-reading of documents, not a measurement of the sensors; the real-scan check '
                        '(VANTAGE_PUBLIC_DATA) is the one that looks at data.')


# ============================================================================ the user's own files
def find_public_data(root) -> dict:
    """What a folder holds, looked for up to three levels down: {'kitti': folder of calib_cam_to_cam.txt with
    calib_velo_to_cam.txt, 'scans': sorted KITTI velodyne_points/data/*.bin of the first drive found, 'nuscenes':
    folder of calibrated_sensor.json with sensor.json}; a key is None or [] when it is not there. The first match in
    sorted order wins."""
    out = {'kitti': None, 'scans': [], 'nuscenes': None}
    if not root or not os.path.isdir(root):
        return out
    pats = [os.path.join(root, *(['*'] * k)) for k in range(4)]
    for pat in pats:
        if out['kitti'] is None:
            hit = sorted(f for f in glob.glob(os.path.join(pat, 'calib_cam_to_cam.txt'))
                         if os.path.isfile(os.path.join(os.path.dirname(f), 'calib_velo_to_cam.txt')))
            out['kitti'] = os.path.dirname(hit[0]) if hit else None
        if out['nuscenes'] is None:
            hit = sorted(f for f in glob.glob(os.path.join(pat, 'calibrated_sensor.json'))
                         if os.path.isfile(os.path.join(os.path.dirname(f), 'sensor.json')))
            out['nuscenes'] = os.path.dirname(hit[0]) if hit else None
        if not out['scans']:
            drives = sorted(glob.glob(os.path.join(pat, 'velodyne_points', 'data')))
            out['scans'] = sorted(glob.glob(os.path.join(drives[0], '*.bin'))) if drives else []
    return out


def kitti_files_outcome(folder, rng) -> Outcome:
    """A KITTI calibration folder read into a project, projected both ways; the detail says how the files differ from
    the published calibration the other checks use."""
    from ..core import reference_rigs as RR
    cal = RR.read_kitti_calib(folder)
    if cal['velo'] is None or any(c['P_rect'] is None for c in cal['cameras'].values()):
        raise RR.CalibFileError('the folder needs calib_velo_to_cam.txt and a P_rect line per camera')
    err, rows = _kitti_reprojection(cal, RR.kitti_project(cal), rng)
    ref = kitti_reference()
    same = all(n in ref['cameras'] and np.allclose(c['P_rect'], ref['cameras'][n]['P_rect'], rtol=0, atol=1e-9)
               for n, c in cal['cameras'].items())
    first = cal['cameras'][sorted(cal['cameras'])[0]]['P_rect']
    return Outcome(err, {'px': rows, 'calib_time': cal['calib_time'], 'cameras': len(cal['cameras']),
                         'rectified_f_px': float(first[0, 0]),
                         'same_as_the_published_2011_09_26': bool(same)},
                   note='The files are the user\'s: the result says the importer and Vantage\'s frames reproduce the '
                        'devkit\'s projection on them, nothing about the files\' own accuracy.')


def nuscenes_files_outcome(folder, rng) -> Outcome:
    """nuScenes tables read into a project (the first calibration), projected both ways."""
    from ..core import reference_rigs as RR
    rows = RR.read_nuscenes_calib(folder)
    p = RR.nuscenes_project(rows)
    if not p.variant.cameras:
        raise RR.CalibFileError('the tables hold no camera row')
    err, out = _nuscenes_reprojection(rows, p, rng)
    return Outcome(err, {'px': out, 'calibrations_in_the_file': RR.nuscenes_calibrations(rows),
                         'cameras': len(p.variant.cameras), 'lidars_and_radars': len(p.variant.sensors)},
                   note='The first calibration of the file. Says the importer and Vantage\'s frames reproduce the '
                        'devkit\'s projection on it, nothing about the files\' own accuracy.')


def kitti_scans_outcome(folder, scans, quick=False) -> Outcome:
    """Real Velodyne scans against the lidar library's beam table and, through the calibration read into a project,
    against where Vantage says the lidar's points end in the camera image."""
    from ..core import reference_rigs as RR
    cal = RR.read_kitti_calib(folder)
    p = RR.kitti_project(cal)
    lid = p.variant.sensors[0]
    model = p.sensor_models[lid.model_id]
    lo, hi = model.v_fov()
    n_id = '02' if '02' in cal['cameras'] else sorted(cal['cameras'])[0]
    cam = p.variant.cameras[sorted(cal['cameras']).index(n_id)]
    w, h = cal['cameras'][n_id]['S_rect']
    use = scans[::max(len(scans) // (4 if quick else 12), 1)][:4 if quick else 12]
    tops, bots, counts, rows_top, in_image = [], [], [], [], []
    for f in use:
        X = np.fromfile(f, '<f4')
        X = X[:len(X) // 4 * 4].reshape(-1, 4)[:, :3].astype(float)
        r = np.linalg.norm(X, axis=1)
        X, r = X[r > 0.5], r[r > 0.5]
        el = np.degrees(np.arcsin(np.clip(X[:, 2] / r, -1, 1)))
        far = r > 10.0                              # the lasers sit off the origin: near points read up to a degree off
        tops.append(float(np.percentile(el[far], 99.5)))
        bots.append(float(np.percentile(el, 0.5)))
        counts.append(len(X))
        uv, depth = kitti_file_pixels(cal, n_id, X)
        ok = (depth > 2.0) & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
        in_image.append(int(ok.sum()))
        mid = ok & (np.abs(uv[:, 0] - w / 2) < w / 8) & (depth > 10.0)
        if mid.sum() > 50:
            rows_top.append(float(np.percentile(uv[mid, 1], 0.5)))
    if not tops:
        raise ValueError('no scan could be read')
    top, bot = float(np.median(tops)), float(np.median(bots))
    # where Vantage puts the highest beam in the image: a point 30 m ahead on it, through the imported camera
    a = math.radians(hi)
    uv_hi, _ = vantage_pixels(p, cam, lid.pos() + 30.0 * np.array([[math.cos(a), 0.0, math.sin(a)]]))
    frame = model.pps() / model.rate_hz
    detail = {'scans': len(use), 'drive': os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(use[0])))),
              'elevation_deg': {'library lowest beam': lo, 'scans, 0.5 % of returns below': round(bot, 2),
                                'library highest beam': hi,
                                'scans, 99.5 % of returns beyond 10 m below': round(top, 2)},
              'points_per_frame': {'scans, mean': round(float(np.mean(counts))), 'library, every shot returning':
                                   round(frame), 'share returning': round(float(np.mean(counts)) / frame, 3)},
              f'image {n_id}': {'points in the image per scan, mean': round(float(np.mean(in_image))),
                                'share of pixels with a point': round(float(np.mean(in_image)) / (w * h), 4),
                                'highest lidar row, scans (middle quarter, beyond 10 m)':
                                    round(float(np.median(rows_top)), 1) if rows_top else None,
                                'highest lidar row, Vantage (top beam at 30 m)': round(float(uv_hi[0, 1]), 1),
                                'rows': int(h)}}
    return Outcome(max(abs(top - hi), abs(bot - lo)), detail,
                   note='Real scans: shows how far one unit\'s beams lie from the manual\'s nominal table that the '
                        'library holds (each HDL-64E has its own angles), and what that does to the image rows the '
                        'lidar reaches. A few frames of one drive; the percentiles are of returns, so beams that hit '
                        'nothing do not count.')


def file_check_specs(root) -> list:
    """The checks VANTAGE_PUBLIC_DATA adds for what the folder holds (Spec objects, not registered here); a folder
    with none of the files gives one check that fails and says what was looked for."""
    found = find_public_data(root)
    out = []

    def add(cid, title, quantity, reference, tol, unit, refs, fn, cost='cheap'):
        out.append(Spec(cid, MODEL, title, quantity, reference, float(tol), unit, tuple(refs), fn, cost))
    if found['kitti']:
        add('public_rigs.kitti_files', f'Your KITTI calibration ({ENV}) read into a project',
            'largest pixel distance between where a Velodyne point lands in a rectified image through your '
            'calibration files by the devkit\'s formula and where the project Vantage builds from them puts it, every '
            'camera', 'KITTI raw data devkit: y = P_rect_xx R_rect_00 (R | T) X on the files given', TOL_PX, 'px',
            ('kitti2013',), lambda ctx, d=found['kitti']: kitti_files_outcome(d, ctx.rng('public_rigs.kitti_files')))
        if found['scans']:
            add('public_rigs.kitti_scans', f'Your KITTI Velodyne scans ({ENV}) against the lidar library',
                'larger of the two differences, in degrees, between the HDL-64E beam table\'s highest and lowest '
                'elevation in Vantage\'s library and the elevations real scans reach (the 99.5th percentile of returns '
                'beyond 10 m, the 0.5th of all), up to twelve scans of the first drive found',
                'the scans given (velodyne_points/data/*.bin: x, y, z, reflectance as 32-bit floats)', TOL_BEAM_DEG,
                'deg', ('kitti2013',),
                lambda ctx, d=found['kitti'], s=found['scans']: kitti_scans_outcome(d, s, ctx.quick), 'study')
    if found['nuscenes']:
        add('public_rigs.nuscenes_files', f'Your nuScenes calibration ({ENV}) read into a project',
            'largest pixel distance between where a point lands in a camera\'s image through its calibrated_sensor '
            'row the way the nuScenes devkit does it and where the project Vantage builds from your tables puts it, '
            'every camera of the first calibration',
            'nuScenes devkit convention on the tables given (calibrated_sensor.json, sensor.json)', TOL_PX, 'px',
            ('nuscenes2020',),
            lambda ctx, d=found['nuscenes']: nuscenes_files_outcome(d, ctx.rng('public_rigs.nuscenes_files')))
    if not out:
        def missing(ctx, root=root):
            raise FileNotFoundError(f'{ENV} holds no calib_cam_to_cam.txt with calib_velo_to_cam.txt and no '
                                    'calibrated_sensor.json with sensor.json (looked three folders deep)')
        add('public_rigs.public_data', f'{ENV} holds calibration files',
            'whether the folder the variable names holds a KITTI or a nuScenes calibration to check',
            'the files\' documented names', 0.0, 'files', ('kitti2013', 'nuscenes2020'), missing)
    return out


def register_file_checks(root=None) -> list:
    """Register the file checks for root (default: the VANTAGE_PUBLIC_DATA variable; nothing when it is not set).
    Called once when this module is imported, so the variable is read when the suite is first asked for its checks."""
    root = os.environ.get(ENV, '') if root is None else root
    if not root:
        return []
    new = [s for s in file_check_specs(root) if not any(c.id == s.id for c in CHECKS)]
    CHECKS.extend(new)
    return new


register_file_checks()
