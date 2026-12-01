"""Validation against public real rigs (validation/checks_public_rigs.py, validation/public_data, the calibration-file
importers of core/reference_rigs.py): the published figures and their provenance, the KITTI and nuScenes readers on
files written here in the documented layouts, the projects built from them, the checks and what they catch, and the
checks that run on a user's own files (VANTAGE_PUBLIC_DATA)."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from vantage import validation as V
from vantage.core import reference_rigs as RR
from vantage.core.mathutil import BODY_TO_OPTICAL, rot_zyx
from vantage.validation import checks_public_rigs as CP, suite as SU

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFLINE = ['public_rigs.kitti_layout', 'public_rigs.kitti_frames', 'public_rigs.kitti_focal',
           'public_rigs.kitti_projection', 'public_rigs.nuscenes_focal', 'public_rigs.nuscenes_mounting',
           'public_rigs.nuscenes_surround', 'public_rigs.nuscenes_radar_ring', 'public_rigs.nuscenes_projection',
           'public_rigs.sensor_library']
FILE_IDS = ['public_rigs.kitti_files', 'public_rigs.kitti_scans', 'public_rigs.nuscenes_files']


def _ke(a):
    return ' '.join(f'{x:.6e}' for x in np.asarray(a, float).ravel())


# ----------------------------------------------------------------------------- files in the documented layouts
def write_kitti(folder, n_cams=2, rect=True, tangential=(0.0, 0.0)):
    """A KITTI raw calibration as the devkit's readme lays it out, for a rig made up here: the Velodyne at the
    frame's origin, camera 0 0.3 m ahead, 0.05 m left and 0.1 m below it, turned 2° left and 1° down, camera 1 0.5 m to
    its right and toed in by 1°. Returns the truth: per camera its centre and optical-to-Velodyne rotation (raw), and
    the same after rectification."""
    os.makedirs(folder, exist_ok=True)
    K = [np.array([[900.0, 0, 640.3], [0, 905.0, 250.7], [0, 0, 1]]),
         np.array([[910.0, 0, 652.1], [0, 912.0, 244.9], [0, 0, 1]])]
    D = [np.array([-0.30, 0.12, tangential[0], tangential[1], -0.02]), np.array([-0.28, 0.10, 0, 0, -0.015])]
    R_v0 = rot_zyx(2.0, 1.0, 0.3) @ BODY_TO_OPTICAL.T            # camera 0 optical -> Velodyne
    C0 = np.array([0.3, 0.05, -0.1])
    R_v1 = rot_zyx(3.0, 1.2, -0.2) @ BODY_TO_OPTICAL.T
    C1 = C0 + R_v0 @ np.array([0.5, 0.004, -0.01])
    truth = {'raw': {'00': (C0, R_v0), '01': (C1, R_v1)}}
    Rv, Tv = R_v0.T, -R_v0.T @ C0                                # X_0 = R X_velo + T
    lines = ['calib_time: 01-Jan-2026 12:00:00', 'corner_dist: 9.950000e-02']
    # the rectified frame: camera 0's turned by a small rotation, shared by both rectified cameras
    R_rect0 = (BODY_TO_OPTICAL @ rot_zyx(0.4, -0.3, 0.2) @ BODY_TO_OPTICAL.T)
    Kr = np.array([[720.0, 0, 610.2], [0, 720.0, 172.6], [0, 0, 1]])
    truth['rect'] = {}
    for i in range(n_cams):
        n = f'{i:02d}'
        C, R_vi = truth['raw'][n]
        R_i0 = R_vi.T @ R_v0                                     # X_i = R X_0 + T
        T_i0 = -R_i0 @ (R_v0.T @ (C - C0))
        lines += [f'S_{n}: {_ke([1392, 512])}', f'K_{n}: {_ke(K[i])}', f'D_{n}: {_ke(D[i])}', f'R_{n}: {_ke(R_i0)}',
                  f'T_{n}: {_ke(T_i0)}']
        if rect:
            c_rect = R_rect0 @ (R_v0.T @ (C - C0))               # the centre in rectified camera 0's frame
            P = Kr @ np.c_[np.eye(3), -c_rect]
            lines += [f'S_rect_{n}: {_ke([1242, 375])}', f'R_rect_{n}: {_ke(R_rect0)}', f'P_rect_{n}: {_ke(P)}']
            truth['rect'][n] = (C, R_v0 @ R_rect0.T, Kr)
    with open(os.path.join(folder, 'calib_cam_to_cam.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    with open(os.path.join(folder, 'calib_velo_to_cam.txt'), 'w', encoding='utf-8') as fh:
        fh.write(f'calib_time: 01-Jan-2026 12:00:00\nR: {_ke(Rv)}\nT: {_ke(Tv)}\ndelta_f: 0.000000e+00 0.000000e+00\n'
                 'delta_c: 0.000000e+00 0.000000e+00\n')
    return truth


def write_scans(folder, n=3, top=2.0, bottom=-24.33):
    """KITTI Velodyne frames (x, y, z, reflectance as little-endian float32) of a 64-beam scanner whose beams run
    evenly from bottom to top, every return 12 to 40 m out."""
    d = os.path.join(folder, 'drive_0001_sync', 'velodyne_points', 'data')
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(7)
    for k in range(n):
        e = np.radians(np.repeat(np.linspace(bottom, top, 64), 720))
        a = np.radians(np.tile(np.arange(720) * 0.5, 64))
        r = rng.uniform(12.0, 40.0, len(e))
        X = np.c_[r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e), np.full(len(e), 0.3)]
        X.astype('<f4').tofile(os.path.join(d, f'{k:010d}.bin'))
    return d


def _quat(R):
    """w-first unit quaternion of a rotation matrix (the trace is large for the rotations used here or handled)."""
    from vantage.core.mathutil import quat_from_matrix
    x, y, z, w = quat_from_matrix(R)
    return [w, x, y, z]


def write_nuscenes(folder, sets=2):
    """nuScenes calibrated_sensor.json and sensor.json as the devkit's schema lays them out: three cameras, a lidar
    and a radar, `sets` calibrations (the second with every sensor moved and turned a little). Returns the truth per
    set: channel -> (translation, sensor-to-ego rotation, K or None)."""
    os.makedirs(folder, exist_ok=True)
    base = [('CAM_FRONT', 'camera', (1.7, 0.02, 1.5), rot_zyx(0.4, 0.3, -0.1) @ BODY_TO_OPTICAL.T, 1266.4),
            ('CAM_FRONT_LEFT', 'camera', (1.5, 0.5, 1.5), rot_zyx(55.2, -0.2, 0.1) @ BODY_TO_OPTICAL.T, 1272.6),
            ('CAM_BACK', 'camera', (0.03, 0.0, 1.58), rot_zyx(179.8, -1.0, 0.2) @ BODY_TO_OPTICAL.T, 809.2),
            ('LIDAR_TOP', 'lidar', (0.94, 0.0, 1.84), rot_zyx(-89.9, 0.3, -1.4), None),
            ('RADAR_FRONT', 'radar', (3.4, 0.0, 0.5), rot_zyx(0.2, 0.0, 0.0), None)]
    sensors = [{'token': f's{i}', 'channel': ch, 'modality': mod} for i, (ch, mod, *_) in enumerate(base)]
    rows, truth = [], []
    for k in range(sets):
        truth.append({})
        for i, (ch, mod, t, R, fx) in enumerate(base):
            t2 = np.array(t) + 0.01 * k
            R2 = rot_zyx(0.5 * k, 0.0, 0.0) @ R
            K = None if fx is None else [[fx + k, 0.0, 800.0 + 3 * i], [0.0, fx + k, 450.0 - 2 * i], [0.0, 0.0, 1.0]]
            rows.append({'token': f'c{k}_{i}', 'sensor_token': f's{i}', 'translation': t2.tolist(),
                         'rotation': _quat(R2), 'camera_intrinsic': K or []})
            truth[k][ch] = (t2, R2, None if K is None else np.array(K))
    with open(os.path.join(folder, 'calibrated_sensor.json'), 'w', encoding='utf-8') as fh:
        json.dump(rows, fh, indent=1)
    with open(os.path.join(folder, 'sensor.json'), 'w', encoding='utf-8') as fh:
        json.dump(sensors, fh, indent=1)
    return truth


def _optical_to_vehicle(cam):
    from vantage.core.analysis import camera_frames
    return camera_frames(cam)[1].T


# ----------------------------------------------------------------------------- the published figures
def test_every_figure_is_published_with_a_source_or_marked_assumed():
    for name in ('kitti', 'nuscenes'):
        doc = CP.load(name)
        assert doc['schema'] == 'vantage.public_rig/1' and doc['licence'] and 'not re-read' in doc['how']
        for key, src in doc['sources'].items():
            assert len(src['text']) > 20 and src['url'].startswith('https://'), (name, key)
        for key, f in doc['figures'].items():
            assert f['status'] in CP.STATUSES, (name, key)
            if f['status'] == 'published':
                assert f['source'] in doc['sources'] and len(f['where']) > 3, (name, key)
            else:
                assert not f['source'] and len(f.get('note', '')) > 20, (name, key)       # says what was assumed
        assert doc['calibration']['status'] == 'published' and doc['calibration']['source'] in doc['sources']
    assert CP.published('kitti', 'stereo_baseline_m') == 0.54 and CP.value('kitti', 'velodyne_x_m') == 1.64
    with pytest.raises(ValueError, match='assumed'):
        CP.published('kitti', 'velodyne_x_m')                    # an assumed figure is never a reference
    with pytest.raises(ValueError, match='assumed'):
        CP.published('kitti', 'cam3_inboard_m')


def test_the_bundled_kitti_calibration_agrees_with_the_reference_rig_library():
    ref = CP.kitti_reference()
    assert sorted(ref['cameras']) == ['00', '01', '02', '03'] and ref['calib_time'] == '09-Jan-2012 13:57:47'
    for n, key in (('01', 'cam1'), ('02', 'cam2'), ('03', 'cam3')):
        np.testing.assert_allclose(ref['cameras'][n]['T'], RR.KITTI_T[key], atol=1e-12)
    np.testing.assert_allclose(ref['velo']['R'].ravel(), RR.KITTI_VELO_R, atol=1e-12)
    np.testing.assert_allclose(ref['velo']['T'], RR.KITTI_VELO_T, atol=1e-12)
    for c in ref['cameras'].values():                            # what the file's own structure promises
        np.testing.assert_allclose(c['R'] @ c['R'].T, np.eye(3), atol=1e-5)
        np.testing.assert_allclose(c['R_rect'] @ c['R_rect'].T, np.eye(3), atol=1e-5)
        assert tuple(c['S']) == (1392.0, 512.0) and tuple(c['S_rect']) == (1242.0, 375.0)
        assert c['P_rect'][0, 0] == c['P_rect'][1, 1] == 721.5377
    # the rectified pair's baseline is the calibrated one: two parts of the file that agree with each other
    b_rect = -ref['cameras']['01']['P_rect'][0, 3] / 721.5377
    b_raw = np.linalg.norm(ref['cameras']['01']['R'].T @ ref['cameras']['01']['T'])
    assert b_rect == pytest.approx(b_raw, abs=2e-4) and b_raw == pytest.approx(0.5372, abs=1e-4)
    rows = RR.nuscenes_reference_rows()
    assert [r['channel'] for r in rows][:6] == [c[0] for c in RR.NUSCENES_CAMERAS]
    assert sum(r['modality'] == 'radar' for r in rows) == 5 and rows[0]['K'][0, 2] == 816.267


def test_the_nominal_kitti_project_uses_only_the_papers_figures():
    p = CP.nominal_kitti_project()
    c = {k: cam for k, cam in zip(('00', '01', '02', '03'), p.variant.cameras)}
    assert c['00'].y - c['01'].y == pytest.approx(0.54) and c['02'].y - c['00'].y == pytest.approx(0.06)
    lid = p.variant.sensors[0]
    assert c['00'].x - lid.x == pytest.approx(0.27) and lid.z == 1.73 and all(x.z == 1.65 for x in c.values())
    assert all((x.yaw, x.pitch, x.roll) == (0.0, 0.0, 0.0) for x in c.values())
    assert c['00'].module_id == 'flir_fl2_14s3m' and c['02'].lens_id == 'kitti_4mm'
    assert p.modules[c['00'].module_id].builtin


# ----------------------------------------------------------------------------- the KITTI reader and project
def test_read_kitti_calib_reads_the_documented_layout(tmp_path):
    truth = write_kitti(str(tmp_path))
    for path in (str(tmp_path), str(tmp_path / 'calib_cam_to_cam.txt')):
        cal = RR.read_kitti_calib(path)
        assert sorted(cal['cameras']) == ['00', '01'] and cal['calib_time'] == '01-Jan-2026 12:00:00'
        c = cal['cameras']['01']
        assert c['K'].shape == (3, 3) and c['P_rect'].shape == (3, 4) and c['D'].shape == (5,) and c['S'][0] == 1392
        assert cal['velo']['R'].shape == (3, 3) and cal['velo']['T'].shape == (3,)
    # the poses the reader's own formula gives are the rig the file was written from
    for image in ('raw', 'rect'):
        for n, (C, R_vo, *_) in truth[image].items():
            R, t, K = RR.kitti_camera_pose(cal, n, image)
            np.testing.assert_allclose(-R.T @ t, C, atol=2e-6)
            np.testing.assert_allclose(R.T, R_vo, atol=2e-6)
    assert RR.kitti_camera_pose(cal, '01', 'rect')[2][0, 0] == pytest.approx(720.0, rel=1e-6)


def test_read_kitti_calib_says_what_is_wrong(tmp_path):
    with pytest.raises(RR.CalibFileError, match='cannot be read'):
        RR.read_kitti_calib(str(tmp_path))
    (tmp_path / 'calib_cam_to_cam.txt').write_text('hello: world\n', 'utf-8')
    with pytest.raises(RR.CalibFileError, match='not a KITTI'):
        RR.read_kitti_calib(str(tmp_path))
    (tmp_path / 'calib_cam_to_cam.txt').write_text(
        'S_00: 1392 512\nK_00: 1 2 3\nR_00: 1 0 0 0 1 0 0 0 1\nT_00: 0 0 0\n', 'utf-8')
    with pytest.raises(RR.CalibFileError, match='K_00 should be 9'):
        RR.read_kitti_calib(str(tmp_path))
    write_kitti(str(tmp_path), rect=False)                       # raw only: no rectified image to import
    cal = RR.read_kitti_calib(str(tmp_path))
    with pytest.raises(RR.CalibFileError, match='no P_rect_00'):
        RR.kitti_project(cal, image='rect')
    with pytest.raises(ValueError, match='rect or raw'):
        RR.kitti_project(cal, image='both')
    (tmp_path / 'calib_velo_to_cam.txt').write_text('R: 1 0 0\nT: 0 0 0\n', 'utf-8')
    with pytest.raises(RR.CalibFileError, match='R should be 9'):
        RR.read_kitti_calib(str(tmp_path))


def test_a_kitti_project_puts_points_where_the_devkit_formula_does(tmp_path):
    truth = write_kitti(str(tmp_path))
    cal = RR.read_kitti_calib(str(tmp_path))
    p = RR.kitti_project(cal, velo_xyz=(1.6, 0.1, 1.7))
    assert p.vehicle.mesh is None and len(p.variant.cameras) == 2 and 'calib_time 01-Jan-2026' in p.variant.note
    lid = p.variant.sensors[0]
    assert (lid.kind, lid.model_id, lid.x, lid.y, lid.z) == ('lidar', 'velodyne_hdl64e_s2', 1.6, 0.1, 1.7)
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(5, 60, 300), rng.uniform(-0.5, 0.5, 300), rng.uniform(-0.2, 0.1, 300)]
    X[:, 1:] *= X[:, :1]
    for cam, n in zip(p.variant.cameras, ('00', '01')):
        C, R_vo, Kr = truth['rect'][n]
        np.testing.assert_allclose(cam.pos(), C + [1.6, 0.1, 1.7], atol=5e-6)
        np.testing.assert_allclose(_optical_to_vehicle(cam), R_vo, atol=5e-6)
        # the devkit's formula, written out again here: y = P_rect_xx R_rect_00 (R | T) X
        c = cal['cameras']
        x0 = X @ cal['velo']['R'].T + cal['velo']['T']
        y = np.c_[x0 @ c['00']['R_rect'].T, np.ones(len(X))] @ c[n]['P_rect'].T
        uv_file = y[:, :2] / y[:, 2:]
        uv, ok = CP.vantage_pixels(p, cam, X + [1.6, 0.1, 1.7])
        inside = (uv_file[:, 0] > 0) & (uv_file[:, 0] < 1241) & (uv_file[:, 1] > 0) & (uv_file[:, 1] < 374)
        assert inside.sum() > 50 and ok[inside].all()
        assert np.abs(uv[inside] - uv_file[inside]).max() < 5e-3         # the file's seven digits, not the model
        m, ln = p.module_for(cam), p.lens_for(cam)
        assert (m.width_px, m.height_px) == (1242, 375) and ln.projection == 'rectilinear'
        assert ln.focal_mm == pytest.approx(720.0 * 4.65e-3, rel=1e-6)
    # the check's own machinery on these files: sub-pixel agreement, and a moved lidar does not matter
    err, rows = CP._kitti_reprojection(cal, p, np.random.default_rng(1))
    assert err < 5e-3 and set(rows) == {'cam 00', 'cam 01'}
    # it is an ordinary project: saved and opened again, the cameras and their calibrated lenses are the same
    from vantage.core.project import Project
    p.save(str(tmp_path / 'kitti.vantage'))
    q = Project.load(str(tmp_path / 'kitti.vantage'))
    assert [(c.name, c.x, c.yaw, c.lens_id) for c in q.variant.cameras] == \
        [(c.name, c.x, c.yaw, c.lens_id) for c in p.variant.cameras]
    assert q.lens_for(q.variant.cameras[1]).focal_mm == p.lens_for(p.variant.cameras[1]).focal_mm
    assert CP._kitti_reprojection(cal, q, np.random.default_rng(1))[0] < 5e-3


def test_a_raw_kitti_camera_follows_the_radial_distortion(tmp_path):
    truth = write_kitti(str(tmp_path))
    cal = RR.read_kitti_calib(str(tmp_path))
    p = RR.kitti_project(cal, image='raw', velo_xyz=(0.0, 0.0, 0.0))
    rng = np.random.default_rng(5)
    for cam, n in zip(p.variant.cameras, ('00', '01')):
        C, R_vo = truth['raw'][n]
        np.testing.assert_allclose(cam.pos(), C, atol=2e-6)
        np.testing.assert_allclose(_optical_to_vehicle(cam), R_vo, atol=2e-6)
        ln = p.lens_for(cam)
        # (round 18 follow-through: the calibration's own plumb-bob model, exact, instead of a Kannala–Brandt fit)
        assert ln.projection == 'rectilinear' and any(ln.radtan) and 'tangential terms' in ln.note
        K, D = cal['cameras'][n]['K'], cal['cameras'][n]['D']
        # the radial-tangential model written out (OpenCV's plumb bob; the tangential terms are zero in these files)
        Xc = np.c_[rng.uniform(-0.65, 0.65, 400), rng.uniform(-0.25, 0.25, 400), np.ones(400)]
        Xc = Xc * rng.uniform(3, 40, (400, 1))
        x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        r2 = x * x + y * y
        g = 1 + D[0] * r2 + D[1] * r2 ** 2 + D[4] * r2 ** 3
        uv_ref = np.c_[K[0, 0] * x * g + K[0, 2], K[1, 1] * y * g + K[1, 2]]
        uv, ok = CP.vantage_pixels(p, cam, C + Xc @ R_vo.T)
        inside = (uv_ref[:, 0] > 0) & (uv_ref[:, 0] < 1391) & (uv_ref[:, 1] > 0) & (uv_ref[:, 1] < 511)
        assert inside.sum() > 100 and ok[inside].all()
        assert np.abs(uv[inside] - uv_ref[inside]).max() < 1e-4         # the same model (the pose: file digits)
    from vantage.core.lens import radial_as_kb                           # (reference_rigs.radtan_as_kb moved there)
    kb, err = radial_as_kb((-0.37, 0.20, -0.07), math.radians(42.0))
    assert len(kb) == 4 and err * 984.0 < 0.3
    assert radial_as_kb((0.0, 0.0, 0.0), math.radians(40.0))[1] < 2e-4       # a pinhole: tan θ, to 0.2 px in 1000
    assert not hasattr(RR, 'radtan_as_kb')


def test_vantages_own_kitti_export_reads_back_to_the_same_rig(tmp_path):
    """Vantage's exporter writes each camera's own rotation into P_rect (R_rect = I): the importer must still find
    every camera where the project has it, rectified or raw."""
    from vantage.core import exporters as ex
    from vantage.core.project import Camera, Project, Sensor
    q = Project()
    for k, (x, y, yaw, pitch) in enumerate(((1.9, 0.0, 0.0, 2.0), (1.8, 0.6, 55.0, 5.0), (0.2, 0.0, 180.0, 10.0))):
        q.variant.cameras.append(Camera(tag=f'C{k}', slot=k, x=x, y=y, z=1.5, yaw=yaw, pitch=pitch, roll=0.5 * k,
                                        module_id='flir_fl2_14s3m', lens_id='kitti_4mm_mono'))
    q.variant.sensors.append(Sensor(kind='lidar', model_id='velodyne_hdl64e_s2', tag='L1', x=1.0, y=0.0, z=1.8))
    ex.export(['kitti_calib'], q, None, ex.ExportOptions(out_dir=str(tmp_path)))
    cal = RR.read_kitti_calib(str(tmp_path / 'kitti'))
    assert cal['names'] == ['C0', 'C1', 'C2']
    for image in ('rect', 'raw'):
        p = RR.kitti_project(cal, image=image, velo_xyz=(1.0, 0.0, 1.8))
        for a, b in zip(q.variant.cameras, p.variant.cameras):
            np.testing.assert_allclose(b.pos(), a.pos(), atol=1e-5)
            np.testing.assert_allclose(_optical_to_vehicle(b), _optical_to_vehicle(a), atol=1e-5)
            assert b.name == a.tag and p.lens_for(b).focal_mm == pytest.approx(4.59, rel=1e-5)   # the grey lens


# ----------------------------------------------------------------------------- the nuScenes reader and project
def test_read_nuscenes_calib_reads_the_documented_tables(tmp_path):
    truth = write_nuscenes(str(tmp_path))
    for path in (str(tmp_path), str(tmp_path / 'calibrated_sensor.json'), str(tmp_path / 'sensor.json')):
        rows = RR.read_nuscenes_calib(path)
        assert len(rows) == 10 and RR.nuscenes_calibrations(rows) == 2
    assert [r['channel'] for r in rows[:5]] == ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'LIDAR_TOP', 'RADAR_FRONT']
    assert rows[0]['K'].shape == (3, 3) and rows[3]['K'] is None and rows[3]['modality'] == 'lidar'
    assert abs(np.linalg.norm(rows[1]['rotation']) - 1) < 1e-12
    for k in (0, 1):
        p = RR.nuscenes_project(rows, calibration=k)
        assert [c.name for c in p.variant.cameras] == ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_BACK']
        assert [(s.kind, s.model_id) for s in p.variant.sensors] == [('lidar', 'velodyne_hdl32e'),
                                                                     ('radar', 'conti_ars408_21')]
        for cam in p.variant.cameras:
            t, R, K = truth[k][cam.name]
            np.testing.assert_allclose(cam.pos(), t, atol=1e-9)
            np.testing.assert_allclose(_optical_to_vehicle(cam), R, atol=1e-9)
            m, ln = p.module_for(cam), p.lens_for(cam)
            assert (m.width_px, m.height_px) == (1600, 900) and ln.focal_mm == pytest.approx(K[0, 0] * 4.5e-3)
            assert ln.pp_offset_px == pytest.approx((K[0, 2] + 0.5 - 800, K[1, 2] + 0.5 - 450))
        lid = p.variant.sensors[0]
        from vantage.core import sensors as S
        np.testing.assert_allclose(S.rotation(lid), truth[k]['LIDAR_TOP'][1], atol=1e-9)
        np.testing.assert_allclose(lid.pos(), truth[k]['LIDAR_TOP'][0], atol=1e-9)
        err, out = CP._nuscenes_reprojection([r for r in rows if r['token'].startswith(f'c{k}_')], p,
                                             np.random.default_rng(2))
        assert err < 1e-6 and len(out) == 3
    assert 50 < RR.nuscenes_project(rows).variant.cameras[1].yaw < 60        # the front-left camera looks left
    assert 'calibration 1 of 2' in RR.nuscenes_project(rows, calibration=1).variant.note


def test_read_nuscenes_calib_says_what_is_wrong(tmp_path):
    with pytest.raises(RR.CalibFileError, match='side by side'):
        RR.read_nuscenes_calib(str(tmp_path))
    write_nuscenes(str(tmp_path), sets=1)
    rows = RR.read_nuscenes_calib(str(tmp_path))
    with pytest.raises(RR.CalibFileError, match='no calibration 3: the file holds 1'):
        RR.nuscenes_project(rows, calibration=3)
    doc = json.loads((tmp_path / 'calibrated_sensor.json').read_text('utf-8'))
    doc[0]['rotation'] = [0, 0, 0, 0]
    (tmp_path / 'calibrated_sensor.json').write_text(json.dumps(doc), 'utf-8')
    with pytest.raises(RR.CalibFileError, match='CAM_FRONT: translation should be 3 numbers and rotation'):
        RR.read_nuscenes_calib(str(tmp_path))
    doc[0]['rotation'] = ['a', 0, 0, 0]
    (tmp_path / 'calibrated_sensor.json').write_text(json.dumps(doc), 'utf-8')
    with pytest.raises(RR.CalibFileError, match='not numbers'):
        RR.read_nuscenes_calib(str(tmp_path))
    (tmp_path / 'calibrated_sensor.json').write_text('{}', 'utf-8')
    with pytest.raises(RR.CalibFileError, match='list of rows'):
        RR.read_nuscenes_calib(str(tmp_path))
    (tmp_path / 'calibrated_sensor.json').write_text('[{"sensor_token": "nope"}]', 'utf-8')
    with pytest.raises(RR.CalibFileError, match='no sensor of sensor.json'):
        RR.read_nuscenes_calib(str(tmp_path))
    os.remove(tmp_path / 'sensor.json')
    with pytest.raises(RR.CalibFileError, match='sensor.json is not in'):
        RR.read_nuscenes_calib(str(tmp_path))


def test_project_from_calibration_finds_either_layout_and_can_draw_it_on_the_library_car(tmp_path):
    write_kitti(str(tmp_path / 'a' / 'kitti'))
    write_nuscenes(str(tmp_path / 'b'))
    p = RR.project_from_calibration(str(tmp_path / 'a'))
    assert p.variant.name.startswith('KITTI') and len(p.variant.cameras) == 2
    p = RR.project_from_calibration(str(tmp_path / 'a' / 'kitti' / 'calib_cam_to_cam.txt'), image='raw')
    assert '(raw)' in p.variant.name
    p = RR.project_from_calibration(str(tmp_path / 'b'), vehicle_id='renault_zoe_ph1')
    assert p.vehicle.template == 'renault_zoe_ph1' and p.vehicle.mesh is not None
    assert p.variant.name.startswith('nuScenes') and len(p.variants) == 2 and len(p.variant.cameras) == 3
    assert p.log and 'nuScenes' in p.log[-1].text
    with pytest.raises(RR.CalibFileError, match='no KITTI'):
        RR.project_from_calibration(str(tmp_path))


# ----------------------------------------------------------------------------- the checks
@pytest.fixture(scope='module')
def run():
    return V.run(settings=V.ValidationSettings(models=('public_rigs',), quick=True))


def test_the_public_rig_checks_are_registered_and_pass(run):
    ids = [s.id for s in SU.specs(V.ValidationSettings(models=('public_rigs',)))]
    assert [i for i in ids if i not in FILE_IDS] == OFFLINE
    # the model sits with the suite's own models, not among those whose modules bring their checks
    assert 'public_rigs' in V.MODEL_IDS and 'public_rigs' not in {m[0] for m in SU.MODULE_MODELS}
    assert SU.MODULE_MODELS[0][0] == 'thermal'
    got = {c.id: c for c in run.checks}
    assert not [(c.id, c.error, c.tolerance, c.exception) for c in run.checks if not c.passed]
    for cid in OFFLINE:
        c = got[cid]
        assert c.note and ('Does not' in c.note or 'not ' in c.note or 'No ' in c.note), cid   # what it does not prove
        json.dumps(V.to_doc(run), allow_nan=False)


def test_the_figures_the_checks_report(run):
    got = {c.id: c for c in run.checks}
    # KITTI: the paper's sketch is within a centimetre of the calibration, the rotations within the rig's toe
    lay = got['public_rigs.kitti_layout']
    assert lay.error == pytest.approx(0.0072, abs=0.0005) and lay.unit == 'm'
    assert lay.detail['sensors']['velodyne']['apart_mm'] == pytest.approx(5.8, abs=0.3)
    assert lay.detail['baseline_m']['calibration grey pair'] == pytest.approx(0.5372, abs=1e-4)
    assert lay.detail['baseline_m']['rectified colour pair'] == pytest.approx(0.5327, abs=1e-4)
    assert got['public_rigs.kitti_frames'].error == pytest.approx(2.12, abs=0.01)
    # KITTI: the library lens (set from this calibration: one focal length per camera pair, one radial curve) is
    # within 3.6 % of each unit in focal length and in the horizontal field; the paper's nominal 4 mm, 5 to 13 %
    # short and 78° wide, stays in the detail: the gap is reported, not hidden
    foc = got['public_rigs.kitti_focal']
    assert foc.error == pytest.approx(0.0355, abs=0.0005) and foc.tolerance == CP.TOL_FOCAL_VARIFOCAL == 0.05
    rows = foc.detail['cameras']
    assert rows['cam 00']['model_f_px'] == pytest.approx(987.10, abs=0.01)
    assert rows['cam 02']['model_f_px'] == pytest.approx(931.18, abs=0.01)
    assert max(abs(r['model_low_by']) for r in rows.values()) == pytest.approx(0.030, abs=0.001)
    low = [r['paper_4mm_low_by'] for r in rows.values()]
    assert min(low) == pytest.approx(0.048, abs=0.001) and max(low) == pytest.approx(0.131, abs=0.001)
    assert foc.detail['paper']['nominal_focal_px'] == pytest.approx(860.22, abs=0.01)
    assert foc.detail['paper']['nominal_h_field_deg'] == pytest.approx(77.95, abs=0.01)
    assert rows['cam 00']['model_h_field_deg'] == pytest.approx(82.89, abs=0.02)
    assert rows['cam 03']['model_h_field_deg'] == pytest.approx(88.34, abs=0.02)
    assert all(abs(r['model_h_field_deg'] - r['calibrated_h_field_deg']) < 3.1 for r in rows.values())
    assert 82 < rows['cam 00']['calibrated_h_field_deg'] < 84 and 90 < rows['cam 03']['calibrated_h_field_deg'] < 92
    assert foc.detail['rectified']['h_field_deg'] == pytest.approx(81.4, abs=0.1) and foc.figure
    assert got['public_rigs.kitti_projection'].error < 1e-3
    # nuScenes
    nf = got['public_rigs.nuscenes_focal']
    assert nf.error == pytest.approx(0.0396, abs=0.0005) and nf.detail['model_f_px'] == pytest.approx(1222.22, abs=0.01)
    assert 'CAM_BACK' not in nf.detail['cameras'] and nf.detail['CAM_BACK']['stated_fov_deg'] == 110.0
    mo = got['public_rigs.nuscenes_mounting']
    assert mo.error == pytest.approx(1.40, abs=0.01) and mo.detail['cameras']['CAM_FRONT_LEFT']['yaw_deg'] > 50
    su = got['public_rigs.nuscenes_surround']
    assert su.error == 0.0 and su.tolerance == 0.0 and min(su.detail['overlap_at_40m_deg'].values()) >= 2
    assert 5 < su.detail['ring_closed_from_m'] < 20             # closer in, a wedge behind the rear quarters is unseen
    ra = got['public_rigs.nuscenes_radar_ring']
    assert ra.error == 0.0 and ra.detail['outside_every_field_deg']['100 m'] > 200
    assert got['public_rigs.nuscenes_projection'].error < 1e-6
    lib = got['public_rigs.sensor_library']
    assert lib.error == pytest.approx(0.0335, abs=0.001)
    assert lib.detail['figures']['HDL-32E points per ring at 20 Hz']['library'] == pytest.approx(1085.9, abs=0.1)


def _one(cid):
    res = V.run(settings=V.ValidationSettings(models=('public_rigs',), quick=True))
    return res.check(cid)


def test_a_wrong_axis_convention_in_the_importer_fails_the_projection_checks(monkeypatch):
    from vantage.core import mathutil
    monkeypatch.setattr(mathutil, 'BODY_TO_OPTICAL', np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]))
    res = V.run(settings=V.ValidationSettings(models=('public_rigs',), quick=True))
    bad = {c.id for c in res.failed}
    assert {'public_rigs.kitti_projection', 'public_rigs.nuscenes_projection', 'public_rigs.nuscenes_mounting'} <= bad


def test_a_wrong_paper_figure_or_library_entry_fails_its_check(monkeypatch):
    doc = CP.load('kitti')
    monkeypatch.setitem(doc['figures']['stereo_baseline_m'], 'value', 0.60)       # 6 cm off the sketch
    c = _one('public_rigs.kitti_layout')
    assert not c.passed and c.error == pytest.approx(0.063, abs=0.003)
    monkeypatch.undo()
    assert CP.published('kitti', 'stereo_baseline_m') == 0.54
    from vantage.core import sensors as S
    real = S.builtin_sensor_models

    def wrong():
        out = real()
        next(m for m in out if m.id == 'velodyne_hdl32e').points_per_s = 1_390_000      # the dual-return figure
        return out
    monkeypatch.setattr('vantage.core.project.builtin_sensor_models', wrong)
    c = _one('public_rigs.sensor_library')
    assert not c.passed and c.error > 0.9


def test_a_mirrored_yaw_fails_the_mounting_check(monkeypatch):
    from vantage.core import mathutil
    eul = mathutil.euler_zyx
    monkeypatch.setattr(mathutil, 'euler_zyx', lambda R: (-eul(R)[0], eul(R)[1], eul(R)[2]))
    c = _one('public_rigs.nuscenes_mounting')
    assert not c.passed and c.error > 100


# ----------------------------------------------------------------------------- the user's own files
def _public_folder(tmp_path):
    write_kitti(str(tmp_path / 'kitti' / '2026_01_01'), n_cams=2)
    write_scans(str(tmp_path / 'kitti' / '2026_01_01'))
    write_nuscenes(str(tmp_path / 'nuscenes' / 'v1.0-mini'))
    return str(tmp_path)


def test_find_public_data_and_the_checks_it_adds(tmp_path):
    assert CP.find_public_data('') == {'kitti': None, 'scans': [], 'nuscenes': None}
    assert [s.id for s in CP.file_check_specs(str(tmp_path))] == ['public_rigs.public_data']
    root = _public_folder(tmp_path)
    found = CP.find_public_data(root)
    assert found['kitti'].endswith('2026_01_01') and found['nuscenes'].endswith('v1.0-mini')
    assert len(found['scans']) == 3
    specs = CP.file_check_specs(root)
    assert [s.id for s in specs] == FILE_IDS
    for s in specs:
        assert s.model == 'public_rigs' and len(s.quantity) > 40 and s.refs and all(r in V.REFERENCES for r in s.refs)
    before = [s.id for s in SU.CHECKS]
    assert CP.register_file_checks('') == [] and [s.id for s in SU.CHECKS] == before    # no variable: nothing added


def test_the_file_checks_pass_on_files_in_the_documented_layouts(tmp_path):
    root = _public_folder(tmp_path)
    found = CP.find_public_data(root)
    rng = np.random.default_rng(11)
    k = CP.kitti_files_outcome(found['kitti'], rng)
    assert k.error < CP.TOL_PX and k.detail['cameras'] == 2 and k.detail['same_as_the_published_2011_09_26'] is False
    n = CP.nuscenes_files_outcome(found['nuscenes'], rng)
    assert n.error < CP.TOL_PX and n.detail['calibrations_in_the_file'] == 2 and n.detail['cameras'] == 3
    s = CP.kitti_scans_outcome(found['kitti'], found['scans'], quick=True)
    assert s.error < 0.05 and s.detail['scans'] == 3                 # the scans were made from the library's own span
    assert s.detail['points_per_frame']['scans, mean'] == 64 * 720
    # a unit whose beams sit 2° higher than the library's table is caught
    for f in found['scans']:
        os.remove(f)
    d = write_scans(os.path.join(root, 'kitti', '2026_01_01'), top=4.0, bottom=-22.33)
    off = CP.kitti_scans_outcome(found['kitti'], sorted(os.path.join(d, f) for f in os.listdir(d)), quick=True)
    assert off.error == pytest.approx(2.0, abs=0.05) and off.error > CP.TOL_BEAM_DEG
    # a folder with a calibration but no Velodyne file is refused with the reason
    os.remove(os.path.join(found['kitti'], 'calib_velo_to_cam.txt'))
    with pytest.raises(RR.CalibFileError, match='calib_velo_to_cam.txt'):
        CP.kitti_files_outcome(found['kitti'], rng)


@pytest.mark.subprocess
def test_the_variable_adds_the_checks_to_the_command_line_and_its_absence_leaves_them_out(tmp_path):
    root = _public_folder(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != CP.ENV}
    cmd = [sys.executable, '-m', 'vantage.validation', '--list', '--models', 'public_rigs']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=ROOT, env=env)
    listed = [ln.split()[0] for ln in r.stdout.splitlines() if ln.startswith('public_rigs.')]
    assert r.returncode == 0 and listed == OFFLINE, r.stderr
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=ROOT, env=dict(env, **{CP.ENV: root}))
    listed = [ln.split()[0] for ln in r.stdout.splitlines() if ln.startswith('public_rigs.')]
    assert r.returncode == 0 and listed == OFFLINE + FILE_IDS, r.stderr
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=ROOT,
                       env=dict(env, **{CP.ENV: str(tmp_path / 'kitti' / '2026_01_01' / 'drive_0001_sync')}))
    assert 'public_rigs.public_data' in r.stdout                  # set, but nothing there: one check that will fail


REAL = os.environ.get(CP.ENV, '')


@pytest.mark.skipif(not REAL, reason=f'set {CP.ENV} to a folder with a KITTI or nuScenes calibration')
def test_the_real_files_given_pass_their_checks():
    specs = CP.file_check_specs(REAL)
    assert specs and specs[0].id != 'public_rigs.public_data'
    ctx = SU.Ctx(None, None, None, V.ValidationSettings(quick=True))
    try:
        for s in specs:
            c = SU.run_one(s, ctx)
            assert c.passed, (c.id, c.error, c.tolerance, c.exception)
    finally:
        ctx.close()
