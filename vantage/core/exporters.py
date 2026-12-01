"""Export formats: documents, extrinsics, calibration and robotics configs, images and CAD mount points.

Every format renders to bytes from (project, analysis result, options), so the same code feeds the live
preview and the write to disk.

Conventions
-----------
* World frame: ISO 8855 (x forward, y left, z up), metres, origin at the rear-axle centre on the ground.
* Export frame: the same axes with the origin moved to ``ExportOptions.frame``; positions export as
  ``pos - origin_offset``, scaled to the chosen units. Angles are unchanged by the frame shift.
* Camera pose: intrinsic Z-Y-X yaw, pitch, roll (pitch positive down), body optical axis along +x,
  ``R = rot_zyx(yaw, pitch, roll)`` maps body to world.
* OpenCV optical frame: x right, y down, z forward. ``W2O = BODY_TO_OPTICAL @ R.T`` maps world to optical.
* Intrinsics: Kannala-Brandt (same model as ``cv::fisheye``); other projections are fitted by least squares.
  fx, fy, cx, cy are in OpenCV pixel coordinates (pixel centres on integers), so the sensor centre of a
  1920-wide image is cx = 959.5. A camera with a unit calibration (core.calib) exports its own intrinsics.
"""
from __future__ import annotations

# Since the round 18 split the writers live in the exporters_* modules; the imports marked "old face" are not used
# here any more and stay because `exporters.<name>` was readable before (tests/test_r18_split.py lists the names).
import base64  # noqa: F401  (old face)
import csv  # noqa: F401  (old face)
import datetime as _dt
import html  # noqa: F401  (old face)
import io  # noqa: F401  (old face)
import json
import math  # noqa: F401  (old face)
import os
import re  # noqa: F401  (old face)
import struct  # noqa: F401  (old face)
from dataclasses import dataclass, field  # noqa: F401  (old face)
from typing import Callable  # noqa: F401  (old face)

import numpy as np

from . import platforms  # noqa: F401  (old face)
from . import rules  # noqa: F401  (old face)
from .lens import Intrinsics, Lens, Module, r_of_theta, resolve  # noqa: F401  (old face)
from .mathutil import BODY_TO_OPTICAL, quat_from_matrix, rot_zyx  # noqa: F401  (old face)
from .project import FRAME_PRESETS, Camera, Project, Variant  # noqa: F401  (Camera: old face)

# Round 18 split this module by what changes together. It stays the public face of the exports: every name that lived
# here is still importable from here, and the window, batch mode, the MCP server and the tests keep using
# `exporters.<name>`. Lowest first (each part imports only from the ones above it): what every writer shares, the
# study formats' file lists, extrinsics and robotics files, dataset calibration files, CAD mount points, the HTML
# report, the PDF documents, and the surround-view files with the first study documents. Here remain the registry
# (GROUPS, FORMATS with round 17's and 18's rows added in place, format_by_id: the order of FORMATS is the order of the
# Export page and of `--export`) and the dispatch: _context, _render, _render_files, preview and export.
from .exporters_base import (  # noqa: F401
    SCHEMA_EXTRINSICS, SCHEMA_JETSON, ROTATION_TEXT, AXES_TEXT, OPTICAL_TEXT, SENSOR_FRAME_TEXT, PLATFORM, AIM_LENGTH_M,
    CAM_COLORS, CAM_ACI, SEVERITY_STYLE, INK, INK2, MUTED, HAIR, TINT, GRID, _ORIGIN_TEXT, _FRAME_SHORT, ExportOptions,
    ExportFormat, _safe, safe_tags, sensor_tags, _view_cams, _names, _slug, default_out_dir, _fs, _fn, _sig,
    kb_coefficients, _rotvec, CameraModel, camera_model, _Ctx, _port_parts, _port_text, _NUM_LIST, _json, _png_size,
)
from .exporters_names import (  # noqa: F401
    _bracket_names, _observability_names, _terrain_names, _isp_names, _clock_tree_names, _experiment_names,
    _sim_rig_names, _campaign_for, _CAMPAIGN_FILES, _sim_campaign_names, _diff_optim_names, _log_replay_names,
    _detection_names, _rig_perception_why, _rig_perception_names, _perception_records_names, _perf_model_names,
    _foundation_why, _foundation_names, _robust_why, _robust_names, _redrive_names, _risk_names, _design_names,
)
from .exporters_rig import (  # noqa: F401
    _intrinsics_dict, _T_world_optical, _rig_parts, _rig_doc, _sensors, _T_vehicle_sensor, _sensor_field, _sensors_doc,
    _extrinsics_doc, _extrinsics_json, _extrinsics_yaml, _extrinsics_csv, _cvnum, _cvmat, _cvstr, _opencv_yaml,
    _xml_comment, _urdf, _quat, _launch, jetson_unavailable, _jetson_json,
)
from .exporters_datasets import (  # noqa: F401
    DATASET_NOTE, PINHOLE_LIMIT_DEG, FIT_RMS_PX, FIT_MAX_PX, KALIBR_EXAMPLE_IMU, IMU_NOISE_FIELDS, IMU_NOISE_UNITS,
    _pinhole, _radtan, _T_vehicle_camera, _T_inv, _r, _frame_sentence, _token, _ros_name, _first, _lens_field,
    kalibr_project, _base_model, _model_error, _good, _g_omni, _g_ds, _g_eucm, _WIDE, _fit_wide, lens_check,
    kalibr_model, _model_name, _fit_text, _rect_fov, _lens_lines, _nuscenes, _ke, _kitti_names, _kitti, _yaml_mat,
    _camera_info, _kalibr_names, OVERLAP_M2, _overlaps, _imu_noise, _kalibr,
)
from .exporters_cad import _outline_polys, _dxf, _step_str, _step_real, _step  # noqa: F401
from .exporters_report import (  # noqa: F401
    _tolerance_lines, _describe_pert, _conventions_text, _camera_rows, _image_list, _CSS_WEB, _CSS_QT, _report_html,
    _report_html_file,
)
from .exporters_pdf import (  # noqa: F401
    _FONT_STATE, _require_app, _families, _PdfOut, _Sheet, _MS_COLS, _PAGE_W, _PAGE_H, _MX, _ms_issue, _ms_title_block,
    _ms_header, _ms_plan, _arrow, _ms_table, _mount_sheet_pdf, _report_pdf,
)
from .exporters_surround import (  # noqa: F401
    _image_bytes, _camera_view_files, _blind_volume, _bowl, _json_compact, _guidelines, _guideline_setup,
    _guideline_doc, _stitched, _perception, sensor_coverage_doc, _sensor_coverage, sync_plan_doc, _sync_plan, _lut,
)

__all__ = ['ExportOptions', 'ExportFormat', 'FORMATS', 'GROUPS', 'format_by_id', 'preview', 'export',
           'default_out_dir', 'kb_coefficients', 'camera_model', 'CameraModel']

# ====================================================================== the registry
GROUPS =['Documents', 'Extrinsics', 'Calibration and robotics', 'Datasets', 'Research', 'AV stack', 'Surround view',
          'Images', 'Mount points', 'Embedded']

FORMATS: list[ExportFormat] = [
    ExportFormat('mount_sheet_pdf', 'Documents', 'Mount sheet', 'PDF', lambda p, v: 'mount-sheet.pdf', 'binary'),
    ExportFormat('report_html', 'Documents', 'Report', 'HTML', lambda p, v: 'report.html', 'text'),
    ExportFormat('report_pdf', 'Documents', 'Report', 'PDF', lambda p, v: 'report.pdf', 'binary'),
    ExportFormat('blind_volume', 'Documents', 'Blind volume', 'JSON, OBJ',
                 lambda p, v: ['blind_volume.json', 'blind_volume.obj'], 'text', multi=True),
    ExportFormat('perception_range', 'Documents', 'Perception range', 'JSON, PNG',
                 lambda p, v: ['perception_range/perception_range.json', 'perception_range/perception_range.png'],
                 'binary', multi=True),
    ExportFormat('sensor_coverage', 'Documents', 'Lidar and radar coverage', 'JSON, PNG',
                 lambda p, v: ['sensor_coverage/sensor_coverage.json', 'sensor_coverage/sensor_coverage.png'],
                 'binary', multi=True),
    ExportFormat('sync_plan', 'Documents', 'Sync and timing plan', 'JSON, PNG',
                 lambda p, v: ['sync_plan/sync_plan.json', 'sync_plan/sync_plan.png'], 'binary', multi=True),
    ExportFormat('clock_tree', 'Documents', 'Clock tree and time sync', 'JSON, CSV, PNG', _clock_tree_names, 'binary',
                 multi=True),
    ExportFormat('recording_budget', 'Documents', 'Recording budget', 'JSON, CSV',
                 lambda p, v: ['recording_budget/recording_budget.json', 'recording_budget/recording_budget.csv'],
                 'text', multi=True),
    ExportFormat('power_budget', 'Documents', 'Power budget', 'JSON, CSV',
                 lambda p, v: ['power_budget/power_budget.json', 'power_budget/power_budget.csv',
                               'power_budget/power_circuits.csv'], 'text', multi=True),
    ExportFormat('gnss_imu', 'Documents', 'GNSS and IMU', 'JSON, TXT, PNG',
                 lambda p, v: ['gnss_imu/gnss_imu.json', 'gnss_imu/ins_lever_arms.txt', 'gnss_imu/gnss_sky.png'],
                 'binary', multi=True),
    ExportFormat('exposure', 'Documents', 'Sun glare and dirt', 'JSON, PNG',
                 lambda p, v: ['exposure/exposure.json', 'exposure/exposure.png'], 'binary', multi=True),
    ExportFormat('isp', 'Documents', 'Exposure metering masks, grids and AE regions', 'JSON, PNG, CSV', _isp_names,
                 'binary', multi=True),
    ExportFormat('brackets', 'Mount points', 'Mount brackets', 'STL, JSON, PNG', _bracket_names, 'binary', multi=True),
    ExportFormat('requirements', 'Documents', 'Requirements scorecard and review pack', 'JSON, CSV, PDF',
                 lambda p, v: ['requirements/requirements.json', 'requirements/requirements.csv',
                               'requirements/review_pack.pdf'], 'binary', multi=True),
    ExportFormat('housings', 'Documents', 'Housings in view', 'JSON, CSV',
                 lambda p, v: ['housings/housings.json', 'housings/housings.csv'], 'text', multi=True),
    ExportFormat('suspension_load_cases', 'Documents', 'Load cases (suspension)', 'JSON, CSV',
                 lambda p, v: ['suspension/suspension_load_cases.json', 'suspension/suspension_load_cases.csv',
                               'suspension/suspension_devices.csv', 'suspension/suspension_data.json'],
                 'text', multi=True),
    ExportFormat('fleet', 'Documents', 'Fleet', 'JSON, CSV, PNG',
                 lambda p, v: ['fleet/fleet.json', 'fleet/fleet.csv', 'fleet/fleet.png'], 'binary', multi=True),
    ExportFormat('terrain', 'Documents', 'Road and body motion', 'JSON, CSV, PNG', _terrain_names, 'binary', multi=True),
    ExportFormat('thermo_vib', 'Documents', 'Thermal and vibration drift', 'JSON, CSV, PNG',
                 lambda p, v: ['thermo_vib/thermo_vib.json', 'thermo_vib/thermo_vib_thermal.csv',
                               'thermo_vib/thermo_vib_pairs.csv', 'thermo_vib/thermo_vib_vibration.csv',
                               'thermo_vib/thermo_vib_psd.csv', 'thermo_vib/thermo_vib.png'], 'binary', multi=True),
    ExportFormat('observability', 'Documents', 'Calibration observability', 'JSON, CSV, PNG', _observability_names,
                 'binary', multi=True),
    ExportFormat('calib_coach', 'Documents', 'Calibration coach (views to the requirement)', 'JSON, CSV',
                 lambda p, v: ['calib_coach/calib_coach.json', 'calib_coach/calib_coach_views.csv']
                 if any(c.visible for c in v.cameras) else [], 'binary', multi=True, default=False),
    ExportFormat('harness', 'Documents', 'Cable harness', 'JSON, CSV, PNG',
                 lambda p, v: ['harness/harness.json', 'harness/harness.csv', 'harness/harness.png'], 'binary',
                 multi=True),
    ExportFormat('critical_targets', 'Documents', 'Critical targets and mounting envelopes', 'JSON, CSV, PNG',
                 lambda p, v: ['critical_targets/critical_targets.json', 'critical_targets/critical_targets.csv',
                               'critical_targets/mounting_envelopes.csv', 'critical_targets/mounting_envelopes.png',
                               'critical_targets/critical_targets.png'], 'binary', multi=True),
    ExportFormat('materials', 'Documents', 'Materials, glass and wipers', 'JSON, CSV, PNG',
                 lambda p, v: ['materials/materials.json', 'materials/materials_radars.csv',
                               'materials/materials_glass.csv', 'materials/materials.png'], 'binary', multi=True),
    ExportFormat('weather', 'Documents', 'Weather comparison', 'JSON, CSV, PNG',
                 lambda p, v: ['weather/weather.json', 'weather/weather_conditions.csv', 'weather/weather_sensors.csv',
                               'weather/weather.png'], 'binary', multi=True),
    ExportFormat('diff_optim', 'Documents', 'Gradient refinement', 'JSON, CSV', _diff_optim_names, 'binary',
                 multi=True, default=False),
    ExportFormat('experiment', 'Documents', 'Designed experiment (sensitivity, uncertainty)', 'JSON, CSV, PNG',
                 _experiment_names, 'binary', multi=True, default=False),
    ExportFormat('sim_campaign', 'Documents', 'Simulation campaign (CARLA)', 'JSON, CSV, PNG, HTML',
                 _sim_campaign_names, 'binary', multi=True, default=False),
    ExportFormat('detection_quality', 'Documents', 'Detection quality (CARLA drives)', 'JSON, CSV, PNG',
                 _detection_names, 'binary', multi=True, default=False),
    ExportFormat('log_replay', 'Documents', 'Log replay: reconstruction, validation and rig A/B',
                 'JSON, CSV, PNG, 3DGS .ply', _log_replay_names, 'binary', multi=True, default=False),
    ExportFormat('rig_perception', 'Documents', 'Rig perception: 3D detection per class and region (CARLA drives)',
                 'JSON, CSV, TXT, PNG, JSONL', _rig_perception_names, 'binary', multi=True, default=False),
    ExportFormat('redrive', 'Documents', 'Re-drive: how much of a recorded drive a proposed rig can reuse',
                 'JSON, CSV, PNG', _redrive_names, 'binary', multi=True, default=False),
    ExportFormat('foundation_range', 'Documents', 'Foundation-model detection and depth range (CARLA frames)',
                 'JSON, CSV, PNG, JPG', _foundation_names, 'binary', multi=True, default=False),
    ExportFormat('robust_perception', 'Documents', 'Robust perception: tolerances carried to detection',
                 'JSON, CSV, PNG', _robust_names, 'binary', multi=True, default=False),
    ExportFormat('risk_coverage', 'Documents', 'Risk-weighted coverage (NHTSA pre-crash scenarios, Euro NCAP)',
                 'JSON, CSV, PNG', _risk_names, 'binary', multi=True),
    ExportFormat('design_options', 'Documents', 'Design agent: trade-off rigs from the requirements', 'JSON, CSV, PNG',
                 _design_names, 'binary', multi=True, default=False),
    ExportFormat('perf_model', 'Documents', 'Learned detection model: calibration and predictions', 'JSON, CSV, PNG',
                 _perf_model_names, 'binary', multi=True, default=False),
    ExportFormat('fleet_twin', 'Documents', 'Fleet twin: drift, forecasts and knocks', 'JSON, CSV, PNG',
                 lambda p, v: ['fleet_twin/fleet_twin.json', 'fleet_twin/fleet_twin.csv', 'fleet_twin/fleet_twin.png'],
                 'binary', multi=True),
    ExportFormat('fleet_twin_schedule', 'Documents', 'Fleet twin: recalibration schedule', 'CSV',
                 lambda p, v: 'fleet_twin/fleet_twin_schedule.csv', 'text'),
    ExportFormat('fleet_twin_tolerances', 'Documents', 'Fleet twin: measured drift as tolerance inputs', 'JSON',
                 lambda p, v: 'fleet_twin/fleet_twin_tolerances.json', 'text'),
    ExportFormat('ci_templates', 'Documents', 'CI templates (GitHub Actions, GitLab CI)', 'YAML, MD',
                 lambda p, v: ['ci/github/vantage.yml', 'ci/gitlab/vantage.gitlab-ci.yml', 'ci/README.md'],
                 'text', multi=True),
    ExportFormat('extrinsics_json', 'Extrinsics', 'Extrinsics', 'JSON', lambda p, v: 'extrinsics.json', 'text'),
    ExportFormat('extrinsics_yaml', 'Extrinsics', 'Extrinsics', 'YAML', lambda p, v: 'extrinsics.yaml', 'text'),
    ExportFormat('extrinsics_csv', 'Extrinsics', 'Extrinsics', 'CSV', lambda p, v: 'extrinsics.csv', 'text'),
    ExportFormat('opencv_yaml', 'Calibration and robotics', 'OpenCV calibration, per camera', 'YAML ×N',
                 lambda p, v: [f'opencv/{t}.yaml' for t in safe_tags(v).values()], 'text', multi=True),
    ExportFormat('ros2', 'Calibration and robotics', 'ROS 2 URDF + static TF', 'URDF, PY',
                 lambda p, v: ['vantage_cameras.urdf', 'static_tf.launch.py'], 'text', multi=True),
    ExportFormat('jetson_json', 'Calibration and robotics', 'Jetson camera config', 'JSON',
                 lambda p, v: 'jetson_cameras.json', 'text'),
    ExportFormat('nuscenes_calib', 'Datasets', 'nuScenes sensor calibration', 'JSON',
                 lambda p, v: ['nuscenes/calibrated_sensor.json', 'nuscenes/sensor.json', 'nuscenes/README.md'], 'text',
                 multi=True),
    ExportFormat('kitti_calib', 'Datasets', 'KITTI calibration', 'TXT', lambda p, v: _kitti_names(v), 'text',
                 multi=True),
    ExportFormat('ros_camera_info', 'Datasets', 'ROS camera_info, per camera', 'YAML ×N',
                 lambda p, v: [f'camera_info/{t}.yaml' for t in safe_tags(v).values()], 'text', multi=True),
    ExportFormat('kalibr_camchain', 'Datasets', 'Kalibr camchain', 'YAML', lambda p, v: _kalibr_names(v), 'text'),
    ExportFormat('sim_rig', 'Datasets', 'CARLA simulator rig', 'JSON, NPZ', _sim_rig_names, 'binary', multi=True,
                 default=False),
    ExportFormat('bev_lut', 'Surround view', 'Bird\'s-eye remap tables', 'NPZ, BIN',
                 lambda p, v: ['bev_lut/bev_lut.json', 'bev_lut/bev_lut.npz'] + [f'bev_lut/{t}_{k}.bin' for t in safe_tags(v).values()
                                                                                 for k in ('map', 'weight')] + ['bev_lut/body_mask.bin',
                                                                                                                'bev_lut/bev_lut.txt'],
                 'binary', multi=True),
    ExportFormat('bowl_mesh', 'Surround view', '3D surround-view bowl', 'OBJ, NPZ, PNG',
                 lambda p, v: ['bowl/bowl.obj', 'bowl/bowl.mtl', 'bowl/bowl.png', 'bowl/bowl_lut.npz', 'bowl/bowl_lut.json'],
                 'binary', multi=True),
    ExportFormat('guidelines', 'Surround view', 'Parking guidelines, per camera', 'JSON, PNG ×N',
                 lambda p, v: [f'guidelines/{safe_tags(v)[c.uid]}.{e}' for c in _view_cams(v) for e in ('json', 'png')],
                 'binary', multi=True),
    ExportFormat('stitched_objects', 'Surround view', 'Objects in the stitched view', 'JSON, PNG',
                 lambda p, v: ['stitched_objects/stitched_objects.json', 'stitched_objects/stitched_objects.png'],
                 'binary', multi=True),
    ExportFormat('bev_stitcher', 'Surround view', 'Reference stitcher', 'C++, PY',
                 lambda p, v: ['bev_lut/stitcher/bev_stitch.cpp', 'bev_lut/stitcher/CMakeLists.txt',
                               'bev_lut/stitcher/bev_stitch.py', 'bev_lut/stitcher/README.md',
                               'bev_lut/stitcher/LICENSE', 'bev_lut/stitcher/view_stitch.py'], 'text', multi=True),
    ExportFormat('viewport_png', 'Images', 'Viewport', 'PNG', lambda p, v: 'viewport.png', 'binary'),
    ExportFormat('bev_png', 'Images', "Bird's-eye", 'PNG', lambda p, v: 'birds-eye.png', 'binary'),
    ExportFormat('camera_views_png', 'Images', 'All camera views', 'PNG ×N',
                 lambda p, v: [f'views/{safe_tags(v)[c.uid]}.png' for c in _view_cams(v)], 'binary', multi=True),
    # research and AV-stack bridges: modules that write their own folder (_BRIDGES); not in the default set
    ExportFormat('plucker_rays', 'Research', 'Plücker rays per pixel (stride 16)', 'NPZ ×N, JSON',
                 lambda p, v: ['plucker/plucker_manifest.json'] + [f'plucker/plucker_{t}.npz'
                                                                   for t in safe_tags(v).values()],
                 'binary', multi=True, default=False),
    ExportFormat('occupancy_density', 'Research', 'Occupancy voxel ray density (Occ3D grid)', 'NPZ, JSON, PNG',
                 lambda p, v: ['occupancy/occupancy_density.npz', 'occupancy/occupancy_density.json'], 'binary',
                 multi=True, default=False),
    ExportFormat('rectify_maps', 'Research', 'Virtual pinhole per camera (remap tables)', 'YAML, NPZ ×N',
                 lambda p, v: [f'rectify/{t}_virtual.yaml' for t in safe_tags(v).values()], 'binary', multi=True,
                 default=False),
    ExportFormat('rectify_canonical', 'Research', 'One canonical camera for every camera (remap tables)', 'YAML, NPZ ×N',
                 lambda p, v: [f'rectify_canonical/{t}_virtual.yaml' for t in safe_tags(v).values()], 'binary',
                 multi=True, default=False),
    ExportFormat('rig_gap', 'Research', 'Cross-rig domain gap against the other variants', 'JSON, PNG',
                 lambda p, v: [f'rig_gap/{_slug(o.name)}/rig_gap.json' for o in p.variants
                               if o.uid != v.uid and o.cameras], 'binary', multi=True, default=False),
    ExportFormat('stress_test', 'Research', 'Calibration stress test (moderate): schedule + perturbed calibrations',
                 'JSON, CSV, MD', lambda p, v: ['stress/stress_schedule.json', 'stress/stress_schedule.csv',
                                                'stress/stress_report.md'], 'binary', multi=True, default=False),
    ExportFormat('gsplat_bridge', 'Research', '3DGS / 3DGUT / Nerfstudio rig (cameras, timing, lidar beams)',
                 'JSON, TXT', lambda p, v: ['gsplat/rig_timing.json', 'gsplat/nerfstudio/transforms.json',
                                            'gsplat/3dgut/ncore_sensors.json'], 'binary', multi=True, default=False),
    ExportFormat('stack_autoware', 'AV stack', 'Autoware sensor kit calibration', 'YAML',
                 lambda p, v: ['autoware/vantage_sensor_kit_description/config/sensors_calibration.yaml',
                               'autoware/vantage_sensor_kit_description/config/sensor_kit_calibration.yaml',
                               'autoware/README.md'], 'text', multi=True, default=False),
    ExportFormat('stack_navsim', 'AV stack', 'NAVSIM cameras and sensor config', 'JSON, PY',
                 lambda p, v: ['navsim/vantage_cams.json', 'navsim/vantage_sensor_config.py'], 'text', multi=True,
                 default=False),
    ExportFormat('stack_hugsim', 'AV stack', 'HUGSIM camera config', 'YAML', lambda p, v: ['hugsim/vantage_camera.yaml'], 'text',
                 multi=True, default=False),
    ExportFormat('stack_mmdet3d', 'AV stack', 'MMDetection3D multi-view config, ego masks and crops', 'PY, JSON, PNG',
                 lambda p, v: ['mmdet3d/vantage_nus_multiview.py', 'mmdet3d/vantage_rig_infos.json'], 'binary',
                 multi=True, default=False),
    ExportFormat('stack_openpcdet', 'AV stack', 'OpenPCDet dataset config (lidar)', 'YAML, JSON',
                 lambda p, v: (['openpcdet/vantage_custom_dataset.yaml', 'openpcdet/vantage_lidar.json']
                               if any(s.kind == 'lidar' for s in v.sensors) else ['openpcdet/NOT_WRITTEN.txt']),
                 'text', multi=True, default=False),
    ExportFormat('stack_lerobot', 'AV stack', 'LeRobot dataset features and calibration sidecar', 'JSON',
                 lambda p, v: ['lerobot/meta/info.json', 'lerobot/meta/vantage_calibration.json'], 'text',
                 multi=True, default=False),
    ExportFormat('perception_records', 'Research', 'Perception records of the learned model (anonymised)', 'JSONL',
                 _perception_records_names, 'binary', multi=True, default=False),
    ExportFormat('foxglove_mcap', 'Research','Foxglove scene (frustums, blind volume, ego masks, TF)', 'MCAP',
                 lambda p, v: 'foxglove/vantage_scene.mcap', 'binary', default=False),
    ExportFormat('dxf', 'Mount points', 'Mount points', 'DXF', lambda p, v: 'mount-points.dxf', 'text'),
    ExportFormat('step', 'Mount points', 'Mount points', 'STEP', lambda p, v: 'mount-points.step', 'text'),
]
from .exporters17 import FORMATS17 as _F17, export_formats as _r17_formats      # noqa: E402  (round 17's studies)
FORMATS += _r17_formats(ExportFormat)
from .exporters18 import FORMATS18 as _F18, export_formats as _r18_formats      # noqa: E402  (round 18's studies)
FORMATS += _r18_formats(ExportFormat)
_BY_ID = {f.id: f for f in FORMATS}
_IMAGE_KEYS = {'viewport_png': ('viewport', 'viewport capture'), 'bev_png': ('bev', "bird's-eye capture")}


def format_by_id(fmt_id: str) -> ExportFormat:
    try:
        return _BY_ID[fmt_id]
    except KeyError:
        raise ValueError(f'Unknown export format {fmt_id!r}. Known: {", ".join(_BY_ID)}') from None


# ====================================================================== context and dispatch
# Tests fix the time of an export by replacing exporters._now: _now and the two functions that read it (_context and
# _render_files) stay in this file, so that they read the replaced one.
def _now() -> _dt.datetime:
    return _dt.datetime.now().astimezone().replace(microsecond=0)


def _context(project: Project, result, opts: ExportOptions) -> _Ctx:
    opts = opts or ExportOptions()
    frame = opts.frame or project.frame
    if frame not in FRAME_PRESETS:
        raise ValueError(f'Unknown frame {frame!r}; use one of {", ".join(FRAME_PRESETS)}.')
    if opts.units not in ('m', 'mm'):
        raise ValueError(f"Unknown units {opts.units!r}; use 'm' or 'mm'.")
    if opts.angles not in ('deg', 'rad'):
        raise ValueError(f"Unknown angles {opts.angles!r}; use 'deg' or 'rad'.")
    variant = None
    if result is not None and getattr(result, 'variant_uid', ''):
        variant = project.variant_by_uid(result.variant_uid)
    variant = variant or project.variant
    import copy
    q = copy.copy(project)          # shallow: only the frame differs
    q.frame = frame
    origin = np.asarray(q.origin_offset(), float)
    ctx = _Ctx(project, variant, result, opts, frame, opts.units, opts.angles, origin, _now())
    tags = safe_tags(variant)
    ctx.models = [camera_model(project, c, origin, ctx.scale, tags[c.uid]) for c in variant.cameras]
    return ctx


def _render(fmt_id: str, ctx: _Ctx) -> list:
    """[(relative path, bytes)] for one format, every JSON object in it carrying its provenance block (core.provenance:
    the version and environment, the project's and variant's content hashes, the settings, the result's hash). The
    preview and the files written both come from here, so they stay the same."""
    from . import provenance as PV
    out = {'option': '--export', 'format': fmt_id} if PV.current_batch() else {'format': fmt_id}
    return PV.stamp_files(_render_files(fmt_id, ctx), ctx.project, output=out, variant=ctx.variant, study=fmt_id,
                          export={'format': fmt_id, 'frame': ctx.frame, 'units': ctx.units, 'angles': ctx.angles},
                          when=ctx.now, cache=ctx.meta)


# format id -> (core module, function, folder, keyword arguments): research and AV-stack bridges that write their own
# files (into a temporary folder here, then handed back like every other format's)
_BRIDGES = {
    'plucker_rays': ('plucker', 'export_plucker', 'plucker', {'stride': 16, 'dtype': 'float16', 'frame': 'vehicle'}),
    'occupancy_density': ('occupancy', 'export_occupancy', 'occupancy', {}),
    'rectify_maps': ('rectify', lambda m, q, e, td: m.export_rectify(q, td, mode='pinhole'), 'rectify', {}),
    'rectify_canonical': ('rectify', lambda m, q, e, td: m.export_rectify(q, td, mode='canonical'), 'rectify_canonical',
                          {}),
    'rig_gap': ('rig_gap', lambda m, q, e, td: _rig_gap_all(m, q, e, td), 'rig_gap', {}),
    'stress_test': ('stress', lambda m, q, e, td: m.export_stress(q, e, td, m.StressSettings.from_dict(
        {'severity': 'moderate'})), 'stress', {}),
    'gsplat_bridge': ('gsplat_bridge', lambda m, q, e, td: m.export_gsplat_bridge(q, e, td), 'gsplat', {}),
    **{f'stack_{t}': ('stack_exports', (lambda t_: lambda m, q, e, td: m.EXPORTERS[t_](q, e, td))(t), t,
                      {'_own_folder': True})        # these write their own <target>/ folder
       for t in ('autoware', 'navsim', 'hugsim', 'mmdet3d', 'openpcdet', 'lerobot')},
    'foxglove_mcap': ('viz_bridge', lambda m, q, e, td: m.export_foxglove_mcap(q, e, os.path.join(td, 'vantage_scene.mcap')),
                      'foxglove', {}),
}


def _rig_gap_all(m, q, eng, td):
    """The exported variant against every other variant of the project (with sensors or cameras): one folder each."""
    a = m.rig_from_variant(q, q.variant, engine=eng)
    for v in q.variants:
        if v.uid == q.variant.uid or not v.cameras:
            continue
        b = m.rig_from_variant(q, v, engine=eng)
        m.export_rig_gap(a, b, os.path.join(td, _slug(v.name)))


def _bridge_files(fmt_id: str, ctx: _Ctx) -> list:
    """[(relative path, bytes)] of a bridge format: its module writes into a temporary folder, the files come back
    under the format's folder; the exported variant is made active on a shallow copy of the project."""
    import copy
    import importlib
    import tempfile
    from .analysis import Engine
    mod, fn, sub, kw = _BRIDGES[fmt_id]
    kw = dict(kw)
    own = kw.pop('_own_folder', False)
    m = importlib.import_module(f'.{mod}', __package__)
    q = copy.copy(ctx.project)
    q.active_uid = ctx.variant.uid
    eng = ctx.opts.engine or Engine()
    out = []
    with tempfile.TemporaryDirectory(prefix='vantage-export-') as td:
        try:
            if callable(fn):
                fn(m, q, eng, td, **kw)
            else:
                getattr(m, fn)(q, eng, td, **kw)
        except ValueError as e:              # the format does not apply to this variant (OpenPCDet without a lidar)
            return [(f'{sub}/NOT_WRITTEN.txt', f'{format_by_id(fmt_id).label}: not written for '
                                               f'{ctx.variant.name}: {e}\n'.encode('utf-8'))]
        for root, _, files in os.walk(td):
            for f in sorted(files):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, td).replace(os.sep, '/')
                with open(full, 'rb') as fh:
                    out.append((rel if own else f'{sub}/{rel}', fh.read()))
    if not out:
        out.append((f'{sub}/NOT_WRITTEN.txt', f'{format_by_id(fmt_id).label}: nothing to write for '
                                              f'{ctx.variant.name}.\n'.encode('utf-8')))
    return sorted(out)


def _render_files(fmt_id: str, ctx: _Ctx) -> list:
    """[(relative path, bytes)] for one format."""
    if fmt_id in _BRIDGES:
        return _bridge_files(fmt_id, ctx)
    fmt = format_by_id(fmt_id)
    name = lambda: _names(fmt, ctx.project, ctx.variant)[0]
    t = lambda s: s.encode('utf-8')
    if fmt_id == 'mount_sheet_pdf':
        data, pages = _mount_sheet_pdf(ctx)
        ctx.meta[fmt_id] = {'pages': pages}
        return [(name(), data)]
    if fmt_id == 'report_html':
        return [(name(), t(_report_html_file(ctx)))]
    if fmt_id == 'report_pdf':
        data, pages = _report_pdf(ctx)
        ctx.meta[fmt_id] = {'pages': pages}
        return [(name(), data)]
    if fmt_id == 'extrinsics_json':
        return [(name(), t(_extrinsics_json(ctx)))]
    if fmt_id == 'extrinsics_yaml':
        return [(name(), t(_extrinsics_yaml(ctx)))]
    if fmt_id == 'extrinsics_csv':
        return [(name(), t(_extrinsics_csv(ctx)))]
    if fmt_id == 'opencv_yaml':
        return [(f'opencv/{cm.tag}.yaml', t(_opencv_yaml(ctx, cm))) for cm in ctx.models]
    if fmt_id == 'ros2':
        return [('vantage_cameras.urdf', t(_urdf(ctx))), ('static_tf.launch.py', t(_launch(ctx)))]
    if fmt_id == 'nuscenes_calib':
        return _nuscenes(ctx)
    if fmt_id == 'kitti_calib':
        return _kitti(ctx)
    if fmt_id == 'ros_camera_info':
        return [(f'camera_info/{cm.tag}.yaml', t(_camera_info(ctx, cm))) for cm in ctx.models]
    if fmt_id == 'kalibr_camchain':
        return _kalibr(ctx)
    if fmt_id == 'jetson_json':
        return [(name(), t(_jetson_json(ctx)))]
    if fmt_id in _IMAGE_KEYS:
        key, what = _IMAGE_KEYS[fmt_id]
        return [(name(), _image_bytes(ctx, key, what))]
    if fmt_id == 'camera_views_png':
        return _camera_view_files(ctx)
    if fmt_id == 'bev_lut':
        from .stitch import lut_files
        return [(f'bev_lut/{n}', d) for n, d in lut_files(_lut(ctx), ctx.project, ctx.variant)]
    if fmt_id == 'bev_stitcher':
        from .stitch import runtime_files
        return [(f'bev_lut/stitcher/{n}', d) for n, d in runtime_files()]
    if fmt_id == 'bowl_mesh':
        return [(f'bowl/{n}', d) for n, d in _bowl(ctx)]
    if fmt_id == 'blind_volume':
        return [(n, t(d)) for n, d in _blind_volume(ctx)]
    if fmt_id == 'guidelines':
        return _guidelines(ctx)
    if fmt_id == 'stitched_objects':
        return [(f'stitched_objects/{n}', d) for n, d in _stitched(ctx)]
    if fmt_id == 'perception_range':
        return [(f'perception_range/{n}', d) for n, d in _perception(ctx)]
    if fmt_id == 'sensor_coverage':
        return [(f'sensor_coverage/{n}', d) for n, d in _sensor_coverage(ctx)]
    if fmt_id == 'sync_plan':
        return [(f'sync_plan/{n}', d) for n, d in _sync_plan(ctx)]
    if fmt_id == 'clock_tree':
        from . import clock_tree as CT
        res = CT.run(ctx.project, variant=ctx.variant)
        return [(f'clock_tree/{n}', d) for n, d in CT.files(res, ctx.project)]
    if fmt_id == 'recording_budget':
        from . import recording as RB
        return [(f'recording_budget/{n}', d) for n, d in RB.files(RB.budget(ctx.project, ctx.variant), ctx.project)]
    if fmt_id == 'power_budget':
        from . import power as PW
        return [(f'power_budget/{n}', d) for n, d in PW.files(PW.run(ctx.project, variant=ctx.variant), ctx.project)]
    if fmt_id == 'housings':
        from . import housings as HS
        from .analysis import Engine
        res = HS.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'housings/{n}', d) for n, d in HS.files(res, ctx.project)]
    if fmt_id == 'suspension_load_cases':
        from . import suspension as SU
        from .analysis import Engine
        res = SU.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant,
                     cell=max(ctx.project.analysis.cell_m, 0.05))
        return [(f'suspension/{n}', d) for n, d in SU.files(res, ctx.project)]
    if fmt_id == 'requirements':
        from . import requirements as RQ
        res = RQ.run(ctx.project, ctx.opts.engine, variant=ctx.variant)
        return [(f'requirements/{n}', d) for n, d in RQ.files(res, ctx.project)]
    if fmt_id == 'brackets':
        from . import brackets as BR
        from .analysis import Engine
        res = BR.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return BR.files(res, ctx.project)            # names already 'brackets/…'
    if fmt_id == 'fleet':
        from . import fleet as FL
        return [(f'fleet/{n}', d) for n, d in FL.files(FL.run(ctx.project), ctx.project)]
    if fmt_id == 'exposure':
        from . import exposure as XP
        from .analysis import Engine
        res = XP.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'exposure/{n}', d) for n, d in XP.files(res, ctx.project)]
    if fmt_id == 'isp':
        from . import isp_photometrics as ISP
        from .analysis import Engine
        res = ISP.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'isp/{n}', d) for n, d in ISP.files(res, ctx.project)]
    if fmt_id == 'calib_coach':
        from . import calib_coach as CCH
        from .analysis import Engine
        if not any(c.visible for c in ctx.variant.cameras):
            return []                                   # nothing to coach (its names are none, too)
        try:
            res = CCH.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        except ValueError:                              # lidar mode without a camera–lidar pair
            return []
        return [(f'calib_coach/{n}', d) for n, d in CCH.files(res, ctx.project)] if res is not None else []
    if fmt_id == 'observability':
        from . import observability as OB
        from .analysis import Engine
        res = OB.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'observability/{n}', d) for n, d in OB.files(res, ctx.project)]
    if fmt_id == 'harness':
        from . import harness as HN
        return [(f'harness/{n}', d) for n, d in HN.files(HN.run(ctx.project, ctx.opts.engine, variant=ctx.variant),
                                                         ctx.project)]
    if fmt_id == 'terrain':
        from . import terrain as TR
        from .analysis import Engine
        res = TR.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'terrain/{n}', d) for n, d in TR.files(res, ctx.project)]
    if fmt_id == 'thermo_vib':
        from . import thermo_vib as TV
        return [(f'thermo_vib/{n}', d) for n, d in TV.files(TV.run(ctx.project, variant=ctx.variant), ctx.project)]
    if fmt_id == 'critical_targets':
        from . import critical as CR
        from .analysis import Engine
        res = CR.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'critical_targets/{n}', d) for n, d in CR.files(res, ctx.project)]
    if fmt_id == 'materials':
        from . import materials as MT
        from .analysis import Engine
        res = MT.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'materials/{n}', d) for n, d in MT.files(res, ctx.project)]
    if fmt_id == 'weather':
        from . import weather as WX
        from .analysis import Engine
        res = WX.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'weather/{n}', d) for n, d in WX.files(res, ctx.project)]
    if fmt_id == 'ci_templates':
        from . import automation as AU
        return AU.ci_files(ctx.project, now=_now().timestamp())
    if fmt_id == 'diff_optim':
        from . import diff_optim as DO
        from .analysis import Engine
        if not _diff_optim_names(ctx.project, ctx.variant):
            return []
        res = DO.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'diff_optim/{n}', d) for n, d in DO.files(res, ctx.project)]
    if fmt_id == 'experiment':
        from . import experiments as EXP
        from .analysis import Engine
        if not _experiment_names(ctx.project, ctx.variant):
            return []                                       # no experiment in the project that can run
        st = EXP.settings_of(ctx.project)
        res = EXP.run(ctx.project, ctx.opts.engine or Engine(), st, variant=None if st.variant else ctx.variant)
        return [(f'experiment/{n}', d) for n, d in EXP.files(res, ctx.project)] if res is not None else []
    if fmt_id == 'sim_campaign':
        from . import simcampaign as SC
        if not _sim_campaign_names(ctx.project, ctx.variant):
            return []                                       # no drive of the campaign on disk
        st, _, _ = _campaign_for(ctx.project, ctx.variant)
        res = SC.run(ctx.project, ctx.opts.engine, st, phases=('analyse',))
        return [(f'sim_campaign/{n}', d) for n, d in SC.files(res, ctx.project)] if res is not None else []
    if fmt_id == 'detection_quality':
        from . import detection_eval as DE
        if not _detection_names(ctx.project, ctx.variant):
            return []
        res = DE.run(ctx.project, settings=DE.settings_of(ctx.project))
        return [(f'detection_quality/{n}', d) for n, d in DE.files(res, ctx.project)] if res is not None else []
    if fmt_id == 'log_replay':
        from . import splat_reproject as SP
        from .analysis import Engine
        if not _log_replay_names(ctx.project, ctx.variant):
            return []
        res = SP.run(ctx.project, ctx.opts.engine or Engine(), variant=ctx.variant)
        return [(f'log_replay/{n}', d) for n, d in SP.files(res, ctx.project)] if res is not None else []
    if fmt_id in _R14:
        return _r14_files(fmt_id, ctx)
    if fmt_id in _F17:
        from .analysis import Engine
        from . import exporters17 as X17
        return X17.files(fmt_id, ctx.project, ctx.variant, ctx.opts.engine or Engine())
    if fmt_id in _F18:
        from .analysis import Engine
        from . import exporters18 as X18
        return X18.files(fmt_id, ctx.project, ctx.variant, ctx.opts.engine or Engine())
    if fmt_id == 'sim_rig':
        from . import simrig as SR
        if not _sim_rig_names(ctx.project, ctx.variant):
            return []
        return [(f'carla/{n}', d) for n, d in SR.files(SR.build(ctx.project, variant=ctx.variant), ctx.project)]
    if fmt_id == 'gnss_imu':
        from . import gnss as GN
        return [(f'gnss_imu/{n}', d) for n, d in GN.files(GN.run(ctx.project, ctx.opts.engine, variant=ctx.variant),
                                                          ctx.project)]
    if fmt_id == 'dxf':
        return [(name(), _dxf(ctx).encode('cp1252', errors='replace'))]
    if fmt_id == 'step':
        return [(name(), t(_step(ctx)))]
    raise ValueError(f'Unknown export format {fmt_id!r}')


# round 14 formats: format id -> its folder
_R14 = {'rig_perception': 'rig_perception', 'redrive': 'redrive', 'foundation_range': 'foundation_range',
        'robust_perception': 'robust_perception', 'risk_coverage': 'risk_coverage', 'design_options': 'design_options',
        'perf_model': 'perf_model', 'fleet_twin': 'fleet_twin', 'fleet_twin_schedule': 'fleet_twin',
        'fleet_twin_tolerances': 'fleet_twin', 'perception_records': 'perception_records'}
_FLEET_TWIN_FILES = {'fleet_twin': ('fleet_twin.json', 'fleet_twin.csv', 'fleet_twin.png'),
                     'fleet_twin_schedule': ('fleet_twin_schedule.csv',),
                     'fleet_twin_tolerances': ('fleet_twin_tolerances.json',)}


def _not_written(fmt_id: str, text: str) -> list:
    return [(f'{_R14[fmt_id]}/NOT_WRITTEN.txt', f'{format_by_id(fmt_id).label}: {text}\n'.encode('utf-8'))]


def _r14_files(fmt_id: str, ctx: _Ctx) -> list:
    """[(relative path, bytes)] of a round-14 format. A heavy study runs here only when its names say it can (the
    detection-quality pattern); the cheap ones always run."""
    from .analysis import Engine
    p, v, sub = ctx.project, ctx.variant, _R14[fmt_id]
    eng = ctx.opts.engine or Engine()
    put = lambda files: [(f'{sub}/{n}', d) for n, d in files]          # noqa: E731
    if fmt_id == 'risk_coverage':
        from . import risk_coverage as RC
        if not _risk_names(p, v):
            return []
        return put(RC.files(RC.run(p, eng, variant=v), p))
    if fmt_id in _FLEET_TWIN_FILES:
        from . import fleet_twin as FT
        res = FT.run(p, eng)
        if res is None:
            return _not_written(fmt_id, 'the fleet twin could not run.')
        keep = _FLEET_TWIN_FILES[fmt_id]
        # the schedule CSV's \r\n as \n, as the other text formats write (their preview is the text itself)
        return put([(n, d.replace(b'\r\n', b'\n') if n.endswith('.csv') and fmt_id != 'fleet_twin' else d)
                    for n, d in FT.files(res, p) if n in keep])
    if fmt_id == 'perception_records':
        from . import perf_model as PM
        if _perception_records_names(p, v)[0].endswith('NOT_WRITTEN.txt'):
            return _not_written(fmt_id, 'the learned model\'s record store holds no perception record yet (Rig '
                                        'perception, Foundation models and Robust perception write them).')
        import tempfile
        with tempfile.TemporaryDirectory(prefix='vantage-export-') as td:
            path = os.path.join(td, 'perception_records.jsonl')
            PM.export_records(path, anonymise=True, store=PM.store_for(p))
            with open(path, 'rb') as fh:
                return put([('perception_records.jsonl', fh.read())])
    if fmt_id == 'perf_model':
        from . import perf_model as PM
        model = PM.load_model() if not _perf_model_names(p, v)[0].endswith('NOT_WRITTEN.txt') else None
        if model is None:
            return _not_written(fmt_id, f'no saved model to describe {v.name} with: train one on Analysis ▸ '
                                        'Learned detection model (it needs perception records).')
        res = PM.run(p, eng, variant=v, model=model)
        return put(PM.files(res, p)) if res is not None else []
    if fmt_id == 'rig_perception':
        from . import rig_perception as RP
        if not _rig_perception_names(p, v):
            return []
        res = RP.run(p, eng, RP.settings_of(p), variant=v)
        return put(RP.files(res, p)) if res is not None else []
    if fmt_id == 'foundation_range':
        from . import foundation_range as FR
        if not _foundation_names(p, v):
            return []
        res = FR.run(p, eng, FR.settings_of(p), variant=v)
        return put(FR.files(res, p)) if res is not None else []
    if fmt_id == 'robust_perception':
        from . import robust_perception as RB
        if not _robust_names(p, v):
            return []
        res = RB.run(p, eng, RB.settings_of(p), variant=v)
        return put(RB.files(res, p)) if res is not None else []
    if fmt_id == 'redrive':
        from . import redrive as RDV
        if not _redrive_names(p, v):
            return []
        res = RDV.run(p, eng, RDV.settings_of(p))
        return put(RDV.files(res, p)) if res is not None else []
    if fmt_id == 'design_options':
        from . import rig_designer as DSG
        if not _design_names(p, v):
            return []
        res = DSG.run(p, eng, DSG.settings_of(p), variant=v)
        return put(DSG.files(res, p)) if res is not None else []
    raise ValueError(f'Unknown export format {fmt_id!r}')


# ====================================================================== preview and export
def _display_dir(opts: ExportOptions, variant: Variant) -> str:
    if opts and opts.out_dir:
        parts = [x for x in os.path.normpath(opts.out_dir).replace('\\', '/').split('/') if x]
        return '/'.join(parts[-2:]) if parts else '.'
    return f'exports/{_slug(variant.name)}'


def _note(path: str, text: str) -> str:
    if path.endswith(('.urdf', '.xml', '.html')):
        return f'<!-- {text} -->'
    return f'# {text}'


def _size_text(n: int) -> str:
    if n < 1024:
        return f'{n} B'
    if n < 1024 * 1024:
        return f'{n / 1024:.0f} KB'
    return f'{n / 1024 / 1024:.1f} MB'


PREVIEW_CHARS = 60_000          # characters of a file shown in the preview of a format of several files
_PREVIEW_TEXT = ('.json', '.txt', '.csv', '.yaml', '.yml', '.md', '.py', '.xml', '.urdf', '.launch', '.sh', '.toml')


def _files_preview(files: list, base: str) -> tuple[str, str, int]:
    """The preview of a format that writes several files, not all of them text (a study's JSON, CSV and figures, the
    brackets' STLs, a research bridge's arrays): every file it writes with the total size, then the first JSON or
    text file as written (what the others are figures and tables of). The path is that file's; the size is all of
    them, as the text formats' preview counts it."""
    total = sum(len(d) for _, d in files)
    shown = ', '.join(n.rsplit('/', 1)[-1] for n, _ in files[:12]) + \
        (f' and {len(files) - 12} more' if len(files) > 12 else '')
    head = f'{len(files)} file{"s" * (len(files) != 1)} · {_size_text(total)}: {shown}'
    doc = next(((n, d) for n, d in files if n.lower().endswith('.json')), None) or \
        next(((n, d) for n, d in files if n.lower().endswith(_PREVIEW_TEXT)), None)
    if doc is None:
        return f'{base}/{files[0][0]}', head, total
    text = doc[1].decode('utf-8', 'replace')
    if len(text) > PREVIEW_CHARS:
        text = text[:PREVIEW_CHARS] + f'\n… ({len(text) - PREVIEW_CHARS:,} more characters in the file)'
    return f'{base}/{doc[0]}', f'{head}\n\n{doc[0].rsplit("/", 1)[-1]}:\n{text}', total


def preview(fmt_id: str, project: Project, result, opts: ExportOptions) -> tuple[str, str, int]:
    """(relative path of the first file, exact text or a short description, size in bytes)."""
    fmt = format_by_id(fmt_id)
    ctx = _context(project, result, opts)
    base = _display_dir(ctx.opts, ctx.variant)
    names = _names(fmt, project, ctx.variant)
    first = f'{base}/{names[0]}' if names else f'{base}/'

    if fmt_id == 'jetson_json' and jetson_unavailable(project):
        return first, f'Not available: {jetson_unavailable(project)}', 0
    if fmt.kind == 'text':
        files = _render(fmt_id, ctx)
        if not files:
            return first, 'No cameras in this variant.', 0
        total = sum(len(b) for _, b in files)
        text = files[0][1].decode('utf-8')
        if len(files) > 1:
            rest = [n for n, _ in files[1:]]
            shown = ', '.join(rest[:6]) + (f' and {len(rest) - 6} more' if len(rest) > 6 else '')
            text += '\n' + _note(files[0][0], f'Preview shows {files[0][0]} only. Also written: {shown} '
                                              f'({len(files)} files, {total} bytes in all).') + '\n'
        return f'{base}/{files[0][0]}', text, total

    if fmt_id in _IMAGE_KEYS or fmt_id == 'camera_views_png':
        if fmt_id in _IMAGE_KEYS:
            key, what = _IMAGE_KEYS[fmt_id]
            data = ctx.images.get(key)
            if not data:
                return first, f'Not available: no {what} was supplied. Export will fail until there is one.', 0
            sz = _png_size(bytes(data))
            dims = f'{sz[0]} × {sz[1]} px' if sz else 'not PNG data'
            return first, f'PNG · {dims} · {_size_text(len(data))}', len(data)
        cams = _view_cams(ctx.variant)
        have = [(c, ctx.images.get(f'cam:{c.uid}')) for c in cams]
        missing = [c.tag for c, d in have if not d]
        total = sum(len(d) for _, d in have if d)
        sizes = {_png_size(bytes(d)) for _, d in have if d}
        dims = ' · ' + (f'{next(iter(sizes))[0]} × {next(iter(sizes))[1]} px each' if len(sizes) == 1 and
                        None not in sizes else 'mixed sizes') if total else ''
        desc = f'{len(cams)} PNG files (one per visible camera){dims}'
        if missing:
            desc += f' · missing: {", ".join(missing)}; export will fail until every view is supplied'
        return first, desc + (f' · {_size_text(total)}' if total else ''), total

    if fmt_id == 'bowl_mesh':
        if ctx.result is None:
            return first, 'Not available: the bowl needs an analysis result.', 0
        files = _render(fmt_id, ctx)
        total = sum(len(d) for _, d in files)
        meta = json.loads(dict(files)['bowl/bowl_lut.json'])
        return (f'{base}/bowl/bowl_lut.json', f'{len(files)} files · {meta["vertices"]} vertices, {meta["faces"]} triangles · '
                f'{len(meta["cameras"])} cameras · {_size_text(total)}\n\n' + dict(files)['bowl/bowl_lut.json'].decode('utf-8'),
                total)
    if fmt_id == 'guidelines':
        cams = _view_cams(ctx.variant)
        if not cams:
            return first, 'No visible cameras in this variant.', 0
        # only the first table: the previews render a parking scene through every camera, too slow to show live
        eng, st = _guideline_setup(ctx)
        doc = _guideline_doc(ctx, cams[0], eng, st)
        data = _json_compact(doc).encode('utf-8')
        head = {k: v for k, v in doc.items() if k not in ('static', 'directions')}
        dirs = ', '.join(f'{d} ({len(rows)} steering angles)' for d, rows in doc['directions'].items()) or \
            'no guideline in view'
        return (first, f'{2 * len(cams)} files: a table (JSON) and a preview (PNG) per visible camera · {names[0]}: '
                f'{dirs} · {_size_text(len(data))}\n\n' + _json(head), len(data))
    if fmt_id == 'stitched_objects':
        if ctx.result is None:
            return first, 'Not available: the map needs an analysis result.', 0
        files = _render(fmt_id, ctx)
        total = sum(len(d) for _, d in files)
        doc = json.loads(dict(files)['stitched_objects/stitched_objects.json'])
        m = doc['metrics']
        return (f'{base}/stitched_objects/stitched_objects.json',
                f'{doc["object"]["label"]}: vanishes on {m["vanish_m2"]} m², cut off on {m["cut_m2"]} m², '
                f'{len(doc["hotspots"])} hotspots · {_size_text(total)}\n\n'
                + dict(files)['stitched_objects/stitched_objects.json'].decode('utf-8'), total)
    if fmt_id == 'perception_range':
        files = _render(fmt_id, ctx)
        total = sum(len(d) for _, d in files)
        doc = json.loads(dict(files)['perception_range/perception_range.json'])
        passed = sum(v['pass'] for s in doc['sectors'] for v in s['classes'].values())
        checks = sum(len(s['classes']) for s in doc['sectors'])
        head = {k: v for k, v in doc.items() if k not in ('azimuth', 'per_class', 'per_camera')}
        return (f'{base}/perception_range/perception_range.json',
                f'{len(doc["classes"])} objects × {len(doc["azimuth"])} directions · {passed} of {checks} sector checks '
                f'pass · {len(doc["stereo"]["pairs"])} overlapping camera pairs · {_size_text(total)}\n\n'
                f'(the per-direction ranges are left out of this preview)\n' + _json(head), total)
    if fmt_id == 'sensor_coverage':
        files = _render(fmt_id, ctx)
        total = sum(len(d) for _, d in files)
        doc = json.loads(dict(files)['sensor_coverage/sensor_coverage.json'])
        head = {k: v for k, v in doc.items() if k not in ('azimuth', 'per_class', 'ground_density', 'lidars', 'radars',
                                                          'ground_blind_from_body')}
        verdicts = [c['verdict'] for s in doc['sectors'] for c in s['classes'].values()] \
            if doc.get('sectors') and isinstance(doc['sectors'][0].get('classes'), dict) else []
        counts = ', '.join(f'{verdicts.count(v)} {v}' for v in ('redundant', 'single', 'gap')) if verdicts else ''
        return (f'{base}/sensor_coverage/sensor_coverage.json',
                f'{len(doc.get("lidars", []))} lidars, {len(doc.get("radars", []))} radars'
                + (f' · sector checks: {counts}' if counts else '') + f' · {_size_text(total)}\n\n'
                f'(the per-direction ranges, per-lidar figures and the ground density are left out of this preview)\n'
                + _json(head), total)
    if fmt_id == 'diff_optim':                  # 10–40 s of refinement: described, not run, for the preview
        if not names:
            return first, 'Nothing to refine: the variant needs a vehicle body and a visible camera.', 0
        return (first, f'The gradient refinement of {ctx.variant.name} runs when exported (10–40 s on the sample) · '
                       f'{len(names)} files: ' + ', '.join(os.path.basename(x) for x in names), 0)
    if fmt_id == 'calib_coach':                 # seconds of simulated technicians: described, not run
        if not names:
            return first, 'No visible camera in this variant: nothing to coach.', 0
        return (first, 'The calibration coach\'s views to the requirement, coached against random technicians, are '
                       'counted when exported (seconds per camera) · ' + ', '.join(os.path.basename(x) for x in names),
                0)
    if fmt_id == 'experiment':
        from . import experiments as EXP
        if not names:
            st = EXP.settings_of(project)
            why = EXP.errors(project, st) if (st.factors or st.responses) else []
            return first, ('No experiment to run: ' + ' '.join(why) if why else
                           'No experiment in this project: set one up on Analysis ▸ Experiments.'), 0
        st = EXP.settings_of(project)
        n = EXP.point_count(EXP.factors_of(st), st)
        return (first, f'{EXP.DESIGN_LABEL[st.design]}: {n:,} design points, {len(st.factors)} factors, '
                       f'{len(st.responses)} responses · the experiment runs when exported (the page\'s Estimate '
                       f'times it) · {len(names)} files: ' + ', '.join(os.path.basename(x) for x in names), 0)
    if fmt_id == 'sim_campaign':
        from . import simcampaign as SC
        st, pl, out = _campaign_for(project, ctx.variant)
        if not names:
            return first, (f'No drive of the campaign "{st.name}" on disk yet: run it on Simulate ▸ Simulation '
                           'campaigns (it drives CARLA), then export it here.'), 0
        est = SC.estimate(project, st, pl, out)
        return (first, f'The campaign "{st.name}" analysed from its drives and checks on disk ({est["done"]} of '
                       f'{est["drives"]} drives done): detection probability per fault size with Wilson intervals, '
                       'thresholds, false alarms (a check that cannot judge on CARLA, the as-built check\'s mount '
                       'verdict, listed apart and marked), accuracy, the weather tables when it has them, figures and '
                       'an HTML report. Nothing is driven or checked when exported (Simulate ▸ Simulation campaigns '
                       'runs it) · '
                       f'{len(names)} files or more: ' + ', '.join(os.path.basename(x) for x in names), 0)
    if fmt_id == 'log_replay':                  # minutes on a recorded drive: described, not run, for the preview
        if not names:
            return first, ('No recorded drive chosen: open one on Simulate ▸ Log replay (a nuScenes folder, a CARLA '
                           'run or a ROS 2 bag).'), 0
        return (first, 'The drive is rebuilt as 3D Gaussians, validated and rendered through both rigs when exported '
                       '(minutes; the scene is cached in the working folder) · ' +
                       ', '.join(os.path.basename(x) for x in names), 0)
    if fmt_id == 'detection_quality':
        from . import detection as DT
        from . import detection_eval as DE
        st = DE.settings_of(project)
        if not names:
            if not st.recordings:
                why = 'no recording chosen: add CARLA drives with ground truth on Simulate ▸ Detection quality.'
            elif not DT.status(st.model)['verified']:
                why = 'the detector model is not downloaded: Simulate ▸ Detection quality ▸ Download.'
            else:
                why = 'a recording has no ground truth (ground_truth/index.json).'
            return first, 'Nothing to evaluate: ' + why, 0
        return (first, f'The detector ({DT.MODELS[st.model].name}) on the {len(st.recordings)} recording'
                       f'{"s" * (len(st.recordings) != 1)} of Simulate ▸ Detection quality against their ground '
                       'truth: recall, precision, AP and the detection range per camera, class and range, the rig '
                       'figure and the recordings compared, with bootstrap intervals. The detector runs when exported '
                       '(minutes per drive; its detections are cached in each recording, a second export takes '
                       f'seconds) · {len(names)} files or more: ' + ', '.join(os.path.basename(x) for x in names), 0)
    if fmt_id in _R14:
        return _r14_preview(fmt_id, project, ctx, names, first, base)
    if fmt_id in _F17:
        from . import exporters17 as X17
        return X17.preview(fmt_id, _render(fmt_id, ctx) if names else [], base, _size_text)
    if fmt_id in _F18:
        from . import exporters18 as X18
        return X18.preview(fmt_id, _render(fmt_id, ctx) if names else [], base, _size_text)
    if fmt_id == 'sim_rig':
        if not names:
            return first, 'Nothing to simulate: no visible camera, lidar or radar in this variant.', 0
        v = ctx.variant
        nc = sum(c.visible for c in v.cameras)
        ns = {k: sum(s.visible and s.kind == k for s in v.sensors) for k in ('lidar', 'radar', 'gnss', 'imu')}
        return (first, f'The rig as the CARLA bridge reads it (sim_rig.json: {nc} cameras, {ns["lidar"]} lidars, '
                       f'{ns["radar"]} radars, {ns["gnss"]} GNSS antennas, {ns["imu"]} IMUs, the CARLA car, weather '
                       'and tick plan) and every camera\'s remap tables from the pinhole views to the lens '
                       '(sim_remap.npz, tens of MB) · built when exported, a few seconds · run it with python -m '
                       'vantage.sim.carla_bridge sim_rig.json OUT from CARLA\'s Python', 0)
    if fmt_id == 'bev_lut':
        if ctx.result is None and ctx.opts.lut is None:
            return first, 'Not available: the remap tables need an analysis result.', 0
        files = _render(fmt_id, ctx)
        lut = _lut(ctx)
        total = sum(len(d) for _, d in files)
        return (f'{base}/bev_lut/bev_lut.json',
                f'{len(files)} files · {lut.nx} × {lut.ny} px at {lut.res * 1000:.0f} mm/px · {len(lut.uids)} cameras · '
                f'{_size_text(total)}\n\n' + files[0][1].decode('utf-8'), total)
    if fmt_id not in ('mount_sheet_pdf', 'report_pdf'):
        # every other format of several files (studies, brackets, research bridges): what is written, not the
        # PDF report's description below
        files = _render(fmt_id, ctx)
        if not files:
            return first, 'Nothing to export in this variant.', 0
        return _files_preview(files, base)
    data = _render(fmt_id, ctx)[0][1]
    pages = ctx.meta.get(fmt_id, {}).get('pages', 1)
    issues, _ = ctx.issues()
    ni = len(issues)
    iss = f'{ni} issue' + ('' if ni == 1 else 's')
    pg = f'{pages} page' + ('' if pages == 1 else 's')
    if fmt_id == 'mount_sheet_pdf':
        desc = f'A4 landscape · {pg} · camera table, plan view, {iss}'
    else:
        nimg = len(_image_list(ctx))
        nc = len(ctx.variant.cameras)
        parts = (['metrics'] if ctx.result is not None else ['no analysis result'])
        parts += [f'{nc} camera' + ('' if nc == 1 else 's')]
        parts += (['seams', 'density histogram'] if ctx.result is not None else []) + [iss]
        if nimg:
            parts.append(f'{nimg} image' + ('' if nimg == 1 else 's'))
        desc = f'A4 portrait · {pg} · ' + ', '.join(parts)
    return first, f'{desc} · {_size_text(len(data))}', len(data)


def _r14_preview(fmt_id, project, ctx, names, first, base) -> tuple[str, str, int]:
    """The preview of a round-14 format: the cheap ones rendered, the heavy ones described (they run when exported)."""
    listing = ', '.join(os.path.basename(x) for x in names)
    if fmt_id in ('risk_coverage', 'fleet_twin', 'perception_records', 'perf_model') and names and not (
            fmt_id == 'perf_model' and not names[0].endswith('NOT_WRITTEN.txt')):
        files = _render(fmt_id, ctx)
        total = sum(len(d) for _, d in files)
        head = files[0][1]
        path0 = f'{base}/{files[0][0]}'
        if files[0][0].endswith('NOT_WRITTEN.txt'):
            return path0, head.decode('utf-8'), total
        if fmt_id == 'risk_coverage':
            doc = json.loads(head)
            lines = [d.get('text') or f'{c}: {100 * (d.get("weighted") or 0):.0f} % of the pre-crash exposure'
                     for c, d in (doc.get('classes') or {}).items() if isinstance(d, dict)]
            return (path0, f'{doc["weight"]["text"]}, {doc["metric"]["text"].lower()} · {len(files)} files · '
                           f'{_size_text(total)}\n\n' + '\n'.join(lines), total)
        if fmt_id == 'perception_records':
            n_rec = head.count(b'\n')
            return (path0, f'{n_rec} perception records (vantage.perception_record/1), anonymised: no '
                           f'vehicle, project or variant names and no paths · {_size_text(total)}', total)
        doc = json.loads(head)                          # the fleet twin
        return (path0, f'{len(files)} files · {_size_text(total)}\n\n'
                + _json({k: v for k, v in doc.items() if k in ('schema', 'project', 'plan', 'as_of', 'findings')}),
                total)
    if fmt_id == 'perf_model':
        return (first, 'The saved learned model describes this variant when exported (a few seconds): predicted '
                       'recall per class and region with its interval, the cross-validated calibration and the '
                       f'variants ranked for a real evaluation · {listing}', 0)
    why = {'rig_perception': _rig_perception_why, 'foundation_range': _foundation_why,
           'robust_perception': _robust_why}.get(fmt_id)
    if not names:
        if why is not None:
            return first, 'Nothing to evaluate: ' + why(project), 0
        if fmt_id == 'redrive':
            return first, ('No recorded drive chosen (or no PyTorch): open one on Simulate ▸ Log replay and set up '
                           'the Re-drive tab.'), 0
        if fmt_id == 'design_options':
            return first, ('No accepted requirement: read the brief or documents on Analysis ▸ Design agent and '
                           'accept the rows the search should meet.'), 0
        return first, 'No visible camera in this variant.', 0
    text = {
        'rig_perception': 'The 3D detector (the lifted YOLOX boxes, or the approved external command) on the '
                          'recordings of Simulate ▸ Rig perception, per class and region, rig against rig with paired '
                          'intervals. It runs when exported (seconds with the 2D detections cached in the recordings, '
                          'minutes without) and also writes a map per class and rig and the perception records',
        'foundation_range': 'The foundation models of Simulate ▸ Foundation models on its recordings: detection range '
                            'per camera, class and model, usable depth. They run when exported (minutes on a GPU, '
                            'much longer on the CPU) and also write a P(detect) figure per camera and class, example '
                            'images and the perception records',
        'robust_perception': 'The tolerance builds of Simulate ▸ Robust perception through the detector: recall, '
                             'BEV error and ghosts per region with the band over builds. It runs when exported (tens '
                             'of minutes per recording with the detector on)',
        'redrive': 'The recorded drive of Simulate ▸ Log replay re-shot through the Re-drive tab\'s rig: the share '
                   'of each camera\'s field within the error budget, per region, and what is lost. The reconstruction '
                   'and the confidence calibration run when exported (minutes on a GPU) and also write the polar '
                   'maps',
        'design_options': 'The design agent on the accepted requirements of Analysis ▸ Design agent: a Pareto set of '
                          'complete rigs, each re-checked and critiqued. It runs when exported (2–3 minutes on the '
                          'sample) and also writes the trade-off chart'}[fmt_id]
    return first, f'{text} · {len(names)} files or more: {listing}', 0


def export(fmt_ids, project: Project, result, opts: ExportOptions, progress=None) -> list[str]:
    """Write the formats into opts.out_dir; returns the absolute paths written, in order."""
    ids = [fmt_ids] if isinstance(fmt_ids, str) else list(fmt_ids)
    for fid in ids:
        format_by_id(fid)
    ctx = _context(project, result, opts)
    out_dir = os.path.abspath(ctx.opts.out_dir or default_out_dir(project, ctx.variant))
    # fail before writing anything when a UI-supplied image is missing
    for fid in ids:
        if fid in _IMAGE_KEYS:
            _image_bytes(ctx, *_IMAGE_KEYS[fid])
        elif fid == 'camera_views_png':
            _camera_view_files(ctx)
        elif fid == 'bev_lut':
            _lut(ctx)
        elif fid == 'bowl_mesh':
            _bowl(ctx)
        elif fid == 'stitched_objects':
            _stitched(ctx)
        elif fid == 'perception_range':
            _perception(ctx)
        elif fid == 'sensor_coverage':
            _sensor_coverage(ctx)
        elif fid == 'jetson_json' and jetson_unavailable(project):
            raise ValueError(jetson_unavailable(project))
    written = []
    for i, fid in enumerate(ids):
        for rel, data in _render(fid, ctx):
            path = os.path.join(out_dir, *rel.split('/'))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + '.part'
            with open(tmp, 'wb') as fh:
                fh.write(data)
            os.replace(tmp, path)
            written.append(path)
        if progress:
            progress((i + 1) / len(ids))
    return written
