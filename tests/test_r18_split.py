"""Round 18 split five files that had grown too large to work in: vantage/batch.py (3,255 lines),
vantage/sim/carla_bridge.py (3,684), vantage/ui/assistant.py (5,609), vantage/core/exporters.py (4,195) and
vantage/assistant/copilot.py (3,426). Each stays the public face of its parts.

What these tests hold in place:
- every name the module had before the split is still an attribute of it (the lists below were recorded from the
  modules before any code moved), and a name that moved is the same object in the face and in its part;
- the parts import only downwards and never their face (carla_bridge also runs as __main__: a part importing
  vantage.sim.carla_bridge would load a second copy of it);
- a name that tests or the app change on the face (carla_bridge.RENDER_BUDGET_MPX) still lives with the code that
  reads it, and batch.py still holds the plan runner test_copilot_r15 looks for in its source;
- the bridge blocks its signals before numpy is imported, parts included;
- the export formats stay registered in the same order, in the face (the Export page and --export list them so);
- the names tests replace on exporters (_now, export) and on copilot (mem_available_gb, _key_path,
  _carla_root_found) stay in the face with every function that reads them, and the approval signing stays there;
- no file grows back: the ceilings below.
"""
import ast
import importlib
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# the names of each module before the split: sorted(n for n in dir(module) if not n.startswith('__'))
BATCH_NAMES = '''
    CAMPAIGN_PHASES ROUND14_OPTIONS ROUND17_OPTIONS ROUND18_OPTIONS RUN_PLAN_FINDINGS _CannotReproduce
    _GOES_WITH _IN_OUT _NEVER _PRODUCERS _campaign _carla_live _carla_python _carla_rig _carla_run
    _critical_carla _design _detection _doc_in _experiment _find _fleet_twin _fleet_twin_online
    _fleet_twin_settings _fleet_twin_watch _fleet_vehicle _foundation_range _given _goes_with18
    _ground_truth_summary _is_json _json_arg _jsonable _live_faults _modifiers _out _perception_scene_set
    _perf_model _perf_records_export _perf_records_import _pick_variant _progress_line _r _read_requirements
    _redrive _reproduction _rig_perception _risk_coverage _robust_perception _round14 _run _run_plan
    _split_recording _stamp_file _stamped _suggest_simulations _validate _with_provenance add_arguments
    add_round14_arguments analysis_doc annotations as_built_variant blind_volume_doc calibrate_lens
    carla_settings contextlib ground_truth_doc import_calibrations install_check io json load_cases_doc
    load_project math np os parser perception_range_doc pick_variant re read_picks reproduce rig_health_doc run
    sys time wanted
'''.split()

BRIDGE_NAMES = '''
    ACTOR_BLUEPRINTS ACTOR_KINDS Bridge Cancelled Channel EXPOSURE_MODES FAULT_KINDS FAULT_LIMITS FR GT GT_KEYS
    MAP_MARGIN_M MAP_MAX_PX MAX_ACTORS MAX_CAMERA_JOBS METER_LIMITS_EV METER_LUMA METER_PROBE_EV METER_PROBE_PX
    METER_TARGET METER_TICKS RENDER_BUDGET_MPX RIG_SCHEMA ROLE_PREFIX ROLE_PROBE ROLE_SENSOR ROLE_SUMO
    ROLE_TARGET ROLE_TRAFFIC ROLE_WALKER RUN_SCHEMA Recorder S4 SCENARIOS SELF_MARGIN_M SIGNAL_GRACE_S Scenario
    TF_HZ TM TRAFFIC_SOURCES VIS_TOL_M _attr_value _box_points _in_box _jsonable _kb_project _load_json_arg _loc
    _m _mirror _num _png _role _rot_x _rot_xy _rot_y _sample _tf _utc_now _vec _watchdog _wrap180 _write_json
    annotations argparse cf clean_actors clean_faults clean_ground_truth clean_scenario datetime euler_zyx
    exposure_meter feather fired_at gt_camera_kinds hdr_ln json load_rig main math mean_level meter_ev np os
    parser plan pose_matrix probe_weights queue render_mpx resolve_args schedule signal sys tidy_server time
    token view_weights
'''.split()

ASSISTANT_NAMES = '''
    A AGENT_GOALS AssistantController AssistantPanel AssistantPrefs AssistantTurn C CP ChatHistoryDialog
    Composer ConsentCard ContextTracker CopilotCard DesignLogDialog FlowChips K KIND_ICON KIND_WORD LiveStrip
    LogProposalCard M NextSteps Notice PAGES PR PictureDialog PictureThumb PlanCard PlanRunner PlansDialog
    ProposalCard QApplication QCheckBox QColor QComboBox QDesktopServices QDialog QFileDialog QFont
    QFontMetricsF QFrame QGridLayout QHBoxLayout QLabel QLayout QLineEdit QMenu QObject QPainter QPen
    QPlainTextEdit QPointF QPushButton QRectF QScrollArea QSize QSizePolicy QTextBrowser QTextOption QTimer
    QToolButton QUrl QVBoxLayout QWidget Qt RC RT RecList RecPopup RecRow Recommender Rich SLASH SOURCE_LABEL
    SR_port STATUS_LABEL STUDY_FOLLOW_UP SUGGESTIONS ScrubSpinBox SegmentedControl SentDialog SlashPopup Spinner
    T THEME Thinking ToolRow UserTurn _INLINE _LIST _PAGES17 _RULE _SEP _arg_summary _cam_dot _cells _css
    _field_labels _fmt _inline _label_of _metrics_of _num _pixmap _qss_frame _sections annotations button
    change_lines copy edit_brief expand_slash hashlib html icons json label math md_to_html mono open_settings
    os plan_chips plan_rows pyqtSignal re sans sip threading time tool_button workdir
'''.split()

EXPORTERS_NAMES = '''
    AIM_LENGTH_M AXES_TEXT BODY_TO_OPTICAL CAM_ACI CAM_COLORS Callable Camera CameraModel DATASET_NOTE
    ExportFormat ExportOptions FIT_MAX_PX FIT_RMS_PX FORMATS FRAME_PRESETS GRID GROUPS HAIR IMU_NOISE_FIELDS
    IMU_NOISE_UNITS INK INK2 Intrinsics KALIBR_EXAMPLE_IMU Lens MUTED Module OPTICAL_TEXT OVERLAP_M2
    PINHOLE_LIMIT_DEG PLATFORM Project ROTATION_TEXT SCHEMA_EXTRINSICS SCHEMA_JETSON SENSOR_FRAME_TEXT
    SEVERITY_STYLE TINT Variant _BRIDGES _BY_ID _CAMPAIGN_FILES _CSS_QT _CSS_WEB _Ctx _F17 _F18
    _FLEET_TWIN_FILES _FONT_STATE _FRAME_SHORT _IMAGE_KEYS _MS_COLS _MX _NUM_LIST _ORIGIN_TEXT _PAGE_H _PAGE_W
    _PdfOut _R14 _Sheet _T_inv _T_vehicle_camera _T_vehicle_sensor _T_world_optical _WIDE _arrow _base_model
    _blind_volume _bowl _bracket_names _bridge_files _camera_info _camera_rows _camera_view_files _campaign_for
    _clock_tree_names _context _conventions_text _cvmat _cvnum _cvstr _describe_pert _design_names
    _detection_names _diff_optim_names _display_dir _dt _dxf _experiment_names _extrinsics_csv _extrinsics_doc
    _extrinsics_json _extrinsics_yaml _families _first _fit_text _fit_wide _fn _foundation_names _foundation_why
    _frame_sentence _fs _g_ds _g_eucm _g_omni _good _guideline_doc _guideline_setup _guidelines _image_bytes
    _image_list _imu_noise _intrinsics_dict _isp_names _jetson_json _json _json_compact _kalibr _kalibr_names
    _ke _kitti _kitti_names _launch _lens_field _lens_lines _log_replay_names _lut _model_error _model_name
    _mount_sheet_pdf _ms_header _ms_issue _ms_plan _ms_table _ms_title_block _names _not_written _note _now
    _nuscenes _observability_names _opencv_yaml _outline_polys _overlaps _perception _perception_records_names
    _perf_model_names _pinhole _png_size _port_parts _port_text _quat _r _r14_files _r14_preview _r17_formats
    _r18_formats _radtan _rect_fov _redrive_names _render _render_files _report_html _report_html_file
    _report_pdf _require_app _rig_doc _rig_gap_all _rig_parts _rig_perception_names _rig_perception_why
    _risk_names _robust_names _robust_why _ros_name _rotvec _safe _sensor_coverage _sensor_field _sensors
    _sensors_doc _sig _sim_campaign_names _sim_rig_names _size_text _slug _step _step_real _step_str _stitched
    _sync_plan _terrain_names _token _tolerance_lines _urdf _view_cams _xml_comment _yaml_mat annotations base64
    camera_model csv dataclass default_out_dir export field format_by_id html io jetson_unavailable json
    kalibr_model kalibr_project kb_coefficients lens_check math np os platforms preview quat_from_matrix
    r_of_theta re resolve rot_zyx rules safe_tags sensor_coverage_doc sensor_tags struct sync_plan_doc
'''.split()

COPILOT_NAMES = '''
    APPROVAL_SCHEME ASSUMPTIONS CAMPAIGN_EVALUATOR_OF CLASS_WORDS COST_DESIGN_SETUP_S COST_DESIGN_S_PER_RIG
    COST_FLEET_S COST_FOUNDATION_EVAL_S COST_REDRIVE_S COST_RESHOOT_MB COST_RESHOOT_S COST_RISK_S
    COST_SCENE_SET_DRIVE_S COST_SWEEP_DRIVE_S COST_TRAIN_S_PER_RECORD DESIGN_USES DETECTION_VIEW_KEYS DISK_MB
    ELSEWHERE EXIT_REFUSED IMAGE_FORMATS KEY_FILE KINDS KIND_LABEL KIND_PAGE KIND_SLOT LIDAR_HZ LIMITS_DOC
    LIVE_SCALE MAX_RECORDS NAMED_KEYS PLAN_SCHEMA PROBE_SCALE Plan RECORD_SCHEMA RESERVED_PORTS RUN_SCHEMA
    SECTOR_WORDS SLOT SOURCES STATE_NOTE STATUSES STUDIES STUDY_ABOUT STUDY_EMPTY_TEXT STUDY_EXCLUDE STUDY_EXIT
    STUDY_EXTRAS STUDY_EXTRA_CHOICES STUDY_EXTRA_LIMITS STUDY_FINDINGS STUDY_KINDS STUDY_MODULE STUDY_SLOT
    STUDY_USES SWEEP_KEYS Step StudyRun TEXT_MAX VIEW_KEYS _AXES _KIND_PATTERNS _KIND_RX _NOT_A_STUDY
    _PLAN_WORDS _ST _STUDY_RUN _V _and _approval_payload _base _bool _camera_tags _campaign_candidates
    _carla_ready _carla_rig _carla_root_found _changed_text _check_campaign _check_carla_run _check_critical
    _check_dataset _check_detection _check_experiment _check_live _check_memory _check_ports _chk_campaign
    _chk_design _chk_fleet _chk_foundation _chk_redrive _chk_rig_perception _chk_risk _chk_robust _chk_train
    _clean_export _clean_extras _clean_live _clean_study _compare _cut _detector_ok _dt _empty _factor_ignore
    _fit_scale _fix_experiment _focus _g _hm _human _instants _item_texts _jsonable _key_path _limit_reason
    _measured_run_rate _named_variants _needs _num _offline_design _offline_fleet_twin _offline_foundation_range
    _offline_perf_model_campaign _offline_perf_model_train _offline_redrive _offline_rig_perception
    _offline_risk_coverage _offline_robust_perception _port_open _read_brief _rec_errors _recordings_of
    _render_mpx _req_text _resolve_recording _response_ignore _run_campaign _run_design _run_fleet
    _run_foundation _run_redrive _run_rig_perception _run_risk _run_robust _run_train _same_scalar
    _scenario_label _scenario_traffic _stamped _store_count _study_cls _study_mod _sub _tag_of _tags
    _variant_uids _weather_warnings _words _working actor_text add_record allowed_keys annotations
    apply_study_settings approval_note approval_state approve build canonical carla_fault_text change_text
    check_step check_study clean clean_study copy dataclass defaults diff edit_value factor_text fault_set_text
    field find find_variant finish_run flatten for_model gate generic_text get_path hashlib hmac intact
    is_plan_request json live_fault_text machine_key match_kind math meaning mem_available_gb new_id
    offline_plan offline_steps os parse_value plan_sha256 project_ref re reapprove record records replace_record
    resolve_step response_text revalidate run_folder run_study_kind same sector_named set_path sha256 sign
    signed_here stamp_outputs start_run step_sha256 study_defaults study_for_model study_item_texts study_limits
    study_part study_sources study_unused study_value_text ticket unused unused_of utc_now uuid value_text
    verify weather_text write_run_file
'''.split()

# face module -> (its file, its names before the split, its parts lowest first: each imports only from earlier ones)
FACES = {
    'vantage.batch': ('vantage/batch.py', BATCH_NAMES,
                      ['batch_common', 'batch_basic', 'batch_carla', 'batch14', 'batch_args', 'batch_reproduce']),
    'vantage.sim.carla_bridge': ('vantage/sim/carla_bridge.py', BRIDGE_NAMES,
                                 ['carla_base', 'carla_inputs', 'carla_faults', 'carla_exposure', 'carla_scene',
                                  'carla_sensors', 'carla_recording', 'carla_truth']),
    'vantage.ui.assistant': ('vantage/ui/assistant.py', ASSISTANT_NAMES,
                             ['assistant_text', 'assistant_runner', 'assistant_controller', 'assistant_widgets',
                              'assistant_recs', 'assistant_cards', 'assistant_dialogs', 'assistant_chat',
                              'assistant_prefs']),
    'vantage.core.exporters': ('vantage/core/exporters.py', EXPORTERS_NAMES,
                               ['exporters_base', 'exporters_names', 'exporters_rig', 'exporters_datasets',
                                'exporters_cad', 'exporters_report', 'exporters_pdf', 'exporters_surround']),
    'vantage.assistant.copilot': ('vantage/assistant/copilot.py', COPILOT_NAMES,
                                  ['copilot_base', 'copilot_study', 'copilot_values', 'copilot_plan', 'copilot_checks',
                                   'copilot_runs', 'copilot_planner']),
}
# line ceilings: the faces were 3,255, 3,684 and 5,609 lines; after the split 994, 1,094 and 645. A part was at
# most 992 lines (ui/assistant_controller.py). exporters.py went from 4,195 to 1,037 lines (its largest part
# exporters_datasets, 736), copilot.py from 3,426 to 899 (copilot_values, 745). Raise a ceiling only with a reason;
# split instead.
FACE_CEILING = {'vantage.batch': 1100, 'vantage.sim.carla_bridge': 1200, 'vantage.ui.assistant': 800,
                'vantage.core.exporters': 1100, 'vantage.assistant.copilot': 1000}
PART_CEILING = 1200
# the export formats before round 17's and 18's tables, in their order: (id, group, written by --export alone)
EXPORT_FORMATS = [
    ('mount_sheet_pdf', 'Documents', True), ('report_html', 'Documents', True), ('report_pdf', 'Documents', True),
    ('blind_volume', 'Documents', True), ('perception_range', 'Documents', True),
    ('sensor_coverage', 'Documents', True), ('sync_plan', 'Documents', True), ('clock_tree', 'Documents', True),
    ('recording_budget', 'Documents', True), ('power_budget', 'Documents', True), ('gnss_imu', 'Documents', True),
    ('exposure', 'Documents', True), ('isp', 'Documents', True), ('brackets', 'Mount points', True),
    ('requirements', 'Documents', True), ('housings', 'Documents', True), ('suspension_load_cases', 'Documents', True),
    ('fleet', 'Documents', True), ('terrain', 'Documents', True), ('thermo_vib', 'Documents', True),
    ('observability', 'Documents', True), ('calib_coach', 'Documents', False), ('harness', 'Documents', True),
    ('critical_targets', 'Documents', True), ('materials', 'Documents', True), ('weather', 'Documents', True),
    ('diff_optim', 'Documents', False), ('experiment', 'Documents', False), ('sim_campaign', 'Documents', False),
    ('detection_quality', 'Documents', False), ('log_replay', 'Documents', False),
    ('rig_perception', 'Documents', False), ('redrive', 'Documents', False), ('foundation_range', 'Documents', False),
    ('robust_perception', 'Documents', False), ('risk_coverage', 'Documents', True),
    ('design_options', 'Documents', False), ('perf_model', 'Documents', False), ('fleet_twin', 'Documents', True),
    ('fleet_twin_schedule', 'Documents', True), ('fleet_twin_tolerances', 'Documents', True),
    ('ci_templates', 'Documents', True), ('extrinsics_json', 'Extrinsics', True),
    ('extrinsics_yaml', 'Extrinsics', True), ('extrinsics_csv', 'Extrinsics', True),
    ('opencv_yaml', 'Calibration and robotics', True), ('ros2', 'Calibration and robotics', True),
    ('jetson_json', 'Calibration and robotics', True), ('nuscenes_calib', 'Datasets', True),
    ('kitti_calib', 'Datasets', True), ('ros_camera_info', 'Datasets', True), ('kalibr_camchain', 'Datasets', True),
    ('sim_rig', 'Datasets', False), ('bev_lut', 'Surround view', True), ('bowl_mesh', 'Surround view', True),
    ('guidelines', 'Surround view', True), ('stitched_objects', 'Surround view', True),
    ('bev_stitcher', 'Surround view', True), ('viewport_png', 'Images', True), ('bev_png', 'Images', True),
    ('camera_views_png', 'Images', True), ('plucker_rays', 'Research', False), ('occupancy_density', 'Research', False),
    ('rectify_maps', 'Research', False), ('rectify_canonical', 'Research', False), ('rig_gap', 'Research', False),
    ('stress_test', 'Research', False), ('gsplat_bridge', 'Research', False), ('stack_autoware', 'AV stack', False),
    ('stack_navsim', 'AV stack', False), ('stack_hugsim', 'AV stack', False), ('stack_mmdet3d', 'AV stack', False),
    ('stack_openpcdet', 'AV stack', False), ('stack_lerobot', 'AV stack', False),
    ('perception_records', 'Research', False), ('foxglove_mcap', 'Research', False), ('dxf', 'Mount points', True),
    ('step', 'Mount points', True),
]
BRIDGE_MIXINS = ['BridgeFaults', 'BridgeExposure', 'BridgeScene', 'BridgeSensors', 'BridgeRecording', 'BridgeTruth']


def _path(face, part=None):
    rel = FACES[face][0]
    return os.path.join(ROOT, rel if part is None else os.path.join(os.path.dirname(rel), part + '.py'))


def _tree(path):
    with open(path, encoding='utf-8') as fh:
        return ast.parse(fh.read())


def _lines(path):
    with open(path, encoding='utf-8') as fh:
        return sum(1 for _ in fh)


def _relative_imports(tree, top_only=False):
    """(module named after the dots or '', [imported names]) of every relative import with one dot."""
    nodes = tree.body if top_only else ast.walk(tree)
    return [(n.module or '', [a.name for a in n.names]) for n in nodes
            if isinstance(n, ast.ImportFrom) and n.level == 1]


@pytest.mark.parametrize('face', sorted(FACES))
def test_every_name_from_before_the_split_is_still_on_the_face(face):
    mod = importlib.import_module(face)
    missing = [n for n in FACES[face][1] if not hasattr(mod, n)]
    assert not missing, f'{face} lost {missing}: re-export them from the part they moved to'


@pytest.mark.parametrize('face', sorted(FACES))
def test_a_moved_name_is_one_object_in_the_face_and_in_its_part(face):
    mod = importlib.import_module(face)
    before = set(FACES[face][1])
    moved = 0
    for part in FACES[face][2]:
        pm = importlib.import_module(face.rsplit('.', 1)[0] + '.' + part)
        for st in _tree(_path(face, part)).body:
            names = [st.name] if isinstance(st, (ast.FunctionDef, ast.ClassDef)) else \
                [t.id for t in getattr(st, 'targets', []) if isinstance(t, ast.Name)]
            for n in names:
                if n in before:
                    assert getattr(mod, n) is getattr(pm, n), (face, part, n)
                    moved += 1
    assert moved >= 40, (face, moved)                     # the split moved many names: none were silently copied


@pytest.mark.parametrize('face', sorted(FACES))
def test_parts_import_only_downwards_and_never_their_face(face):
    parts = FACES[face][2]
    stem = face.rsplit('.', 1)[1]
    for i, part in enumerate(parts):
        tree = _tree(_path(face, part))
        doc = ' '.join((ast.get_docstring(tree) or '').split())
        assert 'round 18' in doc and len(doc) > 200, f'{part}: its docstring says what lives there and why'
        for module, names in _relative_imports(tree):
            used = {module.split('.')[0]} | (set(names) if not module else set())
            assert stem not in used, f'{part} imports its face {stem} (a cycle; for the bridge a second copy)'
            above = used & set(parts[i:])
            assert not above, f'{part} imports {sorted(above)}, which is not below it'
        for n in ast.walk(tree):                         # nor by its full name
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                full = [a.name for a in n.names] + [getattr(n, 'module', None) or '']
                assert face not in full, f'{part} imports {face}'
    # and the face takes every part (a part nobody imports would be dead code in the bundle)
    taken = {m for m, _ in _relative_imports(_tree(_path(face)), top_only=True)}
    assert set(parts) <= taken, set(parts) - taken


@pytest.mark.parametrize('face', sorted(FACES))
def test_no_file_grows_back(face):
    n = _lines(_path(face))
    top = FACE_CEILING[face]
    assert n <= top, f'{FACES[face][0]} has {n} lines (ceiling {top}): move code to a part'
    for part in FACES[face][2]:
        n = _lines(_path(face, part))
        assert n <= PART_CEILING, f'{part}.py has {n} lines (ceiling {PART_CEILING}): split it'


def test_bridge_is_composed_of_its_parts_and_no_method_is_defined_twice():
    from vantage.sim import carla_bridge as CB
    assert [c.__name__ for c in CB.Bridge.__mro__[1:-1]] == BRIDGE_MIXINS
    seen = {}
    for cls in CB.Bridge.__mro__[:-1]:
        for name in vars(cls):
            if not (name.startswith('__') and name.endswith('__')):
                assert name not in seen, f'{name} is in {seen[name]} and {cls.__name__}: the base order would decide'
                seen[name] = cls.__name__
    assert seen['_lidar_slice'] == 'BridgeRecording' and seen['_loop'] == 'Bridge' and len(seen) >= 70
    b = CB.Bridge.__new__(CB.Bridge)                      # as tests build one without a run: methods resolve
    assert callable(b._hold_or_keep) and CB.Bridge.LEVEL_LABELS


def test_a_name_changed_on_the_face_is_read_there(monkeypatch):
    """tests/test_sim.py changes carla_bridge.RENDER_BUDGET_MPX and the app reads it as CB.RENDER_BUDGET_MPX: the
    constant and parser(), the only code in the bridge that reads it, must share the face's globals."""
    from vantage.sim import carla_bridge as CB
    tree = _tree(_path('vantage.sim.carla_bridge'))
    top = {t.id for st in tree.body if isinstance(st, ast.Assign) for t in st.targets if isinstance(t, ast.Name)}
    top |= {st.name for st in tree.body if isinstance(st, ast.FunctionDef)}
    assert {'RENDER_BUDGET_MPX', 'parser', 'main'} <= top
    monkeypatch.setattr(CB, 'RENDER_BUDGET_MPX', 7.5)
    assert CB.parser().get_default('render_budget_mpx') == 7.5
    for part in FACES['vantage.sim.carla_bridge'][2]:     # and no part holds a stale copy of it
        with open(_path('vantage.sim.carla_bridge', part), encoding='utf-8') as fh:
            assert 'RENDER_BUDGET_MPX' not in fh.read(), part


def test_batch_keeps_its_dispatchers_and_the_plan_runner_in_the_face():
    """tests/test_copilot_r15.py skips its batch --run-plan test unless batch.py's own source names run_study_kind:
    _run_plan stays in the face, with run, _run and reproduce (reproduce calls run, which calls it)."""
    tree = _tree(_path('vantage.batch'))
    defs = {st.name for st in tree.body if isinstance(st, ast.FunctionDef)}
    assert {'run', '_run', '_run_plan', 'reproduce'} <= defs
    with open(_path('vantage.batch'), encoding='utf-8') as fh:
        assert 'run_study_kind' in fh.read()
    from vantage import batch, batch_args
    assert batch.parser is batch_args.parser and batch._GOES_WITH is batch_args._GOES_WITH
    ap = batch.parser()                                  # one parser: the face's and the part's options are the same
    assert ap.parse_args(['--sample', '--analyse', '-']).analyse == '-'


def test_a_text_check_on_batch_py_still_holds_for_its_parts():
    """tests/test_hardening_cli.py reads vantage/batch.py to see that the old frame name ground_centre is gone from
    batch mode; most of that text now lives in the parts, so the same is asked of each of them here."""
    for part in FACES['vantage.batch'][2] + ['batch17', 'batch18']:
        with open(_path('vantage.batch', part), encoding='utf-8') as fh:
            assert 'ground_centre' not in fh.read(), part


def test_bridge_blocks_its_signals_before_numpy_and_its_parts_are_imported():
    """Run as __main__ the bridge blocks SIGINT and SIGTERM before numpy starts OpenBLAS's threads (else a signal lands
    on such a thread and CARLA is left untidied). Every part imports numpy, so every part comes after that block."""
    body = _tree(_path('vantage.sim.carla_bridge')).body
    block = next(i for i, st in enumerate(body) if isinstance(st, ast.If) and 'pthread_sigmask' in ast.dump(st))
    for i, st in enumerate(body):
        if isinstance(st, ast.ImportFrom) and st.level:
            assert i > block, f'line {st.lineno}: a relative import above the signal block'
        if isinstance(st, ast.Import) and any(a.name.split('.')[0] == 'numpy' for a in st.names):
            assert i > block, f'line {st.lineno}: numpy above the signal block'


def test_the_app_looks_for_every_part_of_the_bridge_before_it_runs_one():
    """The bridge runs in CARLA's Python from plain source files: vantage.sim.server.vantage_source() accepts a folder
    only when the bridge's files are there, its parts included (the bundle ships every vantage/sim/*.py as data)."""
    tree = _tree(os.path.join(ROOT, 'vantage', 'sim', 'server.py'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'vantage_source')
    looked = {t.elts[-1].value for t in ast.walk(fn) if isinstance(t, ast.Tuple) and t.elts
              and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in t.elts)}
    need = {'carla_bridge.py'} | {part + '.py' for part in FACES['vantage.sim.carla_bridge'][2]}
    assert need <= looked, need - looked
    from vantage.sim import server
    assert server.vantage_source() == ROOT


@pytest.mark.subprocess
def test_the_faces_import_in_a_fresh_interpreter_without_qt_or_carla():
    code = ('import sys\n'
            'import vantage.batch, vantage.sim.carla_bridge, vantage.core.exporters, vantage.assistant.copilot\n'
            'print(sorted(m for m in sys.modules if m.split(".")[0] in ("PyQt6", "carla")))\n')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == '[]', r.stdout
    r = subprocess.run([sys.executable, '-m', 'vantage.sim.carla_bridge', '--help'], capture_output=True, text=True,
                       timeout=120, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0 and '--render-budget-mpx' in r.stdout, r.stderr[-2000:]


# ============================================================================ exporters.py and copilot.py
def _identifiers(path):
    """Every bare name a module's code uses or binds (not attributes such as SR.build, not comments or docstrings)."""
    out = set()
    for n in ast.walk(_tree(path)):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.alias):
            out.add(n.asname or n.name)
    return out


def _defs(path):
    tree = _tree(path)
    names = {st.name for st in tree.body if isinstance(st, (ast.FunctionDef, ast.ClassDef))}
    names |= {t.id for st in tree.body if isinstance(st, ast.Assign) for t in st.targets if isinstance(t, ast.Name)}
    names |= {st.target.id for st in tree.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)}
    return names


@pytest.mark.parametrize('face', ['vantage.core.exporters', 'vantage.assistant.copilot'])
def test_every_global_a_part_reads_is_bound_in_it(face):
    """A pure move can leave a function reading a global that stayed behind (a NameError only when it runs): every
    module-level name each part (and the face) reads is bound there, by a definition or an import."""
    import builtins
    import symtable
    for part in FACES[face][2] + [None]:
        path = _path(face, part)
        with open(path, encoding='utf-8') as fh:
            top = symtable.symtable(fh.read(), path, 'exec')
        bound = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
        need = {s.get_name() for s in top.get_symbols() if s.is_referenced()}

        def walk(t):
            for c in t.get_children():
                need.update(s.get_name() for s in c.get_symbols() if s.is_global() and s.is_referenced())
                walk(c)
        walk(top)
        missing = {n for n in need - bound if not hasattr(builtins, n)} - {'__file__', '__package__', '__name__',
                                                                           '__conditional_annotations__'}
        assert not missing, (part or face, sorted(missing))


def test_the_export_formats_keep_their_order_and_are_registered_in_the_face():
    """The Export page, `--export` without --formats and the MCP tool list the formats in FORMATS's order, and
    round 17's and 18's tables append theirs where the face adds them: the split kept both (ids, groups and the
    default flag, as recorded before the split). A new classic format is added to EXPORT_FORMATS with it."""
    from vantage.core import exporters as ex
    classic = [f for f in ex.FORMATS if f.id not in ex._F17 and f.id not in ex._F18]
    assert [(f.id, f.group, f.default) for f in classic] == EXPORT_FORMATS
    assert [f.id for f in ex.FORMATS] == [f[0] for f in EXPORT_FORMATS] + list(ex._F17) + list(ex._F18)
    assert list(ex._BY_ID) == [f.id for f in ex.FORMATS] and ex.format_by_id('dxf') is ex._BY_ID['dxf']
    assert {'GROUPS', 'FORMATS', '_BY_ID', '_IMAGE_KEYS', 'format_by_id'} <= _defs(_path('vantage.core.exporters'))


def test_a_name_replaced_on_exporters_is_read_there(monkeypatch):
    """Tests fix an export's time with monkeypatch.setattr(exporters, '_now', …) and replace exporters.export
    (tests/test_automation.py): _now stays in the face with _context and _render_files, which read it, and no part
    reads it."""
    import datetime as dt
    from vantage.core import exporters as ex
    from vantage.core import samples
    face = _defs(_path('vantage.core.exporters'))
    assert {'_now', '_context', '_render', '_render_files', 'preview', 'export'} <= face
    for part in FACES['vantage.core.exporters'][2]:
        assert not {'_now', 'export'} & _identifiers(_path('vantage.core.exporters', part)), part
    fixed = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(ex, '_now', lambda: fixed)
    assert ex._context(samples.tigor_sample_project(), None, ex.ExportOptions()).now == fixed


COPILOT_FACE_ONLY = {
    # replaced by tests on the face, and every function that reads one of them at call time, or calls such a function
    'mem_available_gb', '_check_memory', '_check_carla_run', 'check_step', 'resolve_step', 'build', 'edit_value',
    'revalidate', 'offline_plan', '_carla_root_found', '_carla_ready', 'check_study', '_chk_rig_perception',
    '_chk_foundation', '_chk_campaign', '_key_path', 'machine_key', 'sign', 'signed_here', 'approval_state',
    'approval_note', 'verify', 'record', 'reapprove', 'approve', 'gate', 'run_study_kind',
    # this computer's approvals, kept in one place: the scheme, what is signed and whether a record still matches
    'APPROVAL_SCHEME', 'KEY_FILE', 'ELSEWHERE', 'STATE_NOTE', 'project_ref', '_approval_payload', 'intact',
}


def test_copilot_keeps_the_replaced_names_and_the_approvals_in_the_face(monkeypatch, tmp_path):
    """tests replace copilot.mem_available_gb, copilot._key_path and copilot._carla_root_found: a moved function that
    read its own module's copy would not see that. So they, their readers and their readers' callers stay in the
    face, and so does all of the approval signing (its review reads one file); no part uses any of them."""
    from vantage.assistant import copilot as CP
    face = _path('vantage.assistant.copilot')
    assert COPILOT_FACE_ONLY <= _defs(face)
    for part in FACES['vantage.assistant.copilot'][2]:
        used = COPILOT_FACE_ONLY & _identifiers(_path('vantage.assistant.copilot', part))
        assert not used, (part, sorted(used))
    monkeypatch.setattr(CP, '_key_path', lambda: str(tmp_path / 'none.key'))
    assert CP.machine_key(create=False) is None                      # read through the face's _key_path
    monkeypatch.setattr(CP, 'mem_available_gb', lambda: 0.5)
    errors, warnings = [], []
    CP._check_memory(4.0, 12.0, True, errors, warnings)
    assert errors and 'MemAvailable is 0.5 GB' in errors[0]
    # the secrets the determinism audit (tests/test_provenance.py IDENTITIES) allows, by file: the signing key's
    # token_hex stays with the signing code, a plan's uuid4 id moved with Plan
    srcs = {part: open(_path('vantage.assistant.copilot', part), encoding='utf-8').read()
            for part in FACES['vantage.assistant.copilot'][2] + [None]}
    assert [k for k, v in srcs.items() if 'token_hex' in v] == [None]
    assert [k for k, v in srcs.items() if 'uuid4' in v] == ['copilot_plan']


def test_a_text_check_on_copilot_py_still_holds_for_its_parts():
    """tests/test_hardening_cli.py reads vantage/assistant/copilot.py to see that the old frame name ground_centre is
    gone; the same is asked of its parts."""
    for part in FACES['vantage.assistant.copilot'][2]:
        with open(_path('vantage.assistant.copilot', part), encoding='utf-8') as fh:
            assert 'ground_centre' not in fh.read(), part
