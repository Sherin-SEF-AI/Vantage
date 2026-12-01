"""The command line of batch mode: every option, and which modifier goes with which (split out of batch.py in
round 18; batch.py re-exports every name).

add_arguments is the one list of batch options (the app's parser, the MCP allow-list and the provenance blocks read
it), parser() the command line as a provenance block records it, wanted() whether a command line asks for batch mode
at all, and _GOES_WITH/_modifiers the rule that a modifier without its option is refused. It is separate because it is
the part that grows with every new option, and because reading the options must not need the runners' imports.
"""
from __future__ import annotations

from .batch18 import ROUND18_OPTIONS, goes_with as _goes_with18    # (round 18's options: batch18.py)
from .batch17 import ROUND17_OPTIONS                           # (round 17's options: batch17.py)
from .batch_carla import CAMPAIGN_PHASES
from .batch14 import ROUND14_OPTIONS, add_round14_arguments


def parser():
    """The batch command line as the app reads it (the project, --sample, --template and the batch options): what a
    provenance block's command is written from and read back with."""
    import argparse
    ap = argparse.ArgumentParser(prog='vantage', add_help=False)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--sample', action='store_true')
    ap.add_argument('--template')
    add_arguments(ap)
    return ap


# modifiers -> the options they go with
_GOES_WITH = {
    ('carla_scenario', 'carla_scenario_params', 'carla_faults', 'carla_actors', 'carla_ground_truth', 'carla_walkers',
     'carla_spawn_point', 'carla_traffic', 'sumo_net'): ('carla_run', 'carla_rig'),
    ('detection_recording', 'detection_download'): ('detection_quality',),
    ('campaign_template', 'campaign_phase'): ('campaign',),
    ('critical_carla_drives',): ('critical_carla',),
    ('replay_variant',): ('log_replay',),
    ('live_cameras', 'live_scale', 'live_fault'): ('carla_live',),
    ('install_picks', 'lut_out', 'as_built'): ('install_check',),
    ('formats',): ('export', 'watch'),
    ('tolerance',): ('reproduce',),
    ('refine_from',): ('refine_rig',),
    ('perception_recording', 'perception_backend', 'perception_records'): ('rig_perception',),
    ('scene_variants', 'scene_seeds'): ('perception_scene_set',),
    ('redrive_variant', 'reshoot'): ('redrive',),
    ('design_evaluations', 'design_seed'): ('design',),
    ('perf_save',): ('perf_model',),
    ('no_anonymise',): ('perf_records_export',),
    ('foundation_recording', 'foundation_models', 'foundation_depth', 'foundation_download'): ('foundation_range',),
    ('robust_recording', 'robust_mode', 'robust_samples', 'robust_sobol', 'robust_no_detect',
     'robust_min_recall'): ('robust_perception',),
    ('risk_weight', 'risk_metric', 'risk_min'): ('risk_coverage',),
    ('fleet_twin_date',): ('fleet_twin_online',),
    ('as_of',): ('fleet_twin',),
    # round 17 (batch17.py)
    ('fmcw_recording', 'fmcw_sweeps'): ('fmcw',),
    ('edge_recording', 'edge_faults'): ('edge_dry_run',),
    ('imaging_radar_as',): ('imaging_radar',),
    ('usd_splats',): ('usd_export',),
    ('ego_out', 'ego_check'): ('ego_composite',),
    ('neural_projection', 'neural_relight'): ('neural_replay',),
    ('sotif_speed', 'sotif_model', 'sotif_basis'): ('sotif',),
    ('cleaning_propose',): ('cleaning',),
    ('fea_mesh',): ('fea',),
    ('diff_json',): ('diff',),
    ('lab_message',): ('lab_publish', 'lab_sync'),
    ('lab_projects',): ('lab_pooled_twin',),
}
_GOES_WITH.update(_goes_with18())


def _given(v) -> bool:
    return v is not None and v is not False and v != []          # (0 is given: --carla-walkers 0)


def _numbers(args):
    """A number option given as nan or inf (argparse's float() takes both) is a mistake: said, not run with it, as is
    a negative count of Monte Carlo trials."""
    import math
    for k, v in sorted(vars(args).items()):
        if isinstance(v, float) and not math.isfinite(v):
            raise SystemExit(f'--{k.replace("_", "-")} needs a finite number, not {v}.')
    if isinstance(getattr(args, 'verify', 0), int) and getattr(args, 'verify', 0) < 0:
        raise SystemExit(f'--verify needs a number of trials, 1 or more, not {args.verify}.')


def _modifiers(args):
    """A modifier given without the option it modifies is a mistake: said, not ignored."""
    for mods, mains in _GOES_WITH.items():
        used = [m for m in mods if _given(getattr(args, m, None))]
        if used and not any(getattr(args, m, None) for m in mains):
            raise SystemExit(f'{", ".join("--" + m.replace("_", "-") for m in used)} goes with '
                             + ' or '.join('--' + m.replace('_', '-') for m in mains) + '.')


MODES_EPILOG = ('Other modes, each with its own --help: --mcp (Claude over MCP, the server on stdin and stdout), '
                '--coach-server (the calibration coach for a phone beside the car), --lab-server (the team\'s lab '
                'server), --edge (the in-car watchdog), and vantage diff A B, vantage convert SRC DST and vantage '
                'merge-file (project folders). docs/command-line.md lists every option with its exit codes.')


def add_arguments(ap):
    if ap.epilog is None:               # the app's --help: the modes app.main dispatches before this parser runs
        ap.epilog = MODES_EPILOG
    g = ap.add_argument_group('batch mode (no window)')
    g.add_argument('--analyse', nargs='?', const='-', metavar='OUT.json', help='write the analysis summary as JSON (- = stdout)')
    g.add_argument('--load-cases', nargs='?', const='-', metavar='OUT.json', help='evaluate the load cases')
    g.add_argument('--blind-volume', nargs='?', const='-', metavar='OUT.json',
                   help='3D blind volume: space up to the study height no camera sees, undetectable objects, reach rose')
    g.add_argument('--perception-range', nargs='?', const='-', metavar='OUT.json',
                   help='how far out the rig resolves each object class per direction, sector verdicts, stereo pairs')
    g.add_argument('--sensor-coverage', nargs='?', const='-', metavar='OUT.json',
                   help='lidar and radar coverage: what the vehicle blocks, detection range per object and sector '
                        'against the cameras\', camera-lidar overlap')
    g.add_argument('--sync-plan', nargs='?', const='-', metavar='OUT.json',
                   help='camera trigger offsets against the lidar sweep, trigger lines, motion blur and rolling shutter')
    g.add_argument('--clock-tree', nargs='?', const='-', metavar='OUT.json|DIR',
                   help='the clock tree and time sync study (Analysis ▸ Clock tree and time sync): every sensor\'s '
                        'timestamp error against true time and the lidar over the fault scenario (a seeded Monte Carlo), '
                        'and how far it moves lidar points in each camera image; a folder gets the JSON, CSV and PNG; '
                        'exit 3 when lidar points land further off than the limit in 95 %% of frames or the grandmaster '
                        'cannot hold UTC within the time budget')
    g.add_argument('--recording-budget', nargs='?', const='-', metavar='OUT.json',
                   help='data rate of every camera, lidar and radar, links, write speed and hours per disk set')
    g.add_argument('--power-budget', nargs='?', const='-', metavar='OUT.json',
                   help='power of every device, the DC-DC converter, fuses and power cables, the alternator margin '
                        'and the engine-off runtime')
    g.add_argument('--gnss', nargs='?', const='-', metavar='OUT.json',
                   help='GNSS antennas\' sky view, the heading baseline, the INS lever arms and the pose error budget')
    g.add_argument('--exposure', nargs='?', const='-', metavar='OUT.json',
                   help='sun glare and dirt exposure of the active variant (JSON; with a file, OUT.png next to it)')
    g.add_argument('--isp', metavar='OUT_DIR',
                   help='auto-exposure metering masks and the HDR seam study (Analysis ▸ Exposure metering and HDR '
                        'seams): per camera a metering mask through the real lens (no body, rig, housings, sky or the '
                        'dark beyond the image circle) as PNG, a metering grid and weighted AE rectangles as JSON, and the '
                        'exposure step across each stitch seam over the Sun glare study\'s campaign and at low sun, a '
                        'tunnel exit and night, before and after the bird\'s-eye gain balancing; exit 2 when a seam '
                        'keeps a critical step (over twice the limit) after balancing')
    g.add_argument('--fleet', nargs='?', const='-', metavar='OUT.json|DIR',
                   help='the fleet against the plan: latest offsets, drift and vehicles that differ from the rest '
                        '(a folder gets fleet.json, fleet.csv and fleet.png)')
    g.add_argument('--fleet-import', nargs='+', metavar=('VEHICLE', 'FILE'),
                   help='add records to the fleet vehicle VEHICLE (added if new) from installation check reports, '
                        'extrinsics JSON/YAML/CSV, nuScenes tables or Kalibr camchains; keep them with --save')
    g.add_argument('--brackets', metavar='DIR', help='generate a 3D-printable mount bracket per camera into '
                   'DIR/brackets (STL per camera, brackets.json, brackets_sheet.png)')
    g.add_argument('--dataset', metavar='OUT_DIR',
                   help='write a synthetic drive recorded by the rig as a nuScenes version folder and a ROS 2 bag '
                        '(the project\'s sample-dataset settings; about 1.5 min at the defaults)')
    g.add_argument('--drive-log', nargs='+', metavar=('LOG', 'OUT'),
                   help='check a recorded drive (ROS 2 bag folder/.mcap/.db3 or nuScenes folder) against the plan: '
                        'OUT.json, or a folder for the JSON, the CSV, the timeline and overlay PNGs (default: stdout)')
    g.add_argument('--housings', nargs='?', const='-', metavar='OUT.json',
                   help='what the sensor housings and the other cameras\' modules hide in each camera\'s image, and '
                        'the ground coverage with and without them; exit 2 when a camera sits inside a housing')
    g.add_argument('--suspension', nargs='?', const='-', metavar='OUT.json',
                   help='load cases from the suspension and the loads (Analysis ▸ Load cases): corner drops, pitch and '
                        'roll, every camera\'s and sensor\'s move against the calibration load, and the ground figures; '
                        'exit 2 when a case lifts a wheel or exceeds the gross vehicle mass')
    g.add_argument('--suspension-data', metavar='FILE',
                   help='read suspension data (JSON, YAML, a CSV parameter sheet or ride-height table) into the project '
                        'first (kept with --save); exit 4 when it cannot be read')
    g.add_argument('--as-built-check', nargs='+', metavar=('REC', 'OUT'),
                   help='check a recording of the real rig (ROS 2 bag folder/.mcap/.db3, nuScenes folder or a folder '
                        'of images per camera) against the plan: each camera\'s outline of the vehicle, the pose '
                        'corrections and the coverage as built; OUT.json, or a folder for the JSON, the CSV and the '
                        'PNGs (default: stdout); with --save the as-built variant is kept; exit 3 when the plan\'s '
                        'coverage does not hold')
    g.add_argument('--online-calib', nargs=2, metavar=('DRIVE', 'OUT_DIR'),
                   help='follow every camera\'s extrinsics relative to the lidar through a recorded drive (ROS 2 bag '
                        'folder/.mcap/.db3 or nuScenes folder) and find knocks and flex; writes into OUT_DIR the JSON '
                        '(segments and interpolated extrinsics with σ), the timeline CSV and PNG, a nuScenes folder '
                        'with one calibrated_sensor row per segment (nuScenes input) and a ROS 2 sidecar bag with /tf '
                        'over time; exit 3 when a camera was knocked beyond the tolerance, 4 when the drive cannot be '
                        'read')
    g.add_argument('--check', nargs='?', const='-', metavar='OUT',
                   help='evaluate the project\'s requirements (Analysis ▸ Requirements scorecard); OUT.json gets the '
                        'scorecard, a folder the JSON, CSV and the design-review pack (PDF); exit 5 when a must '
                        'requirement fails or cannot be evaluated')
    g.add_argument('--lidar-calib', metavar='OUT_DIR',
                   help='calibrate a lidar to a camera from board captures (synthetic from the plan, or real pairs '
                        'with --lidar-calib-folder); writes the JSON and an overlay per pose')
    g.add_argument('--lidar-calib-pair', nargs=2, metavar=('CAMERA', 'LIDAR'),
                   help='the camera and lidar tags (default: the Lidar-camera calibration page\'s, else the best pair)')
    g.add_argument('--lidar-calib-folder', metavar='DIR',
                   help='image + point-cloud pairs matched by name (pose01.png + pose01.pcd / .bin / .ply / .npy / .csv)')
    g.add_argument('--observability', nargs='?', const='-', metavar='OUT.json|DIR',
                   help='calibration observability (Calibrate ▸ Calibration observability): each camera\'s 1σ from '
                        'the planned boards, the camera pairs, lidar–camera pairs, radars and the fusion density; a '
                        'folder gets the JSON, CSV and PNGs; exit 2 when a camera sees no board whole')
    g.add_argument('--verify', type=int, default=0, metavar='N',
                   help='with --observability: check the predictions with N Monte Carlo trials (about 4 s each)')
    g.add_argument('--calib-coach', nargs='?', const='-', metavar='OUT.json|DIR',
                   help='live calibration coach (Calibrate ▸ Live rig ▸ Calibration coach): how many hand-held board '
                        'views the camera\'s lens calibration (analysis.calib_coach mode lens) or the lidar–camera '
                        'calibration (mode lidar) needs to reach its requirement following the coach\'s next-best '
                        'views, against random hand-held views (seeded, counted from the poses); a folder gets '
                        'calib_coach.json and calib_coach_views.csv; exit 2 when no hand-held pose fits the camera, '
                        '4 without a visible camera (or, mode lidar, a camera–lidar pair)')
    g.add_argument('--harness', nargs='?', const='-', metavar='OUT.json',
                   help='every cable routed along the body: lengths against each link\'s limit, GNSS cable loss, '
                        'power-pair drop and the paths; exit 2 when a cable is longer than its link allows, no module '
                        'cable reaches or a GNSS cable has no RF margin')
    g.add_argument('--terrain', nargs='?', const='-', metavar='OUT.json',
                   help='the road and body motion study (Analysis ▸ Road and body motion): coverage on the road '
                        'against flat ground, how far the road ahead stays in view, when bumps and kerbs are first '
                        'seen, clearance driving over them, and brake dive, squat and cornering roll with each '
                        'camera\'s horizon shift; exit 2 when the body or a sensor would touch the road or a bump or '
                        'kerb is never resolved')
    g.add_argument('--thermo-vib', nargs='?', const='-', metavar='OUT.json|DIR',
                   help='thermal and vibration drift (Analysis ▸ Thermal and vibration drift): every camera\'s and '
                        'sensor\'s drift from its calibration hour by hour in full sun, camera-lidar and stereo pairs '
                        'in pixels, each mount\'s first mode, its shaking and blur on an ISO 8608 road, a speed bump '
                        'and an expansion joint; a folder gets the JSON, CSVs and a PNG; exit 2 when a mount '
                        'resonates in the body or wheel-hop band or a device drifts beyond the calibration tolerance')
    g.add_argument('--critical-targets', nargs='?', const='-', metavar='OUT.json|DIR',
                   help='critical targets (Analysis ▸ Critical targets): which cameras resolve each and every camera\'s '
                        'mounting envelope (OUT.json or -: the JSON; a folder: the JSON, CSVs and PNGs); exit 2 when '
                        'no camera resolves a target')
    g.add_argument('--materials', nargs='?', const='-', metavar='OUT.json',
                   help='what each radar looks through (two-way loss, derated range, multipath risk), the cameras '
                        'behind glass and the wipers; exit 2 when a radar looks into metal over half its field')
    g.add_argument('--weather', nargs='?', const='-', metavar='OUT.json',
                   help='rain, fog, snow and night: every condition compared (range per object ahead, each camera, '
                        'lidar and radar against clear)')
    from .core.weather import IDS as WEATHER_IDS
    g.add_argument('--condition', choices=WEATHER_IDS,
                   help='the weather for --perception-range, --dataset and --weather (default: the project\'s)')
    g.add_argument('--refine-rig', nargs='?', const='-', metavar='OUT.json',
                   help='refine the cameras\' poses with gradients (Analysis ▸ Optimise placement ▸ Refine with '
                        'gradients): L-BFGS-B on a smooth surrogate of the blind area, the ground below the minimum '
                        'density, unresolved critical targets and objects on a stitch seam, every result checked with '
                        'the exact engine; writes the poses before and after, the exact and surrogate figures and the '
                        'iteration history; exit 4 when --refine-from names no variant, 2 when the variant has no '
                        'vehicle body or visible camera to refine')
    g.add_argument('--refine-from', metavar='VARIANT',
                   help='with --refine-rig: the variant (name or uid) to refine; default the active one')
    g.add_argument('--export', metavar='DIR', help='export into DIR')
    g.add_argument('--formats', help='comma-separated export format ids (default: the quick non-image formats; the '
                                     'slow, large and research ones are left out unless named: docs/command-line.md '
                                     'lists them)')
    g.add_argument('--variant', help='variant name or 1-based index (default: the active one)')
    from .core.project import FRAME_PRESETS
    g.add_argument('--frame', choices=list(FRAME_PRESETS), help=f'export frame: {", ".join(FRAME_PRESETS)}')
    g.add_argument('--units', default='m', choices=['m', 'mm'])
    g.add_argument('--angles', default='deg', choices=['deg', 'rad'])
    g.add_argument('--install-check', metavar='DIR', help='check the installation from one image per camera in DIR '
                                                          '(file names contain the camera tag)')
    g.add_argument('--report', metavar='OUT.json', help='installation check report (default: stdout)')
    g.add_argument('--lut-out', metavar='DIR', help='write bird\'s-eye remap tables for the measured poses into DIR')
    g.add_argument('--as-built', metavar='OUT.vantage', help='save the project with an as-built variant of measured poses')
    g.add_argument('--pos-tol', type=float, default=10.0, help='installation position tolerance, mm (default 10)')
    g.add_argument('--ang-tol', type=float, default=1.0, help='installation angle tolerance, degrees (default 1)')
    g.add_argument('--min-boards', type=int, default=1, help='boards a camera must see (default 1)')
    g.add_argument('--no-joint', action='store_true', help='solve each camera on its own (no joint solve with the boards)')
    g.add_argument('--board-tol', type=float, default=20.0, help='how far a board may lie off its planned place, mm (default 20)')
    g.add_argument('--install-picks', metavar='FILE.json', help='board corners picked by hand for cameras the detection '
                   'fails on (glare, a hidden board): {"TAG": [{"board": "T1", "corner": 0, "x": u, "y": v}]} in the '
                   'image\'s pixels, or a saved report with picked_corners; four or more corners give the whole pose, '
                   'two or three the rotation')
    g.add_argument('--no-balance', action='store_true', help='stitch without exposure balancing')
    g.add_argument('--blend', default='linear', choices=['linear', 'multiband'], help='seam blend of the stitched PNG')
    g.add_argument('--calibrate-lens', metavar='DIR', help='calibrate one camera\'s lens from the board views in DIR')
    g.add_argument('--camera', metavar='TAG', help='camera to calibrate')
    g.add_argument('--board', default='9x6', help='calibration board inner corners, COLSxROWS (default 9x6), or a '
                                                  'ChArUco board\'s squares, charuco:SXxSY (DICT_5X5_1000; views '
                                                  'may show part of it)')
    g.add_argument('--square', type=float, default=60.0, help='calibration board square, mm (default 60)')
    g.add_argument('--serial', help='serial number to store with the calibration')
    g.add_argument('--calib-out', metavar='FILE', help='also write the calibration (.yaml OpenCV, .json Vantage)')
    g.add_argument('--import-calib', nargs='+', metavar='FILE', help='apply unit calibrations from OpenCV/ROS/Kalibr/JSON files')
    g.add_argument('--save', metavar='OUT.vantage', help='save the project (with calibrations applied)')
    g.add_argument('--rig-health', nargs='+', metavar=('SECONDS', 'OUT.json'),
                   help='watch every camera\'s stream (set on the Live rig page) for SECONDS and report frame rate, '
                        'drops, exposure, sharpness and sync (default: stdout)')
    from .core import automation as AU
    AU.add_arguments(g)          # --watch, --on-change, --watch-runs, --watch-interval, --ci-templates
    g.add_argument('--experiment', nargs=2, metavar=('SPEC.json', 'OUT_DIR'),
                   help='run a designed experiment (a spec exported from Analysis ▸ Experiments) into OUT_DIR: the '
                        'points (CSV), the analysis (JSON) and the plots; resumes from OUT_DIR\'s journal after an '
                        'interruption; exit 4 when the spec cannot be read or does not fit the project')
    g.add_argument('--validate', nargs='?', const='validation', metavar='OUT_DIR',
                   help='check every model against independent references (closed forms, OpenCV, ITU-R tables, '
                        'published examples, exact ray casting, Monte Carlo) and write the report into OUT_DIR '
                        '(default ./validation); with a project its vehicle and exports are checked too; exit 6 when '
                        'a check fails')
    g.add_argument('--validate-models', metavar='IDS', help='with --validate: comma-separated model ids (default: all)')
    g.add_argument('--validate-quick', action='store_true',
                   help='with --validate: fewer Monte Carlo trials and samples (about 30 s), tolerances unchanged')
    g.add_argument('--carla-rig', metavar='OUT_DIR',
                   help='write the variant as the CARLA bridge reads it (sim_rig.json, sim_remap.npz) into OUT_DIR; '
                        'exit 2 when it has nothing to simulate')
    g.add_argument('--carla-run', metavar='OUT_DIR',
                   help='drive the variant in the CARLA server running on the port of Simulate ▸ CARLA\'s settings '
                        '(2000 unless set) and record a nuScenes folder and a ROS 2 bag into OUT_DIR; exit 7 when no '
                        'server answers or the run fails')
    g.add_argument('--carla-python', metavar='PYTHON',
                   help='with --carla-run, --carla-live, --campaign or --critical-carla: CARLA\'s client Python '
                        '(default: the one Simulate ▸ CARLA chose, else the venv next to a CARLA folder found)')
    g.add_argument('--carla-scenario', metavar='NAME',
                   choices=('free_drive', 'lead_vehicle_brake', 'cut_in', 'pedestrian_crossing', 'cyclist_crossing',
                            'parked'),
                   help='with --carla-run or --carla-rig: the scenario to drive (deterministic with the seed): '
                        'free_drive, lead_vehicle_brake, cut_in, pedestrian_crossing, cyclist_crossing, parked')
    g.add_argument('--carla-scenario-params', metavar='JSON',
                   help='with --carla-scenario: its parameters, a JSON object or a file (e.g. \'{"gap_m": 15}\'); '
                        'exit 2 when one is unknown')
    g.add_argument('--carla-faults', metavar='FAULTS.json',
                   help='with --carla-run or --carla-rig: faults with known answers (a list: rotation, translation, '
                        'clock_offset, drop, freeze, range_bias per sensor tag; a file or JSON; none clears the '
                        'project\'s): CARLA records the faulty rig while the calibration states the plan; exit 2 when '
                        'one does not fit the rig')
    g.add_argument('--carla-actors', metavar='ACTORS.json',
                   help='with --carla-run or --carla-rig: an actors scene around a still ego (a list of {id, kind, '
                        'pose} in the vehicle frame; a file or JSON); exit 2 when one is not valid')
    g.add_argument('--carla-ground-truth', metavar='LIST',
                   help='with --carla-run or --carla-rig: the ground truth to record: all, none, or of semantic, '
                        'instance, range, lidar_labels (comma-separated)')
    g.add_argument('--carla-walkers', type=int, metavar='N',
                   help='with --carla-run or --carla-rig: pedestrians on CARLA\'s walker AI')
    g.add_argument('--carla-spawn-point', type=int, metavar='N',
                   help='with --carla-run or --carla-rig: the ego\'s spawn point (-1: a straight road, by the seed)')
    g.add_argument('--carla-traffic', choices=('carla', 'sumo'),
                   help='with --carla-run or --carla-rig: who drives the other vehicles, CARLA\'s traffic manager or '
                        'Eclipse SUMO co-simulated in lockstep (SUMO must be in CARLA\'s Python: exit 7 when it is not)')
    g.add_argument('--sumo-net', metavar='FILE',
                   help='with --carla-run or --carla-rig: SUMO traffic on this net: auto (CARLA\'s bundled net for '
                        'Town01, 04, 05, else one generated from the map), generate, or a .net.xml or .sumocfg; implies '
                        '--carla-traffic sumo')
    g.add_argument('--ground-truth-summary', nargs='+', metavar=('RUN_DIR', 'OUT.json'),
                   help='a CARLA drive\'s ground truth in brief: frames, sweeps and objects per camera, lidar and '
                        'class, the lidar labels\' match, the scenario\'s events and the faults injected (OUT.json, '
                        'default: stdout); needs no project; exit 2 when the drive has no ground truth')
    g.add_argument('--carla-live', nargs='+', metavar=('SECONDS', 'OUT_DIR'),
                   help='drive the planned cameras live in the CARLA server on the project\'s port and watch their '
                        'streams with rig health for SECONDS (rig_health.json, live.json into OUT_DIR, default a new '
                        'folder in the working folder); exit 3 when a camera is a fault, 7 when no server answers or '
                        'the live server fails')
    g.add_argument('--live-cameras', metavar='TAGS',
                   help='with --carla-live: the cameras to stream, comma-separated (default: every visible camera)')
    g.add_argument('--live-scale', type=float, metavar='SHARE',
                   help='with --carla-live: the share of each sensor\'s size CARLA renders (default 0.25; smaller is '
                        'closer to real time)')
    g.add_argument('--live-fault', action='append', metavar='AT_S:JSON',
                   help='with --carla-live: inject a fault AT_S seconds into the watch, e.g. 2:{"tag": "F", "kind": '
                        '"freeze"} or 3:{"tag": "R", "deg": [0, 1, 0]} (repeatable)')
    g.add_argument('--detection-quality', metavar='OUT_DIR',
                   help='run the detector on CARLA drives with ground truth and evaluate it (Simulate ▸ Detection '
                        'quality): recall, precision, AP and detection range per camera, class and range, the rig '
                        'figure, recordings compared; exit 2 when there is nothing to evaluate, 8 when the model is '
                        'missing')
    g.add_argument('--detection-recording', metavar='RUN_DIR', action='append',
                   help='with --detection-quality: a CARLA run folder with ground truth (repeatable; the first is the '
                        'reference; default: the project\'s recordings)')
    g.add_argument('--detection-download', action='store_true',
                   help='with --detection-quality: download the detector model first (YOLOX, Apache-2.0, checked by '
                        'SHA-256)')
    g.add_argument('--campaign', metavar='OUT_DIR',
                   help='run the project\'s simulation campaign (Simulate ▸ Simulation campaigns): its drives in '
                        'CARLA, every check on each, the analysis into OUT_DIR (campaign.json, CSV, PNG, HTML); a run '
                        'again resumes; exit 2 when there is nothing to drive, 7 when no server answers, 8 when the '
                        'detector is missing, 9 when a drive failed (run again to resume)')
    g.add_argument('--campaign-template', choices=('fault_detectability', 'weather_sweep', 'rig_ab'),
                   help='with --campaign: run this template fitted to the variant instead of the project\'s campaign')
    g.add_argument('--campaign-phase', choices=tuple(CAMPAIGN_PHASES),
                   help='with --campaign: all (default), drive (the CARLA drives only), evaluate (the checks and the '
                        'analysis, no CARLA) or analyse (from the checks done)')
    g.add_argument('--critical-carla', metavar='OUT_DIR',
                   help='stand the critical targets in CARLA and compare what each camera sees with the study '
                        '(Simulate ▸ Critical targets in CARLA): JSON, CSV, PNG and crops into OUT_DIR, the drives in '
                        'OUT_DIR/drives; exit 3 when a camera view disagrees, 2 when there is nothing to compare, 7 '
                        'when no server answers or a drive fails')
    g.add_argument('--critical-carla-drives', metavar='DIR',
                   help='with --critical-carla: compare the drives in DIR (recorded before) without CARLA')
    g.add_argument('--log-replay', nargs=2, metavar=('DRIVE_DIR', 'OUT_DIR'),
                   help='log replay (Simulate ▸ Log replay): rebuild the recorded drive in DRIVE_DIR (a nuScenes '
                        'folder, a CARLA run folder or a ROS 2 bag) as 3D Gaussians, validate it against held-out '
                        'frames and sweeps, render it through the recorded rig and a variant (--replay-variant, else '
                        'the active one) and compare detection per class and range; writes log_replay.json, CSVs, PNG '
                        'previews and the scene as a 3DGS .ply into OUT_DIR; exit 3 when the reconstruction does not '
                        'validate (held-out PSNR under analysis.splat.min_psnr_db), 4 when the drive cannot be read')
    g.add_argument('--replay-variant', metavar='NAME|N',
                   help='with --log-replay: the proposed rig (rig B), a variant name or 1-based index')
    add_round14_arguments(g)
    from .batch17 import add_round17_arguments
    add_round17_arguments(g)
    from .batch18 import add_round18_arguments
    add_round18_arguments(g)
    g.add_argument('--run-plan', nargs='+', metavar=('ID', 'OUT_DIR'),
                   help='run a Copilot plan approved in the app (its approval record in the project; ID or '
                        'ID:VERSION) from its stored settings, each step through the option that runs it, into OUT_DIR '
                        '(default: the plan\'s folder in the working folder); no model is asked; exit 10 when there '
                        'is no approved, intact plan of that ID or a step no longer validates, else the first failing '
                        'step\'s own code (3, 5, 6 let the plan go on)')
    g.add_argument('--reproduce', nargs='+', metavar=('RESULT.json', 'OUT.json'),
                   help='run again what wrote RESULT.json (a batch output or an exported JSON, from its provenance '
                        'block; give the same project first, input files next to the result or in this folder) and '
                        'report per number whether it reproduces and why not (OUT.json, default: stdout); exit 6 when '
                        'it does not reproduce, 4 when it cannot be tried')
    g.add_argument('--tolerance', nargs='+', metavar='SPEC',
                   help='with --reproduce: how far a number may differ, [PATTERN=]VALUE[%%]: VALUE in the quantity\'s '
                        'own unit, or %% of the recorded value; PATTERN matches the number\'s path or key '
                        '(blind_m2=0.005, \'metrics.*=1e-6\', \'*_pct=0.1%%\'); a bare VALUE for the rest '
                        '(default: exact)')


def wanted(args) -> bool:
    """Batch mode: a batch option, or a modifier of one (given alone it is refused with a message, rather than the
    window opening, which would hang a headless CI job)."""
    if any(_given(getattr(args, m, None)) for mods in _GOES_WITH for m in mods):
        return True
    if getattr(args, 'on_change', None) or getattr(args, 'verify', 0) or getattr(args, 'validate_models', None) \
            or getattr(args, 'validate_quick', False) or getattr(args, 'carla_python', None):
        return True
    return any(getattr(args, k) not in (None, False) for k in ('analyse', 'load_cases', 'export', 'install_check',
                                                               'calibrate_lens', 'import_calib', 'blind_volume',
                                                               'perception_range', 'rig_health',
                                                               'recording_budget', 'sync_plan', 'clock_tree',
                                                               'sensor_coverage',
                                                               'power_budget', 'gnss', 'exposure', 'isp', 'fleet',
                                                               'fleet_import', 'brackets', 'dataset',
                                                               'drive_log', 'as_built_check', 'online_calib',
                                                               'check',
                                                               'suspension', 'suspension_data', 'housings',
                                                               'lidar_calib', 'observability', 'calib_coach',
                                                               'harness', 'terrain', 'thermo_vib',
                                                               'critical_targets', 'materials', 'refine_rig',
                                                               'weather', 'watch', 'on_change', 'ci_templates',
                                                               'reproduce', 'experiment', 'validate', 'carla_rig',
                                                               'carla_run', 'carla_live', 'ground_truth_summary',
                                                               'detection_quality', 'campaign', 'critical_carla',
                                                               'log_replay',
                                                               'run_plan') + ROUND14_OPTIONS + ROUND17_OPTIONS + ROUND18_OPTIONS)
