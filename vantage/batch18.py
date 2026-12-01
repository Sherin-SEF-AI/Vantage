"""Batch options of round 18's studies (batch.py adds them to its parser and runs them after round 17's).

One row per option in OPTIONS, so a study registers here in a few lines and batch.py is not edited again:

    (dest, argparse keywords, runner)

runner is 'module:function' for an option that runs a study: function(project, engine, args, helpers) -> exit code,
its module imported only when the option is given (helpers: batch's {'out', 'stamped', 'progress'}; write() below is
the usual way to put a result out). For an option that only modifies another, runner is that option's dest: given
without it, the batch says so (batch._GOES_WITH).

Each option's exit codes are in its help; the batch's code is the largest of every option's. A new option also needs
its decision in vantage/mcp/batchrun.py (ALLOW or DENY: tests/test_r18_security.py) and its lines in
docs/command-line.md."""
from __future__ import annotations

import importlib

OPTIONS = (
    # ---- effective resolution (core/resolution.py)
    ('effective_resolution', dict(
        nargs='?', const='-', metavar='OUT.json|DIR',
        help='effective resolution: per camera the pixel density on a target facing the camera (the figure the '
             'coverage analysis reports) beside the density along and across the ground, on a vertical surface, and '
             'what the lens and pixels resolve (MTF50 and MTF10 against Nyquist: diffraction, pixel aperture, '
             'defocus, motion blur); a DIR gets JSON, CSVs and a PNG; exit 3 when part of the ROI passes the '
             'minimum density facing the camera but not along the ground, 2 with no visible camera'),
     'vantage.core.resolution:batch'),
    ('resolution_motion_px', dict(type=float, metavar='PX',
                                  help='with --effective-resolution: motion blur during the exposure, in pixels '
                                       '(default: the project\'s, 0)'), 'effective_resolution'),
    ('resolution_height', dict(type=float, metavar='M',
                               help='with --effective-resolution: the height on the vertical surface, metres above '
                                    'the ground (default: the project\'s, 0.5)'), 'effective_resolution'),
    # ---- compute and links (core/platforms.py)
    ('compute_links', dict(
        nargs='?', const='-', metavar='OUT.json|DIR',
        help='compute and links: per compute unit and deserializer the cameras, each link\'s load against its rate, '
             'the CSI-2 load, free ports, the Ethernet load of the lidars and radars and the storage write load, with '
             'each platform figure marked datasheet or assumed; a DIR gets JSON and CSV; exit 3 when a link, a CSI-2 '
             'output, an Ethernet port or a unit\'s disks are over capacity, two cameras share a port or there are '
             'more cameras than ports, 2 for a platform id nobody defines'),
     'vantage.core.platforms:batch'),
    ('compute_platform', dict(metavar='ID[,ID…]',
                              help='with --compute-links: try these compute platforms (library ids or the project\'s '
                                   'own; the first id is the first unit\'s, each further id another unit\'s); the '
                                   'project is not changed'), 'compute_links'),
    # ---- motion and shutter (core/motion_blur.py)
    ('motion', dict(
        nargs='?', const='-', metavar='OUT.json|DIR',
        help='motion and shutter: per camera the motion blur of the ego motion during the exposure (pixels, from '
             'the lens\'s exact Jacobian), the density that leaves against the minimum, the longest exposure and '
             'the top speed at which it still meets it, and for a rolling shutter the row times, the skew of an '
             'upright object and the error of an uncompensated lidar point; a DIR gets JSON, CSVs and a PNG; exit '
             '3 when ground that reaches the minimum density standing still loses it at the set speed, 2 with no '
             'visible camera'),
     'vantage.core.motion_blur:batch'),
    ('motion_speed', dict(type=float, metavar='KMH', help='with --motion: the vehicle\'s speed, km/h (default: '
                                                           'the project\'s, 50)'), 'motion'),
    ('motion_yaw_rate', dict(type=float, metavar='DEG_S', help='with --motion: the yaw rate, degrees per second, '
                                                                'positive to the left (default: the project\'s, 0)'),
     'motion'),
    ('motion_exposure', dict(type=float, metavar='MS', help='with --motion: the exposure time, ms (default: the '
                                                             'project\'s, else the Sync and timing study\'s)'),
     'motion'),
    ('motion_readout', dict(type=float, metavar='MS', help='with --motion: the rolling-shutter readout time, ms '
                                                            '(default: the module\'s own, else the Sync and timing '
                                                            'study\'s)'), 'motion'),
    # ---- lidar scan patterns (core/lidar_patterns.py)
    ('lidar_patterns', dict(
        nargs='?', const='-', metavar='OUT.json|DIR',
        help='lidar scan patterns: per lidar its pattern (rings, rosette, raster), the points on a target against '
             'range and integration time, the vertical gap between scan lines and the share of the field covered '
             'after N frames, counted from generated points; a DIR gets JSON, CSVs and a PNG of the patterns; exit '
             '3 when a lidar puts fewer points than a detector needs on the target in one frame, 2 with no '
             'visible lidar or an unknown model'),
     'vantage.core.lidar_patterns:batch'),
    ('lidar_patterns_as', dict(metavar='MODEL_ID',
                               help='with --lidar-patterns: evaluate every lidar as if it were this model (a generic '
                                    'pattern model: generic_rings16, generic_rings32_dense, generic_rosette70, '
                                    'generic_raster120x25; or a sensor model of the project); the project is not '
                                    'changed'), 'lidar_patterns'),
    # ---- traffic occlusion (core/traffic_occlusion.py) and extent occlusion (core/extent.py)
    ('traffic_occlusion', dict(
        nargs='?', const='-', metavar='OUT.json|DIR',
        help='traffic occlusion: fixed traffic scenes around the car (a car ahead, a truck alongside, a bus '
             'crossing, parked cars, stop-and-go, the project\'s own neighbours) as occluders in the cube maps: per '
             'scene the ground still seen, the range per class and sector against the empty road, per camera and '
             'lidar what it keeps; a DIR gets JSON, two CSVs and a PNG map per scene; exit 3 when a scene gives a '
             'finding (a range below its required range, or more than the stated share of the ROI or of a '
             'sector\'s required region lost), 2 with no vehicle body, no visible camera or an unknown scene'),
     'vantage.core.traffic_occlusion:batch'),
    ('traffic_scenes', dict(metavar='ID[,ID…]',
                            help='with --traffic-occlusion: only these scenes (car_ahead, truck_alongside, '
                                 'bus_at_junction, parked_cars, stop_and_go; default: the project\'s, all five)'),
     'traffic_occlusion'),
    ('traffic_speed', dict(type=float, metavar='KMH',
                           help='with --traffic-occlusion: the speed that sets the car ahead\'s gap (speed × time '
                                'gap), km/h (default: the project\'s, 50)'), 'traffic_occlusion'),
    ('extent_occlusion', dict(
        nargs='?', const='-', metavar='OUT.json',
        help='extent occlusion: the perception range computed both ways, objects hidden by their centre (the '
             'default) and by their extent (at least half of a grid of samples over the object in view, the pixel '
             'height of its visible part), side by side per class, with the sectors that change and the time each '
             'takes; exit 3 when a sector check passes one way and not the other, 2 with no visible camera'),
     'vantage.core.extent:batch'),
    # ---- the assistant's cost ledger (assistant/ledger.py)
    ('assistant_ledger', dict(
        nargs='?', const='-', metavar='YYYY-MM|OUT.json',
        help='the in-app assistant\'s cost ledger: this UTC month\'s paid API calls per provider and model, tokens '
             'and estimated cost, and the monthly cap (YYYY-MM: another month; OUT.json: as JSON). An estimate from '
             'a dated price table, not an invoice; exit 3 when the monthly cap is reached'),
     'vantage.assistant.ledger:batch'),
    # ---- round 19: the Jetson check (core/jetson_check.py; without a project too)
    ('jetson_script', dict(metavar='PATH', help='write the read-only Jetson check script (a folder gets '
                                                'vantage-jetson-check.sh): run it on the Jetson, bring back its '
                                                'report.json; exit 4 when it cannot be written'),
     'vantage.core.jetson_check:batch_script'),
    ('jetson_report', dict(metavar='PATH', help='read a Jetson check report (report.json, report.txt, its folder or '
                                                'a folder of notes) and print the verdicts with their fixes and, with '
                                                'a project, its camera ports against the lenses found; exit 1 when '
                                                'a blocking problem is found, 4 when it cannot be read'),
     'vantage.core.jetson_check:batch_report'),
    # ---- round 19: the 360 video stitch (core/stitch360.py)
    ('stitch360', dict(
        nargs='?', const='-', metavar='OUT.json|DIR',
        help='360 video stitch: what the wide cameras give an equirectangular panorama: per camera the field of view '
             'and px/deg against the panorama\'s, the horizon seen by one and by two cameras, the sky and road '
             'limits, the sphere seen with and without the car blocking, and per seam the error at the join by '
             'distance; a DIR gets JSON, CSVs and two PNG maps; exit 3 when an azimuth of the horizon is seen by no '
             'stitched camera, 2 with no visible camera'),
     'vantage.core.stitch360:batch'),
    ('stitch360_width', dict(type=int, metavar='PX', help='with --stitch360: the panorama\'s width (default: the '
                                                           'project\'s, 5760 = 16 px/deg)'), 'stitch360'),
    ('stitch360_cameras', dict(metavar='TAG[,TAG…]', help='with --stitch360: the cameras to stitch (default: those '
                                                           'of one lens whose axes spread round the car)'),
     'stitch360'),
    ('stitch360_stitch_m', dict(type=float, metavar='M', help='with --stitch360: the distance the seams are set for '
                                                              '(0 = far; default the project\'s)'), 'stitch360'),
    # ---- round 19: the 360 camera on its mast (core/mast360.py)
    ('mast360', dict(
        nargs='?', const='-', metavar='OUT.json|DIR',
        help='360 camera mast: for each mast height the camera\'s top against the clearance limit, per azimuth the '
             'lowest elevation the two lenses see and the ground distance with what blocks it, the hidden ground '
             'round the mast, the rig cameras that see the mast, its bending mode and the GNSS sky it blocks, and the '
             'recommended height; a DIR gets JSON, a CSV, a PNG of the maps and the printable parts (STL); exit 3 '
             'when the unit is over the clearance limit or a rig camera sees the mast, 2 with no vehicle body'),
     'vantage.core.mast360:batch'),
    ('mast360_heights', dict(metavar='H[,H…]', help='with --mast360: the mast heights to study, metres (lens centre '
                                                    'above the mount surface; default the project\'s, 0.3,0.5,0.8)'),
     'mast360'),
    ('mast360_clearance', dict(type=float, metavar='M', help='with --mast360: the clearance limit, metres above the '
                                                             'ground (default the project\'s, 2.10)'), 'mast360'),
    ('mast360_at', dict(metavar='X,Y,Z', help='with --mast360: the mast\'s axis and mount surface, metres (default: '
                                              'the 360 unit\'s, else over the cameras, on their rig or the roof); the '
                                              'project is not changed'),
     'mast360'),
    # ---- round 19: camera labels (core/camera_labels.py) and lens import from a 360 stitcher (core/stitcher_lens.py)
    ('labels', dict(metavar='OUT.pdf|OUT.json',
                    help='camera labels: an A4 sheet with a label per camera of the variant (tag, name, lens, mode, '
                         'port, project, unit id and a QR code), a 22 mm label for the camera body and a 60 × 20 mm '
                         'flag for the cable end (a .json path: the label fields and QR payloads); exit 2 with no '
                         'camera'),
     'vantage.core.camera_labels:batch'),
    ('import_stitcher', dict(metavar='FILE.pto|FILE.pts',
                             help='lens import from a 360 stitcher project (Hugin .pto, PTGui .pts): each image\'s '
                                  'lens converted to a unit calibration (Kannala-Brandt, the fit error given) and '
                                  'applied to the camera whose tag its file name contains, else in order; prints the '
                                  'import with the angles between the cameras against the plan (poses are never '
                                  'applied); with --save the project keeps them; exit 4 when the file cannot be read '
                                  'or no image matches a camera'),
     'vantage.core.stitcher_lens:batch'),
    # ---- round 19: sensor modes (core/sensor_modes.py)
    ('sensor_modes', dict(
        nargs='?', const='-', metavar='OUT.json',
        help='sensor modes: per camera the mode it records in (the full frame or a crop such as the STURDeCAM31\'s '
             '1920 × 1080), its image size, the window on the full frame and the vertical field in the mode against '
             'the full frame (lens model), with the modes\' issues; exit 3 when a unit calibration fits neither its '
             'camera\'s mode nor its full frame, 2 for an unknown camera or mode in --sensor-modes-try'),
     'vantage.core.sensor_modes:batch'),
    ('sensor_modes_try', dict(metavar='TAG=ID[,TAG=ID…]',
                              help='with --sensor-modes: evaluate these cameras in these modes (ID full: the full '
                                   'frame); the project is not changed'), 'sensor_modes'),
    # ---- round 19: lens calibration from a pan, no board (core/pan_calib.py)
    ('pan_calib', dict(
        metavar='TAG=SOURCE',
        help='lens calibration from a pan of scenery 30 m or more away (no board): SOURCE is a video, a folder of '
             'frames or "stream" (the camera\'s stream, read for 30 s); prints the result (intrinsics with their '
             'standard errors, observability, coverage, parallax and rolling-shutter checks) as JSON and stores the '
             'calibration on the camera (--save keeps it); exit 4 when it fails or the source cannot be read'),
     'vantage.core.pan_calib:batch'),
    ('pan_calib_out', dict(metavar='FILE.yaml|FILE.json',
                           help='with --pan-calib: also write the calibration as OpenCV YAML or Vantage JSON'),
     'pan_calib'),
    # ---- round 19: automatic calibration of every camera (core/auto_calib.py)
    ('auto_calib', dict(
        metavar='SPEC',
        help='automatic calibration: SPEC is "streams" (every camera with a stream, each read up to 60 s), a '
             'stitcher project (FILE.pto or .pts: every camera from it) or TAG=SOURCE[:METHOD] pairs separated by '
             'commas (SOURCE a video, a folder of frames, a recording, a stitcher file or "stream"; METHOD auto, '
             'board, pan, pose, stitcher or skip); per camera the method is decided from its frames (a ChArUco '
             'board charuco:10x7 of 40 mm, or --board and --square; a pan of far scenery; a drive), frames are collected until the lens is '
             'pinned, solved and checked (held-out views, focal, centre and curve gates); every accepted result is '
             'stored on its camera (--save keeps them); prints the summary as JSON; exit 4 when nothing is '
             'accepted or the spec cannot be read, 6 when a camera needs attention'),
     'vantage.core.auto_calib:batch'),
    ('auto_calib_out', dict(metavar='DIR', help='with --auto-calib: write the report (JSON, PDF) and per camera '
                                                'OpenCV YAML, ROS camera_info and a Kalibr camchain'),
     'auto_calib'),
    # ---- extrinsics from a drive: every camera's position and angles, no board (core/drive_extrinsics.py)
    ('drive_extrinsics', dict(
        metavar='RECORDING',
        help='every camera\'s position and angles on the vehicle from a drive (a figure of eight in a flat car '
             'park, no board): RECORDING is a ROS 2 bag, a nuScenes folder, a folder of images per camera or '
             '"synthetic" (a demonstration); the lenses must be calibrated first; prints the poses with their '
             'standard errors and the difference from the plan as JSON; exit 3 when the drive lacked turns or road '
             'texture or its two halves disagree, 4 when it fails or the recording cannot be read'),
     'vantage.core.drive_extrinsics:batch'),
    ('drive_scale', dict(metavar='SPEC',
                         help='with --drive-extrinsics: the scale: auto (GNSS, else odometry in the recording), '
                              'gnss, odometry, length:A-B=METRES (between two lenses) or height:A=METRES (a lens '
                              'above the floor)'), 'drive_extrinsics'),
    ('drive_extrinsics_out', dict(metavar='FILE.json', help='with --drive-extrinsics: write the result here'),
     'drive_extrinsics'),
    ('drive_apply', dict(nargs='?', const='', metavar='NAME',
                         help='with --drive-extrinsics: add the measured rig as a new variant (--save keeps it)'),
     'drive_extrinsics'),
    # ---- round 20: stitch still frames into a view offline (core/stitch_views.py)
    ('stitch_frames', dict(
        metavar='DIR',
        help='stitch still frames (DIR/<tag>.png, .jpg …, one per camera) into a view with the exposure gains '
             'balanced, from the remap tables of the design (--view, default the 360 panorama); writes --out '
             '(default <view>.png) and prints its path, the coverage and the times; exit 4 when no frame matches a '
             'camera or the view or output is not usable, 2 with no visible camera'),
     'vantage.core.stitch_views:batch'),
    ('view', dict(metavar='VIEW', help='with --stitch-frames: pano (3840 wide), pano:WIDTH, bev, or bowl:PRESET '
                                       '(top, front, rear, left, right, front_left, front_right, rear_left, '
                                       'rear_right)'), 'stitch_frames'),
    ('out', dict(metavar='FILE', help='with --stitch-frames: the stitched image (.png, .jpg, .bmp, .tif, .ppm)'),
     'stitch_frames'),
)


def _runs(runner) -> bool:
    return isinstance(runner, str) and ':' in runner


ROUND18_OPTIONS = tuple(dest for dest, _, runner in OPTIONS if _runs(runner))


def goes_with() -> dict:
    """{(modifier dests): (the option they go with,)} in batch._GOES_WITH's layout."""
    out: dict = {}
    for dest, _, runner in OPTIONS:
        if runner and not _runs(runner):
            out.setdefault(runner, []).append(dest)
    return {tuple(mods): (main,) for main, mods in out.items()}


def add_round18_arguments(g):
    for dest, kw, _ in OPTIONS:
        g.add_argument('--' + dest.replace('_', '-'), **kw)


def given(v) -> bool:
    return v is not None and v is not False and v != []          # (0 is given)


def run_round18(project, eng, args, helpers) -> int:
    """Every round-18 option given, in the table's order. helpers: batch's {'out', 'stamped', 'progress'}."""
    code = 0
    for dest, _, runner in OPTIONS:
        if _runs(runner) and given(getattr(args, dest, None)):
            mod, fn = runner.split(':')
            code = max(code, int(getattr(importlib.import_module(mod), fn)(project, eng, args, helpers) or 0))
    return code


def write(doc_fn, dest, helpers, option, export_fn):
    """dest '-' or *.json: the JSON document doc_fn() gives (stdout or the file); else a folder: export_fn(dest)'s
    files, each JSON among them stamped with its provenance, their paths printed."""
    if dest == '-' or str(dest).lower().endswith('.json'):
        helpers['out'](doc_fn(), dest)
    else:
        for pth in helpers['stamped'](export_fn(dest), option, dest):
            print(pth)
