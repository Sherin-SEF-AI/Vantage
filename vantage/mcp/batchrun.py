"""run_batch: Claude runs any of Vantage's batch jobs on the project as it is now (MCP tool, vantage.mcp.service).

The project (the window's, or the file's, with its unsaved changes) is saved to a run folder, and batch mode
(vantage.batch, the same code as `vantage project.vantage --perception-range …`) runs on it in a process of its own,
in that folder: relative output paths land there. The reply has the exit code and what it means, the end of the
output, every file written and the content of the small JSON ones.

Allowed: the batch options listed in ALLOW, each put there by a decision. Not allowed (DENY, each with its reason):
those that start CARLA or a live CARLA rig (a Copilot plan the user approves in the window runs those), download a
model, run the user's automation command or its watchers, talk to a lab server, or choose another project (--sample,
--template: the run is always on this project). A batch option in neither list is refused: a new one is not offered
to Claude until someone decides (tests/test_r18_security.py fails until it is in one of the two).

Paths in the arguments (check_paths): a relative path lands in the run folder; an absolute one, or one that climbs
out with .., must lie inside the folders Claude may use (vantage.mcp.session.mcp_roots)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

DENY = {'--carla-run': 'starts CARLA: propose a Copilot plan (propose_plan) for the user to approve',
        '--carla-live': 'starts a live CARLA rig: propose a Copilot plan',
        '--campaign': 'runs CARLA drives: propose a Copilot plan',
        '--critical-carla': 'runs CARLA drives: propose a Copilot plan',
        '--run-plan': 'runs an approved Copilot plan: the user runs it from the window',
        '--detection-download': 'downloads a model: the user does it on the Detection quality page',
        '--watch': "runs the user's automation command", '--on-change': "the user's automation command",
        '--watch-runs': 'a watcher that never ends', '--watch-interval': 'a watcher that never ends',
        '--perception-scene-set': 'runs CARLA drives: the user drives a scene set from Simulate ▸ Rig perception',
        '--foundation-download': 'downloads models: the user does it on the Foundation models page',
        '--fleet-twin-watch': 'a watcher that never ends',
        '--perception-records': "writes into the user's own record store: the user adds records on the page",
        '--perf-records-import': "writes into the user's own record store: the user imports on the page",
        '--perf-save': "replaces the user's saved model: the user trains and saves it on the page",
        '--sample': 'the run is on this project', '--template': 'the run is on this project',
        '--self-test': 'not a job on the project',
        '--lab-publish': 'sends the project to a lab server: the user publishes on File ▸ Lab',
        '--lab-sync': 'sends the project to a lab server and may change it: the user syncs on File ▸ Lab',
        '--lab-pull': "writes a lab version into the user's files: the user pulls on File ▸ Lab",
        '--lab-pooled-twin': 'reads other teams\' fleets from a lab server: lab_pooled_twin does it',
        '--carla-python': 'names a Python program to run, and only CARLA runs use it: those are the user\'s',
        '--assistant-ledger': 'not a job on the project: assistant_spend reads the ledger',
        # round 19: TAG=SOURCE hides its path from check_paths, and 'stream' opens a live camera
        '--pan-calib': 'reads a video or a live stream: pan_calibrate checks the file\'s path; a stream is the user\'s',
        '--drive-extrinsics': 'reads a recording of the user\'s drive and can take minutes: the user runs it',
        '--drive-scale': 'goes with --drive-extrinsics',
        '--drive-extrinsics-out': 'goes with --drive-extrinsics',
        '--drive-apply': 'goes with --drive-extrinsics',
        '--pan-calib-out': 'goes with --pan-calib',
        '--auto-calib': 'reads live streams or files named in TAG=SOURCE (paths hidden from check_paths): '
                        'auto_calibrate checks its paths and never opens a stream',
        '--auto-calib-out': 'goes with --auto-calib'}
# Every batch option Claude may use, written out: nothing is allowed because it merely exists. A new option of
# vantage.batch goes here (safe on a copy of the project, starts nothing outside it) or into DENY with its reason.
ALLOW = (
    '--analyse', '--load-cases', '--blind-volume', '--perception-range', '--sensor-coverage',
    '--sync-plan', '--clock-tree', '--recording-budget', '--power-budget', '--gnss', '--exposure', '--isp',
    '--fleet', '--fleet-import', '--brackets', '--dataset', '--drive-log', '--housings', '--suspension',
    '--suspension-data', '--as-built-check', '--online-calib', '--check', '--lidar-calib',
    '--lidar-calib-pair', '--lidar-calib-folder', '--observability', '--verify', '--calib-coach',
    '--harness', '--terrain', '--thermo-vib', '--critical-targets', '--materials', '--weather',
    '--condition', '--refine-rig', '--refine-from', '--export', '--formats', '--variant', '--frame',
    '--units', '--angles', '--install-check', '--report', '--lut-out', '--as-built', '--pos-tol',
    '--ang-tol', '--min-boards', '--no-joint', '--board-tol', '--install-picks', '--no-balance', '--blend',
    '--calibrate-lens', '--camera', '--board', '--square', '--serial', '--calib-out', '--import-calib',
    '--save', '--rig-health', '--ci-templates', '--experiment', '--validate', '--validate-models',
    '--validate-quick', '--carla-rig', '--carla-scenario', '--carla-scenario-params',
    '--carla-faults', '--carla-actors', '--carla-ground-truth', '--carla-walkers', '--carla-spawn-point',
    '--carla-traffic', '--sumo-net', '--ground-truth-summary', '--live-cameras', '--live-scale',
    '--live-fault', '--detection-quality', '--detection-recording', '--campaign-template',
    '--campaign-phase', '--critical-carla-drives', '--log-replay', '--replay-variant', '--rig-perception',
    '--perception-recording', '--perception-backend', '--scene-variants', '--scene-seeds', '--redrive',
    '--redrive-variant', '--reshoot', '--design', '--design-evaluations', '--design-seed',
    '--read-requirements', '--perf-model', '--perf-records-export', '--no-anonymise',
    '--suggest-simulations', '--foundation-range', '--foundation-recording', '--foundation-models',
    '--foundation-depth', '--robust-perception', '--robust-recording', '--robust-mode', '--robust-samples',
    '--robust-sobol', '--robust-no-detect', '--robust-min-recall', '--risk-coverage', '--risk-weight',
    '--risk-metric', '--risk-min', '--fleet-twin', '--fleet-twin-online', '--fleet-twin-date', '--as-of',
    '--thermal', '--event-cameras', '--event-drive', '--fmcw', '--fmcw-recording', '--fmcw-sweeps',
    '--imaging-radar', '--imaging-radar-as', '--sotif', '--sotif-speed', '--sotif-model', '--sotif-basis',
    '--cleaning', '--cleaning-propose', '--framing', '--fea', '--fea-mesh', '--aero', '--trigger-firmware',
    '--edge-config', '--edge-dry-run', '--edge-recording', '--edge-faults', '--thermal-intrinsics',
    '--usd-export', '--usd-splats', '--ego-composite', '--ego-out', '--ego-check', '--neural-replay',
    '--neural-projection', '--neural-relight', '--diff', '--diff-json', '--lab-message', '--lab-projects',
    '--reproduce', '--tolerance',
    '--effective-resolution', '--resolution-motion-px', '--resolution-height',
    '--compute-links', '--compute-platform',
    '--motion', '--motion-speed', '--motion-yaw-rate', '--motion-exposure', '--motion-readout',
    '--lidar-patterns', '--lidar-patterns-as',
    '--traffic-occlusion', '--traffic-scenes', '--traffic-speed', '--extent-occlusion',
    '--jetson-script', '--jetson-report',       # round 19: writes a read-only script / reads a report
    '--stitch360', '--stitch360-width', '--stitch360-cameras', '--stitch360-stitch-m',
    '--mast360', '--mast360-heights', '--mast360-clearance', '--mast360-at',
    '--labels', '--import-stitcher',            # round 19: writes the label sheet / applies lenses to the copy
    '--sensor-modes', '--sensor-modes-try',     # round 19: reads the cameras' modes (a try changes only a copy)
    '--stitch-frames', '--view', '--out')       # round 20: stitches still frames into a view, writes one image
EXIT = {0: 'done: fine',
        2: 'done: the plan has critical issues (or the job\'s own failure condition, e.g. a fuse over its rating, a '
           'cable too long, an antenna with no sky); see the Issues in the output',
        3: 'done: a camera or sensor has to be re-mounted or could not be checked (a drive log, as-built check, '
           'online calibration, lidar calibration or rig health found a fault)',
        4: 'a calibration failed or matched no camera, or an input could not be read or an output not written',
        5: 'done: the requirements check failed (or no design option meets every must requirement)',
        6: 'done, with findings (see the output)',
        7: 'no CARLA server answered (or CARLA\'s Python is missing)',
        8: 'a model the job needs is not downloaded (the detector, a foundation model)',
        9: 'an external detector is not set up or approved here, or a drive failed',
        1: 'failed: an error (see the output)', 130: 'stopped', -9: 'stopped: it ran longer than timeout_s',
        -15: 'cancelled'}
JSON_MAX = 60_000                       # characters of JSON outputs returned in full, all together
TAIL = 4000
FILES_MAX = 200                         # files of a run listed in the reply (files_total counts them all)


def parser_options() -> list:
    """Every --option of batch mode's own parser (vantage.batch.add_arguments), in its order."""
    import argparse
    from ..batch import add_arguments
    ap = argparse.ArgumentParser(add_help=False)
    add_arguments(ap)
    return [o for a in ap._actions for o in a.option_strings if o.startswith('--')]   # noqa: SLF001


def undecided() -> list:
    """Batch options in neither ALLOW nor DENY: refused until someone decides ([] is what the test wants)."""
    return [o for o in parser_options() if o not in ALLOW and o not in DENY]


def _options() -> dict:
    """option -> (metavar/nargs, help) for every batch option Claude may use."""
    import argparse
    from ..batch import add_arguments
    ap = argparse.ArgumentParser(add_help=False)
    add_arguments(ap)
    out = {}
    for a in ap._actions:                               # noqa: SLF001 — argparse keeps them only here
        for o in a.option_strings:
            if o in ALLOW and o not in DENY:
                mv = a.metavar if a.metavar else (None if a.nargs == 0 else a.dest.upper())
                if isinstance(mv, tuple):
                    mv = ' '.join(mv)
                takes = 'flag' if a.nargs == 0 or isinstance(a, (argparse._StoreTrueAction,  # noqa: SLF001
                                                                   argparse._StoreFalseAction)) else (mv or 'VALUE')
                out[o] = (takes, (a.help or '').replace('%%', '%'))
    return out


def help_doc() -> dict:
    return {'options': {o: f'{t} — {h}' if t != 'flag' else f'(flag) — {h}' for o, (t, h) in sorted(_options().items())},
            'not_allowed': DENY,
            'note': 'args are the command-line words after the project, e.g. ["--perception-range", "range.json"] or '
                    '["--drive-log", "/data/drive1", "check.json", "--variant", "Data rig"]. Relative output paths '
                    'land in the run folder. Several jobs can go in one run.'}


def _number(a: str) -> bool:
    try:
        float(a)
        return True
    except ValueError:
        return False


def check(args, roots=None, folder=None) -> str:
    """'' when args are batch options Claude may use, else why not. roots (a list of folders): the paths in args are
    checked against them too (check_paths), with folder the run folder when it is known."""
    if not isinstance(args, list) or not args or not all(isinstance(a, (str, int, float)) for a in args):
        return 'args: a list of the command-line words (strings), e.g. ["--perception-range", "range.json"]'
    allowed = _options()
    for a in map(str, args):
        if a.startswith('--'):
            name = a.split('=', 1)[0]                   # whole names only: an abbreviation is not on the list
            if name in DENY:
                return f'{name} is not available here: {DENY[name]}'
            if name not in allowed:
                return f'{name} is not a batch option Claude may use (run_batch with help: true lists them)'
        elif a.startswith('-') and len(a) > 1 and not _number(a):
            return f'{a}: options are written out in full (--name); run_batch with help: true lists them'
    if not any(str(a).startswith('--') for a in args):
        return 'args name no job (an option such as --analyse OUT.json)'
    return check_paths(args, roots, folder) if roots is not None else ''


def check_paths(args, roots, folder=None) -> str:
    """'' when every path among args stays where Claude may read and write, else why not. A relative path lands in
    the run folder (folder, a new folder of this run); an absolute one, one under ~, or one that climbs out of the
    run folder with .. must lie inside roots, symbolic links followed. A word that is not a path at all (a variant
    name, a number) is relative and passes."""
    from .session import PathRefused, resolve_in_roots
    inside = list(roots) + ([folder] if folder else [])
    for a in map(str, args):
        v = a.split('=', 1)[1] if a.startswith('--') and '=' in a else a
        if a.startswith('--') and '=' not in a or not v:
            continue
        v = os.path.expanduser(v) if v.startswith('~') else v
        climbs = '..' in v.replace('\\', '/').split('/')
        if not os.path.isabs(v) and not climbs:
            continue
        if not os.path.isabs(v):
            if not folder:                              # before the run folder exists: only where it would end up
                if os.path.normpath(v).split(os.sep)[0] != '..':
                    continue
                return (f'{a}: a relative path stays in the run folder (give an absolute path inside the allowed '
                        'folders)')
            v = os.path.join(folder, v)
        try:
            resolve_in_roots(v, inside)
        except PathRefused as e:
            return str(e)
    return ''


def command(project_file: str, args) -> tuple[list, dict]:
    """The command and environment of the batch process: this same Vantage (the bundle's console program, or this
    Python with the vantage package)."""
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    if getattr(sys, 'frozen', False):
        here = os.path.dirname(sys.executable)
        cli = os.path.join(here, 'vantage-cli.exe' if os.name == 'nt' else 'vantage-cli')
        exe = [cli if os.path.exists(cli) else sys.executable]
    else:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env['PYTHONPATH'] = root + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        exe = [sys.executable, '-m', 'vantage']
    return exe + [project_file] + [str(a) for a in args], env


def run(project, args, base_dir: str, timeout_s=600, cancel=None, roots=None) -> dict:
    """Run the batch job on a copy of project in a new folder under base_dir. cancel: a threading.Event; set, the
    job's process is stopped (exit code -15, 'cancelled'). roots: the folders the paths in args may point into
    (besides the run folder); None: not checked here (the caller did)."""
    why = check(args)
    if why:
        return {'error': why}
    stamp = time.strftime('%Y%m%d-%H%M%S')
    folder = os.path.join(base_dir, f'claude-run-{stamp}')
    n = 2
    while os.path.exists(folder):
        folder = os.path.join(base_dir, f'claude-run-{stamp}-{n}')
        n += 1
    if roots is not None:
        why = check_paths(args, roots, os.path.realpath(folder))
        if why:
            return {'error': why}
    os.makedirs(folder)
    pfile = os.path.join(folder, 'project.vantage')
    project.save(pfile)                                 # (a snapshot: the user's project is not touched)
    cmd, env = command(pfile, args)
    t0 = time.time()
    limit = max(10, min(int(timeout_s or 600), 3600))
    with open(os.path.join(folder, '.stdout'), 'w+', encoding='utf-8', errors='replace') as fo, \
            open(os.path.join(folder, '.stderr'), 'w+', encoding='utf-8', errors='replace') as fe:
        proc = subprocess.Popen(cmd, cwd=folder, env=env, stdout=fo, stderr=fe, text=True)
        code = None
        while code is None:
            try:
                code = proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                if cancel is not None and cancel.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    code = -15
                elif time.time() - t0 > limit:
                    proc.kill()
                    proc.wait()
                    code = -9
        fo.seek(0)
        fe.seek(0)
        out, err = fo.read(), fe.read()
    kept = {}
    for f, body, name in (('.stdout', out, 'stdout.txt'), ('.stderr', err, 'stderr.txt')):
        try:
            if len(body) > TAIL:                        # the reply carries its end: the whole text stays in the folder
                os.replace(os.path.join(folder, f), os.path.join(folder, name))
                kept[name] = len(body)
            else:
                os.remove(os.path.join(folder, f))
        except OSError:
            pass
    files, budget, docs = [], JSON_MAX, {}
    for root, dirs, names in os.walk(folder):
        dirs.sort()                                     # one order on every file system
        for nm in sorted(names):
            f = os.path.join(root, nm)
            if f == pfile:
                continue
            rel = os.path.relpath(f, folder)
            size = os.path.getsize(f)
            files.append({'file': rel, 'bytes': size})
            if nm.endswith('.json') and size <= budget:
                try:
                    with open(f, encoding='utf-8') as fh:
                        docs[rel] = json.load(fh)
                    budget -= size
                except (OSError, ValueError):
                    pass
    outside = [str(a) for a in args if os.path.isabs(str(a)) and not str(a).startswith(folder)]
    from ..assistant.agent import UNTRUSTED_NOTE, fence_untrusted
    return {'exit_code': code, 'meaning': EXIT.get(code, 'finished with an unusual code: see the output'),
            'seconds': round(time.time() - t0, 1), 'folder': folder, 'files': files[:FILES_MAX],
            'files_total': len(files), 'json': docs,
            **({'files_more': f'the first {FILES_MAX} of {len(files)} files, by folder and name; the rest are in '
                              f'{folder}'} if len(files) > FILES_MAX else {}),
            **({'output_cut': 'stdout_end and stderr_end are the last ' + f'{TAIL:,}' + ' characters; the whole '
                              'text is in ' + ' and '.join(f'{os.path.join(folder, n)} ({c:,} characters)'
                                                           for n, c in kept.items())} if kept else {}),
            # what the job printed can quote recordings, file names and the project's own text: data, fenced
            'stdout_end': fence_untrusted(out[-TAIL:], 'batch output') if out.strip() else '',
            'stderr_end': fence_untrusted(err[-TAIL:], 'batch messages') if err.strip() else '',
            'data_note': UNTRUSTED_NOTE,
            'note': ('The run used a copy of the project; it is unchanged. ' +
                     ('Some outputs were given absolute paths outside the run folder: ' + ', '.join(outside[:5])
                      if outside else '') +
                     (' --save wrote a new project file: open_project it to work on it.' if '--save' in map(str, args)
                      else '')).strip()}
