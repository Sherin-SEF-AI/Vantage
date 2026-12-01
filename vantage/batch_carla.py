"""The CARLA options of batch mode (split out of batch.py in round 18; batch.py re-exports every name).

--carla-rig, --carla-run, --ground-truth-summary, --detection-quality, --campaign, --critical-carla and --carla-live:
the settings they read from the command line, the interpreter that has the carla package, and one runner per option.
Nothing here imports carla: the simulator runs in a process of its own (sim.carla_run), started only by these runners.
They change together with the simulation bridge, which is why they live apart from the dispatcher.
"""
from __future__ import annotations

import json
import math
import os
import sys

from .batch_common import _out, _stamped


def _carla_rig(project, args) -> int:
    """--carla-rig OUT_DIR: the variant as the CARLA bridge reads it (sim_rig.json, sim_remap.npz); 2 when it has
    nothing to simulate."""
    from .core import simrig as SR
    st, bad = carla_settings(project, args)
    if bad:
        for b in bad:
            print(f'carla rig: {b}', file=sys.stderr)
        return 2
    try:
        rig = SR.build(project, st)
    except ValueError as e:
        print(f'carla rig: {e}', file=sys.stderr)
        return 2
    for pth in _stamped(SR.export(rig, project, args.carla_rig), '--carla-rig', args.carla_rig):
        print(pth)
    s = SR.summary(rig)
    print(f'carla rig: {len(s["cameras"])} cameras, {len(s["lidars"])} lidars, {len(s["radars"])} radars on '
          f'{s["vehicle"]} at {s["tick_hz"]:g} Hz; {s["weather"]}', file=sys.stderr)
    for n in s['notes']:
        print(f'  note: {n}', file=sys.stderr)
    return 0


def _carla_python(args) -> str:
    """CARLA's client Python: --carla-python, else the one Simulate ▸ CARLA chose on this computer, else the venv
    next to a CARLA folder found in the usual places."""
    if args.carla_python:
        return os.path.abspath(os.path.expanduser(args.carla_python))
    try:
        from PyQt6.QtCore import QSettings
        saved = str(QSettings('Vantage', 'Vantage').value('sim/python', '') or '')
    except Exception:                       # noqa: BLE001 — no settings: look for it
        saved = ''
    if saved and os.path.isfile(saved):
        return saved
    from .sim import server as SV
    return next((py for py in (SV.client_python(r) for r in SV.candidate_roots()) if py), '')


def _carla_run(project, args) -> int:
    """--carla-run OUT_DIR: the variant driven in the CARLA server already running on the project's port (Simulate ▸
    CARLA's settings), recorded into OUT_DIR as a nuScenes folder and a ROS 2 bag by the bridge in CARLA's own Python;
    2 when there is nothing to simulate, 7 when no server answers, the client Python is missing or the run fails."""
    import subprocess
    from .core import simrig as SR
    from .sim import server as SV
    st, bad = carla_settings(project, args)
    if bad:
        for b in bad:
            print(f'carla run: {b}', file=sys.stderr)
        return 2
    out = os.path.abspath(args.carla_run)
    try:
        rig = SR.build(project, st)
    except ValueError as e:
        print(f'carla run: {e}', file=sys.stderr)
        return 2
    from .sim import carla_bridge as CB
    mpx = CB.render_mpx(rig.doc, None)
    if mpx > CB.RENDER_BUDGET_MPX:                  # the bridge would refuse it: said before anything is written
        print(f'carla run: the cameras would render {mpx:.0f} Mpx per frame with their ground truth, over the '
              f'bridge\'s budget of {CB.RENDER_BUDGET_MPX:g} (a 0.9.16 server capped at 12 GB crashed at 306): '
              'lower Simulate ▸ CARLA\'s image size or the ground truth', file=sys.stderr)
        return 2
    py = _carla_python(args)
    if not py or not os.path.isfile(py):
        print('carla run: no Python for CARLA\'s client: give --carla-python (a Python with the carla package, numpy, '
              'OpenCV and PyYAML)', file=sys.stderr)
        return 7
    sumo_args = []
    if st.traffic_source == 'sumo':                 # before anything touches CARLA
        chk = SV.check_sumo(py)
        if not chk.get('ok'):
            print(f'carla run: SUMO traffic, but SUMO is not in CARLA\'s Python ({py}): install it with '
                  f'{chk["install"]}', file=sys.stderr)
            return 7
        from . import workdir
        sumo_args = ['--sumo-cache', os.path.join(workdir.default(), 'sumo-nets')]
    if not SV.port_open('127.0.0.1', st.port):
        print(f'carla run: no CARLA server answers on port {st.port}: start one (Simulate ▸ CARLA ▸ Start, or '
              f'CarlaUE4.sh -RenderOffScreen -carla-rpc-port={st.port})', file=sys.stderr)
        return 7
    rig_dir = os.path.join(out, 'rig')
    SR.export(rig, project, rig_dir)
    stale = os.path.join(out, 'run.json')
    if os.path.isfile(stale):
        os.remove(stale)                    # an earlier run's report must not stand for this one
    try:
        cmd, env = SV.bridge_command(py, os.path.join(rig_dir, 'sim_rig.json'), out,
                                     ['--port', str(st.port), '--tm-port', str(st.tm_port),
                                      '--timeout', f'{st.timeout_s:g}'] + sumo_args)
    except RuntimeError as e:
        print(f'carla run: {e}', file=sys.stderr)
        return 7
    log_path = os.path.join(out, 'bridge.log')
    print(f'carla run: {st.duration_s:g} s in {st.town}, {st.traffic} vehicles, seed {st.seed} → {out}',
          file=sys.stderr)
    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env, cwd=out)
        try:
            for line in proc.stdout:
                pr = SV.parse_progress(line)
                if pr is not None:
                    print(f'\r  carla {pr[0] * 100:5.1f} % {pr[1]:<40}', end='', file=sys.stderr)
                else:
                    log.write(line)
            proc.wait()
        except KeyboardInterrupt:           # the bridge got the same Ctrl+C: it tidies CARLA up
            proc.wait()
            print(file=sys.stderr)
            return 130
    print(file=sys.stderr)
    doc = SR.read_run(out)
    if doc is None:
        print(f'carla run: the bridge exited with {proc.returncode} and wrote no report: see {log_path}',
              file=sys.stderr)
        return 7
    _stamped([p_ for p_ in (os.path.join(out, 'run.json'), os.path.join(out, 'dataset.json')) if os.path.isfile(p_)],
             '--carla-run', out)
    if doc.get('status') != 'ok':
        print(f'carla run: {doc.get("status")}: ' + str(doc.get('error') or 'see run.json').splitlines()[0],
              file=sys.stderr)
        return 7
    perf, sc = doc.get('performance') or {}, doc.get('scene') or {}
    print(f'carla run: {sc.get("samples", "?")} samples, {perf.get("steps", "?")} steps in {perf.get("wall_s", "?")} s '
          f'written to {out} (nuscenes/, rosbag/, run.json)', file=sys.stderr)
    gt = ground_truth_doc(out)
    if gt is not None:
        print(f'carla run: ground truth: {sum(gt["cameras"].values())} camera frames, {gt["objects"]} objects, '
              f'{sum(gt["lidars"].values())} lidar sweeps labelled (ground_truth/index.json)', file=sys.stderr)
    scen = doc.get('scenario') or {}
    if scen.get('name') and scen['name'] != 'free_drive':
        for e in scen.get('events') or []:
            print(f'  {scen["name"]} {e.get("t_s", 0):7.3f} s  {e.get("what")}', file=sys.stderr)
    for f in doc.get('faults_injected') or []:
        print(f'  fault {f.get("tag")} {f.get("kind")}' + (f': pose change {f["pose_delta_deg"]} °'
                                                          if f.get('pose_delta_deg') else ''), file=sys.stderr)
    tr = doc.get('traffic_source')
    if tr:
        try:
            print(f'carla run: SUMO {tr["sumo_version"]}: {tr["vehicles_spawned"]} vehicles, mean '
                  f'{tr["vehicles_in_carla"]["mean"]} in CARLA, {tr["teleports"]} teleports, {tr["collisions"]} '
                  f'collisions', file=sys.stderr)
        except (KeyError, TypeError):
            pass
    for n in doc.get('notes') or []:
        print(f'  note: {n}', file=sys.stderr)
    return 0


def _json_arg(value, what):
    """A JSON option: a file's path or the JSON itself (as the bridge reads its --faults, --actors)."""
    if os.path.isfile(str(value)):
        with open(value, encoding='utf-8') as fh:
            return json.load(fh)
    try:
        return json.loads(value)
    except ValueError as e:
        raise ValueError(f'{what}: neither a file nor JSON ({e})') from None


def carla_settings(project, args):
    """The project's CARLA settings (Simulate ▸ CARLA) with the batch's --carla-* options written over them: (SimSettings,
    problems). The rig carries them to the bridge (the scenario, the faults, the actors scene, the ground truth); when
    they hold, they become the project's for this run (its outputs' provenance states them)."""
    from .core import simrig as SR
    from .sim import carla_bridge as CB
    d = SR.settings_of(project).to_dict()
    bad = []
    v = project.variant
    kinds = {c.tag: 'camera' for c in v.cameras if c.visible}
    kinds.update({s.tag: s.kind for s in v.sensors if s.visible})
    if args.carla_scenario or args.carla_scenario_params:
        params = {}
        if args.carla_scenario_params:
            try:
                params = _json_arg(args.carla_scenario_params, '--carla-scenario-params')
            except (OSError, ValueError) as e:
                bad.append(str(e))
            if not isinstance(params, dict):
                bad.append('--carla-scenario-params: not a JSON object')
                params = {}
        name = args.carla_scenario or (d.get('scenario') or {}).get('name', 'free_drive')
        if name not in CB.SCENARIOS:
            bad.append(f'--carla-scenario: unknown {name!r} (one of {", ".join(CB.SCENARIOS)})')
        else:
            sc, why = CB.clean_scenario(name, params)
            bad += why
            d['scenario'] = {'name': sc['name'], 'params': {k: x for k, x in sc['params'].items() if k in params}}
    for opt, key in (('carla_faults', 'faults'), ('carla_actors', 'actors')):
        val = getattr(args, opt)
        if val is None:
            continue
        flag = '--' + opt.replace('_', '-')
        if str(val).strip().lower() == 'none':
            d[key] = []
            continue
        try:
            items = _json_arg(val, flag)
        except (OSError, ValueError) as e:
            bad.append(str(e))
            continue
        got, why = CB.clean_faults(items, kinds) if key == 'faults' else CB.clean_actors(items)
        bad += [f'{flag}: {w}' for w in why]
        d[key] = got
    if args.carla_ground_truth is not None:
        want = {x.strip().lower() for x in str(args.carla_ground_truth).split(',') if x.strip()}
        unknown = sorted(want - set(CB.GT_KEYS) - {'none', 'all'})
        if unknown:
            bad.append(f'--carla-ground-truth: unknown {", ".join(unknown)} (all, none or of {", ".join(CB.GT_KEYS)})')
        d['ground_truth'] = {k: ('all' in want or k in want) and 'none' not in want for k in CB.GT_KEYS}
    if args.carla_walkers is not None:
        d['walkers'] = int(args.carla_walkers)
    if args.carla_spawn_point is not None:
        d['spawn_point'] = int(args.carla_spawn_point)
    if args.carla_traffic is not None:
        d['traffic_source'] = args.carla_traffic
    if args.sumo_net is not None:
        from .sim import sumo_cosim as SUMO
        net = str(args.sumo_net)
        net = net if net in SUMO.NET_CHOICES else os.path.abspath(os.path.expanduser(net))
        so, why = SUMO.clean_sumo(dict(d.get('sumo') or {}, net=net))
        bad += [f'--sumo-net: {w}' for w in why]
        bad += [f'--sumo-net: {w}' for w in SUMO.problems(so)]
        d['sumo'] = so
        if args.carla_traffic is None:
            d['traffic_source'] = 'sumo'
    st = SR.SimSettings.from_dict(d)
    if not bad:                     # what the run uses is what its outputs' provenance states (as --condition does)
        project.analysis.sim = st.to_dict()
    return st, bad


def ground_truth_doc(run_dir) -> dict | None:
    """A CARLA drive's ground truth in brief (--ground-truth-summary, the assistant): frames, sweeps and objects per
    camera, lidar and class (core.groundtruth.summary) and what the run's report says of it: the semantic lidar
    matched against the recorded one, the traffic lights and signs, the scenario's events, the faults as injected
    (the poses left out), the actors scene (actors_scene; 'actors' counts the distinct actors labelled). None when the
    folder has no ground truth."""
    from .core import groundtruth as GT
    from .core import simrig as SR
    doc = GT.read(run_dir)
    if doc is None:
        return None
    run = SR.read_run(run_dir) or {}
    gt = run.get('ground_truth') or {}
    sc = run.get('scenario') or {}
    scene = run.get('scene') or {}
    out = {'schema': 'vantage.ground_truth_summary/1', 'run': os.path.basename(os.path.abspath(run_dir)),
           'status': run.get('status'), 'town': scene.get('town') or run.get('town'),
           'weather': scene.get('weather') or run.get('weather'), 'seed': scene.get('seed'),
           'duration_s': scene.get('duration_s'), **GT.summary(doc),
           'classes': [c['name'] for c in doc.get('classes', [])], 'settings': gt.get('settings'),
           'gt_seconds': gt.get('seconds'), 'lidar_labels': gt.get('lidar_labels'),
           'lights_and_signs': {k: {x: y for x, y in v.items() if x != 'note'}
                                for k, v in (gt.get('lights_and_signs') or {}).items() if isinstance(v, dict)},
           'scenario': ({'name': sc.get('name'), 'label': sc.get('label'), 'params': sc.get('params'),
                         'events': sc.get('events'), 'measures': sc.get('measures')} if sc.get('name') else None),
           'faults_injected': [{k: x for k, x in f.items() if k not in ('plan_pose', 'actual_pose', 'calibration',
                                                                         'frame')}
                               for f in run.get('faults_injected') or []],
           'actors_scene': [{k: a.get(k) for k in ('id', 'kind', 'actor_id', 'blueprint', 'error_m', 'error')}
                            for a in run.get('actors') or []],
           'notes': list(doc.get('notes') or [])[:8]}
    return out


def _ground_truth_summary(args) -> int:
    """--ground-truth-summary RUN_DIR [OUT.json]: a CARLA drive's ground truth in brief; 2 when it has none."""
    spec = args.ground_truth_summary
    if len(spec) > 2:
        raise SystemExit('--ground-truth-summary takes RUN_DIR and at most one OUT.json.')
    doc = ground_truth_doc(spec[0])
    if doc is None:
        print(f'ground truth: {spec[0]} has no ground truth (ground_truth/index.json): record it with ground truth '
              'on (Simulate ▸ CARLA, or --carla-run with --carla-ground-truth all)', file=sys.stderr)
        return 2
    _out(doc, spec[1] if len(spec) > 1 else '-')
    print(f'ground truth: {sum(doc["cameras"].values())} camera frames, {doc["objects"]} objects of '
          f'{doc["actors"]} actors, {sum(doc["lidars"].values())} lidar sweeps labelled', file=sys.stderr)
    return 0


def _detection(project, args) -> int:
    """--detection-quality OUT_DIR: the detector run on CARLA drives with ground truth and evaluated
    (core.detection_eval): the project's recordings (Simulate ▸ Detection quality) or --detection-recording PATH
    (repeatable, the first the reference); --detection-download fetches the model first. 2 when there is nothing to
    evaluate, 8 when the model is missing or does not verify (or its download failed)."""
    from .core import detection as DT
    from .core import detection_eval as DE
    st = DE.settings_of(project)
    if args.detection_recording:
        st = DE.DetectionSettings.from_dict(dict(st.to_dict(), recordings=[os.path.abspath(p) for p in
                                                                           args.detection_recording]))
    if not st.recordings:
        print('detection: no recording: give --detection-recording RUN_DIR (a CARLA run with ground truth)',
              file=sys.stderr)
        return 2
    bad = [r for r in st.recordings if not DE.recording_info(r)['ok']]
    if bad:
        for r in bad:
            print(f'detection: {DE.recording_info(r)["text"]}', file=sys.stderr)
        return 2
    s = DT.status(st.model)
    if not s['verified'] and args.detection_download:
        last = [-1.0]

        def prog(f, t=''):
            if f - last[0] >= 0.01 or f >= 1.0:
                last[0] = f
                print(f'\r  model {f * 100:5.1f} % {t:<40}', end='', file=sys.stderr)
        try:
            DT.download(st.model, progress=prog)
        except (OSError, ValueError) as e:
            print(f'\ndetection: the download failed: {e}', file=sys.stderr)
            return 8
        print(file=sys.stderr)
        s = DT.status(st.model)
    if not s['verified']:
        print(f'detection: {s["text"]} (--detection-download fetches it)', file=sys.stderr)
        return 8
    last = [-1.0]

    def progress(f, t=''):
        if f - last[0] >= 0.005 or f >= 1.0:
            last[0] = f
            print(f'\r  detection {f * 100:5.1f} % {str(t)[:50]:<50}', end='', file=sys.stderr)
    try:
        res = DE.run(project, settings=st, progress=progress)
    except FileNotFoundError as e:
        print(f'\ndetection: {e}', file=sys.stderr)
        return 8
    except ValueError as e:                     # no ground truth in a folder, no class chosen
        print(f'\ndetection: {e}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    print(file=sys.stderr)
    for pth in _stamped(DE.export(res, project, args.detection_quality), '--detection-quality',
                        args.detection_quality):
        if not pth.endswith(('.jpg',)) and '/detections/' not in pth.replace(os.sep, '/'):
            print(pth)
    for r in DE.summary(res)['recordings']:
        print(f'detection: {r["recording"]}: ' + ', '.join(
            f'{c["class"]} recall {c["recall"]:.2f}' for c in r['classes'] if c['recall'] is not None),
              file=sys.stderr)
    return 0


CAMPAIGN_PHASES = {'all': ('drive', 'evaluate', 'analyse'), 'drive': ('drive',), 'evaluate': ('evaluate', 'analyse'),
                   'analyse': ('analyse',)}


def _campaign(project, args) -> int:
    """--campaign OUT_DIR: a simulation campaign (core.simcampaign): the project's (Simulate ▸ Simulation campaigns) or
    --campaign-template's, its drives in the campaign's own folder when it names one, else OUT_DIR/drives (a run again
    resumes: drives and checks already done are reused); --campaign-phase drive|evaluate|analyse runs part of it. 2
    when there is nothing to drive, 7 when no CARLA server answers, CARLA's Python is missing or the server stops, 8
    when the detection check needs a detector model that is missing, 9 when a drive failed or is not done (run again
    to resume)."""
    from .core import simcampaign as SC
    out = os.path.abspath(args.campaign)
    phases = CAMPAIGN_PHASES[args.campaign_phase or 'all']
    try:
        st = SC.template(args.campaign_template, project) if args.campaign_template else SC.settings_of(project)
    except (KeyError, ValueError) as e:
        print(f'campaign: {e}', file=sys.stderr)
        return 2
    if not st.out_dir:
        st = SC.CampaignSettings.from_dict(dict(st.to_dict(), out_dir=os.path.join(out, 'drives')))
    pl = SC.plan(project, st)
    errors = [m for m in pl.problems if 'only the first' not in m]
    for m in pl.problems:
        print(f'campaign: {m}', file=sys.stderr)
    if errors or not any(d['role'] == 'drive' for d in pl.drives):
        print('campaign: nothing to drive as designed' if not errors else
              'campaign: the design names what the variant does not have', file=sys.stderr)
        return 2
    for uid in dict.fromkeys(d['variant_uid'] for d in pl.drives):     # as --carla-run: a rig to drive (2)
        var = project.variant_by_uid(uid)
        if var is not None and not any(k in ('camera', 'lidar', 'radar') for k in SC.sensor_kinds(var).values()):
            print(f'campaign: nothing to simulate: {var.name} has no visible camera, lidar or radar', file=sys.stderr)
            return 2
    if 'evaluate' in phases and 'detection' in st.evaluators:
        from .core import detection as DT
        from .core import detection_eval as DE
        model = DE.DetectionSettings.from_dict(dict(DE.settings_of(project).to_dict(), **(st.detection or {}))).model
        s = DT.status(model)
        if not s['verified']:
            print(f'campaign: the detection check needs the detector: {s["text"]} (batch --detection-quality with '
                  '--detection-download, or Simulate ▸ Detection quality ▸ Download)', file=sys.stderr)
            return 8
    est = SC.estimate(project, st, pl, SC.campaign_dir(project, st))
    print(f'campaign: {st.name}, {len(pl.drives)} drives ({", ".join(phases)}) · {est.get("text", "")}',
          file=sys.stderr)
    last = [-1.0]

    def progress(f, t=''):
        if f - last[0] >= 0.002 or f >= 1.0:
            last[0] = f
            print(f'\r  campaign {f * 100:5.1f} % {str(t)[:60]:<60}', end='', file=sys.stderr)
    py = _carla_python(args) if 'drive' in phases else None
    try:
        res = SC.run(project, None, st, progress=progress, python=py or None, phases=phases)
    except RuntimeError as e:
        print(f'\ncampaign: {e}', file=sys.stderr)
        return 7
    except KeyboardInterrupt:               # the bridge got the same Ctrl+C: it tidies CARLA up; the drives done stay
        print(file=sys.stderr)
        return 130
    print(file=sys.stderr)
    if res is None:
        return 130
    if 'analyse' in phases:
        for pth in _stamped(SC.export(res, project, out), '--campaign', out):
            print(pth)
    s = SC.summary(res)
    print(f'campaign: {s["driven"]} of {s["drives"]} drives done, {s["failed"]} failed', file=sys.stderr)
    for h in s['headline']:
        print(f'  {h}', file=sys.stderr)
    for n in s['notes']:
        print(f'  note: {n}', file=sys.stderr)
    return 0 if res.complete else 9


def _critical_carla(project, args) -> int:
    """--critical-carla OUT_DIR: the critical targets stood in CARLA and compared with the study
    (core.critical_carla), its drives in OUT_DIR/drives (reused when the rig is the same); --critical-carla-drives DIR
    compares drives recorded before, without CARLA. 0 when every compared camera view agrees, 3 when some disagree
    (each printed with why), 2 when there is nothing to compare, 7 when no CARLA server answers or a drive fails."""
    from .core import critical_carla as CC
    out = os.path.abspath(args.critical_carla)
    last = [-1.0]

    def progress(f, t=''):
        if f - last[0] >= 0.005 or f >= 1.0:
            last[0] = f
            print(f'\r  critical-carla {f * 100:5.1f} % {str(t)[:50]:<50}', end='', file=sys.stderr)
    try:
        if args.critical_carla_drives:
            d = os.path.abspath(args.critical_carla_drives)
            drives = [d] if CC.is_drive(d) else CC.drives_in(d)
            if not drives:
                print(f'critical-carla: no drive in {d} (a folder with run.json and ground_truth/index.json)',
                      file=sys.stderr)
                return 2
            res = CC.analyse(project, drives, progress=progress)
        else:
            res = CC.run(project, out_dir=os.path.join(out, 'drives'), python=_carla_python(args) or None,
                         progress=progress)
    except ValueError as e:
        print(f'\ncritical-carla: {e}', file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f'\ncritical-carla: {e}', file=sys.stderr)
        return 7
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    print(file=sys.stderr)
    if res is None:
        return 130
    CC.make_crops(res)
    for pth in _stamped(CC.export(res, project, out), '--critical-carla', out):
        if not pth.endswith('.jpg'):
            print(pth)
    s = CC.summary(res)
    print(f'critical-carla: {s["camera_views_compared"]} camera views compared in {s["drives"]} drives, agreement '
          f'{s["agreement_pct"]} %', file=sys.stderr)
    for x in s['disagreements']:
        print(f'critical-carla: {x["target"]} in {x["camera"]} ({x["drive"]}): {x["why"]}', file=sys.stderr)
    m = res.metrics
    return 0 if m['agree'] == m['pairs'] else 3


def _live_faults(specs, tags) -> list:
    """--live-fault AT_S:JSON (repeatable) as [(at_s, fault)], each checked as the live server checks it."""
    from .sim import live as LV
    out = []
    for s in specs or []:
        at, sep, j = str(s).partition(':')
        try:
            t = float(at)
            if not sep or not math.isfinite(t) or t < 0:
                raise ValueError('a time in seconds first')
            f = LV.parse_fault(json.loads(j), tags)
        except (ValueError, LV.LiveError) as e:
            raise ValueError(f'--live-fault {s!r}: {e} (AT_S:JSON, e.g. 2:{{"tag": "F", "kind": "freeze"}})') from None
        out.append((t, f))
    return out


def _carla_live(project, args) -> int:
    """--carla-live SECONDS [OUT_DIR]: the planned cameras driven live in the CARLA server on the project's port
    (core.carla_live.run_session), rig health watching their streams for SECONDS while --live-fault injects faults on
    time; rig_health.json, live.json and the live rig into OUT_DIR (default: a new folder in the working folder). 0
    when every camera is ok or a warning, 3 when one is a fault, 2 when the options do not fit the rig, 7 when no
    CARLA server answers, CARLA's Python is missing or the live server fails."""
    import datetime as _dt
    from . import workdir
    from .core import carla_live as CL
    from .core import simrig as SR
    spec = args.carla_live
    try:
        seconds = float(spec[0])
    except ValueError:
        raise SystemExit(f'--carla-live needs the seconds to watch first, not {spec[0]!r}.')
    if len(spec) > 2 or not math.isfinite(seconds) or seconds <= 0:
        raise SystemExit('--carla-live takes SECONDS (> 0) and at most one OUT_DIR.')
    vis = [c.tag for c in project.variant.cameras if c.visible]
    cams = [t.strip() for t in (args.live_cameras or '').split(',') if t.strip()] or vis
    unknown = [t for t in cams if t not in vis]
    if unknown:
        print(f'carla live: no visible camera {", ".join(unknown)} (cameras: {", ".join(vis) or "none"})',
              file=sys.stderr)
        return 2
    try:
        faults = _live_faults(args.live_fault, cams)
    except ValueError as e:
        print(f'carla live: {e}', file=sys.stderr)
        return 2
    scale = min(max(float(args.live_scale if args.live_scale is not None else 0.25), SR.LIMITS['image_scale'][0]),
                1.0)
    if len(spec) > 1:
        out = os.path.abspath(spec[1])
    else:
        try:
            from PyQt6.QtCore import QSettings
            base = workdir.get(QSettings('Vantage', 'Vantage'))
        except Exception:                   # noqa: BLE001 — no settings: the default working folder
            base = workdir.default()
        stamp = _dt.datetime.now().strftime('%Y%m%d-%H%M%S')
        out = workdir.project_dir(project, base, 'carla', f'live-{workdir.slug(project.variant.name)}-{stamp}')
    py = _carla_python(args)
    if not py or not os.path.isfile(py):
        print('carla live: no Python for CARLA\'s client: give --carla-python', file=sys.stderr)
        return 7
    st = SR.settings_of(project)
    print(f'carla live: {", ".join(cams)} at {scale * 100:g} % for {seconds:g} s on port {st.port} → {out}',
          file=sys.stderr)
    last = [-1.0]

    def progress(f, t=''):
        if f - last[0] >= 0.01 or f >= 1.0:
            last[0] = f
            print(f'\r  carla live {f * 100:5.1f} % {str(t)[:40]:<40}', end='', file=sys.stderr)
    try:
        res = CL.run_session(project, seconds, py, out, settings=st, cameras=cams, scale=scale, faults=faults,
                             progress=progress)
    except ValueError as e:                 # no camera left to stream
        print(f'\ncarla live: {e}', file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f'\ncarla live: {e}', file=sys.stderr)
        return 7
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    print(file=sys.stderr)
    _stamped([os.path.join(out, 'rig_health.json')], '--carla-live', out)
    print(os.path.join(out, 'rig_health.json'))
    if res['status'] != 'ok':
        print(f'carla live: {res["error"]} (see {os.path.join(out, "live.log")})', file=sys.stderr)
        return 7
    for f in res['faults']:
        print(f'  fault at {f.get("at_s")} s: {f.get("tag")} {f.get("kind")}', file=sys.stderr)
    cams_h = res['rig_health']['cameras']
    for k, c in cams_h.items():
        print(f'  {k:<4} {c["status"]:<8} ' + ('; '.join(c['reasons']) or f'{c.get("fps", 0):.1f} fps')
              + (f' · drift {c["drift_px"]:.0f} px against CARLA\'s car' if c.get('drift_px') is not None and
                 c.get('drift_against') == 'carla_body' else ''), file=sys.stderr)
    return 3 if any(c['status'] == 'fault' for c in cams_h.values()) else 0
