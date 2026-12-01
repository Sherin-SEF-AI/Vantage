"""Headless batch mode: analyse, export, run load cases and check an installation from the command line.

    vantage project.vantage --analyse report.json
    vantage project.vantage --export out/ --formats extrinsics_json,opencv_yaml,bev_lut
    vantage project.vantage --install-check captures/ --as-built built.vantage
    vantage project.vantage --calibrate-lens views/ --camera F --board 9x6 --square 60 --save out.vantage
    vantage project.vantage --import-calib camchain.yaml F.yaml --save out.vantage
    vantage --sample --load-cases -
    vantage project.vantage --suspension-data corners.csv --suspension cases.json
    vantage project.vantage --blind-volume volume.json
    vantage project.vantage --perception-range ranges.json --variant 2
    vantage project.vantage --rig-health 10 health.json
    vantage project.vantage --sensor-coverage coverage.json
    vantage project.vantage --housings housings.json
    vantage project.vantage --sync-plan sync.json --units mm
    vantage project.vantage --clock-tree clock.json
    vantage project.vantage --recording-budget budget.json
    vantage project.vantage --power-budget power.json
    vantage project.vantage --gnss gnss.json
    vantage project.vantage --exposure exposure.json
    vantage project.vantage --isp metering/
    vantage project.vantage --brackets out/
    vantage project.vantage --dataset out/
    vantage project.vantage --drive-log drive.mcap report/
    vantage project.vantage --as-built-check drive/ report/
    vantage project.vantage --online-calib drive.mcap online/
    vantage project.vantage --check review/
    vantage project.vantage --lidar-calib out/ --lidar-calib-pair F L1 --lidar-calib-folder boards/
    vantage project.vantage --fleet-import V3 install_report.json --fleet fleet/ --save project.vantage
    vantage project.vantage --terrain road.json
    vantage project.vantage --thermo-vib drift/
    vantage project.vantage --harness harness.json
    vantage project.vantage --observability observability/ --verify 30
    vantage project.vantage --calib-coach coach/
    vantage project.vantage --critical-targets envelopes/
    vantage project.vantage --materials materials.json
    vantage project.vantage --weather weather.json
    vantage project.vantage --refine-rig refined.json --refine-from 2
    vantage project.vantage --perception-range night.json --condition night
    vantage --watch project.vantage --on-change "make perception-test"
    vantage project.vantage --ci-templates ci/
    vantage project.vantage --reproduce ranges.json check.json --tolerance 1e-9 'blind_m2=0.005' '*_pct=0.1%'
    vantage project.vantage --experiment experiment_spec.json experiment/
    vantage --validate report/ --validate-quick
    vantage project.vantage --carla-rig carla/
    vantage project.vantage --carla-run drive/ --carla-python ~/carla/venv/bin/python
    vantage project.vantage --carla-run drive/ --carla-scenario cut_in --carla-faults faults.json --carla-ground-truth all
    vantage project.vantage --carla-run drive/ --carla-traffic sumo --sumo-net generate
    vantage --ground-truth-summary drive/ gt.json
    vantage project.vantage --carla-live 20 live/ --live-cameras F,R --live-fault '5:{"tag": "F", "deg": [0, 1, 0]}'
    vantage project.vantage --detection-quality detection/ --detection-recording drive/ --detection-download
    vantage project.vantage --campaign campaign/ --campaign-template fault_detectability
    vantage project.vantage --critical-carla critical/
    vantage project.vantage --log-replay drive/ replay/ --replay-variant 2
    vantage project.vantage --run-plan P3F9A21C plan-run/
    vantage project.vantage --rig-perception perception/ --perception-recording drive-a/:A --perception-recording drive-b/:B
    vantage project.vantage --redrive drive/ redrive/ --redrive-variant 2 --reshoot
    vantage project.vantage --read-requirements extraction.json odd.pdf --design design/ --save designed.vantage
    vantage project.vantage --perf-model model/ --perf-save
    vantage project.vantage --suggest-simulations 4
    vantage project.vantage --foundation-range foundation/ --foundation-recording drive/ --foundation-models yolox_s
    vantage project.vantage --robust-perception robust/ --robust-recording drive/ --robust-min-recall 0.8
    vantage project.vantage --risk-coverage risk.json --risk-weight fatal --risk-min pedestrian=85
    vantage project.vantage --fleet-twin-online V3 online.json --fleet-twin twin/ --as-of 2026-11-01

Every JSON object a batch run writes (and every JSON the exporters write) carries a "provenance" block
(core.provenance): the version and code, the libraries, the project's and variant's content hashes, the study's
settings and seeds, this command with every path reduced to its file name, the inputs' hashes, the time and the
result's own hash. --reproduce runs again what wrote a result (the same project given again, its command and settings)
and reports per number whether it reproduces, exactly or within --tolerance, and why not.

The exit code is 0 when everything is fine, 2 when an analysis or export finds critical issues in the plan (or the
recording budget finds the recorder or a sensor link cannot keep up, or the power budget finds the DC-DC converter or a
fuse over its rating, the GNSS study finds an antenna with no sky, a camera cannot take a printed bracket as planned,
a suspension load case lifts a wheel or exceeds the gross vehicle mass, a camera sits inside a housing, no camera
resolves a critical target, a radar looks into metal over half its field, on the road the body or a sensor would
touch it or no camera resolves a speed bump or kerb, or a routed cable is longer than its link allows, no module cable
reaches or a GNSS cable has no RF margin, or with calibration targets planned a camera sees no board whole, or a stitch
seam keeps an exposure step over twice the limit after gain balancing, or no hand-held board pose fits the calibration
coach's camera, or --refine-rig has no vehicle body or visible camera to refine, or a camera's or sensor's mount
resonates in the body or wheel-hop band or drifts in full sun beyond the calibration tolerance),
3 when an installation check finds a camera that has to be re-mounted (or could not be solved), the rig health check
finds a camera faulty (or without a stream), the fleet has a sensor to re-mount in its latest record or a drive log
shows a fault or a lidar has to be re-mounted (or its pose is not determined by the board poses) or the as-built check
finds the plan's coverage does not hold, or the online self-calibration finds a camera knocked beyond the tolerance,
or the clock tree study finds lidar points landing further off than its limit
in 95 % of frames or a grandmaster that cannot hold UTC within the time budget, and 4 when a lens calibration fails,
an imported calibration matches no camera, a fleet record, a drive log, an as-built check's recording, a suspension
data file or a lidar calibration's captures cannot be read or the sample dataset cannot be written, or any output
cannot be written or input read (a path that is a file, no permission, a full disk: one line, no traceback) (or the
calibration coach has no visible camera or, in lidar mode, no camera–lidar pair, or --refine-from names no variant,
or the online self-calibration's drive cannot be read or no camera has a topic in it),
and 5 when, with --check, a must requirement fails or cannot be evaluated.
With --watch the exit code is the last run's: the command's own when it ran, else 5 when the requirements check fails,
4 when the project could not be read or a format not written, 130 when stopped during the command.
With --reproduce: 0 when the result reproduces (exactly or within the tolerances), 6 when it does not, 4 when it
cannot be tried (no provenance, the project or an input file not found, a live measurement). With --validate: 6 when a
check of the models against its reference fails. With --experiment: 4 when the spec cannot be read or does not fit the
project. With --carla-rig or --carla-run: 2 when the variant has nothing to simulate or a --carla-* option does not
fit it (an unknown scenario parameter, a fault on a sensor the rig lacks, an actor without a pose) or, with --carla-run,
its cameras would render more than the bridge's 200 Mpx a frame; with --carla-run,
--carla-live, --campaign or --critical-carla, 7 when no CARLA server answers, CARLA's client Python is missing or the
run fails, or SUMO traffic is asked for and SUMO is not in CARLA's Python. With --carla-live: 3 when rig health finds
a camera faulty. With --ground-truth-summary: 2 when the drive has no ground truth. With --detection-quality: 2 when there is nothing to evaluate (no recording, or one without ground
truth), 8 when the detector model is missing or does not verify (or its download failed). With --campaign: 2 when the
design has nothing to drive, names a sensor the variant lacks or drives a variant with nothing to simulate, 8
when its detection check needs the detector model and it is missing, 9 when a drive failed or is still to do (run
it again: what is done is reused). With
--critical-carla: 3 when a camera view disagrees with the study (each printed with why), 2 when there is nothing to
compare (no target can be stood in CARLA, no drive in --critical-carla-drives). With --log-replay: 3 when the
reconstruction does not validate (held-out PSNR under analysis.splat.min_psnr_db), 4 when the drive cannot be read. With --run-plan: 10 when the project
holds no approved, intact plan of that ID or a step no longer validates (approve it again in the app), else the first
failing step's own code (a step reporting findings, 3, 5 or 6, lets the plan go on; any other stops it). With
--rig-perception: 4 when there is no recording or one cannot be read, 8 when the 2D detector model is missing, 9 when
the external detector is not set up or not approved on this computer. With --perception-scene-set: 2 when the set does
not fit the variants, 7 when no CARLA server answers, 9 when a drive failed. With --redrive: 3 when the proposed rig's
verdict is re-collect, 4 when the drive cannot be read (or PyTorch is missing). With --design: 5 when no option meets
every must requirement and constraint, 2 when there is no accepted requirement; --read-requirements: 4 when a document
cannot be read, 2 when there is nothing to read. With --perf-model: 3 when there are too few perception records to
train, 4 when the store cannot be read; --perf-records-import: 4 when the file cannot be read; --perf-records-export: 2
when the store has no record; --suggest-simulations: 3 when there is no trained model. With --foundation-range: 2 when
there is nothing to evaluate (or the sweep, which drives CARLA), 4 when PyTorch or transformers are missing, 8 when a
model is missing. With --robust-perception: 3 when the 5th percentile of the pedestrian or vehicle rig recall is below
--robust-min-recall, 2 when there is no recording, 8 when the detector model is missing. With --risk-coverage: 3 when a
class is below its --risk-min. With --fleet-twin: 3 when a sensor is due or beyond its limit (or knocked beyond it), 4
when it cannot run; --fleet-twin-online: 4 when a file cannot be read or the vehicle is not in the fleet. Ctrl+C during
a CARLA run returns 130 after CARLA was tidied up.
"""
from __future__ import annotations

import contextlib
import io
import json
import math  # noqa: F401  (not used here since the round 18 split; kept as part of the old face)
import os
import re  # noqa: F401  (not used here since the round 18 split; kept as part of the old face)
import sys
import time

import numpy as np  # noqa: F401  (as math and re above)

# Round 18 split this module by what changes together. It stays the public face of batch mode: every name that lived
# here is still importable from here, and app.py, the MCP server and the tests keep using `batch.<name>`. Lowest first
# (each part imports only from the ones above it): what every runner uses, the first options' documents, the CARLA
# options, round 14's studies, the command line itself, and what --reproduce needs. Here remain the dispatchers: run,
# _run, _run_plan and reproduce.
from .batch_common import (  # noqa: F401
    _out, _with_provenance, _stamped, _stamp_file, _jsonable, _r, load_project, pick_variant, _pick_variant,
    _progress_line,
)
from .batch_basic import (  # noqa: F401
    analysis_doc, load_cases_doc, blind_volume_doc, perception_range_doc, read_picks, install_check, calibrate_lens,
    import_calibrations, as_built_variant, _experiment, _validate, rig_health_doc,
)
from .batch_carla import (  # noqa: F401
    _carla_rig, _carla_python, _carla_run, _json_arg, carla_settings, ground_truth_doc, _ground_truth_summary,
    _detection, CAMPAIGN_PHASES, _campaign, _critical_carla, _live_faults, _carla_live,
)
from .batch14 import (  # noqa: F401
    ROUND14_OPTIONS, add_round14_arguments, _round14, _split_recording, _rig_perception, _perception_scene_set,
    _redrive, _design, _read_requirements, _perf_model, _perf_records_import, _perf_records_export,
    _suggest_simulations, _foundation_range, _robust_perception, _risk_coverage, _fleet_vehicle, _fleet_twin_online,
    _fleet_twin_settings, _fleet_twin, _fleet_twin_watch,
)
from .batch_args import parser, _GOES_WITH, _given, _modifiers, _numbers, add_arguments, wanted  # noqa: F401
from .batch_reproduce import (  # noqa: F401
    _PRODUCERS, _NEVER, _IN_OUT, _CannotReproduce, _find, _is_json, _reproduction, _doc_in,
)
from .batch18 import ROUND18_OPTIONS, goes_with as _goes_with18    # noqa: F401  (round 18's options: batch18.py)
from .batch17 import ROUND17_OPTIONS                           # noqa: F401  (round 17's options: batch17.py)


def run(args) -> int:
    """A batch run, recorded for the provenance blocks of what it writes (core.provenance); --reproduce checks one."""
    from .core import provenance as PV
    PV.begin_batch(args, parser())
    try:
        return reproduce(args) if getattr(args, 'reproduce', None) else _run(args)
    except OSError as e:
        # a file or folder that cannot be written or read where the option does not say so itself (an output path
        # that is a file, a folder without permission, a full disk): one line and 4 (an input not read or an output
        # not written), never a traceback
        where = ' → '.join(str(x) for x in (e.filename, e.filename2) if x)
        print(f'vantage: {e.strerror or e}' + (f': {where}' if where else ''), file=sys.stderr)
        return 4
    finally:
        PV.end_batch()


def _run(args) -> int:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from .ui.theme import load_fonts
    load_fonts()
    _numbers(args)                  # nan, inf or a negative trial count: said before anything runs
    if args.watch:
        from .core import automation as AU
        return AU.watch_cli(args)
    if args.on_change:
        raise SystemExit('--on-change runs with --watch PROJECT.vantage.')
    if args.verify and args.observability is None:
        raise SystemExit('--verify checks the predictions of --observability.')
    if (args.validate_models or args.validate_quick) and args.validate is None:
        raise SystemExit('--validate-models and --validate-quick go with --validate.')
    if args.carla_python and not (args.carla_run or args.carla_live or args.campaign or args.critical_carla or
                                  args.perception_scene_set):
        raise SystemExit('--carla-python goes with --carla-run, --carla-live, --campaign, --critical-carla or '
                         '--perception-scene-set.')
    _modifiers(args)
    if args.ground_truth_summary and not (args.path or args.sample or args.template):
        return _ground_truth_summary(args)              # a drive's folder: no project needed
    if args.validate is not None and not (args.path or args.sample or args.template):
        return _validate(args, None)                    # no project: the checks build their own references
    if getattr(args, 'assistant_ledger', None) and not (args.path or args.sample or args.template):
        from .assistant import ledger as _ledger        # the cost ledger is the user's, not a project's
        return _ledger.batch(None, None, args, {'out': _out})
    if (getattr(args, 'jetson_script', None) or getattr(args, 'jetson_report', None)) and \
            not (args.path or args.sample or args.template):
        from .core import jetson_check as _jc           # the Jetson's own report: a project only adds the port map
        return _jc.batch(None, None, args, {'out': _out})
    from .core import exporters as ex
    from .core.analysis import Engine
    from .core.install import InstallSettings
    project = load_project(args)
    from .core import provenance as PV
    PV.note_project(project)            # its content hash as given, before this command changes it
    pick_variant(project, args.variant)
    if args.condition:                  # the weather the perception range, the sample dataset and --weather use
        project.analysis.weather = dict(project.analysis.weather or {}, condition=args.condition)
    code = 0
    cal_docs = []
    if args.import_calib:
        cdoc, ok = import_calibrations(project, args.import_calib)
        cal_docs.append(('import', cdoc))
        code = code if ok else 4
    if args.calibrate_lens:
        cdoc, ok = calibrate_lens(project, args)
        cal_docs.append(('calibration', cdoc))
        code = code if ok else 4
    if args.suspension_data:
        from .core import suspension as SU
        try:
            sst, what, warns = SU.load_file(args.suspension_data, SU.settings_for(project))
        except (OSError, ValueError) as e:
            print(f'suspension data: {e}', file=sys.stderr)
            code = max(code, 4)
        else:
            project.analysis.suspension = sst.to_dict()
            print(f'read the {what} from {os.path.basename(args.suspension_data)}', file=sys.stderr)
            for w in warns:
                print(f'  note: {w}', file=sys.stderr)
    if cal_docs:
        doc_ = cal_docs[0][1] if len(cal_docs) == 1 else {'schema': 'vantage.batch_calibration/1', **dict(cal_docs)}
        _out(doc_, '-' if not args.report or args.install_check else args.report)
    eng = Engine()
    t0 = time.time()
    res = eng.analyse(project)
    print(f'analysed {project.variant.name}: {len(project.variant.cameras)} cameras in {time.time() - t0:.1f} s',
          file=sys.stderr)
    doc, issues = analysis_doc(project, res, eng)
    if any(i.severity == 'critical' for i in issues) and (args.analyse is not None or args.export):
        code = max(code, 2)
    if args.analyse is not None:
        _out(doc, args.analyse)
    if args.load_cases is not None:
        _out(load_cases_doc(project, eng), args.load_cases)
    if args.housings is not None:
        from .core import housings as HS
        hres = HS.run(project, eng)
        _out(HS.to_doc(hres, project), args.housings)
        for iv in hres.cameras:
            print(f'  {iv.tag:<4} {HS.in_view_text(iv)[0]}', file=sys.stderr)
        if any(iv.inside for iv in hres.cameras):
            code = max(code, 2)
    if args.suspension is not None:
        from .core import suspension as SU
        sr = SU.run(project, eng, cell=max(project.analysis.cell_m, 0.05))
        _out(SU.to_doc(sr, project), args.suspension)
        for f in sr.findings:
            if f['severity'] not in ('good', 'note'):
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['kind'] in ('lift', 'gross') for f in sr.findings):
            code = max(code, 2)
    if args.blind_volume is not None:
        _out(blind_volume_doc(project, eng, res), args.blind_volume)
    if args.perception_range is not None:
        _out(perception_range_doc(project, eng, res), args.perception_range)
    if args.sensor_coverage is not None:
        from .core import sensor_coverage as SC
        ctx = ex._context(project, None, ex.ExportOptions(frame=args.frame, units=args.units, angles=args.angles,
                                                          engine=eng))
        cres = SC.run(project, eng)
        _out(ex.sensor_coverage_doc(ctx, cres), args.sensor_coverage)
        m = cres.metrics
        print(f'  sector checks: ' + ', '.join(f'{m[v]} {v}' for v in SC.VERDICTS), file=sys.stderr)
        for L_ in cres.lidars:
            print(f'  {L_.tag}: {100 * L_.blocked:.0f} % of its points land on the vehicle', file=sys.stderr)
    if args.sync_plan is not None:
        from .core import timing as TM
        ctx = ex._context(project, None, ex.ExportOptions(frame=args.frame, units=args.units, angles=args.angles))
        sdoc = ex.sync_plan_doc(ctx)
        _out(sdoc, args.sync_plan)
        s = TM.summary(TM.plan(project))
        if s.get('no_sweep_plan'):
            print(f'  no sweep plan: {s["no_sweep_plan"]}', file=sys.stderr)
        else:
            print(f'  worst misalignment {s["worst_misalignment_ms"]} ms ({s["worst_travel_cm"]} cm at '
                  f'{s["speed_kmh"]:g} km/h); suggested lines: {s["suggested_worst_misalignment_ms"]} ms', file=sys.stderr)
    if args.clock_tree is not None:
        from .core import clock_tree as CT
        ct = CT.run(project)
        dest = args.clock_tree
        if dest not in ('', '-') and not dest.lower().endswith('.json'):
            for pth in _stamped(CT.export(ct, project, dest), '--clock-tree', dest):
                print(f'wrote {pth}', file=sys.stderr)
        else:
            _out(CT.to_doc(ct, project), dest)
        for f in ct.findings:
            if f['severity'] not in ('good', 'note'):
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['kind'] in ('projection', 'holdover') and f['severity'] in ('serious', 'critical')
               for f in ct.findings):
            code = max(code, 3)
    if args.recording_budget is not None:
        from .core import recording as RB
        rb = RB.budget(project)
        _out(RB.to_doc(rb, project), args.recording_budget)
        for f in rb.findings:
            print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['severity'] == 'critical' for f in rb.findings):
            code = max(code, 2)
    if args.power_budget is not None:
        from .core import power as PW
        pb = PW.run(project)
        _out(PW.to_doc(pb, project), args.power_budget)
        for f in pb.findings:
            if f['severity'] != 'good':
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['severity'] == 'critical' for f in pb.findings):
            code = max(code, 2)
    if args.exposure is not None:
        from .core import exposure as XP
        xres = XP.run(project, eng)
        _out(XP.to_doc(xres, project), args.exposure)
        if args.exposure not in ('', '-'):
            png_path = os.path.splitext(args.exposure)[0] + '.png'
            with open(png_path, 'wb') as fh:
                fh.write(XP.png(xres))
            print(f'wrote {png_path}', file=sys.stderr)
        for f in xres.findings:
            if f['severity'] != 'good':
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    if args.isp is not None:
        from .core import isp_photometrics as ISP
        ires = ISP.run(project, eng)
        for pth in _stamped(ISP.export(ires, project, args.isp), '--isp', args.isp):
            print(f'wrote {pth}', file=sys.stderr)
        for f in ires.findings:
            if f['severity'] not in ('good', 'note'):
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['severity'] == 'critical' for f in ires.findings):
            code = max(code, 2)
    if args.gnss is not None:
        from .core import gnss as GN
        gr = GN.run(project, eng)
        _out(GN.to_doc(gr, project), args.gnss)
        for f in gr.findings:
            if f['severity'] not in ('good', 'note'):
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['severity'] == 'critical' for f in gr.findings):
            code = max(code, 2)
    if args.calib_coach is not None:
        from .core import calib_coach as CCH
        try:
            cres = CCH.run(project, eng)
        except ValueError as e:                    # no visible camera, or (lidar mode) no camera–lidar pair
            print(f'  calibration coach: {e}', file=sys.stderr)
            code = max(code, 4)
        else:
            dest = args.calib_coach
            if dest not in ('', '-') and not dest.lower().endswith('.json'):
                os.makedirs(dest, exist_ok=True)
                paths = []
                for n, data in CCH.files(cres, project):
                    paths.append(os.path.join(dest, n))
                    with open(paths[-1], 'wb') as fh:
                        fh.write(data)
                for pth in _stamped(paths, '--calib-coach', dest):
                    print(f'wrote {pth}', file=sys.stderr)
            else:
                _out(CCH.to_doc(cres, project), dest)
            for f in cres.findings:
                if f['severity'] not in ('good', 'note'):
                    print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
            if any(f['severity'] in ('serious', 'critical') for f in cres.findings):
                code = max(code, 2)
    if args.observability is not None:
        from .core import observability as OB
        ores = OB.run(project, eng)
        if args.verify:
            OB.monte_carlo(ores, trials=args.verify)
        dest = args.observability
        if dest not in ('', '-') and not dest.lower().endswith('.json'):
            for pth in _stamped(OB.export(ores, project, dest), '--observability', dest):
                print(f'wrote {pth}', file=sys.stderr)
        else:
            _out(OB.to_doc(ores, project), dest)
        for c in ores.cameras:
            print(f'  {c["tag"]:<4} {c["verdict"]:<8} ' + (f'worst {c["worst_axis"]} {c["ratio"]:.2f}× the requirement'
                  if c['sigma'] else 'sees no board whole'), file=sys.stderr)
        if ores.mc is not None:
            print(f'  Monte Carlo: {"the predictions hold" if ores.mc["agree"] else "the spread differs"}',
                  file=sys.stderr)
        if project.targets and any(c['verdict'] == 'critical' for c in ores.cameras):
            code = max(code, 2)
    if args.harness is not None:
        from .core import harness as HN
        hn = HN.run(project, eng)
        _out(HN.to_doc(hn, project), args.harness)
        for f in hn.findings:
            if f['severity'] != 'good':
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['kind'] in ('limit', 'rf', 'option') and f['severity'] == 'serious' for f in hn.findings):
            code = max(code, 2)
    if args.terrain is not None:
        from .core import terrain as TR
        tr = TR.run(project, eng)
        _out(TR.to_doc(tr, project), args.terrain)
        for f in tr.findings:
            if f['severity'] not in ('good', 'note'):
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['kind'] in ('touch', 'device', 'unseen') and f['severity'] in ('serious', 'critical')
               for f in tr.findings):
            code = max(code, 2)
    if args.thermo_vib is not None:
        from .core import thermo_vib as TV
        tv = TV.run(project)
        dest = args.thermo_vib
        if dest not in ('', '-') and not dest.lower().endswith('.json'):
            for pth in _stamped(TV.export(tv, project, dest), '--thermo-vib', dest):
                print(f'wrote {pth}', file=sys.stderr)
        else:
            _out(TV.to_doc(tv, project), dest)
        for f in tv.findings:
            if f['severity'] not in ('good', 'note'):
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['kind'] in ('resonance', 'thermal_drift', 'rack_buckling') and f['severity'] in ('serious', 'critical')
               for f in tv.findings):
            code = max(code, 2)
    if args.critical_targets is not None:
        from .core import critical as CR
        cres = CR.run(project, eng)
        dest = args.critical_targets
        if dest not in ('', '-') and not dest.lower().endswith('.json'):
            for pth in _stamped(CR.export(cres, project, dest), '--critical-targets', dest):
                print(f'wrote {pth}', file=sys.stderr)
        else:
            _out(CR.to_doc(cres, project), dest)
        if not cres.targets:
            print('  no critical targets: place them in Analysis ▸ Critical targets', file=sys.stderr)
        for r in cres.targets:
            print(f'  {r.name:<40} ' + (f'resolved by {", ".join(r.met_by)}' if r.cameras_ok else 'NOT RESOLVED'),
                  file=sys.stderr)
        if any(not r.cameras_ok for r in cres.targets):
            code = max(code, 2)
    if args.materials is not None:
        from .core import materials as MT
        mres = MT.run(project, eng)
        _out(MT.to_doc(mres, project), args.materials)
        for r in MT.summary(mres)['radars']:
            loss = r['two_way_loss_db']
            print(f'  {r["tag"]:<4} {r["mount"]:<8} ' + (f'{r["looks_through"]}, ' if r['looks_through'] else '')
                  + (f'{loss:.1f} dB two-way, ' if loss is not None else '')
                  + 'range ' + ' / '.join('–' if x is None else f'{x:.0f}' for x in r['range_m'])
                  + f' m on a car, multipath risk {r["multipath_risk"]}', file=sys.stderr)
        for f in mres.findings:
            if f['severity'] != 'good':
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if any(f['severity'] == 'critical' for f in mres.findings):
            code = max(code, 2)
    if args.weather is not None:
        from .core import weather as WX
        wres = WX.run(project, eng)
        _out(WX.to_doc(wres, project), args.weather)
        for f in wres.findings:
            if f['severity'] not in ('good', 'note'):
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    if args.refine_rig is not None:
        from .core import diff_optim as DO
        rv = project.variant if not args.refine_from else next(
            (v for v in project.variants if args.refine_from in (v.name, v.uid)), None)
        if rv is not None and (getattr(project.vehicle.mesh, 'n_tris', 0) == 0
                               or not any(c.visible for c in rv.cameras)):
            doc, rc = {'error': f'nothing to refine in {rv.name}: it needs a vehicle body and a visible camera'}, 2
        else:
            doc, rc = DO.batch(project, eng, args.refine_from)
        if rc:
            print(f'error: {doc["error"]}', file=sys.stderr)
            code = max(code, rc)
        else:
            _out(doc, args.refine_rig)
            for f in doc['findings']:
                if f['severity'] != 'good':
                    print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    if args.export:
        if args.formats:
            ids = [f.strip() for f in args.formats.split(',') if f.strip()]
        else:
            ids = [f.id for f in ex.FORMATS if f.group != 'Images' and f.default]
            why = ex.jetson_unavailable(project)
            if why and 'jetson_json' in ids:           # not asked for by name: left out, with the reason
                ids.remove('jetson_json')
                print(f'jetson_json left out: {why}', file=sys.stderr)
        bad = [i for i in ids if i in ('viewport_png', 'bev_png', 'camera_views_png')]
        if bad:
            raise SystemExit(f'{", ".join(bad)} are rendered by the app window; export them from the app.')
        opts = ex.ExportOptions(out_dir=args.export, frame=args.frame, units=args.units, angles=args.angles,
                                issues=issues, engine=eng)
        try:
            paths = ex.export(ids, project, res, opts)
        except ValueError as e:
            raise SystemExit(str(e))
        for p in paths:
            print(p)
    if args.install_check:
        st = InstallSettings(pos_tol_mm=args.pos_tol, ang_tol_deg=args.ang_tol, min_boards=args.min_boards,
                             joint=not args.no_joint, board_sigma_mm=args.board_tol,
                             board_sigma_deg=max(0.2, args.board_tol / 20.0))
        idoc, results = install_check(project, eng, res, args.install_check, st, args.lut_out, balance=not args.no_balance,
                                      blend=args.blend, picks_file=args.install_picks)
        _out(idoc, args.report or '-')
        if any(r['status'] != 'good' and r['status'] != 'warning' for r in idoc['cameras']):
            code = max(code, 3)
        if args.as_built:
            v = as_built_variant(project, results)
            project.save(args.as_built)
            print(f'saved {args.as_built} with variant {v.name}', file=sys.stderr)
    if args.rig_health:
        hdoc = rig_health_doc(project, eng, args.rig_health)
        _out(hdoc, args.rig_health[1] if len(args.rig_health) > 1 else '-')
        if any(c['status'] in ('fault', 'off') for c in hdoc['cameras'].values()):
            code = max(code, 3)
    if args.brackets:
        from .core import brackets as BR
        bres = BR.run(project, eng)
        paths = _stamped(BR.export(bres, project, args.brackets), '--brackets', args.brackets)
        print(f'wrote {len(paths)} files to {os.path.join(args.brackets, "brackets")}', file=sys.stderr)
        for b in bres.brackets:
            print(f'  {b.tag:<4} {b.status:<9} {b.message}', file=sys.stderr)
        if any(b.status in ('standoff', 'floating', 'inside', 'face') or b.worst() in ('critical', 'serious')
               for b in bres.brackets):
            code = max(code, 2)
    if args.dataset is not None:
        from .core import dataset as DSET
        try:
            dres = DSET.generate(project, eng, None, args.dataset,
                                 lambda f, text='': print(f'\r  dataset {f * 100:5.1f} % {text:<28}', end='',
                                                          file=sys.stderr))
            print(file=sys.stderr)
            _stamped([os.path.join(dres.out_dir, 'dataset.json')], '--dataset', dres.out_dir)
            s = DSET.summary(dres)
            print(f'  dataset: {s["samples"]} samples, {s["annotations"]} annotations, {s["size_mb"]["total"]} MB '
                  f'in {s["seconds"]} s → {dres.out_dir}', file=sys.stderr)
            for n in dres.notes:
                print(f'  note: {n}', file=sys.stderr)
        except ValueError as e:
            print(f'  dataset: {e}', file=sys.stderr)
            code = max(code, 4)
    if args.drive_log is not None:
        from .core import drivelog as DLG
        dest = args.drive_log[1] if len(args.drive_log) > 1 else '-'
        try:
            lres = DLG.run(project, args.drive_log[0], engine=eng, variant=project.variant)
        except (OSError, ValueError) as e:
            print(f'drive log: {e}', file=sys.stderr)
            code = max(code, 4)
        else:
            if dest not in ('', '-') and not dest.lower().endswith('.json'):
                for pth in _stamped(DLG.export(lres, project, dest), '--drive-log', dest):
                    print(f'wrote {pth}', file=sys.stderr)
            else:
                _out(DLG.to_doc(lres, project), dest)
            for f in lres.findings:
                if f['severity'] != 'ok':
                    print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
            if any(f['severity'] == 'fault' for f in lres.findings):
                code = max(code, 3)
    if args.as_built_check is not None:
        from .core import asbuilt as ABL
        dest = args.as_built_check[1] if len(args.as_built_check) > 1 else '-'
        try:
            ares = ABL.run(project, eng, ABL.settings_of(project), project.variant, path=args.as_built_check[0])
        except (OSError, ValueError) as e:
            print(f'as-built check: {e}', file=sys.stderr)
            code = max(code, 4)
        else:
            if dest not in ('', '-') and not dest.lower().endswith('.json'):
                for pth in _stamped(ABL.export(ares, project, dest), '--as-built-check', dest):
                    print(f'wrote {pth}', file=sys.stderr)
            else:
                _out(ABL.to_doc(ares, project), dest)
            for f in ares.findings:
                if f['severity'] != 'good':
                    print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
            print(f'as-built check: {ABL.VERDICT_TEXT.get(ares.verdict, ares.verdict)}', file=sys.stderr)
            if args.save and ares.asbuilt is not None:
                project.variants.append(ares.asbuilt)
            if ares.verdict == 'does_not_hold':
                code = max(code, 3)
    if args.online_calib is not None:
        from .core import online_calib as OCB
        drive, dest = args.online_calib
        try:
            ores = OCB.run(project, eng, OCB.settings_of(project), project.variant, path=drive)
        except (OSError, ValueError) as e:
            print(f'online self-calibration: {e}', file=sys.stderr)
            code = max(code, 4)
        else:
            if ores is not None:
                for pth in _stamped(OCB.export(ores, project, dest), '--online-calib', dest):
                    print(f'wrote {pth}', file=sys.stderr)
                for f in ores.findings:
                    if f['severity'] != 'good':
                        print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
                code = max(code, OCB.exit_code(ores))
    if args.check is not None:
        from .core import requirements as RQ
        dest = None if args.check == '-' else args.check
        cdoc, ccode = RQ.check(project, eng, dest, variant=project.variant if args.variant else None)
        if dest is None:
            _out(cdoc, '-')
        elif not dest.lower().endswith('.json'):
            _stamped([os.path.join(dest, 'requirements.json')], '--check', dest)
            print(f'wrote {dest}/requirements.json, requirements.csv, review_pack.pdf', file=sys.stderr)
        else:
            _stamp_file(dest, '--check')
        for r in cdoc['requirements']:
            print(f'  {r["status"]:<13} {r["priority"]:<6} {r["id"]:<4} {r["text"]}'
                  + (f' ({r["reason"]})' if r['reason'] else ''), file=sys.stderr)
        c = cdoc['counts']
        print(f'requirements: {cdoc["verdict_text"]} · must {c["must"]["pass"]}/{c["must"]["total"]} · should '
              f'{c["should"]["pass"]}/{c["should"]["total"]}', file=sys.stderr)
        code = max(code, ccode)
    if args.lidar_calib:
        from .core import lidar_calib as LC
        st = LC.LidarCalibSettings.from_dict(project.analysis.lidar_calib)
        cam, lid = args.lidar_calib_pair or (st.camera, st.lidar)
        try:
            lres = (LC.calibrate_folder(project, cam, lid, args.lidar_calib_folder, st) if args.lidar_calib_folder
                    else LC.run(project, eng, LC.LidarCalibSettings.from_dict(dict(st.to_dict(), camera=cam,
                                                                                    lidar=lid))))
        except (ValueError, OSError) as e:
            print(f'lidar calibration: {e}', file=sys.stderr)
            code = max(code, 4)
        else:
            for pth in _stamped(LC.export(lres, project, args.lidar_calib), '--lidar-calib', args.lidar_calib):
                print(pth)
            s = LC.summary(lres)
            print(f'  {s.get("camera")} – {s.get("lidar")}: {lres.verdict}', file=sys.stderr)
            if lres.verdict in ('serious', 'unobservable', 'failed'):
                code = max(code, 3)
    if args.fleet_import:
        from .core import fleet as FL
        if len(args.fleet_import) < 2:
            raise SystemExit('--fleet-import needs a vehicle name and at least one file.')
        fdoc = FL.import_files(project, args.fleet_import[0], args.fleet_import[1:])
        _out(fdoc, '-')
        for e in fdoc['errors']:
            print(f'  could not read {e["file"]}: {e["error"]}', file=sys.stderr)
        if fdoc['errors'] or not fdoc['imported']:
            code = max(code, 4)
    if args.fleet is not None:
        from .core import fleet as FL
        fr = FL.run(project)
        if args.fleet == '-' or args.fleet.lower().endswith('.json'):
            _out(FL.to_doc(fr, project), args.fleet)
        else:
            for path in _stamped(FL.export(fr, project, args.fleet), '--fleet', args.fleet):
                print(path)
        for f in fr.findings:
            if f['severity'] != 'good':
                print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
        if fr.flagged('re-mount'):
            code = max(code, 3)
    if args.ci_templates:
        from .core import automation as AU
        try:
            for pth in AU.write_ci(project, args.ci_templates):
                print(pth)
        except ValueError as e:
            raise SystemExit(str(e))
    if args.experiment:
        code = max(code, _experiment(project, eng, args))
    if args.carla_rig:
        code = max(code, _carla_rig(project, args))
    if args.carla_run:
        code = max(code, _carla_run(project, args))
    if args.ground_truth_summary:
        code = max(code, _ground_truth_summary(args))
    if args.carla_live:
        code = max(code, _carla_live(project, args))
    if args.detection_quality:
        code = max(code, _detection(project, args))
    if args.critical_carla:
        code = max(code, _critical_carla(project, args))
    if args.log_replay is not None:
        from .core import splat_reproject as SP
        drive_dir, out_dir = args.log_replay
        st = SP.settings_of(project)
        st.drive = os.path.abspath(drive_dir)
        vb = None
        if args.replay_variant:                          # NAME, uid or 1-based index, as --variant reads it
            vb = next((v for i, v in enumerate(project.variants)
                       if args.replay_variant in (v.name, v.uid, str(i + 1))), None)
            if vb is None:
                raise SystemExit(f'No variant {args.replay_variant!r}. Variants: ' +
                                 ', '.join(v.name for v in project.variants))
        try:
            sres = SP.run(project, eng, st, variant=vb)
        except (ValueError, OSError) as e:
            print(f'log replay: {e}', file=sys.stderr)
            code = max(code, 4)
        else:
            for pth in _stamped(SP.export(sres, project, out_dir), '--log-replay', out_dir):
                print(f'wrote {pth}', file=sys.stderr)
            for f in sres.findings:
                if f['severity'] not in ('good', 'note'):
                    print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
            if any(f['kind'] == 'validation' and f['severity'] == 'serious' for f in sres.findings):
                code = max(code, 3)
    if any(getattr(args, k) not in (None, False) for k in ROUND14_OPTIONS):
        code = max(code, _round14(project, eng, args))
    from .batch17 import run_round17
    if any(getattr(args, k, None) not in (None, False) for k in ROUND17_OPTIONS):
        code = max(code, run_round17(project, eng, args, {'out': _out, 'stamped': _stamped,
                                                           'progress': _progress_line}))
    from .batch18 import run_round18
    if any(_given(getattr(args, k, None)) for k in ROUND18_OPTIONS):
        code = max(code, run_round18(project, eng, args, {'out': _out, 'stamped': _stamped,
                                                           'progress': _progress_line}))
    if args.campaign:
        code = max(code, _campaign(project, args))
    if args.run_plan:
        code = max(code, _run_plan(project, eng, res, issues, args))
    if args.validate is not None:
        code = max(code, _validate(args, project, eng))
    if args.save:
        project.save(args.save)
        print(f'saved {args.save}', file=sys.stderr)
    return code


RUN_PLAN_FINDINGS = (3, 5, 6)           # a step's exit code that reports findings: the plan goes on to the next step


def _run_plan(project, eng, res, issues, args) -> int:
    """--run-plan ID [OUT_DIR]: run a Copilot plan the user approved in the app, from the approval record in the
    project (analysis.copilot): each step's stored settings written into the project and run through the batch
    option that runs that kind (--carla-run, --campaign, --detection-quality, --critical-carla, --carla-live,
    --experiment, --dataset, a study, --export), into OUT_DIR/step-<n>-<kind>; no model is asked. ID is the plan's id,
    with :VERSION for an earlier version (default: the newest approved one). Exit 10 when there is no approved, intact
    record of it or a step no longer validates (approve it again in the app); else the first failing step's own exit
    code: a step that reports findings (3, 5, 6) lets the plan go on, any other stops it; 0 when every step ran."""
    import argparse
    import copy as _copy
    from . import workdir
    from .assistant import copilot as CP
    from .core import provenance as PV
    spec = args.run_plan
    pid, _, ver = str(spec[0]).partition(':')
    try:
        version = int(ver) if ver else None
    except ValueError:
        raise SystemExit(f'--run-plan takes ID or ID:VERSION, not {spec[0]!r}.')
    if len(spec) > 2:
        raise SystemExit('--run-plan takes the plan\'s ID and at most one OUT_DIR.')
    rec = CP.find(project, pid, version)
    if rec is None:
        known = ', '.join(f'{r.get("id")} v{r.get("version")}' for r in CP.records(project)[-6:]) or 'none'
        print(f'run plan: no approved plan {spec[0]} in this project (approved: {known})', file=sys.stderr)
        return CP.EXIT_REFUSED
    state = CP.approval_state(rec, project)     # whole, and signed by this computer's key for this project file
    if state == 'elsewhere':
        print(f'run plan: {rec.get("id")} v{rec.get("version")} was {CP.ELSEWHERE} (an approval is this computer\'s '
              'and this project file\'s: open the project in the app, Copilot ▸ Plans, and approve the plan again)',
              file=sys.stderr)
        return CP.EXIT_REFUSED
    if state != 'approved':
        print(f'run plan: the approval record of {rec.get("id")} v{rec.get("version")} does not verify (changed after '
              'approval): approve the plan again in the app', file=sys.stderr)
        return CP.EXIT_REFUSED
    try:
        from PyQt6.QtCore import QSettings
        base = workdir.get(QSettings('Vantage', 'Vantage'))
    except Exception:                       # noqa: BLE001 — no settings: the default working folder
        base = workdir.default()
    out = os.path.abspath(spec[1]) if len(spec) > 1 else CP.run_folder(project, rec, base)
    os.makedirs(out, exist_ok=True)
    b = PV.current_batch()
    run = CP.start_run(rec, 'batch')
    print(f'run plan: {rec["id"]} v{rec["version"]} "{rec["title"]}", {len(rec["steps"])} steps → {out}',
          file=sys.stderr)
    code, status = 0, 'done'
    for i, s in enumerate(rec['steps']):
        kind, settings = s['kind'], _copy.deepcopy(s['settings'])
        tk = CP.ticket(rec, i)
        if b is not None:
            b['plan'] = tk                  # every output's provenance names the plan and the step
        st_run = run['steps'][i]
        st_run['status'] = 'running'
        again = CP.revalidate(project, CP.Plan(rec['id'], rec['version'], rec['title'], steps=[CP.Step.from_dict(s)]),
                              base, eng)
        if not again.ok:
            for e in again.steps[0].errors:
                print(f'run plan: step {i + 1}: {e}', file=sys.stderr)
            st_run.update(status='failed', message=' '.join(again.steps[0].errors[:3]))
            code, status = CP.EXIT_REFUSED, 'failed'
            break
        slot = CP.KIND_SLOT.get(kind)
        if slot:
            setattr(project.analysis, slot, _copy.deepcopy(settings))
        now = CP.defaults(kind, project) if slot else settings
        ok, why = CP.gate(project, tk, kind, now)
        if not ok:
            print(f'run plan: step {i + 1}: {why}', file=sys.stderr)
            st_run.update(status='failed', message=why)
            code, status = CP.EXIT_REFUSED, 'failed'
            break
        step_out = os.path.join(out, f'step-{i + 1}-{kind}')
        ns = argparse.Namespace(**vars(args))
        for k in ('carla_run', 'carla_rig', 'campaign', 'detection_quality', 'critical_carla', 'carla_live',
                  'experiment', 'carla_scenario', 'carla_scenario_params', 'carla_faults', 'carla_actors',
                  'carla_ground_truth', 'carla_walkers', 'carla_spawn_point', 'carla_traffic', 'sumo_net',
                  'detection_recording',
                  'campaign_template', 'campaign_phase', 'critical_carla_drives', 'live_cameras', 'live_scale',
                  'live_fault'):
            setattr(ns, k, None)
        ns.detection_download = False
        print(f'run plan: step {i + 1} of {len(rec["steps"])}: {CP.KIND_LABEL.get(kind, kind)}'
              + (f' · {s.get("label")}' if s.get('label') else ''), file=sys.stderr)
        rc = 0
        if kind in CP.STUDY_KINDS:          # round 14's studies: the module headless, gated again by the record
            r = CP.run_study_kind(project, kind, settings, step_out, eng, tk,
                                  progress=_progress_line(CP.KIND_LABEL[kind].lower()),
                                  log=lambda m: print(f'  {m}', file=sys.stderr))
            print(file=sys.stderr)
            for pth in r.files:
                print(pth)
            print(f'  {CP.KIND_LABEL[kind]}: {r.message}', file=sys.stderr)
            st_run['summary'] = r.summary   # the read tools cite it once the project is saved (--save)
            rc = r.rc
        elif kind == 'carla_run':
            ns.carla_run = step_out
            rc = _carla_run(project, ns)
        elif kind == 'campaign':
            ns.campaign = step_out
            rc = _campaign(project, ns)
        elif kind == 'detection':
            ns.detection_quality = step_out
            rc = _detection(project, ns)
        elif kind == 'critical_carla':
            ns.critical_carla = step_out
            rc = _critical_carla(project, ns)
        elif kind == 'carla_live':
            last = max([float(f['at_s']) for f in settings.get('faults') or []], default=0.0)
            secs = float(settings.get('duration_s') or 0.0) or (last + 5.0 if settings.get('faults') else 10.0)
            ns.carla_live = [f'{secs:g}', step_out]
            ns.live_cameras = ','.join(settings.get('cameras') or [])
            ns.live_scale = float(settings.get('scale') or CP.LIVE_SCALE)
            ns.live_fault = [f'{f["at_s"]:g}:{json.dumps(f["fault"])}' for f in settings.get('faults') or []]
            rc = _carla_live(project, ns)
        elif kind == 'experiment':
            from .core import experiments as EXP
            os.makedirs(step_out, exist_ok=True)
            spec_path = os.path.join(step_out, 'experiment_spec.json')
            with open(spec_path, 'w', encoding='utf-8') as fh:
                json.dump({'schema': EXP.SPEC_SCHEMA, 'settings': settings}, fh, indent=1)
            ns.experiment = (spec_path, step_out)
            rc = _experiment(project, eng, ns)
        elif kind == 'sample_dataset':
            from .core import dataset as DSET
            try:
                dres = DSET.generate(project, eng, None, step_out,
                                     lambda f, text='': print(f'\r  dataset {f * 100:5.1f} % {text:<28}', end='',
                                                              file=sys.stderr))
                print(file=sys.stderr)
                _stamped([os.path.join(dres.out_dir, 'dataset.json')], '--run-plan', dres.out_dir)
                sm = DSET.summary(dres)
                print(f'  dataset: {sm["samples"]} samples, {sm["size_mb"]["total"]} MB → {dres.out_dir}',
                      file=sys.stderr)
            except ValueError as e:
                print(f'  dataset: {e}', file=sys.stderr)
                rc = 4
        elif kind == 'study':
            from .assistant import tools as T
            tc = T.ToolContext(project, res, eng, issues)
            sdoc = T.run_study(tc, **{k: v for k, v in settings.items() if v not in (None, '')})
            if 'error' in sdoc:
                print(f'  study: {sdoc["error"]}', file=sys.stderr)
                rc = 4
            else:
                os.makedirs(step_out, exist_ok=True)
                _out({'schema': 'vantage.copilot_study/1', **sdoc}, os.path.join(step_out, f'{settings["study"]}.json'))
        elif kind == 'export':
            from .core import exporters as ex
            dest = os.path.join(base, settings['folder']) if settings.get('folder') else step_out
            opts = ex.ExportOptions(out_dir=dest, frame=settings['frame'], units=settings['units'],
                                    angles=settings['angles'], issues=issues, engine=eng)
            try:
                for pth in ex.export(settings['formats'], project, res, opts):
                    print(pth)
            except ValueError as e:
                print(f'  export: {e}', file=sys.stderr)
                rc = 4
        st_run.update(status='done' if rc in (0,) + RUN_PLAN_FINDINGS else 'failed',
                      message='' if rc == 0 else f'exit {rc}', output=os.path.basename(step_out))
        if rc and not code:
            code = rc
        if rc and rc not in RUN_PLAN_FINDINGS:
            status = 'failed' if rc != 130 else 'cancelled'
            break
    for st_run in run['steps']:
        if st_run['status'] == 'pending':
            st_run['status'] = 'not run'
    CP.finish_run(rec, status)
    path = CP.write_run_file(project, rec, out)
    if b is not None:
        b['plan'] = None                    # what this command writes after the plan is not the plan's
    print(path)
    print(f'run plan: {status}' + (f' (exit {code})' if code else ''), file=sys.stderr)
    return code


def reproduce(args) -> int:
    """--reproduce RESULT.json [OUT.json]: run again what wrote a result, compare every number (core.provenance) and
    write the report; 0 reproduces, 6 does not, 4 cannot be tried."""
    import tempfile
    from .core import provenance as PV
    spec = args.reproduce
    if len(spec) > 2 or (len(spec) == 2 and spec[1].lower().endswith('.vantage')):
        raise SystemExit('--reproduce takes RESULT.json and at most one OUT.json (put the project before it).')
    src, dest = spec[0], (spec[1] if len(spec) > 1 else '-')
    try:
        tol = PV.parse_tolerances(args.tolerance or [])
    except ValueError as e:
        raise SystemExit(f'--tolerance {e}')
    name = os.path.basename(src)
    try:
        with open(src, encoding='utf-8') as fh:
            rec = json.load(fh)
    except (OSError, ValueError) as e:
        print(f'reproduce: cannot read {name}: {e}', file=sys.stderr)
        return 4
    prov = rec.get(PV.KEY) if isinstance(rec, dict) else None
    if not isinstance(prov, dict) or prov.get('schema') != PV.SCHEMA:
        print(f'reproduce: {name} has no provenance block: it was written by an earlier Vantage or another program',
              file=sys.stderr)
        return 4
    search = [os.path.dirname(os.path.abspath(src)), os.getcwd()] + \
        ([os.path.dirname(os.path.abspath(args.path))] if args.path else [])
    var = prov.get('variant') or {}
    print(f'reproduce {name}: {prov.get("study") or "result"} of "{var.get("name")}", written '
          f'{prov.get("created_utc")} by Vantage {(prov.get("vantage") or {}).get("version")}', file=sys.stderr)
    new, given, error, cmd = None, None, None, None
    with tempfile.TemporaryDirectory(prefix='vantage-reproduce-') as tmp:
        try:
            ns, target, cmd = _reproduction(prov, args, tmp, search)
        except _CannotReproduce as e:
            error = str(e)
        if error is None and prov.get('project') is not None:      # (a result of no project, e.g. a validation)
            try:
                project = load_project(ns)
            except (SystemExit, OSError, ValueError) as e:
                error = f'the project cannot be read: {e}'
            else:
                PV.note_project(project)            # this report's own provenance names the project checked
                given = PV.project_digest(project)
        if error is None:
            print('  re-run: ' + ' '.join(cmd), file=sys.stderr)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    run(ns)
            except SystemExit as e:
                error = f'the re-run stopped: {e}'
            if buf.getvalue().strip():
                print(buf.getvalue().rstrip(), file=sys.stderr)
            if error is None:
                try:
                    if target and os.path.isfile(target):
                        with open(target, encoding='utf-8') as fh:
                            new = json.load(fh)
                    else:
                        new = _doc_in(buf.getvalue(), rec.get('schema'))
                except (OSError, ValueError) as e:
                    error = f'the re-run\'s result cannot be read: {e}'
                if new is None and error is None:
                    error = 'the re-run wrote no result'
    rep = PV.report(name, rec, new, tol, now_provenance=(new or {}).get(PV.KEY) if isinstance(new, dict) else None,
                    project_now=given, error=error, command=cmd)
    _out(rep, dest)
    c = rep.get('counts')
    if c:
        print(f'  {c["numbers"]} numbers: {c["exact"]} exact, {c["within"]} within tolerance, {c["differs"]} differ; '
              f'{c["texts_changed"]} texts changed, {c["missing"]} missing, {c["extra"]} new', file=sys.stderr)
    print(f'  {rep["message"]}', file=sys.stderr)
    ok = rep['verdict'] in ('reproduces', 'reproduces_within_tolerance')
    for r in rep.get('reasons') or []:
        print(f'  {"note" if ok else "why"}: {r}', file=sys.stderr)
    if rep['verdict'] == 'cannot_reproduce':
        return 4
    return 0 if ok else PV.EXIT_NOT_REPRODUCED
