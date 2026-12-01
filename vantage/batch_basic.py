"""The first options of batch mode: their documents and small runners (split out of batch.py in round 18).

The documents --analyse, --load-cases, --blind-volume, --perception-range and --rig-health write, the install check
with its picks file, lens calibration and calibration import, the as-built variant, and the runners of --experiment
and --validate. They change together with the core analysis they report, not with the dispatcher in batch.py, which
re-exports every name here.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time

from .batch_common import _r, _stamp_file, _stamped


def analysis_doc(project, res, eng) -> dict:
    from .core import rules
    from .core.targets import evaluate_targets
    vg = eng.vehicle_geom(project)
    mounts = {}
    for c in project.variant.cameras:
        try:
            mounts[c.uid] = rules.mount_info(project, c, vg)
        except Exception:               # noqa: BLE001 — a camera off the mesh has no mount information
            logging.getLogger(__name__).debug('no mount information for %s', c.tag, exc_info=True)
    issues = rules.collect_issues(project, res, vg, mounts, eng)
    doc = {'schema': 'vantage.analysis/1', 'project': project.name, 'variant': project.variant.name,
           'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'cameras': [], 'issues': [], 'seams': [], 'link_budget': []}
    if res is not None:
        m = res.metrics
        doc['metrics'] = {'roi_m2': _r(m['roi_area']), 'blind_m2': _r(m['blind_m2']), 'covered_pct': _r(m['covered_pct'], 2),
                          'multi_pct': _r(m['multi_pct'], 2), 'min_density_px_cm': _r(m['min_density'], 2),
                          'min_ok_pct': _r(m['min_ok_pct'], 2), 'target_ok_pct': _r(m['target_ok_pct'], 2),
                          'in_focus_pct': _r(m['in_focus_pct'], 2), 'cell_m': _r(m['cell'], 3)}
        tags = {c.uid: c.tag for c in project.variant.cameras}
        doc['seams'] = [{'between': [tags.get(s.a, s.a), tags.get(s.b, s.b)], 'azimuth_deg': _r(s.angle, 1),
                         'density_px_cm': _r(s.density, 2), 'auto': bool(s.auto)} for s in res.seams]
    for c in project.variant.cameras:
        row = {'tag': c.tag, 'port': c.port, 'module': c.module_id, 'lens': c.lens_id,
               'pose': {'x': c.x, 'y': c.y, 'z': c.z, 'yaw': c.yaw, 'pitch': c.pitch, 'roll': c.roll},
               'route_m': _r(rules.route_length(project, c), 2), 'cable_m': c.cable_m,
               'gbps': _r(rules.camera_gbps(project, c), 3)}
        if res is not None and c.uid in res.per_cam:
            p = res.per_cam[c.uid]
            row.update(seen_m2=_r(p['seen_m2']), unique_m2=_r(p['unique_m2']), min_density_px_cm=_r(p['min_dens'], 2),
                       if_removed_blind_m2=_r(p['if_removed_blind']))
        doc['cameras'].append(row)
    doc['issues'] = [{'severity': i.severity, 'message': i.message, 'objects': i.objects} for i in issues]
    doc['link_budget'] = [{'deserializer': n, 'ports': ports, 'cameras': tags_, 'used_gbps': _r(used, 3),
                           'capacity_gbps': cap, 'load_pct': _r(100 * used / cap if cap else 0, 1)}
                          for n, ports, tags_, used, cap, worst, link in rules.link_budget(project)]
    if res is not None:
        from .core import stitched_objects as so
        sres = so.analyse(project, eng, res)
        doc['stitched_objects'] = so.to_doc(sres, so.advise(project, eng, res))
        iss = so.issue(sres)
        if iss is not None:
            issues = sorted(issues + [iss], key=lambda i: rules.SEVERITY_ORDER.get(i.severity, 9))
            doc['issues'] = [{'severity': i.severity, 'message': i.message, 'objects': i.objects} for i in issues]
    if project.targets:
        st = evaluate_targets(eng, project)
        names = {t.uid: t.name for t in project.targets}
        doc['targets'] = [{'name': names.get(s.uid, s.uid), 'ok': bool(s.ok),
                           'seen_by': [{'tag': tag, 'visible': _r(frac, 2), 'min_density': _r(d, 2)}
                                       for _, tag, frac, d in s.seen_by]} for s in st]
    return doc, issues


def load_cases_doc(project, eng) -> dict:
    from .core.loadcases import evaluate, cases_of
    rs = evaluate(eng, project, cases_of(project), cell=max(project.analysis.cell_m, 0.05))
    return {'schema': 'vantage.load_cases/1', 'variant': project.variant.name,
            'note': 'Axle drops are the project\'s load cases (or examples when none are set).',
            'cases': [{'name': r.name, 'front_drop_mm': r.front_mm, 'rear_drop_mm': r.rear_mm, 'pitch_deg': _r(r.pitch_deg),
                       'blind_m2': _r(r.blind_m2), 'delta_blind_m2': _r(r.delta_blind), 'min_density': _r(r.min_density, 2),
                       'ground_shift_cm': _r(r.ground_shift_cm, 1), 'seam_ghost_cm': _r(r.seam_ghost_cm, 1),
                       'status': r.status} for r in rs]}


def blind_volume_doc(project, eng, res) -> dict:
    from .core import volume as vol
    st = vol.VolumeSettings.from_dict(project.analysis.volume)
    vr = vol.analyse_volume(project, eng, res, st.height, st.dz, st.cell or None)
    if vr is None:
        raise SystemExit('The blind volume needs a vehicle model.')
    return vol.to_doc(vr, project)


def perception_range_doc(project, eng, res) -> dict:
    from .core import perception as PR
    pr = PR.analyse(project, eng, res, PR.PerceptionSettings.from_dict(project.analysis.perception))
    return PR.to_doc(pr, project)


def read_picks(project, path) -> dict:
    """--install-picks FILE: {tag: [{board, corner, x, y}]}, or an installation check report whose cameras carry
    picked_corners -> {camera uid: {target uid: {corner: (u, v)}}}. Pixels are those of the camera's image in the
    folder; corners 0-3 go round the board from its -u, -v corner (the rear right one of a board at yaw 0)."""
    from .core.install import picks_from_rows
    try:
        with open(path, encoding='utf-8') as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        raise SystemExit(f'--install-picks: cannot read {os.path.basename(path)}: {e}')
    if isinstance(doc, dict) and isinstance(doc.get('cameras'), list):        # a report saved by the check
        doc = {r.get('tag'): r.get('picked_corners') for r in doc['cameras'] if r.get('picked_corners')}
    if not isinstance(doc, dict):
        raise SystemExit('--install-picks: expected {"TAG": [{"board", "corner", "x", "y"}, ...]}')
    cams = {c.tag.lower(): c for c in project.variant.cameras}
    out = {}
    for tag, rows in doc.items():
        c = cams.get(str(tag).lower())
        if c is None:
            print(f'install picks: no camera {tag!r} in the variant', file=sys.stderr)
            continue
        got, bad = picks_from_rows(project, rows if isinstance(rows, list) else [])
        for b in bad:
            print(f'install picks: {c.tag}: {b}', file=sys.stderr)
        if got:
            out[c.uid] = got
    return out


def install_check(project, eng, res, folder, st, lut_out=None, balance=True, blend='linear', picks_file=None):
    from .core import capture as cap
    from .core.install import check_all, picks_from_rows, picks_to_rows
    from .core.joint import pose_dict, report
    from .core.mathutil import rot_zyx
    cams = [c for c in project.variant.cameras if c.visible]
    found = cap.match_folder(folder, [c.tag for c in cams])
    images, unreadable = {}, {}
    for c in cams:
        if c.tag in found:
            try:
                images[c.uid] = cap.load_image(found[c.tag])
            except Exception as e:      # one bad file must not stop the check of the others
                unreadable[c.uid] = str(e)
    picks = {}
    if picks_file:
        picks = read_picks(project, picks_file)
    results, jr = check_all(project, cams, images, st, picks=picks)
    rows = []
    for c in cams:
        row = {'tag': c.tag, 'planned': {'x': c.x, 'y': c.y, 'z': c.z, 'yaw': c.yaw, 'pitch': c.pitch, 'roll': c.roll}}
        r = results.get(c.uid)
        if r is None:
            row.update(status='serious', message=f'Could not read {os.path.basename(found[c.tag])}: {unreadable[c.uid]}'
                       if c.uid in unreadable else 'No image for this camera in the folder')
            rows.append(row)
            continue
        row.update(image=os.path.basename(found[c.tag]), status=r.status, message=r.message,
                   boards=[b.name for b in r.boards], corners=r.n_corners, method=r.method)
        if picks.get(c.uid):
            names = {t.uid: t.name for t in project.targets}
            row['picked_corners'] = picks_to_rows(project, picks[c.uid])
            row['pick_error_px'] = [{'board': names[u], 'corner': k, 'px': _r(e, 2)} for u, k, e in r.pick_err_px]
        if c.calib:
            row['lens'] = {'unit_calibration': c.calib.get('serial') or True, 'rms_px': c.calib.get('rms_px')}
        if r.pos is not None:
            row['measured'] = {'x': _r(r.pos[0], 4), 'y': _r(r.pos[1], 4), 'z': _r(r.pos[2], 4), 'yaw': _r(r.yaw),
                               'pitch': _r(r.pitch), 'roll': _r(r.roll)}
            row['delta_mm'] = [_r(v, 1) for v in r.dpos_mm]
            row['delta_deg'] = [_r(v, 3) for v in r.dang_deg]
            row['rms_px'] = _r(r.rms_px)
            row['rotation_error_deg'] = _r(r.rot_err_deg)
            if r.single is not None:
                row['own_solve'] = pose_dict(*r.single)
        rows.append(row)
    doc = {'schema': 'vantage.install_check/1', 'project': project.name, 'variant': project.variant.name,
           'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'folder': os.path.abspath(folder),
           'tolerance': {'position_mm': st.pos_tol_mm, 'angle_deg': st.ang_tol_deg, 'boards': st.min_boards},
           'cameras': rows}
    if jr is not None and jr.poses:
        doc['joint'] = report(jr)
    if lut_out and res is not None:
        from .core.stitch import build_lut, export_lut, stitch, estimate_gains, clipped_note, GAIN_MIN, GAIN_MAX
        poses = {u: (rot_zyx(r.yaw, r.pitch, r.roll), r.pos) for u, r in results.items() if r.pos is not None}
        lut = build_lut(project, eng, res, res=0.02, poses=poses)
        paths = _stamped(export_lut(lut, lut_out, project), '--lut-out', lut_out)
        gains = estimate_gains(lut, images) if balance else None
        bev = stitch(lut, images, gains=gains, blend=blend)
        cap.save_image(os.path.join(lut_out, 'birds-eye-measured.png'), bev)
        doc['remap_tables'] = os.path.abspath(lut_out)
        doc['remap_files'] = len(paths) + 1
        if gains:
            tags = {c.uid: c.tag for c in cams}
            doc['exposure_gains'] = {tags[u]: [_r(x, 4) for x in g] for u, g in gains.items()}
            if gains.clipped:
                # the solved gains (before clipping to GAIN_MIN..GAIN_MAX) of the cameras that hit the limits
                doc['exposure_gains_clipped'] = {tags[u]: [_r(float(x), 4) for x in g] for u, g in gains.clipped.items()}
                print(f'install check: exposure gains clipped to {GAIN_MIN}-{GAIN_MAX}: {clipped_note(gains, tags)}',
                      file=sys.stderr)
    return doc, results


def calibrate_lens(project, args) -> tuple[dict, bool]:
    """--calibrate-lens: one camera's unit calibration from a folder of board views."""
    from .core import calib, capture as cap
    cam = project.variant.by_tag(args.camera or '')
    if cam is None:
        raise SystemExit('--calibrate-lens needs --camera TAG. Cameras: ' + ', '.join(c.tag for c in project.variant.cameras))
    try:
        board = calib.parse_board(args.board, args.square)          # COLSxROWS, or charuco:SXxSY (squares)
    except ValueError as e:
        raise SystemExit(f'--board: {e}')
    folder = args.calibrate_lens
    files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(cap.IMAGE_EXTS)]
    images, unreadable = [], []
    for f in files:
        try:
            images.append((f, cap.load_image(os.path.join(folder, f))))
        except Exception as e:
            unreadable.append({'image': f, 'error': str(e)})
    m, base = project.module_for(cam), project.nominal_lens_for(cam)
    r = calib.calibrate(images, board, args.square, m, base, serial=args.serial or '', source='images')
    bdoc = calib.board_to_dict(board, args.square)
    if not calib.is_charuco(board):
        bdoc = {'inner_corners': bdoc['inner_corners'], 'square_mm': bdoc['square_mm']}      # (as before)
    doc = {'schema': 'vantage.lens_calibration/1', 'camera': cam.tag, 'folder': os.path.abspath(folder),
           'board': bdoc, 'ok': r.ok, 'message': r.message,
           'advice': r.advice, 'unreadable': unreadable, 'views': [{'image': v.name, 'used': v.used, 'corners': 0 if v.corners is None else len(v.corners),
                                          'rms_px': None if not v.used else _r(v.rms, 4), 'note': v.note} for v in r.views]}
    if r.ok:
        doc['calibration'] = calib.clean_record(r.record)
        doc['compared_with_library'] = [dict(zip(('parameter', 'library', 'unit', 'difference'), row))
                                        for row in calib.compare_rows(m, base, r.record)]
        cam.calib = calib.clean_record(r.record)
        if args.calib_out:
            with open(args.calib_out, 'w', encoding='utf-8') as fh:
                fh.write(calib.to_opencv_yaml(r.record, cam.tag) if not args.calib_out.lower().endswith('.json') else
                         calib.to_json(project, [cam]))
            _stamp_file(args.calib_out, '--calib-out')
            print(f'wrote {args.calib_out}', file=sys.stderr)
    return doc, r.ok


def import_calibrations(project, paths) -> tuple[dict, bool]:
    """--import-calib: unit calibrations from files, matched to the cameras by name, file name or serial."""
    from .core import calib
    recs, errors = [], []
    for pth in paths:
        try:
            recs += calib.read_file(pth)
        except Exception as e:
            errors.append({'file': pth, 'error': str(e)})
    cams = list(project.variant.cameras)
    matched, unmatched = calib.match(recs, cams)
    rows = []
    for c in cams:
        r = matched.get(c.uid)
        if r is None:
            continue
        probs = calib.problems(r, project.module_for(c), project.nominal_lens_for(c))
        fatal = calib.fatal_problems(r, project.module_for(c))
        row = {'camera': c.tag, 'file': os.path.basename(r.get('file', '')), 'name_in_file': r.get('hint', ''),
               'fx': _r(r['fx'], 3), 'cx': _r(r['cx'], 3), 'cy': _r(r['cy'], 3), 'warnings': probs}
        if fatal:
            errors.append(dict(row, error='; '.join(fatal)))
            continue
        c.calib = calib.clean_record(r)
        rows.append(row)
    doc = {'schema': 'vantage.calibration_import/1', 'applied': rows, 'errors': errors,
           'unmatched': [{'file': os.path.basename(r.get('file', '')), 'name_in_file': r.get('hint', '')} for r in unmatched]}
    return doc, bool(rows) and not unmatched and not errors


def as_built_variant(project, results):
    from .core.mathutil import wrap180
    from .core.project import Variant, new_uid
    cur = project.variant
    v = Variant.from_dict(cur.to_dict())
    v.uid = new_uid()
    v.name = f'{cur.name} · as-built'
    for c in v.cameras:
        r = results.get(c.uid)
        c.uid = new_uid()
        if r is not None and r.pos is not None:
            c.x, c.y, c.z = (round(float(t), 4) for t in r.pos)
            c.yaw, c.pitch, c.roll = round(wrap180(r.yaw), 3), round(r.pitch, 3), round(wrap180(r.roll), 3)
        c.link_uid = ''
    v.seams = {}
    project.variants.append(v)
    project.active_uid = v.uid
    return v


def _experiment(project, eng, args) -> int:
    """--experiment SPEC OUT: a designed experiment (core.experiments) into OUT; it resumes from OUT's journal."""
    from .core import experiments as EXP
    spec, dest = args.experiment
    last = [-1.0]

    def progress(f, text=''):
        if f - last[0] >= 0.02 or f >= 1.0:
            last[0] = f
            print(f'\r  experiment {f * 100:5.1f} % {text:<48}', end='', file=sys.stderr)
    edoc, ecode = EXP.batch(project, spec, dest, eng, variant=project.variant if args.variant else None,
                            progress=progress)
    print(file=sys.stderr)
    if ecode:
        print(f'experiment: {edoc.get("error")}', file=sys.stderr)
        return ecode
    for pth in _stamped([os.path.join(dest, n) for n in edoc.get('files', [])], '--experiment', dest):
        print(pth)
    best = edoc.get('best') or {}
    print(f'experiment: {edoc["design_label"]}, {edoc["points"]} points ({edoc["cached"]} resumed) in '
          f'{edoc["seconds"]} s' + (f'; best point {best["point"]}: {best["design"]}' if best else ''), file=sys.stderr)
    for r in edoc.get('responses', []):
        top = ', '.join(f'{d["factor"]} ({d["score"]})' for d in r.get('drivers', [])[:3])
        print(f'  {r["label"]}: {r["evaluated"]} points' + (f'; drivers {top}' if top else ''), file=sys.stderr)
    for w in edoc.get('warnings', []):
        print(f'  note: {w}', file=sys.stderr)
    return 0


def _validate(args, project, eng=None) -> int:
    """--validate [OUT]: every model checked against an independent reference (vantage.validation), the report into
    OUT (default ./validation); 6 when a check fails. With a project its vehicle and exports are checked too."""
    from . import validation as VA
    st = VA.ValidationSettings.from_dict({'models': args.validate_models or (), 'quick': bool(args.validate_quick)})
    if args.validate_models:
        unknown = [m for m in args.validate_models.split(',') if m.strip() and m.strip() not in VA.MODEL_IDS]
        if unknown:
            raise SystemExit(f'--validate-models: unknown model {", ".join(unknown)}; known: '
                             + ', '.join(VA.MODEL_IDS))
    sel = VA.specs(st)
    print(f'validation: {len(sel)} checks' + (' (quick)' if st.quick else ''), file=sys.stderr)
    res = VA.run(project, eng, settings=st, variant=project.variant if (project is not None and args.variant) else None,
                 progress=lambda f: print(f'\r  validation {f * 100:5.1f} %', end='', file=sys.stderr))
    print(file=sys.stderr)
    for pth in _stamped(VA.export(res, project, args.validate), '--validate', args.validate):
        if pth.endswith(('validation.html', 'validation.json')):
            print(pth)
    for c in res.checks:
        err = f'{c.error:.3g}' if c.error == c.error else 'n/a'
        print(f'  {"pass" if c.passed else "FAIL"}  {c.id:<36} {err} / {c.tolerance:g} {c.unit}'
              + (f'  ({c.exception})' if c.exception else ''), file=sys.stderr)
    print(f'validation: {res.passed}/{len(res.checks)} checks passed in {res.seconds:.0f} s; report '
          f'{os.path.join(args.validate, "validation.html")}', file=sys.stderr)
    return VA.exit_code(res)


def rig_health_doc(project, eng, spec) -> dict:
    """--rig-health SECONDS [OUT.json]: watch every camera's stream (project.streams) and report its health."""
    from .core import rig_health as rh
    import math
    try:
        seconds = float(spec[0])
    except ValueError:
        raise SystemExit(f'--rig-health needs the seconds to measure first, not {spec[0]!r}.')
    if not math.isfinite(seconds) or seconds <= 0:        # inf would watch for ever, 0 or less measures nothing
        raise SystemExit(f'--rig-health needs a positive number of seconds to measure, not {spec[0]!r}.')
    if len(spec) > 2 or (len(spec) == 2 and spec[1].lower().endswith('.vantage')):
        raise SystemExit('--rig-health takes SECONDS and at most one OUT.json (put the project before it).')
    cams = [c for c in project.variant.cameras if c.visible]
    print(f'rig health: watching {sum(1 for c in cams if project.streams.get(c.tag))} of {len(cams)} cameras for '
          f'{seconds:g} s', file=sys.stderr)
    doc = rh.jsonable(rh.run_for(project, cams, seconds, engine_factory=eng.share))
    for k, c in doc['cameras'].items():
        print(f'  {k:<4} {c["status"]:<8} ' + ('; '.join(c['reasons']) or f'{c.get("fps", 0):.1f} fps'), file=sys.stderr)
    return doc
