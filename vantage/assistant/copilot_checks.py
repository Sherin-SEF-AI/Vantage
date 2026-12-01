"""The checks and estimates of a step before approval (split out of copilot.py in round 18; copilot.py
re-exports every name).

Ports kept for the user's own CARLA server, the render budget and the image scale that fits it, the measured rate
of past drives, the detector and the recordings a study needs, and the cost and disk estimates of each kind. The
checks that read the free memory or look for CARLA (_check_memory, _check_carla_run, _carla_ready and the study
checks that use them) stay in copilot.py, beside mem_available_gb and _carla_root_found, which tests replace there.
"""
from __future__ import annotations

import json
import math
import os

from .copilot_base import LIMITS_DOC, LIVE_SCALE, RESERVED_PORTS, _working
from .copilot_study import (
    COST_DESIGN_SETUP_S, COST_DESIGN_S_PER_RIG, COST_FLEET_S, COST_REDRIVE_S, COST_RESHOOT_MB, COST_RESHOOT_S,
    COST_RISK_S, COST_TRAIN_S_PER_RECORD, DISK_MB, study_part,
)


# =========================================================================== checks and estimates
def _port_open(port) -> bool:
    from ..sim import server as SV
    try:
        return bool(SV.port_open('127.0.0.1', int(port)))
    except Exception:                       # noqa: BLE001
        return False


def _check_ports(project, port, tm_port, errors, warnings, notes, server_cap_gb=None):
    from ..core import simrig as SR
    own = SR.settings_of(project)
    lo, hi = RESERVED_PORTS
    if lo <= int(port) <= hi and int(port) != int(own.port):
        errors.append(f'Port {port} is kept for a CARLA server of your own (2000–2010): choose another, e.g. 2400.')
    if int(tm_port) == 8100 and int(own.tm_port) != 8100:
        errors.append('Traffic manager port 8100 is kept for a CARLA server of your own: choose another.')
    if _port_open(port):
        notes.append(f'A CARLA server answers on port {port}: the run uses it.')
        return False
    cap = f', capped at {server_cap_gb:g} GB' if server_cap_gb else ''
    notes.append(f'No server answers on port {port}: the CARLA page starts its own there (headless{cap}).')
    return True


def _weather_warnings(weather: str, warnings):
    w = str(weather or '')
    low = w.lower()
    if 'rain' in low or 'fog' in low or 'storm' in low:
        warnings.append('CARLA\'s lidar and radar ignore rain and fog: they show in the camera images only (rain as '
                        'water on the lens).')
    if 'snow' in low:
        warnings.append('CARLA has no snow: a snow condition gives its light and fog only.')


def _carla_rig(project, settings):
    from ..core import simrig as SR
    st = SR.SimSettings.from_dict(settings)
    return SR.build(project, st, tables=False), st


PROBE_SCALE = 0.25                  # a rig built this small predicts the render cost of a bigger image scale


def _render_mpx(project, settings, scale):
    from ..sim import carla_bridge as CB
    rig, _ = _carla_rig(project, dict(settings, image_scale=scale))
    return CB.render_mpx(rig.doc, None), rig


def _fit_scale(project, settings, budget, probe=None):
    """The largest image scale (5 % steps) whose cameras render within the budget (checked by building the rig at it),
    or None. probe: (scale, Mpx) of a rig built small; the cost grows with the square of the scale."""
    from ..core import simrig as SR
    lo = SR.LIMITS['image_scale'][0]
    s0, m0 = probe if probe else (PROBE_SCALE, _render_mpx(project, settings, PROBE_SCALE)[0])
    sc = min(float(settings.get('image_scale', 0.5)), math.floor(s0 * math.sqrt(budget / max(m0, 1e-6)) * 20) / 20)
    while sc >= lo - 1e-9:
        mpx, rig = _render_mpx(project, settings, round(sc, 2))
        if mpx <= budget:
            return round(sc, 2), (mpx, rig)
        sc -= 0.05
    return None, None


def _measured_run_rate(project, working_dir='', gt=True):
    """(wall seconds per simulated second, runs) from the CARLA drives in the project's runs folder (run.json's
    performance), the ones with ground truth or without as asked; (None, 0) when there are none."""
    from .. import workdir
    root = workdir.project_dir(project, _working(project, working_dir), 'carla')
    rates = []
    try:
        names = sorted(os.listdir(root))[-40:]
    except OSError:
        return None, 0
    for n in names:
        try:
            with open(os.path.join(root, n, 'run.json'), encoding='utf-8') as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        perf = doc.get('performance') or {}
        has_gt = os.path.isfile(os.path.join(root, n, 'ground_truth', 'index.json'))
        if doc.get('status') == 'ok' and perf.get('simulated_s') and perf.get('wall_s') and has_gt == gt:
            rates.append(float(perf['wall_s']) / float(perf['simulated_s']))
    if not rates:
        return None, 0
    rates.sort()
    return rates[len(rates) // 2], len(rates)


def _hm(s) -> str:
    s = int(round(float(s)))
    return f'{s // 3600} h {s % 3600 // 60:02d} min' if s >= 3600 else f'{s // 60} min {s % 60:02d} s'


def _check_campaign(project, s, errors, warnings, notes, est):
    from ..core import detection as DT
    from ..core import detection_eval as DE
    from ..core import simcampaign as SC
    from ..core import simrig as SR
    st = SC.CampaignSettings.from_dict(s)
    pl = SC.plan(project, st)
    for m in pl.problems:
        (warnings if 'only the first' in m else errors).append(m)
    if not any(d['role'] == 'drive' for d in pl.drives):
        errors.append('The campaign has nothing to drive as designed.')
    for uid in dict.fromkeys(d['variant_uid'] for d in pl.drives):     # as a CARLA drive's check: a rig to drive
        var = project.variant_by_uid(uid)
        if var is not None and not any(k in ('camera', 'lidar', 'radar') for k in SC.sensor_kinds(var).values()):
            errors.append(f'Nothing to simulate: {var.name} has no visible camera, lidar or radar.')
    if 'detection' in st.evaluators:
        model = DE.DetectionSettings.from_dict(dict(DE.settings_of(project).to_dict(), **(st.detection or {}))).model
        ds = DT.status(model)
        if not ds['verified']:
            errors.append('The detection check needs the detector model, which is not downloaded: ' +
                          LIMITS_DOC['detector'])
    if 'asbuilt' in st.evaluators:
        warnings.append(LIMITS_DOC['asbuilt_carla'])
    base = SR.SimSettings.from_dict(dict(SR.settings_of(project).to_dict(), **(st.base or {})))
    _check_ports(project, base.port, base.tm_port, errors, warnings, notes, base.memory_gb)
    for w in list(st.weathers) or [base.weather]:
        _weather_warnings(w, warnings)
    notes.extend(pl.notes[:4])
    e = SC.estimate(project, st, pl)
    est.update(drives=e['drives'], done=e['done'], carla_s=e['drive_s'], remaining_s=e['remaining_s'],
               evaluate_s=e['evaluate_s'], basis=e['basis'], text=e['text'])


def _check_detection(project, s, errors, warnings, notes, est, working_dir):
    from .. import workdir
    from ..core import detection as DT
    from ..core import detection_eval as DE
    st = DE.DetectionSettings.from_dict(s)
    if not st.recordings:
        errors.append('Name the recordings to evaluate (get_catalogue topic recordings).')
    frames = 0
    for r in st.recordings:
        i = DE.recording_info(r)
        if not i['ok']:
            errors.append(f'{workdir.display(r, _working(project, working_dir))}: {i["text"]}')
        else:
            frames += int(i.get('frames') or 0)
    ds = DT.status(st.model)
    if not ds['verified']:
        errors.append('The detector model is not downloaded or does not verify: ' + LIMITS_DOC['detector'])
    from ..core import simcampaign as SC
    secs = SC.EVAL_COST_S['detection'] * frames / max(int(st.frame_step or 1), 1)
    est.update(images=frames, seconds=round(secs, 1), basis='0.2 s per image (the campaign cost model)',
               text=f'{len(st.recordings)} recording' + ('s' if len(st.recordings) != 1 else '') +
                    f', {frames} camera frames, about {_hm(secs)} of detection')


def _check_critical(project, s, errors, warnings, notes, est):
    from ..core import critical as CR
    from ..core import critical_carla as CC
    from ..core import simcampaign as SC
    from ..core import simrig as SR
    st = CC.CriticalCarlaSettings.from_dict(s)
    targets = CR.settings_of(project).targets
    on = [t for t in targets if t.get('enabled')]
    if not on:
        errors.append('There are no critical targets to stand in CARLA (Analysis ▸ Critical targets).')
    elif len(on) < len(targets):
        notes.append(f'{len(on)} of {len(targets)} critical targets are enabled: the others are not driven.')
    pl = CC.plan(project, st)
    if on and not pl.drives:
        errors.append('None of the targets can be stood in CARLA.')
    notes.extend(pl.notes[:4])
    sim = SR.settings_of(project)
    _check_ports(project, sim.port, sim.tm_port, errors, warnings, notes, sim.memory_gb)
    warnings.append(LIMITS_DOC['carla_vehicle'])
    per_s, over = SC.COST_DEFAULT['full']
    wall = len(pl.drives) * (over + per_s * (float(st.duration_s) + float(sim.warmup_s)))
    est.update(targets=len(on), drives=len(pl.drives), carla_s=round(wall, 1),
               text=f'{len(on)} targets in {len(pl.drives)} drives, about {_hm(wall)} of CARLA')


def _check_live(project, s, errors, warnings, notes, est):
    from ..core import simrig as SR
    sim = SR.settings_of(project)
    if not s.get('cameras'):
        errors.append('Choose at least one camera to stream.')
    _check_ports(project, sim.port, sim.tm_port, errors, warnings, notes, sim.memory_gb)
    warnings.append(LIMITS_DOC['live'])
    n = len(s.get('faults') or [])
    est.update(cameras=len(s.get('cameras') or []), faults=n,
               text=f'{len(s.get("cameras") or [])} cameras at {s.get("scale", LIVE_SCALE) * 100:g} %'
                    + (f' for {s["duration_s"]:g} s' if s.get('duration_s') else ' until you stop it')
                    + (f', {n} fault' + ('s' if n != 1 else '') + ' on time' if n else ''))


def _check_experiment(project, s, errors, warnings, notes, est, engine):
    from ..core import experiments as EX
    st = EX.ExperimentSettings.from_dict(s)
    errors.extend(EX.errors(project, st))
    n = EX.point_count(EX.factors_of(st), st)
    if any(r.study in EX.CARLA_STUDY_S for r in EX.responses_of(st, project)):
        warnings.append(LIMITS_DOC['experiment_carla'])
    est.update(points=n, text=f'{n:,} design points ({EX.DESIGN_LABEL.get(st.design, st.design)})')


def _check_dataset(project, s, errors, warnings, notes, est):
    from ..core import dataset as DSET
    st = DSET.DatasetSettings.from_dict(s)
    e = DSET.estimate(project, st)
    if not e.get('ok'):
        errors.append(e.get('reason') or 'Nothing to record in this variant.')
    warnings.append(LIMITS_DOC['sample_dataset'])
    est.update(frames=e.get('frames'), samples=e.get('samples'), disk_mb=round(float(e.get('bytes') or 0) / 1e6, 1),
               seconds=e.get('seconds'), text=f'{st.duration_s:g} s at {st.speed_kmh:g} km/h, about '
                                              f'{float(e.get("bytes") or 0) / 1e6:,.0f} MB in about '
                                              f'{_hm(e.get("seconds") or 0)}')


# --------------------------------------------------------------------------- checks and estimates of round 14's studies
def _detector_ok(model, errors, why=''):
    from ..core import detection as DT
    s = DT.status(model)
    if not s['verified']:
        errors.append((why or 'The 2D detector model') + ' is not downloaded or does not verify: ' +
                      LIMITS_DOC['detector'])
    return s['verified']


def _instants(path, rig='', mode='all', step=1):
    """(instants, cameras) of a recording with ground truth, or raise ValueError saying why it cannot be read."""
    from ..core import rig_perception as RP
    rec = RP.PerceptionRecording(path, rig)
    return len(rec.instants(mode, max(int(step or 1), 1))), len(rec.cams), rec


def _needs(est, carla=False, gpu='', torch=False, models=()):
    est['needs'] = {'carla': bool(carla), 'gpu': gpu or 'no', 'torch': bool(torch), 'models': list(models)}


def _rec_errors(project, paths, errors, working_dir, mode='all', step=1, rigs=None, reader='bev'):
    """(camera images, instants, rig labels) of the recordings; errors say which cannot be read. reader 'bev': the
    rig perception reader (nuScenes annotations); 'frames': detection_eval's (the camera frames' labels), as robust
    perception and the foundation-model study read them."""
    from .. import workdir
    images, frames, labels = 0, 0, []
    for i, p in enumerate(paths):
        if reader == 'frames':
            from ..core import detection_eval as DE
            info = DE.recording_info(p)
            if not info['ok']:
                errors.append(f'{workdir.display(p, _working(project, working_dir))}: {info["text"]}')
                continue
            images += int(info.get('frames') or 0) // max(int(step or 1), 1)
            frames += int(info.get('frames') or 0)
            labels.append(str(info.get('variant') or ''))
            continue
        try:
            n, cams, rec = _instants(p, (rigs or {}).get(p, ''), mode, step)
        except (ValueError, OSError, KeyError) as e:
            errors.append(f'{workdir.display(p, _working(project, working_dir))}: {e}')
            continue
        images += n * cams
        frames += n
        labels.append(rec.rig)
    return images, frames, labels


def _chk_robust(project, s, errors, warnings, notes, est, working_dir):
    from ..core import detection_eval as DE
    from ..core import robust_perception as RB
    from ..core import simcampaign as SC
    rb = RB.RobustSettings.from_dict(study_part('robust_perception', s))
    if not rb.recordings:
        errors.append('Name the recordings with ground truth (CARLA runs of this rig: get_catalogue topic '
                      'recordings); a CARLA drive with ground truth makes one.')
    images, _f, _l = _rec_errors(project, rb.recordings, errors, working_dir, 'all', rb.frame_step, reader='frames')
    models = []
    if rb.detect:
        model = DE.settings_of(project).model
        models.append(model)
        _detector_ok(model, errors)
    act = rb.active()
    if not act:
        errors.append('Every tolerance source is off: switch on at least one (mounting, thermal, vibration, '
                      'calibration).')
    builds = 1 + rb.samples + rb.oat_samples * len(act)
    secs = builds * images * SC.EVAL_COST_S['detection'] if rb.detect else 0.0
    notes.append(f'Sources: {", ".join(act) or "none"}; {builds} builds with the detector'
                 + (f', Sobol n = {rb.sobol_n} for the BEV figures' if rb.sobol_n else ''))
    warnings.append('One CARLA drive per recording: the spread is the build variation, not scene sampling.')
    _needs(est, models=models)
    est.update(images=images, builds=builds, seconds=round(secs, 1), disk_mb=DISK_MB['robust_perception'],
               basis='detection 0.2 s per image per build (the campaign cost model)',
               text=f'{builds} builds × {images:,} images, about {_hm(secs)} of detection · at most '
                    f'{DISK_MB["robust_perception"]:g} MB')


def _chk_redrive(project, s, errors, warnings, notes, est, working_dir):
    from .. import workdir
    from ..core import redrive as RDV
    from ..core import splat_reproject as SP
    why = SP.torch_missing()
    if why:
        errors.append(why)
    drive = s.get('drive') or SP.settings_of(project).drive
    if not drive:
        errors.append('Choose the recorded drive (drive: a CARLA run, a nuScenes folder or a ROS 2 bag), or open it '
                      'on Simulate ▸ Log replay.')
    elif not os.path.exists(drive):
        errors.append(f'{workdir.display(drive, _working(project, working_dir))}: not found.')
    st = RDV.RedriveSettings.from_dict(study_part('redrive', s))
    v = RDV.proposed_variant(project, st, SP.settings_of(project))
    if v is None or not any(c.visible for c in v.cameras):
        errors.append('The proposed rig has no visible camera.')
    else:
        notes.append(f'Proposed rig: {v.name}.')
    secs = COST_REDRIVE_S + (COST_RESHOOT_S if s.get('reshoot') else 0.0)
    disk = DISK_MB['redrive'] + (COST_RESHOOT_MB if s.get('reshoot') else 0.0)
    warnings.append(LIMITS_DOC['redrive'])
    _needs(est, gpu='recommended', torch=True)
    est.update(seconds=secs, disk_mb=disk, basis='a 12 s CARLA drive on the RTX 5080 (scene 188 s, evidence 59 s, '
                                                 'calibration 70 s, report 33 s; the re-shot export 376 s and 747 MB): '
                                                 'it grows with the drive\'s length',
               text=f'about {_hm(secs)} on a GPU for a 12 s drive' + (', with the re-shot drive' if s.get('reshoot')
                                                                      else '') + f' · about {disk:,.0f} MB')


def _chk_design(project, s, errors, warnings, notes, est, working_dir):
    from ..core import rig_designer as DSG
    ds = DSG.DesignerSettings.from_dict(study_part('design', s))
    if not ds.items():
        errors.append('No accepted requirement: read them from a brief (requirements_from brief, with the brief) or '
                      'accept them on Analysis ▸ Design agent.')
    if not ds.prices:
        warnings.append('No prices set: every option\'s cost is incomplete (Analysis ▸ Design agent ▸ Prices).')
    warnings.append(LIMITS_DOC['design_options'])
    secs = COST_DESIGN_SETUP_S + min(float(ds.budget_s), ds.evaluations * COST_DESIGN_S_PER_RIG)
    _needs(est)
    est.update(seconds=round(secs, 1), rigs=ds.evaluations, options=ds.options, disk_mb=DISK_MB['design'],
               basis='about 1.1 s per rig scored (2–3 min for 160 on the data rig), the search stopped by the budget; '
                     'about 35 s of set-up and final checks on top (measured)',
               text=f'{len(ds.items())} requirements · {ds.evaluations} rigs scored for {ds.options} options, about '
                    f'{_hm(secs)} · nothing changes until you create an option')


def _store_count(project, errors):
    from ..core import perf_model as PM
    try:
        return len(PM.store_for(project).records())
    except Exception as e:                  # noqa: BLE001 — an unreadable store is said
        errors.append(f'The perception-record store cannot be read: {e}')
        return 0


def _chk_train(project, s, errors, warnings, notes, est, working_dir):
    from ..core import perf_model as PM
    pm = PM.PerfModelSettings.from_dict(study_part('perf_model_train', s))
    n = _store_count(project, errors)
    if n < pm.min_records:
        errors.append(f'Training needs at least {pm.min_records} perception records; the store has {n} (Rig '
                      'perception, Foundation models and Robust perception write them).')
    warnings.append(LIMITS_DOC['perf_model'])
    if s.get('save'):
        notes.append('A trained model is saved where the app loads it (it replaces the saved one).')
    secs = n * COST_TRAIN_S_PER_RECORD
    _needs(est)
    est.update(records=n, seconds=round(secs, 1), disk_mb=DISK_MB['perf_model_train'],
               basis='about 0.2 s a record with cross-validation (24 records in 1.8–4.4 s, measured on the '
                     'development machine); it grows faster than the records for large stores',
               text=f'{n} records, about {_hm(secs)} of training')


def _campaign_candidates(project, s):
    uids = s.get('variants') or []
    return [v for v in project.variants if (not uids or v.uid in uids) and any(c.visible for c in v.cameras)]


def _chk_risk(project, s, errors, warnings, notes, est, working_dir):
    if not any(c.visible for c in project.variant.cameras):
        errors.append('The variant has no visible camera.')
    _needs(est)
    est.update(seconds=COST_RISK_S, disk_mb=DISK_MB['risk_coverage'], basis='about 2 s per variant (round 14)',
               text=f'about {COST_RISK_S:g} s · cameras only, clear weather')


def _chk_fleet(project, s, errors, warnings, notes, est, working_dir):
    from ..core import fleet as FL
    from ..core import fleet_twin as FT
    if not FL.vehicles(project):
        errors.append('The project has no fleet: add the vehicles and their records on Calibrate ▸ Fleet.')
    if s.get('action') == 'watch_once':
        if not FT.watches(project):
            errors.append('No watch folder is set: set one per vehicle on Calibrate ▸ Fleet twin ▸ Watch.')
        warnings.append(LIMITS_DOC['fleet_watch'])
        notes.append('The drives read are added to the fleet\'s observations (one undo step), then the twin is fitted.')
    _needs(est)
    est.update(seconds=COST_FLEET_S, disk_mb=DISK_MB['fleet_twin'],
               basis='4–5 s for fleets up to 20 vehicles × 12 sensors × 24 records (round 14); a watched drive adds '
                     'its online calibration (about 33 s a drive)',
               text=f'about {COST_FLEET_S:g} s' + (' plus about 33 s per new drive' if s.get('action') == 'watch_once'
                                                   else ''))
