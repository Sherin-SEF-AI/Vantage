"""Running an approved plan's steps: run files and the headless study runners (split out of copilot.py in round 18;
copilot.py re-exports every name).

The run's ticket, folder and files (start_run, finish_run, write_run_file, stamp_outputs) and one runner per study
kind (_run_rig_perception … _run_fleet, in _STUDY_RUN) that runs the study's core module without a window and
returns a StudyRun. run_study_kind, which calls them, stays in copilot.py because it first asks gate() whether the
plan is approved here.
"""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field

from .copilot_base import RUN_SCHEMA, _g, _working, utc_now
from .copilot_study import _base, study_part
from .copilot_checks import _campaign_candidates


# =========================================================================== a run's ticket, folder and files
def ticket(rec: dict, step: int) -> dict:
    """What a page's Run receives from a plan: the plan, its version and the step."""
    return {'plan': rec['id'], 'version': int(rec['version']), 'step': int(step)}


def start_run(rec: dict, via='app') -> dict:
    run = {'started_utc': utc_now(), 'finished_utc': None, 'via': via, 'status': 'running',
           'steps': [{'status': 'pending', 'message': '', 'output': '', 'summary': None} for _ in rec['steps']]}
    rec.setdefault('runs', []).append(run)
    rec['status'] = 'running'
    return run


def finish_run(rec: dict, status: str):
    run = (rec.get('runs') or [None])[-1]
    if run is not None:
        run['status'] = status
        run['finished_utc'] = utc_now()
    rec['status'] = status


def run_folder(project, rec: dict, working_dir='') -> str:
    from .. import workdir
    return workdir.project_dir(project, _working(project, working_dir), 'copilot', f'{rec["id"]}-v{rec["version"]}')


def write_run_file(project, rec: dict, folder: str, step: int | None = None, summary=None) -> str:
    """copilot_plan.json in folder: the record (and the step's summary), stamped with its provenance, which names
    the plan (core.provenance's 'plan' field)."""
    from ..core import provenance as PV
    os.makedirs(folder, exist_ok=True)
    doc = {'schema': RUN_SCHEMA, 'plan': {'id': rec['id'], 'version': rec['version'], 'title': rec['title'],
                                          'settings_sha256': rec['settings_sha256'], 'approved_utc':
                                              rec['approved_utc'], 'provider': rec['provider'], 'model':
                                              rec['model']},
           'request': list(rec.get('request') or []), 'steps': copy.deepcopy(rec['steps']),
           'step': step, 'summary': PV.scrub(summary) if summary is not None else None,
           'runs': copy.deepcopy(rec.get('runs') or [])}
    path = os.path.join(folder, 'copilot_plan.json')
    doc = PV.stamp(doc, project, study='copilot_plan', plan=ticket(rec, step if step is not None else -1))
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, indent=1, default=str)
    os.replace(tmp, path)
    return path


def stamp_outputs(project, rec, step, paths, folder):
    """Stamp the JSON a step wrote (run.json, dataset.json …) with a provenance block naming the plan."""
    from ..core import provenance as PV
    for p in paths:
        if p and os.path.isfile(p):
            PV.stamp_path(p, project, output={'name': os.path.relpath(p, folder).replace(os.sep, '/'),
                                              'in_folder': True}, plan=ticket(rec, step))


# --------------------------------------------------------------------------- running a study step (headless)
# The exit codes are batch's for the same study (README "batch mode"): 0 ran, 3 and 5 findings (the plan goes on),
# 2 nothing to do, 4 an input that cannot be read (or PyTorch missing), 7 CARLA, 8 a model missing, 9 a drive or the
# external detector failed, 10 refused by the gate, 130 cancelled.
STUDY_EXIT = {0: 'ran', 2: 'nothing to evaluate', 3: 'ran, with a finding', 4: 'an input cannot be read', 5:
              'ran: no option meets every must', 7: 'CARLA is not there', 8: 'a model is missing',
              9: 'a drive or the external detector failed', 10: 'refused: no approved plan', 130: 'cancelled'}
STUDY_FINDINGS = (3, 5)


@dataclass
class StudyRun:
    rc: int
    message: str = ''
    summary: dict | None = None
    files: list = field(default_factory=list)       # what the step wrote (absolute paths)
    result: object = None                           # the module's result (the page shows it)
    out_dir: str = ''
    fleet_slot: dict | None = None                  # watch_once: the fleet twin's slot after the drives were read

    @property
    def ok(self) -> bool:
        return self.rc == 0 or self.rc in STUDY_FINDINGS


def _sub(progress, a, b):
    if progress is None:
        return None

    def f(x, text=''):
        try:
            progress(a + (b - a) * min(max(float(x), 0.0), 1.0), text)
        except TypeError:
            progress(a + (b - a) * min(max(float(x), 0.0), 1.0))
    return f


def _stamped(project, paths, out_dir, ticket=None):
    """Stamp every JSON a step wrote with a provenance block naming the plan and the step."""
    from ..core import provenance as PV
    try:
        return PV.stamp_paths(list(paths), project, out_dir, **({'plan': ticket} if ticket else {}))
    except Exception:                       # noqa: BLE001 — the files are there; their stamp is a nicety
        return list(paths)


def sector_named(text, sector) -> bool:
    """Does a finding name a region of this sector ('at left · 0–10 m'; 'rear-left' is not 'left')?"""
    return bool(re.search(rf'(?<![\w-]){re.escape(sector)} ·', str(text or '')))


def _focus(res, sectors, classes) -> dict:
    """Per rig and class, the recall and n in each region of the focus sectors, and the findings that name them."""
    g = res.grid
    names = g.sector_names()
    out = {'sectors': list(sectors), 'regions': {}, 'findings': []}
    for rig in [r['name'] for r in res.rigs]:
        for c in classes:
            for s_ in [names.index(x) for x in sectors if x in names]:
                for r_ in range(g.n_ranges):
                    cell = res.cell(rig, c, g.region_id(s_, r_)) or {}
                    if not cell.get('n_gt'):
                        continue
                    out['regions'].setdefault(rig, {}).setdefault(c, {})[g.region_name(s_, r_)] = {
                        'n_gt': cell.get('n_gt'), 'recall': None if cell.get('recall') is None else
                        round(float(cell['recall']), 4), 'recall_ci': cell.get('recall_ci')}
    out['findings'] = [f['text'] for f in res.findings if f.get('significant') and
                       any(sector_named(f.get('text', ''), x) for x in sectors)][:12]
    return out


def _run_rig_perception(p, s, out, eng, progress, stop, hooks, say):
    from ..core import detection as DT
    from ..core import perception_scenes as PS
    from ..core import rig_perception as RP
    from ..core import simcampaign as SC
    st = RP.RigPerceptionSettings.from_dict(study_part('rig_perception', s))
    lo = 0.0
    if s.get('source') == 'carla':
        ss = PS.SceneSetSettings.from_dict(st.scene_set)
        say(f'scene set {ss.set_id}: driving')
        try:
            r = PS.run(p, ss, None, progress=_sub(progress, 0.0, 0.6), cancel=stop, runner=hooks.get('runner'),
                       python=hooks.get('python'))
        except SC.Cancelled:
            return StudyRun(130, 'cancelled while driving the scene set')
        except RuntimeError as e:
            return StudyRun(7, str(e))
        bad = {k: v for k, v in r['states'].items() if v not in ('ok', 'reused')}
        if bad:
            return StudyRun(9, f'{len(bad)} of {len(r["states"])} scene-set drives failed: ' +
                            '; '.join(f'{k}: {(r.get("errors") or {}).get(k, v)}' for k, v in list(bad.items())[:3]))
        st.recordings = list(r['recordings'])
        lo = 0.6
    if not st.recordings:
        return StudyRun(4, 'no recording with ground truth')
    for rr in st.recordings:
        i = RP.recording_info(rr['path'])
        if not i['ok']:
            return StudyRun(4, f'{_base(rr["path"])}: {i["text"]}')
    if st.backend == 'lifted' and hooks.get('detector') is None and hooks.get('backend') is None and \
            not DT.status(st.model)['verified']:
        return StudyRun(8, DT.status(st.model)['text'])
    try:
        res = RP.run(p, eng, st, progress=_sub(progress, lo, 0.97), cancel=stop, detector=hooks.get('detector'),
                     backend=hooks.get('backend'))
    except FileNotFoundError as e:
        return StudyRun(8, str(e))
    except RuntimeError as e:
        return StudyRun(9, str(e))
    except ValueError as e:
        return StudyRun(4, str(e))
    if res is None:
        return StudyRun(130, 'cancelled')
    files = list(RP.export(res, p, out))
    summ = RP.summary(res)
    if s.get('focus'):
        summ['focus'] = _focus(res, s['focus'], res.classes)
    if s.get('records'):
        summ['records_added'] = len(RP.to_records(res, p, add=True))
    return StudyRun(0, f'{len(res.rigs)} rig(s), {res.timing.get("frames", 0)} instants, '
                       f'{len(summ["findings"])} significant finding(s)', summ, files, res)


def _run_foundation(p, s, out, eng, progress, stop, hooks, say):
    from ..core import foundation_models as FM
    from ..core import foundation_range as FR
    st = FR.FoundationSettings.from_dict(study_part('foundation_range', s))
    if st.source == 'recordings' and not st.recordings:
        return StudyRun(2, 'no recording to evaluate')
    models = list(st.detectors) + ([st.depth_model] if st.depth_model else [])
    if hooks.get('detectors') is None and any(m in FM.SPECS for m in models):
        why = FM.torch_missing()
        if why:
            return StudyRun(4, why)
    kw = {}
    if st.source == 'sweep':
        from ..core import simrig as SR
        kw = dict(sim_settings=SR.settings_of(p), out_dir=os.path.join(out, 'sweep'), python=hooks.get('python'),
                  runner=hooks.get('runner'))
    try:
        res = FR.run(p, eng, st, progress=_sub(progress, 0.0, 0.97), cancel=stop, detectors=hooks.get('detectors'),
                     depth=hooks.get('depth'), **kw)
    except FileNotFoundError as e:
        return StudyRun(8, str(e))
    except RuntimeError as e:
        return StudyRun(7 if st.source == 'sweep' else 4, str(e))
    except ValueError as e:
        return StudyRun(2, str(e))
    if res is None:
        return StudyRun(130, 'cancelled')
    files = list(FR.export(res, p, out))
    summ = FR.summary(res)
    return StudyRun(0, f'{len(res.fits)} range fits', summ, files, res)


def _run_robust(p, s, out, eng, progress, stop, hooks, say):
    from ..core import robust_perception as RB
    st = RB.RobustSettings.from_dict(study_part('robust_perception', s))
    if not st.recordings:
        return StudyRun(2, 'no recording to evaluate')
    try:
        res = RB.run(p, eng, st, progress=_sub(progress, 0.0, 0.97), cancel=stop, detector=hooks.get('detector'))
    except FileNotFoundError as e:
        return StudyRun(8, str(e))
    except (ValueError, OSError) as e:
        return StudyRun(2, str(e))
    if res is None:
        return StudyRun(130, 'cancelled')
    files = list(RB.export(res, p, out))
    summ = RB.summary(res)
    heads = [h for r in summ.get('recordings') or [] for h in (r.get('headline') or [])]
    return StudyRun(0, '; '.join(heads[:2]) or f'{len(res.recordings)} recording(s)', summ, files, res)


def _run_redrive(p, s, out, eng, progress, stop, hooks, say):
    from ..core import redrive as RDV
    from ..core import splat_reproject as SP
    why = SP.torch_missing()
    if why:
        return StudyRun(4, why)
    st = RDV.settings_of(p)
    try:
        res = RDV.run(p, eng, st, progress=_sub(progress, 0.0, 0.8 if s.get('reshoot') else 0.97), cancel=stop)
    except (ValueError, OSError, RuntimeError) as e:
        return StudyRun(4, str(e))
    if res is None:
        return StudyRun(130, 'cancelled')
    files = list(RDV.export(res, p, out))
    summ = RDV.summary(res)
    if s.get('reshoot'):
        try:
            doc = RDV.export_dataset(p, os.path.join(out, 'reshot'), st, engine=eng,
                                     prepared=getattr(res, '_prepared', None), progress=_sub(progress, 0.8, 0.98),
                                     cancel=stop)
        except (ValueError, OSError, RuntimeError) as e:
            return StudyRun(4, f'the re-shot drive was not written: {e}', summ, files, res)
        if doc is None:
            return StudyRun(130, 'cancelled while writing the re-shot drive', summ, files, res)
        summ['reshot'] = True
    verdict = summ.get('rig_verdict')
    msg = f'{summ.get("variant")}: {verdict}, {100 * (summ.get("rig_within_share") or 0):.0f} % within ' \
          f'{_g(summ.get("budget"))} grey levels'
    return StudyRun(3 if verdict == 're-collect' else 0, msg, summ, files, res)


def _run_design(p, s, out, eng, progress, stop, hooks, say):
    from ..core import rig_designer as DSG
    st = DSG.DesignerSettings.from_dict(dict(DSG.settings_of(p).to_dict(), **study_part('design', s)))
    if not st.items():
        return StudyRun(2, 'no accepted requirement')
    try:
        res = DSG.run(p, eng, st, progress=_sub(progress, 0.0, 0.97), cancel=stop)
    except ValueError as e:
        return StudyRun(2, str(e))
    if res is None:
        return StudyRun(130, 'cancelled')
    files = list(DSG.export(res, p, out))
    summ = DSG.summary(res)
    passing = [o for o in summ.get('options') or [] if o.get('verdict') == 'pass']
    msg = f'{len(summ.get("options") or [])} options, {len(passing)} meet every must (nothing was created)'
    return StudyRun(0 if passing else 5, msg, summ, files, res)


def _run_train(p, s, out, eng, progress, stop, hooks, say):
    from ..core import perf_model as PM
    st = PM.PerfModelSettings.from_dict(study_part('perf_model_train', s))
    try:
        res = PM.run(p, eng, st, progress=_sub(progress, 0.0, 0.97), cancel=stop)
    except (OSError, ValueError) as e:
        return StudyRun(4, str(e))
    if res is None:
        return StudyRun(130, 'cancelled')
    files = list(PM.export(res, p, out))
    summ = PM.summary(res)
    if not res.model.trained:
        return StudyRun(3, res.model.reason(), summ, files, res)
    if s.get('save'):
        summ['saved'] = os.path.basename(PM.save_model(res.model))
    return StudyRun(0, f'trained on {res.model.n_records} records', summ, files, res)


def _jsonable(o):
    return json.loads(json.dumps(o, default=lambda x: float(x) if hasattr(x, '__float__') else str(x)))


def _run_campaign(p, s, out, eng, progress, stop, hooks, say):
    from ..core import perf_model as PM
    from ..core import simrig as SR
    st = PM.PerfModelSettings.from_dict(study_part('perf_model_campaign', s))
    vs = _campaign_candidates(p, s)
    if not vs:
        return StudyRun(2, 'no variant with a camera to evaluate')
    cands = PM.candidates_from_variants(p, vs, eng)
    ev = hooks.get('evaluator')
    if ev is None:
        sim = SR.settings_of(p)
        if s.get('duration_s'):
            sim = SR.SimSettings.from_dict(dict(sim.to_dict(), duration_s=float(s['duration_s'])))
        ev = PM.default_evaluator(p, sim, os.path.join(out, 'drives'), hooks.get('detector'))
    try:
        doc = PM.campaign(p, cands, rounds=int(s.get('rounds') or 1), k=st.k, evaluator=ev, settings=st,
                          progress=_sub(progress, 0.0, 0.97), cancel=stop, save=True)
    except FileNotFoundError as e:
        return StudyRun(8, str(e))
    except RuntimeError as e:
        return StudyRun(7, str(e))
    except (OSError, ValueError) as e:
        return StudyRun(4, str(e))
    m = doc['model']
    summ = _jsonable({'schema': 'vantage.perf_model_campaign/1', 'rounds': [
        {'round': r['round'], 'picks': [{k: x.get(k) for k in ('name', 'mean', 'std', 'ei', 'why') if k in x}
                                        for x in r['picks']], 'records': len(r['records'])} for r in doc['rounds']],
        'curve': doc['curve'], 'model': {'trained': m.trained, 'records': m.n_records, 'rigs': m.n_rigs,
                                         'reason': m.reason()}})
    path = os.path.join(out, 'perf_model_campaign.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(summ, fh, indent=1)
    files = [path]
    picked = [x['name'] for r in summ['rounds'] for x in r['picks']]
    if stop():
        return StudyRun(130, 'cancelled', summ, files, doc)
    return StudyRun(0 if m.trained else 3, f'evaluated {", ".join(picked) or "nothing"}; the model '
                                           + (f'trained on {m.n_records} records' if m.trained else m.reason()),
                    summ, files, doc)


def _run_risk(p, s, out, eng, progress, stop, hooks, say):
    from ..core import risk_coverage as RC
    st = RC.RiskSettings.from_dict(study_part('risk_coverage', s))
    res = RC.run(p, eng, st, progress=(lambda f: progress(f)) if progress else None, cancel=stop,
                 coverage=hooks.get('coverage'))
    if res is None:
        return StudyRun(130, 'cancelled')
    files = list(RC.export(res, p, out))
    summ = RC.summary(res)
    summ['requirement_proposals'] = RC.requirement_proposal(res)
    return StudyRun(0, '; '.join(str(d.get('text', c)) for c, d in list(res.classes.items())[:2]), summ, files, res)


def _run_fleet(p, s, out, eng, progress, stop, hooks, say):
    from ..core import fleet_twin as FT
    got = []
    if s.get('action') == 'watch_once':
        got = FT.watch_once(p, FT.WatchState(), eng, cancel=stop, log=say)
    try:
        res = FT.run(p, eng, FT.settings_of(p), None, _sub(progress, 0.5 if got else 0.0, 0.97), stop)
    except (ValueError, FT.TwinError) as e:
        return StudyRun(4, str(e))
    if res is None:
        return StudyRun(130 if stop() else 4, 'cancelled' if stop() else 'the fleet twin could not run')
    files = list(FT.export(res, p, out))
    summ = FT.summary(res)
    summ.pop('assumptions', None)
    if s.get('action') == 'watch_once':
        summ['drives_read'] = len(got)
    msg = (f'{len(got)} new drive' + ('s' if len(got) != 1 else '') + ' read; ' if s.get('action') == 'watch_once'
           else '') + f'{len(res.findings)} finding(s)'
    return StudyRun(FT.exit_code(res), msg, summ, files, res,
                    fleet_slot=copy.deepcopy(getattr(p.analysis, 'fleet_twin', None)) if got else None)


_STUDY_RUN = {'rig_perception': _run_rig_perception, 'foundation_range': _run_foundation,
              'robust_perception': _run_robust, 'redrive': _run_redrive, 'design': _run_design,
              'perf_model_train': _run_train, 'perf_model_campaign': _run_campaign, 'risk_coverage': _run_risk,
              'fleet_twin': _run_fleet}
