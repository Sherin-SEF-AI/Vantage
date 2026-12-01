"""The file lists of the study formats (split out of exporters.py in round 18; exporters.py re-exports every name).

A format that writes several files tells the registry (exporters.FORMATS) their names from the project alone, before
anything is rendered: the Export page lists them and the batch mode checks them. These are those functions, for the
studies up to round 14 (brackets, terrain, ISP, the CARLA rig and campaign, detection quality, perception in the loop,
the design agent …), with the sentence each gives when it has nothing to write (_rig_perception_why …). They change
with the studies, not with the writers, and import each study only when called.
"""
from __future__ import annotations

import os

from .exporters_base import _view_cams


def _bracket_names(p, v):
    """An STL per visible camera that takes a bracket, then the JSON and the sheet. A camera the generator turns down
    (it needs a larger standoff, no surface is near) writes no STL."""
    from .brackets import safe_tag
    return [f'brackets/{safe_tag(c.tag)}.stl' for c in v.cameras if c.visible and c.bracket != 'None'] + \
        ['brackets/brackets.json', 'brackets/brackets_sheet.png']


def _observability_names(p, v):
    from .observability import file_names
    return [f'observability/{n}' for n in file_names(p, v)]


def _terrain_names(p, v):
    """The road profile (CSV, PNG) is written when the road is on and the vehicle has visible cameras."""
    from . import terrain as TR
    road = TR.settings_of(p).active and getattr(p.vehicle.mesh, 'n_tris', 0) > 0 and bool(_view_cams(v))
    return ['terrain/terrain.json', 'terrain/terrain_motion.csv'] + (
        ['terrain/terrain_profile.csv', 'terrain/terrain_profile.png'] if road else [])


def _isp_names(p, v):
    """A metering mask per visible camera with a finite pose, beside the JSON and the seam CSV."""
    from . import isp_photometrics as ISP
    return ['isp/isp.json', 'isp/isp_grids.json', 'isp/isp_regions.json', 'isp/isp_seams.csv'] + [
        f'isp/isp_mask_{ISP.file_tag(c.tag)}.png' for c in v.cameras if c.visible and ISP._finite_pose(c)]


def _clock_tree_names(p, v):
    return ['clock_tree/clock_tree.json', 'clock_tree/clock_tree_sensors.csv', 'clock_tree/clock_tree_projection.csv',
            'clock_tree/clock_tree.png']


def _experiment_names(p, v):
    """The experiment stored in the project (Analysis ▸ Experiments), when it can run: the spec, the points, the
    analysis and the plots its design draws (a plot whose data are all missing is left out)."""
    from . import experiments as EXP
    st = EXP.settings_of(p)
    if EXP.errors(p, st, None if st.variant else v):          # its own variant when it names one
        return []
    fs, rs = EXP.factors_of(st), st.responses
    png = [n for n, on in (('sensitivity', st.design in ('sobol', 'morris', 'oat')), ('effects', bool(rs)),
                           ('surface', len(fs) >= 2), ('pareto', len(rs) >= 2), ('uncertainty', st.design == 'montecarlo'))
           if on]
    return ['experiment/experiment_spec.json', 'experiment/experiment_points.csv',
            'experiment/experiment_analysis.json'] + [f'experiment/experiment_{n}.png' for n in png]


def _sim_rig_names(p, v):
    """The CARLA bridge's rig and its remap tables, when the variant has something to simulate."""
    if not any(c.visible for c in v.cameras) and not any(s.visible and s.kind in ('lidar', 'radar')
                                                          for s in v.sensors):
        return []
    return ['carla/sim_rig.json', 'carla/sim_remap.npz']


def _campaign_for(p, v):
    """(settings, plan, folder) of the project's simulation campaign for the variant v (its own variants when it names
    them)."""
    from . import simcampaign as SC
    st = SC.settings_of(p)
    if not st.variants:
        st = SC.CampaignSettings.from_dict(dict(st.to_dict(), variants=[v.uid]))
    return st, SC.plan(p, st), SC.campaign_dir(p, st)


_CAMPAIGN_FILES = ('campaign.json', 'campaign_observations.csv', 'campaign_detection_curves.csv',
                   'campaign_thresholds.csv', 'campaign_false_alarms.csv', 'campaign_accuracy.csv', 'campaign_drives.csv',
                   'campaign_report.html')


def _sim_campaign_names(p, v):
    """The project's simulation campaign (Simulate ▸ Simulation campaigns) as its drives and checks on disk stand, when
    at least one drive is done: the analysis is made when exported, nothing is driven or checked then (the figures and
    the weather tables come with it when the drives give them)."""
    from . import simcampaign as SC
    st, pl, out = _campaign_for(p, v)
    if not os.path.isdir(os.path.join(out, 'drives')) or not SC.estimate(p, st, pl, out)['done']:
        return []
    return [f'sim_campaign/{n}' for n in _CAMPAIGN_FILES]


def _diff_optim_names(p, v):
    """The refinement needs a vehicle body, a visible camera to move and PyTorch (the downloads leave it out)."""
    from .splat_raster import torch_ok
    if getattr(p.vehicle.mesh, 'n_tris', 0) == 0 or not _view_cams(v) or not torch_ok():
        return []
    return ['diff_optim/diff_optim.json', 'diff_optim/diff_optim_cameras.csv', 'diff_optim/diff_optim_history.csv']


def _log_replay_names(p, v):
    """With a recorded drive chosen on Simulate ▸ Log replay and PyTorch (the downloads leave it out): the JSON, two
    CSVs, two PNGs and (export_ply) the .ply."""
    from . import splat_reproject as SP
    st = SP.settings_of(p)
    if not st.drive or not SP.is_drive(st.drive) or SP.torch_missing():
        return []
    return ['log_replay/log_replay.json', 'log_replay/log_replay_recall.csv', 'log_replay/log_replay_validation.csv',
            'log_replay/log_replay_cameras.png', 'log_replay/log_replay_lidar.png'] + (
        ['log_replay/log_replay_scene.ply'] if st.export_ply else [])


def _detection_names(p, v):
    """The detection quality of the project's recordings (Simulate ▸ Detection quality), when every one has ground
    truth and the detector model is downloaded and verified: the detector runs when exported (its detections are
    cached in each recording, so a second export takes seconds)."""
    from . import detection as DT
    from . import detection_eval as DE
    from .groundtruth import INDEX
    st = DE.settings_of(p)
    if not st.recordings or not all(os.path.isfile(os.path.join(r, INDEX)) for r in st.recordings):
        return []
    if not DT.status(st.model)['verified']:
        return []
    return [f'detection_quality/{n}' for n in ('detection_quality.json', 'detection_quality.csv',
                                               'detection_ranges.csv', 'detection_rig.csv', 'detection_quality.png')]


# ---- round 14: perception in the loop, re-driven logs, the design agent, the learned rig model, foundation models,
# tolerances carried to detection, risk-weighted coverage and the fleet twin. Each heavy one is listed only when it
# can run here (its inputs set up on its page, its model downloaded); the files listed are the ones always written
# (a heavy study also writes a figure per class, rig or camera: "N files or more", as the campaign).
def _rig_perception_why(p) -> str:
    """'' when Simulate ▸ Rig perception can run on the project's recordings here, else why not."""
    from . import detection as DT
    from . import rig_perception as RP
    st = RP.settings_of(p)
    if not st.recordings:
        return 'no recording chosen: add CARLA drives with ground truth on Simulate ▸ Rig perception.'
    bad = [os.path.basename(r['path']) for r in st.recordings
           if not os.path.isdir(r['path']) or RP.nuscenes_root(r['path']) is None]
    if bad:
        return f'{", ".join(bad)}: not a recording with annotations (nuscenes/v1.0-*/sample_annotation.json).'
    if st.backend == 'lifted':
        if not DT.status(st.model)['verified']:
            return 'the 2D detector is not downloaded: Simulate ▸ Detection quality ▸ Download.'
        return ''
    try:
        from PyQt6.QtCore import QSettings
        from . import bev_backends as BB
        if BB.ExternalStore(QSettings('Vantage', 'Vantage')).approved(st.backend[9:]) is None:
            return f'the external detector {st.backend[9:]!r} is not set up and approved on this computer.'
    except Exception as e:                                  # noqa: BLE001 — no settings to read it from
        return f'the external detector cannot be read ({type(e).__name__}).'
    return ''


def _rig_perception_names(p, v):
    if _rig_perception_why(p):
        return []
    return [f'rig_perception/{n}' for n in ('rig_perception.json', 'rig_perception_regions.csv',
                                            'rig_perception_comparisons.csv', 'rig_perception_findings.txt')]


def _perception_records_names(p, v):
    """The perception records of the learned model's store (Analysis ▸ Learned detection model), anonymised; a note
    when the store has none."""
    from . import perf_model as PM
    try:
        n = len(PM.store_for(p).records())
    except Exception:                                       # noqa: BLE001 — an unreadable store has no records
        n = 0
    return ['perception_records/perception_records.jsonl'] if n else ['perception_records/NOT_WRITTEN.txt']


def _perf_model_names(p, v):
    """The saved learned model (the page trains and saves it) on this variant: calibration and predictions; a note
    when there is no saved model or no visible camera."""
    from . import perf_model as PM
    if not os.path.isfile(PM.default_model_path()) or not any(c.visible for c in v.cameras):
        return ['perf_model/NOT_WRITTEN.txt']
    return ['perf_model/perf_model.json', 'perf_model/perf_model_calibration.csv',
            'perf_model/perf_model_predictions.csv']


def _foundation_why(p) -> str:
    from . import foundation_range as FR
    st = FR.settings_of(p)
    if st.source == 'sweep':
        return ('the range sweep drives CARLA: run it on Simulate ▸ Foundation models (an export reads recordings '
                'only).')
    if not st.recordings:
        return 'no recording chosen: add CARLA drives with ground truth on Simulate ▸ Foundation models.'
    try:
        FR._check_models(st, verify=False)
    except (ValueError, FileNotFoundError) as e:
        return str(e)
    return ''


def _foundation_names(p, v):
    if _foundation_why(p):
        return []
    return [f'foundation_range/{n}' for n in ('foundation_range.json', 'foundation_range.csv',
                                              'foundation_trials.csv')]


def _robust_why(p) -> str:
    from . import detection as DT
    from . import detection_eval as DE
    from . import robust_perception as RB
    from .groundtruth import INDEX
    st = RB.settings_of(p)
    if not st.recordings:
        return 'no recording chosen: add CARLA drives with ground truth on Simulate ▸ Robust perception.'
    if not all(os.path.isfile(os.path.join(r, INDEX)) for r in st.recordings):
        return 'a recording has no ground truth (ground_truth/index.json).'
    if st.detect and not DT.status(DE.settings_of(p).model)['verified']:
        return 'the detector model is not downloaded: Simulate ▸ Detection quality ▸ Download.'
    return ''


def _robust_names(p, v):
    if _robust_why(p):
        return []
    from . import robust_perception as RB
    n = len(RB.settings_of(p).recordings)
    return [f'robust_perception/{x}' for x in ('robust_perception.json', 'robust_perception_regions.csv',
                                               'robust_perception_sensitivity.csv')] + \
        [f'robust_perception/robust_perception_{i + 1}.png' for i in range(n)]


def _redrive_names(p, v):
    """With a recorded drive chosen on Simulate ▸ Log replay and PyTorch: the Re-drive tab's report (the reconstruction
    and the confidence calibration run when exported, as the log replay's)."""
    from . import splat_reproject as SP
    st = SP.settings_of(p)
    if not st.drive or not SP.is_drive(st.drive) or SP.torch_missing():
        return []
    return [f'redrive/{n}' for n in ('redrive.json', 'redrive_cameras.csv', 'redrive_regions.csv')]


def _risk_names(p, v):
    from . import risk_coverage as RC
    if not any(c.visible for c in v.cameras):
        return []
    return [f'risk_coverage/{n}' for n in ('risk_coverage.json', 'risk_coverage_regions.csv',
                                           'risk_coverage_weights.csv')] + \
        [f'risk_coverage/risk_coverage_{c}.png' for c in RC.CLASSES]


def _design_names(p, v):
    """The design agent (Analysis ▸ Design agent) on the accepted requirements: run when exported (minutes)."""
    from . import rig_designer as RD
    if not RD.settings_of(p).items() or not any(c.visible for c in v.cameras):
        return []
    return [f'design_options/{n}' for n in RD.file_names(p)[:3]]
