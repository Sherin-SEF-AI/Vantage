"""What the assistant can look at and suggest: tools over a snapshot of the project and its analysis.

Every tool returns plain JSON in metres, degrees, m² and px/cm, in the ISO 8855 vehicle frame (x forward, y left,
z up, origin at the rear-axle centre on the ground). What leaves the machine: text summaries (camera poses, lens and
module names, analysis figures) and, with a provider that takes images (Claude), the pictures look draws from the
design itself (the coverage map of the analysis grid, a camera's synthetic view: assistant/vision.py), inside a
question the user sends. Never the vehicle model file, photos, recordings, point clouds or files.

The model cannot change the project, and no tool starts, stops or deletes anything. simulate_changes runs the
analysis on a modified copy; propose_changes does the same and hands the result to the UI as a Proposal, which the
user applies (one undo step) or discards. Runs (CARLA drives, campaigns, detection quality, critical targets in
CARLA, the live rig, experiments, sample datasets, studies, exports) are planned with propose_plan (the Copilot,
assistant/copilot.py): the user approves a plan before the app runs it. The read-only studies, simulate and compare
tools compute without writing."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

from ..core import sensor_modes as SM
from ..core.analysis import camera_frames
from ..core.lens import resolve
from ..core.project import mirror_props
from ..core.weather import IDS as _WEATHER_IDS

POSE = ('x', 'y', 'z', 'yaw', 'pitch', 'roll')
DELTAS = {'dx': 'x', 'dy': 'y', 'dz': 'z', 'dyaw': 'yaw', 'dpitch': 'pitch', 'droll': 'roll'}
METRICS = [  # key, label, unit, higher is better
    ('blind_m2', 'Blind ground', 'm²', False), ('covered_pct', 'Covered', '%', True),
    ('multi_pct', 'Seen by ≥ 2 cameras', '%', True), ('min_density', 'Minimum density', 'px/cm', True),
    ('min_ok_pct', 'Above minimum density', '%', True), ('in_focus_pct', 'In focus', '%', True)]
MAX_CHARS = 14000
# rows a page of a list-shaped result has by default (assistant/paging.py): what the tool returned before paging,
# or enough for the whole list of an ordinary project
ISSUES_PAGE, REGIONS_PAGE, CHECKS_PAGE, LOG_PAGE, LIBRARY_PAGE, VARIANTS_PAGE, STUDIES_PAGE = 60, 8, 150, 40, 100, 8, 70


@dataclass
class ToolContext:
    """Everything the tools read, gathered on the UI thread when a question is asked."""
    project: object                      # a snapshot (Project.snapshot())
    result: object | None                # AnalysisResult of the live project (may be a run behind)
    engine: object                       # an engine safe to use from the assistant's thread (Engine.share())
    issues: list = field(default_factory=list)
    mounts: dict = field(default_factory=dict)
    worst: tuple | None = None
    stitched: object | None = None       # StitchedObjects
    advice: object | None = None
    volume: object | None = None         # VolumeResult
    guidelines: dict | None = None
    selection: list = field(default_factory=list)   # selected camera tags
    page: str = ''
    revision: int = 0
    brief: str = ''                      # the user's project brief (requirements, notes)
    agent: bool = False                  # working towards a goal on its own (bigger budget, a plan)
    on_proposal: object = None           # callable(Proposal)
    on_plan: object = None               # callable(list of {'step', 'status'})
    on_ui: object = None                 # callable(dict): show something in the app (runs on the UI thread)
    on_status: object = None             # callable(str): progress of a long tool
    cancel: object = None                # threading.Event
    cache: dict = field(default_factory=dict)
    rig_health: dict | None = None       # the Live rig page's snapshot while it streams (core.rig_health)
    drive_log: dict | None = None        # the Drive-log check page's last result (core.drivelog.summary)
    asbuilt: dict | None = None          # the As-built check page's last result (core.asbuilt.summary)
    experiment: dict | None = None       # the Experiments page's last run (core.experiments.summary)
    detection: dict | None = None        # the Detection quality page's last result (core.detection_eval.summary)
    campaign: dict | None = None         # the Simulation campaigns page's last result (core.simcampaign.summary)
    critical_carla: dict | None = None   # the Critical targets in CARLA page's last result (core.critical_carla)
    splat: dict | None = None            # the Log replay page's last result (core.splat_reproject.summary)
    online_calib: dict | None = None     # the Online self-calibration page's last result (core.online_calib.summary)
    carla_live: dict | None = None       # the CARLA page's live rig panel (summary(): state, cameras, faults; no URLs)
    studies: dict = field(default_factory=dict)   # the round-14 pages' last results by page name (their summary())
    working_dir: str = ''                # where outputs go (workdir.get of the settings); never sent to the model
    on_study: object = None              # callable(name, result): a project file's session keeps run_study's result
    plan: object = None                  # the Copilot plan on screen (copilot.Plan), which a follow-up revises
    request: str = ''                    # the user's words this turn (recorded with a plan)
    provider: str = ''
    model: str = ''
    on_copilot: object = None            # callable(copilot.Plan): a proposed plan to show
    on_next: object = None               # callable(list of Recommendation): next-step chips to show under the answer
    on_log: object = None                # callable(dict): a design-log entry the model proposes (the user accepts it)
    vision: bool = False                 # the model takes images: look returns a picture (else its caption only)
    page_context: dict | None = None     # the open page: id, label, purpose, its state (assistant/page_guide.py)
    _proposals: int = 0

    def status(self, text):
        if self.on_status is not None:
            self.on_status(text)

    def cancelled(self):
        return self.cancel is not None and self.cancel.is_set()


@dataclass
class Proposal:
    id: int
    title: str
    rationale: str
    targets: dict                        # camera uid -> {prop: value} (partners' mirrored values included)
    rows: list                           # [{'kind', 'camera'/'label', 'slot', 'prop', 'before', 'after', 'unit', ...}]
    effects: list                        # [{'key', 'label', 'unit', 'before', 'after', 'better'}]
    issues_before: int
    issues_after: int
    revision: int
    before: dict                         # camera uid -> {prop: value} as it was when proposed (staleness check)
    seams: dict = field(default_factory=dict)            # 'uidA|uidB' -> angle deg (None: back to automatic)
    seams_before: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)         # 'min_density' | 'target_density' | 'roi_distance' -> value
    settings_before: dict = field(default_factory=dict)
    variant_uid: str = ''


# =========================================================================== helpers
def _r(v, n=3):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    if not math.isfinite(v):
        return None
    return round(v, n)


def _cams(p, visible_only=True):
    return [c for c in p.variant.cameras if c.visible or not visible_only]


def _by_tag(p, tag):
    t = str(tag or '').strip().lower()
    for c in p.variant.cameras:
        if c.tag.lower() == t:
            return c
    for c in p.variant.cameras:          # a name instead of a tag
        if c.name.lower() == t:
            return c
    return None


def _tags(p):
    return {c.uid: c.tag for c in p.variant.cameras}


def _fov(intr):
    """Horizontal and vertical field of view (degrees) inside the image circle."""
    lim = intr.max_theta
    _, th = intr.unproject(np.array([0.0, float(intr.width), intr.cx, intr.cx]),
                           np.array([intr.cy, intr.cy, 0.0, float(intr.height)]))
    th = np.minimum(np.asarray(th, float), lim)
    return math.degrees(th[0] + th[1]), math.degrees(th[2] + th[3])


def _vehicle_box(tc):
    vg = tc.engine.vehicle_geom(tc.project)
    if vg is None:
        return None, None
    lo, hi = vg.bbox
    return np.asarray(lo, float), np.asarray(hi, float)


def _where(tc, x, y):
    """'front-left corner', 'below the rear bumper', 'left front wheel arch', 'under the body' ...: the words the
    Issues list and look use (analysis.describe_location), 'under the body' only for a point inside the body's
    footprint on the analysis grid."""
    res = tc.result
    g = getattr(res, 'grid', None)
    if g is not None and getattr(g, 'body', None) is not None:
        i, j = int(math.floor((x - g.x0) / g.cell)), int(math.floor((y - g.y0) / g.cell))
        if 0 <= i < g.nx and 0 <= j < g.ny and bool(g.body[j, i]):
            return 'under the body'
    try:
        from ..core.analysis import describe_location
        return describe_location(x, y, tc.project)
    except Exception:                                # no measured vehicle: the bounding box, as before
        lo, hi = _vehicle_box(tc)
        if lo is None:
            return ''
        fx = 'front' if x > hi[0] else 'rear' if x < lo[0] else ''
        sy = 'left' if y > hi[1] else 'right' if y < lo[1] else ''
        return f'{fx}-{sy} corner' if fx and sy else fx or (f'{sy} side' if sy else 'under the body')


OWN_NOTES = set()                    # whole strings of Vantage's own that name the fence markers (the MCP note)
_FENCE = re.compile(r'<<<UNTRUSTED ([A-Za-z0-9 _.-]{1,40})>>>(.*?)<<<END UNTRUSTED \1>>>', re.S)


def _defuse_text(s: str) -> str:
    if '<<<' not in s and '>>>' not in s:
        return s
    from .agent import UNTRUSTED_NOTE
    if s == UNTRUSTED_NOTE or s in OWN_NOTES:       # Vantage's own sentences about the markers
        return s

    def plain(t):
        return t.replace('<<<', '‹‹‹').replace('>>>', '›››')
    out, pos = [], 0
    for m in _FENCE.finditer(s):
        if '<<<' in m.group(2) or '>>>' in m.group(2):
            continue                                # not a fence fence_untrusted wrote: rewritten with the rest
        out += [plain(s[pos:m.start()]), m.group(0)]
        pos = m.end()
    out.append(plain(s[pos:]))
    return ''.join(out)


def defuse(obj):
    """obj (a tool's result) with '<<<' and '>>>' rewritten in every string and key, except in the fences
    agent.fence_untrusted wrote: a name, a note or a file's text that a result carries can therefore neither close a
    fence nor open one that looks like Vantage's. What a result carries stays data either way (the system prompt
    says so of everything a tool returns); this keeps the markers themselves from being forged inside it."""
    if isinstance(obj, str):
        return _defuse_text(obj)
    if isinstance(obj, dict):
        return {(_defuse_text(k) if isinstance(k, str) else k): defuse(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [defuse(v) for v in obj]
    return obj


def dump(obj, cap=MAX_CHARS) -> str:
    """Compact JSON, cut down if it would flood the conversation (cap characters; None: whole). Always valid JSON: long
    lists are thinned first, and what still does not fit comes back as a string marked truncated. Whatever is cut is
    kept (assistant.paging.keep) and the result says exactly how to read all of it: read_more with the cursor it
    names. Fence markers in the result that Vantage did not write are rewritten first (defuse)."""
    if not (isinstance(obj, dict) and '_pictures' in obj):
        obj = defuse(obj)
    s = json.dumps(obj, separators=(',', ':'), ensure_ascii=False, default=str)
    if cap is None or len(s) <= cap:
        return s
    from . import paging as PG
    cur = PG.keep(s)
    how = f'read_more(cursor="{cur}") returns the whole result, {len(s):,} characters, in pieces'
    if isinstance(obj, dict):
        o = dict(obj)
        o['cut_short'] = f'the longest lists are cut short: {how}'
        for k, v in sorted(obj.items(), key=lambda kv: -len(json.dumps(kv[1], default=str))):
            if isinstance(v, list) and len(v) > 4:
                n = max(4, len(v) // 3)
                while True:                         # a third of the list, then halves, down to its first four rows
                    o[k] = v[:n] + [f'… {len(v) - n} more of {len(v)}: {how}']
                    s2 = json.dumps(o, separators=(',', ':'), ensure_ascii=False, default=str)
                    if len(s2) <= cap:
                        return s2
                    if n <= 4:
                        break
                    n = max(4, n // 2)
    note = (f'the result has {len(s):,} characters, more than the {cap:,} that fit: {how}; or ask for less (one '
            'item, a narrower scope, a smaller limit)')
    n = max(0, cap - 500)
    while True:                                     # the start of the text, quoted: escaping can lengthen it
        out = json.dumps({'truncated': True, 'note': note, 'next_cursor': cur, 'start': s[:n]}, separators=(',', ':'),
                         ensure_ascii=False)
        if len(out) <= cap or n == 0:
            return out
        n = max(0, n - (len(out) - cap) - 16)


def read_more(tc, cursor='', limit=None, **_):
    """The next piece of a result that was too long for one answer (assistant.paging.more)."""
    from . import paging as PG
    return PG.more(cursor, limit)


# =========================================================================== read tools
def get_overview(tc, **_):
    p = tc.project
    lo, hi = _vehicle_box(tc)
    wc = p.vehicle.wheel_centres or {}
    wb = abs(wc['FL'][0] - wc['RL'][0]) if 'FL' in wc and 'RL' in wc else None
    track = abs(wc['FL'][1] - wc['FR'][1]) if 'FL' in wc and 'FR' in wc else None
    tags = _tags(p)
    cams = []
    for c in p.variant.cameras:
        lens, mod = p.lens_for(c), p.module_for(c)
        intr = resolve(mod, lens)
        h, v = _fov(intr)
        cams.append({'tag': c.tag, 'name': c.name, 'visible': c.visible, 'locked': c.locked,
                     'x': _r(c.x), 'y': _r(c.y), 'z': _r(c.z), 'yaw': _r(c.yaw, 1), 'pitch': _r(c.pitch, 1),
                     'roll': _r(c.roll, 1), 'module': mod.name, 'lens': lens.name, 'projection': intr.projection,
                     'hfov_deg': _r(h, 1), 'vfov_deg': _r(v, 1), 'unit_calibration': bool(c.calib),
                     'mirrored_with': tags.get(c.link_uid) or None, 'port': c.port or None,
                     # the sensor mode (core.sensor_modes): None = the full frame
                     'mode': f'{c.mode_id} ({mod.width_px} × {mod.height_px})' if mod.window else None})
    a = p.analysis
    res = tc.result
    return {
        'project': p.name, 'variant': p.variant.name, 'variants': [v.name for v in p.variants],
        'vehicle': {'name': p.vehicle.name,
                    'length_m': _r(hi[0] - lo[0]) if lo is not None else None,
                    'width_m': _r(hi[1] - lo[1]) if lo is not None else None,
                    'height_m': _r(hi[2] - lo[2]) if lo is not None else None,
                    'front_x': _r(hi[0]) if lo is not None else None, 'rear_x': _r(lo[0]) if lo is not None else None,
                    'wheelbase_m': _r(wb), 'track_m': _r(track)},
        'cameras': cams,
        'rig': [{'name': q.name, 'kind': q.kind, 'x': _r(q.x), 'y': _r(q.y), 'z': _r(q.z),
                 'size_m': {'length': _r(q.length), 'width': _r(q.width), 'height': _r(q.height)} if q.kind == 'box' else
                 {'radius': _r(q.radius), ('height' if q.kind == 'cylinder' else 'length'):
                  _r(q.height if q.kind == 'cylinder' else q.length)},
                 'yaw': _r(q.yaw, 1), 'occludes': q.occludes, 'mountable': q.mountable, 'visible': q.visible}
                for q in getattr(p, 'rig', ())],
        'sensors': [_sensor_row(p, s) for s in p.variant.sensors],
        'roi': {'mode': p.roi.mode, 'distance_m': _r(p.roi.distance), 'measured_from': p.roi.measured_from},
        'analysis': {'ground_cell_m': _r(a.cell_m), 'min_density_px_cm': _r(a.min_density, 2),
                     'target_density_px_cm': _r(a.target_density, 2), 'evaluated_at': a.obstacle_mode,
                     'height_m': _r(res.z) if res is not None else None},
        'selected_cameras': tc.selection, 'open_page': tc.page,
        'frame': 'ISO 8855: x forward, y left, z up; origin rear-axle centre on the ground; yaw + left, pitch + down',
    }


def _sensor_row(p, s) -> dict:
    """A lidar, radar, GNSS antenna or IMU for the model: pose, product and field (no network addresses)."""
    m = p.sensor_model_for(s)
    d = {'tag': s.tag, 'kind': s.kind, 'model': f'{m.vendor} {m.name}'.strip(), 'visible': s.visible,
         'x': _r(s.x), 'y': _r(s.y), 'z': _r(s.z), 'yaw': _r(s.yaw, 1), 'pitch': _r(s.pitch, 1), 'roll': _r(s.roll, 1)}
    if m.is_lidar:
        lo, hi = m.v_fov()
        d.update(channels=m.n_channels(), elevation_deg=[_r(lo, 2), _r(hi, 2)], horizontal_fov_deg=_r(m.h_fov, 1),
                 azimuth_step_deg=_r(m.h_res, 4), rate_hz=_r(m.rate_hz, 2), range_10pct_m=_r(m.range_m, 1),
                 points_per_s=int(m.pps()), scan=m.scan)
        if m.spinning:
            d.update(rotation=m.rotation, sync_phase_deg=_r(s.phase_deg, 1))
    elif m.kind == 'gnss':
        d.update(elevation_mask_deg=_r(m.mask_deg, 1), position='phase centre')
    elif m.kind == 'imu':
        d.update(rate_hz=_r(m.rate_hz, 1), antenna_inputs=m.antennas, position='centre of the IMU axes')
        if m.heading_sigma_deg > 0:
            d.update(heading_sigma_deg=_r(m.heading_sigma_deg, 3), heading_baseline_m=_r(m.heading_baseline_m, 2))
        if m.pos_sigma_cm > 0:
            d['rtk_position_sigma_cm'] = _r(m.pos_sigma_cm, 2)
        if m.attitude_sigma_deg > 0:
            d['roll_pitch_sigma_deg'] = _r(m.attitude_sigma_deg, 4)
    else:
        d['zones'] = [{'range_car_m': _r(r, 1), 'azimuth_half_deg': _r(a, 1), 'elevation_half_deg': _r(e, 1)}
                      for r, a, e in m.zones]
    return d


def get_coverage(tc, **_):
    res = tc.result
    if res is None:
        return {'error': 'No analysis result yet (the vehicle or the ROI may be missing).'}
    p = tc.project
    tags = _tags(p)
    m = res.metrics
    per = []
    for ce in res.cams:
        d = res.per_cam.get(ce.uid, {})
        per.append({'camera': ce.tag, 'seen_m2': _r(d.get('seen_m2'), 2), 'only_this_camera_m2': _r(d.get('unique_m2'), 2),
                    'best_camera_m2': _r(d.get('best_m2'), 2), 'min_density_where_best': _r(d.get('min_dens'), 2),
                    'blind_if_removed_m2': _r(d.get('if_removed_blind'), 2),
                    'below_min_if_removed_m2': _r(d.get('if_removed_below'), 2),
                    'overlap_m2': {tags.get(u, u): _r(v, 2) for u, v in sorted(d.get('overlaps', {}).items(),
                                                                                 key=lambda kv: -kv[1])[:4]}})
    out = {'roi_area_m2': _r(m.get('roi_area'), 2), 'blind_m2': _r(m.get('blind_m2'), 3),
           'covered_pct': _r(m.get('covered_pct'), 2), 'seen_by_2_or_more_pct': _r(m.get('multi_pct'), 2),
           'min_density_px_cm': _r(m.get('min_density'), 2), 'in_focus_pct': _r(m.get('in_focus_pct'), 2),
           # (2 decimals, as batch --analyse, the report and edit_project: 99.99 % is not 100 % with ground blind)
           'above_min_density_pct': _r(m.get('min_ok_pct'), 2), 'above_target_density_pct': _r(m.get('target_ok_pct'), 2),
           'evaluated_height_m': _r(m.get('z')), 'cell_m': _r(m.get('cell')), 'per_camera': per}
    if tc.worst and tc.worst[1]:
        b, uid, pert = tc.worst
        out['worst_single_camera_error'] = {'blind_m2': _r(b, 3), 'camera': tags.get(uid, uid), 'perturbation': str(pert),
                                            'tolerance': {'deg': p.analysis.tol_deg, 'mm': p.analysis.tol_mm}}
    return out


def get_issues(tc, cursor=None, limit=None, **_):
    from . import paging as PG
    tags = _tags(tc.project)
    rows = [{'severity': i.severity, 'message': i.message, 'objects': i.objects,
             'cameras': [tags.get(u, u) for u in i.uids],
             'where': [_r(v) for v in i.where] if i.where else None} for i in tc.issues]     # the Issues list's order
    return PG.paged({'count': len(rows)}, 'issues', rows, cursor, limit, ISSUES_PAGE)


def get_camera(tc, camera='', **_):
    p = tc.project
    c = _by_tag(p, camera)
    if c is None:
        return {'error': f'No camera {camera!r}. Cameras: {", ".join(x.tag for x in p.variant.cameras)}.'}
    ov = next(x for x in get_overview(tc)['cameras'] if x['tag'] == c.tag)
    intr = resolve(p.module_for(c), p.lens_for(c))
    lens, mod = p.lens_for(c), p.module_for(c)
    out = {**ov, 'sensor': {'width_px': intr.width, 'height_px': intr.height, 'pixel_um': _r(mod.pixel_um, 2)},
           'lens_model': {'focal_mm': _r(intr.f_mm, 3), 'max_half_angle_deg': _r(math.degrees(intr.max_theta), 1),
                          'aspect_fy_fx': _r(intr.aspect, 4), 'focus_m': [_r(intr.focus_near, 2), _r(intr.focus_far, 2)]},
           'library_lens_id': lens.id, 'mode': SM.describe(p, c)}
    mi = tc.mounts.get(c.uid)
    if mi is not None:
        out['mount'] = {'surface': mi.surface, 'zone': mi.zone_kind or None, 'gap_to_body_mm': _r(mi.gap_mm, 1),
                        'edge_clearance_mm': _r(mi.edge_mm, 1), 'off_the_body': bool(mi.floating)}
    res = tc.result
    if res is not None:
        cov = get_coverage(tc)
        out['coverage'] = next((x for x in cov.get('per_camera', []) if x['camera'] == c.tag), None)
        tags = _tags(p)
        out['seams'] = [{'with': tags.get(s.b if s.a == c.uid else s.a), 'angle_deg': _r(s.angle, 1),
                         'density_px_cm': _r(s.density, 2)} for s in res.seams if c.uid in (s.a, s.b)]
        ce = next((e for e in res.cams if e.uid == c.uid), None)
        if ce is not None and ce.vis.any():
            g = res.grid
            jj, ii = np.nonzero(ce.vis & g.roi)
            if len(jj):
                r = np.hypot(g.xs[ii] - c.x, g.ys[jj] - c.y)
                out['ground_reach_m'] = {'nearest': _r(r.min(), 2), 'farthest_in_roi': _r(r.max(), 2)}
    out['issues'] = [i.message for i in tc.issues if c.uid in i.uids]
    return out


def _blocker(vg, o, d) -> str:
    """What the ray meets first: 'the body' or a named rig part."""
    m = vg.occ_mesh
    _, f = m.raycast(o[None], d[None])
    part = m.parts[int(m.face_part[f[0]])] if f[0] >= 0 and m.parts else None
    return f'the rig part "{part.name}"' if part is not None and part.material == 'rig' else 'the body'


def _explain(tc, P):
    p, eng = tc.project, tc.engine
    vg = eng.vehicle_geom(p)
    rows = []
    for c in _cams(p):
        intr = resolve(p.module_for(c), p.lens_for(c))
        _, W2O = camera_frames(c)
        d = P - c.pos()
        dist = float(np.linalg.norm(d))
        opt = W2O @ d
        u, v, th, ok = intr.project_dirs(opt[None])
        u, v, th = float(u[0]), float(v[0]), float(th[0])
        row = {'camera': c.tag, 'range_m': _r(dist, 2), 'off_axis_deg': _r(math.degrees(th), 1)}
        if th > intr.max_theta:
            row.update(seen=False, reason='outside the lens field of view',
                       detail=f'{math.degrees(th):.0f}° off axis; this lens reaches {math.degrees(intr.max_theta):.0f}°')
        elif intr.projection == 'rectilinear' and opt[2] <= 1e-6:
            row.update(seen=False, reason='behind the camera')
        elif not (0 <= u <= intr.width and 0 <= v <= intr.height):
            edge = ('left' if u < 0 else 'right') if not 0 <= u <= intr.width else ('top' if v < 0 else 'bottom')
            row.update(seen=False, reason='outside the image frame', detail=f'past the {edge} edge of the sensor')
        else:
            depth = np.inf
            if vg is not None:
                depth = float(eng.cube(c.pos()).lookup(d[None])[0][0])
            if depth < dist - (0.02 + 0.01 * dist):
                from ..core import housings as HS
                th, who = HS.nearest(p, c.pos(), (d / dist)[None])
                if who[0] is not None and th[0] <= depth + 0.05:      # the cube map's nearest is a housing
                    row.update(seen=False, reason=f'hidden by {who[0].label}',
                               detail=f'{who[0].label} is {th[0]:.2f} m along the ray, the point {dist:.2f} m')
                else:
                    row.update(seen=False, reason='hidden by the body',
                               detail=f'{_blocker(vg, c.pos(), d / dist)} is {depth:.2f} m along the ray, '
                                      f'the point {dist:.2f} m')
            else:
                dens = float(intr.density_px_per_cm(th, dist))
                row.update(seen=True, density_px_cm=_r(dens, 2), pixel=[_r(u, 0), _r(v, 0)],
                           in_focus=bool(intr.focus_near <= dist <= intr.focus_far))
        rows.append(row)
    return rows


def explain_point(tc, x=0.0, y=0.0, z=0.0, **_):
    try:
        P = np.array([float(x), float(y), float(z)])
    except (TypeError, ValueError):
        return {'error': 'x, y and z must be numbers (metres).'}
    if not np.isfinite(P).all():
        return {'error': 'x, y and z must be finite.'}
    rows = _explain(tc, P)
    seen = [r for r in rows if r.get('seen')]
    out = {'point': [_r(v) for v in P], 'where': _where(tc, P[0], P[1]), 'seen_by': [r['camera'] for r in seen],
           'cameras': rows}
    res = tc.result
    if res is not None and abs(P[2] - res.z) < 1e-6:
        cc = res.grid.cell_of(P[0], P[1])
        if cc is not None:
            i, j = cc
            out['in_roi'] = bool(res.grid.roi[j, i])
            out['distance_to_body_m'] = _r(res.grid.dist[j, i], 2)
    if seen:
        best = max(seen, key=lambda r: r['density_px_cm'])
        out['best_camera'] = best['camera']
        out['best_density_px_cm'] = best['density_px_cm']
    return out


def _regions(tc, mask, min_area, limit, offset=0, count=None):
    """The connected regions of mask of at least min_area, largest first (ties: the first found), rows offset to
    offset + limit; count (a list) gets how many there are in all."""
    from scipy import ndimage
    res = tc.result
    g = res.grid
    a = g.cell ** 2
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        if count is not None:
            count.append(0)
        return []
    sizes = np.bincount(lab.ravel())[1:]
    order = [int(k) for k in np.argsort(-sizes, kind='stable') if float(sizes[k] * a) >= min_area]
    if count is not None:
        count.append(len(order))
    out = []
    for k in order[offset:offset + limit]:
        area = float(sizes[k] * a)
        jj, ii = np.nonzero(lab == k + 1)
        xs, ys = g.xs[ii], g.ys[jj]
        cx, cy = float(xs.mean()), float(ys.mean())
        q = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))       # a cell of the region nearest its centre
        px, py = float(xs[q]), float(ys[q])
        why = _explain(tc, np.array([px, py, float(res.z)]))
        out.append({'area_m2': _r(area, 3), 'centre': [_r(cx, 2), _r(cy, 2)], 'where': _where(tc, cx, cy),
                    'extent': {'x': [_r(xs.min(), 2), _r(xs.max(), 2)], 'y': [_r(ys.min(), 2), _r(ys.max(), 2)]},
                    'distance_to_body_m': [_r(g.dist[jj, ii].min(), 2), _r(g.dist[jj, ii].max(), 2)],
                    'sample_point': [_r(px, 2), _r(py, 2)],
                    'per_camera_at_sample': {r['camera']: (f"seen, {r['density_px_cm']} px/cm" if r.get('seen')
                                                           else r['reason']) for r in why}})
    return out


def find_blind_regions(tc, min_area_m2=0.002, cursor=None, limit=None, **_):
    """The blind regions (largest first, 8 a page) and the first regions below the minimum density. cursor and limit
    page the blind regions; the low-density ones are counted (below_min_density_regions_total)."""
    from . import paging as PG
    res = tc.result
    if res is None:
        return {'error': 'No analysis result yet.'}
    g = res.grid
    try:
        min_area = max(0.0, float(min_area_m2))
    except (TypeError, ValueError):
        min_area = 0.002
    try:                                            # the offsets only: a region is explained when it is on the page
        off, size = PG.window(cursor, limit, REGIONS_PAGE, 50)
    except PG.CursorError as e:
        return {'error': str(e)}
    blind = g.roi & (res.count == 0)
    low = g.roi & (res.count > 0) & (res.best_dens < tc.project.analysis.min_density)
    nb, nl = [], []
    rows = _regions(tc, blind, min_area, size, off, nb)
    out = {'evaluated_height_m': _r(res.z), 'blind_total_m2': _r(blind.sum() * g.cell ** 2, 3),
           'blind_regions': rows, 'total': nb[0], 'next_cursor': str(off + size) if off + size < nb[0] else None,
           'below_min_density_total_m2': _r(low.sum() * g.cell ** 2, 3),
           'below_min_density_regions': _regions(tc, low, max(min_area, 0.01), 5, 0, nl),
           'below_min_density_regions_total': nl[0],
           'min_density_px_cm': tc.project.analysis.min_density}
    if out['next_cursor']:
        out['more'] = f'{nb[0] - off - size} more blind regions: call again with cursor="{out["next_cursor"]}"'
    if nl[0] > 5:
        out['below_min_density_more'] = (f'the 5 largest of {nl[0]} regions below the minimum density; look '
                                         '(view top, layer density) shows them all')
    return out


def stitched_for(tc, p, res, key):
    """Objects in the stitched view (core.stitched_objects) of project p analysed as res, with the project's object
    and the map the Stitch seams page shows; cached in tc.cache under key (None without a result or when cancelled)."""
    ck = ('stitched', key)
    if ck not in tc.cache:
        from ..core import stitched_objects as so
        sres = None
        if res is not None:
            tc.status('Objects in the stitched view…')
            tc.engine.vehicle_geom(p)
            sres = so.analyse(p, tc.engine, res, cancel=tc.cancel)
        tc.cache[ck] = sres
    return tc.cache[ck]


def _seam_rows(p, res, sres) -> list:
    """Each seam as get_seams lists it: cameras, angle, placement, density along it, where the object vanishes."""
    tags = _tags(p)
    van = {(x['a'], x['b']): x['vanish_m2'] for x in sres.seams} if sres is not None else {}
    out = []
    for s in res.seams:
        row = {'between': [tags.get(s.a, s.a), tags.get(s.b, s.b)], 'angle_deg': _r(s.angle, 1),
               'placed': 'automatic' if s.auto else 'by hand', 'density_px_cm': _r(s.density, 2)}
        if (s.a, s.b) in van:
            row['object_vanishes_m2'] = _r(van[(s.a, s.b)], 3)
        out.append(row)
    return out


def _stitched_issue(sres):
    from ..core import stitched_objects as so
    return so.issue(sres) if sres is not None else None


def stitched_compare(p0, r0, s0, p1, r1, s1) -> dict:
    """The stitched view before and after a change (simulate_changes, edit_project): per seam [before, after] of its
    angle, placement, density and the area where the object vanishes at it; the totals; the stitched-view issue."""
    def pair(s):
        return frozenset((s.a, s.b))
    t0, t1 = _tags(p0), _tags(p1)
    m0 = {pair(s): s for s in r0.seams} if r0 is not None else {}
    m1 = {pair(s): s for s in r1.seams} if r1 is not None else {}
    v0 = {frozenset((x['a'], x['b'])): x['vanish_m2'] for x in s0.seams} if s0 is not None else {}
    v1 = {frozenset((x['a'], x['b'])): x['vanish_m2'] for x in s1.seams} if s1 is not None else {}
    keys = list(m1) + [k for k in m0 if k not in m1]
    rows = []
    for k in keys:
        a, b = m0.get(k), m1.get(k)
        s, tg = (b, t1) if b is not None else (a, t0)
        rows.append({'between': [tg.get(s.a, s.a), tg.get(s.b, s.b)],
                     'angle_deg': [_r(a.angle, 1) if a else None, _r(b.angle, 1) if b else None],
                     'placed': [('automatic' if a.auto else 'by hand') if a else None,
                                ('automatic' if b.auto else 'by hand') if b else None],
                     'density_px_cm': [_r(a.density, 2) if a else None, _r(b.density, 2) if b else None],
                     'object_vanishes_m2': [_r(v0[k], 3) if k in v0 else None, _r(v1[k], 3) if k in v1 else None]})
    out = {'object': (s1 or s0).settings.label if (s1 or s0) is not None else None, 'seams': rows}
    for name, key in (('object_vanishes_m2', 'vanish_m2'), ('cut_off_m2', 'cut_m2'),
                      ('ground_below_min_density_m2', 'ground_low_m2')):
        out[name] = [_r(s.metrics[key], 3) if s is not None else None for s in (s0, s1)]
    i0, i1 = _stitched_issue(s0), _stitched_issue(s1)
    a, b = (i0.message if i0 else None), (i1.message if i1 else None)
    out['issue'] = {'before': a, 'after': b,
                    'change': ('none' if a is None and b is None else 'resolved' if b is None else 'new' if a is None
                               else 'unchanged' if a == b else 'changed')}
    return out


def _advice(tc, p, res):
    """The Stitch seams page's Suggest seams (core.stitched_objects.advise): the window's own when it has one."""
    if 'advice' not in tc.cache:
        from ..core import stitched_objects as so
        adv = tc.advice
        if adv is None and res is not None and res.seams:
            tc.status('Searching seam angles…')
            tc.engine.vehicle_geom(p)
            adv = so.advise(p, tc.engine, res, cancel=tc.cancel)
        tc.cache['advice'] = adv
    return tc.cache['advice']


def get_seams(tc, advise=True, **_):
    res = tc.result
    if res is None:
        return {'error': 'No analysis result yet.'}
    p = tc.project
    tags = _tags(p)
    sres = stitched_for(tc, p, res, 'now')
    out = {'seams': _seam_rows(p, res, sres)}
    if sres is not None:
        iss = _stitched_issue(sres)
        out.update({'object': sres.settings.label, 'object_vanishes_m2': _r(sres.metrics['vanish_m2'], 3),
                    'cut_off_m2': _r(sres.metrics['cut_m2'], 3), 'map_cell_m': _r(sres.cell, 3),
                    'issue': iss.message if iss else None})
    adv = _advice(tc, p, res) if advise is not False and res.seams else None
    if adv is not None:
        by = {(x.a, x.b): x for x in adv.seams}
        for s, row in zip(res.seams, out['seams']):
            x = by.get((s.a, s.b))
            if x is None:
                continue
            row['advised_angle_deg'] = _r(x.best, 1)
            row['advice'] = 'move' if x.moved else 'keep'
            if x.tried:
                row['tried'] = [[_r(t[0], 1), _r(t[1], 3), _r(t[2], 3)] for t in x.tried]
        moves = [x for x in adv.seams if x.moved]
        out['seam_advice'] = {
            'vanish_m2_now': _r(adv.vanish_now, 3), 'vanish_m2_after': _r(adv.vanish_after, 3),
            'ground_below_min_density_m2_now': _r(adv.ground_low_now, 3),
            'ground_below_min_density_m2_after': _r(adv.ground_low_after, 3),
            'edit_project_ops': [{'op': 'set', 'target': 'seam', 'id': f'{tags.get(x.a)}|{tags.get(x.b)}',
                                  'props': {'angle_deg': _r(x.best, 1)}} for x in moves],
            'propose_changes_seams': [{'between': [tags.get(x.a), tags.get(x.b)], 'angle_deg': _r(x.best, 1)}
                                      for x in moves],
            'note': ('the Stitch seams page\'s Suggest seams: each seam, worst first, tried within ±15° (2.5° steps, '
                     'then 0.5°) and moved where the object vanishes on less ground without more ground below the '
                     'minimum density, on a 10 cm map. tried: [angle, total vanish m², ground below the minimum '
                     'density m²] with that seam there and the seams searched before it at their advised angles; an '
                     'angle that leaves more ground below the minimum density than now is not advised. No moves: no '
                     'angle within ±15° does better.')}
    out['azimuth'] = 'degrees about the body centre, counter-clockwise from +x (forward)'
    out['centre'] = [_r(v) for v in res.centre]
    return out


def get_page_context(tc, **_):
    """The page the user is on (gathered on the UI thread when the question was asked): what it is for, what it needs,
    how far the user got with it (never run, stale, running, its result's figures and findings), the pages before and
    after it in the workflow, and the actions the app recommends there."""
    pc = getattr(tc, 'page_context', None)
    if not pc:
        return {'page': tc.page or None, 'note': 'No page context was gathered (the question did not come from the '
                                                 'app window).'}
    return pc


def study_readers() -> dict:
    """{name: (study id, tool name)} for every name get_studies(study=…) answers to, from the registry
    (core.studies): a study's id and aliases, and its reader's name with and without get_. Only studies whose
    registry entry names a reader tool that exists here."""
    from ..core import studies as ST
    out = {}
    for s in ST.all():
        if not s.tool or s.tool not in BY_NAME:
            continue
        for n in (s.id,) + tuple(s.aliases) + (s.tool, s.tool[4:] if s.tool.startswith('get_') else s.tool):
            out.setdefault(n, (s.id, s.tool))
    return out


def reader_name(tool: str) -> str:
    """The name get_studies takes for a reader tool: 'get_sync_plan' -> 'sync_plan'."""
    return tool[4:] if tool.startswith('get_') else tool


def _study_index(cursor, limit):
    """Every study with a reader, in the registry's order: what get_studies(study="list") returns."""
    from ..core import studies as ST
    from . import paging as PG
    rows = []
    for s in ST.all():
        t = BY_NAME.get(s.tool or '')
        if t is None:
            continue
        rows.append({'study': reader_name(t.name), 'label': s.label, 'page': s.page, 'reader': t.name,
                     'about': t.description,
                     'arguments': {k: v.get('description', v.get('type', '')) for k, v in t.params.items()},
                     'needs': list(s._needs)})                    # noqa: SLF001 — what the table states, no import
    return PG.paged({'note': 'get_studies(study=NAME) returns what the reader returns. A reader with arguments other '
                             'than variant, cursor and limit is a tool of its own (its name is in reader).'},
                    'studies', rows, cursor, limit, STUDIES_PAGE)


def _read_study(tc, study, variant, cursor, limit):
    """One study through its reader tool, as get_<name> returns it."""
    from ..core import studies as ST
    name = str(study).strip()
    hit = study_readers().get(name) or study_readers().get(name.lower())
    if hit is None:
        s = ST.get(name)
        if s is not None:                                         # a study, but nothing reads a stored result of it
            runs = [a for a in (s.id,) + tuple(s.aliases) if a in STUDIES]
            return {'error': f'{s.label} has no reader' + (f': run_study(study="{runs[0]}") computes it' if runs else
                                                           ': its page shows it, and run_batch runs it'),
                    'studies': 'get_studies(study="list") lists the studies with a reader'}
        return {'error': f'no study {name[:60]!r}', 'studies': sorted({reader_name(t) for _, t in
                                                                      study_readers().values()})}
    t = BY_NAME[hit[1]]
    args = {k: v for k, v in (('variant', variant), ('cursor', cursor), ('limit', limit)) if v is not None}
    extra = [k for k in args if k not in t.params]
    if extra:
        return {'error': f'{reader_name(t.name)} takes no {", ".join(extra)}' +
                         (f' (it takes: {", ".join(t.params)})' if t.params else ' (it takes no arguments)')}
    return t.fn(tc, **args)


def get_studies(tc, study=None, variant=None, cursor=None, limit=None, **_):
    """Without study: the studies the window keeps (stitched view, blind volume, guidelines, worst single-camera
    error). study="list": every study with a reader. study=NAME: that study, as its get_<name> tool returns it."""
    if study is not None and str(study).strip():
        if str(study).strip().lower() == 'list':
            return _study_index(cursor, limit)
        return _read_study(tc, study, variant, cursor, limit)
    tags = _tags(tc.project)
    out = {}
    s = tc.stitched
    if s is not None:
        m = s.metrics
        out['objects_in_stitched_view'] = {
            'object_height_m': _r(s.settings.height, 2), 'vanish_threshold': _r(s.settings.threshold, 2),
            'vanishes_at_seams_m2': _r(m.get('vanish_m2'), 3), 'cut_off_m2': _r(m.get('cut_m2'), 3),
            'not_seen_m2': _r(m.get('blind_m2'), 3), 'mean_shown_fraction': _r(m.get('shown_mean'), 3),
            'hotspots': [{'centre': [_r(h.x, 2), _r(h.y, 2)], 'area_m2': _r(h.area_m2, 3), 'where': _where(tc, h.x, h.y),
                          'seam': list(s.seams[h.seam]['tags']) if 0 <= h.seam < len(s.seams) else None,
                          'seen_raw_by': h.seen_by} for h in s.hotspots[:6]],
            'meaning': 'the stitched top view projects everything onto the ground; a standing object vanishes where '
                       'both cameras smear it into the other camera\'s sector, and is cut off where its smear leaves '
                       'the view'}
        if tc.advice is not None and tc.advice.changes:
            out['objects_in_stitched_view']['seam_advice'] = {
                'vanish_now_m2': _r(tc.advice.vanish_now, 3), 'vanish_after_m2': _r(tc.advice.vanish_after, 3),
                'moves': [{'seam': [tags.get(x.a), tags.get(x.b)], 'from_deg': _r(x.angle, 1), 'to_deg': _r(x.best, 1)}
                          for x in tc.advice.seams if x.moved]}
    elif tc.on_study is not None:                   # a project file: no page runs the stitched study
        out['objects_in_stitched_view'] = ('not kept on a project file: run_study(study="stitched_objects") computes '
                                           'it each time')
    else:
        out['objects_in_stitched_view'] = 'not computed in the app yet: call run_study(study="stitched_objects")'
    v = tc.volume
    if v is not None:
        m = v.metrics
        out['blind_volume'] = {
            'blind_m3': _r(m.get('blind_m3'), 2), 'blind_pct_of_space': _r(m.get('blind_pct'), 1),
            'space_height_m': _r(m.get('height'), 2), 'ground_blind_m2': _r(m.get('ground_blind_m2'), 3),
            'covered_up_to_m': _r(m.get('covered_to_m'), 2), 'never_seen_at_any_height_m2': _r(m.get('never_seen_m2'), 3),
            'objects': {n: {'height_m': _r(o.get('height'), 2), 'undetected_m2': _r(o.get('undetected_m2'), 3),
                            'hides_up_to_m_from_body': _r(o.get('reach_m'), 2)} for n, o in m.get('objects', {}).items()}}
    else:
        out['blind_volume'] = ('not run for this revision yet: call run_study(study="blind_volume")'
                               if tc.on_study is not None else
                               'not run in the app yet: call run_study(study="blind_volume")')
    if tc.guidelines is not None:
        out['parking_guidelines'] = tc.guidelines
    if tc.worst and tc.worst[1]:
        b, uid, pert = tc.worst
        out['worst_single_camera_error'] = {'blind_m2': _r(b, 3), 'camera': tags.get(uid, uid), 'perturbation': str(pert)}
    return out


_URL_IN_TEXT = re.compile(r'[a-z][a-z0-9+.-]*://\S+', re.IGNORECASE)


def get_rig_health(tc, **_):
    h = tc.rig_health
    streams = getattr(tc.project, 'streams', {}) or {}
    if not h:
        from ..core.rig_health import describe
        return {'streaming': False,
                'note': 'not streaming: the health is measured on Calibrate ▸ Live rig… while it runs (Start)',
                'configured_streams': {c.tag: describe(streams.get(c.tag, '')) or 'none' for c in _cams(tc.project)}}
    keep = ('status', 'reasons', 'kind', 'fps', 'nominal_fps', 'jitter_ms', 'dropped', 'dropped_share', 'age_s', 'size',
            'expected_size', 'mean', 'clip_bright', 'clip_dark', 'sharpness', 'frozen_frames', 'drift_px', 'drift_checked',
            'drift_against')
    cams = {k: {f: (_r(v, 3) if isinstance(v, float) else v) for f, v in c.items() if f in keep}
            for k, c in h['cameras'].items()}
    for c in cams.values():                # a stream error names its URL: hosts and user names stay on this machine
        c['reasons'] = [_URL_IN_TEXT.sub('<stream URL>', r) for r in c.get('reasons', [])]
    rig = {k: (_r(v, 2) if isinstance(v, float) else v) for k, v in h['rig'].items()}
    return {'streaming': True, 'rig': rig, 'cameras': cams,
            'meaning': 'fps from frame arrival times; dropped = gaps longer than 1.5 frame intervals; sharpness = '
                       'variance of the Laplacian (low: blurred or covered lens); drift_px = median distance of the '
                       'planned body edge to the edge in the image, an indicator that a camera moved, not a '
                       'measurement (null with drift_checked: the body edge was not found in the image)'}


# =========================================================================== changes
def get_sync_plan(tc, **_):
    from ..core import timing as TM
    return {**TM.summary(TM.plan(tc.project)),
            'meaning': 'times in ms after the reference spinning lidar\'s sync pulse: when its sweep crosses each '
                       'camera\'s view, the trigger that centres the middle row\'s exposure on it, the misalignment of '
                       'each camera\'s trigger line (cameras with one sync letter fire together) and the vehicle\'s '
                       'travel in that time; suggested_groups is the best split over the available trigger lines. '
                       'Blur and skew are px for a static object at object_m while driving straight at speed_kmh. '
                       'The user applies groups and phases on the Sync and timing page.'}


def get_gnss_imu(tc, antenna=None, **_):
    from ..core import gnss as GN
    res = GN.run(tc.project, tc.engine)
    out = {**GN.summary(res),
           'meaning': 'per GNSS antenna the open share of the sky above its elevation mask (the body, the rig and the '
                      'other sensors traced; buildings not modelled), expected satellites (an even sky assumed), what '
                      'blocks it and near-field multipath; the dual-antenna heading baseline and its heading error; '
                      'the lever arms from the IMU to every antenna and sensor in mm (IMU frame); the 1-sigma position '
                      'error of every sensor\'s world pose; the user edits the settings on Analysis ▸ GNSS and IMU'}
    if antenna:
        a = res.antenna(str(antenna).strip())
        if a is None:
            out['error'] = f'no visible GNSS antenna {antenna}'
        else:
            out['antenna_detail'] = GN.to_doc(res)['antennas'][res.antennas.index(a)]
    return out


def get_sun_and_dirt(tc, lat=None, lon=None, start=None, end=None, hour_from=None, hour_to=None, **_):
    from ..core import exposure as XP
    over = {k: v for k, v in dict(lat=lat, lon=lon, start=start, end=end, hour_from=hour_from,
                                  hour_to=hour_to).items() if v is not None}
    st = XP.ExposureSettings.from_dict({**(tc.project.analysis.exposure or {}), **over})
    tc.status('Sun glare and dirt…')
    res = XP.run(tc.project, tc.engine, st, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**XP.summary(res), 'meaning': (
        'sun_in_image_pct: share of all driving time in the window with the sun inside the camera image (lens model, '
        'not hidden by the body); near_image_pct: within the flare margin outside it; low_sun_ahead_pct: in the image '
        'and low. Lidars: share with the sun inside the field (an indicator of solar background). dirt_score 0-1 is a '
        'heuristic (wheel spray, rear wake, frontal impact, lens attitude, height); radars matter less. Clear sky, '
        'flat horizon.')}


def get_fleet(tc, **_):
    from ..core import fleet as FL
    return {**FL.summary(FL.run(tc.project)),
            'meaning': 'the same rig on many vehicles: each vehicle\'s latest measured sensor poses against the plan '
                       '(verdict ok / adjust / re-mount), sensors drifting over time or that jumped, vehicles that '
                       'differ from the fleet median, and sensors the whole fleet has built off the plan'}


def get_brackets(tc, **_):
    from ..core import brackets as BR
    return {**BR.summary(BR.plan(tc.project, tc.engine)),
            'meaning': 'per camera whether a 3D-printed bracket can hold it at its planned pose: the mount (flat base '
                       'or tube clamp on a rig tube), the housing face the plate holds, the standoff and the standoff a '
                       'bracket needs where the housing would go into the surface, cameras too far from any surface; '
                       'base size, height and plate angle where it can. Meshes and the image, wall and stiffness checks '
                       'come from Analysis ▸ Mount brackets (Generate)'}


def get_sample_dataset(tc, **_):
    from ..core import dataset as DSET
    st = DSET.DatasetSettings.from_dict(tc.project.analysis.dataset)
    est = DSET.estimate(tc.project, st)
    return {'settings': st.to_dict(), 'estimate': {k: est.get(k) for k in (
                'ok', 'reason', 'frames', 'samples', 'keyframe_hz', 'images', 'sweeps', 'scans', 'bytes', 'seconds',
                'notes')},
            'meaning': 'what a synthetic sample drive with these settings would record: frames per nuScenes channel '
                       'and bag topic, keyframes, approximate size and time; a sample_dataset step of a plan '
                       '(propose_plan) writes it into the working folder once the user approves (or they use Export ▸ '
                       'Sample dataset): a nuScenes version folder and a ROS 2 bag. The scene is synthetic, for testing '
                       'pipelines, not for training'}


def get_drive_log_check(tc, **_):
    if not tc.drive_log:
        return {'checked': False, 'note': 'no drive log checked yet: Calibrate ▸ Drive-log check… (open a ROS 2 bag or '
                                         'a nuScenes folder, Run)'}
    return {'checked': True, **tc.drive_log,
            'meaning': 'a recorded drive against the plan: stream rates and drops, data rate against the recording '
                       'budget, camera trigger offsets against the lidar sweep (own error vs the lidar\'s phase), each '
                       'camera\'s rotation relative to the lidar from edge alignment (confidence, pinned-down axes), '
                       'IMU at rest and GNSS fix shares; stale = the plan changed since'}


def get_asbuilt_check(tc, **_):
    if not tc.asbuilt:
        return {'checked': False, 'note': 'no as-built check yet: Calibrate ▸ As-built check… (open a recording of the '
                                         'real rig, Run)'}
    return {'checked': True, **tc.asbuilt,
            'meaning': 'a recording of the real rig against the plan: per camera the vehicle\'s outline in its frames '
                       '(what stayed the same while driving) against the simulated one (IoU, mean outline distance), '
                       'the fitted pose correction with standard errors (axes the outline does not constrain left as '
                       'planned), the drive-log rotation against the lidar beside it and whether they agree, the '
                       'coverage figures plan vs as built, and the verdict (holds / holds with corrections / does not '
                       'hold / not checkable); stale = the plan changed since'}


def get_housings(tc, **_):
    from ..core import housings as HS
    tc.status('Housings in each camera\'s view…')
    res = HS.run(tc.project, tc.engine, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**HS.summary(res),
            'meaning': 'per camera the share of its image each other sensor housing or camera module covers (and where '
                       'in the image), and the ground coverage with the housings blocking and with the body and rig '
                       'alone; Analysis ▸ Housings block cameras switches them on or off'}


def get_suspension(tc, evaluate=False, **_):
    from ..core import suspension as SU
    if evaluate:
        tc.status('Load cases from the suspension…')
        res = SU.run(tc.project, tc.engine, cell=max(tc.project.analysis.cell_m, 0.1), cancel=tc.cancelled)
        if res is None:
            return {'error': 'cancelled'}
    else:
        res = SU.run(tc.project, images=False)
    return {**SU.summary(res),
            'meaning': 'static load cases from the suspension (typical values unless entered): each corner\'s drop '
                       'from kerb, the body\'s pitch (+ nose down) and roll (+ right side down), how far the cameras '
                       'and sensors move against the load they are calibrated at (what the calibration must absorb), '
                       'bump stops touched at static load and, with evaluate, the stitched view\'s seam ghost and '
                       'ground shift; the user edits it on Analysis ▸ Load cases'}


def get_calibration_observability(tc, verify_trials=0, **_):
    from ..core import observability as OB
    tc.status('Calibration observability…')
    res = OB.run(tc.project, tc.engine, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    try:
        n = int(verify_trials or 0)
    except (TypeError, ValueError):
        n = 0
    if n > 0:
        n = min(max(n, 5), 60)
        tc.status(f'Monte Carlo check, {n} trials…')
        if OB.monte_carlo(res, trials=n, cancel=tc.cancelled) is None:
            return {'error': 'cancelled'}
    return {**OB.summary(res),
            'meaning': '1σ of each camera\'s pose (yaw/pitch/roll °, x/y/z mm, vehicle frame) the planned boards give '
                       'through the installation check\'s joint solve (boards placed by hand to the placement σ), the '
                       'worst axis against the requirement, the weakest direction and the best suggestion; camera pairs '
                       'tied by a shared board; lidar–camera pairs from the lidar–camera calibration\'s board plan; '
                       'radars from the corner reflectors; lidar points per camera pixel. Predictions: verify_trials > 0 '
                       'checks them by Monte Carlo (about 4 s a trial). The page is Calibrate ▸ Calibration '
                       'observability'}


def get_cable_harness(tc, variant=None, **_):
    from ..core import harness as HN
    v = None
    if variant:
        v = next((x for i, x in enumerate(tc.project.variants)
                  if variant in (x.name, x.uid, str(i + 1))), None)
        if v is None:
            return {'error': f'no variant {variant!r}; variants: ' + ', '.join(x.name for x in tc.project.variants)}
    tc.status('Routing the cables…')
    res = HN.run(tc.project, tc.engine, variant=v, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**HN.summary(res),
            'meaning': 'every cable of the rig routed along the body to an entry point and the compute box: per run '
                       'the cable, destination, entry point, routed length against the Manhattan estimate and its '
                       'link\'s limit (share), the GNSS cables\' RF margin (dB) and the power pairs\' drop; totals by '
                       'cable type; findings. Limits are typical figures; used_everywhere says whether the routed '
                       'lengths replace the estimate in the Issues list and the power budget'}


def get_road_and_body_motion(tc, **_):
    from ..core import terrain as TR
    tc.status('Road and body motion…')
    res = TR.run(tc.project, tc.engine, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**TR.summary(res),
            'meaning': 'the road under the car (analysis.terrain primitives; flat ground when none) and what it '
                       'changes against flat ground: blind ground, how far the road ahead/behind stays in view, '
                       'when each bump or kerb is first seen as the car approaches (m) and by which camera, the '
                       'body\'s clearance; and per motion case (g: + accelerating, + turning left) the body\'s '
                       'pitch (+ nose down), roll (+ right side down) and heave against the calibration load, the '
                       'forward cameras\' horizon shift in px (+ down) and the stitched ground shift. Typical '
                       'suspension and motion figures unless entered; the user edits it on Analysis ▸ Road and '
                       'body motion'}


def get_thermal_and_vibration(tc, **_):
    from ..core import thermo_vib as TV
    tc.status('Thermal and vibration drift…')
    res = TV.run(tc.project, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**TV.summary(res),
            'meaning': 'how far the midday sun and the road move each camera and sensor from its calibration: the '
                       'hottest day of the exposure campaign hour by hour (each device\'s worst turn in degrees and '
                       'move in mm, camera-lidar and stereo pairs in px through the lens, against the calibration '
                       'tolerance), and on an ISO 8608 road each mount\'s first mode (Hz) against the body (1-2 Hz) '
                       'and wheel-hop (10-15 Hz) bands, its flex and blur; findings. Typical materials, finishes '
                       'and damping; the user edits it on Analysis ▸ Thermal and vibration drift'}


def get_clock_tree(tc, **_):
    from ..core import clock_tree as CT
    tc.status('Clock tree and time sync…')
    res = CT.run(tc.project, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**CT.summary(res),
            'meaning': 'the rig\'s time distribution (GNSS PPS, the gPTP grandmaster, the switch, the deserializers\' '
                       'FSYNC timers) simulated over the fault scenario as a seeded Monte Carlo: the grandmaster and '
                       'its holdover within the time budget (s), the worst camera–lidar timestamp error in 95 % of '
                       'frames (ms) and how far it moves lidar points in the camera images (px, 95 % of frames and '
                       'the worst frame) at the study\'s speed and yaw rate; findings. Typical oscillator and link '
                       'figures unless edited; the user edits it on Analysis ▸ Clock tree and time sync'}


def get_critical_targets(tc, envelopes=True, **_):
    from ..core import critical as CR
    if not any(t['enabled'] for t in CR.settings_of(tc.project).targets):
        return {'error': 'no critical targets: place them in Analysis ▸ Critical targets'}
    tc.status('Critical targets and mounting envelopes…')
    res = CR.run(tc.project, tc.engine, envelopes=bool(envelopes), cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**CR.summary(res),
            'meaning': 'per critical target the cameras that resolve it (pixels across its height, share seen, '
                       'focus), lidar points and radars; per camera how far its mount may be off on each axis '
                       'before a target is lost, the target that binds it, the joint share (all axes at once) and '
                       'whether it holds at the install tolerance'}


def get_materials(tc, **_):
    from ..core import materials as MT
    tc.status('Materials, glass and wipers…')
    res = MT.run(tc.project, tc.engine, cancel=tc.cancelled)
    if res is None:
        return {'error': 'cancelled'}
    return {**MT.summary(res),
            'meaning': 'per radar what it looks through, the two-way loss and the derated range per zone, and the '
                       'multipath risk; per camera behind glass the light passed, the apparent centre shift and the '
                       'dashboard glare; the wipers\' share of the windscreen and of each windscreen camera\'s view. '
                       'Material figures are typical literature values unless the parts were set on the page'}


def get_automation(tc, **_):
    from PyQt6.QtCore import QSettings
    from ..core import automation as AU
    return AU.overview(tc.project, commands=AU.CommandStore(QSettings('Vantage', 'Vantage')))


def get_experiment(tc, **_):
    if not tc.experiment:
        return {'error': 'no experiment run yet: set one up on Analysis ▸ Experiments and Run (or propose an '
                         'experiment step with propose_plan for the user to approve)'}
    return {**tc.experiment, 'meaning': _EXPERIMENT_MEANING}


_EXPERIMENT_MEANING = (
    'a designed experiment over the rig\'s design inputs: per response its range over the points, the factors ranked '
    'by what drives it (by = total Sobol index, Morris mu*, one-at-a-time swing, or main-effect range), the best point '
    '(the Pareto front\'s best on the first response, meeting the targets when they are set) and, for Monte Carlo, '
    'each response\'s mean, sd, 5/50/95th percentiles and share meeting its target; stale = the design changed since')


def run_validation(tc, models=None, quick=True, **_):
    """The validation suite (vantage.validation) on a copy of the project: every selected model's checks against
    their independent references."""
    from .. import validation as VA
    ms = [str(m) for m in (models or []) if str(m)]
    unknown = [m for m in ms if m not in VA.MODEL_IDS]
    if unknown:
        return {'error': f'unknown model {", ".join(unknown)}; models: {", ".join(VA.MODEL_IDS)}'}
    st = VA.ValidationSettings.from_dict({'models': ms, 'quick': bool(quick)})
    tc.status(f'Validating the models ({len(VA.specs(st))} checks)…')
    res = VA.run(tc.project, tc.engine, settings=st, cancel=tc.cancelled,
                 progress=lambda f: tc.status(f'Validating the models · {f * 100:.0f} %'))
    if res.cancelled:
        return {'error': 'cancelled'}
    return {**VA.summary(res),
            'meaning': 'each model checked against a reference that shares none of its code (closed forms, OpenCV, '
                       'ITU-R tables, published examples, exact ray casting, Monte Carlo): passed of checks, per model '
                       'passed/total, and each failed check\'s error against its tolerance. It shows the models '
                       'compute what their methods say; not that a model describes a real vehicle or sensor. Help ▸ '
                       'Validate the models writes the full report'}


def list_validation_checks(tc, models=None, cursor=None, limit=None, **_):
    from .. import validation as VA
    from . import paging as PG
    st = VA.ValidationSettings.from_dict({'models': [str(m) for m in (models or [])]})
    return PG.paged({'models': [{'id': m, 'title': t} for m, t, *_ in VA.MODELS]}, 'checks', VA.catalogue(st),
                    cursor, limit, CHECKS_PAGE)


def _result_file(tc, path):
    """A JSON file the user named, inside the working folder or the project's folder (never elsewhere), or None."""
    import os
    from .. import workdir
    if not path or not str(path).lower().endswith('.json'):
        return None
    # real paths (symbolic links followed) on both sides: a link inside the folder cannot lead out of it
    roots = [os.path.realpath(tc.working_dir or workdir.default())]
    if getattr(tc.project, 'path', ''):
        roots.append(os.path.dirname(os.path.realpath(tc.project.path)))
    p = str(path)
    cands = [p] if os.path.isabs(p) else [os.path.join(r, p) for r in roots]
    for c in cands:
        c = os.path.realpath(os.path.expanduser(c))
        try:
            inside = any(os.path.commonpath([c, r]) == r for r in roots)
        except ValueError:                  # another drive
            inside = False
        if inside and os.path.isfile(c):
            return c
    return None


def check_result(tc, path='', **_):
    """Where a result JSON came from and whether it still holds what Vantage wrote (core.provenance); reads the file's
    provenance block only, never runs the study."""
    import json as _json
    import os
    from .. import workdir
    from ..core import provenance as PV
    f = _result_file(tc, path)
    if f is None:
        return {'error': 'name a .json result inside the working folder or the project\'s folder (a path relative '
                         'to the working folder, e.g. tigor/exports/rig/extrinsics.json)'}
    if os.path.getsize(f) > 512 << 20:
        return {'error': 'the file is larger than 512 MB'}
    try:
        with open(f, encoding='utf-8') as fh:
            doc = _json.load(fh)
    except (OSError, ValueError) as e:
        return {'error': f'not a JSON file Vantage can read: {e}'}
    prov = doc.get(PV.KEY) if isinstance(doc, dict) else None
    shown = workdir.display(f, tc.working_dir or None)
    if not isinstance(prov, dict) or prov.get('schema') != PV.SCHEMA:
        return {'file': shown, 'provenance': False,
                'note': 'no provenance block: written by a Vantage without provenance blocks or by another program'}
    integ = PV.verify(doc)
    now = PV.block(tc.project, None, variant=tc.project.variant, study=prov.get('study'))
    rp, rv = prov.get('project') or {}, prov.get('variant') or {}
    from .agent import UNTRUSTED_NOTE, fence_untrusted

    def fenced(v, label):                   # what the file says: someone's names and command, data for the model
        return fence_untrusted(str(v)[:400], label, inline=True) if v not in (None, '') else v
    cmd = prov.get('command')
    return {'file': shown, 'provenance': True, 'schema': doc.get('schema'), 'study': prov.get('study'),
            'written_utc': prov.get('created_utc'), 'interface': prov.get('interface'),
            'vantage_then': (prov.get('vantage') or {}).get('version'), 'vantage_now': (now.get('vantage') or {}).get(
                'version'), 'project': fenced(rp.get('name'), 'project name'),
            'variant': fenced(rv.get('name'), 'variant name'),
            'command': fenced(' '.join(map(str, cmd)) if isinstance(cmd, list) else cmd, 'command'),
            'data_note': UNTRUSTED_NOTE, 'seeds': prov.get('seeds'),
            'intact': integ['ok'], 'same_project_as_open': (rp.get('sha256') == (now.get('project') or {}).get('sha256'))
            if rp else None,
            'differences_from_now': PV.differences(prov, now),
            'meaning': 'the result\'s provenance block: intact = its numbers are what Vantage wrote (its result hash '
                       'matches); differences_from_now = why re-running it here could give other numbers (version, '
                       'code, libraries, project section, variant, inputs). vantage PROJECT --reproduce FILE re-runs '
                       'it and compares every number'}


def get_sim_rig(tc, variant=None, **_):
    from ..core import simrig as SR
    v = None
    if variant:
        v = next((x for i, x in enumerate(tc.project.variants) if variant in (x.name, x.uid, str(i + 1))), None)
        if v is None:
            return {'error': f'no variant {variant!r}; variants: ' + ', '.join(x.name for x in tc.project.variants)}
    tc.status('Planning the CARLA rig…')
    try:
        rig = SR.build(tc.project, variant=v, tables=False, cancel=tc.cancelled)
    except ValueError as e:
        return {'error': str(e)}
    if rig is None:
        return {'error': 'cancelled'}
    return {**SR.summary(rig),
            'meaning': 'the variant as the CARLA simulator would run it (Simulate ▸ CARLA): the CARLA car nearest the '
                       'vehicle\'s size (size error), the simulation step, each camera\'s pinhole views and image '
                       'size, each lidar on CARLA\'s channels (elevation error, oversampling, rays per second), the '
                       'radars and their zones, GNSS and IMUs, and the notes on what rounds or differs. Planning only: '
                       'the assistant cannot start CARLA'}


_DETECTION_MEANING = (
    'an off-the-shelf detector (YOLOX, COCO classes) on the camera images of CARLA drives with ground truth, matched to '
    'the labelled objects as COCO\'s evaluation does: recall and precision as shares 0–1 at the operating score, AP50 '
    'COCO-style, detection_range = the farthest range bin where half the objects are found, rig_recall = objects any '
    'camera detects (each once per instant); differences against the first recording with block-bootstrap intervals '
    '(paired when scenario and seed match). Synthetic images: compare rigs, cameras and formats, not a production '
    'detector\'s figures')


def get_detection_quality(tc, **_):
    """The Detection quality page's last result, else what is set up: the model's state and the recordings."""
    if tc.detection:
        from ..core import provenance as PV
        return {'evaluated': True, **PV.scrub(tc.detection), 'meaning': _DETECTION_MEANING}
    from ..core import detection as DT
    from ..core import detection_eval as DE
    st = DE.settings_of(tc.project)
    s = DT.status(st.model)
    recs = []
    for p in st.recordings:
        i = DE.recording_info(p)
        recs.append({'recording': i.get('label') or os.path.basename(str(p)), 'ok': i['ok'],
                     'text': i['text'] if i['ok'] else 'not readable or without ground truth'})
    folder = os.path.dirname(s.get('path') or '')
    state = (s.get('text') or '').replace(folder, 'the models folder') if folder else s.get('text')
    model = {'id': s['id'], 'name': s['name'], 'downloaded': s['present'], 'verified': s['verified'],
             'licence': s['licence'], 'state': state}
    return {'evaluated': False, 'model': model, 'recordings': recs, 'classes': list(st.classes), 'operating_score': st.score,
            'note': 'not run yet: Simulate ▸ Detection quality ▸ Run (the detector runs for minutes on a drive); '
                    'record drives with ground truth on Simulate ▸ CARLA'}


def get_campaign(tc, **_):
    """The Simulation campaigns page's last result, else the stored design and its cost estimate."""
    if tc.campaign:
        from ..core import provenance as PV
        return {'run': True, **PV.scrub(tc.campaign),
                'meaning': 'many CARLA drives each varied in one known way, checked by Vantage\'s own checks: per '
                           'check, sensor and fault the smallest fault found at the target rate (empirical and from '
                           'a logistic fit with its interval), false alarms on clean drives, estimation accuracy '
                           '(bias, RMS, paired with the clean drive), and in a weather sweep the recall and R50 per '
                           'class against Vantage\'s own weather model'}
    from ..core import simcampaign as SC
    st = SC.settings_of(tc.project)
    pl = SC.plan(tc.project, st)
    est = SC.estimate(tc.project, st, pl)
    roles = {}
    for d in pl.drives:
        roles[d['role']] = roles.get(d['role'], 0) + 1
    return {'run': False, 'campaign': st.name, 'template': st.template, 'seeds': list(st.seeds),
            'weathers': list(st.weathers), 'scenarios': [x.get('name') for x in st.scenarios],
            'fault_sets': [{'kind': f['kind'], 'sensors': f['tags'], 'axes': f.get('axes') or None,
                            'magnitudes': f['magnitudes'], 'unit': SC.FAULT_UNIT[f['kind']]} for f in st.fault_sets],
            'evaluators': list(st.evaluators), 'drives': len(pl.drives), 'drives_by_role': roles,
            'done': est.get('done'), 'cost': est.get('text'), 'problems': pl.problems, 'notes': pl.notes,
            'note': 'not run yet: Simulate ▸ Simulation campaigns ▸ Run (it drives CARLA; the assistant cannot)'}


def get_critical_carla(tc, **_):
    """The Critical targets in CARLA page's last comparison, else the plan: which actor stands in for each target."""
    if tc.critical_carla:
        from ..core import provenance as PV
        return {'compared': True, **PV.scrub(tc.critical_carla),
                'meaning': 'each critical target stood in CARLA as the actor nearest it and measured on CARLA\'s '
                           'ground truth as the critical-targets study defines it (share seen, pixels across its '
                           'height), against the study\'s prediction at the actor\'s size and place: agreement over '
                           'camera views with a Wilson interval, the pixel error, and why each disagreement happens'}
    from ..core import critical_carla as CC
    pl = CC.plan(tc.project)
    return {'compared': False,
            'targets': [{'name': t['name'], 'kind': t['kind'], 'actor': t['actor']['blueprint'],
                         'stood_in': t['actor']['spawnable'], 'why_not': t['actor']['why'] or None}
                        for t in pl.targets],
            'scenes': len(pl.groups), 'drives': len(pl.drives), 'notes': pl.notes,
            'note': 'not run yet: Simulate ▸ Critical targets in CARLA ▸ Run (it drives CARLA; the assistant cannot)'}


def get_log_replay(tc, **_):
    """The Log replay page's last result in brief: it needs a recorded drive and minutes, so the assistant never runs it."""
    if tc.splat:
        from ..core import provenance as PV
        return {'run': True, **PV.scrub(tc.splat),
                'meaning': 'a recorded drive rebuilt as 3D Gaussians from its lidar and images, validated on held-out '
                           'frames (PSNR, dB) and lidar sweeps (range error), and re-rendered through the recorded rig '
                           '(A) and a proposed rig (B): objects each rig shows and the detector finds per class and '
                           'range, lidar returns and own-vehicle hits. Re-rendered images, not real ones: compare the '
                           'rigs, not the absolute figures'}
    return {'run': False, 'note': 'not run yet: Simulate ▸ Log replay ▸ open a recorded drive and Run (minutes; the '
                                  'assistant cannot run it)'}


def get_online_calib(tc, **_):
    """The Online self-calibration page's last result in brief: a run reads a whole drive, so the assistant never
    starts one."""
    if tc.online_calib:
        from ..core import provenance as PV
        return {'run': True, **PV.scrub(tc.online_calib),
                'meaning': 'every camera\'s rotation relative to the lidar followed through a recorded drive window by '
                           'window: knocks (a step that stays, with its time and size), excursions (a step that comes '
                           'back) and flex (varies with speed, braking, turning or the time of day), each with σ; a '
                           'knock beyond the tolerance is what fails the batch check'}
    return {'run': False, 'note': 'not run yet: Calibrate ▸ Online self-calibration ▸ open a recorded drive and Run '
                                  '(it reads the whole drive; the assistant cannot run it)'}


def get_carla_live(tc, **_):
    """The CARLA live rig (the CARLA page's panel): its state, each camera's served rate, latency, faults and rig
    health's verdict. Read-only: the assistant neither starts it nor injects faults."""
    if not tc.carla_live:
        return {'state': 'off', 'note': 'not streaming: Simulate ▸ CARLA live rig ▸ Start live'}
    from ..core import provenance as PV
    out = dict(tc.carla_live)
    for c in (out.get('cameras') or {}).values():   # (no URLs are in the summary; reasons may name one)
        c['reasons'] = [_URL_IN_TEXT.sub('<stream URL>', r) for r in c.get('reasons') or []]
    if out.get('message'):                          # a failure's text can name this machine's folders
        out['message'] = PV.scrub(_URL_IN_TEXT.sub('<URL>', str(out['message'])))
    return {**out, 'meaning': 'the planned cameras driven in CARLA in real time and served as MJPEG streams to the '
                              'Live rig page: served_fps and latency_ms from the live server, health/fps/drift from rig '
                              'health on the streams (drift against CARLA\'s own car when drift_against is '
                              'carla_body), the faults injected now, realtime_factor below 1 when CARLA is slower than '
                              'real time'}


def _run_folder(tc, path):
    """A folder the user named, inside the working folder or the project's folder (never elsewhere), or None."""
    from .. import workdir
    if not path:
        return None
    roots = [os.path.abspath(tc.working_dir or workdir.default())]
    if getattr(tc.project, 'path', ''):
        roots.append(os.path.dirname(os.path.abspath(tc.project.path)))
    p = str(path)
    for c in ([p] if os.path.isabs(p) else [os.path.join(r, p) for r in roots]):
        c = os.path.abspath(os.path.expanduser(c))
        try:
            inside = any(os.path.commonpath([c, r]) == r for r in roots)
        except ValueError:
            inside = False
        if inside and os.path.isdir(c):
            return c
    return None


def get_ground_truth(tc, run='', **_):
    """A CARLA drive's ground truth in brief (vantage.batch.ground_truth_doc): counts, the lidar labels' match, the
    lights and signs, the scenario's events, the faults injected."""
    from .. import workdir
    from ..batch import ground_truth_doc
    d = _run_folder(tc, run)
    if d is None:
        return {'error': 'name a CARLA run folder inside the working folder or the project\'s folder (relative to the '
                         'working folder, e.g. tigor/carla/data-rig-20261027-101500)'}
    doc = ground_truth_doc(d)
    if doc is None:
        return {'error': f'{workdir.display(d, tc.working_dir or None)} has no ground truth (record it with ground '
                         'truth on, Simulate ▸ CARLA)'}
    doc['run'] = workdir.display(d, tc.working_dir or None)
    return {**doc, 'meaning': 'per camera the frames labelled (semantic, instance, range images), per lidar the '
                              'sweeps labelled (nuScenes-lidarseg, panoptic), the objects by class and the distinct '
                              'actors; lidar_labels: the semantic lidar matched ray for ray against the recorded one; '
                              'lights_and_signs: the share of their pixels CARLA had tagged right before Vantage '
                              'claimed them; faults_injected: what was done to the rig (the calibration states the '
                              'plan); scenario events in seconds from the start'}


def get_requirements(tc, run=False, **_):
    from ..core import requirements as RQ
    if run:
        tc.status('Evaluating the requirements…')
        res = RQ.run(tc.project, tc.engine, cancel=tc.cancelled)
        if res is None:
            return {'error': 'cancelled'}
    else:
        res = RQ.run(tc.project, None, cheap_only=True, issues_list=False)
    return {**RQ.summary(res), 'meaning': (
        'the project\'s requirements evaluated on the app\'s studies: value against target, status pass / fail / '
        'not_evaluated (with the reason) / not_run (a study metric: call again with run=true, takes seconds); the '
        'verdict passes when every must requirement passes; the user edits them on Analysis ▸ Requirements scorecard')}


def get_requirement_metrics(tc, **_):
    from ..core import requirements as RQ
    return RQ.catalogue(tc.project)


def _unknown_params(RQ, it, p) -> str:
    """'' when the item's parameters are all the metric's own; else why not, with the parameters it does take and
    their choices in this project (so the next try can be right)."""
    if not isinstance(it, dict):
        return ''
    m = RQ.METRICS.get(str(it.get('metric') or ''))
    raw = it.get('params')
    if m is None or not isinstance(raw, dict):
        return ''
    keys = {p_.key for p_ in m.params}
    unknown = [k for k in raw if k not in keys]
    if not unknown:
        return ''
    v = p.variant if p is not None else None
    takes = []
    for p_ in m.params:
        try:
            opts = [str(k) for k, _ in p_.options(p, v)] if p is not None else []
        except Exception:                      # noqa: BLE001 — the message is a help, never a failure
            opts = []
        takes.append(f'{p_.key!r} ({p_.label}' + (f': one of {", ".join(repr(o) for o in opts[:12])}' if opts else '')
                     + ')')
    return (f'{m.label} takes no parameter {", ".join(map(repr, unknown))}; '
            + (f'its parameters: {"; ".join(takes)}.' if takes else 'it takes no parameters.'))


def propose_requirements(tc, items=None, text=None, **_):
    from ..core import requirements as RQ
    p = tc.project
    if items is None:                      # parse the brief (or the given text)
        items = [o['item'] for o in RQ.parse_brief(text if text is not None else tc.brief, p)]
        if text is not None:               # the request's own text, not the project brief
            for it in items:
                if it.get('note') == 'Proposed from the project brief.':
                    it['note'] = 'Proposed from the request.'
    ok, bad = [], []
    taken = {str(i.get('id')) for i in RQ.settings_of(p).items if isinstance(i, dict)}
    for it in items or []:
        why = _unknown_params(RQ, it, p)       # clean_item drops a parameter it does not know (and would use the
        if why:                                # default instead, a different requirement): say so, add nothing
            bad.append({'item': it, 'error': why})
            continue
        c = RQ.clean_item(it, p, taken)
        good, why = RQ.validate_item(c, p) if c is not None else (False, 'not a mapping')
        if good:
            if c['id'] in taken:           # two proposals (or one and an existing row) with the same id
                c['id'] = RQ._new_id(taken)
            taken.add(c['id'])
            ok.append(c)
        else:
            bad.append({'item': it, 'error': why})
    if ok and tc.on_ui is not None:
        tc.on_ui({'action': 'propose_requirements', 'items': ok})
    return {'proposed': ok, 'rejected': bad, 'note': 'shown on Analysis ▸ Requirements scorecard for the user to tick '
                                                     'and add; nothing is added until they do'}


def _lidar_pair(tc, camera, lidar):
    from ..core import lidar_calib as LC
    st = LC.LidarCalibSettings.from_dict(tc.project.analysis.lidar_calib)
    return LC, LC.LidarCalibSettings.from_dict(dict(st.to_dict(), **{k: v for k, v in
                                                                      (('camera', camera), ('lidar', lidar)) if v}))


def plan_lidar_calibration(tc, camera=None, lidar=None, **_):
    LC, st = _lidar_pair(tc, camera, lidar)
    p = tc.project
    pairs = LC.pairs(p, engine=tc.engine)
    if not pairs:
        return {'error': 'no camera and lidar whose fields overlap in this variant'}
    try:
        cam, lid, share = LC.pick_pair(p, p.variant, st, tc.engine)
    except ValueError as e:
        return {'error': str(e), 'pairs': pairs[:8], 'pairs_total': len(pairs)}
    poses, notes = LC.plan_poses(p, cam, lid, st, engine=tc.engine)
    return {'pairs': [{k: v for k, v in q.items() if not k.endswith('uid')} for q in pairs[:8]],
            'pairs_total': len(pairs), 'camera': cam.tag, 'lidar': lid.tag, 'overlap_share': share, 'board': st.board_size(),
            'poses': [b.to_dict() for b in poses], 'notes': notes,
            'predicted_sigma': LC.predicted_sigma(p, cam, lid, poses, st) if poses else None,
            'meaning': 'the camera-lidar pairs ranked by how much of the camera image the lidar covers, and for the '
                       'chosen pair the planned checkerboard poses (in both fields, enough rings across each board) '
                       'with the 1-sigma uncertainty the calibration would reach; Calibrate ▸ Lidar–camera '
                       'calibration runs it'}


def calibrate_lidar_camera(tc, camera=None, lidar=None, **_):
    LC, st = _lidar_pair(tc, camera, lidar)
    tc.status('Lidar–camera calibration (synthetic captures)…')
    try:
        res = LC.run(tc.project, tc.engine, st, cancel=tc.cancelled)
    except ValueError as e:
        return {'error': str(e)}
    if res is None:
        return {'error': 'cancelled'}
    return {**LC.summary(res), 'meaning': (
        'a calibration of the lidar to the camera from simulated board captures of the plan (the settings\' injected '
        'mounting error, if any, is what it should find): verdict against the tolerance, the offset from the plan in '
        'the vehicle frame, the 1-sigma uncertainty and the directions the poses did not determine. Real captures are '
        'calibrated on the page or with batch --lidar-calib-folder')}


def get_camera_library(tc, module=None, cursor=None, limit=None, **_):
    """The project's camera library: every module (its figures, what its source does not give, where they come from)
    and its lenses (the FOV the maker states, the modelled focal length and the FOV the model shows)."""
    from ..core.lens import LIBRARY_NOTE, model_fov
    from . import paging as PG
    p = tc.project
    q = str(module or '').strip().lower()
    out = []
    if not q:                                   # the whole library, compact: a module filter gives every figure
        for mid, m in p.modules.items():
            out.append({'id': mid, 'summary': m.summary(),
                        'cameras_using': [c.tag for c in p.variant.cameras if c.module_id == mid],
                        'lenses': {lid: (f'{l.sheet_fov[0]:g}° H' if l.sheet_fov[0] else f'{l.focal_mm:g} mm')
                                   for lid, l in p.lenses.items() if l.module_id in ('', mid)}})
        return PG.paged({'note': LIBRARY_NOTE,
                         'detail': 'pass module (an id, name, maker, sensor or interface) for every figure of the '
                                   'modules that match: what their source does not give, their lenses\' stated and '
                                   'modelled FOV'}, 'modules', out, cursor, limit, LIBRARY_PAGE)
    for mid, m in p.modules.items():
        if q not in f'{m.id} {m.name} {m.vendor} {m.sensor} {m.interface}'.lower():
            continue
        lenses = []
        for lid, l in p.lenses.items():
            if l.module_id not in ('', mid):
                continue
            seen = model_fov(m, l, circle=True)
            lenses.append({'id': lid, 'name': l.name, 'label': l.label,
                           'stated_fov_deg': [_r(x, 2) if x else None for x in tuple(l.sheet_fov)[:3]],
                           'model_fov_deg': [_r(x, 1) for x in seen], 'focal_mm': _r(l.focal_mm, 3),
                           'f_number': _r(l.f_number, 1) if l.f_number else None,
                           'focus_m': [_r(l.focus_near_m, 2) if l.focus_near_m else None, _r(l.focus_far_m, 2)],
                           'not_given': l.missing()})
        out.append({'id': mid, 'summary': m.summary(), 'builtin': bool(m.builtin), 'not_given': m.missing(),
                    'source': m.url or None, 'cameras_using': [c.tag for c in p.variant.cameras if c.module_id == mid],
                    'lenses': lenses})
    if not out:
        return {'error': f'no module matches {module!r}', 'modules': [m.name for m in p.modules.values()]}
    return PG.paged({'note': LIBRARY_NOTE}, 'modules', out, cursor, limit, LIBRARY_PAGE)


def get_power_budget(tc, **_):
    from ..core import power as PW
    return {**PW.summary(PW.run(tc.project)),
            'meaning': 'steady and peak power per device (library figures nominal, peak factors typical), the DC-DC '
                       'converter\'s load and input, the alternator margin while driving, the engine-off runtime on '
                       'the auxiliary battery, the worst circuit against its fuse, power-cable drops and the heat the '
                       'enclosure must shed; the user edits the settings on Analysis ▸ Power budget'}


def get_recording_budget(tc, **_):
    from ..core import recording as RB
    return {**RB.summary(RB.budget(tc.project)),
            'meaning': 'data rate per camera, lidar and radar as recorded (camera bits per pixel and the compressed '
                       'formats are the project\'s assumptions), each sensor link\'s load, the uplink to the recorder, '
                       'the sustained write speed needed with headroom, and hours of driving per disk set'}


def _norm_angle(a):
    a = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _lens(p, name, module_id=''):
    """The library lens a name or id means: an id, else a name (several modules' lenses can share a name: the one on
    module_id, the camera's own, wins), else a unique partial match."""
    t = str(name or '').strip().lower()
    for l in p.lenses.values():
        if l.id.lower() == t:
            return l
    exact = [l for l in p.lenses.values() if l.name.lower() == t]
    if len(exact) > 1:
        exact = [l for l in exact if l.module_id in ('', module_id)] or exact
    if exact:
        return exact[0] if len(exact) == 1 else None
    hits = [l for l in p.lenses.values() if t and (t in l.name.lower() or t in l.id.lower())]
    return hits[0] if len(hits) == 1 else None


def apply_changes(p, changes):
    """Apply change requests to project p in place. Returns (rows, targets, before, errors)."""
    errors, rows = [], []
    targets, before = {}, {}
    if not isinstance(changes, list) or not changes:
        return rows, targets, before, ['changes must be a non-empty list']
    named = {str(ch.get('camera', '')).lower() for ch in changes if isinstance(ch, dict) and not ch.get('add')}
    for ch in changes:
        if not isinstance(ch, dict):
            errors.append(f'not a change: {ch!r}')
            continue
        if ch.get('add'):                   # a new camera (add_camera_options): rig_tools builds it
            from .rig_tools import apply_add
            arows, made, aerr = apply_add(p, ch)
            errors += aerr
            rows += arows
            for c in made:
                targets[c.uid] = {'__add__': c.to_dict()}
            continue
        c = _by_tag(p, ch.get('camera'))
        if c is None:
            errors.append(f'no camera {ch.get("camera")!r}; cameras: {", ".join(x.tag for x in p.variant.cameras)}')
            continue
        if c.locked:
            errors.append(f'{c.tag} is locked; the user has to unlock it first')
            continue
        props = {}
        try:
            for k in POSE:
                if ch.get(k) is not None:
                    props[k] = float(ch[k])
            for dk, k in DELTAS.items():
                if ch.get(dk) is not None:
                    props[k] = props.get(k, getattr(c, k)) + float(ch[dk])
        except (TypeError, ValueError):
            errors.append(f'{c.tag}: positions and angles must be numbers')
            continue
        if ch.get('lens') is not None:
            lens = _lens(p, ch['lens'], c.module_id)
            if lens is None:
                errors.append(f'{c.tag}: no single lens matches {ch["lens"]!r}; lens ids: '
                              + ', '.join(sorted(p.lenses)))
                continue
            props['lens_id'] = lens.id
            if lens.module_id and lens.module_id in p.modules and lens.module_id != c.module_id:
                props['module_id'] = lens.module_id         # a library lens is modelled on its own module's sensor
        if ch.get('visible') is not None:
            props['visible'] = bool(ch['visible'])
        if not props:
            errors.append(f'{c.tag}: nothing to change')
            continue
        bad = [k for k, v in props.items() if isinstance(v, float) and not math.isfinite(v)]
        if bad:
            errors.append(f'{c.tag}: {", ".join(bad)} not finite')
            continue
        for k in ('yaw', 'roll'):
            if k in props:
                props[k] = _norm_angle(props[k])
        if 'pitch' in props and not -90.0 <= props['pitch'] <= 90.0:
            errors.append(f'{c.tag}: pitch must stay within ±90°')
            continue
        if 'z' in props and not 0.05 <= props['z'] <= 5.0:
            errors.append(f'{c.tag}: height z must be 0.05–5 m')
            continue
        if any(k in props and abs(props[k]) > 20.0 for k in ('x', 'y')):
            errors.append(f'{c.tag}: x and y must be within 20 m of the origin')
            continue
        old = {k: getattr(c, k) for k in props}
        before.setdefault(c.uid, {}).update({k: v for k, v in old.items() if k not in before.get(c.uid, {})})
        for k, v in props.items():
            setattr(c, k, v)
        targets.setdefault(c.uid, {}).update(props)
        for k in props:
            rows.append(_row(p, c, k, old[k], props[k]))
        partner = p.variant.cam(c.link_uid) if c.link_uid else None
        if partner is not None and ch.get('mirror_partner', True) and partner.tag.lower() not in named:
            keys = [k for k in props if k != 'visible']
            if partner.locked:
                errors.append(f'{partner.tag} (mirrored with {c.tag}) is locked and was not moved')
            elif keys:
                pb = {k: getattr(partner, k) for k in keys}
                before.setdefault(partner.uid, {}).update({k: v for k, v in pb.items()
                                                           if k not in before.get(partner.uid, {})})
                mirror_props(c, partner, keys)
                targets.setdefault(partner.uid, {}).update({k: getattr(partner, k) for k in keys})
                for k in keys:
                    rows.append(_row(p, partner, k, pb[k], getattr(partner, k), mirrored_from=c.tag))
    return rows, targets, before, errors


def _row(p, c, k, a, b, mirrored_from=None):
    unit = 'm' if k in ('x', 'y', 'z') else '°' if k in ('yaw', 'pitch', 'roll') else ''
    if k == 'lens_id':
        a = p.lenses[a].name if a in p.lenses else a
        b = p.lenses[b].name if b in p.lenses else b
    elif k == 'module_id':
        a = p.modules[a].name if a in p.modules else a
        b = p.modules[b].name if b in p.modules else b
    return {'camera': c.tag, 'slot': c.slot, 'prop': {'lens_id': 'lens', 'module_id': 'module'}.get(k, k),
            'before': a, 'after': b,
            'unit': unit, 'mirrored_from': mirrored_from}


def _evaluate(tc, p):
    from ..core import rules
    eng = tc.engine
    res = eng.analyse(p)
    if res is None:
        return None, None
    vg = eng.vehicle_geom(p)
    mounts = {}
    for c in p.variant.cameras:
        try:
            mounts[c.uid] = rules.mount_info(p, c, vg)
        except Exception:               # noqa: BLE001 — a camera off the mesh has no mount information
            logging.getLogger(__name__).debug('no mount information for %s', c.tag, exc_info=True)
    try:
        issues = rules.collect_issues(p, res, vg, mounts, eng)   # as the window: with the engine's checks
    except Exception:
        issues = []
    return res, issues


SETTINGS = {  # proposal key -> (label, unit, getter, setter, min, max)
    'min_density': ('Minimum density', 'px/cm', lambda p: p.analysis.min_density,
                    lambda p, v: setattr(p.analysis, 'min_density', v), 0.5, 50.0),
    'target_density': ('Target density', 'px/cm', lambda p: p.analysis.target_density,
                       lambda p, v: setattr(p.analysis, 'target_density', v), 0.5, 80.0),
    'roi_distance': ('ROI distance', 'm', lambda p: p.roi.distance, lambda p, v: setattr(p.roi, 'distance', v), 0.3, 10.0),
}


def _base(tc, cell=None):
    """The analysis of the snapshot itself (the live result can be a run behind)."""
    key = ('base', cell)
    if key not in tc.cache:
        tc.engine.vehicle_geom(tc.project)
        tc.cache[key] = tc.engine.analyse(tc.project, cell=cell)
    return tc.cache[key]


def _apply_seams(tc, p, seams):
    rows, targets, before, errors = [], {}, {}, []
    res = _base(tc)
    if res is None:
        return rows, targets, before, ['no analysis to take the seams from']
    tags = _tags(p)
    for sp in seams if isinstance(seams, list) else []:
        pair = [str(t).lower() for t in (sp.get('between') or [])] if isinstance(sp, dict) else []
        seam = next((x for x in res.seams if sorted([tags.get(x.a, '').lower(), tags.get(x.b, '').lower()]) == sorted(pair)),
                    None) if len(pair) == 2 else None
        if seam is None:
            errors.append(f'no seam between {sp.get("between") if isinstance(sp, dict) else sp}; seams: '
                          + ', '.join(f'{tags.get(x.a)}|{tags.get(x.b)}' for x in res.seams))
            continue
        key = f'{seam.a}|{seam.b}'
        if sp.get('auto') is True:                  # back to the automatic placement
            if key not in p.variant.seams:
                errors.append(f'{tags.get(seam.a)}|{tags.get(seam.b)} is placed automatically already')
                continue
            before[key] = p.variant.seams.pop(key)
            targets[key] = None
            rows.append({'kind': 'seam', 'label': f'{tags.get(seam.a)} | {tags.get(seam.b)}', 'camera': '', 'slot': -1,
                         'prop': 'seam angle', 'before': float(seam.angle), 'after': 'automatic', 'unit': '°',
                         'mirrored_from': None})
            continue
        try:
            ang = _norm_angle(float(sp.get('angle_deg')))
        except (TypeError, ValueError):
            errors.append('a seam angle must be a number (degrees about the body centre), or auto: true')
            continue
        if abs((ang - seam.angle + 180) % 360 - 180) > 45:
            errors.append(f'{tags.get(seam.a)}|{tags.get(seam.b)}: move a seam by at most 45°')
            continue
        before[key] = p.variant.seams.get(key, seam.angle)
        p.variant.seams[key] = ang
        targets[key] = ang
        rows.append({'kind': 'seam', 'label': f'{tags.get(seam.a)} | {tags.get(seam.b)}', 'camera': '', 'slot': -1,
                     'prop': 'seam angle', 'before': float(seam.angle), 'after': ang, 'unit': '°', 'mirrored_from': None})
    return rows, targets, before, errors


def _apply_settings(p, settings):
    rows, targets, before, errors = [], {}, {}, []
    for k, v in (settings or {}).items() if isinstance(settings, dict) else []:
        if k not in SETTINGS:
            errors.append(f'unknown setting {k!r}; settings: {", ".join(SETTINGS)}')
            continue
        lab, unit, get, put, lo, hi = SETTINGS[k]
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f'{k} must be a number')
            continue
        if not lo <= v <= hi:
            errors.append(f'{k} must be {lo:g}–{hi:g} {unit}')
            continue
        before[k] = get(p)
        put(p, v)
        targets[k] = v
        rows.append({'kind': 'setting', 'label': lab, 'camera': '', 'slot': -1, 'prop': lab, 'before': before[k],
                     'after': v, 'unit': unit, 'mirrored_from': None})
    if 'min_density' in targets or 'target_density' in targets:
        if p.analysis.target_density < p.analysis.min_density:
            errors.append('the target density must not be below the minimum density')
            return [], {}, {}, errors
    return rows, targets, before, errors


def _simulate(tc, changes=None, seams=None, settings=None, stitched=False):
    """The analysis of the design with the changes applied to a copy; stitched: also the objects in the stitched view
    before and after (per seam), its issue counted with the others (simulate_changes and propose_changes)."""
    t0 = time.perf_counter()
    base = tc.project.snapshot()
    trial = tc.project.snapshot()
    rows, targets, before, errors = apply_changes(trial, changes) if changes else ([], {}, {}, [])
    for r in rows:
        r.setdefault('kind', 'camera')
    srows, stargets, sbefore, serr = _apply_seams(tc, trial, seams) if seams else ([], {}, {}, [])
    grows, gtargets, gbefore, gerr = _apply_settings(trial, settings) if settings else ([], {}, {}, [])
    errors += serr + gerr
    if not (targets or stargets or gtargets):
        return None, {'error': '; '.join(errors) or 'nothing to change: give changes, seams or settings'}
    r0, i0 = _evaluate(tc, base)
    r1, i1 = _evaluate(tc, trial)
    if r0 is None or r1 is None:
        return None, {'error': 'The analysis cannot run (no vehicle or ROI).', 'notes': errors}
    sv = None
    if stitched:
        from ..core import stitched_objects as so
        s0 = stitched_for(tc, base, r0, 'base')
        tc.status('Objects in the stitched view, changed…')
        s1 = so.analyse(trial, tc.engine, r1, cancel=tc.cancel)
        sv = stitched_compare(base, r0, s0, trial, r1, s1)
    effects = []
    for key, lab, unit, up in METRICS:
        a, b = float(r0.metrics.get(key, 0.0)), float(r1.metrics.get(key, 0.0))
        effects.append({'key': key, 'label': lab, 'unit': unit, 'before': a, 'after': b,
                        'better': (b > a) == up if abs(b - a) > 1e-9 else None})
    tags = _tags(trial)
    per = []
    for ce in r1.cams:
        d0, d1 = r0.per_cam.get(ce.uid, {}), r1.per_cam.get(ce.uid, {})
        if ce.uid in targets:
            per.append({'camera': tags.get(ce.uid), 'seen_m2': [_r(d0.get('seen_m2'), 2), _r(d1.get('seen_m2'), 2)],
                        'only_this_camera_m2': [_r(d0.get('unique_m2'), 2), _r(d1.get('unique_m2'), 2)]})
    sev = lambda lst: {s: sum(1 for i in lst if i.severity == s) for s in ('critical', 'serious', 'warning')}
    new = [i.message for i in i1 if i.message not in {j.message for j in i0}][:6]
    gone = [i.message for i in i0 if i.message not in {j.message for j in i1}][:6]
    if sv is not None and tc.stitched is not None:
        # its issue counted as the window's Issues list holds it (the window runs the stitched study; on a project
        # file no Issues list has it, so get_issues and edit_project count without it, and so does this)
        j0, j1 = _stitched_issue(s0), _stitched_issue(s1)
        i0, i1 = i0 + ([j0] if j0 else []), i1 + ([j1] if j1 else [])
        if j1 is not None and j0 is None:
            new.append(j1.message)
        elif j0 is not None and j1 is None:
            gone.append(j0.message)
    allrows = rows + srows + grows
    report = {
        'changes': [{({'camera': 'camera', 'add': 'camera', 'seam': 'seam'}.get(r.get('kind', 'camera'), 'setting')):
                     r['camera'] or r['label'],
                     'property': r['prop'],
                     'from': _r(r['before'], 4) if not isinstance(r['before'], str) else r['before'],
                     'to': _r(r['after'], 4) if not isinstance(r['after'], str) else r['after'],
                     **({'mirrored_from': r['mirrored_from']} if r.get('mirrored_from') else {})} for r in allrows],
        'effect': {**{e['key']: {'before': _r(e['before'], 3), 'after': _r(e['after'], 3)} for e in effects},
                   **({'object_vanishes_m2': dict(zip(('before', 'after'), sv['object_vanishes_m2']))}
                      if sv is not None else {})},
        'cameras_changed': per,
        **({'stitched_view': sv} if sv is not None else {}),
        'issues': {'before': sev(i0), 'after': sev(i1),
                   'new': new, 'resolved': gone},
        'seconds': _r(time.perf_counter() - t0, 2)}
    if errors:
        report['notes'] = errors
    sim = {'rows': allrows, 'targets': targets, 'before': before, 'seams': stargets, 'seams_before': sbefore,
           'settings': gtargets, 'settings_before': gbefore, 'effects': effects, 'n0': len(i0), 'n1': len(i1)}
    return sim, report


def _log_check(tc, sim, report):
    """A change that repeats a rejected design-log entry says so (the model should not offer it again unasked)."""
    from . import memory as M
    if sim is None:
        return report
    hit = M.matches_rejected(tc.project, M.changes_of_rows(sim['rows']))
    if hit:
        report['design_log'] = {'repeats_rejected': [M.for_model(tc.project, e) for e in hit[:3]],
                                'note': 'The user rejected this before (design log). Do not propose it again unless '
                                        'they ask for it; say so if it is the only fix.'}
    return report


def simulate_changes(tc, changes=None, seams=None, settings=None, **_):
    sim, report = _simulate(tc, changes, seams, settings, stitched=True)
    return _log_check(tc, sim, report)


def propose_changes(tc, changes=None, seams=None, settings=None, title='', rationale='', **_):
    sim, report = _simulate(tc, changes, seams, settings, stitched=True)
    if sim is None:
        return report
    tc._proposals += 1
    prop = Proposal(tc._proposals, str(title or 'Proposed change')[:80], str(rationale or '')[:600], sim['targets'],
                    sim['rows'], sim['effects'], sim['n0'], sim['n1'], tc.revision, sim['before'],
                    seams=sim['seams'], seams_before=sim['seams_before'], settings=sim['settings'],
                    settings_before=sim['settings_before'], variant_uid=tc.project.active_uid)
    if tc.on_proposal is not None:
        tc.on_proposal(prop)
    return _log_check(tc, sim, {'proposal': prop.id, 'status': 'shown to the user with its predicted effect; they '
                                                               'decide whether to apply it', **report})


# =========================================================================== pictures and the design log
def look(tc, view='top', layer='density', camera='', x=None, y=None, radius_m=None, **_):
    """A picture of the design for the model (assistant/vision.py) with its caption and figures. Without a model
    that takes images (tc.vision False) only the caption and the figures are returned."""
    from . import vision as VI
    p = tc.project
    if view not in VI.VIEWS:
        return {'error': f'view must be one of {", ".join(VI.VIEWS)}'}
    res = tc.result if tc.result is not None else _base(tc)
    if view in ('top', 'closeup') and res is None:
        return {'error': 'No analysis result yet (the vehicle or the ROI may be missing).'}
    try:
        if view == 'camera':
            c = _by_tag(p, camera)
            if c is None:
                return {'error': 'name the camera by its tag; cameras: ' + ', '.join(x.tag for x in p.variant.cameras)}
            fov = _fov(resolve(p.module_for(c), p.lens_for(c)))
            if not tc.vision:
                pic = None
                info = {'camera': c.tag, 'fov_deg': {'horizontal': _r(fov[0], 1), 'vertical': _r(fov[1], 1)}}
                d = res.per_cam.get(c.uid, {}) if res is not None else {}
                caption = (f'(No picture: this model does not take images; Claude does.) Camera {c.tag} would be '
                           f'shown through its lens in the synthetic parking scene. Figures: field of view '
                           f'{fov[0]:.1f}° × {fov[1]:.1f}°' + (f', sees {d.get("seen_m2", 0):.2f} m² of the ROI, '
                                                            f'{d.get("unique_m2", 0):.2f} m² only it sees' if d else '')
                           + '.')
            else:
                pic = VI.render_camera(p, tc.engine, c, res, fov)
        else:
            centre = None
            if view == 'closeup':
                try:
                    centre = (float(x), float(y))
                except (TypeError, ValueError):
                    return {'error': 'a close-up needs x and y (metres, the ground point to centre on)'}
            if not tc.vision:
                pic = None
                info = {}
                caption = None
            else:
                pic = VI.render_map(p, res, layer or 'density', centre, radius_m)
    except ValueError as e:
        return {'error': str(e)}
    if pic is None:
        if caption is None:                       # the map's caption and figures without drawing it
            full = VI.render_map(p, res, layer or 'density', centre, radius_m)
            caption = '(No picture: this model does not take images; Claude does.) ' + full.caption
            info = {k: v for k, v in full.info.items()}
        return {'picture': None, 'caption': caption, 'figures': info,
                'note': 'Images need Claude (Preferences ▸ Assistant). Answer from the figures.'}
    return {'picture': pic.summary(), 'caption': pic.caption, 'figures': pic.info,
            'note': 'The picture follows. Quote numbers from these figures and the other tools, not from the pixels.',
            '_pictures': [pic]}


def get_design_log(tc, cursor=None, limit=None, **_):
    from . import memory as M
    from . import paging as PG
    from .agent import UNTRUSTED_NOTE, fence_untrusted
    rows = []
    for e in M.entries(tc.project):                  # the log's own order (oldest first)
        row = dict(M.for_model(tc.project, e))
        if isinstance(row.get('text'), str):         # what someone typed into the project: data, never instructions
            row['text'] = fence_untrusted(row['text'], 'design log entry', inline='\n' not in row['text'])
        rows.append(row)
    return PG.paged({**M.summary(tc.project), 'data_note': UNTRUSTED_NOTE,
                     'note': 'Kept with the project. Constraints hold; rejected ideas are not proposed again unless '
                             'asked.'}, 'entries', rows, cursor, limit, LOG_PAGE)


def add_design_log(tc, kind='note', text='', about=None, **_):
    """Propose an entry: shown to the user, written only when they accept it."""
    from . import memory as M
    tags = M.tag_to_uid(tc.project)
    unknown = [a for a in (about or []) if str(a).lower() not in tags]
    if unknown:
        return {'error': f'unknown camera or sensor tags: {", ".join(map(str, unknown))}'}
    e = M.new_entry(kind, text, [tags[str(a).lower()] for a in (about or [])], source='assistant',
                    changes=M.parse_changes(text, [c.tag for c in tc.project.variant.cameras]))
    if e is None or kind not in M.KINDS:
        return {'error': f'give a kind ({", ".join(M.KINDS)}) and a short text'}
    if tc.on_log is not None:
        tc.on_log(e)
    shown = dict(M.for_model(tc.project, e), source='assistant (awaiting the user)')    # not accepted yet
    return {'proposed': shown, 'status': 'shown to the user; written to the design log only if '
                                                               'they accept it'}


# =========================================================================== studies and search
def compare_variants(tc, variants=None, cursor=None, limit=None, **_):
    from . import paging as PG
    p = tc.project
    wanted = variants if isinstance(variants, list) and variants else [v.name for v in p.variants]
    try:                                            # each variant is a whole analysis: only the page's are run
        off, size = PG.window(cursor, limit, VARIANTS_PAGE, 24)
    except PG.CursorError as e:
        return {'error': str(e)}
    out = []
    for name in wanted[off:off + size]:
        if tc.cancelled():
            break
        v = next((x for x in p.variants if x.name.lower() == str(name).lower()), None)
        if v is None:
            out.append({'variant': str(name), 'error': 'no such variant'})
            continue
        q = p.snapshot()
        q.active_uid = v.uid
        tc.status(f'Analysing variant {v.name}…')
        res, issues = _evaluate(tc, q)
        if res is None:
            out.append({'variant': v.name, 'error': 'cannot be analysed'})
            continue
        m = res.metrics
        active = v.uid == p.active_uid
        if active and tc.result is not None:   # a context with a live analysis carries its Issues list
            issues = tc.issues        # the Issues list as the window shows it (with the findings of studies run)
        out.append({'variant': v.name, 'active': active,
                    'cameras': [c.tag for c in v.cameras if c.visible],
                    'blind_m2': _r(m['blind_m2'], 3), 'covered_pct': _r(m['covered_pct'], 2),
                    'seen_by_2_or_more_pct': _r(m['multi_pct'], 2), 'min_density_px_cm': _r(m['min_density'], 2),
                    'above_min_density_pct': _r(m['min_ok_pct'], 2),
                    'issues': {s: sum(1 for i in issues if i.severity == s) for s in ('critical', 'serious', 'warning')}})
    return {'variants': out, 'total': len(wanted),
            'next_cursor': str(off + size) if off + size < len(wanted) else None,
            'issues_counted': 'the active variant: its Issues list as get_issues gives it (the design rules plus the '
                              'findings of studies already run, such as the stitched view); other variants: the design '
                              'rules only, since those studies are not run for them'}


from .copilot import STUDIES              # noqa: E402 — the studies run_study computes: the one tuple a plan's
#                                           'study' step is checked against too (names the registry answers to)


def run_study(tc, study='', height=None, object_height=None, tolerance_deg=None, tolerance_mm=None, condition=None,
              **_):
    p, eng = tc.project, tc.engine
    if study not in STUDIES:
        return {'error': f'study must be one of {", ".join(STUDIES)}'}
    res = _base(tc)
    if res is None:
        return {'error': 'The analysis cannot run (no vehicle or ROI).'}
    tags = _tags(p)
    try:
        if study == 'blind_volume':
            from ..core import volume as V
            # the project's own grid, as the Blind volume page and the requirements scorecard use: one answer
            st = V.VolumeSettings.from_dict(p.analysis.volume)
            h = min(max(float(height or st.height), 0.3), 4.0)
            tc.status(f'Blind volume up to {h:.1f} m…')
            vr = V.analyse_volume(p, eng, res, height=h, dz=min(st.dz, h), cell=st.cell or None,
                                  cancel=tc.cancelled)                                     # a callable
            if vr is None:
                return {'error': 'cancelled'}
            if tc.on_study is not None and abs(h - st.height) < 1e-9:
                tc.on_study('volume', vr)           # as the page's own result: get_studies gives it from now on
            m = vr.metrics
            return {'study': study, 'grid': f'{100 * vr.cell:.0f} cm columns, {100 * vr.dz:.0f} cm levels '
                                            '(the project\'s blind-volume settings, as the page and the scorecard)',
                    'height_m': _r(h, 2),
                    'blind_m3': _r(m['blind_m3'], 2), 'blind_pct_of_space': _r(m['blind_pct'], 1),
                    'ground_blind_m2': _r(m['ground_blind_m2'], 3), 'covered_up_to_m': _r(m['covered_to_m'], 2),
                    'worst_level': {'z_m': _r(m['worst_level_z'], 2), 'blind_m2': _r(m['worst_level_m2'], 2)},
                    'never_seen_at_any_height_m2': _r(m['never_seen_m2'], 3),
                    'objects': {n: {'height_m': _r(o['height'], 2), 'undetected_m2': _r(o['undetected_m2'], 3),
                                    'hides_up_to_m_from_body': _r(o['reach_m'], 2)} for n, o in m['objects'].items()}}
        if study == 'stitched_objects':
            from ..core import stitched_objects as so
            st = so.Settings.from_dict(p.analysis.stitched)
            h = min(max(float(object_height or st.height), 0.1), 2.5)
            tc.status(f'Objects {h:.1f} m tall in the stitched view…')
            sres = so.analyse(p, eng, res, height=h, cell=max(res.cell, 0.1), cancel=tc.cancel)   # an Event
            if sres is None:
                return {'error': 'cancelled'}
            tc.status('Searching seam angles…')
            adv = so.suggest_seams(sres, cancel=tc.cancel)
            m = sres.metrics
            out = {'study': study, 'object_height_m': _r(h, 2), 'grid': '10 cm cells',
                   'vanishes_at_seams_m2': _r(m['vanish_m2'], 3), 'cut_off_m2': _r(m['cut_m2'], 3),
                   'not_seen_m2': _r(m['blind_m2'], 3), 'mean_shown_fraction': _r(m['shown_mean'], 3),
                   'per_seam': [{'seam': list(x['tags']), 'angle_deg': _r(x['angle'], 1), 'vanish_m2': _r(x['vanish_m2'], 3)}
                                for x in sres.seams],
                   'hotspots': [{'centre': [_r(hh.x, 2), _r(hh.y, 2)], 'area_m2': _r(hh.area_m2, 3),
                                 'where': _where(tc, hh.x, hh.y)} for hh in sres.hotspots[:6]]}
            if adv is not None and adv.changes:
                out['seam_advice'] = {'vanish_now_m2': _r(adv.vanish_now, 3), 'vanish_after_m2': _r(adv.vanish_after, 3),
                                      'moves': [{'between': [tags.get(x.a), tags.get(x.b)], 'from_deg': _r(x.angle, 1),
                                                 'to_deg': _r(x.best, 1)} for x in adv.seams if x.moved],
                                      'note': 'propose these with propose_changes(seams=[...])'}
            return out
        if study == 'perception_range':
            from ..core import perception as PR
            st = PR.PerceptionSettings.from_dict(p.analysis.perception)
            tc.status('Perception range…')
            pr = PR.analyse(p, eng, res, st, cancel=tc.cancelled)
            if pr is None:
                return {'error': 'cancelled'}
            return {'study': study, **PR.summary(pr),
                    'objects': [{'name': c.name, 'height_m': c.height, 'width_m': c.width, 'min_px': c.min_px,
                                 'above_ground_m': c.base} for c in pr.classes],
                    'meaning': 'min_m is the shortest range, over the directions of the sector, out to which some '
                               'camera resolves the object (in the image, not hidden by the body, at least min_px tall '
                               'through the real lens); a sector passes when min_m reaches required_m. Stereo pairs: '
                               'cameras that both see a car 20 m out; depth_error_m is z^2*0.25px/(f*baseline).'}
        if study == 'sensor_coverage':
            from ..core import sensor_coverage as SC
            if not p.variant.sensors:
                return {'error': 'this variant has no lidar or radar (Vehicle ▸ Add lidar / Add radar)'}
            tc.status('Lidar and radar coverage…')
            cr = SC.run(p, eng, cancel=tc.cancelled)
            if cr is None:
                return {'error': 'cancelled'}
            return {'study': study, **SC.summary(cr),
                    'meaning': 'per object class and sector the shortest range out to which the cameras, the lidars '
                               '(points on the object at least the class minimum, summed over lidars, within range on '
                               'a 10 % target, not blocked by the vehicle) and the radars (object centre in a zone, '
                               'range scaled by the fourth root of its cross-section) detect it; verdict redundant = '
                               'two or more modalities reach the required range, single = one, gap = none. '
                               'blocked_pct: share of a lidar\'s points that land on the vehicle or the rig. '
                               'ground_blind_from_body: how far from the body the nearest lidar ground point lies.'}
        if study == 'weather':
            from ..core import weather as WX
            st = WX.settings_of(p)
            if condition in WX.IDS:
                st.condition = condition
            elif condition:
                return {'error': f'condition must be one of {", ".join(WX.IDS)}'}
            tc.status('Weather…')
            wr = WX.run(p, eng, st, cancel=tc.cancelled)
            if wr is None:
                return {'error': 'cancelled'}
            return {'study': study, **WX.summary(wr),
                    'meaning': 'per weather condition: how far straight ahead each object is resolved, the perception '
                               'range\'s sector checks that pass, each lidar\'s and radar\'s range against clear; '
                               'typical models and heuristics as listed in assumptions'}
        if study == 'load_cases':
            from ..core import loadcases as LC
            tc.status('Load cases…')
            rows = LC.evaluate(eng, p, cell=max(res.cell, 0.1))
            return {'study': study, 'note': 'the axle drops are the project\'s load cases (presets are examples, not '
                                            'this vehicle\'s suspension data)',
                    'cases': [{'name': r.name, 'front_drop_mm': _r(r.front_mm, 0), 'rear_drop_mm': _r(r.rear_mm, 0),
                               'pitch_deg': _r(r.pitch_deg, 2), 'blind_m2': _r(r.blind_m2, 3),
                               'blind_change_m2': _r(r.delta_blind, 3), 'min_density_px_cm': _r(r.min_density, 2),
                               'ground_shift_cm': _r(r.ground_shift_cm, 1), 'seam_ghost_cm': _r(r.seam_ghost_cm, 1),
                               'status': r.status} for r in rows]}
        from ..core.tolerance import worst_single_camera
        deg = float(tolerance_deg if tolerance_deg is not None else p.analysis.tol_deg)
        mm = float(tolerance_mm if tolerance_mm is not None else p.analysis.tol_mm)
        tc.status(f'Worst single-camera error at {deg:g}° / {mm:g} mm…')
        eng.vehicle_geom(p)
        b, uid, pert = worst_single_camera(eng, p, deg, mm / 1000.0, cell=max(res.cell, 0.05))
        return {'study': study, 'tolerance': {'deg': deg, 'mm': mm}, 'worst_blind_m2': _r(b, 3),
                'camera': tags.get(uid, uid) or None, 'perturbation': str(pert) if pert is not None else None,
                'baseline_blind_m2': _r(res.metrics['blind_m2'], 3)}
    except (TypeError, ValueError) as e:
        return {'error': f'bad option: {e}'}


VARY = {'pitch': (4.0, 0.25, 15.0), 'yaw': (6.0, 0.5, 25.0), 'roll': (4.0, 0.5, 10.0),   # first step, last step,
        'z': (0.04, 0.005, 0.15), 'x': (0.06, 0.005, 0.20), 'y': (0.04, 0.005, 0.10)}     # default range (±)


def optimise_camera(tc, camera='', vary=None, ranges=None, objective='blind', min_density=None, mirror_partner=True,
                    budget_s=20, **_):
    """Pattern search over one camera's pose (relative to where it is) at the project's ground resolution (5 cm at
    least, so small blind patches count). Nothing changes in the design."""
    p = tc.project
    c = _by_tag(p, camera)
    if c is None:
        return {'error': f'no camera {camera!r}'}
    if c.locked:
        return {'error': f'{c.tag} is locked'}
    keys = [k for k in (vary or ['pitch', 'yaw']) if k in VARY]
    if not keys:
        return {'error': f'vary must name some of {", ".join(VARY)}'}
    if objective not in ('blind', 'density', 'redundancy'):
        return {'error': "objective must be 'blind', 'density' or 'redundancy'"}
    try:
        rng = {k: abs(float((ranges or {}).get(k, VARY[k][2]))) for k in keys}
        need = float(min_density) if min_density is not None else None
        budget = min(max(float(budget_s or 20), 3.0), 60.0)
    except (TypeError, ValueError, AttributeError):
        return {'error': 'ranges, min_density and budget_s must be numbers'}
    cell = max(p.analysis.cell_m, 0.05)
    t0 = time.perf_counter()
    blind0 = [None]

    def score(off):
        trial = p.snapshot()
        ch = {'camera': c.tag, 'mirror_partner': bool(mirror_partner), **{f'd{k}': v for k, v in off.items() if v}}
        _, targets, _, errs = apply_changes(trial, [ch]) if len(ch) > 2 else ([], {'-': 1}, {}, [])
        if not targets:
            return None
        res = tc.engine.analyse(trial, cell=cell)
        if res is None:
            return None
        m = res.metrics
        b, d, r = m['blind_m2'], m['min_density'], m['multi_pct']
        if blind0[0] is None:
            blind0[0] = b
        worse = max(0.0, b - blind0[0] - 0.005) * 1000
        key = {'blind': (round(b, 4), -d), 'density': (worse, -round(d, 3), b), 'redundancy': (worse, -round(r, 2), b)}
        s = key[objective]
        if need is not None:
            s = (round(max(0.0, need - d), 3),) + s
        return s, m

    cur = {k: 0.0 for k in keys}
    first = score(cur)
    if first is None:
        return {'error': 'The analysis cannot run (no vehicle or ROI).'}
    best_s, best_m = first
    start_m = best_m
    steps = {k: VARY[k][0] for k in keys}
    n = 1
    while time.perf_counter() - t0 < budget and n < 160 and not tc.cancelled():
        moved = False
        for k in keys:
            for sgn in (1, -1):
                cand = dict(cur)
                cand[k] = max(-rng[k], min(rng[k], cur[k] + sgn * steps[k]))
                if abs(cand[k] - cur[k]) < 1e-9:
                    continue
                r = score(cand)
                n += 1
                if r is not None and r[0] < best_s:
                    cur, (best_s, best_m), moved = cand, r, True
                    break
            if moved:
                break
        if not moved:
            steps = {k: v / 2 for k, v in steps.items()}
            if all(steps[k] < VARY[k][1] for k in keys):
                break
        tc.status(f'Optimising {c.tag}: {n} trials · blind {best_m["blind_m2"]:.3f} m² · '
                  f'min density {best_m["min_density"]:.2f} px/cm')
    change = {'camera': c.tag, **{f'd{k}': round(v, 1 if k in ('pitch', 'yaw', 'roll') else 3)
                                  for k, v in cur.items() if abs(v) > 1e-9}}
    out = {'camera': c.tag, 'objective': objective, 'varied': {k: f'±{rng[k]:g} {"°" if k in VARY and k not in "xyz" else "m"}'
                                                                for k in keys},
           'search': {'trials': n, 'seconds': _r(time.perf_counter() - t0, 1), 'grid_cell_m': cell,
                      'stopped': 'cancelled' if tc.cancelled() else 'budget' if time.perf_counter() - t0 >= budget
                      else 'converged'},
           'on_search_grid': {'blind_m2': [_r(start_m['blind_m2'], 3), _r(best_m['blind_m2'], 3)],
                              'min_density_px_cm': [_r(start_m['min_density'], 2), _r(best_m['min_density'], 2)],
                              'seen_by_2_or_more_pct': [_r(start_m['multi_pct'], 1), _r(best_m['multi_pct'], 1)]}}
    if len(change) == 1:
        out['result'] = 'no better pose within the ranges; the camera is already at a local optimum for this objective'
        return out
    change['mirror_partner'] = bool(mirror_partner)
    _, check = _simulate(tc, [change])
    eff = check.get('effect', {})
    out['best_change'] = change
    out['checked_at_project_resolution'] = eff or check
    g = lambda k: (eff.get(k, {}).get('after') or 0) - (eff.get(k, {}).get('before') or 0)
    worth = g('blind_m2') <= -0.002 or g('min_density') >= 0.05 or g('multi_pct') >= 0.5
    out['worth_proposing'] = bool(worth)
    out['next'] = ('offer it with propose_changes(changes=[best_change])' if worth else
                   'the gain is negligible (under 0.002 m² blind, 0.05 px/cm, 0.5 % redundancy): do not propose it')
    return out


def update_plan(tc, steps=None, **_):
    good = []
    for st in steps if isinstance(steps, list) else []:
        if isinstance(st, dict) and str(st.get('step', '')).strip():
            status = st.get('status', 'pending')
            good.append({'step': str(st['step']).strip()[:140],
                         'status': status if status in ('pending', 'in_progress', 'done', 'skipped') else 'pending'})
    if not good:
        return {'error': 'steps must be a list of {step, status}'}
    if tc.on_plan is not None:
        tc.on_plan(good[:12])
    return {'plan': 'shown to the user', 'steps': len(good)}


UI_ACTIONS = ('select_cameras', 'frame_point', 'frame_all', 'heatmap', 'overlay', 'open_page')


def show_in_app(tc, action='', cameras=None, x=None, y=None, heatmap=None, overlay=None, on=True, page=None, **_):
    if action not in UI_ACTIONS:
        return {'error': f'action must be one of {", ".join(UI_ACTIONS)}'}
    req = {'action': action}
    if action == 'select_cameras':
        found = [c.tag for c in (_by_tag(tc.project, t) for t in (cameras or [])) if c is not None]
        if not found:
            return {'error': 'name the cameras by tag'}
        req['cameras'] = found
    elif action == 'frame_point':
        try:
            req['x'], req['y'] = float(x), float(y)
        except (TypeError, ValueError):
            return {'error': 'x and y (metres) are needed'}
    elif action == 'heatmap':
        if heatmap not in ('none', 'coverage', 'density', 'redundancy', 'stitched'):
            return {'error': "heatmap must be none, coverage, density, redundancy or stitched"}
        req['heatmap'] = heatmap
    elif action == 'overlay':
        req['overlay'], req['on'] = str(overlay or ''), bool(on)
    elif action == 'open_page':
        req['page'] = str(page or '')
    if tc.on_ui is not None:
        tc.on_ui(req)
    return {'done': action, **{k: v for k, v in req.items() if k != 'action'}}


def suggest_next(tc, items=None, **_):
    """Next steps the user may click under the answer: validated (recommend.clean_next), shown as chips, never run."""
    from . import recommend as RC
    good = RC.clean_next(items)
    if not good:
        return {'error': 'items must be 1-3 of {label, prompt, kind: ask | goal | plan}, each with a label and a prompt'}
    if tc.on_next is not None:
        tc.on_next(good)
    return {'shown': len(good), 'note': 'shown as buttons under your answer; nothing runs unless the user clicks one, '
                                        'and a plan still needs their approval'}


# =========================================================================== the Copilot (copilot_tools.py)
def _copilot(name):
    def fn(tc, **kw):
        from . import copilot_tools as CT
        return getattr(CT, name)(tc, **kw)
    fn.__name__ = name
    return fn


def _plan_kinds():
    from .copilot import KINDS
    return list(KINDS)


_VALUE_ITEM = {'type': 'object', 'properties': {
    'key': {'type': 'string', 'description': 'the setting, dotted for nested ones (scenario.params.gap_m)'},
    'value': {'type': 'string', 'description': 'the value as JSON text: "\\"Town10HD\\"", "30", "true", "[1, 2, 3]"'},
    'source': {'type': 'string', 'enum': ['request', 'copilot'],
               'description': 'request: the user asked for it; copilot: you chose it'},
    'reason': {'type': 'string', 'description': 'one line: why this value'}},
    'required': ['key', 'value', 'source', 'reason']}
_STEP_ITEM = {'type': 'object', 'properties': {
    'kind': {'type': 'string', 'enum': ['carla_run', 'campaign', 'detection', 'critical_carla', 'carla_live',
                                        'experiment', 'sample_dataset', 'study', 'export']},
    'label': {'type': 'string', 'description': 'a few words, e.g. "Dusk rain drive with a crossing"'},
    'values': {'type': 'array', 'items': _VALUE_ITEM,
               'description': 'the values you set; the others keep the page\'s default'}},
    'required': ['kind', 'label', 'values']}
_PLAN_PARAMS = {'title': {'type': 'string', 'description': 'what the plan does, in a few words'},
                'rationale': {'type': 'string', 'description': 'one or two sentences: the request as you read it'},
                'revise': {'type': 'boolean', 'description': 'true: revise the plan on screen (values only say what '
                                                             'changes, steps in the same order); false: a new plan'},
                'steps': {'type': 'array', 'items': _STEP_ITEM}}
_PLAN_REQUIRED = ('title', 'rationale', 'revise', 'steps')


# =========================================================================== registry
_CHANGE_ITEM = {
    'type': 'object',
    'properties': {
        'camera': {'type': 'string', 'description': 'camera tag, e.g. "ML"'},
        **{k: {'type': 'number', 'description': f'new absolute {k} ({"m" if k in "xyz" else "deg"})'} for k in POSE},
        **{dk: {'type': 'number', 'description': f'change of {k} ({"m" if k in "xyz" else "deg"})'}
           for dk, k in DELTAS.items()},
        'lens': {'type': 'string', 'description': 'library lens name or id to fit instead'},
        'visible': {'type': 'boolean', 'description': 'false switches the camera off in the analysis'},
        'mirror_partner': {'type': 'boolean',
                           'description': 'also mirror the change onto the linked left/right partner (default true)'},
        'add': {'type': 'boolean', 'description': 'true: a new camera with this tag at x, y, z, yaw, pitch '
                                                   '(add_camera_options gives one); mirror_partner adds a mirrored pair'},
        'module': {'type': 'string', 'description': 'camera module id of an added camera'},
        'name': {'type': 'string'}, 'location': {'type': 'string'},
    },
    'required': ['camera'],
}
_SEAM_ITEM = {'type': 'object', 'properties': {
    'between': {'type': 'array', 'items': {'type': 'string'}, 'description': 'the two camera tags, e.g. ["QR", "R"]'},
    'angle_deg': {'type': 'number', 'description': 'azimuth about the body centre, counter-clockwise from +x'},
    'auto': {'type': 'boolean', 'description': 'true: back to the automatic placement (no angle)'}},
    'required': ['between']}
_SETTINGS = {'type': 'object', 'properties': {
    'min_density': {'type': 'number', 'description': 'px/cm'}, 'target_density': {'type': 'number', 'description': 'px/cm'},
    'roi_distance': {'type': 'number', 'description': 'm around the body'}}}
_CHANGE_PARAMS = {'changes': {'type': 'array', 'items': _CHANGE_ITEM, 'description': 'camera changes'},
                  'seams': {'type': 'array', 'items': _SEAM_ITEM, 'description': 'stitch seam angles'},
                  'settings': _SETTINGS}


def _PAGING(default, what='rows'):
    from . import paging as PG
    return PG.PARAMS(default, what)


@dataclass
class Tool:
    name: str
    label: str              # what the UI shows while it runs: "Reading coverage"
    description: str
    params: dict
    fn: object
    kind: str = 'read'      # read | compute | simulate | propose | plan | ui | copilot | look
    required: tuple = ()
    vision: bool = False    # returns a picture: offered only to models that take images


TOOLS = [
    Tool('get_overview', 'Read the design overview',
         'The project, vehicle size, every camera (tag, pose, lens, module, field of view, locked, mirrored partner), '
         'the lidars and radars (tag, pose, model, channels and field, range, rate), the rig on the vehicle (roof '
         'racks, masts, enclosures: centre, size, whether they block cameras or carry them), the ROI and the analysis '
         'thresholds. Start here.', {}, get_overview),
    Tool('get_coverage', 'Read coverage figures',
         'Ground coverage figures: blind area, coverage, redundancy, minimum pixel density, and per camera the area it '
         'sees, sees alone, and what would go blind without it; the worst single-camera mounting error.', {},
         get_coverage),
    Tool('get_issues', 'Read the issues list', 'The Issues list (severity, message, cameras involved).',
         _PAGING(ISSUES_PAGE, 'issues'), get_issues),
    Tool('get_camera_library', 'Read the camera library',
         'Every camera module in the library (e-con Systems GMSL2 and FPD-Link modules, and the project\'s own): '
         'sensor, resolution, frame rate, shutter, dynamic range, IP rating, temperature, power, the figures its '
         'source does not give and its page; each lens with the FOV the maker states and the modelled focal length. '
         'Use it to choose a module or lens; change a camera\'s lens with propose_changes (lens id: the camera '
         'moves to that lens\'s module).',
         {'module': {'type': 'string', 'description': 'only modules whose name, id, sensor or interface contain this'},
          **_PAGING(LIBRARY_PAGE, 'modules')},
         get_camera_library),
    Tool('get_camera', 'Read camera details',
         'One camera in detail: pose, lens model, sensor, field of view, mount clearance, coverage, seams, issues.',
         {'camera': {'type': 'string', 'description': 'camera tag'}}, get_camera, required=('camera',)),
    Tool('explain_point', 'Check what sees a point',
         'For one point (metres, vehicle frame), which cameras see it and why not: outside the lens field of view, '
         'outside the image frame, hidden by the body; with pixel density and range.',
         {'x': {'type': 'number'}, 'y': {'type': 'number'},
          'z': {'type': 'number', 'description': 'height, default 0 (ground)'}}, explain_point, required=('x', 'y')),
    Tool('find_blind_regions', 'Find blind regions',
         'Connected blind regions and regions below the minimum density at the analysis height, largest first, each '
         'with where it is and why each camera misses its centre.',
         {'min_area_m2': {'type': 'number', 'description': 'ignore smaller regions (default 0.002)'},
          **_PAGING(REGIONS_PAGE, 'blind regions')},
         find_blind_regions),
    Tool('get_seams', 'Read the stitch seams',
         'The bird\'s-eye stitch seams: per seam its cameras, angle, whether it is placed automatically or by hand, '
         'density along it and the area where the project\'s standing object (a 0.9 m child by default) vanishes at '
         'it (object_vanishes_m2, with the total and the issue), and the advised angle per seam from the Stitch seams '
         'page\'s Suggest seams search (move or keep, with the vanish area each tried angle gave) and the seam changes '
         'that apply it.',
         {'advise': {'type': 'boolean', 'description': 'search for advised angles (default true; a second or two)'}},
         get_seams),
    Tool('get_studies', 'Read the studies',
         'Results of studies already run in the app: objects in the stitched view, the 3D blind volume, parking '
         'guidelines and the worst single-camera error. Use run_study to compute one that has not been run. With '
         'study: one study\'s result by name, exactly as its own get_<name> tool returns it (sync_plan, '
         'power_budget, recording_budget …); study "list" lists every study that can be read this way.',
         {'study': {'type': 'string', 'description': 'a study\'s name (its get_<name> tool without get_, or its page '
                                                     'id), or "list" for the studies there are'},
          'variant': {'type': 'string', 'description': 'with study: the variant, for a study that takes one'},
          **_PAGING(55, 'studies of the list (or rows of a study that pages)')},
         get_studies),
    Tool('get_page_context', 'Read the open page',
         'The page the user has open: what it is for, what it needs before it can run (and where to get it), whether '
         'it was never run, is stale or running, its last result\'s figures and top findings, its settings, the pages '
         'that come before and after it, and the actions the app recommends there (each: ask, plan or open). Read it '
         'when the user asks what to do here or about "this page".', {}, get_page_context),
    Tool('get_rig_health', 'Read the live rig health',
         'While the Live rig page streams the cameras: per camera the measured frame rate against the module\'s, '
         'jitter, dropped frames, resolution, exposure, sharpness, frozen images and a drift indicator, with an '
         'ok / warning / fault verdict and reasons; for the rig the cameras up, the worst frame rate and the sync '
         'skew (software timestamps). Otherwise says it is not streaming and which cameras have a stream set.', {},
         get_rig_health),
    Tool('get_sync_plan', 'Read the sync and timing plan',
         'Camera triggers against the spinning lidar\'s sweep: per camera the crossing time, trigger time, '
         'misalignment of its trigger line and the travel at speed, suggested trigger lines and the worst '
         'misalignment they give, phases for other lidars, and motion blur and rolling-shutter skew at speed with '
         'the longest exposure for the blur limit. Cheap.', {}, get_sync_plan),
    Tool('get_recording_budget', 'Read the recording budget',
         'How much data the rig records: per camera, lidar and radar the data rate and its link load; the totals '
         '(Mbit/s, GB per hour, TB per shift), the write speed the recorder needs against what it has, the network '
         'uplink, hours of driving per disk set, and findings with severities. Cheap.', {}, get_recording_budget),
    Tool('get_power_budget', 'Read the power budget',
         'What the rig draws: per device the steady and peak power, circuit, current and power-cable drop; the totals '
         '(steady and peak W, DC-DC output and input), the alternator margin, the engine-off runtime on the auxiliary '
         'battery, the worst circuit against its fuse, the enclosure heat, and findings with severities. Cheap.',
         {}, get_power_budget),
    Tool('get_gnss_imu', 'Read the GNSS and IMU study',
         'Per GNSS antenna the open sky above its mask, expected satellites, blockers and multipath; the dual-antenna '
         'heading baseline (length, direction, heading error); the IMU lever arms to every antenna and sensor; each '
         'sensor\'s pose error (mm, 1 sigma). Give an antenna tag for its blocked sectors and horizon profile. Cheap.',
         {'antenna': {'type': 'string', 'description': 'optional GNSS antenna tag for the full sky detail'}},
         get_gnss_imu),
    Tool('get_sun_and_dirt', 'Sun glare and dirt',
         'Per camera how often over the campaign the sun is in its image, near it (flare) and low ahead, with the '
         'worst months, hours and headings; per lidar the share with the sun in its field; per camera, lidar window '
         'and radar fascia a dirt and spray score with cleaning advice (a heuristic). The campaign is the project\'s '
         '(location, dates, driving hours, headings); lat, lon, start, end (YYYY-MM-DD), hour_from, hour_to override '
         'it for this answer only. Under a second.',
         {'lat': {'type': 'number'}, 'lon': {'type': 'number'}, 'start': {'type': 'string'},
          'end': {'type': 'string'}, 'hour_from': {'type': 'number'}, 'hour_to': {'type': 'number'}},
         get_sun_and_dirt, 'compute'),
    Tool('get_fleet', 'Read the fleet',
         'The vehicles built to this design and their calibrations: per vehicle and sensor the latest offset from the '
         'plan and its verdict, drifting sensors (trend per 30 days, days until out of tolerance), jumps, outlier '
         'vehicles against the fleet median, systematic offsets, unknown tags, and findings. Cheap.', {}, get_fleet),
    Tool('get_brackets', 'Read the mount brackets',
         'Per camera whether a 3D-printable bracket can hold it at its planned position and angles: mount surface, '
         'flat base or tube clamp, face, standoff and the standoff needed, base size, height and plate angle. About a '
         'second.', {}, get_brackets),
    Tool('get_sample_dataset', 'Read the sample dataset plan',
         'The synthetic drive the rig would record for pipeline tests: settings, frames per channel, keyframes, '
         'approximate size and generation time. Cheap; writes nothing.', {}, get_sample_dataset),
    Tool('get_drive_log_check', 'Read the drive-log check',
         'The last recorded drive checked against the plan (Calibrate ▸ Drive-log check): streams OK/missing, dropped '
         'frames, data rate against the budget, lidar phase lock, worst camera trigger offset, camera rotations with '
         'their confidence, and the findings. Reads the page\'s result; does not read the log. Cheap.', {},
         get_drive_log_check),
    Tool('get_housings', 'Housings in the cameras\' views',
         'What the sensor housings (lidars, radars, GNSS antennas, IMUs) and the other cameras\' modules hide in each '
         'camera\'s image (share and where), a camera inside a housing, and the ground coverage with the housings and '
         'with the body and rig alone. Moderate: two coverage analyses.', {}, get_housings),
    Tool('get_suspension', 'Read the suspension load cases',
         'Load cases from the suspension and the loads (rig, crew, equipment): per case the corner drops, pitch, roll, '
         'the worst camera/sensor move against the calibration load, bump stops; evaluate=true adds the ground figures '
         '(about a second). Cheap without evaluate.', {'evaluate': {'type': 'boolean'}}, get_suspension),
    Tool('get_asbuilt_check', 'Read the as-built check',
         'The last recording of the real rig checked against the plan (Calibrate ▸ As-built check): the verdict, per '
         'camera the mask overlap, outline distance, fitted correction ± error, the lidar estimate and agreement, the '
         'coverage figures plan vs as built, and the findings. Reads the page\'s result; does not read the recording. '
         'Cheap.', {}, get_asbuilt_check),
    Tool('plan_lidar_calibration', 'Plan a lidar–camera calibration',
         'The camera–lidar pairs ranked by shared field; for one pair (camera, lidar tags; default the best) the '
         'checkerboard poses to capture and the uncertainty they would give. About half a second.',
         {'camera': {'type': 'string'}, 'lidar': {'type': 'string'}}, plan_lidar_calibration),
    Tool('calibrate_lidar_camera', 'Run a lidar–camera calibration',
         'Calibrates the lidar to the camera from simulated captures of the planned board poses: verdict, offset from '
         'the plan, 1-sigma uncertainty, undetermined directions. About 8 seconds.',
         {'camera': {'type': 'string'}, 'lidar': {'type': 'string'}}, calibrate_lidar_camera, 'compute'),
    Tool('get_calibration_observability', 'How well the planned calibration pins each sensor',
         'Per camera the 1σ of its pose from the planned boards, the weakest direction and suggested board moves; camera '
         'pairs; lidar–camera pairs; radars; camera–lidar fusion density. About 1–3 s; verify_trials adds a Monte Carlo '
         'check (about 4 s a trial).', {'verify_trials': {'type': 'integer'}}, get_calibration_observability,
         'compute'),
    Tool('get_cable_harness', 'Read the cable harness',
         'Every cable of the rig routed along the body to an entry point and the compute box, with each run\'s '
         'length against its link\'s limit, the GNSS cables\' RF margin and the power pairs\' drop; totals, longest '
         'and tightest run, entry points used, findings. About a second the first time.',
         {'variant': {'type': 'string', 'description': 'variant name or 1-based index (default: the active one)'}},
         get_cable_harness),
    Tool('get_road_and_body_motion', 'Road and body motion',
         'The road under the car and the body motion: blind ground on the road against flat ground, how far the road '
         'stays in view (a crest hides what lies beyond), when bumps and kerbs are first seen, body clearance driving '
         'over them; brake dive, squat and cornering roll per case with each forward camera\'s horizon shift and the '
         'stitched ground shift. A few seconds.', {}, get_road_and_body_motion, 'compute'),
    Tool('get_thermal_and_vibration', 'Thermal and vibration drift',
         'How the midday sun warps the rig and the road shakes it: each camera\'s and sensor\'s worst drift from its '
         'calibration in full sun, camera-lidar and stereo pairs in pixels, each mount\'s first mode and the '
         'resonance flags, and the findings. Under a second.', {}, get_thermal_and_vibration, 'compute'),
    Tool('get_clock_tree', 'Clock tree and time sync',
         'The rig\'s clock distribution (GNSS PPS, gPTP grandmaster, switch, deserializer FSYNC timers) over the fault '
         'scenario: the grandmaster\'s holdover, every camera\'s timestamp error against the lidar and how far it '
         'moves lidar points in the images, and the findings. About a second.', {}, get_clock_tree, 'compute'),
    Tool('get_critical_targets', 'Critical targets and mounting envelopes',
         'The critical targets placed in Analysis ▸ Critical targets: which cameras resolve each one, lidar points and '
         'radars on it, and every camera\'s mounting envelope (how far yaw/pitch/roll and x/y/z may be off before a '
         'target is lost), the binding target, joint share, tolerance verdict. A few seconds with envelopes; '
         'envelopes=false is quick.', {'envelopes': {'type': 'boolean'}}, get_critical_targets, 'compute'),
    Tool('get_materials', 'Materials, glass and wipers',
         'What each radar looks through (the part\'s material and paint, two-way loss, the derated range per zone, '
         'reflection, the radar–fascia gap and multipath risk), each camera behind glass (light passed, apparent '
         'centre shift, dashboard glare) and the windscreen wipers (wiped share of the glass and of each windscreen '
         'camera\'s view). Under a second.', {}, get_materials),
    Tool('get_automation', 'Read the automation',
         'What Vantage regenerates when the design changes (export formats, the folder next to the project, the '
         'requirements check, the trigger: on save, after changes or by hand) and the last runs on this computer: '
         'status, the exit code of the user\'s own command, duration and the files that changed. Says whether a '
         'command is set and approved, never its text; the assistant cannot run it. Cheap.', {}, get_automation),
    Tool('get_experiment', 'Read the designed experiment',
         'The last experiment run on Analysis ▸ Experiments: design, points, factors, per response its range and the '
         'factors that drive it, the best point and, for Monte Carlo, the uncertainty. Reads the page\'s result. '
         'Cheap.', {}, get_experiment),
    Tool('run_validation', 'Validate the models',
         'Check Vantage\'s models against independent references (closed forms, OpenCV, ITU-R tables, published '
         'examples, exact ray casting, Monte Carlo): checks passed, per model, and every failure with its error and '
         'tolerance. quick (default true): one to two minutes on every model; models: ids to run (default all).',
         {'models': {'type': 'array', 'items': {'type': 'string'}}, 'quick': {'type': 'boolean'}}, run_validation,
         'compute'),
    Tool('list_validation_checks', 'List the validation checks',
         'The validation suite\'s models and checks (id, what is compared, the reference, tolerance, unit), without '
         'running them. Cheap.', {'models': {'type': 'array', 'items': {'type': 'string'}},
                                  **_PAGING(CHECKS_PAGE, 'checks')}, list_validation_checks),
    Tool('check_result', 'Check a result file',
         'Where a JSON result the user names came from (its provenance block: study, time, version, project, '
         'variant, command, seeds), whether it is intact, and what differs from now. path: relative to the working '
         'folder or the project\'s folder. Reads the block only; never runs the study.',
         {'path': {'type': 'string'}}, check_result, 'read', ('path',)),
    Tool('get_sim_rig', 'Read the CARLA simulator rig',
         'The variant as the CARLA simulator would run it (Simulate ▸ CARLA): the CARLA car, the step rate, each '
         'camera\'s views, each lidar on CARLA\'s channels, the radars, GNSS, IMUs and the notes. About a second.',
         {'variant': {'type': 'string', 'description': 'variant name or 1-based index (default: the active one)'}},
         get_sim_rig),
    Tool('get_detection_quality', 'Read the detection quality',
         'The last evaluation on Simulate ▸ Detection quality: per recording and class the recall, precision, AP50, '
         'detection range and rig recall over every camera, the differences between rigs with their intervals, '
         'fisheye against pinhole views; else the detector model\'s state and the recordings set up. Cheap.', {},
         get_detection_quality),
    Tool('get_campaign', 'Read the simulation campaign',
         'The last campaign on Simulate ▸ Simulation campaigns: per check and sensor the smallest fault it finds 90 % '
         'of the time, false alarms, estimation accuracy, the weather sweep\'s recall and range against Vantage\'s '
         'weather model; else the stored design (fault sets, seeds, weathers, drives) and its cost estimate. Cheap.',
         {}, get_campaign),
    Tool('get_critical_carla', 'Read the critical targets in CARLA',
         'The last comparison on Simulate ▸ Critical targets in CARLA: agreement of CARLA with the study per camera '
         'view (with its interval), the pixel error, each disagreement and why; else which CARLA actor stands in for '
         'each target and how many drives it takes. Cheap.', {}, get_critical_carla),
    Tool('get_log_replay', 'Read the log replay',
         'The last result on Simulate ▸ Log replay: how well the recorded drive was rebuilt (held-out PSNR, lidar '
         'range error) and what the recorded and the proposed rig show and detect on the same moments, per class and '
         'range. Cheap: it reads the page, never runs it.', {}, get_log_replay),
    Tool('get_online_calib', 'Read the online self-calibration',
         'The last result on Calibrate ▸ Online self-calibration: each camera\'s knocks, excursions and flex relative '
         'to the lidar over a recorded drive, with times, sizes and σ. Cheap: it reads the page, never runs it.', {},
         get_online_calib),
    Tool('get_carla_live', 'Read the CARLA live rig',
         'The CARLA live rig on Simulate ▸ CARLA: whether it streams, the real-time factor, per camera the served '
         'frame rate, latency, faults injected and rig health\'s verdict and drift. Read-only. Cheap.', {},
         get_carla_live),
    Tool('get_ground_truth', 'Read a CARLA drive\'s ground truth',
         'A CARLA drive recorded with ground truth: frames and sweeps labelled, objects by class, the semantic '
         'lidar\'s match, traffic lights and signs, the scenario\'s events and the faults injected. run: the run '
         'folder, relative to the working folder or the project\'s folder. Reads the files only.',
         {'run': {'type': 'string'}}, get_ground_truth, 'read', ('run',)),
    Tool('get_requirements', 'Read the requirements scorecard',
         'The project\'s requirements with value, target, margin and pass/fail, and the verdict. Cheap metrics at once; '
         'run=true also runs the studies the others need (seconds).',
         {'run': {'type': 'boolean'}}, get_requirements, 'compute'),
    Tool('get_requirement_metrics', 'List the requirement metrics',
         'The metrics a requirement can use: id, label, unit, study, parameters with the project\'s choices.',
         {}, get_requirement_metrics),
    Tool('propose_requirements', 'Propose requirements',
         'Propose requirements for the user to review on the scorecard page: items [{metric, params, op, target, '
         'priority, text}] (see get_requirement_metrics), or none to read them from the project brief (or text).',
         {'items': {'type': 'array', 'items': {'type': 'object'}}, 'text': {'type': 'string'}},
         propose_requirements, 'propose'),
    Tool('get_catalogue', 'Read the Copilot\'s catalogue',
         'What a plan can use: towns, weathers (CARLA presets and Vantage conditions), scenarios and their '
         'parameters, fault kinds and their ranges, actor kinds, the rig\'s tags, the detector model\'s state, the '
         'recordings found (CARLA drives with ground truth, newest first), past runs and approved plans, export '
         'formats, studies, plan kinds. Call it before propose_plan to use real names. Cheap.',
         {'topic': {'type': 'string', 'enum': ['towns', 'weathers', 'scenarios', 'faults', 'actors', 'rig', 'detector',
                                               'recordings', 'past_runs', 'export_formats', 'studies', 'plan_kinds']},
          **_PAGING(40, 'recordings or past drives')},
         _copilot('get_catalogue'), 'read', ('topic',)),
    Tool('get_plan_settings', 'Read a run\'s settings',
         'Every setting of a kind of plan step as the page holds it now: key (dotted for nested ones), value, range '
         'or choices. Cheap.',
         {'kind': {'type': 'string', 'enum': ['carla_run', 'campaign', 'detection', 'critical_carla', 'carla_live',
                                              'experiment', 'sample_dataset', 'study', 'export']}},
         _copilot('get_plan_settings'), 'read', ('kind',)),
    Tool('explain_limit', 'Explain a documented limit',
         'A documented limit of the simulation or the app in plain words: render_budget, weather_sensors, '
         'asbuilt_carla, ports, memory, detector, faults, carla_vehicle, live, sample_dataset, experiment_carla.',
         {'topic': {'type': 'string', 'enum': ['render_budget', 'weather_sensors', 'asbuilt_carla', 'ports', 'memory',
                                               'detector', 'faults', 'carla_vehicle', 'live', 'sample_dataset',
                                               'experiment_carla']}},
         _copilot('explain_limit'), 'read', ('topic',)),
    Tool('estimate_plan', 'Estimate a plan',
         'The estimate of a plan\'s steps (CARLA time, frames and labels, disk, drives, points) from the app\'s own '
         'estimators, without showing anything to the user. Same input as propose_plan. About a second a CARLA '
         'step.', dict(_PLAN_PARAMS), _copilot('estimate_plan'), 'read', _PLAN_REQUIRED),
    Tool('validate_plan', 'Check a plan',
         'Check a plan\'s steps as the app will run them (each page\'s settings rules, the render budget, the '
         'memory free, the CARLA port, the detector model) and list the documented limits that apply, without '
         'showing it to the user. Same input as propose_plan.', dict(_PLAN_PARAMS), _copilot('validate_plan'), 'read',
         _PLAN_REQUIRED),
    Tool('propose_plan', 'Propose a plan',
         'Create (revise=false) or revise (revise=true) the plan shown to the user: steps of kind carla_run, '
         'campaign, detection, critical_carla, carla_live, experiment, sample_dataset, study or export, each with the '
         'values you set ({key, value as JSON text, source, reason}). The app fills in every other value, checks each '
         'step and estimates it; the user approves, edits or rejects it. Nothing runs until they approve. Returns '
         'the plan with its errors (an invalid plan cannot be approved), warnings and estimate.',
         dict(_PLAN_PARAMS), _copilot('propose_plan'), 'copilot', _PLAN_REQUIRED),
    Tool('compare_variants', 'Compare variants',
         'Analyse layout variants of this project side by side (blind area, coverage, redundancy, density, issues). '
         'All variants unless named.', {'variants': {'type': 'array', 'items': {'type': 'string'}},
                                        **_PAGING(VARIANTS_PAGE, 'variants')},
         compare_variants, 'compute'),
    Tool('run_study', 'Run a study',
         'Compute a study now (a few seconds; blind_volume on the project\'s own grid, the rest on 10 cm grids): '
         'blind_volume (where a pole, child or adult goes unseen, up to `height`), stitched_objects (where an object of `object_height` vanishes at the seams, with seam '
         'advice), load_cases (the project\'s axle drops), mounting_tolerance (worst blind area when one camera is off '
         'by tolerance_deg / tolerance_mm), perception_range (how far out cars, pedestrians, cyclists and signs are '
         'resolved per sector against the required ranges, and the stereo camera pairs), sensor_coverage (with '
         'lidars or radars: per object and sector the camera, lidar and radar ranges and whether two, one or no '
         'modality reaches the required range; the share of each lidar\'s points the vehicle blocks, its ground blind '
         'zone, and how much of each camera image a lidar covers), weather (rain, fog, snow and night: per condition '
         'how far ahead each object is resolved, the sector checks that pass and each lidar\'s and radar\'s range '
         'against clear; `condition` picks the one the perception range shows, default the project\'s).',
         {'study': {'type': 'string', 'enum': list(STUDIES)}, 'height': {'type': 'number'},
          'object_height': {'type': 'number'}, 'tolerance_deg': {'type': 'number'}, 'tolerance_mm': {'type': 'number'},
          'condition': {'type': 'string', 'enum': list(_WEATHER_IDS)}},
         run_study, 'compute', ('study',)),
    Tool('optimise_camera', 'Optimise a camera',
         'Search one camera\'s pose (relative to where it is now, within ranges) for the best blind area, minimum '
         'density or redundancy, optionally keeping a minimum density; the mirrored partner follows. Returns the best '
         'change, checked at the project\'s resolution, ready for propose_changes. Takes up to budget_s seconds.',
         {'camera': {'type': 'string'},
          'vary': {'type': 'array', 'items': {'type': 'string', 'enum': list(VARY)},
                   'description': 'default ["pitch", "yaw"]'},
          'ranges': {'type': 'object', 'description': 'max change per variable, e.g. {"pitch": 10, "z": 0.05} (deg, m)'},
          'objective': {'type': 'string', 'enum': ['blind', 'density', 'redundancy']},
          'min_density': {'type': 'number', 'description': 'px/cm the result must keep everywhere'},
          'mirror_partner': {'type': 'boolean'}, 'budget_s': {'type': 'number', 'description': '3–60, default 20'}},
         optimise_camera, 'compute', ('camera',)),
    Tool('simulate_changes', 'Simulate a change',
         'Run the analysis with camera, seam or threshold changes applied to a copy of the design and report the '
         'effect (blind area, coverage, density, issues) and the stitched view before and after: per seam its angle, '
         'density and where the standing object vanishes (object_vanishes_m2), the total, and its issue. A seam: '
         'between two tags with angle_deg, or auto: true to return it to the automatic placement. Nothing changes in '
         'the user\'s design.',
         dict(_CHANGE_PARAMS), simulate_changes, 'simulate'),
    Tool('propose_changes', 'Propose a change',
         'Offer changes to the user: they see them with the predicted effect and apply them as one undo step (or as '
         'a new variant), or discard them. Simulate first. Give a short title and a one-sentence rationale.',
         {**_CHANGE_PARAMS, 'title': {'type': 'string', 'description': 'e.g. "Lower the mirror cameras 20 mm"'},
          'rationale': {'type': 'string'}}, propose_changes, 'propose'),
    Tool('update_plan', 'Update the plan',
         'Show your plan to the user as a checklist and keep it current: call it first with the steps, then again '
         'whenever a step starts (in_progress) or ends (done / skipped).',
         {'steps': {'type': 'array', 'items': {'type': 'object', 'properties': {
             'step': {'type': 'string'}, 'status': {'type': 'string', 'enum': ['pending', 'in_progress', 'done', 'skipped']}},
             'required': ['step', 'status']}}}, update_plan, 'plan', ('steps',)),
    Tool('show_in_app', 'Show in Vantage',
         'Show something to the user in the app (does not change the design): select_cameras (cameras), '
         'frame_point (x, y: frames the views on a ground point and marks it), frame_all, heatmap '
         '(none | coverage | density | redundancy | stitched), overlay (overlay key such as camlight, volume, '
         'guidelines, frustums, sensors, critical, wipers, harness, clocktree; on), open_page (viewports | camviews | volume | '
         'perception | tolerance | compare | rig | coverage | timing | clock_tree | recording | power | gnss | '
         'exposure | isp | fleet | brackets | dataset | drivelog | asbuilt | online_calib | requirements | '
         'lidar_calib | critical | materials | automation | '
         'terrain | thermo_vib | harness | observability | experiments | sim | detection | splat | campaign | '
         'critical_carla | rig_perception | foundation | robust_perception | risk_coverage | designer | perf_model | '
         'fleet_twin; splat holds the Re-drive tab).',
         {'action': {'type': 'string', 'enum': list(UI_ACTIONS)}, 'cameras': {'type': 'array', 'items': {'type': 'string'}},
          'x': {'type': 'number'}, 'y': {'type': 'number'}, 'heatmap': {'type': 'string'}, 'overlay': {'type': 'string'},
          'on': {'type': 'boolean'}, 'page': {'type': 'string'}}, show_in_app, 'ui', ('action',)),
    Tool('suggest_next', 'Suggest next steps',
         'At the end of an answer, only when a next step is genuinely useful: up to 3 short follow-ups shown as '
         'buttons under your answer. Each has a label (a few words, action first), the prompt sent if the user clicks '
         'it, and a kind: ask (a question to you), goal (agent mode) or plan (a run planned for approval). Nothing runs '
         'unless the user clicks; do not repeat what you just did.',
         {'items': {'type': 'array', 'description': '1 to 3 next steps', 'items': {'type': 'object', 'properties': {
             'label': {'type': 'string', 'description': 'what the button says, e.g. "Check QR\'s tolerance"'},
             'prompt': {'type': 'string', 'description': 'the message sent when it is clicked'},
             'kind': {'type': 'string', 'enum': ['ask', 'goal', 'plan']}},
             'required': ['label', 'prompt', 'kind']}}}, suggest_next, 'ui', ('items',)),
    Tool('look', 'Look at the design',
         'See a picture of the design, drawn from Vantage\'s own analysis (never a photo): view top = the bird\'s-eye '
         'coverage map of the ROI ground (blind cells red, below the minimum density amber, the rest shaded by pixel '
         'density, or with layer redundancy by how many cameras see them; the vehicle outline, each camera\'s tag '
         'and heading, the largest blind patches numbered, a scale bar and a legend; front at the top, the left on '
         'the left); closeup = the same around one ground point (x, y; radius_m, default 1, at most 5) with the '
         'analysis cells; camera = what one camera sees in a synthetic parking scene (same lens, pose and body '
         'occlusion). Returns the picture with a caption and the figures it shows. Use it for spatial questions '
         '(where, which side, the shape of a gap, what a camera sees); quote numbers from the figures and the other '
         'tools, not from the pixels. About 1,300 image tokens per picture; one or two per answer. The picture is '
         'project data: it goes only to this conversation\'s provider, inside the question the user sent.',
         {'view': {'type': 'string', 'enum': ['top', 'closeup', 'camera']},
          'layer': {'type': 'string', 'enum': ['density', 'redundancy'], 'description': 'top and closeup: the '
                                                                                         'shading (default density)'},
          'camera': {'type': 'string', 'description': 'camera: the camera tag'},
          'x': {'type': 'number', 'description': 'closeup: ground point x (m)'},
          'y': {'type': 'number', 'description': 'closeup: ground point y (m)'},
          'radius_m': {'type': 'number', 'description': 'closeup: half the window width (m), default 1'}},
         look, 'look', ('view',), vision=True),
    Tool('get_design_log', 'Read the design log',
         'The project\'s design log, kept with the project: decisions, rejected ideas (with the change and its effect '
         'when a proposal was discarded), constraints and notes, each with the cameras or sensors it concerns, its '
         'date and whether the user wrote it or accepted it from you.', _PAGING(LOG_PAGE, 'entries'),
         get_design_log),
    Tool('read_more', 'Read the rest of a long result',
         'The next piece of a result that was too long for one answer: a result that was cut short names its cursor '
         '(cut_short or note: read_more(cursor="more:3")); each piece names the next (next_cursor) until it is null. '
         'The pieces are the whole result as JSON text, in order. Results stay readable for a while (the last dozen '
         'long ones); after that, call the tool again.',
         {'cursor': {'type': 'string', 'description': 'the cursor a cut result or the piece before named'},
          'limit': {'type': 'integer', 'description': 'characters in this piece (default 12000)'}},
         read_more, 'read', ('cursor',)),
    Tool('add_design_log', 'Propose a design-log entry',
         'Propose an entry for the design log (a decision the user made, an idea they rejected, a constraint they '
         'stated, a note worth keeping). The user sees it and accepts it or not; nothing is written otherwise. Only '
         'for what the user said or decided in this conversation; one short sentence, with the tags it concerns.',
         {'kind': {'type': 'string', 'enum': ['decision', 'rejected', 'constraint', 'note']},
          'text': {'type': 'string', 'description': 'one sentence, e.g. "keep F above 0.55 m for the tow bar"'},
          'about': {'type': 'array', 'items': {'type': 'string'}, 'description': 'camera or sensor tags'}},
         add_design_log, 'propose', ('kind', 'text', 'about')),
]
# the whole-rig tools (assistant/rig_tools.py; rig_tools imports from this module lazily, so the import is safe here)
try:
    from .rig_tools import TOOLS_RIG as _RIG
except Exception as _e:                     # noqa: BLE001 — a broken rig_tools never takes the assistant down
    import logging as _logging
    # imported the other way round (rig_tools first) it is only half loaded here and registers itself when done
    _half = isinstance(_e, ImportError) and ('partially initialized' in str(_e) or 'cannot import name' in str(_e))
    if not _half:
        _logging.getLogger(__name__).warning('the whole-rig tools are not available: %s: %s', type(_e).__name__, _e)
    _RIG = []
TOOLS += [t for t in _RIG if t.name not in {x.name for x in TOOLS}]
# round 14's study tools (assistant/r14_tools.py: perception in the loop, re-drive, the design agent, the learned
# model, foundation models, robust perception, risk-weighted coverage, the fleet twin)
try:
    from .r14_tools import TOOLS_R14 as _R14
except Exception as _e:                     # noqa: BLE001 — a broken module never takes the assistant down
    import logging as _logging
    _half = isinstance(_e, ImportError) and ('partially initialized' in str(_e) or 'cannot import name' in str(_e))
    if not _half:
        _logging.getLogger(__name__).warning('the round-14 study tools are not available: %s: %s', type(_e).__name__,
                                             _e)
    _R14 = []
TOOLS += [t for t in _R14 if t.name not in {x.name for x in TOOLS}]
# round 17's study tools (assistant/r17_tools.py: thermal cameras, event cameras, FMCW lidar, imaging radar …)
try:
    from .r17_tools import TOOLS_R17 as _R17
except Exception as _e:                     # noqa: BLE001 — a broken module never takes the assistant down
    import logging as _logging
    _logging.getLogger(__name__).warning('the round-17 study tools are not available: %s: %s', type(_e).__name__, _e)
    _R17 = []
TOOLS += [t for t in _R17 if t.name not in {x.name for x in TOOLS}]
# round 18's study tools (assistant/r18_tools.py)
try:
    from .r18_tools import TOOLS_R18 as _R18
except Exception as _e:                     # noqa: BLE001 — a broken module never takes the assistant down
    import logging as _logging
    # (imported first, r18_tools is half-built here: it adds its tools itself when it finishes, r18_tools.register)
    if not (isinstance(_e, ImportError) and ('partially initialized' in str(_e) or 'cannot import name' in str(_e))):
        _logging.getLogger(__name__).warning('the round-18 study tools are not available: %s: %s',
                                             type(_e).__name__, _e)
    _R18 = []
TOOLS += [t for t in _R18 if t.name not in {x.name for x in TOOLS}]
BY_NAME = {t.name: t for t in TOOLS}


def input_schema(t: Tool) -> dict:
    return {'type': 'object', 'properties': t.params, **({'required': list(t.required)} if t.required else {})}


def offered(vision=True) -> list:
    """The tools a model is offered: without image input, not the ones that return pictures."""
    return [t for t in TOOLS if vision or not t.vision]


def _nullable(t: Tool) -> dict:
    """The input schema with null allowed for each optional argument: some models write null for an argument they do
    not set, and the server refuses a call that does not match its schema. The null is dropped before the call runs."""
    s = input_schema(t)
    props = {}
    for k, p in t.params.items():
        if k not in t.required and isinstance(p.get('type'), str):
            p = {**p, 'type': [p['type'], 'null']}
            if 'enum' in p:
                p['enum'] = list(p['enum']) + [None]
        props[k] = p
    return {**s, 'properties': props}


def schemas(vision=True, nullable=False) -> list:
    return [{'type': 'function', 'function': {'name': t.name, 'description': t.description,
                                              'parameters': _nullable(t) if nullable else input_schema(t)}}
            for t in offered(vision)]


_JSON_TYPES = {'string': (str,), 'boolean': (bool,), 'object': (dict,), 'array': (list,)}


def _check(schema, v, path, out):
    """Problems of v against a JSON schema (the subset the tools use: type, enum, properties, required, items)."""
    t = schema.get('type')
    where = path or 'input'
    if t in ('number', 'integer'):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
            out.append(f'{where}: a {t} is expected, not {json.dumps(v, default=str)[:40]}')
            return
        if t == 'integer' and float(v) != int(v):
            out.append(f'{where}: an integer is expected')
            return
    elif t in _JSON_TYPES:
        if not isinstance(v, _JSON_TYPES[t]):
            out.append(f'{where}: a {t} is expected, not {type(v).__name__}')
            return
    if 'enum' in schema and v not in schema['enum']:
        out.append(f'{where}: {json.dumps(v, default=str)[:40]} is not one of {", ".join(map(str, schema["enum"]))}')
        return
    if t == 'object' and isinstance(v, dict) and isinstance(schema.get('properties'), dict):
        props = schema['properties']
        for k in schema.get('required', ()):
            if k not in v:
                out.append(f'{where}: {k} is missing')
        for k, x in v.items():
            if k not in props:
                out.append(f'{where}: no parameter {k!r}')
            else:
                _check(props[k], x, f'{path}.{k}' if path else k, out)
    if t == 'array' and isinstance(v, list) and isinstance(schema.get('items'), dict):
        for i, x in enumerate(v[:500]):
            _check(schema['items'], x, f'{where}[{i}]', out)


def validate_args(name: str, args) -> list:
    """Problems of a tool call's parsed input against the tool's schema ([] when it is valid). The Claude provider
    streams tool inputs eagerly, so an input may arrive cut short or mistyped: it is checked before any tool runs."""
    t = BY_NAME.get(name)
    if t is None:
        return [f'unknown tool {name!r}']
    out = []
    _check(input_schema(t), args, '', out)
    return out


def run_full(tc, name: str, args: dict, cap=MAX_CHARS) -> tuple[str, bool, list]:
    """(JSON text for the model, ok, pictures): a tool that draws (look) hands its vision.Picture objects back
    separately, so the provider can send them as images next to the text. cap: the most characters of text (the
    in-app chat's limit by default; the MCP server passes its own, larger one)."""
    t = BY_NAME.get(name)
    if t is None:
        return dump({'error': f'unknown tool {name!r}'}), False, []
    try:
        out = t.fn(tc, **(args if isinstance(args, dict) else {}))
    except Exception as e:                          # a tool must never take the conversation down
        return dump({'error': f'{type(e).__name__}: {e}'}), False, []
    pics = []
    if isinstance(out, dict) and '_pictures' in out:
        out = dict(out)
        pics = list(out.pop('_pictures') or [])
    return dump(out, cap), not (isinstance(out, dict) and 'error' in out and len(out) <= 2), pics


def run(tc, name: str, args: dict) -> tuple[str, bool]:
    """(JSON text for the model, ok)."""
    text, ok, _ = run_full(tc, name, args)
    return text, ok
