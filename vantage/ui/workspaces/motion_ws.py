"""Analysis ▸ Motion and shutter: what the pixels still resolve while the car moves (core.motion_blur).

Centre, first: the answer users ask for, per camera: the longest exposure at the set speed and the top speed at the
set exposure up to which it keeps the ground it passes standing still, with the tightest camera in two large figures
above the table; then the findings. Right: the map (the blur in pixels, the motion-limited density on the ground and
on a crossing target, or what the motion costs each cell) and the picked camera's rolling-shutter figures and inputs,
each with where it comes from. Left: the settings.

Defaults nobody chose. The study needs two figures only the user knows: the speed driven and the cameras' exposure
time. Out of the box they are 50 km/h and the Sync and timing page's exposure (2 ms), and on most rigs nothing
passes at those. Until the user has set or confirmed both (inputs_chosen), the page is in a neutral state:
- a framed notice says which inputs are assumed and offers "Use 50 km/h and 2 ms" (one undo step that stores both as
  this study's own settings); typing a value into either field does the same for that field;
- the figures are worked out and shown without a colour of alarm, and no findings are raised: the run uses the
  study's settings with its finding thresholds out of reach (run_settings), which also keeps the result out of the
  Issues list (core.motion_blur.issues reads the cache for the project's own settings, and this run is not that).
The readout time is never part of that gate: no camera module in the library states one, so it stays marked assumed
in the settings and in the inputs table until the user enters the sensor's."""
from __future__ import annotations

import dataclasses

import numpy as np
from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ...core import motion_blur as MB
from ..gridmap import GridMap
from ..pagebase import PageBase, Section as S, study
from ..widgets import ROW_H, Note, ScrubSpinBox, Section, SegmentedControl, label
from .common18 import Findings, Notice, basis_word, fill, fit_rows, table
from .recording_ws import Tile

MAPS = (('blur', 'Blur'), ('density', 'On the ground'), ('density_target', 'Crossing target'), ('limits', 'Limits'))
MAP_TITLE = {'blur': 'Motion blur during the exposure',
             'density': 'Motion-limited density on the ground, along the blur',
             'density_target': 'Motion-limited density on a crossing target',
             'limits': 'What the motion costs each cell against the minimum density'}
# (section, key, label, decimals, unit, step, tooltip)
FIELDS = (
    ('Driving', 'speed_kmh', 'Speed', 0, 'km/h', 5.0, 'The vehicle\'s speed, straight ahead'),
    ('Driving', 'yaw_rate_deg_s', 'Yaw rate', 1, '°/s', 1.0, 'Turning, degrees per second (positive: to the left)'),
    ('Driving', 'target_speed_kmh', 'Target crosses at', 1, 'km/h', 1.0,
     'A target crossing the line of sight (a walking pedestrian: 5 km/h); 0: standing'),
    ('Cameras', 'exposure_ms', 'Exposure', 2, 'ms', 0.1,
     'The exposure time of every camera. Until you enter one it is the Sync and timing page\'s exposure setting '
     '(assumed); 0 goes back to that'),
    ('Cameras', 'readout_ms', 'Readout', 1, 'ms', 1.0,
     'Rolling-shutter readout, first row to last. No camera module in the library states one: until you enter your '
     'sensor\'s it is the Sync and timing page\'s readout setting (assumed); 0 goes back to that'),
    ('Cameras', 'vibration_deg_s', 'Vibration', 1, '°/s', 0.5,
     'RMS angular rate of every camera across its optical axis (0: none)'),
    ('Objects', 'target_height_m', 'Target point at', 2, 'm', 0.05, 'Height of the point on the crossing target'),
    ('Objects', 'object_height_m', 'Upright object', 2, 'm', 0.05,
     'The upright object whose rolling-shutter skew is quoted'),
    ('Objects', 'fusion_range_m', 'Lidar point at', 0, 'm', 5.0,
     'Range of the lidar point whose projection error is quoted'),
    ('Limits', 'keep_pct', 'Keeps', 0, '%', 5.0,
     'A camera "still meets the minimum" while this share of the cells it passes standing still keeps passing'),
    ('Limits', 'skew_limit_px', 'Skew finding from', 1, 'px', 0.5,
     'The rolling-shutter skew above which a finding is raised'),
)
FIELD_LABEL = {k: t for _, k, t, *_ in FIELDS}
CAM_COLS = (('Camera', 'The camera and its lens'),
            ('Longest exposure', 'At the set speed: up to here it keeps the ground it passes standing still'),
            ('Top speed', 'At the set exposure: up to here it keeps that ground'),
            ('Blur', 'Median motion blur over its ground at the set speed and exposure, px'),
            ('Skew', 'Rolling shutter: the shear of the upright object between its foot and its head, px (worst)'),
            ('Lidar point off', 'A lidar point projected into the frame without the row time lands this far off'))
INPUT_COLS = (('Input', 'What this camera\'s figures are worked out from'), ('Value', ''),
              ('Basis', 'datasheet: the maker\'s figure; set: yours; assumed: a default to replace'),
              ('Where from', ''))
INPUT_ROWS = (('shutter', 'Shutter', ''), ('readout_ms', 'Readout', 'ms'), ('exposure_ms', 'Exposure', 'ms'),
              ('vibration_deg_s', 'Vibration', '°/s'), ('frame_period_ms', 'Frame period', 'ms'),
              ('f_number', 'Aperture f/', ''), ('wavelength_um', 'Wavelength', 'µm'))
PREVIEW = {'issue_min_pct': MB.LIMITS['issue_min_pct'][1], 'skew_limit_px': MB.LIMITS['skew_limit_px'][1]}


def inputs_chosen(project) -> dict:
    """Which of the two inputs only the user knows are theirs: {'speed', 'exposure'}. The speed is theirs once the
    study's settings hold one (typed or confirmed); the exposure once the study has its own (not the Sync and timing
    page's figure taken over) or a metering scene to take it from."""
    d = getattr(project.analysis, 'motion', None)
    d = d if isinstance(d, dict) else {}
    try:
        own = float(d.get('exposure_ms') or 0.0) > 0.0
    except (TypeError, ValueError):
        own = False
    return {'speed': 'speed_kmh' in d, 'exposure': own or bool(d.get('exposure_scene'))}


def effective_inputs(project) -> dict:
    """The speed, exposure and readout a run uses now, each with whether it is assumed: {'speed_kmh', 'exposure_ms',
    'readout_ms', 'exposure_assumed', 'readout_assumed'} (the exposure and readout of a camera whose module states
    nothing of its own)."""
    from ...core.timing import TimingSettings
    st = MB.settings_of(project)
    tm = TimingSettings.from_dict(getattr(project.analysis, 'timing', None))
    return {'speed_kmh': st.speed_kmh,
            'exposure_ms': st.exposure_ms if st.exposure_ms > 0 else tm.exposure_ms,
            'exposure_assumed': not (st.exposure_ms > 0 or st.exposure_scene),
            'readout_ms': st.readout_ms if st.readout_ms > 0 else tm.readout_ms,
            'readout_assumed': not st.readout_ms > 0}


def run_settings(project) -> MB.MotionSettings:
    """The settings a run of the page uses: the study's own; while the speed or the exposure is a default nobody
    chose, the same with the finding thresholds out of reach (no finding, and not the Issues list's result)."""
    st = MB.settings_of(project)
    return st if all(inputs_chosen(project).values()) else dataclasses.replace(st, **PREVIEW)


def limit_classes(res) -> tuple:
    """The class map core.motion_blur.map_png draws, as an array and its legend [(value, label, colour)]."""
    b, thr, roi = res.best, res.threshold, res.roi
    cls = np.full(roi.shape, -1, np.int8)
    cls[roi] = 0
    cls[roi & (b['facing'] > 0)] = 1
    cls[roi & (b['still'] >= thr)] = 2
    cls[roi & (b['still'] >= thr) & (b['density'] >= thr)] = 3
    cls[roi & (b['still'] >= thr) & (b['density'] >= thr) & (b['density_target'] >= thr)] = 4
    legend = [(k, text, '#%02x%02x%02x' % (c[2], c[1], c[0]))                 # (the PNG's colours, BGR there)
              for k, (text, c) in enumerate(MB._COLOURS)]                      # noqa: SLF001
    return cls, legend


def _ms(v):
    return '—' if v is None else f'{v:.2f} ms'


def _kmh(v):
    return '—' if v is None else f'{v:.0f} km/h'


class MotionPage(PageBase):
    title = 'Motion and shutter'
    subtitle = 'blur, exposure, rolling shutter'
    blurb = ('While the shutter is open the image moves. How long each camera may expose at your speed, how fast '
             'you may drive at your exposure, and what a rolling shutter does to an upright object and to a lidar '
             'point projected into the frame.')
    # what core.motion_blur.cache_key reads: the cameras with their modules and lenses, the body, the rig and the
    # housings, the region and the analysis grid, the optics of the effective-resolution study and the exposure and
    # readout of Sync and timing
    depends = {S.VARIANT, S.VARIANTS, S.LIBRARY, S.VEHICLE, S.RIG, S.ROI, S.ANALYSIS, S.HARDWARE, study('housings'),
               study('resolution'), study('timing')}
    study_id = 'motion'
    auto_delay_ms = 400
    run_tip = 'Work the motion blur and the rolling-shutter figures out again now'
    export_tip = 'JSON (every camera, input and finding), the cameras and cells as CSV, the map as PNG'
    export_caption = 'Export the motion and shutter study into'
    exported_text = 'Exported the motion and shutter study to {folder}'
    split_sizes = (300, 560, 520)

    def init_state(self):
        self.fields, self.tags = {}, {}
        self.cam_uid = ''
        self._bodies = {}

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        secs = {}
        for group, key, text, dec, unit, step, tip in FIELDS:
            s = secs.get(group)
            if s is None:
                s = secs[group] = Section(group)
                lay.addWidget(s)
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=96)
            f.setToolTip(tip)
            f.committed.connect(lambda v, k=key: self.set_option(k, v))
            self.fields[key] = f
            # the inputs that may be nobody's choice say whose they are; every row has the column, so they line up
            tag = label('', muted=True, small=True)
            tag.setFixedWidth(52)
            if key in ('speed_kmh', 'exposure_ms', 'readout_ms'):
                self.tags[key] = tag
            s.row(text, f, tag, stretch_last=False, tip=tip)
        self.readout_note = Note('', muted=True, small=True)
        secs['Cameras'].add(self.readout_note)

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(420)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        cl.setSpacing(6)
        # what is assumed, and the one click that makes it the user's: only while it is
        self.notice = Notice('', 'Use these', 'Store the speed and the exposure shown as this study\'s own settings '
                                              '(one undo step); findings are raised from then on')
        self.b_confirm = self.notice.button
        self.b_confirm.clicked.connect(lambda: self.confirm_inputs())
        cl.addWidget(self.notice)
        # the headline: the tightest camera's two figures, then every camera
        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.tile_exposure = Tile('Longest exposure', 'At the set speed, the tightest camera: up to here every '
                                                      'camera keeps the ground it passes standing still')
        self.tile_speed = Tile('Top speed', 'At the set exposure, the tightest camera')
        for t in (self.tile_exposure, self.tile_speed):
            t.setMinimumWidth(190)
            tiles.addWidget(t, 1)
        cl.addLayout(tiles)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        self.t_cams = table(CAM_COLS, select=True, widths={0: 110})
        self.t_cams.itemSelectionChanged.connect(self._cam_picked)
        self.t_cams.setMinimumSize(400, ROW_H * 5)
        cl.addWidget(self.t_cams, 1)
        cl.addWidget(label('Findings', bold=True))
        self.findings = Findings('No finding at these settings.')
        cl.addWidget(self.findings)
        return w

    def _right(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(380)
        rl = QVBoxLayout(w)
        rl.setContentsMargins(8, 6, 8, 6)
        self.seg_map = SegmentedControl(list(MAPS), 'blur')
        self.seg_map.setToolTip('What the map shows')
        self.seg_map.changed.connect(self._map_chosen)
        rl.addWidget(self.seg_map)
        self.map = GridMap('Runs by itself when the page shows')
        rl.addWidget(self.map, 1)
        self.cam_head = label('Inputs of the camera', bold=True)
        rl.addWidget(self.cam_head)
        self.t_inputs = table(INPUT_COLS, stretch=3)
        rl.addWidget(self.t_inputs)
        self.shutter_note = Note('', muted=True, small=True)
        rl.addWidget(self.shutter_note)
        return w

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> MB.MotionSettings:
        return MB.settings_of(self.ctx.store.project)

    def chosen(self) -> bool:
        """The speed and the exposure are the user's: findings are raised, the page is out of its neutral state."""
        return all(inputs_chosen(self.ctx.store.project).values())

    def _stored(self) -> dict:
        d = getattr(self.ctx.store.project.analysis, 'motion', None)
        return dict(d) if isinstance(d, dict) else {}

    def set_option(self, key, value) -> bool:
        """One setting, as one undo step on the study's own section. Only the keys the user has set are stored, so
        the speed stays "nobody's" until it is typed or confirmed (typing the value shown confirms it)."""
        if self._syncing:
            return False
        old = self._stored()
        clean = getattr(MB.MotionSettings.from_dict({key: value}), key)
        if key in old and MB.MotionSettings.from_dict(old).to_dict()[key] == clean:
            self._sync_fields()
            return False
        if key in ('exposure_ms', 'readout_ms') and not clean > 0 and not float(old.get(key) or 0.0) > 0:
            self._sync_fields()                      # 0 where nothing was set: still the assumed figure
            return False
        new = dict(old, **{key: clean})
        shown = f'{clean:g}' if isinstance(clean, float) else clean
        return self.edit_settings(new, f'Motion and shutter · {FIELD_LABEL.get(key, key)} {shown}')

    def confirm_inputs(self) -> bool:
        """Make the speed and the exposure shown this study's own settings (one undo step): the neutral state ends."""
        if self._syncing or self.chosen():
            return False
        p = self.ctx.store.project
        eff = effective_inputs(p)
        new = self._stored()
        new['speed_kmh'] = float(eff['speed_kmh'])
        if not inputs_chosen(p)['exposure']:
            new['exposure_ms'] = float(eff['exposure_ms'])
        return self.edit_settings(new, f'Motion and shutter · {eff["speed_kmh"]:g} km/h and '
                                       f'{eff["exposure_ms"]:g} ms confirmed')

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        p = self.ctx.store.project
        st, eff, ch = self.settings, effective_inputs(p), inputs_chosen(p)
        was, self._syncing = self._syncing, True
        try:
            for k, f in self.fields.items():
                f.set_value(float(eff[k]) if k in eff else float(getattr(st, k)))
            self.tags['speed_kmh'].setText('yours' if ch['speed'] else 'default')
            self.tags['exposure_ms'].setText('yours' if ch['exposure'] else 'assumed')
            self.tags['readout_ms'].setText('assumed' if eff['readout_assumed'] else 'yours')
            self.readout_note.setText(
                'The readout is assumed: no camera module in the library states one. Enter your sensor\'s (first '
                'row to last); a global-shutter module needs none.' if eff['readout_assumed'] else '')
            self.readout_note.setVisible(bool(eff['readout_assumed']))
            self._show_notice()
        finally:
            self._syncing = was

    def _show_notice(self):
        p = self.ctx.store.project
        ch, eff = inputs_chosen(p), effective_inputs(p)
        if all(ch.values()):
            self.notice.setVisible(False)
            return
        parts = []
        if not ch['speed']:
            parts.append(f'the speed is the default {eff["speed_kmh"]:g} km/h')
        if not ch['exposure']:
            parts.append(f'the exposure is the Sync and timing page\'s {eff["exposure_ms"]:g} ms')
        self.notice.set('Nobody has chosen these yet: ' + ' and '.join(parts) + '. The figures below are worked '
                        'out with them and no findings are raised. Enter the speed you drive at and your cameras\' '
                        'exposure on the left, or keep the values shown.',
                        f'Use {eff["speed_kmh"]:g} km/h and {eff["exposure_ms"]:g} ms')
        self.notice.setVisible(True)

    # ------------------------------------------------------------------ running
    def key(self):
        p = self.ctx.store.project
        return MB.cache_key(p, run_settings(p))

    def running_text(self, snapshot):
        return 'Working out the image motion of every camera…'

    def compute(self, snapshot, engine, progress, cancel):
        res = MB.run(snapshot, engine, settings=run_settings(snapshot), progress=progress, cancel=cancel)
        vg = engine.vehicle_geom(snapshot, snapshot.variant) if res is not None and engine is not None else None
        if vg is not None:                       # the car's box on the map (no vehicle model: the map has none)
            lo, hi = vg.bbox
            self._bodies[res.variant_uid] = (float(lo[0]), float(hi[0]), float(max(abs(lo[1]), abs(hi[1]))))
        return res

    def is_preview(self, res=None) -> bool:
        """The result held was worked out in the neutral state (defaults nobody chose, no findings)."""
        res = self.result if res is None else res
        if res is None or not all(getattr(res.settings, k) == v for k, v in PREVIEW.items()):
            return False
        own = self.settings                          # (unless those thresholds are the user's own settings)
        return not all(getattr(own, k) == v for k, v in PREVIEW.items())

    def tightest(self, res):
        """The camera with the shortest longest-exposure (the one that binds), or None."""
        rows = [c for c in res.cams if c.get('max_exposure_ms') is not None]
        return min(rows, key=lambda c: c['max_exposure_ms']) if rows else None

    def describe(self, res):
        if not res.cams:
            return f'{res.variant}: no visible camera'
        st, m = res.settings, res.metrics
        ex = sorted({c['inputs']['exposure_ms']['value'] for c in res.cams})
        exs = f'{ex[0]:g} ms' if len(ex) == 1 else f'{ex[0]:g}–{ex[-1]:g} ms'
        t = self.tightest(res)
        tight = (f'{t["tag"]} keeps its ground up to {_ms(t["max_exposure_ms"])} at {st.speed_kmh:g} km/h, or '
                 f'{_kmh(t["top_speed_kmh"])} at {exs}') if t is not None else 'no camera passes standing still'
        if self.is_preview(res):
            return f'{res.variant}: {tight}. Defaults nobody chose: set or confirm the speed and the exposure.'
        return (f'{res.variant}: at {st.speed_kmh:g} km/h and {exs} {m["moving_ok_pct"]:.0f} % of the ROI keeps '
                f'{m["threshold_px_cm"]:g} px/cm; {tight} · {res.seconds:.2f} s')

    def on_project_replaced(self):
        self.cam_uid = ''
        self._bodies = {}

    # ------------------------------------------------------------------ views
    def _map_chosen(self, *_):
        self._show_map(self.result)

    def _cam_picked(self):
        res = self.result
        r = self.t_cams.currentRow()
        if res is None or not 0 <= r < len(res.cams) or self._syncing:
            return
        self.cam_uid = res.cams[r]['uid']
        self._show_camera(res)

    def show_result(self, res):
        self._show_notice()
        self._show_map(res)
        if res is None or not res.cams:
            for t in (self.tile_exposure, self.tile_speed):
                t.set('—')
            self.head.setText('Runs by itself when the page shows.' if res is None
                              else 'No visible camera on this variant.')
            fill(self.t_cams, [])
            fill(self.t_inputs, [])
            self.shutter_note.setText('')
            self.findings.set([], none_text='')
            return
        st, preview = res.settings, self.is_preview(res)
        t = self.tightest(res)
        ex = sorted({c['inputs']['exposure_ms']['value'] for c in res.cams})
        exs = f'{ex[0]:g} ms' if len(ex) == 1 else f'{ex[0]:g}–{ex[-1]:g} ms'
        if t is None:
            self.tile_exposure.set('—', '', 'no camera passes the minimum standing still')
            self.tile_speed.set('—', '', '')
        else:
            # a colour only once the inputs are the user's: then it says whether their exposure and speed hold
            holds = t['max_exposure_ms'] >= t['inputs']['exposure_ms']['value'] - 1e-9
            sev = None if preview else ('good' if holds else 'warning')
            self.tile_exposure.set(f'{t["max_exposure_ms"]:.2f}', 'ms', f'at {st.speed_kmh:g} km/h · {t["tag"]} is '
                                   'the tightest', sev)
            top = t['top_speed_kmh']
            self.tile_speed.set('—' if top is None else f'{top:.0f}', 'km/h', f'at {exs} · {t["tag"]}', sev)
        self.head.setText(f'Up to these figures a camera keeps {st.keep_pct:g} % of the ground it passes at '
                          f'{res.threshold:g} px/cm standing still ({res.criterion.upper()} counted).')
        rows, tips = [], {}
        for i, c in enumerate(res.cams):
            roi, sk, lp = c.get('roi') or {}, c.get('skew_worst') or {}, c['lidar_projection']
            blur = (roi.get('blur_px') or {}).get('median')
            rows.append([f'{c["tag"]} · {c["lens"]}', _ms(c['max_exposure_ms']), _kmh(c['top_speed_kmh']),
                         '—' if blur is None else f'{blur:.1f} px',
                         '—' if not sk else f'{sk["skew_px"]:.0f} px',
                         '—' if not lp['worst_px'] else f'{lp["worst_px"]:.0f} px ({lp["worst_cm"]:.0f} cm)'])
            tips[(i, 1)] = c.get('max_exposure_note') or rows[-1][1]
            tips[(i, 2)] = c.get('top_speed_note') or rows[-1][2]
            tips[(i, 0)] = c.get('scope', '')
        was, self._syncing = self._syncing, True
        try:
            fill(self.t_cams, rows, right=(1, 2, 3, 4, 5), tips=tips)
            uids = [c['uid'] for c in res.cams]
            if self.cam_uid not in uids:
                self.cam_uid = t['uid'] if t is not None else (uids[0] if uids else '')
            if self.cam_uid:
                self.t_cams.selectRow(uids.index(self.cam_uid))
        finally:
            self._syncing = was
        if preview:
            self.findings.set([], none_text='No findings are raised while the speed or the exposure is a default '
                                            'nobody chose.')
        else:
            assumed = any(basis_word(c['inputs']['readout_ms']['status']) == 'assumed' for c in res.cams)
            extra = [{'severity': '', 'message': n} for n in res.notes]
            if assumed and any(f.get('kind') == 'rolling_skew' for f in res.findings):
                extra.append({'severity': '', 'message': 'The rolling-shutter figures rest on an assumed readout '
                                                         'time: enter your sensor\'s under Cameras.'})
            self.findings.set(res.findings + extra)
        self._show_camera(res)

    def _show_map(self, res):
        if res is None or not res.cams:
            self.map.clear('No visible camera on this variant' if res is not None else None)
            return
        mode = self.seg_map.value() or 'blur'
        body = self._bodies.get(res.variant_uid)
        seen = res.roi & (res.best['facing'] > 0)
        if mode == 'limits':
            cls, legend = limit_classes(res)
            self.map.set_classes(cls, res.grid, legend, MAP_TITLE[mode], body=body)
        elif mode == 'blur':
            self.map.set_values(res.best['blur'], res.grid, valid=seen, region=res.roi, unit='px',
                                title=MAP_TITLE[mode], vmin=0.0, body=body,
                                note='the camera the coverage analysis picks for each cell')
        else:
            a = res.best[mode]
            self.map.set_values(a, res.grid, valid=seen & (a > 0), region=res.roi, unit='px/cm',
                                title=MAP_TITLE[mode], log=True, mark=res.threshold,
                                mark_text=f'minimum {res.threshold:g} px/cm', body=body,
                                note='grey: region of interest without a figure')

    def _show_camera(self, res):
        c = next((x for x in res.cams if x['uid'] == self.cam_uid), None) if res is not None else None
        if c is None:
            fill(self.t_inputs, [])
            self.shutter_note.setText('')
            return
        self.cam_head.setText(f'Inputs of {c["tag"]}')
        rows, tips = [], {}
        for k, (key, name, unit) in enumerate(INPUT_ROWS):
            d = c['inputs'].get(key) or {}
            v = d.get('value')
            rows.append([name, '—' if v is None else (f'{v:g} {unit}'.strip() if isinstance(v, (int, float)) else v),
                         basis_word(d.get('status')), d.get('status', '')])
            tips[(k, 3)] = str(d.get('status', ''))
        fill(self.t_inputs, rows, right=(1,), tips=tips)
        for r in range(self.t_inputs.rowCount()):            # an assumed input stands out: it is the one to replace
            it = self.t_inputs.item(r, 2)
            if it.text() == 'assumed':
                f = it.font()
                f.setBold(True)
                it.setFont(f)
        fit_rows(self.t_inputs)
        rt, sk, lp = c['row_time'], c.get('skew_worst') or {}, c['lidar_projection']
        text = (f'Rows are read {rt["line_time_us"]:g} µs apart, from {rt["first_row_ms"]:g} to '
                f'{rt["last_row_ms"]:g} ms about the frame\'s timestamp.')
        if sk:
            text += (f' An upright {sk["object_height_m"]:g} m object at x {sk["x"]:.1f} m, y {sk["y"]:.1f} m is '
                     f'sheared by {sk["skew_px"]:.0f} px (its foot and head are read {sk["dt_ms"]:.1f} ms apart).')
        if lp['worst_px']:
            text += (f' A lidar point {lp["range_m"]:g} m away projected without the row time lands up to '
                     f'{lp["worst_px"]:.0f} px ({lp["worst_cm"]:.0f} cm) off.')
        self.shutter_note.setText(text)

    def input_rows(self) -> list:
        t = self.t_inputs
        return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(MB.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)
