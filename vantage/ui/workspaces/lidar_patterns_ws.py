"""Analysis ▸ Lidar scan patterns: where each lidar's points really go (core.lidar_patterns).

Left: the lidar shown, "Try as" (every lidar evaluated as one of the generic models or another lidar model of the
project: a study setting, the project's sensors are not changed), the target (its size, the bearing, the points a
detector needs and the range the finding tests at), and the pattern of the lidar's model: its description as the
model holds it, attach another (a generic model's, or your own as JSON, checked as the MCP server's edit_project
checks it: one undo step on the sensor library) or clear it. Centre: the pattern drawn in azimuth and elevation, one
frame and the integration time beside it. Right: points on the target against the integration time at each range,
the vertical gap between scan lines, the field covered after N frames, the findings.

With no visible lidar on the variant the page says what it needs and offers one click to a variant that has one
(as the imaging radar page does). The study takes a fraction of a second: it runs by itself (ui.pagebase.PageBase)."""
from __future__ import annotations

import json

from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QPlainTextEdit, QVBoxLayout, QWidget

from ...core import lidar_patterns as LP
from ..pagebase import PageBase, Section as S
from ..theme import THEME
from ..widgets import ROW_H, Note, ScrubSpinBox, Section, StatusLine, button, label
from .common18 import Findings, LineChart, Notice, PointCloud, fill, fit_rows, table

FIELDS = (('target_width_m', 'Target width', 2, 'm', 0.1, 'The target: a rectangle facing the lidar'),
          ('target_height_m', 'Target height', 2, 'm', 0.1, 'Standing on the ground (a pedestrian: 0.5 × 1.7 m)'),
          ('bearing_deg', 'Bearing', 0, '°', 5.0, 'Where the target stands: this many degrees to the left of the '
                                                  'lidar\'s forward axis'),
          ('gap_range_m', 'Gap quoted at', 0, 'm', 5.0, 'The range the vertical gap between scan lines is quoted at'),
          ('min_points', 'Detector needs', 0, 'points', 1.0,
           'Points on the target a detector is taken to need (the coverage study\'s pedestrian: 8)'),
          ('issue_range_m', 'Finding at', 0, 'm', 5.0,
           'The finding tests the points in one frame at this range (one of the ranges below)'))
FIELD_LABEL = {k: t for k, t, *_ in FIELDS}
FIELD_LABEL.update(as_model='try as')
TARGET_COLS = (('Range', 'Of the target from the lidar, along the bearing'),
               ('One frame', 'Points on the target in one frame: median (lowest–highest over the start times)'),
               ('Long run', 'The mean per frame the coverage study counts with'),
               ('To reach', 'The integration time after which the target holds the points a detector needs'))
COVER_COLS = (('After', 'Frames gathered'), ('Time', 'Seconds'), ('Field covered', 'Share of the field\'s cells '
                                                                                  'holding a point'))
GENERIC = '(generic)'


def what_it_needs(project) -> dict | None:
    """Why the page has nothing to draw, and the step that gives it something: {'text', 'button', 'variant'};
    None when the active variant has a visible lidar."""
    if LP.lidars_of(project):
        return None
    v = project.variant
    other = next((x for x in project.variants if x.uid != project.active_uid and LP.lidars_of(project, x)), None)
    if other is None:
        return {'text': f'{v.name} has no visible lidar, and no other variant of this project has one: the page '
                        'shows where a lidar\'s points go. Add one (Vehicle ▸ Add lidar), or try a generic pattern '
                        'once there is one.', 'button': '', 'variant': ''}
    name = other.name if len(other.name) <= 30 else other.name[:29].rstrip() + '…'
    return {'text': f'{v.name} has no visible lidar: the page shows where a lidar\'s points go. "{other.name}" '
                    'has one.', 'button': f'Show {name}', 'variant': other.uid}


class LidarPatternsPage(PageBase):
    title = 'Lidar scan patterns'
    subtitle = 'rings, rosette, raster'
    blurb = ('A lidar is not always even rings. Where each lidar\'s points go in one frame and over time, how many '
             'land on a pedestrian-sized target, the gap between its scan lines and how much of its field fills '
             'after a few frames. The generic patterns are illustrations: every figure of them is assumed.')
    # what core.lidar_patterns.cache_key reads: the variant's lidars and their models (patterns included)
    depends = {S.VARIANT, S.VARIANTS, S.LIBRARY}
    study_id = 'lidar_patterns'
    auto_delay_ms = 300
    run_tip = 'Work the scan patterns out again now'
    export_tip = 'JSON (every lidar, its pattern, targets, gaps and coverage), CSV, and the patterns as PNG'
    export_caption = 'Export the lidar scan patterns into'
    exported_text = 'Exported the lidar scan patterns to {folder}'
    split_sizes = (310, 520, 520)

    def init_state(self):
        self.fields = {}
        self.lidar_uid = ''
        self._need = None

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        self.need = Notice('', 'Show it', 'Switch to the variant that has a lidar (one undo step)')
        self.need.button.clicked.connect(lambda: self.try_it())
        self.need.hide()
        lay.addWidget(self.need)
        s = Section('Lidar')
        self.c_lidar = QComboBox()
        self.c_lidar.setToolTip('The lidar the pictures and charts show')
        self.c_lidar.currentIndexChanged.connect(self._lidar_picked)
        s.row('Show', self.c_lidar)
        self.c_as = QComboBox()
        self.c_as.setToolTip('Evaluate every lidar as this model (the project is not changed), or as its own')
        self.c_as.currentIndexChanged.connect(
            lambda i: None if self._syncing else self.set_option('as_model', self.c_as.itemData(i) or ''))
        s.row('Try as', self.c_as)
        lay.addWidget(s)
        s = Section('Target')
        for key, text, dec, unit, step, tip in FIELDS:
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=100)
            f.setToolTip(tip)
            f.committed.connect(lambda v, k=key: self.set_option(k, v))
            self.fields[key] = f
            s.row(text, f, tip=tip)
        lay.addWidget(s)
        s = Section('Pattern of the lidar\'s model')
        self.pattern_now = Note('', small=True)
        s.add(self.pattern_now)
        self.c_source = QComboBox()
        self.c_source.setToolTip('A generic model\'s pattern to put in the box below (every figure assumed), or the '
                                 'description the model holds')
        self.c_source.currentIndexChanged.connect(self._source_picked)
        s.row('From', self.c_source)
        self.e_pattern = QPlainTextEdit()
        self.e_pattern.setPlaceholderText('{"kind": "rosette", "fov_deg": 70, "rotor_hz": [120, -77.3], …}')
        self.e_pattern.setToolTip('The description as JSON: kind (rings, rosette, raster) and its figures '
                                  '(docs/lidar-scan-patterns.md). Enter your unit\'s datasheet figures.')
        self.e_pattern.setMinimumHeight(ROW_H * 4)
        self.e_pattern.setFixedHeight(ROW_H * 5)
        s.add(self.e_pattern)
        row = QHBoxLayout()
        self.b_attach = button('Attach to the model', 'primary', None,
                               'Put this description on the lidar model of the lidar shown (one undo step). A '
                               'built-in library model gets a copy that this lidar then uses')
        self.b_attach.clicked.connect(lambda: self.attach_pattern())
        self.b_clear = button('Clear', 'ghost', None, 'Take the description off the model: even rings again '
                                                      '(one undo step)')
        self.b_clear.clicked.connect(lambda: self.clear_pattern())
        row.addWidget(self.b_attach)
        row.addWidget(self.b_clear)
        row.addStretch(1)
        s.blay.addLayout(row)
        self.attach_line = StatusLine('', '')
        self.attach_line.hide()
        s.add(self.attach_line)
        lay.addWidget(s)

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(320)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        self.cloud_frame = PointCloud('One frame')
        self.cloud_long = PointCloud('Over the integration time')
        cl.addWidget(self.cloud_frame, 1)
        cl.addWidget(self.cloud_long, 1)
        return w

    def _right(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(360)
        rl = QVBoxLayout(w)
        rl.setContentsMargins(8, 6, 8, 6)
        self.chart = LineChart('Points on the target')
        rl.addWidget(self.chart, 1)
        self.t_targets = table(TARGET_COLS)
        rl.addWidget(self.t_targets)
        self.gap = Note('', small=True)
        rl.addWidget(self.gap)
        rl.addWidget(label('Field covered', bold=True))
        self.t_cover = table(COVER_COLS)
        rl.addWidget(self.t_cover)
        rl.addWidget(label('Findings', bold=True))
        self.findings = Findings('Every lidar puts enough points on the target in one frame.')
        rl.addWidget(self.findings)
        return w

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> LP.LidarPatternSettings:
        return LP.settings_of(self.ctx.store.project)

    def set_option(self, key, value) -> bool:
        if self._syncing:
            return False
        old = self.settings.to_dict()
        new = LP.LidarPatternSettings.from_dict(dict(old, **{key: value})).to_dict()
        if new == old:
            self._sync_fields()
            return False
        shown = new[key]
        shown = f'{shown:g}' if isinstance(shown, float) else (shown or 'each lidar\'s own model')
        return self.edit_settings(new, f'Lidar scan patterns · {FIELD_LABEL.get(key, key)} {shown}')

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        p = self.ctx.store.project
        st = self.settings
        was, self._syncing = self._syncing, True
        try:
            for k, f in self.fields.items():
                f.set_value(float(getattr(st, k)))
            self.c_as.clear()
            self.c_as.addItem('Each lidar\'s own model', '')
            for m in LP.generic_models():
                self.c_as.addItem(f'{m.name} {GENERIC}', m.id)
            for m in p.sensor_models.values():
                if m.is_lidar:
                    self.c_as.addItem(f'{m.vendor} {m.name}'.strip(), m.id)
            i = self.c_as.findData(st.as_model)
            self.c_as.setCurrentIndex(max(i, 0))
            lids = LP.lidars_of(p)
            self.c_lidar.clear()
            for s in lids:
                self.c_lidar.addItem(f'{s.tag} · {p.sensor_model_for(s).name}', s.uid)
            if self.lidar_uid not in [s.uid for s in lids]:
                self.lidar_uid = lids[0].uid if lids else ''
            self.c_lidar.setCurrentIndex(max(self.c_lidar.findData(self.lidar_uid), 0))
            self.c_source.clear()
            self.c_source.addItem('The model\'s own description', '')
            for m in LP.generic_models():
                self.c_source.addItem(f'{m.name} {GENERIC}', m.id)
            self._show_pattern()
        finally:
            self._syncing = was

    def _lidar(self):
        p = self.ctx.store.project
        return next((s for s in LP.lidars_of(p) if s.uid == self.lidar_uid), None)

    def _show_pattern(self):
        s = self._lidar()
        on = s is not None
        for b in (self.b_attach, self.b_clear, self.e_pattern, self.c_source):
            b.setEnabled(on)
        if s is None:
            self.pattern_now.setText('No lidar shown.')
            self.e_pattern.setPlainText('')
            return
        m = self.ctx.store.project.sensor_model_for(s)
        raw = LP.raw_pattern(m)
        self.pattern_now.setText(f'{m.vendor} {m.name}'.strip() + f': {LP.pattern_of(m).describe()}'
                                 + ('' if raw else ' (no description held)')
                                 + (' · built in: attaching makes a copy' if m.builtin else ''))
        self.b_clear.setEnabled(bool(raw) and not m.builtin)
        if not self.c_source.currentData():
            self.e_pattern.setPlainText(json.dumps(raw, indent=1) if raw else '')

    def _source_picked(self, *_):
        if self._syncing:
            return
        mid = self.c_source.currentData()
        if not mid:
            self._show_pattern()
            return
        m = LP.generic_model(mid)
        d = dict(LP.raw_pattern(m))
        d.pop('generic', None)                       # attached to the user's model, it is the user's description
        self.e_pattern.setPlainText(json.dumps(d, indent=1))

    def _lidar_picked(self, *_):
        if self._syncing:
            return
        self.lidar_uid = self.c_lidar.currentData() or ''
        self._show_pattern()
        self._show_lidar(self.result)

    # ------------------------------------------------------------------ the pattern on the model: one undo step
    def _say(self, sev, text):
        self.attach_line.set(sev, text)
        self.attach_line.setVisible(bool(text))

    def _apply_pattern(self, desc) -> bool:
        """desc (a dict, or None to clear) onto the shown lidar's model, checked by mcp.edits (as edit_project does)
        on a copy first; then as one undo step on the library (and the variant, when a built-in model's copy is put
        on the lidar)."""
        from ...mcp import edits as ED
        s = self._lidar()
        if s is None or self._syncing:
            return False
        p = self.ctx.store.project
        mid = p.sensor_model_for(s).id
        op = [{'op': 'set', 'target': 'sensor_model', 'id': mid, 'props': {'scan_pattern': desc}}]
        trial = p.snapshot()
        try:
            _, lines = ED.apply(trial, op)
        except ED.EditError as e:
            self._say('warning', str(e).split(': ', 1)[-1])
            return False
        copy_id = next((k for k in trial.sensor_models if k not in p.sensor_models), '')
        uid = s.uid

        def fn(q):
            ED.apply(q, op)
            if copy_id:
                for x in q.variant.sensors:
                    if x.uid == uid:
                        x.model_id = copy_id
        keys = [S.LIBRARY] + ([S.VARIANT] if copy_id else [])
        what = 'cleared' if desc is None else LP.pattern_of(trial.sensor_models[copy_id or mid]).describe()
        self.ctx.store.edit(keys, fn, f'Lidar scan patterns · {s.tag}: {what}')
        said = lines[0].split(' on a copy,')[0].replace('sensor model ', 'Model ', 1)
        if copy_id:                                  # (the core's line says to put the copy on a sensor: done here)
            said += f'. The built-in model is not changed: {s.tag} now uses its copy, {copy_id}.'
        self._say('good', said)
        self.c_source.setCurrentIndex(0)
        return True

    def attach_pattern(self, desc=None) -> bool:
        """Attach the description in the box (or desc) to the shown lidar's model."""
        if desc is None:
            text = self.e_pattern.toPlainText().strip()
            try:
                desc = json.loads(text) if text else None
            except ValueError as e:
                self._say('warning', f'Not JSON: {e}')
                return False
            if not isinstance(desc, dict):
                self._say('warning', 'A description is an object: {"kind": …, …}')
                return False
        return self._apply_pattern(desc)

    def clear_pattern(self) -> bool:
        return self._apply_pattern(None)

    # ------------------------------------------------------------------ nothing to show: one click to a lidar
    def try_it(self) -> bool:
        need = self._need
        if not need or not need['variant']:
            return False
        uid = need['variant']
        p = self.ctx.store.project
        v = p.variant_by_uid(uid)
        if v is None:
            return False

        def fn(q):
            q.active_uid = uid
        self.ctx.store.edit([S.VARIANTS], fn, f'Lidar scan patterns · switched to {v.name}')
        win = getattr(self.ctx, 'window', None)
        if win is not None and hasattr(win, '_fill_variant_combo'):
            win._fill_variant_combo()                # (as MainWindow.switch_variant does after its own edit)
        return True

    def refresh_status(self):
        super().refresh_status()
        need = self._need = what_it_needs(self.ctx.store.project)
        self.need.setVisible(need is not None)
        if need is not None:
            self.need.set(need['text'], need['button'])

    # ------------------------------------------------------------------ running
    def key(self):
        return LP.cache_key(self.ctx.store.project)

    def running_text(self, snapshot):
        return 'Generating each lidar\'s points…'

    def compute(self, snapshot, engine, progress, cancel):
        return LP.run(snapshot, settings=LP.settings_of(snapshot), progress=progress, cancel=cancel)

    def engine_for(self, snapshot):
        return None                                  # no coverage engine: the patterns need none

    def describe(self, res):
        if not res.lidars:
            return f'{res.variant}: no visible lidar'
        st = res.settings
        bits = []
        for r in res.lidars:
            t = min(r['targets'], key=lambda x: abs(x['range_m'] - st.issue_range_m), default=None)
            if t is not None:
                bits.append(f'{r["tag"]} {t["per_frame"]["median"]:g} points at {t["range_m"]:g} m in one frame')
        return f'{res.variant}: ' + '; '.join(bits) + f' · {res.seconds:.2f} s'

    def on_project_replaced(self):
        self.lidar_uid = ''
        self._say('', '')

    # ------------------------------------------------------------------ views
    def show_result(self, res):
        if res is None:
            self.head.setText('Runs by itself when the page shows: every visible lidar of the active variant.')
        elif not res.lidars:
            self.head.setText(f'{res.variant}: no visible lidar.')
        else:
            self.head.setText(LP.summary(res)['text'] + (' ' + ' '.join(res.notes) if res.notes else ''))
        self.findings.set([] if res is None else res.findings, none_text='' if res is None or not res.lidars
                          else None)
        self._show_lidar(res)

    def _row(self, res):
        if res is None:
            return None
        return next((r for r in res.lidars if r['uid'] == self.lidar_uid), res.lidars[0] if res.lidars else None)

    def _show_lidar(self, res):
        r = self._row(res)
        empty = 'No visible lidar on this variant' if res is not None else 'No result yet'
        if r is None:
            self.cloud_frame.set_data(None, empty=empty)
            self.cloud_long.set_data(None, empty=empty)
            self.chart.set_data([], empty=empty)
            fill(self.t_targets, [])
            fill(self.t_cover, [])
            self.gap.setText('')
            return
        pat = r['pattern']
        cl = res.clouds.get(r['uid']) or {}
        long = cl.get('second')
        box = None
        if long is not None and len(long):
            box = (float(long[:, 0].min()), float(long[:, 0].max()), float(long[:, 1].min()), float(long[:, 1].max()))
        fr = cl.get('frame')
        drawn = len(fr) if fr is not None else 0
        total = int(r.get('frame_points', drawn))           # the frame's points (the picture thins them to 60 000)
        self.cloud_frame.set_data(fr, subtitle=f'{r["tag"]} · {total:,} points · {pat["frame_s"] * 1000:.0f} ms'
                                               + (f' ({drawn:,} drawn)' if drawn < total else ''), box=box)
        span = 1.0 if pat['kind'] == 'rosette' else pat['frame_s'] * max(pat.get('interlace') or 1, 1)
        self.cloud_long.set_data(long, subtitle=f'{span:g} s' + ('' if pat['repeats'] else ' · never repeats'),
                                 box=box)
        st = res.settings
        series = []
        for i, t in enumerate(r['targets']):
            if not t['within_range']:
                continue
            xs = [x['integration_s'] for x in t['points']]
            ys = [x['median'] for x in t['points']]
            series.append((f'{t["range_m"]:g} m', xs, ys, THEME.cam(i), 1.8, False))
        self.chart.set_data(series, x_unit='integration time, s', y_unit='points', x_log=True,
                            hline=(st.min_points, f'a detector needs {st.min_points:g}'),
                            vlines=[(pat['integration_s'], 'one frame')],
                            subtitle=f'{r["tag"]} · {r["model"]} · median over {st.starts} start times',
                            empty='The target is out of the lidar\'s range at every distance')
        rows = []
        for t in r['targets']:
            pf = t['per_frame']
            sec = t.get('seconds_to_min_points')
            rows.append([f'{t["range_m"]:g} m' + ('' if t['within_range'] else ' (out of range)'),
                         f'{pf["median"]:g} ({pf["min"]}–{pf["max"]})', f'{t["long_run_per_frame"]:g}',
                         '—' if sec is None else (f'{sec * 1000:.0f} ms' if sec < 1 else f'{sec:.2f} s')])
        fill(self.t_targets, rows, right=(1, 2, 3))
        fit_rows(self.t_targets, 8)
        g, g1 = r['vertical_gap'], r.get('vertical_gap_1s')
        text = f'{pat["description"][:1].upper()}{pat["description"][1:]}. '
        if g.get('max_deg') is not None:
            text += (f'Vertical gap between scan lines at {g["range_m"]:g} m, bearing {g["bearing_deg"]:g}°: median '
                     f'{g["median_deg"]:.2f}° ({g["median_m"]:.2f} m), largest {g["max_deg"]:.2f}° '
                     f'({g["max_m"]:.2f} m) in one frame')
            if g1 and g1.get('max_deg') is not None:
                text += f'; largest {g1["max_deg"]:.2f}° ({g1["max_m"]:.2f} m) over a second'
            text += '.'
        else:
            text += f'Fewer than two scan lines at bearing {g["bearing_deg"]:g}°.'
        src = pat.get('sources') or {}
        if src:
            text += ' Figures: ' + '; '.join(f'{k} {v.split(":")[0]}' for k, v in src.items()) + '.'
        self.gap.setText(text)
        cov = r['coverage']['after']
        fill(self.t_cover, [[f'{c["frames"]} frame' + ('s' if c['frames'] != 1 else ''), f'{c["seconds"]:g} s',
                             f'{c["share"] * 100:.1f} %'] for c in cov], right=(1, 2))
        fit_rows(self.t_cover, 6)

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(LP.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)
