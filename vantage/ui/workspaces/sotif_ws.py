"""Analysis ▸ SOTIF matrix: the ISO 21448 triggering conditions against the rig's functional insufficiencies, measured
from the app's own studies (core.sotif), and the ODD's speed bound.

Left: the ODD (target speed, the stop model, the sensor basis, the critical classes, the stop margin and the lane
corridor) and the triggering conditions it includes with their road surface. Right: the ODD speed limit and what binds
it, the matrix (one row per condition; per critical class the detection range ahead against the stopping distance,
the child hidden ahead, the sensors that lose their view; each cell's tooltip names the study that produced it), the
ODD table, the known/unknown scenario areas, the requirements it traces to with the proposals (added to the scorecard
as one undo step) and the findings. The study takes a few seconds: it runs in the background after an edit while the
page shows (ui.pagebase.PageBase: the shell, the run, the out-of-date badge). Supports a safety case; not a
certification (the page says so)."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QGridLayout, QHBoxLayout, QHeaderView, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from ...core import sotif as SO
from ..pagebase import PageBase, Section as S, study
from ..theme import STATUS, THEME
from ..widgets import ROW_H, ScrubSpinBox, Section, SegmentedControl, StatusLine, ToggleSwitch, button, label
from .recording_ws import Tile

AUTO_DELAY_MS = 500
FIELDS = (('target_kmh', 'Target speed', 0, 'km/h', 5.0, 'The ODD\'s target speed: every cell\'s verdict is at it'),
          ('margin_m', 'Stop margin', 1, 'm', 0.5, 'Subtracted from every range (2 m: R157 Annex 3 Table 3\'s d1)'),
          ('lane_half_m', 'Lane half width', 2, 'm', 0.05, 'The ego lane corridor ahead: this far each side of the '
                                                         'centre line'))
CUSTOM = (('perception_s', 'Perception', 2, 's', 0.05), ('reaction_s', 'Reaction', 2, 's', 0.05),
          ('decel_g', 'Deceleration', 3, 'g', 0.01), ('jerk_ms3', 'Jerk', 1, 'm/s³', 0.5))
# "Low sun ahead" is the app's name for the sun low in a camera's image (the Sun glare study, the ISP scenes, the
# requirement metric, this page's condition): the threshold on it carries the same name, not a second one.
MORE = (('sun_min_share', 'Low sun ahead above', 1, '%', 0.5, 100.0, 'Low sun ahead: a camera with the low sun in its '
                                                                      'image more than this share of driving time '
                                                                      'is blinded'),
        ('dirt_min_score', 'Dirt score from', 2, '', 0.05, 1.0, 'core.exposure\'s dirt and spray score from which a '
                                                                'lens counts as obscured (0.5: high)'),
        ('fov_max_share', 'View lost above', 0, '%', 1.0, 100.0, 'A sensor losing more of its view than this is a '
                                                                 'field-of-view insufficiency'),
        ('ae_ev_per_s', 'AE adapts at', 1, 'EV/s', 0.5, 1.0, 'Auto-exposure adaptation rate at a tunnel exit '
                                                             '(assumed)'))
LABEL = {k: t for k, t, *_ in FIELDS + CUSTOM + MORE}
LABEL.update(stop_model='stop model', basis='basis', classes='critical classes')
VERDICT_SEV = {'ok': 'good', 'insufficient': 'critical', 'not_evaluated': 'warning'}


def _table(cols, stretch=0):
    t = QTableWidget(0, len(cols))
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(ROW_H)
    t.horizontalHeader().setFixedHeight(ROW_H)
    t.setShowGrid(False)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    for c, (head, tip) in enumerate(cols):
        it = QTableWidgetItem(head)
        it.setToolTip(tip)
        t.setHorizontalHeaderItem(c, it)
    hh = t.horizontalHeader()
    for c in range(len(cols)):
        hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c == stretch else
                                QHeaderView.ResizeMode.ResizeToContents)
    return t


def _cell_tip(c) -> str:
    src = '; '.join(f'{s["study"]} ({s["module"]}.{s["function"]}): {s["figure"]}' for s in c.get('sources') or [])
    bits = [SO.INSUFFICIENCY_LABEL[c['insufficiency']]]
    if c['insufficiency'] == 'range' and c.get('value') is not None:
        bits.append(f'{c["class"]}: {c["value"]:.1f} m ahead of the bumper; needed {c["threshold"]:.1f} m; safe up '
                    f'to {c["max_kmh"]:.0f} km/h')
        bt = c.get('by_type_m') or {}
        bits.append('By sensor type: ' + ', '.join(f'{k} {"—" if v is None else f"{v:.0f} m"}' for k, v in bt.items()))
    if c.get('lost'):
        bits.append(f'Without {c["lost"]}')
    if c.get('reason'):
        bits.append(c['reason'])
    if c.get('note'):
        bits.append(c['note'])
    if src:
        bits.append('Source: ' + src)
    return '\n'.join(bits)


def _cell_text(c) -> str:
    if c['verdict'] == 'not_evaluated' or c.get('value') is None:
        return '—'
    if c['insufficiency'] == 'range':
        return f'{c["value"]:.0f} / {c["threshold"]:.0f} m'
    if c['insufficiency'] == 'child':
        return f'{c["value"]:.2f} m'
    return f'{c["sensor"]} {100 * c["value"]:.0f} %'


class SotifPage(PageBase):
    title = 'SOTIF matrix'
    blurb = ('ISO 21448: which triggering conditions make the rig\'s perception insufficient, measured from the '
             'app\'s studies, and the highest speed the rig supports in each.')
    # what the key (the core's cache key) reads: the variant's devices and their models, the body, the rig parts and
    # housings, the analysis cell, and the settings of the studies the matrix is filled from
    depends = {S.VARIANT, S.VARIANTS, S.LIBRARY, S.VEHICLE, S.RIG, S.ANALYSIS, study('perception'), study('weather'),
               study('sensor_coverage'), study('exposure'), study('volume'), study('isp'), study('cleaning'),
               study('requirements'), study('housings')}
    study_id = 'sotif'
    auto_delay_ms = AUTO_DELAY_MS
    export_tip = ('The matrix and the ODD table as JSON (every cell with its source and provenance), CSV, an HTML '
                  'and a PDF report')
    export_caption = 'Export the SOTIF matrix into'
    exported_text = 'Exported the SOTIF matrix to {folder}'
    side_min_width = 300
    split_sizes = (340, 1260)

    def init_state(self):
        self.findings: list[StatusLine] = []
        self.fields, self.segs = {}, {}
        self.class_toggles = {}
        self._cond_ids = []

    # ------------------------------------------------------------------ panels
    def build_side(self, bl):
        self.fields, self.segs = {}, {}
        s = Section('Operational design domain')
        for key, text, dec, unit, step, tip in FIELDS:
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=90)
            f.setToolTip(tip)
            f.committed.connect(lambda v, k=key: self.set_option(k, v))
            self.fields[key] = (f, 1.0)
            s.row(text, f, tip=tip)
        seg = SegmentedControl([('r157', 'R157'), ('r157_fsm', 'ALKS'), ('aashto', 'AASHTO'), ('custom', 'Custom')])
        seg.setToolTip('R157: UN R157 Annex 3 careful driver (0.4 + 0.75 s, 0.774 g in 0.6 s); ALKS: its fuzzy safety '
                       'model (0.75 s, 6 m/s², 12.65 m/s³); AASHTO: design sight distance (2.5 s, 3.4 m/s²); Custom: '
                       'the figures below')
        seg.changed.connect(lambda k: self.set_option('stop_model', k))
        self.segs['stop_model'] = seg
        s.row('Stop model', seg)
        for key, text, dec, unit, step in CUSTOM:
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=90)
            f.setToolTip('The custom stop model\'s figure (given by you)')
            f.committed.connect(lambda v, k=key: self.set_option(k, v))
            self.fields[key] = (f, 1.0)
            s.row(text, f)
        # five choices do not fit a segmented control beside the label (their names were cut off): a picker with
        # the whole names
        self.basis = QComboBox()
        for b in SO.BASES:
            self.basis.addItem(SO.BASIS_LABEL[b], b)
        self.basis.setToolTip('Which sensors make the detection range: the second-best sensor type at each azimuth '
                              '(two kinds agree), the best one, or one kind alone')
        self.basis.activated.connect(self._basis_picked)
        s.row('Basis', self.basis)
        # the critical classes two to a line across the panel, so that every name shows whole
        s.add(label('Critical classes', ink2=True))
        self.class_box = QWidget()
        self.class_lay = QGridLayout(self.class_box)
        self.class_lay.setContentsMargins(0, 0, 0, 0)
        self.class_lay.setVerticalSpacing(2)
        s.add(self.class_box)
        self.model_note = label('', muted=True, small=True, wrap=True)
        s.add(self.model_note)
        bl.addWidget(s)
        s = Section('Triggering conditions')
        self.t_cond = _table((('Condition', 'In the ODD: its maximum safe speed bounds the ODD\'s'),
                              ('Road', 'The road surface: its adhesion caps the deceleration')))
        self.t_cond.setMinimumHeight(ROW_H * 12)
        s.add(self.t_cond)
        bl.addWidget(s)
        s = Section('Thresholds', expanded=False)
        for key, text, dec, unit, step, scale, tip in MORE:
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=90)
            f.setToolTip(tip)
            f.committed.connect(lambda v, k=key, sc=scale: self.set_option(k, v / sc))
            self.fields[key] = (f, scale)
            s.row(text, f, tip=tip, label_w=136)        # as wide as the longest of these labels needs
        bl.addWidget(s)

    def build_footer(self, row):
        self.b_defaults = button('Defaults', 'ghost', None, 'Back to the default ODD and conditions')
        self.b_defaults.clicked.connect(self._defaults)
        row.addWidget(self.b_defaults)

    def build_main(self):
        return self._right()

    def _right(self):
        """One column that scrolls as a whole (the base puts it in a scroll area): the tables keep a readable height
        and every wrapped text gets the height its words need at the pane's width. (A splitter here let a small
        window squeeze the texts until their last lines were cut off.)"""
        a = QWidget()
        a.setObjectName('panel')
        al = QVBoxLayout(a)
        al.setContentsMargins(10, 8, 10, 8)
        al.setSpacing(6)
        self.disclaimer = label(SO.DISCLAIMER, small=True, wrap=True)
        self.disclaimer.setStyleSheet(f'color:{STATUS["warning"]}')
        al.addWidget(self.disclaimer)
        tiles = QHBoxLayout()
        self.tiles = {}
        for key, caption, tip in (('odd', 'ODD speed limit', 'The lowest maximum safe speed over the conditions the '
                                                             'ODD includes'),
                                  ('binding', 'Bound by', 'The condition and class that set the limit'),
                                  ('bad', 'Insufficient cells', 'Cells of conditions in the ODD that fail at the '
                                                                'target speed'),
                                  ('ne', 'Not evaluated', 'Cells a study could not compute (area 3)')):
            self.tiles[key] = Tile(caption, tip)
            tiles.addWidget(self.tiles[key], 1)
        al.addLayout(tiles)
        al.addWidget(label('Insufficiency matrix', bold=True))
        self.t_mat = _table((('Condition', 'Triggering condition'),), stretch=0)
        self.t_mat.setMinimumHeight(ROW_H * 10)
        al.addWidget(self.t_mat, 3)
        al.addWidget(label('ODD table', bold=True))
        self.t_odd = _table((('Condition', ''), ('In ODD', ''), ('Road (μ)', 'Peak adhesion (Wong, Table 1.3)'),
                             ('Decel.', 'Full deceleration, m/s²'), ('Delay', 'Perception + reaction + blind time'),
                             ('Bound by', 'The class with the shortest range'), ('Range', 'Corridor range ahead'),
                             ('Max speed', 'The largest speed whose stopping distance fits')))
        self.t_odd.setMinimumHeight(ROW_H * 7)
        al.addWidget(self.t_odd, 2)
        al.addWidget(label('Known and unknown scenarios', bold=True))
        self.areas = label('', small=True, wrap=True)
        self.areas.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        al.addWidget(self.areas)
        rr = QHBoxLayout()
        rr.addWidget(label('Requirements', bold=True))
        rr.addStretch(1)
        self.b_props = button('Add the proposals', None, 'plus', 'Add the proposed requirements to the scorecard '
                                                                 '(one undo step)')
        self.b_props.clicked.connect(self.add_proposals)
        rr.addWidget(self.b_props)
        al.addLayout(rr)
        self.req = label('', small=True, wrap=True)
        self.req.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        al.addWidget(self.req)
        al.addWidget(label('Findings', bold=True))
        self.find_host = QWidget()
        self.find_lay = QVBoxLayout(self.find_host)
        self.find_lay.setContentsMargins(0, 0, 0, 0)
        self.find_lay.setSpacing(4)
        self.find_lay.addStretch(1)
        al.addWidget(self.find_host)
        return a

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> SO.SotifSettings:
        return SO.settings_of(self.ctx.store.project)

    def _commit(self, new, text) -> bool:
        if new == self.settings.to_dict():
            self._sync_fields()
            return False

        return self.edit_settings(new, f'SOTIF · {text}')

    def set_option(self, key, value) -> bool:
        if self._syncing:
            return False
        d = self.settings.to_dict()
        d[key] = value
        new = SO.SotifSettings.from_dict(d).to_dict()
        shown = new.get(key)
        shown = f'{shown:g}' if isinstance(shown, float) else shown
        return self._commit(new, f'{LABEL.get(key, key)} {shown}')

    def _basis_picked(self, i):
        self.set_option('basis', self.basis.itemData(i))

    def set_in_odd(self, tid, on) -> bool:
        if self._syncing:
            return False
        d = self.settings.to_dict()
        odd = [t for t in d['odd'] if t != tid] + ([tid] if on else [])
        d['odd'] = odd
        new = SO.SotifSettings.from_dict(d).to_dict()
        return self._commit(new, f'{SO.TRIGGER[tid][1]} {"in" if on else "out of"} the ODD')

    def set_road(self, tid, road) -> bool:
        if self._syncing:
            return False
        d = self.settings.to_dict()
        d['roads'] = dict(d['roads'], **{tid: road})
        new = SO.SotifSettings.from_dict(d).to_dict()
        return self._commit(new, f'{SO.TRIGGER[tid][1]}: {SO.ROAD_LABEL[road].lower()} road')

    def set_class(self, name, on) -> bool:
        if self._syncing:
            return False
        d = self.settings.to_dict()
        cls = [c for c in d['classes'] if c != name] + ([name] if on else [])
        if not cls:
            self._sync_fields()
            return False
        d['classes'] = cls
        return self._commit(SO.SotifSettings.from_dict(d).to_dict(), f'{name} {"critical" if on else "not critical"}')

    def _defaults(self):
        if self.ctx.store.project.analysis.sotif:
            self.edit_settings({}, 'SOTIF · defaults')

    def _class_names(self):
        from ...core import perception as PR
        st = PR.PerceptionSettings.from_dict(getattr(self.ctx.store.project.analysis, 'perception', None))
        return [c['name'] for c in st.classes]

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        st = self.settings
        was, self._syncing = self._syncing, True
        try:
            for k, (f, scale) in self.fields.items():
                f.set_value(float(getattr(st, k)) * scale)
                if k in dict((c[0], 1) for c in CUSTOM):
                    f.setEnabled(st.stop_model == 'custom')
            for k, sg in self.segs.items():
                sg.set_value(getattr(st, k))
            self.basis.setCurrentIndex(max(self.basis.findData(st.basis), 0))
            m = st.model()
            self.model_note.setText(m['source'])
            names = self._class_names()
            if list(self.class_toggles) != names:
                for w in self.class_toggles.values():
                    self.class_lay.removeWidget(w)
                    w.hide()
                    w.deleteLater()
                self.class_toggles = {}
                for i, n in enumerate(names):
                    t = ToggleSwitch(n)
                    t.setToolTip(f'{n}s are a critical class: the ODD bound needs them detected within the stopping '
                                 'distance')
                    t.clicked.connect(lambda on, k=n: self.set_class(k, on))
                    self.class_lay.addWidget(t, i // 2, i % 2)
                    self.class_toggles[n] = t
            for n, t in self.class_toggles.items():
                t.blockSignals(True)
                t.setChecked(n in st.classes)
                t.blockSignals(False)
            self._fill_conditions(st)
        finally:
            self._syncing = was

    def _fill_conditions(self, st):
        ids = [t for t in SO.TRIGGER_IDS if t not in SO.OPTIONAL or self._has_optional(t)]
        tb = self.t_cond
        if tb.rowCount() != len(ids):
            tb.setRowCount(len(ids))
            for i, tid in enumerate(ids):
                cb = ToggleSwitch(SO.TRIGGER[tid][1])
                cb.setToolTip(SO.TRIGGER[tid][5])
                cb.clicked.connect(lambda on, k=tid: self.set_in_odd(k, on))
                tb.setCellWidget(i, 0, cb)
                combo = QComboBox()
                for r in SO.ROADS:
                    combo.addItem(SO.ROAD_LABEL[r], r)
                combo.currentIndexChanged.connect(lambda _i, k=tid, c=combo: self.set_road(k, c.currentData()))
                tb.setCellWidget(i, 1, combo)
            self._cond_ids = ids
        for i, tid in enumerate(self._cond_ids):
            cb, combo = tb.cellWidget(i, 0), tb.cellWidget(i, 1)
            cb.blockSignals(True)
            cb.setChecked(tid in st.odd)
            cb.blockSignals(False)
            combo.blockSignals(True)
            combo.setCurrentIndex(SO.ROADS.index(st.road(tid)))
            combo.blockSignals(False)

    def _has_optional(self, tid) -> bool:
        p = self.ctx.store.project
        want = 'lwir' if tid == 'thermal_night' else 'event'
        return any(c.visible and getattr(p.module_for(c), 'modality', 'rgb') == want for c in p.variant.cameras)

    # ------------------------------------------------------------------ the study
    def key(self):
        try:
            return SO.cache_key(self.ctx.store.project)                # the core's own key
        except Exception:                                        # noqa: BLE001
            return None

    def _project_replaced(self, *_):
        self.t_cond.setRowCount(0)                  # another project's conditions (its optional ones): built again
        super()._project_replaced(*_)

    def running_text(self, snapshot):
        return 'Running the studies and filling the matrix…'

    def compute(self, snapshot, engine, progress, cancel):
        return SO.run(snapshot, engine, progress=lambda f, *_: progress(f), cancel=cancel)

    def describe(self, res):
        m = res.metrics
        return f'{res.variant}: {m["rows"]} conditions · {m["cells"]} cells · {m["seconds"]:.1f} s'

    # ------------------------------------------------------------------ views
    def show_result(self, res):
        self.b_props.setEnabled(res is not None and bool(res.proposals))
        for w in self.findings:
            self.find_lay.removeWidget(w)
            w.hide()
            w.deleteLater()
        self.findings = []
        if res is None:
            for t in self.tiles.values():
                t.set('—', '', 'runs when the page shows')
            self.t_mat.setRowCount(0)
            self.t_odd.setRowCount(0)
            self.areas.setText('')
            self.req.setText('')
            return
        st, odd = res.settings, res.odd
        sev = None if odd['meets_target'] is None else ('good' if odd['meets_target'] else 'serious')
        self.tiles['odd'].set('—' if odd['speed_kmh'] is None else f'{odd["speed_kmh"]:.0f}', 'km/h',
                              f'target {st.target_kmh:g} km/h · {odd["model"]}', sev)
        self.tiles['binding'].set(odd['binding_class'] or '—', '', odd['binding_label'] or 'nothing binds')
        self.tiles['bad'].set(f'{res.metrics["insufficient"]}', 'cells',
                              f'of {res.metrics["cells"]} · {len(res.rows)} conditions',
                              'serious' if res.metrics['insufficient'] else 'good')
        self.tiles['ne'].set(f'{res.metrics["not_evaluated"]}', 'cells', 'what the studies cannot say',
                             'warning' if res.metrics['not_evaluated'] else None)
        self._fill_matrix(res)
        self._fill_odd(res)
        lines = []
        for a in res.areas:
            items = '; '.join(i['label'] for i in a['items'][:8]) + (' …' if len(a['items']) > 8 else '')
            lines.append(f'<b>Area {a["area"]}, {a["label"].lower()}</b> ({len(a["items"])}): '
                         f'{items or a["text"]}')
        self.areas.setText('<br>'.join(lines))
        tr = ('Traced: ' + '; '.join(f'{t["requirement"]} {t["text"]} ({len(t["cells"])} cells)' for t in res.trace)
              if res.trace else 'No scorecard requirement checks a figure of the matrix yet.')
        self.req.setText(tr + '<br>Proposed: ' + '; '.join(p['text'] for p in res.proposals) + '.')
        for f in res.findings:
            w = StatusLine(f['severity'], f['message'])
            self.find_lay.insertWidget(self.find_lay.count() - 1, w)
            self.findings.append(w)

    def _fill_matrix(self, res):
        cls = res.classes
        heads = [('Condition', 'Triggering condition (italic: outside the ODD)')] + \
            [(f'{c}', f'{c}: detection range ahead / needed at the target speed') for c in cls] + \
            [('Child', 'A child 0.9 m tall hidden ahead of the bumper'), ('View lost', 'Sensors losing their view'),
             ('Max', 'Maximum safe speed, km/h')]
        tb = self.t_mat
        tb.setColumnCount(len(heads))
        for i, (h, tip) in enumerate(heads):
            it = QTableWidgetItem(h)
            it.setToolTip(tip)
            tb.setHorizontalHeaderItem(i, it)
        hh = tb.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for i in range(1, len(heads)):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        tb.setRowCount(len(res.rows))
        for r_i, r in enumerate(res.rows):
            it = QTableWidgetItem(r['label'])
            it.setToolTip(f'{r["note"]}\n{r["detail"]}'.strip())
            if not r['in_odd']:
                f = it.font()
                f.setItalic(True)
                it.setFont(f)
                it.setForeground(THEME.color('muted'))
            tb.setItem(r_i, 0, it)
            rng = {c['class']: c for c in r['cells'] if c['insufficiency'] == 'range'}
            for j, c in enumerate(cls, 1):
                cell = rng.get(c)
                tb.setItem(r_i, j, self._item(cell))
            child = next((c for c in r['cells'] if c['insufficiency'] == 'child'), None)
            tb.setItem(r_i, len(cls) + 1, self._item(child))
            fov = [c for c in r['cells'] if c['insufficiency'] == 'fov']
            bad = [c for c in fov if c['verdict'] == 'insufficient']
            it = QTableWidgetItem(', '.join(f'{c["sensor"]} {100 * c["value"]:.0f} %' for c in bad[:4])
                                  + (' …' if len(bad) > 4 else '') if bad else ('—' if not fov else 'none'))
            it.setToolTip('\n\n'.join(_cell_tip(c) for c in fov[:8]) or 'No sensor loses its view here.')
            if bad:
                it.setForeground(QColor(STATUS['warning']))
            tb.setItem(r_i, len(cls) + 2, it)
            mk = r.get('max_kmh')
            it = QTableWidgetItem('—' if mk is None else f'{mk:.0f}')
            it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if mk is not None and mk < res.settings.target_kmh:
                it.setForeground(QColor(STATUS['critical']))
            tb.setItem(r_i, len(cls) + 3, it)

    def _item(self, cell):
        if cell is None:
            it = QTableWidgetItem('')
            return it
        it = QTableWidgetItem(_cell_text(cell))
        it.setToolTip(_cell_tip(cell))
        it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        sev = VERDICT_SEV.get(cell['verdict'])
        if sev:
            c = QColor(STATUS[sev])
            c.setAlphaF(0.28)
            it.setBackground(c)
        return it

    def _fill_odd(self, res):
        tb = self.t_odd
        tb.setRowCount(len(res.rows))
        for i, r in enumerate(res.rows):
            vals = [r['label'], 'yes' if r['in_odd'] else 'no', f'{SO.ROAD_LABEL[r["road"]]} ({SO.ROAD_MU[r["road"]]:g})',
                    f'{r.get("decel_ms2", 0):.2f}', f'{r.get("delay_s", 0):.2f} s', r.get('binding') or '—',
                    '—' if r.get('binding_range_m') is None else f'{r["binding_range_m"]:.1f} m',
                    '—' if r.get('max_kmh') is None else f'{r["max_kmh"]:.0f} km/h']
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c >= 3:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 7 and r.get('max_kmh') is not None and r['max_kmh'] < res.settings.target_kmh and r['in_odd']:
                    it.setForeground(QColor(STATUS['critical']))
                tb.setItem(i, c, it)

    # ------------------------------------------------------------------ actions
    def add_proposals(self) -> int:
        """Add the proposed requirements the scorecard does not have yet (one undo step); returns how many."""
        res = self.result
        if res is None:
            return 0
        from ...core import requirements as RQ
        st = RQ.settings_of(self.ctx.store.project)
        have = {(i['metric'], json_key(i.get('params'))) for i in st.items}
        taken = [i['id'] for i in st.items]
        new = []
        for p_ in res.proposals:
            if (p_['metric'], json_key(p_['params'])) in have:
                continue
            it = RQ.clean_item(dict(p_, note='Proposed by the SOTIF matrix (ODD target speed).'), self.ctx.store.project,
                               taken)
            if it is not None:
                taken.append(it['id'])
                new.append(it)
        if not new:
            self.ctx.msg('The scorecard already has every proposed requirement', 4000)
            return 0
        d = st.to_dict()
        d['items'] = d['items'] + new

        def fn(p):
            p.analysis.requirements = d
        self.ctx.store.edit('analysis', fn, f'SOTIF · {len(new)} requirement{"s" * (len(new) != 1)} proposed')
        self.ctx.msg(f'Added {len(new)} requirement{"s" * (len(new) != 1)} to the scorecard', 4000)
        return len(new)

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(SO.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)


def json_key(d) -> str:
    import json
    return json.dumps({k: str(v).lower() for k, v in (d or {}).items()}, sort_keys=True)
