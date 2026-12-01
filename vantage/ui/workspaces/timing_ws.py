"""Analysis ▸ Sync and timing: when each camera fires against the spinning lidar's sweep, which cameras share a
hardware trigger line, the phases of the other spinning lidars, and the motion blur and rolling-shutter skew at
driving speed. The plan is cheap: it is worked out again on every edit while the page shows."""
from __future__ import annotations

import math

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView,
                             QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...core import timing as TM
from ...core.mathutil import parse_number
from ..pagebase import SyncPage
from ..theme import STATUS, THEME, mono
from ..timingview import TimingDial
from ..widgets import ROW_H, ScrubSpinBox, StatusLine, button, hline, label

# key, label, number kind, decimals, unit, scrub step, tooltip
FIELDS = (('speed_kmh', 'Speed', 'plain', 0, 'km/h', 5.0, 'Driving speed: the motion blur, and how far the vehicle '
                                                             'travels during a misalignment'),
          ('exposure_ms', 'Exposure', 'plain', 2, 'ms', 0.1, 'Exposure time of each row'),
          ('readout_ms', 'Readout', 'plain', 1, 'ms', 1.0, 'Rolling-shutter readout from the first row to the last: '
                                                            'enter your sensor\'s (0 for a global shutter)'),
          ('object_m', 'Object at', 'length', 1, 'm', 0.5, 'Distance of the static object the blur is measured on'),
          ('blur_limit_px', 'Blur limit', 'plain', 2, 'px', 0.1, 'The most motion blur the dataset accepts'),
          ('trigger_lines', 'Trigger lines', 'plain', 0, '', 1.0, 'Hardware trigger outputs available for the '
                                                                  'cameras'))
CAM_COLS = (('Camera', 'The camera; its frame rate as a multiple of the lidar\'s in the tooltip'),
            ('Line', 'Trigger line (the camera\'s sync group): cameras on one line fire together. Type a letter to '
                     'move the camera to another line'),
            ('Az °', 'Where the lidar sees the camera\'s view: the azimuth, in the lidar\'s frame, of a point 20 m '
                     'along the camera\'s optical axis'),
            ('Cross ms', 'ms after the sync pulse at which the sweep crosses the camera\'s view'),
            ('Trigger ms', 'ms after the sync pulse at which the camera\'s line triggers the frame matched to the '
                           'sweep'),
            ('Off ms', 'Misalignment, ms: the middle row\'s exposure centre minus the sweep crossing'),
            ('Travel cm', 'How far the vehicle moves during the misalignment, cm'),
            ('Blur px', 'Worst motion blur over the image, px, for a static object at the set distance'),
            ('Max exp ms', 'Longest exposure, ms, that keeps the worst blur within the limit'),
            ('Skew px', 'Rolling-shutter skew between the first and the last row, px, worst over the image'))
LIDAR_COLS = (('Lidar', 'The spinning lidars; the first is the reference the cameras follow'),
              ('Hz', 'Rotation rate'), ('Turns', 'Rotation seen from the lidar\'s top: cw or ccw'),
              ('Phase °', 'The azimuth (its own frame) the lidar faces at the top of each sync period. Type to change'),
              ('Suggested °', 'The phase that makes it face the same direction as the reference at the same time'),
              ('Apart', 'ms between the reference and this lidar sweeping the same direction now (worst direction)'),
              ('After', 'The same with the suggested phase'))
GOOD_CM, WARN_CM = 5.0, 20.0         # travel during a misalignment: green up to this, amber up to that, then orange


def _table(cols):
    t = QTableWidget(0, len(cols))
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(ROW_H)
    t.horizontalHeader().setFixedHeight(ROW_H)
    t.setShowGrid(False)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    for c, (head, tip) in enumerate(cols):
        it = QTableWidgetItem(head)
        it.setToolTip(tip)
        t.setHorizontalHeaderItem(c, it)
    hh = t.horizontalHeader()
    hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    for c in range(1, len(cols)):
        hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
    return t


def _num(text, tip='', color=None, editable=False, bold=False):
    it = QTableWidgetItem(text)
    it.setFont(mono(12, QFont.Weight.DemiBold if bold else None))
    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    if tip:
        it.setToolTip(tip)
    if color is not None:
        it.setForeground(color)
    if not editable:
        it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


def _f(v, dp=1):
    return '—' if v is None or not math.isfinite(v) else f'{v:.{dp}f}'


class TimingPage(SyncPage):
    """The sync and timing plan (core.timing), worked out on the spot after every edit while the page shows
    (ui.pagebase.SyncPage). `res` is the plan (the base's `result`)."""
    title = 'Sync and timing'
    subtitle = 'cameras against the lidar'
    blurb = ('Every camera should expose its image while the spinning lidar sweeps across its view. Cameras on one '
             'trigger line fire together; a rolling shutter reads its rows over the readout, so the middle row is '
             'aimed at the sweep. Enter your sensor\'s readout and exposure.')
    depends = None              # the cameras, the lidars, their models, the ECU, the body and the frame of reference
    settings_key = 'timing'
    auto_delay_ms = 30          # after an edit made in one of the tables has been committed (see _on_maybe_stale)
    export_tip = 'The plan as JSON (in the project\'s frame and units) and the dial as PNG'
    export_caption = 'Export the sync and timing plan into'
    exported_text = 'Exported the sync and timing plan to {folder}'
    side_min_width = 280
    split_sizes = (300, 680, 720)

    def init_state(self):
        self.proposing = False             # the suggested trigger letters are shown in the table
        self.fields = {}

    @property
    def res(self):
        """The plan shown (the page guide and the tests read it under this name)."""
        return self.result

    @property
    def _dirty(self) -> bool:
        """Nothing worked out yet, or what is held is older than the project (worked out when the page shows)."""
        return self.result is None or self.is_stale()

    def build_main(self):
        # ---------------- centre: the dial
        cw = QWidget()
        cw.setObjectName('panel')
        cl = QVBoxLayout(cw)
        cl.setContentsMargins(8, 4, 8, 6)
        cl.setSpacing(4)
        self.head = label('', ink2=True, wrap=True)
        cl.addWidget(self.head)
        self.dial = TimingDial()
        self.dial.setMinimumSize(max(self.dial.minimumWidth(), 300), max(self.dial.minimumHeight(), 300))
        cl.addWidget(self.dial, 1)
        # ---------------- right: cameras, groups, lidars, what needs attention, in one column that scrolls as a
        # whole in a small window (the notes are as tall as their text needs)
        tw = QWidget()
        tw.setObjectName('panel')
        tl = QVBoxLayout(tw)
        tl.setContentsMargins(8, 6, 8, 6)
        tl.setSpacing(4)
        tl.addWidget(label('Cameras against the sweep', bold=True))
        self.table = _table(CAM_COLS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked |
                                   QAbstractItemView.EditTrigger.EditKeyPressed)
        self.table.itemChanged.connect(self._cam_edited)
        self.table.setMinimumHeight(ROW_H * 8)
        tl.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.b_suggest = button('Suggest groups', None, 'sync', 'Split the cameras over the trigger lines so the worst '
                                                               'misalignment is smallest')
        self.b_suggest.clicked.connect(self._toggle_proposing)
        self.b_apply = button('Apply', 'primary', None, 'Set the cameras\' sync groups to the suggested lines (one '
                                                        'undo step)')
        self.b_apply.clicked.connect(self.apply_groups)
        row.addWidget(self.b_suggest)
        row.addStretch(1)
        row.addWidget(self.b_apply)
        tl.addLayout(row)
        self.proposal = label('', small=True, wrap=True)
        tl.addWidget(self.proposal)
        ll = tl
        ll.addSpacing(6)
        ll.addWidget(label('Spinning lidars', bold=True))
        self.lidars = _table(LIDAR_COLS)
        self.lidars.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked |
                                    QAbstractItemView.EditTrigger.EditKeyPressed)
        self.lidars.itemChanged.connect(self._phase_edited)
        ll.addWidget(self.lidars)
        row = QHBoxLayout()
        row.addStretch(1)
        self.b_phases = button('Apply phases', None, 'check', 'Set the other lidars to the suggested phases (one undo '
                                                              'step)')
        self.b_phases.clicked.connect(self.apply_phases)
        row.addWidget(self.b_phases)
        ll.addLayout(row)
        ll.addWidget(hline())
        ll.addWidget(label('To check', bold=True))
        self.notes_box = QVBoxLayout()
        self.notes_box.setSpacing(3)
        ll.addLayout(self.notes_box)
        return [cw, tw]

    # ------------------------------------------------------------------ settings panel
    def build_side(self, lay):
        w = QWidget()
        ll = QVBoxLayout(w)
        ll.setContentsMargins(8, 2, 8, 8)
        ll.setSpacing(4)
        grid = QGridLayout()
        grid.setVerticalSpacing(2)
        grid.setHorizontalSpacing(6)
        grid.setColumnStretch(2, 1)
        a = label('Reference', ink2=True)
        a.setFixedWidth(84)
        grid.addWidget(a, 0, 0)
        self.ref = QComboBox()
        self.ref.setToolTip('The spinning lidar the cameras follow')
        self.ref.activated.connect(self._ref_picked)
        grid.addWidget(self.ref, 0, 1, 1, 2)
        for i, (key, text, kind, dec, unit, step, tip) in enumerate(FIELDS, 1):
            a = label(text, ink2=True)
            a.setFixedWidth(84)
            f = ScrubSpinBox('', kind, dec, unit, step=step, width=96)
            f.setToolTip(tip)
            f.committed.connect(lambda v, k=key: self.set_option(k, v))
            grid.addWidget(a, i, 0)
            grid.addWidget(f, i, 1)
            self.fields[key] = f
        ll.addLayout(grid)
        ll.addSpacing(6)
        self.figures = label('', small=True, wrap=True, ink2=True)
        ll.addWidget(self.figures)
        lay.addWidget(w)

    def _ref_picked(self, i):
        self.set_option('lidar_uid', self.ref.itemData(i) or '')

    def _toggle_proposing(self, *_):
        self.set_proposing(not self.proposing)

    @property
    def settings(self) -> TM.TimingSettings:
        return TM.TimingSettings.from_dict(self.ctx.store.project.analysis.timing)

    def set_option(self, key, value) -> bool:
        """Change one setting, saved with the project as one undo step; False when nothing changes."""
        if self._syncing:
            return False
        st = self.settings
        old = st.to_dict()
        setattr(st, key, value)
        new = TM.TimingSettings.from_dict(st.to_dict()).to_dict()
        if new == old:
            self._sync_fields()                # a refused or rounded value: show what is stored
            return False
        name = next((f[1].lower() for f in FIELDS if f[0] == key), 'reference lidar')
        shown = new[key] if key != 'lidar_uid' else (self.ref.currentText() if value else 'first spinning lidar')

        return self.edit_settings(new, f'Sync and timing · {name} {shown:g}' if isinstance(shown, float)
                                  else f'Sync and timing · {name} {shown}')

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        st = self.settings
        was, self._syncing = self._syncing, True
        try:
            for key, f in self.fields.items():
                f.set_value(float(getattr(st, key)))
            p = self.ctx.store.project
            opts = [('First spinning lidar', '')] + [
                (f'{s.tag} · {p.sensor_model_for(s).name}', s.uid) for s in p.variant.sensors
                if s.visible and s.kind == 'lidar' and p.sensor_model_for(s).spinning]
            if [(self.ref.itemText(i), self.ref.itemData(i)) for i in range(self.ref.count())] != opts:
                self.ref.blockSignals(True)
                self.ref.clear()
                for text, uid in opts:
                    self.ref.addItem(text, uid)
                self.ref.blockSignals(False)
            i = next((i for i, (_, u) in enumerate(opts) if u == st.lidar_uid), 0)
            if self.ref.currentIndex() != i:
                self.ref.setCurrentIndex(i)
        finally:
            self._syncing = was

    # ------------------------------------------------------------------ state
    def _on_maybe_stale(self):
        """Not on the spot but a moment later: the edit may come from a cell of one of the tables, which is still
        being committed, and working the plan out fills those tables again."""
        self.refresh_status()
        self.timer.start()

    def _project_replaced(self, *_):
        self.proposing = False
        super()._project_replaced(*_)

    def recompute(self):
        """Work the plan out now."""
        self.timer.stop()
        self.run()

    def compute(self, project, engine, progress, cancel):
        return TM.plan(project)

    def describe(self, res):
        return f'Worked out in {res.metrics["seconds"] * 1000:.0f} ms'

    def set_proposing(self, on: bool):
        self.proposing = bool(on) and self.res is not None and self.res.lidar is not None
        self.refresh()

    # ------------------------------------------------------------------ the views
    def show_result(self, res):
        self.dial.set_result(res)
        if res is None:
            return
        st, m, lid = res.settings, res.metrics, res.lidar
        if lid is None:
            self.proposing = False
            self.head.setText(f'No sweep plan: motion blur and rolling-shutter skew of {len(res.cams)} '
                              f'camera{"s" if len(res.cams) != 1 else ""} only')
        else:
            w = m['worst_ms']
            self.head.setText(
                (f'Worst misalignment {w:.1f} ms ({m["worst_travel_cm"]:.0f} cm at {st.speed_kmh:g} km/h, '
                 f'{m["worst_tag"]})' if w is not None else 'No camera on a trigger line')
                + f' · {m["lines_used"]} of {st.trigger_lines} trigger lines · period {lid.period_ms:g} ms · '
                  f'{m["rotation_travel_m"]:.2f} m travelled per rotation (deskew)')
        mx = m['max_exposure_ms']
        self.figures.setText(f'Worst blur {m["worst_blur_px"]:.1f} px ({m["worst_blur_tag"] or "—"}) for an object '
                             f'{st.object_m:g} m away at {st.speed_kmh:g} km/h; exposures up to '
                             + (f'{mx:.2f} ms' if mx is not None else 'any length') +
                             f' keep every camera within {st.blur_limit_px:g} px.' if res.cams else 'No cameras.')
        self._fill_cameras()
        self._fill_lidars()
        self._fill_notes()

    def _fill_cameras(self):
        res = self.res
        sug = res.suggestion['letters'] if self.proposing else {}
        t = self.table
        was, self._syncing = self._syncing, True
        try:
            t.setRowCount(len(res.cams))
            for r, c in enumerate(res.cams):
                it = QTableWidgetItem(c['tag'])
                it.setForeground(THEME.cam(c['slot']))
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it.setData(Qt.ItemDataRole.UserRole, c['uid'])
                tip = f'{c["name"]} · {c["fps"]:g} fps'
                if c.get('ratio') is not None:
                    tip += f', {c["ratio"]:.3g}× the lidar\'s rate' + (
                        ': the frames drift against the sweep' if c['alignment'] == 'drifts' else '')
                    if c['alignment'] == 'drifts':
                        it.setIcon(_warn_icon())
                it.setToolTip(tip)
                t.setItem(r, 0, it)
                now = c['sync'] or '—'
                new = sug.get(c['uid'])
                text = f'{now} → {new}' if new is not None and new != c['sync'] else now
                it = _num(text, editable=not self.proposing and c['hw_sync'], bold=new is not None and new != c['sync'])
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setData(Qt.ItemDataRole.UserRole, c['uid'])
                if not c['hw_sync']:
                    it.setToolTip('The module has no hardware trigger input')
                t.setItem(r, 1, it)
                tone = None
                if c.get('travel_cm') is not None:
                    tone = ('good' if c['travel_cm'] <= GOOD_CM else 'warning' if c['travel_cm'] <= WARN_CM
                            else 'serious')
                vals = [(_f(c.get('azimuth_deg'), 0), None), (_f(c.get('cross_ms')), None),
                        (_f(c.get('trigger_ms')), None),
                        ((f'{c["misalign_ms"]:+.1f}' if c.get('misalign_ms') is not None else '—'),
                         QColor(STATUS[tone]) if tone else None),
                        (_f(c.get('travel_cm'), 0), QColor(STATUS[tone]) if tone else None),
                        (_f(c['blur_worst_px'], 2),
                         QColor(STATUS['good' if c['blur_worst_px'] <= res.settings.blur_limit_px else 'critical'])),
                        (_f(c['max_exposure_ms'], 2), None), (_f(c['skew_px'], 0), None)]
                for j, (val, col) in enumerate(vals, 2):
                    t.setItem(r, j, _num(val, color=col))
                t.item(r, 7).setToolTip(f'{c["blur_worst_px"]:.2f} px at worst, {c["blur_centre_px"]:.2f} px at the '
                                        f'image centre')
                t.item(r, 9).setToolTip(f'{c["skew_px"]:.1f} px at worst, {c["skew_centre_px"]:.1f} px at the image '
                                        f'centre')
        finally:
            self._syncing = was
        # the suggestion
        lid = res.lidar
        self.b_suggest.setEnabled(lid is not None and bool(res.suggestion['letters']))
        self.b_suggest.setText('Hide suggestion' if self.proposing else 'Suggest groups')
        same = all(res.cam(u)['sync'] == L for u, L in res.suggestion['letters'].items())
        self.b_apply.setVisible(self.proposing)
        self.b_apply.setEnabled(self.proposing and not same)
        if not self.proposing or lid is None:
            self.proposal.setText('')
            return
        before, after = res.metrics['worst_ms'], res.suggestion['worst_ms']
        v = res.settings.speed_mps / 10.0           # cm per ms
        if same:
            self.proposal.setText(f'The cameras already use the best grouping for {res.settings.trigger_lines} '
                                  f'trigger lines: worst misalignment {after:.1f} ms.')
        else:
            self.proposal.setText(
                f'Suggested: {res.suggestion["lines"]} trigger line{"s" if res.suggestion["lines"] != 1 else ""}; '
                f'worst misalignment ' + (f'{before:.1f} → ' if before is not None else '') + f'{after:.1f} ms ('
                + (f'{before * v:.0f} → ' if before is not None else '') + f'{after * v:.0f} cm at '
                f'{res.settings.speed_kmh:g} km/h). Apply sets the cameras\' sync groups.')

    def _fill_lidars(self):
        res = self.res
        t = self.lidars
        lid = res.lidar
        rows = []
        if lid is not None:
            rows.append((lid.uid, f'{lid.tag} · reference', lid.rate_hz, lid.rotation, lid.phase_deg, None, None, None))
            rows += [(d['uid'], d['tag'], d['rate_hz'], d['rotation'], d['phase_deg'], d['suggested_phase_deg'],
                      d['misalign_ms'], d['after_ms']) for d in res.lidars]
        was, self._syncing = self._syncing, True
        try:
            t.setRowCount(len(rows))
            for r, (uid, tag, hz, turns, ph, sug, now, after) in enumerate(rows):
                it = QTableWidgetItem(tag)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it.setData(Qt.ItemDataRole.UserRole, uid)
                note = next((d['note'] for d in res.lidars if d['uid'] == uid), '')
                if note:
                    it.setToolTip(note)
                t.setItem(r, 0, it)
                t.setItem(r, 1, _num(f'{hz:g}'))
                t.setItem(r, 2, _num(turns))
                ph_it = _num(f'{ph:.1f}', editable=True)
                ph_it.setData(Qt.ItemDataRole.UserRole, uid)
                t.setItem(r, 3, ph_it)
                t.setItem(r, 4, _num(_f(sug)))
                t.setItem(r, 5, _num(_f(now)))
                t.setItem(r, 6, _num(_f(after)))
        finally:
            self._syncing = was
        t.setFixedHeight(ROW_H * (max(len(rows), 1) + 1) + 6)
        self.b_phases.setEnabled(any(abs(((d['suggested_phase_deg'] - d['phase_deg']) + 180) % 360 - 180) > 0.01
                                     for d in res.lidars))

    def _fill_notes(self):
        while self.notes_box.count():
            w = self.notes_box.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        notes = list(self.res.notes)                # (without a lidar the dial says why there is no sweep plan)
        for n in notes or ['Nothing to flag.']:
            line = StatusLine('warning' if notes else 'good', n)
            line.text.setProperty('small', True)
            self.notes_box.addWidget(line)

    # ------------------------------------------------------------------ edits
    def _cam_edited(self, item):
        if self._syncing or item.column() != 1:
            return
        uid = item.data(Qt.ItemDataRole.UserRole)
        cam = self.ctx.store.cam(uid)
        letter = item.text().strip().upper()
        bad = bool(letter) and not (letter.isalnum() and len(letter) <= 2)
        if cam is None or bad or letter == (cam.sync or '').upper():
            QTimer.singleShot(0, self.refresh)     # nothing to change, or not a line name: show what is stored (later:
            return                                 # the item is still being committed)

        def fn(p):
            c = p.variant.cam(uid)
            if c is not None:
                c.sync = letter
        self.ctx.store.edit('variant', fn, f'{cam.tag} on trigger line {letter}' if letter else
                            f'{cam.tag} off the trigger lines')

    def _phase_edited(self, item):
        if self._syncing or item.column() != 3:
            return
        uid = item.data(Qt.ItemDataRole.UserRole)
        s = self.ctx.store.variant.sensor(uid)
        try:
            v = float(parse_number(item.text(), 'angle')) % 360.0
        except Exception:                      # parse_number raises on anything that is not an angle
            v = None
        if s is None or v is None or abs(((v - s.phase_deg) + 180) % 360 - 180) < 1e-6:
            QTimer.singleShot(0, self.refresh)
            return

        def fn(p):
            x = p.variant.sensor(uid)
            if x is not None:
                x.phase_deg = round(v, 3)
        self.ctx.store.edit('variant', fn, f'{s.tag} phase {v:.1f}°')

    def apply_groups(self) -> bool:
        """Set the cameras' sync letters to the suggestion, as one undo step."""
        res = self.res
        if res is None or not res.suggestion['letters']:
            return False
        letters = dict(res.suggestion['letters'])
        if all(res.cam(u)['sync'] == L for u, L in letters.items()):
            return False
        before, after = res.metrics['worst_ms'], res.suggestion['worst_ms']

        def fn(p):
            for c in p.variant.cameras:
                if c.uid in letters:
                    c.sync = letters[c.uid]
        self.proposing = False
        self.ctx.store.edit('variant', fn, f'Trigger groups from the timing plan · worst '
                            + (f'{before:.1f} → ' if before is not None else '') + f'{after:.1f} ms')
        return True

    def apply_phases(self) -> bool:
        """Set the other spinning lidars to the suggested phases, as one undo step."""
        if self.res is None or not self.res.lidars:
            return False
        phases = TM.suggested_phases(self.res)

        def fn(p):
            for s in p.variant.sensors:
                if s.uid in phases:
                    s.phase_deg = phases[s.uid]
        self.ctx.store.edit('variant', fn, f'Lidar phases from the timing plan · {self.res.lidar.tag} the reference')
        return True

    # ------------------------------------------------------------------ export
    def write_export(self, res, folder):
        from ...core import provenance as PV          # where the JSON came from
        return PV.stamp_paths(TM.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)


def _warn_icon():
    from .. import icons
    return icons.status_icon('warning', 12)
