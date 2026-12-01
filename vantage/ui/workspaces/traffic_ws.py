"""Analysis ▸ Traffic occlusion: what the rig still sees with other vehicles around it (core.traffic_occlusion).

Left: the scenes to evaluate (the five fixed ones), your own neighbours (a table: class, position, heading; the
size comes from the class: core.traffic_occlusion.SIZES), the scene geometry (lane width, the gaps; every one an
assumption the study names), the extent switch and the finding thresholds. Centre: the scene picked, its map (the
ground seen on the empty road and what the scene does to it: still seen, hidden behind a neighbour, under one), the
neighbours drawn as boxes, and the findings. Right: per class the range ahead and the area still resolved against the
empty road, and per camera and lidar the ground it keeps.

The neighbours of the scene picked are also drawn in the main 3D view while "Show in the 3D view" is on (View ▸
Overlays: traffic; scene_lines). A run takes a few seconds on the sample (every scene is a set of cube maps): it runs
by itself after edits while the page shows, as the risk-weighted coverage does."""
from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from ...core import traffic_occlusion as TO
from ..gridmap import GridMap
from ..pagebase import PageBase, Section as S, study
from ..widgets import ROW_H, Note, ScrubSpinBox, Section, ToggleSwitch, button, label
from .common18 import Findings, fill, fit_rows, table

OVERLAY = 'traffic'                  # ctx.overlays key: the scene's neighbours in the main 3D view
FIELDS = (
    ('lane_width_m', 'Lane width', 2, 'm', 0.1, 'Assumed 3.5 m: a common design width (urban lanes are often '
                                               'narrower)'),
    ('speed_kmh', 'Car ahead at', 0, 'km/h', 5.0, 'The car ahead follows at this speed × the time gap'),
    ('time_gap_s', 'Time gap', 1, 's', 0.5, 'Assumed 2 s (the two-second rule)'),
    ('jam_gap_m', 'Jam gap', 1, 'm', 0.5, 'Stop-and-go: bumper to bumper, assumed 2 m'),
    ('junction_gap_m', 'Bus ahead by', 1, 'm', 1.0, 'The crossing bus\'s near side ahead of the front bumper, '
                                                   'assumed 6 m'),
    ('kerb_gap_m', 'Kerb gap', 2, 'm', 0.1, 'Parked cars\' near sides outside the lane\'s edge, assumed 0.5 m'),
    ('parked_pitch_m', 'Parked every', 1, 'm', 0.5, 'Parked cars, middle to middle, assumed 6 m'),
)
LIMIT_FIELDS = (
    ('issue_roi_loss_pct', 'Finding when ROI lost', 0, '%', 5.0,
     'A finding when a scene takes away more than this share of the covered region of interest'),
    ('issue_region_loss_pct', 'Finding when region lost', 0, '%', 5.0,
     'A finding when a sector\'s required region loses more than this share of what was resolved'),
)
FIELD_LABEL = {k: t for k, t, *_ in FIELDS + LIMIT_FIELDS}
FIELD_LABEL.update(scenes='scenes', neighbours='neighbours', extent_occlusion='objects judged by their extent',
                   lidars='lidars')
NB_COLS = (('Class', 'Its size is the class\'s typical length, width and height'),
           ('x m', 'Its middle, metres forward of the rear axle'), ('y m', 'Its middle, metres to the left'),
           ('Heading °', 'Turned about the vertical; 0: heading the car\'s way'))
NB_KEYS = ('kind', 'x', 'y', 'yaw')
CLASS_COLS = (('Class', ''), ('Ahead', 'Range ahead: on the empty road → in the scene'),
              ('Median', 'Median over every direction: empty road → scene'),
              ('Area kept', 'Of the area in which the class is resolved on the empty road, the share still resolved'),
              ('Sectors lost', 'Sectors that meet the required range on the empty road and not in the scene'))
SENSOR_COLS = (('Sensor', ''), ('Height', 'Mounting height: above the neighbours\' roofs it keeps more'),
               ('Ground kept', 'Of the ground it sees on the empty road, the share it still sees'),
               ('Seen', 'Ground it still sees, m²'))
LEGEND = [(1, 'still seen', '#78c896'), (2, 'hidden behind a neighbour', '#f0963c'),
          (3, 'under a neighbour', '#6e6e6e'), (0, 'not seen by a camera on the empty road', '#cdcdcd'),
          (-1, 'the car', '#3c3c3c')]


def scene_lines(ctx) -> list:
    """For the main 3D view (View ▸ Overlays ▸ Traffic neighbours): the neighbours of the scene picked on the
    Traffic occlusion page, as wire boxes. Nothing until that page has a result of the project as it is."""
    from ..theme import THEME
    from ..viewport3d import LineDraw
    win = getattr(ctx, 'window', None)
    pg = (getattr(win, '_page_widgets', None) or {}).get('traffic')
    if pg is None or pg.result is None or pg.stale:
        return []
    s = pg.result.scene(pg.scene_id)
    if s is None:
        return []
    segs = []
    for d in s['neighbours']:
        n = TO.Neighbour(**d)
        c = n.corners()
        lo = np.c_[c, np.zeros(4)]
        hi = np.c_[c, np.full(4, n.height)]
        for k in range(4):
            segs += [lo[k], lo[(k + 1) % 4], hi[k], hi[(k + 1) % 4], lo[k], hi[k]]
    if not segs:
        return []
    return [LineDraw(np.asarray(segs, float), THEME.color('ink', 0.9), 1.5, segments=True)]


class TrafficPage(PageBase):
    title = 'Traffic occlusion'
    subtitle = 'neighbours around the car'
    blurb = ('A few fixed traffic scenes and your own neighbours around the car: the ground and the range per class '
             'each takes away, per camera and lidar, against the empty road. The scenes\' gaps and the lane width '
             'are assumptions you can change; a neighbour is a solid box of its class\'s size.')
    # what core.traffic_occlusion.cache_key reads: the design, its settings, the perception range's classes and
    # required ranges, the region and the analysis grid
    depends = {S.VARIANT, S.VARIANTS, S.LIBRARY, S.VEHICLE, S.RIG, S.ROI, S.ANALYSIS, S.HARDWARE, study('perception'),
               study('housings')}
    study_id = 'traffic'
    auto_delay_ms = 700
    stale_delay_ms = 30                  # (a neighbour's table cell finishes committing first)
    run_tip = 'Evaluate the traffic scenes again now'
    export_tip = 'JSON (every scene, class, camera and lidar), CSV, and each scene\'s map as PNG'
    export_caption = 'Export the traffic occlusion study into'
    exported_text = 'Exported the traffic occlusion study to {folder}'
    split_sizes = (320, 520, 520)

    def init_state(self):
        self.fields, self.scene_boxes = {}, {}
        self.scene_id = ''
        self._bodies = {}

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        s = Section('Scenes')
        for sid, text in TO.SCENES:
            cb = QCheckBox(text)
            cb.setToolTip(f'Evaluate "{text}"')
            cb.toggled.connect(self._scenes_ticked)
            self.scene_boxes[sid] = cb
            s.add(cb)
        lay.addWidget(s)
        s = Section('Your own neighbours')
        s.add(Note('The scene "' + TO.SCENE_LABEL[TO.CUSTOM] + '": a vehicle or a person each, standing still. '
                   'Positions in the vehicle frame (x forward of the rear axle, y to the left).', muted=True,
                   small=True))
        self.t_nb = QTableWidget(0, len(NB_COLS))
        self.t_nb.verticalHeader().setVisible(False)
        self.t_nb.verticalHeader().setDefaultSectionSize(ROW_H)
        self.t_nb.horizontalHeader().setFixedHeight(ROW_H)
        self.t_nb.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        for c, (head, tip) in enumerate(NB_COLS):
            it = QTableWidgetItem(head)
            it.setToolTip(tip)
            self.t_nb.setHorizontalHeaderItem(c, it)
        hh = self.t_nb.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.t_nb.setColumnWidth(0, 104)             # (the class's drop-down: its longest name, 'motorcyclist')
        self.t_nb.itemChanged.connect(self._nb_edited)
        s.add(self.t_nb)
        row = QHBoxLayout()
        self.b_add = button('Add', 'ghost', 'plus', 'Add a car 15 m ahead in the next lane to the left (one undo '
                                                     'step); edit its class, position and heading in the table')
        self.b_add.clicked.connect(lambda: self.add_neighbour())
        self.b_remove = button('Remove', 'ghost', 'minus', 'Remove the selected neighbour (one undo step)')
        self.b_remove.clicked.connect(lambda: self.remove_neighbour())
        row.addWidget(self.b_add)
        row.addWidget(self.b_remove)
        row.addStretch(1)
        s.blay.addLayout(row)
        lay.addWidget(s)
        s = Section('Scene geometry', expanded=False)
        for key, text, dec, unit, step, tip in FIELDS:
            self._field(s, key, text, dec, unit, step, tip)
        lay.addWidget(s)
        s = Section('Judging and findings', expanded=False)
        self.sw_extent = ToggleSwitch()
        self.sw_extent.setToolTip('An object behind a neighbour counts as seen when enough of it shows past the '
                                  'neighbours (its visible share, assumed 0.5), not by its centre alone')
        self.sw_extent.toggled.connect(lambda on: self.set_option('extent_occlusion', 'on' if on else 'off'))
        s.row('By extent', self.sw_extent)
        self.sw_lidars = ToggleSwitch()
        self.sw_lidars.setToolTip('Also each lidar\'s ground')
        self.sw_lidars.toggled.connect(lambda on: self.set_option('lidars', bool(on)))
        s.row('Lidars', self.sw_lidars)
        for key, text, dec, unit, step, tip in LIMIT_FIELDS:
            self._field(s, key, text, dec, unit, step, tip)
        lay.addWidget(s)

    def _field(self, sec, key, text, dec, unit, step, tip):
        f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=96)
        f.setToolTip(tip)
        f.committed.connect(lambda v, k=key: self.set_option(k, v))
        self.fields[key] = f
        sec.row(text, f, tip=tip)

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(360)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        top = QHBoxLayout()
        self.c_scene = QComboBox()
        self.c_scene.setToolTip('The scene the map, the tables and the 3D view show')
        self.c_scene.currentIndexChanged.connect(self._scene_picked)
        top.addWidget(self.c_scene, 1)
        self.sw_3d = ToggleSwitch('3D view')
        self.sw_3d.setToolTip('Draw this scene\'s neighbours in the main 3D view too')
        self.sw_3d.toggled.connect(self._show_in_3d)
        top.addWidget(self.sw_3d)
        cl.addLayout(top)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        self.map = GridMap('Runs by itself when the page shows (a few seconds)')
        self.map.setMinimumHeight(460)               # (the ground map is three times as long as it is wide)
        cl.addWidget(self.map, 1)
        cl.addWidget(label('Findings', bold=True))
        self.findings = Findings('No finding: no scene takes away more than the thresholds allow.')
        cl.addWidget(self.findings)
        return w

    def _right(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(360)
        rl = QVBoxLayout(w)
        rl.setContentsMargins(8, 6, 8, 6)
        rl.addWidget(label('Range per class, empty road → scene', bold=True))
        self.t_classes = table(CLASS_COLS, stretch=4)
        rl.addWidget(self.t_classes)
        rl.addWidget(label('What each camera and lidar keeps', bold=True))
        self.t_sensors = table(SENSOR_COLS)
        rl.addWidget(self.t_sensors)
        self.note = Note('', muted=True, small=True)
        rl.addWidget(self.note)
        rl.addStretch(1)
        return w

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> TO.TrafficSettings:
        return TO.settings_of(self.ctx.store.project)

    def set_option(self, key, value) -> bool:
        if self._syncing:
            return False
        old = self.settings.to_dict()
        new = TO.TrafficSettings.from_dict(dict(old, **{key: value})).to_dict()
        if new == old:
            self._sync_fields()
            return False
        shown = new[key]
        shown = (f'{shown:g}' if isinstance(shown, float) else 'on' if shown is True else 'off' if shown is False
                 else f'{len(shown)}' if isinstance(shown, list) else shown)
        return self.edit_settings(new, f'Traffic occlusion · {FIELD_LABEL.get(key, key)} {shown}')

    def _scenes_ticked(self, *_):
        if self._syncing:
            return
        self.set_option('scenes', [sid for sid, cb in self.scene_boxes.items() if cb.isChecked()])

    def neighbours(self) -> list:
        return [dict(d) for d in self.settings.neighbours]

    def add_neighbour(self, kind='car', x=15.0, y=None, yaw=0.0) -> bool:
        """A neighbour of the class, at (x, y) (default: 15 m ahead in the next lane to the left): one undo step."""
        nb = self.neighbours()
        if len(nb) >= TO.MAX_NEIGHBOURS:
            self.ctx.msg(f'Up to {TO.MAX_NEIGHBOURS} neighbours', 4000)
            return False
        y = self.settings.lane_width_m if y is None else y
        nb.append({'name': f'{kind} {len(nb) + 1}', 'kind': kind, 'x': float(x), 'y': float(y), 'yaw': float(yaw)})
        return self.set_option('neighbours', nb)

    def remove_neighbour(self, row=None) -> bool:
        nb = self.neighbours()
        row = self.t_nb.currentRow() if row is None else row
        if not 0 <= row < len(nb):
            return False
        del nb[row]
        return self.set_option('neighbours', nb)

    def set_neighbour(self, row, key, value) -> bool:
        """One field of a neighbour (kind, x, y or yaw); a new class takes that class's size."""
        nb = self.neighbours()
        if not 0 <= row < len(nb) or key not in NB_KEYS:
            return False
        d = dict(nb[row])
        if key == 'kind':
            if value not in TO.SIZES:
                return False
            if str(d.get('name', '')).startswith(f'{d.get("kind")} '):     # a name the page gave it: follows
                d['name'] = f'{value} {row + 1}'
            d['kind'] = value
            for k in ('length', 'width', 'height'):
                d.pop(k, None)
        else:
            try:
                v = float(str(value).replace(',', '.'))
            except ValueError:
                self._sync_fields()
                return False
            if not math.isfinite(v):
                self._sync_fields()
                return False
            d[key] = v
        nb[row] = d
        return self.set_option('neighbours', nb)

    def _nb_edited(self, it):
        if self._syncing or it.column() == 0:
            return
        r, c = it.row(), it.column()
        QTimer.singleShot(0, lambda: self.set_neighbour(r, NB_KEYS[c], it.text()))

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        st = self.settings
        was, self._syncing = self._syncing, True
        try:
            for k, f in self.fields.items():
                f.set_value(float(getattr(st, k)))
            for sid, cb in self.scene_boxes.items():
                cb.setChecked(sid in st.scenes)
            self.sw_extent.setChecked(st.extent_occlusion != 'off')
            self.sw_lidars.setChecked(bool(st.lidars))
            nb = st.neighbours
            self.t_nb.setRowCount(len(nb))
            for i, d in enumerate(nb):
                combo = QComboBox()
                for k in TO.KINDS:
                    L, W, H = TO.SIZES[k]
                    combo.addItem(k, k)
                    combo.setItemData(combo.count() - 1, f'{L:g} × {W:g} × {H:g} m', Qt.ItemDataRole.ToolTipRole)
                combo.setCurrentIndex(max(combo.findData(d['kind']), 0))
                combo.currentIndexChanged.connect(lambda _i, r=i, cb=combo: self.set_neighbour(r, 'kind',
                                                                                               cb.currentData()))
                self.t_nb.setCellWidget(i, 0, combo)
                for c, k in enumerate(NB_KEYS[1:], start=1):
                    it = QTableWidgetItem(f'{d[k]:g}')
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.t_nb.setItem(i, c, it)
            self.t_nb.setFixedHeight(ROW_H * (min(max(len(nb), 1), 8) + 1) + 4)
            self.b_remove.setEnabled(bool(nb))
            self.sw_3d.setChecked(bool(getattr(self.ctx, 'overlays', {}).get(OVERLAY)))
        finally:
            self._syncing = was

    def _show_in_3d(self, on):
        if self._syncing:
            return
        if hasattr(self.ctx, 'set_overlay'):
            self.ctx.set_overlay(OVERLAY, bool(on))

    # ------------------------------------------------------------------ running
    def key(self):
        return TO.cache_key(self.ctx.store.project)

    def running_text(self, snapshot):
        return 'Placing the neighbours and testing every camera and lidar…'

    def compute(self, snapshot, engine, progress, cancel):
        res = TO.run(snapshot, engine, settings=TO.settings_of(snapshot), progress=progress, cancel=cancel)
        if res is None and not cancel():         # not cancelled: nothing to test (the page would say "Cancelled")
            if not any(c.visible for c in snapshot.variant.cameras):
                raise ValueError('Nothing to test: the variant has no visible camera.')
            mesh = getattr(snapshot.vehicle, 'mesh', None)
            if mesh is None or mesh.n_tris == 0:
                raise ValueError('Nothing to test: the project has no vehicle body.')
        vg = engine.vehicle_geom(snapshot, snapshot.variant) if res is not None and engine is not None else None
        if vg is not None:                       # the car's box on the map (no vehicle model: the map has none)
            lo, hi = vg.bbox
            self._bodies[res.variant_uid] = (float(lo[0]), float(hi[0]), float(max(abs(lo[1]), abs(hi[1]))))
        return res

    def describe(self, res):
        if not res.scenes:
            return f'{res.variant}: no scene evaluated'
        worst = max(res.scenes, key=lambda s: s['ground']['lost_pct'])
        return (f'{res.variant}: {len(res.scenes)} scenes; "{worst["label"]}" loses the most, '
                f'{worst["ground"]["lost_pct"]:.0f} % of the seen ground · {res.seconds:.1f} s')

    def on_project_replaced(self):
        self.scene_id = ''
        self._bodies = {}

    # ------------------------------------------------------------------ views
    def _scene_picked(self, *_):
        if self._syncing:
            return
        self.scene_id = self.c_scene.currentData() or ''
        self._show_scene(self.result)
        self._update_3d()

    def _update_3d(self):
        """The 3D view draws the scene picked here (while its overlay is on): tell it the picture changed."""
        sig = getattr(self.ctx, 'overlays_changed', None)
        if sig is not None and (getattr(self.ctx, 'overlays', None) or {}).get(OVERLAY):
            sig.emit()

    def show_result(self, res):
        was, self._syncing = self._syncing, True
        try:
            self.c_scene.clear()
            for s in (res.scenes if res is not None else []):
                self.c_scene.addItem(s['label'], s['id'])
            ids = [s['id'] for s in res.scenes] if res is not None else []
            if self.scene_id not in ids:
                self.scene_id = (max(res.scenes, key=lambda s: s['ground']['lost_pct'])['id'] if ids else '')
            self.c_scene.setCurrentIndex(max(self.c_scene.findData(self.scene_id), 0))
        finally:
            self._syncing = was
        if res is None:
            self.findings.set([], none_text='')
        else:
            self.findings.set([{'severity': f['severity'], 'message': f['message']} for f in res.findings]
                              + [{'severity': '', 'message': n} for n in res.notes])
        self._show_scene(res)
        self._update_3d()

    def _show_scene(self, res):
        s = res.scene(self.scene_id) if res is not None else None
        if s is None:
            self.map.clear('No scene is selected and the project has no neighbours of its own' if res is not None
                           else None)
            self.head.setText('' if res is not None else 'Runs by itself when the page shows: the scenes take a few '
                                                         'seconds.')
            fill(self.t_classes, [])
            fill(self.t_sensors, [])
            self.note.setText('')
            return
        g, r = s['ground'], s['roi']
        self.head.setText(f'{s["label"]}: {g["lost_pct"]:.0f} % of the ground seen on the empty road is lost '
                          f'({g["occupied_m2"]:.0f} m² under the neighbours, {g["shadowed_m2"]:.0f} m² behind them); '
                          f'the covered region of interest goes from {r["covered_empty_pct"]:.0f} % to '
                          f'{r["covered_pct"]:.0f} %; {s["passed"]} of {s["checks"]} sector checks pass '
                          f'({s["passed_empty"]} on the empty road).')
        boxes = [(TO.Neighbour(**d).corners(), d['name']) for d in s['neighbours']]
        self.map.set_classes(res.maps[s['id']], res.grid, LEGEND, f'{s["label"]} · forward is up', boxes=boxes,
                             body=self._bodies.get(res.variant_uid))
        rows = []
        for name, c in s['classes'].items():
            lost = sorted(k for k, d in c['sectors'].items() if d.get('pass_empty') and not d['pass'])
            rows.append([name, f'{c["ahead_empty_m"]:.0f} → {c["ahead_m"]:.0f} m',
                         f'{c["median_empty_m"]:.0f} → {c["median_m"]:.0f} m', f'{c["kept_area_pct"]:.0f} %',
                         ', '.join(lost) or '—'])
        fill(self.t_classes, rows, right=(1, 2, 3))
        fit_rows(self.t_classes, 8)
        rows = []
        for c in s['cameras']:
            rows.append([f'{c["tag"]} (camera)', f'{c["height_m"]:.2f} m', f'{c["ground_kept_pct"]:.0f} %',
                         f'{c["ground_seen_m2"]:.0f} m²'])
        for x in s['lidars']:
            rows.append([f'{x["tag"]} (lidar)', f'{x["height_m"]:.2f} m', f'{x["ground_kept_pct"]:.0f} %',
                         f'{x["ground_seen_m2"]:.0f} m²'])
        fill(self.t_sensors, rows, right=(1, 2, 3))
        fit_rows(self.t_sensors, 14)
        ex = res.extent
        self.note.setText(f'Objects judged by their extent: {"on" if ex["mode"] != "off" else "off"}'
                          + (f', at least {ex["min_visible"]:g} of an object in view (assumed)' if ex['mode'] != 'off'
                             else ' (by their centre)') + '. Neighbours are solid boxes of their class\'s size: no '
                          'ground clearance or windows, so the losses are on the safe side.')

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(TO.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)
