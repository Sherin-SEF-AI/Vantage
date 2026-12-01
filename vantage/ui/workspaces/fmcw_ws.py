"""Analysis ▸ FMCW lidar: the radial velocity of every lidar return (core.fmcw_lidar): the 4D cloud, the ego velocity
fitted from one sweep, the moving points found by Doppler alone, and what the sun and other lidars do to a
time-of-flight lidar against an FMCW one.

Left: the source (the scripted urban or highway scene at an ego speed, or a CARLA recording with ground truth), the
Doppler figures (the FMCW model a time-of-flight lidar is compared with at its pose, the moving threshold), the
receivers under the sun and the other test cars. Centre: the 4D cloud in 3D over the car, coloured by radial velocity,
by the points' own velocity (the ego's motion removed) or by moving and static. Right: per lidar the point rate,
velocity range, ego-velocity error and moving-point recall; the objects of the shown sweep; ToF against FMCW per sun
condition; cross-talk; the recording's cross-checks. The study runs in the background after every edit while the page
shows (a scene in well under a second, a recording in seconds; ui.pagebase.PageBase: the shell, the run, the
out-of-date badge)."""
from __future__ import annotations

import os

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QSplitter,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...core import fmcw_lidar as FM
from ..pagebase import PageBase, Section as S
from ..scene import MainScene
from ..theme import THEME
from ..viewport3d import PointDraw
from ..widgets import ROW_H, ScrubSpinBox, Section, SegmentedControl, ToggleSwitch, button, label

AUTO_DELAY_MS = 400
FIELDS = (('ego_speed_kmh', 'Ego speed', 0, 'km/h', 5.0, 'The car\'s speed in the scripted scene'),
          ('yaw_rate_dps', 'Yaw rate', 1, '°/s', 1.0, 'The car turning (positive to the left)'),
          ('max_sweeps', 'Sweeps', 0, '', 10.0, 'A recording\'s sweeps evaluated, spread evenly over the drive'),
          ('moving_mps', 'Moving above', 2, 'm/s', 0.05, 'A point moves when its speed over the ground exceeds this; '
                                                          'Doppler flags it when its own velocity along the ray does'),
          ('velocity_sigma_mps', 'Velocity σ', 3, 'm/s', 0.005, 'Radial-velocity noise (1 σ); 0 = the datasheet\'s '
                                                                 '(3 cm/s where none is stated)'),
          ('crosstalk_cars', 'Other test cars', 0, '', 1.0, 'Test cars nearby with a spinning time-of-flight lidar '
                                                            'each'),
          ('crosstalk_distance_m', 'Apart', 0, 'm', 5.0, 'How far ahead (and behind) the other cars are'),
          ('tof_filter_nm', 'ToF filter', 0, 'nm', 5.0, 'The time-of-flight receiver\'s optical bandpass'),
          ('tof_ifov_mrad', 'ToF pixel field', 2, 'mrad', 0.1, 'The time-of-flight receiver\'s pixel field of view'))
FIELD_LABEL = {k: t for k, t, *_ in FIELDS}
FIELD_LABEL.update(source='source', scene='scene', walls='roadside walls', counterpart='FMCW model',
                   tof_receiver='ToF receiver', tof_reference='ToF datasheet range', recording='recording',
                   recording_tag='recording lidar')
COLOUR_MODES = (('radial', 'Radial velocity'), ('own', 'Own velocity'), ('moving', 'Moving'))


def _table(cols):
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
    # every column to its contents and the last one takes the room left: a stretched first column was squeezed to
    # "…" (the lidar's tag gone) when the others needed more than the pane; now the table scrolls instead
    for c in range(len(cols)):
        hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
    hh.setStretchLastSection(True)
    return t


def _fill(t, rows):
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for c, v in enumerate(r):
            it = QTableWidgetItem(str(v))
            it.setToolTip(str(v))
            if c:
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            t.setItem(i, c, it)


def _pct(v, nd=0):
    return '—' if v is None else f'{v * 100:.{nd}f} %'


def _num(v, fmt='{:.2f}', none='—'):
    return none if v is None else fmt.format(v)


def _rate(v):
    if v is None:
        return '—'
    if v >= 1e6:
        return f'{v / 1e6:.2f} M'
    if v >= 1e3:
        return f'{v / 1e3:.1f} k'
    return f'{v:.3g}'


def cloud_colours(cl, mode, dark=True) -> np.ndarray:
    """(n, 4) colours of a 4D cloud: by measured radial velocity, by the points' own velocity along the ray, or moving
    (warning colour) against static (grey)."""
    if mode == 'moving':
        rgba = np.tile(np.array([0.55, 0.55, 0.55, 0.85], np.float32), (len(cl.P), 1))
        rgba[cl.moving] = (0.95, 0.55, 0.10, 1.0)
        return rgba
    v = cl.v_r if mode == 'radial' else cl.v_comp
    fin = np.isfinite(v)
    scale = max(float(np.percentile(np.abs(v[fin]), 98)) if fin.any() else 1.0, 1.0)
    return FM.velocity_rgba(v, scale)


class FmcwScene(MainScene):
    """The car with the shown lidar's 4D cloud."""

    def __init__(self, ctx, page):
        super().__init__(ctx)
        self.page = page

    def points(self, vp):
        cl = self.page.shown_cloud()
        if cl is None or not len(cl.P):
            return []
        rgba = cloud_colours(cl, self.page.c_mode.value() or 'radial', THEME.name != 'light')
        return [PointDraw(cl.P.astype(np.float32), rgba, 3.0, True)]


class FmcwPage(PageBase):
    title = 'FMCW lidar'
    blurb = ('The radial velocity of every return: the ego velocity and the moving points from one sweep, and the sun '
             'and other lidars against a time-of-flight lidar.')
    # what core.fmcw_lidar.cache_key reads: the visible lidars and their models, the obstacles, the body and the rig
    depends = {S.VARIANT, S.VARIANTS, S.LIBRARY, S.OBSTACLES, S.VEHICLE, S.RIG}
    settings_key = 'fmcw'
    auto_delay_ms = AUTO_DELAY_MS
    export_tip = 'JSON, CSV (lidars, sun), the 4D clouds as PCD and PLY with velocity, and a ROS 2 bag of them'
    export_caption = 'Export the FMCW lidar study into'
    exported_text = 'Exported the FMCW lidar study to {folder}'
    split_sizes = (300, 620, 640)

    def init_state(self):
        self.view3d = None
        self.fields, self.segs = {}, {}

    # ------------------------------------------------------------------ layout
    def build_side(self, bl):
        def fld(sec, key):
            k, text, dec, unit, step, tip = next(f for f in FIELDS if f[0] == key)
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=90)
            f.setToolTip(tip)
            f.committed.connect(lambda v, kk=k: self.set_option(kk, v))
            self.fields[k] = f
            sec.row(text, f, tip=tip)

        s = Section('Source')
        seg = SegmentedControl([('scene', 'Scene'), ('recording', 'Recording')])
        seg.setToolTip('A scripted scene around the car, or a CARLA drive with ground truth (its lidar carried as each '
                       'FMCW lidar)')
        seg.changed.connect(lambda k: self.set_option('source', k))
        self.segs['source'] = seg
        s.row('From', seg)
        seg = SegmentedControl([(k, v['label']) for k, v in FM.SCENES.items()])
        seg.setToolTip('Traffic around the car: urban (50 km/h) or highway (120 km/h); choosing one sets its speed')
        seg.changed.connect(self.set_scene)
        self.segs['scene'] = seg
        s.row('Scene', seg)
        fld(s, 'ego_speed_kmh')
        fld(s, 'yaw_rate_dps')
        self.walls = ToggleSwitch()
        self.walls.setToolTip('Walls along the road (buildings, barriers): static points beside the road')
        self.walls.toggled.connect(lambda on: self.set_option('walls', bool(on)))
        s.row('Roadside walls', self.walls)
        self.rec_lbl = label('', muted=True, small=True, wrap=True)
        self.b_rec = button('Choose…', None, 'folder', 'A CARLA drive folder written by Vantage (nuscenes/, '
                                                     'ground_truth/, rosbag/)')
        self.b_rec.clicked.connect(lambda: self.choose_recording())
        s.row('Recording', self.b_rec)
        s.add(self.rec_lbl)
        self.rec_tag = QComboBox()
        self.rec_tag.setToolTip('The recording\'s lidar')
        self.rec_tag.activated.connect(lambda i: self.set_option('recording_tag', self.rec_tag.itemData(i) or ''))
        s.row('Its lidar', self.rec_tag)
        fld(s, 'max_sweeps')
        bl.addWidget(s)
        s = Section('Doppler')
        self.counterpart = QComboBox()
        self.counterpart.setToolTip('The FMCW model a time-of-flight lidar of the rig is evaluated as, at its pose')
        for m in FM.library():
            self.counterpart.addItem(f'{m.vendor} {m.name}', m.id)
        self.counterpart.activated.connect(lambda i: self.set_option('counterpart', self.counterpart.itemData(i)))
        s.row('ToF lidars as', self.counterpart)
        fld(s, 'moving_mps')
        fld(s, 'velocity_sigma_mps')
        bl.addWidget(s)
        s = Section('Sun and cross-talk')
        seg = SegmentedControl([('spad', 'SPAD'), ('apd', 'APD')])
        seg.setToolTip('The time-of-flight receiver: photon-counting SPAD (most current 905 nm lidars) or a '
                       'linear-mode APD (amplifier-noise floor)')
        seg.changed.connect(lambda k: self.set_option('tof_receiver', k))
        self.segs['tof_receiver'] = seg
        s.row('ToF receiver', seg)
        seg = SegmentedControl([('auto', 'Auto'), ('dark', 'Dark'), ('sun', 'In sun')])
        seg.setToolTip('Where a time-of-flight datasheet range holds: in 100 klx sunlight when its note says so '
                       '(Auto), in the dark, or in sunlight')
        seg.changed.connect(lambda k: self.set_option('tof_reference', k))
        self.segs['tof_reference'] = seg
        s.row('Datasheet range', seg)
        fld(s, 'tof_filter_nm')
        fld(s, 'tof_ifov_mrad')
        fld(s, 'crosstalk_cars')
        fld(s, 'crosstalk_distance_m')
        bl.addWidget(s)

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 4, 8, 6)
        self.head = label('', ink2=True, wrap=True)
        cl.addWidget(self.head)
        row = QHBoxLayout()
        self.c_lidar = QComboBox()
        self.c_lidar.setToolTip('The lidar whose 4D cloud is shown')
        self.c_lidar.activated.connect(self._lidar_chosen)
        row.addWidget(self.c_lidar)
        self.c_mode = SegmentedControl(list(COLOUR_MODES), 'radial')
        self.c_mode.setToolTip('Radial velocity as measured (closing blue, receding red); the points\' own velocity '
                               'along the ray (the car\'s motion removed: static points grey); moving points by '
                               'Doppler')
        self.c_mode.changed.connect(self._redraw)
        row.addWidget(self.c_mode)
        row.addStretch(1)
        cl.addLayout(row)
        self.view_box = QVBoxLayout()
        cl.addLayout(self.view_box, 1)
        self.legend = label('', muted=True, small=True, wrap=True)
        cl.addWidget(self.legend)
        return w

    def _right(self):
        right = QSplitter(Qt.Orientation.Vertical)
        right.setHandleWidth(2)
        a = QWidget()
        a.setObjectName('panel')
        al = QVBoxLayout(a)
        al.setContentsMargins(8, 6, 8, 6)
        al.addWidget(label('Lidars', bold=True))
        self.t_lid = _table((('Lidar', 'Tag, model (and the FMCW model a ToF lidar is evaluated as)'),
                             ('Points/s', 'Its point rate'), ('Velocity', 'Radial-velocity range and precision'),
                             ('Ego error', 'Mean error of the sensor velocity fitted from one sweep'),
                             ('Moving found', 'Moving points Doppler flags (recall)'),
                             ('Along ray', 'Recall of the moving points whose motion has a component along the ray'),
                             ('Precision', 'Flagged points that move')))
        self.t_lid.itemSelectionChanged.connect(self._lidar_row)
        al.addWidget(self.t_lid)
        al.addWidget(label('Objects of the shown sweep', bold=True))
        self.t_obj = _table((('Object', 'Name and class'), ('Speed m/s', 'Over the ground, m/s'),
                             ('Points', 'Returns on it'), ('Found', 'Share flagged moving'),
                             ('Across', 'Share moving across the ray (Doppler cannot see it move)'),
                             ('Own v_r m/s', 'Mean own radial velocity, m/s')))
        al.addWidget(self.t_obj)
        right.addWidget(a)
        b = QWidget()
        b.setObjectName('panel')
        bl = QVBoxLayout(b)
        bl.setContentsMargins(8, 6, 8, 6)
        bl.addWidget(label('Sun: time of flight against FMCW', bold=True))
        self.t_sun = _table((('Condition', 'Sun and sky (klx approximate)'),
                             ('ToF range', 'Range on a 10 % target, median over the beams near the horizon '
                                           '(worst azimuth) at a constant false-alarm rate'),
                             ('ToF false/s', 'False returns per second with the threshold fixed at the reference'),
                             ('FMCW range', 'The same for a coherent receiver'),
                             ('FMCW false/s', 'False returns per second of the coherent receiver'),
                             ('On the sun', 'Points per frame whose pixel holds the sun\'s disc')))
        bl.addWidget(self.t_sun, 1)
        self.xt = label('', small=True, wrap=True)
        self.xt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bl.addWidget(self.xt)
        self.checks = label('', small=True, wrap=True)
        self.checks.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bl.addWidget(self.checks)
        self.assume = label(FM.ASSUMPTIONS, muted=True, small=True, wrap=True)
        bl.addWidget(self.assume)
        right.addWidget(b)
        right.setSizes([420, 420])
        return right

    def _ensure_view(self):
        if self.view3d is None:
            from ..viewport3d import make_viewport
            self.scene3d = FmcwScene(self.ctx, self)
            self.view3d = make_viewport(self.scene3d)
            self.view3d.cam.az, self.view3d.cam.el = 200.0, 32.0
            self.view_box.addWidget(self.view3d, 1)
            self.view3d.frame_box(np.array([-30.0, -25.0, 0.0]), np.array([45.0, 25.0, 4.0]), 1.0)
        return self.view3d

    def _lidar_chosen(self, *_):
        self.refresh()

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> FM.FmcwSettings:
        return FM.settings_of(self.ctx.store.project)

    def set_option(self, key, value) -> bool:
        return self.set_options({key: value})

    def set_options(self, upd: dict) -> bool:
        """Change settings in one undo step (values clamped by FmcwSettings.from_dict); False when nothing changes."""
        if self._syncing:
            return False
        old = self.settings.to_dict()
        new = FM.FmcwSettings.from_dict(dict(old, **upd)).to_dict()
        if new == old:
            self._sync_fields()
            return False
        key = next(iter(upd))
        shown = new.get(key)
        shown = f'{shown:g}' if isinstance(shown, float) else (os.path.basename(shown) if key == 'recording'
                                                               else shown)
        return self.edit_settings(new, f'FMCW lidar · {FIELD_LABEL.get(key, key)} {shown}')

    def set_scene(self, key) -> bool:
        sc = FM.SCENES.get(key)
        if sc is None:
            return False
        return self.set_options({'scene': key, 'ego_speed_kmh': sc['ego_kmh']})

    def choose_recording(self, folder=None) -> bool:
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, 'A CARLA drive folder with ground truth')
            if not folder:
                return False
        if not FM.recording_lidars(folder):
            self.ctx.msg('That folder holds no nuScenes lidar (nuscenes/v1.0-*/ with a LIDAR_ channel)', 6000)
            return False
        return self.set_options({'recording': folder, 'source': 'recording', 'recording_tag': ''})

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        st = self.settings
        was, self._syncing = self._syncing, True
        try:
            for k, f in self.fields.items():
                f.set_value(float(getattr(st, k)))
            for k, sg in self.segs.items():
                sg.set_value(getattr(st, k))
            self.walls.setChecked(st.walls)
            i = self.counterpart.findData(st.counterpart)
            if i >= 0:
                self.counterpart.setCurrentIndex(i)
            rec = st.source == 'recording'
            self.rec_lbl.setText(st.recording or 'No recording chosen.')
            tags = FM.recording_lidars(st.recording) if st.recording and os.path.isdir(st.recording) else []
            self.rec_tag.clear()
            for t in tags:
                self.rec_tag.addItem(t, t)
            j = self.rec_tag.findData(st.recording_tag)
            self.rec_tag.setCurrentIndex(j if j >= 0 else 0)
            for w in (self.rec_tag, self.fields['max_sweeps']):
                w.setEnabled(rec)
            for w in (self.segs['scene'], self.fields['ego_speed_kmh'], self.fields['yaw_rate_dps'], self.walls):
                w.setEnabled(not rec)
        finally:
            self._syncing = was

    # ------------------------------------------------------------------ running
    def key(self):
        return FM.cache_key(self.ctx.store.project)

    def showEvent(self, e):
        self._ensure_view()
        super().showEvent(e)

    def activate(self):
        self._ensure_view()
        super().activate()

    def engine_for(self, snapshot):
        # a recording brings its own points: only the scripted scene is cast against the body
        return super().engine_for(snapshot) if FM.settings_of(snapshot).source == 'scene' else None

    def running_text(self, snapshot):
        return 'Reading the recording…' if FM.settings_of(snapshot).source == 'recording' else 'Casting the sweeps…'

    def compute(self, snapshot, engine, progress, cancel):
        return FM.run(snapshot, engine, settings=FM.settings_of(snapshot), progress=progress, cancel=cancel)

    def describe(self, res):
        n = sum(len(c.P) for c in res.clouds.values() if c is not None)
        return f'{res.variant}: {len(res.lidars)} lidar(s), {n:,} points shown · {res.seconds:.1f} s'

    # ------------------------------------------------------------------ views
    def shown_tag(self) -> str:
        return self.c_lidar.currentData() or ''

    def shown_cloud(self):
        res = self.result
        if res is None:
            return None
        return res.clouds.get(self.shown_tag())

    def _redraw(self, *_):
        if self.view3d is not None:
            self.scene3d.changed.emit()
        self._legend()

    def _lidar_row(self):
        rows = self.t_lid.selectionModel().selectedRows() if self.t_lid.selectionModel() else []
        if rows and self.result is not None:
            tag = self.result.lidars[rows[0].row()]['tag']
            i = self.c_lidar.findData(tag)
            if i >= 0 and i != self.c_lidar.currentIndex():
                self.c_lidar.setCurrentIndex(i)
                self.refresh()

    def _legend(self):
        cl = self.shown_cloud()
        mode = self.c_mode.value() or 'radial'
        if cl is None:
            self.legend.setText('')
            return
        if mode == 'moving':
            self.legend.setText('Orange: moving by Doppler alone (own velocity along the ray above the threshold); '
                                'grey: static.')
            return
        v = cl.v_r if mode == 'radial' else cl.v_comp
        fin = np.isfinite(v)
        sc = max(float(np.percentile(np.abs(v[fin]), 98)) if fin.any() else 1.0, 1.0)
        self.legend.setText(f'Blue: closing · red: receding · full colour at ±{sc:.1f} m/s · '
                            f'{(~fin).sum():,} returns outside the velocity range (dark). ' + FM.SIGN + '.')

    def show_result(self, res):
        cur = self.shown_tag()
        self.c_lidar.blockSignals(True)
        self.c_lidar.clear()
        for r in (res.lidars if res else []):
            self.c_lidar.addItem(f'{r["tag"]} · {r["name"]}', r['tag'])
        i = self.c_lidar.findData(cur)
        self.c_lidar.setCurrentIndex(i if i >= 0 else 0)
        self.c_lidar.blockSignals(False)
        for t in (self.t_lid, self.t_obj, self.t_sun):
            t.setRowCount(0)
        if res is None:
            self.head.setText('Runs on its own when the page shows: every lidar of the variant sees the scene (or the '
                              'recording), each return gets its radial velocity, and the ego motion and the moving '
                              'points are found from one sweep.')
            self.xt.setText('')
            self.checks.setText('')
            self._redraw()
            return
        if not res.lidars:
            self.head.setText('The variant has no visible lidar: add one (an FMCW model such as Aeva Aeries II, or any '
                              'lidar to compare it with its FMCW counterpart).')
            self._redraw()
            return
        rows = []
        for r in res.lidars:
            sm = r['summary']
            vm = r['velocity_max_mps']
            rows.append([f'{r["tag"]} · {r["name"]}' + ('' if r['fmcw'] else f' (as {r["doppler_name"]})'),
                         _rate(r['doppler_points_per_s']),
                         (f'±{vm:g} m/s' if vm else 'range not stated') + f', σ {r["spec"]["velocity_sigma"] * 100:.1f}'
                                                                          ' cm/s',
                         _num(sm.get('ego_error_mean_mps'), '{:.4f} m/s'), _pct(sm.get('recall'), 1),
                         _pct(sm.get('recall_along_ray'), 1), _pct(sm.get('precision'), 1)])
        _fill(self.t_lid, rows)
        row = res.lidar(self.shown_tag()) or res.lidars[0]
        met = row.get('metrics') or {}
        sm = row['summary']
        src = res.source
        where = (f'{src.get("label", "")} scene at {src.get("ego_speed_kmh", 0):g} km/h' if 'scene' in src else
                 f'recording {src.get("folder", "")} ({src.get("sweeps", 0)} sweeps of {src.get("lidar", "")}; '
                 f'velocities: {src.get("velocities", "")}; labels: {src.get("labels", "")})')
        as_ = '' if row['fmcw'] else f' evaluated as {row["doppler_name"]} at its pose'
        self.head.setText(
            f'{row["tag"]}{as_}, {where}: ego velocity within {_num(sm.get("ego_error_mean_mps"), "{:.4f}")} m/s '
            f'(mean over {sm.get("sweeps", 1)} sweep(s)); {_pct(sm.get("recall"), 1)} of the moving points found by '
            f'Doppler alone ({_pct(sm.get("recall_along_ray"), 1)} of those moving along the ray), precision '
            f'{_pct(sm.get("precision"), 1)}.')
        _fill(self.t_obj, [[f'{o["name"]} ({o["class"]})', f'{o["speed_mps"]:.1f}', o['points'],
                            _pct(o['share_found']), _pct(o['across_ray']),
                            _num(o.get('mean_own_v_r'), '{:+.2f}')] for o in met.get('objects', [])])
        sun_rows = []
        for x in row['sun']:
            t, f = x['tof'], x['fmcw']
            klx = f' ({x["klx_approx"]:g} klx)' if x['klx_approx'] else ''
            sun_rows.append([x['label'] + klx, f'{t["range_m"]:.0f} m ({t["range_min_m"]:.0f})',
                             _rate(t['false_per_s']),
                             f'{f["range_m"]:.0f} m ({f["range_min_m"]:.0f})', _rate(f['false_per_s']),
                             x['sun_points_per_frame']])
        _fill(self.t_sun, sun_rows)
        ct = row['crosstalk']
        ref = row['sun'][0]['tof_reference'] if row['sun'] else {}
        own = 'FMCW' if row['fmcw'] else 'time of flight'
        self.xt.setText(
            f'{row["tag"]} is {own}. ToF datasheet range taken '
            f'{"in 100 klx sunlight" if ref.get("condition") == "noon_ahead" else "in the dark"} '
            f'({ref.get("why", "")}). Cross-talk from {len(ct["interferers"])} other test car(s), '
            f'{ct["in_mutual_view"]} in mutual view: up to {_rate(ct["tof_points_per_s"])} interference points/s for '
            f'a time-of-flight lidar, none for FMCW ({ct["basis"]}).')
        chk = res.checks or {}
        parts = []
        rd = chk.get('radar_doppler') or {}
        if rd.get('n'):
            parts.append(f'CARLA\'s own radar Doppler against this model on the same truth: median |Δv_r| '
                         f'{rd["median_abs_mps"] * 100:.2f} cm/s over {rd["n"]:,} detections, signs agree '
                         f'{_pct(rd.get("sign_agreement"), 1)}')
        dv = chk.get('differenced_velocity') or {}
        if dv.get('n'):
            parts.append(f'boxes differenced against CARLA\'s velocities: median {dv["median_mps"] * 100:.1f} cm/s, '
                         f'95 % {dv["p95_mps"] * 100:.1f} cm/s ({dv["n"]} moving boxes)')
        self.checks.setText(('Cross-checks: ' + '; '.join(parts) + '.') if parts else '')
        self._redraw()

    def write_export(self, res, folder):
        from ...core import provenance as PV
        p = self.ctx.store.project
        paths = PV.stamp_paths(FM.export(res, p, folder), p, folder)
        try:
            bag = FM.write_bag(res, folder)
            if bag:
                paths.append(bag)
        except Exception as ex:                                  # noqa: BLE001 — the files are written already
            self.ctx.msg(f'The ROS 2 bag was not written: {ex}', 6000)
        return paths
