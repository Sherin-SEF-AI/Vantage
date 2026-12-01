"""Analysis ▸ 360 camera mast: the consumer 360 camera and its mast as parts of the rig, and how high to put it
(core.mast360, core.mast_bracket).

Left: where the mast goes (its axis, the mount surface, the height of the lens centres above it, lens A's heading)
with Place / Move and Take off (one undo step each: the unit's two cameras, the mast and the camera body; no other
camera changes), the proxy camera's pixels per degree, the study's settings (the heights, the clearance limit, the
tube) and the printable parts' figures. Centre: the recommendation with its reasons and the hidden ground round the
mast, one map per height side by side. Right: the heights side by side, the view limit per direction at the height
picked, the rig cameras at that height, the findings and the printable parts. The study takes a few seconds: it runs
from its Run button (ui.pagebase.PageBase)."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QLineEdit, QSplitter, QVBoxLayout, QWidget

from ...core import mast360 as MS
from ..gridmap import GridMap
from ..pagebase import PageBase, Section as S, study
from ..widgets import ROW_H, Note, ScrubSpinBox, Section, SegmentedControl, ToggleSwitch, button, label
from .common18 import Findings, fill, fit_rows, table

# placement of the unit: (key, label, decimals, unit, step, tooltip)
PLACE = (('x', 'Mast at x', 3, 'm', 0.01, 'The mast\'s axis, metres forward of the rear axle'),
         ('y', 'Mast at y', 3, 'm', 0.01, 'The mast\'s axis, metres to the left'),
         ('base_z', 'Mount surface z', 3, 'm', 0.01, 'Where the mast is clamped (the rig frame\'s top), metres '
                                                     'above the ground'),
         ('h', 'Lens height h', 3, 'm', 0.01, 'The lens centres above the mount surface'),
         ('yaw', 'Lens A faces', 1, '°', 5.0, 'Lens A\'s heading (0 ahead, 90 to the left); lens B faces the other '
                                              'way'),
         ('sep', 'Lens separation', 3, 'm', 0.005, 'Between the two lens centres (assumed 0.03 m for the proxy)'),
         ('od', 'Tube outer Ø', 1, 'mm', 1.0, 'The mast tube\'s outer diameter'),
         ('above', 'Body above lens', 3, 'm', 0.005, 'How far the camera body reaches above the lens centres '
                                                     '(assumed 0.025 m for the proxy)'))
# study settings: (key, label, decimals, unit, step, tooltip)
FIELDS = (('clearance_m', 'Clearance limit', 2, 'm', 0.05, 'The highest the camera may reach above the ground (a '
                                                           'basement car park, a garage door)'),
          ('clearance_margin_m', 'Kept under it', 3, 'm', 0.005, 'Margin under the limit the recommendation keeps '
                                                                   '(ride height with load, the mast\'s sway)'),
          ('min_mode_hz', 'Least mode', 0, 'Hz', 5.0, 'The mast\'s first bending mode must stay above this '
                                                             '(assumed: road and body vibration is strongest below)'),
          ('tube_wall_mm', 'Tube wall', 1, 'mm', 0.5, 'The mast tube\'s wall thickness'),
          ('tube_modulus_gpa', 'Tube modulus', 1, 'GPa', 1.0, 'Young\'s modulus of the tube (6061-T6: 68.9 GPa)'),
          ('tube_density_kg_m3', 'Tube density', 0, 'kg/m³', 50.0, 'Density of the tube (6061-T6: 2700 kg/m³)'),
          ('camera_mass_kg', 'Camera mass', 3, 'kg', 0.01, 'The 360 camera with its mount (assumed 0.18 kg for the '
                                                           'proxy)'),
          ('gnss_mask_deg', 'GNSS mask', 0, '°', 1.0, 'Elevation mask for the GNSS antennas\' sky'))
PART_FIELDS = (('frame_od_mm', 'Frame member Ø', 1, 'mm', 1.0, 'The rig frame member the base clamps to: its outer '
                                                              'diameter (side, for a square tube); 0 = not known, no '
                                                              'base clamp'),
               ('frame_axis_deg', 'Frame runs at', 0, '°', 15.0, 'The frame member\'s direction (0 along the car, 90 '
                                                                 'across)'),
               ('part_wall_mm', 'Part wall', 1, 'mm', 0.5, 'Wall of the printed parts'),
               ('socket_depth_mm', 'Socket depth', 0, 'mm', 5.0, 'How far the mast goes into the base socket'))
FIELD_LABEL = {k: t for k, t, *_ in FIELDS + PART_FIELDS}
FIELD_LABEL.update(heights_m='heights', clearance_matters='clearance matters', include_current='current height',
                   frame_shape='frame shape', clamp_bolt='clamp bolt')
HEIGHT_COLS = (('h m', 'Lens centres above the mount surface, m'),
               ('Top m', 'The camera\'s top above the ground, m'),
               ('Clear m', 'Against the clearance limit: the room left under it, m'),
               ('Hidden m²', 'Ground neither lens sees round the mast, m²'),
               ('Out to m', 'The farthest ground distance of the view limit, m'),
               ('Mode Hz', 'The mast\'s first bending mode, Hz'), ('1 g mm', 'The top\'s deflection under 1 g, mm'),
               ('Seen by', 'Rig cameras that see the mast or the camera body'))
AZ_COLS = (('Direction', 'About the mast: 0 ahead, 90 to the left'), ('Elevation', 'The lowest elevation either lens '
                                                                                  'sees there, °'),
           ('Ground', 'Where that ray meets the ground, m from the mast'), ('Stopped by', 'What blocks the next '
                                                                                        'step down'))
CAM_COLS = (('Camera', ''), ('In field', 'Points on the mast and body inside its lens field'),
            ('Seen', 'Of those, the points it sees (nothing in front)'), ('Image', 'Share of its image they take'))
MAX_MAPS = 6


class Mast360Page(PageBase):
    title = '360 camera mast'
    subtitle = 'height, hidden ground, parts'
    blurb = ('A consumer 360 camera on a mast as part of the rig: its two lenses as cameras, the mast and the camera '
             'body as rig parts that block. For each height: the camera\'s top against the clearance, the ground '
             'its body hides, the rig cameras that see the mast, how stiff the mast is. The camera is a proxy: its '
             'figures are assumed.')
    depends = {S.VARIANT, S.VARIANTS, S.LIBRARY, S.VEHICLE, S.RIG, S.HARDWARE, study('housings'), study('gnss')}
    study_id = 'mast360'
    auto = False
    run_tip = 'Study every height (a few seconds)'
    export_tip = 'JSON (every figure with how it was found), the per-direction limits as CSV, the maps as PNG, and ' \
                 'the printable parts as STL with their notes'
    export_caption = 'Export the 360 mast study into'
    exported_text = 'Exported the 360 mast study to {folder}'
    split_sizes = (320, 560, 560)

    def init_state(self):
        self.fields, self.place = {}, {}
        self.h_shown = None
        self.maps = []

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        s = Section('The 360 camera on its mast')
        self.unit_note = Note('', muted=True, small=True)
        s.add(self.unit_note)
        for key, text, dec, unit, step, tip in PLACE:
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=110)
            f.setToolTip(tip)
            self.place[key] = f
            s.row(text, f, tip=tip)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        self.b_place = button('Place on the car', 'primary', 'place',
                              'Put the 360 camera and its mast here, or move them: one undo step; no other camera '
                              'changes')
        self.b_place.clicked.connect(self.place_unit)
        self.b_remove = button('Take off', None, 'trash', 'Take the 360 camera and its mast off (one undo step)')
        self.b_remove.clicked.connect(self.remove_unit)
        rl.addWidget(self.b_place)
        rl.addWidget(self.b_remove)
        rl.addStretch(1)
        s.add(row)
        self.f_ppd = ScrubSpinBox('', 'plain', 1, 'px/°', step=0.5, width=110)
        self.f_ppd.setToolTip('The proxy lens\'s pixels per degree (16 ≈ a 5.7K panorama); changes the library\'s '
                              'proxy lens for this project')
        self.f_ppd.committed.connect(self.set_px_per_deg)
        s.row('Proxy px/deg', self.f_ppd)
        lay.addWidget(s)
        s = Section('Heights and clearance')
        self.e_heights = QLineEdit()
        self.e_heights.setToolTip('Mast heights to study, metres, comma-separated (the current height and the '
                                  'recommended one are added)')
        self.e_heights.editingFinished.connect(lambda: self.set_option('heights_m', self.e_heights.text()))
        s.row('Heights', self.e_heights)
        self.sw_current = ToggleSwitch()
        self.sw_current.setToolTip('Also study the unit\'s own height')
        self.sw_current.toggled.connect(lambda on: self.set_option('include_current', bool(on)))
        s.row('With the current', self.sw_current)
        self.sw_clear = ToggleSwitch()
        self.sw_clear.setToolTip('Off: the recommendation ignores the clearance limit (still reported)')
        self.sw_clear.toggled.connect(lambda on: self.set_option('clearance_matters', bool(on)))
        s.row('Clearance matters', self.sw_clear)
        for spec in FIELDS[:3]:
            self._field(s, *spec)
        lay.addWidget(s)
        s = Section('Tube, camera and GNSS')
        for spec in FIELDS[3:]:
            self._field(s, *spec)
        lay.addWidget(s)
        s = Section('Printable parts')
        for spec in PART_FIELDS:
            self._field(s, *spec)
        self.seg_shape = SegmentedControl([('round', 'Round'), ('square', 'Square')])
        self.seg_shape.changed.connect(lambda k: self.set_option('frame_shape', k))
        s.row('Frame member', self.seg_shape)
        self.seg_bolt = SegmentedControl([(b, b) for b in MS.CLAMP_BOLTS])
        self.seg_bolt.changed.connect(lambda k: self.set_option('clamp_bolt', k))
        s.row('Clamp bolts', self.seg_bolt)
        lay.addWidget(s)
        s = Section('What is assumed')
        s.add(Note(' '.join(MS.ASSUMPTIONS), muted=True, small=True))
        lay.addWidget(s)

    def _field(self, sec, key, text, dec, unit, step, tip):
        f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=110)
        f.setToolTip(tip)
        f.committed.connect(lambda v, k=key: self.set_option(k, v))
        self.fields[key] = f
        sec.row(text, f, tip=tip)

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(420)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        self.reasons = Note('', muted=True, small=True)
        cl.addWidget(self.reasons)
        grid = QWidget()
        self.map_grid = QGridLayout(grid)
        self.map_grid.setContentsMargins(0, 0, 0, 0)
        self.map_grid.setSpacing(6)
        for i in range(MAX_MAPS):
            m = GridMap('Run to see the ground the 360 camera cannot see')
            m.setMinimumSize(200, 240)
            m.setVisible(i == 0)
            self.maps.append(m)
            self.map_grid.addWidget(m, i // 3, i % 3)
        cl.addWidget(grid, 1)
        return w

    def _right(self):
        right = QSplitter(Qt.Orientation.Vertical)
        right.setHandleWidth(2)
        a = QWidget()
        a.setObjectName('panel')
        al = QVBoxLayout(a)
        al.setContentsMargins(8, 6, 8, 6)
        al.addWidget(label('Each height', bold=True))
        self.t_heights = table(HEIGHT_COLS, stretch=7, select=True)
        self.t_heights.itemSelectionChanged.connect(self._height_picked)
        self.t_heights.setMinimumSize(430, ROW_H * 5)
        al.addWidget(self.t_heights, 1)
        right.addWidget(a)
        b = QWidget()
        b.setObjectName('panel')
        bl = QVBoxLayout(b)
        bl.setContentsMargins(8, 6, 8, 6)
        self.az_title = label('The view down, per direction', bold=True)
        bl.addWidget(self.az_title)
        self.t_az = table(AZ_COLS, stretch=3)
        bl.addWidget(self.t_az)
        bl.addWidget(label('Rig cameras', bold=True))
        self.t_cams = table(CAM_COLS, stretch=0)
        bl.addWidget(self.t_cams)
        bl.addWidget(label('Findings', bold=True))
        self.findings = Findings('No finding: the camera stays under the limit, no rig camera sees the mast.')
        bl.addWidget(self.findings)
        bl.addWidget(label('Printable parts', bold=True))
        self.parts_note = Note('', muted=True, small=True)
        bl.addWidget(self.parts_note)
        right.addWidget(b)
        right.setSizes([220, 560])
        return right

    # ------------------------------------------------------------------ settings and the unit
    @property
    def settings(self) -> MS.Mast360Settings:
        return MS.settings_of(self.ctx.store.project)

    def set_option(self, key, value) -> bool:
        """One setting of the study, as one undo step on its own section."""
        if self._syncing:
            return False
        old = self.settings.to_dict()
        new = MS.Mast360Settings.from_dict(dict(old, **{key: value})).to_dict()
        if new == old:
            self._sync_fields()
            return False
        shown = new[key]
        shown = (', '.join(f'{h:g}' for h in shown) if isinstance(shown, list) else f'{shown:g}'
                 if isinstance(shown, float) else ('on' if shown is True else 'off' if shown is False else str(shown)))
        return self.edit_settings(new, f'360 mast · {FIELD_LABEL.get(key, key)} {shown}')

    def placement(self) -> dict:
        return {k: float(f.value()) for k, f in self.place.items()}

    def place_unit(self, values: dict | None = None) -> bool:
        """Put the unit at the placement fields (or values), or move it: one undo step on the variant, the rig
        parts and the library (the proxy entries). Only the unit's cameras and parts change."""
        d = dict(self.placement(), **(values or {}))
        store = self.ctx.store
        had = MS.find_unit(store.project) is not None
        try:                                     # check first: a refused height leaves no undo step behind
            MS.add_360_mast(store.project.snapshot(), None, d['x'], d['y'], d['base_z'], d['h'], yaw=d['yaw'],
                            sep_m=d['sep'], tube_od_mm=d['od'], body_above_m=d['above'])
        except ValueError as e:
            self.unit_note.setText(str(e))
            return False

        def fn(p):
            MS.add_360_mast(p, None, d['x'], d['y'], d['base_z'], d['h'], yaw=d['yaw'], sep_m=d['sep'],
                            tube_od_mm=d['od'], body_above_m=d['above'])
        store.edit(['variant', 'rig', 'library'], fn,
                   f'{"Moved" if had else "Placed"} the 360 camera and its mast (h {d["h"]:g} m)')
        return True

    def remove_unit(self) -> bool:
        store = self.ctx.store
        if MS.find_unit(store.project) is None:
            return False
        store.edit(['variant', 'rig'], lambda p: MS.remove_360_mast(p), 'Took the 360 camera and its mast off')
        return True

    def set_px_per_deg(self, v) -> bool:
        if self._syncing:
            return False
        store = self.ctx.store
        cur = MS.px_per_deg_of(store.project)
        if cur is not None and abs(cur - float(v)) < 1e-6:
            return False
        store.edit(['library'], lambda p: MS.set_px_per_deg(p, float(v)), f'360 proxy lens · {float(v):g} px/deg')
        return True

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        st = self.settings
        p = self.ctx.store.project
        was, self._syncing = self._syncing, True
        try:
            for k, f in self.fields.items():
                f.set_value(float(getattr(st, k)))
            self.e_heights.setText(', '.join(f'{h:g}' for h in st.heights_m))
            self.sw_current.setChecked(bool(st.include_current))
            self.sw_clear.setChecked(bool(st.clearance_matters))
            self.seg_shape.set_value(st.frame_shape)
            self.seg_bolt.set_value(st.clamp_bolt)
            u = MS.find_unit(p)
            x, y, z = MS.default_place(p)
            vals = ({'x': u.x, 'y': u.y, 'base_z': u.base_z if u.base_z is not None else z,
                     'h': u.h if u.h is not None else MS.DEFAULT_H_M, 'yaw': u.yaw, 'sep': u.sep,
                     'od': u.tube_od_mm or MS.DEFAULT_TUBE_OD_MM,
                     'above': u.body_above if u.body_above is not None else MS.DEFAULT_BODY_ABOVE_M}
                    if u is not None else
                    {'x': x, 'y': y, 'base_z': z, 'h': MS.DEFAULT_H_M, 'yaw': 0.0, 'sep': MS.DEFAULT_SEP_M,
                     'od': MS.DEFAULT_TUBE_OD_MM, 'above': MS.DEFAULT_BODY_ABOVE_M})
            for k, f in self.place.items():
                f.set_value(float(vals[k]))
            ppd = MS.px_per_deg_of(p)
            self.f_ppd.set_value(float(ppd if ppd is not None else 16.0))
            self.b_place.setText('Move' if u is not None else 'Place on the car')
            self.b_remove.setEnabled(u is not None)
            self.unit_note.setText(
                f'On the car: {u.a.tag} and {u.b.tag} at lens z {u.lens_z:.3f} m, top {u.top_z:.3f} m.'
                if u is not None else 'Not on the car yet: the study puts it over the rig centre. Place it to add '
                                      'its two cameras, the mast and the camera body.')
        finally:
            self._syncing = was

    # ------------------------------------------------------------------ running
    def key(self):
        return MS.cache_key(self.ctx.store.project)

    def engine_for(self, snapshot):
        return None                              # the study keeps an engine of its own

    def running_text(self, snapshot):
        return 'Putting the 360 camera at each height and tracing its view…'

    def compute(self, snapshot, engine, progress, cancel):
        res = MS.run(snapshot, None, settings=MS.settings_of(snapshot), progress=progress, cancel=cancel)
        if res is None and not cancel():         # not cancelled: say why (the page said "Cancelled")
            mesh = getattr(snapshot.vehicle, 'mesh', None)
            if mesh is None or mesh.n_tris == 0:
                raise ValueError('Nothing to study: the project has no vehicle body.')
            raise ValueError('No height leaves room for the mast under the camera body: set taller heights, or less '
                             'body above the lenses.')
        return res

    def describe(self, res):
        rec = res.recommendation
        txt = f'recommended h {rec["h_m"]:g} m' if rec.get('h_m') is not None else 'no height works'
        return f'{res.variant}: {len(res.heights)} heights, {txt} · {res.seconds:.1f} s'

    def on_project_replaced(self):
        self.h_shown = None

    # ------------------------------------------------------------------ views
    def _height_picked(self):
        res = self.result
        r = self.t_heights.currentRow()
        if res is None or self._syncing or not 0 <= r < len(res.heights):
            return
        self.h_shown = res.heights[r]['h_m']
        self._show_height(res)

    def show_result(self, res):
        for i, m in enumerate(self.maps):
            m.setVisible(i == 0 or (res is not None and i < len(res.heights)))
        if res is None:
            self.head.setText('Run studies the 360 camera at each height: what its body hides, what it costs in '
                              'clearance and stiffness.')
            self.reasons.setText('')
            for m in self.maps:
                m.clear()
            fill(self.t_heights, [])
            fill(self.t_az, [])
            fill(self.t_cams, [])
            self.findings.set([], none_text='')
            self.parts_note.setText('')
            return
        self.head.setText(MS.summary(res)['text'])
        self.reasons.setText('\n'.join(res.recommendation.get('reasons') or []))
        mx, my, k = res.placement['x_m'], res.placement['y_m'], 0.08
        mast = [([(mx - k, my - k), (mx + k, my - k), (mx + k, my + k), (mx - k, my + k)], '')]
        for i, r in enumerate(res.heights[:MAX_MAPS]):
            self.maps[i].set_classes(res.maps[f'{r["h_m"]:g}'].astype('int8'), res.grid,
                                     [(1, 'hidden from both lenses', '#e05050'), (0, 'seen', '#f4f4f2')],
                                     f'h {r["h_m"]:g} m · {r["hidden_area_m2"]:.1f} m² hidden', boxes=mast,
                                     body=res.body_box, note=f'out to {MS.dist_text(r["out_to_m"])} · the mast: the square')
        rows = []
        for r in res.heights:
            c = r['clearance']
            rows.append([f'{r["h_m"]:g}', f'{r["top_z_m"]:.3f}', 'over' if c['over'] else f'{c["spare_m"]:+.3f}',
                         f'{r["hidden_area_m2"]:.1f}', '—' if r["out_to_m"] is None else f'{r["out_to_m"]:.2f}',
                         f'{r["bending"]["first_mode_hz"]:.0f}', f'{r["bending"]["deflection_1g_mm"]:.2f}',
                         ', '.join(r['rig_cameras_seeing']) or 'none'])
        rec = res.recommendation.get('h_m')
        hs = [r['h_m'] for r in res.heights]
        if self.h_shown not in hs:
            self.h_shown = rec if rec in hs else hs[0]
        was, self._syncing = self._syncing, True
        try:
            fill(self.t_heights, rows, right=(0, 1, 2, 3, 4, 5, 6))
            self.t_heights.selectRow(hs.index(self.h_shown))
        finally:
            self._syncing = was
        self.findings.set(res.findings + [{'severity': '', 'message': n} for n in res.notes])
        self._show_height(res)
        self._show_parts(res)

    def _show_height(self, res):
        r = res.at(self.h_shown) if res is not None else None
        if r is None:
            fill(self.t_az, [])
            fill(self.t_cams, [])
            return
        self.az_title.setText(f'The view down at h {r["h_m"]:g} m, per direction')
        rows, tips = [], {}
        for i, p in enumerate(r['principal'].values()):
            rows.append([f'{p["word"]} ({p["az_deg"]:g}°)', f'{p["el_deg"]:.1f}°',
                         '—' if p['ground_m'] is None else f'{p["ground_m"]:.2f} m', p['blocker']])
            tips[(i, 3)] = f'{p["blocker"]} (seen from lens {p["lens"]})' if p.get('lens') else p['blocker']
        fill(self.t_az, rows, right=(1, 2), tips=tips)
        fit_rows(self.t_az, 9)
        fill(self.t_cams, [[f'{c["tag"]} · {c["lens"]}', c['in_field_points'], c['visible_points'],
                            f'{100 * c["image_share"]:.2f} %'] for c in r['rig_cameras']], right=(1, 2, 3))
        fit_rows(self.t_cams, 8)

    def _show_parts(self, res):
        from ...core import mast_bracket as MB
        spec = MB.spec_of(res, self.settings)
        lines = [f'Top adapter: {spec.tube_od_mm:g} mm tube, 1/4"-20, keyed to lens A ({spec.yaw_deg:g}°).']
        lines.append(f'Base clamp: on a {spec.frame_shape} {spec.frame_od_mm:g} mm frame member, {spec.bolt} bolts.'
                     if spec.frame_od_mm > 0 else 'Base clamp: give the frame member\'s size to make it (Vantage '
                                                  'does not know the rig frame\'s tube).')
        if spec.tube_length_m is not None:
            lines.append(f'Mast tube {spec.tube_length_m * 1000:.0f} mm from the mount surface to the body at h '
                         f'{spec.h_m:g} m. Export writes the STLs.')
        self.parts_note.setText(' '.join(lines))

    def height_rows(self) -> list:
        t = self.t_heights
        return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]

    def write_export(self, res, folder):
        from ...core import provenance as PV
        p = self.ctx.store.project
        return PV.stamp_paths(MS.export(res, p, folder), p, folder)
