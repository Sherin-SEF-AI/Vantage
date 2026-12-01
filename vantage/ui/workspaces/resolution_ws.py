"""Analysis ▸ Effective resolution: what the pixels are worth on the ground and through the lens (core.resolution).

Left: the settings (the height of the point on an upright surface, the MTF level, defocus on or off, a motion smear
in pixels, the aperture assumed for a lens that states none, and what the findings test against). Centre: the map,
with a picker for what it shows (the density facing the camera as the coverage analysis reports it, along the ground,
on an upright surface, MTF-limited, or what limits each cell), and the findings. Right: every camera at its worst
cell on the edge of the region of interest, the MTF chart of the camera picked there, and every input of that camera
with where it comes from (datasheet or assumed). The study takes a fraction of a second: it runs by itself when the
page shows and after edits (ui.pagebase.PageBase)."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QSplitter, QVBoxLayout, QWidget

from ...core import resolution as RS
from ..gridmap import GridMap
from ..pagebase import PageBase, Section as S, study
from ..theme import THEME
from ..widgets import ROW_H, Note, ScrubSpinBox, Section, SegmentedControl, ToggleSwitch, label
from .common18 import Findings, LineChart, basis_word, fill, fit_rows, table

MAPS = (('facing', 'Facing'), ('along', 'Along'), ('vertical', 'Upright'), ('effective', 'With MTF'),
        ('limits', 'Limits'))
MAP_TITLE = {'facing': 'Density on a target facing the camera (the coverage analysis\'s figure)',
             'along': 'Density along the ground, in the viewing direction',
             'vertical': 'Density on an upright surface turned to the camera',
             'effective': 'MTF-limited density facing the camera',
             'limits': 'What limits each cell against the minimum density'}
# (key, label, decimals, unit, step, tooltip)
FIELDS = (('target_height_m', 'Upright point at', 2, 'm', 0.05,
           'Height above the ground of the point on the upright surface (a shin, a number plate)'),
          ('motion_blur_px', 'Motion smear', 1, 'px', 0.5,
           'A smear during the exposure, in pixels, multiplied into the MTF (0 = none; the Motion and shutter page '
           'works it out from the speed and the exposure)'),
          ('assumed_f_number', 'Assumed f/', 1, '', 0.1,
           'The f-number taken for a lens whose aperture the library does not state (assumed)'),
          ('issue_density', 'Findings against', 1, 'px/cm', 0.5,
           'The density the findings and the pass shares test against (0 = the analysis\'s minimum density)'),
          ('issue_min_pct', 'Finding from', 1, '% of ROI', 0.5, 'A finding needs at least this share of the region'))
FIELD_LABEL = {k: t for k, t, *_ in FIELDS}
FIELD_LABEL.update(defocus='defocus', criterion='MTF level')
CAM_COLS = (('Camera', 'The camera and its lens'), ('At', 'Its worst cell on the edge of the region: range'),
            ('Facing', 'px/cm on a target facing the camera there (the coverage analysis\'s figure)'),
            ('Along', 'px/cm along the ground in the viewing direction'),
            ('Upright', 'px/cm on an upright surface turned to the camera'),
            ('MTF', 'The share of the pixel density the system MTF leaves there'),
            ('Effective', 'px/cm facing the camera with the MTF counted'))
INPUT_COLS = (('Input', 'What the MTF of this camera is worked out from'), ('Value', ''),
              ('Basis', 'datasheet: the maker\'s figure in the library; assumed: a typical value to replace'),
              ('Where from', ''))
TERM_LABEL = {'system': 'System', 'diffraction': 'Diffraction', 'pixel': 'Pixel aperture', 'lens': 'Lens (datasheet)',
              'defocus': 'Defocus', 'motion': 'Motion'}


def limit_classes(res) -> tuple:
    """The class map core.resolution.map_png draws, as an array and its legend [(value, label, colour)]."""
    import numpy as np
    b, thr, roi = res.best, res.threshold, res.roi
    cls = np.full(roi.shape, -1, np.int8)
    cls[roi] = 0
    cls[roi & (b['facing'] > 0)] = 1
    cls[roi & (b['facing'] >= thr)] = 2
    cls[roi & (b['facing'] >= thr) & (b['along'] >= thr)] = 3
    cls[roi & (b['facing'] >= thr) & (b['along'] >= thr) & (b['effective_along'] >= thr)] = 4
    legend = [(k, text, '#%02x%02x%02x' % (c[2], c[1], c[0]))                 # (the PNG's colours, BGR there)
              for k, (text, c) in enumerate(RS._COLOURS)]                      # noqa: SLF001
    return cls, legend


class ResolutionPage(PageBase):
    title = 'Effective resolution'
    subtitle = 'slant, upright, MTF'
    blurb = ('The coverage analysis counts pixels on a target that faces the camera. Here: what the same pixels '
             'resolve along the ground and on an upright surface, and what the lens and the pixel aperture leave of '
             'them. Inputs marked assumed are not a maker\'s figure.')
    # what core.resolution.cache_key reads: the cameras with their modules and lenses, the body, the rig and the
    # housings, the region of interest and the analysis grid's settings (cell, height, minimum density)
    depends = {S.VARIANT, S.VARIANTS, S.LIBRARY, S.VEHICLE, S.RIG, S.ROI, S.ANALYSIS, S.HARDWARE, study('housings')}
    study_id = 'resolution'
    auto_delay_ms = 400
    run_tip = 'Work the effective resolution out again now'
    export_tip = 'JSON (every camera, input and finding), the cameras, cells and MTF curves as CSV, the map as PNG'
    export_caption = 'Export the effective resolution into'
    exported_text = 'Exported the effective resolution to {folder}'
    split_sizes = (300, 520, 560)

    def init_state(self):
        self.fields = {}
        self.cam_uid = ''                    # the camera whose MTF chart and inputs show
        self._bodies = {}                    # variant uid -> (x rear, x front, half width) for the map

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        s = Section('Surface and optics')
        for key, text, dec, unit, step, tip in FIELDS[:3]:
            self._field(s, key, text, dec, unit, step, tip)
        self.sw_defocus = ToggleSwitch()
        self.sw_defocus.setToolTip('Count the defocus of a lens that states a focus range (the focus distance is '
                                   'derived from that range, not a datasheet figure)')
        self.sw_defocus.toggled.connect(lambda on: self.set_option('defocus', bool(on)))
        s.row('Defocus', self.sw_defocus)
        self.seg_level = SegmentedControl([('mtf50', 'MTF50'), ('mtf10', 'MTF10')])
        self.seg_level.setToolTip('The level the MTF-limited density is quoted at: where the system MTF falls to '
                                  '50 % (sharpness) or to 10 % (the limit of resolution)')
        self.seg_level.changed.connect(lambda k: self.set_option('criterion', k))
        s.row('MTF level', self.seg_level)
        lay.addWidget(s)
        s = Section('Findings')
        for key, text, dec, unit, step, tip in FIELDS[3:]:
            self._field(s, key, text, dec, unit, step, tip)
        lay.addWidget(s)
        s = Section('What is assumed')
        s.add(Note(' '.join(RS.ASSUMPTIONS[:2]) + ' The table on the right says for each input of a camera whether '
                   'it is the maker\'s figure or assumed.', muted=True, small=True))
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
        w.setMinimumWidth(380)                   # (the map picker's five choices; narrower, the pane scrolls)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        self.seg_map = SegmentedControl(list(MAPS), 'along')
        self.seg_map.setToolTip('What the map shows: each is the best camera\'s figure per cell')
        self.seg_map.changed.connect(self._map_chosen)
        cl.addWidget(self.seg_map)
        self.map = GridMap('Runs by itself when the page shows')
        cl.addWidget(self.map, 1)
        cl.addWidget(label('Findings', bold=True))
        self.findings = Findings('No finding: where the pixel count passes, the slant and the MTF pass too.')
        cl.addWidget(self.findings)
        return w

    def _right(self):
        right = QSplitter(Qt.Orientation.Vertical)
        right.setHandleWidth(2)
        a = QWidget()
        a.setObjectName('panel')
        al = QVBoxLayout(a)
        al.setContentsMargins(8, 6, 8, 6)
        al.addWidget(label('Each camera at its worst cell on the region\'s edge', bold=True))
        self.t_cams = table(CAM_COLS, select=True, widths={0: 110})
        self.t_cams.itemSelectionChanged.connect(self._cam_picked)
        self.t_cams.setMinimumSize(430, ROW_H * 5)
        al.addWidget(self.t_cams, 1)
        self.cam_note = Note('', muted=True, small=True)
        al.addWidget(self.cam_note)
        right.addWidget(a)
        b = QWidget()
        b.setObjectName('panel')
        bl = QVBoxLayout(b)
        bl.setContentsMargins(8, 6, 8, 6)
        self.mtf = LineChart('System MTF')
        bl.addWidget(self.mtf, 1)
        bl.addWidget(label('Inputs of this camera', bold=True))
        self.t_inputs = table(INPUT_COLS, stretch=3)
        bl.addWidget(self.t_inputs)
        right.addWidget(b)
        right.setSizes([260, 520])
        return right

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> RS.ResolutionSettings:
        return RS.settings_of(self.ctx.store.project)

    def set_option(self, key, value) -> bool:
        """One setting of the study, as one undo step on its own section (the coverage analysis does not run)."""
        if self._syncing:
            return False
        old = self.settings.to_dict()
        new = RS.ResolutionSettings.from_dict(dict(old, **{key: value})).to_dict()
        if new == old:
            self._sync_fields()
            return False
        shown = new[key]
        shown = f'{shown:g}' if isinstance(shown, float) else ('on' if shown is True else 'off' if shown is False
                                                             else str(shown).upper())
        return self.edit_settings(new, f'Effective resolution · {FIELD_LABEL.get(key, key)} {shown}')

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        st = self.settings
        was, self._syncing = self._syncing, True
        try:
            for k, f in self.fields.items():
                f.set_value(float(getattr(st, k)))
            self.sw_defocus.setChecked(bool(st.defocus))
            self.seg_level.set_value(st.criterion)
        finally:
            self._syncing = was

    # ------------------------------------------------------------------ running
    def key(self):
        return RS.cache_key(self.ctx.store.project)

    def running_text(self, snapshot):
        return 'Working out each camera\'s pixels on the ground…'

    def compute(self, snapshot, engine, progress, cancel):
        res = RS.run(snapshot, engine, settings=RS.settings_of(snapshot), progress=progress, cancel=cancel)
        vg = engine.vehicle_geom(snapshot, snapshot.variant) if res is not None and engine is not None else None
        if vg is not None:                       # the car's box on the map (no vehicle model: the map has none)
            lo, hi = vg.bbox
            self._bodies[res.variant_uid] = (float(lo[0]), float(hi[0]), float(max(abs(lo[1]), abs(hi[1]))))
        return res

    def describe(self, res):
        m = res.metrics
        if not res.cams:
            return f'{res.variant}: no visible camera'
        return (f'{res.variant}: {m["facing_ok_pct"]:.0f} % of the ROI passes {m["threshold_px_cm"]:g} px/cm facing '
                f'the camera, {m["along_ok_pct"]:.0f} % along the ground, {m["effective_ok_pct"]:.0f} % with the MTF '
                f'· {res.seconds:.2f} s')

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
        self._show_map(res)
        if res is None:
            self.head.setText('Runs by itself when the page shows: every visible camera of the active variant over '
                              'the region of interest.')
            fill(self.t_cams, [])
            fill(self.t_inputs, [])
            self.cam_note.setText('')
            self.mtf.set_data([], empty='No result yet')
            self.findings.set([], none_text='')
            return
        self.head.setText(RS.summary(res)['text'])
        rows, tips = [], {}
        for i, c in enumerate(res.cams):
            e = c.get('roi_edge')
            if e is None:
                rows.append([f'{c["tag"]} · {c["lens"]}', 'sees none of the region\'s edge', None, None, None, None,
                             None])
                continue
            rows.append([f'{c["tag"]} · {c["lens"]}', f'{e["range_m"]:.1f} m', f'{e["facing"]:.2f}',
                         f'{e["along"]:.2f}', f'{e["vertical"]:.2f}', f'{e["mtf_factor"] * 100:.0f} %',
                         f'{e["effective"]:.2f}'])
            tips[(i, 1)] = (f'x {e["x"]:.2f} m, y {e["y"]:.2f} m, the ground seen at {e["ground_angle_deg"]:.1f}° · '
                            f'{e["scope"]}')
        was, self._syncing = self._syncing, True             # (filling the table is not the user picking a row)
        try:
            fill(self.t_cams, rows, right=(1, 2, 3, 4, 5, 6), tips=tips)
            uids = [c['uid'] for c in res.cams]
            if self.cam_uid not in uids:
                self.cam_uid = uids[0] if uids else ''
            if self.cam_uid:
                self.t_cams.selectRow(uids.index(self.cam_uid))
        finally:
            self._syncing = was
        self.cam_note.setText(f'px/cm, against {res.threshold:g} px/cm. Pick a camera for its MTF and inputs.'
                              if res.cams else 'No visible camera on this variant.')
        self.findings.set(res.findings + [{'severity': '', 'message': n} for n in res.notes])
        self._show_camera(res)

    def _show_map(self, res):
        if res is None or not res.cams:
            self.map.clear('No visible camera on this variant' if res is not None else None)
            return
        mode = self.seg_map.value() or 'along'
        body = self._bodies.get(res.variant_uid)
        if mode == 'limits':
            cls, legend = limit_classes(res)
            self.map.set_classes(cls, res.grid, legend, MAP_TITLE[mode], body=body)
            return
        a = res.best[mode]
        self.map.set_values(a, res.grid, valid=res.roi & (a > 0), region=res.roi, unit='px/cm',
                            title=MAP_TITLE[mode], log=True, mark=res.threshold,
                            mark_text=f'minimum {res.threshold:g} px/cm', body=body,
                            note='grey: region of interest no camera gives a figure for')

    def _show_camera(self, res):
        c = next((x for x in res.cams if x['uid'] == self.cam_uid), None) if res is not None else None
        if c is None:
            self.mtf.set_data([], empty='No camera picked')
            fill(self.t_inputs, [])
            return
        cv = res.curves.get(c['uid']) or {}
        nu = cv.get('nu_cy_mm')
        series = []
        if nu is not None:
            for i, k in enumerate(k for k in ('diffraction', 'pixel', 'lens', 'defocus', 'motion') if k in cv):
                series.append((TERM_LABEL[k], nu, cv[k], THEME.cam(i + 1), 1.2, True))
            series.append((TERM_LABEL['system'], nu, cv['system'], 'ink', 2.2, False))
        ce = c['centre']
        self.mtf.set_data(series, x_unit='cycles/mm on the sensor', y_unit='MTF', y_top=1.0,
                          vlines=[(c['nyquist_cy_mm'], 'Nyquist'), (ce['mtf50_cy_mm'], 'MTF50'),
                                  (ce['mtf10_cy_mm'], 'MTF10')],
                          subtitle=f'{c["tag"]} · in focus · MTF50 at {ce["mtf50_of_nyquist"] * 100:.0f} % of '
                                   'Nyquist')
        rows, tips = [], {}
        i = c['inputs']
        fo = i['focus']
        items = (('Pixel pitch', f'{i["pixel_um"]["value"]:g} µm', i['pixel_um']['status']),
                 ('Aperture', f'f/{i["f_number"]["value"]:g}', i['f_number']['status']),
                 ('Wavelength', f'{i["wavelength_um"]["value"]:g} µm', i['wavelength_um']['status']),
                 ('Fill factor', f'{i["fill_factor"]["value"]:g}', i['fill_factor']['status']),
                 ('Focus distance', '—' if fo['distance_m'] is None else f'{fo["distance_m"]:g} m', fo['status']),
                 ('Motion smear', f'{i["motion_blur_px"]["value"]:g} px', i['motion_blur_px']['status']),
                 ('Lens MTF at Nyquist', '—' if i['lens_mtf_at_nyquist']['value'] is None
                  else f'{i["lens_mtf_at_nyquist"]["value"]:g}', i['lens_mtf_at_nyquist']['status']))
        for k, (name, value, status) in enumerate(items):
            rows.append([name, value, basis_word(status), status])
            tips[(k, 3)] = str(status)
        fill(self.t_inputs, rows, right=(1,), tips=tips)
        for r in range(self.t_inputs.rowCount()):            # an assumed input stands out: it is the one to replace
            it = self.t_inputs.item(r, 2)
            if it.text() == 'assumed':
                f = it.font()
                f.setBold(True)
                it.setFont(f)
        fit_rows(self.t_inputs)

    def input_rows(self) -> list:
        """The inputs table as texts (for tests and the assistant's look at the page)."""
        t = self.t_inputs
        return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(RS.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)
