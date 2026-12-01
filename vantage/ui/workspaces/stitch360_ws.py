"""Analysis ▸ 360 video stitch: what a rig of wide cameras gives an equirectangular panorama (core.stitch360).

Left: the settings (which cameras are stitched, the panorama's width and centre, where the stitcher sets its seams and
the nearer distance to compare with, the parallax table's distances, the standing object, the off-axis angles of the
sampling, whether the body, rig parts and housings block, the sphere's sampling and the sky limit asked for). Centre:
the panorama map (how many cameras see each direction, or the best camera's pixels per degree against the
panorama's), the summary and the findings. Right: every camera (field of view, sampling, horizon, up and down) and
every seam (overlap, baseline across the line of sight, the error at the join by distance, where a standing object
is seen whole). The study takes about a second: it runs by itself when the page shows and after edits.

The centre's second tab, "Stitched preview" (ui.stitchview), stitches camera images into the panorama (or a view of
the 3D bowl, or the bird's-eye view) with the live stitcher's tables: the synthetic parking scene, the installation
check's captures or the live streams. It builds only while it shows; the study's figures do not depend on it."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QImage, QPainter, QPen
from PyQt6.QtWidgets import QCheckBox, QLineEdit, QSplitter, QTabWidget, QVBoxLayout, QWidget

from ...core import stitch360 as SC
from ..pagebase import PageBase, Section as S, study
from ..stitchview import StitchViewWidget
from ..stitchview_sources import live_feed
from ..theme import THEME, mono
from ..widgets import ROW_H, Note, ScrubSpinBox, Section, SegmentedControl, ToggleSwitch, label
from .common18 import Findings, fill, table

MAPS = (('coverage', 'Cameras'), ('ppd', 'px/deg'))
# (key, label, decimals, unit, step, tooltip)
FIELDS = (('pano_width_px', 'Panorama width', 0, 'px', 160,
           'The equirectangular panorama\'s width (its height is half): width / 360 is its pixels per degree'),
          ('centre_x', 'Centre x', 3, 'm', 0.01, 'The panorama centre, forward of the rear axle'),
          ('centre_y', 'Centre y', 3, 'm', 0.01, 'The panorama centre, to the left'),
          ('centre_z', 'Centre z', 3, 'm', 0.01, 'The panorama centre, above the ground'),
          ('stitch_m', 'Seams set at', 1, 'm', 0.5,
           'The distance the stitcher sets its seams for (0 = far, at infinity: the usual setting)'),
          ('near_stitch_m', 'Compare with', 1, 'm', 0.5, 'The same seam figures with the seams set this near'),
          ('object_height_m', 'Object height', 2, 'm', 0.05, 'The standing object near a seam (1.7 m: a person)'),
          ('object_width_m', 'Object width', 2, 'm', 0.05, 'Its width (0.5 m: a person)'),
          ('sphere_samples', 'Sphere samples', 0, '', 10000,
           'Directions over the sphere for the shares seen by one and by two cameras (equal-area)'),
          ('sky_min_deg', 'Sky limit at least', 1, '°', 1.0,
           'A finding when what the cameras see upwards stops under this elevation at some azimuth'))
FIELD_LABEL = {k: t for k, t, *_ in FIELDS}
FIELD_LABEL.update(blocking='blocking', centre_auto='centre', cameras='cameras', distances_m='distances',
                   angles_deg='angles')
CAM_COLS = (('Camera', 'The camera and its lens'),
            ('Half FOV', 'Half field of view across / up / to the corner, from the lens model'),
            ('px/deg', 'Radial / tangential sampling at the off-axis angles set on the left'),
            ('Horizon', 'Degrees of the horizon it sees (with blocking)'),
            ('Up / down', 'At its own centre column: the highest and lowest elevation it sees (with blocking)'),
            ('Under at', 'The off-axis angles at which it samples fewer px/deg than the panorama'))
SEAM_COLS = (('Seam', 'The two cameras next to each other round the car'),
             ('Azimuth', 'The middle of their overlap on the horizon: where the seam goes'),
             ('Overlap', 'Degrees of the horizon both see'),
             ('Across', 'Their baseline across the line of sight at the seam'),
             ('Join error', 'The error at the join for a point at each distance, px of the panorama'),
             ('< 1 px', 'The distances at which the error at the join is under one pixel'),
             ('Whole from', 'The nearest distance from which one camera sees the standing object whole at the seam'),
             ('Cut within', 'In the sector between the two cameras, how far from the centre a standing object can '
                            'be seen whole by no camera'))


def _fmt_list(v) -> str:
    return ', '.join(f'{x:g}' for x in v)


def _parse_list(text) -> list:
    out = []
    for part in str(text).replace(';', ',').split(','):
        try:
            out.append(float(part.strip()))
        except ValueError:
            continue
    return out


class PanoramaView(QWidget):
    """An equirectangular image kept at 2:1, with azimuth ticks underneath and the seams named."""

    def __init__(self, empty='No result yet', parent=None):
        super().__init__(parent)
        self.img = None
        self.seams = []                  # (azimuth, name)
        self.empty = empty
        self.title = ''
        self.setMinimumSize(360, 220)

    def set_image(self, bgr, seams=(), title=''):
        if bgr is None:
            self.img = None
        else:
            h, w = bgr.shape[:2]
            self.img = QImage(np.ascontiguousarray(bgr[:, :, ::-1]).data, w, h, 3 * w,
                              QImage.Format.Format_RGB888).copy()
        self.seams, self.title = list(seams), title
        self.update()

    def clear(self, text=None):
        self.img = None
        if text:
            self.empty = text
        self.update()

    def image_rect(self) -> QRectF:
        W, H = self.width() - 8, self.height() - 40
        w = min(W, 2 * H)
        return QRectF((self.width() - w) / 2, 20, w, w / 2)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        ink, muted = THEME.color('ink'), THEME.color('muted')
        p.setFont(mono(9))
        if self.img is None:
            p.setPen(muted)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty)
            return
        r = self.image_rect()
        p.setPen(ink)
        p.drawText(QRectF(r.left(), 0, r.width(), 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   self.title)
        p.drawImage(r, self.img)
        p.setPen(QPen(muted))
        for a in range(-180, 181, 45):
            x = r.left() + r.width() * ((180 - a) / 360.0)
            p.drawText(QRectF(x - 20, r.bottom() + 2, 40, 14), Qt.AlignmentFlag.AlignCenter, f'{a:+d}°')
        p.setPen(QPen(THEME.color('ink')))
        for az, name in self.seams:
            x = r.left() + r.width() * (((180 - float(SC.wrap(az))) % 360) / 360.0)
            p.drawText(QRectF(x + 3, r.top() + 2, 80, 14), Qt.AlignmentFlag.AlignLeft, name)


class Stitch360Page(PageBase):
    title = '360 video stitch'
    subtitle = 'horizon, sphere, seams'
    blurb = ('A 360 video stitches the cameras into an equirectangular panorama. Here: which directions they cover '
             '(round the horizon, up and down, over the sphere), how finely against the panorama\'s pixels, and '
             'what the seams do to near objects.')
    # what core.stitch360.cache_key reads: the cameras with their modules, lenses and calibrations, the body, the rig
    # parts and the housings (design_key), and this study's settings
    depends = {S.VARIANT, S.LIBRARY, S.VEHICLE, S.RIG, S.HARDWARE, study('housings')}
    study_id = 'stitch360'
    auto_delay_ms = 600
    run_tip = 'Work the 360 stitch figures out again now'
    export_tip = 'JSON (every figure and how it was found), the cameras, seams, horizon and up-and-down limits as ' \
                 'CSV, the two panorama maps as PNG'
    export_caption = 'Export the 360 stitch study into'
    exported_text = 'Exported the 360 stitch study to {folder}'
    split_sizes = (300, 620, 560)

    def init_state(self):
        self.fields = {}
        self.cam_boxes = {}

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        s = Section('Cameras')
        self.sw_auto = ToggleSwitch()
        self.sw_auto.setToolTip('Stitch the cameras of one module and lens whose axes spread round the car (the '
                                'wide cameras of a 360 rig); off: the ones ticked below')
        self.sw_auto.toggled.connect(self._auto_toggled)
        s.row('Pick for me', self.sw_auto)
        self.cam_box = QWidget()
        self.cam_lay = QVBoxLayout(self.cam_box)
        self.cam_lay.setContentsMargins(0, 0, 0, 0)
        self.cam_lay.setSpacing(2)
        s.add(self.cam_box)
        lay.addWidget(s)
        s = Section('Panorama')
        self._field(s, *FIELDS[0])
        self.sw_centre = ToggleSwitch()
        self.sw_centre.setToolTip('The panorama centre is the stitched cameras\' centroid; off: the point below')
        self.sw_centre.toggled.connect(self._centre_toggled)
        s.row('Centre on the rig', self.sw_centre)
        for f in FIELDS[1:4]:
            self._field(s, *f)
        lay.addWidget(s)
        s = Section('Seams')
        for f in FIELDS[4:8]:
            self._field(s, *f)
        self.e_dist = self._list_field(s, 'distances_m', 'Distances', 'm',
                                       'The distances of the error-at-the-join table, comma-separated')
        lay.addWidget(s)
        s = Section('Figures')
        self.e_angles = self._list_field(s, 'angles_deg', 'Off-axis angles', '°',
                                         'The angles off the axis the sampling is quoted at, comma-separated')
        self.sw_block = ToggleSwitch()
        self.sw_block.setToolTip('The body, the rig parts and the housings block the cameras (the figures free of '
                                 'them are given too)')
        self.sw_block.toggled.connect(lambda on: self.set_option('blocking', bool(on)))
        s.row('Car blocks', self.sw_block)
        for f in FIELDS[8:]:
            self._field(s, *f)
        lay.addWidget(s)
        s = Section('What is assumed')
        s.add(Note(' '.join(SC.ASSUMPTIONS[:3]), muted=True, small=True))
        lay.addWidget(s)

    def _field(self, sec, key, text, dec, unit, step, tip):
        f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=110)
        f.setToolTip(tip)
        f.committed.connect(lambda v, k=key: self.set_option(k, v))
        self.fields[key] = f
        sec.row(text, f, tip=tip)

    def _list_field(self, sec, key, text, unit, tip):
        e = QLineEdit()
        e.setToolTip(tip)
        e.setFixedHeight(ROW_H)
        e.editingFinished.connect(lambda k=key, w=e: self.set_option(k, _parse_list(w.text())))
        sec.row(f'{text} ({unit})', e, tip=tip)
        return e

    def build_main(self):
        # the study (the coverage map and the findings) and, in a second tab, the panorama stitched from images
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(380)
        self.tabs.addTab(self._centre(), 'Study')
        # the parking scene, the installation captures, or the project's live streams (read only while it shows)
        self.preview = StitchViewWidget(self.ctx, live_frames=live_feed(self.ctx))
        self.tabs.addTab(self.preview, 'Stitched preview')
        self.tabs.setTabToolTip(1, 'The panorama and the bowl views stitched from camera images with the live '
                                   'stitcher\'s tables (built while this tab shows)')
        return [self.tabs, self._right()]

    def shutdown(self):
        self.preview.shutdown()                  # its timers, its stitch worker and its jobs
        super().shutdown()

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(380)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        self.seg_map = SegmentedControl(list(MAPS), 'coverage')
        self.seg_map.setToolTip('Cameras: how many see each direction (red none, amber one, green two or more; '
                                'darker where the car hides it). px/deg: the best camera\'s sampling, hatched where '
                                'under the panorama\'s')
        self.seg_map.changed.connect(lambda *_: self._show_map(self.result))
        cl.addWidget(self.seg_map)
        self.pano = PanoramaView('Runs by itself when the page shows')
        cl.addWidget(self.pano, 1)
        self.map_note = Note('', muted=True, small=True)
        cl.addWidget(self.map_note)
        cl.addWidget(label('Findings', bold=True))
        self.findings = Findings('No finding: no gap on the horizon, the sky limit is high enough and the cameras '
                                 'sample the panorama finely enough.')
        cl.addWidget(self.findings)
        return w

    def _right(self):
        right = QSplitter(Qt.Orientation.Vertical)
        right.setHandleWidth(2)
        for title, cols, attr in (('Each camera', CAM_COLS, 't_cams'), ('Each seam', SEAM_COLS, 't_seams')):
            a = QWidget()
            a.setObjectName('panel')
            al = QVBoxLayout(a)
            al.setContentsMargins(8, 6, 8, 6)
            al.addWidget(label(title, bold=True))
            # the last column takes the spare room: with the first one stretching (as before) the figures squeezed
            # the camera and seam names to '…' in a pane narrower than the table
            t = table(cols, stretch=len(cols) - 1)
            t.setMinimumSize(420, ROW_H * 4)
            setattr(self, attr, t)
            al.addWidget(t, 1)
            if attr == 't_cams':
                self.cams_note = Note('', muted=True, small=True)
                al.addWidget(self.cams_note)
            else:
                self.seams_note = Note('', muted=True, small=True)
                al.addWidget(self.seams_note)
            right.addWidget(a)
        right.setSizes([320, 380])
        return right

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> SC.Stitch360Settings:
        return SC.settings_of(self.ctx.store.project)

    def set_option(self, key, value) -> bool:
        """One setting of the study, as one undo step on its own section (the coverage analysis does not run)."""
        if self._syncing:
            return False
        old = self.settings.to_dict()
        new = SC.Stitch360Settings.from_dict(dict(old, **{key: value})).to_dict()
        if new == old:
            self._sync_fields()
            return False
        shown = new[key]
        if isinstance(shown, bool):
            shown = 'on' if shown else 'off'
        elif isinstance(shown, list):
            shown = ', '.join(f'{x:g}' if isinstance(x, float) else str(x) for x in shown) or 'picked for you'
        elif isinstance(shown, float):
            shown = f'{shown:g}'
        return self.edit_settings(new, f'360 video stitch · {FIELD_LABEL.get(key, key)} {shown}')

    def _auto_toggled(self, on):
        if self._syncing:
            return
        if on:
            self.set_option('cameras', [])
        else:                            # start from what is stitched now, for the user to change
            p = self.ctx.store.project
            self.set_option('cameras', [c.tag for c in SC.cameras_of(p, None, self.settings)])

    def _centre_toggled(self, on):
        """Off: the centre starts where the centroid was, for the user to move (one undo step)."""
        if self._syncing:
            return
        st = self.settings
        if on:
            self.set_option('centre_auto', True)
            return
        c = SC.centre_of(SC.cameras_of(self.ctx.store.project, None, st), st)
        new = SC.Stitch360Settings.from_dict(dict(st.to_dict(), centre_auto=False, centre_x=float(c[0]),
                                                  centre_y=float(c[1]), centre_z=float(c[2]))).to_dict()
        self.edit_settings(new, '360 video stitch · centre set by hand')

    def _ticked(self, *_):
        if self._syncing:
            return
        self.set_option('cameras', [t for t, cb in self.cam_boxes.items() if cb.isChecked()])

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        st = self.settings
        p = self.ctx.store.project
        was, self._syncing = self._syncing, True
        try:
            for k, f in self.fields.items():
                f.set_value(float(getattr(st, k)))
            self.sw_centre.setChecked(bool(st.centre_auto))
            used_cams = SC.cameras_of(p, None, st)
            centre = SC.centre_of(used_cams, st)               # (on the rig: the centroid shown, not editable)
            for i, k in enumerate(('centre_x', 'centre_y', 'centre_z')):
                self.fields[k].setEnabled(not st.centre_auto)
                if st.centre_auto:
                    self.fields[k].set_value(float(centre[i]))
            self.sw_block.setChecked(bool(st.blocking))
            self.sw_auto.setChecked(not st.cameras)
            self.e_dist.setText(_fmt_list(st.distances_m))
            self.e_angles.setText(_fmt_list(st.angles_deg))
            used = {c.tag for c in used_cams}
            tags = [c.tag for c in p.variant.cameras if c.visible]
            if list(self.cam_boxes) != tags:
                for cb in self.cam_boxes.values():
                    cb.setParent(None)
                    cb.deleteLater()
                self.cam_boxes = {}
                for c in p.variant.cameras:
                    if not c.visible:
                        continue
                    cb = QCheckBox(f'{c.tag} · {p.lens_for(c).name}')
                    cb.setToolTip(f'Stitch {c.tag} ({c.name}) into the panorama')
                    cb.toggled.connect(self._ticked)
                    self.cam_lay.addWidget(cb)
                    self.cam_boxes[c.tag] = cb
            for t, cb in self.cam_boxes.items():
                cb.setChecked(t in used)
                cb.setEnabled(bool(st.cameras))
        finally:
            self._syncing = was

    # ------------------------------------------------------------------ running
    def key(self):
        return SC.cache_key(self.ctx.store.project)

    def running_text(self, snapshot):
        return 'Working out the horizon, the sphere and the seams…'

    def compute(self, snapshot, engine, progress, cancel):
        return SC.run(snapshot, engine, settings=SC.settings_of(snapshot), progress=progress, cancel=cancel)

    def describe(self, res):
        if not res.cams:
            return f'{res.variant}: no camera to stitch'
        sp = res.sphere
        return (f'{res.variant}: {len(res.cams)} cameras, {100 * sp["seen"]:.1f} % of the sphere seen, '
                f'{100 * sp["two"]:.1f} % by two · {res.seconds:.1f} s')

    # ------------------------------------------------------------------ views
    def show_result(self, res):
        self._show_map(res)
        if res is None or not res.cams:
            self.head.setText('Runs by itself when the page shows: the stitched cameras of the active variant.'
                              if res is None else 'No visible camera to stitch on this variant.')
            fill(self.t_cams, [])
            fill(self.t_seams, [])
            self.cams_note.setText('')
            self.seams_note.setText('')
            self.findings.set([{'severity': '', 'message': n} for n in (res.notes if res is not None else [])],
                              none_text='')
            return
        self.head.setText(SC.text(res))
        vk = 'blocked' if res.blocking else 'free'
        rows, tips = [], {}
        for i, r in enumerate(res.cams):
            hf, v = r['half_fov'], r.get('vertical', {}).get(vk) or {}
            ppd = ' · '.join(f'{s["radial"]:.1f}/{s["tangential"]:.1f}' if s['radial'] is not None else '—'
                             for s in r['sampling'])
            under = ('everywhere' if r['under_samples_everywhere'] else
                     ', '.join(f'{a:.0f}–{b:.0f}°' for a, b in r['under_samples_deg']) or '—')
            rows.append([f'{r["tag"]} · {r["lens"]}', f'{hf["h"]:.1f} / {hf["v"]:.1f} / {hf["d"]:.1f}°', ppd,
                         f'{r.get("horizon_blocked_deg", 0):.1f}°',
                         '—' if v.get('top') is None else f'{v["top"]:+.1f} / {v["bottom"]:+.1f}°', under])
            tips[(i, 0)] = f'{r["name"]} · {r["basis"]} · axis at azimuth {r["axis_azimuth"]:+.1f}°'
            tips[(i, 2)] = ', '.join(f'{s["angle_deg"]:g}° off axis' for s in r['sampling'])
        fill(self.t_cams, rows, right=(1, 2, 3, 4, 5), tips=tips)
        hz = res.horizon
        self.cams_note.setText(
            f'px/deg radial / tangential at {_fmt_list(res.settings.angles_deg)}° off axis, against the panorama\'s '
            f'{res.pano_ppd:.1f} ({res.settings.pano_width_px} px wide; about {hz["matching_width_px"]} px matches the '
            f'cameras). Horizon seen by two or more: {hz["two_or_more_deg"]:.1f}°.')
        rows, tips = [], {}
        p0 = res.settings.stitch_m
        for i, s in enumerate(res.seams):
            par = s['parallax'][0]
            err = ' · '.join(f'{r["px"]:.0f}' for r in par['rows'])
            hi = par['under_1px_to_m']
            band = (f'from {par["under_1px_from_m"]:.0f} m' if hi is None
                    else f'{par["under_1px_from_m"]:.1f}–{hi:.1f} m')
            whole = s['object']['whole_by_one_from_m']
            rows.append([s['pair'], f'{s["azimuth"]:+.1f}°',
                         f'{s["overlap_deg"]:.1f}°' if s['overlap_deg'] > 0 else f'gap {s["gap_deg"]:.1f}°',
                         f'{s["across_m"]:.3f} m', err, band, '—' if whole is None else f'{whole:.2f} m',
                         f'{s["wedge"]["cut_depth_m"]:.1f} m'])
            near = s['parallax'][1] if len(s['parallax']) > 1 else None
            tips[(i, 4)] = ('px at ' + ', '.join(f'{d:g}' for d in res.settings.distances_m) + ' m, seams '
                            + par['label'] + ('; set ' + near['label'] + ': '
                                              + ', '.join(f'{r["px"]:.0f} px {r["kind"]}' for r in near['rows'])
                                              if near else ''))
            tips[(i, 6)] = ', '.join(f'{k}: {v["whole_from_m"]:.2f} m' if v['whole_from_m'] is not None
                                     else f'{k}: not within 60 m' for k, v in s['object'].items()
                                     if isinstance(v, dict))
            tips[(i, 7)] = (f'cut (no camera sees it whole) over {s["wedge"]["cut_area_m2"]:.1f} m²; lost (no part '
                            f'seen) over {s["wedge"]["area_m2"]:.2f} m²')
        fill(self.t_seams, rows, right=(1, 2, 3, 4, 5, 6, 7), tips=tips)
        self.seams_note.setText(
            f'Join error in px of the panorama at {_fmt_list(res.settings.distances_m)} m with the seams set '
            f'{SC._stitch_word(p0)} (hover for {SC._stitch_word(res.settings.near_stitch_m)}). Nearer than the '
            'stitch distance a point falls into the gap at the join (lost), beyond it into both images (doubled).')
        self.findings.set(res.findings + [{'severity': '', 'message': n} for n in res.notes])

    def _show_map(self, res):
        if res is None or not res.cams or not res.maps:
            self.pano.clear('No camera to stitch on this variant' if res is not None else None)
            self.map_note.setText('')
            return
        seams = [(s['azimuth'], s['pair']) for s in res.seams]
        if (self.seg_map.value() or 'coverage') == 'ppd':
            self.pano.set_image(SC.ppd_image(res), seams, 'The best camera\'s px/deg per direction')
            self.map_note.setText(f'Purple 0 to yellow {1.5 * res.pano_ppd:.0f} px/deg; hatched: under the '
                                  f'panorama\'s {res.pano_ppd:.1f}; black: no camera. '
                                  f'{100 * res.sphere["under_sampled_share"]:.0f} % of what the rig sees is '
                                  'under-sampled.')
        else:
            self.pano.set_image(SC.coverage_image(res), seams, 'Cameras seeing each direction')
            sp = res.sphere
            self.map_note.setText(
                'Red: no camera; amber: one; green: two or more; darker: the car hides it from a camera. Azimuth '
                f'+180° at the left, forward in the middle. Sphere: {100 * sp["seen"]:.1f} % seen, '
                f'{100 * sp["two"]:.1f} % by two'
                + (f' (free of the car {100 * sp["seen_free"]:.1f} % / {100 * sp["two_free"]:.1f} %).'
                   if res.blocking else '.'))

    def table_rows(self, which='cams') -> list:
        """A table's texts (for tests and the assistant's look at the page)."""
        t = self.t_cams if which == 'cams' else self.t_seams
        return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(SC.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)
