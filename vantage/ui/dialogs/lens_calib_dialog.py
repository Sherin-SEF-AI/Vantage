"""Calibrate ▸ Lens calibration: measure one camera's own intrinsics from views of a chessboard or a ChArUco board
(printed, or shown on a screen: screen_board_window), from images, a video or a live stream, with the calibration
coach's view of where corners are still missing; import unit calibrations made elsewhere (OpenCV, ROS, Kalibr, JSON)
or each image's lens from a 360 stitcher project (Hugin, PTGui); print the camera labels whose unit id a calibration
carries."""
from __future__ import annotations

import math
import os
import threading
import time
import traceback

import numpy as np
from PyQt6.QtCore import Qt, QObject, QRectF, QPointF, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QPen, QColor, QFont
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QComboBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QAbstractItemView, QProgressBar, QFileDialog, QLineEdit, QSplitter, QStackedWidget,
                             QMessageBox, QCheckBox)

from ...core import calib, camera_labels as CL, capture as cap
from ...core.lens import resolve
from ..theme import THEME, STATUS, mono
from ..widgets import label, button, ScrubSpinBox, SegmentedControl, ROW_H, hline
from ..workspaces.install_ws import to_qimage
from .base import VDialog

VIEW_COLS = ['View', 'Corners', 'RMS px', 'Status']


class _Sig(QObject):
    progress = pyqtSignal(float, str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    coach = pyqtSignal(object)         # (generation, {view name: (corners, ids) or None}, coach status)
    live_det = pyqtSignal(object)      # (frame, (corners, ids) or None)


def _table(cols, stretch=0):
    t = QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(ROW_H + 1)
    t.horizontalHeader().setFixedHeight(ROW_H)
    t.setShowGrid(False)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    hh = t.horizontalHeader()
    for c in range(len(cols)):
        hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
    hh.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return t


def _cell(text, num=False, color=None):
    it = QTableWidgetItem(text)
    if num:
        it.setFont(mono(12))
        it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    if color:
        it.setForeground(QColor(color))
    return it


class ViewPreview(QWidget):
    """One calibration view with its detected corners, and the corner coverage of all used views."""

    def __init__(self):
        super().__init__()
        self.img = None
        self.qimg = None
        self.corners = None
        self.coverage = None
        self.caption = ''
        self.setMinimumSize(320, 240)

    def set_view(self, img, corners, coverage, caption=''):
        self.img = img
        self.qimg = to_qimage(img) if img is not None else None
        self.corners = corners
        self.coverage = coverage
        self.caption = caption
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), THEME.color('canvas'))
        if self.qimg is None:
            p.setPen(THEME.color('muted'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Add views, then run the calibration')
            p.end()
            return
        iw, ih = self.qimg.width(), self.qimg.height()
        s = min((self.width() - 8) / iw, (self.height() - 26) / ih)
        w, h = iw * s, ih * s
        r = QRectF((self.width() - w) / 2, 4, w, h)
        p.drawImage(r, self.qimg)
        if self.coverage is not None:
            gy, gx = self.coverage.shape
            mx = max(1.0, float(self.coverage.max()))
            for j in range(gy):
                for i in range(gx):
                    v = self.coverage[j, i]
                    cell = QRectF(r.x() + i * w / gx, r.y() + j * h / gy, w / gx, h / gy)
                    if v <= 0:
                        c = QColor(STATUS['warning'])
                        c.setAlpha(36)
                    else:
                        c = QColor(STATUS['good'])
                        c.setAlpha(int(14 + 40 * min(1.0, v / mx)))
                    p.fillRect(cell, c)
        if self.corners is not None and len(self.corners):
            p.setPen(QPen(QColor('#ff4fd8'), 1.2))
            for u, v in self.corners:
                p.drawEllipse(QPointF(r.x() + (u + 0.5) * s, r.y() + (v + 0.5) * s), 2.4, 2.4)
            p.setPen(QPen(QColor('#ff4fd8'), 1.0))
            a = self.corners[0]
            p.drawEllipse(QPointF(r.x() + (a[0] + 0.5) * s, r.y() + (a[1] + 0.5) * s), 5, 5)
        p.setPen(THEME.color('ink2'))
        p.setFont(QFont(p.font().family(), 9))
        p.drawText(QRectF(0, r.bottom() + 3, self.width(), 18), Qt.AlignmentFlag.AlignCenter, self.caption)
        p.end()


class LensCalibDialog(VDialog):
    ask_label = None                   # tests: a stand-in for the "which label?" question (see which_label)

    def __init__(self, ctx, uid=None, parent=None):
        super().__init__(parent, 'Lens calibration', 'this camera\'s own intrinsics', (1240, 760))
        self.ctx = ctx
        self.views = []              # [(name, image)]
        self.truth = None            # simulated unit record (synthetic source)
        self.result = None
        self.busy = False
        self.live = None
        self.det = {}                # view name -> (corners, ids) or None: the coach's detections
        self.coach = None            # the last coach status (calib.coach_status)
        self._coach_gen = 0          # bumped when the views or the board change: older coach results are dropped
        self._coach_busy = False
        self._live_busy = False
        self._live_last = 0.0        # time of the last live detection, and of the last automatic grab
        self._auto_last = 0.0
        self.screen_dlg = None
        self.sig = _Sig()
        self.sig.progress.connect(self._progress)
        self.sig.done.connect(self._done)
        self.sig.failed.connect(self._failed)
        self.sig.coach.connect(self._coach_done)
        self.sig.live_det.connect(self._live_det)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(2)
        split.addWidget(self._build_left())
        split.addWidget(self._build_centre())
        split.addWidget(self._build_right())
        split.setSizes([330, 520, 390])
        lay = QVBoxLayout(self.body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self.hint.setText('cv::fisheye (Kannala–Brandt) model · stored on the camera; it replaces the library lens in the '
                          'analysis, the installation check, the remap tables and every export')
        b_close = button('Close')
        b_close.clicked.connect(self.reject)
        self.b_apply = button('Apply to camera', 'primary')
        self.b_apply.clicked.connect(self.apply)
        self.b_pan = button('Calibrate from a pan…', None, 'camera-wide', 'No board: turn the camera slowly at '
                            'scenery 30 m or more away')
        self.b_pan.clicked.connect(self.open_pan)
        self.buttons.addWidget(self.b_pan)
        self.buttons.addWidget(b_close)
        self.buttons.addWidget(self.b_apply)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(150)
        self.live_timer.timeout.connect(self._live_tick)
        self.run_uid = None          # the camera the running calibration / self.result belongs to
        self._fill_cams(uid or (ctx.store.selected.uid if ctx.store.selected else None))
        self._cam_changed()
        self._board_changed()
        self._sync()
        # the camera list follows File > New / Open, variant switches and camera edits
        ctx.store.project_replaced.connect(self._fill_cams)
        ctx.store.changed.connect(self._store_changed)

    # ------------------------------------------------------------------ layout
    def _build_left(self):
        w = QWidget()
        w.setObjectName('panel')
        ll = QVBoxLayout(w)
        ll.setContentsMargins(12, 8, 10, 10)
        ll.setSpacing(5)
        ll.addWidget(label('Camera', bold=True))
        self.cam = QComboBox()
        self.cam.currentIndexChanged.connect(self._cam_changed)
        ll.addWidget(self.cam)
        self.cam_info = label('', muted=True, small=True, wrap=True)
        ll.addWidget(self.cam_info)
        ll.addSpacing(4)
        h = QHBoxLayout()
        h.addWidget(label('Board', bold=True))
        h.addStretch(1)
        self.board_kind = SegmentedControl([('chess', 'Chessboard'), ('charuco', 'ChArUco')], 'chess')
        self.board_kind.changed.connect(self._board_changed)
        h.addWidget(self.board_kind)
        ll.addLayout(h)
        g = QGridLayout()
        g.setVerticalSpacing(2)
        self.cols = ScrubSpinBox('', 'plain', 0, '', step=1, width=90)
        self.rows = ScrubSpinBox('', 'plain', 0, '', step=1, width=90)
        self.square = ScrubSpinBox('', 'plain', 3, 'mm', step=1, width=90)
        self.marker = ScrubSpinBox('', 'plain', 3, 'mm', step=0.5, width=90)
        self.cols.set_value(9)
        self.rows.set_value(6)
        self.square.set_value(60)
        self.marker.set_value(0)
        self.board_lbls = []
        for i, (t, x) in enumerate((('Inner corners ↔', self.cols), ('Inner corners ↕', self.rows),
                                    ('Square', self.square), ('Marker (0: ¾ square)', self.marker))):
            a = label(t, ink2=True)
            a.setFixedWidth(120)
            self.board_lbls.append(a)
            g.addWidget(a, i, 0)
            g.addWidget(x, i, 1)
        g.setColumnStretch(2, 1)
        ll.addLayout(g)
        r = QHBoxLayout()
        self.b_screen = button('Show the board on a screen…', None, 'frame',
                               'Plan a ChArUco board for a monitor and show it full screen (no printed board needed)')
        self.b_screen.clicked.connect(self.screen_board)
        r.addWidget(self.b_screen)
        r.addStretch(1)
        ll.addLayout(r)
        self.board_note = label('', muted=True, small=True, wrap=True)
        ll.addWidget(self.board_note)
        ll.addSpacing(4)
        h = QHBoxLayout()
        h.addWidget(label('Views', bold=True))
        h.addStretch(1)
        self.n_views = label('', muted=True, small=True, mono_=True)
        h.addWidget(self.n_views)
        ll.addLayout(h)
        self.source = SegmentedControl([('images', 'Images'), ('synthetic', 'Synthetic'), ('live', 'Live')], 'images')
        self.source.changed.connect(self._source_changed)
        ll.addWidget(self.source)
        self.src_stack = QStackedWidget()
        # images
        pi = QWidget()
        li = QVBoxLayout(pi)
        li.setContentsMargins(0, 4, 0, 0)
        li.addWidget(label('Hold a flat checkerboard in front of the camera at 10 to 20 places, near the edges and corners '
                           'of the image too, tilted a little each time. Every image must be the same size.', muted=True,
                           small=True, wrap=True))
        r = QHBoxLayout()
        b = button('Add images…', None, 'file')
        b.clicked.connect(self.add_images)
        r.addWidget(b)
        b = button('Folder…', None, 'folder')
        b.clicked.connect(self.add_folder)
        r.addWidget(b)
        b = button('Video…', None, 'play', 'Take a frame every half second from a video file (at most 120)')
        b.clicked.connect(self.add_video)
        r.addWidget(b)
        r.addStretch(1)
        li.addLayout(r)
        li.addStretch(1)
        self.src_stack.addWidget(pi)
        # synthetic
        ps = QWidget()
        ls = QVBoxLayout(ps)
        ls.setContentsMargins(0, 4, 0, 0)
        ls.addWidget(label('Renders a hand-held board seen by a simulated unit that differs from the datasheet lens, so '
                           'the result can be compared with the truth.', muted=True, small=True, wrap=True))
        gs = QGridLayout()
        gs.setVerticalSpacing(2)
        self.syn_n = ScrubSpinBox('', 'plain', 0, '', step=1, width=90)
        self.syn_f = ScrubSpinBox('', 'plain', 1, '%', step=0.1, width=90)
        self.syn_pp = ScrubSpinBox('', 'plain', 0, 'px', step=1, width=90)
        self.syn_seed = ScrubSpinBox('', 'plain', 0, '', step=1, width=90)
        for x, v in ((self.syn_n, 20), (self.syn_f, 1.5), (self.syn_pp, 15), (self.syn_seed, 1)):
            x.set_value(v)
        for i, (t, x) in enumerate((('Views', self.syn_n), ('Focal ±', self.syn_f), ('Centre ±', self.syn_pp),
                                    ('Seed', self.syn_seed))):
            a = label(t, ink2=True)
            a.setFixedWidth(120)
            gs.addWidget(a, i, 0)
            gs.addWidget(x, i, 1)
        gs.setColumnStretch(2, 1)
        ls.addLayout(gs)
        b = button('Render views', None, 'camera-wide')
        b.clicked.connect(self.render_synthetic)
        r = QHBoxLayout()
        r.addWidget(b)
        r.addStretch(1)
        ls.addLayout(r)
        ls.addStretch(1)
        self.src_stack.addWidget(ps)
        # live
        pl = QWidget()
        lv = QVBoxLayout(pl)
        lv.setContentsMargins(0, 4, 0, 0)
        lv.addWidget(label('A V4L2 device, a GStreamer pipeline (contains !), an RTSP URL or a video file. Move the board and '
                           'grab a view at each place.', muted=True, small=True, wrap=True))
        self.stream_cb = QComboBox()
        self.stream_cb.setToolTip('The rig\'s streams (Live rig page) for this camera and the others')
        self.stream_cb.activated.connect(self._stream_picked)
        lv.addWidget(self.stream_cb)
        self.live_spec = QLineEdit()
        self.live_spec.setFont(mono(11))
        lv.addWidget(self.live_spec)
        r = QHBoxLayout()
        self.b_live = button('Start', None, 'camera-wide')
        self.b_live.clicked.connect(self.toggle_live)
        self.b_grab = button('Grab view', 'primary')
        self.b_grab.clicked.connect(self.grab_view)
        r.addWidget(self.b_live)
        r.addWidget(self.b_grab)
        r.addStretch(1)
        lv.addLayout(r)
        self.auto_grab = QCheckBox('Grab by itself where corners are still missing')
        self.auto_grab.setToolTip('Takes a view when the board is found and it puts corners where none are yet')
        lv.addWidget(self.auto_grab)
        self.live_state = label('', muted=True, small=True, wrap=True)
        lv.addWidget(self.live_state)
        lv.addStretch(1)
        self.src_stack.addWidget(pl)
        ll.addWidget(self.src_stack)
        r = QHBoxLayout()
        b = button('Clear views', None, 'minus')
        b.clicked.connect(self.clear_views)
        r.addWidget(b)
        r.addStretch(1)
        ll.addLayout(r)
        ll.addSpacing(4)
        ll.addWidget(label('Serial number', bold=True))
        self.serial = QLineEdit()
        self.serial.setPlaceholderText('printed on the camera, optional')
        ll.addWidget(self.serial)
        ll.addWidget(label('Label (unit id)', bold=True))
        self.unit_id = QLineEdit()
        self.unit_id.setMaxLength(calib.UNIT_ID_MAX)
        self.unit_id.setPlaceholderText('the unit id on the camera\'s printed label')
        self.unit_id.setToolTip('Every STURDeCAM31 reports the same serial: the label printed from File ▸ Export ▸ '
                                'Camera labels ties the calibration to this unit')
        ll.addWidget(self.unit_id)
        ll.addStretch(1)
        self.status = label('', muted=True, small=True, wrap=True)
        ll.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        ll.addWidget(self.bar)
        r = QHBoxLayout()
        r.addStretch(1)
        self.b_run = button('Calibrate', 'primary')
        self.b_run.clicked.connect(self.run)
        r.addWidget(self.b_run)
        ll.addLayout(r)
        w.setMinimumWidth(300)
        return w

    def _build_centre(self):
        w = QWidget()
        w.setObjectName('panel')
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 8)
        cl.setSpacing(4)
        h = QHBoxLayout()
        h.addWidget(label('Views'))
        h.addStretch(1)
        h.addWidget(label('magenta: detected corners (ring: first) · tint: corner coverage of the used views', muted=True,
                          small=True))
        cl.addLayout(h)
        self.preview = ViewPreview()
        cl.addWidget(self.preview, 3)
        self.coach_lbl = label('', small=True, wrap=True)
        self.coach_lbl.setToolTip('The live calibration coach\'s model (core.calib_coach): where the views\' corners '
                                  'are and how firmly they pin the lens, cell by cell')
        cl.addWidget(self.coach_lbl)
        self.vtable = _table(VIEW_COLS, stretch=3)
        self.vtable.cellClicked.connect(lambda r, c: self._show_view(r))
        cl.addWidget(self.vtable, 2)
        return w

    def _build_right(self):
        w = QWidget()
        w.setObjectName('panel')
        rl = QVBoxLayout(w)
        rl.setContentsMargins(10, 6, 12, 8)
        rl.setSpacing(5)
        rl.addWidget(label('Result'))
        rl.addWidget(hline())
        self.summary = label('Not calibrated yet.', wrap=True)
        rl.addWidget(self.summary)
        self.advice = label('', small=True, wrap=True)
        rl.addWidget(self.advice)
        self.ptable = _table(['Parameter', 'Library', 'This unit', 'Difference'], stretch=3)
        rl.addWidget(self.ptable, 1)
        self.diff = label('', muted=True, small=True, wrap=True)
        rl.addWidget(self.diff)
        r = QHBoxLayout()
        self.b_save = button('Save…', None, 'export', 'Write this calibration as OpenCV YAML or Vantage JSON')
        self.b_save.clicked.connect(self.save)
        r.addWidget(self.b_save)
        r.addStretch(1)
        rl.addLayout(r)
        return w

    def open_pan(self):
        """Lens calibration from a pan (no board) for the camera chosen here (pan_calib_dialog)."""
        from .pan_calib_dialog import open_pan_calibration
        return open_pan_calibration(self.ctx.window or self.parent(), self.cam.currentData())

    # ------------------------------------------------------------------ state
    def _camera(self):
        return self.ctx.store.cam(self.cam.currentData())

    def _fill_cams(self, sel=None):
        sel = sel or self.cam.currentData()
        self.cam.blockSignals(True)
        self.cam.clear()
        for c in self.ctx.store.variant.cameras:
            self.cam.addItem(f'{c.tag} · {c.location or c.name}', c.uid)
        self.cam.setCurrentIndex(max(0, self.cam.findData(sel)) if self.cam.count() else -1)
        self.cam.blockSignals(False)
        if self.cam.currentData() != sel:
            self._cam_changed()
        self._sync()

    def _store_changed(self, sections):
        if 'variant' in sections or 'variants' in sections:
            self._fill_cams()

    def _cam_changed(self, *_):
        c = self._camera()
        if c is None:
            self.cam_info.setText('No camera in this variant.')
            self.b_apply.setText('Apply to camera')
            self.result = None
            self._fill_result()
            return
        p = self.ctx.store.project
        m, l = p.module_for(c), p.nominal_lens_for(c)
        cur = c.calib
        txt = f'{m.name} · {l.name} ({l.label or "lens"}) · {m.width_px} × {m.height_px}'
        if cur:
            txt += (f'\nUnit calibration: {cur.get("serial") or "no serial"} · {cur.get("rms_px", 0):.3f} px · '
                    f'{cur.get("views", 0)} views · {cur.get("date", "")} · from {cur.get("source") or "?"}')
            if cur.get('unit_id'):
                txt += f' · label {cur["unit_id"]}'
            self.serial.setText(cur.get('serial', ''))
        else:
            txt += '\nNo unit calibration: the library lens is used.'
            self.serial.setText('')
        self.unit_id.setText(CL.default_unit_id(c))
        self.cam_info.setText(txt)
        self._fill_streams(c)
        self.b_apply.setText(f'Apply to {c.tag}')
        self.result = None
        self._fill_result()
        self.det = {}                       # the coach judges the views through this camera's lens
        if hasattr(self, 'coach_lbl'):
            self._coach_request()

    def _source_changed(self, k):
        self.src_stack.setCurrentIndex({'images': 0, 'synthetic': 1, 'live': 2}[k])
        if k != 'live':
            self.stop_live()

    def _pattern(self):
        return int(max(3, self.cols.value())), int(max(3, self.rows.value()))

    def _charuco(self) -> bool:
        return self.board_kind.value() == 'charuco'

    def _board(self):
        """(board, square mm): a chessboard's (columns, rows) of inner corners, or a calib.CharucoSpec. ValueError
        for a ChArUco board the fields do not make."""
        sq = max(0.5, self.square.value())
        if not self._charuco():
            return self._pattern(), sq
        sx, sy = self._pattern()
        spec = calib.CharucoSpec(sx, sy, sq, max(0.0, self.marker.value()))
        return spec, spec.square_mm

    def _board_changed(self, *_):
        ch = self._charuco()
        names = ('Squares ↔', 'Squares ↕') if ch else ('Inner corners ↔', 'Inner corners ↕')
        for a, t in zip(self.board_lbls, names):
            a.setText(t)
        self.board_lbls[3].setVisible(ch)
        self.marker.setVisible(ch)
        try:
            b, _ = self._board()
            self.board_note.setText(b.text() + ': any part of the board counts, so views may run off the image edge.'
                                    if ch else 'The whole board must be in every view.')
            self.board_note.setStyleSheet('')
        except ValueError as e:
            self.board_note.setText(str(e))
            self.board_note.setStyleSheet(f'color: {STATUS["warning"]}')
        self.det = {}
        self.result = None
        self._coach_request()
        self._sync()

    def set_board(self, spec):
        """Take a ChArUco board (the screen board's) for the calibration."""
        self.board_kind.set_value('charuco')
        self.cols.set_value(spec.squares_x)
        self.rows.set_value(spec.squares_y)
        self.square.set_value(round(spec.square_mm, 3))
        self.marker.set_value(round(spec.marker_mm, 3))
        self._board_changed()

    def screen_board(self):
        """Show the board on a screen…: plan it for a monitor, show it full screen, take it for the calibration."""
        from .screen_board_window import ScreenBoardDialog
        c = self._camera()
        p = self.ctx.store.project
        m, lens = (p.module_for(c), p.nominal_lens_for(c)) if c is not None else (None, None)
        d = ScreenBoardDialog(m, lens, self)
        d.board_chosen.connect(self.set_board)
        d.show()
        self.screen_dlg = d
        return d

    def _fill_streams(self, c):
        """The stream picker: this camera's stream from the Live rig page first, then the others, then the port's
        default device."""
        p = self.ctx.store.project
        streams = dict(getattr(p, 'streams', {}) or {})
        self.stream_cb.blockSignals(True)
        self.stream_cb.clear()
        own = (streams.get(c.tag) or '').strip()
        if own:
            self.stream_cb.addItem(f'{c.tag}: its stream on the Live rig page', own)
        for tag, spec in sorted(streams.items()):
            if tag != c.tag and str(spec).strip():
                self.stream_cb.addItem(f'{tag}: its stream', str(spec).strip())
        dflt = cap.default_spec(c.port, p)
        self.stream_cb.addItem('the port\'s default device', dflt)
        self.stream_cb.blockSignals(False)
        self.live_spec.setText(own or dflt)

    def _stream_picked(self, i):
        spec = self.stream_cb.itemData(i)
        if spec:
            self.live_spec.setText(spec)

    def _sync(self):
        self.n_views.setText(f'{len(self.views)} view' + ('' if len(self.views) == 1 else 's'))
        has_cam = self._camera() is not None
        self.b_run.setEnabled(not self.busy and len(self.views) >= 4 and has_cam)
        ok = self.result is not None and self.result.ok and has_cam
        self.b_apply.setEnabled(ok and not self.busy)
        self.b_save.setEnabled(ok)
        self.cam.setEnabled(not self.busy)      # the result belongs to the camera it was run for

    def _fill_views(self):
        res = {v.name: v for v in self.result.views} if self.result else {}
        self.vtable.setRowCount(len(self.views))
        for i, (name, img) in enumerate(self.views):
            v = res.get(name)
            corners = '–' if v is None or v.corners is None else str(len(v.corners))
            rms = '–' if v is None or not v.used else f'{v.rms:.3f}'
            if v is None:
                st, col = f'{img.shape[1]} × {img.shape[0]}', None
            elif v.used:
                st, col = 'used', STATUS['good']
            else:
                st, col = v.note or 'not used', STATUS['warning']
            for j, t in enumerate((name, corners, rms, st)):
                self.vtable.setItem(i, j, _cell(t, 1 <= j <= 2, col if j == 3 else None))
        if self.views:
            self._show_view(min(max(0, self.vtable.currentRow()), len(self.views) - 1))
        else:
            self.preview.set_view(None, None, None)
        self._sync()

    def _show_view(self, row):
        if not (0 <= row < len(self.views)):
            return
        name, img = self.views[row]
        v = next((x for x in self.result.views if x.name == name), None) if self.result else None
        cov = self.result.coverage if self.result is not None and self.result.ok else self._coverage()
        cap_ = f'{name} · {img.shape[1]} × {img.shape[0]}'
        corners = None if v is None else v.corners
        if v is None and self.det.get(name) is not None:            # the coach's detection before a calibration
            corners = self.det[name][0]
        if corners is not None:
            cap_ += f' · {len(corners)} corners' + (f' · {v.rms:.3f} px' if v is not None and v.used else '')
        self.preview.set_view(img, corners, cov, cap_)

    def _fill_result(self):
        r = self.result
        self.ptable.setRowCount(0)
        self.diff.setText('')
        self.advice.setText('')
        if r is None:
            self.summary.setText('Not calibrated yet.')
            self._sync()
            return
        if not r.ok:
            self.summary.setText(r.message)
            self._sync()
            return
        c = self._camera()
        if c is None:
            self.summary.setText('No camera in this variant.')
            self._sync()
            return
        p = self.ctx.store.project
        m, base = p.module_for(c), p.nominal_lens_for(c)
        self.summary.setText(r.message)
        if r.advice:
            self.advice.setText('\n'.join('• ' + a for a in r.advice))
            self.advice.setStyleSheet(f'color: {STATUS["warning"]}')
        else:
            self.advice.setText('Good spread of views and a low residual.')
            self.advice.setStyleSheet(f'color: {STATUS["good"]}')
        rows = calib.compare_rows(m, base, r.record)
        rows.append(('RMS', '', f'{r.rms:.3f} px', ''))
        rows.append(('Image', '', f'{r.width} × {r.height}', 'scaled to the sensor' if r.width != m.width_px else ''))
        self.ptable.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, t in enumerate(row):
                self.ptable.setItem(i, j, _cell(t, j > 0))
        unit = resolve(m, calib.unit_lens(base, m, r.record))
        field = self._calibrated_theta(unit)
        d = calib.model_difference(resolve(m, base), unit, max_theta=field)
        txt = (f'Within the field the views cover (up to {math.degrees(field):.0f}° off axis), the library lens puts a ray up '
               f'to {d["max_px"]:.1f} px ({d["rms_px"]:.1f} px RMS, {d["max_deg"]:.2f}°) away from where this unit images it.')
        if self.truth is not None:
            t = resolve(m, calib.unit_lens(base, m, self.truth))
            e = calib.model_difference(unit, t, max_theta=field)
            txt += (f'\nAgainst the simulated truth: {e["rms_px"]:.2f} px RMS, {e["max_px"]:.2f} px max, centre '
                    f'{e["centre_px"]:.2f} px.')
        self.diff.setText(txt)
        self._sync()

    def _calibrated_theta(self, unit):
        r = self.result
        pts = np.concatenate([v.corners for v in r.views if v.used])
        s = unit.width / r.width
        _, th = unit.unproject((pts[:, 0] + 0.5) * s, (pts[:, 1] + 0.5) * s)
        return float(th.max())

    # ------------------------------------------------------------------ sources
    def _add(self, items):
        names = {n for n, _ in self.views}
        for n, img in items:
            k, base = 2, n
            while n in names:
                n, k = f'{base} ({k})', k + 1
            names.add(n)
            self.views.append((n, img))
        self.result = None
        self._fill_views()
        self._fill_result()
        self._coach_request()

    def add_images(self, paths=None):
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, 'Calibration images', os.path.expanduser('~'),
                                                    'Images (' + ' '.join('*' + e for e in cap.IMAGE_EXTS) + ')')
        items, bad = [], []
        for pth in paths or []:
            try:
                items.append((os.path.basename(pth), cap.load_image(pth)))
            except Exception as e:
                bad.append(f'{os.path.basename(pth)}: {e}')
        self.truth = None
        self._add(items)
        if bad:
            self.status.setText('Skipped ' + '; '.join(bad[:3]) + (f' and {len(bad) - 3} more' if len(bad) > 3 else ''))

    def add_folder(self, folder=None):
        folder = folder or QFileDialog.getExistingDirectory(self, 'Folder of calibration images')
        if folder:
            self.add_images([os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(cap.IMAGE_EXTS)])

    def add_video(self, path=None, every_s=0.5, max_frames=120):
        """Views from a video file: a frame every every_s seconds, at most max_frames (read in the background)."""
        if self.busy:
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, 'Calibration video', os.path.expanduser('~'),
                                                  'Videos (*.mp4 *.mkv *.avi *.mov *.webm *.ts);;All files (*)')
        if not path:
            return
        self._start(f'Reading {os.path.basename(path)}…')

        def work():
            try:
                fr = calib.frames_from_video(path, every_s, max_frames)
                stem = os.path.splitext(os.path.basename(path))[0]
                self.sig.done.emit(('frames', [(f'{stem} {n}', f) for n, f in fr], path))
            except Exception as e:
                self.sig.failed.emit(f'{type(e).__name__}: {e}\n{traceback.format_exc()}')
        threading.Thread(target=work, daemon=True).start()

    def clear_views(self):
        self.views = []
        self.result = None
        self.truth = None
        self.det = {}
        self._fill_views()
        self._fill_result()
        self._coach_request()

    def render_synthetic(self):
        c = self._camera()
        if self.busy or c is None:
            return
        p = self.ctx.store.project
        m, base = p.module_for(c), p.nominal_lens_for(c)
        seed = int(self.syn_seed.value())
        truth = calib.simulated_unit(m, base, seed=seed, f_pct=abs(self.syn_f.value()), pp_px=abs(self.syn_pp.value()))
        try:
            board, sq = self._board()
        except ValueError as e:
            self.status.setText(str(e))
            return
        n, sq = int(max(4, self.syn_n.value())), max(5.0, sq)
        self._start('Rendering…')

        def work():
            try:
                if calib.is_charuco(board):
                    v = calib.charuco_views(m, base, truth, board, n=n, seed=seed,
                                            progress=lambda f, t: self.sig.progress.emit(f, t))
                else:
                    v = calib.board_views(m, base, truth, board, sq, n=n, seed=seed,
                                          progress=lambda f, t: self.sig.progress.emit(f, t))
                self.sig.done.emit(('views', v, truth))
            except Exception as e:
                self.sig.failed.emit(f'{type(e).__name__}: {e}\n{traceback.format_exc()}')
        threading.Thread(target=work, daemon=True).start()

    def toggle_live(self):
        if self.live is not None:
            self.stop_live()
            return
        c = self._camera()
        m = self.ctx.store.project.module_for(c) if c is not None else None
        # a V4L2 device is asked for the camera's frame size (capture._open), not OpenCV's 640 × 480
        self.live = cap.LiveSource(self.live_spec.text().strip(),
                                   size=(m.width_px, m.height_px) if m is not None else None)
        self.live.start()
        self.live_timer.start()
        self.b_live.setText('Stop')

    def stop_live(self):
        if self.live is not None:
            self.live.stop()
            self.live = None
        self.live_timer.stop()
        if hasattr(self, 'b_live'):
            self.b_live.setText('Start')

    def _live_tick(self):
        ls = self.live
        if ls is None:
            return
        f = ls.latest()
        if ls.error:
            self.live_state.setText(ls.error)
        elif f is not None:
            self.live_state.setText(f'{ls.size[0]} × {ls.size[1]} · {ls.frames} frames')
            if not self._live_busy and time.monotonic() - self._live_last >= 0.5:
                self._live_detect(f)            # the board on the live frame, twice a second, in the background
            else:
                self.preview.set_view(f, getattr(self, '_live_corners', None), self._coverage(), 'live')

    def _live_detect(self, frame):
        try:
            board, _ = self._board()
        except ValueError:
            return
        self._live_busy = True
        self._live_last = time.monotonic()

        def work():
            det = None
            try:
                det = calib.detect_board(frame, board) if calib.is_charuco(board) else \
                    (lambda c: None if c is None else (c, np.arange(len(c))))(calib.find_board(frame, board))
            except Exception:               # noqa: BLE001 — a frame the detector cannot read: no board this time
                det = None
            self.sig.live_det.emit((frame, det))
        threading.Thread(target=work, daemon=True).start()

    def _live_det(self, out):
        self._live_busy = False
        frame, det = out
        self._live_corners = None if det is None else det[0]
        n = 0 if det is None else len(det[1])
        if self.live is None:
            return
        self.live_state.setText(f'{self.live_state.text().split(" · board")[0]} · board: '
                                + (f'{n} corners' if n else 'not found'))
        self.preview.set_view(frame, self._live_corners, self._coverage(), 'live')
        if det is not None and self.auto_grab.isChecked() and time.monotonic() - self._auto_last >= 1.0 \
                and self._adds_coverage(frame, det[0]):
            self._auto_last = time.monotonic()
            self.truth = None
            name = f'auto_{len(self.views) + 1:02d}'
            self.det[name] = det
            self._add([(name, frame)])

    def _coverage(self):
        return None if self.coach is None else self.coach['counts']

    def _adds_coverage(self, frame, corners) -> bool:
        """The corners fall in a coverage cell that has none yet (or fewer than 4 views were taken)."""
        if len(self.views) < 4 or self.coach is None:
            return True
        gy, gx = self.coach['counts'].shape
        h, w = frame.shape[:2]
        sx, sy = self.views[0][1].shape[1] / w, self.views[0][1].shape[0] / h
        if abs(sx - sy) > 1e-3:
            return False                    # another size than the views taken so far
        ix = np.clip((corners[:, 0] + 0.5) / w * gx, 0, gx - 1).astype(int)
        iy = np.clip((corners[:, 1] + 0.5) / h * gy, 0, gy - 1).astype(int)
        return bool((self.coach['counts'][iy, ix] == 0).any())

    def grab_view(self):
        f = self.live.latest() if self.live else None
        if f is None:
            self.status.setText('No live frame yet.')
            return
        self.truth = None
        self._add([(f'grab_{len(self.views) + 1:02d}', f)])

    # ------------------------------------------------------------------ coach
    def _coach_request(self):
        """Detect the board in the views the coach has not seen yet, then judge where corners are still missing
        (calib.coach_status: the live calibration coach's model) in the background."""
        self._coach_gen += 1
        c = self._camera()
        if not hasattr(self, 'coach_lbl'):
            return
        if not self.views or c is None:
            self.coach = None
            self.coach_lbl.setText('')
            return
        if self._coach_busy:
            return                          # the running pass sees a newer generation when it ends and goes again
        try:
            board, sq = self._board()
        except ValueError:
            return
        p = self.ctx.store.project
        m, base = p.module_for(c), p.lens_for(c)
        intr = resolve(m, base)
        views = list(self.views)
        have = dict(self.det)
        gen = self._coach_gen
        try:
            from ...core import calib_coach as CC
            need = CC.requirement(p, CC.CoachSettings())['deg']
        except Exception:                   # noqa: BLE001 — a scorecard that cannot be read: the default
            need = 0.1
        self._coach_busy = True
        self.coach_lbl.setText('Coach: looking for the board in the views…')

        def work():
            try:
                det = {}
                for name, img in views:
                    if name in have:
                        det[name] = have[name]
                        continue
                    det[name] = calib.detect_board(img, board, intr)
                h, w = views[0][1].shape[:2]
                found = [(d[0], d[1]) for n, d in det.items() if d is not None and
                         next(im for nn, im in views if nn == n).shape[:2] == (h, w)]
                st = calib.coach_status(found, board, intr, w, h, need_deg=need, square_mm=sq)
                self.sig.coach.emit((gen, det, st))
            except Exception as e:          # noqa: BLE001 — the coach is advice: a failure leaves the calibration alone
                self.sig.coach.emit((gen, {}, {'error': f'{type(e).__name__}: {e}'}))
        threading.Thread(target=work, daemon=True).start()

    def _coach_done(self, out):
        self._coach_busy = False
        gen, det, st = out
        if gen != self._coach_gen:
            self._coach_request()           # the views changed meanwhile: judge them again
            return
        if 'error' in st:
            self.coach_lbl.setText('Coach: ' + st['error'])
            return
        self.det.update(det)
        self.coach = st
        n = sum(1 for d in det.values() if d is not None)
        txt = f'{n} of {len(self.views)} views show the board. {st["text"]}'
        if st['views']:
            ok = st['locked']
            txt += (f' Rays pinned to {st["worst_deg"]:.2f}° (1σ, worst cell; the coach asks {st["need_deg"]:.2f}°)'
                    + (': enough.' if ok else '.'))
        self.coach_lbl.setText(txt)
        good = st.get('locked') and not st['missing']
        self.coach_lbl.setStyleSheet(f'color: {STATUS["good"] if good else STATUS["warning"]}')
        if self.result is None or not self.result.ok:
            r = self.vtable.currentRow()
            self._show_view(r if r >= 0 else 0)

    # ------------------------------------------------------------------ run
    def _start(self, text):
        self.busy = True
        self.bar.setValue(0)
        self.status.setText(text)
        self._sync()

    def run(self):
        c = self._camera()
        if self.busy or len(self.views) < 4 or c is None:
            return
        try:
            pat, sq = self._board()
        except ValueError as e:
            self.status.setText(str(e))
            return
        self.run_uid = c.uid
        p = self.ctx.store.project
        m, base = p.module_for(c), p.nominal_lens_for(c)
        views, sq = list(self.views), max(1.0, sq)
        serial = self.serial.text().strip()
        unit = calib.clean_unit_id(self.unit_id.text())
        src = 'synthetic' if self.truth is not None else ('live' if self.source.value() == 'live' else 'images')
        if calib.is_charuco(pat):
            src += ' · ChArUco'
        self._start('Finding the board…')

        def work():
            try:
                r = calib.calibrate(views, pat, sq, m, base, progress=lambda f, t: self.sig.progress.emit(f, t),
                                    serial=serial, source=src, unit_id=unit)
                self.sig.done.emit(('result', r, None))
            except Exception as e:
                self.sig.failed.emit(f'{type(e).__name__}: {e}\n{traceback.format_exc()}')
        threading.Thread(target=work, daemon=True).start()

    def _progress(self, f, t):
        self.bar.setValue(int(f * 1000))
        self.status.setText(t)

    def _done(self, out):
        self.busy = False
        self.bar.setValue(1000)
        kind, val, extra = out
        if kind == 'views':
            self.views = []
            self._add(val)
            self.truth = extra
            self.serial.setText(extra.get('serial', ''))
            self.status.setText(f'Rendered {len(val)} views of a simulated unit (focal {extra["fx"]:.1f} px, centre '
                                f'{extra["cx"]:.1f}, {extra["cy"]:.1f})')
        elif kind == 'frames':
            self.truth = None
            self._add(val)
            self.status.setText(f'{len(val)} frames from {os.path.basename(extra)}' if val else
                                f'No frames could be read from {os.path.basename(extra)}.')
        elif self.cam.currentData() != self.run_uid or self._camera() is None:
            # the camera is gone (or the list was rebuilt for another project): the result is not its lens
            self.result = None
            self.status.setText('The calibrated camera is no longer selected; the result was dropped.')
            self._fill_views()
            self._fill_result()
        else:
            self.result = val
            self.status.setText(val.message)
            self._fill_views()
            self._fill_result()
        self._sync()

    def _failed(self, m):
        self.busy = False
        self.status.setText('Failed: ' + m.splitlines()[0])
        print(m)
        self._sync()

    # ------------------------------------------------------------------ outputs
    def apply(self):
        r = self.result
        c = self._camera()
        if r is None or not r.ok or c is None or c.uid != self.run_uid:
            return
        rec = calib.clean_record(dict(r.record, serial=self.serial.text().strip() or r.record.get('serial', '')))
        unit = self.which_label(c, calib.clean_unit_id(self.unit_id.text()), self.ask_label)
        if unit is None:
            return
        rec.pop('unit_id', None)
        if unit:
            rec['unit_id'] = unit
        apply_calibrations(self.ctx, {c.uid: rec}, f'Calibrated the lens of {c.tag} ({rec["rms_px"]:.3f} px)')
        self._cam_changed()
        self.result = r
        self._fill_result()
        self.ctx.msg(f'{c.tag} now uses its own lens calibration', 5000)

    def which_label(self, c, unit: str, ask=None):
        """The unit id to store with a new calibration of camera c: the one typed when it agrees with the label of
        c's current calibration (or c has none); otherwise the user says which label is on the camera now. None:
        cancelled. ask: a stand-in for the question (tests): ask(old, new) -> 'new' | 'old' | None."""
        old = calib.clean_unit_id((c.calib or {}).get('unit_id'))
        if not old or not unit or old == unit:
            return unit or old
        if ask is not None:
            pick = ask(old, unit)
        else:
            box = QMessageBox(self)
            box.setWindowTitle('Which label?')
            box.setText(f'{c.tag}\'s current calibration was made on unit {old}; this one is entered for unit '
                        f'{unit}.\nWhich label is on the camera at {c.tag} now?')
            b_new = box.addButton(unit, QMessageBox.ButtonRole.AcceptRole)
            b_old = box.addButton(old, QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            pick = 'new' if box.clickedButton() is b_new else 'old' if box.clickedButton() is b_old else None
        if pick is None:
            return None
        if pick == 'old':
            self.unit_id.setText(old)
        return unit if pick == 'new' else old

    def save(self, path=None):
        r = self.result
        c = self._camera()
        if r is None or not r.ok or c is None:
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Save lens calibration', f'{c.tag}.yaml',
                                                  'OpenCV YAML (*.yaml);;Vantage JSON (*.json)')
        if not path:
            return
        rec = dict(r.record, serial=self.serial.text().strip() or r.record.get('serial', ''))
        if calib.clean_unit_id(self.unit_id.text()):
            rec['unit_id'] = calib.clean_unit_id(self.unit_id.text())
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(calib.to_opencv_yaml(rec, c.tag) if not path.lower().endswith('.json') else
                     calib.to_json(self.ctx.store.project, [_with_calib(c, rec)]))
        self.ctx.msg(f'Saved {path}')

    def closeEvent(self, e):
        self.stop_live()
        super().closeEvent(e)

    def done(self, r):
        self.stop_live()
        sd = self.screen_dlg
        if sd is not None and sd.window is not None:        # the board on the screen goes with the dialog
            sd.window.close()
        super().done(r)


def _with_calib(cam, rec):
    import copy
    c = copy.copy(cam)
    c.calib = calib.clean_record(rec)
    return c


def apply_calibrations(ctx, recs: dict, text: str):
    """Store unit calibrations {uid: record} on the cameras of the active variant (one undo step)."""
    def fn(p):
        for c in p.variant.cameras:
            if c.uid in recs:
                c.calib = calib.clean_record(recs[c.uid]) if recs[c.uid] else {}
    ctx.store.edit('variant', fn, text)
    ctx.analysis.request()


class ImportCalibDialog(VDialog):
    """Read calibration files and assign each unit calibration to a camera."""
    COLS = ['File', 'Name in file', 'Size', 'fx', 'cx', 'cy', 'Camera', 'Check']

    def __init__(self, ctx, paths, parent=None):
        super().__init__(parent, 'Import unit calibrations', 'OpenCV · ROS camera_info · Kalibr · JSON', (1080, 460))
        self.ctx = ctx
        self.records, errors = [], []
        for pth in paths:
            try:
                self.records += calib.read_file(pth)
            except Exception as e:
                errors.append(f'{os.path.basename(pth)}: {e}')
        cams = list(ctx.store.variant.cameras)
        self.cams = cams
        matched, _ = calib.match(self.records, cams)
        by_rec = {id(r): uid for uid, r in matched.items()}
        lay = QVBoxLayout(self.body)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.addWidget(label('Each calibration is matched to a camera by the name or topic in the file, the file name, or the '
                            'serial number. Change the camera where the match is wrong; leave it empty to skip one.',
                            muted=True, small=True, wrap=True))
        self.table = _table(self.COLS, stretch=7)
        self.table.setRowCount(len(self.records))
        self.combos = []
        for i, r in enumerate(self.records):
            vals = [os.path.basename(r.get('file', '')), r.get('hint', ''), f'{r["width"]} × {r["height"]}',
                    f'{r["fx"]:.2f}', f'{r["cx"]:.2f}', f'{r["cy"]:.2f}']
            for j, t in enumerate(vals):
                self.table.setItem(i, j, _cell(t, j >= 3))
            cb = QComboBox()
            cb.addItem('— skip —', '')
            for c in cams:
                cb.addItem(f'{c.tag} · {c.location or c.name}', c.uid)
            cb.setCurrentIndex(max(0, cb.findData(by_rec.get(id(r), ''))))
            cb.currentIndexChanged.connect(lambda _=0, k=i: self._check(k))
            self.table.setCellWidget(i, 6, cb)
            self.combos.append(cb)
            self._check(i)
        lay.addWidget(self.table, 1)
        self.err = label('\n'.join(errors), small=True, wrap=True)
        self.err.setStyleSheet(f'color: {STATUS["serious"]}')
        self.err.setVisible(bool(errors))
        lay.addWidget(self.err)
        self.hint.setText(f'{len(self.records)} calibration(s) in {len(paths)} file(s)')
        b_close = button('Cancel')
        b_close.clicked.connect(self.reject)
        self.b_ok = button('Apply', 'primary')
        self.b_ok.clicked.connect(self.apply)
        self.buttons.addWidget(b_close)
        self.buttons.addWidget(self.b_ok)
        self.b_ok.setEnabled(bool(self.records))

    def _check(self, i):
        uid = self.combos[i].currentData()
        c = self.ctx.store.cam(uid) if uid else None
        if c is None:
            self.table.setItem(i, 7, _cell('skipped', color=THEME.color('muted').name()))
            return
        p = self.ctx.store.project
        probs = calib.problems(self.records[i], p.module_for(c), p.nominal_lens_for(c))
        self.table.setItem(i, 7, _cell('; '.join(probs) if probs else 'fits this camera',
                                       color=STATUS['warning'] if probs else STATUS['good']))

    def assignments(self) -> dict:
        out = {}
        for r, cb in zip(self.records, self.combos):
            if cb.currentData():
                out[cb.currentData()] = r
        return out

    def apply(self):
        a = self.assignments()
        if not a:
            self.reject()
            return
        dup = len(a) < sum(1 for cb in self.combos if cb.currentData())
        if dup and QMessageBox.question(self, 'Import', 'Two calibrations are assigned to the same camera; the last one '
                                        'wins. Continue?') != QMessageBox.StandardButton.Yes:
            return
        tags = ', '.join(self.ctx.store.cam(u).tag for u in a)
        apply_calibrations(self.ctx, a, f'Imported unit calibrations for {tags}')
        self.ctx.msg(f'{len(a)} camera(s) now use their own lens calibration', 5000)
        self.accept()


# =========================================================================== lenses from a 360 stitcher project
class StitcherImportDialog(VDialog):
    """Each image's lens from a Hugin (.pto) or PTGui (.pts) project as a unit calibration of a camera, with the
    stitcher's angles between the cameras against the plan (shown, never applied)."""
    COLS = ['Image', 'Lens in the project', 'Size', 'f px', 'Fit max px', 'Camera', 'Check']

    def __init__(self, ctx, path, parent=None):
        from ...core import stitcher_lens as SL
        super().__init__(parent, 'Lenses from a 360 stitcher', os.path.basename(path), (1120, 600))
        self.ctx = ctx
        self.SL = SL
        p = ctx.store.project
        self.cams = list(ctx.store.variant.cameras)
        size = None
        if self.cams:
            m = p.module_for(self.cams[0])
            size = (m.width_px, m.height_px)
        self.proj, err = None, ''
        try:
            self.proj = SL.read(path, size)
        except (OSError, ValueError) as e:
            err = str(e)
        lay = QVBoxLayout(self.body)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.addWidget(label('Each image\'s lens is converted to the Kannala–Brandt model (the fit\'s largest error is '
                            'shown) and goes to the camera whose tag its file name contains, else in order. Change '
                            'the camera where the match is wrong; leave it empty to skip an image.', muted=True,
                            small=True, wrap=True))
        self.table = _table(self.COLS, stretch=6)
        lay.addWidget(self.table, 2)
        lay.addWidget(label('Angles between the cameras', bold=True))
        self.poses = label('', small=True, wrap=True)
        self.poses.setFont(mono(10))
        lay.addWidget(self.poses, 1)
        self.err = label(err, small=True, wrap=True)
        self.err.setStyleSheet(f'color: {STATUS["serious"]}')
        lay.addWidget(self.err)
        self.combos = []
        self.images = [] if self.proj is None else list(self.proj.images)
        asg = SL.assign(self.proj, self.cams) if self.proj is not None else {}
        self.table.setRowCount(len(self.images))
        for i, img in enumerate(self.images):
            fit = SL.kb_fit(img)[2] if img.usable else None
            vals = [img.name, f'{img.projection.replace("_", " ")} · {img.fov_deg:.2f}°', f'{img.width} × {img.height}',
                    f'{img.focal_px:.1f}' if img.usable else '–', f'{fit["max_px"]:.2f}' if fit else '–']
            for j, t in enumerate(vals):
                self.table.setItem(i, j, _cell(t, 3 <= j <= 4))
            cb = QComboBox()
            cb.addItem('— skip —', '')
            for c in self.cams:
                cb.addItem(f'{c.tag} · {c.location or c.name}', c.uid)
            cb.setCurrentIndex(max(0, cb.findData(asg.get(img.index, ''))) if img.usable else 0)
            cb.setEnabled(img.usable)
            cb.currentIndexChanged.connect(lambda _=0: self._refresh())
            self.table.setCellWidget(i, 5, cb)
            self.combos.append(cb)
        warn = [] if self.proj is None else list(self.proj.warnings)
        warn += [f'{img.name}: {n}' for img in self.images for n in img.notes]
        if warn and not err:
            self.err.setText('\n'.join(warn))
            self.err.setStyleSheet(f'color: {STATUS["warning"]}')
        self.err.setVisible(bool(self.err.text()))
        self.hint.setText('' if self.proj is None else
                          f'{"Hugin" if self.proj.kind == "hugin" else "PTGui"} project · {len(self.images)} images')
        b_close = button('Cancel')
        b_close.clicked.connect(self.reject)
        self.b_ok = button('Apply', 'primary')
        self.b_ok.clicked.connect(self.apply)
        self.buttons.addWidget(b_close)
        self.buttons.addWidget(self.b_ok)
        self._refresh()

    def assignment(self) -> dict:
        return {img.index: cb.currentData() for img, cb in zip(self.images, self.combos) if cb.currentData()}

    def _refresh(self):
        p = self.ctx.store.project
        asg = self.assignment()
        for i, img in enumerate(self.images):
            c = self.ctx.store.cam(asg.get(img.index)) if asg.get(img.index) else None
            if not img.usable or c is None:
                self.table.setItem(i, 6, _cell('skipped' if img.usable else '; '.join(img.notes) or 'not a lens',
                                               color=THEME.color('muted').name()))
                continue
            rec, _ = self.SL.to_record(img)
            probs = calib.problems(rec, p.module_for(c), p.nominal_lens_for(c))
            self.table.setItem(i, 6, _cell('; '.join(probs) if probs else 'fits this camera',
                                           color=STATUS['warning'] if probs else STATUS['good']))
        self.b_ok.setEnabled(bool(asg))
        if self.proj is None:
            self.poses.setText('')
            return
        pc = self.SL.pose_comparison(self.proj, self.cams, asg)
        lines = [f'{a} – {b}: stitcher {s:6.1f}°  plan {pl:6.1f}°  difference {d:+6.1f}°'
                 for (a, b), s, pl, d in ((x['cameras'], x['stitcher_deg'], x['plan_deg'], x['difference_deg'])
                                          for x in pc['pairs'])]
        if pc.get('cameras'):
            lines.append('After the one rotation that best lays the stitcher\'s axes on the plan\'s'
                         + (' (mirrored: the stitcher\'s yaw turns the other way)' if pc.get('mirrored') else '')
                         + ': ' + ', '.join(f'{x["camera"]} {x["axis_off_plan_deg"]:.1f}°' for x in pc['cameras']))
        lines.append('The stitcher\'s frame is arbitrary: only angles between cameras compare; poses are not applied.')
        self.poses.setText('\n'.join(lines))

    def apply(self):
        if self.proj is None:
            return
        asg = self.assignment()
        if len(set(asg.values())) < len(asg) and QMessageBox.question(
                self, 'Import', 'Two images are assigned to the same camera; the last one wins. Continue?') \
                != QMessageBox.StandardButton.Yes:
            return
        recs = self.SL.apply_records(self.proj, self.ctx.store.project, asg, self.ctx.store.variant)
        if not recs:
            self.reject()
            return
        tags = ', '.join(self.ctx.store.cam(u).tag for u in recs)
        apply_calibrations(self.ctx, recs, f'Lenses from {os.path.basename(self.proj.path)} for {tags}')
        self.ctx.msg(f'{len(recs)} camera(s) now use the stitcher\'s lens', 5000)
        self.accept()


def open_stitcher_import(window, path=None):
    """Calibrate ▸ Import lenses from a 360 stitcher…"""
    if not window.store.variant.cameras:
        window.msg('This variant has no cameras.')
        return None
    if not path:
        path, _ = QFileDialog.getOpenFileName(window, 'Lenses from a 360 stitcher project', os.path.expanduser('~'),
                                              'Stitcher projects (*.pto *.pts);;All files (*)')
    if not path:
        return None
    d = StitcherImportDialog(window.ctx, path, window)
    d.show()
    window._stitcher_dialog = d
    return d


# =========================================================================== camera labels
class CameraLabelsDialog(VDialog):
    """File ▸ Export ▸ Camera labels: edit each label's unit id, pick the sizes, save the A4 sheet."""
    COLS = ['Tag', 'Name', 'Unit id', 'Calibration names']

    def __init__(self, ctx, parent=None):
        super().__init__(parent, 'Camera labels', 'in place of serial numbers', (760, 480))
        self.ctx = ctx
        p, v = ctx.store.project, ctx.store.variant
        self.rows = CL.label_rows(p, v)
        lay = QVBoxLayout(self.body)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.addWidget(label('Every STURDeCAM31 reports the same placeholder serial, so a calibration is tied to a '
                            'camera by its label: the unit id printed on it (and in its QR code) is the one to enter '
                            'in the lens calibration. Edit an id to match a label already on a camera.', muted=True,
                            small=True, wrap=True))
        self.table = _table(self.COLS, stretch=1)
        self.table.setRowCount(len(self.rows))
        self.edits = []
        for i, r in enumerate(self.rows):
            self.table.setItem(i, 0, _cell(r['tag']))
            self.table.setItem(i, 1, _cell(r['name']))
            e = QLineEdit(r['unit_id'])
            e.setMaxLength(calib.UNIT_ID_MAX)
            e.setFont(mono(11))
            self.table.setCellWidget(i, 2, e)
            self.edits.append(e)
            self.table.setItem(i, 3, _cell(r['calibrated_unit'] or '–'))
        lay.addWidget(self.table, 1)
        r = QHBoxLayout()
        self.size_body = QCheckBox('Camera body (22 mm square)')
        self.size_cable = QCheckBox('Cable flag (60 × 20 mm)')
        for b in (self.size_body, self.size_cable):
            b.setChecked(True)
            r.addWidget(b)
        r.addStretch(1)
        lay.addLayout(r)
        self.store_ids = QCheckBox('Write these unit ids into the cameras\' lens calibrations (one undo step)')
        self.store_ids.setToolTip('Only cameras that have a lens calibration; the others take the id when they are '
                                  'calibrated')
        lay.addWidget(self.store_ids)
        self.hint.setText(f'{len(self.rows)} camera(s) · print at 100 %')
        b_close = button('Close')
        b_close.clicked.connect(self.reject)
        self.b_save = button('Save PDF…', 'primary')
        self.b_save.clicked.connect(self.save)
        self.buttons.addWidget(b_close)
        self.buttons.addWidget(self.b_save)
        self.b_save.setEnabled(bool(self.rows))

    def unit_ids(self) -> dict:
        return {r['tag']: calib.clean_unit_id(e.text()) or r['unit_id'] for r, e in zip(self.rows, self.edits)}

    def sizes(self) -> tuple:
        return tuple(k for k, b in (('body', self.size_body), ('cable', self.size_cable)) if b.isChecked())

    def save(self, path=None):
        p, v = self.ctx.store.project, self.ctx.store.variant
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Save camera labels', f'{p.name or "camera"}-labels.pdf',
                                                  'PDF (*.pdf)')
        if not path:
            return None
        ids = self.unit_ids()
        with open(path, 'wb') as fh:
            fh.write(CL.labels_pdf(p, v, ids, self.sizes() or ('body', 'cable')))
        if self.store_ids.isChecked():
            recs = {c.uid: dict(c.calib, unit_id=ids[c.tag]) for c in v.cameras
                    if c.calib and ids.get(c.tag) and c.calib.get('unit_id') != ids[c.tag]}
            if recs:
                apply_calibrations(self.ctx, recs, 'Unit ids from the camera labels for '
                                   + ', '.join(self.ctx.store.cam(u).tag for u in recs))
        self.ctx.msg(f'Saved {path}', 5000)
        return path


def open_camera_labels(window):
    """File ▸ Export ▸ Camera labels…"""
    if not window.store.variant.cameras:
        window.msg('This variant has no cameras.')
        return None
    d = CameraLabelsDialog(window.ctx, window)
    d.show()
    window._labels_dialog = d
    return d
