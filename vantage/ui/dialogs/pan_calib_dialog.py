"""Calibrate ▸ Lens calibration from a pan: one camera's own intrinsics without a board, from a video, a folder of
frames or the live stream of the camera turning slowly at distant scenery (core.pan_calib). Opened from the
Calibrate menu and from the lens calibration dialog's "Calibrate from a pan…" button.

The frames go through a PanCollector on a background job (the live stream: the newest frame every few hundred ms),
which keeps the useful ones; the coverage map shows which parts of the image have tracked features and what to do
next. Solve runs the bundle adjustment as a job of the window's JobManager; Apply stores the record on the camera as
one undo step (lens_calib_dialog.apply_calibrations). A synthetic source renders a pan through a known lens
(core.pan_synth) so the result can be compared with the truth."""
from __future__ import annotations

import json
import os
import threading

import numpy as np
from PyQt6.QtCore import Qt, QRectF, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLineEdit, QProgressBar, QSplitter,
                             QStackedWidget, QVBoxLayout, QWidget, QComboBox)

from ...core import calib, capture as cap, pan_calib as PC
from ..theme import STATUS, THEME, mono
from ..widgets import SegmentedControl, button, hline, label
from ..workspaces.install_ws import to_qimage
from .base import VDialog
from .lens_calib_dialog import _cell, _table, apply_calibrations

LOCK_NAMES = {'fx': 'Focal x', 'fy': 'Focal y', 'cx': 'Centre x', 'cy': 'Centre y', 'distortion': 'Distortion',
              'rays': 'Rays (all)'}
LIVE_EVERY_MS = 300                 # the live stream: the newest frame this often (when the last one is done)


class CoverageView(QWidget):
    """The newest frame with the coverage of the image by tracked features (green: tracked; amber: empty, inside the
    lens circle) and a caption."""

    def __init__(self):
        super().__init__()
        self.qimg = None
        self.cov = None
        self.inside = None
        self.caption = ''
        self.setMinimumSize(320, 240)

    def set_frame(self, img):
        if img is not None:
            small = img
            step = max(1, int(max(img.shape[:2]) // 640))
            if step > 1:
                small = np.ascontiguousarray(img[::step, ::step])
            self.qimg = to_qimage(small)
        self.update()

    def set_coverage(self, cov, inside, caption=''):
        self.cov, self.inside, self.caption = cov, inside, caption
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), THEME.color('canvas'))
        if self.qimg is None and self.cov is None:
            p.setPen(THEME.color('muted'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Choose a source, then read the pan')
            p.end()
            return
        aspect = (self.qimg.width() / self.qimg.height()) if self.qimg is not None else 1.25
        h = min(self.height() - 26, (self.width() - 8) / aspect)
        w = h * aspect
        r = QRectF((self.width() - w) / 2, 4, w, h)
        if self.qimg is not None:
            p.drawImage(r, self.qimg)
        if self.cov is not None:
            gy, gx = self.cov.shape
            for j in range(gy):
                for i in range(gx):
                    if self.inside is not None and not self.inside[j, i]:
                        continue
                    cell = QRectF(r.x() + i * w / gx, r.y() + j * h / gy, w / gx, h / gy)
                    if self.cov[j, i] > 0:
                        c = QColor(STATUS['good'])
                        c.setAlpha(int(30 + 50 * min(1.0, self.cov[j, i] / max(1.0, float(self.cov.max())))))
                    else:
                        c = QColor(STATUS['warning'])
                        c.setAlpha(70)
                    p.fillRect(cell, c)
            p.setPen(QPen(THEME.color('line'), 0.6))
            for i in range(1, gx):
                p.drawLine(int(r.x() + i * w / gx), int(r.y()), int(r.x() + i * w / gx), int(r.bottom()))
            for j in range(1, gy):
                p.drawLine(int(r.x()), int(r.y() + j * h / gy), int(r.right()), int(r.y() + j * h / gy))
        p.setPen(THEME.color('ink2'))
        p.setFont(QFont(p.font().family(), 9))
        p.drawText(QRectF(0, r.bottom() + 3, self.width(), 18), Qt.AlignmentFlag.AlignCenter, self.caption)
        p.end()


class PanCalibDialog(VDialog):
    def __init__(self, ctx, uid=None, parent=None):
        super().__init__(parent, 'Lens calibration from a pan', 'no board: distant scenery and a slow turn',
                         (1240, 760))
        self.ctx = ctx
        self.col = None              # the PanCollector of the frames read so far
        self.result = None
        self.truth = None            # the synthetic source's true lens (a record at the frames' resolution)
        self.run_uid = None          # the camera self.col / self.result belong to
        self.job = None
        self.live = None
        self._live_busy = False
        self._latest = None
        win = getattr(ctx, 'window', None)
        self.jobman = getattr(win, 'jobman', None)
        if self.jobman is None:
            from ..jobs import JobManager
            self.jobman = JobManager(ctx.store, self)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(2)
        split.addWidget(self._build_left())
        split.addWidget(self._build_centre())
        split.addWidget(self._build_right())
        split.setSizes([330, 520, 390])
        lay = QVBoxLayout(self.body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self.hint.setText('Pure-rotation bundle adjustment of SIFT tracks · cv::fisheye (Kannala–Brandt) model · '
                          'methods: docs/pan-calibration.md')
        b_close = button('Close')
        b_close.clicked.connect(self.reject)
        self.b_apply = button('Apply to camera', 'primary')
        self.b_apply.clicked.connect(self.apply)
        self.buttons.addWidget(b_close)
        self.buttons.addWidget(self.b_apply)
        self.poll = QTimer(self)
        self.poll.setInterval(250)
        self.poll.timeout.connect(self._poll)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(LIVE_EVERY_MS)
        self.live_timer.timeout.connect(self._live_tick)
        self._fill_cams(uid or (ctx.store.selected.uid if ctx.store.selected else None))
        self._cam_changed()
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
        ll.addWidget(label('How to record the pan', bold=True))
        ll.addWidget(label(PC.INSTRUCTIONS, small=True, wrap=True))
        ll.addSpacing(4)
        ll.addWidget(label('Source', bold=True))
        self.source = SegmentedControl([('file', 'Video'), ('folder', 'Folder'), ('stream', 'Stream'),
                                        ('synthetic', 'Synthetic')], 'file')
        self.source.changed.connect(self._source_changed)
        ll.addWidget(self.source)
        self.src_stack = QStackedWidget()
        for key in ('file', 'folder'):
            pg = QWidget()
            lp = QVBoxLayout(pg)
            lp.setContentsMargins(0, 4, 0, 0)
            r = QHBoxLayout()
            b = button('Video…' if key == 'file' else 'Folder…', None, 'file' if key == 'file' else 'folder')
            b.clicked.connect(self.choose_file if key == 'file' else self.choose_folder)
            r.addWidget(b)
            r.addStretch(1)
            lp.addLayout(r)
            lp.addWidget(label('A video is read at about four frames a second; a folder\'s images in name order.',
                               muted=True, small=True, wrap=True))
            lp.addStretch(1)
            self.src_stack.addWidget(pg)
        ps = QWidget()
        lv = QVBoxLayout(ps)
        lv.setContentsMargins(0, 4, 0, 0)
        lv.addWidget(label('The camera\'s stream (a V4L2 device, a GStreamer pipeline, an RTSP URL). Start it, turn '
                           'the camera, stop when the map is green.', muted=True, small=True, wrap=True))
        self.live_spec = QLineEdit()
        self.live_spec.setFont(mono(11))
        lv.addWidget(self.live_spec)
        r = QHBoxLayout()
        self.b_live = button('Start', None, 'camera-wide')
        self.b_live.clicked.connect(self.toggle_live)
        r.addWidget(self.b_live)
        r.addStretch(1)
        lv.addLayout(r)
        lv.addStretch(1)
        self.src_stack.addWidget(ps)
        py = QWidget()
        ly = QVBoxLayout(py)
        ly.setContentsMargins(0, 4, 0, 0)
        ly.addWidget(label('Renders a pan through a lens that differs from the library lens (focal length +1.5 %, '
                           'centre 15 px off, distortion a few %), so the result can be compared with the truth.',
                           muted=True, small=True, wrap=True))
        r = QHBoxLayout()
        b = button('Render and read', None, 'camera-wide')
        b.clicked.connect(self.read_synthetic)
        r.addWidget(b)
        r.addStretch(1)
        ly.addLayout(r)
        ly.addStretch(1)
        self.src_stack.addWidget(py)
        ll.addWidget(self.src_stack)
        self.src_label = label('', muted=True, small=True, wrap=True, mono_=True)
        ll.addWidget(self.src_label)
        ll.addStretch(1)
        self.status = label('', muted=True, small=True, wrap=True)
        ll.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        ll.addWidget(self.bar)
        r = QHBoxLayout()
        self.b_clear = button('Start again', None, 'minus')
        self.b_clear.clicked.connect(self.clear)
        r.addWidget(self.b_clear)
        r.addStretch(1)
        self.b_stop = button('Stop')
        self.b_stop.clicked.connect(self.stop_job)
        r.addWidget(self.b_stop)
        self.b_run = button('Solve', 'primary')
        self.b_run.clicked.connect(self.solve)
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
        h.addWidget(label('Coverage'))
        h.addStretch(1)
        h.addWidget(label('green: tracked features · amber: none yet (inside the lens circle)', muted=True,
                          small=True))
        cl.addLayout(h)
        self.view = CoverageView()
        cl.addWidget(self.view, 3)
        g = QGridLayout()
        g.setVerticalSpacing(2)
        self.stats = {}
        for i, (k, t) in enumerate((('frames', 'Frames kept'), ('cover', 'Image covered'), ('corners', 'Corners'),
                                    ('turn', 'Pan · tilt'), ('static', 'Left out as static'))):
            a = label(t, ink2=True)
            a.setFixedWidth(130)
            g.addWidget(a, i, 0)
            self.stats[k] = label('—', mono_=True)
            g.addWidget(self.stats[k], i, 1)
        g.setColumnStretch(2, 1)
        cl.addLayout(g)
        self.next = label('', small=True, wrap=True)
        cl.addWidget(self.next)
        return w

    def _build_right(self):
        w = QWidget()
        w.setObjectName('panel')
        rl = QVBoxLayout(w)
        rl.setContentsMargins(10, 6, 12, 8)
        rl.setSpacing(5)
        rl.addWidget(label('Result'))
        rl.addWidget(hline())
        self.summary = label('Not solved yet.', wrap=True)
        rl.addWidget(self.summary)
        self.advice = label('', small=True, wrap=True)
        rl.addWidget(self.advice)
        self.ptable = _table(['Parameter', 'Library', 'This unit', '±1σ', 'Difference'], stretch=4)
        rl.addWidget(self.ptable, 2)
        rl.addWidget(label('What the pan pins (1σ ray angle at the worst pixel)', small=True, ink2=True))
        self.otable = _table(['Indicator', '1σ °', 'Pinned'], stretch=0)
        rl.addWidget(self.otable, 1)
        self.diff = label('', muted=True, small=True, wrap=True)
        rl.addWidget(self.diff)
        r = QHBoxLayout()
        self.b_save = button('Save…', None, 'export', 'Write this calibration as OpenCV YAML or Vantage JSON')
        self.b_save.clicked.connect(self.save)
        r.addWidget(self.b_save)
        self.b_export = button('Result…', None, 'export', 'Write the whole result (errors, checks, advice) as JSON')
        self.b_export.clicked.connect(self.export_result)
        r.addWidget(self.b_export)
        r.addStretch(1)
        rl.addLayout(r)
        return w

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
        if self.busy:
            return
        c = self._camera()
        self.clear()
        if c is None:
            self.cam_info.setText('No camera in this variant.')
            self.b_apply.setText('Apply to camera')
            return
        p = self.ctx.store.project
        m, lens = p.module_for(c), p.nominal_lens_for(c)
        txt = f'{m.name} · {lens.name} ({lens.label or "lens"}) · {m.width_px} × {m.height_px} · starts from {lens.name}'
        if c.calib:
            txt += (f'\nNow: its own calibration ({c.calib.get("rms_px", 0):.3f} px, from '
                    f'{c.calib.get("source") or "?"})')
        self.cam_info.setText(txt)
        self.live_spec.setText((p.streams or {}).get(c.tag) or cap.default_spec(c.port, p))
        self.b_apply.setText(f'Apply to {c.tag}')

    @property
    def busy(self) -> bool:
        return (self.job is not None and self.job.active) or (self.live is not None and self.live.running)

    def _sync(self):
        has_cam = self._camera() is not None
        n = len(self.col.keyframes) if self.col is not None else 0
        self.b_run.setEnabled(not self.busy and has_cam and n >= 4)
        self.b_stop.setEnabled(self.busy)
        ok = self.result is not None and self.result.ok and has_cam
        self.b_apply.setEnabled(ok and not self.busy and self._camera().uid == self.run_uid)
        self.b_save.setEnabled(ok)
        self.b_export.setEnabled(self.result is not None)
        self.cam.setEnabled(not self.busy)

    def _source_changed(self, k):
        self.src_stack.setCurrentIndex({'file': 0, 'folder': 1, 'stream': 2, 'synthetic': 3}[k])
        if k != 'stream':
            self.stop_live()

    def _new_collector(self):
        c = self._camera()
        p = self.ctx.store.project
        self.col = PC.PanCollector(p.module_for(c), p.nominal_lens_for(c), PC.PanSettings())
        self.run_uid = c.uid
        self.result = None
        self.truth = None
        self._fill_result()

    def clear(self):
        if self.busy:
            return
        self.col = None
        self.result = None
        self.truth = None
        self._latest = None
        self.view.qimg = None
        self.view.set_coverage(None, None, '')
        self.src_label.setText('')
        self.status.setText('')
        self.bar.setValue(0)
        self._show_status()
        self._fill_result()
        self._sync()

    # ------------------------------------------------------------------ reading frames
    def choose_file(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, 'Video of the pan', os.path.expanduser('~'),
                                                  'Videos (*.mp4 *.mkv *.avi *.mov *.webm *.m4v);;All files (*)')
        if path:
            self.read(path)

    def choose_folder(self, folder=None):
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, 'Folder of the pan\'s frames', os.path.expanduser('~'))
        if folder:
            self.read(folder)

    def read(self, spec, frames=None, title='Reading the pan'):
        """Feed frames from spec (a video, a folder) or the given frames [(image, time_s)] to a new collector, as a
        background job; the coverage map follows."""
        if self.busy or self._camera() is None:
            return None
        self._new_collector()
        col = self.col
        self.src_label.setText(os.path.basename(spec) if spec else '')
        it_src = frames

        def work(progress, cancel):
            src = it_src if it_src is not None else PC.frames_from(spec, cancel=cancel)
            n = 0
            for item in src:
                if cancel():
                    break
                img, t = item
                r = col.add(img, t)
                self._latest = img
                n += 1
                progress(min(0.99, n / 200.0), f'frame {n}: {r["reason"]}')
            return n

        self.job = self.jobman.start(title, work, self._read_done, self._failed, kind='pan_calib_read', owner=self,
                                     on_progress=self._progress)
        self.poll.start()
        self._sync()
        return self.job

    def read_synthetic(self):
        """Render a pan through a known lens (core.pan_synth, 480 × 384) and read it."""
        if self.busy or self._camera() is None:
            return None
        from ...core import pan_synth as PS
        c = self._camera()
        p = self.ctx.store.project
        m, lens = p.module_for(c), p.nominal_lens_for(c)
        h = int(round(480 * m.height_px / m.width_px / 2)) * 2
        st = PS.SynthSettings(width=480, height=h)
        self._new_collector()
        col = self.col
        self.src_label.setText(f'synthetic: {st.frames} frames, {st.width} × {st.height}')
        holder = {}

        def work(progress, cancel):
            foot = PS.render(m, lens, st, progress=lambda f, t='': progress(0.6 * f, t))
            holder['truth'] = foot.record
            for i, (img, t) in enumerate(zip(foot.frames, foot.times)):
                if cancel():
                    break
                r = col.add(img, t)
                self._latest = img
                progress(0.6 + 0.4 * (i + 1) / len(foot.frames), f'frame {i + 1}: {r["reason"]}')
            return len(foot.frames)

        def done(n):
            self.truth = holder.get('truth')
            self._read_done(n)

        self.job = self.jobman.start('Rendering a synthetic pan', work, done, self._failed, kind='pan_calib_read',
                                     owner=self, on_progress=self._progress)
        self.poll.start()
        self._sync()
        return self.job

    def toggle_live(self):
        if self.live is not None and self.live.running:
            self.stop_live()
            return
        spec = self.live_spec.text().strip()
        if not spec or self._camera() is None or self.busy:
            return
        self._new_collector()
        self.src_label.setText(cap.mask(spec))
        m = self.ctx.store.project.module_for(self._camera())
        self.live = cap.LiveSource(spec, size=(m.width_px, m.height_px))     # a V4L2 device: the camera's size
        self.live.start()
        self._live_busy = False
        self._live_t0 = None
        self.live_timer.start()
        self.poll.start()
        self.b_live.setText('Stop')
        self._sync()

    def stop_live(self):
        self.live_timer.stop()
        if self.live is not None:
            self.live.stop(wait=False)
            self.live = None
        self.b_live.setText('Start')
        self._show_status()
        self._sync()

    def _live_tick(self):
        lv = self.live
        if lv is None:
            return
        if lv.error:
            self.status.setText(lv.error)
            self.stop_live()
            return
        if self._live_busy:
            return
        f = lv.latest()
        if f is None:
            return
        t = lv.stamp
        self._live_t0 = t if self._live_t0 is None else self._live_t0
        self._live_busy = True
        col = self.col

        def work():
            try:
                r = col.add(f, t - self._live_t0)
                self._latest = f
                self._live_text = r['reason']
            finally:
                self._live_busy = False
        threading.Thread(target=work, daemon=True, name='pan-calib-live').start()

    def stop_job(self):
        if self.job is not None and self.job.active:
            self.jobman.cancel(self.job)
        self.stop_live()

    def _progress(self, f, t):
        self.bar.setValue(int(1000 * f))
        self.status.setText(t)

    def _poll(self):
        self._show_status()
        if self._latest is not None:
            self.view.set_frame(self._latest)
            self._latest = None
        if not self.busy and self.job is None and self.live is None:
            self.poll.stop()

    def _show_status(self):
        col = self.col
        if col is None:
            for v in self.stats.values():
                v.setText('—')
            self.next.setText('')
            return
        try:
            s = col.status()
            inside = col.inside_cells()
        except (RuntimeError, ValueError, IndexError):        # read while the worker appends: next tick
            return
        self.stats['frames'].setText(f'{s["keyframes"]} of {s["frames_seen"]}')
        self.stats['cover'].setText(f'{100 * s["coverage_frac"]:.0f} %')
        self.stats['corners'].setText(f'{s["corners"]} of 4')
        self.stats['turn'].setText(f'{s["pan_deg"]:.0f}° · {s["tilt_deg"]:.0f}°')
        self.stats['static'].setText(f'{100 * s["static_frac"]:.1f} % of the image')
        tips = s['next'] or ['Enough: solve.']
        colour = STATUS['good'] if s['ready'] else STATUS['warning']
        self.next.setText(f'<span style="color:{colour}">{"Ready" if s["ready"] else "Not yet"}</span> · ' +
                          ' · '.join(tips))
        last = getattr(self, '_live_text', None) if self.live is not None else s['last'].get('reason')
        self.view.set_coverage(col.coverage(), inside, f'last frame: {last}' if last else '')
        self._sync()

    def _read_done(self, n):
        self.job = None
        self.bar.setValue(1000)
        self._poll()
        s = self.col.status() if self.col is not None else {}
        self.status.setText(f'Read {n} frames: {s.get("keyframes", 0)} kept.')
        self._sync()

    def _failed(self, m):
        self.job = None
        self.status.setText('Failed: ' + m.splitlines()[0])
        self._sync()

    # ------------------------------------------------------------------ solving
    def solve(self):
        if self.busy or self.col is None or len(self.col.keyframes) < 4:
            return None
        col = self.col
        self.result = None
        self._fill_result()

        def work(progress, cancel):
            return col.solve(progress=progress, cancel=cancel)

        self.job = self.jobman.start('Lens calibration from a pan', work, self._solved, self._failed,
                                     kind='pan_calib_solve', owner=self, on_progress=self._progress)
        self._sync()
        return self.job

    def _solved(self, res):
        self.job = None
        self.result = res
        self.bar.setValue(1000)
        self.status.setText(res.message)
        self._fill_result()
        self._sync()

    def _fill_result(self):
        r = self.result
        self.ptable.setRowCount(0)
        self.otable.setRowCount(0)
        if r is None:
            self.summary.setText('Not solved yet.')
            self.advice.setText('')
            self.diff.setText('')
            return
        self.summary.setText(r.message)
        self.advice.setText('\n'.join('• ' + a for a in r.advice) if r.advice else
                            ('No warnings.' if r.ok else ''))
        if not r.ok or not r.record:
            self.diff.setText('')
            return
        c = self._camera()
        m = self.ctx.store.project.module_for(c)
        s = m.width_px / float(r.record['width'])
        rows = r.rows
        self.ptable.setRowCount(len(rows))
        sig = dict(r.sigma)
        for i, row in enumerate(rows):
            key = row[0].split()[0]
            sc = s if key in ('fx', 'fy', 'cx', 'cy') else 1.0
            sd = f'{sig.get(key, float("nan")) * sc:.{5 if key.startswith("k") else 2}f}'
            for j, txt in enumerate((row[0], row[1], row[2], sd, row[3])):
                self.ptable.setItem(i, j, _cell(txt, j > 0))
        locks = r.observability.get('locks_deg', {})
        loose = set(r.observability.get('loose', []))
        self.otable.setRowCount(len(locks))
        for i, (k, v) in enumerate(locks.items()):
            self.otable.setItem(i, 0, _cell(LOCK_NAMES.get(k, k)))
            self.otable.setItem(i, 1, _cell(f'{v:.4f}', True))
            self.otable.setItem(i, 2, _cell('no' if k in loose else 'yes', False,
                                            STATUS['warning'] if k in loose else STATUS['good']))
        d = r.difference
        txt = (f'Against the library lens: up to {d.get("max_px", 0):.1f} px ({d.get("max_deg", 0):.2f}°), RMS '
               f'{d.get("rms_px", 0):.1f} px over the image (sensor pixels).') if d else ''
        if self.truth is not None:
            from ...core import pan_synth as PS
            fe = PS.field_error(self.truth, r.record)
            txt += (f'\nAgainst the simulated truth: up to {fe["max_px"]:.2f} px, RMS {fe["rms_px"]:.2f} px over the '
                    f'field ({r.record["width"]} × {r.record["height"]} frames).')
        self.diff.setText(txt)

    # ------------------------------------------------------------------ outputs
    def apply(self):
        r = self.result
        c = self._camera()
        if r is None or not r.ok or c is None or c.uid != self.run_uid:
            return
        serial = (c.calib or {}).get('serial', '')
        rec = calib.clean_record(dict(r.record, serial=serial))
        apply_calibrations(self.ctx, {c.uid: rec}, f'Calibrated the lens of {c.tag} from a pan ({rec["rms_px"]:.3f} px)')
        self.ctx.msg(f'{c.tag} now uses its own lens calibration (from a pan)', 5000)
        self._sync()

    def save(self, path=None):
        r = self.result
        c = self._camera()
        if r is None or not r.ok or c is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Save lens calibration', f'{c.tag}-pan.yaml',
                                                  'OpenCV YAML (*.yaml);;Vantage JSON (*.json)')
        if not path:
            return None
        from .lens_calib_dialog import _with_calib
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(calib.to_opencv_yaml(r.record, c.tag) if not path.lower().endswith('.json') else
                     calib.to_json(self.ctx.store.project, [_with_calib(c, r.record)]))
        self.ctx.msg(f'Saved {path}')
        return path

    def export_result(self, path=None):
        r = self.result
        c = self._camera()
        if r is None or c is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Save the pan calibration result', f'{c.tag}-pan-result.json',
                                                  'JSON (*.json)')
        if not path:
            return None
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(PC.to_doc(r, c.tag, self.src_label.text()), fh, indent=1, ensure_ascii=False)
        self.ctx.msg(f'Saved {path}')
        return path

    def closeEvent(self, e):
        self.stop_job()
        super().closeEvent(e)

    def done(self, r):
        self.stop_job()
        super().done(r)


def open_pan_calibration(window, uid=None):
    """Open the dialog over a main window (its Calibrate menu action and the lens calibration dialog's button)."""
    if not window.store.variant.cameras:
        window.msg('This variant has no cameras.')
        return None
    d = PanCalibDialog(window.ctx, uid, window)
    d.show()
    window._pan_calib_dialog = d
    return d
