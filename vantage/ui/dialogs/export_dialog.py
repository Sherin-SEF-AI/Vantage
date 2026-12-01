"""B7 · Export dialog with live preview."""
from __future__ import annotations

import json
import os

from PyQt6 import sip
from PyQt6.QtCore import Qt, QBuffer, QIODevice, QUrl, QTimer, QSize
from PyQt6.QtGui import QDesktopServices, QFont, QImage
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QLineEdit, QComboBox, QCheckBox,
                             QTabBar, QPlainTextEdit, QFileDialog, QScrollArea, QFrame, QPushButton, QMessageBox,
                             QSizePolicy)

from ...core import exporters as ex
from ...core.project import FRAME_PRESETS
from ...core.rules import blocks_export
from .. import icons
from ..theme import THEME, mono, sans, STATUS
from ..widgets import fit_width, label, button, SegmentedControl, hline, vline, StatusLine, ROW_H
from .base import VDialog

MENU_TO_FMT = {'bev_lut': 'bev_lut', 'mount_sheet_pdf': 'mount_sheet_pdf', 'report_html': 'report_html', 'report_pdf': 'report_pdf',
               'extrinsics_json': 'extrinsics_json', 'extrinsics_yaml': 'extrinsics_yaml', 'extrinsics_csv': 'extrinsics_csv',
               'opencv_yaml': 'opencv_yaml', 'ros2': 'ros2', 'jetson': 'jetson_json', 'img_viewport': 'viewport_png',
               'img_bev': 'bev_png', 'img_cams': 'camera_views_png', 'dxf': 'dxf', 'step': 'step'}
ICONS = {'Documents': 'report', 'Extrinsics': 'axes', 'Calibration and robotics': 'ecu', 'Datasets': 'layers',
         'Surround view': 'bowl', 'Images': 'bev', 'Research': 'density', 'AV stack': 'ecu',
         'Mount points': 'mount-zone'}
DEFAULT_ON = {'mount_sheet_pdf', 'report_html', 'extrinsics_json', 'ros2', 'jetson_json'}
PREVIEW_LANE = 'export-preview'     # the previews run one at a time in this JobManager lane (a newer one replaces a queued one)
PREVIEWS_KEPT = 24                  # previews kept for the dialog's life: a tab opened again shows at once


def _project_key(p) -> str:
    return os.path.abspath(p.path) if p.path else f'{p.name}@{p.created:.0f}'


def release_memory():
    """Give the memory a large export freed back to the system. Exporting every format took the window from 340 MB to
    2.1 GB, and none of it was still in use: about 900 MB stayed with the C allocator, freed but kept, until the window
    closed (glibc's malloc_trim returns it; elsewhere this does nothing)."""
    import gc
    gc.collect()
    try:
        import ctypes
        import ctypes.util
        name = ctypes.util.find_library('c')
        if name:
            ctypes.CDLL(name).malloc_trim(0)
    except (OSError, AttributeError):                # not glibc: nothing to do
        pass


def png_bytes(img: QImage) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, 'PNG')
    return bytes(buf.data())


class _ElidedLabel(QLabel):
    """A one-line name cut with … at the width it is given, the whole name in its tooltip: a long format name never
    pushes the list wider than its column (the format's file types beside it stay in view)."""

    def __init__(self, text):
        super().__init__(text)
        self.full = text
        self.setToolTip(text)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        t = self.fontMetrics().elidedText(self.full, Qt.TextElideMode.ElideRight, max(self.width(), 0))
        if t != self.text():
            self.setText(t)


class FormatRow(QWidget):
    def __init__(self, fmt, on, dlg):
        super().__init__()
        self.fmt = fmt
        self.dlg = dlg
        self.setFixedHeight(ROW_H + 1)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        h = QHBoxLayout(self)
        h.setContentsMargins(12, 0, 12, 0)
        h.setSpacing(8)
        self.cb = QCheckBox()
        self.cb.setChecked(on)
        self.cb.toggled.connect(lambda _: dlg.changed())
        ic = QLabel()
        ic.setPixmap(icons.pixmap(ICONS.get(fmt.group, 'file'), THEME.tok['ink2'], 12))
        self.t = _ElidedLabel(fmt.label)
        e = label(fmt.ext_label, muted=True, mono_=True, small=True)
        h.addWidget(self.cb)
        h.addWidget(ic)
        h.addWidget(self.t, 1)
        h.addWidget(e)
        self.selected = False

    def mousePressEvent(self, e):
        self.dlg.select(self.fmt.id)

    def paintEvent(self, e):
        if self.selected:
            from PyQt6.QtGui import QPainter
            p = QPainter(self)
            p.fillRect(self.rect(), THEME.color('sel'))
            p.fillRect(0, 0, 2, self.height(), THEME.color('ink'))
            p.end()


class ExportDialog(VDialog):
    def __init__(self, ctx, parent=None, preselect=None):
        p = ctx.store.project
        super().__init__(parent, 'Export', f'{p.name} · {p.variant.name}', (1210, 820))
        self.ctx = ctx
        self.images = {}
        self.lut = None
        self.current = None
        self.tab_ids = []          # the checked formats that have a preview tab (some write no file)
        pre = (MENU_TO_FMT.get(preselect) or (preselect if preselect in {f.id for f in ex.FORMATS} else None)) \
            if preselect else None
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        main = QHBoxLayout()
        main.setSpacing(0)
        # left: format list
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 8, 0, 8)
        ll.setSpacing(0)
        self.rows = {}
        for g in ex.GROUPS:
            gl = label(g, muted=True, small=True)
            gl.setContentsMargins(12, 8, 0, 2)
            ll.addWidget(gl)
            for f in ex.FORMATS:
                if f.group != g:
                    continue
                on = (f.id == pre) if pre else (f.id in DEFAULT_ON)
                r = FormatRow(f, on, self)
                ll.addWidget(r)
                self.rows[f.id] = r
        ll.addStretch(1)
        # 430 px, scaled with the UI (it was a fixed 355 px inside a scroll area that stood wider, so names were cut
        # off with no … and the room beside them stayed empty); a longer name is cut with … and shown whole on hover
        left.setMinimumWidth(THEME.px(430))
        # the list scrolls: with every format it is taller than a laptop screen, and the dialog must still fit
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setWidget(left)
        cap = THEME.px(560)
        fit_width(sc, cap)
        sc.setFixedWidth(min(max(left.minimumWidth(), left.minimumSizeHint().width()), cap) +
                         sc.verticalScrollBar().sizeHint().width())
        self.format_scroll = sc
        main.addWidget(sc)
        main.addWidget(vline())
        # right: preview
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.currentChanged.connect(self._tab)
        tw = QWidget()
        tw.setObjectName('base')
        tl = QHBoxLayout(tw)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.tabs)
        tl.addStretch(1)
        rl.addWidget(tw)
        ph = QHBoxLayout()
        ph.setContentsMargins(12, 4, 12, 4)
        self.path_lbl = label('', mono_=True, muted=True, small=True)
        self.size_lbl = label('', mono_=True, muted=True, small=True)
        ph.addWidget(self.path_lbl)
        ph.addWidget(self.size_lbl)
        ph.addStretch(1)
        ph.addWidget(label('Live preview · updates as options change', muted=True, small=True))
        rl.addLayout(ph)
        rl.addWidget(hline())
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(mono(12))
        self.preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        rl.addWidget(self.preview, 1)
        main.addWidget(right, 1)
        body.addLayout(main, 1)
        body.addWidget(hline())
        # options
        opts = QWidget()
        og = QGridLayout(opts)
        og.setContentsMargins(14, 8, 14, 8)
        og.setHorizontalSpacing(10)
        self.frame = QComboBox()
        for k, v in FRAME_PRESETS.items():
            if k != 'custom' or p.frame == 'custom':
                self.frame.addItem(v.replace('…', ''), k)
        self.frame.setCurrentIndex(max(0, self.frame.findData(p.frame)))
        self.frame.setFixedWidth(240)
        self.frame.currentIndexChanged.connect(lambda _: self.changed())
        self.units = SegmentedControl([('m', 'm'), ('mm', 'mm')], p.units, min_w=34)
        self.units.changed.connect(lambda _: self.changed())
        self.angles = SegmentedControl([('deg', 'deg'), ('rad', 'rad')], 'deg', min_w=40)
        self.angles.changed.connect(lambda _: self.changed())
        try:
            out = ex.default_out_dir(p)
        except ValueError:
            from ... import workdir                       # not saved yet: the working folder's project folder
            out = workdir.project_dir(p, workdir.get(self.ctx.settings), 'exports', ex._slug(p.variant.name))
        self.out = QLineEdit(self._initial_dir(p, out))
        self.out.setProperty('mono', True)
        self.out.textChanged.connect(lambda _: self.changed(fast=True))
        browse = button('Browse…')
        browse.clicked.connect(self._browse)
        self.open_after = QCheckBox('Open the folder when done')
        self.open_after.setChecked(ctx.settings.value('export/open_after', True, type=bool))
        og.addWidget(label('Frame', ink2=True), 0, 0)
        og.addWidget(self.frame, 0, 1)
        og.addWidget(label('URDF and TF always use REP 103.', muted=True, small=True), 1, 1)
        og.addWidget(label('Units', ink2=True), 0, 2)
        uw = QHBoxLayout()
        uw.addWidget(self.units)
        uw.addSpacing(10)
        uw.addWidget(self.angles)
        og.addLayout(uw, 0, 3)
        og.addWidget(label('Override for this export only.', muted=True, small=True), 1, 3)
        og.addWidget(label('Output folder', ink2=True), 0, 4)
        oh = QHBoxLayout()
        oh.addWidget(self.out, 1)
        oh.addWidget(browse)
        og.addLayout(oh, 0, 5)
        og.addWidget(self.open_after, 1, 5)
        og.setColumnStretch(5, 1)
        body.addWidget(opts)
        # footer
        iss = ctx.analysis.issues
        top = [i for i in iss if i.severity in ('critical', 'serious')]
        self.block = blocks_export(iss)
        if top:
            i = top[0]
            n = len(top)
            txt = f'{i.severity.capitalize()} · {n} open issue{"s" if n > 1 else ""}: {i.message}'
            if self.block:
                txt = 'Export is blocked while a camera floats. ' + txt
            self.hint.setText('')
            sl = StatusLine(i.severity, txt, wrap=False)
            self.hint.parentWidget().layout().insertWidget(0, sl, 1)
        c = button('Cancel', 'ghost')
        c.clicked.connect(self.reject)
        self.go = button('Export', 'primary')
        self.go.clicked.connect(self.do_export)
        self.buttons.addWidget(c)
        self.buttons.addWidget(self.go)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self._refresh_preview)
        self._preview_n = 0                 # bumped by every preview asked for: an older one's text is never shown
        self._preview_job = None
        self._previews = {}                 # (format, options, design) -> (path, text, size)
        self._own_jobs = None
        self.finished.connect(self._drop_preview)
        self.select(pre or 'extrinsics_json')
        self.changed()

    # ------------------------------------------------------------------
    def _initial_dir(self, p, default):
        """The last export folder when it was for this project and variant; for another variant of the same project, the
        folder beside it named after this variant (the layout default_out_dir uses); otherwise the default. Never a
        folder that holds another variant's files."""
        st = self.ctx.settings
        last = st.value('export/last_dir', '') or ''
        try:
            proj, vuid, vslug = json.loads(st.value('export/last_for', '') or '["", "", ""]')
        except (ValueError, TypeError):
            return default
        if not last or proj != _project_key(p):
            return default
        if vuid == p.variant.uid:
            return last
        last = os.path.normpath(last)
        if os.path.basename(last) == vslug:
            return os.path.join(os.path.dirname(last), ex._slug(p.variant.name))
        return default

    def opts(self, with_images=False):
        return ex.ExportOptions(frame=self.frame.currentData(), units=self.units.value(), angles=self.angles.value(),
                                out_dir=self.out.text().strip(), images=self.images if with_images else self.images,
                                issues=self.ctx.analysis.issues, worst_single=self.ctx.analysis.worst, lut=self.lut)

    def checked(self):
        return [f.id for f in ex.FORMATS if self.rows[f.id].cb.isChecked()]

    def changed(self, fast=False):
        ids = self.checked()
        n = 0
        p = self.ctx.store.project
        for fid in ids:
            n += len(ex._names(ex.format_by_id(fid), p, p.variant))
        self.go.setText(f'Export {n} file{"s" if n != 1 else ""}')
        self.go.setEnabled(n > 0 and not self.block)
        self.tabs.blockSignals(True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        self.tab_ids = []
        for fid in ids:
            names = ex._names(ex.format_by_id(fid), p, p.variant)
            if not names:
                continue                   # nothing to write (no visible cameras): no tab
            self.tabs.addTab(os.path.basename(names[0]) + (f' +{len(names) - 1}' if len(names) > 1 else ''))
            self.tabs.setTabData(self.tabs.count() - 1, fid)
            self.tab_ids.append(fid)
        self.tabs.blockSignals(False)
        if self.current in self.tab_ids:
            self.tabs.setCurrentIndex(self.tab_ids.index(self.current))
        self.timer.start()

    def select(self, fid):
        self.current = fid
        for k, r in self.rows.items():
            r.selected = k == fid
            r.update()
        ids = self.tab_ids
        if fid in ids:
            self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(ids.index(fid))
            self.tabs.blockSignals(False)
        self.timer.start()

    def _tab(self, i):
        fid = self.tabs.tabData(i)
        if fid:
            self.select(fid)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, 'Output folder', self.out.text())
        if d:
            self.out.setText(d)

    def _ensure_images(self, ids):
        """Render the images the selected formats need (viewport, bird's-eye, coverage, camera views)."""
        need_reports = any(i in ids for i in ('report_html', 'report_pdf'))
        w = self.ctx.window
        if 'bev_lut' in ids and self.lut is None and self.ctx.analysis.result is not None:
            from ...core.stitch import build_lut
            with self.ctx.analysis._lock:
                self.lut = build_lut(self.ctx.store.project, self.ctx.analysis.engine, self.ctx.analysis.result, res=0.02)
        if ('viewport_png' in ids or need_reports) and 'viewport' not in self.images:
            pane = w.viewarea.panes[0]
            img = pane.vp3d.grab_image() if pane.vp3d.isVisible() else None
            if img is None or img.isNull() or img.width() < 50:
                from ..scene import MainScene
                from ..viewport3d import SoftViewport
                sc = MainScene(self.ctx)
                vp = SoftViewport(sc)
                vp.resize(1600, 1000)
                vp.frame_box(*w.viewarea._bbox(), margin=0.82)
                img = vp.grab().toImage()
                vp.deleteLater()
            self.images['viewport'] = png_bytes(img)
        for key, mode in (('bev', 'bev'), ('coverage', 'coverage')):
            if (key == 'bev' and 'bev_png' in ids) or need_reports:
                if key not in self.images:
                    from ..planview import PlanView
                    pv = PlanView(self.ctx, mode, interactive=False)
                    pv.show_tooltip = False
                    pv.resize(1600, 1100)
                    pv.fit()
                    pv.label = 'Bird’s-eye · stitched' if mode == 'bev' else 'Coverage by best camera'
                    self.images[key] = png_bytes(pv.grab().toImage())
                    pv.deleteLater()
        if 'camera_views_png' in ids or need_reports:
            from ..camview import render_camera
            p = self.ctx.store.project
            for c in p.variant.cameras:
                if c.visible and f'cam:{c.uid}' not in self.images:
                    m = p.module_for(c)
                    wpx = 960
                    hpx = int(wpx * m.height_px / m.width_px)
                    with self.ctx.analysis._lock:
                        img, _ = render_camera(p, self.ctx.analysis.engine, c, wpx, hpx, self.ctx.analysis.result)
                    self.images[f'cam:{c.uid}'] = png_bytes(img)

    def _jobs(self):
        """The window's JobManager (the preview is in its job list), else one of the dialog's own."""
        jm = getattr(getattr(self.ctx, 'window', None), 'jobman', None)
        if jm is None:
            if self._own_jobs is None:
                from ..jobs import JobManager
                self._own_jobs = JobManager(self.ctx.store, self)
            jm = self._own_jobs
        return jm

    def _engine(self):
        """A share of the analysis engine for the preview's worker (its occlusion maps and geometry are reused),
        made here on the main thread; None: the preview makes its own."""
        win = getattr(self.ctx, 'window', None)
        try:
            if win is not None and hasattr(win, '_shared_engine'):
                return win._shared_engine()
            return self.ctx.analysis.engine.share()
        except Exception:                                        # noqa: BLE001 — the preview makes its own
            return None

    def _drop_preview(self, *_):
        """The dialog closed (or another preview was asked for): the preview in progress is let go, never shown."""
        self._preview_n += 1
        if self._preview_job is not None:
            self._jobs().forget(self._preview_job)
            self._preview_job = None

    def _show_preview(self, fid, path, text, size):
        self.path_lbl.setText(path)
        fmt = ex.format_by_id(fid)
        self.size_lbl.setText(f'   {ex._size_text(size)}' + ('   UTF-8 · LF' if fmt.kind == 'text' else ''))
        self.preview.setPlainText(text)

    def _refresh_preview(self):
        """The preview of the selected format. Some formats work their study out to preview it (the exposure
        metering, the rectification maps, the event cameras: 5 to 37 s), which froze the window: the preview now runs
        on a worker with a snapshot of the project, says it is being prepared meanwhile, and only the newest one asked
        for is ever shown. The images a format needs are drawn first, here (they are drawn with widgets)."""
        fid = self.current
        if fid is None:
            return
        self._drop_preview()
        n = self._preview_n
        fmt = ex.format_by_id(fid)
        try:
            if fid in ('viewport_png', 'bev_png', 'camera_views_png', 'bev_lut'):
                self._ensure_images([fid])
            opts = self.opts()
        except Exception as e:
            self._show_preview(fid, '', f'Preview failed: {e}', 0)
            return
        res = self.ctx.analysis.result
        key = (fid, opts.frame, opts.units, opts.angles, opts.out_dir, self.ctx.store.generation,
               self.ctx.store.revision, id(res), tuple(sorted(self.images)), id(self.lut))
        hit = self._previews.get(key)
        if hit is not None:
            self._show_preview(fid, *hit)
            return
        snap = self.ctx.store.project.snapshot()
        opts.images = dict(self.images)
        opts.issues = list(opts.issues or [])
        opts.engine = self._engine()
        self.path_lbl.setText('')
        self.size_lbl.setText('')
        self.preview.setPlainText(f'Preparing the preview of {fmt.label}…')
        dlg = self

        def work(progress, cancel):
            return ex.preview(fid, snap, res, opts)

        def done(out):
            if out is None or n != dlg._preview_n or sip.isdeleted(dlg):
                return                                  # cancelled, or an older preview than the one asked for
            dlg._preview_job = None
            dlg._previews[key] = tuple(out)
            while len(dlg._previews) > PREVIEWS_KEPT:
                dlg._previews.pop(next(iter(dlg._previews)))
            dlg._show_preview(fid, *out)

        def failed(msg):
            if n != dlg._preview_n or sip.isdeleted(dlg):
                return
            dlg._preview_job = None
            from ..pagebase import first_line
            dlg._show_preview(fid, '', f'Preview failed: {first_line(msg)}', 0)
        self._preview_job = self._jobs().start(f'Export preview · {fmt.label}', work, done, failed, owner=self,
                                               lane=PREVIEW_LANE, quiet=True)

    def do_export(self):
        ids = self.checked()
        if not ids:
            return
        out = self.out.text().strip()
        if not out:
            QMessageBox.warning(self, 'No output folder', 'Choose an output folder.')
            return
        self.go.setEnabled(False)
        self.go.setText('Exporting…')
        # the export runs here, on the main thread (its images are drawn with widgets): say so before it starts (the
        # button's new text was never painted) and show the busy cursor while it works
        from PyQt6.QtWidgets import QApplication
        self.go.repaint()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._ensure_images(ids)
            with self.ctx.analysis._lock:
                paths = ex.export(ids, self.ctx.store.project, self.ctx.analysis.result, self.opts(True))
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self.go.setEnabled(True)
            self.changed()
            QMessageBox.critical(self, 'Export failed', str(e))
            return
        QApplication.restoreOverrideCursor()
        release_memory()
        p = self.ctx.store.project
        self.ctx.settings.setValue('export/last_dir', out)
        self.ctx.settings.setValue('export/last_for', json.dumps([_project_key(p), p.variant.uid, ex._slug(p.variant.name)]))
        self.ctx.settings.setValue('export/open_after', self.open_after.isChecked())
        self.ctx.store.project.add_log('export', f'{len(paths)} files to {out}')
        self.ctx.msg(f'Exported {len(paths)} files to {out}', 6000)
        if self.open_after.isChecked():
            QDesktopServices.openUrl(QUrl.fromLocalFile(out))
        self.accept()
