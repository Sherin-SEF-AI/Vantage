"""A stitched view in the window (round 20): the 360 panorama, the views of the 3D bowl and the bird's-eye view of the
design, stitched from camera images with the remap tables of core.stitch_views.

StitchViewWidget shows one view at a time. Analysis ▸ 360 video stitch has it as "Stitched preview" (the synthetic
parking scene, the installation captures or live streams) and the Live rig page as its "Stitched" mode (the frames the
page receives).

- The view: a picker (the 360 panorama, the bowl's presets, the bird's-eye view), the panorama's width and the surface
  it is projected onto, the bowl view's field of view, and "Balance exposure". The choices belong to the project
  (analysis.stitch_views, one undo step each): a view whose settings were changed is saved there, and those are the
  views File ▸ Export writes. "Export tables…" writes the view shown, at its saved size, with the reference stitchers.
- The image: fitted to the widget or 1:1, wheel to zoom, drag to pan, double-click to fit again. The panorama can be
  looked around in (a pinhole view cut from it with one cv2.remap: drag to turn, wheel to zoom) or shown flat with its
  seams marked.
- The figures line: what the tables cover, show as the body and leave empty, the seams (camera pairs, azimuths), the
  build time, and how long a stitch takes (and the frame rate when live); a missing or stalled stream is named there
  and its camera's part of the view is greyed.
- The work: the tables (and the parking scene's renders) are built as a job of the window's job manager, in one lane
  so two views never build at once, with progress and Cancel; a result for a design that changed meanwhile is dropped
  and the tables are built again. Stitching runs on the widget's own worker thread, one frame at a time: a frame that
  comes while the last is still being stitched is skipped. The UI thread only paints and cuts the look-around view
  from the stitched panorama. A live view stitches at most LIVE_HZ times a second, less when a stitch takes longer."""
from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
import traceback
import weakref
from collections import deque

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPainter, QPen
from PyQt6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QProgressBar, QSizePolicy, QVBoxLayout,
                             QWidget)

from ..core import stitch_views as SV
from . import stitchview_sources as SRC
from .stitchview_sources import GREY, grey_out, missing_mask      # (Qt-free: the phone coach uses them too)
from .jobs import JobManager
from .store import Section as S, study
from .theme import THEME, mono
from .widgets import Note, ScrubSpinBox, SegmentedControl, ToggleSwitch, button, label

VIEWS = ([('pano', '360 panorama')] +
         [(f'bowl:{p}', 'Bowl · ' + p.replace('_', ' ')) for p in SV.BOWL_PRESETS] +
         [('bev', 'Bird\'s-eye')])
VIEW_LABEL = dict(VIEWS)
PANO_WIDTHS = (1024, 1280, 1536, 1920, 2560, 3840, 5120, 7680)
# the panorama's projection surface ('auto', saved by default, is the bowl when the project has a vehicle body)
SURFACES = [('bowl', 'Bowl (ground + wall)'), ('sphere', 'Sphere (seam distance)')]
SURFACE_TEXT = {'auto': 'automatic', 'bowl': 'bowl', 'sphere': 'sphere'}
PREVIEW_PANO_W = 1920               # px: the window's panorama tables are at most this wide (an export: as saved)
PREVIEW_BOWL_W = 1280               # px: … and a bowl view's (its aspect kept)
PREFS = {'shown': 'pano', 'balance': True, 'flat': False}   # analysis.stitch_views['window']: what the window shows
LANE = 'stitch_views'               # the job manager's lane: one view's tables are built at a time
LIVE_HZ = 10                        # a live view is stitched at most this often
LIVE_MAX_MS = 1000                  # … and at least once a second (a slow stitch stretches the interval up to this)
GAIN_EVERY = 15                     # live frames between two exposure-gain estimates (an estimate costs ~45 ms)
LOOK_MAX_W = 1024                   # px: the look-around view is cut at most this wide, then drawn to the widget
# what the tables read besides the view: the cameras with their modules, lenses and calibrations, the body, the rig
# parts, the housings, the bowl's shape (analysis.bowl) and the 360 study's cameras, centre and seam distance
DEPENDS = {S.VARIANT, S.LIBRARY, S.VEHICLE, S.RIG, S.HARDWARE, S.ANALYSIS, study('housings'), study('stitch360')}


# =========================================================================== the view model
def view_name(key: str) -> str:
    """The saved view's name of a picker key: 'pano', 'bev', 'bowl:front_left' -> 'bowl_front_left'."""
    return key.replace(':', '_')


def prefs_of(project) -> dict:
    """What the window shows (analysis.stitch_views['window']), checked: the view, Balance exposure, flat."""
    d = getattr(getattr(project, 'analysis', None), 'stitch_views', None)
    w = d.get('window') if isinstance(d, dict) else None
    w = w if isinstance(w, dict) else {}
    out = dict(PREFS)
    if w.get('shown') in VIEW_LABEL:
        out['shown'] = w['shown']
    for k in ('balance', 'flat'):
        if isinstance(w.get(k), bool):
            out[k] = w[k]
    return out


def spec_for(project, key: str) -> SV.ViewSpec:
    """The view a picker key shows: the saved view of that name and kind, else the preset (at its default size)."""
    kind = key.split(':', 1)[0]
    name = view_name(key)
    saved = next((v for v in SV.settings_of(project) if v.name == name and v.kind == kind), None)
    return saved if saved is not None else SV.preset(key)


def preview_spec(spec: SV.ViewSpec) -> SV.ViewSpec:
    """The view at the window's size: a panorama at most PREVIEW_PANO_W wide, a bowl view at most PREVIEW_BOWL_W
    (aspect kept); the bird's-eye view as saved."""
    d = spec.to_dict()
    if spec.kind == 'pano' and spec.width > PREVIEW_PANO_W:
        d['width'], d['height'] = PREVIEW_PANO_W, PREVIEW_PANO_W // 2
    elif spec.kind == 'bowl' and spec.width > PREVIEW_BOWL_W:
        d['height'] = int(round(spec.height * PREVIEW_BOWL_W / spec.width))
        d['width'] = PREVIEW_BOWL_W
    out = SV.ViewSpec.from_dict(d)
    out.name = spec.name
    return out


def surface_of(project, spec: SV.ViewSpec) -> str:
    """The surface a panorama is projected onto, 'bowl' or 'sphere' ('auto' resolved for the project)."""
    return SV.pano_surface(project, spec)


def needs_result(project, spec: SV.ViewSpec) -> bool:
    """Whether the view's tables read the analysis result (the bowl and bird's-eye views; a panorama on the bowl)."""
    return spec.kind != 'pano' or surface_of(project, spec) == 'bowl'


def seam_distance_text(project, spec: SV.ViewSpec) -> str:
    """Where a panorama on the sphere sets its seams: the view's own stitch_m, else the 360 study's."""
    from ..core import stitch360 as SC
    d = spec.params.get('stitch_m')
    d = float(SC.settings_of(project).stitch_m if d is None else d)
    return 'seams set far (at infinity)' if d <= 0 else f'seams set at {d:g} m'


def seams_text(lut, result=None, project=None) -> str:
    """'QR–MR −73.3°, MR–F −32.7°, …': a panorama's seams (pairs and azimuths), else the analysis seams round the
    body centre."""
    m = lut.meta or {}
    if lut.kind == 'pano':
        rows = [(s.get('pair', ''), s.get('azimuth_deg')) for s in m.get('seams') or []]
    elif result is not None:
        tag = {c.uid: c.tag for c in project.variant.cameras} if project is not None else {}
        rows = [(f'{tag.get(s.a, s.a)}–{tag.get(s.b, s.b)}', float(s.angle)) for s in result.seams]
    else:
        rows = []
    return ', '.join(f'{p} {a:+.1f}°'.replace('-', '−') if a is not None else p for p, a in rows)


def look_maps(pano_w, pano_h, out_w, out_h, yaw_deg, pitch_deg, hfov_deg) -> tuple:
    """cv2.remap maps (float32 x, y) that cut a pinhole view out_w × out_h, hfov_deg wide, looking at azimuth yaw_deg
    (to the left of forward) and elevation pitch_deg, from an equirectangular panorama pano_w × pano_h in the
    convention of core.stitch_views (column u: azimuth 180 − 360 (u + 0.5) / W, row v: elevation
    90 − 180 (v + 0.5) / H). x wraps round the panorama (remap it with BORDER_WRAP)."""
    f = (out_w / 2.0) / math.tan(math.radians(min(max(hfov_deg, 1.0), 179.0)) / 2.0)
    xs = (np.arange(out_w, dtype=np.float32) + 0.5 - out_w / 2.0)[None, :]
    ys = (np.arange(out_h, dtype=np.float32) + 0.5 - out_h / 2.0)[:, None]
    psi, th = math.radians(yaw_deg), math.radians(pitch_deg)
    d = np.array([math.cos(th) * math.cos(psi), math.cos(th) * math.sin(psi), math.sin(th)], np.float32)
    r = np.array([math.sin(psi), -math.cos(psi), 0.0], np.float32)                 # to the right of the view
    u = np.array([-math.sin(th) * math.cos(psi), -math.sin(th) * math.sin(psi), math.cos(th)], np.float32)  # r × d
    rx = f * d[0] + xs * r[0] - ys * u[0]
    ry = f * d[1] + xs * r[1] - ys * u[1]
    rz = f * d[2] + xs * r[2] - ys * u[2]
    az = np.degrees(np.arctan2(ry, rx))
    el = np.degrees(np.arctan2(rz, np.hypot(rx, ry)))
    mx = np.mod((180.0 - az) / 360.0 * pano_w - 0.5, pano_w).astype(np.float32)
    my = np.clip((90.0 - el) / 180.0 * pano_h - 0.5, 0, pano_h - 1).astype(np.float32)
    return mx, my


def look_view(pano: np.ndarray, yaw_deg, pitch_deg, hfov_deg, out_w, out_h, maps=None) -> np.ndarray:
    """The pinhole view cut from a panorama (see look_maps); maps: ones made before for the same arguments."""
    import cv2
    mx, my = maps if maps is not None else look_maps(pano.shape[1], pano.shape[0], out_w, out_h, yaw_deg, pitch_deg,
                                                      hfov_deg)
    return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def to_qimage(img: np.ndarray) -> QImage:
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        return QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    return QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


# =========================================================================== stitching off the UI thread
class _Relay(QObject):
    """Where the stitch workers hand their images to the main thread: one object for the application, never deleted,
    so a worker never emits on a widget the main thread may be deleting (as ui.jobs does)."""
    stitched = pyqtSignal(object, object)          # (weak reference to the widget, payload)

    def __init__(self):
        super().__init__()
        self.stitched.connect(self._deliver)

    @staticmethod
    def _deliver(ref, out):
        w = ref()
        if w is None or w._shut:
            return
        try:
            if sip.isdeleted(w):
                return
        except RuntimeError:
            return
        w._stitched(out)


_RELAY: _Relay | None = None


def _relay() -> _Relay:
    global _RELAY
    if _RELAY is None:
        _RELAY = _Relay()
    return _RELAY


class StitchWorker:
    """One thread that runs one stitch at a time. submit() hands it the next stitch unless one is still running (then
    the frame is skipped: `skipped` counts them); deliver(payload) is called on the worker thread with each result."""

    def __init__(self, deliver):
        self._deliver = deliver
        self._cv = threading.Condition()
        self._task = None
        self._thread = None
        self._stop = False
        self.busy = False
        self.done = 0
        self.skipped = 0

    def submit(self, task) -> bool:
        with self._cv:
            if self._stop:
                return False
            if self.busy:
                self.skipped += 1
                return False
            self._task, self.busy = task, True
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name='vantage-stitch')
                self._thread.start()
            self._cv.notify()
        return True

    def _run(self):
        while True:
            with self._cv:
                while self._task is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                task, self._task = self._task, None
            try:
                out = task()
            except Exception as e:                      # noqa: BLE001 — shown in the widget's status line
                out = {'error': f'{type(e).__name__}: {e}\n{traceback.format_exc()}'}
            with self._cv:
                self.busy = False
                self.done += 1
            try:
                self._deliver(out)
            except RuntimeError:                        # the application is ending
                pass

    def stop(self):
        with self._cv:
            self._stop = True
            self._task = None
            self._cv.notify_all()


# =========================================================================== the image
class StitchImage(QWidget):
    """The stitched image: fitted or 1:1, wheel to zoom about the cursor, drag to pan, double-click to fit. A panorama
    with `look` on is looked around in instead: a pinhole view cut from it (drag to turn, wheel to zoom)."""
    turned = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.arr = None
        self.qimg = None
        self.kind = ''
        self.seams = []                 # [(azimuth, 'QR–MR')] of a panorama
        self.empty = 'No image yet'
        self.fit = True
        self.scale = 1.0                # widget px per image px when not fitted
        self.centre = QPointF(0, 0)     # the image point at the widget's centre when not fitted
        self.look = False
        self.yaw, self.pitch, self.hfov = 0.0, 0.0, 90.0
        self._look_maps = None          # (key, maps) of the look-around view: made again only when it moves
        self._look = None               # ((key, id of the panorama), QImage) drawn last
        self.cuts = 0                   # how often the look-around maps were made (the tests count them)
        self._drag = None
        self.setMinimumSize(360, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip('Wheel: zoom · drag: pan · double-click: fit')

    # ---- content
    def set_image(self, arr, kind='', seams=()):
        same = self.arr is not None and arr is not None and arr.shape == self.arr.shape and kind == self.kind
        self.arr = arr
        self.qimg = to_qimage(arr) if arr is not None else None
        self.kind, self.seams = kind, list(seams)
        self._look = None                               # the maps stay (the same view), the new image is cut
        if not same:
            self.fit = True
        self._tip()
        self.update()

    def clear(self, text=None):
        self.arr = self.qimg = None
        if text:
            self.empty = text
        self.update()

    def looking(self) -> bool:
        return self.look and self.kind == 'pano' and self.arr is not None

    def set_look(self, on):
        self.look = bool(on)
        self._tip()
        self.update()

    def set_fit(self, fit=True):
        """Fit (True) or 1:1 (False), about the middle of what is shown now."""
        if self.arr is not None and not fit:
            self.centre = self._view_centre()
            self.scale = 1.0
        self.fit = bool(fit)
        self.update()

    def reset_look(self):
        self.yaw, self.pitch, self.hfov = 0.0, 0.0, 90.0
        self.update()
        self.turned.emit()

    def turn(self, dyaw=0.0, dpitch=0.0, dfov=0.0):
        self.yaw = (self.yaw + dyaw + 180.0) % 360.0 - 180.0
        self.pitch = min(85.0, max(-85.0, self.pitch + dpitch))
        self.hfov = min(120.0, max(20.0, self.hfov + dfov))
        self.update()
        self.turned.emit()

    def _tip(self):
        self.setToolTip('Drag: turn · wheel: zoom · double-click: look ahead' if self.looking() else
                        'Wheel: zoom · drag: pan · double-click: fit')

    # ---- geometry
    def _fit_scale(self) -> float:
        h, w = self.arr.shape[:2]
        return max(1e-3, min(self.width() / w, self.height() / h))

    def _view_centre(self) -> QPointF:
        if self.fit:
            h, w = self.arr.shape[:2]
            return QPointF(w / 2, h / 2)
        return QPointF(self.centre)

    def _scale(self) -> float:
        return self._fit_scale() if self.fit else self.scale

    def image_rect(self) -> QRectF:
        """Where the image is drawn, in widget px."""
        if self.arr is None:
            return QRectF()
        h, w = self.arr.shape[:2]
        s = self._scale()
        c = self._view_centre()
        return QRectF(self.width() / 2 - c.x() * s, self.height() / 2 - c.y() * s, w * s, h * s)

    def look_image(self) -> QImage | None:
        """The look-around view at the widget's aspect (at most LOOK_MAX_W wide), cut again only when it moved."""
        if not self.looking():
            return None
        ow = max(16, min(LOOK_MAX_W, self.width()))
        oh = max(16, int(round(ow * self.height() / max(1, self.width()))))
        H, W = self.arr.shape[:2]
        key = (W, H, ow, oh, round(self.yaw, 3), round(self.pitch, 3), round(self.hfov, 3))
        if self._look_maps is None or self._look_maps[0] != key:          # the view turned or the widget resized
            self._look_maps = (key, look_maps(W, H, ow, oh, self.yaw, self.pitch, self.hfov))
            self.cuts += 1
        if self._look is None or self._look[0] != (key, id(self.arr)):    # … or a new panorama came
            self._look = ((key, id(self.arr)),
                          to_qimage(look_view(self.arr, self.yaw, self.pitch, self.hfov, ow, oh, self._look_maps[1])))
        return self._look[1]

    # ---- painting
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), THEME.color('viewport'))
        p.setFont(mono(9))
        if self.qimg is None:
            p.setPen(THEME.color('muted'))
            p.drawText(self.rect().adjusted(12, 0, -12, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.empty)
            return
        if self.looking():
            img = self.look_image()
            p.drawImage(QRectF(self.rect()), img)
            side = 'left' if self.yaw > 0.5 else 'right' if self.yaw < -0.5 else 'ahead'
            txt = (f'{abs(self.yaw):.0f}° {side} · {self.pitch:+.0f}° · {self.hfov:.0f}° wide'
                   if side != 'ahead' else f'ahead · {self.pitch:+.0f}° · {self.hfov:.0f}° wide')
            self._caption(p, txt.replace('-', '−'))
            return
        r = self.image_rect()
        p.drawImage(r, self.qimg)
        if self.kind == 'pano':
            # the seams at the top, the azimuths along the bottom (+180° at the left, forward in the middle), each on a
            # backing in the panel's colour: the image under them is often black (no camera sees the sky)
            fm = p.fontMetrics()
            top = max(r.top(), 0.0)
            for az, name in self.seams:
                x = r.left() + r.width() * (((180.0 - az) % 360.0) / 360.0)
                p.setPen(QPen(THEME.color('ink'), 1))
                p.drawLine(QPointF(x, top), QPointF(x, top + 22))
                self._tag(p, QRectF(x + 3, top + 2, fm.horizontalAdvance(name) + 8, 15), name, 'ink')
            y = min(r.bottom(), self.height()) - 17
            for a in range(-135, 136, 45):
                x = r.left() + r.width() * ((180 - a) / 360.0)
                t = f'{a:+d}°'.replace('-', '−')
                w = fm.horizontalAdvance(t) + 8
                self._tag(p, QRectF(x - w / 2, y, w, 15), t, 'ink2')

    @staticmethod
    def _tag(p, box, text, ink):
        bg = THEME.color('panel')
        bg.setAlpha(190)
        p.fillRect(box, bg)
        p.setPen(THEME.color(ink))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _caption(self, p, text):
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text) + 12
        box = QRectF(8, self.height() - 24, w, 18)
        bg = THEME.color('panel')
        bg.setAlpha(200)
        p.fillRect(box, bg)
        p.setPen(THEME.color('ink'))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    # ---- mouse
    def wheelEvent(self, e):
        if self.arr is None:
            return
        steps = e.angleDelta().y() / 120.0
        if self.looking():
            self.turn(dfov=-5.0 * steps)
            return
        pos = e.position()
        s0 = self._scale()
        c0 = self._view_centre()
        under = QPointF(c0.x() + (pos.x() - self.width() / 2) / s0, c0.y() + (pos.y() - self.height() / 2) / s0)
        s1 = min(16.0, max(0.05, s0 * (1.15 ** steps)))
        self.fit, self.scale = False, s1
        self.centre = QPointF(under.x() - (pos.x() - self.width() / 2) / s1,
                              under.y() - (pos.y() - self.height() / 2) / s1)
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.arr is not None:
            self._drag = (e.position(), self._view_centre(), self.yaw, self.pitch)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        p0, c0, yaw0, pitch0 = self._drag
        d = e.position() - p0
        if self.looking():
            per = self.hfov / max(1, self.width())
            self.yaw, self.pitch = yaw0, pitch0
            self.turn(dyaw=d.x() * per, dpitch=d.y() * per)
            return
        s = self._scale()
        self.fit, self.scale = False, s
        self.centre = QPointF(c0.x() - d.x() / s, c0.y() - d.y() / s)
        self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, e):
        if self.looking():
            self.reset_look()
        else:
            self.fit = True
            self.update()


# =========================================================================== the widget
class StitchViewWidget(QWidget):
    """One stitched view of the design with its controls, its figures line and its background work (see the module's
    docstring). sources: [(key, label)] of the image sources offered (stitchview_sources.SOURCES; with
    stitchview_sources.LIVE_SOURCE when live_frames is given). live_frames() -> ({uid: RGB or grey frame}, [tags of
    streams that are missing or stalled]) is called up to LIVE_HZ times a second while the live source shows."""
    image_ready = pyqtSignal()          # a stitched image is shown
    tables_ready = pyqtSignal()         # tables for the view as it is now are held

    def __init__(self, ctx, sources=None, live_frames=None, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.live_frames = live_frames
        self.sources = list(sources or (SRC.SOURCES + ([SRC.LIVE_SOURCE] if live_frames is not None else [])))
        self.source = self.sources[0][0]
        self.lut = None                 # the tables shown (core.stitch.StitchLUT) …
        self.live = None                # … their fast stitcher (stitch_views.live_stitcher)
        self.lut_key = None             # … and what they were built for (current_key())
        self.seams = ''                 # the seams as text
        self.images = {}                # the still images stitched (the parking scene or the captures)
        self.image = None               # the stitched image shown (RGB)
        self._img_balance = None        # … stitched with Balance exposure on or off
        self.figs = None               # stitch_views.figures of the tables
        self.build_s = None
        self.stitch_ms = None
        self.fps = None
        self.missing = []               # tags of the live streams missing or stalled in the image shown
        self.status_text = ''
        self.error = ''
        self.dropped = 0                # builds whose result was dropped because the design changed meanwhile
        self.exported = []              # the files the last "Export tables…" wrote
        self.job = None
        self._export_job = None
        self._gen = 0                   # bumped by every table set taken: a stitch made on older tables is dropped
        self._frame_n = 0
        self._times = deque(maxlen=12)  # when the last live images arrived (the frame rate)
        self._masks = {}                # frozenset(missing uids) -> mask, for the tables held
        self._shut = False
        self._syncing = False
        self._conns = []
        self._ref = weakref.ref(self)
        self._relay = _relay()
        self.worker = StitchWorker(lambda out, ref=self._ref, relay=self._relay: relay.stitched.emit(ref, out))
        win = getattr(ctx, 'window', None)
        self.jobs = getattr(win, 'jobman', None) or JobManager(getattr(ctx, 'store', None), self)
        self._build()
        self.timer = QTimer(self)               # a build, a moment after the last change
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.rebuild)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(int(1000 / LIVE_HZ))
        self.live_timer.timeout.connect(self._live_tick)
        self._listen(ctx.store.changed, self._store_changed)
        self._listen(ctx.store.project_replaced, self._project_replaced)
        an = getattr(ctx, 'analysis', None)
        if an is not None and hasattr(an, 'finished'):
            self._listen(an.finished, self._analysis_finished)
        self._listen(THEME.changed, self._theme_changed)
        self._sync_controls()

    def _listen(self, signal, slot):
        signal.connect(slot)
        self._conns.append((signal, slot))

    # ------------------------------------------------------------------ layout
    def _build(self):
        # three short rows of controls (the 360 page gives the widget about 590 px), the image, the figures line, and a
        # footer with the status, the build's progress and Cancel, Save image and Export tables
        self.setObjectName('panel')
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)

        def combo(tip):
            cb = QComboBox()
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            cb.setToolTip(tip)
            return cb

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(label('View', ink2=True))
        self.cb_view = combo('The 360 panorama, a view of the 3D bowl from one of its presets, or the bird\'s-eye view')
        for k, t in VIEWS:
            self.cb_view.addItem(t, k)
        self.cb_view.activated.connect(lambda i: self.set_view(self.cb_view.itemData(i)))
        row.addWidget(self.cb_view)
        self.src_label = label('Images', ink2=True)
        row.addWidget(self.src_label)
        self.cb_source = combo('What is stitched: the synthetic parking scene rendered through every camera\'s lens, '
                               'the installation check\'s captures, or the live streams')
        for k, t in self.sources:
            self.cb_source.addItem(t, k)
        self.cb_source.activated.connect(lambda i: self.set_source(self.cb_source.itemData(i)))
        self.src_label.setVisible(len(self.sources) > 1)
        self.cb_source.setVisible(len(self.sources) > 1)
        row.addWidget(self.cb_source)
        row.addStretch(1)
        self.seg_fit = SegmentedControl([('fit', 'Fit'), ('one', '1:1')], 'fit')
        self.seg_fit.setToolTip('Fit the image to the view, or show it pixel for pixel (wheel to zoom, drag to pan)')
        self.seg_fit.changed.connect(lambda k: self.img.set_fit(k == 'fit'))
        row.addWidget(self.seg_fit)
        lay.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.pano_box = QWidget()
        pl = QHBoxLayout(self.pano_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        pl.addWidget(label('Width', ink2=True))
        self.cb_width = combo(f'The panorama\'s saved size (the export\'s); the window stitches it at most '
                              f'{PREVIEW_PANO_W} px wide')
        for w in PANO_WIDTHS:
            self.cb_width.addItem(f'{w} × {w // 2}', w)
        self.cb_width.activated.connect(lambda i: self.set_width(self.cb_width.itemData(i)))
        pl.addWidget(self.cb_width)
        pl.addWidget(label('Projection', ink2=True))
        self.seg_surface = SegmentedControl(SURFACES, SURFACES[0][0])
        self.seg_surface.setToolTip('What the panorama is projected onto. Bowl: the 3D bowl\'s floor and wall (the '
                                    'ground near the car lines up; the sphere above the rim), the default with a '
                                    'vehicle body. Sphere: one distance all round, where the 360 study sets its seams '
                                    '(Analysis ▸ 360 video stitch ▸ Seams set at).')
        self.seg_surface.changed.connect(self.set_surface)
        pl.addWidget(self.seg_surface)
        row.addWidget(self.pano_box)
        self.bowl_box = QWidget()
        bl = QHBoxLayout(self.bowl_box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(6)
        bl.addWidget(label('Field of view', ink2=True))
        self.f_fov = ScrubSpinBox('', 'plain', 0, '°', step=5, width=72)
        self.f_fov.setRange(20, 170)
        self.f_fov.setToolTip('The bowl view\'s horizontal field of view (20–170°)')
        self.f_fov.committed.connect(self.set_hfov)
        bl.addWidget(self.f_fov)
        row.addWidget(self.bowl_box)
        row.addStretch(1)
        lay.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.sw_look = ToggleSwitch('Look around')
        self.sw_look.setToolTip('Look around in the panorama (drag to turn, wheel to zoom); off: the flat panorama '
                                'with its seams marked')
        self.sw_look.toggled.connect(lambda on: self.set_flat(not on))
        row.addWidget(self.sw_look)
        self.sw_balance = ToggleSwitch('Balance exposure')
        self.sw_balance.setToolTip('Even out the cameras\' exposure from the pixels they share (Brown–Lowe gains, as '
                                   'the reference stitchers do with --balance)')
        self.sw_balance.toggled.connect(self.set_balance)
        row.addWidget(self.sw_balance)
        self.l_seam_d = label('', muted=True, small=True)
        self.l_seam_d.setToolTip('Where the panorama on the sphere sets its seams: the 360 study\'s seam distance '
                                 '(Analysis ▸ 360 video stitch ▸ Seams set at)')
        row.addWidget(self.l_seam_d)
        row.addStretch(1)
        lay.addLayout(row)

        self.img = StitchImage()
        lay.addWidget(self.img, 1)
        self.figures_line = Note('', small=True, ink2=True)
        self.figures_line.setFont(mono(9))
        lay.addWidget(self.figures_line)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.status = Note('', small=True, muted=True)
        row.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedSize(100, 6)
        self.progress.setVisible(False)
        row.addWidget(self.progress)
        self.b_cancel = button('Cancel', None, None, 'Stop building the tables')
        self.b_cancel.clicked.connect(lambda *_: self.cancel())
        self.b_cancel.setVisible(False)
        row.addWidget(self.b_cancel)
        self.b_save = button('Save image…', None, None, 'Save the stitched image as PNG (the whole view, also while '
                                                        'you look around in the panorama)')
        self.b_save.clicked.connect(lambda *_: self.save_image())
        row.addWidget(self.b_save)
        self.b_tables = button('Export tables…', None, 'export',
                               'Write this view\'s remap tables at its saved size (vantage.view_lut/1) with the '
                               'reference stitchers into a folder. File ▸ Export writes every saved view.')
        self.b_tables.clicked.connect(lambda *_: self.export_tables())
        row.addWidget(self.b_tables)
        lay.addLayout(row)

    # ------------------------------------------------------------------ settings (analysis.stitch_views)
    @property
    def prefs(self) -> dict:
        return prefs_of(self.ctx.store.project)

    @property
    def shown(self) -> str:
        return self.prefs['shown']

    def spec(self) -> SV.ViewSpec:
        """The view shown, as saved (its export size)."""
        return spec_for(self.ctx.store.project, self.shown)

    def preview(self) -> SV.ViewSpec:
        """The view shown, at the window's size."""
        return preview_spec(self.spec())

    def _edit(self, text, prefs=None, view=None) -> bool:
        """One undo step on analysis.stitch_views: the window's choices (prefs) and/or the shown view's settings
        (view: top-level keys, and 'params' merged), the view saved if it was not yet."""
        if self._syncing:
            return False
        p = self.ctx.store.project
        old = p.analysis.stitch_views if isinstance(p.analysis.stitch_views, dict) else {}
        new = copy.deepcopy(old)
        pr = prefs_of(p)
        pr.update(prefs or {})
        new['window'] = pr
        if view:
            key = pr['shown']
            views = SV.settings_of(p)
            name, kind = view_name(key), key.split(':', 1)[0]
            i = next((k for k, v in enumerate(views) if v.name == name and v.kind == kind), None)
            if i is None:
                if len(views) >= SV.MAX_VIEWS:
                    self._say(f'At most {SV.MAX_VIEWS} views are saved: remove one first.')
                    self._sync_controls()
                    return False
                views.append(SV.preset(key))
                i = len(views) - 1
            d = views[i].to_dict()
            for k, v in view.items():
                if k == 'params':
                    d['params'] = dict(d.get('params') or {}, **v)
                else:
                    d[k] = v
            spec = SV.ViewSpec.from_dict(d)
            spec.name = views[i].name
            views[i] = spec
            new.update(SV.settings_doc(views))
        if new == old:
            self._sync_controls()
            return False

        def fn(proj):
            proj.analysis.stitch_views = new
        self.ctx.store.edit_study('stitch_views', fn, f'Stitched view · {text}')
        return True

    def set_view(self, key) -> bool:
        if key not in VIEW_LABEL:
            return False
        return self._edit(f'show {VIEW_LABEL[key]}', prefs={'shown': key})

    def set_balance(self, on) -> bool:
        return self._edit(f'balance exposure {"on" if on else "off"}', prefs={'balance': bool(on)})

    def set_flat(self, flat) -> bool:
        return self._edit('flat panorama' if flat else 'look around in the panorama', prefs={'flat': bool(flat)})

    def set_width(self, width) -> bool:
        w = int(width)
        return self._edit(f'panorama {w} px wide', view={'width': w, 'height': w // 2})

    def set_surface(self, surface) -> bool:
        """Project the panorama onto 'bowl' or 'sphere' (no edit when it already is, 'auto' included)."""
        spec = self.spec()
        if spec.kind != 'pano' or surface not in SURFACE_TEXT or surface == spec.params.get('surface') or (
                surface != 'auto' and surface == surface_of(self.ctx.store.project, spec)):
            self._sync_controls()
            return False
        return self._edit(f'panorama on the {SURFACE_TEXT[surface]}', view={'params': {'surface': surface}})

    def set_hfov(self, deg) -> bool:
        return self._edit(f'{VIEW_LABEL[self.shown]} {float(deg):g}° wide', view={'params': {'hfov_deg': float(deg)}})

    def set_source(self, key) -> bool:
        """The images stitched (not saved with the project: it is about the hardware at hand, not the design)."""
        if key not in dict(self.sources) or key == self.source:
            return False
        if self.source == 'live':
            self._release_live()
        self.source = key
        i = self.cb_source.findData(key)
        if i >= 0 and self.cb_source.currentIndex() != i:
            self.cb_source.setCurrentIndex(i)
        self.images = {}
        self.missing = []
        self._frame_n = 0
        self._times.clear()
        self.schedule()
        self._live_state()
        return True

    def _sync_controls(self):
        p = self.ctx.store.project
        pr = prefs_of(p)
        spec = spec_for(p, pr['shown'])
        was, self._syncing = self._syncing, True
        try:
            self.cb_view.setCurrentIndex(max(0, self.cb_view.findData(pr['shown'])))
            self.sw_balance.setChecked(pr['balance'])
            self.sw_look.setChecked(not pr['flat'])
            self.pano_box.setVisible(spec.kind == 'pano')
            self.sw_look.setVisible(spec.kind == 'pano')
            self.bowl_box.setVisible(spec.kind == 'bowl')
            if spec.kind == 'pano':
                i = self.cb_width.findData(spec.width)
                if i < 0:
                    self.cb_width.addItem(f'{spec.width} × {spec.width // 2}', spec.width)
                    i = self.cb_width.count() - 1
                self.cb_width.setCurrentIndex(i)
                surf = surface_of(p, spec)
                self.seg_surface.set_value(surf)
                self.l_seam_d.setText(seam_distance_text(p, spec) if surf == 'sphere' else '')
            elif spec.kind == 'bowl' and not self.f_fov.hasFocus():
                self.f_fov.set_value(float(spec.params.get('hfov_deg', 70.0)))
            self.l_seam_d.setVisible(spec.kind == 'pano' and surface_of(p, spec) == 'sphere')
            self.img.set_look(spec.kind == 'pano' and not pr['flat'])
            self.seg_fit.setEnabled(not self.img.looking())
        finally:
            self._syncing = was

    # ------------------------------------------------------------------ keys and state
    def current_key(self):
        """What the tables and the still images are made of: the design (store.design_key of DEPENDS), the view at
        the window's size, the analysis result (when the view reads it), the source and the captures."""
        p = self.ctx.store.project
        spec = self.preview()
        res = self._result() if needs_result(p, spec) else None
        caps = (tuple(sorted((u, id(a)) for u, a in SRC.install_images(self.ctx).items()))
                if self.source == 'captures' else ())
        return (self.ctx.store.design_key(DEPENDS), json.dumps(spec.to_dict(), sort_keys=True),
                id(res) if res is not None else None, self.source, caps)

    def is_stale(self) -> bool:
        return self.lut is None or self.lut_key != self.current_key()

    def _result(self):
        an = getattr(self.ctx, 'analysis', None)
        return getattr(an, 'result', None) if an is not None else None

    def _engine(self):
        win = getattr(self.ctx, 'window', None)
        try:
            if win is not None and hasattr(win, '_shared_engine'):
                return win._shared_engine()
            an = getattr(self.ctx, 'analysis', None)
            if an is not None:
                return an.engine.share()
        except Exception:                                        # noqa: BLE001 — the build makes its own
            pass
        from ..core.analysis import Engine
        return Engine()

    def active(self) -> bool:
        return not self._shut and self.isVisible()

    def _say(self, text):
        self.status_text = text
        self.status.setText(text)

    # ------------------------------------------------------------------ store, analysis, theme
    def _store_changed(self, sections=None):
        if self._shut:
            return
        self._sync_controls()
        if self.lut is not None and self.lut_key == self.current_key():
            if self.image is not None and self._img_balance != self.prefs['balance']:
                self.restitch()                     # Balance exposure changed (or was undone): the same tables
            return
        self.schedule()

    def _project_replaced(self, *_):
        if self._shut:
            return
        self.cancel()
        self.lut = self.live = self.lut_key = self.image = self.figs = None
        self.images, self.missing, self._masks = {}, [], {}
        self._gen += 1
        self.img.clear('No image yet')
        self.figures_line.setText('')
        self._sync_controls()
        self.schedule()

    def _analysis_finished(self, *_):
        if not self._shut and self.is_stale():
            self.schedule()

    def _theme_changed(self, *_):
        self.img.update()

    # ------------------------------------------------------------------ building
    def schedule(self):
        """Build the tables again a moment from now (when the widget shows: else when it is shown)."""
        if self.active():
            self.timer.start()

    def showEvent(self, e):
        super().showEvent(e)
        if self.is_stale():
            self.schedule()
        self._live_state()

    def hideEvent(self, e):
        self.live_timer.stop()
        if self.source == 'live':
            self._release_live()
        super().hideEvent(e)

    def _release_live(self):
        """Free the streams a live feed of its own reads (stitchview_sources.LiveFeed: the devices go back to the Live
        rig page and the installation check); the Live rig page's own frames have nothing to free."""
        rel = getattr(self.live_frames, 'release', None)
        if callable(rel):
            rel()

    def rebuild(self, force=False) -> bool:
        """Start the job that builds the tables (and renders the still images, and stitches them) for the view as it
        is now. False when nothing needs doing, or it cannot be done yet (the reason is in the status line)."""
        if self._shut:
            return False
        key = self.current_key()
        if not force and self.lut is not None and self.lut_key == key:
            return False
        p = self.ctx.store.project
        spec = self.preview()
        cams = [c for c in p.variant.cameras if c.visible]
        if not cams:
            self._say('No visible camera on this variant.')
            self.img.clear('No camera to stitch')
            return False
        if spec.kind != 'pano' and getattr(p.vehicle, 'mesh', None) is None:
            self._say('The bowl and bird\'s-eye views need the vehicle body (the project has none).')
            self.img.clear('No vehicle body')
            return False
        res = None
        if needs_result(p, spec):
            res = self._result()
            if res is None and getattr(self.ctx, 'analysis', None) is not None:
                self._say('Waiting for the analysis (F5 runs it).')
                return False
        if self.job is not None:
            self.jobs.forget(self.job)              # its result would be of an older design: never delivered
            self.job = None
        snap = p.snapshot()
        engine = self._engine()
        source, balance = self.source, self.sw_balance.isChecked()
        given = SRC.install_images(self.ctx) if source == 'captures' else {}
        caps = SRC.synthetic_captures(self.ctx.store)
        label_ = VIEW_LABEL.get(self.shown, spec.name)

        def work(progress, cancel):
            progress(0.02, 'building the tables')
            lut = SV.build(snap, engine, res, spec)
            if cancel():
                return None
            live = SV.live_stitcher(lut)
            seams = seams_text(lut, res, snap)
            figs = SV.figures(lut)
            images = {}
            if source == 'synthetic':
                progress(0.5, 'rendering the parking scene')
                use = [c for c in snap.variant.cameras if c.uid in lut.uids]
                images = caps.images(snap, engine, use, cancel,
                                     lambda f, t: progress(0.5 + 0.4 * f, f'rendering the parking scene · {t}'))
            elif source == 'captures':
                images = {u: given[u] for u in lut.uids if u in given}
            if cancel():
                return None
            img, ms = None, None
            if images:
                progress(0.92, 'stitching')
                t0 = time.perf_counter()
                img = live.stitch(images, balance=balance and len(images) > 1, estimate=True, smooth=1.0)
                ms = 1000.0 * (time.perf_counter() - t0)
            return {'key': key, 'lut': lut, 'live': live, 'seams': seams, 'figs': figs, 'images': images,
                    'img': img, 'ms': ms, 'balance': balance}

        self._say(f'Building the {label_} tables…')
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.b_cancel.setVisible(True)
        self.job = self.jobs.start(f'Stitched view · {label_}', work, self._built, self._failed, owner=self,
                                   on_progress=self._progressed, lane=LANE, quiet=True)
        return self.job is not None

    def _progressed(self, frac, text):
        self.progress.setValue(int(1000 * frac))
        if text:
            self._say(f'{text[:1].upper()}{text[1:]}…')

    def _job_ended(self):
        self.job = None
        self.progress.setVisible(False)
        self.b_cancel.setVisible(self._export_job is not None)

    def _built(self, out):
        if self._shut:
            return
        self._job_ended()
        if out is None:
            self._say('Cancelled.')
            return
        if out['key'] != self.current_key():         # the design (or the view) changed while it was built
            self.dropped += 1
            self._say('The design changed while the tables were built: building them again…')
            self.schedule()
            return
        self.lut, self.live, self.lut_key = out['lut'], out['live'], out['key']
        self._gen += 1
        self._masks = {}
        self.seams, self.figs = out['seams'], out['figs']
        self.build_s = (self.lut.meta or {}).get('build_s')
        self.images = out['images']
        self.error = ''
        self._frame_n = 0
        self._times.clear()
        self.missing = []
        self.stitch_ms = out['ms']
        self.tables_ready.emit()
        if out['img'] is not None:
            self._img_balance = out['balance']
            self._show(out['img'])
            if out['balance'] != self.prefs['balance']:
                self.restitch()
        elif self.source == 'live':
            self.img.clear('Waiting for the live streams…')
            self._say('Tables ready: waiting for frames from the streams.')
        else:
            self.img.clear('No camera images: capture some in Calibrate ▸ Installation check, or pick the parking '
                           'scene.')
            self._say('No camera image to stitch.')
        self._figures()
        self._live_state()

    def _failed(self, msg):
        if self._shut:
            return
        self._job_ended()
        self.error = msg
        self._say('Failed: ' + msg.splitlines()[0])

    def cancel(self):
        """Stop the build (and an export) in progress."""
        for attr in ('job', '_export_job'):
            j = getattr(self, attr)
            if j is not None:
                self.jobs.cancel(j)
        self.timer.stop()

    # ------------------------------------------------------------------ stitching
    def _task(self, images, balance, estimate, smooth, missing_uids=()):
        """The stitch the worker runs: balance is the setting (the gains are used with two cameras or more)."""
        live, gen, lut = self.live, self._gen, self.lut
        masks = self._masks
        key = frozenset(missing_uids)
        use_gains = bool(balance) and len(images) > 1

        def task():
            t0 = time.perf_counter()
            img = live.stitch(images, balance=use_gains, estimate=use_gains and estimate, smooth=smooth)
            if key:
                m = masks.get(key)
                if m is None:
                    m = masks[key] = missing_mask(lut, key)
                grey_out(img, m)
            return {'gen': gen, 'img': img, 'ms': 1000.0 * (time.perf_counter() - t0), 'balance': bool(balance)}
        return task

    def restitch(self) -> bool:
        """Stitch the still images again (Balance exposure changed) on the worker thread; when the worker is busy, it
        is done once the stitch in progress is in."""
        if self.live is None or not self.images or self.source == 'live':
            return False
        return self.worker.submit(self._task(dict(self.images), self.prefs['balance'], True, 1.0))

    def _stitched(self, out):
        """A stitch from the worker, on the main thread."""
        if out.get('error'):
            self.error = out['error']
            self._say('Stitching failed: ' + out['error'].splitlines()[0])
            return
        if out.get('gen') != self._gen:                  # made on tables that have been replaced
            return
        self._img_balance = out.get('balance')
        if self.source != 'live' and self._img_balance != self.prefs['balance']:
            self.restitch()                              # the setting changed again while this one was stitched
        self.stitch_ms = out['ms']
        if self.source == 'live':
            now = time.monotonic()
            self._times.append(now)
            if len(self._times) >= 2:
                span = self._times[-1] - self._times[0]
                self.fps = (len(self._times) - 1) / span if span > 0 else None
            # slower than LIVE_HZ allows: stretch the interval (never under 1 / LIVE_HZ, never over LIVE_MAX_MS)
            self.live_timer.setInterval(int(min(LIVE_MAX_MS, max(1000 / LIVE_HZ, 1.5 * out['ms']))))
        self._show(out['img'])
        self._figures()

    def _show(self, img):
        self.image = img
        seams = []
        if self.lut is not None and self.lut.kind == 'pano':
            seams = [(float(s['azimuth_deg']), s.get('pair', '')) for s in (self.lut.meta or {}).get('seams') or []
                     if s.get('azimuth_deg') is not None]
        self.img.set_image(img, self.lut.kind if self.lut is not None else '', seams)
        self.seg_fit.setEnabled(not self.img.looking())
        if self.source != 'live' or self.status_text.startswith(('Building', 'Tables ready', 'Rendering',
                                                                 'Stitching', 'Waiting')):
            self._say('')
        self.image_ready.emit()

    def _figures(self):
        if self.lut is None or self.figs is None:
            self.figures_line.setText('')
            return
        f = self.figs
        parts = [f'covered {f["covered_pct"]:.1f} %', f'body {f["body_pct"]:.1f} %', f'empty {f["empty_pct"]:.1f} %']
        if self.seams:
            parts.append('seams ' + self.seams)
        sp = self.spec()
        size = f'{self.lut.nx} × {self.lut.ny}'
        if (sp.width, sp.height) != (self.lut.nx, self.lut.ny) and sp.kind != 'bev':
            size += f' (saved {sp.width} × {sp.height})'
        surf = (self.lut.meta or {}).get('surface') if self.lut.kind == 'pano' else None
        if surf:
            size += f' on the {surf}'
        parts.append(f'tables {size}' + (f', built in {self.build_s:.1f} s' if self.build_s is not None else ''))
        if self.stitch_ms is not None:
            parts.append(f'stitch {self.stitch_ms:.0f} ms')
        if self.source == 'live' and self.fps is not None:
            parts.append(f'{self.fps:.1f} fps')
        if self.missing:
            parts.append('no frame from ' + ', '.join(self.missing) + ' (greyed)')
        self.figures_line.setText(' · '.join(parts))
        self.figures_line.setToolTip('Share of the view per camera: ' + ', '.join(
            f'{t} {v:.1f} %' for t, v in (f.get('cameras') or {}).items()))

    # ------------------------------------------------------------------ live
    def _live_state(self):
        on = self.source == 'live' and self.live_frames is not None and self.active()
        if on and not self.live_timer.isActive():
            self.live_timer.start()
        elif not on:
            self.live_timer.stop()

    def _live_tick(self):
        if not (self.source == 'live' and self.live_frames is not None and self.active()):
            self.live_timer.stop()
            return
        if self.live is None or self.lut is None:
            if self.job is None and self.is_stale():
                self.rebuild()
            return
        if self.worker.busy:                             # the last frame is still being stitched: skip this one
            self.worker.skipped += 1
            return
        try:
            frames, stalled = self.live_frames()
        except Exception as e:                           # noqa: BLE001 — a source that fails is reported, not fatal
            self._say(f'Live frames: {type(e).__name__}: {e}')
            return
        tags = {c.uid: c.tag for c in self.ctx.store.project.variant.cameras}
        stalled = set(stalled or ())
        use = {u: f for u, f in (frames or {}).items() if u in self.lut.uids and f is not None
               and tags.get(u) not in stalled}
        missing = [u for u in self.lut.uids if u not in use]
        self.missing = [tags.get(u, u) for u in missing]
        if not use:
            self.img.clear('No live frame yet: start the streams.' if not frames else
                           'Every stream is stalled.')
            self._figures()
            return
        n = self._frame_n
        self._frame_n += 1
        self.worker.submit(self._task(use, self.prefs['balance'], n % GAIN_EVERY == 0, 1.0 if n == 0 else 0.3,
                                      missing))

    # ------------------------------------------------------------------ files
    def save_image(self, path=None):
        """The stitched image as PNG (the whole view). Returns the path, or None."""
        if self.image is None:
            self._say('Nothing stitched yet.')
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, 'Save the stitched image', f'{self.spec().name}.png',
                                                  'PNG image (*.png)')
        if not path:
            return None
        if not path.lower().endswith('.png'):
            path += '.png'
        import cv2
        ok, buf = cv2.imencode('.png', np.ascontiguousarray(self.image[..., ::-1]))
        if not ok:
            self._say('The image could not be encoded.')
            return None
        with open(path, 'wb') as fh:
            fh.write(buf.tobytes())
        self._msg(f'Saved the stitched view to {path}')
        return path

    def export_tables(self, folder=None):
        """Write the view shown at its saved size (vantage.view_lut/1, in <folder>/<view>/) and the reference
        stitchers (<folder>/stitcher/) as a job; returns the job, or None. `exported` holds the paths after."""
        if self._export_job is not None:
            self._say('An export is still being written.')
            return None
        p = self.ctx.store.project
        spec = self.spec()
        if not [c for c in p.variant.cameras if c.visible]:
            self._say('No visible camera on this variant.')
            return None
        res = None
        if needs_result(p, spec):
            res = self._result()
            if res is None and getattr(self.ctx, 'analysis', None) is not None:
                self._say('Waiting for the analysis (F5 runs it).')
                return None
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, 'Export the view\'s remap tables into')
        if not folder:
            return None
        snap, engine = p.snapshot(), self._engine()
        label_ = VIEW_LABEL.get(self.shown, spec.name)

        def work(progress, cancel):
            from ..core import provenance as PV
            from ..core.stitch import runtime_files
            progress(0.05, 'building the tables')
            lut = SV.build(snap, engine, res, spec)
            if cancel():
                return None
            progress(0.7, 'writing the files')
            paths = SV.export_view(lut, os.path.join(folder, spec.name), spec.name, snap, snap.variant)
            sd = os.path.join(folder, 'stitcher')
            os.makedirs(sd, exist_ok=True)
            for n, data in runtime_files():
                pth = os.path.join(sd, n)
                with open(pth, 'wb') as fh:
                    fh.write(data)
                paths.append(pth)
            return PV.stamp_paths(paths, snap, folder)

        def done(paths):
            self._export_job = None
            self.b_cancel.setVisible(self.job is not None)
            if paths is None:
                self._say('Export cancelled.')
                return
            self.exported = list(paths)
            self._msg(f'Exported the {label_} remap tables ({len(paths)} files) to {folder}')

        def failed(msg):
            self._export_job = None
            self.b_cancel.setVisible(self.job is not None)
            self.error = msg
            self._say('Export failed: ' + msg.splitlines()[0])

        self._export_job = self.jobs.start(f'Export the {label_} remap tables', work, done, failed, owner=self,
                                           lane=LANE)
        self.b_cancel.setVisible(self._export_job is not None)
        return self._export_job

    def _msg(self, text):
        self._say(text)
        msg = getattr(self.ctx, 'msg', None)
        if callable(msg):
            msg(text, 6000)

    # ------------------------------------------------------------------ going away
    def shutdown(self):
        """Stop the timers, the worker and the jobs; nothing reaches the widget after this."""
        if self._shut:
            return
        self._shut = True
        self.timer.stop()
        self.live_timer.stop()
        self.worker.stop()
        if self.source == 'live':
            self._release_live()
        for attr in ('job', '_export_job'):
            j = getattr(self, attr)
            if j is not None:
                self.jobs.forget(j)
                setattr(self, attr, None)
        for sig, slot in self._conns:
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._conns = []
