"""Keeps the 3D surround-view bowl up to date: camera images (a synthetic parking scene, the installation captures or
the project's live streams) projected onto the bowl on a worker thread whenever the cameras, the lenses, the analysis
or the bowl shape change, and with live streams twice a second (only the texture: the bowl's tables are kept).

The bowl and the stitched bowl views (ui.stitchview, core.stitch_views) are one: the same shape (bowl.shape_of, the
project's analysis.bowl), the same images (ui.stitchview_sources: the parking scene is rendered once per camera for
both) and the same viewpoints (VIEWPOINTS: the bowl views' presets, so "Front left" looks from the same side in
both)."""
from __future__ import annotations

import threading
import traceback

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from ..core import bowl as bowl_core
from ..core import stitch_views as SV
from ..core.analysis import Engine
from . import stitchview_sources as SRC
from .render_gl import BowlDraw

SOURCES = [('synthetic', 'Parking scene'), ('captures', 'Installation captures'), SRC.LIVE_SOURCE,
           ('sectors', 'Camera sectors')]
LIVE_MS = 500                       # the live bowl's texture is made again at most this often (a frame takes ~0.1 s)
CAPTURE_SIZE = (640, 512)          # a 1920 × 1536 camera's synthetic capture (stitchview_sources.capture_size keeps
                                   # each camera's own aspect at 640 px wide)
# the 3D bowl's viewpoints (camviews' list) -> the bowl views' presets (core.stitch_views.BOWL_PRESETS), and how far
# out the 3D view's eye orbits (× 7.5 m)
VIEWPOINTS = {'Rear left': ('rear_left', 1.0), 'Rear right': ('rear_right', 1.0), 'Front left': ('front_left', 1.0),
              'Front right': ('front_right', 1.0), 'Behind': ('rear', 0.9), 'Ahead': ('front', 0.9),
              'Left': ('left', 0.9), 'Right': ('right', 0.9), 'Top': ('top', 1.3)}


def orbit(name, result=None) -> dict:
    """The 3D viewport's orbit (az, el, dist, target) for a viewpoint of VIEWPOINTS (or a bowl-view preset name): the
    eye where the stitched bowl view of that preset has its virtual camera (the same azimuth round the body and the
    same angle down), looking at the body's middle."""
    preset, scale = VIEWPOINTS.get(name, (name, 1.0))
    az, down, _ = SV.BOWL_PRESETS.get(preset, SV.BOWL_PRESETS['front_left'])
    if preset == 'top':
        az = 180.0                          # straight down with forward at the top, as the stitched top view
    target = None
    if result is not None:
        try:
            fp = bowl_core.footprint(result)
            target = (float(fp[0]), float(fp[1]), 0.4)
        except Exception:                                   # noqa: BLE001 — no body on the grid: the old centre
            target = (float(result.centre[0]), float(result.centre[1]), 0.4)
    return {'az': float(az), 'el': min(89.0, float(down)), 'dist': 7.5 * scale, 'target': target}


class _Sig(QObject):
    done = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)


class BowlController(QObject):
    ready = pyqtSignal()

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.source = 'synthetic'
        self.balance = True
        self.blend = 'linear'
        self.draw: BowlDraw | None = None
        self.mesh = None
        self.texture = None
        self.status = ''
        self.active = False
        self._dirty = True
        self._gen = 0
        self._busy = False
        self._again = False
        self._engine = Engine()             # its own: the worker never shares caches with the analysis thread
        self._captures = SRC.synthetic_captures(ctx.store)     # the parking scene's renders, shared with the views
        self._lut = None                    # (key, the bowl's tables, its mesh): kept while the design and bowl hold
        self._feeding = False               # reading the window's live feed (stitchview_sources.live_feed)
        self.sig = _Sig()
        self.sig.done.connect(self._done)
        self.sig.failed.connect(self._failed)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self._start)
        self.live_timer = QTimer(self)      # the live streams: a new texture every LIVE_MS while the bowl shows
        self.live_timer.setInterval(LIVE_MS)
        self.live_timer.timeout.connect(self._live_tick)
        ctx.store.changed.connect(lambda *_: self.schedule())
        ctx.store.project_replaced.connect(self._reset)
        ctx.analysis.finished.connect(lambda *_: self.schedule())

    # ---- settings
    @property
    def shape(self) -> bowl_core.BowlShape:
        """The project's bowl (saved with it; edits are undoable): the same one the stitched bowl views use."""
        return bowl_core.shape_of(self.ctx.store.project)

    def set_active(self, on: bool):
        self.active = on
        if on and self._dirty:
            self.schedule()
        self._live_state()

    def set_shape(self, **kw):
        sh = self.shape
        for k, v in kw.items():
            setattr(sh, k, float(v))
        if sh.to_dict() == self.shape.to_dict():
            return

        def fn(p):
            p.analysis.bowl = sh.to_dict()
        self.ctx.store.edit('analysis', fn, 'Bowl shape ' + ', '.join(f'{k} {float(v):g}' for k, v in kw.items()))
        self.schedule()

    def set_source(self, src):
        self.source = src
        self.schedule()
        self._live_state()

    def _live_state(self):
        """Read the live streams only while the bowl shows them; otherwise their devices are freed."""
        if self.active and self.source == 'live':
            self._feeding = True
            if not self.live_timer.isActive():
                self.live_timer.start()
        else:
            self.live_timer.stop()
            if self._feeding:               # (only what this bowl opened: another view may be reading the feed)
                self._feeding = False
                SRC.release_live_feed(self.ctx)

    def _live_tick(self):
        if not (self.active and self.source == 'live'):
            self.live_timer.stop()
            return
        if not self._busy:
            self._start()

    def set_options(self, balance=None, blend=None):
        if balance is not None:
            self.balance = bool(balance)
        if blend is not None:
            self.blend = blend
        self.schedule()

    def _reset(self, *_):
        self.draw = self.mesh = self.texture = None
        self._lut = None
        self._captures = SRC.synthetic_captures(self.ctx.store)    # (emptied for the new project by the helper)
        self._engine = Engine()
        self.schedule()

    # ---- work
    def schedule(self):
        self._dirty = True
        if self.active:
            self.timer.start()

    def _images_from_install(self):
        return SRC.install_images(self.ctx)

    def _start(self):
        res = self.ctx.analysis.result
        if self.source == 'sectors' or res is None:
            self.draw = self.mesh = self.texture = None
            self.status = '' if res is not None else 'Waiting for the analysis'
            self._dirty = False
            self.ready.emit()
            return
        if self._busy:
            self._again = True
            return
        self._busy = True
        self._dirty = False
        self._gen += 1
        gen = self._gen
        source, balance, blend = self.source, self.balance, self.blend
        if source == 'live':
            given, stalled = SRC.live_feed(self.ctx)()
            if not given:                       # (the last picture is not left up as if it were live)
                self._busy = False
                self.draw = self.mesh = self.texture = None
                self.status = ('Every live stream is stalled' if stalled else
                               'No live frame yet: give the cameras streams (Calibrate ▸ Live rig)')
                self.ready.emit()
                return
        else:
            given = self._images_from_install() if source == 'captures' else {}
        snap = self.ctx.store.project.snapshot()
        shape = bowl_core.BowlShape(**self.shape.to_dict())
        from .stitchview import DEPENDS
        key = (self.ctx.store.design_key(DEPENDS), id(res), tuple(sorted(shape.to_dict().items())))
        held = self._lut if self._lut is not None and self._lut[0] == key else None
        if source != 'live' or self.draw is None:
            self.status = 'Projecting the cameras onto the bowl…'
            self.ready.emit()

        captures = self._captures

        def work():
            try:
                eng = self._engine
                cams = [c for c in snap.variant.cameras if c.visible]
                images = {}
                if source in ('captures', 'live'):
                    images = {c.uid: given[c.uid] for c in cams if c.uid in given}
                else:                           # the same renders the stitched views use (made once for both)
                    images = captures.images(snap, eng, cams)
                if not images:
                    emit('failed', gen, 'No camera images to project (run the installation check or pick the '
                                         'parking scene).')
                    return
                if held is not None:            # the same design and bowl: only the texture is new
                    lut, mesh = held[1], held[2]
                else:
                    lut = bowl_core.bowl_lut(snap, eng, res, shape, 1024, 320)
                    mesh = bowl_core.bowl_mesh(res, shape)
                tex = bowl_core.bowl_texture(lut, images, balance=balance, blend=blend)
                emit('done', gen, (mesh, tex, len(images), (key, lut, mesh)))
            except Exception as e:
                emit('failed', gen, f'{type(e).__name__}: {e}\n{traceback.format_exc()}')

        def emit(name, *args):
            try:
                getattr(self.sig, name).emit(*args)
            except RuntimeError:        # the window (and this controller) closed while the bowl was being computed
                pass
        threading.Thread(target=work, daemon=True).start()

    def _done(self, gen, out):
        self._busy = False
        mesh, tex, n = out[:3]
        if len(out) > 3:
            self._lut = out[3]
        if gen == self._gen:
            self.mesh, self.texture = mesh, tex
            self.draw = BowlDraw(mesh.vertices, mesh.uv, mesh.faces, tex, version=gen)
            self.status = f'{n} camera(s) on the bowl'
            self.ready.emit()
        if self._again or self._dirty:
            self._again = False
            self.schedule()

    def _failed(self, gen, msg):
        self._busy = False
        self.status = msg.splitlines()[0]
        if '\n' in msg:
            print(msg)
        self.ready.emit()
        if self._again:
            self._again = False
            self.schedule()
