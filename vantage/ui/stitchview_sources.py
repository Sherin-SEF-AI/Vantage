"""The camera images the stitched views (ui.stitchview) and the 3D bowl (ui.bowlview) are made from, in one place so
both show the same pictures: the synthetic parking scene (each camera rendered once per pose, lens and module, and
kept for the project), the installation check's captures, and the newest frames of live streams.

Nothing here touches widgets or imports Qt: the functions run on worker threads (the synthetic renders), read plain
data the pages hold (the captures), or serve the headless phone coach (vantage/coach/stitched.py: monitor_frames,
missing_mask, grey_out)."""
from __future__ import annotations

import json
import threading
import weakref

SOURCES = [('synthetic', 'Parking scene'), ('captures', 'Installation captures')]
LIVE_SOURCE = ('live', 'Live streams')
CAPTURE_W = 640                     # px: the synthetic captures' width (the height keeps the sensor's aspect)
STALL_S = 1.5                       # a live stream whose newest frame is older than this counts as stalled
GREY = 104                          # the grey a missing stream's part of a stitched view is laid over with


def capture_size(project, cam) -> tuple:
    """(width, height) of a synthetic capture of the camera: CAPTURE_W wide with the sensor's aspect (640 × 512 for
    a 1920 × 1536 sensor), so every stitcher scales its tables to it exactly."""
    m = project.module_for(cam)
    w, h = max(1, int(getattr(m, 'width_px', 0) or 1)), max(1, int(getattr(m, 'height_px', 0) or 1))
    return CAPTURE_W, max(16, int(round(CAPTURE_W * h / w)))


class SyntheticCaptures:
    """Each camera's view of the synthetic parking scene (core.synth.parking_world, render_capture), rendered once
    per camera pose, lens and module and kept until the scene or the camera changes. Thread-safe: the 3D bowl and the
    stitched views render from their own worker threads and share what either rendered."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cache = {}                # camera key -> RGB uint8
        self._world_key = None
        self.renders = 0                # how many captures were rendered (the tests count them)

    @staticmethod
    def cam_key(snap, cam) -> tuple:
        lens = snap.lens_for(cam)
        return (cam.uid, cam.x, cam.y, cam.z, cam.yaw, cam.pitch, cam.roll,
                json.dumps(lens.to_dict(), sort_keys=True, default=str),
                json.dumps(snap.module_for(cam).to_dict(), sort_keys=True, default=str), id(snap.vehicle.mesh))

    def images(self, snap, engine, cams, cancel=None, progress=None) -> dict:
        """{uid: RGB uint8} of the cameras (a snapshot's), rendered where not kept yet. cancel() true: stop early and
        return what there is; progress(frac, text) after each camera."""
        from ..core.synth import parking_world, render_capture
        world = parking_world(snap)
        wkey = json.dumps([world.markings, world.boxes, world.cylinders, world.centre], default=str)
        with self._lock:
            if wkey != self._world_key:
                self._cache, self._world_key = {}, wkey
        out = {}
        for i, c in enumerate(cams):
            if cancel is not None and cancel():
                break
            key = self.cam_key(snap, c)
            with self._lock:
                img = self._cache.get(key)
            if img is None:
                w, h = capture_size(snap, c)
                img = render_capture(snap, engine, c, w, h, world=world, seed=c.slot, noise=1.0)
                with self._lock:
                    self.renders += 1
                    if self._world_key == wkey:
                        for k in [k for k in self._cache if k[0] == c.uid and k != key]:
                            self._cache.pop(k, None)          # this camera's older pose: never asked for again
                        self._cache[key] = img
            out[c.uid] = img
            if progress is not None:
                progress((i + 1) / max(1, len(cams)), c.tag)
        with self._lock:                                      # cameras deleted from the design
            live = {c.uid for c in snap.variant.cameras}
            for k in [k for k in self._cache if k[0] not in live]:
                self._cache.pop(k, None)
        return out

    def clear(self):
        with self._lock:
            self._cache, self._world_key = {}, None


_SHARED: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()


def synthetic_captures(store) -> SyntheticCaptures:
    """The synthetic captures kept for a ProjectStore (one per window), made on first use."""
    try:
        sc = _SHARED.get(store)
    except TypeError:                       # a store that takes no weak reference (a test's namespace): kept on it
        sc = getattr(store, '_synthetic_captures', None)
        if sc is None:
            sc = SyntheticCaptures()
            store._synthetic_captures = sc
        return sc
    if sc is None:
        sc = _SHARED[store] = SyntheticCaptures()
        try:
            store.project_replaced.connect(sc.clear)
        except (AttributeError, TypeError):
            pass
    return sc


def missing_mask(lut, uids):
    """The pixels the cameras uids own in a stitched view (their weights sum to at least a half): what a missing
    stream leaves the view without."""
    import numpy as np
    if not uids:
        return np.zeros((lut.ny, lut.nx), bool)
    w = sum(np.asarray(lut.weight[u], np.float32) for u in uids if u in lut.weight)
    return np.asarray(w, np.float32) >= 0.5


def grey_out(img, mask):
    """The image with the masked pixels laid over with GREY (three quarters), in place; returns it."""
    import numpy as np
    if mask.any():
        img[mask] = (img[mask].astype(np.float32) * 0.25 + GREY * 0.75).astype(np.uint8)
    return img


def monitor_frames(monitor, cams, now=None, stall_s=STALL_S) -> tuple:
    """({uid: frame}, [tags of stalled streams]) from a rig_health.RigMonitor: each camera's newest preview (640 px
    wide, made at most 10 times a second: cheap, never the full frame; read it, never write into it). A stream whose
    newest frame is older than stall_s is stalled: its frame is left out and its tag listed. A camera with no frame at
    all is simply not in the frames."""
    import time
    got = monitor.latest_frames(preview=True) if monitor is not None else {}
    now = time.monotonic() if now is None else now
    uid = {c.tag: c.uid for c in cams}
    frames, stalled = {}, []
    for tag, (f, t) in got.items():
        if tag not in uid or f is None:
            continue
        if now - float(t) > stall_s:
            stalled.append(tag)
        else:
            frames[uid[tag]] = f
    return frames, stalled


class LiveFeed:
    """The project's live streams (project.streams) read for a stitched view on a page other than the Live rig page
    (the 360 stitch page's preview, the 3D bowl): a rig_health.RigMonitor of its own, started when frames are first
    asked for, set up again when the cameras or their streams change, and stopped by release() (the view hidden or
    another source picked) so the devices are free for the Live rig page and the installation check. Called on the
    main thread: feed() -> ({uid: frame}, [stalled tags]) as monitor_frames."""

    def __init__(self, store, engine_factory=None):
        self._store = _ref(store)
        self._engine = engine_factory           # a weakref.WeakMethod, a plain callable or None
        self.monitor = None
        self._key = None

    def _engine_factory(self):
        f = self._engine
        if isinstance(f, weakref.WeakMethod):
            f = f()
        try:
            return f() if callable(f) else None
        except Exception:                       # noqa: BLE001 — a synthetic source then makes its own engine
            return None

    def __call__(self):
        from ..core import rig_health as rh
        store = self._store()
        if store is None:
            return {}, []
        p = store.project
        cams = [c for c in p.variant.cameras if c.visible]
        key = (id(p), p.active_uid, tuple((c.tag, c.uid, (p.streams or {}).get(c.tag, '')) for c in cams))
        if self.monitor is None:
            self.monitor = rh.RigMonitor()
        if key != self._key:
            self.monitor.configure(p, cams, self._engine_factory)
            self._key = key
        if self.monitor.streams and not self.monitor.running:
            self.monitor.start()
        self.monitor.poll()
        return monitor_frames(self.monitor, cams)

    @property
    def running(self) -> bool:
        return bool(self.monitor is not None and self.monitor.running)

    def release(self):
        """Stop reading the streams (the readers are told to stop; each ends when its current read returns)."""
        if self.monitor is not None and self.monitor.running:
            self.monitor.stop(wait=False)


def _ref(obj):
    try:
        return weakref.ref(obj)
    except TypeError:                           # (a test's namespace) held as it is
        return lambda: obj


def live_feed(ctx) -> LiveFeed:
    """The window's LiveFeed (one per window, kept on its context), made on first use."""
    f = getattr(ctx, '_stitch_live_feed', None)
    if f is None:
        win = getattr(ctx, 'window', None)
        eng = getattr(win, '_shared_engine', None)
        f = LiveFeed(ctx.store, weakref.WeakMethod(eng) if eng is not None and hasattr(eng, '__self__') else eng)
        ctx._stitch_live_feed = f
    return f


def release_live_feed(ctx):
    """Free the devices the window's LiveFeed reads (the Live rig page is about to open them itself)."""
    f = getattr(ctx, '_stitch_live_feed', None)
    if f is not None:
        f.release()


def install_images(ctx) -> dict:
    """{uid: image} of the installation check's captures (Calibrate ▸ Installation check), {} without any. The
    images are the page's frozen arrays: read them, never write into them."""
    w = getattr(ctx, 'window', None)
    page = getattr(w, '_page_widgets', {}).get('install') if w is not None else None
    imgs = getattr(page, 'images', None) if page is not None else None
    return dict(imgs) if imgs else {}
