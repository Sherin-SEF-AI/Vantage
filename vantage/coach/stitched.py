"""The phone coach's stitched view (round 20): the project's live streams stitched into the 360 panorama, a view of
the 3D bowl or the bird's-eye view, so the seams can be checked beside the car after a calibration is applied.

One producer for the server (Producer): a rig_health.RigMonitor over the cameras that have a live stream, reading
their previews (640 px wide: never the full frames, to spare the Jetson's CPU), the view's remap tables built once per
design and view (core.stitch_views, cached; built again after Apply or Undo changes a calibration), a stitch at most
STITCH_HZ times a second at most STITCH_W wide, encoded as a colour JPEG and published under 'stitch:<view>' for the
server's MJPEG loop (/api/stitch/<view>.mjpg). It shows one view at a time (the one asked for last), greys the part of
a stream that is missing or stalled and names it in the state. It stops when no phone has watched it for idle_s, when
a calibration run or a camera's preview starts (they would open the same devices), and when the server closes.
Nothing here commands a camera: it only reads frames."""
from __future__ import annotations

import threading
import time
from collections import deque

VIEWS = [('pano', '360 panorama'), ('bowl_top', 'Bowl · top'), ('bowl_front_left', 'Bowl · front left'),
         ('bowl_front_right', 'Bowl · front right'), ('bowl_rear_left', 'Bowl · rear left'),
         ('bowl_rear_right', 'Bowl · rear right'), ('bev', 'Bird\'s-eye')]
VIEW_IDS = tuple(k for k, _ in VIEWS)
KEY = 'stitch:'                     # the published key of a view: 'stitch:pano' (never a camera's tag)
STITCH_HZ = 5.0                     # stitches a second at most
STITCH_W = 1280                     # px: the widest view sent (a panorama 1280 × 640)
BOWL_W = 960                        # px: a bowl view's width (960 × 540)
GAIN_EVERY = 15                     # frames between two exposure-gain estimates
JPEG_Q = 80
NOTE = ('Check the seams after applying: ground lines, kerbs and parked cars should run straight across them. A '
        'step at a seam near the car is a pose or a lens to look at again; far away the cameras\' spacing shows a '
        'little at any seam.')


def spec_for(project, view):
    """The view's ViewSpec at the phone's size: the project's saved view of that name (analysis.stitch_views), else
    the preset, narrowed to STITCH_W (a panorama) or BOWL_W (a bowl view)."""
    from ..core import stitch_views as SV
    if view not in VIEW_IDS:
        raise KeyError(f'no stitched view {view!r}')
    kind = 'pano' if view == 'pano' else 'bev' if view == 'bev' else 'bowl'
    saved = next((v for v in SV.settings_of(project) if v.name == view and v.kind == kind), None)
    spec = saved if saved is not None else SV.preset(view)
    d = spec.to_dict()
    if kind == 'pano' and spec.width > STITCH_W:
        d['width'], d['height'] = STITCH_W, STITCH_W // 2
    elif kind == 'bowl' and spec.width > BOWL_W:
        d['height'] = int(round(spec.height * BOWL_W / spec.width))
        d['width'] = BOWL_W
    out = SV.ViewSpec.from_dict(d)
    out.name = spec.name
    return out


def live_tags(project) -> list:
    """The visible cameras that have a live stream in the project (project.streams), in order."""
    streams = getattr(project, 'streams', None) or {}
    return [c.tag for c in project.variant.cameras if c.visible and str(streams.get(c.tag, '')).strip()]


def rig_monitor(project, cams):
    """The project's streams of these cameras read by a rig_health.RigMonitor, started."""
    from ..core import rig_health as rh
    m = rh.RigMonitor()
    m.configure(project, cams)
    m.start()
    return m


class Producer:
    """The coach's stitched view (see the module). coach: the server's Coach (its project, lock, publish, bump, busy).
    monitor_factory(project, cams) -> an object with latest_frames(preview=True) and stop(wait): rig_monitor, or a
    test's stand-in."""

    def __init__(self, coach, monitor_factory=None, idle_s=12.0):
        self.coach = coach
        self.monitor_factory = monitor_factory or rig_monitor
        self.idle_s = float(idle_s)
        self.view = ''
        self.seen = 0.0
        self.info: dict = {}
        self.frames = 0                 # views published since the producer started (the tests count them)
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def watching(self):
        """A phone is watching (the MJPEG loop calls this): the producer goes on."""
        self.seen = time.monotonic()

    def start(self, view):
        """Show `view` (VIEW_IDS): start the producer, or switch the running one to it. The caller has checked that
        no calibration run or preview reads the cameras."""
        if view not in VIEW_IDS:
            raise KeyError(f'no stitched view {view!r}')
        old = self._thread
        if old is not None and old.is_alive() and self._stop.is_set() and old is not threading.current_thread():
            old.join(3.0)                   # a producer still stopping lets go of the cameras first
        with self._lock:
            self.seen = time.monotonic()
            if view != self.view:
                self.info = {k: v for k, v in self.info.items() if k in ('build_s',)}
            self.view = view
            if self.running and not self._stop.is_set():
                return
            stop = self._stop = threading.Event()
            self.frames = 0
            self._thread = threading.Thread(target=self._run, args=(stop,), daemon=True, name='coach-stitch')
            self._thread.start()

    def stop(self, wait=False, timeout=5.0):
        """Stop the producer (and its stream readers). wait: until its thread has ended (a table build in progress
        finishes first), at most timeout seconds."""
        with self._lock:
            self._stop.set()
            t = self._thread
        if wait and t is not None and t is not threading.current_thread():
            t.join(timeout)

    def state(self, project) -> dict:
        """What the phone's Stitched card shows."""
        tags = live_tags(project)
        info = dict(self.info)
        return {'available': len(tags) >= 2, 'live': tags, 'views': [{'id': k, 'text': t} for k, t in VIEWS],
                'view': self.view if self.running else '', 'running': self.running, 'hz': STITCH_HZ,
                'fps': info.get('fps'), 'ms': info.get('ms'), 'build_s': info.get('build_s'),
                'size': info.get('size'), 'missing': info.get('missing', []), 'error': info.get('error', ''),
                'note': NOTE}

    # ------------------------------------------------------------------ the thread
    def _run(self, stop):
        import cv2
        from ..core import stitch_views as SV
        from ..core.analysis import Engine
        from ..ui.stitchview_sources import grey_out, missing_mask, monitor_frames
        c = self.coach
        mon = None
        eng = Engine()
        token, snap, res, tables, masks = None, None, None, {}, {}
        n, times, told = 0, deque(maxlen=10), 0.0
        try:
            while not stop.is_set():
                t0 = time.monotonic()
                if t0 - self.seen > self.idle_s or c.busy():
                    break
                with c.lock:                                   # Apply and Undo change the calibrations: new tables
                    tok = (id(c.project), getattr(c.fs, 'rev', 0))
                    if tok != token:
                        snap = c.project.snapshot()
                if tok != token:
                    token, res, tables, masks = tok, None, {}, {}
                    cams = [x for x in snap.variant.cameras if x.tag in live_tags(snap)]
                    if mon is None:
                        mon = self.monitor_factory(snap, cams)
                view = self.view
                if view not in tables:
                    spec = spec_for(snap, view)
                    if res is None and (spec.kind != 'pano' or SV.pano_surface(snap, spec) == 'bowl'):
                        res = eng.analyse(snap)
                    lut = SV.build(snap, eng, res, spec)
                    tables[view] = (lut, SV.live_stitcher(lut))
                    self.info['build_s'] = (lut.meta or {}).get('build_s')
                    if stop.is_set():
                        break
                    t0 = time.monotonic()                      # (the frame period starts after a build)
                lut, live = tables[view]
                if hasattr(mon, 'poll'):
                    mon.poll()                                 # a stream that dropped (or was still busy) reopens
                frames, stalled = monitor_frames(mon, cams)
                use = {u: f for u, f in frames.items() if u in lut.uids}
                missing = [u for u in lut.uids if u not in use]
                tag = {x.uid: x.tag for x in snap.variant.cameras}
                self.info['missing'] = [tag.get(u, u) for u in missing]
                if use:
                    t1 = time.perf_counter()
                    img = live.stitch(use, balance=len(use) > 1, estimate=n % GAIN_EVERY == 0,
                                      smooth=1.0 if n == 0 else 0.3)
                    if missing:
                        k = (view, frozenset(missing))
                        if k not in masks:
                            masks[k] = missing_mask(lut, missing)
                        grey_out(img, masks[k])
                    h, w = img.shape[:2]
                    if w > STITCH_W:
                        img = cv2.resize(img, (STITCH_W, max(1, round(h * STITCH_W / w))), interpolation=cv2.INTER_AREA)
                    ok, jpg = cv2.imencode('.jpg', img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
                    if ok and not stop.is_set() and view == self.view:
                        c.publish(KEY + view, jpg.tobytes(), w, h)
                        n += 1
                        self.frames += 1
                        times.append(time.monotonic())
                        self.info.update(ms=round(1000.0 * (time.perf_counter() - t1), 1), size=[w, h], error='',
                                         fps=round((len(times) - 1) / (times[-1] - times[0]), 1)
                                         if len(times) > 2 and times[-1] > times[0] else None)
                if time.monotonic() - told > 1.0:              # the phone's figures, about once a second
                    told = time.monotonic()
                    c.bump()
                stop.wait(max(0.0, 1.0 / STITCH_HZ - (time.monotonic() - t0)))
        except Exception as e:                                 # noqa: BLE001 — shown on the phone
            from .server import _masked
            self.info['error'] = _masked(f'{type(e).__name__}: {e}')[:240]
        finally:
            if mon is not None:
                try:
                    mon.stop(wait=True)                       # the devices are free when the thread has ended
                except Exception:                              # noqa: BLE001
                    pass
            c.bump()
