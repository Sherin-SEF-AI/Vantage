"""The calibration coach's server: the page (a PWA) and its JSON API on the standard library's HTTP server.

Run it on the machine the cameras are wired to (the Jetson), or one that reads their streams:

    vantage --coach-server PROJECT.vantage --host 0.0.0.0           then scan the QR code it prints with the phone
    python -m vantage.coach --template sedan --host 0.0.0.0         a try-out: a template project, synthetic footage

Pairing: the server makes a random token at start (or takes --token / VANTAGE_COACH_TOKEN, or keeps one in
--token-file so a restart leaves the phone paired) and prints the page's address with it, as text and as a QR code. Opening /pair?t=TOKEN sets a cookie (HttpOnly, SameSite=Strict, 30 days)
and every /api/ request needs that cookie or "Authorization: Bearer TOKEN" (401 without). The page's own files carry
no project data and are served to anyone, so the phone can install the app and open it offline.

TLS: plain HTTP by default. The coach works over it, but a phone installs the page as an app (and keeps the screen
on during a run) only over HTTPS: give a certificate the phone trusts (--cert FULLCHAIN.pem --key PRIVKEY.pem, e.g.
from mkcert with its root installed on the phone once). Without TLS the token and the views travel in the clear:
keep the server on the car's own network.

Tailscale (--tailscale): the phone reaches the Jetson from anywhere on your tailnet, nothing else does.
--tailscale serve runs `tailscale serve --https=8443 http://127.0.0.1:PORT` as a child (it stops with the server and
leaves nothing in Tailscale's saved configuration): HTTPS with the tailnet's own certificate, so the phone installs
the page as an app, and the coach listens on 127.0.0.1 only. It needs "HTTPS Certificates" on in the admin console
and, run as a user, `sudo tailscale set --operator=$USER` once. --tailscale ip listens on the machine's tailnet
address over plain HTTP (WireGuard still encrypts it; the page is not installable); --tailscale http serves plain
HTTP through `tailscale serve` (works with a tailscaled run without root, --ts-socket). --tailscale alone: serve
when the tailnet has certificates, else http, and ip when serve cannot start.

What the phone can do: read the cameras, their current calibrations, the sources and the settings; set each camera's
source (the project's stream, a synthetic board or pan, or a video / folder in --sources DIR) and method; change
the automatic calibration's settings (clamped as the desktop page clamps them); start, stop collecting and cancel;
apply accepted results to the project (one undo step, saved at once, the file backed up the first time) and undo
that; download the results (JSON, OpenCV / ROS camera_info YAML, a Kalibr camchain) as a zip; watch the live streams
stitched into the 360 panorama, a bowl view or the bird's-eye view to check the seams. Nothing commands the cameras or
any other hardware: the server only reads frames.

Endpoints (JSON unless said):
    GET  /                       the page; /app.js, /app.css, /sw.js, /manifest.webmanifest, /icons/…, /fonts/…
    GET  /pair?t=TOKEN           sets the cookie, then 302 to /
    GET  /api/state              everything the page shows (schema vantage.calib_coach/1)
    GET  /api/events             the state as server-sent events, whenever it changes
    GET  /api/stream/TAG         the camera's live view, multipart JPEG (MJPEG) with the board corners found
    GET  /api/frame/TAG.jpg      one JPEG of it
    GET  /api/stitch/VIEW.mjpg   the live streams stitched into a view (pano, bowl_top, bowl_front_left …, bev; see
                                 coach/stitched.py), multipart JPEG at 5 frames a second at most; 409 while a
                                 calibration runs; /api/stitch/VIEW.jpg: one JPEG of it
    GET  /api/board.png?w=&h=&diagonal_in=|pitch_mm=&measured_mm=&square_px=&tag=   a ChArUco board for a screen
                                 of w × h px; /api/board.json: what it means (the board for the settings, the ruler)
    GET  /api/results.zip        the results' files
    POST /api/plan               {tag, source?, method?, unit_id?}
    POST /api/settings           {board?, square_mm?, seconds?, …}  (AutoSettings.from_dict)
    POST /api/start              {tags?: [...]}       collect and solve those cameras (all planned ones by default)
    POST /api/stop               {tag?}               stop collecting (what was kept is solved)
    POST /api/cancel             {}                   cancel the run (nothing is solved)
    POST /api/preview            {tag}                show the camera's view before a run (it stops by itself)
    POST /api/apply              {tags?: [...]}       store the accepted results on their cameras (one undo step)
    POST /api/undo               {}                   take the last applied step back
    POST /api/discard            {tag}                forget a camera's result
"""
from __future__ import annotations

import argparse
import copy
import hmac
import io
import json
import mimetypes
import os
import re
import secrets
import select
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np

SCHEMA = 'vantage.calib_coach/1'
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')
FONTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resources', 'fonts')
COOKIE = 'vantage_coach'
PHONE_METHODS = ('auto', 'board', 'pan', 'skip')      # pose and stitcher runs are the desktop page's
PREVIEW_SIDE = 960                                    # the live view's long side, px
PREVIEW_IDLE_S = 12.0                                 # a preview with nobody watching stops after this
VIDEO_EXTS = ('.mp4', '.mkv', '.avi', '.mov', '.webm')
MAX_BODY = 64 * 1024
MAX_BOARD_PX = 8192                                   # a board for a screen up to this many px a side
SLOT_COLOURS = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767']


def _masked(text: str) -> str:
    """Text for the phone with any password in a stream URL replaced by *** (core.credentials.mask)."""
    from ..core.credentials import mask
    return mask(str(text))


def download_name(name: str) -> str:
    """A Content-Disposition value for the results zip of a project called name: an ASCII filename (quotes, slashes
    and control characters dropped, so a name cannot break the header) and the full name as RFC 5987 UTF-8."""
    full = re.sub(r'[\x00-\x1f\x7f"\\/]', '', str(name or '')).strip() or 'project'
    full = full[:120] + '-calibration.zip'
    ascii_ = re.sub(r'[^\x20-\x7e]', '_', full)
    return f'attachment; filename="{ascii_}"; filename*=UTF-8\'\'{quote(full, safe="")}'


def _version() -> str:
    try:
        from .. import __version__
        return __version__
    except ImportError:
        return ''


# =========================================================================== the coach's state
class Coach:
    """The project, the plans and settings, the run and its result, the live views. Safe from any thread."""

    def __init__(self, project, path: str = '', sources_dir: str = '', pace: float = 0.0, settings=None):
        from ..core import auto_calib as AC
        from ..mcp.session import FileSession
        self.AC = AC
        self.fs = FileSession()                   # edits as undo steps, saved at once, the file backed up first
        self.fs.p = project
        if path:
            from ..core import project_dir as PD
            self.fs._mtime = PD.mtime(path)       # noqa: SLF001 — what FileSession.open sets
        self.path = path
        self.sources_dir = os.path.realpath(sources_dir) if sources_dir else ''
        self.pace = max(0.0, float(pace or 0.0))
        self.st = settings or AC.AutoSettings()
        self.plans = AC.default_plans(project)
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.rev = 0
        self.session = None
        self.thread = None
        self.cancel_flag = False
        self.run_tags: list = []
        self.run_error = ''
        self.result = None
        self.applied: list = []
        self.message = ''
        self.frames: dict = {}                    # tag -> {'jpeg', 'seq', 'w', 'h', 't'}
        self.frame_cv = threading.Condition()
        self._paced: dict = {}
        self.preview_tag = ''
        self._preview_stop = threading.Event()
        self._preview_seen = 0.0
        self._closed = threading.Event()
        self._watcher = threading.Thread(target=self._watch, daemon=True, name='coach-watch')
        self._watcher.start()
        from .stitched import Producer
        self.stitch = Producer(self, idle_s=PREVIEW_IDLE_S)  # the stitched view of the live streams

    # ------------------------------------------------------------ helpers
    @property
    def project(self):
        return self.fs.p

    def bump(self, message: str | None = None):
        with self.lock:
            self.rev += 1
            if message is not None:
                self.message = message
            self.changed.notify_all()

    def cameras(self):
        return [c for c in self.project.variant.cameras if c.visible]

    def camera(self, tag):
        return next((c for c in self.cameras() if c.tag == tag), None)

    def sources(self) -> list:
        """The sources a camera can be given from the phone: its stream, synthetic footage, the files in sources_dir."""
        out = [{'id': 'stream', 'text': 'Live stream (the project\'s)'},
               {'id': 'synthetic:board', 'text': 'Synthetic board (try-out)'},
               {'id': 'synthetic:pan', 'text': 'Synthetic pan (try-out)'}]
        d = self.sources_dir
        if d and os.path.isdir(d):
            for name in sorted(os.listdir(d))[:200]:
                full = os.path.join(d, name)
                if name.startswith('.'):
                    continue
                if os.path.isdir(full) or name.lower().endswith(VIDEO_EXTS):
                    out.append({'id': 'file:' + name, 'text': name + ('/' if os.path.isdir(full) else '')})
        return out

    def _spec(self, source_id: str) -> str:
        """A source id from the phone -> the spec auto_calib reads (a file only from inside sources_dir)."""
        if source_id in ('', 'stream', 'synthetic:board', 'synthetic:pan'):
            return source_id
        if source_id.startswith('file:') and self.sources_dir:
            name = source_id[5:]
            full = os.path.realpath(os.path.join(self.sources_dir, name))
            if os.path.dirname(full) == self.sources_dir and os.path.exists(full):
                return full
        raise ValueError(f'{source_id!r} is not one of the sources offered')

    def _source_id(self, spec: str) -> str:
        if spec in ('', 'stream', 'synthetic:board', 'synthetic:pan'):
            return spec
        if self.sources_dir and os.path.dirname(os.path.realpath(spec)) == self.sources_dir:
            return 'file:' + os.path.basename(spec)
        return spec

    # ------------------------------------------------------------ the state the page shows
    def state(self) -> dict:
        AC = self.AC
        from ..core.calib import clean_unit_id
        with self.lock:
            p = self.project
            rows = {r['tag']: r for r in (self.session.status() if self.session is not None else [])}
            res_rows = {r.tag: r for r in (self.result.rows if self.result is not None else [])}
            cams = []
            for c in self.cameras():
                m = p.module_for(c)
                lens = p.nominal_lens_for(c)
                cal = getattr(c, 'calib', None) or {}
                plan = self.plans.get(c.tag) or AC.CameraPlan(c.tag)
                stream = (p.streams or {}).get(c.tag, '')
                row = rows.get(c.tag)
                if row is None and c.tag in res_rows:
                    row = res_rows[c.tag].to_dict()
                    row['state'] = AC.row_state(p, res_rows[c.tag])
                if row is not None:
                    row = {k: v for k, v in row.items() if k not in ('label', 'record')}
                cams.append({
                    'tag': c.tag, 'uid': c.uid, 'slot': c.slot, 'colour': SLOT_COLOURS[c.slot % 8],
                    'module': m.name, 'lens': lens.name, 'size': [m.width_px, m.height_px],
                    'stream': AC.shown_source(stream) if stream else '',
                    'calibrated': ({'date': cal.get('date', ''), 'source': str(cal.get('source', ''))[:120],
                                    'unit_id': clean_unit_id(cal.get('unit_id')), 'rms_px': cal.get('rms_px'),
                                    'fx': cal.get('fx'), 'views': cal.get('views')} if cal else None),
                    'plan': {'source': self._source_id(plan.source), 'method': plan.method, 'unit_id': plan.unit_id,
                             'note': plan.note},
                    'row': row,
                })
            run = {'running': bool(self.thread is not None and self.thread.is_alive()), 'tags': list(self.run_tags),
                   'error': self.run_error, 'cancelling': self.cancel_flag}
            undo = self.fs.undo_stack[-1][0] if self.fs.undo_stack else ''
            return AC._plain({                                # noqa: SLF001 — numpy to JSON as the core does it
                'schema': SCHEMA, 'version': _version(), 'rev': self.rev,
                'project': {'name': p.name, 'file': os.path.basename(self.path) if self.path else '',
                            'variant': p.variant.name, 'saved': bool(self.path), 'unsaved': self.fs.unsaved()},
                'cameras': cams, 'sources': self.sources(),
                'methods': [{'id': k, 'text': AC.METHOD_TEXT[k]} for k in PHONE_METHODS],
                'settings': self.st.to_dict(), 'limits': {k: list(v) for k, v in AC.AutoSettings.LIMITS.items()},
                'run': run, 'summary': AC.summary(self.result) if self.result is not None else None,
                'applied': list(self.applied), 'undo': undo, 'message': self.message,
                'preview': self.preview_tag, 'pace': self.pace, 'stitch': self.stitch.state(p),
            })

    # ------------------------------------------------------------ plans and settings
    def set_plan(self, tag, source=None, method=None, unit_id=None):
        with self.lock:
            if self.busy():
                raise RuntimeError('a run is going on: stop it first')
            c = self.camera(tag)
            if c is None:
                raise KeyError(f'no visible camera {tag!r}')
            plan = self.plans.setdefault(tag, self.AC.CameraPlan(tag))
            if source is not None:
                spec = self._spec(str(source))
                if spec == 'stream' and not (self.project.streams or {}).get(tag):
                    raise ValueError(f'{tag} has no stream in the project (set it in the app: File ▸ Live rig)')
                plan.source = spec
            if method is not None:
                if method not in PHONE_METHODS:
                    raise ValueError(f'method: one of {", ".join(PHONE_METHODS)}')
                plan.method = method
            if unit_id is not None:
                from ..core.calib import clean_unit_id
                plan.unit_id = clean_unit_id(unit_id)
        self.bump('')

    def set_settings(self, d: dict):
        with self.lock:
            if self.busy():
                raise RuntimeError('a run is going on: stop it first')
            st = self.AC.AutoSettings.from_dict(dict(self.st.to_dict(), **(d or {})))
            st.pattern()                                     # ValueError naming what is wrong with the board
            self.st = st
        self.bump('')

    # ------------------------------------------------------------ the run
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, tags=None):
        AC = self.AC
        self.stitch.stop(wait=True)               # (outside the lock: it takes it) the run reads the same cameras
        with self.lock:
            if self.busy():
                raise RuntimeError('a run is going on already')
            want = [c.tag for c in self.cameras() if (tags is None or c.tag in tags)]
            todo = [t for t in want if self.plans.get(t) and self.plans[t].source and self.plans[t].method != 'skip']
            if not todo:
                raise ValueError('no camera to calibrate: give a camera a source first')
            self._stop_preview()
            plans = {t: copy.copy(self.plans[t]) for t in todo}
            s = AC.Session(plans, copy.deepcopy(self.st))
            s.on_frame = self._on_frame
            self.session, self.run_tags, self.run_error, self.cancel_flag = s, todo, '', False
            snapshot = self.project.snapshot()
            previous = self.result
            self._paced = {}
            self.thread = threading.Thread(target=self._run, args=(s, snapshot, todo, previous), daemon=True,
                                           name='coach-run')
            self.thread.start()
        self.bump('collecting: ' + ', '.join(todo))

    def _run(self, s, snapshot, tags, previous):
        try:
            res = s.run(snapshot, None, tags=tags, previous=previous, cancel=lambda: self.cancel_flag)
            with self.lock:
                if res is not None:
                    self.result = res
                    acc = [r.tag for r in res.rows if r.tag in tags and r.accepted]
                    att = [r.tag for r in res.rows if r.tag in tags and r.state == 'needs attention']
                    self.message = ('solved: ' + ', '.join(acc) if acc else 'nothing solved') + \
                        (' · needs attention: ' + ', '.join(att) if att else '')
                else:
                    self.message = 'cancelled: nothing solved'
        except Exception as e:                               # noqa: BLE001 — the run's failure is shown, not raised
            with self.lock:
                self.run_error = _masked(f'{type(e).__name__}: {e}')[:300]
        finally:
            with self.lock:
                self.session = s if self.result is None else None
            self.bump()

    def stop(self, tag=None):
        with self.lock:
            if self.session is not None and self.busy():
                self.session.stop(tag)
        self.bump('stopping ' + (tag or 'all') + ': what was kept is solved')

    def cancel(self):
        with self.lock:
            self.cancel_flag = True
            if self.session is not None:
                self.session.stop()
        self.bump('cancelling')

    # ------------------------------------------------------------ apply, undo, discard
    def apply(self, tags=None) -> list:
        AC = self.AC
        with self.lock:
            if self.busy():
                raise RuntimeError('a run is going on: wait for it')
            res = self.result
            if res is None:
                raise ValueError('nothing to apply: run a calibration first')
            want = [r for r in res.rows if r.accepted and (tags is None or r.tag in tags)
                    and AC.row_state(self.project, r) != 'applied']
            if not want:
                raise ValueError('no accepted result to apply')
            names = [r.tag for r in want]
            box = {}

            def fn(p):
                box['lines'] = AC.apply(p, res, names)
            self.fs.edit(['variant'], fn, 'Automatic calibration (coach) · ' + ', '.join(names))
            self.applied = box.get('lines', [])
        self.bump('applied: ' + '; '.join(self.applied) + (' · saved' if self.path else ' · in memory (not saved)'))
        return self.applied

    def undo(self) -> str:
        with self.lock:
            if self.busy():
                raise RuntimeError('a run is going on: wait for it')
            text = self.fs.undo()
            self.applied = []
        self.bump(text)
        return text

    def discard(self, tag):
        with self.lock:
            if self.busy():
                raise RuntimeError('a run is going on: wait for it')
            if self.result is not None:
                self.result.rows = [r for r in self.result.rows if r.tag != tag]
                if not self.result.rows:
                    self.result = None
            with self.frame_cv:
                self.frames.pop(tag, None)
        self.bump(f'{tag}: result discarded')

    def results_zip(self) -> bytes:
        with self.lock:
            if self.result is None:
                raise ValueError('no results yet')
            items = self.AC.files(self.result, self.project)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            for name, data in items:
                z.writestr(name, data)
        return buf.getvalue()

    # ------------------------------------------------------------ live views
    def _on_frame(self, tag, g, corners=None):
        if self.cancel_flag:
            raise self.AC.Cancelled()
        sess = self.session
        if self.pace > 0 and sess is not None:
            row = sess.rows.get(tag)
            if row is not None and row.source_kind != 'live':          # files and synthetic footage at a watchable rate
                now = time.monotonic()
                last = self._paced.get(tag, 0.0)
                wait = 1.0 / self.pace - (now - last)
                if wait > 0:
                    time.sleep(wait)
                self._paced[tag] = time.monotonic()
        self.put_frame(tag, g, corners)
        self.bump()

    def put_frame(self, tag, g, corners=None):
        import cv2
        g = np.asarray(g)
        h, w = g.shape[:2]
        s = min(1.0, PREVIEW_SIDE / float(max(w, h)))
        img = cv2.cvtColor(g if g.ndim == 2 else cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if s < 1.0:
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        if corners is not None and len(corners):
            c = self.camera(tag)
            hexc = SLOT_COLOURS[(c.slot if c is not None else 0) % 8].lstrip('#')
            bgr = tuple(int(hexc[i:i + 2], 16) for i in (4, 2, 0))
            r = max(2, int(round(img.shape[1] / 220)))
            for x, y in np.asarray(corners, float).reshape(-1, 2) * s:
                cv2.circle(img, (int(round(x)), int(round(y))), r, bgr, -1, cv2.LINE_AA)
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            return
        self.publish(tag, jpg.tobytes(), w, h)

    def publish(self, key, jpeg: bytes, w: int, h: int):
        """Make a JPEG the newest view under key (a camera's tag): the views (/api/stream/KEY, /api/frame/KEY.jpg)
        waiting on it send it at once. w, h: the size of the image it was made from."""
        with self.frame_cv:
            prev = self.frames.get(key)
            self.frames[key] = {'jpeg': jpeg, 'seq': (prev['seq'] + 1) if prev else 1, 'w': w, 'h': h,
                                't': time.time()}
            self.frame_cv.notify_all()

    def frame(self, tag):
        with self.frame_cv:
            return self.frames.get(tag)

    def wait_frame(self, tag, seq, timeout=5.0):
        with self.frame_cv:
            self.frame_cv.wait_for(lambda: (self.frames.get(tag) or {}).get('seq', 0) != seq, timeout)
            return self.frames.get(tag)

    def preview(self, tag):
        """Show the camera's source before a run (aiming it): read frames until nobody watches or a run starts."""
        AC = self.AC
        self.stitch.stop(wait=True)               # the newest wish wins: the preview reads one of the same cameras
        with self.lock:
            if self.busy():
                raise RuntimeError('a run is going on: its views are live already')
            c = self.camera(tag)
            if c is None:
                raise KeyError(f'no visible camera {tag!r}')
            plan = self.plans.get(tag)
            spec = plan.source if plan else ''
            if spec == 'stream':
                spec = (self.project.streams or {}).get(tag, '')
            if not spec:
                raise ValueError(f'{tag} has no source: pick one first')
            self._stop_preview()
            self.preview_tag = tag
            self._preview_seen = time.monotonic()
            stop = self._preview_stop = threading.Event()
            p = self.project
            st = copy.deepcopy(self.st)
            st.seconds = 600.0
            module, lens = p.module_for(c), p.nominal_lens_for(c)

        def work():
            src = None
            try:
                src = AC.Source(spec, st, module, lens, p, c, None, seed=c.slot)
                period = 1.0 / (self.pace or 8.0)
                while not stop.is_set():
                    if time.monotonic() - self._preview_seen > PREVIEW_IDLE_S:
                        break
                    t0 = time.monotonic()
                    f = src.next(stop.is_set)
                    if f is None:
                        src.close()
                        if src.kind != 'synthetic':
                            if src.error and not stop.is_set():          # the view ended for a reason: say it
                                self.bump(_masked(f'{tag} preview: {src.error}')[:240])
                            break
                        src = AC.Source(spec, st, module, lens, p, c, None, seed=c.slot)   # loop the try-out
                        continue
                    self.put_frame(tag, f[0])
                    stop.wait(max(0.0, period - (time.monotonic() - t0)))
            except Exception as e:                           # noqa: BLE001 — shown on the page
                self.bump(_masked(f'{tag} preview: {type(e).__name__}: {e}')[:240])
            finally:
                if src is not None:
                    src.close()
                with self.lock:
                    if self.preview_tag == tag and self._preview_stop is stop:
                        self.preview_tag = ''
                self.bump()
        threading.Thread(target=work, daemon=True, name=f'coach-preview-{tag}').start()
        self.bump()

    def watching(self, tag):
        if tag == self.preview_tag:
            self._preview_seen = time.monotonic()

    def stitch_start(self, view):
        """Show the live streams stitched into `view` (coach/stitched.py VIEW_IDS; KeyError for another). A camera's
        preview stops for it (the newest wish wins); during a calibration run it is refused (RuntimeError: both
        would read the same cameras), as it is with fewer than two cameras that have a live stream."""
        from .stitched import VIEW_IDS, live_tags
        if view not in VIEW_IDS:
            raise KeyError(f'no stitched view {view!r}')
        with self.lock:
            if self.busy():
                raise RuntimeError('a calibration is running: the stitched view waits until it ends (both would read '
                                   'the same cameras)')
            if len(live_tags(self.project)) < 2:
                raise RuntimeError('a stitched view needs at least two cameras with a live stream (set them in the '
                                   'app: Calibrate ▸ Live rig)')
            if self.preview_tag:
                self._stop_preview()
        self.stitch.start(view)
        self.bump()

    def _stop_preview(self):
        self._preview_stop.set()
        self.preview_tag = ''

    def _watch(self):
        """A heartbeat for the state's figures that change without an event (a run thread ending by itself)."""
        alive = False
        while not self._closed.wait(0.5):
            now = self.busy()
            if now != alive:
                alive = now
                self.bump()

    def close(self):
        """Cancel any run and stop the preview, the stitched view and the heartbeat thread (the server is going
        away)."""
        self.cancel()
        with self.lock:
            self._stop_preview()
        self.stitch.stop()
        self._closed.set()


# =========================================================================== HTTP
class CoachServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, coach: Coach, token: str, certfile=None, keyfile=None, quiet=False):
        super().__init__(addr, CoachHandler)
        self.coach, self.token, self.quiet = coach, token, quiet
        self.tls = bool(certfile)
        self.https_front = False          # HTTPS ends in front of it (tailscale serve): the cookie is Secure too
        if certfile:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(certfile, keyfile)
            self.socket = ctx.wrap_socket(self.socket, server_side=True)

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (OSError, ssl.SSLError)):         # a phone that went away mid-answer
            return
        super().handle_error(request, client_address)


class CoachHandler(BaseHTTPRequestHandler):
    server_version = 'VantageCoach'
    protocol_version = 'HTTP/1.1'
    timeout = 60

    def log_message(self, fmt, *args):
        if not self.server.quiet:
            # the pairing link carries the token: it never goes into the log (a journal others may read)
            sys.stderr.write('coach: ' + re.sub(r'([?&]t=)[^&\s"]*', r'\1***', fmt % args) + '\n')

    # ------------------------------------------------------------ answers
    def _send(self, status, body: bytes, ctype='application/json', headers=None):
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _json(self, status, doc, headers=None):
        self._send(status, json.dumps(doc).encode('utf-8'), headers=dict({'Cache-Control': 'no-store'},
                                                                         **(headers or {})))

    def _error(self, status, message):
        self._json(status, {'error': message})

    def _authed(self) -> bool:
        tok = self.server.token
        auth = self.headers.get('Authorization', '')
        if auth.startswith('Bearer ') and hmac.compare_digest(auth[7:].strip().encode(), tok.encode()):
            return True
        for part in self.headers.get('Cookie', '').split(';'):
            k, _, v = part.strip().partition('=')
            if k == COOKIE and hmac.compare_digest(unquote(v).encode(), tok.encode()):
                return True
        return False

    def _body(self) -> dict:
        try:
            n = int(self.headers.get('Content-Length', '0') or 0)
        except ValueError:
            n = 0
        if n > MAX_BODY:
            raise ValueError('body too large')
        raw = self.rfile.read(n) if n > 0 else b''
        if not raw:
            return {}
        d = json.loads(raw.decode('utf-8'))
        if not isinstance(d, dict):
            raise ValueError('the body must be a JSON object')
        return d

    # ------------------------------------------------------------ routing
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        if path == '/pair':
            return self._pair(q.get('t', ''))
        if not path.startswith('/api/'):
            return self._static(path)
        if not self._authed():
            return self._error(401, 'not paired: scan the QR code the server printed')
        c = self.server.coach
        try:
            if self.command == 'HEAD' and (path == '/api/events' or path.startswith('/api/stream/') or
                                           (path.startswith('/api/stitch/') and path.endswith('.mjpg'))):
                return self._send(200, b'', 'text/event-stream' if path == '/api/events' else  # a stream's headers
                                  'multipart/x-mixed-replace; boundary=vframe', {'Cache-Control': 'no-store'})
            if path == '/api/state':
                return self._json(200, c.state())
            if path == '/api/events':
                return self._events()
            if path.startswith('/api/stream/'):
                return self._mjpeg(unquote(path[len('/api/stream/'):]))
            if path.startswith('/api/stitch/') and path.endswith(('.mjpg', '.jpg')):
                return self._stitched(path)
            if path.startswith('/api/frame/') and path.endswith('.jpg'):
                f = c.frame(unquote(path[len('/api/frame/'):-4]))
                if f is None:
                    return self._error(404, 'no view yet')
                return self._send(200, f['jpeg'], 'image/jpeg', {'Cache-Control': 'no-store'})
            if path in ('/api/board.png', '/api/board.json'):
                return self._board(q, path.endswith('.json'))
            if path == '/api/results.zip':
                data = c.results_zip()
                return self._send(200, data, 'application/zip',
                                  {'Content-Disposition': download_name(c.project.name)})
            if path == '/api/health':
                return self._json(200, {'service': SCHEMA, 'version': _version()})
        except ValueError as e:
            return self._error(400, _masked(e))
        except Exception as e:                               # noqa: BLE001 — an answer, not a dropped connection
            self.log_error('%s', f'{type(e).__name__}: {e}')
            return self._error(500, _masked(f'{type(e).__name__}: {e}')[:240])
        return self._error(404, 'no such thing')

    def do_POST(self):
        path = urlparse(self.path).path
        # an answer given before the body is read closes the connection: the unread body would otherwise be taken
        # for the next request on it (and answered as a second, bad one)
        if not path.startswith('/api/'):
            self.close_connection = True
            return self._error(404, 'no such thing')
        if not self._authed():
            self.close_connection = True
            return self._error(401, 'not paired: scan the QR code the server printed')
        # a page of another site cannot post here with the cookie (SameSite=Strict); a JSON body is required too
        if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
            self.close_connection = True
            return self._error(415, 'send JSON')
        c = self.server.coach
        try:
            try:
                d = self._body()
            except ValueError:
                self.close_connection = True                 # a body too large is left unread
                raise
            tags = d.get('tags')
            if tags is not None and not (isinstance(tags, list) and all(isinstance(t, str) for t in tags)):
                raise ValueError('tags: a list of camera tags')
            if path == '/api/plan':
                c.set_plan(str(d.get('tag', '')), d.get('source'), d.get('method'), d.get('unit_id'))
            elif path == '/api/settings':
                c.set_settings({k: v for k, v in d.items() if k in c.AC.AutoSettings().to_dict()})
            elif path == '/api/start':
                c.start(tags)
            elif path == '/api/stop':
                c.stop(d.get('tag') or None)
            elif path == '/api/cancel':
                c.cancel()
            elif path == '/api/preview':
                c.preview(str(d.get('tag', '')))
            elif path == '/api/apply':
                return self._json(200, {'applied': c.apply(tags), 'state': c.state()})
            elif path == '/api/undo':
                return self._json(200, {'undone': c.undo(), 'state': c.state()})
            elif path == '/api/discard':
                c.discard(str(d.get('tag', '')))
            else:
                return self._error(404, 'no such thing')
        except KeyError as e:
            return self._error(404, str(e.args[0]) if e.args else 'no such camera')
        except (ValueError, json.JSONDecodeError) as e:
            return self._error(400, _masked(e))
        except RuntimeError as e:                            # busy, or the file changed / is open in a window
            return self._error(409, _masked(e))
        except Exception as e:                               # noqa: BLE001 — an answer, not a dropped connection
            self.log_error('%s', f'{type(e).__name__}: {e}')
            return self._error(500, _masked(f'{type(e).__name__}: {e}')[:240])
        return self._json(200, {'ok': True, 'state': c.state()})

    # ------------------------------------------------------------ pages
    def _pair(self, t):
        if not t or not hmac.compare_digest(t.encode(), self.server.token.encode()):
            return self._send(403, b'<!doctype html><meta charset="utf-8"><title>Vantage</title><p>This pairing '
                                   b'link is not this server\'s: scan the QR code it printed.', 'text/html')
        cookie = f'{COOKIE}={quote(t)}; Path=/; Max-Age={30 * 86400}; HttpOnly; SameSite=Strict' + \
            ('; Secure' if self.server.tls or self.server.https_front else '')
        self._send(302, b'', 'text/plain', {'Location': '/', 'Set-Cookie': cookie, 'Cache-Control': 'no-store'})

    def _static(self, path):
        if path in ('', '/'):
            path = '/index.html'
        if path.startswith('/fonts/'):
            base, name = FONTS, path[len('/fonts/'):]
            if not name.lower().endswith('.ttf'):
                return self._error(404, 'no such thing')
        else:
            base, name = WEB, path.lstrip('/')
        full = os.path.realpath(os.path.join(base, name))
        if not full.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(full):
            return self._error(404, 'no such thing')
        ctype = {'.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
                 '.html': 'text/html; charset=utf-8', '.webmanifest': 'application/manifest+json',
                 '.svg': 'image/svg+xml', '.ttf': 'font/ttf', '.png': 'image/png'}.get(
            os.path.splitext(full)[1].lower(), mimetypes.guess_type(full)[0] or 'application/octet-stream')
        with open(full, 'rb') as fh:
            data = fh.read()
        headers = {'Cache-Control': 'no-cache'}
        if name == 'sw.js':
            headers['Service-Worker-Allowed'] = '/'
        if full.endswith('.html'):
            headers['Content-Security-Policy'] = ("default-src 'self'; img-src 'self' blob: data:; "
                                                  "style-src 'self'; script-src 'self'; connect-src 'self'; "
                                                  "font-src 'self'; manifest-src 'self'; frame-ancestors 'none'")
        self._send(200, data, ctype, headers)

    def _events(self):
        c = self.server.coach
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'keep-alive')
        self.end_headers()
        self.close_connection = True
        last, beat = -1, time.monotonic()
        try:
            while True:
                with c.changed:
                    c.changed.wait_for(lambda: c.rev != last, timeout=10.0)
                    rev = c.rev
                if rev != last:
                    last = rev
                    self.wfile.write(b'data: ' + json.dumps(c.state()).encode('utf-8') + b'\n\n')
                    self.wfile.flush()
                    time.sleep(0.12)                             # at most ~8 states a second per phone
                elif time.monotonic() - beat > 10:
                    self.wfile.write(b': beat\n\n')
                    self.wfile.flush()
                    beat = time.monotonic()
        except (BrokenPipeError, ConnectionResetError, OSError, ssl.SSLError):
            return

    def _stitched(self, path):
        """/api/stitch/VIEW.mjpg (the stream) or .jpg (one frame): 404 for a view not offered, 409 while it cannot
        run (a calibration, fewer than two live streams)."""
        from .stitched import KEY
        c = self.server.coach
        name, _, ext = path[len('/api/stitch/'):].rpartition('.')
        view = unquote(name)
        try:
            c.stitch_start(view)
        except KeyError:
            return self._error(404, f'no stitched view {view!r}')
        except RuntimeError as e:
            return self._error(409, _masked(e))
        if ext == 'mjpg':
            return self._mjpeg(view, stitched=True)
        f = c.frame(KEY + view)
        if f is None or not c.stitch.frames:                # none yet, or one of an earlier run: wait for a new one
            f = c.wait_frame(KEY + view, f['seq'] if f else 0, timeout=20.0)
        if f is None:
            return self._error(404, 'no view yet')
        return self._send(200, f['jpeg'], 'image/jpeg', {'Cache-Control': 'no-store'})

    def _mjpeg(self, tag, stitched=False):
        c = self.server.coach
        if not stitched and c.camera(tag) is None:
            return self._error(404, f'no visible camera {tag!r}')
        from .stitched import KEY
        key = KEY + tag if stitched else tag
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=vframe')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.close_connection = True
        seq, sent, again = -1, 0.0, False
        try:
            self.wfile.write(b'--vframe\r\n')
            while True:
                if stitched:
                    c.stitch.watching()
                else:
                    c.watching(tag)
                f = c.wait_frame(key, seq, timeout=0.4 if again else 4.0)
                if f is None:
                    # nothing to send yet, so a phone that went away is not noticed by a failed write: a client of
                    # this stream sends nothing after its request, so a readable socket means it closed (or broke
                    # the protocol). Either way the view ends; a page still there opens it again.
                    if self._client_gone():
                        return
                    continue
                if f['seq'] == seq:
                    # nothing new. A browser shows a part only once the next one starts, so the last frame is sent
                    # again once shortly after (the view of a finished run shows), then every few seconds
                    if not again and time.monotonic() - sent < 3.5:
                        continue
                    again = False
                else:
                    again = True
                seq = f['seq']
                sent = time.monotonic()
                self.wfile.write(b'Content-Type: image/jpeg\r\nContent-Length: ' + str(len(f['jpeg'])).encode() +
                                 b'\r\n\r\n' + f['jpeg'] + b'\r\n--vframe\r\n')
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError, ssl.SSLError):
            return

    def _client_gone(self) -> bool:
        try:
            return bool(select.select([self.connection], [], [], 0)[0])
        except (OSError, ValueError):
            return True

    def _board(self, q, as_json=False):
        """A ChArUco board for the phone's or tablet's own screen, every square a whole number of its pixels (PNG),
        or what it means (JSON: the board text for the settings, the ruler check, the distances, the warnings)."""
        import cv2
        from ..core import screen_board as SB
        c = self.server.coach

        def num(k, d=0.0):
            try:
                v = float(q.get(k, d))
            except ValueError:
                raise ValueError(f'{k}: a number') from None
            return v if np.isfinite(v) else d
        w, h = int(num('w')), int(num('h'))
        if not (0 < w <= MAX_BOARD_PX and 0 < h <= MAX_BOARD_PX):
            raise ValueError(f'w, h: the screen\'s size in pixels, 16 to {MAX_BOARD_PX} a side')
        screen = SB.Screen(w, h, diagonal_in=num('diagonal_in'), pitch_mm=num('pitch_mm'), name='coach')
        cam = c.camera(q.get('tag', '')) if q.get('tag') else None
        module = lens = None
        if cam is not None:
            module, lens = c.project.module_for(cam), c.project.nominal_lens_for(cam)
        b = SB.plan(screen, int(num('square_px')) or None, module, lens)
        if num('measured_mm') > 0:
            b = SB.corrected(b, num('measured_mm'), module, lens)
        if as_json:
            doc = b.to_dict()
            return self._json(200, {'board': f'charuco:{b.spec.squares_x}x{b.spec.squares_y}',
                                    'square_mm': round(b.square_mm, 4), 'marker_mm': round(b.spec.marker_mm, 4),
                                    'square_px': b.square_px, 'pitch_mm': round(b.pitch_mm, 5),
                                    'pitch_source': b.pitch_source, 'ruler': doc['ruler'],
                                    'distance': doc['distance'], 'near_m': doc['near_m'], 'far_m': doc['far_m'],
                                    'positions': doc['positions'], 'warnings': doc['warnings'],
                                    'camera': cam.tag if cam is not None else ''})
        ok, png = cv2.imencode('.png', b.image())
        if not ok:
            raise ValueError('the board could not be drawn')
        self._send(200, png.tobytes(), 'image/png', {'Cache-Control': 'no-store'})


# =========================================================================== start
def lan_address() -> str:
    """This machine's address on its default route's network (nothing is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.254.254.254', 1))
        return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'
    finally:
        s.close()


def qr_text(data: str) -> str:
    """The QR code of data for a terminal: two rows of modules per line (half blocks), dark on light."""
    from ..core import qr
    m = np.pad(qr.encode(data), 2)
    if m.shape[0] % 2:
        m = np.vstack([m, np.zeros((1, m.shape[1]), bool)])
    rows = []
    for y in range(0, m.shape[0], 2):
        line = ''
        for x in range(m.shape[1]):
            top, bot = m[y, x], m[y + 1, x]
            line += ' ' if top and bot else '▄' if top else '▀' if bot else '█'
        rows.append(line)
    return '\n'.join(rows)


TS_INSTALL = ('Tailscale is not installed here. Install it (https://tailscale.com/download/linux: '
              '`curl -fsSL https://tailscale.com/install.sh | sh`), then `sudo tailscale up`, and install the Tailscale '
              'app on the phone with the same account.')


def tailscale_info(exe: str | None = None, socket_path: str = '') -> dict:
    """This machine on its tailnet: {'cmd' (the CLI and its --socket), 'dns' (MagicDNS name, '' without), 'ip4',
    'https' (certificates enabled for the tailnet)}. socket_path: a tailscaled of its own (one a user runs without root,
    --tun=userspace-networking). SystemExit with what to do when Tailscale is missing, stopped or logged out."""
    exe = exe or os.environ.get('VANTAGE_TS_EXE') or shutil.which('tailscale')
    if not exe or not os.path.exists(exe):
        raise SystemExit(TS_INSTALL)
    socket_path = socket_path or os.environ.get('VANTAGE_TS_SOCKET', '')
    cmd = [exe] + ([f'--socket={socket_path}'] if socket_path else [])
    try:
        r = subprocess.run(cmd + ['status', '--json'], capture_output=True, text=True, timeout=15)
        d = json.loads(r.stdout or '{}')
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        raise SystemExit(f'tailscale status failed: {e}') from None
    state = d.get('BackendState', '')
    if state != 'Running':
        raise SystemExit(f'Tailscale is {state or "not running"} here: `tailscale up` (and log in) first.')
    me = d.get('Self') or {}
    ips = [ip for ip in (me.get('TailscaleIPs') or []) if ':' not in ip]
    dns = str(me.get('DNSName') or '').rstrip('.')
    return {'cmd': cmd, 'dns': dns, 'ip4': ips[0] if ips else '', 'https': bool(d.get('CertDomains')) and bool(dns)}


def tailscale_serve(info: dict, public_port: int, local_port: int, https: bool = True, wait_s: float = 3.0):
    """`tailscale serve --https=PORT (or --http=PORT) http://127.0.0.1:LOCAL` in the foreground, as a child of this
    server (it stops with it; nothing is left in Tailscale's saved configuration). (process, '') when it is up,
    (None, why) when it exited at once (no operator right, the port taken …)."""
    cmd = info['cmd'] + ['serve', f'--{"https" if https else "http"}={public_port}', f'http://127.0.0.1:{local_port}']

    def die_with_parent():                       # Linux: the child gets SIGTERM if the coach is killed outright
        try:
            import ctypes
            ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, 15)          # PR_SET_PDEATHSIG, SIGTERM
        except (OSError, AttributeError):
            pass
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                stdin=subprocess.DEVNULL, preexec_fn=die_with_parent if sys.platform == 'linux' else None)
    except OSError as e:
        return None, str(e)
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait_s:
        if proc.poll() is not None:
            out = (proc.stdout.read() if proc.stdout else '').strip()
            hint = ''
            if 'denied' in out.lower() or 'operator' in out.lower():
                hint = ' — let your user run it once: `sudo tailscale set --operator=$USER`'
            return None, (out.splitlines()[-1] if out else f'exit {proc.returncode}') + hint
        time.sleep(0.1)
    threading.Thread(target=lambda: proc.stdout and proc.stdout.read(), daemon=True).start()   # drain its output
    return proc, ''


def stop_child(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def load(path='', template='', sample=False):
    """(project, path or '') — a .vantage file or a project folder (refused when a Vantage window has it open: the
    coach writes to it), else a template or the sample, in memory."""
    from ..core import samples
    from ..core.project import Project
    if path:
        from ..core import project_dir as PD
        from ..mcp.session import same_file, windows
        path = os.path.realpath(path)
        if not ((path.lower().endswith('.vantage') and os.path.isfile(path)) or PD.is_project_dir(path)):
            raise SystemExit(f'{path} is not a .vantage project file or a project folder')
        if any(same_file(w.get('path', ''), path) for w in windows()):
            raise SystemExit(f'{os.path.basename(path)} is open in a Vantage window: close it there first (the '
                             'coach saves to the file)')
        return Project.load(path), path
    if template:
        return samples.template_project(template), ''
    if sample:
        return samples.tigor_sample_project(), ''
    raise SystemExit('give a .vantage project, --template KEY or --sample')



TOKEN_RE = re.compile(r'[A-Za-z0-9_-]{16,128}')


def token_from_file(path) -> tuple[str, bool]:
    """(the token kept in path, whether it was made now). A missing file gets a new random token, written readable only
    by the user (its folder made 0700); an existing one must hold a token of 16 to 128 URL-safe characters, and is
    made readable only by the user when it was not."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as fh:
            t = fh.read(4096).strip()
        if not TOKEN_RE.fullmatch(t):
            raise ValueError(f'{path} does not hold a token (16 to 128 letters, digits, - or _): delete it for a new one')
        if os.stat(path).st_mode & 0o077:
            os.chmod(path, 0o600)
        return t, False
    os.makedirs(os.path.dirname(path) or '.', mode=0o700, exist_ok=True)
    t = secrets.token_urlsafe(18)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        fh.write(t + '\n')
    return t, True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='vantage --coach-server', description='The calibration coach: automatic '
                                 'calibration from a phone or tablet beside the car (a PWA served by this machine).')
    ap.add_argument('project', nargs='?', default='', help='a .vantage project file or project folder')
    ap.add_argument('--template', default='', help='a template project, in memory (sedan, suv, …)')
    ap.add_argument('--sample', action='store_true', help='the sample project, in memory')
    ap.add_argument('--host', default='127.0.0.1', help='address to listen on (0.0.0.0: every network, for the phone)')
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--cert', default='', help='TLS certificate chain (PEM): the page then installs as an app')
    ap.add_argument('--key', default='', help='TLS private key (PEM)')
    ap.add_argument('--token', default='', help='the pairing token (default: VANTAGE_COACH_TOKEN, else a random one)')
    ap.add_argument('--token-file', default='',
                    help='keep the pairing token in this file (made on the first start, readable only by you), so a '
                         'restart leaves the phone paired; delete the file for a new token')
    ap.add_argument('--sources', default='', help='a folder of videos / frame folders the phone may pick as sources')
    ap.add_argument('--pace', type=float, default=0.0,
                    help='play files and synthetic footage at this many frames a second (0: as fast as read)')
    ap.add_argument('--board', default='', help='the board, e.g. charuco:10x7 (default the automatic page\'s)')
    ap.add_argument('--square', type=float, default=0.0, help='the board\'s square size, mm')
    ap.add_argument('--quiet', action='store_true', help='no request log')
    ap.add_argument('--tailscale', nargs='?', const='auto', default='', choices=('auto', 'serve', 'http', 'ip'),
                    help='reach it over Tailscale: serve (HTTPS with the tailnet\'s certificate through `tailscale '
                         'serve`: the page installs as an app), http (plain HTTP through `tailscale serve`, still '
                         'encrypted by WireGuard), ip (listen on the tailnet address itself), auto (serve when the '
                         'tailnet has HTTPS certificates, else http)')
    ap.add_argument('--ts-port', type=int, default=8443, help='the HTTPS port tailscale serve answers on (8443)')
    ap.add_argument('--ts-socket', default='', help='the socket of a tailscaled of its own (default VANTAGE_TS_SOCKET): '
                    'one run without root, --tun=userspace-networking')
    a = ap.parse_args(argv)
    if bool(a.cert) != bool(a.key):
        ap.error('--cert and --key go together')
    from ..core import auto_calib as AC
    project, path = load(a.project, a.template, a.sample)
    st = AC.AutoSettings()
    if a.board or a.square:
        st = AC.AutoSettings.from_dict(dict(st.to_dict(), **({'board': a.board} if a.board else {}),
                                            **({'square_mm': a.square} if a.square else {})))
        try:
            st.pattern()
        except ValueError as e:
            ap.error(str(e))
    token, token_note = a.token or os.environ.get('VANTAGE_COACH_TOKEN', ''), ''
    if not token and a.token_file:
        try:
            token, made = token_from_file(a.token_file)
        except (OSError, ValueError) as e:
            ap.error(f'--token-file: {e}')
        token_note = (f'A new pairing token, kept in {a.token_file}: restarts keep the phone paired (delete the file '
                      'for a new one).') if made else f'The pairing token kept in {a.token_file}.'
    token = token or secrets.token_urlsafe(18)
    coach = Coach(project, path, a.sources, a.pace, st)
    child, notes, url_base = None, [token_note] if token_note else [], ''
    host_bind = a.host
    if a.tailscale:
        if a.cert:
            ap.error('--tailscale and --cert: Tailscale gives the certificate (or choose --tailscale ip)')
        ts = tailscale_info(socket_path=a.ts_socket)
        mode = a.tailscale
        if mode == 'auto':
            mode = 'serve' if ts['https'] else 'http'
            if not ts['https']:
                notes.append('The tailnet has no HTTPS certificates: plain HTTP through Tailscale (encrypted by '
                              'WireGuard), but the phone will not install the page as an app. Turn on "HTTPS '
                              'Certificates" in the Tailscale admin console (DNS page) for that.')
        if mode == 'serve' and not ts['https']:
            raise SystemExit('tailscale serve with HTTPS needs the tailnet\'s certificates: turn them on in the '
                             'Tailscale admin console (DNS page), or use --tailscale ip')
        if mode in ('serve', 'http'):
            https = mode == 'serve'
            pub = a.ts_port if https else a.port
            child, why = tailscale_serve(ts, pub, a.port, https)
            if child is None:
                notes.append(f'tailscale serve did not start ({why}): listening on the tailnet address instead.')
                mode = 'ip'
            else:
                host_bind = '127.0.0.1'                     # only Tailscale reaches it, through serve
                url_base = (f'https://{ts["dns"]}' + ('' if pub == 443 else f':{pub}') if https
                            else f'http://{ts["ip4"] or ts["dns"]}:{pub}')
        if mode == 'ip':
            if not ts['ip4']:
                raise SystemExit('this machine has no Tailscale IPv4 address')
            host_bind = ts['ip4']
            url_base = f'http://{ts["ip4"]}:{a.port}'
    try:
        srv = CoachServer((host_bind, a.port), coach, token, a.cert or None, a.key or None, a.quiet)
    except OSError as e:
        stop_child(child)
        raise SystemExit(f'cannot listen on {host_bind}:{a.port}: {e}') from None
    srv.https_front = child is not None
    port = srv.server_address[1]
    if not url_base:
        scheme = 'https' if a.cert else 'http'
        host = lan_address() if a.host in ('0.0.0.0', '') else a.host
        url_base = f'{scheme}://{host}:{port}'
    url = f'{url_base}/pair?t={token}'
    print(f'Vantage calibration coach · {project.name} · {project.variant.name}'
          + (f' · {os.path.basename(path)}' if path else ' · in memory (applied results are not saved)'))
    print(qr_text(url))
    print(f'Open on the phone: {url}', flush=True)
    for n in notes:
        print(n, file=sys.stderr)
    if a.tailscale:
        print('Over Tailscale: only devices on your tailnet reach it (the phone needs the Tailscale app, logged in).',
              file=sys.stderr)
    elif a.host in ('0.0.0.0', '') and not a.cert:
        print('Plain HTTP on every network: the token and the views travel in the clear. Keep it on the car\'s '
              'network, use --tailscale, or give --cert/--key (the page then installs as an app).', file=sys.stderr)
    elif a.host in ('127.0.0.1', 'localhost'):
        print('Listening on this machine only: --tailscale (or --host 0.0.0.0) lets the phone reach it.',
              file=sys.stderr)
    import signal

    def on_term(*_):                             # systemd's stop, timeout(1): tidy up as Ctrl-C does
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    try:
        srv.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        coach.close()
        srv.server_close()
        stop_child(child)
    return 0


if __name__ == '__main__':
    sys.exit(main())
