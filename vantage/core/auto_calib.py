"""Automatic calibration: every camera of a variant calibrated with as little hand work as possible (no Qt).

Per camera a source (the project's live stream, a video, a folder of frames, a recording of a drive, a 360 stitcher
project, or synthetic footage) and a method, decided from what the first frames show unless the user sets one:

- a ChArUco board (or a chessboard) in view: the board lens calibration (core.calib: detect_board, calibrate,
  coach_status, corner_coverage);
- no board, the camera turning, the scenery far: the lens calibration from a pan (core.pan_calib: PanCollector);
- the car's body in view and the vehicle moving: the installation check (core.asbuilt) measures the camera's pose
  from a recording of the drive (poses, not intrinsics);
- a stitcher project: its lens records (core.stitcher_lens: read, assign, apply_records).

The decision looks at a few sampled frames with cheap detectors: in how many of them a board is found; between
consecutive frames, SIFT matches (core.pan_calib's matcher) and the share of them one rotation explains under the
library lens (a pan) with the turn angle; the share of the image that stays still while the rest changes (the car's
body); the mean image change (the view moves at all). The evidence is kept with the decision and shown.

Collection takes a frame only when it is useful: exposed (mean grey level 25-235), sharp (variance of the Laplacian
not under 40 % of the recent frames'), and for a board a new pose (corners in a coverage cell no kept view reached, or
the board moved or changed size); the pan collector has its own gates (a turn since the last kept frame). It stops by
itself when the coach says the lens is pinned (board: calib.coach_status 'locked', at least MIN_BOARD_VIEWS views) or
the pan is complete (PanCollector.status 'ready'), at the time limit (live sources), when the source ends, or when the
user stops it. Frames are kept grey and downscaled to max_side, at most max_views of them per camera (a pan keeps
features only), so several cameras can collect at once within a few hundred MB.

Validation (per camera): the solve's RMS, the standard errors and locks it reports, the difference from the library
lens and from the camera's current calibration (calib.model_difference over the image), and a held-out check: every
fifth board view (or pan keyframe) is left out of the solve and its reprojection error under the result reported,
beside the library lens's on the same data. Gates: the focal length within focal_tol_pct of the datasheet lens's,
the principal point within centre_frac of the full frame's width and height from its centre, a Kannala-Brandt curve
that rises over the lens's field (lens.monotonic), the record fits the camera (calib.fatal_problems, crop modes), the
RMS and the held-out error under their limits. A result that fails a gate is 'needs attention' with the reasons and
is never applied.

Crop modes (core.sensor_modes): frames are calibrated against the module of the mode they show (the camera's mode,
its full frame, or another mode of its module whose size they have); frames that fit none are refused with a plain
message. Records are stored on the full frame (record_on_full_frame), so they serve the camera in any mode; the files
for the Jetson are written in the camera's own image (record_in_image).

Apply: every solved result as one undo step (the caller's store.edit), each record naming its method, source, unit
id (the camera label's, read from a frame when the label is in view) and date; a pose from the installation check only
for the cameras the user ticks (measured, but a pose changes the plan).

Exports: a report (JSON and a PDF with each camera's method, figures, gates and coverage map) and per camera the files
a Jetson pipeline loads: OpenCV YAML (calib.to_opencv_yaml), ROS camera_info YAML and one Kalibr camchain (the lens
part)."""
from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np

SCHEMA = 'vantage.auto_calibration/1'
METHODS = ('auto', 'board', 'pan', 'pose', 'stitcher', 'skip')
METHOD_TEXT = {'auto': 'decide from the frames', 'board': 'board lens calibration', 'pan': 'lens calibration from a pan',
               'pose': 'installation check (pose)', 'stitcher': 'lens import from a stitcher project',
               'skip': 'skipped', 'none': 'nothing to calibrate from'}
STATES = ('to do', 'collecting', 'solving', 'solved', 'applied', 'needs attention', 'skipped')
SYNTHETIC = ('synthetic', 'synthetic:board', 'synthetic:pan', 'synthetic:drive')
STITCHER_EXTS = ('.pto', '.pts')
RECORDING_EXTS = ('.mcap', '.db3')
MIN_BOARD_VIEWS = 8                    # a board calibration is not called enough before this many views
HOLDOUT_EVERY = 5                      # every fifth view / keyframe is held out of the solve …
HOLDOUT_MIN = 10                       # … when there are at least this many
EXPOSURE = (25.0, 235.0)               # mean grey level a useful frame lies within
BLUR_SHARE = 0.4                       # a frame sharper than this share of the recent frames' median is kept
ROTATION_SHARE = 0.7                   # a pan: one rotation explains at least this share of the moving features
LABEL_EVERY = 15                       # look for the camera's label QR in every n-th frame until it is read
LIVE_RECONNECTS = 3                    # a live stream that drops mid-collection is opened again this often
OFF_LINK_NOTE = 'skipped: a consumer 360 camera, its maker\'s stitcher calibrates it'


class Cancelled(Exception):
    pass


# =========================================================================== settings and plans
@dataclass
class AutoSettings:
    board: str = 'charuco:10x7'         # the board (calib.parse_board's text): charuco:SXxSY or COLSxROWS
    square_mm: float = 40.0
    marker_mm: float = 0.0              # 0: the ChArUco default share of the square
    seconds: float = 60.0               # a live source is read for at most this long
    max_frames: int = 600               # frames read from a file at most
    max_views: int = 30                 # board views kept per camera at most
    max_side: int = 1280                # frames are kept grey and downscaled to this long side, px
    sample_frames: int = 8              # frames the decision looks at
    holdout: bool = True                # leave every fifth view / keyframe out of the solve and check it
    focal_tol_pct: float = 5.0          # gate: the focal length within this of the datasheet lens's
    centre_frac: float = 0.05           # gate: the principal point within this share of the width / height of centre
    rms_max_px: float = 1.0             # gate: the solve's RMS at most this (at the frames' resolution)
    workers: int = 2                    # cameras collected and solved at once

    LIMITS = {'square_mm': (0.5, 1000.0), 'marker_mm': (0.0, 1000.0), 'seconds': (2.0, 3600.0),
              'max_frames': (8, 2000), 'max_views': (6, 120), 'max_side': (320, 4096), 'sample_frames': (3, 30),
              'focal_tol_pct': (0.5, 50.0), 'centre_frac': (0.005, 0.5), 'rms_max_px': (0.05, 20.0),
              'workers': (1, 8)}

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items()}

    @staticmethod
    def from_dict(d) -> 'AutoSettings':
        """Tolerant of junk (a file or a tool argument): unknown keys ignored, numbers clamped to LIMITS."""
        st = AutoSettings()
        d = d if isinstance(d, dict) else {}
        if isinstance(d.get('board'), str) and d['board'].strip():
            st.board = d['board'].strip()[:64]
        if isinstance(d.get('holdout'), bool):
            st.holdout = d['holdout']
        for k, (lo, hi) in AutoSettings.LIMITS.items():
            v = d.get(k)
            if v is None or isinstance(v, bool):
                continue
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                f = min(max(f, lo), hi)
                setattr(st, k, int(round(f)) if isinstance(getattr(st, k), int) else f)
        return st

    def pattern(self):
        from .calib import parse_board
        return parse_board(self.board, self.square_mm, self.marker_mm)


@dataclass
class CameraPlan:
    tag: str
    source: str = ''                    # 'stream' (the project's), a path, a URL/device, 'synthetic…', '' = none
    method: str = 'auto'                # METHODS
    unit_id: str = ''                   # the label's unit id ('' = read from a frame, else the calibration's)
    note: str = ''                      # why the default is what it is (an off-link camera is skipped)

    def to_dict(self) -> dict:
        return asdict(self)


def default_plans(project, variant=None) -> dict:
    """{tag: CameraPlan} for the variant's visible cameras: the project's stream as the source when it has one, the
    method decided from the frames; a consumer 360 camera (off the platform's links) skipped."""
    from .rules import off_link
    v = variant or project.variant
    out = {}
    for c in v.cameras:
        if not c.visible:
            continue
        p = CameraPlan(c.tag, 'stream' if (project.streams or {}).get(c.tag) else '')
        try:
            if off_link(project, c):
                p.method, p.note = 'skip', OFF_LINK_NOTE
        except Exception:                                    # noqa: BLE001 — a module the rules cannot read
            pass
        out[c.tag] = p
    return out


def parse_spec(text: str, project, variant=None) -> dict:
    """--auto-calib SPEC -> {tag: CameraPlan}. SPEC: 'streams' (every camera with a stream in the project), a stitcher
    project (FILE.pto / FILE.pts: every camera from it), or TAG=SOURCE[:METHOD] pairs separated by commas (SOURCE a
    video, a folder, a recording, a stitcher file, 'stream' or 'synthetic:board|pan|drive'; METHOD one of METHODS).
    ValueError naming what is wrong."""
    v = variant or project.variant
    plans = default_plans(project, v)
    t = str(text or '').strip()
    if not t:
        raise ValueError('--auto-calib: give "streams", a stitcher project, or TAG=SOURCE pairs')
    if t.lower() == 'streams':
        out = {k: p for k, p in plans.items() if p.source == 'stream' and p.method != 'skip'}
        if not out:
            raise ValueError('--auto-calib streams: the project has no camera stream (File ▸ Live rig sets them)')
        return out
    if t.lower().endswith(STITCHER_EXTS) and '=' not in t:
        for p in plans.values():
            p.source, p.method = t, 'stitcher'
        return plans
    out = {}
    for part in t.split(','):
        tag, sep, src = part.partition('=')
        tag, src = tag.strip(), src.strip()
        if not sep or not tag or not src:
            raise ValueError(f'--auto-calib {part!r}: give TAG=SOURCE (e.g. F=board.mp4,ML=stream)')
        method = 'auto'
        head, colon, tail = src.rpartition(':')
        if colon and tail in METHODS and head:
            src, method = head, tail
        if tag not in plans:
            raise ValueError(f'--auto-calib: no visible camera {tag!r}. Cameras: ' + ', '.join(plans))
        out[tag] = CameraPlan(tag, src, method, plans[tag].unit_id)
    return out


# =========================================================================== sources
def source_kind(spec: str) -> str:
    """'' (none), 'synthetic', 'stream' (the project's, unresolved), 'stitcher', 'recording' (a ROS 2 bag or nuScenes
    folder: a drive), 'folder' (frames, or images per camera), 'video', or 'live' (a URL, device or pipeline)."""
    s = str(spec or '').strip()
    if not s:
        return ''
    low = s.lower()
    if low.startswith('synthetic'):
        return 'synthetic'
    if low == 'stream':
        return 'stream'
    if low.endswith(STITCHER_EXTS):
        return 'stitcher'
    if os.path.isdir(s):
        try:
            from .asbuilt import recording_kind
            if recording_kind(s) in ('rosbag', 'nuscenes'):
                return 'recording'
        except (OSError, ValueError):
            pass
        return 'folder'
    if os.path.isfile(s):
        return 'recording' if low.endswith(RECORDING_EXTS) else 'video'
    return 'live'


def shown_source(spec: str) -> str:
    """A source for tables and reports: a file's name, a stream with any password masked."""
    s = str(spec or '').strip()
    if not s:
        return 'none'
    kind = source_kind(s)
    if kind in ('stitcher', 'recording', 'folder', 'video'):
        return os.path.basename(os.path.normpath(s)) or s
    if kind == 'live':
        from .credentials import mask
        return mask(s)
    return s


def prep(frame, max_side: int) -> np.ndarray:
    """A frame as it is kept: grey uint8, its long side at most max_side (area-averaged)."""
    import cv2
    f = np.asarray(frame)
    if f.ndim == 3:
        f = cv2.cvtColor(f, cv2.COLOR_RGBA2GRAY if f.shape[2] == 4 else cv2.COLOR_RGB2GRAY)
    if f.dtype != np.uint8:
        f = np.clip(f, 0, 255).astype(np.uint8)
    h, w = f.shape[:2]
    s = max_side / float(max(w, h))
    if s < 1.0:
        f = cv2.resize(f, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(f)


def synthetic_truth(module, lens, seed: int = 0) -> dict:
    """The simulated unit synthetic footage is rendered through (a plausible unit-to-unit variation of the library
    lens, calib.simulated_unit), a record at the module's resolution."""
    from .calib import simulated_unit
    return simulated_unit(module, lens, seed=seed, serial=f'SIM{seed:04d}')


def synthetic_frames(kind: str, module, lens, n: int = 30, width: int = 480, seed: int = 0, rec: dict | None = None,
                     pattern=None):
    """Synthetic calibration footage through a known lens (rec, default synthetic_truth): 'board' a ChArUco board
    (pattern, default 10 × 7 squares of 40 mm) held over the image, a share cut off at its edges; 'pan' the camera
    turning at textured scenery far away (core.pan_synth); 'drive' the car moving forward through a textured
    corridor with its body in the lower fifth of the image. A generator of (grey frame, time s), rendered one frame
    at a time (a board) so stopping early saves the rest."""
    from .calib import CharucoSpec, charuco_poses, is_charuco, render_charuco, unit_lens
    from .lens import resolve
    truth = rec or synthetic_truth(module, lens, seed)
    intr = resolve(module, unit_lens(lens, module, truth))
    w = int(width)
    h = max(16, int(round(w * intr.height / intr.width)))
    n = int(max(2, n))
    kind = (kind or 'board').lower()
    if kind == 'board':
        spec = pattern if is_charuco(pattern) else CharucoSpec(10, 7, 40.0)
        poses = charuco_poses(intr, spec, n, np.random.default_rng(seed), 0.4)
        for i, (Rb, C) in enumerate(poses):
            yield render_charuco(intr, Rb, C, spec, w, h, seed=seed * 101 + i, noise=2.0), i * 0.5
    elif kind == 'pan':
        from . import pan_synth as PS
        foot = PS.render(module, lens, PS.SynthSettings(width=w, height=h, frames=n, seed=seed), rec=truth)
        for f, t in zip(foot.frames, foot.times):
            yield f, float(t)
    elif kind == 'drive':
        yield from _drive_frames(truth, intr, w, h, n, seed)
    else:
        raise ValueError(f'synthetic:{kind}: board, pan or drive')


def _drive_frames(truth, intr, w, h, n, seed, radius_m=3.0, step_m=0.4, texels_per_m=40.0):
    """A forward drive down a textured corridor (a cylinder of radius_m round the camera's axis), the car's body a
    still band over the lowest fifth of the image."""
    from .calib_coach import kb_unproject
    from .pan_synth import params, scale_record, texture
    p = params(scale_record(truth, w, h))
    U, V = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    d = kb_unproject(p, U, V)
    th = np.arccos(np.clip(d[..., 2], -1, 1))
    radial = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-3)
    z = np.minimum(d[..., 2] * radius_m / radial, 200.0)
    ang = np.arctan2(d[..., 1], d[..., 0])
    tex = texture(1024, seed).astype(np.float32)
    th_, tw_ = tex.shape
    u = ((ang + math.pi) / (2 * math.pi) * tw_).astype(int) % tw_
    rng = np.random.default_rng(seed + 7)
    body_rows = V >= 0.8 * h
    body = (90 + 30 * np.sin(U / 9.0) + rng.normal(0, 6, (h, w))).astype(np.float32)
    outside = th > intr.max_theta
    for i in range(int(n)):
        v = ((z + i * step_m) * texels_per_m).astype(int) % th_
        img = tex[v, u]
        img = np.where(body_rows, body, img)
        img[outside] = 20.0
        img = img + rng.normal(0, 1.5, img.shape)
        yield np.clip(img, 0, 255).astype(np.uint8), i * 0.1


class Source:
    """Frames from one source, one at a time: next() -> (grey frame at most max_side, time s) or None at the end
    (or the time limit of a live source). Files and folders through core.pan_calib.frames_from; live streams through
    core.capture.LiveSource (the newest frame each time, never a queue); synthetic footage rendered here."""

    def __init__(self, spec: str, st: AutoSettings, module=None, lens=None, project=None, cam=None, engine=None,
                 frames=None, seed: int = 0):
        self.spec = str(spec or '')
        self.st = st
        self.kind = 'frames' if frames is not None else source_kind(self.spec)
        self.error = ''
        self._live = None
        self._size = None
        self._it = None
        self._t0 = time.monotonic()
        self._stamp = None
        self.read = 0
        self.reconnects = 0                 # a live stream that dropped after delivering and was opened again
        if frames is not None:
            self._it = iter(frames)
        elif self.kind == 'synthetic':
            low = self.spec.lower()
            if low in ('synthetic:board', 'synthetic:pan', 'synthetic:drive'):
                k = low.split(':', 1)[1]
                n = {'board': 30, 'pan': 36, 'drive': 16}[k]
                self._it = synthetic_frames(k, module, lens, n=n, width=min(640, st.max_side), seed=seed,
                                            pattern=_pattern_or_none(st))
            else:                                            # rig_health's stand-in: the parking scene, still
                self._it = self._still(project, cam, engine)
        elif self.kind in ('video', 'folder'):
            from .pan_calib import frames_from
            self._it = frames_from(self.spec, max_frames=st.max_frames)
        elif self.kind == 'live':
            self._size = (module.width_px, module.height_px) if module is not None else None
            self._live = self._open_live()
        else:
            self.error = f'{shown_source(self.spec)} is not a source of frames'

    def _open_live(self):
        """A started LiveSource of the spec, asking a V4L2 device for the camera's frame size (capture._open)."""
        from .capture import LiveSource
        live = LiveSource(self.spec, size=self._size) if self._size else LiveSource(self.spec)
        live.start()
        return live

    def _still(self, project, cam, engine):
        from .rig_health import synthetic_render
        if project is None or cam is None:
            return
        base = synthetic_render(project, engine, cam, width=min(768, self.st.max_side))()
        rng = np.random.default_rng(7)
        for i in range(max(2 * self.st.sample_frames, 12)):
            yield np.clip(base.astype(np.int16) + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8), i / 30.0

    def next(self, stop=None):
        """The next frame, or None (the end, the time limit, stop() true or a source error: see .error)."""
        if self._it is not None:
            try:
                f = next(self._it)
            except StopIteration:
                return None
            except (OSError, ValueError) as e:
                self.error = str(e)
                return None
            frame, t = f if isinstance(f, tuple) else (f, None)
            self.read += 1
            return prep(frame, self.st.max_side), t
        if self._live is None:
            return None
        while True:
            if stop is not None and stop():
                return None
            if time.monotonic() - self._t0 > self.st.seconds:
                return None
            if self._live.error:
                # a stream that delivered and then dropped (a GMSL link, a Wi-Fi camera) is opened again while the
                # time limit allows, as the Live rig page does; one that never delivered is an error at once
                if self.read and self.reconnects < LIVE_RECONNECTS and \
                        self.st.seconds - (time.monotonic() - self._t0) > 2.0:
                    self.reconnects += 1
                    self._live.stop(wait=False)
                    t_open = time.monotonic() + 0.5 * self.reconnects          # 0.5, 1, 1.5 s: the link settles
                    while time.monotonic() < t_open:
                        if stop is not None and stop():
                            return None
                        time.sleep(0.05)
                    self._live = self._open_live()
                    continue
                self.error = self._live.error
                return None
            if self._live.stamp and self._live.stamp != self._stamp:
                f = self._live.latest()
                if f is not None:
                    self._stamp = self._live.stamp
                    self.read += 1
                    return prep(f, self.st.max_side), self._stamp - self._t0
            time.sleep(0.01)
            if self.read == 0 and time.monotonic() - self._t0 > min(20.0, self.st.seconds):
                self.error = f'no frame from {shown_source(self.spec)} in {min(20.0, self.st.seconds):.0f} s'
                return None

    def close(self):
        if self._live is not None:
            self._live.stop(wait=False)
            self._live = None
        close = getattr(self._it, 'close', None)
        if close is not None:
            try:
                close()
            except Exception:                                # noqa: BLE001 — a generator that is already done
                pass


def _pattern_or_none(st: AutoSettings):
    try:
        return st.pattern()
    except ValueError:
        return None


# =========================================================================== modes: what the frames are calibrated against
def module_for_frames(project, cam, w: int, h: int):
    """(module the frames are calibrated against, note) for frames of w × h: the camera's mode, its full frame, or
    another mode of its module whose aspect they have (calibrated there, stored on the full frame). ValueError with a
    plain message when they fit none."""
    from . import sensor_modes as SM
    m = project.module_for(cam)
    if SM._aspect_fits(w, h, m.width_px, m.height_px):                     # noqa: SLF001 — the modes' own tolerance
        return m, ''
    full = SM.full_module(m)
    if SM._aspect_fits(w, h, full.width_px, full.height_px):              # noqa: SLF001
        return full, (f'the frames have the full frame\'s aspect: calibrated on the full {full.width_px} × '
                      f'{full.height_px} frame, used in the camera\'s {m.width_px} × {m.height_px} mode')
    lib = SM.library_module(project, cam)
    for mode in SM.modes_of(lib)[1:]:
        if SM._aspect_fits(w, h, mode.width_px, mode.height_px):           # noqa: SLF001
            return SM.apply(lib, mode.id), (f'the frames are in the {mode.label or mode.id} mode ({mode.width_px} × '
                                            f'{mode.height_px}): calibrated there, stored on the full frame')
    raise ValueError(f'The frames are {w} × {h}: they fit neither the camera\'s {m.width_px} × {m.height_px} image '
                     f'nor its full {full.width_px} × {full.height_px} frame nor another mode of its module, so a '
                     'calibration from them would not fit this camera. Record at the full frame or in the camera\'s '
                     'sensor mode.')


def full_frame_record(rec: dict, module) -> dict:
    """The record on the module's full frame (OpenCV pixel coordinates), whatever size it was made at."""
    from .calib import clean_record
    from .sensor_modes import record_on_full_frame
    fx, fy, cx, cy, W, H, _ = record_on_full_frame(rec, module)
    out = dict(clean_record(rec), width=int(W), height=int(H), fx=float(fx), fy=float(fy), cx=float(cx) - 0.5,
               cy=float(cy) - 0.5)
    if rec.get('width'):
        out['rms_px'] = float(rec.get('rms_px', 0.0)) * W / float(rec['width'])   # in full-frame pixels
    return out


# =========================================================================== the decision
@dataclass
class Decision:
    method: str                         # board | pan | pose | stitcher | none
    text: str                           # one plain sentence: why
    evidence: dict = field(default_factory=dict)


def motion_evidence(frames, module, lens, width: int = 480) -> dict:
    """What a few consecutive frames show of motion: per pair the SIFT matches, the share of the moving ones that one
    rotation explains under the library lens, the turn; the share of the image that stays still while the rest
    changes; the mean image change. Medians over the pairs."""
    import cv2
    from .calib_coach import kb_unproject
    from .mathutil import matrix_to_rotvec
    from .pan_calib import _rootsift, match, ransac_rotation, start_params
    if len(frames) < 2:
        return {'pairs': 0, 'turn_deg': 0.0, 'rotation_share': 0.0, 'static_share': 0.0, 'change': 0.0,
                'matches': 0}
    h0, w0 = frames[0].shape[:2]
    s = min(1.0, width / float(w0))
    sz = (max(16, int(round(w0 * s))), max(16, int(round(h0 * s))))
    small = [cv2.resize(f, sz, interpolation=cv2.INTER_AREA) if s < 1 else f for f in frames]
    p = start_params(module, lens, sz[0], sz[1])
    # inside the lens circle (a fisheye's dark corners neither move nor count)
    U, V = np.meshgrid(np.arange(sz[0], dtype=float), np.arange(sz[1], dtype=float))
    from .lens import resolve
    th = np.arccos(np.clip(kb_unproject(p, U, V)[..., 2], -1, 1))
    inside = th < resolve(module, lens).max_theta - math.radians(3.0)
    sift = cv2.SIFT_create(nfeatures=600)
    feats = []
    for g in small:
        kps, desc = sift.detectAndCompute(g, inside.astype(np.uint8) * 255)
        feats.append((np.array([k.pt for k in kps], float).reshape(-1, 2),
                      _rootsift(desc) if desc is not None else np.zeros((0, 128), np.float32)))
    turns, shares, nm, changes = [], [], [], []
    for (pa, da), (pb, db), ga, gb in zip(feats[:-1], feats[1:], small[:-1], small[1:]):
        changes.append(float(np.abs(ga.astype(np.int16) - gb.astype(np.int16))[inside].mean()))
        m = match(da, db, 0.8) if len(da) and len(db) else np.zeros((0, 2), int)
        nm.append(len(m))
        if len(m) < 12:
            turns.append(0.0)
            shares.append(0.0)
            continue
        moved = np.hypot(*(pa[m[:, 0]] - pb[m[:, 1]]).T)
        mov = moved >= 0.75
        if mov.sum() < 8:
            turns.append(0.0)
            shares.append(1.0)
            continue
        a = kb_unproject(p, pa[m[mov, 0], 0], pa[m[mov, 0], 1])
        b = kb_unproject(p, pb[m[mov, 1], 0], pb[m[mov, 1], 1])
        R, inl = ransac_rotation(a, b, math.radians(1.5), seed=0)
        turns.append(math.degrees(float(np.linalg.norm(matrix_to_rotvec(R)))))
        shares.append(float(inl.mean()))
    stack = np.stack([g.astype(np.float32) for g in small])
    dev = np.abs(stack - np.median(stack, axis=0)).max(axis=0)
    change = float(np.median(changes))
    still = (dev < 4.0) & inside
    static = float(still.sum() / max(1, inside.sum())) if change >= 1.5 else 1.0
    return {'pairs': len(changes), 'turn_deg': round(float(np.median(turns)), 2),
            'rotation_share': round(float(np.median(shares)), 3), 'static_share': round(static, 3),
            'change': round(change, 2), 'matches': int(np.median(nm))}


def decide(frames, module, lens, pattern, kind: str = '') -> Decision:
    """The method a camera's sampled frames allow (see the module's docstring), with the evidence."""
    from .calib import detect_board
    if kind == 'stitcher':
        return Decision('stitcher', 'A 360 stitcher project: its fitted lenses are imported.', {'source': kind})
    if kind == 'recording':
        return Decision('pose', 'A recording of a drive: the installation check measures the camera\'s pose from the '
                                'car\'s body in view.', {'source': kind})
    if not frames:
        return Decision('none', 'No frame came from the source.', {'frames': 0})
    found = 0
    if pattern is not None:
        for f in frames:
            try:
                found += detect_board(f, pattern) is not None
            except Exception:                                # noqa: BLE001 — an unreadable frame finds nothing
                pass
    ev = {'frames': len(frames), 'board_frames': int(found)}
    if found >= max(2, int(math.ceil(0.25 * len(frames)))):
        return Decision('board', f'A board is in view in {found} of {len(frames)} sampled frames: board lens '
                                 'calibration.', ev)
    mo = motion_evidence(frames, module, lens)
    ev.update(mo)
    moving = mo['change'] >= 1.5 or mo['turn_deg'] >= 1.0
    if not moving:
        return Decision('none', f'The view hardly changes (mean change {mo["change"]:.1f} grey levels) and no board '
                                'is in view: show a board, or turn the camera slowly at scenery 30 m or more away.', ev)
    if mo['turn_deg'] >= 1.0 and mo['rotation_share'] >= ROTATION_SHARE:
        body = (f'; {100 * mo["static_share"]:.0f} % of the image stays still (the car\'s body: left out)'
                if mo['static_share'] >= 0.03 else '')
        return Decision('pan', f'No board; the camera turns ({mo["turn_deg"]:.1f}° between frames) and one rotation '
                               f'explains {100 * mo["rotation_share"]:.0f} % of the moving features{body}: lens '
                               'calibration from a pan.', ev)
    if mo['static_share'] >= 0.03:
        return Decision('pose', f'No board; {100 * mo["static_share"]:.0f} % of the image stays still (the car\'s '
                                f'body) while the rest moves in a way no turn explains ({100 * mo["rotation_share"]:.0f} '
                                '% fit one rotation): the vehicle is driving, so the installation check can measure '
                                'the pose.', ev)
    return Decision('none', f'The view moves but not as a turn ({100 * mo["rotation_share"]:.0f} % of the features fit '
                            'one rotation) and no body stays in view: nothing to calibrate from. Turn the camera about '
                            'its lens at far scenery, or show a board.', ev)


# =========================================================================== board collection
REGION_ADVICE = {'top-left corner': 'show the board in the top-left corner of the image',
                 'top-right corner': 'show the board in the top-right corner of the image',
                 'bottom-left corner': 'tilt down: the bottom-left corner of the image is empty',
                 'bottom-right corner': 'tilt down: the bottom-right corner of the image is empty',
                 'top edge': 'show the board along the top edge', 'bottom edge': 'show the board along the bottom edge',
                 'left edge': 'show the board along the left edge', 'right edge': 'show the board along the right edge',
                 'centre': 'show the board in the middle of the image'}


class BoardCollector:
    """Keeps the useful board views of one camera (exposed, sharp, a new pose) and says how complete they are by the
    calibration coach; solve() runs calib.calibrate on them with every fifth view held out and checked."""

    def __init__(self, module, lens, pattern, square_mm: float, st: AutoSettings):
        from .calib import is_charuco
        self.module, self.lens, self.pattern = module, lens, pattern
        self.square_mm = pattern.square_mm if is_charuco(pattern) else float(square_mm)
        self.st = st
        self.views: list = []            # [(grey frame, corners, ids)]
        self.seen = 0
        self.size = None
        self.intr = None
        self._sharp: list = []
        self._status = None
        self.last = {'kept': False, 'reason': 'no frame yet'}
        self.last_corners = None         # the board corners found in the last frame (px of the kept grey frame)

    def _say(self, kept, reason) -> dict:
        self.last = {'kept': bool(kept), 'reason': reason, 'views': len(self.views)}
        return self.last

    def add(self, frame, time_s=None) -> dict:
        import cv2
        from .calib import COVER_GRID, detect_board
        from .lens import resolve
        self.seen += 1
        self.last_corners = None
        g = prep(frame, self.st.max_side)
        h, w = g.shape[:2]
        if self.size is None:
            self.size = (w, h)
            self.intr = resolve(self.module, self.lens)
        if (w, h) != self.size:
            return self._say(False, f'{w} × {h}, not {self.size[0]} × {self.size[1]} like the first frame')
        if len(self.views) >= self.st.max_views:
            return self._say(False, f'{self.st.max_views} views kept: enough')
        mean = float(g.mean())
        if not EXPOSURE[0] <= mean <= EXPOSURE[1]:
            return self._say(False, 'too dark' if mean < EXPOSURE[0] else 'too bright')
        sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
        recent = self._sharp[-15:]
        self._sharp.append(sharp)
        if len(recent) >= 5 and sharp < BLUR_SHARE * float(np.median(recent)):
            return self._say(False, 'blurred (move the board more slowly, or more light)')
        try:
            det = detect_board(g, self.pattern)
        except Exception:                                    # noqa: BLE001 — an unreadable frame finds nothing
            det = None
        if det is None:
            return self._say(False, 'no board in view')
        corners, ids = det
        self.last_corners = np.asarray(corners, float).reshape(-1, 2)
        gx, gy = COVER_GRID
        cells = set(zip((np.clip(corners[:, 1] / h * gy, 0, gy - 1)).astype(int),
                        (np.clip(corners[:, 0] / w * gx, 0, gx - 1)).astype(int)))
        have = set()
        for _, c, _ in self.views:
            have |= set(zip((np.clip(c[:, 1] / h * gy, 0, gy - 1)).astype(int),
                            (np.clip(c[:, 0] / w * gx, 0, gx - 1)).astype(int)))
        new_cells = len(cells - have)
        centre, size = corners.mean(axis=0), float(np.sqrt(np.ptp(corners, axis=0).prod() + 1.0))
        diag = math.hypot(w, h)
        moved = all(np.hypot(*(centre - c.mean(axis=0))) > 0.06 * diag
                    or not 0.75 < size / float(np.sqrt(np.ptp(c, axis=0).prod() + 1.0)) < 1.33
                    for _, c, _ in self.views)
        if self.views and not new_cells and not moved:
            return self._say(False, 'the board is where it was: move or tilt it')
        self.views.append((g, np.asarray(corners, float), np.asarray(ids, int)))
        self._status = None
        return self._say(True, f'kept: {len(ids)} corners' + (f', {new_cells} new cells' if new_cells else ''))

    def status(self) -> dict:
        """Views kept, the coverage (cells, image corners), the coach's worst ray error and 'locked', enough, next."""
        if self._status is not None:
            return dict(self._status, last=dict(self.last))
        from .calib import COVER_GRID, coach_status
        out = {'frames_seen': self.seen, 'kept': len(self.views), 'last': dict(self.last)}
        if not self.views:
            out.update(coverage=np.zeros(COVER_GRID[::-1]).tolist(), coverage_frac=0.0, corners=0, enough=False,
                       worst_deg=None, locked=False, missing=[],
                       next='show the board to the camera, in the middle of the image first')
            return out
        w, h = self.size
        cs = coach_status([(c, i) for _, c, i in self.views], self.pattern, self.intr, w, h,
                          square_mm=self.square_mm)
        missing = list(cs['missing'])
        corners = 4 - sum(1 for m in missing if m.endswith('corner'))
        enough = bool((cs['locked'] and len(self.views) >= MIN_BOARD_VIEWS) or len(self.views) >= self.st.max_views)
        if enough:
            nxt = 'enough: solving' if cs['locked'] else f'{len(self.views)} views: the most kept'
        elif missing:
            nxt = REGION_ADVICE.get(missing[0], f'show the board at the {missing[0]}')
        elif len(self.views) < MIN_BOARD_VIEWS:
            nxt = f'{len(self.views)} views: keep moving and tilting the board ({MIN_BOARD_VIEWS} at least)'
        else:
            nxt = (f'the lens is pinned to {cs["worst_deg"]:.2f}° (needs {cs["need_deg"]:.2f}°): tilt the board '
                   'more, near the image\'s edges')
        out.update(coverage=np.asarray(cs['counts']).astype(int).tolist(), coverage_frac=round(float(cs['frac']), 3),
                   corners=corners, missing=missing, worst_deg=round(float(cs['worst_deg']), 4)
                   if math.isfinite(cs['worst_deg']) else None, locked=bool(cs['locked']), enough=enough, next=nxt)
        self._status = {k: v for k, v in out.items() if k != 'last'}
        return out

    def solve(self, unit_id='', source='', holdout=True, progress=None) -> dict:
        """calibrate() on the kept views (every fifth held out when there are HOLDOUT_MIN or more) and the held-out
        views' reprojection error under the result and under the library lens. {'result': CalibResult,
        'held_out': {...} or None, 'coach': status()}."""
        from .calib import calibrate
        views = list(self.views)
        test = [v for k, v in enumerate(views) if holdout and len(views) >= HOLDOUT_MIN and k % HOLDOUT_EVERY == 2]
        train = [v for k, v in enumerate(views) if not (test and k % HOLDOUT_EVERY == 2)]
        images = [(f'view_{k + 1:02d}', g) for k, (g, _, _) in enumerate(train)]
        res = calibrate(images, self.pattern, self.square_mm, self.module, self.lens, progress=progress,
                        source=source, unit_id=unit_id)
        held = None
        if test and res.ok and res.record:
            held = board_holdout(test, self.pattern, self.square_mm, res.record, self.intr, self.size)
        return {'result': res, 'held_out': held, 'coach': self.status()}


def _K_D(rec):
    K = np.array([[rec['fx'], 0, rec['cx']], [0, rec['fy'], rec['cy']], [0, 0, 1.0]])
    return K, np.array(rec['k'][:4], float).reshape(4, 1)


def board_holdout(views, pattern, square_mm, rec: dict, intr, size) -> dict:
    """The reprojection error of held-out board views (corners found, the board's pose fitted per view) under rec and
    under the library lens (intr) at the views' size: RMS and max px, the views and corners."""
    import cv2
    from .calib import _initial, _pose_fisheye, board_points, is_charuco
    w, h = size
    K, D = _K_D(rec)
    K0, D0 = _initial(intr, w, h)
    errs, errs0 = [], []
    for _, corners, ids in views:
        obj = pattern.object_points(ids) if is_charuco(pattern) else board_points(pattern, square_mm)[ids]
        for KK, DD, out in ((K, D, errs), (K0, D0, errs0)):
            try:
                ok, rv, tv = _pose_fisheye(corners, obj, KK, DD)
                if not ok:
                    continue
                proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3).astype(np.float64), rv, tv, KK, DD)
                out.append(np.linalg.norm(proj.reshape(-1, 2) - corners, axis=1))
            except cv2.error:
                continue
    return _held(errs, errs0, len(views), 'views')


def _held(errs, errs0, n, what) -> dict | None:
    if not errs:
        return None
    e = np.concatenate(errs)
    e0 = np.concatenate(errs0) if errs0 else np.zeros(0)
    return {what: int(n), 'points': int(len(e)), 'rms_px': round(float(np.sqrt(np.mean(e ** 2))), 4),
            'max_px': round(float(e.max()), 3),
            'library_rms_px': round(float(np.sqrt(np.mean(e0 ** 2))), 3) if len(e0) else None}


# =========================================================================== pan: solve with held-out keyframes
def pan_solve(col, holdout=True, progress=None, cancel=None) -> dict:
    """PanCollector.solve on all but every fifth keyframe (when there are HOLDOUT_MIN or more), then the held-out
    keyframes matched to their kept neighbours: the rotation-only reprojection error of those matches under the
    result and under the library lens (each with its own best rotation)."""
    from . import pan_calib as PC
    from .calib_coach import kb_project, kb_unproject
    kfs = list(col.keyframes)
    test_idx = [k for k in range(len(kfs)) if holdout and len(kfs) >= HOLDOUT_MIN and k % HOLDOUT_EVERY == 2]
    train = copy.copy(col)
    if test_idx:
        train.keyframes = [k for i, k in enumerate(kfs) if i not in test_idx]
    res = PC.solve(train, col.module, col.lens, col.st, progress=progress, cancel=cancel)
    held = None
    if test_idx and res.ok and res.record:
        p = np.array([res.record[k] for k in ('fx', 'fy', 'cx', 'cy')] + list(res.record['k'][:4]), float)
        p0 = col.p0
        errs, errs0 = [], []
        for i in test_idx:
            for j in (i - 1, i + 1):
                if not 0 <= j < len(kfs) or j in test_idx:
                    continue
                a, b = kfs[j], kfs[i]
                m = PC.match(a.desc, b.desc, col.st.ratio)
                if len(m) < col.st.min_matches:
                    continue
                ra = kb_unproject(p, a.pts[m[:, 0], 0], a.pts[m[:, 0], 1])
                rb = kb_unproject(p, b.pts[m[:, 1], 0], b.pts[m[:, 1], 1])
                R, inl = PC.ransac_rotation(ra, rb, math.radians(col.st.inlier_deg), seed=col.st.seed)
                if inl.sum() < col.st.min_matches:
                    continue
                for pp, out in ((p, errs), (p0, errs0)):
                    a2 = kb_unproject(pp, a.pts[m[inl, 0], 0], a.pts[m[inl, 0], 1])
                    b2 = kb_unproject(pp, b.pts[m[inl, 1], 0], b.pts[m[inl, 1], 1])
                    R2 = PC._kabsch(a2, b2)
                    uv, _ = kb_project(pp, a2 @ R2.T)
                    out.append(np.hypot(*(uv - b.pts[m[inl, 1]]).T))
        held = _held(errs, errs0, len(test_idx), 'keyframes')
    return {'result': res, 'held_out': held}


# =========================================================================== validation
def validate(project, cam, rec: dict, module_used, kind: str, rms_px=None, held=None, st: AutoSettings | None = None,
             solve_ok: bool = True) -> tuple[dict, list]:
    """(figures, gates) of a record made against module_used for camera cam. gates: [{'gate', 'ok', 'text'}]."""
    from . import calib
    from . import lens as L
    from . import sensor_modes as SM
    st = st or AutoSettings()
    m = project.module_for(cam)
    base = project.nominal_lens_for(cam)
    full = SM.full_module(m)
    gates = []
    try:
        rf = full_frame_record(rec, module_used)
    except (SM.RecordSizeError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        return {}, [{'gate': 'fits the camera', 'ok': False, 'text': str(e)}]
    intr_lib = L.resolve(full, base)
    f_lib = intr_lib.f_px
    dev = rf['fx'] / f_lib - 1.0
    W, H = rf['width'], rf['height']
    off_x, off_y = rf['cx'] + 0.5 - W / 2.0, rf['cy'] + 0.5 - H / 2.0
    pm = float(full.pixel_um) * 1e-3
    fatal = calib.fatal_problems(rf, m)
    gates.append({'gate': 'fits the camera', 'ok': not fatal,
                  'text': '; '.join(fatal) if fatal else f'fits the camera\'s {m.width_px} × {m.height_px} image'})
    gates.append({'gate': 'focal length', 'ok': abs(dev) <= st.focal_tol_pct / 100.0,
                  'text': f'{rf["fx"]:.1f} px is {100 * dev:+.2f} % from the datasheet lens\'s {f_lib:.1f} px '
                          f'(limit ±{st.focal_tol_pct:g} %)'})
    ok_c = abs(off_x) <= st.centre_frac * W and abs(off_y) <= st.centre_frac * H
    gates.append({'gate': 'principal point', 'ok': bool(ok_c),
                  'text': f'{off_x:+.1f}, {off_y:+.1f} px from the centre of the {W} × {H} frame (limit '
                          f'±{st.centre_frac * W:.0f}, ±{st.centre_frac * H:.0f} px)'})
    mono = L.monotonic(rf['fx'] * pm, rf['k'][:4], intr_lib.max_theta)
    gates.append({'gate': 'distortion curve', 'ok': bool(mono),
                  'text': (f'rises over the lens\'s field to {math.degrees(intr_lib.max_theta):.1f}°' if mono else
                           'folds back inside the lens\'s field: two rays would land on one pixel')})
    if rms_px is not None and kind in ('board', 'pan'):
        gates.append({'gate': 'RMS', 'ok': bool(math.isfinite(rms_px) and rms_px <= st.rms_max_px),
                      'text': f'{rms_px:.3f} px at the frames\' resolution (limit {st.rms_max_px:g} px)'})
    if held is not None:
        lim = max(st.rms_max_px, 3.0 * float(rms_px or 0.0))
        gates.append({'gate': 'held-out check', 'ok': bool(held['rms_px'] <= lim),
                      'text': f'{held["rms_px"]:.3f} px RMS on {held.get("views", held.get("keyframes"))} held-out '
                              f'{"views" if "views" in held else "keyframes"} (limit {lim:.2f} px; the library lens '
                              f'{held["library_rms_px"]} px)'})
    if not solve_ok:
        gates.append({'gate': 'solve', 'ok': False, 'text': 'the solve did not settle'})
    figs = {'fx': round(rf['fx'], 3), 'fy': round(rf['fy'], 3), 'cx': round(rf['cx'], 3), 'cy': round(rf['cy'], 3),
            'k': [round(float(x), 7) for x in rf['k'][:4]], 'focal_dev_pct': round(100 * dev, 3),
            'centre_off_px': [round(off_x, 2), round(off_y, 2)], 'full_frame': [int(W), int(H)]}
    if rms_px is not None:
        figs['rms_px'] = round(float(rms_px), 4)
    try:
        unit = L.resolve(full, calib.unit_lens(base, full, rf))
        figs['vs_library'] = {k: round(v, 3) for k, v in calib.model_difference(intr_lib, unit).items()}
        if getattr(cam, 'calib', None):
            cur = L.resolve(full, calib.unit_lens(base, full, cam.calib))
            figs['vs_current'] = {k: round(v, 3) for k, v in calib.model_difference(cur, unit).items()}
    except (ValueError, ZeroDivisionError, KeyError):
        pass
    if held is not None:
        figs['held_out'] = held
    return figs, gates


def gate_reasons(gates) -> list:
    return [f'{g["gate"]}: {g["text"]}' for g in gates if not g['ok']]


# =========================================================================== rows and the result
@dataclass
class CameraRow:
    tag: str
    uid: str
    source: str = ''                    # the spec as the user gave it
    source_shown: str = ''
    source_kind: str = ''
    method: str = 'auto'                # as planned
    method_used: str = ''               # as run (the decision's for 'auto')
    decided: str = ''                   # 'auto' (from the frames) or 'user'
    decision: dict = field(default_factory=dict)   # {'method', 'text', 'evidence'}
    state: str = 'to do'
    reason: str = ''                    # why it needs attention / was skipped
    note: str = ''                      # the crop mode used, the label read …
    unit_id: str = ''
    unit_id_from: str = ''              # user | label | calibration | default
    label: dict = field(default_factory=dict)      # the label read from a frame
    live: dict = field(default_factory=dict)       # collection status (frames, kept, coverage, enough, next)
    frac: float = 0.0
    record: dict | None = None          # on the full frame, ready to store (calib.clean_record keys)
    figures: dict = field(default_factory=dict)
    gates: list = field(default_factory=list)
    pose: dict = field(default_factory=dict)       # the installation check's row (correction_deg …)
    advice: list = field(default_factory=list)
    seconds: float = 0.0

    @property
    def accepted(self) -> bool:
        return self.state in ('solved', 'applied') and self.record is not None and all(g['ok'] for g in self.gates)

    def to_dict(self) -> dict:
        d = asdict(self)
        d['accepted'] = self.accepted
        return _plain(d)


@dataclass
class AutoCalibResult:
    project: str
    variant: str
    variant_uid: str
    date: str
    settings: AutoSettings
    rows: list                          # [CameraRow]
    seconds: float = 0.0
    notes: list = field(default_factory=list)

    def row(self, tag) -> CameraRow | None:
        return next((r for r in self.rows if r.tag == tag), None)


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return round(f, 6) if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# =========================================================================== the session: collect, solve, validate
class Session:
    """One automatic calibration run over several cameras: their live status (status(), safe from any thread), a stop
    per camera (collection ends, the solve goes on) and run() itself (on a worker thread)."""

    def __init__(self, plans: dict, settings: AutoSettings | None = None, frames: dict | None = None):
        self.plans = {k: copy.copy(v) for k, v in (plans or {}).items()}
        self.st = settings or AutoSettings()
        self.frames = dict(frames or {})          # {tag: iterable of frames} handed in by code (tests, other tools)
        self.rows: dict = {}
        self._stop: dict = {}
        self._stop_all = threading.Event()
        self._lock = threading.Lock()
        self.running = False
        # on_frame(tag, grey frame, board corners or None): every frame read, from the worker thread (a live preview:
        # the phone coach's). Its exceptions are ignored but Cancelled, which cancels the run.
        self.on_frame = None

    # ------------------------------------------------------------ control
    def stop(self, tag=None):
        """Stop collecting (one camera, or all): what was kept is solved."""
        if tag is None:
            self._stop_all.set()
        else:
            self._stop.setdefault(tag, threading.Event()).set()

    def stopped(self, tag) -> bool:
        return self._stop_all.is_set() or self._stop.setdefault(tag, threading.Event()).is_set()

    def status(self) -> list:
        """[row dict] of the cameras being run, as they are now."""
        with self._lock:
            return [copy.deepcopy(r.to_dict()) for r in self.rows.values()]

    def _frame(self, tag, g, col=None):
        f = self.on_frame
        if f is None:
            return
        try:
            f(tag, g, getattr(col, 'last_corners', None) if col is not None else None)
        except Cancelled:
            raise
        except Exception:                                    # noqa: BLE001 — a preview never stops a calibration
            pass

    def _set(self, row: CameraRow, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(row, k, v)

    # ------------------------------------------------------------ the run
    def run(self, project, engine=None, variant=None, tags=None, previous: AutoCalibResult | None = None,
            progress=None, cancel=None) -> AutoCalibResult | None:
        """Calibrate the planned cameras (only tags, when given; the other rows of previous are kept). None when
        cancelled."""
        t0 = time.perf_counter()
        v = variant or project.variant
        cancel = cancel or (lambda: False)
        cams = [c for c in v.cameras if c.visible and c.tag in self.plans and (tags is None or c.tag in tags)]
        for c in cams:
            p = self.plans[c.tag]
            spec = p.source
            if spec == 'stream':
                spec = (project.streams or {}).get(c.tag, '')
            row = CameraRow(c.tag, c.uid, p.source, shown_source(spec) if spec else
                            ('frames given' if c.tag in self.frames else 'none'),
                            'frames' if c.tag in self.frames else source_kind(spec), p.method)
            row._spec = spec
            self.rows[c.tag] = row
        self.running = True
        try:
            n = max(1, len(cams))

            def prog_of(row):
                def f(frac, text=''):
                    self._set(row, frac=float(max(0.0, min(1.0, frac))))
                    if progress is not None:
                        with self._lock:
                            tot = sum(r.frac for r in self.rows.values() if r.tag in {c.tag for c in cams}) / n
                        progress(min(0.95, tot), f'{row.tag}: {text}' if text else row.tag)
                return f
            # the lens methods, a few cameras at a time; stitcher and pose rows wait for their group's run
            lens_cams = [c for c in cams if self._planned(c) not in ('stitcher', 'pose', 'skip')]
            with ThreadPoolExecutor(max_workers=max(1, min(self.st.workers, len(lens_cams) or 1))) as ex:
                futs = [ex.submit(self._camera, project, c, engine, prog_of(self.rows[c.tag]), cancel)
                        for c in lens_cams]
                for f in futs:
                    f.result()
            if cancel():
                raise Cancelled()
            for c in cams:
                r = self.rows[c.tag]
                m = self._planned(c)
                if m == 'skip':
                    self._set(r, state='skipped', method_used='skip', decided='user',
                              reason=self.plans[c.tag].note or 'skipped by the user', frac=1.0)
                elif r.method_used in ('', 'stitcher', 'pose') and m in ('stitcher', 'pose'):
                    user = self.plans[c.tag].method != 'auto'
                    text = (f'Set by the user: {METHOD_TEXT[m]}.' if user else
                            decide([], None, None, None, r.source_kind).text)
                    self._set(r, method_used=m, decided='user' if user else 'auto',
                              decision=r.decision or {'method': m, 'text': text, 'evidence': {'source': r.source_kind}})
            self._stitcher_rows(project, v, cams, cancel)
            self._pose_rows(project, v, cams, engine, progress, cancel)
        except Cancelled:
            return None
        finally:
            self.running = False
        rows = [self.rows[c.tag] for c in cams]
        if previous is not None and tags is not None:
            done = {r.tag for r in rows}
            rows = [r for r in previous.rows if r.tag not in done] + rows
            order = {c.tag: i for i, c in enumerate(v.cameras)}
            rows.sort(key=lambda r: order.get(r.tag, 99))
        res = AutoCalibResult(project.name, v.name, v.uid, time.strftime('%Y-%m-%d'), self.st, rows,
                              time.perf_counter() - t0)
        if progress is not None:
            progress(1.0, 'done')
        return res

    def _planned(self, cam) -> str:
        p = self.plans[cam.tag]
        if p.method != 'auto':
            return p.method
        k = self.rows[cam.tag].source_kind
        return {'stitcher': 'stitcher', 'recording': 'pose'}.get(k, 'auto')

    # ------------------------------------------------------------ one camera: decide, collect, solve, validate
    def _camera(self, project, cam, engine, prog, cancel):
        row = self.rows[cam.tag]
        t0 = time.perf_counter()
        try:
            self._camera_work(project, cam, engine, row, prog, cancel)
        except Cancelled:
            raise
        except Exception as e:                               # noqa: BLE001 — one camera's failure is its own row's
            self._set(row, state='needs attention', reason=f'{type(e).__name__}: {str(e)[:300]}')
        row.seconds = round(time.perf_counter() - t0, 2)
        prog(1.0, row.state)

    def _camera_work(self, project, cam, engine, row, prog, cancel):
        plan = self.plans[cam.tag]
        if row.source_kind == '' and cam.tag not in self.frames:
            self._set(row, state='needs attention', reason='no source: give a stream, a video, a folder of frames, a '
                                                           'recording or a stitcher project', method_used='none')
            return
        try:
            pattern = self.st.pattern()
        except ValueError as e:
            pattern = None
            row.advice.append(str(e))
        m0 = project.module_for(cam)
        lens = project.nominal_lens_for(cam)
        src = Source(row._spec, self.st, m0, lens, project, cam, engine, self.frames.get(cam.tag), seed=cam.slot)
        try:
            if src.error:
                self._set(row, state='needs attention', reason=src.error, method_used='none')
                return
            self._set(row, state='collecting')
            stop = (lambda: self.stopped(cam.tag) or cancel())
            buf = []
            while len(buf) < self.st.sample_frames:
                if cancel():
                    raise Cancelled()
                f = src.next(stop)
                if f is None:
                    break
                buf.append(f)
                self._frame(cam.tag, f[0])
            prog(0.05, f'{len(buf)} frames sampled')
            if not buf:
                self._set(row, state='needs attention', reason=src.error or 'no frame came from the source',
                          method_used='none')
                return
            h, w = buf[0][0].shape[:2]
            try:
                module, note = module_for_frames(project, cam, w, h)
            except ValueError as e:
                self._set(row, state='needs attention', reason=str(e), method_used='none')
                return
            self._label([g for g, _ in buf], project, cam, row, plan)
            if plan.method == 'auto':
                dec = decide([g for g, _ in buf], module, lens, pattern, row.source_kind)
                method, decided = dec.method, 'auto'
            else:
                method, decided = plan.method, 'user'
                dec = Decision(method, f'Set by the user: {METHOD_TEXT.get(method, method)}.', {})
            self._set(row, method_used=method, decided=decided, note=note,
                      decision={'method': dec.method, 'text': dec.text, 'evidence': dec.evidence})
            if method == 'none':
                self._set(row, state='needs attention', reason=dec.text)
                return
            if method in ('pose', 'stitcher'):
                return                                       # run with its group (one recording / file for all)
            if method == 'board' and pattern is None:
                self._set(row, state='needs attention', reason='no board set: give the board in the settings')
                return
            col = (BoardCollector(module, lens, pattern, self.st.square_mm, self.st) if method == 'board' else
                   self._pan_collector(module, lens))
            self._collect(col, method, buf, src, row, project, cam, plan, prog, cancel, stop)
            if cancel():
                raise Cancelled()
            self._solve(col, method, module, row, project, cam, prog, cancel)
        finally:
            src.close()

    def _pan_collector(self, module, lens):
        from .pan_calib import PanCollector, PanSettings
        return PanCollector(module, lens, PanSettings(max_side=min(1024, self.st.max_side)))

    def _label(self, frames, project, cam, row, plan):
        """The unit id: the user's, else a label read from one of these frames, else the calibration's, else the
        label's default."""
        from .calib import clean_unit_id
        from .camera_labels import default_unit_id, read_label
        if clean_unit_id(plan.unit_id):
            self._set(row, unit_id=clean_unit_id(plan.unit_id), unit_id_from='user')
            return
        if not row.label:
            for g in frames:
                try:
                    lab = read_label(g)
                except Exception:                            # noqa: BLE001 — a frame the QR reader cannot take
                    lab = None
                if lab:
                    self._set(row, label=lab)
                    break
        lab = row.label
        if lab and lab.get('tag') == cam.tag and clean_unit_id(lab.get('unit_id')):
            self._set(row, unit_id=clean_unit_id(lab['unit_id']), unit_id_from='label')
            return
        if lab and lab.get('tag') != cam.tag:
            row.advice.append(f'The label in view is camera {lab.get("tag")}\'s, not {cam.tag}\'s: check the source.')
        u = clean_unit_id((getattr(cam, 'calib', None) or {}).get('unit_id'))
        self._set(row, unit_id=u or default_unit_id(cam), unit_id_from='calibration' if u else 'default')

    def _collect(self, col, method, buf, src, row, project, cam, plan, prog, cancel, stop):
        t0 = time.monotonic()
        k = 0
        last_status = 0.0

        def frames():
            yield from buf
            while True:
                f = src.next(stop)
                if f is None:
                    return
                yield f
        for g, t in frames():
            if cancel():
                raise Cancelled()
            col.add(g, t)
            self._frame(cam.tag, g, col)
            k += 1
            if row.unit_id_from in ('default', 'calibration') and k % LABEL_EVERY == 0:
                self._label([g], project, cam, row, plan)
            now = time.monotonic()
            kept = bool(col.last.get('kept'))
            if kept or now - last_status > 0.5:
                last_status = now
                live = self._live(col, method)
                self._set(row, live=live)
                prog(0.1 + 0.6 * self._done_share(live, method), live.get('next', ''))
                if live.get('enough'):
                    break
            if stop():
                break
            if src.kind == 'live' and now - t0 > self.st.seconds:
                break
        live = self._live(col, method)
        why = ('enough' if live.get('enough') else 'stopped' if self.stopped(cam.tag) else
               'time limit' if src.kind == 'live' and time.monotonic() - t0 > self.st.seconds else
               'the source ended')
        live['stopped_by'] = why
        if src.error:
            live['source_error'] = src.error
        self._set(row, live=live, state='solving')

    @staticmethod
    def _done_share(live, method) -> float:
        if live.get('enough'):
            return 1.0
        if method == 'board':
            return min(0.95, live.get('kept', 0) / float(max(MIN_BOARD_VIEWS * 2, 1)))
        return min(0.95, live.get('keyframes', 0) / 20.0)

    def _live(self, col, method) -> dict:
        if method == 'board':
            return col.status()
        s = col.status()
        cov = col.coverage()
        # the pan collector's 'ready', and with the held-out check on, enough keyframes to hold every fifth out
        need = HOLDOUT_MIN if self.st.holdout else 0
        enough = bool(s['ready'] and s['keyframes'] >= need) or s['keyframes'] >= col.st.max_keyframes
        if enough:
            nxt = 'enough: solving'
        elif s['next']:
            nxt = s['next'][0]
        else:
            nxt = f'{s["keyframes"]} frames kept: keep turning ({need} for the held-out check)'
        return {'frames_seen': s['frames_seen'], 'kept': s['keyframes'], 'keyframes': s['keyframes'],
                'coverage': np.asarray(cov).astype(int).tolist(), 'coverage_frac': s['coverage_frac'],
                'corners': s['corners'], 'pan_deg': s['pan_deg'], 'tilt_deg': s['tilt_deg'],
                'static_frac': s['static_frac'], 'enough': enough, 'next': nxt, 'last': s['last']}

    def _solve(self, col, method, module, row, project, cam, prog, cancel):
        st = self.st
        src_text = f'auto calibration: {METHOD_TEXT[method]} · {row.source_shown}'

        def sp(f, t=''):
            prog(0.7 + 0.28 * f, t)
        if method == 'board':
            if len(col.views) < 4:
                self._set(row, state='needs attention', reason=f'{len(col.views)} board views kept: at least 4 are '
                                                                'needed. ' + str(col.last.get('reason', '')))
                return
            out = col.solve(row.unit_id, src_text, st.holdout, progress=sp)
            res = out['result']
            if not res.ok or not res.record:
                self._set(row, state='needs attention', reason=res.message)
                return
            rec, rms, held, ok = res.record, res.rms, out['held_out'], True
            extra = {'views_used': sum(v.used for v in res.views), 'views_kept': len(col.views),
                     'coverage_frac': round(res.coverage_frac, 3),
                     'coach_worst_deg': out['coach'].get('worst_deg'), 'locked': out['coach'].get('locked')}
            advice = list(res.advice)
        else:
            if len(col.keyframes) < 4:
                self._set(row, state='needs attention', reason=f'{len(col.keyframes)} useful frames: at least 4 are '
                                                                'needed. ' + str(col.last.get('reason', '')))
                return
            out = pan_solve(col, st.holdout, progress=sp, cancel=cancel)
            res = out['result']
            if res.message == 'cancelled':
                raise Cancelled()
            if not res.record:
                self._set(row, state='needs attention', reason=res.message)
                return
            rec = dict(res.record, source=src_text)
            from .calib import clean_unit_id
            if clean_unit_id(row.unit_id):
                rec['unit_id'] = clean_unit_id(row.unit_id)
            rms, held, ok = res.rms_px, out['held_out'], res.ok
            extra = {'keyframes': res.keyframes, 'tracks': res.tracks, 'coverage_frac': round(res.coverage_frac, 3),
                     'corners': res.corners, 'sigma': {k: round(v, 5) for k, v in res.sigma.items()},
                     'locks_deg': res.locks_deg, 'pinned': res.observability.get('pinned', []),
                     'loose': res.observability.get('loose', []), 'parallax': res.parallax,
                     'rolling': res.rolling}
            advice = list(res.advice)
        figs, gates = validate(project, cam, rec, module, method, rms, held, st, ok)
        figs.update(_plain(extra))
        try:
            full = full_frame_record(rec, module)
        except ValueError:
            full = None
        reasons = gate_reasons(gates)
        self._set(row, record=full, figures=figs, gates=gates, advice=row.advice + advice,
                  state='solved' if not reasons and full else 'needs attention',
                  reason='; '.join(reasons))

    # ------------------------------------------------------------ stitcher projects (one file, several cameras)
    def _stitcher_rows(self, project, v, cams, cancel):
        from . import calib
        from . import sensor_modes as SM
        from . import stitcher_lens as SL
        groups: dict = {}
        for c in cams:
            r = self.rows[c.tag]
            if r.method_used == 'stitcher':
                groups.setdefault(r._spec, []).append(c)
        for path, group in groups.items():
            if cancel():
                raise Cancelled()
            for c in group:
                self._set(self.rows[c.tag], state='solving')
            try:
                if source_kind(path) != 'stitcher' or not os.path.isfile(path):
                    raise ValueError(f'{shown_source(path)} is not a stitcher project (.pto or .pts)')
                full = SM.full_module(project.module_for(group[0]))
                proj = SL.read(path, (full.width_px, full.height_px))
                assignment = SL.assign(proj, group)
                recs = SL.apply_records(proj, project, assignment, v)
                fits = {r['index']: r['fit'] for r in SL.records(proj)}
                by_uid = {u: i for i, u in assignment.items()}
            except (OSError, ValueError) as e:
                for c in group:
                    self._set(self.rows[c.tag], state='needs attention', reason=str(e)[:300])
                continue
            for c in group:
                r = self.rows[c.tag]
                rec = recs.get(c.uid)
                if rec is None:
                    self._set(r, state='needs attention', reason=f'no image of {shown_source(path)} goes to {c.tag}')
                    continue
                if not r.unit_id:
                    self._label([], project, c, r, self.plans[c.tag])
                if r.unit_id:
                    rec = dict(rec, unit_id=calib.clean_unit_id(r.unit_id))
                rec['source'] = f'auto calibration: {METHOD_TEXT["stitcher"]} · {shown_source(path)}'
                img = next((i for i in proj.images if i.index == by_uid.get(c.uid)), None)
                try:
                    module, note = module_for_frames(project, c, int(rec['width']), int(rec['height']))
                except ValueError as e:
                    self._set(r, state='needs attention', reason=str(e))
                    continue
                figs, gates = validate(project, c, rec, module, 'stitcher', None, None, self.st)
                fit = fits.get(by_uid.get(c.uid)) or {}
                figs['stitcher_fit'] = _plain(fit)
                figs['image'] = img.name if img is not None else ''
                try:
                    full = full_frame_record(rec, module)
                except ValueError:
                    full = None
                reasons = gate_reasons(gates)
                self._set(r, record=full, figures=figs, gates=gates, note=note,
                          state='solved' if not reasons and full else 'needs attention', reason='; '.join(reasons),
                          frac=1.0)

    # ------------------------------------------------------------ the installation check (one recording, several cameras)
    def _pose_rows(self, project, v, cams, engine, progress, cancel):
        groups: dict = {}
        for c in cams:
            r = self.rows[c.tag]
            if r.method_used == 'pose':
                groups.setdefault(r._spec, []).append(c)
        for path, group in groups.items():
            if cancel():
                raise Cancelled()
            kind = source_kind(path)
            if kind not in ('recording', 'folder'):
                for c in group:
                    self._set(self.rows[c.tag], state='needs attention',
                              reason='the installation check reads a recording of a drive: record one (a ROS 2 bag, '
                                     'a nuScenes folder or a folder of images per camera) and give it as the source')
                continue
            for c in group:
                self._set(self.rows[c.tag], state='solving')
            try:
                from . import asbuilt as AB
                st = AB.AsBuiltSettings(path=path, variant_uid=v.uid)
                res = AB.run(project, engine, settings=st, variant=v, cancel=cancel,
                             progress=(lambda f, t='': progress(0.95, f'installation check: {t}'))
                             if progress else None)
            except (OSError, ValueError) as e:
                for c in group:
                    self._set(self.rows[c.tag], state='needs attention', reason=str(e)[:300])
                continue
            if res is None:
                raise Cancelled()
            for c in group:
                r = self.rows[c.tag]
                row = res.camera(c.tag) or {}
                pose = {'check': row.get('check'), 'verdict': row.get('verdict'),
                        'correction_deg': row.get('correction_deg'), 'correction_m': row.get('correction_m'),
                        'stderr_deg': row.get('stderr_deg'), 'apply': bool(row.get('apply')),
                        'reason': row.get('reason', ''), 'recording': shown_source(path)}
                ok = row.get('check') == 'fitted'
                self._set(r, pose=_plain(pose), state='solved' if ok else 'needs attention',
                          reason='' if ok else (row.get('reason') or 'the installation check could not fit the '
                                                                     'camera\'s outline'), frac=1.0)


def run(project, plans=None, settings: AutoSettings | None = None, engine=None, variant=None, tags=None,
        frames: dict | None = None, previous=None, session: Session | None = None, progress=None,
        cancel=None) -> AutoCalibResult | None:
    """One call: the session over the plans (default_plans) and settings. None when cancelled."""
    s = session or Session(plans if plans is not None else default_plans(project, variant), settings, frames)
    return s.run(project, engine, variant, tags, previous, progress, cancel)


# =========================================================================== state, apply
def row_state(project, row: CameraRow, variant=None) -> str:
    """The row's state against the project as it is: 'applied' when the camera holds the row's record (an undo
    brings 'solved' back)."""
    if row.record is None or row.state not in ('solved', 'applied'):
        return row.state
    v = variant or project.variant
    cam = next((c for c in v.cameras if c.uid == row.uid), None)
    if cam is not None and cam.calib and _same(cam.calib, row.record):
        return 'applied'
    return 'solved'


def _same(a: dict, b: dict) -> bool:
    keys = ('width', 'height', 'fx', 'fy', 'cx', 'cy', 'k', 'unit_id', 'source')
    return all(a.get(k) == b.get(k) for k in keys)


def apply(project, res: AutoCalibResult, tags=None, poses=(), variant=None) -> list:
    """Store every accepted result (or those of tags) on its camera, and the installation check's correction of the
    cameras in poses; the lines of what changed. The caller wraps it in one undo step (store.edit)."""
    from .calib import clean_record
    from .mathutil import euler_zyx, rot_zyx
    v = variant or project.variant
    by_uid = {c.uid: c for c in v.cameras}
    lines = []
    for r in res.rows:
        cam = by_uid.get(r.uid)
        if cam is None or (tags is not None and r.tag not in tags):
            continue
        if r.accepted and r.record is not None:
            rec = clean_record(r.record)
            rec['date'] = res.date
            cam.calib = rec
            r.record = rec
            lines.append(f'{cam.tag} lens ({METHOD_TEXT.get(r.method_used, r.method_used)}, unit '
                         f'{rec.get("unit_id") or "—"})')
        if r.tag in (poses or ()) and r.pose.get('apply') and r.pose.get('correction_deg'):
            d = [float(x) for x in r.pose['correction_deg']]
            t = [float(x) for x in (r.pose.get('correction_m') or [0.0, 0.0, 0.0])]
            cam.yaw, cam.pitch, cam.roll = (round(x, 4) for x in euler_zyx(rot_zyx(cam.yaw + d[0], cam.pitch + d[1],
                                                                                   cam.roll + d[2])))
            cam.x, cam.y, cam.z = round(cam.x + t[0], 5), round(cam.y + t[1], 5), round(cam.z + t[2], 5)
            if cam.link_uid:                                # the built rig is not symmetric
                partner = by_uid.get(cam.link_uid)
                if partner is not None:
                    partner.link_uid = ''
                cam.link_uid = ''
            lines.append(f'{cam.tag} pose (measured: yaw {d[0]:+.2f}°, pitch {d[1]:+.2f}°, roll {d[2]:+.2f}°)')
    return lines


# =========================================================================== documents and files
def summary(res: AutoCalibResult | None) -> dict:
    """Compact: per camera the method, state, key figures and the reasons; the counts."""
    if res is None:
        return {}
    cams = []
    for r in res.rows:
        f = r.figures
        cams.append({'camera': r.tag, 'method': r.method_used or r.method, 'state': r.state,
                     'source': r.source_shown, 'unit_id': r.unit_id, 'rms_px': f.get('rms_px'),
                     'focal_dev_pct': f.get('focal_dev_pct'),
                     'held_out_rms_px': (f.get('held_out') or {}).get('rms_px'),
                     'vs_library_max_px': (f.get('vs_library') or {}).get('max_px'),
                     'reason': r.reason, 'decision': (r.decision or {}).get('text', ''),
                     'pose_correction_deg': r.pose.get('correction_deg') if r.pose else None})
    states = {}
    for r in res.rows:
        states[r.state] = states.get(r.state, 0) + 1
    findings = [{'severity': 'warning', 'message': f'{r.tag} needs attention: {r.reason}'}
                for r in res.rows if r.state == 'needs attention']
    return _plain({'variant': res.variant, 'date': res.date, 'cameras': cams, 'states': states,
                   'accepted': [r.tag for r in res.rows if r.accepted], 'findings': findings,
                   'seconds': round(res.seconds, 1)})


def to_doc(res: AutoCalibResult, project=None) -> dict:
    return _plain({'schema': SCHEMA, 'project': res.project, 'variant': res.variant, 'date': res.date,
                   'settings': res.settings.to_dict(), 'seconds': round(res.seconds, 2), 'notes': list(res.notes),
                   'convention': 'records on the full frame, OpenCV pixel coordinates (pixel centre at integer i), '
                                 'cv::fisheye (Kannala-Brandt) k1..k4; the per-camera files are in the camera\'s own '
                                 'image (its sensor mode)',
                   'gates': {'focal_tol_pct': res.settings.focal_tol_pct, 'centre_frac': res.settings.centre_frac,
                             'rms_max_px': res.settings.rms_max_px, 'held_out': 'every fifth view or keyframe'},
                   'cameras': [r.to_dict() for r in res.rows]})


def _safe(tag: str) -> str:
    import re
    return re.sub(r'[^A-Za-z0-9_.-]', '_', str(tag)) or 'camera'


def camera_info_yaml(rec: dict, tag: str) -> str:
    """ROS sensor_msgs/CameraInfo (camera_calibration_parsers' YAML) for a cv::fisheye record: 'equidistant'."""
    import re
    K = [rec['fx'], 0.0, rec['cx'], 0.0, rec['fy'], rec['cy'], 0.0, 0.0, 1.0]
    P = [rec['fx'], 0.0, rec['cx'], 0.0, 0.0, rec['fy'], rec['cy'], 0.0, 0.0, 0.0, 1.0, 0.0]

    def mat(name, r, c, vals):
        return f'{name}:\n  rows: {r}\n  cols: {c}\n  data: [{", ".join(repr(round(float(x), 10)) for x in vals)}]\n'
    return (f'# ROS camera_info for camera {tag}: Vantage automatic calibration ({rec.get("source", "")}), '
            f'{rec.get("date", "")}\n# Fisheye lens: equidistant = Kannala-Brandt (cv2.fisheye) k1..k4; R = I, '
            f'P = [K | 0].\n'
            + (f'# Unit id (camera label): {rec["unit_id"]}\n' if rec.get('unit_id') else '')
            + f'image_width: {int(rec["width"])}\nimage_height: {int(rec["height"])}\n'
              f'camera_name: {re.sub(r"[^A-Za-z0-9_]", "_", str(tag))}\n'
            + mat('camera_matrix', 3, 3, K) + 'distortion_model: equidistant\n'
            + mat('distortion_coefficients', 1, 4, rec['k'][:4]) + mat('rectification_matrix', 3, 3, np.eye(3).ravel())
            + mat('projection_matrix', 3, 4, P)
            + 'binning_x: 0\nbinning_y: 0\nroi:\n  x_offset: 0\n  y_offset: 0\n  height: 0\n  width: 0\n'
              '  do_rectify: false\n')


def kalibr_camchain(items) -> str:
    """Kalibr camchain, the lens part only (pinhole-equi), for [(tag, record)]: no T_cn_cnm1 (the poses are the
    installation check's or the extrinsics export's)."""
    lines = ['# Kalibr camera chain, intrinsics only (Vantage automatic calibration): pinhole-equi = cv::fisheye',
             '# Kannala-Brandt; intrinsics [fu, fv, pu, pv] in the camera\'s own image. No T_cn_cnm1: the poses come '
             'from the extrinsics export.']
    for i, (tag, r) in enumerate(items):
        lines += [f'cam{i}:', '  camera_model: pinhole',
                  f'  intrinsics: [{r["fx"]!r}, {r["fy"]!r}, {r["cx"]!r}, {r["cy"]!r}]',
                  '  distortion_model: equidistant',
                  f'  distortion_coeffs: [{", ".join(repr(float(k)) for k in r["k"][:4])}]',
                  f'  resolution: [{int(r["width"])}, {int(r["height"])}]', f'  rostopic: /{_safe(tag)}/image_raw']
    return '\n'.join(lines) + '\n'


def camera_records(project, res: AutoCalibResult, variant=None) -> list:
    """[(tag, record in the camera's own image)] of the accepted rows (the files a pipeline on the Jetson loads)."""
    from .sensor_modes import RecordSizeError, record_in_image
    v = variant or project.variant
    by_uid = {c.uid: c for c in v.cameras}
    out = []
    for r in res.rows:
        cam = by_uid.get(r.uid)
        if cam is None or not r.accepted or r.record is None:
            continue
        try:
            rec = record_in_image(r.record, project.module_for(cam))
        except (RecordSizeError, KeyError, ValueError):
            continue
        rec = dict(rec, date=r.record.get('date') or res.date)
        out.append((r.tag, rec))
    return out


def files(res: AutoCalibResult, project) -> list:
    """[(name, bytes)]: auto_calibration.json, auto_calibration.pdf (when Qt can draw it), per accepted camera
    TAG_opencv.yaml and TAG_camera_info.yaml, and kalibr_camchain.yaml."""
    from .calib import to_opencv_yaml
    out = [('auto_calibration.json', json.dumps(to_doc(res, project), indent=1).encode('utf-8'))]
    try:
        out.append(('auto_calibration.pdf', report_pdf(res, project)))
    except RuntimeError:                                     # no QGuiApplication: the JSON says it all
        pass
    items = camera_records(project, res)
    for tag, rec in items:
        out.append((f'{_safe(tag)}_opencv.yaml', to_opencv_yaml(rec, tag).encode('utf-8')))
        out.append((f'{_safe(tag)}_camera_info.yaml', camera_info_yaml(rec, tag).encode('utf-8')))
    if items:
        out.append(('kalibr_camchain.yaml', kalibr_camchain(items).encode('utf-8')))
    return out


def export(res: AutoCalibResult, project, folder) -> list:
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name, data in files(res, project):
        p = os.path.join(folder, name)
        with open(p, 'wb') as fh:
            fh.write(data)
        paths.append(p)
    return paths


STATE_COLOUR = {'solved': '#2e7d32', 'applied': '#2e7d32', 'needs attention': '#c62828', 'skipped': '#757575',
                'to do': '#757575', 'collecting': '#1565c0', 'solving': '#1565c0'}


def report_pdf(res: AutoCalibResult, project) -> bytes:
    """The calibration report (A4, Qt): a table of the cameras, then per camera its method and why, its figures, its
    gates and its coverage map. RuntimeError without a QGuiApplication."""
    from .exporters_base import INK, INK2, MUTED
    from .exporters_pdf import _PdfOut, _Sheet, _require_app
    _require_app()
    out = _PdfOut(False, f'{res.project} · automatic calibration')
    sh = _Sheet(out)
    X, Wd, PAGE_H, M = 12.0, 186.0, 297.0, 12.0
    y = [M]

    def need(hmm):
        if y[0] + hmm > PAGE_H - M:
            out.new_page()
            y[0] = M

    def line(text, size=7.5, color=INK, bold=False, h=None):
        f = sh.font(size, 'semibold' if bold else None)
        hh = h or max(3.6, sh.text_height(text, f, Wd))
        need(hh)
        sh.text(X, y[0], Wd, hh, text, f, color, 'l', 't', wrap=True)
        y[0] += hh + 0.6
    line(f'Automatic calibration · {res.project} · {res.variant}', 13, bold=True, h=7)
    line(f'{res.date} · {len(res.rows)} cameras · {sum(r.accepted for r in res.rows)} accepted · records on the full '
         f'frame, cv::fisheye (Kannala-Brandt); the per-camera files are in each camera\'s own image.', 7.5, INK2)
    y[0] += 2
    for r in res.rows:
        need(40)
        sh.line(X, y[0], X + Wd, y[0])
        y[0] += 1.5
        sh.text(X, y[0], 30, 6, r.tag, sh.font(12, 'semibold'), INK, 'l', 'c')
        sh.text(X + 30, y[0], 90, 6, f'{METHOD_TEXT.get(r.method_used or r.method, r.method)} · {r.source_shown}',
                sh.font(8), INK2, 'l', 'c', elide=True)
        sh.text(X + 120, y[0], 66, 6, r.state, sh.font(9, 'semibold'), STATE_COLOUR.get(r.state, INK), 'r', 'c')
        y[0] += 7
        if (r.decision or {}).get('text'):
            line(r.decision['text'], 7, INK2)
        if r.reason:
            line(f'Reason: {r.reason}', 7, STATE_COLOUR['needs attention'])
        f = r.figures
        if f:
            parts = [f'fx {f.get("fx")} px ({f.get("focal_dev_pct"):+.2f} % from the datasheet)'
                     if f.get('focal_dev_pct') is not None else '',
                     f'centre {f.get("centre_off_px")} px off' if f.get('centre_off_px') else '',
                     f'RMS {f["rms_px"]:.3f} px' if f.get('rms_px') is not None else '',
                     f'held out {f["held_out"]["rms_px"]:.3f} px (library {f["held_out"]["library_rms_px"]} px)'
                     if f.get('held_out') else '',
                     f'vs library {f["vs_library"]["max_px"]:.1f} px max' if f.get('vs_library') else '',
                     f'unit {r.unit_id} ({r.unit_id_from})' if r.unit_id else '']
            line(' · '.join(p for p in parts if p), 7)
        for g in r.gates:
            line(f'{"pass" if g["ok"] else "FAIL"}  {g["gate"]}: {g["text"]}', 6.5,
                 INK2 if g['ok'] else STATE_COLOUR['needs attention'])
        if r.pose:
            line(f'Installation check: {r.pose.get("verdict")}, correction {r.pose.get("correction_deg")} ° '
                 '(applied only when ticked)', 7)
        cov = np.asarray((r.live or {}).get('coverage') or [], float)
        if cov.ndim == 2 and cov.size:
            need(22)
            gy, gx = cov.shape
            cw, ch = 40.0 / gx, 20.0 / gy
            top = cov.max() or 1.0
            for i in range(gy):
                for j in range(gx):
                    v = cov[i, j] / top
                    shade = int(245 - 165 * v) if cov[i, j] > 0 else 255
                    sh.rect(X + j * cw, y[0] + i * ch, cw, ch, stroke='#bbbbbb', fill=f'#{shade:02x}{shade:02x}ff'
                            if cov[i, j] > 0 else '#ffffff', wmm=0.08)
            sh.text(X + 44, y[0], 140, 20, f'Coverage of the image by the {"corners" if r.method_used == "board" else "features"}'
                    f' kept: {100 * float((r.live or {}).get("coverage_frac") or 0):.0f} % of the cells inside the '
                    f'lens circle; {(r.live or {}).get("corners", 0)} of 4 image corners.', sh.font(6.5), MUTED,
                    'l', 't', wrap=True)
            y[0] += 22
        y[0] += 2
    return out.finish()


# =========================================================================== batch
def batch(project, eng, args, helpers) -> int:
    """--auto-calib SPEC [--auto-calib-out DIR]: calibrate the cameras SPEC names (see parse_spec; the board is
    --board / --square when they are not their defaults, else AutoSettings' ChArUco), store every
    accepted result on its camera (--save keeps them), print the summary as JSON; with --auto-calib-out the report
    (JSON, PDF) and the per-camera files. Exit 4 when the spec cannot be read or no camera's result is accepted, 6
    when some camera needs attention."""
    import sys
    try:
        plans = parse_spec(args.auto_calib, project)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 4
    st = AutoSettings()
    board, square = getattr(args, 'board', '9x6'), getattr(args, 'square', 60.0)
    if (board, square) != ('9x6', 60.0) and isinstance(board, str):       # --board / --square given: that board
        st = AutoSettings.from_dict(dict(st.to_dict(), board=board, square_mm=square))
        try:
            st.pattern()
        except ValueError as e:
            print(e, file=sys.stderr)
            return 4
    prog = helpers['progress']('automatic calibration') if helpers.get('progress') else None
    res = run(project, plans, st, eng, progress=prog)
    print('', file=sys.stderr)
    if res is None:
        return 4
    lines = apply(project, res)
    doc = summary(res)
    doc['applied'] = lines
    helpers['out'](doc, '-')
    out = getattr(args, 'auto_calib_out', None)
    if out:
        stamped = helpers.get('stamped')
        paths = export(res, project, out)
        for pth in (stamped(paths, 'auto_calib', out) if stamped else paths):
            print(pth)
    for r in res.rows:
        print(f'{r.tag}: {r.state}' + (f' ({r.reason})' if r.reason else ''), file=sys.stderr)
    if not any(r.accepted for r in res.rows):
        return 4
    return 6 if any(r.state == 'needs attention' for r in res.rows) else 0
