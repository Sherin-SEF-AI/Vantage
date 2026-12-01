"""Lens calibration from a pan of distant scenery: no board.

The camera turns about (roughly) its lens centre while it looks at scenery far enough away that the shift of the lens
centre does not show (parallax: the user is told at least 20–30 m, and the solver checks it). Then every pair of
frames is related by a pure rotation, and the only lens under which every feature match fits one rotation per frame
is the right one: the focal length, the principal point and the distortion are all measured.

Method
- Frames (a video, a folder, a live stream, or frames another tool hands in) go through a PanCollector one at a time:
  grey, downscaled to max_side, rejected when too dark, too bright or blurred (the variance of the Laplacian against
  the recent frames'), SIFT features (RootSIFT descriptors, at most max_features, spread over a grid) outside the
  lens circle's rim and outside the static mask, matched to the last kept frame (Lowe's ratio test and a mutual
  check) and the rotation between them found by RANSAC on the rays of the library lens. A frame is kept once the
  camera has turned min_turn_deg since the last kept one. Features that stay where they were while the camera turns
  (the car's own body, a lens mark, a dirty spot) mark their grid cell as static: from then on that part of the image
  is left out (a mask can also be given).
- Every pair of kept frames whose views overlap is matched the same way; the matches join into tracks (a scene point
  seen in several frames; a track that would hold two features of one frame is dropped).
- Bundle adjustment: the unknowns are the Kannala–Brandt intrinsics (fx, fy, cx, cy, k1–k4, cv::fisheye's model,
  the record core.calib.make_record writes), one rotation per kept frame (the first fixed: the gauge) and one
  direction per track. The residual is the pixel distance between where a track's direction projects in a frame and
  where its feature was found; a Cauchy loss (scale loss_px, iteratively reweighted) keeps the occasional false
  match from pulling. Levenberg–Marquardt with analytic Jacobians, the track directions eliminated in every step
  (Schur complement), so memory grows with the observations and only a (8 + 3K)² dense block is formed. Two rounds:
  matches more than 4 loss scales off after the first are dropped.
- Standard errors: the Gauss–Newton covariance at the solution (the track directions and rotations marginalised,
  Schur complement), scaled by the weighted residual variance. Observability as the live calibration coach states it
  (core.calib_coach.lens_locks): each parameter's 1σ as the ray angle it moves at the worst pixel, 'distortion' the
  k's together, 'rays' everything; a lock within need_deg is pinned. The condition of the intrinsic block (in ray
  angle units) and its weakest direction say what trades off with what.
- Checks: the coverage of the image by tracked features (corners especially: that is where distortion is
  measured), the spread of the turn (a pan about one axis only leaves the focal length trading off with the
  rotations: tilt as well as pan), parallax (the per-frame residuals of a pure-rotation model, if they line up along
  great circles through one point, the epipole, the lens centre moved: the size that explains is reported, and when
  it is more than half a pixel the camera moved or the scenery is too near), and the rolling shutter (the turn rate
  between kept frames times the readout time: the skew in pixels).

Records are at the frames' resolution, OpenCV pixel coordinates (centre at integer i), as core.calib's; frames must
have the sensor's aspect (a crop would move the principal point). source is 'pan'.

API (also for the automatic calibration tool): PanCollector(module, lens, settings, mask).add(frame, time_s) one
frame at a time, .status() for the live view, .solve(); or solve(frames | collector | Tracks, module, lens,
settings) -> PanResult in one call; to_doc(result) for JSON."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from .calib import compare_rows, make_record, model_difference, unit_lens
from .calib_coach import LENS_LOCKS, LENS_PARAMS, kb_project, kb_unproject, lens_locks, lens_params, ray_jacobian
from .lens import Lens, Module, resolve
from .mathutil import matrix_to_rotvec, rotvec_to_matrix

SCHEMA = 'vantage.pan_calibration/1'
SOURCE = 'pan'
GOOD_SCENE_M = 30.0                 # what the user is told: scenery at least this far (20 m at the very least)
PARALLAX_PX = 0.3                   # a shift that explains more than this (median over the frames, px) is reported
SKEW_PX = 2.0                       # a rolling-shutter skew over this (px at the frames' resolution) is advised on
READOUT_ASSUMED_MS = 20.0           # the Sync and timing study's default readout (no library module states one)
PIXELS = 'frame pixels at the frames\' resolution, OpenCV convention (pixel centre at integer i)'
INSTRUCTIONS = (
    'Put the camera on a tripod or hold it still against your body, aim at scenery 30 m or more away (a street, a '
    'car park, trees, buildings; not a blank wall or sky), then turn it slowly: left and right, then up and down, so '
    'the scene passes through every part of the image, the corners too. Turn about the lens, not about your elbow. '
    'Ten to twenty seconds is plenty.')
ASSUMPTIONS = (
    'The camera only turns (the lens centre stays put to a small fraction of the scenery\'s distance) and the scenery '
    'stands still; feature positions carry independent noise equal everywhere; the lens follows the Kannala–Brandt '
    'model (cv::fisheye). Parallax and rolling-shutter skew are checked and reported, not modelled.')


class Cancelled(Exception):
    pass


@dataclass
class PanSettings:
    max_side: int = 1024                # frames are looked at downscaled to this long side, px
    max_features: int = 1200            # SIFT features kept per frame (the strongest, spread over a grid)
    ratio: float = 0.8                  # Lowe's ratio test
    min_turn_deg: float = 5.0           # keep a frame once the camera has turned this far since the last kept one
    max_keyframes: int = 60
    min_matches: int = 20               # a pair counts when this many matches agree with one rotation
    inlier_deg: float = 1.5             # RANSAC: a match agrees within this angle under the library lens
    max_pairs: int = 400                # pairs of kept frames matched for the solve (nearest first)
    max_tracks: int = 6000
    loss_px: float = 1.0                # Cauchy loss scale, px at the frames' resolution
    need_deg: float = 0.1               # a lens parameter is pinned when its 1σ moves a ray less than this (the
    #                                     observability requirement's default)
    readout_ms: float = 0.0             # rolling-shutter readout (0: the module's, else READOUT_ASSUMED_MS; below 0:
    #                                     a global shutter)
    seed: int = 0                       # RANSAC's samples

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d) -> 'PanSettings':
        """Tolerant of junk: unknown keys, values that are not finite numbers and anything not a mapping are left at
        their defaults; counts and sizes stay at least 1."""
        st = PanSettings()
        for k, v in (d.items() if isinstance(d, dict) else ()):
            if k in PanSettings.__dataclass_fields__ and isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and math.isfinite(v):
                if isinstance(getattr(st, k), int):
                    v = int(round(v))
                    if k != 'seed':
                        v = max(1, v)
                setattr(st, k, type(getattr(st, k))(v))
        return st


@dataclass
class Keyframe:
    index: int                          # the frame's number among those given
    time_s: float | None
    pts: np.ndarray                     # (n, 2) features, OpenCV pixels at the frames' resolution
    desc: np.ndarray                    # (n, 128) RootSIFT, float32
    sharpness: float
    R: np.ndarray                       # (3, 3) camera -> scene, first estimate (the first kept frame: identity)
    tracked: np.ndarray                 # (n,) bool: matched to another kept frame


@dataclass
class Tracks:
    """Feature tracks over kept frames: observation i is track track[i] seen in frame frame[i] at uv[i]."""
    width: int
    height: int
    frame: np.ndarray                   # (N,) int
    track: np.ndarray                   # (N,) int
    uv: np.ndarray                      # (N, 2) OpenCV pixels at width × height
    rotations: np.ndarray | None = None  # (K, 3, 3) first estimates camera -> scene (None: found from the tracks)
    times: np.ndarray | None = None     # (K,) seconds (None or nan: unknown)

    @property
    def n_frames(self) -> int:
        return int(self.frame.max()) + 1 if len(self.frame) else 0


@dataclass
class PanResult:
    ok: bool
    message: str
    record: dict | None = None
    width: int = 0
    height: int = 0
    rms_px: float = float('nan')
    sigma: dict = field(default_factory=dict)          # parameter -> 1σ (px for fx..cy, unitless for k1..k4)
    locks_deg: dict = field(default_factory=dict)      # LENS_LOCKS -> 1σ ray angle, degrees
    observability: dict = field(default_factory=dict)
    difference: dict = field(default_factory=dict)     # from the library lens (calib.model_difference), sensor px
    rows: list = field(default_factory=list)           # calib.compare_rows
    coverage: np.ndarray | None = None                 # (gy, gx) tracked observations over the image
    coverage_frac: float = 0.0                         # share of the cells inside the lens circle with some
    corners: int = 0                                   # image corners (of 4) with tracked features
    turn: dict = field(default_factory=dict)           # pan / tilt / roll ranges and the second axis's share
    parallax: dict = field(default_factory=dict)
    rolling: dict = field(default_factory=dict)
    keyframes: int = 0
    frames_seen: int = 0
    tracks: int = 0
    observations: int = 0
    static_frac: float = 0.0                           # share of the image left out as static
    rotations: list = field(default_factory=list)      # (3, 3) camera -> scene per kept frame
    advice: list = field(default_factory=list)
    settings: PanSettings = field(default_factory=PanSettings)


# ---------------------------------------------------------------- small geometry
def _kabsch(a, b, w=None) -> np.ndarray:
    """R minimising Σ w |b − R a|² for unit rays a, b (n, 3); batched for (h, n, 3)."""
    if w is None:
        H = np.einsum('...ni,...nj->...ij', a, b)
    else:
        H = np.einsum('...n,...ni,...nj->...ij', w, a, b)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    D = np.zeros(H.shape)
    D[..., 0, 0] = 1
    D[..., 1, 1] = 1
    D[..., 2, 2] = d
    return np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)


def _angle(a, b) -> np.ndarray:
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, -1))


def ransac_rotation(a, b, thr_rad, iters=128, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """(R, inlier mask) of b ≈ R a for matched rays, two-ray samples then refined on the inliers."""
    n = len(a)
    if n < 3:
        return np.eye(3), np.zeros(n, bool)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, (iters, 2))
    i[:, 1] = np.where(i[:, 1] == i[:, 0], (i[:, 0] + 1) % n, i[:, 1])
    Rs = _kabsch(a[i], b[i])
    err = _angle(np.einsum('hij,nj->hni', Rs, a), b[None])
    score = (err < thr_rad).sum(1)
    best = int(np.argmax(score))
    inl = err[best] < thr_rad
    R = Rs[best]
    for _ in range(3):
        if inl.sum() < 3:
            break
        R = _kabsch(a[inl], b[inl])
        inl = _angle(a @ R.T, b) < thr_rad
    return R, inl


def _scaled(p, sx, sy) -> np.ndarray:
    """KB parameters at another resolution (OpenCV pixels)."""
    q = np.array(p, float)
    q[0], q[1] = p[0] * sx, p[1] * sy
    q[2], q[3] = (p[2] + 0.5) * sx - 0.5, (p[3] + 0.5) * sy - 0.5
    return q


def start_params(module: Module, lens: Lens, width: int, height: int) -> np.ndarray:
    """The library lens's Kannala–Brandt parameters at width × height (the solve's start)."""
    return _scaled(lens_params(resolve(module, lens)), width / module.width_px, height / module.height_px)


def _max_theta(module, lens) -> float:
    return float(resolve(module, lens).max_theta)


# ---------------------------------------------------------------- frames
def grey(frame) -> np.ndarray:
    import cv2
    f = np.asarray(frame)
    if f.ndim == 3:
        f = cv2.cvtColor(f, cv2.COLOR_RGBA2GRAY if f.shape[2] == 4 else cv2.COLOR_RGB2GRAY)
    if f.dtype != np.uint8:
        f = np.clip(f, 0, 255).astype(np.uint8)
    return f


_SIFT_OFFSET: list = []


def sift_offset() -> float:
    """OpenCV's SIFT reports keypoints a quarter pixel off (its first octave is the image doubled, and the
    coordinates are halved without the half-pixel shift: 4.x without precise upscaling). Measured once on blobs at
    known places, so a version that fixes it needs no change here: px to subtract from both coordinates."""
    if _SIFT_OFFSET:
        return _SIFT_OFFSET[0]
    import cv2
    yy, xx = np.mgrid[0:160, 0:320].astype(np.float32)
    img = np.full((160, 320), 60.0, np.float32)
    centres = [(40.3 + 60 * i, 50.6 + 60 * (i % 2)) for i in range(5)]
    for cx, cy in centres:
        img += 150 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 3.0 ** 2))
    kps = cv2.SIFT_create().detect(np.clip(img, 0, 255).astype(np.uint8), None)
    d = []
    for cx, cy in centres:
        near = [(math.hypot(k.pt[0] - cx, k.pt[1] - cy), k.pt) for k in kps]
        if near and min(near)[0] < 1.0:
            pt = min(near)[1]
            d += [pt[0] - cx, pt[1] - cy]
    off = float(np.median(d)) if d else 0.0
    _SIFT_OFFSET.append(off if abs(off) < 0.6 else 0.0)
    return _SIFT_OFFSET[0]


def _rootsift(desc) -> np.ndarray:
    d = np.asarray(desc, np.float32)
    d /= np.maximum(np.abs(d).sum(1, keepdims=True), 1e-9)
    return np.sqrt(d)


def match(da, db, ratio) -> np.ndarray:
    """(m, 2) index pairs of mutual nearest neighbours that pass the ratio test both ways."""
    import cv2
    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2)
    ba = bf.knnMatch(db, da, k=2)
    fwd = {m[0].queryIdx: m[0].trainIdx for m in ab if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    back = {m[0].queryIdx: m[0].trainIdx for m in ba if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    out = [(i, j) for i, j in fwd.items() if back.get(j) == i]
    return np.array(out, int).reshape(-1, 2)


class PanCollector:
    """Takes frames one by one (add), keeps the useful ones as keyframes with their features, and says how complete
    the pan is (status). solve() runs the calibration on what it kept."""

    GRID = (10, 8)                      # coverage cells (columns, rows)
    STATIC_CELL = 16                    # px of the downscaled frame per static-mask cell

    def __init__(self, module: Module, lens: Lens, settings: PanSettings | None = None, mask=None):
        self.module, self.lens = module, lens
        self.st = settings or PanSettings()
        self.user_mask = None if mask is None else np.asarray(mask, bool)
        self.keyframes: list[Keyframe] = []
        self.seen = 0
        self.size = None                # (w, h) of the frames
        self.scale = 1.0                # downscale factor
        self.p0 = None
        self.problem = ''
        self.last = {'kept': False, 'reason': 'no frame yet'}
        self._sharp: list[float] = []
        self._valid = None              # downscaled: where features may be
        self._static_hits = None        # (rows, cols) cells: static matches seen
        self._sift = None
        self.cov = np.zeros(self.GRID[::-1], int)

    # ------------------------------------------------------------ set-up on the first frame
    def _setup(self, w, h):
        import cv2
        self.size = (w, h)
        from .sensor_modes import module_for_images
        self.module = module_for_images(self.module, w, h)     # full-frame footage of a camera set to a crop mode
        sensor = self.module.width_px / self.module.height_px
        if abs(w / h - sensor) > 0.005 * sensor:
            self.problem = (f'The frames are {w} × {h}, not the {self.module.width_px} × {self.module.height_px} '
                            'sensor\'s aspect: a crop or another sensor mode moves the principal point, so the result '
                            'would not fit this camera. Record at the full frame or in the camera\'s sensor mode.')
        self.scale = min(1.0, self.st.max_side / float(max(w, h)))
        self.p0 = start_params(self.module, self.lens, w, h)
        sw, sh = int(round(w * self.scale)), int(round(h * self.scale))
        self._sxy = np.array([sw / w, sh / h])          # the downscale per axis (rounding makes them differ a little)
        # features only inside the lens circle (a little inside its rim) and outside the user's mask
        us = (np.arange(sw) + 0.5) / self._sxy[0] - 0.5
        vs = (np.arange(sh) + 0.5) / self._sxy[1] - 0.5
        U, V = np.meshgrid(us, vs)
        th = np.arccos(np.clip(kb_unproject(self.p0, U, V)[..., 2], -1, 1))
        valid = th < _max_theta(self.module, self.lens) - math.radians(2.0)
        if self.user_mask is not None:
            m = cv2.resize(self.user_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            valid &= ~m
        self._valid = valid
        c = self.STATIC_CELL
        self._static_hits = np.zeros((-(-sh // c), -(-sw // c)), int)
        self._sift = cv2.SIFT_create(nfeatures=self.st.max_features * 3)

    def static_mask(self) -> np.ndarray:
        """Downscaled bool image: True where features are left out as static (seen standing still twice)."""
        c = self.STATIC_CELL
        cells = self._static_hits >= 2
        if cells.any():
            import cv2
            cells = cv2.dilate(cells.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        m = np.kron(cells, np.ones((c, c), bool))
        return m[:self._valid.shape[0], :self._valid.shape[1]]

    def _features(self, g) -> tuple[np.ndarray, np.ndarray]:
        import cv2
        small = cv2.resize(g, (self._valid.shape[1], self._valid.shape[0]), interpolation=cv2.INTER_AREA) \
            if self.scale < 1 else g
        mask = (self._valid & ~self.static_mask()).astype(np.uint8) * 255
        kps, desc = self._sift.detectAndCompute(small, mask)
        if desc is None or not kps:
            return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
        xy = np.array([k.pt for k in kps], float)
        resp = np.array([k.response for k in kps], float)
        # the strongest, spread over a grid: a round robin over 8 × 8 cells by response
        cell = (np.minimum((xy[:, 1] / small.shape[0] * 8).astype(int), 7) * 8 +
                np.minimum((xy[:, 0] / small.shape[1] * 8).astype(int), 7))
        order = np.lexsort((-resp, cell))
        rank = np.zeros(len(xy), int)
        sc = cell[order]
        start = np.r_[0, np.flatnonzero(np.diff(sc)) + 1]
        for s, e in zip(start, np.r_[start[1:], len(sc)]):
            rank[order[s:e]] = np.arange(e - s)
        keep = np.lexsort((-resp, rank))[:self.st.max_features]
        pts = (xy[keep] - sift_offset() + 0.5) / self._sxy - 0.5
        return pts, _rootsift(desc[keep])

    def _rays(self, pts) -> np.ndarray:
        return kb_unproject(self.p0, pts[:, 0], pts[:, 1])

    def _pair(self, ka: Keyframe, pa, da, pb=None, db=None, kb: Keyframe | None = None):
        """Matches between two feature sets: (index pairs, R with rays_b ≈ R rays_a, inlier mask, static mask)."""
        pb = kb.pts if kb is not None else pb
        db = kb.desc if kb is not None else db
        m = match(da, db, self.st.ratio)
        if len(m) < self.st.min_matches:
            return m, np.eye(3), np.zeros(len(m), bool), np.zeros(len(m), bool)
        a, b = self._rays(pa[m[:, 0]]), self._rays(pb[m[:, 1]])
        R, inl = ransac_rotation(a, b, math.radians(self.st.inlier_deg), seed=self.st.seed + len(self.keyframes))
        turn = math.degrees(float(np.linalg.norm(matrix_to_rotvec(R))))
        # still while the camera turned (where the turn should have moved it a few pixels at least): part of the
        # camera or the car, not the scenery. (Where the turn axis pierces the image, scenery barely moves: kept.)
        static = np.zeros(len(m), bool)
        if turn > 2.0:
            moved = np.hypot(*(pa[m[:, 0]] - pb[m[:, 1]]).T)
            pred, _ = kb_project(self.p0, a @ R.T)
            should = np.hypot(*(pred - pa[m[:, 0]]).T)
            static = (moved < 0.75 / self.scale) & (should > 4.0 / self.scale)
            inl &= ~static
        return m, R, inl, static

    def _mark_static(self, pts):
        if not len(pts):
            return
        c = self.STATIC_CELL
        s = (pts + 0.5) * self.scale
        r = np.clip((s[:, 1] // c).astype(int), 0, self._static_hits.shape[0] - 1)
        q = np.clip((s[:, 0] // c).astype(int), 0, self._static_hits.shape[1] - 1)
        np.add.at(self._static_hits, (r, q), 1)

    def _cover(self, pts):
        w, h = self.size
        gx, gy = self.GRID
        c, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=(gy, gx), range=((-0.5, h - 0.5), (-0.5, w - 0.5)))
        self.cov += c.astype(int)

    # ------------------------------------------------------------ one frame
    def add(self, frame, time_s: float | None = None) -> dict:
        """Look at one frame (RGB or grey uint8). Returns {'kept', 'reason', 'turn_deg', 'keyframes'}."""
        import cv2
        self.seen += 1
        g = grey(frame)
        h, w = g.shape[:2]
        if self.size is None:
            if max(w, h) > 16384 or min(w, h) < 64:
                return self._say(False, f'{w} × {h} is not a camera frame Vantage reads')
            self._setup(w, h)
        if (w, h) != self.size:
            return self._say(False, f'{w} × {h}, not {self.size[0]} × {self.size[1]} like the first frame')
        if self.problem:
            return self._say(False, self.problem)
        if len(self.keyframes) >= self.st.max_keyframes:
            return self._say(False, f'{self.st.max_keyframes} frames kept: enough (solve now)')
        mean = float(g[self._full_valid()].mean()) if self._valid is not None else float(g.mean())
        if mean < 25:
            return self._say(False, 'too dark')
        if mean > 235:
            return self._say(False, 'too bright')
        small = cv2.resize(g, (self._valid.shape[1], self._valid.shape[0]), interpolation=cv2.INTER_AREA) \
            if self.scale < 1 else g
        sharp = float(cv2.Laplacian(small, cv2.CV_32F).var())
        recent = self._sharp[-15:]
        self._sharp.append(sharp)
        if len(recent) >= 5 and sharp < 0.4 * float(np.median(recent)):
            return self._say(False, 'blurred (turn more slowly, or more light)')
        pts, desc = self._features(g)
        if len(pts) < 2 * self.st.min_matches:
            return self._say(False, f'{len(pts)} features: point the camera at scenery with more detail')
        if not self.keyframes:
            self.keyframes.append(Keyframe(self.seen - 1, time_s, pts, desc, sharp, np.eye(3),
                                           np.zeros(len(pts), bool)))
            return self._say(True, 'first frame kept')
        last = self.keyframes[-1]
        m, R, inl, static = self._pair(last, last.pts, last.desc, pts, desc)
        self._mark_static(pts[m[static, 1]] if len(m) else pts[:0])
        ref = last
        if inl.sum() < self.st.min_matches:
            # lost the last kept frame (a quick swing): any earlier kept frame it overlaps will do
            for k in reversed(self.keyframes[:-1]):
                m, R, inl, static = self._pair(k, k.pts, k.desc, pts, desc)
                if inl.sum() >= self.st.min_matches:
                    ref = k
                    break
            else:
                return self._say(False, 'lost track of the scene (turned too fast, or too little detail)')
        turn = math.degrees(float(np.linalg.norm(matrix_to_rotvec(R))))
        if turn < self.st.min_turn_deg:
            return self._say(False, f'turned {turn:.1f}° since the last kept frame', turn)
        # rays_new ≈ R rays_ref in camera terms: the new camera -> scene is ref.R Rᵀ
        kf = Keyframe(self.seen - 1, time_s, pts, desc, sharp, ref.R @ R.T, np.zeros(len(pts), bool))
        ia, ib = m[inl, 0], m[inl, 1]
        new_a = ~ref.tracked[ia]
        ref.tracked[ia] = True
        kf.tracked[ib] = True
        self._cover(np.concatenate([ref.pts[ia[new_a]], pts[ib]]))
        self.keyframes.append(kf)
        return self._say(True, f'kept: turned {turn:.1f}°', turn)

    def _full_valid(self):
        import cv2
        if getattr(self, '_fv', None) is None or self._fv.shape[::-1] != tuple(self.size):
            self._fv = cv2.resize(self._valid.astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST) > 0
        return self._fv

    def _say(self, kept, reason, turn=0.0) -> dict:
        self.last = {'kept': bool(kept), 'reason': reason, 'turn_deg': round(float(turn), 2),
                     'keyframes': len(self.keyframes)}
        return self.last

    # ------------------------------------------------------------ how complete
    def inside_cells(self, p=None) -> np.ndarray:
        """(gy, gx) bool: coverage cells whose centre lies inside the lens circle."""
        if self.size is None:
            return np.ones(self.GRID[::-1], bool)
        return _inside_cells(p if p is not None else self.p0, self.size, self.GRID,
                             _max_theta(self.module, self.lens))

    def status(self) -> dict:
        """How complete the pan is: frames seen and kept, the coverage of the image by tracked features (the share of
        the cells inside the lens circle, and the corners), the pan and tilt so far, and what to do next."""
        inside = self.inside_cells()
        frac = float(((self.cov > 0) & inside).sum() / max(1, inside.sum()))
        corners = _corners(self.cov, inside)
        turn = turn_ranges([k.R for k in self.keyframes])
        need = []
        if self.problem:
            need.append(self.problem)
        if len(self.keyframes) < 8:
            need.append(f'{len(self.keyframes)} frames kept: keep turning (8 at least, 15–30 is better)')
        if turn['pan_deg'] < 30:
            need.append(f'panned {turn["pan_deg"]:.0f}°: turn left and right further')
        if turn['tilt_deg'] < 20:
            need.append(f'tilted {turn["tilt_deg"]:.0f}°: turn up and down as well')
        if frac < 0.7:
            need.append(f'features cover {100 * frac:.0f} % of the image: let the scene pass through the empty '
                        'cells')
        if corners < 4:
            need.append(f'{corners} of 4 corners covered: aim so the scenery crosses each corner')
        static = float(self.static_mask().mean()) if self._valid is not None else 0.0
        return {'frames_seen': self.seen, 'keyframes': len(self.keyframes), 'coverage_frac': round(frac, 3),
                'corners': corners, 'pan_deg': round(turn['pan_deg'], 1), 'tilt_deg': round(turn['tilt_deg'], 1),
                'static_frac': round(static, 3),
                'ready': bool(not self.problem and len(self.keyframes) >= 8 and frac >= 0.6 and corners >= 3 and
                              turn['pan_deg'] >= 20 and turn['tilt_deg'] >= 10),
                'next': need[:3], 'last': dict(self.last)}

    def coverage(self) -> np.ndarray:
        return self.cov.copy()

    def tracks(self, progress=None, cancel=None) -> Tracks:
        return build_tracks(self, progress=progress, cancel=cancel)

    def solve(self, progress=None, cancel=None) -> 'PanResult':
        return solve(self, self.module, self.lens, self.st, progress=progress, cancel=cancel)


def _inside_cells(p, size, grid, max_theta) -> np.ndarray:
    w, h = size
    gx, gy = grid
    U, V = np.meshgrid((np.arange(gx) + 0.5) / gx * w - 0.5, (np.arange(gy) + 0.5) / gy * h - 0.5)
    th = np.arccos(np.clip(kb_unproject(p, U, V)[..., 2], -1, 1))
    return th < max_theta * 0.97


def _corners(cov, inside) -> int:
    """Corners of the image (2 × 2 cells each, those inside the lens circle) with tracked features."""
    gy, gx = cov.shape
    n = 0
    for rs in (slice(0, 2), slice(gy - 2, gy)):
        for cs in (slice(0, 2), slice(gx - 2, gx)):
            cells = inside[rs, cs]
            if not cells.any() or (cov[rs, cs][cells] > 0).any():
                n += 1
    return n


def turn_ranges(Rs) -> dict:
    """How far the camera turned: the pan and tilt range of its axis in the first frame's terms (degrees), the roll
    range, and the second turn axis's share (0: turned about one axis only; the focal length then trades off with the
    rotations)."""
    if len(Rs) < 2:
        return {'pan_deg': 0.0, 'tilt_deg': 0.0, 'roll_deg': 0.0, 'second_axis': 0.0}
    R = np.asarray(Rs, float)
    f = R[:, :, 2]
    yaw = np.degrees(np.unwrap(np.arctan2(f[:, 0], f[:, 2])))
    pitch = np.degrees(np.arcsin(np.clip(-f[:, 1], -1, 1)))
    roll = np.degrees(np.unwrap(np.arctan2(R[:, 1, 0], R[:, 1, 1])))
    w = matrix_to_rotvec(np.einsum('nji,njk->nik', R[:-1], R[1:]))          # turn between consecutive, camera terms
    M = np.einsum('ni,nj->ij', w, w)
    ev = np.sort(np.linalg.eigvalsh(M))[::-1]
    return {'pan_deg': float(np.ptp(yaw)), 'tilt_deg': float(np.ptp(pitch)), 'roll_deg': float(np.ptp(roll)),
            'second_axis': float(math.sqrt(max(ev[1], 0) / max(ev[0], 1e-18)))}


# ---------------------------------------------------------------- tracks
def build_tracks(col: PanCollector, progress=None, cancel=None) -> Tracks:
    """Match every overlapping pair of kept frames and join the matches into tracks."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    K = len(col.keyframes)
    kfs = col.keyframes
    w, h = col.size or (0, 0)
    if K < 2:
        return Tracks(w, h, np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
    # features now in the static mask (found after their frame was kept) are left out
    sm = col.static_mask()
    keep = []
    for k in kfs:
        s = np.clip(((k.pts + 0.5) * col.scale).astype(int), 0, [sm.shape[1] - 1, sm.shape[0] - 1])
        keep.append(~sm[s[:, 1], s[:, 0]])
    offs = np.r_[0, np.cumsum([len(k.pts) for k in kfs])]
    lim = math.radians(min(110.0, 2 * math.degrees(_max_theta(col.module, col.lens)) * 0.7))
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            ang = float(np.linalg.norm(matrix_to_rotvec(kfs[i].R.T @ kfs[j].R)))
            if ang < lim:
                pairs.append((ang if j > i + 1 else -1.0, i, j))      # consecutive frames first, always
    pairs.sort()
    pairs = pairs[:max(col.st.max_pairs, K - 1)]
    ea, eb = [], []
    for n, (_, i, j) in enumerate(pairs):
        if cancel and cancel():
            raise Cancelled()
        a, b = kfs[i], kfs[j]
        m, R, inl, static = col._pair(a, a.pts, a.desc, kb=b)
        col._mark_static(b.pts[m[static, 1]] if len(m) else b.pts[:0])
        if inl.sum() >= col.st.min_matches:
            m = m[inl]
            ok = keep[i][m[:, 0]] & keep[j][m[:, 1]]
            ea.append(offs[i] + m[ok, 0])
            eb.append(offs[j] + m[ok, 1])
        if progress and n % 10 == 0:
            progress(n / max(1, len(pairs)), f'matched {n} of {len(pairs)} frame pairs')
    N = int(offs[-1])
    if not ea:
        return Tracks(w, h, np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    G = coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(N, N))
    _, lab = connected_components(G, directed=False)
    used = np.zeros(N, bool)
    used[ea] = used[eb] = True
    node = np.flatnonzero(used)
    frame = np.searchsorted(offs, node, side='right') - 1
    comp = lab[node]
    # a track with two features of one frame is a false match somewhere: dropped
    key = comp.astype(np.int64) * (K + 1) + frame
    uk, cnt = np.unique(key, return_counts=True)
    bad = np.unique(uk[cnt > 1] // (K + 1))
    good = ~np.isin(comp, bad)
    node, frame, comp = node[good], frame[good], comp[good]
    uc, inv, length = np.unique(comp, return_inverse=True, return_counts=True)
    ok = length[inv] >= 2
    node, frame, inv = node[ok], frame[ok], inv[ok]
    uc2, track = np.unique(inv, return_inverse=True)
    T = len(uc2)
    if T > col.st.max_tracks:
        # the longest tracks, spread over the image (round robin over cells of their first observation)
        L = np.bincount(track)
        first = np.full(T, -1)
        first[track[::-1]] = np.arange(len(track))[::-1]
        allpts = np.concatenate([k.pts for k in kfs])
        p0 = allpts[node[first]]
        cell = (np.minimum((p0[:, 1] / h * 6).astype(int), 5) * 8 + np.minimum((p0[:, 0] / w * 8).astype(int), 7))
        order = np.lexsort((-L, cell))
        rank = np.zeros(T, int)
        sc = cell[order]
        start = np.r_[0, np.flatnonzero(np.diff(sc)) + 1]
        for s, e in zip(start, np.r_[start[1:], len(sc)]):
            rank[order[s:e]] = np.arange(e - s)
        chosen = np.zeros(T, bool)
        chosen[np.lexsort((-L, rank))[:col.st.max_tracks]] = True
        sel = chosen[track]
        node, frame, track = node[sel], frame[sel], track[sel]
        _, track = np.unique(track, return_inverse=True)
    allpts = np.concatenate([k.pts for k in kfs])
    times = np.array([np.nan if k.time_s is None else float(k.time_s) for k in kfs])
    return Tracks(w, h, frame.astype(int), track.astype(int), allpts[node], np.stack([k.R for k in kfs]), times)


def _connected(tr: Tracks, R0) -> tuple[Tracks, np.ndarray, int]:
    """The frames joined to the best-observed one through shared tracks (the rest cannot be placed), numbered from
    0, with their observations: (tracks, rotations, frames dropped)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    K = tr.n_frames
    T = int(tr.track.max()) + 1
    G = coo_matrix((np.ones(len(tr.frame)), (tr.frame, K + tr.track)), shape=(K + T, K + T))
    _, lab = connected_components(G, directed=False)
    obs = np.bincount(lab[tr.frame], minlength=lab.max() + 1)
    big = int(np.argmax(obs))
    keep_f = np.flatnonzero(lab[:K] == big)
    if len(keep_f) == K:
        return tr, R0, 0
    newf = -np.ones(K, int)
    newf[keep_f] = np.arange(len(keep_f))
    sel = newf[tr.frame] >= 0
    _, trk = np.unique(tr.track[sel], return_inverse=True)
    times = None if tr.times is None else np.asarray(tr.times)[keep_f]
    out = Tracks(tr.width, tr.height, newf[tr.frame[sel]], trk, tr.uv[sel], None, times)
    return out, np.asarray(R0)[keep_f], K - len(keep_f)



def _init_rotations(tr: Tracks, p, thr_rad) -> np.ndarray:
    """First rotations from the tracks alone: each frame from the frame before it that shares most tracks."""
    K = tr.n_frames
    Rs = [np.eye(3)]
    d = kb_unproject(p, tr.uv[:, 0], tr.uv[:, 1])
    for k in range(1, K):
        best = None
        for j in range(k):
            a_i = np.flatnonzero(tr.frame == j)
            b_i = np.flatnonzero(tr.frame == k)
            common, ia, ib = np.intersect1d(tr.track[a_i], tr.track[b_i], return_indices=True)
            if len(common) >= 3 and (best is None or len(common) > best[0]):
                best = (len(common), j, a_i[ia], b_i[ib])
        if best is None:
            Rs.append(np.eye(3))
            continue
        _, j, ia, ib = best
        R, _ = ransac_rotation(d[ia], d[ib], thr_rad)
        Rs.append(Rs[j] @ R.T)
    return np.stack(Rs)


# ---------------------------------------------------------------- bundle adjustment
def _tangent(X) -> tuple[np.ndarray, np.ndarray]:
    a = np.where(np.abs(X[:, 1:2]) < 0.9, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    e1 = np.cross(X, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(X, e1)


def _skew(q) -> np.ndarray:
    S = np.zeros(q.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -q[..., 2], q[..., 1]
    S[..., 1, 0], S[..., 1, 2] = q[..., 2], -q[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -q[..., 1], q[..., 0]
    return S


def kb_point_jac(p, P) -> np.ndarray:
    """d uv / d P (n, 2, 3) of the Kannala–Brandt projection, analytic (P not on the optical axis)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    rho = np.maximum(np.hypot(x, y), 1e-12)
    n2 = rho * rho + z * z
    th = np.arctan2(rho, z)
    t2 = th * th
    td = th * (1 + t2 * (p[4] + t2 * (p[5] + t2 * (p[6] + t2 * p[7]))))
    dtd = 1 + t2 * (3 * p[4] + t2 * (5 * p[5] + t2 * (7 * p[6] + t2 * 9 * p[7])))
    s = td / rho
    # ds/dP = (dtd dθ/dP) / ρ − td / ρ² dρ/dP
    dth = np.stack([z / n2 * x / rho, z / n2 * y / rho, -rho / n2], 1)
    drho = np.stack([x / rho, y / rho, np.zeros_like(x)], 1)
    ds = (dtd / rho)[:, None] * dth - (td / (rho * rho))[:, None] * drho
    J = np.zeros((len(P), 2, 3))
    J[:, 0] = p[0] * (x[:, None] * ds)
    J[:, 0, 0] += p[0] * s
    J[:, 1] = p[1] * (y[:, None] * ds)
    J[:, 1, 1] += p[1] * s
    return J


def kb_param_jac(p, P) -> np.ndarray:
    """d uv / d p (n, 2, 8)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    rho = np.hypot(x, y)
    th = np.arctan2(rho, z)
    t2 = th * th
    td = th * (1 + t2 * (p[4] + t2 * (p[5] + t2 * (p[6] + t2 * p[7]))))
    ok = rho > 1e-12
    ix = np.where(ok, x / np.where(ok, rho, 1.0), 0.0)
    iy = np.where(ok, y / np.where(ok, rho, 1.0), 0.0)
    J = np.zeros((len(P), 2, 8))
    J[:, 0, 0], J[:, 1, 1] = td * ix, td * iy
    J[:, 0, 2] = J[:, 1, 3] = 1.0
    for i in range(4):
        tp = th ** (2 * i + 3)
        J[:, 0, 4 + i], J[:, 1, 4 + i] = p[0] * tp * ix, p[1] * tp * iy
    return J


class _Bundle:
    """Levenberg–Marquardt on [intrinsics (8), the rotation of frames 1..K−1 (3 each), track directions (2 each)],
    the track directions eliminated in every step (Schur complement: they couple to nothing but their own
    observations), the Cauchy loss by iteratively reweighted least squares. Rotations and directions are updated on
    their manifolds (R ← R exp(δ), X ← normalise(X + a e1 + b e2)), so their parameters are always zero at the
    linearisation point."""

    def __init__(self, tr: Tracks, p, R, X, loss_px, use=None, cancel=None):
        self.tr, self.p, self.R, self.X = tr, np.array(p, float), np.array(R, float), np.array(X, float)
        self.s = float(loss_px)
        self.K, self.T = len(R), len(X)
        self.use = np.ones(len(tr.frame), bool) if use is None else use
        self.cancel = cancel

    def residuals(self, p=None, R=None, X=None) -> np.ndarray:
        p = self.p if p is None else p
        R = self.R if R is None else R
        X = self.X if X is None else X
        f, t = self.tr.frame[self.use], self.tr.track[self.use]
        P = np.einsum('nji,nj->ni', R[f], X[t])
        uv, _ = kb_project(p, P)
        return uv - self.tr.uv[self.use]

    def cost(self, r) -> float:
        return float(np.sum(self.s ** 2 * np.log1p(np.sum(r * r, 1) / self.s ** 2)))

    def system(self):
        """The weighted Jacobian J (sparse, rows 2 per observation; columns intrinsics, rotations, tracks), the
        residuals and their weights."""
        from scipy.sparse import csr_matrix
        f, t = self.tr.frame[self.use], self.tr.track[self.use]
        n = len(f)
        P = np.einsum('nji,nj->ni', self.R[f], self.X[t])
        r = self.residuals()
        w = 1.0 / (1.0 + np.sum(r * r, 1) / self.s ** 2)
        Jp = kb_param_jac(self.p, P)                                        # (n, 2, 8)
        JP = kb_point_jac(self.p, P)                                        # (n, 2, 3)
        Jr = JP @ _skew(P)                                                  # d / d δ of R ← R exp(δ)
        E1, E2 = _tangent(self.X)
        RtE = np.einsum('nji,nj->ni', self.R[f], E1[t]), np.einsum('nji,nj->ni', self.R[f], E2[t])
        Jt = np.stack([np.einsum('nij,nj->ni', JP, RtE[0]), np.einsum('nij,nj->ni', JP, RtE[1])], 2)   # (n, 2, 2)
        sw = np.sqrt(w)[:, None, None]
        Jp, Jr, Jt = Jp * sw, Jr * sw, Jt * sw
        na = 8 + 3 * (self.K - 1)
        rows = np.repeat(np.arange(2 * n).reshape(n, 2, 1), 13, 2)
        cols = np.zeros((n, 2, 13), int)
        cols[:, :, :8] = np.arange(8)
        has = f > 0
        rc = 8 + 3 * (np.maximum(f, 1) - 1)
        cols[:, :, 8:11] = rc[:, None, None] + np.arange(3)
        cols[:, :, 11:] = na + 2 * t[:, None, None] + np.arange(2)
        vals = np.concatenate([Jp, np.where(has[:, None, None], Jr, 0.0), Jt], 2)
        J = csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(2 * n, na + 2 * self.T))
        return J, (r * np.sqrt(w)[:, None]).ravel(), w, na

    @staticmethod
    def schur(H, na, g=None, lam=0.0):
        """Eliminate the track blocks: (S, the 2 × 2 inverses as a sparse matrix, the reduced gradient)."""
        from scipy.sparse import csr_matrix
        Haa = H[:na, :na].toarray()
        Hab = H[:na, na:]
        Hbb = H[na:, na:]
        d = Hbb.diagonal() * (1 + lam)
        off = Hbb.diagonal(1)[0::2]
        a, c = d[0::2], d[1::2]
        det = a * c - off * off
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        nb = len(d)
        idx = np.arange(0, nb, 2)
        inv = csr_matrix((np.r_[c / det, -off / det, -off / det, a / det],
                          (np.r_[idx, idx, idx + 1, idx + 1], np.r_[idx, idx + 1, idx, idx + 1])), shape=(nb, nb))
        HabI = Hab @ inv
        Haa = Haa + lam * np.diag(np.diag(Haa))
        S = Haa - (HabI @ Hab.T).toarray()
        ga = None if g is None else g[:na] - HabI @ g[na:]
        return S, inv, ga, Hab

    def step(self, J, rw, na, lam):
        H = (J.T @ J).tocsr()
        g = J.T @ rw
        S, inv, ga, Hab = self.schur(H, na, g, lam)
        try:
            da = np.linalg.solve(S, -ga)
        except np.linalg.LinAlgError:
            da = np.linalg.lstsq(S, -ga, rcond=None)[0]
        db = inv @ (-g[na:] - Hab.T @ da)
        return da, db

    def apply(self, da, db):
        p = self.p + da[:8]
        dw = np.vstack([np.zeros(3), da[8:].reshape(-1, 3)])
        R = self.R @ rotvec_to_matrix(dw)
        E1, E2 = _tangent(self.X)
        ab = db.reshape(-1, 2)
        X = self.X + ab[:, :1] * E1 + ab[:, 1:] * E2
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        return p, R, X

    def run(self, iters=50, tol=1e-10):
        lam = 1e-4
        c0 = self.cost(self.residuals())
        for _ in range(iters):
            if self.cancel and self.cancel():
                raise Cancelled()
            J, rw, w, na = self.system()
            for _ in range(10):
                da, db = self.step(J, rw, na, lam)
                p, R, X = self.apply(da, db)
                c1 = self.cost(self.residuals(p, R, X))
                if np.isfinite(c1) and c1 <= c0:
                    break
                lam *= 10
            else:
                return
            self.p, self.R, self.X = p, R, X
            done = c0 - c1 < tol * max(c0, 1e-30)
            c0 = c1
            lam = max(lam / 5, 1e-9)
            if done:
                return

    def covariance(self) -> np.ndarray:
        """8 × 8 covariance of the intrinsics: Gauss–Newton with the Cauchy weights, rotations and track
        directions marginalised, scaled by the weighted residual variance."""
        J, rw, w, na = self.system()
        H = (J.T @ J).tocsr()
        S, *_ = self.schur(H, na)
        dof = max(1, len(rw) - J.shape[1])
        s2 = float(np.sum(rw * rw) / dof)
        try:
            C = np.linalg.inv(S) * s2
        except np.linalg.LinAlgError:
            C = np.linalg.pinv(S) * s2
        return (C[:8, :8] + C[:8, :8].T) / 2


# ---------------------------------------------------------------- checks
def _fib(n) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = i / n                                       # a hemisphere: ±t is the same line
    phi = i * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def parallax_check(tr: Tracks, p, R, X, use, rms_px: float = 0.0) -> dict:
    """Per kept frame, whether the pure-rotation residuals line up with the image of the great circles through one
    point (the epipole of a shift of the lens centre): a shift t moves every scene point along the great circle
    through it and t. The residual (pixels) is split into its part along that direction's image (the lens's local
    Jacobian maps the scene direction into the image) and the part across; isotropic noise puts equal shares in
    both, so sqrt(mean(along²) − mean(across²)) at the best epipole is the pixel size of what a shift explains.
    Noise alone gives some (the best of many epipoles fits it a little, and feature noise in a fisheye is not quite
    isotropic): about 0.6–0.75 of the residual RMS on synthetic footage; a shift is reported when the median over the
    frames passes PARALLAX_PX and 0.9 × the residual RMS."""
    dirs = _fib(400)
    out = []
    for k in range(len(R)):
        sel = np.flatnonzero((tr.frame == k) & use)
        if len(sel) < 30:
            continue
        b = X[tr.track[sel]]
        P = b @ R[k]                                                # camera terms (Rᵀ b)
        uv, _ = kb_project(p, P)
        r = uv - tr.uv[sel]
        Jc = kb_point_jac(p, P) @ R[k].T                            # d uv / d scene direction
        g = dirs[:, None, :] - np.einsum('mj,nj->mn', dirs, b)[..., None] * b[None]     # (m, n, 3)
        gp = np.einsum('nij,mnj->mni', Jc, g)                       # their image directions
        gp /= np.maximum(np.linalg.norm(gp, axis=-1, keepdims=True), 1e-12)
        along = np.einsum('mni,ni->mn', gp, r) ** 2
        tot = np.sum(r * r, 1)
        best = int(np.argmax(along.sum(1)))
        out.append(math.sqrt(max(float(along[best].mean()) - float((tot - along[best]).mean()), 0.0)))
    if not out:
        return {'frames': 0, 'max_px': 0.0, 'median_px': 0.0, 'moved': False}
    mx, med = max(out), float(np.median(out))
    return {'frames': len(out), 'max_px': round(mx, 3), 'median_px': round(med, 3),
            'max_deg': round(math.degrees(mx / p[0]), 4), 'moved': bool(med > max(PARALLAX_PX, 0.9 * rms_px))}


def rolling_check(R, times, f_px, readout_ms) -> dict:
    """The fastest turn between kept frames (°/s) and the skew it gives a rolling shutter over one readout (px)."""
    t = np.asarray(times, float)
    ok = np.isfinite(t)
    if ok.sum() < 2:
        return {'speed_deg_s': None, 'skew_px': None, 'readout_ms': readout_ms,
                'note': 'frame times unknown (a folder of images): the turn rate cannot be checked'}
    Rk, tk = np.asarray(R)[ok], t[ok]
    dt = np.diff(tk)
    ang = np.linalg.norm(matrix_to_rotvec(np.einsum('nji,njk->nik', Rk[:-1], Rk[1:])), axis=1)
    good = dt > 1e-6
    if not good.any():
        return {'speed_deg_s': None, 'skew_px': None, 'readout_ms': readout_ms, 'note': 'frame times repeat'}
    w = float(np.max(ang[good] / dt[good]))
    skew = float(w * readout_ms / 1000.0 * f_px)
    if readout_ms <= 0:
        return {'speed_deg_s': round(math.degrees(w), 2), 'skew_px': 0.0, 'readout_ms': 0.0,
                'note': f'turned up to {math.degrees(w):.0f}°/s; a global shutter is not skewed'}
    note = (f'turned up to {math.degrees(w):.0f}°/s: a rolling shutter reading the frame over {readout_ms:g} ms skews '
            f'it by about {skew:.1f} px')
    if skew > SKEW_PX:
        note += ' (turn more slowly: the skew biases the result)'
    return {'speed_deg_s': round(math.degrees(w), 2), 'skew_px': round(skew, 3), 'readout_ms': readout_ms,
            'note': note}


def readout_ms(module: Module, st: PanSettings) -> tuple[float, str]:
    """(readout ms, where it comes from): the setting, the module's own (modality_params.readout_ms), 0 for a global
    shutter, else READOUT_ASSUMED_MS (assumed: no library module states one)."""
    if st.readout_ms < 0 or getattr(module, 'shutter', '') == 'global':
        return 0.0, 'global shutter'
    if st.readout_ms > 0:
        return float(st.readout_ms), 'setting'
    mp = getattr(module, 'modality_params', None) or {}
    try:
        v = float(mp.get('readout_ms', 0) or 0)
    except (TypeError, ValueError):
        v = 0.0
    if v > 0:
        return v, 'module'
    return READOUT_ASSUMED_MS, 'assumed'


def observability(C, p, size, max_theta, need_deg) -> dict:
    """Locks (calib_coach.lens_locks) and the condition of the intrinsic block in ray-angle units."""
    w, h = size
    U, V = np.meshgrid((np.arange(16) + 0.5) / 16 * w - 0.5, (np.arange(12) + 0.5) / 12 * h - 0.5)
    th = np.arccos(np.clip(kb_unproject(p, U, V)[..., 2], -1, 1))
    keep = th.ravel() < max_theta * 0.97
    D = ray_jacobian(p, U.ravel()[keep], V.ravel()[keep])
    locks = dict(zip(LENS_LOCKS, (float(x) for x in lens_locks(C, D))))
    eff = np.maximum(np.linalg.norm(D, axis=1).max(0), 1e-12)              # rad per unit, worst pixel
    Cn = C * np.outer(eff, eff)                                             # covariance in rad² of ray angle
    ev, vec = np.linalg.eigh((Cn + Cn.T) / 2)
    ev = np.maximum(ev, 1e-30)
    weak = vec[:, -1] ** 2
    names = [LENS_PARAMS[i] for i in np.argsort(weak)[::-1] if weak[i] > 0.15]
    pinned = [k for k in LENS_LOCKS if locks[k] <= need_deg]
    loose = [k for k in LENS_LOCKS if locks[k] > need_deg]
    return {'locks_deg': {k: round(v, 5) for k, v in locks.items()}, 'need_deg': need_deg,
            'condition': round(float(math.sqrt(ev[-1] / ev[0])), 2),
            'weakest': names, 'weakest_deg': round(math.degrees(math.sqrt(ev[-1])), 5),
            'pinned': pinned, 'loose': loose}


# ---------------------------------------------------------------- solve
def _collect(frames, module, lens, st, mask, progress, cancel) -> PanCollector:
    col = PanCollector(module, lens, st, mask)
    for i, f in enumerate(frames):
        if cancel and cancel():
            raise Cancelled()
        fr, t = (f if isinstance(f, tuple) else (f, None))
        col.add(fr, t)
        if progress and i % 5 == 0:
            progress(min(0.3, 0.01 * i), f'frame {i + 1}: {len(col.keyframes)} kept')
    return col


def solve(source, module: Module, lens: Lens, settings: PanSettings | None = None, mask=None, progress=None,
          cancel=None) -> PanResult:
    """The lens calibration from a pan. source: a PanCollector that has seen the frames, a Tracks, or frames
    (an iterable of uint8 images, or of (image, time_s) pairs). lens: the lens to start from (the library lens).
    mask: True where features are to be ignored (frames only). progress(frac, text), cancel() -> bool."""
    st = settings or PanSettings()
    res = PanResult(False, '', settings=st)
    prog = progress or (lambda f, t='': None)
    try:
        col = None
        if isinstance(source, PanCollector):
            col = source
        elif not isinstance(source, Tracks):
            col = _collect(source, module, lens, st, mask, prog, cancel)
        if col is not None:
            res.frames_seen, res.keyframes = col.seen, len(col.keyframes)
            if col.problem:
                res.message = col.problem
                return res
            if len(col.keyframes) < 4:
                res.message = (f'{len(col.keyframes)} useful frame(s) of {col.seen}: at least 4 are needed, 15–30 '
                               'is better. ' + str(col.last.get('reason', '')).capitalize() + '.')
                return res
            prog(0.35, 'matching the kept frames')
            tr = build_tracks(col, progress=lambda f, t='': prog(0.35 + 0.2 * f, t), cancel=cancel)
            res.static_frac = round(float(col.static_mask().mean()), 4)
        else:
            tr = source
        return _solve_tracks(tr, module, lens, st, res, prog, cancel)
    except Cancelled:
        res.ok, res.message = False, 'cancelled'
        return res


def _solve_tracks(tr: Tracks, module, lens, st: PanSettings, res: PanResult, prog, cancel) -> PanResult:
    w, h = tr.width, tr.height
    res.width, res.height = w, h
    K = tr.n_frames
    res.keyframes = res.keyframes or K
    if K < 3 or len(tr.frame) < 50:
        res.message = (f'Too little to solve: {len(np.unique(tr.track)) if len(tr.track) else 0} tracks over {K} '
                       'frames. Aim at scenery with more detail and turn more slowly.')
        return res
    p0 = start_params(module, lens, w, h)
    max_theta = _max_theta(module, lens)
    thr = math.radians(st.inlier_deg)
    R0 = np.asarray(tr.rotations if tr.rotations is not None else _init_rotations(tr, p0, thr), float)
    tr, R0, dropped = _connected(tr, R0)
    K = tr.n_frames
    if dropped:
        res.advice.append(f'{dropped} kept frame(s) share no tracks with the others: left out')
    if K < 3:
        res.message = 'Too few connected frames to solve: turn more slowly so each frame overlaps the last.'
        return res
    # track directions: the mean of their rays in scene terms under the first lens and rotations
    d = kb_unproject(p0, tr.uv[:, 0], tr.uv[:, 1])
    ds = np.einsum('nij,nj->ni', R0[tr.frame], d)
    T = int(tr.track.max()) + 1
    X0 = np.zeros((T, 3))
    np.add.at(X0, tr.track, ds)
    X0 /= np.maximum(np.linalg.norm(X0, axis=1, keepdims=True), 1e-12)
    ba = _Bundle(tr, p0, R0, X0, st.loss_px, cancel=cancel)
    prog(0.58, f'solving: {T} tracks, {len(tr.frame)} observations, {K} frames')
    ba.run()
    # second round: matches far off the first solution are dropped, then solve again from it
    e = np.hypot(*ba.residuals().T)
    use = ba.use.copy()
    use[np.flatnonzero(ba.use)[e > 4 * st.loss_px]] = False
    cnt = np.bincount(tr.track[use], minlength=T)          # a track left with one observation holds nothing
    use &= cnt[tr.track] >= 2
    ba.use = use
    prog(0.8, f'solving again without {int((~use).sum())} outlying observations')
    ba.run()
    p, R, X = ba.p, ba.R, ba.X
    e = np.hypot(*ba.residuals().T)
    inl = e < 3 * st.loss_px
    res.rms_px = float(np.sqrt(np.mean(e[inl] ** 2))) if inl.any() else float('nan')
    res.observations = int(use.sum())
    res.tracks = int((np.bincount(tr.track[use], minlength=T) >= 2).sum())
    res.keyframes = K
    res.rotations = [Ri for Ri in R]
    prog(0.9, 'standard errors and checks')
    C = ba.covariance()
    sig = np.sqrt(np.maximum(np.diag(C), 0))
    res.sigma = {k: float(v) for k, v in zip(LENS_PARAMS, sig)}
    res.observability = observability(C, p, (w, h), max_theta, st.need_deg)
    res.locks_deg = dict(res.observability['locks_deg'])
    rec = make_record(w, h, p[0], p[1], p[2], p[3], p[4:8], res.rms_px, source=SOURCE, views=K)
    res.record = rec
    base = resolve(module, lens)
    try:
        unit = resolve(module, unit_lens(lens, module, rec))
        res.difference = {k: round(v, 3) for k, v in model_difference(base, unit).items()}
        res.rows = compare_rows(module, lens, rec)
    except (ValueError, ZeroDivisionError):
        pass
    # coverage of the image by the observations used
    gx, gy = PanCollector.GRID
    cov, _, _ = np.histogram2d(tr.uv[use, 1], tr.uv[use, 0], bins=(gy, gx), range=((-0.5, h - 0.5), (-0.5, w - 0.5)))
    res.coverage = cov.astype(int)
    inside = _inside_cells(p, (w, h), PanCollector.GRID, max_theta)
    res.coverage_frac = float(((cov > 0) & inside).sum() / max(1, inside.sum()))
    res.corners = _corners(cov, inside)
    res.turn = {k: round(v, 3) for k, v in turn_ranges(R).items()}
    res.parallax = parallax_check(tr, p, R, X, use, res.rms_px)
    ro, ro_src = readout_ms(module, st)
    res.rolling = dict(rolling_check(R, tr.times if tr.times is not None else np.full(K, np.nan), p[0], ro),
                       readout_source=ro_src)
    res.ok = bool(np.all(np.isfinite(p)) and p[0] > 0 and res.rms_px < 5 * st.loss_px)
    _advise(res, st, p0, p)
    res.message = (f'{K} frames · {res.tracks} tracks · RMS {res.rms_px:.3f} px · features cover '
                   f'{100 * res.coverage_frac:.0f} % of the image, {res.corners} of 4 corners')
    if not res.ok:
        res.message = 'The solve did not settle: ' + res.message
    prog(1.0, res.message)
    return res


def _advise(res: PanResult, st: PanSettings, p0, p):
    a = res.advice
    if res.rms_px > 1.0:
        a.append(f'RMS {res.rms_px:.2f} px is high: blur, a moving scene (traffic, trees in wind) or the camera moving '
                 'as well as turning.')
    if res.coverage_frac < 0.6:
        a.append(f'Features cover {100 * res.coverage_frac:.0f} % of the image: turn further so the scenery crosses '
                 'the empty parts.')
    if res.corners < 4:
        a.append(f'{res.corners} of 4 corners have features: the distortion is measured there. Aim so the scenery '
                 'passes through every corner.')
    t = res.turn
    if t.get('tilt_deg', 0) < 10 or t.get('second_axis', 0) < 0.15:
        a.append(f'The camera turned mostly about one axis (pan {t.get("pan_deg", 0):.0f}°, tilt '
                 f'{t.get("tilt_deg", 0):.0f}°): the focal length then trades off with the rotations. Tilt up and '
                 'down as well as left and right.')
    rs = res.rolling.get('skew_px')
    if res.parallax.get('moved'):
        a.append(f'The residuals line up like parallax (up to {res.parallax["max_px"]:.1f} px): the camera moved, not '
                 f'just turned, or the scenery is nearer than {GOOD_SCENE_M:.0f} m' +
                 (', or the rolling shutter skewed the frames' if rs is not None and rs > SKEW_PX else '') +
                 '. Turn about the lens and aim farther away.')
    if rs is not None and rs > SKEW_PX:
        a.append(res.rolling['note'] + '.')
    loose = [k for k in res.observability.get('loose', []) if k != 'rays']
    if loose:
        a.append('Not pinned to ' + f'{st.need_deg:g}° of ray angle: ' + ', '.join(loose) +
                 (f' (weakest together: {", ".join(res.observability.get("weakest", []))})'
                  if res.observability.get('weakest') else '') + '.')
    if abs(p[0] / p0[0] - 1) > 0.12:
        a.append(f'The focal length came out {100 * (p[0] / p0[0] - 1):+.0f} % from the library lens: check the '
                 'camera and lens chosen, and that the frames are not cropped or scaled.')


# ---------------------------------------------------------------- sources
MAX_FRAMES = 2000


def frames_from(spec: str, every: int = 0, max_frames: int = 600, seconds: float = 60.0, cancel=None):
    """Frames (RGB uint8, time in seconds or None) from a video file (every n-th frame: about 4 a second by
    default), a folder of images (in name order) or a live stream (a device, URL or pipeline: read for `seconds`).
    At most max_frames (never more than MAX_FRAMES)."""
    import time
    import cv2
    from . import capture as cap
    max_frames = int(min(max(1, max_frames), MAX_FRAMES))
    if os.path.isdir(spec):
        files = sorted(f for f in os.listdir(spec) if f.lower().endswith(cap.IMAGE_EXTS))
        for f in files[:max_frames]:
            if cancel and cancel():
                return
            try:
                yield cap.load_image(os.path.join(spec, f)), None
            except (ValueError, OSError):
                continue                        # an unreadable file among the frames: the others still count
        return
    is_file = os.path.isfile(spec)
    c = cv2.VideoCapture(spec) if is_file else cap._open(spec)        # noqa: SLF001 (capture's own opener)
    if c is None or not c.isOpened():
        raise ValueError(f'cannot open {os.path.basename(spec) if is_file else cap.mask(spec)}')
    try:
        fps = float(c.get(cv2.CAP_PROP_FPS) or 0.0)
        if is_file:
            fps = fps if 1 <= fps <= 1000 else 30.0
            step = int(every) if every and every > 0 else max(1, int(round(fps / 4)))
        else:
            step = max(1, int(every or 1))
        t0 = time.monotonic()
        i = n = 0
        while n < max_frames:
            if cancel and cancel():
                return
            if not is_file and time.monotonic() - t0 > seconds:
                return
            if i % step:
                if not c.grab():
                    return
                i += 1
                continue
            ok, f = c.read()
            if not ok or f is None:
                return
            if f.ndim == 3:
                f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            yield f, (i / fps if is_file else time.monotonic() - t0)
            i += 1
            n += 1
    finally:
        c.release()


# ---------------------------------------------------------------- outputs
def _r(v, nd=4):
    try:
        return round(float(v), nd) if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def summary(res: PanResult) -> dict:
    """The result's figures as plain JSON."""
    return plain(_summary(res))


def _summary(res: PanResult) -> dict:
    out = {'ok': res.ok, 'message': res.message, 'frames_seen': res.frames_seen, 'keyframes': res.keyframes,
           'tracks': res.tracks, 'observations': res.observations, 'rms_px': _r(res.rms_px),
           'coverage_frac': _r(res.coverage_frac, 3), 'corners_covered': res.corners, 'turn': res.turn,
           'static_frac': _r(res.static_frac, 3), 'parallax': res.parallax, 'rolling_shutter': res.rolling,
           'advice': list(res.advice)}
    if res.record:
        out['calibration'] = dict(res.record)
        out['sigma'] = {k: _r(v, 6) for k, v in res.sigma.items()}
        out['observability'] = res.observability
        out['difference_from_library'] = res.difference
        out['compared_with_library'] = [dict(zip(('parameter', 'library', 'unit', 'difference'), row))
                                        for row in res.rows]
    return out


def plain(o):
    """o with numpy numbers and arrays turned into Python's (JSON as it is)."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def to_doc(res: PanResult, camera: str = '', source: str = '') -> dict:
    """The whole result as a JSON document (schema SCHEMA): the batch's output, the tool's answer, the dialog's
    export."""
    return plain(_doc(res, camera, source))


def _doc(res: PanResult, camera: str, source: str) -> dict:
    return {'schema': SCHEMA, 'camera': camera, 'source': source, 'pixels': PIXELS, 'method': (
        'pure-rotation bundle adjustment of SIFT tracks over the kept frames (Kannala–Brandt intrinsics, one rotation '
        'per frame, one direction per track; Cauchy loss); docs/pan-calibration.md'),
        'assumptions': ASSUMPTIONS, 'settings': res.settings.to_dict(), **_summary(res)}


def parse_spec(text: str) -> tuple[str, str]:
    """--pan-calib TAG=SOURCE -> (TAG, SOURCE)."""
    tag, sep, src = str(text).partition('=')
    if not sep or not tag.strip() or not src.strip():
        raise ValueError(f'--pan-calib {text!r}: give TAG=SOURCE (a video, a folder of frames or "stream")')
    return tag.strip(), src.strip()


def batch(project, eng, args, helpers) -> int:
    """--pan-calib TAG=SOURCE [--pan-calib-out FILE.yaml|.json]: one camera's lens calibration from a pan. SOURCE is
    a video file, a folder of frames, or 'stream' (the camera's stream in the project, read for 30 s). The result
    document goes to stdout; the record is stored on the camera (--save keeps it) and, with --pan-calib-out, written
    as OpenCV YAML or Vantage JSON. 4: the solve failed, the camera is unknown or the source unreadable."""
    import sys
    from . import calib
    try:
        tag, src = parse_spec(args.pan_calib)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 4
    cam = project.variant.by_tag(tag)
    if cam is None:
        print(f'--pan-calib: no camera {tag!r}. Cameras: ' + ', '.join(c.tag for c in project.variant.cameras),
              file=sys.stderr)
        return 4
    shown = os.path.basename(src)
    if src == 'stream':
        src = (project.streams or {}).get(cam.tag, '')
        shown = 'stream'
        if not src:
            print(f'--pan-calib: the project has no stream for {cam.tag}', file=sys.stderr)
            return 4
    elif not os.path.exists(src):
        print(f'--pan-calib: {src} does not exist', file=sys.stderr)
        return 4
    m, base = project.module_for(cam), project.nominal_lens_for(cam)
    try:
        res = solve(frames_from(src, seconds=30.0), m, base, PanSettings(),
                    progress=helpers['progress']('pan calibration'))
    except (ValueError, OSError) as e:
        print(f'\n--pan-calib: {e}', file=sys.stderr)
        return 4
    print('', file=sys.stderr)
    helpers['out'](to_doc(res, cam.tag, shown), '-')
    print(f'pan calibration of {cam.tag}: {res.message}', file=sys.stderr)
    for a in res.advice:
        print(f'  advice: {a}', file=sys.stderr)
    if not res.ok:
        return 4
    cam.calib = calib.clean_record(res.record)
    out = getattr(args, 'pan_calib_out', None)
    if out:
        with open(out, 'w', encoding='utf-8') as fh:
            fh.write(calib.to_opencv_yaml(res.record, cam.tag) if not out.lower().endswith('.json') else
                     calib.to_json(project, [cam]))
        print(f'wrote {out}', file=sys.stderr)
    return 0
