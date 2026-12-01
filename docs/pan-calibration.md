# Lens calibration from a pan (no board)

**Calibrate ▸ Lens calibration from a pan…** (also **Calibrate from a pan…** in the lens calibration dialog),
`--pan-calib TAG=SOURCE` in batch mode and the `pan_calibrate` tool measure one camera's own lens model, the
Kannala–Brandt (`cv::fisheye`) intrinsics `fx, fy, cx, cy, k1…k4`, without a calibration board: from footage of the
camera turning slowly while it looks at scenery far away. Code: `vantage/core/pan_calib.py` (the solver),
`vantage/core/pan_synth.py` (synthetic footage through a known lens, the test bench below).

## Why a pan is enough

If the lens centre stays put while the camera turns, two frames are related by a pure rotation: a scene point's ray
in one frame is the same ray in the other, turned. The pixels are not related that simply, because the lens bends
every ray by its own model. Only the right focal length, principal point and distortion make every feature match
between every pair of frames fit one rotation per frame. That is what the solve looks for.

The scenery must be far enough that the lens centre's small movement does not show (parallax): the user is told
20–30 m or more, and turning about the lens (a tripod head under the lens, or the camera held against the body).

## Method

1. **Frames.** A video is read at about four frames a second (every n-th frame at the file's frame rate); a folder in
   name order; a live stream every 300 ms in the dialog (30 s in batch mode). Each frame goes to a `PanCollector`:
   grey, downscaled to 1024 px on its long side (`max_side`), refused when too dark or bright (mean grey level
   outside 25–235 inside the lens circle), when blurred (variance of the Laplacian under 0.4 × the median of the last
   15 frames), or when the frames do not have the sensor's aspect (a crop moves the principal point).
2. **Features.** OpenCV SIFT inside the lens circle (2° inside its rim) and outside the static mask, at most 1200 per
   frame spread over an 8 × 8 grid by response, with RootSIFT descriptors. OpenCV 4.x reports SIFT keypoints a
   quarter pixel off (its first octave is the image doubled, and the coordinates are halved without the half-pixel
   shift): Vantage measures the offset once on blobs at known places and subtracts it (`sift_offset()`; uncorrected,
   it moved the principal point by 0.25 px on the synthetic footage).
3. **Keeping frames.** A frame is matched to the last kept one (Lowe's ratio test at 0.8 and a mutual check), the
   rotation between them is found by RANSAC on the rays of the library lens (two-ray samples, a match agrees within
   1.5°), and the frame is kept once the camera has turned 5° since (at most 60 kept). A frame that lost the last kept
   one is tried against the earlier ones.
4. **Static features.** A match that stays within 0.75 px while the turn should have moved it more than 4 px is part
   of the camera or the car (the bonnet, a roof rack, a lens mark). Its 16 px cell is left out once it has been seen
   standing still twice, with its neighbours. A user mask can be given as well.
5. **Tracks.** Every pair of kept frames whose views overlap (their axes within 110°, at most 400 pairs, nearest
   first; consecutive frames always) is matched the same way. The matches join into tracks (connected components); a
   track that would hold two features of one frame is dropped. Only the frames connected to the best-observed one
   through shared tracks are solved.
6. **Bundle adjustment.** Unknowns: the eight intrinsics, one rotation per kept frame (the first is held: the gauge)
   and one direction per track. The residual is the pixel distance between where a track's direction projects in a
   frame (`R_kᵀ X_t` through the Kannala–Brandt model) and where its feature was found. Levenberg–Marquardt with
   analytic Jacobians; the track directions are eliminated in every step (Schur complement: each couples only to its
   own observations), rotations and directions are updated on their manifolds. A Cauchy loss (scale 1 px) by
   iteratively reweighted least squares keeps a false match from pulling. Two rounds: observations more than 4 px off
   after the first are dropped.
7. **Standard errors.** The Gauss–Newton covariance at the solution with the Cauchy weights, rotations and track
   directions marginalised, scaled by the weighted residual variance.
8. **Observability.** As the live calibration coach states it (`calib_coach.lens_locks`): each parameter's 1σ as
   the largest change of a ray's angle it causes over the image, `distortion` the four k's together, `rays`
   everything. A lock within `need_deg` (0.1°, the calibration observability requirement's default) is *pinned*.
   The condition of the intrinsic covariance in ray-angle units and its weakest direction say which parameters trade
   off (with this lens, the higher k's: k2–k4 bend the same far rim).
9. **Checks.** The coverage of the image by the observations used (10 × 8 cells inside the lens circle) and its four
   corners, where distortion is measured. The spread of the turn: pan and tilt range and the share of the second turn
   axis (a pan about one axis only leaves the focal length trading off with the rotations: tilt as well).
   Parallax: per kept frame, the residual is split into its part along the image of the great circles through one
   best-fitting point (the epipole of a shift of the lens centre) and the part across; isotropic noise puts equal
   shares in both, a shift puts it along. A median over the frames above 0.3 px and 0.9 × the residual RMS is
   reported. Rolling shutter: the fastest turn between kept frames times the readout (the module's
   `modality_params.readout_ms`, else 20 ms, **assumed**: no library module states one) gives the skew in pixels;
   over 2 px is advised on.

The record is at the frames' resolution in OpenCV pixel coordinates (centre at integer i), `source: pan`, `views`
the frames solved, `rms_px` the residual RMS of the inliers; `calib.unit_lens` scales it to the sensor as any other
unit calibration. **Apply** stores it on the camera as one undo step.

## Accuracy on synthetic footage with a known lens

`pan_synth.py` renders a scene all around the camera at about `scene_m` (the distance varies with direction by up
to e^±0.5, the near and far buildings of a street), painted with seeded multi-scale noise, edges, shapes and lines,
through a **known** lens: the H05R2 library fit with the focal length +1.5 %, the principal point (+15, −15) px and
k1–k4 by +3, −3, +3, −3 %. The camera follows a 1:2 Lissajous path (pan ±60°, tilt ±28°, 24 s). Supersampled 2 × 2.
Options: grey-level noise, blur, a static body in the lower image, the lens centre on a lever ahead of the pivot
(`translation_m`: the farthest it gets from where it started), a rolling shutter. Errors are against the truth;
*field* is the pixel distance between where the true and the measured lens put the same ray, over a 40 × 40 grid
of the image within 87° of the axis. Frames 480 × 384 (the H05R2's 1920 × 1536 scaled by ¼); the field error in
sensor pixels is 4 × that. One run at full size below.

| Case (480 × 384, 30–36 frames) | fx error (±1σ), px | cx error, px | cy error, px | Field max / RMS, px | Same in sensor px | Residual RMS, px | Parallax flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clean | −0.000 (±0.014) | −0.015 | −0.047 | 0.50 / 0.09 | 2.0 / 0.34 | 0.28 | no |
| Noise 4 grey levels, blur 0.6 px | −0.002 (±0.023) | −0.020 | −0.015 | 0.93 / 0.14 | 3.7 / 0.54 | 0.40 | no |
| Static body in the lower image (14 % of the image found static) | −0.009 (±0.014) | −0.023 | −0.039 | 0.30 / 0.07 | 1.2 / 0.27 | 0.27 | no |
| Lens centre moves 0.05 m, scenery 30 m | +0.265 (±0.014) | −0.023 | +0.006 | 0.71 / 0.18 | 2.9 / 0.70 | 0.28 | no |
| Lens centre moves 0.2 m, scenery 30 m | +1.061 (±0.016) | −0.080 | +0.096 | 2.58 / 0.72 | 10.3 / 2.9 | 0.30 | no |
| Lens centre moves 1 m, scenery 5 m | +27.1 (±0.05) | −0.050 | +1.288 | 110 / 21 | 438 / 85 | 0.84 | yes |
| Rolling shutter 20 ms, turning up to 21°/s | +0.154 (±0.021) | −0.009 | +0.109 | 1.17 / 0.24 | 4.7 / 0.95 | 0.37 | no |
| The library lens it starts from (for scale) | −3.3 | −3.75 | +3.75 | 46.6 / 9.3 | 187 / 37 | | |

Full size, features found at 1024 px, global shutter:

| Case (1920 × 1536, 24 frames) | fx error (±1σ), px | fy | cx | cy | Field max / RMS, px | Residual RMS, px | Solve, peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clean | +0.037 (±0.038) | +0.020 | −0.108 | +0.074 | 0.93 / 0.18 | 0.58 | 8 s, 0.5 GB |
| Noise 4 grey levels, blur 0.6 px | +0.069 (±0.039) | +0.053 | −0.098 | +0.046 | 3.2 / 0.47 | 0.61 | 9 s, 0.7 GB |

The residual is larger at full size because the features are found at 1024 px and their noise is scaled up by
1.9; the field's largest error is in the extreme corners (82–87° off axis), outside where features are taken
(2° inside the lens circle). Rendering is the slow part (about 100 s for 24 full-size frames); the solve takes
seconds.

What this shows:

- **Clean footage is well under a pixel** over the whole field: at full size 0.18 px RMS and 0.93 px at the worst
  point, against the library lens it starts from, 187 px off this unit at the worst point (37 px RMS). The largest
  errors sit in the far corners, beyond 80° off axis, where the fewest features are and k3–k4 are least pinned.
- **Noise and blur** cost little in the middle of the image (0.47 px RMS at full size) and most in the far corners
  (3.2 px at the worst point): the lens circle's rim is where noisy features pin the distortion least.
- **The car's body** is found static and left out without a mask.
- **A lens centre that moves** is the main risk, and it barely shows: a shift sideways to the view looks almost like
  a turn, and the part that does not, with scenery at one distance, looks like a change of focal length. The focal
  length comes out too long by about the shift over the scenery distance (0.2 m at 30 m: about +0.5 %), with a
  residual hardly above the noise; only near scenery or a large shift makes the parallax check fire (1 m at 5 m).
  Hence the instructions: turn about the lens (on a tripod, the lens over the pivot; by hand, turn on the spot with
  the camera against your eye or chest, not at arm's length) and aim at scenery 30 m or more away.
- **Rolling shutter** skews each frame during the turn (rows read at different times); turning at 21°/s with a
  20 ms readout adds about 1 sensor pixel RMS (4.7 px at the worst point). Turn slowly (10°/s or less).

The tests (`tests/test_r19_pan.py`) hold these: clean 480 × 384 under 0.25 px RMS and 1 px max over the field; the
static body found; parallax at 1 m / 5 m flagged; full size under 1.5 px max; perfect tracks (no images, 0.2 px
noise) under 0.2 px.

## Limits

- The lens model is Kannala–Brandt with four k's, as `cv::fisheye`; a lens beyond it leaves structured residuals.
- Pure rotation is assumed, not modelled: parallax and rolling-shutter skew are checked and reported.
- The scenery must stand still (no traffic or trees moving in wind across much of the image) and have detail (not a
  blank wall or sky).
- Frames must have the sensor's aspect: a cropped sensor mode moves the principal point.

## API (for tools built on it)

```python
from vantage.core import pan_calib as PC
col = PC.PanCollector(module, lens, PC.PanSettings(), mask=None)   # mask: True where features are ignored
col.add(frame, time_s=None) -> {'kept', 'reason', 'turn_deg', 'keyframes'}
col.status() -> {'frames_seen', 'keyframes', 'coverage_frac', 'corners', 'pan_deg', 'tilt_deg', 'static_frac',
                 'ready', 'next', 'last'}
col.coverage() -> (8, 10) counts;  col.inside_cells() -> (8, 10) bool
col.solve(progress=None, cancel=None) -> PanResult
PC.solve(frames | PanCollector | Tracks, module, lens, settings=None, mask=None, progress=None, cancel=None)
PC.frames_from(spec, every=0, max_frames=600, seconds=60.0, cancel=None)   # video, folder or stream
PC.to_doc(result, camera='', source='') -> JSON document (schema vantage.pan_calibration/1)
```
