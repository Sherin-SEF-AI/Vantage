# Automatic calibration

**Calibrate ▸ Automatic calibration…**, `--auto-calib SPEC`, the assistant's `auto_calibrate`. Code:
`vantage/core/auto_calib.py` (no Qt), page `vantage/ui/workspaces/auto_calib_ws.py`, tests
`tests/test_r19_autocal.py`.

The tool calibrates every camera of a variant in one run. It does not add a new way to measure a lens: it chooses,
per camera, one of the methods Vantage already has, feeds it the frames worth keeping, and checks what comes back.

| Method | Measures | Built on |
|---|---|---|
| board | the lens (Kannala–Brandt fx, fy, cx, cy, k1–k4) | `core/calib.py`: `detect_board`, `calibrate`, `coach_status` |
| pan | the lens, from a camera turning at scenery 30 m or more away | `core/pan_calib.py`: `PanCollector`, `solve` ([method](pan-calibration.md)) |
| pose | the camera's mounting angles, from a drive with the body in view | `core/asbuilt.py`: the installation check |
| stitcher | the lens a 360 stitcher fitted | `core/stitcher_lens.py`: `read`, `assign`, `apply_records` |

## Sources

Per camera: the project's stream (`project.streams[tag]`: an RTSP/HTTP URL, a V4L2 device, a GStreamer pipeline, a
video file or `synthetic`), a video, a folder of frames, a recording (a ROS 2 bag, a nuScenes folder, a folder of
images per camera), a Hugin `.pto` / PTGui `.pts` project (one file for several cameras), or synthetic footage:
`synthetic:board` (a ChArUco board through a simulated unit, `calib.simulated_unit`), `synthetic:pan`
(`core/pan_synth.py`) or `synthetic:drive` (a forward drive down a textured corridor with the body in the lowest fifth
of the image). A live stream is read through `core.capture.LiveSource`, always the newest frame, never a queue, for at
most the time limit. Every frame is kept grey, downscaled to `max_side` (1280 px) at most.

A consumer 360 camera (`rules.off_link`: a USB or Wi-Fi interface) is skipped by default: its maker's stitcher
calibrates it. The user can still give it a stitcher project.

## The decision

The first `sample_frames` (8) frames are looked at:

1. **Board.** `calib.detect_board` on each (no lens model: the raw search). A board in at least a quarter of them, and
   in two at least, is a board calibration.
2. **Motion.** Between consecutive frames, downscaled to 480 px: SIFT features inside the lens circle, RootSIFT
   matches (Lowe's ratio 0.8, mutual), the matches that moved at least 0.75 px, and a RANSAC rotation on their rays
   under the library lens (`pan_calib.ransac_rotation`, 1.5° inlier threshold). Medians over the pairs of the turn
   angle and of the share of moving matches that one rotation explains; the mean absolute grey-level change.
3. **Still share.** Per pixel of the 480 px frames inside the lens circle, the largest deviation from the median over
   the samples; a pixel under 4 grey levels is still. Counted only when the view changes (mean change 1.5 grey levels
   or more).

| Evidence | Method |
|---|---|
| a stitcher file / a ROS 2 bag or nuScenes folder | stitcher / pose |
| a board in ≥ 25 % of the frames | board |
| turn ≥ 1° and one rotation explains ≥ 70 % of the moving features | pan (a still part, the body, is left out by the pan collector's static mask) |
| the view changes, no turn explains it, ≥ 3 % of the image still | pose (the vehicle drives with its body in view) |
| the view hardly changes, or moves without a still body | none: the reason is shown |

The thresholds are heuristics, chosen on the synthetic footage (a pan: 100 % of the moving features fit one
rotation; a drive: about 45 %) and stated in the code (`ROTATION_SHARE`). The user can set the method per camera.

## Collection

A board view is kept when its mean grey level lies in 25–235, its sharpness (variance of the Laplacian) is at least
40 % of the median of the last 15 frames, the board is found, and it is a new pose: its corners reach a cell of the
10 × 8 coverage grid no kept view reached, or the board's centre moved more than 6 % of the image diagonal or its size
changed by more than a third from every kept view. At most `max_views` (30) are kept. Enough: the calibration coach
(`calib.coach_status`: the Fisher information of the views' corners through the Kannala–Brandt model, the board's
pose marginalised) pins every ray within 0.1° and at least 8 views are kept. The next step shown is the first image
region with no corner ("tilt down: the bottom-left corner of the image is empty"), else more tilt.

A pan goes through `PanCollector` (its own gates: exposure, blur, features, a turn of 5° since the last kept frame).
Enough: its `ready` (8 keyframes, 60 % coverage, 3 corners, 20° pan and 10° tilt) and, with the held-out check on,
10 keyframes. A pan keeps features only, no frames.

Collection also stops at the time limit (live sources, 60 s), at the end of the source, or when the user stops it;
then what was kept is solved. A live stream that drops after delivering frames (a GMSL link, a network camera) is
opened again, up to three times while the time limit allows; one that never delivers ends the camera's collection at
once with the reason. `workers` (2) cameras run at once on worker threads; the page's run is one job of the
window's job manager and Cancel stops all of it.

## Held-out check

When 10 or more views (or keyframes) are kept, every fifth (the 3rd, 8th, 13th …) is left out of the solve.

- **Board.** For each held-out view the board's pose is fitted with the result's K and D (`cv2.fisheye.undistortPoints`,
  `solvePnP`, `solvePnPRefineLM`), and its corners reprojected: RMS and max px. The same with the library lens's K and D
  at the views' size, for comparison.
- **Pan.** Each held-out keyframe is matched to its kept neighbours (RootSIFT, ratio test); a RANSAC rotation under
  the result picks the matches; then for the result and for the library lens each, the best rotation (Kabsch) of
  those matches' rays and the reprojection error of the rotated rays: RMS and max px.

The held-out error is not the solve's own residual: it tests the lens on data the solve did not see. It does not see
an error both share (a board that is not flat, a lens centre that moves while panning).

## Gates

| Gate | Limit (default) |
|---|---|
| focal length against the datasheet lens's (`resolve(full frame, nominal lens).f_px`) | ±5 % |
| principal point from the full frame's centre | 5 % of the width and of the height |
| Kannala–Brandt curve rising over the lens's field (`lens.monotonic`) | to the library lens's max θ |
| the record fits the camera (`calib.fatal_problems`, sensor modes) | none |
| RMS of the solve (board, pan) | 1 px at the frames' resolution |
| held-out RMS | max(1 px, 3 × the RMS) |

A result failing any gate is "needs attention" with the reasons and is never applied. The figures also give the
difference from the library lens and from the camera's current calibration (`calib.model_difference` over the image),
and for a pan the standard errors and what it pins (`pan_calib` observability).

## Crop modes

Frames of w × h are calibrated against the module of the mode they show (`module_for_frames`): the camera's mode, its
full frame (`sensor_modes.full_module`), or another mode of its module with that aspect (`sensor_modes.apply`).
Frames that fit none are refused with a plain message. Records are stored on the full frame
(`sensor_modes.record_on_full_frame`), so they serve the camera in any mode; the files for the pipeline are written in
the camera's own image (`sensor_modes.record_in_image`).

## Records, apply, exports

Each record: the `calib.make_record` keys at the full frame, `source` naming the method and the source
(`auto calibration: board lens calibration · F.mp4`), `unit_id` (the user's, else the camera label's QR read from a
frame by `camera_labels.read_label` when its tag is the camera's, else the calibration's, else the label's default),
`date`. No new saved field: the project keeps what `Camera.calib` already holds.

Apply stores every accepted record as one undo step (`store.edit(['variant'], …)`); a pose correction from the
installation check only for the cameras the user ticks (applied as `asbuilt.asbuilt_variant` applies it, mirror links
cut).

Exports: `auto_calibration.json` (schema `vantage.auto_calibration/1`), `auto_calibration.pdf` (Qt), per accepted
camera `TAG_opencv.yaml` (`calib.to_opencv_yaml`) and `TAG_camera_info.yaml` (ROS `sensor_msgs/CameraInfo`,
`equidistant`, R = I, P = [K | 0]), and `kalibr_camchain.yaml` (pinhole-equi intrinsics only, no `T_cn_cnm1`).

## From a phone: the calibration coach

Calibration happens beside the car, not at the desk. `vantage --coach-server PROJECT.vantage --host 0.0.0.0` runs a
small server on the machine the cameras are wired to (the Jetson) and prints a QR code; the phone or tablet that scans
it opens the coach, a web app in Vantage's look that installs to the home screen (`vantage/coach/`).

- **Coach:** per camera the live view (the board corners found drawn in the camera's colour) with the coverage the
  coach wants over it (cells reached in blue, cells still empty outlined in amber), what to do next in large type
  ("Show the board in the top-left corner of the image"), and the figures: views kept, coverage, corners, how far the
  lens is pinned (a board) or the pan and tilt so far (a pan). Each kept view flashes the frame green and buzzes the
  phone, for whoever holds the board. Pick the source (the project's stream, a video in `--sources DIR`, synthetic
  footage to try it out) and the method (auto, board, pan, skip); *Show the camera* gives the view before a run, to
  aim it. *Start*, *Enough: solve now* (stop collecting, what was kept is solved) and *Cancel*.
- **Results:** per camera the method, RMS, held-out error, focal length against the datasheet and every gate with its
  text, as the desktop page shows them. *Apply* stores the accepted results on their cameras as one undo step, saved to
  the project file at once (the file is backed up as `NAME.vantage.bak` the first time); *Undo* takes it back;
  *Download files* gives the JSON, OpenCV and ROS camera_info YAML and the Kalibr camchain as a zip.
- **Stitched** (on the Results pane, when at least two cameras have a live stream in the project): the streams
  stitched into one view, to check beside the car that the seams line up after applying: the 360 panorama, the top
  bowl view, the four corner bowl views or the bird's-eye view (`/api/stitch/VIEW.mjpg`, `vantage/coach/stitched.py`,
  with the tables of `core.stitch_views`). Ground lines, kerbs and parked cars should run straight across a seam; a
  step near the car is a pose or a lens to look at again. The server reads the streams' 640 px previews (never the
  full frames), stitches at most 5 frames a second at most 1280 px wide and builds a view's tables once per design
  (again after *Apply* or *Undo*). One view at a time: the one asked for last. A stream that drops or stalls is greyed
  in the view and named under it. It stops when no phone has watched it for 12 s, when a calibration starts (refused
  while one runs: both would open the same cameras) and when a camera's *Show the camera* preview starts (and stops
  that preview when it is asked for itself). The view's size and surface are the project's saved views
  (`analysis.stitch_views`) narrowed to the phone's.
- **Board:** the ChArUco board drawn on the tablet's own screen, every square a whole number of its pixels, with the
  square size from the screen's diagonal (or the length of N squares measured with a ruler), the distances to hold
  the camera at, and a warning when the screen is small for the lens (`core.screen_board`). *Use for calibration*
  sets the run's board to it; *Show full screen* fills the screen with it and keeps the screen on.
- **Settings:** the board and the automatic calibration's settings and gates, clamped as the desktop page clamps them.

The cameras never leave the machine they are wired to: the server reads their frames (`auto_calib.Session`, its
`on_frame` preview hook) and sends the phone JPEG previews (MJPEG) and the state (server-sent events). Nothing commands
the cameras or other hardware. Pairing: a random token in the QR code's address sets a cookie (HttpOnly,
SameSite=Strict, 30 days); every `/api/` request needs it. The request log never shows the token (`/pair?t=***`).
Without the QR code at hand, paste the printed address into the pairing screen: it checks the link with the coach
first, and says so when it is an old one or another coach's. Each start makes a new token, so a restarted coach unpairs
the phone; `--token-file PATH` keeps one token in a file instead (made on the first start, readable only by you; delete
it for a new token). A project open in a Vantage window is refused (the coach writes the file). The pose (installation check) and stitcher methods stay on the desktop page.

Plain HTTP works for the coach, but a phone installs the page as an app, keeps it offline and keeps the screen on only
over HTTPS: `--cert FULLCHAIN.pem --key PRIVKEY.pem` with a certificate the phone trusts (for example from mkcert,
with its root installed on the phone once). Without TLS the token and the views travel in the clear: keep the server on
the car's own network.

**Over Tailscale** (`--tailscale`): the phone reaches the coach from anywhere on your tailnet, and nothing else
does. With the tailnet's HTTPS certificates turned on (admin console, DNS page), the coach runs `tailscale serve` as a
child process: `https://MACHINE.TAILNET.ts.net:8443` with a real certificate, so the phone installs the page as an app,
while the coach itself listens on 127.0.0.1 only; it stops with the coach and leaves nothing in Tailscale's saved
configuration. As a user (not root) Tailscale needs `sudo tailscale set --operator=$USER` once. Without certificates
(or `--tailscale ip`) it listens on the machine's tailnet address over plain HTTP, which WireGuard still encrypts.

## Synthetic results (tests/test_r19_autocal.py)

Two cameras at once at 640 × 512, a ChArUco board for F and a pan for R, through simulated units: both stop at
"enough" (the board at about 17 views, the pan at 10 keyframes), focal length within 0.5 % and the principal point
within 6 px of the truth, RMS about 0.25–0.3 px, held-out about 0.24 px against the library lens's 0.55 px. A lens
10 % longer than the datasheet's fails the focal-length gate and is not applied.

## Assumed or untested

- Live streams from real cameras (the Jetson's are down): the stream path is exercised with the synthetic source only.
  The coach's stitched view is tested with a stand-in for the streams (tests/test_r20_s2_coach.py); its cost on the
  Orin is not measured (about 12 ms a stitch on the development laptop for the bird's-eye view, 15 ms for a panorama).
- The decision thresholds are heuristics from synthetic footage; real footage may need them adjusted.
- The installation check needs a recording and a vehicle body; the tool runs it as the As-built page does and is
  tested here only for the decision and the pose apply.
- From the command line the board is ChArUco 10 × 7 squares of 40 mm unless `--board` and `--square` are given (not
  their defaults); the page has its own board field. The page's sources and methods are not saved with the project.
