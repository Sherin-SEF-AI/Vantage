# Motion and shutter

The coverage analysis and the [effective-resolution study](effective-resolution.md) describe a camera that stands
still and reads all its rows at one instant. On the road neither holds:

- while the shutter is open the image moves, and the smear costs resolution (**motion blur**);
- a rolling shutter reads its rows one after another, so a moving scene is sheared and each row belongs to a slightly
  different instant (**rolling shutter**).

The motion-and-shutter study puts numbers on both, per camera and per ground cell of the region of interest, and
answers the question users actually ask: **the longest exposure, and the top speed, at which each camera still meets
the project's minimum pixel density.** No figure of the coverage analysis or of the effective-resolution study
changes.

Where it is: `--motion [OUT.json|DIR]` in batch mode (`--motion-speed`, `--motion-yaw-rate`, `--motion-exposure`,
`--motion-readout`), the export format `motion_and_shutter`, the assistant and MCP tool `get_motion_and_shutter`, and
up to two rows in the Issues list once it has run, and the page **Analysis ▸ Motion and shutter**, which raises no
finding until you set or confirm the speed and the exposure (until then they are defaults nobody chose). Settings: `analysis.motion`
([project format](project-format.md)). Result schema: `vantage.motion_and_shutter/1`.

## What it reports

Per ground cell and camera that sees it:

| Figure | Meaning |
|---|---|
| `blur` | the smear of the ground point during the exposure, pixels, and its direction in the image (`dir`, degrees from +u towards +v) |
| `blur_target` | the same for a point `target_height_m` up on a target that crosses the line of sight at `target_speed_kmh` |
| `still` | the MTF-limited density facing the camera with nothing moving: the effective-resolution study's `effective`, px/cm |
| `density` | the motion-limited density: `still` times the share the smear leaves, along the smear |
| `density_target` | the same on the crossing target |
| `skew` | rolling shutter: the shear of an upright object `object_height_m` tall standing on the cell, pixels |
| `row_dt_ms` | rolling shutter: when the cell's image row is read, after the frame's timestamp |
| `ground_err_cm` | rolling shutter: how far the ground point is from where the frame's timestamp puts it |

Per camera: the inputs with where each comes from; the blur over its part of the ROI (median, 90th percentile,
largest); `max_exposure_ms` and `top_speed_kmh`; the row times (`line_time_us`, first and last row); the worst skew
with its place; and the lidar projection error (`lidar_projection`).

Over the ROI: the share that reaches the minimum density (`analysis.min_density`) standing still, at the set speed on
the ground, and on the crossing target, and the share that passes standing still but not at speed.

On the sample project (six fisheye surround cameras, 2 m ROI, 3 px/cm): 92 % of the ROI passes standing still. At
the default 50 km/h and 2 ms the ground under a parking camera streams past at a median 12.5 px per exposure and none
of it still passes; the tightest camera (`ML`) keeps 90 % of its ground up to 0.12 ms at that speed, or up to
3 km/h at 2 ms. At 10 km/h and 0.5 ms, 88 % still passes. The rolling shutter (20 ms readout, assumed) puts an
uncompensated lidar point at 30 m up to 7 px (14 cm) off at 50 km/h.

## The image velocity

A point **P** (vehicle frame) that stands still in the world moves, relative to a vehicle that drives at V along +x
and turns at the yaw rate ω about the rear-axle centre, at

    Ṗ = −V·x̂ − ω·ẑ × P = (−V + ω·P_y, −ω·P_x, 0)

The rear-axle centre is the frame's origin and the point a car without side slip turns about, so a camera away from
it gets its lever arm for free. The image velocity is the projection's Jacobian J = ∂(u, v)/∂(X, Y, Z)
(`Intrinsics.jacobian`, the same one the effective-resolution study uses) through the camera's frame:

    (u̇, v̇) = J · R_cam · Ṗ        px/s

Nothing is linearised about the image centre, so the figure is right at a fisheye's edge. For a pinhole camera it is
the classical motion field: with camera coordinates (Xc, Yc, Zc) and f in pixels,

    u̇ = f·(Ẋc·Zc − Xc·Żc)/Zc²        v̇ = f·(Ẏc·Zc − Yc·Żc)/Zc²

For a forward camera at height h pitched down by p driving straight this reduces to u̇ = −f·V·y·cos p/Zc² and
v̇ = f·V·(h − z)/Zc² (the image speed falls with the square of the depth); for a level camera on the turning axis the
yaw part is u̇ = ω·(f + u²/f), v̇ = ω·u·v/f, which does not depend on the depth. The validation checks compare with
both.

A crossing target adds its own speed across the line of sight, horizontally, in the sense that makes the image move
faster. Vibration is an RMS angular rate ω_v of the camera across its optical axis: a camera turning at ω about an
axis moves a point at −ω × **X** in its own frame, and with the rate shared evenly between the optical frame's x and
y axes the RMS image speed is ω_v·√((|J·(x̂ × X)|² + |J·(ŷ × X)|²)/2). It is added to the ego motion's in quadrature.

## From blur to resolution

The blur length is s = |image velocity| × exposure time. A straight, even smear of length s has the transfer
function of a box, |sinc(ν·s)| (`resolution.mtf_motion`). The study multiplies it into the system MTF of the
effective-resolution study (`resolution.optics_of`: diffraction, pixel aperture, defocus, a datasheet lens figure
where the library holds one) and finds the spatial frequency where the product falls to that study's criterion (MTF50
by default). Against Nyquist, capped at 1, that is the share of the pixel density the camera still resolves; the
share relative to the still camera is what the smear leaves:

    density = still × ν(s)/ν(0)        (both frequencies capped at Nyquist)

It is tabulated per optics over 44 blur lengths from 0.02 to 400 px (and over distance where the lens has a defocus
term) and interpolated in log(share) against log(s). For a long smear every other term is 1 where the product
crosses, and the table tends to the box alone: MTF50 at 0.6034/s cycles per pixel, 1.21/s of Nyquist. The loss is
along the smear; across it the still figure holds.

## Longest exposure and top speed

For each camera the study takes the ROI cells where it is the analysis's best camera and passes the minimum density
when still. Each of those cells stands a largest smear (the table read backwards). Since the image velocity is
linear in the speed and the yaw rate:

- `max_exposure_ms`: the exposure at which `keep_pct` (90 %) of those cells still pass, at the set speed;
- `top_speed_kmh`: the speed at which `keep_pct` of them still pass, at the set exposure (bisected, the yaw rate,
  vibration and target speed kept; 0 when those alone already cost more, 300 when nothing below 300 km/h does).

A cell that only just passes when still fails at any blur at all, which is why the answer is a share and not the
worst cell.

## Rolling shutter

A rolling-shutter sensor with H rows and readout time T reads row r at

    t(r) = (r − r_ref)·T/H        after the frame's timestamp

with r_ref the middle row (`timestamp: middle`, the default: a frame stamped at mid-exposure of its middle row) or
the first (`start`). T/H is the line time.

**Skew.** An upright object covers Δr rows; while the rows roll past it its image moves along the rows at v̇, so the
readout meets its two ends Δr/(1 − v̇·T/H) rows apart, Δt = that × T/H (never more than T). The image moves by
(u̇, v̇)·Δt between the two instants: the part across the object's own image direction is the shear (`skew_px`), the
part along it stretches or squeezes the object (`stretch_px`). For a fronto-parallel pole of height H_o at depth Z
seen by a level pinhole camera moving sideways at V this is f²·V·H_o·(T/H)/Z². An object the image cuts off is taken
as far up as the image holds it, and the worst case is quoted for objects at least 1 m from the lens.

**Ground position.** A ground point imaged in row r is where the frame's timestamp says it is only to within
|Ṗ|·|t(r)|.

**Lidar projection.** A lidar point at range R that is projected into the frame as if every row were taken at the
timestamp lands |image velocity at that point|·|t(r)| pixels off, and that far across the line of sight in
centimetres. The study reports the worst over the image for a static scene at `fusion_range_m` (30 m). This is the
figure to compare with the pixel tolerance of a camera–lidar fusion that does not compensate for the row time.

## What is a datasheet value and what is assumed

Each camera's row says where every input comes from (`inputs`):

| Input | Source |
|---|---|
| shutter type | the module's (datasheet). A module that states none is taken as rolling, the worse case: **assumed** |
| readout time | **no library module states one.** In order: this study's `readout_ms`; the module's own `modality_params.readout_ms` (a figure you enter from your sensor's data sheet); the Sync and timing study's readout setting (20 ms unless changed): **assumed**. Never longer than the frame period. A global shutter has none |
| exposure time | this study's `exposure_ms`; else the Sync and timing study's exposure setting (2 ms unless changed), one figure for every camera: **assumed**; or, with `exposure_scene` (`low_sun`, `tunnel`, `night`), the exposure the metering study settles on per camera in that scene (takes several seconds) |
| vibration | none by default; `vibration_deg_s`; or, with `vibration_from_study`, each camera's RMS rate across its optical axis from the Thermal and vibration study (road vibration at that study's speed) |
| optics | the effective-resolution study's: aperture (datasheet or f/2.0 assumed), wavelength (assumed from the band), fill factor (assumed 1), focus distance (derived from the lens's focus range) |
| frame rate | the module's (datasheet) |

Assumed constants: a blur table from 0.02 to 400 px; `keep_pct` 90 %; the skew limit 2 px; a 1.7 m object; a 30 m
lidar point; a target 0.5 m up crossing at 5 km/h (walking pace).

## Findings

Two warnings, in the Issues list once the study has run for the design:

- **`motion_density`**: at least `issue_min_pct` (1 %) of the ROI reaches the minimum density standing still and
  loses it at the set speed. Names the worst point, the tightest camera, its longest exposure and its top speed.
  Batch exit code 3.
- **`rolling_skew`**: a camera's rolling shutter shears the upright object by more than `skew_limit_px` (2 px).
  Names the worst camera, the time between the object's two ends and the lidar projection error.

## Validation

Model `motion`, five checks (`vantage/validation/checks_motion.py`), each against a reference worked out in the
check:

| Check | Reference | Tolerance |
|---|---|---|
| `motion.flow_translation` | the pinhole motion field from camera axes written out by hand, any yaw, pitch and speed; the forward camera's closed form | 1e-9 relative |
| `motion.flow_yaw` | the rotational field ω·(f + u²/f), ω·u·v/f on the turning axis and its independence of depth; the pinhole field with the lever arm for cameras anywhere on the car | 1e-9 relative |
| `motion.flow_fisheye` | central differences of the fisheye projection of points as the vehicle drives and turns past them, for every camera of the sample; the vibration term the same way | 1e-6 relative |
| `motion.blur_mtf` | the still MTF times a box's Fourier integral by quadrature, the crossing found by bisection; the smear-only limit; the table's inverse | 5e-3 relative |
| `motion.rolling_skew` | a simulation of which row is read when (a fixed point, iterated), fronto-parallel targets; the closed form f²·V·H_o·τ/Z². Oblique, pitched and turning cases must agree within 5 % | 1e-6 relative |

## Limits

- The blur is a straight smear at the mid-exposure image velocity: true while the exposure is short against the turn
  and the vibration period. Vibration is added as if it were such a smear of its RMS length.
- The motion-limited density is the one along the smear. No measured lens MTF is in the library, so the still figure
  is itself an upper bound.
- The vehicle moves on a flat plane and turns about the rear-axle centre: no roll, pitch or side slip.
- Rows are taken as read top to bottom at an even rate. A sensor mounted upside down shears the other way; a mode
  that crops or bins reads faster. **The readout time is an assumed setting until you enter your sensor's.**
- A crossing target moves at right angles to the line of sight; the rolling-shutter skew is that of an object
  standing still.
- The lidar projection error takes the lidar point as measured at the frame's timestamp. A spinning lidar's own
  sweep across the image adds to it (the Sync and timing study gives the sweep time), and vibration is not in it.
- Visibility is the ground cell's: the body may hide the point at the target's height where it does not hide the
  ground.

## Sources

- H. C. Longuet-Higgins and K. Prazdny, "The interpretation of a moving retinal image", Proc. R. Soc. Lond. B 208,
  385–397, 1980 (the motion field).
- G. D. Boreman, Modulation Transfer Function in Optical and Electro-Optical Systems, SPIE Press, 2001 (the transfer
  function of linear motion).
- C.-K. Liang, L.-W. Chang and H. H. Chen, "Analysis and compensation of rolling shutter effect", IEEE Trans. Image
  Processing 17(8), 1323–1330, 2008.
- ISO 8855:2011 (the vehicle frame).
