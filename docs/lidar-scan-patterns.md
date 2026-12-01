# Lidar scan patterns

The sensor library models a lidar as even rings: every channel at its elevation, a point every azimuth step, the
same points every frame. Real units differ in three ways that change the point density on a target:

- the channels are not evenly spaced (dense around the horizon, sparse above and below) and fire staggered in
  azimuth;
- a two-prism scanner draws a **rosette** that never repeats, so the points on a target depend on how long they are
  gathered;
- a scanning-mirror or flash unit draws a **raster**: lines, not rings, sometimes interlaced over a few frames.

A lidar's scan pattern is now part of its sensor model, as data. **A model without a pattern description scans the
even rings it always did, and every figure of the existing studies is unchanged** (a test compares the sample
project's lidar coverage document byte for byte with and without the new code).

Where it is: `--lidar-patterns [OUT.json|DIR]` in batch mode (`--lidar-patterns-as MODEL_ID`), the export format
`lidar_scan_patterns`, the assistant and MCP tool `get_lidar_scan_patterns`, and a row in the Issues list when a
lidar puts too few points on the target, and the page **Analysis ▸ Lidar scan patterns**, which also attaches a
description to a lidar model or clears it (one undo step). Settings: `analysis.lidar_patterns`
([project format](project-format.md)). Result schema: `vantage.lidar_scan_patterns/1`. Lidar and radar coverage
and the lidar–camera calibration planner count a rosette or raster lidar's points with its pattern.

## Describing a pattern

In the sensor model: `params.scan_pattern`, an object. Keys by `kind`:

| Key | Kind | Meaning |
|---|---|---|
| `kind` | all | `rings`, `rosette` or `raster` |
| `integration_s` | all | the time one frame of points is gathered over (default 1/`rate_hz`) |
| `seed` | all | start phases of a rosette are drawn from it (0: both zero) |
| `generic`, `sources` | all | whether the model is a generic one; per figure `datasheet: <source>` or `assumed: <why>` |
| `az_offsets_deg` | rings | each channel's azimuth offset, lowest beam first (as many as the model has channels) |
| `fov_deg` | rosette | the full cone angle of the circular field |
| `rotor_hz` | rosette | the two prisms' rotation rates, signed |
| `deflection_deg` | rosette | the angle each prism bends the beam by (default a quarter of `fov_deg` each) |
| `phase_deg` | rosette | the prisms' start phases (default: from `seed`) |
| `points_per_s` | rosette, raster | points per second (default: the model's) |
| `lines` | raster | scan lines per frame |
| `bidirectional` | raster | zig-zag (default) or one way |
| `sine` | raster | a sinusoidal sweep along each line (a resonant mirror: dense at both ends) |
| `interlace` | raster | frames after which the lines repeat (each frame's lines fall between the last one's) |
| `duty` | raster | the share of the frame time the beam fires (flyback) |
| `flash` | raster | every point of a frame at the frame's start |

Non-uniform channel elevations are the model's own `beams` table, as before. A raster scans the model's `h_fov` and
`v_min`…`v_max`. Anything this module cannot read falls back to even rings.

Over MCP, `edit_project` attaches a description to a lidar model of the project or clears it:
`{"op": "set", "target": "sensor_model", "id": "<model id>", "props": {"scan_pattern": {…}}}` (`null` clears). The
description is checked first: only the keys above, only those of its `kind`, finite numbers, a rosette's two prism
rates given and different, one azimuth offset per channel, and it must read back as the kind it names. A built-in
library model is a real product and is refreshed from the library when a project opens, so it is left alone: the
pattern goes on a copy (`<id>_pattern`), and a sensor uses it once its `model_id` is set to that id.

## The patterns

**Rings.** Channel c at elevation e_c fires at azimuths a_j + o_c, a_j the model's azimuth grid and o_c the
channel's offset. A spinning lidar turns 360° per frame (clockwise seen from above by default), so column j of frame
k fires at (k + j/n)·T. Under a level lidar h above the ground channel c draws a circle of radius h/tan(−e_c);
neighbouring rings are h·(cot e₁ − cot e₂) apart.

**Rosette.** Two wedge prisms each bend the beam by a fixed angle δ and spin at their own rates f₁, f₂. To first
order (thin prisms, small angles) the deflections add as vectors:

    d(t) = δ₁·e^(i·(2π·f₁·t + φ₁)) + δ₂·e^(i·(2π·f₂·t + φ₂))

d is the beam's deflection from the sensor's +x axis: its length the angle off the axis, its argument the direction
around it. The beam stays inside a circle of half-angle δ₁ + δ₂; with equal prisms it passes through the centre.
When f₁/f₂ is not a ratio of small integers the pattern never closes. The angle between the two vectors is then
uniformly distributed, and the angle ρ off the axis has

    P(ρ ≤ x) = 1 − acos((x² − δ₁² − δ₂²)/(2·δ₁·δ₂))/π        |δ₁ − δ₂| ≤ x ≤ δ₁ + δ₂

spread evenly around the axis: dense at the centre and at the rim.

**Raster.** `lines` lines per frame from the top of the field to the bottom, each swept left to right (alternate
lines back, when zig-zag) linearly or as −(h_fov/2)·cos(π·s). Frame k of an interlaced pattern is shifted by
(k mod n)/n of a line spacing.

`pattern_directions(model, t0, t1)` returns the unit directions (sensor frame) and times of every point fired in
[t0, t1). It is deterministic. The only seeded quantity is a rosette's start phases
(`numpy.random.default_rng(seed)`); nothing uses unseeded randomness.

## What the study reports

For each visible lidar:

- **Points on a target** (`target_width_m` × `target_height_m`, 0.5 × 1.7 m: a pedestrian) standing on the ground
  facing the lidar at each of `ranges_m` along `bearing_deg`, for each integration time of `integration_s`: counted
  from the generated points whose rays meet the rectangle, as the median, lowest and highest over `starts` (5)
  seeded start times. `seconds_to_min_points`: the integration time after which the target holds `min_points`.
  `long_run_per_frame`: the long-run mean the coverage study counts with (below).
- **Vertical gap** between neighbouring scan lines at `gap_range_m`: the elevations of the points within a degree
  of the bearing, sorted; the median and the largest gap, in degrees and as a height at that range. For a pattern
  that does not repeat, also after one second.
- **Coverage**: the share of the field's cells (`coverage_cell_deg`, 0.2°) holding a point after each of `frames`
  frames. Cells are azimuth × elevation, or the deflection plane inside the circle for a rosette.
- **Points per frame** (`frame_points`): the generated points of one frame. The page's picture of the frame draws at
  most 60 000 of them, evenly thinned, and says so.

Nothing of the vehicle is tested in between here: Lidar and radar coverage does that.

On the sample project's data rig (one Ouster OS1-128, even rings): 261 points on the target at 10 m in one 100 ms
frame, 36 at 25 m, 5 at 50 m; neighbouring rings 0.33° apart (0.29 m at 50 m); 34 % of the field's 0.2° cells
hold a point after one frame and after ten. Evaluated as the generic 70° rosette (`--lidar-patterns-as
generic_rosette70`) the same mount covers 7 % of its field after one frame and 55 % after ten, and the largest
vertical gap at 50 m falls from 16° in one frame to 0.5° in a second.

## Counting without generating

Lidar and radar coverage places an object at tens of thousands of positions; generating points for each is too
slow. A rosette or raster lidar is therefore counted from its long-run point density (`PatternCounter`):

- raster: the share of the sweep's time over the object's azimuth span (linear: its share of `h_fov`; sinusoidal:
  acos(−2a/h_fov)/π differenced) times the share of the lines crossing its elevation span;
- rosette: the object's angular box in the deflection plane is cut into 32 rings about the axis; each ring's share
  of the points comes from P(ρ ≤ x) above (exact through the density's two singular ends), times the part of the
  ring inside the box.

The vehicle's blocking is carried over as the share of the model's own channels across the object that pass it.
The default rings are counted as before (channels across the object × its angular width / azimuth step); azimuth
offsets move columns, not their number, so they do not change that count. One object in one frame can differ from
the long-run mean: a raster's lines and a rosette's petals fall on it or beside it, which is what the points
against integration time show.

The same density serves the other places that count a lidar's points (each counts the default rings as before):

| Where | A rosette or raster lidar |
|---|---|
| Lidar and radar coverage: ground density map | per ground cell: the pattern's points per steradian towards the cell's centre (0 where the vehicle hides it) × the cell's solid angle from the lidar (area × height / range³), not the traced rings' points |
| Lidar and radar coverage: blocked share (whole frame, per sector, per heading), points per frame | each traced beam stands for the pattern's points per steradian towards it × its cell of the traced grid, not for `step / h_res` points |
| Occupancy (samples through a voxel) | the pattern's long-run points in the voxel's angular box (`PatternCounter.expected`) |
| Lidar–camera association map (research maps) | points per steradian towards the ground point × height / range³ (the solid angle of a square metre of ground there) |
| FMCW study: the scripted scene and the sun study | the pattern's own points of one integration time, thinned evenly through their firing order; a ray's neighbours are the rays of its elevation band (48 bands); the points the sun blinds are the density towards the sun × the disc's solid angle |
| Sample dataset and drive scene (simulated sweeps) | each sweep fires the pattern's points of its own time (a rosette's differ from sweep to sweep), each with its own firing time; `ring` is 0 |
| Lidar–camera calibration: simulated board captures | each capture is the pattern's points over one integration time, a frame later than the last |
| Lidar–camera calibration: the planner | a raster needs its scan lines across the board as a ring lidar needs rings (counted from the pattern); a rosette needs points, not rings; the board's edge is not bracketed between neighbouring beams (there are none) |

Still on the even grid: the ground rings drawn in plan (a rosette has none: the traced grid's rows are drawn), the
nearest ground ring and the ground blind zone of Lidar and radar coverage (where the traced beams reach the ground,
whatever the pattern puts there), and the CARLA bridge's lidar (`simrig.lidar_plan`: CARLA's own ray-cast lidar is
rings).

## Generic models

The built-in sensor library holds real products only, each with a source that was read. No network was available
to read makers' scan-pattern figures for this release, so the patterns ship as four **generic models**, which are
not products and in which **every figure is assumed** (`params.scan_pattern.sources` says so per figure):

| Id | Pattern |
|---|---|
| `generic_rings16` | 16 even rings 2° apart (±15°), 0.2° of azimuth at 10 Hz |
| `generic_rings32_dense` | 32 rings 0.4° apart around the horizon, opening out to −25° and +15°, alternate channels 1.4° of azimuth apart (an illustrative table, no product's) |
| `generic_rosette70` | two equal prisms, 70° circular field, 100,000 points/s, prisms at 120 and −77.3 Hz |
| `generic_raster120x25` | 100 zig-zag lines over 120° × 25° at 10 Hz, two interlaced frames, 600,000 points/s |

They are not in the library a project lists. `--lidar-patterns-as ID` (or the tool's `as_model`) evaluates every
lidar of the project as one of them without changing it; the tool's `library` option and the exported JSON
(`generic_models`) give each as a sensor-model document that a project's `sensor_models` can hold. To model a real
unit, enter its datasheet's figures in the same keys and mark each `datasheet: <source>`.

The library's two Livox models (`scan: nonrepetitive`) carry no pattern description: they stay the even grid of
their datasheet's points per frame, as before, and the study labels them so. Their makers do not publish the scan
parameters this module needs.

Figures a person should check before relying on a generic model: the rosette's prism rates and deflections (makers
do not state them; the values are of the order published for two-prism scanners), the raster's line count,
interlace and duty, and every range and point rate.

## Findings

One warning per lidar, in the Issues list once the study has run: the lidar puts a median of fewer than `min_points`
(8, the coverage study's pedestrian) on the target at `issue_range_m` (25 m) in one frame, with the integration time
after which it holds them. Batch exit code 3.

## Validation

Model `lidar_patterns`, three checks (`vantage/validation/checks_lidar_patterns.py`):

| Check | Reference | Tolerance |
|---|---|---|
| `lidar_patterns.rings` | each channel's elevation, its ground circle h/tan(−e), the spacing of neighbouring rings, columns one azimuth step apart from the channel's offset, 360° per frame against time, channels × columns points, the vertical gap: closed forms from the channel table | 1e-8 relative |
| `lidar_patterns.rosette_coverage` | the rosette as two rotating complex numbers sampled at the point rate and binned by hand, for three prism sets and two cell sizes, after 1 to 20 frames; the distribution of the angle off the axis against the closed form (within 0.01) | 2e-3 absolute |
| `lidar_patterns.points_on_target` | the long-run expected points against points counted from the generator, summed over 24 targets (8 s of a rosette, 1 s of a linear and of a sinusoidal raster); a ring lidar's counted points must equal the count from each beam's angles exactly | 3 % relative |

## Limits

- The two-prism model is first order: real prisms bend more off axis, so the true pattern is slightly non-circular
  and a little denser at the rim.
- A raster's flyback is a duty factor and a resonant mirror's sweep a sine; a real drive is neither exactly.
- Beam divergence, multiple returns, range-dependent drop-out and blooming are not modelled: a point is a direction.
- The target is a flat rectangle facing the lidar.
- A rosette's start phases come from the seed: a real unit starts wherever its prisms stand.
- The generic models are not products.

## Sources

- G. F. Marshall, "Risley prism scan patterns", Proc. SPIE 3787, 74–86, 1999 (two rotating wedge prisms). Cited
  from memory: check the details before quoting.
- Z. Liu, F. Zhang and X. Hong, "Low-cost retina-like robotic lidars based on incommensurable scanning", IEEE/ASME
  Trans. Mechatronics 27(1), 58–68, 2022 (non-repetitive scanning and coverage against integration time). Cited
  from memory: check the details before quoting.
- ROS REP 103 (the sensor frame).
