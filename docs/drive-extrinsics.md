# Camera extrinsics from a drive (no board)

`--drive-extrinsics RECORDING` measures every camera's position and angles on the vehicle from a short drive: x, y,
z, yaw, pitch and roll in the vehicle frame (ISO 8855: x forward, y left, z up, metres; origin at the rear-axle centre
on the ground). No board and no lidar are needed. Code: `vantage/core/drive_extrinsics.py` (the solve),
`vantage/core/drive_synth.py` (a synthetic drive with a known answer, the test bench). Tests:
`tests/test_drive_extrinsics.py`.

Calibrate the lenses first. The [lens calibration from a pan](pan-calibration.md) needs no board either. The drive
then gives what a lens calibration cannot: where each camera sits and where it points.

## The drive

- **Where:** a flat car park (a slope of more than about 1.5 % tilts the result: the result says so). It should have
  texture: asphalt grain, markings, and parked cars, posts or buildings 3 to 40 m away.
- **How:** a figure of eight at walking to cycling pace (10–15 km/h), turning at least a quarter circle each way, with
  a straight stretch of 10 m or more. Two or three minutes is enough.
- **Light and traffic:** daylight, and a scene that stands still. Moving cars are rejected as wrong matches, but a
  drive in heavy traffic loses most of its tracks.
- **Recording:** every camera, synchronised (the GMSL trigger), as a ROS 2 bag, a nuScenes folder or a folder of
  images per camera named by tag. Add GNSS fixes or wheel odometry if the rig has them.

## What gives each figure

All of these are one least-squares problem: the vehicle's pose at each kept frame (about 160), each camera's six
extrinsic parameters, every tracked scene point and, with GNSS, the antenna's lever arm. It is solved by
Levenberg–Marquardt on the reduced camera system: the points are eliminated in every step with a Schur complement,
and the frame system (about 6 K + 6 C unknowns) is solved dense. Observation residuals are pixel-equivalent angles
with a Cauchy loss.

| Figure | Held by |
|---|---|
| the cameras' poses relative to each other, the vehicle's motion | the same static scene seen from many places by every camera (structure from motion over the whole rig) |
| yaw | the rear axle does not slide sideways: the direction of travel at the rear axle is the vehicle's x axis |
| x | in turns, the rear axle is the one point whose motion stays along the heading |
| z, pitch, roll | the road points (a plane fitted by RANSAC to the lowest dense layer) and the vehicle standing level on it; the body's lean in turns is one more unknown (degrees of roll per m/s² sideways, from the frames' times), so a drive that turns more one way than the other does not tilt every camera's roll |
| scale | GNSS fixes (the antenna's lever arm is solved too), wheel odometry, or one measured length (between two lenses, or a lens's height above the floor) |
| **y** | **not measurable**: any point of the rear axle moves along the heading, so a drive cannot tell where the vehicle's centre line runs. The cameras' mean y is held at the plan's. The result says so |

A weak pull towards the plan (0.3 m, 10°) keeps a figure the drive does not hold at the plan, with that error
stated. Without turns, for example, x stays where the plan put it and its standard error reads decimetres. Where the
drive holds a figure, the pull is negligible: a few thousandths of its weight.

**x needs turns.** Only in a turn does the rear axle stand out as the one point that moves along the heading. A
drive that turns less than 90° in all gives x as the plan's, with the plan's error (± 300 mm), and says so. Without
turns, the solve's own standard error for x rests on the assumptions (the body level, the road flat) rather than on
the drive. On a straight run it read 11 mm, while x was 73 mm off once the plan's pull was taken away.

The standard errors come from the reduced system's inverse at the solution, scaled by the residuals' own spread.
The inverse is taken on the system scaled to a unit diagonal, with points that hold nothing left out, so the
figures do not depend on the numerics: two numpy versions gave the same errors to 0.1 mm, where a plain inverse
gave them a factor of two apart.
With `split_check`, the drive is solved again on its alternate frames, each set on its own, and the largest change
of each camera's position and angles is reported beside them. It uses alternate frames, not the first and the
second half: a figure of eight's halves turn opposite ways, so the body leans opposite ways in them, and the halves
would disagree by the lean rather than by the noise.

## Accuracy on the synthetic drive

**The test.** A figure of eight of 8 m radius with 12 m straights, 125 kept frames, 200 features per image, 0.6 px
noise, 2 % wrong matches. The rig is the MG Windsor EV's roof rig (four STURDeCAM31 + H05R2 cameras, two + H03R2),
built up to 30 mm and 1.5° off the plan. The solve starts from the plan.

**The results:**
- **Every position:** within 1.1 mm in x and z, about the cameras' mean in y.
- **Every angle:** within 0.013°.
- **The GNSS antenna's lever arm:** within 7 mm.
- **Every scale source agrees:** GNSS, odometry, one length or one height.
- **The stated standard errors:** 8 mm in x, 1 to 2 mm in y and z, 0.02 to 0.06°.
- **Time:** about a minute on a laptop.

**From rendered images.** The images are 480 px wide, of textured road, parked cars, posts and building walls,
with the body in view. A rig built up to 28 mm and 1.5° off its plan was solved over 84 frames with the images
alone: features, matches, starting poses by visual odometry, and one measured length for the scale.
- **The scene:** 26,490 points tracked, 4,032 of them on the road, 0.56 px RMS.
- **Every camera:** within 3.1 mm and 0.045°.
- **The alternate-frame halves:** they agree within 7.4 mm and 0.072°.
- **The body's lean:** found at 0.30° per m/s², as drawn.
- **Time:** about 4 minutes on a laptop, after 3 minutes of rendering.

## Limits

- **The ground must be flat.** The road points are one plane.
- **The body is taken as rigid**, at its attitude standing still. Its lean in turns is modelled as proportional to
  the sideways acceleration. Pitch under braking and acceleration is taken to average out over the drive.
- **The scene must be static.**
- **The lens model is taken as known.** Calibrate the lenses first: an error in the lens bends every ray, and the
  solve cannot tell it from a pose.
- **y is the plan's.**
- **Only tested on synthetic drives so far.** The first real drive is the real test. Check it against a tape
  measure between two lenses, and against the as-built check.
