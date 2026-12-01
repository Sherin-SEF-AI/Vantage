# 360 video stitch

The coverage analysis and the stitched-objects study look at the stitched **bird's-eye** view: the ground round the
car. A rig that records a **360 video** stitches the same kind of wide cameras into an equirectangular panorama
(azimuth across, elevation up and down) and needs other figures: which directions are covered, how finely against the
panorama's pixels, and what the seams between cameras do to near objects. This study works them out from each
camera's lens model (its own unit calibration when it has one) and its pose, with the body, the rig parts and the
housings blocking, or without them. It changes no other figure.

Where it is: the page **Analysis ▸ 360 video stitch**, `--stitch360 [OUT.json|DIR]` in batch mode
(`--stitch360-width PX`, `--stitch360-cameras TAG[,TAG…]`, `--stitch360-stitch-m M`), the export format `stitch360`,
the assistant and MCP tool `get_stitch360`, and rows in the Issues list once it has run. Result schema:
`vantage.stitch360/1`. Settings: `analysis.stitch360` ([project format](project-format.md)).

Frame: the vehicle's (ISO 8855: x forward, y left, z up, origin at the rear-axle centre on the ground). Azimuth is
measured from x towards y (left positive), elevation up positive. In the maps the car's left is on the left, forward
in the middle and the rear at both edges.

## Which cameras

By default the cameras of one module and lens whose optical axes spread round the car (no gap of more than 180°
between two neighbours' azimuths), the largest such group; without one, every visible camera. On a roof rig with four
wide cameras, two narrow ones and a 360 camera on a mast this picks the four wide cameras. The page's boxes, the
setting `cameras` and `--stitch360-cameras` pick others. The panorama centre is their centroid unless set.

## What it reports, and how

**Per camera.** The half field of view across (the image's left edge on the centre row), up (the top edge on the
centre column) and to the corner, from the lens model's inverse at those pixels. The angular sampling in px/deg at
chosen angles θ off the axis:

| Figure | Formula | Meaning |
|---|---|---|
| radial | (dr/dθ) / pixel pitch · π/180 | along a line through the image centre |
| tangential | r(θ) / sin θ / pixel pitch · π/180 | round the image centre |

with r(θ) the lens model's image height. An equirectangular panorama W pixels wide samples W/360 px per degree along
the horizon and up and down; where the smaller of the camera's two figures is under that the camera **under-samples**
the panorama and the stitcher only interpolates. The study gives the off-axis spans where that happens and, from the
best camera's sampling round the horizon (median), the panorama width that matches the cameras.

**Round the horizon** (elevation 0, every 0.05° of azimuth): which cameras see each azimuth, free and with blocking;
each camera's share; the degrees seen by two or more; **gaps** (azimuths no camera sees: an Issue). Seams: the cameras
are put in order of their axes' azimuths, and each seam sits in the middle of the overlap of two neighbours (with no
overlap, in the middle of the gap between them).

**Up and down** (every 0.05° of elevation, every 0.5° of azimuth): per azimuth the top (sky) and bottom (road) limit
of what any camera sees, the lowest sky limit and the highest road limit with their azimuths, and each camera's span
at its own centre column. A sky limit under `sky_min_deg` (30°) is an Issue.

**The sphere:** the share of all directions seen by one camera or more and by two or more, counted over an equal-area
Fibonacci (golden-angle) set of `sphere_samples` directions.

These three are **directions at infinity**: a direction counts as seen by a camera when it falls inside its image
(the lens model's projection), and, with blocking, when the camera's occlusion cube map (body, rig parts, housings)
has nothing nearer than 200 m along it. The cameras' offsets from each other enter only through the seams.

**The seams.** Two cameras a baseline B apart see a point at distance d in directions that differ by about

    error = B⊥ · |1/d − 1/D|   radians

where B⊥ is the part of the baseline across the line of sight at the seam and D the distance the stitcher sets its
seams for (D = ∞, the usual far setting: 1/D = 0). In pixels of the panorama: error in degrees × W/360. It is under
one pixel beyond d = B⊥ / a₁ for D = ∞ (a₁ one pixel in radians), and between 1/(1/D + a₁/B⊥) and 1/(1/D − a₁/B⊥) for
a nearer D. For cameras that look outwards, a point nearer than D falls into the gap between the two images at the
join (a slice B⊥ · (1 − d/D) wide at the point is **lost**); a point beyond D appears in both (**doubled**). With D = ∞
the lost slice is B⊥ wide at every distance: an object narrower than B⊥ standing exactly on the seam can drop out of
the panorama whatever its distance. Setting the seams nearer fixes the join round D and doubles what lies beyond.

For a **standing object** (`object_height_m` × `object_width_m`, a person by default) at the seam's azimuth from the
panorama centre, the study finds the nearest distance from which each of the two cameras sees it whole when it stands
on that camera's side of the seam (its edge on the seam line; 9 × 5 samples over it, each inside the image and, with
blocking, not hidden), and the nearer of the two: closer than that the panorama can only show it cut. In the sector
between the two cameras' axes, on a 5 cm plan grid out to 10 m from the centre and outside the body's footprint, it
also gives the ground where an upright pole of the object's height is seen whole by no camera (`cut`, area and how far
it reaches) and where no camera sees any part of it (the blind wedge, `lost`).

**The maps:** a 720 × 360 equirectangular image (0.5° per pixel) of how many cameras see each direction (red none,
amber one, green two or more, darker where the car hides a direction a camera would otherwise see) with the seams as
white lines, and one of the best camera's px/deg (viridis up to 1.5 × the panorama's, hatched under it).

## Checked against a hand calculation

The tests reproduce a calculation made by hand with Vantage's lens model for four e-con STURDeCAM31 cameras with the
H05R2 lens (2.62 mm, 128.7° × 98.7°, 170.1° diagonal on the data sheet; Kannala–Brandt fitted to those fields of view,
no distortion table being published) on a roof frame at 1.58 m: F (1.70, +0.045; yaw 0, pitch 3.6), ML (1.00, +0.56;
yaw 90, pitch 13.4), R (0.30, −0.045; yaw −179.2, pitch −5.0, roll 5.4), MR (1.00, −0.56; yaw −90, pitch 12.6).

| Figure | Hand calculation | Study |
|---|---|---|
| half field of view across / up / corner | 64.46 / 49.57 / 85.07° | the same |
| px/deg radial and tangential at 0 / 45 / 60° | 15.24 / 15.59 / 11.97 and 15.24 / 17.23 / 18.35 | the same |
| horizon seen by two cameras | 155.8° | 155.8° |
| each camera's horizon | 128.5–129.7° | 128.6–129.7° |
| span at the centre column | F +45.9/−53.2, ML +36.1/−63.0, R +54.7/−44.8, MR +36.9/−62.2 | within 0.1° |
| lowest sky limit, highest road limit | +36.1° at +81°, −44.7° at −178° | the same |
| sphere seen, by two or more (no body) | 77.9 %, 39.8 % | the same |
| the same with the Tigor body, a 360 camera mast and the housings | 71.2 %, 27.2 % | the same |
| join error at 5/10/20/50 m (16 px/deg, seams far) | F–ML 158/79/39/16, ML–R 169/85/42/17 px | within 1 px |
| under 1 px from | 788 m (F–ML, R–MR), 846 m (ML–R, MR–F) | within 0.2 % |

The hand calculation put the seams at ±45° and ±135°; the study puts each in the middle of its overlap (45.1°,
135.3°, −134.2°, −45.1° here), which moves B⊥ by under 0.2 %.

With this lens the radial sampling is under 16 px/deg (5760 px wide) from the axis out to about 80°: a 5760 px
panorama is a little wider than the cameras resolve (about 5590 px matches them). Past about 77° the fitted lens curve
rises steeply; with no distortion table for the lens that corner is the model's, not a measurement.

## Stitching the panorama live

The study works out what the cameras give a panorama; `core/stitch_views.py` stitches it, live, from the same
settings. The panorama is a remap table like the bird's-eye view's: for every pixel of the equirectangular image and
every camera, the sensor pixel to sample and a weight. The runtime's `view_stitch.py` (Python, OpenCV) and
`bev_stitch.cpp --tables` (C++) stitch frames into it on the car, and `core.stitch.stitch` does in Vantage, with the
exposure gains and multi-band blending.

- **Pixels to directions.** In the vehicle frame (x forward, y left, z up), column `u` of `W` is azimuth
  `180 − 360·(u + 0.5)/W` degrees (forward in the middle, the car's left to the left, as a viewer turning left sees
  it) and row `v` of `H = W/2` is elevation `90 − 180·(v + 0.5)/H`. The default size is 3840 × 1920; 1024 to 7680
  wide is allowed. The convention is written into each export's `pano.json`.
- **Centre, cameras and seams are the study's.** The cameras are the study's (`cameras`, else one lens's cameras whose
  axes spread round the car), the centre is their centroid (or `centre_x/y/z`), and the seams are the study's: the
  middle of each overlap on the horizon (`seam_azimuths`, from the study's horizon pass).
- **What the panorama is projected onto** (`surface`). `bowl`, the default for a project with a vehicle body: each
  direction from the centre is intersected with the project's bowl (the surround view's floor round the car, then its
  wall; `analysis.bowl`) and every camera projects that point, so the ground near the car and anything at the wall's
  distance join without parallax; above the bowl's rim the distance fades over 6° of elevation to the sphere's.
  `sphere`: with `stitch_m` = 0 (far) each camera projects the pixel's direction; with a distance D it projects the
  point centre + D along it, so objects at D join without parallax. On the sample's parking scene (960-wide frames,
  a 1920-wide panorama) the mean difference between the two cameras' samples where they overlap below the horizon
  falls from 21.3 to 5.4 grey levels for the six body cameras and from 30.3 to 17.6 for the roof rig, the bowl against
  the sphere at infinity: the parking lines and the ground join. Objects standing inside the floor's reach (a car
  parked 0.9 m alongside, a bollard by a corner) are drawn onto the floor and still double at a seam there; two of the
  six body-camera seams are worse with the bowl for that reason. A smaller `floor_m` brings the wall nearer.
- **Blocking and the body.** A camera's sample counts as hidden where its occlusion cube map has the body, a rig part
  or a housing nearer than the point (nearer than 200 m for the far setting), as in the study. Where every camera
  that has the direction in its image is hidden, the pixel is marked in `body_mask`. What a viewer sees there depends
  on where the centre is (`centre_inside_body`: a ray up meets the roof and the sides are all round it):
  - a roof rig's centre is over the roof: the panorama shows the roof as the best camera sees it, the way a real
    stitcher does (`paint_body` false);
  - a body-mounted rig's centre is inside the car: the cameras see only the car's flanks there, stretched, and
    straight down is the floor under the car that no camera sees. That region (with the floor under the car) is the
    body, and the tables say `paint_body` true: every stitcher paints it a flat dark grey by default.

  `--paint-body` and `--no-paint-body` (view_stitch.py, bev_stitch.cpp) and `paint_body=` (core.stitch.stitch, the
  live stitcher) override the tables. With blocking off nothing is hidden.
- **Ownership and blend.** Each camera owns the azimuth sector from the seam before it to the seam after it; a linear
  blend 4° wide (`blend_deg`) goes across each seam line. Wherever the owner cannot see, near the zenith and nadir
  (past 80°, `pole_deg`, fading in over the 5° before it) and on the body, the cameras that see the direction share it
  by their angular sampling (the smaller of the radial and tangential px/deg there) to the 8th power, each faded in
  over 3 % of its image from the edge: the best camera takes nearly all of it, and where two are about as good they
  blend instead of meeting at a hard edge (a left-right symmetric rig used to show one straight down the middle of
  the nadir). The outermost 0.4 % of each image is not used, so a frame smaller than the sensor is never sampled past
  its edge. The weights sum to 1 wherever a camera covers the panorama.
- **On the owner's roof rig** (four STURDeCAM31 with the H05R2 lens on the roof frame at 1.58 m, front, left, rear and
  right; the bowl surface, the parking scene): the panorama covers 71.6 % of the sky hemisphere (its top edge at
  +35° to +55° of elevation, +45° in the median; above it is empty), the horizon all round and the ground from
  about −36° up (median); the roof shows between −49° and −22° (6.9 % of the sphere); below about −50° nothing is
  seen. 70.8 % of the sphere is covered. The ground within a metre or two of the car is hidden by the body from the
  roof (the bowl views show it black).
- **Proof.** The tests (`tests/test_r20_s1_views.py`) stitch a sphere of radius D about the centre painted with a
  smooth texture, each camera's image rendered by ray–sphere intersection through its own lens model, and compare it
  with the texture drawn straight into the panorama: the mean error is under 2 grey levels where covered, at a finite
  D and at infinity, with no step across the seams (0.28 measured). Projected onto the bowl, the world is the textured
  bowl itself, and the panorama matches it wherever a direction meets the bowl.
- **Getting it.** File ▸ Export ▸ **360 panorama remap tables** (`pano_lut`: one folder per panorama view in
  `analysis.stitch_views`, and the stitchers), `vantage project.vantage --stitch-frames captures/ --view pano --out
  pano.png` for still frames, and the assistant's and MCP tool `stitch_views`. A 360 video needs spherical metadata for
  players: see the runtime's README (Google's Spatial Media Metadata Injector).

The study's parallax figures say what the live panorama will show at the seams: a point nearer or farther than D is
lost or doubled across the blend by the join error the seam table gives.

## Limits

- The error at the join is first order (small angle); a stitcher's blending, its seam finding (which moves a seam off
  an object) and its own lens model are not modelled.
- The panorama's sampling is compared along the horizon and up and down; its horizontal stretch towards the poles
  (1/cos of the elevation) is not counted.
- The camera's sampling is its lens model's along the image's x axis; a calibrated lens's aspect is not counted.
- The ground is flat; a standing object is a flat upright rectangle facing the panorama centre.
- The figures are only as good as the lens model: a library lens fitted to its stated fields of view (as the H05R2 is)
  is right at those angles and an interpolation between them.
