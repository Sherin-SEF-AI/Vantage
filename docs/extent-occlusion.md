# Extent occlusion

The perception range decides whether a camera sees an object with **one ray: the one to the object's centre**. A
pedestrian half behind the bonnet, a mirror or a rig bar is then either fully seen or fully lost, and the pixel
height that is compared with the detector's minimum is the whole object's, whatever hides part of it.

With extent occlusion **on**, the object has its size: a grid of points over it is tested against the same occlusion
maps, and the detector is given what is left.

It is **off by default**. Every figure the app reported before is unchanged until you switch it on, study by study
(below: what changes when you do, measured).

Where it is: the setting `extent_occlusion` (`off` or `on`) in `analysis.perception`, `analysis.risk_coverage` and
`analysis.sensor_coverage` of the project file; `--extent-occlusion [OUT.json]` in batch mode, which computes the
perception range both ways and puts them side by side; the assistant and MCP tool `get_object_visibility`, which says
what each camera gets of one object at one place. The [traffic occlusion](traffic-occlusion.md) study uses it by
default. In the window it is the **By extent** switch on the Perception range page (with the visible share, marked
assumed while it is 0.5), the Risk-weighted coverage page and the Lidar and radar coverage page; a result made with it
on says so in the page's status line. Code: `vantage/core/extent.py`.

## The rule

**The object.** An upright rectangle of the class's width and height, its bottom `base` above the ground, standing
on the ground point, square to the camera's horizontal line of sight. It is the solid the perception range already
measures the pixel height and width of, and the one the critical targets test.

**The samples.** `extent_cols` × `extent_rows` points (5 × 8 by default) at the centres of the cells of a regular
grid over that rectangle. Column *c* sits at (c + ½)/cols − ½ of the width across, row *r* at (r + ½)/rows of the
height up. Nothing is random: the same object gives the same samples.

**Hidden.** A sample is hidden when the camera's occlusion cube map holds a surface nearer than the sample along the
sample's direction, with the coverage analysis's allowance: depth ≤ distance − (0.02 m + 1 % of the distance). The
map is the engine's: the body, the rig, the housings, and in the traffic study the neighbours.

**What is reported**, per object and camera:

| Figure | Meaning |
|---|---|
| visible fraction | samples not hidden / samples |
| visible height, px | the object's pixel height × the largest share of one column's samples that is not hidden |
| visible width, px | the object's pixel width × the largest share of one row's samples that is not hidden |

The pixel height and width are the perception range's own (the object's bottom and top, and its left and right edge,
projected through the lens model). With nothing in the way the figures are exactly the old ones.

**The verdicts.**

- *Seen*: the object's bottom and top are inside the image and the lens circle (as before), and its visible fraction
  is at least `extent_min_visible` (and above zero).
- *Resolved*: seen, and its **visible height** in pixels is at least the class's `min_px`.

So a pedestrian whose legs are behind the bonnet is seen when half of it shows, and counts as resolved only if that
half is tall enough in the image for the detector.

## Settings

In `analysis.perception` (the object classes live there too, and every study that switches extent occlusion on reads
these three from there):

| Key | Default | Status |
|---|---|---|
| `extent_occlusion` | `off` | the switch of the perception range (and of what runs it: the weather comparison, the requirements' range metrics, the designer) |
| `extent_min_visible` | 0.5 | **assumed**. The share of an object a detector needs in view. It is the share the critical targets ask of a standing target (`min_share` 0.5). For orientation: KITTI's "moderate" difficulty admits partly occluded objects and its "hard" ones that are difficult to see (Geiger et al. 2012); nuScenes bins an object's visibility at 40, 60 and 80 % (Caesar et al. 2020). Set your detector's figure. |
| `extent_cols`, `extent_rows` | 5, 8 | the sample grid (1 to 64 each): a choice of resolution, not a physical figure |

The switch of the other studies is their own key `extent_occlusion`: `analysis.risk_coverage` (the hazard points'
camera test) and `analysis.sensor_coverage` (the camera side of the camera–lidar fusion table). The keys are written
to the project file only when they differ from the defaults, so a project that never touched them is stored as
before.

Not switched: the thermal study (its own Johnson criterion along one line per camera) and the foundation range's
geometric baseline keep the centre ray. The critical targets always tested the target's extent, exactly, and are
unchanged. Rig perception and robust perception measure detections on recordings, whose ground truth carries its own
occluded share.

## What changes when it is on

Measured with `--extent-occlusion` (clear weather, default grid of 360 directions × 120 ranges). "Cells" are
(direction, range) cells in which some camera resolves the class.

| Rig | Sector checks passed, centre → extent | Range ahead, median and shortest | What changes |
|---|---|---|---|
| Sample, 6-cam · v3 (and the data rig) | 28 → 28 of 32 | unchanged for every class | 4 car cells and 26 traffic-sign cells of about 12,000 to 22,000; the signs' median nearest range 9.71 → 9.27 m |
| Sample, 4-cam | 6 → 6 | unchanged | 14 sign cells; signs' median nearest range 11.16 → 10.66 m |
| Sample, 4-cam with mirror cameras 5° off | 6 → 6 | unchanged | 6 sign cells |
| Sample, 6-cam front-heavy | 12 → 12 | unchanged | 2 sign cells |
| nuScenes reference rig | 23 → 23 | unchanged | nothing: identical |
| KITTI reference rig | 0 → 0 | unchanged | nothing: identical |
| Tesla HW3 reference rig | 29 → 29 | pedestrian and cyclist median 56.55 → 56.49 m; the far range changes in 2 of 360 directions, by up to 15.7 m; shortest range in the left and right sectors 45.85 → 45.60 m | 2 car, 38 pedestrian, 38 cyclist and 32 sign cells |

The risk coverage of the sample is the same both ways to four digits (pedestrians: 88.25 % of the exposure, 99.18 %
of the area).

The differences are small because the cameras of these rigs sit on the outside of the body: little of it stands
between them and the objects they resolve. They are not zero, and on one rig a sector's shortest range moves. That
is why the default stays off: a shipped figure must not change without the user asking. **Recommendation: make `on`
the default in the next release that may change figures** (with the table above in its notes). It is the better
model wherever something stands in the way, and it is what the traffic study needs.

## Cost

All samples of all objects go through one cube-map lookup per camera and class. Most objects have nothing near them
in the map, and those are answered without sampling: a pooled copy of the cube map (the nearest depth within 1°, 4°
and 12° of every direction, on a 0.5° grid of azimuth and elevation, kept on the map) shows that nothing within the
object's angular size is nearer than its far side. That answer is exact (the tests and the validation check compare
it with sampling every object), and only objects in the image are looked at.

Measured on the perception range (cube maps already built): the sample 0.18 s → 0.24 to 0.29 s (1.2 to 1.6 times;
1.75 times on the first run, which builds the pooled maps), the nuScenes and KITTI rigs 1.1 to 1.6 times, the Tesla
HW3 rig 0.21 s → 0.81 s (3.9 times: more of its objects have the body near their line of sight).

## How exact it is

The grid is a midpoint rule. A straight occluder edge across the object puts the visible fraction within half a cell
of the exact share: 1/(2 · rows) of the height for a horizontal edge (6 % with 8 rows), 1/(2 · cols) of the width
for a vertical one (10 % with 5 columns). On top comes the cube map: a texel is 0.45° at a face centre, 8 cm across
the line of sight at 10 m. The body's silhouette is rasterised on the safe side (up to half a texel towards hiding).

The validation suite (model `extent`, three checks) holds it to that on analytic scenes built in the checks:

| Check | Scene | Reference | Tolerance |
|---|---|---|---|
| `extent.wall_lower_part` | a wall hiding 5 to 95 % of a pedestrian 4 to 8 m away | similar triangles: visible fraction (H − z*)/H with z* = hc + (hw − hc)·D/dw, pixel height f·(H − z*)/D | 5 % of the object (half a sample row of 64 plus one texel at 8 m) |
| `extent.pole_width` | a pole 0.1 to 0.5 m wide in front of a car 4 to 8 m away | similar triangles: the hidden strip [(e − wp/2)·D/dp, (e + wp/2)·D/dp] | 8.5 % of the object (a sample column of 64 plus a texel at each of the pole's two edges) |
| `extent.samples_ray_cast` | 600 pedestrians and cars among 14 random boxes | every sample's segment against every triangle (Möller and Trumbore 1997) | 2 % of the samples differ (0.7 % measured); the pooled map must give the same as sampling |

## Limits

- Only occlusion is sampled. An object partly outside the image or the lens circle is judged by its bottom and top,
  as before.
- The object is flat and square to the camera. A car seen from a corner shows more than its width.
- The visible height is the tallest visible column's and the visible width the widest visible row's; the visible
  parts need not be joined (a pole across the middle leaves two halves, counted as one width).
- One threshold stands for the detector. A real detector's recall falls gradually with the hidden share; the rig
  perception study measures that on recordings.

## References

A. Geiger, P. Lenz, R. Urtasun, "Are we ready for autonomous driving? The KITTI vision benchmark suite", CVPR 2012
(the difficulty levels by occlusion and truncation). H. Caesar et al., "nuScenes: A multimodal dataset for
autonomous driving", CVPR 2020 (the visibility bins). T. Möller, B. Trumbore, "Fast, minimum storage ray–triangle
intersection", Journal of Graphics Tools 2(1), 1997 (the reference ray cast of the check).
