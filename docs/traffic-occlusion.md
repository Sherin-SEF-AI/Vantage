# Traffic occlusion

The coverage analysis and the perception range ask what the car's own body, its rig and its housings hide. On the
road the view is also cut by the vehicles around the car: a truck in the next lane takes a side camera's whole
image.

The traffic-occlusion study puts a small set of **fixed traffic scenes** around the vehicle and reports what the rig
still sees in each: the ground, the range per object class, per camera and for the rig, each against the empty road.
**No figure of another study changes.**

Where it is: `--traffic-occlusion [OUT.json|DIR]` in batch mode (`--traffic-scenes`, `--traffic-speed`), the export
format `traffic_occlusion`, the assistant and MCP tool `get_traffic_occlusion`, the settings in `analysis.traffic`
of the project file, rows in the Issues list once it has run, and the page **Analysis ▸ Traffic occlusion** (scenes,
your own neighbours, each scene's map). Result schema:
`vantage.traffic_occlusion/1`. Code: `vantage/core/traffic_occlusion.py`.

## The scenes

A scene is a list of boxes standing on the ground. Nothing is random: the same settings give the same scene.
Positions are in the vehicle frame (x forward, y left, metres). "Front" and "rear" are the ends of the body's
bounding box, "middle" its centre. A lane is `lane_width_m` wide (3.5 m) and the car drives in the middle of its own.

| Scene | What stands where | With the defaults, on the sample car (front at x 3.22, middle at x 1.22) |
|---|---|---|
| `car_ahead` | one car in the car's lane, its rear `speed_kmh` × `time_gap_s` ahead of the front bumper | 50 km/h × 2 s = 27.8 m gap: the car's middle at x 33.24, y 0 |
| `truck_alongside` | one truck in the lane to the left, its middle level with the car's middle | middle at x 1.22, y 3.5: its near side 1.23 m from the car's side |
| `bus_at_junction` | one bus crossing ahead at right angles, its near side `junction_gap_m` ahead of the front bumper, its middle on the car's axis | near side 6 m ahead; the bus spans y −5.5 to 5.5 |
| `parked_cars` | six cars parked along the kerb on the right, `parked_pitch_m` apart, their near sides `kerb_gap_m` outside the lane's edge, from two pitches behind the car's middle to three ahead | y −3.17; x −10.78, −4.78, 1.22, 7.22, 13.22, 19.22 |
| `stop_and_go` | eight cars: one ahead and one behind in the car's lane, `jam_gap_m` bumper to bumper; three in each neighbouring lane, level with the car and one car pitch (4.5 m + `jam_gap_m`) ahead and behind | ahead at x 7.47, behind at x −5.03; left and right lanes at x −5.28, 1.22, 7.72 |
| `custom` | the project's own neighbours (`analysis.traffic.neighbours`), when it has any | |

A neighbour is a box of its class's typical size, **length × width × height** in metres, from the app's own class
table (`core/bev_backends.py`, `CLASS_PRIORS`): car 4.5 × 1.85 × 1.5, truck 8.0 × 2.5 × 3.2, bus 11.0 × 2.55 × 3.2,
motorcyclist 2.1 × 0.8 × 1.5, cyclist 1.8 × 0.6 × 1.7, pedestrian 0.6 × 0.6 × 1.65. A neighbour of your own gives
`kind`, `x`, `y` (the middle of its footprint), `yaw` (degrees about the vertical; 0 heads the car's way) and, if it
differs from the kind's, `length`, `width`, `height`; kind `box` has no size of its own (1 m cube unless given).

## How it is computed

**The neighbours are occluders in the cube maps.** Every camera (and lidar) has a cube map of what blocks it: the
body, the rig and the housings. A neighbour's box goes into that map the way a sensor housing does: an exact ray
test of the box at the centre of every texel inside its footprint (`core.housings.layer`), merged into the map
(`core.occlusion.composite`), the nearer surface kept where the car's own body lies in front. The engine's maps are
not changed; the scene's maps live for the run.

Everything else is the app's own code looking into those maps. There is no second visibility test.

| Figure | Computed by |
|---|---|
| ground a camera sees | `core.analysis.eval_points`, the coverage analysis's test |
| range per class | `core.perception.analyse`, the perception range, in clear weather |
| ground a lidar reaches | `core.sensor_coverage.lidar_view(...).sees`: in the lidar's field and range, nothing in between |

**Objects behind neighbours are judged by their extent** ([extent occlusion](extent-occlusion.md), on by default
here): an object counts as seen when at least half of it shows past the neighbours, and its pixel height is the
visible part's. The empty-road figures are computed the same way, so a loss is the neighbours' doing alone. With the
defaults they differ slightly from the Perception range page's, which judges an object by its centre unless its own
switch is on. `extent_occlusion: off` in `analysis.traffic` judges by the centre here too.

## What it reports

Per scene:

- **Ground.** Inside the ground map (60 m ahead of, 30 m behind and 15 m to each side of the body's middle, 0.25 m
  cells, the body's own bounding box left out): the area some camera sees on the empty road, the area still seen,
  and the area lost, split into the ground the neighbours stand on (occupied) and the ground behind them (shadowed).
- **ROI.** The coverage analysis's region of interest, at its height setting: the share covered on the empty road
  and in the scene.
- **Classes.** Per object class of the perception range: the range ahead, the median over all directions, per sector
  the shortest range against the required range, and the share of the area in which the rig resolves the class on
  the empty road that it still resolves (cells of the direction × range grid weighted by their ground area).
- **Cameras.** Per camera: the ground it still sees and, per class, the share of its own empty-road area it keeps,
  with its mounting height beside it.
- **Lidars.** Per lidar: the ground it reaches on the empty road and in the scene. This is cheap (one visibility
  test per ground cell), so it is always included when the variant has lidars. Points on objects behind neighbours
  are not counted here. Radars are left out (below).

Findings (warnings, also in the Issues list):

- a scene removes more than `issue_roi_loss_pct` (10 %) of the covered ROI;
- a class's shortest range in a sector meets the required range on the empty road and not in the scene;
- a sector's required region (out to its required range) loses more than `issue_region_loss_pct` (25 %) of what
  was resolved there.

## The sample project

Six cameras, none higher than 0.95 m. Empty road: 28 of 32 sector checks pass, cars are resolved 70.1 m ahead.
Five scenes take 3.4 s.

| Scene | Seen ground lost | ROI covered | Car ahead | Sector checks | Cameras that lose most (ground kept) |
|---|---|---|---|---|---|
| empty road | | 100.0 % | 70.1 m | 28 of 32 | |
| `car_ahead` | 3.0 % | 100.0 % | 29.6 m | 28 | F 95 % |
| `truck_alongside` | 9.1 % | 90.1 % | 70.1 m | 16 | QL 2 %, ML 61 % |
| `bus_at_junction` | 51.5 % | 100.0 % | 8.1 m | 20 | F 10 %, ML and MR 30 % |
| `parked_cars` | 37.7 % | 91.2 % | 70.1 m | 12 | QR 3 %, MR 10 % |
| `stop_and_go` | 73.8 % | 92.5 % | 0 m (median 2.9 m) | 0 | F 1 %, R 3 %, QL and QR 9 % |

Beside the truck the left quarter camera `QL` (0.95 m up) keeps 2 % of its ground and no area in which it resolves
any class; the left mirror camera `ML` keeps 61 % of its ground and 14 % of its car area; the right side is
untouched. The truck stands on 9.8 % of the ROI, just under the 10 % the ROI finding warns at.

**Height.** On the data rig the roof lidar `L1`, 1.57 m up, keeps 91 % of its ground beside the truck, 62 % beside
the parked cars and 13 % in the jam. A camera above the neighbours' roofs sees over them: the validation check
places one camera at mirror height and one 3.6 m up beside the truck (3.2 m high), and of 1,500 pedestrians beyond
it the low one sees 4 % and the high one 36 %. Both figures match exact ray casts.

## Settings

`analysis.traffic` (`TrafficSettings`; every figure is clamped to a sane range):

| Key | Default | Status |
|---|---|---|
| `scenes` | all five | the preset scenes to run |
| `neighbours` | none | your own boxes: the scene `custom` |
| `lane_width_m` | 3.5 | assumed: a common design width (European motorway lanes are 3.5 to 3.75 m, US interstate lanes 3.6 m; urban lanes are often narrower) |
| `speed_kmh`, `time_gap_s` | 50, 2.0 | assumed: the two-second rule; together the car ahead's gap |
| `jam_gap_m` | 2.0 | assumed |
| `junction_gap_m` | 6.0 | assumed |
| `kerb_gap_m`, `parked_pitch_m` | 0.5, 6.0 | assumed |
| `extent_occlusion` | `on` | objects judged by their extent; the thresholds are `analysis.perception`'s (`extent_min_visible` 0.5, assumed) |
| `ahead_m`, `behind_m`, `side_m`, `cell_m` | 60, 30, 15, 0.25 | the ground map |
| `lidars` | true | also each lidar's ground |
| `issue_roi_loss_pct`, `issue_region_loss_pct` | 10, 25 | the findings' thresholds: choices, not physics |

The perception range's own settings (classes, required ranges, grid) are read from `analysis.perception`.

## Files

A folder gets `traffic_occlusion.json` (settings, assumptions, limits, the empty road and every scene in full),
`traffic_occlusion_scenes.csv` (one row per scene, class and sector), `traffic_occlusion_cameras.csv` (one row per
scene, camera and class; one per scene and lidar) and one `traffic_occlusion_<scene>.png` per scene: the ground map
in plan view, coloured still seen, hidden behind a neighbour, under a neighbour, not seen on the empty road.

## How exact it is

A neighbour's box is tested exactly at each texel's centre, so its outline in a cube map is placed to within half a
texel: 0.45° at a face centre, 8 cm across the line of sight at 10 m. On the ground far out, where the rays graze
it, a texel is long: d² · 0.0078 / h along the ray, 1.2 m at 20 m from a camera 2.5 m up. The far edge of a
neighbour's shadow is known to that.

The validation suite (model `traffic`, two checks) holds the occluder path to exact geometry:

| Check | Scene | Reference | Tolerance |
|---|---|---|---|
| `traffic.box_shadow` | a box 0.5 to 1.2 m high, 3 to 12 m from a camera 2.2 to 3 m up; the ground it hides, on 5 cm cells | the closed-form shadow: the convex hull of the box's four base corners and its four top corners projected from the camera onto the ground, T′ = C + (T − C)·hc/(hc − hT) | 0.2 % of the cells more than one texel from the outline differ (0.02 % at most measured); the cells within a texel of the outline are reported |
| `traffic.truck_hides_target` | the truck of `truck_alongside`, 1,500 pedestrians beyond it, a camera at mirror height and one on a 3.6 m roof | every sample's segment against the truck's box by slabs, written in the check | 3 % of the seen verdicts differ (1.4 % measured: pedestrians the roof's far edge cuts close to half) |

## Assumptions and limits

- A handful of fixed scenes, not a traffic simulation. They show which cameras a typical neighbour takes away, not
  how often it happens. For frequencies, drive the rig in simulation (the campaigns) or weigh the ground by where
  hazards appear (risk coverage).
- A neighbour is a box standing on the ground: no ground clearance, no windows, no wheel arches. A real car lets a
  low camera see under and through it a little, so the losses are on the safe (larger) side.
- The neighbours stand still relative to the car: a scene is one instant.
- Radars are not included: a radar sees under and around vehicles by multipath, which a box cannot say.
- Clear weather and flat ground. The road geometry and the weather studies are not combined with the scenes.
- The lane width, gaps and pitches are assumed values (table above); the neighbour sizes are typical class sizes,
  not a fleet's statistics.
