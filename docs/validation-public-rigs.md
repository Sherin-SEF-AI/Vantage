# Validation against public real rigs

The validation suite (`vantage --validate`, `python3 -m vantage.validation`) checks each model against a closed form,
another library or a published table. Those checks say the models are computed correctly; they do not say the models
describe a rig somebody built. The checks on this page are the first that do: they take two rigs whose makers
published both a description (a paper, a website) and a measured calibration, and compare what Vantage says from
one with the other.

The two rigs are the KITTI recording car (Geiger et al., 2013) and the nuScenes car (Caesar et al., 2020). The checks
are the model **Public real rigs: KITTI and nuScenes** (`public_rigs`) of the suite: ten checks that always run, and
three more that run on your own copy of the datasets' files.

```
python3 -m vantage.validation report/ --models public_rigs
VANTAGE_PUBLIC_DATA=/data/public python3 -m vantage.validation report/ --models public_rigs
```

## What was encoded, and from where

Everything is in two small files, `vantage/validation/public_data/kitti.json` and `nuscenes.json`. Each figure has a
value, a unit, a status and, when published, its source and the place in it:

- **published**: a paper, a website or a dataset file states it. Only these are used as the reference of a check
  (`checks_public_rigs.published()` refuses anything else).
- **assumed**: no source states it; it is a choice made here to complete a rig (where KITTI's rig sits along the car,
  for example). An assumed figure is an input at most, and each check's detail names the ones it leans on.

The files were written without network access. The papers' and websites' figures are quoted as their author knows
those documents and were not re-read that day: check them against the source before you cite them elsewhere. The
KITTI calibration figures were copied digit for digit from the public calibration files, and the check on real files
(below) confirms the copy.

### KITTI

| Figure | Value | Status | Source |
|---|---|---|---|
| Cameras | 2 grey + 2 colour Point Grey Flea2 (Sony ICX267, 4.65 µm pixels) | published | paper Sec. II; camera data |
| Lens | 4 mm (paper); a 4–8 mm varifocal, Edmund Optics NT59-917 (set-up page) | published | paper Sec. II; set-up page |
| Opening angle | about 90° (axis not stated); region of interest about 35° vertical | published | paper Sec. II |
| Image | 1392 × 512 before rectification, 1242 × 375 after | published | calibration file (S, S_rect) |
| Heights above the road | cameras 1.65 m, Velodyne 1.73 m | published | paper Fig. 3 |
| Stereo baseline | 0.54 m; colour camera 2 is 0.06 m beside grey camera 0 | published | paper Sec. II, Fig. 3 |
| Velodyne to cameras | 0.27 m behind them | published | paper Fig. 3 |
| Lidar | Velodyne HDL-64E, 10 Hz, 64 beams, 26.8° vertical, 120 m, about 1.3 million points/s, about 120,000 points per frame | published | paper Sec. II, III |
| Calibration of 2011-09-26 | S, K, D, R, T, S_rect, R_rect, P_rect of four cameras; R, T Velodyne to camera 0 | published | `calib_cam_to_cam.txt`, `calib_velo_to_cam.txt` |
| Velodyne 1.64 m ahead of the rear axle, on the centreline, in line with camera 0 | | assumed | |
| Camera 3 is 0.06 m inboard of camera 1 | | assumed | |
| Every sensor level and straight ahead | | assumed (the nominal mounting) | |

### nuScenes

| Figure | Value | Status | Source |
|---|---|---|---|
| Sensors | 6 cameras, 5 radars, 1 lidar, "all with full 360 degree field of view" | published | paper, abstract |
| Cameras | Basler acA1600-60gc (4.5 µm pixels), 1600 × 900 region of interest, 12 Hz | published | website; camera data |
| Camera fields | front and side cameras 70°, rear camera 110° (axis not stated) | published | website |
| Camera directions | the front and side cameras offset by 55°: 0°, ±55°, ±110°; rear 180° | published | website |
| Lens (front and side) | 5.5 mm | published | Fong et al., nuScenes Revisited |
| Lidar | Velodyne HDL-32E, 20 Hz, 32 beams, 1080 ± 10 points per ring, +10° to −30°, usable returns to 70 m | published | website |
| Radar | Continental ARS 408-21, 13 Hz, up to 250 m | published | website |
| Calibration | translation, rotation and camera_intrinsic of all 12 sensors, first set of v1.0-mini | published | `calibrated_sensor.json` (held in `core/reference_rigs.py`) |

Camera positions are not in the nuScenes paper, so no nominal positions were invented: the checks that need positions
use the calibration's.

### Not encoded

Waymo Open and Argoverse 2 stay as they were in the reference-rig library (counts, resolutions and the Waymo paper's
±25.2° horizontal field): neither paper gives mounting positions or angles, and their calibrations ship per segment or
per log, so there is no second published figure to compare a prediction with. Nothing was added for them.

## The checks

Each check gives Vantage one set of published figures and compares its answer with a different published figure. The
results below are the run of 2026-11-24.

| Check | Vantage is given | Compared with | Result | Band |
|---|---|---|---|---|
| `kitti_layout` | the paper's sketch (baseline, offsets, heights), exported with Vantage's KITTI writer | sensor positions in the calibration | 7.2 mm | 20 mm |
| `kitti_frames` | the same rig, level and straight ahead | the calibration's rotation matrices | 2.1° | 3° |
| `kitti_focal` | the library's KITTI lens (set from this calibration: see below), 4.65 µm pixels | fx, fy and the horizontal field of each of the four cameras | 3.6 % | 5 % |
| `kitti_projection` | the calibration, read into a project | the devkit's projection formula | 0.00002 px | 0.01 px |
| `nuscenes_focal` | 5.5 mm lens, 4.5 µm pixels | fx of the five front and side cameras | 4.0 % | 5 % |
| `nuscenes_mounting` | the calibration's quaternions | the stated 0°, ±55°, ±110°, 180° | 1.4° | 2° |
| `nuscenes_surround` | the calibrated cameras | "full 360 degree field of view" | 0° unseen at 20, 40, 80 m | 0° |
| `nuscenes_radar_ring` | the calibrated radar poses, the ARS 408-21 datasheet zones | "full 360 degree field of view" | 0° outside every field at 15 m | 0° |
| `nuscenes_projection` | the calibration, read into a project | the devkit's projection | below 10⁻⁹ px | 0.01 px |
| `sensor_library` | the lidar and radar library entries (makers' documents) | the papers' figures | 3.4 % | 5 % |

What each shows, and what it does not:

- **`kitti_layout`, `kitti_frames`**: a rig entered from a paper's sketch, through Vantage's frames and its KITTI
  exporter, lands within the sketch's rounding of the measured calibration, and Vantage's axes follow the dataset's (a
  convention that differed would show as 90° or half a metre). They do not show the calibration is right, and the
  residual 2° is the real rig's toe-in, which no sketch gives.
- **`kitti_focal`**: see "What the checks found". Since the library lens was set from this calibration, it is not an
  independent test of it: it shows how far one entry stands from the four hand-set units, in focal length and in the
  horizontal field with its distortion. The paper's nominal 4 mm is reported in the check's detail. It
  does not show that the lens model fits a lens once its calibration is loaded; the lens checks do that.
- **`nuscenes_focal`**: a fixed lens's nominal focal length is within 4 % of five calibrated units. The rear camera
  is left out because its lens is not published. Nothing about distortion: the released images are undistorted.
- **`nuscenes_mounting`**: Vantage reads the dataset's rotations into the directions its makers state (a left/right
  slip would show as 110°). Pitch and roll are only reported; the makers state none.
- **`nuscenes_surround`, `nuscenes_radar_ring`**: Vantage's geometry agrees with the paper's claim at the distances
  named. No body is modelled, so they say nothing about occlusion, and nothing closer in or farther out than checked.
- **`kitti_projection`, `nuscenes_projection`**: the importer and Vantage's camera model reproduce the datasets' own
  projection on their real calibrations. Both sides read the same numbers, so this is about conventions (frames,
  quaternion order, pixel centres), not about whether the calibration matches the images.
- **`sensor_library`**: catches a wrong library entry. The papers mostly repeat the makers' nominal figures, so it is
  a cross-reading of documents, not a measurement of a sensor.

## What the checks found

These are the gaps between a nominal description and the real rig. They are the reason to run a check like this.

- **KITTI's lens.** The paper's "4 mm" puts the focal length 5 to 13 % below the four calibrated cameras (4.20 to
  4.60 mm). The lens is a varifocal set by hand, so 4 mm is the short end of its range, not its setting. Modelled as a
  distortion-free lens, the library's KITTI camera has a 78.0° horizontal field over 1392 pixels; the calibration,
  with its barrel distortion, gives 82.6° to 91.2°, and the paper says "about 90°". Effect on a
  stereo plan: the depth error at 20 m for a quarter-pixel disparity error is 0.22 m from the nominal figures, 0.19 m
  from the raw calibration and 0.26 m in the rectified images. **Fixed in the library since:** the KITTI lens entries
  are now the calibrated lens (4.59 mm for the grey pair, 4.33 mm for the colour pair, the mean radial distortion as
  Kannala–Brandt terms; 82.9° and 88.3° horizontal), and the check's band went from 15 % to 5 % (it now reads 3.6 %,
  the spread of the four hand-set units about the two entries). See [effective-resolution.md](effective-resolution.md).
- **nuScenes' cameras** are stated as 70°; the calibrated horizontal field is 64.3° to 65.0° (72° on the diagonal).
  The rear camera is stated as 110° and its released images span 89°.
- **The camera ring is open close to the car.** From 13 m out every direction is seen by a camera; closer in, the
  fields of the rear and rear-side cameras have not met yet. Neighbouring cameras share 3° to 11.5° at 40 m.
- **The radar ring is closed only in the short-range zone.** Inside 20 m (±60°) every direction is in a radar's field;
  at 50 m the datasheet's ±45° zone leaves 2.75° between the front and right radars; beyond 70 m only the ±9° beams
  remain.
- **One HDL-64E against the manual's beam table** (real scans, KITTI drive 0005 of 2011-09-26, the check on your own
  files): the unit's returns span −23.6° to +2.8° where the library's table says −24.33° to +2.0°, so the lidar
  reaches image row 144 of 375 where Vantage predicts row 153. A frame holds 122,400 points on average, 92 % of the
  133,300 shots; 4.3 % of the image's pixels get a lidar point.
- **The reference project `ref:nuscenes`** (not part of these checks) put the calibrated front camera 6 mm under the
  template body's roof skin, so the body-aware studies gave that camera no view. **Fixed since:** a published camera
  position that falls just under the template's roof is raised onto it (12 mm above the skin, read from the body at
  the camera's place), and the variant's note says so. The checks here use no body.

## Limits

- A published calibration is one vehicle on one day. KITTI has one per recording day and nuScenes one per vehicle and
  recalibration; the reference here is one of each.
- A paper's nominal figure is rounded and sometimes ambiguous (an "opening angle" without an axis). The bands are
  acceptance bands for nominal data, chosen from that rounding. A pass means "within the band", and the band is in
  the table.
- No check compares a prediction with an image. Coverage, occlusion, perception range, exposure and timing are not
  validated here: neither paper publishes a figure for them that Vantage could be compared with.
- The rigs are two, both roof-mounted and both from the 2010s. Nothing here is evidence about a fisheye surround
  rig behind bumpers and mirrors.

Checks that were considered and left out, because no published figure could be stated with confidence:

- the share of a KITTI image the lidar covers, and the rows its points reach, against a published figure (the check
  on real scans measures them instead);
- the nuScenes rear camera's lens;
- KITTI's and nuScenes' camera trigger timing against the lidar sweep (described in both papers, no number given);
- anything for Waymo Open and Argoverse 2 (see "Not encoded").

## Running with the real files

Set `VANTAGE_PUBLIC_DATA` to a folder that holds, up to three levels down, either or both of:

- a KITTI raw calibration: `calib_cam_to_cam.txt` with `calib_velo_to_cam.txt` beside it (the `2011_09_26` folder of
  the raw data's calibration download). If a drive lies below the same folder
  (`*_sync/velodyne_points/data/*.bin`), its scans are used too;
- nuScenes tables: `calibrated_sensor.json` with `sensor.json` beside it (the `v1.0-mini` or `v1.0-trainval` folder).

Three more checks then run; without the variable they are not registered, so the suite's count does not change.

| Check | What it does |
|---|---|
| `kitti_files` | reads your calibration into a project and compares its projection with the devkit's formula on every camera (0.01 px); says whether the files are the published 2011-09-26 set |
| `kitti_scans` | up to twelve scans of the first drive found: the elevations the returns reach against the library's HDL-64E beam table (1.5°); reports points per frame, points in the image and the highest image row the lidar reaches against Vantage's |
| `nuscenes_files` | reads the first calibration of your tables into a project and compares its projection with the devkit's on every camera (0.01 px) |

If the variable is set and the folder holds none of these, one check (`public_data`) fails and says what was looked
for. The files are only read. `tests/test_r18_public_rigs.py` runs the same checks under pytest when the variable is
set and skips that test otherwise.

## The importers

The same readers are available on their own, to turn a dataset's calibration into a project you can open, compare with
your own rig (the cross-rig gap, the coverage studies) or export:

```python
from vantage.core import reference_rigs as RR

p = RR.project_from_calibration('/data/kitti/2011_09_26')                  # KITTI or nuScenes, whichever is there
p = RR.kitti_project(RR.read_kitti_calib('/data/kitti/2011_09_26'), image='raw', vehicle_id='vw_passat_b6_variant')
rows = RR.read_nuscenes_calib('/data/nuscenes/v1.0-mini')
p = RR.nuscenes_project(rows, calibration=3, vehicle_id='renault_zoe_ph1')
p.save('nuscenes-vehicle-3.vantage')
```

- `read_kitti_calib(path, velo_path=None)` reads the layout of the raw-data devkit's readme. `kitti_project(calib,
  image='rect' | 'raw', velo_xyz=(1.64, 0, 1.73), pixel_um=4.65, lidar_model=…, vehicle_id=None)` builds the project.
  The vehicle frame is the Velodyne's, moved to `velo_xyz`: the files do not say where the Velodyne sits on the car, so
  that position is yours to give (the default is Fig. 3's height and an estimate along the car), and the Velodyne is
  taken level and straight. `'rect'` gives the rectified images most KITTI tools use, as exact pinhole cameras.
  `'raw'` gives the images before rectification: each lens is rectilinear with the calibration's own radial and
  tangential terms (`radtan` = k1, k2, p1, p2, k3 of `D_xx`), so a point projects as the devkit's model does, exactly.
- `read_nuscenes_calib(path)` reads `calibrated_sensor.json` joined with `sensor.json`. `nuscenes_project(rows,
  calibration=0, image_size=(1600, 900), pixel_um=4.5, lidar_model=…, radar_model=…, vehicle_id=None)` takes the n-th
  row of every channel (`nuscenes_calibrations(rows)` says how many the file holds). The ego frame is the rear-axle
  midpoint; its height above the road is not in the tables and is taken as zero.
- Each camera gets its own module and lens made from the calibration (ids `calib_…`), so the library's cameras are
  not changed. `vehicle_id=None` gives a project without a body.
- A file that does not hold what the layout says raises `CalibFileError` with the line or field at fault.
- Vantage's own KITTI and nuScenes exports read back to the rig they were written from.

## Licences

KITTI is published under CC BY-NC-SA 3.0 and nuScenes under CC BY-NC-SA 4.0. Vantage includes calibration figures of
one KITTI day and one nuScenes vehicle, quoted with attribution, and no image, scan or label. If you redistribute
Vantage commercially, review whether you want to keep `public_data/kitti.json`'s calibration block and the nuScenes
constants of `core/reference_rigs.py`; the checks above read them.
