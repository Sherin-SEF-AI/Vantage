# The `.vantage` project format

A Vantage project is one file with the extension `.vantage`. This page describes what is in it, the units and frames
of every number, and how the format is versioned. [`project.schema.json`](project.schema.json) is the same description
as a JSON Schema (draft 2020-12); `tests/test_provenance.py` validates the sample project and every template against
it, so the schema and this page follow the code.

## The file

A `.vantage` file is a ZIP archive with up to three members:

| member | what it holds |
|---|---|
| `project.json` | everything but the vehicle's triangles: the vehicle's description, the component library, the variants with their cameras and sensors, the analysis settings, boards, obstacles, the rig, the ECU, reference photos, live-stream sources, the fleet and a short history. UTF-8 JSON. |
| `mesh.npz` | the vehicle body as NumPy arrays (`numpy.savez_compressed`): `vertices` float32 (V, 3), metres in the vehicle frame; `faces` int32 (F, 3), vertex indices; `face_part` int32 (F,), index into `vehicle.parts`; `face_zone` int16 (F,), index into `vehicle.zones` (−1: no zone). Absent when the project has no vehicle body. |
| `thumb.png` | a picture of the vehicle and rig for the start window. Optional. |

Vantage writes the archive to a temporary file next to the target and renames it into place, so a crash never leaves
half a project. A reader should refuse files over 2 GB and must open `mesh.npz` with `allow_pickle=False`. Vantage also
refuses a part that says it unpacks to more than a project holds (`project.json` 256 MB, `mesh.npz` 1.5 GB with the
arrays inside it, `thumb.png` 32 MB), before unpacking it, and mesh arrays that do not make a mesh (a face naming a
vertex that does not exist, a vertex that is not a finite number, `face_part` or `face_zone` not one per face).

Reading a project without Vantage:

```python
import io, json, zipfile
import numpy as np

with zipfile.ZipFile('rig.vantage') as z:
    project = json.loads(z.read('project.json'))
    mesh = np.load(io.BytesIO(z.read('mesh.npz')), allow_pickle=False) if 'mesh.npz' in z.namelist() else None

variant = next(v for v in project['variants'] if v['uid'] == project['active'])
for cam in variant['cameras']:
    print(cam['tag'], cam['x'], cam['y'], cam['z'], cam['yaw'], cam['pitch'], cam['roll'])
```

## Conventions

- **Vehicle frame**: ISO 8855: x forward, y left, z up; metres; origin at the centre of the rear axle, on the ground.
  Every position in the file is in this frame. `frame` and `custom_origin` only choose the origin the app shows and
  exports in (`rear_axle`, `front_axle`, `front_bumper`, `centre`, `custom`); the file always stores rear-axle
  coordinates.
- **Orientation**: yaw, pitch, roll in degrees, applied as intrinsic Z-Y-X rotations, **pitch positive down** (a
  camera pitched 30° looks 30° below the horizon). With yaw = pitch = roll = 0 a camera's optical axis points along +x;
  its OpenCV optical frame (x right, y down, z forward) is `BODY_TO_OPTICAL · Rᵀ` with `R = rot_zyx(yaw, pitch, roll)`
  (`vantage/core/mathutil.py`). A lidar's or radar's own frame is x forward, y left, z up (REP 103) at its optical
  centre, turned the same way.
- **Units**: metres for positions and lengths unless the key says otherwise (`_mm`, `_cm`, `_deg`, `_px`, `_um`, `_w`,
  `_g`, `_hz`, `_mbps`, `_gbps`); degrees for angles; seconds since 1970-01-01 UTC for times (`created`, `saved_at`,
  the log). `units` is only the unit the app displays.
- **Pixels**: OpenCV coordinates, pixel centres on integers (the centre of a 1920-pixel-wide image is x = 959.5).
- **uids**: cameras, sensors, variants, boards, obstacles and rig parts carry a `uid`, ten random hexadecimal digits.
  They are identities other entries refer to (a camera's `link_uid`, a variant's seam keys `uidA|uidB`, `active`,
  settings that name a variant); they carry no meaning and differ every time a sample or template is created.
- **Tags**: a camera's or sensor's `tag` (`F`, `ML`, `L1`, `RD3`) is its short name, unique within its variant; files
  Vantage exports name sensors by tag.

## Versioning

`format` is always `"vantage"` and `version` is the format's number: 2 now, 1 from Vantage 0.1 to 0.10. Vantage adds
fields without changing the version and reads files tolerantly:

- a missing field takes its default, so files from older versions open as they were saved (an old project without
  sensors, rig parts or a study's settings gets none or the defaults);
- an unknown field is ignored, so a file from a newer version opens in an older one, without the newer fields;
- the component library is stored in full (`modules`, `lenses`, `sensor_models`); on reading, the entries saved in
  the file win over the built-in ones of the same id, and built-ins the file does not have are added. A project keeps
  the lens figures it was planned with even when a later Vantage revises its library.

`version` is raised only by a change an older reader would misread. Reading checks it
(`vantage.core.project.migrate`):

- **a newer format is refused**, not half read: *This project was written by a newer Vantage (project format 3; this
  version reads up to format 2): update Vantage to open it.* (Vantage up to 0.10 did not check the number and opens a
  newer file on the tolerance above.)
- **an older format is migrated** on reading, one format at a time (`MIGRATIONS`: format *n* → the function that makes
  its document a format *n* + 1 document); the file itself changes only when it is saved. A file without a `version`
  reads as format 1.

| format | since | what changed | migration from the one before |
|---|---|---|---|
| 1 | 0.1 | | |
| 2 | 0.11.0 | the compute record (`ecu`) names its **platform** and may hold the project's own platforms and further compute **units**; a camera's `port` counts through the units in order (see *The ecu* below and [compute-platforms.md](compute-platforms.md)) | `ecu` gains `platform` `""`, `platform_synced` `""`, `platforms` `{}`, `units` `[]`: the first unit on the default platform with the record's own figures, which is what format 1 meant. Nothing a format 1 file reports changes, except that its `ports` now count: format 1 always laid out 8 ports on two deserializers whatever `ports` said |

Reading is strict about shape and numbers, so that a hand-edited file fails with what to fix:

- a part of the wrong shape (a list where an object belongs, `null` for `roi`, text for `variants`) raises
  `ValueError` naming it: *project.json: variants[0].cameras must be a list, not an object*;
- a camera's or sensor's number written as text (`"x": "1.25"`) is converted; anything that is not a number raises
  `ValueError` naming the camera and the field: *Camera 'F': x must be a number, not 'left'*. A camera's number must be
  finite and its `port` and `slot` whole; a sensor's number that is not finite takes its default;
- a lens's `focal_mm` and a module's `width_px`, `height_px` and `pixel_um` must be positive numbers (whole for the
  sizes), else `ValueError` names the lens or module; a lens's `kb`, `sheet_fov` or `pp_offset_px` that is not a list
  of numbers of the right length, and an `aspect` that is not positive, take their defaults; a `measured` sample that
  is not a pair of numbers is dropped;
- settings take their default where a hand-edited value cannot be used: `analysis.cell_m` that is not a positive
  number, a density or tolerance that is not a finite number ≥ 0, a study's settings that are not an object, an `roi`
  distance that is not a finite number ≥ 0 or a word that is not one of its choices (a polygon corner that is not a
  pair of numbers is dropped). The analysis refuses a ground grid of more than 8 million cells (about 2 GB) with what
  to change, rather than run out of memory.

The schema is strict (an unknown key is an error) so that it documents every field Vantage writes; it describes
format 2.

## project.json

### Top level

| key | type | meaning |
|---|---|---|
| `format`, `version` | string, integer | `"vantage"`, 2 (required; see *Versioning*) |
| `name` | string | the project's name |
| `created`, `saved_at` | number | creation and save times |
| `vehicle` | object | the vehicle (below) |
| `modules`, `lenses`, `sensor_models` | objects by id | the component library |
| `variants` | array | rig layouts; `active` is the uid of the one shown when the project opens |
| `roi` | object | the ground region the coverage figures are computed on |
| `analysis` | object | analysis settings and every study's settings |
| `targets`, `target_settings` | array, object | calibration boards on the ground and the defaults for new ones |
| `obstacles` | array | poles and other standing objects around the vehicle |
| `rig` | array | solids of the data-collection rig (racks, masts, enclosures) |
| `ecu` | object | the computer the cameras connect to |
| `photos` | object | reference photos of the vehicle fitted to the body |
| `frame`, `custom_origin`, `units` | | display and default export frame; display units |
| `streams` | object | live-stream source per camera tag |
| `fleet` | object | vehicles built to this design and their calibrations |
| `hardware` | object | custom rig hardware (compute, recorder, switch, time server, converter) and the item selected per role |
| `install_guide` | object | the install guide's boards on stands and its settings |
| `log` | array | the last 400 history entries `[time, kind, text]` |

### vehicle

`name`, `spec_name` (model name as shown), `template` (the vehicle-library id of a template body or of a downloaded library model, e.g. `lincoln_mkz_2017`; `tigor`; older files' `sedan`, `suv` … name library vehicles; else empty), `source` (the
imported file's path on the computer it was imported on, or `template:<key>`), `import_units` (`m`, `mm`, `cm`, `in`),
`import_up` and `import_forward` (the imported model's axes, `±X`, `±Y`, `±Z`), `occluder_target` (triangles the body
is simplified to for occlusion), `imported_tris`, `wheel_centres` (`FL`, `FR`, `RL`, `RR` → [x, y, z] m), `spec`
(datasheet dimensions in metres: `Length`, `Width`, `Height`, `Wheelbase`, `Ground clearance`), `landmarks` (named
points on the body, m), `parts` and `zones`.

A **part** groups body triangles (`face_part` in `mesh.npz`): `name`, `material` (as imported), `alpha` (opacity),
`color` (RGB 0–1), `role` (`occluder · mountable`, `occluder · not mountable` for glass, `wheels`, `ignored`), and
optionally `surface` and `surface_mm`, the surface material class and its thickness for the radar fascia study.
A **zone** is a painted mount area (`face_zone`): `name`, `kind` (`allowed`, `forbidden`), `auto`.

### The component library

A **module** (camera module): `id`, `name`, `vendor`, `sensor`, `width_px`, `height_px`, `pixel_um` (pixel pitch,
µm), `optical_format`, `interface`, `fps`, `hw_sync`, `size_mm` [w, h, length], `weight_g`, `cables_m` (lengths
offered), `power_w`, `shutter`, `dynamic_range_db`, `ip_rating`, `temp_c` [min, max], `chroma`, `url`, `builtin`,
`note` (where the figures come from), `modality` (what it senses: `rgb`, the default; `nir`; `lwir`, a thermal camera,
8–14 µm; `event`, a neuromorphic sensor) and `modality_params` (a thermal or event module's datasheet figures: NETD,
band, f-number and transmission, or contrast threshold and latency; read by `thermal_ir.py` and `event_camera.py`).
Any module's `modality_params` may hold `readout_ms`, its rolling-shutter readout time from first row to last, which
no library module states: the motion-and-shutter study uses it in place of its assumed setting (`motion_blur.py`).
A module may list `modes`, its readout modes besides the full frame (`sensor_modes.py`): each has `id`, `label`,
`width_px`, `height_px`, `x0_px`, `y0_px` (the window's origin on the full frame, full-frame pixels), `scale` (1: a
crop at the full frame's pixel size; 2: 2 × 2 binning), `fps` (0: the module's) and `source` (where the mode comes
from and what is assumed). The key is written only when there are modes; the full frame is always the mode `""` and
is not listed. The built-in STURDeCAM31 has the `1080` mode (1920 × 1080, rows 228–1307: a centred window, assumed).
An older file's unedited copy of a built-in module gains the library's modes when it is opened.

A **lens**: `id`, `name`, `label`, `module_id` (the module it was characterised on, empty: any), `focal_mm`,
`f_number` (0: not given), `focus_near_m` (0: not given), `focus_far_m` (null: infinity), `projection`
(`rectilinear`, `equidistant`, `equisolid`, `stereographic`, `orthographic`, or `kannala_brandt` with `kb` = k1..k4),
`sheet_fov` [H, V, D] degrees, `max_half_deg` (the image circle's half angle; 0: from the diagonal), `pp_offset_px`
(principal point offset from the sensor centre, px), `aspect` (fy / fx), `measured` ([θ°, image height mm] samples the
model was fitted to), `fit_rms_px`, `builtin`, `note`. A `rectilinear` lens may also carry `radtan`: OpenCV's radial
and tangential terms [k1, k2, p1, p2, k3] (the plumb-bob model of an OpenCV, ROS or KITTI calibration). The key is
written only when a term is not zero, so files of lenses without them are unchanged; a file without it reads as no
distortion. `maker` (who makes the lens) and `module_weight_g` (the camera's weight with this lens fitted, g, when the
source states it per lens; 0: the module's `weight_g`) are written only when set; an older file's copy of a built-in
lens takes them from the library when it is opened. `pp_offset_px` is always stated on the module's full frame.

A **sensor model** (lidar, radar, GNSS antenna, IMU): `id`, `name`, `kind`, `vendor`; lidar: `scan` (`spinning`,
`solid`, `nonrepetitive`), `channels`, `v_min`/`v_max` or measured `beams` (elevations, °), `h_fov`, `h_res`,
`rate_hz`, `rotation` (`cw`, `ccw` seen from above), `points_per_s`, `bytes_per_point`; ranges `range_m` (lidar: on a
10 % target; radar: on a 10 m² car), `range_max_m`, `range_min_m`; radar: `zones` [[range m, azimuth half-angle °,
elevation half-angle °]], `data_mbps`; GNSS: `mask_deg`, `lna_gain_db` (the antenna's LNA gain, dB; 0 if not stated); IMU/INS: `antennas`, `heading_sigma_deg` at
`heading_baseline_m`, `pos_sigma_cm`, `attitude_sigma_deg`, noise densities `accel_noise_density` (m/s²/√Hz),
`accel_random_walk` (m/s³/√Hz), `gyro_noise_density` (rad/s/√Hz), `gyro_random_walk` (rad/s²/√Hz); and for all:
`interface`, `time_sync`, `size_mm`, `optical_z_mm` (optical centre above the base), `power_w`, `builtin`, `note`, `url` (the maker's page or datasheet);
`ranging` (empty: the usual pulsed lidar or radar; `fmcw`: a coherent FMCW lidar; `mimo`: a 4D imaging radar) and
`params` (that ranging model's datasheet figures: chirp, wavelength, velocity resolution, or the virtual array; read by
`fmcw_lidar.py` and `imaging_radar.py`). A lidar's `params` may also hold `scan_pattern`, its scan pattern as data
(`lidar_patterns.py`; [keys](lidar-scan-patterns.md#describing-a-pattern)): `kind` (`rings`, `rosette`, `raster`),
`integration_s`, `seed`, `generic`, `sources`; rings: `az_offsets_deg` (per channel, lowest beam first); rosette:
`fov_deg`, `rotor_hz` [f1, f2], `deflection_deg` [δ1, δ2], `phase_deg`, `points_per_s`; raster: `lines`,
`bidirectional`, `sine`, `interlace`, `duty`, `flash`, `points_per_s`. Without it a lidar scans even rings, as before.
Library figures are the makers' stated values, as each entry's `note` and `url` say (a figure a maker does not state is 0 or blank).

### variants

A **variant** is one rig layout: `uid`, `name`, `note`, `cameras`, `sensors`, `seams` (manual stitching seams:
`"uidA|uidB"` → azimuth in degrees about the body centre, counter-clockwise from +x), `blend_m` (seam blend width, m),
`created`.

A **camera**: `uid`, `tag`, `name`, `location`, `slot` (colour, 0–7), position `x`, `y`, `z` (its optical centre, m)
and `yaw`, `pitch`, `roll` (°), `module_id`, `lens_id`, `port` (its camera port, 0: unassigned; 1–8 on the default platform, counted through the
compute units in order when there are several: the first unit's ports, then the second's), `sync` (trigger line
A–H), `cable_m`, `standoff_mm` (optical centre off the surface), `bracket`, `snap_normal`, `locked`, `visible`,
`link_uid` (the mirrored partner), `route_extra_m`, `route_note`, and `calib`: the unit's own lens calibration (empty:
the library lens) with `model`, `width`, `height`, `fx`, `fy`, `cx`, `cy` (OpenCV pixels), `k` (Kannala–Brandt k1..k4,
the OpenCV fisheye model), `rms_px`, `serial`, `source`, `views`, `date`, and `unit_id` when the calibration names
the unit on the camera's printed label (`camera_labels.py`; absent in older files). A calibration overrides the lens
model.
`mode_id` is the module's sensor mode the camera records in (`""` or absent: the full frame) and `mode_y0_px` the
crop window's first row on the full frame (−1 or absent: the mode's own `y0_px`); both are written only when set. A
calibration may be made at the full frame or in the camera's mode (either scaled by a whole-image factor): it is mapped
through the mode's window; one whose size fits neither is not used (the Issues list says so).

A **sensor**: `uid`, `tag`, `name`, `kind` (`lidar`, `radar`, `gnss`, `imu`), `model_id`, position `x`, `y`, `z` (its
optical centre; a GNSS antenna's phase centre; an IMU's axis origin) and `yaw`, `pitch`, `roll`, `phase_deg` (a
spinning lidar's azimuth at the top of each sync period, in [0, 360)), `port` (free text; with several compute units
it names the sensor's unit at its start: `2:eth1`, `U2:eth0` or the unit's name and a colon, else the first unit),
`visible`, `locked`.

### roi

`mode` (`offset`: a band `distance` metres around the body, `measured_from` the `outline` or the `bbox`, with `round`
or `square` `corners`; `polygon`: the ground `polygon` [[x, y], …] m), `exclude_under_body`.

### analysis

`cell_m` (ground grid cell, m), `min_density` and `target_density` (px/cm), `obstacle_mode` (`ground`, or the height
checked: `pole05`, `pole10`, `child`), `tol_deg` and `tol_mm` (mounting tolerance), `load_cases` ([name, front axle
drop mm, rear axle drop mm]), `live` and `heatmap` (view settings), and one object per study, empty for its defaults:

| key | study (module in `vantage/core/`) |
|---|---|
| `bowl` | 3D surround-view bowl (`bowl.py`) |
| `volume` | blind volume (`volume.py`) |
| `guidelines` | parking guidelines (`guidelines.py`) |
| `stitched` | objects in the stitched view (`stitched_objects.py`) |
| `assistant` | the assistant's project brief |
| `perception` | perception range (`perception.py`) |
| `sensor_coverage` | lidar and radar coverage (`sensor_coverage.py`) |
| `timing` | sync and timing plan (`timing.py`) |
| `recording` | recording budget (`recording.py`) |
| `gnss` | GNSS and IMU (`gnss.py`) |
| `power` | power budget (`power.py`) |
| `compute_links` | compute and links (`platforms.py`): `warn`, the share of a link, CSI-2 output, Ethernet port or disk above which it is flagged (0.8) |
| `exposure` | sun glare and dirt (`exposure.py`) |
| `brackets` | mount brackets (`brackets.py`) |
| `dataset` | sample dataset (`dataset.py`) |
| `lidar_calib` | lidar–camera calibration (`lidar_calib.py`) |
| `drivelog` | drive-log check (`drivelog.py`) |
| `requirements` | requirements scorecard (`requirements.py`) |
| `housings` | housings in view (`housings.py`) |
| `asbuilt` | as-built check (`asbuilt.py`) |
| `suspension` | suspension and loads (`suspension.py`) |
| `critical` | critical targets (`critical.py`) |
| `terrain` | road and body motion (`terrain.py`) |
| `observability` | calibration observability (`observability.py`) |
| `materials` | materials, glass and wipers (`materials.py`) |
| `weather` | weather and night (`weather.py`) |
| `harness` | cable harness (`harness.py`) |
| `automation` | what to regenerate on a change (`automation.py`; never a command: commands stay on the computer) |
| `sim` | simulator runs (`simrig.py`, `vantage/sim/`) |
| `experiments` | designed experiments, sensitivity and uncertainty (`experiments.py`) |
| `detection` | detection quality per rig on simulated drives (`detection_eval.py`) |
| `campaign` | simulation campaigns: injected faults, weather sweeps, rig comparisons (`simcampaign.py`) |
| `critical_carla` | critical targets placed as CARLA scenes (`critical_carla.py`) |
| `splat` | log replay through a proposed rig: Gaussian-splat scenes from recorded drives (`splat_reproject.py`) |
| `thermo_vib` | thermal warping of the rig and road-induced vibration (`thermo_vib.py`) |
| `clock_tree` | the hardware clock tree (PPS, gPTP, FSYNC) and its timing faults (`clock_tree.py`) |
| `diff_optim` | gradient refinement of the camera poses and seams (`diff_optim.py`) |
| `online_calib` | targetless self-calibration over a recorded drive (`online_calib.py`) |
| `isp` | auto-exposure metering masks and HDR / photometric seams (`isp_photometrics.py`) |
| `calib_coach` | the live calibration coach on the Live rig page (`calib_coach.py`) |
| `rig_perception` | 3D detection per class and region around the car (`rig_perception.py`) |
| `redrive` | re-shot drives through a proposed rig and data reuse (`redrive.py`) |
| `designer` | the design agent: requirements to trade-off rigs (`rig_designer.py`) |
| `perf_model` | the learned rig-performance model (`perf_model.py`) |
| `foundation` | open-vocabulary detection and depth range (`foundation_range.py`) |
| `robust_perception` | tolerances carried through to detection (`robust_perception.py`) |
| `risk_coverage` | coverage weighted by where hazards appear (`risk_coverage.py`) |
| `fleet_twin` | calibration drift across the fleet over time (`fleet_twin.py`) |
| `thermal` | LWIR cameras: pedestrian contrast at night (`thermal_ir.py`) |
| `event_camera` | neuromorphic sensors: event rate, blur, tunnel exits (`event_camera.py`) |
| `fmcw` | coherent FMCW lidar: Doppler, sun, cross-talk (`fmcw_lidar.py`) |
| `imaging_radar` | 4D MIMO radar: array, sidelobes, cavity ghosts (`imaging_radar.py`) |
| `neural_replay` | 3DGUT, walkers, lights, relighting in log replay (`neural_replay.py`) |
| `ego_composite` | the user's body composited into CARLA streams (`ego_composite.py`) |
| `usd_export` | OpenUSD rig export settings (`usd_export.py`) |
| `framing` | extrusion framing, cut lists, STEP (`framing.py`) |
| `fea` | tetrahedral modal analysis of the roof structure (`fea.py`) |
| `aero` | drag, range loss, vortex shedding of the rig (`aero.py`) |
| `trigger_fw` | trigger-box firmware from the sync plan (`trigger_firmware.py`) |
| `edge_daemon` | the in-car watchdog's configuration (`edge_daemon.py`) |
| `thermal_intrinsics` | focal drift per °C from temperature sweeps (`thermal_intrinsics.py`) |
| `sotif` | ISO 21448 triggering conditions and the ODD bound (`sotif.py`) |
| `cleaning` | washer nozzles, air knives, heaters on the rig (`cleaning.py`) |
| `resolution` | effective resolution: the slant of the ground and the system MTF (`resolution.py`) |
| `motion` | motion blur at speed and rolling-shutter effects (`motion_blur.py`) |
| `lidar_patterns` | lidar scan patterns: points on a target, line gaps, field coverage (`lidar_patterns.py`) |
| `traffic` | traffic occlusion: neighbouring vehicles as occluders, what the rig keeps per scene (`traffic_occlusion.py`) |
| `stitch360` | the 360 video stitch: horizon, up and down, sphere, sampling and seams of a panorama (`stitch360.py`) |
| `mast360` | the 360 camera on its mast: heights, clearance, tube, GNSS mask and the printable parts' figures (`Mast360Settings` in `mast360.py`; `x_m`, `y_m`, `base_z_m`, `yaw_deg`, `sep_m`, `body_above_m`, `tube_od_mm` are `null` for the unit's own) |
| `stitch_views` | the live stitcher's views: the 360 panorama and the 3D bowl views it builds remap tables for (`stitch_views.py`) |
| `copilot` | the Copilot's approval records: the plans the user approved and their runs (`vantage/assistant/copilot.py`) |
| `assistant_log` | the design log: decisions, rejected ideas, constraints and notes the assistant remembers (`vantage/assistant/memory.py`) |

Each module's settings class (its `from_dict`) reads its object tolerantly: unknown keys are dropped, numbers clamped
to the module's `LIMITS`, missing ones defaulted.

The round-14 studies' objects (each empty in older files: every field takes its default):

`analysis.rig_perception` (`RigPerceptionSettings` in `rig_perception.py`): `recordings` (each `path`, `rig`: the
first rig is the reference), `backend` (`lifted`, or `external:NAME`: a command kept in the user's own settings on
this computer, never in the file), `model` (the 2D detector), `views` (`fisheye` or `pinhole`) with `view_fov_deg`,
`view_pitch_deg`, `view_yaws`, `view_width`, `view_aspect`, `score` (the operating point), `match_m` (the centre
distance recall and the centre error are quoted at), `instants` (`all` or `keyframes`), `frame_step`, `max_range_m`
(0: the recordings' annotation range), `classes`, `group_nms_m`, the lift's `pitch_sigma_deg`, `yaw_sigma_deg`,
`box_px_sigma`, `min_triangulation_deg` and `fuse`, the bootstrap's `bootstrap`, `block_s`, `confidence` and `seed`,
`min_gt` and `min_objects` (a region with fewer is shown, never a finding), `cache` (`keep`, `read`, `off`: the 2D
detections in the recording) and `scene_set` (`set_id`, `variants`, `seeds`, `town`, `duration_s`, `traffic`,
`walkers`, `weather`, `out_dir`, `port`, `tm_port`).

`analysis.redrive` (`RedriveSettings` in `redrive.py`): `variant` (the proposed rig's uid), `t_start`, `t_end`,
`schedule` (`recorded` or `rate`) with `rate_hz`, `image_scale` (0: the drive's), `rolling_shutter`, `lidar`, `rosbag`,
`ground_truth` (`auto`, `always`, `never`), `jpeg_quality`, `keyframe_hz`, `conf_scale`, `error_budget` (grey levels),
`reuse_share`, `collect_share`, `sources` (`holdout`, `paired`, `loo`), `paired_drive`, `loo_camera`, `calib_views`,
`calib_pixels`, `bins`, `max_views`, `report_instants`, `val_frames`, `seed`. The drive itself is `analysis.splat`'s.

`analysis.designer` (`DesignerSettings` in `rig_designer.py`): `brief`, `documents` (each `tag`, `name`, `path`, `kind`,
`pages`, `sentences`, `problems`, `sha256`: the path stays in the file and never reaches an export), `requirements`
(each `item`: a scorecard row, `source`: the sentence's id, page and quote, `accepted`, `origin`), `constraints`
(`kind`, `op`, `value`, `unit`, `priority`, `text`, `source`, `accepted`, `origin`), `not_checkable`, `rejected`,
`extraction` (`method`, `model`, `usage`, `seconds`, `documents`, `notes`), `prices` (yours: `module:<id>`,
`lens:<id>`, `sensor:<id>` → price) and `currency`, `options`, `evaluations`, `budget_s`, `seed`, `axes`,
`vary_lenses`, `vary_count`, `vary_lidar`, `vary_radar`, `placement`, `reference_seeds`, `accepted` (the options
created: `option`, `variant`, `variant_uid`, `date`, `why`) and `approvals` (the approval records of large change sets).

`analysis.perf_model` (`PerfModelSettings` in `perf_model.py`): `classes`, `metrics`, the fit's `restarts`, `max_iter`,
`min_records`, `min_rows`, `sparse_n`, `inducing`, `cv` and `cv_max_folds`, `objective` (class → weight), `max_range_m`,
`kappa`, `mode` (`ei`, `std`, `ucb`) and `k` (active learning), `reference` (a variant uid), `detector`,
`store_in_project` (the perception records beside the project file instead of the user's data folder), `occlusion`,
`scene_effects` (random offsets per scene set and scene set × region), `town_effects` (also per town and town ×
region; off: the round-14 model), `seed`. The records and the trained model are not in the project file.

`analysis.foundation` (`FoundationSettings` in `foundation_range.py`): `source` (`recordings` or `sweep`), `recordings`,
`detectors`, `depth_model`, `opt_in` (models whose licence does not allow commercial use), `classes` (each `name`,
`query`, `coco`, `carla`, `categories`, `gt_classes`, `also`, `height`, `width`, `min_px`), `scores` (per model family),
`iou`, `iou_small`, `small_px`, `max_occluded`, `max_truncated`, `views` (`fisheye`, `pinhole`, `both`) with
`view_fov_deg`, `view_pitch_deg`, `view_yaws`, `view_width`, `view_aspect`, `depth_edges`, `abs_rel_max`,
`depth_min_px`, `frame_step`, `max_frames`, `cameras`, `bootstrap`, `confidence`, `seed`, `device`, `gpu_mem_gb`, and
the range sweep's `sweep_cameras`, `sweep_classes`, `ranges_m`, `offsets_deg`, `road_lateral_m`, `seeds`, `town`,
`weather`, `image_scale`, `duration_s`, `sweep_frames`.

`analysis.robust_perception` (`RobustSettings` in `robust_perception.py`): `recordings`, `mode` (`per_vehicle` or
`design`), the sources `mounting` (`mount_from`: `install`, `analysis`, `fleet_twin` or `custom`, with `mount_deg`,
`mount_mm`, `mount_dist`), `thermal` (`thermal_from`, `thermal_deg`, `thermal_mm`), `vibration` (`vib_from`,
`vib_body_deg`, `vib_heave_mm`, `vib_flex_deg`, `vib_flex_mm`) and `calibration` (`calib_from`, `calib_deg`,
`calib_mm`), the budget `samples`, `sobol_n`, `oat_samples`, `frame_step`, `bev_frame_step`, `max_slots`, `detect`,
`sobol_detect`, `score`, `iou`, `lift` (`contact` or `box`), `gate_m`, `gate_frac`, `seed`, `boot`,
`records_per_sample` and `bev3d` (also Rig perception's 3D metric on every build).

`analysis.risk_coverage` (`RiskSettings` in `risk_coverage.py`): `weight` (`frequency`, `cost`, `fatal`, `fyl`,
`ncap`), `dataset` (`swanson2019` or `najm2007`), `metric` (`resolved`, `seen`, `redundant`), `ttc_min`, `ttc_max`,
`ttc_samples`, `extended`, `cell_m`, `area_m`, `map_m`, `issue_min` (per class, the % below which the Issues list
flags it; not part of the result).

`analysis.thermal` (`ThermalSettings` in `thermal_ir.py`): `conditions` (`clear_night`, `fog`, `rain`, `hot_road`),
`params` (per condition id, edits of its preset: `t_air_c`, `rh_pct`, `t_road_c`, `sky`, `visibility_m`, `fog`,
`rain_mm_h`, `snow_mm_h`, `clo`, `ambient_lux`), `classes`, `criteria` (`dri` or `johnson`), `snr_min`, `lateral_m`,
`max_range_m`, `samples`, `skin_share`, `met_w_m2`, `air_speed`, `clothing`, `clothing_value`, `beam_model`
(`typical` or `r112_min`), `bg_reflectance`, `dark_current_e_s`, `assumed_f_number`, `assumed_transmission`, `windows`
(per camera uid its IR window: `none`, `ge_ar`, `ge`, `znse_ar`, `znse`, `chalcogenide_ar`). Without a saved
`lateral_m` the pedestrian stands on the kerb side of `analysis.weather.traffic` (−1.5 m right, +1.5 m left); a
saved `analysis.materials.wipers.drive` likewise, when missing, follows that traffic side (left: `rhd`), else `lhd`.

`analysis.event_camera` (`EventSettings` in `event_camera.py`): `speed_kmh`, `object_m`, `duration_s`, `render_scale`,
`max_step_px`, `max_frames`, `scene_white_cd`, `f_number`, `lens_transmission`, `threshold_pct`, `sigma_ln`,
`refractory_us`, `latency_us`, `shot_noise_hz`, `leak_hz`, `photoreceptor`, `bandwidth_mode`, `fifo_events`,
`erc_window_us`, `event_format`, `edge_contrast`, `exposure_ms`, `tunnel_pre_s`, `tunnel_post_s`, `tunnel_hz`,
`tunnel_scale`, `supersample`, `ae_tau_s`, `target_m`, `target_albedo`, `min_contrast`, `min_target_events`,
`window_ms`, `lamp_cd`, `activity_hz`, `evt3_bits`, `link_warn`, `rgb_tag`, `virtual_module`, `virtual_lens`,
`virtual_pitch_deg`, `virtual_offset_m`, `seed`. `bandwidth_mode` is `erc` (the readout drops events over its cap) or
`fifo` (it queues them); `event_format` is `EVT3.0`, `EVT2.1` or `EVT2.0`; the `virtual_*` keys place the virtual
event camera used when the rig has none; out-of-range values are clamped to `event_camera.LIMITS`.

`analysis.fmcw` (`FmcwSettings` in `fmcw_lidar.py`): `source`, `scene`, `ego_speed_kmh`, `yaw_rate_dps`, `walls`,
`recording`, `recording_tag`, `max_sweeps`, `counterpart`, `moving_mps`, `velocity_sigma_mps`, `max_rays`, `seed`,
`conditions`, `tof_reference`, `tof_wavelength_nm`, `tof_filter_nm`, `tof_aperture_mm`, `tof_ifov_mrad`, `tof_optics`,
`tof_receiver`, `tof_pde`, `tof_dcr`, `tof_qe`, `tof_excess_noise`, `tof_noise_e`, `tof_bin_ns`, `tof_adapt_deg`,
`target_reflectivity`, `scene_reflectivity`, `ground_reflectivity`, `p_false_ref`, `fmcw_eta`, `crosstalk_cars`,
`crosstalk_distance_m`, `crosstalk_lateral_m`, `crosstalk_rate`. `source` is `scene` (a scripted `urban` or `highway`
scene) or `recording` (a CARLA drive folder in `recording`, its lidar `recording_tag`); `counterpart` is the FMCW
model a time-of-flight lidar is evaluated as; the `tof_*` keys are the time-of-flight receiver's typical figures the
sun and cross-talk comparison uses.

`analysis.trigger_fw` (`FirmwareSettings` in `trigger_firmware.py`): `target`, `groups`, `width_us`, `latency_us`,
`active_low`, `rp_base_pin`, `rp_pps_pin`, `rp_selftest_pin`, `stm_board`, `stm_pins`, `stm_pps_pin`,
`stm_selftest_pin`, `jetson_chip`, `jetson_offsets`, `jetson_clock`, `sim_ppm`, `sim_jitter_ns`, `sim_seconds`,
`sim_drop_s`, `seed`, `jetson_seconds`. `target` is `rp2040`, `stm32f411`, `rust_rp2040` or `jetson`; `groups` is
`plan` (the sync plan's trigger lines) or `suggested`; the `sim_*` keys set the crystal error, PPS jitter, length and
PPS dropout of the check run here.

`analysis.edge_daemon` (`EdgeSettings` in `edge_daemon.py`): `sources`, `analysis_hz`, `analysis_width`, `knock_deg`,
`body_knock_deg`, `knock_z`, `baseline_s`, `window_s`, `hold_s`, `min_inlier_share`, `knock_enabled`, `raise_s`,
`clear_s`, `grace_s`, `http_bind`, `http_port`, `mqtt_host`, `mqtt_port`, `mqtt_topic`, `mqtt_user`, `webhook_url`,
`log_path`, `log_mb`, `gpio_backend`, `gpio_chip`, `gpio_line`, `gpio_path`, `service_user`, `python`, `config_path`,
`memory_mb`, `cpu_percent`, `health`. `sources` maps camera uids to their streams (passwords stay in the keyring);
`health` holds the stream-health thresholds; the `mqtt_*`, `webhook_url`, `log_*` and `gpio_*` keys set the alert
outputs.

`analysis.thermal_intrinsics` (`ThermalSettings` in `thermal_intrinsics.py`): `reference_c`, `degree`, `confidence`,
`warn_px`, `operating_lo_c`, `operating_hi_c`, `lens_material`, `housing_material`, `image_scale`, `mount_ecc_mm`,
`sweep_lo_c`, `sweep_hi_c`, `sweep_steps`, `views`, `scale`, `noise`, `seed`, and `sweeps` ({camera uid: [calibration
records with `temp_c`]}). `degree` is `auto`, `linear` or `quadratic`. A unit calibration (`Camera.calib`) may carry
`temp_c` and a `thermal` block (`model`, `reference_c`, `range_c`, `coeffs`, `sigma`, `degree`, `n`).

`analysis.imaging_radar` (`ImagingRadarSettings` in `imaging_radar.py`): `window`, `taylor_sll_db`, `taylor_nbar`,
`road`, `roughness_mm`, `polarisation`, `face_reflection_db`, `ghost_floor_db`, `max_range_m`, `link_snr_db`,
`link_loss_db`, `integration_ms`, `map_step_deg`, `tilt_max_deg`, `swap_model`, `classes`, `radars`. `window` is
`uniform`, `hann` or `taylor`; `road` is `none` or a measured 77 GHz surface (`asphalt_concrete`, `split_mastic`,
`low_noise_asphalt`, `concrete`); `swap_model` evaluates every radar as that imaging radar; `classes` lists each
class's `name`, `rcs_m2`, `height_m`, `span_m` and `source`.

`analysis.ego_composite` (`EgoSettings` in `ego_composite.py`): `live`, `paint`, `carla_car`, `neighbours`,
`inpaint_px`, `shadows`, `heading_step_deg`, `depth_test`, `lidar`, `ground_truth`, `keep_rosbag`, `jpeg_quality`,
`drive`, `out_dir`. `live` composites the project's body into the live CARLA streams; `carla_car` is `inpaint` or
`invalid` (what fills CARLA's own car where the body does not cover it); `drive` and `out_dir` are the recorded drive
last composited and its copy.

`analysis.usd_export` (`UsdSettings` in `usd_export.py`): `body`, `rig`, `housings`, `cameras`, `lidars`, `radars`,
`rf`, `ncore`, `splats`, `max_splats`, `decimate_tris`, `name`. `splats` is a log replay's cache folder whose
Gaussians go in as a USD ParticleField; `ncore` also writes the rig as an NCore V4 store.
`analysis.asbuilt.exact_body` traces the planned body exactly in the as-built check.

`analysis.neural_replay` (`NeuralSettings` in `neural_replay.py`): `projection`, `lidar_opacity`, `lidar_steps`,
`lidar_lr`, `walkers`, `body_model`, `smpl_path`, `smpl_accept`, `keypoints`, `pose_model`, `walker_gaussians`,
`fit_steps`, `min_kp_score`, `min_walker_px`, `max_pose_crops`, `kp_sigma_rel`, `prior_weight`, `smooth_weight`,
`traffic_lights`, `light_source`, `min_light_px`, `relight`, `eval_instants`, `compare_projection`, `compare_walkers`,
`compare_lidar`, `real_reference`, `relight_conditions`, `gpu_mem_gb`, `seed`. `projection` is `ut` (the exact lens,
3DGUT; the default) or `ewa` (affine); `walkers` is `articulated` or `rigid`; `body_model` is `capsules`, `anny` or
`smpl` (your own file; `smpl_path` and `smpl_accept` are set only by you, never by the assistant);
`relight_conditions` lists `wet`, `night` and `snow`. An empty dict gives the defaults; the log replay before round 17
is `{"projection": "ewa", "walkers": "rigid", "traffic_lights": false, "lidar_opacity": false}`.

Its `relight` (`RelightSettings` in `relight.py`): `condition`, `method`, `strength`, `sun_az_deg`, `sun_el_deg`,
`wet_darkening`, `night_ambient_lux`, `exposure_lux`, `lamp_height_m`, `snow_rate_mm_h`, `read_noise`, `seed`,
`diffusion_steps`, `image_guidance`, `text_guidance`, `diffusion_px`. `condition` is `none`, `wet`, `night` or `snow`;
`method` is `physical` (the default) or `diffusion` (InstructPix2Pix: it can rewrite the scene, not for judging
detection).

`analysis.sotif` (`SotifSettings` in `sotif.py`): `stop_model` (`r157`, `r157_fsm`, `aashto`, `custom`), `target_kmh`,
`margin_m`, `classes`, `basis` (`two`, `any`, `cameras`, `lidars`, `radars`), `lane_half_m`, `odd` (the triggering
condition ids inside the ODD), `roads` (per condition id: `dry`, `wet`, `snow`, `ice`), `perception_s`, `reaction_s`,
`decel_g`, `jerk_ms3` (the custom model), `sun_min_share`, `dirt_min_score`, `fov_max_share`, `cleaning_min_cover`,
`ae_ev_per_s`.

`analysis.resolution` (`ResolutionSettings` in `resolution.py`; [method](effective-resolution.md)):
`target_height_m` (the height on the vertical surface, default 0.5), `wavelength_um` (0: by the sensor's band),
`assumed_f_number` (for a lens that states no aperture, default 2.0), `fill_factor` (pixel aperture over pixel pitch,
default 1), `defocus` (the defocus term, for lenses that state a focus range), `motion_blur_px` (smear during the
exposure, default 0), `criterion` (`mtf50` or `mtf10`: the level the MTF-limited density is quoted at),
`issue_density` (px/cm the findings test against; 0: the analysis's `min_density`), `issue_min_pct` (the share of the
ROI a finding needs, default 1).

`analysis.motion` (`MotionSettings` in `motion_blur.py`; [method](motion-and-shutter.md)): `speed_kmh` (50),
`yaw_rate_deg_s` (positive to the left, default 0), `vibration_deg_s` (RMS angular rate of every camera across its
optical axis, default 0), `vibration_from_study` (each camera's rate from the Thermal and vibration study instead),
`exposure_ms` (0: the Sync and timing study's exposure setting), `exposure_scene` (empty, or `low_sun`, `tunnel`,
`night`: the exposure the metering study settles on per camera), `readout_ms` (rolling-shutter readout, first row to
last; 0: the module's `modality_params.readout_ms`, else the Sync and timing study's readout setting),
`target_height_m` (0.5) and `target_speed_kmh` (5: a target crossing the line of sight), `object_height_m` (1.7: the
upright object whose skew is quoted), `fusion_range_m` (30: the lidar point of the projection error), `timestamp`
(`middle` or `start`: the row the frame's timestamp belongs to), `keep_pct` (90: the share of the cells a camera
passes when still that must keep passing), `skew_limit_px` (2), `issue_density` (0: the analysis's `min_density`),
`issue_min_pct` (1).

`analysis.lidar_patterns` (`LidarPatternSettings` in `lidar_patterns.py`; [method](lidar-scan-patterns.md)):
`target_width_m` (0.5) and `target_height_m` (1.7), `ranges_m` ([10, 25, 50, 100]), `bearing_deg` (from the lidar's
forward axis, default 0), `integration_s` ([0.05, 0.1, 0.2, 0.5, 1]), `frames` ([1, 2, 5, 10]), `coverage_cell_deg`
(0.2), `gap_range_m` (50), `starts` (5: start times the statistics are taken over), `as_model` (evaluate every lidar
as this sensor model; empty: its own), `min_points` (8) and `issue_range_m` (25: the finding's test).

`analysis.traffic` (`TrafficSettings` in `traffic_occlusion.py`; [method](traffic-occlusion.md)): `scenes` (of
`car_ahead`, `truck_alongside`, `bus_at_junction`, `parked_cars`, `stop_and_go`; default all five), `neighbours` (your
own boxes, the scene `custom`; each: `name`, `kind` (`car`, `truck`, `bus`, `motorcyclist`, `cyclist`, `pedestrian`,
`box`), `x`, `y` (the middle of its footprint, vehicle frame), `yaw` (degrees), `length`, `width`, `height` (default:
the kind's)), `lane_width_m` (3.5), `speed_kmh` (50) and `time_gap_s` (2: the car ahead's gap), `jam_gap_m` (2),
`junction_gap_m` (6), `kerb_gap_m` (0.5), `parked_pitch_m` (6), `extent_occlusion` (`on` or `off`: objects judged by
their extent or by their centre; default `on`), `ahead_m` (60), `behind_m` (30), `side_m` (15) and `cell_m` (0.25: the
ground map), `lidars` (also each lidar's ground), `issue_roi_loss_pct` (10) and `issue_region_loss_pct` (25: the
findings' thresholds).

`analysis.stitch360` (`Stitch360Settings` in `stitch360.py`; [method](stitch360.md)): `cameras` (the tags stitched;
empty, the default: the cameras of one module and lens whose axes spread round the car), `pano_width_px` (5760: 16 px
per degree), `centre_auto` (true: the panorama centre is the stitched cameras' centroid) and `centre_x`, `centre_y`,
`centre_z` (the centre otherwise, vehicle frame), `stitch_m` (where the stitcher sets its seams; 0, the default: far)
and `near_stitch_m` (3: the comparison), `distances_m` ([5, 10, 20, 50]: the seam table), `angles_deg` ([0, 45, 60]:
off-axis angles of the sampling), `object_height_m` (1.7) and `object_width_m` (0.5: the standing object), `blocking`
(true: the body, rig parts and housings block), `sphere_samples` (100000), `sky_min_deg` (30: a finding below it).

`analysis.stitch_views` (`ViewSpec` in `stitch_views.py`; [method](stitch360.md#stitching-the-panorama-live)):
`views`, a list of views, each `kind` (`pano`, `bowl` or `bev`), `name` (its export folder; made unique), `width`
and `height` (a panorama: 1024 to 7680 wide, 3840 by default, height half the width; a bowl view: 64 to 3840 each,
1280 × 720 by default) and `params`: for a panorama `blend_deg` (4: the blend across each seam), `pole_deg` (80: where
the cameras' sampling takes over towards the zenith and nadir), `surface` (`auto`, the default: `bowl` with a
vehicle body, else `sphere`; `bowl` projects onto `analysis.bowl` and the sphere above its rim, `sphere` onto the
sphere at the seam distance), and optionally `stitch_m` and `cameras` (else the 360 stitch study's); for a bowl view `preset` (`top`, `front`, `rear`, `left`, `right`, `front_left`,
`front_right`, `rear_left`, `rear_right`, or `custom`), `hfov_deg` (70; 90 for `top`), `projection` (`pinhole` or
`fisheye`), optionally `azimuth_deg`, `down_deg`, `distance_m` (the orbit) or `pose` (`x`, `y`, `z`, `yaw`, `pitch`,
`roll`: a custom virtual camera), and `car` (true: the shaded car over the body); for the bird's-eye view `res_m`
(0.02). Empty, as in older files: a 3840-wide panorama, the top view and the four corners.

`analysis.mast360` (`Mast360Settings` in `mast360.py`; [method](mast360.md)): `heights_m` ([0.3, 0.5, 0.8]: lens
centres above the mount surface) and `include_current` (true: the unit's own height too), `clearance_m` (2.10),
`clearance_matters` (true) and `clearance_margin_m` (0.02), where the unit is studied when it differs from the unit's
own or there is none (`x_m`, `y_m`, `base_z_m`, `yaw_deg`, `sep_m`, `body_above_m`, `tube_od_mm`; each `null` by
default: the unit's, else the rig centre and the proxy's figures), the tube (`tube_wall_mm` 2, `tube_modulus_gpa`
68.9, `tube_density_kg_m3` 2700: 6061-T6), `camera_mass_kg` (0.18, assumed), `min_mode_hz` (30, assumed),
`gnss_mask_deg` (10), the map and scan (`radius_m` 6, `cell_m` 0.05, `az_step_deg` 1, `el_step_deg` 0.1), and the
printable parts (`frame_od_mm`: the rig frame member's size, 0 = not known, no base clamp; `frame_shape` `round` or
`square`, `frame_axis_deg` 90, `part_wall_mm` 4, `socket_depth_mm` 30, `clamp_bolt` `M5` or `M4`, `pin_d_mm` 3.2,
`material` `ASA`). The 360 unit itself is not a separate record: its two cameras are the variant's `360A` and `360B`
(module `proxy360`, lens `proxy360_fisheye`, location `360 mast`), its mast and body are the project's rig parts whose
names start with `360 mast` and `360 camera body`.

Extent occlusion ([method](extent-occlusion.md)): `analysis.perception` may also hold `extent_occlusion` (`off`, the
default, or `on`: objects hidden by their extent instead of by their centre), `extent_min_visible` (0.5: the share of
an object a detector needs in view, assumed), `extent_cols` and `extent_rows` (5 and 8: the sample grid);
`analysis.risk_coverage` and `analysis.sensor_coverage` each have their own `extent_occlusion` switch and read the
three figures from `analysis.perception`. The keys are written only when they differ from the defaults.

`analysis.cleaning` (`CleaningSettings` in `cleaning.py`): `devices` (each: `id`, `kind` (`washer`, `air`, `heater`),
`product`, `target` (a camera or lidar uid), `side`, `standoff_mm`, `ahead_mm`, `aim_mm`, `azimuth_deg`, `window_mm`,
`reach_mm`, `exposed_mm2`, `length_mm`, `enabled`, `params` (the product's figures overridden)); the system: `pump`,
`pump_w`, `pump_flow_ml_min`, `tank_l`, `reservoir`, `shift_h`, `dirt`, `ambient_c`, `speed_kmh`, `wind_ms`, `ice_mm`,
`regime`, `event_s`, `max_obscured`, `heater_on_c`, `shed_ms`, `compressor_eff`, `air_event_s`, `min_cover`; `rates`
and `doses` (the dirt model's assumptions overridden).

`analysis.framing` (`FramingSettings` in `framing.py`): `main_profile`, `post_profile` (catalogue profile ids),
`joint` (`brackets` or `anchors`), `feet` (`rails` or `fixpoints`), `plate_mm`, `plate_margin_mm`, `min_plate_mm`,
`kerf_mm`, `stock_m`, `rail_inset_mm`, `frame_cameras`, `replaced` (the rig-part uids the frame stands for).

`analysis.fea` (`FEASettings` in `fea.py`): `mesh_mm`, `modes`, `bc` (`fixed` or `spring`), `k_foot_z`, `k_foot_xy`
(N/mm per foot), `zeta`, `plate_cells_mm`.

`analysis.aero` (`AeroSettings` in `aero.py`): `speed1_kmh`, `speed2_kmh`, `v_max_kmh`, `load_kmh`, `crosswind_ms`,
`air_c`, `pressure_kpa`, `cd_base`, `frontal_m2`, `mass_kg`, `battery_kwh`, `consumption_wh_km`, `crr`, `drive_eff`,
`aux_w`, `roof_speed_factor`, `lockin_band`, `zeta`, `use_frame`.

`analysis.fleet_twin` (`fleet_twin.py`): `settings` (`FleetTwinSettings`: `variant`, `horizon_days`, `false_alarm`,
`glr_window`, `min_step`, `risk`, `limit_source` (`auto`, `critical`, `analysis`, `fleet`, `user`), `user_mm`,
`user_deg`, `pool` (`sensor` or `kind`), `online_obs` (`segments` or `windows`), `tol_horizon_days`, `outlier_z`,
`as_of`, `watch_quiet_s`), `observations` (online self-calibration segments per vehicle and sensor, with their σ and
the plan they were measured against), `events` (rig-health drift: shown, never measured), `watch` (per vehicle id its
`folder` and `enabled`) and `seen` (the drives already read from a watch folder, each with its `id`: the drive's
identity without its path, so a drive renamed or moved into place is not read again).

`analysis.drivelog` (`DriveLogSettings` in `drivelog.py`): `path` (the bag or nuScenes folder last checked),
`variant_uid` (empty: the active variant), `camera_stamp` (what a camera's header stamp marks: `mid_exposure`,
`trigger`, `readout_end`), `lidar_stamp` (`auto`, `start`, `end`), `frames_per_camera` (2–200, default 20),
`tolerance_deg` (0.01–10, default 0.3), `search_deg` (0.2–5, default 2), `drop_factor` (1.05–10, default 1.5),
`freeze_frames` (an integer, 1–10000, default 3: this many repeats in a row of one image, identical content, make a
camera frozen, a fault; fewer are a warning), `sync_tol_ms` (0.05–100, default 2), `sync_sweeps` (5–5000, default
300) and `mappings` (per bag path, the topic → sensor tag edits; the last 20 logs are kept).

`analysis.experiments` (`ExperimentSettings` in `experiments.py`): `name`, `variant` (the uid of the variant varied;
empty for the active one), `factors` (each: `id`, `kind` — `camera`, `sensor`, `cameras` (every visible camera),
`roi`, `load_case` or `weather` —, `target` (a camera's or sensor's uid), `attr` (`x` `y` `z` `yaw` `pitch` `roll`,
`lens`, `model`, `distance`, `case`, `condition`), `mode` (`value` or `offset`), `lo`, `hi`, `levels`, `choices` (the
levels of a categorical factor), `dist` (`uniform`, `normal`, `truncnormal`) with `mean` and `sd`, `mirror` (the
mirror partner follows), `name`), `responses` (each: `metric` (a requirements metric id), `params`, `op` and
`target`), `design` (`factorial`, `oat`, `lhs`, `sobol`, `morris`, `montecarlo`), `samples`, `sobol_n`, `morris_r`,
`levels`, `morris_levels`, `seed`, `bootstrap`, `confidence`, `workers`.

`analysis.sim` (`SimSettings` in `simrig.py`, the CARLA run): `town`, `weather` (`project`: the selected weather
condition, `vantage:<id>` or a CARLA preset), `duration_s`, `traffic`, `seed`, `vehicle` (`auto` or a CARLA
blueprint), `camera_rate` (`lidar` or `module`), `image_scale`, `face_oversample`, `undistort`, `jpeg_quality`,
`exposure` (`metered`, the default since round 15: each camera metered once before the drive; `manual`; or
`histogram`), `exposure_target` (the mean 8-bit level `metered` aims at, 118), `exposure_ev` (a bias in EV), `keyframe_hz`, `channel_names` (`tags` or `nuscenes`),
`nuscenes`, `rosbag`, `lidar_noise_cm`, `drop_self_hits`, `max_lidar_channels`, `radar_points`, `tick_hz` (0: chosen),
`min_tick_hz`, `max_tick_hz`, `warmup_s`, `quality` (`Epic` or `Low`), `memory_gb` (the server's memory cap), `port`,
`tm_port`, `timeout_s`, `walkers` (pedestrians on CARLA's walker AI), `ground_truth` (`semantic`, `instance`,
`range`, `lidar_labels`: booleans, all on by default), `faults` (a list, each `tag` and `kind` — `rotation` with `deg`
[yaw, pitch, roll] in the sensor's own frame, `translation` with `m` [x, y, z] in the vehicle frame, `clock_offset`
with `ms`, `drop` with `rate` or `frames`, `freeze` with `from_s` and `to_s`, `range_bias` with `m` —; contracts in
`vantage/sim/carla_bridge.py`), `scenario` (`name` — `free_drive`, `lead_vehicle_brake`, `cut_in`,
`pedestrian_crossing`, `cyclist_crossing`, `parked` — and `params`, only the ones set), `actors` (an actors scene: each
`id`, `kind` — `child`, `pedestrian`, `cyclist`, `car`, `truck`, `traffic_light`, `sign`, `cone`, `barrier` or
`blueprint:<id>` — and `pose` `x`, `y`, `z` (m), `yaw` (°) in the vehicle frame), `spawn_point` (−1: a straight road
chosen by the seed). `traffic_source` (`carla` | `sumo`, default `carla`) says who drives the `traffic` vehicles;
`sumo` holds SUMO's settings: `net` (`auto`, `generate` or a `.net.xml` / `.sumocfg` path), `demand` (`count`:
`traffic` vehicles at once; `period`: one every `period_s` s, 0.1–60), `classes` (of passenger, evehicle, authority,
truck, motorcycle, bicycle), `tls` (`carla` | `sumo`: who runs the traffic lights), `binary` (`auto` or a path).
Unknown keys are dropped and numbers clamped (`vantage.sim.sumo_cosim.clean_sumo`). Where CARLA is installed and its
Python stay on the computer (the app's settings), never in the project; so do the live rig's cameras, render size and
served size.

`analysis.detection` (`DetectionSettings` in `detection_eval.py`): `recordings` (absolute paths of CARLA run folders
with ground truth, the first the reference, as `drivelog.path`), the detector — `model` (`yolox_s`, `yolox_tiny`,
`yolox_nano`, `yolox_m`; the model file itself is downloaded into the user's data folder, never into the project),
`input_px` (0: each image at its own size), `max_input_px`, `keep_score`, `nms_iou`, `max_dets`, `fuse_riders`,
`backend` (`cpu`, `opencl`; OpenCL is offered only when Vantage runs with the environment variable `VANTAGE_OPENCL=1`, since it otherwise keeps OpenCV's OpenCL off so that no process holds GPU memory), `threads` —, the matching — `score` (the operating point), `iou`, `iou_small`, `small_px`,
`min_px`, `min_pixels`, `max_occluded`, `max_truncated` —, `range_edges` (m), `height_edges` (px), `classes`,
`cameras` (tags; empty: every camera), `frame_step`, the pinhole views — `views` (`fisheye`, `pinhole`, `both`),
`view_fov_deg`, `view_pitch_deg`, `view_yaws`, `view_width`, `view_aspect` —, the statistics — `bootstrap`, `block_s`,
`confidence`, `seed`, `min_gt` —, and `cache` (keep the detections in each recording).

`analysis.campaign` (`CampaignSettings` in `simcampaign.py`; empty: the fault-detectability template fitted to the
active variant): `name`, `template` (`fault_detectability`, `weather_sweep`, `rig_ab`, `custom`), `variants` (uids;
empty: the active one), `seeds`, `weathers` (CARLA presets or `vantage:<condition>`), `scenarios` (each `name` and
`params`), `fault_sets` (each `kind` — as `analysis.sim.faults` —, `tags`, `axes` for rotations (`yaw`, `pitch`,
`roll`) and translations (`x`, `y`, `z`), `magnitudes` in degrees, centimetres, milliseconds, per cent of the frames or
seconds by kind, `signs` (`alternate`, `positive`, `negative`, `random`)), `clean` (a clean drive per seed and
setting), `multiplex` (one condition per sensor per drive), `base` (`analysis.sim` keys over the project's for every
drive), `evaluators` (of `drivelog`, `rig_health`, `asbuilt`, `detection`, `image_stats`, `returns`), `asbuilt_on`
(`none`, `clean`, `all`), `drivelog`, `health` and `detection` (those checks' settings over their defaults),
`target` (the detection probability a threshold is quoted at), `confidence`, `server` (`running`: one already on the
port; `own`: started and stopped by the campaign), `out_dir` (empty: the working folder's
`<project>/campaigns/<name>`), `max_drives`.

`analysis.critical_carla` (`CriticalCarlaSettings` in `critical_carla.py`): `town`, `weather`, `spawn_points` (a
list; −1: a straight road chosen by the seed), `seed`, `duration_s` (1–10), `image_scale` (0.1–1, default 0.5),
`frames` (1–20, the last frames of each drive measured), `group` (targets that no camera sees overlap share a drive),
`vehicle` (`auto` or a `vehicle.*` blueprint), `actors` (target uid → `auto`, `standin`, `none` or
`blueprint:<id>`).

`analysis.clock_tree` (`ClockTreeSettings` in `clock_tree.py`): `seed`, `runs` (1–400), `duration_s` (5–600),
`events` (a list of `{kind: pps_dropout|gm_loss|asymmetry|fsync_missed|fsync_late, t_s, dur_s, node, value}`;
`dur_s` 0 for a grandmaster lost for good, `value` ns of asymmetry or ms of lateness, `node` a node id such as
`deser:A`, `cam:<uid>`, `sensor:<uid>`), `nodes` (node id → {parameter: value}: only the user's edits over the
typical values; parameters `pps_ns`, `ppm`, `aging_ppb_day`, `servo_hz`, `policy` (`step`, `slew`), `step_us`,
`slew_ppm`, `priority`, `delay_ns`, `asym_ns`, `jitter_ns`, `sync_ms`, `fsync` (`locked`, `free`), `tick_us`,
`rephase_s`, `stamping` (`trigger`, `arrival`, `ptp`, `pps`, `host`), `host_us`, `latency_us`, `readout_ms`,
`exposure_ms`, `rate_hz`), `speed_kmh`, `yaw_rate_dps`, `surface` (`range`, `ground`), `range_m`,
`rows_compensated`, `threshold_px`, `time_budget_us`, `holdover_need_s`, `bmca_s`, `slip_ms`, `preset`. Missing or
bad values fall back to the defaults; the tree itself is built from the variant, the power budget (time server,
switch) and the sync plan each time.

`analysis.isp` (`IspSettings` in `isp_photometrics.py`, `vantage.isp/1`): `scenario` (the
page's scene: campaign | low_sun | tunnel | night), `metering` (mean_log | centre), `grid_cols`, `grid_rows`
(2–64, default 16), `weight_max` (15), `max_regions` (8), `horizon_margin_deg` (2), `mask_scale` (1 = sensor
resolution), the campaign's `day_step` (30 d), `minutes` (30) and `heading_step` (45°, when the Sun glare study's
headings are uniform), the photometry (`ground_albedo` 0.12, `body_albedo` 0.3, `turbidity` 3, `glare_k` 1,
`veil_index` 0.02, `flare_margin_deg` 10), the camera (`f_number` 0 = the lens's, `iso_base` 100, `max_gain_db` 30,
`max_exposure_ms` 0 = the frame period, `ae_target` 0.18, `output_gamma` 2.2, `hdr_exposures` 3, `hdr_ratio` 16),
the scenes (`low_sun_el_deg` 8, `tunnel_sun_el_deg` 40, `exit_m` 3, `tunnel_width_m` 10, `tunnel_height_m` 5.5,
`interior_cd` 5, `wall_cd` 3, `night_condition` 'night_lit') and the limits (`seam_limit_ev` 1, `body_limit` 0.3).
Missing keys take the defaults; numbers are clamped; unknown keys are dropped.

`analysis.calib_coach` (`CoachSettings` in `calib_coach.py`): `mode` (`lens`, `lidar`), `camera` and `lidar` (tags;
empty: the first visible camera, the camera's best lidar partner), the lens board (`cols`, `rows`, `square_mm`),
`pixel_sigma` and `need_deg` / `need_mm` (0: from the calibration observability settings, the scorecard or the
lidar–camera tolerances), `near_m` / `far_m`, `low_m` / `high_m` (board centre height), `max_tilt_deg`,
`min_square_px` (0: the observability settings'), `criterion` (`weakest`, `d_optimal`), `dup_m` / `dup_deg`,
`sharp_min`, `detect_hz`, `max_views`, `technician` (`coached`, `random`), `jitter_m` / `jitter_deg`, `random_runs`,
`seed`. Missing or bad values fall back to the defaults.

`analysis.diff_optim` (`DiffSettings` in `diff_optim.py`, `vantage.diff_optim/1`): `start` (`variant` | `pareto`),
`candidates` (Pareto candidates refined when none is selected, 1–5, default 3), weights `w_blind` (per m² blind, 1.0),
`w_density` (per m² seen below the minimum density, 0.25), `w_critical` (per unresolved critical target, 0.5),
`w_seam` (per critical target or obstacle near a seam, 0.1), limits from the start pose `max_move_mm` (per axis, 50),
`max_turn_deg` (yaw and pitch, 8), `max_roll_deg` (3), `move` (positions free, true), `seams` (seam angles as
variables, false), `seam_span_deg` (15), `sample_cell` (m, 0.10), `stages` (4), `sharp_end` (0.1), `iterations` (per
stage, 40). Read tolerantly: unknown keys dropped, numbers clamped, junk falls back to the default. Results are not
saved in the project; "Add as variant" adds a variant (manual seams when seam angles were variables).

`analysis.thermo_vib` (`ThermoVibSettings` in `thermo_vib.py`): `date` (ISO date; empty: the exposure campaign's day
with the highest noon sun), `heading_deg` (clockwise from north, or null for the worst of 12), `t_cal_c` (the
calibration garage, −30-45, default 15), `t_max_c` (the day's peak air, −20-60, default 45), `daily_range_c` (0-30,
default 12), `peak_hour` (10-18, default 15), `air_kmh` (airflow over the rig, 0-200, default 30), `material`
(`al6061`, `stainless`, `cfrp`), `finish` (`black_anodised`, `clear_anodised`, `bare`, `white_paint`), `roof_paint`
(`white`, `silver`, `colour`, `black`), `albedo` (0-0.9, default 0.2), `feet` (`sliding` or `clamped`), `tol_source`
(`install`, `observability`, `custom`), `tol_deg` (0.001-10, default 1) and `tol_mm` (0.01-100, default 10) for
`custom`, `px_limit` (a pair's drift in px, 0.05-20, default 1), `range_m` (the parallax range, 1-200, default 10),
`road_class` (`A`-`H`, default `C`), `speed_kmh` (5-200, default 50), `zeta_body` (0.05-1, default 0.25),
`zeta_mount` (default 0.02), `zeta_printed` (default 0.05), `bump_h_mm` (5-300, default 80), `bump_len_m` (0.1-10,
default 0.6), `bump_kmh` (2-120, default 20), `joint_mm` (1-100, default 20), `cobble_class` (default `D`),
`cobble_kmh` (5-120, default 30), `sett_m` (0.05-0.5, default 0.12).

`analysis.splat` (`SplatSettings` in `splat_reproject.py`, `vantage.splat/1`): `drive` (path), `source` (`lidar` |
`ply`), `ply_path`, `ply_xyz` (m), `ply_ypr` (deg), `ply_scale`, `max_gaussians` (2000–300000, 300000), `voxel_m`
(0.05), `max_range_m` (80), `sweep_step` (1), `holdout_every` (8; 0 none), `dynamic` (`boxes` | `ignore`),
`colour_step` (2), `optimise` (true), `optimise_positions` (true), `iterations` (600), `time_budget_s` (120),
`train_scale` (0.25), `variant_a` (`recorded` or a variant uid), `variant_b` (a variant uid; empty: the active one),
`eval_instants` (12), `render_scale` (0.5), `rolling_shutter` (`module` | `off`), `lidar_min_opacity` (0.5),
`lidar_max_incidence_deg` (85), `lidar_depth` (`median` | `expected`), `detect` (true), `device` (`auto` | `cpu`),
`gpu_mem_gb` (≤ 3), `seed` (0), `min_psnr_db` (18), `val_frames` (48), `val_sweeps` (8), `export_ply` (true). Unknown
keys are dropped and numbers clamped on reading.

`analysis.online_calib` (`OnlineCalibSettings` in `online_calib.py`): `path` (the drive last calibrated),
`variant_uid` ('' = the active variant), `window_s` (10) and `stride_s` (10) seconds, `frames_per_window` (4),
`max_frames` (400 instants over the whole drive at most), `search_deg` (1.5, the per-window search), the measurements
`edges` (true), `outline` (false), `ground` (false), `fit_translation` (false), `lidar_state` (false: also estimate
the lidar's own rotation against the body), `walk_deg_per_min` (0.05), `huber_k` (1.5), `tolerance_deg` (0.3: a knock
beyond it is exit code 3), `min_step_deg` (0.1), `flex_min_deg` (0.1), `bic_margin` (6), `ground_range_m` (8), `tf_hz`
(10) and `seed` (0, the ground plane's RANSAC). Topic mapping edits and stamp conventions are the drive-log check's.

`analysis.copilot` (`vantage/assistant/copilot.py`): `plans`, the approval records of the plans the user approved
(newest last, at most 60), each `vantage.copilot_record/1`: `id` (the plan's, kept by its revisions), `version`,
`title`, `rationale`, `request` (the user's words that led to it), `provider` (`groq`, `claude`), `model`, `steps`
(each `kind` — `carla_run`, `campaign`, `detection`, `critical_carla`, `carla_live`, `experiment`,
`sample_dataset`, `study`, `export` —, `label`, `settings`: the full settings of the page that runs it as its settings
class keeps them, `sources`: per flat key where the value came from, `request`, `default`, `copilot` or `limit`, with
a reason, `warnings`, `notes`, `estimate`, and `settings_sha256` of `{kind, settings}`), `settings_sha256` of the
steps' `[{kind, settings}]`, `approved_utc`, `status` (`approved`, `running`, `done`, `failed`, `cancelled`) and
`runs` (each `started_utc`, `finished_utc`, `via`: `app`, `rerun` or `batch`, `status`, and per step `status`,
`message`, `output`, `summary`). A page's Run reached from a plan runs only when the record verifies (both hashes
match its steps) and its step's settings are exactly the page's; batch `--run-plan ID` runs one. The records are an
audit trail: undo never removes one, and the content hash leaves them out (their runs change as they run).

`analysis.assistant_log` (`vantage/assistant/memory.py`): a list (old files without it load with an empty log), each
entry `id`, `kind` (`decision`, `rejected`, `constraint`, `note`), `text` (at most 400 characters), `about` (camera or
sensor uids), `date` (YYYY-MM-DD), `source` (`user`, or `assistant`: proposed by the assistant and accepted by the
user) and optionally `changes` (each `camera`, `prop`, `delta` or `after`: the concrete change a decided or rejected
entry is about, so the assistant recognises it when it would suggest it again). Discarding a proposed change writes a
`rejected` entry. The user edits the log in the assistant panel (each edit one undo step). It is notes about the
design, not the design: the content hash leaves it out.

### Boards, obstacles, rig, ECU

A **target** (calibration board on the ground): `uid`, `name`, centre `x`, `y` (m), `yaw` (°), `pattern`
(`checkerboard`, `charuco`, `aprilgrid`), `rows`, `cols`, `square_mm`. `target_settings` holds the defaults for new
boards plus `cams_per_target` and `min_density`.

An **obstacle**: `uid`, `name`, `x`, `y`, `height`, `radius` (m).

A **rig part**: `uid`, `name`, `kind` (`box`: `length` along x, `width` along y, `height`; `cylinder`: vertical,
`radius`, `height`; `bar`: horizontal along y, `radius`, `length`), centre `x`, `y`, `z`, `yaw`, `occludes`,
`mountable`, `visible`.

The **ecu** (the rig's compute): `name`, `location`, `x`, `y`, `z`, `ports` (the first unit's camera ports),
`route_factor` (routing slack over the Manhattan length), `service_loop_m`, `link_gbps` (forward channel per camera
link), `csi_gbps_per_deser` (a deserializer's CSI-2 output), `bpp` (bits per pixel received, 16 = YUV 4:2:2),
`overhead` (blanking and protocol factor), and since format 2 its compute platforms
([compute-platforms.md](compute-platforms.md) has the model, the library and an example):

- `platform`: the first unit's platform, a library id (`jetson_agx_orin_gmsl2_2x4`, `drive_agx_orin_devkit` …) or one
  of the project's own; `""` is the default platform, the Jetson AGX Orin with 2 × 4-port GMSL2 that format 1 assumed.
- `platform_synced`: the platform whose figures `ports`, `link_gbps` and `csi_gbps_per_deser` were taken from; Vantage
  sets it. While it equals `platform`, a figure of the three that differs from the platform's is an edit (the Compute
  inspector, a project hardware item) and wins, for the first unit. When it does not (you wrote `platform` by hand and
  left the rest), the three are stale: the platform's figures apply, and the record takes them when it is read. So
  **to choose a platform in the file, set `platform` and nothing else.**
- `platforms`: the project's own platforms, id → `{name, short, vendor, deserializers: [{count, ports, link,
  link_gbps, csi_lanes, csi_gbps_per_lane, chip}], ethernet: [{count, gbps}], cpu, gpu, power_w: {idle, typical, max},
  storage: {nvme_slots, write_mb_s, interface}, basis: {figure: "datasheet: source" | "assumed: why"}, note}`. An id
  that is also in the library replaces the library's platform in this project.
- `units`: further compute units after the first (two recorders, say), each `{name, platform, location, x, y, z}`.
  Their camera ports follow the first unit's: with 8 ports on the first unit, the second's are 9, 10, ….

The power budget's compute power (`analysis.power.compute_w`) and the recording budget's sustained write
(`analysis.recording.write_mb_s`) are the platform's figures while the file does not hold them; a value in the file is
yours and wins.

### photos, streams, fleet, log

`photos`: `source` (the photos' folder or .zip on the computer that fitted them), `frames` ([`name`, `pose` 4×4
world-to-camera in OpenCV optical axes, `points` [[landmark, u, v]], `rms`]), the photo camera's `width`, `height`,
`f_px`, `cx`, `cy`, `k1`, the fit's `rms` and `method`, `solved_at`, `landmarks` (m) and `current` (the photo shown).

`streams`: camera tag → source (an RTSP/HTTP URL, a device, a file, `synthetic`). A URL never carries its password in
the file, nor does a URL inside a GStreamer pipeline (`rtspsrc location=…`): Vantage moves passwords to a private
store on the computer (`stream-credentials.json`, readable only by the user) and puts them back when it opens the
stream.

`fleet`: `vehicles` ([`id`, `name`, `vin`, `note`, `records`: measured poses of some sensors on one date, in the
vehicle frame]) and `settings` (`core/fleet.py`).

`hardware` (`core/hardware.py`): `items` (role → id → the item's spec: `name`, `vendor`, `url`, `note` and the role's
figures, e.g. a recorder's `write_mb_s`, `storage_tb`, `power_w`), `selected` (role → item id) and `replaced` (role →
`section.key` → the value the selection replaced, put back when it is cleared). Selecting an item writes its figures
into `ecu`, `analysis.power` and `analysis.recording`; the clock tree reads a switch's and a time server's timing
figures from it. Custom cameras, lenses and sensors go into `modules`, `lenses` and `sensor_models` with `builtin`
false.

`install_guide` (`core/install_guide.py`): `stands` ([`uid`, `name`, `x`, `y`, `z` the board's centre (m),
`yaw` the direction its printed face looks (deg), `rows`, `cols` (squares), `square_mm`, `parent` and `child` the tags
of the solved camera and the camera it ties to it]) and `settings` (the guide's `GuideSettings`: `need_deg`, `need_mm`,
`safety`, `pixel_sigma`, `board_sigma_mm`, `board_sigma_deg`, `min_square_px`, `check_boards` (floor board names left
out of the solve for the verify stage) and the rest of its tolerances). The floor boards themselves are `targets`.

`log`: the last 400 entries of the project's history, `[time, kind, text]`.

## Project folders

A project can also be a folder (`name.vantage.d`). It holds what the `.vantage` file holds, split into stable text
files that git can diff and merge:

- `project.json`;
- `library/*.json`;
- `variants/<name>.json`;
- `analysis/base.json` and `analysis/<study>.json`;
- `requirements.json`, `fleet.json`, `photos.json`;
- `log.jsonl` and `design_log.jsonl` (one entry per line);
- the mesh as `mesh.npz` or `mesh.obj`;
- `thumb.png`;
- `.gitattributes` and `.gitignore`.

Every JSON file Vantage writes starts with `"$vantage": "<kind>/1"`. Keys are sorted and there is one item per line.
Numbers are written as the shortest text that reads back exactly. No save time is stored. The variant on show is kept
per user in `.vantage-view.json`, which is git-ignored.

Vantage removes only files it marked, and only when the project no longer has what they held. `vantage diff A B`
compares two projects, folders, files or `path@REV` git revisions by meaning. `vantage diff --git-setup FOLDER`
registers a merge driver that merges project JSON three ways by meaning. A zip → folder → zip round trip gives the
same content.

## What is not in the file

Stream passwords (above), the assistant's API key (the system keyring or a private file), automation commands and
their approval, the window layout and preferences (the app's settings on the computer), recent files. A project can
be shared without them.

## Content hash and provenance

Every JSON file Vantage exports and every batch output carries a `"provenance"` block (`vantage/core/provenance.py`)
that names the project by a **content hash**: SHA-256 of the canonical JSON (keys sorted, no spaces, UTF-8,
integral numbers as integers) of the project as Vantage holds it in memory, with every uid replaced by the place of
its object (`variants[4].cameras[2]`: so a sample or template built twice hashes the same), the mesh arrays hashed by
dtype, shape and bytes, and stream URLs without passwords. Left out as volatile or specific to one computer:
`saved_at`, the `created` times, `log`, `active` (the variant is recorded on its own), the view settings
`analysis.live` and `analysis.heatmap`, `analysis.assistant`, `analysis.copilot`, `analysis.automation`,
`vehicle.source`, `photos.source` and `photos.current`. The block's `plan` field names the Copilot plan that produced
an output (`{plan, version, step}`), else null. The block also gives one shorter hash per section (`vehicle`, `mesh`, `library`, `variants`,
`roi`, `analysis`, …), so `vantage PROJECT --reproduce RESULT.json` can say which part of a project differs.

An imported or generated body is held in memory with 64-bit vertices and stored with 32-bit ones, so a project's
content hash (and, in the last digits, its figures) can change once, at its first save; from then on, saving and
reopening keeps both.

## Validating a file

```python
import json, zipfile
import jsonschema                      # pip install jsonschema

schema = json.load(open('docs/project.schema.json'))
with zipfile.ZipFile('rig.vantage') as z:
    jsonschema.validate(json.loads(z.read('project.json')), schema)
```
