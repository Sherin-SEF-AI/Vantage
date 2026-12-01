# Vantage from the command line

Batch mode (every analysis, study, export and check without a window, with its exit codes) and Claude over MCP. The same reference is on the website: <https://sherin-sef-ai.github.io/Vantage/docs.html>.

## Starting the window

`vantage` alone opens the start window; `vantage project.vantage` (or a project folder, `name.vantage.d`) opens a
project, and a file that cannot be read is named in a message before a blank project opens. These options apply to the
window (the details of each system are in [install.md](install.md)):

| Option | What it does |
|---|---|
| `--sample` | open the Tata Tigor EV sample project (in batch mode: run on the sample instead of a file) |
| `--template ID` | start from a template: `tigor` or a vehicle-library id such as `renault_zoe_ph1` (also in batch mode) |
| `--no-start` | skip the start window |
| `--theme dark\|light\|system`, `--scale 1.15` | the colours and the size of the interface |
| `--software-3d` | draw the 3D view with QPainter instead of OpenGL (`VANTAGE_SOFTWARE_3D=1` and Preferences ▸ Renderer do the same) |
| `--install-guide` | open straight on Calibrate ▸ Install guide, full screen ([install-guide.md](install-guide.md)) |
| `--self-test` | check this installation without a window; ends with `self-test passed` |
| `--install-desktop`, `--desktop-shortcut`, `--uninstall-desktop` | Linux, for a checkout or a pip install: add Vantage to the app menu with the `.vantage` file type, also put a launcher on the desktop, or remove both |
| `--version`, `--help` | the version; every option with a line of help, and the other modes (`--mcp`, `--coach-server`, `--lab-server`, `--edge`, `vantage diff`), each with a `--help` of its own |

## Batch mode (no window)

```bash
python3 run_vantage.py project.vantage --analyse report.json              # metrics, seams, issues, link budget, targets,
                                                                         # objects in the stitched view + seam advice
python3 run_vantage.py project.vantage --load-cases -                     # load cases as JSON on stdout
python3 run_vantage.py project.vantage --suspension-data corners.csv --suspension cases.json   # load cases from the
                                                                         # suspension and the loads: corner drops, roll
python3 run_vantage.py project.vantage --housings housings.json           # what housings hide in each camera's image
python3 run_vantage.py project.vantage --blind-volume volume.json         # 3D blind volume, unseen objects, reach rose
python3 run_vantage.py project.vantage --perception-range ranges.json --variant 2   # detection range per object and
                                                                         # direction, sector verdicts, stereo pairs
python3 run_vantage.py project.vantage --export out/ --formats extrinsics_json,opencv_yaml,bev_lut
python3 run_vantage.py project.vantage --install-check captures/ --report check.json \
        --lut-out out/bev_lut --as-built built.vantage                    # end-of-line check from one image per camera
python3 run_vantage.py project.vantage --install-check captures/ --install-picks picks.json   # with board corners
                                                                         # picked by hand where glare beats the detection
python3 run_vantage.py project.vantage --calibrate-lens views/ --camera F --board 9x6 --square 60 \
        --serial SN1234 --calib-out F.yaml --save calibrated.vantage      # one camera's own lens, from board views
python3 run_vantage.py project.vantage --import-calib camchain.yaml F.yaml --save calibrated.vantage
python3 run_vantage.py project.vantage --calibrate-lens screen/ --camera F --board charuco:33x18 --square 16.05 \
        --save calibrated.vantage                                         # a ChArUco board (on a screen): views may
                                                                         # show only part of it
python3 run_vantage.py project.vantage --import-stitcher rig.pto --save calibrated.vantage   # lenses from a 360
                                                                         # stitcher (Hugin .pto, PTGui .pts)
python3 run_vantage.py project.vantage --labels labels.pdf              # a label per camera with its unit id and QR
python3 run_vantage.py project.vantage --pan-calib F=pan.mp4 --pan-calib-out F.yaml \
        --save calibrated.vantage                                         # one camera's lens from a pan, no board
python3 run_vantage.py project.vantage --auto-calib F=board.mp4,ML=pan.mp4 --auto-calib-out calib/ \
        --save calibrated.vantage                                         # every camera named, method from its frames
python3 run_vantage.py project.vantage --rig-health 10 health.json       # watch every camera's stream for 10 s
python3 run_vantage.py project.vantage --sensor-coverage coverage.json   # lidar/radar reach, blocked beams, verdicts
python3 run_vantage.py project.vantage --sync-plan sync.json             # camera triggers against the lidar sweep
python3 run_vantage.py project.vantage --clock-tree clock/               # every sensor's timestamp error over a fault
                                                                         # scenario, and its pixels in the images
python3 run_vantage.py project.vantage --recording-budget budget.json    # data rate, links, write speed, hours per disk
python3 run_vantage.py project.vantage --power-budget power.json         # loads, DC-DC, fuses, power cables, runtime
python3 run_vantage.py project.vantage --gnss gnss.json                  # antennas' sky, heading baseline, lever arms
python3 run_vantage.py project.vantage --exposure exposure.json          # sun in each camera over a campaign, dirt
python3 run_vantage.py project.vantage --isp metering/                  # AE metering masks, grids and regions,
                                                                         # exposure steps across the seams
python3 run_vantage.py project.vantage --brackets out/                   # a printable STL bracket per camera
python3 run_vantage.py project.vantage --dataset out/                    # a synthetic drive: nuScenes + ROS 2 bag
python3 run_vantage.py project.vantage --drive-log drive/ report/        # a recorded drive against the plan
python3 run_vantage.py project.vantage --as-built-check drive/ report/   # each camera's view of the vehicle in a
                                                                         # recording against the plan; coverage as built
python3 run_vantage.py project.vantage --online-calib drive.mcap online/   # every camera against the lidar over a
                                                                         # drive: knocks, flex, calibration over time
python3 run_vantage.py project.vantage --fleet-import V3 check.json --fleet fleet/ --save project.vantage
python3 run_vantage.py project.vantage --check review/                   # requirements scorecard + review pack (CI)
python3 run_vantage.py project.vantage --lidar-calib out/ --lidar-calib-pair F L1 --lidar-calib-folder boards/
python3 run_vantage.py project.vantage --observability obs/ --verify 30  # how firmly the planned boards pin each
                                                                         # camera, checked by Monte Carlo
python3 run_vantage.py project.vantage --calib-coach coach/             # hand-held board views the calibration
                                                                         # coach needs, against random views
python3 run_vantage.py project.vantage --harness harness.json            # every cable routed along the body
python3 run_vantage.py project.vantage --terrain road.json               # coverage on the road, bumps first seen,
                                                                         # clearance, brake dive, squat and roll
python3 run_vantage.py project.vantage --thermo-vib drift/              # sun warping and road vibration of the rig
python3 run_vantage.py project.vantage --critical-targets envelopes/     # who resolves each critical target, and
                                                                         # each camera's mounting envelope
python3 run_vantage.py project.vantage --materials materials.json        # radars through the fascia, glass, wipers
python3 run_vantage.py project.vantage --weather weather.json            # rain, fog, snow and night compared
python3 run_vantage.py project.vantage --refine-rig refined.json --refine-from 2   # gradient refinement of a
                                                                         # variant's poses, checked exactly
python3 run_vantage.py project.vantage --perception-range night.json --condition night
python3 run_vantage.py --watch project.vantage --on-change "make perception-test"   # regenerate the exports and
                                                                         # run your check on every change
python3 run_vantage.py project.vantage --ci-templates ci/                # GitHub Actions and GitLab CI jobs
python3 run_vantage.py project.vantage --reproduce ranges.json check.json --tolerance 'blind_m2=0.005'
                                                                         # run a result again, compare every number
python3 run_vantage.py project.vantage --experiment experiment_spec.json experiment/   # a designed experiment
python3 run_vantage.py --validate report/ --validate-quick               # every model against its reference
python3 run_vantage.py project.vantage --carla-rig carla/                # the rig as the CARLA bridge reads it
python3 run_vantage.py project.vantage --carla-run drive/                # drive it in a running CARLA server
python3 run_vantage.py project.vantage --carla-run drive/ --carla-scenario pedestrian_crossing \
        --carla-faults faults.json --carla-ground-truth all                # a scenario, faults, ground truth
python3 run_vantage.py project.vantage --carla-run drive/ --carla-traffic sumo --sumo-net generate   # SUMO traffic
python3 run_vantage.py --ground-truth-summary drive/                     # a drive's ground truth in brief
python3 run_vantage.py project.vantage --carla-live 20 live/ --live-cameras F --live-fault '5:{"tag": "F", "deg": [0, 1, 0]}'
                                                                         # the cameras live in CARLA, rig health on them
python3 run_vantage.py project.vantage --detection-quality det/ --detection-recording drive/ --detection-download
python3 run_vantage.py project.vantage --campaign campaign/ --campaign-template fault_detectability
python3 run_vantage.py project.vantage --critical-carla critical/        # critical targets stood in CARLA
python3 run_vantage.py project.vantage --log-replay drive/ replay/ --replay-variant 2   # a recorded drive
                                                                         # re-rendered through another rig
python3 run_vantage.py project.vantage --run-plan P3F9A21C plan-run/     # a Copilot plan you approved in the app
python3 run_vantage.py project.vantage --rig-perception perception/ --perception-recording drive-a/:A \
        --perception-recording drive-b/:B                                # 3D detection per class and region, A vs B
python3 run_vantage.py project.vantage --redrive drive/ redrive/ --redrive-variant 2 --reshoot   # how much of a
                                                                         # recorded drive a new rig can reuse
python3 run_vantage.py project.vantage --read-requirements extraction.json odd.pdf --design design/   # requirements
                                                                         # from documents, then trade-off rigs
python3 run_vantage.py project.vantage --perf-model model/ --perf-save  # train the learned detection model
python3 run_vantage.py project.vantage --suggest-simulations 4          # which variants to simulate next
python3 run_vantage.py project.vantage --foundation-range fm/ --foundation-recording drive/   # detection and depth
                                                                         # range of foundation models per camera
python3 run_vantage.py project.vantage --robust-perception robust/ --robust-recording drive/ --robust-min-recall 0.8
python3 run_vantage.py project.vantage --risk-coverage risk.json --risk-weight fatal --risk-min pedestrian=85
python3 run_vantage.py project.vantage --fleet-twin-online V3 online.json --fleet-twin twin/ --as-of 2026-11-01
```

`--variant NAME|N` picks a variant, `--frame`, `--units m|mm` and `--angles deg|rad` set the export conventions, and
`--pos-tol`, `--ang-tol`, `--min-boards` the installation tolerances. The installation check solves all cameras jointly
with the board placement unless `--no-joint`; `--board-tol MM` is how far a board may lie off its planned place
(default 20). `--install-picks FILE.json` gives board corners picked by hand for cameras the detection fails on, `{"F": [{"board": "T1", "corner": 0, "x": 812.5, "y": 640.0}, …]}` in pixels of the camera's image (corners 0–3 go round the board from its −u, −v corner: the rear right one of a board at yaw 0), or a saved installation report with `picked_corners`. The stitched PNG is exposure-balanced unless `--no-balance`, `--blend multiband` for multi-band seams.
`--rig-health SECONDS [OUT.json]` reads the streams set on the Live rig page (saved in the project), waits for their
first frames, then measures for SECONDS and writes `vantage.rig_health/1` (default stdout). `--condition ID`
(clear, overcast, night, night_lit, light_rain, heavy_rain, fog or snow) sets the weather `--perception-range`,
`--dataset` and `--weather` use (default: the project's). `--watch PROJECT.vantage` regenerates the formats of the project's automation settings
(Export ▸ Automation; `--export DIR`, `--formats` and `--variant` override them) once at the start and after every
change of the file, runs `--on-change` through the shell in the project's folder, and stops after `--watch-runs N`
runs (default: when stopped). The command comes from the command line only, never from the project file.
`--reproduce RESULT.json [OUT.json]` runs again what wrote a result (from its provenance block: the same project given
first, input files next to the result or in this folder) and compares every number, exactly or within
`--tolerance [PATTERN=]VALUE[%]` per quantity. `--experiment SPEC.json OUT_DIR` runs a designed experiment exported
from Analysis ▸ Experiments and resumes from OUT_DIR's journal after an interruption. `--validate [OUT_DIR]` writes
the validation suite's report (default `./validation`; with a project its vehicle and exports are checked too),
`--validate-models lens,weather` picks models, `--validate-quick` is a smoke run of one to two minutes. `--carla-rig OUT_DIR`
writes the variant as the CARLA bridge reads it; `--carla-run OUT_DIR` drives it in the CARLA server already running on
the port of Simulate ▸ CARLA's settings (`--carla-python PY`: CARLA's client Python, else the one the page chose).
With either, `--carla-scenario NAME` and `--carla-scenario-params JSON`, `--carla-faults FAULTS.json`,
`--carla-actors ACTORS.json` (a file or the JSON itself; `none` clears the project's), `--carla-ground-truth
all|none|semantic,instance,range,lidar_labels`, `--carla-walkers N` and `--carla-spawn-point N` go into the rig over
the project's CARLA settings, each checked against the rig first. `--ground-truth-summary RUN_DIR [OUT.json]` reads a
drive's ground truth (no project needed). `--carla-live SECONDS [OUT_DIR]` drives the cameras live (`--live-cameras
F,R`, `--live-scale 0.25`, `--live-fault AT_S:JSON` repeatable) and writes rig health's verdicts (`rig_health.json`) and
the live server's report. `--detection-quality OUT_DIR` evaluates the detector on the project's recordings or on
`--detection-recording RUN_DIR` (repeatable, the first the reference); `--detection-download` fetches the model first.
`--campaign OUT_DIR` runs the project's simulation campaign or `--campaign-template
fault_detectability|weather_sweep|rig_ab`, its drives in the campaign's own folder when it names one, else
`OUT_DIR/drives`, and resumes from what is done; `--campaign-phase drive|evaluate|analyse` runs part of it (only
`drive` needs CARLA). `--critical-carla OUT_DIR` stands the critical targets in CARLA (drives in `OUT_DIR/drives`),
`--critical-carla-drives DIR` compares drives recorded before without CARLA (one drive, or the drives at any depth
under DIR, each named by its path there). `--run-plan ID[:VERSION] [OUT_DIR]` runs a Copilot plan approved in the
app from the approval record in the project (its stored settings; no model is asked), each step through the option
that runs that kind into `OUT_DIR/step-<n>-<kind>` (default: the plan's folder in the working folder), every output's
provenance naming the plan (a perception-study step runs its study headless; `--save` keeps what a fleet-twin watch
step adds); CARLA steps need a server already running, as `--carla-run` does. A modifier without its
option is refused.
`--export` without `--formats` writes the quick formats and leaves out these 40, which are slow, large or for a
research stack (name them in `--formats` to write them):
- documents: `calib_coach`, `diff_optim`, `experiment`, `sim_campaign`, `detection_quality` (minutes, tens of MB),
  `log_replay`, `rig_perception`, `redrive`, `foundation_range`, `robust_perception`, `design_options`, `perf_model`,
  `event_cameras`, `traffic_occlusion` (a few seconds: every scene is a perception run), `mast360` (a few seconds
  per mast height, and the printable parts), `stitch360` (the 360 video stitch study), `camera_labels` (the A4 label
  sheet: print it once, when the units are fitted);
- surround view: `pano_lut` and `bowl_view_lut` (round 20: the live 360 panorama's and the 3D bowl views' remap
  tables, one folder per view in the project's settings with the reference stitchers; a 3840-wide panorama is hundreds
  of MB);
- simulation: `sim_rig` (the CARLA rig);
- research: `plucker_rays`, `occupancy_density`, `rectify_maps`, `rectify_canonical`, `rig_gap`, `stress_test`,
  `gsplat_bridge`, `perception_records`, `foxglove_mcap`, `fmcw`, `neural_replay`, `usd_rig`;
- AV stacks: `stack_autoware`, `stack_navsim`, `stack_hugsim`, `stack_mmdet3d`, `stack_openpcdet`, `stack_lerobot`;
- hardware: `trigger_firmware`, `fea`.

The campaign, detection-quality and perception-record formats export what is on disk (the campaign's drives and
checks, the recordings' cached detections) and drive nothing.
Captures are matched to cameras by tag in the file name (`F.png`, `cam_QR.jpg`, `ML-capture.tif`); imported
calibrations by the camera name or ROS topic in the file, the file name, or the serial number. Exit code: 0 fine, 1 a
usage error, said on stderr (an unknown format, variant, template or project, a project file that cannot be read, a
number given as `nan` or `inf`; a modifier without its option; with `--diff`, 1 means the projects differ, so check
stderr there), 2 an option value argparse refuses (an unknown `--frame`), or the
plan has critical issues (with `--analyse` or `--export`; with `--recording-budget`, the recorder or a sensor's link
cannot keep up; with `--power-budget`, the DC-DC converter or a fuse is over its rating; with `--gnss`, an antenna has no
sky; with `--brackets`, a camera cannot take a printed bracket as planned; with `--suspension`, a load case lifts a wheel
or exceeds the gross vehicle mass; with `--housings`, a camera sits inside a housing; with `--critical-targets`, no camera
resolves a critical target; with `--materials`, a radar looks into metal over half its field; with `--terrain`, the body
or a sensor would touch the road or no camera resolves a speed bump or kerb; with `--thermo-vib`, a mount resonates in the
body or wheel-hop band or a device drifts in full sun beyond the calibration tolerance; with `--harness`, a cable is longer than its
link allows, no module cable reaches or a GNSS cable has no RF margin; with `--observability` and calibration targets
planned, a camera sees no board whole; with `--calib-coach`, no hand-held board pose fits the camera; with `--refine-rig`, the variant has no vehicle body or
visible camera to refine; with `--isp`, a stitch seam keeps an exposure step over twice the limit after gain
balancing), 3 a camera has to be re-mounted or could not
be checked (or, with `--rig-health`, a camera's stream is faulty or not set; with `--drive-log`, the recording shows a
fault; with `--as-built-check`, the plan's coverage does not hold as built; with `--online-calib`, a camera was knocked
beyond the tolerance; with `--fleet`, a sensor needs re-mounting in its vehicle's latest record; with `--lidar-calib`, the lidar has to be
re-mounted or its pose is not determined; with `--clock-tree`, lidar points land further off than the limit in 95 % of
frames or the grandmaster cannot hold UTC within the time budget), 4 a lens calibration failed or an
imported calibration matched no camera (or did not fit it), or a fleet record, drive log, as-built recording, suspension data file or lidar calibration capture could not be read or the
sample dataset not written, or an output could not be written or an input read (a path that is a file, a folder
without permission, a full disk: said in one line) (or the `--experiment` spec cannot be read or does not fit the project, or `--reproduce`
cannot try the result, or `--calib-coach` has no visible camera or, in lidar mode, no camera–lidar pair, or `--refine-from` names no
variant, or the `--online-calib` drive cannot be read or no camera has a topic in it), 5 with `--check` a must requirement fails or cannot be evaluated, 6 with `--reproduce` the
result does not reproduce or with `--validate` a check of the models fails, 7 with `--carla-run`, `--carla-live`,
`--campaign` or `--critical-carla` no CARLA server answers, CARLA's client Python is missing or the run fails (or,
with `--carla-traffic sumo` or `--sumo-net`, SUMO is not in CARLA's Python) (2 with
`--carla-rig` or `--carla-run` when the variant has nothing to simulate or a `--carla-*` option does not fit it, or
its cameras would render more than the bridge's 200 Mpx a frame; with
`--ground-truth-summary` when the drive has no ground truth; with `--detection-quality` when there is no recording with
ground truth to evaluate; with `--campaign` when the design has nothing to drive, names a sensor the variant lacks
or a variant it drives has nothing to simulate;
with `--critical-carla` when no target can be stood in CARLA or no drive is found; 3 with `--carla-live` when rig health
finds a camera faulty and with `--critical-carla` when a camera view disagrees with the study; 3 with `--log-replay` when the
reconstruction does not validate, 4 when its drive cannot be read), 8 with
`--detection-quality` (or a `--campaign` whose checks include detection) the detector model is missing or does not
verify, 9 with `--campaign` a drive failed or is still to do (run it again: what is done is reused), 10 with
`--run-plan` when the project holds no approved, intact plan of that ID, the plan was approved on another computer
or for another project file ("approved elsewhere: approve again here": an approval is signed with this computer's own
key for the project file it was given in, so a record written into the project file by anything else, or carried
into a copy of the project, is not one), or a step no longer validates (approve it again
in the app; otherwise `--run-plan` returns the first failing step's own code, and a step that reports findings, 3, 5 or
6, lets the plan go on); when several apply, the highest is returned. Ctrl+C during a CARLA run returns 130 once CARLA is tidied up. `--watch` exits with its last run's code: the command's own when it ran, else 5 when the
requirements check fails, 4 when the project could not be read or a format not written, 130 when stopped during the
command.

The perception, design and fleet options (each also on its page; a modifier without its option is refused):

| Option | What it writes | Exit codes |
|---|---|---|
| `--rig-perception OUT_DIR` (`--perception-recording DIR[:RIG]` repeatable, `--perception-backend lifted\|external:NAME`, `--perception-records`) | `rig_perception.json`, region and comparison CSVs, findings, a map per class and rig, perception records | 4 no recording or one unreadable, 8 the 2D detector model missing, 9 the external detector not set up or not approved here |
| `--perception-scene-set SET OUT_DIR` (`--scene-variants`, `--scene-seeds`, `--carla-python`) | the scene set's drives in `OUT_DIR/drives`, `scene_set.json` | 2 the set does not fit, 7 no CARLA server, 9 a drive failed |
| `--redrive DRIVE_DIR OUT_DIR` (`--redrive-variant`, `--reshoot`) | `redrive.json`, camera and region CSVs, polar maps; with `--reshoot` the re-shot drive in `OUT_DIR/reshot` | 3 the proposed rig's verdict is re-collect, 4 the drive cannot be read or PyTorch is missing |
| `--read-requirements OUT.json FILE…` | the brief parser's requirements and constraints, each quoting its sentence; set as the design agent's rows | 2 nothing to read, 4 a document cannot be read |
| `--design OUT_DIR` (`--design-evaluations N`, `--design-seed S`) | the design options (JSON, CSV, sensors CSV, PNG) | 2 no accepted requirement, 5 no option meets every must requirement and constraint |
| `--perf-model OUT_DIR` (`--perf-save`) | the learned model's calibration and predictions; `--perf-save` keeps the model for the page and the optimiser | 3 too few records to train, 4 the store cannot be read |
| `--perf-records-import FILE`, `--perf-records-export FILE` (`--no-anonymise`) | records added to (or written from) the learned model's store, anonymised unless asked | 4 the file cannot be read; 2 nothing to export |
| `--suggest-simulations K` | which variants to evaluate for real next, JSON on stdout | 3 no trained model |
| `--foundation-range OUT_DIR` (`--foundation-recording`, `--foundation-models`, `--foundation-depth`, `--foundation-download`) | ranges per camera, class and model, depth per camera, figures, examples, perception records | 2 nothing to evaluate (the CARLA sweep runs from the page), 4 PyTorch or transformers missing, 8 a model missing |
| `--robust-perception OUT_DIR` (`--robust-recording`, `--robust-mode`, `--robust-samples`, `--robust-sobol`, `--robust-no-detect`, `--robust-min-recall`) | `robust_perception.json`, region and sensitivity CSVs, a figure per recording | 2 no recording, 3 a 5th-percentile rig recall below `--robust-min-recall`, 8 the detector model missing |
| `--risk-coverage [OUT.json\|DIR]` (`--risk-weight`, `--risk-metric`, `--risk-min CLASS=PCT`) | the risk-weighted coverage per class, regions, weights and maps | 3 a class below its `--risk-min` |
| `--fleet-twin OUT_DIR` (`--as-of`), `--fleet-twin-online VEHICLE FILE…` (`--fleet-twin-date`), `--fleet-twin-watch` (`--watch-runs`, `--watch-interval`) | the twin (JSON, CSV, schedule, PNG, tolerance inputs); online calibrations added to a vehicle; watch folders read headless | 3 a sensor due or beyond its limit, 4 it cannot run, or a file or vehicle not found |
| `--thermal OUT_DIR` | thermal cameras at night: `thermal.json`, the range and curve CSVs, two PNGs | 2 a thermal camera looks through glass with no IR window |
| `--event-cameras OUT_DIR` | event rate and data rate per event camera against its link, motion blur, the tunnel exit (JSON, CSVs, PNGs) | 3 an event camera's data over its link |
| `--event-drive DRIVE_DIR` | a CARLA drive's recorded events: rate per camera, CARLA's DVS against the model (JSON on stdout) | 2 no events in the drive |
| `--fmcw OUT_DIR` (`--fmcw-recording DRIVE_DIR`, `--fmcw-sweeps N`) | the FMCW lidar study: JSON, CSVs, 4D clouds (PCD, PLY with velocity), a ROS 2 bag | 3 an FMCW lidar's velocity range below the closing speed, 2 no lidar or an unreadable recording |
| `--framing OUT_DIR` | the rig frame: cut list, stock plan, BOM (CSV, PDF), plate DXFs, STL parts, STEP assembly | 3 a serious finding, 2 nothing to frame |
| `--fea OUT_DIR` (`--fea-mesh MM`) | the frame's modes, road jitter per sensor and the crosswind case (about a minute) | 3 a mode in the body-bounce or wheel-hop band, 2 no frame |
| `--aero OUT_DIR` | the rig's drag, EV range loss, lock-in and wind loads (not CFD) | 3 a range or lock-in warning, 2 nothing above the roof |
| `--imaging-radar [OUT.json\|DIR]` (`--imaging-radar-as MODEL_ID`) | every radar as a 4D imaging radar: resolution, ranges over the road, cavity ghosts, advice (JSON, CSVs, PNG) | 2 a grating lobe or a serious cavity ghost in the field, 4 no radar |
| `--trigger-firmware OUT_DIR` | the trigger-box projects (RP2040 C and Rust, STM32F411, Jetson), the schedule and the check run here | 3 a plan problem or a failed check, 8 a toolchain to prove a target is missing |
| `--edge-config OUT_DIR` | the edge watchdog's `edge.json`, systemd unit and README | |
| `--edge-dry-run OUT_DIR` (`--edge-recording PATH`, `--edge-faults FAULTS.json`) | the watchdog over a recording (or a synthetic drive) with faults written in: alerts JSON and CSV | 3 a fault missed or a false alarm, 4 an unreadable recording |
| `--thermal-intrinsics OUT_DIR` | the cameras' intrinsics against temperature: JSON, CSV, PNG, OpenCV and Kalibr files | 3 a drift past the limit, 2 nothing to fit |
| `--usd-export OUT_DIR` (`--usd-splats CACHE_DIR`) | the OpenUSD stage, its JSON and the NCore V4 store of the rig | 4 the splat folder holds no scene (the stage is still written) |
| `--ego-composite DRIVE_DIR` (`--ego-out DIR`, `--ego-check`) | the project's body composited into a recorded CARLA drive; with `--ego-check` the as-built check and drift on the copy | 3 a camera to re-mount, 4 an unreadable drive or one without ground truth |
| `--neural-replay OUT_DIR` (`--neural-projection ut\|ewa`, `--neural-relight wet,night,snow`) | the neural replay study on the log replay's drive: projection, walkers, lights, lidar opacity, relit frames, each measured (JSON, CSVs, PNGs) | 3 the chosen projection validates worse on this drive, 4 no drive or no PyTorch |
| `--sotif [OUT.json\|DIR]` (`--sotif-speed KMH`, `--sotif-model`, `--sotif-basis`) | the SOTIF matrix and the ODD speed limit (a DIR: JSON, CSVs, HTML, PDF) | 3 the ODD speed limit is below the target, 2 no visible camera |
| `--cleaning [OUT.json\|DIR]` (`--cleaning-propose`) | cleaning and de-icing: coverage, tank over the shift, heaters, power (JSON, CSV, PNG) | 3 a serious finding |
| `--compute-links [OUT.json\|DIR]` (`--compute-platform ID[,ID…]`) | compute and links: per compute unit and deserializer the cameras, link and CSI-2 load, free ports, Ethernet and storage load, each platform figure marked datasheet or assumed (a DIR: JSON, CSV); `--compute-platform` tries platforms without changing the project ([compute-platforms.md](compute-platforms.md)) | 3 a link, CSI-2 output, Ethernet port or a unit's disks over capacity, two cameras on a port, a port that does not exist or more cameras than ports; 2 a platform id nobody defines |
| `--assistant-ledger [YYYY-MM\|OUT.json]` | the in-app assistant's cost ledger: this UTC month's paid API calls per provider and model, tokens and estimated cost, and the monthly cap (a month, or JSON). Needs no project. An estimate from a dated price table, not an invoice ([user guide](user-guide.md)) | 3 the monthly cap is reached |
| `--effective-resolution [OUT.json\|DIR]` (`--resolution-motion-px PX`, `--resolution-height M`) | effective resolution: per camera the pixel density facing the camera beside the density along and across the ground and on a vertical surface, and the system MTF50 and MTF10 against Nyquist ([method](effective-resolution.md)); a DIR gets the JSON, three CSVs (cameras, ROI cells, MTF curves) and a PNG map | 3 part of the ROI passes the minimum density facing the camera but not along the ground, 2 no visible camera |
| `--motion [OUT.json\|DIR]` (`--motion-speed KMH`, `--motion-yaw-rate DEG_S`, `--motion-exposure MS`, `--motion-readout MS`) | motion and shutter: per camera the motion blur during the exposure at the set speed and yaw rate, the density that leaves against the minimum, the longest exposure and the top speed at which it still meets it, and for a rolling shutter the row times, the skew of an upright object and the error of an uncompensated lidar point ([method](motion-and-shutter.md)); a DIR gets the JSON, two CSVs (cameras, ROI cells) and a PNG map | 3 ground that reaches the minimum density standing still loses it at the set speed, 2 no visible camera |
| `--lidar-patterns [OUT.json\|DIR]` (`--lidar-patterns-as MODEL_ID`) | lidar scan patterns: per lidar its pattern (rings, rosette, raster), the points on a target against range and integration time, the vertical gap between scan lines and the share of the field covered after N frames ([method](lidar-scan-patterns.md)); `--lidar-patterns-as` evaluates every lidar as another model (a generic pattern: `generic_rings16`, `generic_rings32_dense`, `generic_rosette70`, `generic_raster120x25`) without changing the project; a DIR gets the JSON, two CSVs and a PNG of the patterns | 3 a lidar puts fewer points than a detector needs on the target in one frame, 2 no visible lidar or an unknown model |
| `--traffic-occlusion [OUT.json\|DIR]` (`--traffic-scenes ID[,ID…]`, `--traffic-speed KMH`) | traffic occlusion: fixed traffic scenes around the car (`car_ahead`, `truck_alongside`, `bus_at_junction`, `parked_cars`, `stop_and_go`, and the project's own neighbours) as occluders in the cube maps; per scene the ground still seen, the range per class and sector against the empty road, and what each camera and lidar keeps ([method](traffic-occlusion.md)); `--traffic-scenes` runs only those scenes, `--traffic-speed` sets the car ahead's gap (speed × time gap); a DIR gets the JSON, two CSVs (scenes, cameras) and a PNG map per scene | 3 a scene gives a finding (a class's range below its required range, or more than the stated share of the ROI or of a sector's required region lost), 2 no vehicle body, no visible camera or an unknown scene |
| `--extent-occlusion [OUT.json]` | extent occlusion: the perception range computed both ways, objects hidden by their centre (the default) and by their extent (at least half of a grid of samples over the object in view, the pixel height of its visible part), side by side per class, with the sectors that change and the time each way takes ([method](extent-occlusion.md)); the project's setting is not changed | 3 a sector check passes one way and not the other, 2 no visible camera |
| `--stitch360 [OUT.json\|DIR]` (`--stitch360-width PX`, `--stitch360-cameras TAG[,TAG…]`, `--stitch360-stitch-m M`) | the 360 video stitch: per camera the half field of view and the px/deg radial and tangential off axis against the panorama's (width / 360), the horizon seen by one and by two cameras, gaps, the sky and road limits per azimuth, the sphere seen with and without the body, rig parts and housings blocking, and per seam the error at the join at each distance with the seams set far and near, where it drops under 1 px and from how far one camera sees a standing person whole ([method](stitch360.md)); a DIR gets the JSON, four CSVs (cameras, seams, horizon, up and down) and two PNG panorama maps | 3 an azimuth of the horizon no stitched camera sees, 2 no visible camera |
| `--stitch-frames DIR` (`--view pano\|pano:WIDTH\|bev\|bowl:PRESET`, `--out FILE`) | still frames (DIR/`<tag>.png`, `.jpg` …, one per camera, matched by tag or file-safe name) stitched into a view from the design's remap tables, exposure gains balanced: `pano` the 360 equirectangular panorama (3840 wide, or WIDTH, 1024 to 7680; the 360 stitch study's cameras, centre and seams), `bowl:PRESET` the 3D bowl seen by a virtual camera (`top`, `front`, `rear`, `left`, `right`, `front_left`, `front_right`, `rear_left`, `rear_right`; 1280 × 720, the car drawn over the body) or `bev` the bird's-eye view ([method](stitch360.md#stitching-the-panorama-live)); writes FILE (default `<view>.png`) and prints its path, the share covered, body and empty and the times | 4 no frame matches a camera, an unknown view or an unusable output, 2 no visible camera |
| `--mast360 [OUT.json\|DIR]` (`--mast360-heights H[,H…]`, `--mast360-clearance M`, `--mast360-at X,Y,Z`) | the 360 camera mast: for each mast height (lens centres above the mount surface; default 0.3, 0.5, 0.8 m, the unit's own and the recommended one) the camera's top against the clearance limit, per azimuth the lowest elevation the two lenses see with the ground distance and what blocks it, the ground hidden round the mast, the rig cameras that see the mast or the camera body, the mast's first bending mode and 1 g deflection, the GNSS sky it blocks, and the recommended height with its reasons ([method](mast360.md)); `--mast360-at` studies the mast at another place without changing the project (without a 360 unit it stands over the other cameras, on their rig's plane when that is a roof rig, else on the roof); a DIR gets the JSON, a CSV of the limits, a PNG of the maps and the printable parts (STL and their notes) | 3 the unit's top is over the clearance limit or a rig camera sees the mast, 2 no vehicle body |
| `--sensor-modes [OUT.json]` (`--sensor-modes-try TAG=ID[,TAG=ID…]`) | sensor modes: per camera the mode it records in (the full frame or a crop such as the STURDeCAM31's `1080`, 1920 × 1080), its image size, the window on the full frame, the vertical field in the mode against the full frame from the lens model, and the modes' issues; `--sensor-modes-try F=1080,R=full` evaluates those modes on a copy | 3 a unit calibration fits neither its camera's mode nor its full frame, 2 an unknown camera or mode |
| `--jetson-script PATH` | the read-only Jetson check script (a folder gets `vantage-jetson-check.sh`): run it on the Jetson as a normal user; it loads no module, sends nothing on the camera bus, starts no stream, uses no network and writes only its own output folder (`report.json`, `report.txt`). Needs no project ([method](jetson-check.md)) | 4 it cannot be written |
| `--jetson-report PATH` | a Jetson check report (`report.json`, `report.txt`, its folder, or a folder of notes) read: each check's verdict (pass, problem, unknown) with its evidence and the fix for you to run (the driver against the running kernel, the default boot entry's camera overlay, device-tree nodes, loaded modules, `/dev/video*`, deserializer errors, firmware, the kernel's apt hold, the cameras the driver saw); with a project also its camera ports against the lenses found. Needs no project ([method](jetson-check.md)) | 3 a blocking problem, 4 it cannot be read |
| `--pan-calib TAG=SOURCE` (`--pan-calib-out FILE.yaml\|FILE.json`) | one camera's lens calibration from a pan of scenery 30 m or more away, no board: SOURCE is a video (read at about four frames a second), a folder of frames or `stream` (the camera's stream in the project, read for 30 s). Prints the result as JSON (the Kannala–Brandt intrinsics with their standard errors, what the pan pins, the difference from the library lens, the coverage of the image, the parallax and rolling-shutter checks, advice) and stores the calibration on the camera (`--save` keeps it); `--pan-calib-out` also writes it as OpenCV YAML or Vantage JSON ([method](pan-calibration.md)). Not offered to Claude's `run_batch` (`pan_calibrate` checks its path) | 4 the solve failed, the camera is unknown or the source cannot be read |
| `--drive-extrinsics RECORDING` (`--drive-scale SPEC`, `--drive-extrinsics-out FILE.json`, `--drive-apply [NAME]`) | every camera's position and angles on the vehicle from a drive, no board ([method](drive-extrinsics.md)): RECORDING is a ROS 2 bag, a nuScenes folder, a folder of images per camera or `synthetic` (a rendered figure of eight through a car park with the cameras off the plan by a known error: a demonstration). Calibrate the lenses first (`--pan-calib` needs no board either). The scale (`--drive-scale`): `auto` (the recording's GNSS, else its odometry), `gnss`, `odometry`, `length:A-B=METRES` (between two lenses) or `height:A=METRES` (a lens above the floor). Prints per camera x, y, z, yaw, pitch and roll with their standard errors, the change from the plan and how far each half of the drive moves them, the GNSS antenna's place, the drive's turns and the road points as JSON; `--drive-apply` adds the measured rig as a new variant (`--save` keeps it). y is the plan's centre line (a drive cannot tell it). Not offered to Claude's `run_batch` | 3 the drive lacked turns or road texture, or its two halves disagree by more than 20 mm or 0.2°; 4 it failed or the recording cannot be read |
| `--auto-calib SPEC` (`--auto-calib-out DIR`) | automatic calibration ([method](auto-calibration.md)): SPEC is `streams` (every camera with a stream in the project, each read for up to 60 s), a stitcher project (`rig.pto`, `rig.pts`: every camera from it) or `TAG=SOURCE[:METHOD]` pairs separated by commas (SOURCE a video, a folder of frames, a recording, a stitcher file or `stream`; METHOD `auto`, `board`, `pan`, `pose`, `stitcher` or `skip`). Per camera the method is decided from its frames (a ChArUco board `charuco:10x7` of 40 mm, or the board `--board` and `--square` give; a pan of far scenery, a drive with the body in view), frames are collected until the lens is pinned, solved and checked (held-out views, focal length within 5 %, principal point, distortion curve, RMS); every accepted result is stored on its camera (`--save` keeps them) and the summary printed as JSON; `--auto-calib-out` writes the report (JSON, PDF) and per camera OpenCV YAML, ROS camera_info and a Kalibr camchain. Not offered to Claude's `run_batch` (`auto_calibrate` checks its paths and never opens a stream) | 6 a camera needs attention, 4 nothing accepted or the spec cannot be read |
| `--labels OUT.pdf\|OUT.json` | camera labels in place of serial numbers: an A4 sheet with, per camera of the variant, a 22 mm label for the camera body (tag, unit id, QR code) and a 60 × 20 mm flag for the cable end (also the name, lens, sensor mode, port and project); the unit id is the calibration's, else TAG-XXXX from the camera's id; a `.json` path gets the label fields and the QR payloads instead | 2 no camera |
| `--import-stitcher FILE.pto\|FILE.pts` | each image's lens from a Hugin or PTGui project converted to a unit calibration (Kannala–Brandt fitted to the stitcher's panotools mapping, with the fit's error in pixels) and applied to the camera whose tag the image's file name contains, else in order; the JSON on stdout also compares the angles between the cameras' axes with the plan (the stitcher's poses are never applied); `--save` keeps the calibrations | 4 the file cannot be read or no image matches a camera |
| `--diff OTHER` (`--diff-json OUT.json`) | what OTHER (a `.vantage` file, a project folder or `path@REV`) changes against the project, by meaning, on stdout | 1 they differ |
| `--lab-publish URL ID` (`--lab-message`) | the project published to a lab server as a new version (the token from the keyring, `lab-tokens.json` or `VANTAGE_LAB_TOKEN`) | 3 refused (409: someone published first), 4 unreachable |
| `--lab-pull URL ID[@REF] DEST` | a version pulled into DEST (`name.vantage.d`: a project folder) | 3 refused, 4 unreachable |
| `--lab-sync URL ID` (`--lab-message`) | publish, pull or a three-way merge, saved over the project | 5 conflicts (nothing published), 3, 4 |
| `--lab-pooled-twin URL OUT_DIR` (`--lab-projects`) | the fleet twin of every fleet the lab shares with your team | 3 refused, 4 unreachable |

## Project folders and the lab server

```sh
vantage diff rig.vantage.d@HEAD~1             # what changed since the last commit, by meaning (--json OUT for JSON)
vantage diff a.vantage b.vantage.d            # two projects: exit 0 the same, 1 different, 2 error
vantage diff --git-setup rig.vantage.d        # register the merge driver in that folder's git repository
vantage convert rig.vantage rig.vantage.d     # a .vantage file to a project folder, or back
vantage --edge --config /etc/vantage/edge.json   # the in-car watchdog (also python -m vantage.edge)
vantage --lab-server /srv/vantage-lab         # the team's lab server (python -m vantage.lab init|token|backup|gc …)
vantage --coach-server rig.vantage --tailscale    # the calibration coach for a phone (python -m vantage.coach)
```

**The calibration coach's options** (`vantage --coach-server PROJECT …`, or `python -m vantage.coach PROJECT …`;
[what it does](auto-calibration.md#from-a-phone-the-calibration-coach)):

| Option | What it does |
|---|---|
| `PROJECT` | a `.vantage` file or a project folder; applied results are saved to it (backed up once). `--template KEY` or `--sample` instead: a project in memory, nothing saved |
| `--host HOST`, `--port PORT` | where it listens (127.0.0.1:8770 by default; `0.0.0.0` for the phone) |
| `--cert FULLCHAIN.pem`, `--key PRIVKEY.pem` | HTTPS (TLS 1.2 or newer): the phone then installs the page as an app |
| `--tailscale [serve\|ip\|auto]` (`--ts-port 8443`) | reach it over Tailscale: `serve` gives HTTPS with the tailnet's certificate through `tailscale serve` (run as a child, stops with the coach), `ip` plain HTTP on the tailnet address (WireGuard-encrypted), `auto` (the default) serve when the tailnet has HTTPS certificates |
| `--token TOKEN` | the pairing token (default `VANTAGE_COACH_TOKEN`, else a random one printed in the QR code's address) |
| `--token-file PATH` | keep the pairing token in this file (made on the first start, readable only by you), so a restart leaves the phone paired; delete the file for a new token |
| `--sources DIR` | videos and frame folders in DIR the phone may pick as a camera's source |
| `--pace FPS` | files and synthetic footage played at this many frames a second (0: as fast as they are read) |
| `--board TEXT`, `--square MM` | the board the runs look for (default ChArUco 10 × 7 of 40 mm; the phone can change it) |

**The lab server's options** (`vantage --lab-server ROOT …`, or `python -m vantage.lab serve --root ROOT …`):

| Option | What it does |
|---|---|
| `--host HOST`, `--port PORT` | where it listens (127.0.0.1:8765 by default) |
| `--cert FULLCHAIN.pem`, `--key PRIVKEY.pem` | the server speaks HTTPS itself (TLS 1.2 or newer). Without them it speaks plain HTTP: keep it on 127.0.0.1 behind a reverse proxy that terminates HTTPS |
| `--timeout SECONDS` | a connection that sends or takes nothing for this long is closed (60) |
| `--rate-limit N` | requests a minute per token, then `429` with `Retry-After`; the client waits and asks again (1200; 0: no limit) |
| `--max-blob-mb MB`, `--max-json-mb MB` | the largest file (1024) and the largest JSON request (64); more is `413` |

`python -m vantage.lab token --root ROOT --team TEAM --role member --days 90` makes a token that stops working after
90 days (without `--days` a token works until it is revoked).

**The lab client's environment** (the app, batch mode and Claude over MCP):

| Variable | What it does |
|---|---|
| `VANTAGE_LAB_URL` | the lab server `VANTAGE_LAB_TOKEN` belongs to; it also counts as a lab set up on this computer |
| `VANTAGE_LAB_TOKEN` | the token for `VANTAGE_LAB_URL`, and for no other address. Without `VANTAGE_LAB_URL`, only the batch options `--lab-publish`, `--lab-pull`, `--lab-sync` and `--lab-pooled-twin` use it, for the URL you type on that command line; the app and Claude's lab tools ignore it |
| `VANTAGE_LAB_ALLOW_HTTP=1` | allow plain `http://` to another machine. Without it the client refuses (the token and the project would travel unencrypted); `http://` to this machine (127.0.0.1, localhost) always works |

An address typed without a scheme is `https://`, except on this machine. A redirect to another server is refused, so
a token never follows one. [security.md](security.md) has the whole model.

## Claude over MCP (Claude Code, Claude Desktop)

Vantage is an MCP server, so Claude (with a Claude subscription in Claude Code or Claude Desktop, or any MCP client)
can read and change rig designs. Add it once:

```bash
claude mcp add --scope user vantage -- python3 /path/to/vantage/run_vantage.py --mcp     # from source
claude mcp add --scope user vantage -- vantage --mcp                                     # installed (Linux)
```

Claude Desktop takes the same command in `claude_desktop_config.json` under `mcpServers`.

- **With a Vantage window open**, Claude works on the project in it. Each change is one undo step named
  "Claude · …" (Edit ▸ Undo takes it back). The analysis reruns before Claude gets the figures before and after.
  Proposals, Copilot plans and design-log entries Claude makes appear in the Assistant panel for you to apply,
  approve or accept. The window listens on 127.0.0.1 only and checks a token kept in a file only you can read.
  Preferences ▸ General ▸ Claude turns it off.
- **With no window open**, Claude works on a `.vantage` file. Pass it with `--mcp-project FILE`, or Claude opens one
  with the `open_project` tool. Each change is analysed and saved, and the file as it was is kept as `FILE.bak`.
  Claude will not open a file that a window has open, nor overwrite one that changed on disk.
- **Where Claude's file paths may point.** Every path a tool takes (`open_project`, `save_project`, `export_files`,
  `import_vehicle`, `import_layout`, `diff_projects`, `render_view`, `turntable_video`, and absolute paths among
  `run_batch`'s arguments) must lie in an allowed folder: your home folder and the system's temporary folder by
  default, plus the folder of the project being worked on. Symbolic links are followed before the check, so a link
  inside an allowed folder cannot lead out of it. To allow other folders, or fewer:

  ```bash
  claude mcp add --scope user vantage -- vantage --mcp --root /data/rigs --root /data/drives
  VANTAGE_MCP_ROOTS=/data/rigs:/data/drives vantage --mcp     # the same, from the environment (separated like PATH)
  ```

  `--root` (repeatable) or `VANTAGE_MCP_ROOTS` replaces the default list; the flag wins over the variable. A path
  outside is refused with the list of allowed folders. The documents `read_requirements` reads (`use_documents`)
  are held to the same folders: their paths are the project file's.

**The server's options and environment.**

| Option | Environment | What it does |
|---|---|---|
| `--mcp-project FILE` | | the project when no window is open |
| `--mcp-mode auto\|live\|file` | | the window if one is open (auto), only a window, or only a file |
| `--root DIR` (repeatable) | `VANTAGE_MCP_ROOTS` (like `PATH`) | the folders path arguments may point into |
| `--read-only` | `VANTAGE_MCP_READONLY=1` | list and run only tools that read (each tool's read-only annotation) |
| `--allow GROUP[,GROUP]` | `VANTAGE_MCP_ALLOW` | the groups a client may use: `read`, `simulate`, `edit`, `run`, `export` (default: all) |
| `--deny TOOL_OR_GROUP[,…]` | `VANTAGE_MCP_DENY` | tools or groups it may not use, whatever `--allow` says |
| `--tools compact\|all` | `VANTAGE_MCP_TOOLS=all` | which tools are listed (below); every tool is callable in both |
| `--save-consent` | | store `--read-only`, `--allow` and `--deny` as your standing choice and exit (none of them: clear it) |
| `--show-consent` | | print the stored choice, this start's, what is in force, and each group's tools; exit |

- **Consent.** A tool outside what you allow is not in `tools/list`, and a call to it returns a tool error
  (`isError`) that names the tool, why it is refused and where you allow it; nothing is done. The group of a tool
  follows from its annotations and the catalogue (`vantage.mcp.service.group`): a tool that writes is `edit`, the
  three that write files beside the project are `export`, the `run_*` and job tools are `run`, a reading tool that
  computes on a copy is `simulate`, the rest are `read`. `export_files` without formats and `run_batch` with
  `help` only list, and count as reads. `--read-only` keeps `run_validation` (it reads) and leaves out
  `open_project`, `start_job` and `run_study` (they do not): give the project with `--mcp-project`.
- **The standing choice** is `mcp-consent.json` in your settings folder (`~/.config/Vantage`), written by
  `--save-consent` (and by `vantage.mcp.session.set_consent`). The window checks it for every call made in it, and
  the server checks it together with its own flags: the stricter holds in every respect. `vantage_status` returns
  what is in force (`access`).
- **Tool profiles.** `compact` (the default) lists 103 of the 134 tools: the 31 readers of one study's result that take no
  option of their own (or only `variant`, `cursor`, `limit`) are read with `get_studies(study="<name>")`, which
  returns exactly what `get_<name>` returns; `get_studies(study="list")` lists every study with a reader, its page
  and its arguments. `all` lists all 134. A hidden tool stays callable by name in both, `vantage://study/<name>`
  is unchanged, and the server's prompts name whatever the profile lists.
- **Paging.** A list-shaped result takes `cursor` and `limit` and returns `total` and `next_cursor` (null on the
  last page), in a fixed order: `get_issues`, `find_blind_regions`, `list_validation_checks`, `get_camera_library`,
  `get_design_log`, `get_studies` (the list), `get_catalogue` (recordings, past runs), `compare_variants`,
  `get_frame` (the cut list), `read_requirements` (what cannot be checked), `get_recent_activity`, `diff_projects`
  (by lines) and `lab_versions`. Default page sizes are what each returned before. A result over the size one
  answer may have (about 90,000 characters over MCP, 14,000 in the in-app chat) is shortened, says so
  (`cut_short` or `truncated`) and names the cursor for `read_more`, which returns the whole result as text in
  pieces. `run_batch` lists the first 200 files of a run with `files_total`, and keeps output longer than its
  4,000-character end in `stdout.txt` / `stderr.txt` in the run folder.

**Tools.**
- Everything the in-app assistant reads and runs: the design, the coverage, the studies, simulate and compare,
  `look` (pictures), and the Copilot's plan tools.
- `edit_project`, which changes anything you can change in the design as one undo step: cameras, sensors, rig parts
  (with the presets), variants, stitch seams, ROI, ECU, analysis and study settings, targets, obstacles, the brief and
  the design log. Each call is checked as a whole before anything changes. A seam is set by hand
  (`{"op": "set", "target": "seam", "id": "QR|MR", "props": {"angle_deg": -107}}`) or handed back to the automatic
  placement (`"props": {"auto": true}`). `get_seams` gives the advised angles, and `simulate_changes` compares them by
  where a standing object vanishes at each seam.
- `undo_last_change`, which only ever undoes Claude's own last step, and `redo_change`.
- `run_batch`, which runs any of batch mode's job options on the project as it is now, unsaved changes included,
  in a run folder beside the project. That covers studies, checks of drive logs, as-built recordings and installation
  photos, lens calibration and import, online calibration, log replay, refinement, experiments, validation and
  reproducing results. It returns the exit code and its meaning, the files written and the small JSON ones. CARLA
  runs, model downloads, lab publishing and the automation command are not available through it. The options it
  takes are a written list (`vantage/mcp/batchrun.py`): a batch option added later is not offered until it is put
  on the list or refused with a reason. Option names are written out in full.
- Round 17's tools: `get_thermal_night` and `add_thermal_camera` (thermal cameras at night), `get_event_cameras` (event
  cameras), `get_fmcw_lidar` (the FMCW lidar study), `get_imaging_radar` (4D imaging radar), `get_ego_composite` (the
  last drive your body was composited into), `get_neural_replay` (the log replay's neural settings and models), `get_trigger_firmware`,
  `get_edge_config`, `edge_dry_run` and `get_thermal_intrinsics` (embedded hardware and calibration), `get_frame`,
  `get_frame_modes`, `get_aerodynamics` and `add_frame_to_rig` (the rig's frame), `get_sotif` (the SOTIF matrix and the
  ODD speed limit), `get_cleaning` (cleaning and de-icing), `get_compute_links` (the compute platforms: ports, link and CSI-2 load, Ethernet and storage per unit; `platform` tries others, `library` lists them), `get_effective_resolution` (round 18: what the pixels
  resolve along the ground, on a vertical surface and through the lens: MTF50 and MTF10 against Nyquist, with the
  inputs that are assumed marked), `get_motion_and_shutter` (motion blur at a speed, the longest exposure
  and the top speed at which each camera still meets the minimum density, rolling-shutter row times, skew and the
  error of an uncompensated lidar point), `get_lidar_scan_patterns` (each lidar's scan pattern, its points on a
  target against integration time, line gaps and field coverage; `as_model` tries a generic pattern, `library`
  lists them), `get_traffic_occlusion` (what the rig keeps beside a truck, behind a car ahead, at a junction, along
  parked cars and in a jam, against the empty road, per camera and lidar; `neighbours` runs a scene of your own
  boxes), `get_object_visibility` (for an object at a ground point: per camera its pixels, the share of it in view
  and the verdicts by its centre and by its extent), `get_stitch360` (round 19: what the wide cameras give a 360 video: the horizon,
  the sky and road limits and the sphere seen by one and by two cameras, px/deg against the panorama's, the
  error at each seam by distance), `stitch_views` (round 20: a live stitched view's remap tables built for the design,
  the 360 panorama, a bowl view or the bird's-eye view, and the synthetic parking scene stitched into it: the share
  covered, shown as the body and empty, the seams, the gains and the times; writes nothing), `get_mast360` (round 19: the 360 camera on its mast per height: the clearance, the
  view down per direction and what blocks it, the hidden ground, the rig cameras that see the mast, its bending mode,
  the GNSS sky, the recommended height), `check_jetson_report` (round 19: a Jetson check report read from a path in the
  allowed folders: the verdicts with their fixes, the cameras the driver saw and the ports against the plan; the
  report's lines are fenced as data), `get_camera_labels` (round 19: per camera the label's fields, its unit id and
  the QR payload, and whether the lens calibration names that unit), `plan_screen_board` (round 19: a ChArUco board
  for a monitor from its resolution and size: the squares in whole screen pixels, their size in mm, the ruler check,
  the distances the camera's lens reads it at, the warnings), `diff_projects` (two
  projects or git revisions compared by meaning), `lab_versions`, `lab_compare` and `lab_pooled_twin` (the team's lab
  server; publishing stays on the Lab page). The lab tools talk only to a lab you set up: the address on File ▸ Lab,
  a server with a saved token, or `VANTAGE_LAB_URL`. With one lab set up they need no `url`; any other address is
  refused and nothing is sent to it.
- `save_project`, `export_files`, `get_recent_activity` (what you changed in the window), `get_project_data` and
  `vantage_status`.
- `import_vehicle`, which replaces the vehicle with a model file as File ▸ Import ▸ Vehicle model does: units, up and
  forward taken from the file or guessed (the report says which, so a wrong guess can be given), wheels found, the
  ground on the tyres and the origin at the rear-axle centre, glass made a forbidden mount zone. `import_layout`
  brings in a camera layout from a CSV or the extrinsics JSON as a new variant. Both are one undo step.
- The `aim` operation of `edit_project`: a camera aimed at a point (`{"op": "aim", "target": "camera", "id": "F",
  "props": {"at": [8, 0]}}`), along the body's outward normal (`{"along": "normal"}`) or with its roll levelled
  (`{"level_roll": true}`), mirrored to a linked partner as any change is.
- In the window: `set_view` (a view such as persp, top, side or the view through a camera, an orbit, overlays, the
  heatmap), `render_view` (the shaded 3D view at 1–4 times its size to a PNG, returned as a picture too) and
  `turntable_video`.
- Background jobs: `start_job` runs any tool in the background and returns at once; `get_job` reads its progress and
  result (`wait_s` waits for it), `cancel_job` stops it and `list_jobs` lists them. Jobs run one after another.

- `read_more` (the rest of a result that was too long) and `assistant_spend` (the in-app assistant's cost ledger
  for a month: calls, tokens, estimated cost per model, the monthly cap; figures only).
- `edit_project` on the ECU also sets its compute platform (`"props": {"platform": "<id>"}`) and its further
  compute units (`"units": [{"platform": "<id>", "name": …, "location": …, "x": …, "y": …, "z": …}]`); the ids are
  in `get_project_data`'s `library.compute_platforms`. Cameras keep their physical ports; one whose port is gone
  becomes unassigned and the change says which.
- `edit_project` on a lidar's sensor model attaches a scan-pattern description or clears it:
  `{"op": "set", "target": "sensor_model", "id": "<model id>", "props": {"scan_pattern": {"kind": "rosette", …}}}`
  (`null` clears it). The description is checked ([its keys](lidar-scan-patterns.md)); a built-in library model is
  not changed: the pattern goes on a copy whose id the change names, for a sensor's `model_id`.

**Beyond tools.** The server speaks MCP 2024-11-05 to 2025-11-25 (134 tools, 103 listed by default):
- **Resources:** the project by URI, read through the tool that computes it, so always current:
  `vantage://status`, `vantage://overview`, `vantage://project-data`, `vantage://coverage`, `vantage://issues`,
  `vantage://seams`, `vantage://requirements`, `vantage://design-log`, `vantage://view/top.png` and more.
  - **Templates:** `vantage://camera/{tag}`, `vantage://study/{name}` (any study's last result, such as
    `power_budget` or `rig_perception`), `vantage://view/{view}`, `vantage://docs/{name}` and `vantage://job/{job_id}`.
  - **Subscriptions:** a client that subscribes is told when the project changes, in the window or on the file.
- **Prompts** for the common workflows: design review, a rig from a brief, closing blind spots, the calibration
  plan, checking a recording, perception in the loop, comparing variants, explaining an issue, and starting from a
  vehicle model.
- **Argument completion** for prompts and resource templates: camera tags, study names, documentation pages, jobs
  and file paths (at most 100 values, with the count of all and whether there are more); the camera counts a
  prompt offers go up to the ports of the project's compute units.
- **Progress, cancellation and logging:**
  - a call with a progress token reports its progress every 2 s;
  - a cancelled call stops: a batch run's process at once, a study at its next check;
  - log messages follow the level the client sets.
- **Structured content:** every JSON result also comes as structured content.
- **Order:** calls run in the order they arrive. Reads run side by side; a change waits for every call before it.

**Claude inside the window.** The assistant panel on the right (Ctrl+J) has a switch at the top. **Groq assistant**
is the in-app assistant: Groq, or Claude through the API, set in Preferences ▸ Assistant; it proposes changes for you
to apply. **Claude Code · MCP** is a terminal in the same panel. Claude Code starts there by itself the first time,
on your Claude subscription, and works on *this* window even when several are open, so its changes appear beside
the conversation (Ctrl+\` goes straight to it). The terminal is your shell, in the project's folder. It handles
colours, Claude Code's interface, copy and paste (Ctrl+Shift+C / Ctrl+Shift+V) and scrollback (the wheel, or
Shift+PageUp). Keys go to the shell while it has focus. It needs the optional `pyte` package
(`sudo apt install python3-pyte`, `pip install pyte`, or the `[terminal]` extra; the Linux downloads include it) and
runs on Linux.

**What Claude cannot change.** Locked cameras and sensors (Claude may lock one, never unlock it), unit calibrations,
stream sources, the fleet, photos, the Copilot's approval records and the automation settings. The vehicle model
changes only as a whole, through `import_vehicle`, as one undo step.
Runs such as CARLA drives still go through a Copilot plan that you approve in the window.

## Environment variables

Besides the lab's (`VANTAGE_LAB_URL`, `VANTAGE_LAB_TOKEN`, `VANTAGE_LAB_ALLOW_HTTP`) and the MCP server's
(`VANTAGE_MCP_ROOTS`, `VANTAGE_MCP_READONLY`, `VANTAGE_MCP_ALLOW`, `VANTAGE_MCP_DENY`, `VANTAGE_MCP_TOOLS`), described
above:

| Variable | What it does |
|---|---|
| `VANTAGE_PUBLIC_DATA` | a folder with your own copy of KITTI's raw calibration or nuScenes' tables: the validation suite's model `public_rigs` then runs three more checks on them ([validation-public-rigs.md](validation-public-rigs.md)) |
| `VANTAGE_OCCLUSION=painter` | build the occlusion maps and the body's plan outline with the QPainter rasterisers used until 0.10.0, for comparison ([development.md](development.md)). The sample's figures are then those of 0.10.0 (0.010 m² blind instead of 0.005 m²) |
| `VANTAGE_SOFTWARE_3D=1` | the QPainter 3D view, as `--software-3d` |
| `VANTAGE_NO_KEYRING=1` | never use the system keyring: the assistant keeps its key in a private file in the settings folder |
| `VANTAGE_MODEL_DIR`, `VANTAGE_FOUNDATION_DIR` | where downloaded detector models and foundation models are kept (default: `models` and `foundation` in Vantage's data folder) |
| `VANTAGE_PERF_DIR` | where the learned detection model keeps its records (default: `perf_model` in the data folder) |
| `VANTAGE_CARLA_PYTHON` | CARLA's client Python, when it is not the one the CARLA page chose |
| `VANTAGE_GPU_LOCK` | a lock file held while a foundation model runs on the GPU, so that jobs sharing the GPU take turns |
| `VANTAGE_TIGOR_PHOTOS` | the path of the sample's studio photo archive, which is not distributed with Vantage |
| `VANTAGE_EDGE_MQTT_PASSWORD` | the edge watchdog's MQTT password, read from the service's environment so that it never sits in a file |
| `VANTAGE_OPENCL=1` | let OpenCV use OpenCL (the Detection page's OpenCL back end). Without it Vantage keeps OpenCV's OpenCL off, because it otherwise opens a context of about 260 MB on the GPU in every Vantage process |
| `VANTAGE_COACH_TOKEN` | the calibration coach's pairing token, as `--token` |
| `VANTAGE_TS_EXE`, `VANTAGE_TS_SOCKET` | the calibration coach with `--tailscale`: the `tailscale` command to use and the socket of a `tailscaled` of its own (a userspace install), as `--ts-socket` |

The automation command and `--on-change` receive `VANTAGE_PROJECT`, `VANTAGE_VARIANT`, `VANTAGE_EXPORT_DIR`,
`VANTAGE_SUMMARY`, `VANTAGE_CHECK_EXIT` and the others listed on the website under
[Automation and CI](https://sherin-sef-ai.github.io/Vantage/docs.html#automation).
