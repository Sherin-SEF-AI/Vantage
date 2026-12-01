# Changelog

Versions follow [semantic versioning](https://semver.org). The top entry is what the release notes on GitHub show.

**Linux only since 2026-11-24.** Vantage is released for Linux (x86_64, and arm64 for NVIDIA Jetson). The Windows and
macOS packages were withdrawn from every release; their code stays in the source but is no longer built or tested.

## 0.11.0 — 2026-11-25

A release from a review of the whole code base: security fixes, a common foundation under every study page, a faster
and more exact occlusion engine, five new studies that ask harder questions of a rig (what it resolves, what it keeps
at speed, what traffic hides), a compute model that is no longer one Jetson with eight ports, and a window that tells
you what is out of date. The feature freeze of 0.10.0 ended with it.

**What changes for you** (read this before upgrading)

- **Published sample figures moved by a few 5 cm cells.** The body's outline on the ground grid is now exact; the old
  one marked cells the body does not touch (19 of 2,808 on the sample). On the sample: ROI 34.46 → 34.51 m², blind
  0.010 → 0.005 m², covered 99.97 → 99.99 %. `VANTAGE_OCCLUSION=painter` brings the old rasterisers back for
  comparison.
- **Plan approvals must be given once more.** An approval is now signed with a key of this machine and names the plan
  and the project file; approvals from 0.10.0 show **Approve here** on the plan card and in the Plans window. A plan
  approved before the project's first save, or in a project since moved, copied or saved under another name, asks once
  more too. `vantage --run-plan` exits 10 for a plan approved elsewhere, for another project, or edited since.
- **The MCP server reads and writes only inside allowed folders:** your home and the temporary folder by default, plus
  the project's folder; `--root DIR` (repeatable) or `VANTAGE_MCP_ROOTS` replaces the default list. A path outside
  them is refused, and so is an export, render or batch run whose default place lies outside them (give a path).
  `read_requirements` reads documents only there too.
- **The MCP server lists 95 of its 126 tools by default.** Plain study readers are read through
  `get_studies(study=…)`; every old tool name still works when called; `--tools all` lists everything.
- **MCP result shapes:** long lists are paged (`cursor`, `limit`, `total`, `next_cursor`); a result that is cut names
  a `read_more` cursor; text that came from a file, a note or a colleague is wrapped as `<<<UNTRUSTED …>>>`.
- **`run_batch` over MCP accepts only listed options**; anything that starts a process, a download or a server is
  refused there, and so are a lab server, writing into your own record stores, and watchers (run those from the
  command line or approve a plan in the window).
- **The lab client sends its token only to the server it was issued for**, and refuses plain http to anything but
  localhost unless `VANTAGE_LAB_ALLOW_HTTP=1`. In the app and Claude's lab tools `VANTAGE_LAB_TOKEN` needs
  `VANTAGE_LAB_URL` beside it (the batch `--lab-*` options use it for the URL they are given).
- **Project format 2.** Older files are migrated on reading; a file from a newer Vantage is refused with a clear
  message. A hand-edited file with a wrong-shaped part, or text where a number belongs, is refused naming the field
  (it used to fail with an internal error).
- **The library's KITTI lens is the calibrated one** (4.33 / 4.59 mm with barrel distortion, 88° / 83° horizontal in
  place of a 4 mm pinhole's 78°): a project using `kitti_4mm` or `kitti_4mm_mono` gets a wider field.
- **A compute record whose port count is not 8** is laid out in deserializers of four (ports 9–12 are board C, where
  they used to count on B).
- **The Jetson camera config is not written for a project whose computer is not a Jetson** (x86 IPC, DRIVE AGX): the
  export says why, and `--export` without `--formats` leaves it out.
- **Importing KITTI's raw calibration** gives a rectilinear lens with KITTI's own plumb-bob terms, exactly, where it
  was a Kannala–Brandt fit to 0.3 px.
- **A polygon ROI is filled without Qt:** a cell whose centre lies within 1/128 of a cell of the polygon's outline can
  differ from before.
- **Study pages:** Run is disabled while a run is in progress; a failed run shows a red line with the error and Copy
  in place of a message box; a study's own settings no longer re-run the coverage analysis.

**Security**

- Lab: the token is bound to its server's origin and never follows a redirect elsewhere; plain http is refused except
  to localhost; files belong to the team that uploaded them, and knowing a file's SHA-256 is not enough to read or
  reuse another team's file.
- Lab server: HTTPS (`--cert`, `--key`), a request timeout (`--timeout`), a rate limit (`--rate-limit`, 429 with
  Retry-After), size limits (413, 414), tokens that expire (`--days N`) and can be revoked.
- `vantage diff path@REV` and the `diff_projects` tool refuse a revision that starts with `-`.
- MCP: every path a tool takes is confined to the allowed folders (`--root`, `VANTAGE_MCP_ROOTS`); every tool states
  what it does (reads, edits, runs, exports) by an explicit entry, and a test fails for a tool without one;
  `run_batch` goes through an allow-list.
- MCP: `vantage --mcp --read-only` offers and runs only tools that read. `--allow` and `--deny` choose among five
  groups (read, simulate, edit, run, export); `--save-consent` stores the choice and `--show-consent` prints it, the
  window enforces it for every client, and Preferences shows it as checkboxes. Clients are told when the list changes.
- Plan approvals are signed (HMAC with a key of this machine) over the plan and its project; a copied, edited or
  foreign record is not an approval.
- Text from outside (notes, requirement documents, file names, lab comments, design-log entries, tool results, the
  page state) reaches a model only as fenced data, and a forged fence terminator cannot close the fence. 29
  prompt-injection cases run offline in the tests and as an opt-in benchmark category (`--category injection`).
- `docs/security.md` describes the model and what it does not protect against; `SECURITY.md` says how to report.

**New studies**

- **Effective resolution** (Analysis ▸ Effective resolution; `--effective-resolution`, export `effective_resolution`,
  tool `get_effective_resolution`): beside the pixel density on a target facing the camera, the density along and
  across the ground and on a vertical surface, and what the lens and pixels resolve (MTF50 and MTF10 against Nyquist:
  diffraction, pixel aperture, defocus, motion), every input marked datasheet or assumed. On the sample 100 % of the
  ROI passes 3 px/cm facing the camera and 45 % along the ground.
- **Motion and shutter** (Analysis ▸ Motion and shutter; `--motion`, export `motion_and_shutter`, tool
  `get_motion_and_shutter`): motion blur per camera at a speed and yaw rate, the longest exposure and the top speed at
  which each camera still meets the minimum density, and for rolling shutters the row times, the skew and the error of
  an uncompensated lidar point. The page raises no findings until you set or confirm the speed and the exposure, and
  marks the readout time as assumed until you enter your sensor's.
- **Lidar scan patterns** (Analysis ▸ Lidar scan patterns; `--lidar-patterns`, export `lidar_scan_patterns`, tool
  `get_lidar_scan_patterns`): a lidar model can describe its scan as data (per-channel azimuth offsets, a two-prism
  rosette, a raster); the study reports points on a target against integration time, line gaps and field coverage
  after N frames. Lidar and radar coverage, occupancy, the FMCW study, the simulated sweeps and the lidar–camera
  calibration planner count such a lidar by its pattern. A pattern is attached to a lidar model on the page or with
  `edit_project`; four generic patterns can be tried on a project's lidars (`--lidar-patterns-as`, "Try as"); they are
  not products. Lidars without a description are unchanged.
- **Traffic occlusion** (Analysis ▸ Traffic occlusion; `--traffic-occlusion`, export `traffic_occlusion`, tool
  `get_traffic_occlusion`): five fixed traffic scenes (a car ahead, a truck alongside, a bus at a junction, parked
  cars, stop-and-go) and your own neighbours stand around the car as occluders; per scene the ground and the range per
  class that remain against the empty road, per camera and lidar; the picked scene's neighbours can be drawn in the 3D
  view (View ▸ Overlays ▸ Traffic neighbours). On the sample, stop-and-go takes 74 % of the seen ground; a roof lidar
  keeps 91 % of its ground beside a truck (the sample's Data rig variant). The page has the **By extent** switch too.
- **Extent occlusion** (a **By extent** switch on Perception range, Risk-weighted coverage and Traffic occlusion, and
  **Cameras: by extent** on Lidar and radar coverage; off by default; `--extent-occlusion`, tool
  `get_object_visibility`): an object is hidden by its extent, not its centre: seen when at least half of it shows (an
  assumed share), and its pixel height is the visible part's.
- **Compute platforms and Compute and links** (Analysis ▸ Compute and links, and Choose the platform… in the Compute
  inspector; `--compute-links`, `--compute-platform`, export `compute_links`, tool `get_compute_links`): the rig's
  computer is data (deserializers, link type and rate, CSI-2 lanes, Ethernet, power, NVMe) from a library of seven
  platforms or your own, and a project can hold several units. The camera limit, port checks, link budget, clock tree,
  sync plan, cable routes and harness (to each sensor's own unit), power and recording budgets and the Jetson camera
  config follow it. On the page you choose each unit's platform, add or remove units (one undo step each) and try a
  platform without changing the project. Projects without a platform behave exactly as before.
- **Lenses can carry OpenCV's radial and tangential terms** (`radtan`: k1, k2, p1, p2, k3), read wherever a camera is
  projected or exported: the simulator rig and its ground truth, log replay, gradient refinement, the edge watchdog,
  USD and NCore, Foxglove and Rerun, NAVSIM and the stack exports. Files of lenses without terms are unchanged.

**The engine**

- Occlusion cube maps are built with a depth buffer in numpy in place of QPainter's painter's order: about twice as
  fast per map, with no global lock, so experiments and the optimiser run 2 to 3.5 times faster. Triangles that cross
  are ordered correctly (the painter stored a farther surface in up to 0.5 % of a camera's texels).
- An experiment's results no longer depend on the number of workers (a cube map built within a millimetre of a
  position used to answer for it).
- The coverage analysis runs without PyQt6.
- One result cache and one registry of the 65 studies replace the private caches of 27 modules; the same seed gives
  the same relit frames in every process (a salted `hash()` had made them differ run to run).

**The window**

- **Out-of-date results are marked.** Every study page shows a badge on a result that belongs to an earlier state of
  the design ("For Data rig: run again") until it is run again; an undo back to that design clears it. All 57 pages
  are on one base or its job manager; pages have Cancel, scroll in a small window in place of squeezing their widgets,
  and drop a result that arrives after another project was opened.
- **Studies dashboard** (Window ▸ Studies…, Ctrl+Shift+D): every study with its state for the design as it is, a
  one-line summary, how long its last run took, and Open / Run / Cancel. Run out of date and Run all start what needs
  nothing from you, two at a time; the rest say what they need. Opening it runs nothing.
- **Job centre** (Window ▸ Jobs, Ctrl+Shift+J): running, queued and recent jobs with progress, the page that started
  each, Cancel per job and Cancel all, and a failed job's error with Copy.
- **Layout ▸ Compare variants ▸ Side by side:** two variants with their coverage maps at one scale, a difference map,
  every metric with the difference and the better variant, camera pose differences, and the studies both have a result
  for.
- **Compact layout** for small screens (automatic when the window is smaller than 1280 × 720; View ▸ Compact layout).
- **First-run tour:** six steps, skippable, never blocks the window; Help ▸ Show the tour.
- **Preferences ▸ Claude (MCP):** a read-only switch and a box per tool group, with what is in force.
- **Assistant:** a cost ledger of every paid API call (tokens and estimated cost per model, by UTC month), shown under
  the conversation and by `vantage --assistant-ledger`; an optional monthly cap refuses further calls before they are
  sent and warns at 80 %. Claude reads the same ledger over MCP (`assistant_spend`).

**Fixed**

- "wrapped C/C++ object of type QUndoStack has been deleted" when a window closes or is deleted.
- The start window's list of recent projects failed with an error for every project file.
- Vantage could not start on Python 3.10 and 3.11 (three modules used syntax that needs 3.12).
- Results written into the wrong project: an installation check, a CARLA drive, a fleet-twin drive, a thermal sweep, a
  board plan or a sample dataset that finished after another project was opened is now dropped or reported as the
  earlier project's.
- Closing the window, or deleting a page, while a background job was still running could crash Vantage: the job's
  thread reported to an object being deleted at that moment. Jobs now report through one object that lives as long
  as the application.
- CARLA live rig: Stop live pressed while the rig is still starting, opening another project, or closing the page or
  window now always stops the live server; it could be left running until the app quit.
- Optimise placement: Stop stopped every running job of the window; a search that failed left the button on "Stop".
- Lab: a publish never replaces a colleague's newer version silently (it stops, shows what was published since and
  asks); the project list follows the server; a diff no longer lists cameras that did not change.
- Perception range: picking another weather condition (back to Clear after night or fog) left the page on the old
  condition's figures until Run.
- Thermal cameras: "Add a thermal camera" placed the camera 28 mm ahead of the body; the thermal camera's bars sat
  below the visible part of the range chart.
- GNSS sky overlay and lidar points now show in rendered images, turntables and recordings.
- Aerodynamics: Cd, frontal area and mass showed 0 where the model works them out; they show the figure used.
- Foundation models: the page imported torch and transformers when it opened. Install guide: the coach read the API
  key from the keyring when the page opened and every half second while running.
- Imaging radar: empty panels on a rig without an array radar; the page now says what it needs and offers a try.
- The nuScenes reference project's front camera sat 6 mm under the template's roof and saw nothing.
- The Issues list's Ask and Show buttons could be drawn over each other; seam advice survived a variant switch; chart
  axis labels overlapped on the event-camera and exposure pages; SOTIF names were cut off; trigger firmware, road and
  body motion and several other pages squeezed their panes into each other in a short window.
- Design agent: the camera limit was fixed at 8; it follows the compute platform.
- Experiments: changing Workers marked a result out of date.
- Map captions could print a blind area one thousandth off the metric beside it.
- `requirements.json`'s inputs key changed between two identical runs (it hashed a memory address and the variants'
  creation times).
- Two lenses that differed only in their distortion terms could share cached rays (sample dataset, camera view,
  relighting, thermal and vibration drift); a recording's scaled intrinsics dropped the terms.
- A plan's result shown on its page (rig perception, foundation models, robust perception, risk coverage, design
  agent, fleet twin) was marked out of date.
- Failures that used to pass silently are logged, as warnings with the reason where a result is affected; the
  assistant masks URL passwords even when the credentials module fails.

**Validation**

- 151 checks of 44 models (119 of 37 in 0.10.0), all passing; a full run takes about three minutes. New models: public
  rigs (KITTI and nuScenes calibrations against the planner's own projection), effective resolution (seven checks, one
  against OpenCV to a millionth of a pixel), motion and shutter, lidar scan patterns, extent occlusion, traffic
  occlusion, compute links.
- The technical reference has a method section for every model the suite checks (23 added).

**For developers**

- Tests are in tiers: `pytest -m "not slow and not gui and not subprocess"` runs about 2,600 of 3,700 tests in six
  minutes; timing checks scale with `VANTAGE_PERF_FACTOR`. GitHub runs lint (ruff) and the fast tier on every push and
  pull request, and the whole suite nightly.
- `vantage/batch.py`, `vantage/sim/carla_bridge.py`, `vantage/ui/assistant.py`, `vantage/core/exporters.py` and
  `vantage/assistant/copilot.py` (between 3,200 and 5,600 lines each) were split into parts by what changes together;
  every name is still importable from the original module, and outputs, the command line and the order of the export
  formats are unchanged.
- `vantage.core` imports without the UI, the assistant, the MCP server or Qt (test-enforced).
- `packaging/make_site.py` builds the website's guide from `docs/user-guide.md` and checks that the documents agree on
  the facts they share; `docs/development.md` describes the page base, the study registry, the cache, the tiers and
  the split modules.
- CONTRIBUTING, SECURITY, a code of conduct, issue and pull-request templates, dependabot, pre-commit,
  `constraints.txt`; dependencies carry upper bounds on the major version.

**Limits of what is new**

- The compute platforms' datasheet figures and several paper citations were entered without network access and are
  marked where they are from memory or assumed; check them against your hardware's documents.
- Effective resolution: no library lens has an off-axis MTF figure, so the field edge uses the centre MTF; defocus
  rests on a focus distance derived from the stated focus range.
- Motion and shutter: readout time and exposure default to the sync study's assumed values.
- Lidar scan patterns: no vendor pattern is in the built-in library (figures could not be sourced offline); the ground
  density map, occupancy and simulated scans use the pattern only where docs/lidar-scan-patterns.md says.
- Traffic occlusion runs in clear weather on flat ground; a neighbour's shadow edge is placed to about half a texel of
  the occlusion map (about 1.2 m at 20 m from a camera 2.5 m up).
- The USD lens-distortion attribute names and the NCore OpenCV-pinhole coefficient layout were written without the
  vendors' documents at hand; the terms are also written under `vantage:lens:radtan`.
- The prompt-injection benchmark questions have not been run against a real model here (they cost API calls).
- CI's parallel run (`pytest -n auto`) and Python 3.10 were checked by syntax only before the first push.

**What it does**

Place cameras (visible, thermal, event), lidars (time-of-flight and FMCW), radars (including 4D imaging), GNSS
antennas and IMUs on the vehicle and the rig; prove what they record, through every study from coverage to timing,
heat, vibration and perception in the loop; design the frame, brackets, trigger firmware and cleaning around them;
calibrate and check them against recordings; hand the calibration to the data pipeline; drive the rig in CARLA with
ground truth, faults, detection quality and campaigns; keep the project in git and share it through a lab server;
and let the Copilot, or Claude over MCP, do the work with you, every change an undo step and every run your
approval. Free software under the GNU General Public License,
version 3 or later; the reference stitchers are Apache-2.0.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.11.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.11.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- **Not yet validated on a real fitted rig.** Every figure comes from models, simulation (CARLA) and synthetic
  captures. The validation suite shows the models compute what their methods say against independent references; it
  does not show that they match your vehicle. The as-built check and the drive-log check are ready for the first
  recording of a fitted rig, which will tell how close the plan comes in practice.
- Library figures are the makers' stated values (see the library's sources), not measurements of your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. The bundle was built and self-tested on GitHub's arm64 machines, not yet on
  a Jetson; on a Jetson, OpenGL comes from NVIDIA's driver. Running from source on a Jetson AGX Orin with JetPack 7
  was tested on the device ([docs/install.md](docs/install.md)).
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to the provider you choose
  (Groq or Anthropic); it is off until you give it a key, and it proposes design changes for you to apply rather
  than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- New in 0.7.0:
  - **Gradient refinement and log replay need PyTorch**, which the downloads leave out: they say so when started. Run
    Vantage from source with `pip install torch` for them; log replay is practical only on an NVIDIA GPU with CUDA.
  - **Log replay** compares rigs on re-rendered images, not real ones. It scores only what the lidar rebuilt, so its
    absolute recall reads higher than real frames give; traffic lights are mostly not rebuilt and are not assessed; a
    narrower lens cannot be credited with detail the recording never held.
  - **Online self-calibration** uses depth edges by default; its outline and ground factors are off because they gave
    false readings on CARLA drives. It has been checked on CARLA drives only.
  - **SUMO traffic** needs SUMO (`eclipse-sumo`) in the Python that runs the CARLA bridge. The road networks CARLA ships
    for Town01, Town04 and Town05 have no traffic lights (choose *generate*); SUMO's pedestrians are not synchronised.
    CARLA's radar gives every point of a vehicle the vehicle's own velocity, so a turning vehicle's yaw rate is not in
    its radial velocities.
  - The clock-tree, exposure and thermal-vibration figures are typical values with their sources, not measurements of
    your units.
  - A busy camera frame with no calibration board takes up to about 1.5 s to reject in the lidar–camera board
    search (about 2 s in the lens calibration's).
- New in 0.7.1:
  - Saved projects whose sensor mast passes through a roof rack are not changed on load; move the mast, or remove
    and re-add it, to stand it on the rack.
  - The C++ bird's-eye stitcher still clips exposure gains to 0.4–2.5 without saying so.
- New in 0.8.0:
  - The Claude Code terminal needs a pseudo-terminal: Linux and macOS (Windows runs the MCP server, not the
    terminal panel). From source it needs the optional `pyte` package (`sudo apt install python3-pyte` or
    `pip install pyte`); the Linux downloads include it.
  - Claude Code itself is not part of Vantage: install it and sign in with your Claude account. Claude's answers
    and changes can be wrong; each change is an undo step, and runs still need your approval.
  - Tested with Claude Code 2.1. The terminal covers what Claude Code, shells and common tools use; other
    full-screen programs may draw imperfectly.
  - A conversation continued from the history carries a summary of the old one, not the old conversation itself.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.
- New in 0.9.0: the limits of perception in the loop and of the library and the bridges are in the 0.9.0 entry
  below.
- New in 0.10.0: the limits of the new sensors, hardware and lab are in the 0.10.0 entry below.

- New in 0.11.0: the limits of what is new are in their own section above.

## 0.10.0 — 2026-11-14

A large release, and the last before a feature freeze: the next releases fix, harden and validate what exists. New
sensors (thermal, event, FMCW lidar, 4D imaging radar), the rig's mechanics, firmware and safety analysis in the same
project, projects in git and a team lab server; and the fixes found by filming real Claude Code sessions and by a bug
hunt through the command line, the MCP tools and the window.

**New sensors, hardware and the team's lab.** Thermal and event cameras, coherent FMCW lidar and 4D imaging radar join
the rig; the mechanical, embedded and safety work around it is designed in the same project; projects live in git as
folders and teams share them through a self-hosted lab server.

**New sensors**

- Thermal cameras: Teledyne FLIR Boson+ 640/320 (18 lenses), FLIR ADK, Teledyne FLIR Tura (24/42/70°) and the Lynred
  PICO640S in the built-in library, every figure from the makers' datasheets (NETD, f-number, transmission, band, frame
  rates, export variants).
- Analysis ▸ Thermal cameras at night: detection, recognition and identification ranges of a pedestrian, cyclist and
  car for every camera on a clear night, in fog (Mie-modelled radiation or advection fog), in heavy rain and on a hot
  summer road, thermal (Planck, ISO 7730 clothing temperature, FLIR humidity transmission, NETD and f-number) against
  visible cameras in UN R112 low and high beam (a photon budget); which camera sees the pedestrian first.
- The hot-road contrast inversion is found and flagged; a thermal camera behind the windscreen is a critical issue
  (glass is opaque from 8 to 14 µm) unless an IR window is set.
- Five validation checks: Planck against its series, Johnson ranges against Lynred's datasheet, the R112 table points,
  Mie against Bohren & Huffman, the model fogs' visibility.
- **FMCW lidar** (Analysis ▸ FMCW lidar): the radial velocity of every lidar return (4D clouds as PCD, PLY and a ROS 2 bag), the
  car's velocity and yaw rate from one sweep, moving points from Doppler alone, on a scripted scene or any CARLA drive
  (with CARLA's own velocities; cross-checked against CARLA's radar Doppler).
- Sunlight and cross-talk, time of flight against FMCW, per condition (night to low sun ahead), from the ASTM G173
  solar spectrum and the heterodyne antenna theorem; interference from other test cars' lidars.
- FMCW lidars in the library: Aeva Aeries II and Atlas, Voyant Carbon 30 and Carbon 60 (FMCW, ranging 'fmcw').
- **Imaging radar** (Analysis ▸ Imaging radar): every radar as a 4D MIMO imaging radar: virtual array, resolution and
  sidelobes with a uniform, Hann or Taylor taper, grating lobes, a beam map and a 3D lobe; detection range per class
  over the road with two-ray fades; the bumper cavity's and the road's ghosts; mounting advice (gap, tilt, fascia
  thickness, pitch); the zone model beside it.
- Radar library: TI AWR2944EVM, TI MMWCAS cascade (4- and 2-device MIMO), Continental ARS 548 RDI as an array, Arbe
  Phoenix (`ranging='mimo'`), every figure marked stated, derived or assumed.
- Materials: measured 77 GHz road permittivities (Kurz et al. 2021) and the road's Fresnel reflection.
- Validation: uniform-array beamwidth and taper sidelobes, the Taylor taper against SciPy, the fascia slab against
  Fresnel, two-ray against its closed form, the TI cascade against its design guide.
- Event cameras: Prophesee EVK4 HD (Sony IMX636), EVK5 HD (IMX646) and EVK3 GenX320 in the built-in library with the
  makers' stated figures (threshold, latency at light levels, dynamic range, readout rate, formats) and their lenses.
- **Event cameras** (Analysis ▸ Event cameras): each event camera's event rate and data rate over a drive (EVT 2.0 / 2.1 / 3.0), the
  readout cap and the events it drops, motion blur against the RGB cameras' smear, and a tunnel exit with a stopped
  car, where the RGB camera's ISP output loses the car while the event camera keeps it.
- An event model (ESIM with v2e's mismatch, leak and shot noise, a latency-driven photoreceptor, refractory period,
  dynamic range and readout cap) and EVT 2.0 / 3.0 writers and readers.
- CARLA: event cameras are recorded with CARLA's DVS camera beside a reference view; the bridge writes events/ (npz
  and EVT 2.0) and compares the DVS with the model on the same frames.
- The recording budget and the Issues list know an event camera's data rate.

**Safety and the rig's upkeep**

- **SOTIF matrix** (Analysis ▸ SOTIF matrix): ISO 21448 triggering conditions against the rig's functional
  insufficiencies.
  - **Conditions:** rain, fog and snow bins, night, low sun, lens dirt, the blind volume, housings and a tunnel exit;
    thermal and event cameras when fitted.
  - **Columns:** range below the stopping distance per class, a child hidden ahead, field of view lost.
  - **Sources:** every cell is measured by an existing study and cites it.
  - **ODD speed limit:** UN R157's careful-driver model (or its ALKS model, or AASHTO's) on each road surface.
  - **Areas:** ISO 21448's known and unknown areas.
  - **Requirements:** a trace to the scorecard, and proposals added as one undo step.
  - **Exports:** JSON, CSV, HTML and PDF. It supports a safety case; it is not a certification.
- **Cleaning and de-icing** (Analysis ▸ Cleaning and de-icing): washer nozzles, air nozzles and lens heaters on
  cameras and lidars, from makers' datasheets (ARaymond, HELLA, Solero, e-con Systems, LG Innotek) or your own
  figures.
  - **Spray:** exact cone coverage of each window, and where it misses.
  - **Duty and tank:** clean time, duty cycle and tank runtime over a shift (dirt rates and doses marked as
    assumptions).
  - **Heaters:** steady lens temperature and ice-clearing time at speed and ambient, from a heat balance fitted to
    e-con's measured warm-ups.
  - **Hooks:** power-budget loads and harness runs, a 3D view of the cones, and a layout proposal.
- Validation: five new checks:
  - stopping distance against a time-stepped integration;
  - WSDOT/AASHTO sight distance, exact on all 12 rows;
  - spray cone against closed forms;
  - flat-plate convection against two published worked examples;
  - heater fit against e-con's measurements.

**Building the rig**

- **Frame** (Analysis ▸ Frame) turns the roof rig into a T-slot aluminium frame. Members come from cited 80/20, IPS
  and Framing Technology profiles, with plates under every sensor, corner brackets or anchors, and roof-rail feet. The
  page gives a cut list, a stock plan and a BOM (CSV and PDF), CNC plate DXFs, a watertight STL per part, and a STEP
  AP214 assembly that OpenCASCADE reads back. "Add to rig" makes the frame the rig in one undo step.
- **Frame modes** (Analysis ▸ Frame modes) is a quadratic-tetrahedron modal analysis of the frame: sensors as rigid
  masses, feet fixed or on roof springs, and animated mode shapes. It takes the ISO 8608 road through the modes to
  each sensor's angular jitter, beside the one-mode beam estimate. It is validated against Euler–Bernoulli (cantilever
  and free-free beams, within 0.9 %) and Leissa's cantilever plate (within 1.4 %).
- **Aerodynamics** (Analysis ▸ Aerodynamics) gives the rig's drag from cited bluff-body coefficients (not CFD), the EV
  range it costs at 100 and 130 km/h, and vortex-shedding lock-in speeds against the frame's modes with Scruton
  numbers. It also builds a 130 km/h + crosswind wind load per sensor and passes it to the vibration model
  (`thermo_vib.wind_response`) and the FE model.

**Embedded hardware and calibration**

- **Trigger-box firmware (Embedded ▸ Trigger firmware):**
  - Buildable projects that fire every camera trigger line at the sync plan's times, disciplined to the GNSS PPS, for
    four targets: RP2040 (C, pico-sdk, PIO), STM32F411 (C, timer output compare), RP2040 (Rust, rp2040-hal) and Jetson
    (libgpiod).
  - Each has a self-test pattern, the pins you choose, and a README with wiring, build and flash commands.
  - Each project's scheduling core is compiled and simulated here: every pulse on its tick with an exact clock; within
    35 ns of the plan with a 30 ppm crystal and 20 ns PPS jitter; the RP2040 PIO programs checked cycle by cycle; the
    Rust core identical to the C core, number for number.
- **Edge watchdog** (`python -m vantage.edge`, Embedded ▸ Edge watchdog):
  - A headless in-car service that watches every camera stream (frame rate, drops, stalls, frozen and dark images,
    sync skew) and whether a camera has been knocked.
  - It alerts on a local status page, MQTT, a webhook, its log and a buzzer line. No Qt, no OpenGL, no cloud.
  - Knocks are detected from each camera's direction of travel against the rest of the rig, and from the own body's
    edge.
  - One configuration file and a hardened systemd unit are exported from the design. Dry runs on recordings have
    faults written in and scored.
- **Thermal intrinsics (Calibrate ▸ Thermal intrinsics):**
  - Each camera's fx, fy, cx, cy and k1–k4 as curves of temperature, cross-validated linear or quadratic, with
    intervals.
  - Compensation for a capture's temperature.
  - Calibration files carry `temp_c` and the curves, in OpenCV YAML and a Kalibr `thermal` block.
  - Simulated sweeps from cited material data, labelled as synthetic.

**Simulation**

- **Your own vehicle in CARLA** (Simulate ▸ Composite my body into a drive…; Live rig ▸ My vehicle's body). CARLA
  renders its own car; Vantage now composites your project's body, rig parts and
  sensor housings into CARLA's camera images — exact through each camera's lens, lit by CARLA's sun — into the lidar
  sweeps (points your body blocks) and the ground truth (ego class, an ego instance id, the body's range). Recorded
  drives get a composited copy; the live CARLA rig composites every frame (3–7 ms at 480 × 384) and can be switched
  off. CARLA's own car where your body does not cover it is filled from neighbouring frames or inpainted.
- **The as-built check and the drift indicator now work on CARLA drives.** On CARLA's own car the check gave false
  corrections of 1.7–3.6° on 7 of 11 correct cameras and could not check the front camera; on the composited body it
  found 6 of 7 turned cameras to within 0.02° (front camera included), with one false alarm.
- **Exact body outline for the as-built check** (`exact_body`): the planned outline traced exactly instead of through
  the 0.35° occlusion cube, removing a ~0.3° bias on cameras that see a straight body edge.
- **OpenUSD export** of the rig: the body with materials, rig parts, every camera as a USD camera with exact
  intrinsics (fisheyes through NVIDIA's OpenCV-fisheye lens schema), lidars and radars with their parameters, bumper
  fascia and glass with their 77 GHz permittivity and loss tangent; checked with usd-core.
- **NVIDIA NCore V4 export** of the rig (NuRec's input format), read back by NVIDIA's own nvidia-ncore; a log replay's
  Gaussians as an OpenUSD ParticleField3DGaussianSplat.
- **Log replay, exact lens projection (3DGUT).** Each Gaussian is projected through the camera's own model by the
  Unscented Transform and evaluated along each pixel's ray; the rolling shutter is exact per row; lidar beams are cast
  along their exact directions. Measured on the CARLA fisheye drive:
  - held-out PSNR 21.55 dB against 21.50 dB (affine), better on 5 of 6 cameras;
  - lidar p90 range error 2.86 m against 3.33 m;
  - optimisation 23 % faster.
  - It is the new default (`analysis.neural_replay.projection`, `'ewa'` for the old projection).
- **Two opacities.** A lidar opacity per Gaussian, fitted to the training sweeps (glass: see-through for the camera, a
  return for the lidar). Held-out lidar:
  - median error 5.8 cm against 6.9 cm;
  - p90 0.79 m against 2.81 m;
  - beam agreement 92 % against 89 %.
- **Articulated pedestrians.** Walkers are rebuilt as articulated bodies posed per instant: a gait prior from the
  track, fitted to ViTPose-B keypoints of the recorded views (Apache-2.0, downloaded on request). The body is
  Vantage's capsule body, Anny's MakeHuman mesh (CC0, on request) or your own SMPL file (opt-in, non-commercial).
  - YOLOX-S pedestrian rig recall on the re-shot CARLA drive: **77 %** against 18 % with rigid walkers, and 83 % on
    the real recording.
  - On the re-rendered recorded rig: 85 %, the same as the recorded images.
- **Traffic lights.** Traffic-light heads become emissive planes showing the state the recording shows over time.
  - The re-shot drive carries 174 of the recording's 175 traffic-light objects (28 before).
  - Drives without boxes use the detector's lights.
- **Relighting.** Re-rendered frames can be relit to wet road, night (R112 headlamps) or snow, physically (always
  available) or with InstructPix2Pix (MIT, on request, needs diffusers). Relit frames are labelled "relit, not
  recorded" in every export. Measured on the CARLA drive (physical): pedestrians keep their recall in wet and snow and
  lose 25 points at night outside the beam; cars lose 32–55 points. InstructPix2Pix rewrites the scene's content (the
  pedestrian disappears at its default guidance), so it is an appearance what-if only.
- **Log replay page: a "Neural replay" tab** with these settings, the downloads, Measure and Export.
- **Re-drive exports record the extension:** `dataset.json` and the README carry `neural_replay`.

**Projects in git and the lab**

- **Project folders:** save a project as `name.vantage.d/`, a folder of stable, sorted text files (one per variant and
  per study) that git can diff and merge. Saving writes only what changed and never deletes your own files. Zip →
  folder → zip gives identical content.
- **`vantage diff A B`:** a semantic diff of two projects or two git revisions (`rig.vantage.d@HEAD~1`): cameras moved
  by how many mm and turned by how many degrees, lens changes, settings, the fleet, the design log. As text or JSON.
- **Merge driver:** an optional git merge driver (`vantage diff --git-setup`) merges project files by meaning (cameras
  by identity, settings key by key), including zipped `.vantage` files.
- **The lab server** (`vantage --lab-server ROOT`): a small self-hosted registry for a team, with token auth per team,
  immutable digest-addressed versions, compare, sync with a three-way merge, a pooled fleet twin across teams and
  pooled perception records (opt-in per project). It stores files plus SQLite; a backup is the folder.
- **Lab page:** publish, sync, the version history with diffs, the pooled fleet twin; it shows exactly which files a
  publish sends.

**Limits of the new sensors, hardware and lab**

- **Modelled, not measured:** the thermal, event, FMCW and imaging-radar figures come from models with stated
  sources; figures no maker states (event thresholds and noise, the FMCW receiver, the ARS 548's and Phoenix's
  arrays) are marked assumed. CARLA has no Doppler lidar, so FMCW velocities are synthesised from CARLA's own; the
  imaging radar is not a full-wave simulation (no diffraction, multipath off other vehicles, sidelobes or
  interference).
- **Firmware:** the trigger firmware for the RP2040, STM32, Rust and Jetson has not been built or flashed here (no
  cross-compilers); the PIO programs are checked by a simulator written from the datasheet, not by `pioasm`.
- **Thermal intrinsics:** every temperature sweep is synthetic. Sweep your own cameras before trusting a curve.
- **Structure and airflow:** the frame's beams are closed tubes and its joints rigid, so frequencies are upper bounds;
  the airflow figures are not CFD.
- **Your body in CARLA:** on CARLA's own car the as-built check is unusable on a correct rig (false corrections of
  0.7–4.2°); composite your vehicle's body first.
- **SOTIF:** the matrix organises the studies' figures by ISO 21448's areas; it is an engineering estimate, not a
  safety case or a certification.
- **Lab:** git merges files, not meaning, unless each clone registers Vantage's merge driver; binary files (the mesh,
  the thumbnail) cannot be merged. One SQLite file serialises publishes; tested to 16 at once.

**Fixed in the hardening pass** (found by filming real Claude Code sessions and by a bug hunt through the command
line, the MCP tools and the window)

- **One answer to one question.** Claude's `run_study blind_volume` used a coarser grid than the Blind volume page
  and the requirements scorecard, so the same 0.5 m pole read 0 m² unseen there and 0.018 m² here; it now uses the
  project's own blind-volume settings, and says which grid.
- **Issue counts agree.** `compare_variants` and `simulate_changes` counted a different set of issues than
  `get_issues`: the active variant now reports the Issues list as the window holds it (with the findings of studies
  already run), other variants say they count the design rules only, and every place that builds the list passes the
  engine's checks too.
- **The blind ground is placed where it is.** The Issues list placed "mostly …" at the mean of every blind cell, which
  for separate patches fell under the car ("right rear wheel arch" for patches at the rear bumper and two corners); it
  now names the largest patch, at a point inside it. `find_blind_regions` and `look` name places in the same words.
- **Locked devices stay the user's.** Over MCP, fitting a roof rack lifted a locked lidar on the mast, and removing a
  variant deleted its locked cameras; both are refused now, naming the devices, and a preset's reply names what it
  lifts.
- **Whole results over MCP.** Results longer than the in-app chat's 14,000 characters reached Claude cut into invalid
  JSON (`get_requirement_metrics` listed 25 of its 77 metrics, `get_edge_config` stopped inside a lens table); over
  MCP they now come whole, and anything cut is still valid JSON that says so.
- **The requirement reader** reads "a 0.5 m tall child visible anywhere within 2 m" (the blind volume's object, with
  a note when the ROI's distance differs) and "we record 8 hours a day" (one disk set for the day); "we drive 8 hours
  a day" is no longer taken for a disk drive.
- `propose_requirements` refuses a parameter its metric does not take, naming the ones it does (it silently used the
  default object); proposals from separate calls are kept with unique ids; Edit ▸ Undo and Redo name the step.
- On a project file: `get_studies` gives the blind volume `run_study` just computed (it kept asking for it); undo and
  redo are written to the project's log, in the window too; a job cancelled while queued ends at once (`get_job`
  waited for the job ahead of it); an unknown template lists the valid ones; the overview resource no longer
  promises coverage figures it does not hold.
- **Pages follow the active variant.** After a switch the Optimiser kept the variant before's free variables (Start
  then varied nothing, and Apply named a copy of the old variant after the new one); it now rebuilds for the active
  variant and names applied candidates after the variant they came from. The Tolerance study's result is marked for
  the variant and cameras it ran on, and its rows cannot be pinned on another; Imaging radar names the right variant
  without radars; Robust perception's sources follow the variant.
- **Layout ▸ Duplicate variant keeps the hand-set seam angles** (they were dropped).
- **Small screens:** at 1366 × 768 the Optimiser's settings drew over each other and the Camera views and Event
  cameras pages cut controls off; the panels and bars now scroll instead.
- **Command line:**
  - the vehicle-centre export frame is `centre` everywhere. The help, the website and the Copilot called it
    `ground_centre`, which failed after the analysis, and a Copilot export step asking for `centre` silently got
    rear-axle coordinates; an unknown frame is now refused at once;
  - a modifier given without its option (`--formats` without `--export`, `--tolerance` without `--reproduce`, …) is
    refused with a message; before, the window opened, which hangs a headless CI job;
  - the 34 formats the default `--export` leaves out are listed in the docs, and exit code 1 (a usage error) is
    documented;
  - `--reproduce` says when a `--tolerance` pattern matches no number (a typo applied to nothing);
  - the KITTI README no longer points to object files a rig without a lidar does not get, and the blind volume's
    OBJ and JSON say they are in metres at the rear axle, whatever the export frame and units;
  - the sample's recommended layout no longer claims "no blind ground within 2 m" above its own critical issue.

**What it does**

Place cameras (visible, thermal, event), lidars (time-of-flight and FMCW), radars (including 4D imaging), GNSS
antennas and IMUs on the vehicle and the rig; prove what they record, through every study from coverage to timing,
heat, vibration and perception in the loop; design the frame, brackets, trigger firmware and cleaning around them;
calibrate and check them against recordings; hand the calibration to the data pipeline; drive the rig in CARLA with
ground truth, faults, detection quality and campaigns; keep the project in git and share it through a lab server;
and let the Copilot, or Claude over MCP, do the work with you, every change an undo step and every run your
approval. Free software under the GNU General Public License,
version 3 or later; the reference stitchers are Apache-2.0.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.10.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.10.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- **Not yet validated on a real fitted rig.** Every figure comes from models, simulation (CARLA) and synthetic
  captures. The validation suite shows the models compute what their methods say against independent references; it
  does not show that they match your vehicle. The as-built check and the drive-log check are ready for the first
  recording of a fitted rig, which will tell how close the plan comes in practice.
- Library figures are the makers' stated values (see the library's sources), not measurements of your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. The bundle was built and self-tested on GitHub's arm64 machines, not yet on
  a Jetson; on a Jetson, OpenGL comes from NVIDIA's driver. Running from source on a Jetson AGX Orin with JetPack 7
  was tested on the device ([docs/install.md](docs/install.md)).
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- New in 0.7.0:
  - **Gradient refinement and log replay need PyTorch**, which the downloads leave out: they say so when started. Run
    Vantage from source with `pip install torch` for them; log replay is practical only on an NVIDIA GPU with CUDA.
  - **Log replay** compares rigs on re-rendered images, not real ones. It scores only what the lidar rebuilt, so its
    absolute recall reads higher than real frames give; traffic lights are mostly not rebuilt and are not assessed; a
    narrower lens cannot be credited with detail the recording never held.
  - **Online self-calibration** uses depth edges by default; its outline and ground factors are off because they gave
    false readings on CARLA drives. It has been checked on CARLA drives only.
  - **SUMO traffic** needs SUMO (`eclipse-sumo`) in the Python that runs the CARLA bridge. The road networks CARLA ships
    for Town01, Town04 and Town05 have no traffic lights (choose *generate*); SUMO's pedestrians are not synchronised.
    CARLA's radar gives every point of a vehicle the vehicle's own velocity, so a turning vehicle's yaw rate is not in
    its radial velocities.
  - The clock-tree, exposure and thermal-vibration figures are typical values with their sources, not measurements of
    your units.
  - A busy camera frame with no calibration board takes up to about 1.5 s to reject in the lidar–camera board
    search (about 2 s in the lens calibration's).
- New in 0.7.1:
  - Saved projects whose sensor mast passes through a roof rack are not changed on load; move the mast, or remove
    and re-add it, to stand it on the rack.
  - The C++ bird's-eye stitcher still clips exposure gains to 0.4–2.5 without saying so.
- New in 0.8.0:
  - The Claude Code terminal needs a pseudo-terminal: Linux and macOS (Windows runs the MCP server, not the
    terminal panel). From source it needs the optional `pyte` package (`sudo apt install python3-pyte` or
    `pip install pyte`); the Linux downloads include it.
  - Claude Code itself is not part of Vantage: install it and sign in with your Claude account. Claude's answers
    and changes can be wrong; each change is an undo step, and runs still need your approval.
  - Tested with Claude Code 2.1. The terminal covers what Claude Code, shells and common tools use; other
    full-screen programs may draw imperfectly.
  - A conversation continued from the history carries a summary of the old one, not the old conversation itself.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.
- New in 0.9.0: the limits of perception in the loop and of the library and the bridges are in the 0.9.0 entry
  below.
- New in 0.10.0: the limits of the new sensors, hardware and lab are in their own section above.

## 0.9.0 — 2026-11-13

A feature release: the **Install guide** takes a rig fitted to a car from its live streams to a verified
calibration and coverage; **perception in the loop** measures how well a rig's perception will work, not only what it
sees; every library model is a real product; research bridges to the AV stack; and Vantage **runs from source on a
Jetson AGX Orin with JetPack 7**.

**Jetson AGX Orin, JetPack 7** (L4T R39, Ubuntu 24.04): `packaging/jetson/setup.sh` sets up a virtual environment
with apt's OpenCV (built with GStreamer, so `nvarguscamerasrc` and `v4l2src` pipelines open directly), numpy and scipy
with OpenBLAS, and PyTorch on the GPU, and installs the menu entry. Every change for the Jetson is gated on
`vantage.JETSON`, so other systems are unchanged. Details: [docs/install.md](docs/install.md).

**Install guide** (Calibrate ▸ Install guide…, `vantage --install-guide`): a rig fitted to a car from its live streams to a verified calibration and coverage, stage by stage (connect, identify the ports by covering each lens, lens calibrations, aim from the car's own outline with the shim that corrects it, boards, the poses with their 1σ, coverage graded robust/uncertain/blind by that uncertainty, and checks the solve did not use), with Claude as a coach whose figures must all be the guide's. A board planner that meets the requirement in about 15 s, boards on stands for cameras the floor cannot reach, a detector on the board's own plane (more boards found, corners within 0.1 px on synthetic captures), cameras behind glass, and a rehearsal mode. Details and the mathematics: [docs/install-guide.md](docs/install-guide.md).

**Fixes.** API keys pasted with a line break (from a wrapped line or a chat) no longer fail as "Could not reach Anthropic's API": the key fields and the stored keys drop whitespace and invisible characters, and that error, and a library failing on the machine, now say what happened. On a Jetson: number fields drew empty under Qt 6.12 (a spin box with no buttons and a styled border gets a 1 px text field; the buttons are now kept, 0 px wide), and `brotli>=1.2` is installed in the venv, since apt's 1.1 made every successful Claude call fail as a connection error. The Installation check looks for each board on the board's own plane first, since apt's OpenCV 4.6 put every other corner of a small, oblique board 1–2 px off in a pinhole patch (one camera of the sample was 0.37° off; now every camera is within 0.02°). Its classic detector runs at half size there (a board-free frame took 10 s, now about 2 s). The pages that run again by themselves after an edit allow three times as long (`vantage.CPU_SLOWDOWN`), as an Orin's cores are about that much slower than a desktop's. The photo-shading test skips when the studio photos, which are not distributed, are missing. On Windows, numpy's OpenBLAS runs one thread (`OPENBLAS_NUM_THREADS`, unless set): with its own worker threads it crashed the app (access violation) when several studies called it at once, and the self-test now enables Python's faulthandler, so such a crash prints where it happened.

**Perception in the loop.** Vantage now measures how well the perception will work on a rig, not only what the rig
can see, and feeds that back into the design: 3D detection per region around the car, re-driven logs, foundation
models, tolerances carried to detection, coverage weighted by where crashes start, a twin of the fleet, a learned
model of rig performance and a design agent. Every figure below was measured in CARLA or on recorded CARLA drives:
they compare rigs, cameras and models, and are not a stack's absolute performance.

**Perception**

- **Rig perception** (Simulate ▸ Rig perception…): 3D detection per class in each of 48 regions around the car (8
  sectors × 6 range bins, the same grid every new study uses), per rig on the same CARLA scenes, with paired
  block-bootstrap intervals; only differences whose interval excludes zero are findings, and the count expected by
  chance is stated. Objects a rig cannot see count against it; matching and AP are nuScenes'. YOLOX boxes are lifted
  to 3D through the exact lens model (ground contact and a size prior, fused across cameras, triangulated where rays
  cross), or a team's own BEV detector runs as a command approved on this computer. Perception scene sets drive the
  same scenes and seeds for each variant. On the round-8 pair, cameras 20° up find 5.1 points more vehicles [2.8, 7.1]
  on the fisheye images and no more on rectified views.
- **Re-drive** (Simulate ▸ Log replay ▸ Re-drive): how much of a recorded drive a proposed rig can reuse. Each
  re-rendered pixel's expected error is calibrated on frames the reconstruction never saw; each camera gets its share
  within an error budget, a verdict and the reasons per region. The re-shot drive is written as a nuScenes folder with
  ground truth, confidence maps and a ROS 2 bag. Nudge a camera and see its reusable share change.
- **Foundation models** (Simulate ▸ Foundation models…): OWLv2 and Grounding DINO (your own class queries), YOLOX-S
  and Depth Anything V2, downloaded on request from a pinned revision (SHA-256 per file, licence shown; models without
  a commercial-use licence only on an opt-in). Detection range per camera, class and model (R50, R90 with
  cluster-bootstrap intervals, the pixel height needed) beside the geometric range, and the usable depth. On the front
  fisheye YOLOX-S finds half the pedestrians out to 49 m [44–54] where the pixel rule promises 68 m (it needs about
  34 px, not 24); on the side camera 27 m [23–35] against 60 m. Cyclists are found at 50 % only to about 12–14 m
  against 58–64 m (a lower bound: bike and rider are matched as one). OWLv2's flat pedestrian curve comes from
  missing near pedestrians close to the camera's axis.
- **Metered camera exposure in CARLA** (the new default): each camera is metered once before the drive and recorded at
  that fixed exposure, every view alike (no seams), so its image's mean level is 118 of 255 (a field on the CARLA
  page). Measured in four towns at noon and sunset: the bridge's old manual exposure rendered the road near white
  (level 241–247 at noon in Town01–03), and CARLA's own auto exposure sits at its clamp in daylight (1.4 EV under
  manual) or, widened, adds 0.1–1.3 EV seams between a fisheye's views. On the same frames YOLOX-S finds 144 of 440
  vehicles instead of 129, pedestrians unchanged. Manual and auto stay selectable; earlier drives read as manual.
  run.json gives each camera's compensation, and is written as `status: running` when a drive starts, so a drive that
  is killed never counts as finished.
- **Robust perception** (Simulate ▸ Robust perception…): mounting, thermal, vibration and calibration tolerances
  carried to detection on recordings: rig recall, BEV error, out-of-view and ghosts per class and region with the band
  over builds, Sobol indices for the source and camera that matter. The mounting tolerance can be the fleet twin's
  measured drift, and each build can be scored with Rig perception's 3D metric (`bev3d`).
- **Risk-weighted coverage** (Analysis ▸ Risk-weighted coverage…): coverage weighted by where the other road user is
  in the 0.5–4 s before a crash, from NHTSA's pre-crash scenario statistics (2007, 2019, the 2016 pedestrian table)
  and Euro NCAP's 2026 Crash Avoidance scenarios, every weight traced to its table and page. The sample's data rig
  covers 99 % of the ground but 88 % of the pedestrian exposure. A new scorecard metric,
  `risk_coverage.weighted_pct`.

**Design and the fleet**

- **Design agent** (Analysis ▸ Design agent…): requirements and constraints read from a brief and documents (.txt,
  .md, .pdf, .docx, .html), each quoting its sentence, by the brief parser or by your Groq or Claude key with every
  figure checked against its quote; a search returns 3–7 complete rigs trading cost (your prices), power, margin and
  detection, each re-checked, explained sensor by sensor and critiqued. Creating one is one undo step in the design
  log. The brief parser reads power limits, sector lists and the class named earlier in a sentence, and budgets,
  sensor counts and mounting tolerances as constraints.
- **Learned detection model** (Analysis ▸ Learned detection model…): a Gaussian process per class that predicts a
  rig's detection per region from its geometry, trained on perception records (`vantage.perception_record/1`), its
  intervals' coverage measured by cross-validation (a whole town, a scene set or a rig left out); active learning
  ranks the rigs to simulate next. The placement optimiser has a *Learned detection* weight (the predicted recall less
  its standard deviation). On a 54-drive campaign (1050 records, 136 rigs, six towns, noon and sunset), leaving a town
  out: pedestrian RMSE 0.230 against the logistic baseline's 0.307, vehicle 0.239 against 0.281, 95 % intervals
  covering 0.965 and 0.959. Pixels are counted at the detector's input (1280 px wide); a campaign's drives read their
  own rig file.
- **Fleet twin** (Calibrate ▸ Fleet twin…): every vehicle's sensors over time from the fleet's records, online
  self-calibrations (imported or from a watch folder per vehicle) and rig-health drift; drift fitted across the fleet,
  knocks by a likelihood-ratio test with a stated false-alarm rate, first-passage forecasts of when each sensor leaves
  its limit, a recalibration schedule, and the measured drift as tolerance inputs for the design. Its findings are in
  the Issues list. A watch folder reads a drive only when it is complete (every file quiet, the tables whole, image
  files ended, a bag's footer written, a Vantage drive's run.json finished) and only once, by its contents, so a
  renamed or moved drive is not read again. On real CARLA drives, killed and cancelled drives were never read,
  finished ones were read once about 10 s after their last file, and a +1.0° pitch knock on F was found as +1.00 ±
  0.09°.
- **Risk-weighted coverage in Issues**: a class whose pre-crash exposure covered is below its minimum (a requirement
  row, else `analysis.risk_coverage.issue_min`, else 80 / 75 / 85 / 70 % for pedestrians, cyclists, vehicles and
  motorcyclists) is an issue, serious when a requirement fails or it is 10 points or more below. Worked out in the
  background after the analysis and cached (0.8 s, then under 1 ms).

**The assistant**

- **The Copilot plans and runs the perception studies**: rig perception (recordings, or a scene set driven in CARLA),
  foundation-model range (recordings or a CARLA sweep), robust perception, re-drive (optionally re-shot), the design
  agent (from the brief; it never creates a variant), training the learned model, a learned-model campaign,
  risk-weighted coverage and the fleet twin (or one watch of its folders): 18 plan kinds. Each step carries the page's
  settings with every value's source, its limits, an estimate (time, CARLA, GPU, PyTorch, models, disk) and a clear
  refusal when something is missing. Approved, it runs in the background and can be cancelled; its result appears on
  the page and in the read tools, which cite the plan. Batch `--run-plan` runs them headless. Vantage's own planner
  maps plain requests to these kinds without a model (*/plan how far can F see a cyclist*).
- **A page-aware assistant**: on every page (47) the panel knows what the page is for, what it needs first and where
  its result is, and the strip leads with that page's next step: a missing prerequisite and where to fix it, its Run
  (a plan for CARLA, GPU and training pages), up to three of its findings to ask about, the next page of the workflow,
  its export and *What can I do here?*. It refreshes 60 ms after a page change. The model reads the same through the
  new `get_page_context` tool.

**Everywhere**

- Exports: `rig_perception`, `redrive`, `foundation_range`, `robust_perception`, `risk_coverage`, `design_options`,
  `perf_model`, `fleet_twin`, `fleet_twin_schedule`, `fleet_twin_tolerances` and `perception_records` (anonymised).
  The heavy ones are written only when named and only when their page has what they need.
- Batch: `--rig-perception`, `--perception-scene-set`, `--redrive`, `--read-requirements`, `--design`, `--perf-model`,
  `--perf-records-import`, `--perf-records-export`, `--suggest-simulations`, `--foundation-range`,
  `--robust-perception`, `--risk-coverage`, `--fleet-twin`, `--fleet-twin-online`, `--fleet-twin-watch` and their
  modifiers, each with its exit codes in `--help`.
- The assistant and Claude over MCP: `get_rig_perception`, `plan_perception_scene_set`, `get_redrive`,
  `get_foundation_range`, `get_robust_perception`, `get_risk_coverage`, `get_fleet_twin`, `get_fleet_tolerances`,
  `get_perf_model`, `predict_detection`, `suggest_simulations`, `read_requirements`, `design_rig` and
  `get_page_context`. The long studies run only from a Copilot plan you approve; a design option is created only by
  you.
- The README is now a short introduction of about 1,500 words. Its long sections moved, unchanged, into new pages:
  - [docs/install.md](docs/install.md): each system, running from source, building the downloads;
  - [docs/command-line.md](docs/command-line.md): batch mode, exit codes and Claude over MCP;
  - [docs/features.md](docs/features.md): every feature and its measured figures;
  - [docs/development.md](docs/development.md): the tests and the code layout.

**Claude over MCP**

- **More tools (97 in all):**
  - `import_vehicle` replaces the vehicle with a model file, as the import wizard does, and reports every guess;
  - `import_layout` brings in a CSV or extrinsics JSON layout as a new variant;
  - the `aim` operation of `edit_project` aims a camera at a point, along the body's normal, or levels its roll;
  - in the window, `set_view`, `render_view` (a PNG, returned as a picture too) and `turntable_video`.
- **Background jobs:** `start_job` runs any tool in the background; `get_job`, `cancel_job` and `list_jobs` follow it.
- **Resources:** the project by URI (`vantage://overview`, `vantage://camera/{tag}`, `vantage://study/{name}`,
  `vantage://docs/{name}` …). A subscribed client is told when the project changes, in the window or on the file.
- **Prompts** for nine common workflows, and argument completion.
- **Progress, cancellation and logging:**
  - progress notifications every 2 s while a call runs;
  - cancellation: a batch run's process stops at once, a study at its next check;
  - logging at the level the client sets.
- **Structured content** for every JSON result.
- **Calls run in arrival order:** reads side by side, a change after every call before it. Connections to the window
  are pooled.
- **Headless import:** the import wizard's guesses moved to `core.vehicle_import`, which the wizard and
  `import_vehicle` share.

**3D view**

- **Camera light on the body:** the camera's colour now tints the diffuse shading only. The clear-coat reflections and
  highlights stay on top, so the doors and panels keep their shape, and a thin rim in the camera's colour marks the
  silhouette.
- **Edges:** camera-light edges are anti-aliased. The image and field edges are feathered over 1.5 screen pixels, and
  occlusion edges are soft over one texel of the occlusion cube map, instead of stair-stepped.
- **On the floor:** inside the analysis ROI the camera light is exactly the legend colour, as before. Outside it, it
  fades over 6 m to 15 % of its strength, instead of painting the floor to the horizon.
- **Paint:** the studio environment has three long overhead softboxes, which sweep as bands over the bonnet and roof.
  Paint has a broad metallic base lobe under its clear coat.

**Fixed**

- Live rig health and the CARLA live rig: the **drift indicator** read about the same small value whatever had
  happened to the camera (on real CARLA frames a camera turned 40 px read 1.5 px), because each outline point took its
  nearest edge, which on a real car is mostly texture. It now finds the one shift of the whole planned outline that
  best meets edges running the same way and measures it across the outline; each point counts at most the image's
  95th-percentile gradient, so a speckled road cannot outweigh the outline. On the recorded fault campaign the left
  mirror camera now reads 2.3–3.5 px clean and 9–13.5 px at a 1° turn (it read 3.0 px on every drive).
- Learned detection model: **Propose** runs in the background with progress and Cancel (it held the window for over a
  minute on the sample), and the store line names the folder `VANTAGE_PERF_DIR` points to, with the full path as its
  tooltip.
- Foundation models: the **Farthest R50** tile ranks only measured R50s; fits that run past the tested distances are
  counted beside it instead of showing "> 100 m" as a result.
- Rig perception: each recording names its rig once.
- CARLA and the CARLA live rig: the **image size** shows 12.5 %, not 13 %.
- Online self-calibration: steps, flex amplitudes and standard errors in mm or degrees with their units; a flex on a
  translation axis showed "±0.00m".
- Re-drive: a **second recording** that is also a calibration source is tested with a calibration fitted without it,
  so its figures are out of sample (they were in-sample), and the page says which.
- Design agent: **no time limit** by default. The 180 s limit cut the search short on a busy machine, so the same
  seed could give different options; a limit can still be set.
- Critical targets in CARLA: a drive never deletes files in its folder that no Vantage drive wrote; it stops and says
  so.
- 3D view: the Tigor sample's **glass edges** are straight lines. The triangles they cross are cut along them in their
  own planes, so the body's surface (and every analysis figure) is exactly as before; before, the A-pillar and the
  glass's front edge showed a staircase.
- 3D view: a single render (*Render image*, stills, clips) with shadows and the camera light on no longer darkens
  the floor inside the shadow map's square. Building the camera light's texture in the first frame unbound the shadow
  map for that frame; textures are now uploaded on a spare unit.
- ISP: the seam chart draws its dashed limit line again (the pen was given a colour name, not a colour).
- Rig gap: the first rig now opens on the active variant, not on the first variant in the list.
- Robust perception: the documented vehicle-recall range is 0.834–0.881, the app's current output.

**Known limits**

- No real fleet data, no real third-party log and no pretrained BEV model with a commercial-use licence were
  available: the fleet twin's long-term figures use a labelled fixture of dates over real CARLA calibrations, re-drive
  was validated on CARLA drives, and rig perception ships the lifted and external detectors only.
- The learned model was calibrated on CARLA renders only (six towns, noon and sunset, no cyclists, to 60 m, one
  detector); with one training town it is no better than the baseline, and active learning did not beat random
  selection. Vantage ships no trained model.
- The design agent's measured run used prices entered for that test; Vantage ships no prices. Its LLM path was tested
  against fake servers only.

**Every library model is a real product.** The generic "typical" radars, GNSS antennas and INS/IMUs are gone. In
their place are products whose figures come from their makers' public datasheets, manuals and product pages, each
with its source and the date it was read. The camera library grows from 17 to 36 modules, and the generic vehicle
templates give way to a library of real vehicles.

**Sensors**

- **Radars:**
  - Continental ARS 408-21 (nuScenes' radar), ARS 548 RDI and SRR 308-21;
  - smartmicro DRVEGRD 152, 169 and 171 (4D).
- **Lidars:** new are the Velodyne HDL-32E (nuScenes' lidar) and HDL-64E S2 and S3 (KITTI's, with their beam
  tables), Ouster OS0-128 and OS2-128, RoboSense RS-Ruby Plus (its 128 beam angles) and Livox HAP. Corrected against
  the datasheets:
  - OS1-128: its field is ±21.2°, not ±22.5°; its beam origin is 38.2 mm above the base; it draws 16 W nominal.
  - Hesai OT128: 29 W, 118 × 132 mm.
  - Hesai AT128: 210 m, 13.5 W.
- **GNSS antennas:** NovAtel VEXXIS GNSS-850 and u-blox ANN-MB-00. The cable study's RF budget now uses the
  antenna's stated LNA gain.
- **GNSS/INS:** OxTS RT3000 v4, NovAtel PwrPak7D-E1 and SPAN CPT7, SBG Ellipse-D and Ekinox-D.
- **IMUs:** Xsens MTi-630 and Bosch BMI088.
- **IMU noise:** gyro and accelerometer noise densities are the stated figures, converted exactly to Kalibr's units.
  Kalibr's `imu.yaml` now writes each figure the model gives and Kalibr's example only for the bias random walks
  (no maker states one), saying which is which. The synthetic sample dataset draws its IMU noise from the model's
  stated density.
- **A figure no maker states is not made up:**
  - A radar's time synchronisation: the sync plan stamps radar data when it reaches the host.
  - An Ethernet radar's or INS's data rate: the recording budget counts it as 0 and says so. A CAN radar counts its
    bus's 500 kbit/s.
  - A GNSS antenna's power: the receiver powers it through the coax.
- **The sample's data rig** uses an ARS 408-21 at the front and a DRVEGRD 169 at each corner.
- **Older projects:** a project that used a generic model opens with the real model that replaced it, and the design
  log names the sensors that moved. Built-in models saved unedited in older files take the corrected figures.

**Cameras**

- **More e-con Systems modules:** STURDeCAM84, NileCAM21, NileCAM56, NeduCAM81 and Nedu4CAM88.
- **Cameras from other makers:**
  - Leopard Imaging LI-IMX390, LI-IMX490 and LI-IMX728;
  - D3 Embedded Discovery PRO IMX390 and IMX728;
  - Sekonix SF3324 and SF3325 (NVIDIA DRIVE);
  - the public datasets' cameras: nuScenes' Basler acA1600-60gc with its 5.5 mm lens, and KITTI's FLIR Flea2 colour
    and greyscale cameras with their 4 mm lens;
  - Teledyne FLIR Blackfly S (GigE and USB 3) and LUCID Triton TRI054S and TRI032S, with real C-mount lenses
    (Computar M0814-MP2, Fujinon HF6XA-5M).
- **Lenses:**
  - A lens keeps its maker's stated focal length and aperture, and its distortion terms are fitted to the stated
    field of view.
  - A C-mount lens known only by its focal length is a rectilinear lens at that focal length.
  - Leopard's 200° fisheye is an image circle inside the sensor.
  - A GigE camera's cable is checked as 1000BASE-T.
  - The OpenCV lens checks treat the rectilinear lenses as pinhole lenses and the others as fisheye lenses.
- **No made-up camera power:** a camera whose maker states no power figure counts 0 W in the power budget and is
  listed. The "typical camera" figure is gone; you can still set your own figure for such cameras.
- **The assistant:** the camera library tool lists the whole library compactly. Pass a module, maker or sensor to get
  every figure.

**Vehicles**

- **A vehicle library of real vehicles** replaces the generic Sedan, Hatchback, SUV, Van and Truck templates. Each
  vehicle carries its maker's stated dimensions with sources: length, width with and without mirrors, height,
  wheelbase, track, overhangs, ground clearance, tyre and kerb mass. The vehicles are:
  - Renault ZOE (nuScenes) and VW Passat B6 Variant (KITTI);
  - Lincoln MKZ 2017 (Apollo, Autoware, Dataspeed), Toyota Prius XW50, Chrysler Pacifica Hybrid, Hyundai IONIQ 5,
    Kia e-Niro, Lexus RX 450h, Toyota Sienna and Tesla Model 3;
  - Mercedes-Benz Sprinter 170″ high roof, Tata Nexon.ev, and a Freightliner Cascadia 126 day cab with a Wabash
    53 ft dry van.
- **Template bodies** take their family's profile, scaled to the stated length, width, height, wheelbase, overhangs,
  track, ground clearance and wheel size. A figure the maker does not state is drawn from the family and named in the
  design log; only stated figures go into the spec check. The old template names open the library vehicles that
  replace them: sedan → MKZ, hatchback → ZOE, suv → RX 450h, van → Sprinter, truck → Cascadia.
- **Template bodies are shaped:**
  - the profile is smoothed, and the nose and tail are rounded in plan;
  - the sides tuck in at the sills, and the glass leans in above the belt line;
  - the body has a windscreen, backlight and side windows;
  - the wheels are tyres with alloy rims, and the mirrors are pods;
  - smoked head lamps and red tail lamps are lenses projected onto the nose and tail;
  - the lower bumpers and sills are black;
  - the material shader draws each part with its own finish;
  - vans get a one-piece profile.
  The measured Tigor keeps its own body.
- **Range rings** (View ▸ Overlays ▸ Range rings, Alt+R) are drawn on the ground at 1, 2, 5 and 10 m from the body,
  labelled.
- **A light lens** in the shader shows its colour (red, amber, smoked) under a lighter clear coat.
- **Template camera layouts** put the quarter cameras on the body below the side glass, not on it, and give each
  camera the shortest module cable that reaches its deserializer. The cars' templates now open without serious
  issues. The 8-camera Sprinter and Cascadia still exceed one disk set's sustained write, and a car's layout leaves
  much of a tractor-trailer's sides blind; both are findings to design against.
- **3D models:** where a model is published under a licence that allows reuse, the Library's Vehicles list offers
  to download it from its publisher and open it in the import wizard, with the vehicle's stated figures for the spec
  check. The models are the MKZ (Dataspeed, BSD 3-Clause), the Prius (Open Robotics, CC0) and the RX 450h (Autoware,
  Apache 2.0). Vantage asks first, keeps the file in its cache with its licence and checksum, and records the credit
  in the design log. None of these models ships with Vantage.
- **COLLADA (.dae)** models import: triangles, polylists and polygons, node transforms, units and up axis.

**Research tools in the 3D view**

- **Legend and live metrics:** a card with the blind ROI, coverage, minimum and median density and the change during
  a drag, plus a legend of the overlays that are on.
- **Through-the-lens picture-in-picture** of the camera under the pointer, with the cursor as a crosshair; pinnable.
- **Alt-drag** of stitch seams (a badge with Δangle, Δblind and Δvanishing child area) and of guideline distance
  markers.
- **Heat maps:**
  - **BEV features:** backbone feature cells per 0.5 m BEV pillar to 50 m at stride 16, with starved cells hatched;
  - **Stereo σ:** the triangulation depth σ of the best camera pair.
- **Overlays:**
  - **Lidar–camera fusion density:** camera pixels per lidar point on each ring;
  - **Lidar timing wedges:** the azimuths swept more than 10 ms from each camera's exposure.
- **Motion:** a speed and yaw rate on the toolbar warp the footprints and lidar rings to where they are sampled
  (trigger, rolling shutter, sweep).
- **Probe tool (P):** a pedestrian, car or ChArUco board with rays to every camera that sees it. Per camera it gives
  the box in pixels, the incidence, dr/dθ and the shift a 0.2° extrinsic drift makes.

**Custom hardware** (Vehicle ▸ New custom hardware…, Camera ▸ New custom camera module…, the Library panel's
Hardware list)

- **What you can add:** camera modules, lenses, lidars, radars, GNSS antennas, GNSS/INS units and IMUs, and rig
  hardware: the compute unit, recorder, network switch, time server and DC-DC converter.
- **The form:** built from a registry of exactly the fields Vantage reads. Each field has a unit, a range, whether it
  is required, and the studies that use it.
- **Checks:** live validation, with consistency checks such as a lidar's point rate against its channels, azimuth
  step and spin rate, or a camera's pixel pitch against its optical format.
- **Spec sheets:** save a blank sheet as JSON, fill it from a datasheet, load it back, or start from a library item.
- **Rig hardware drives the studies:** the compute's links and power, the recorder's write speed and capacity, the
  switch's uplink and PTP figures, the time server's oscillator, and the converter's rating, efficiency and bus. These
  replace the studies' generic figures, and their sources are named. With nothing selected, everything is as before.

**Bridges to the AV research stack** (Export ▸ Research, Export ▸ AV research stack; none in the default
export set)

- **Plücker rays:** for each camera, per pixel at stride 16 (or any stride), the ray direction and moment (d, o × d),
  from the exact lens model, with the incidence to the ground, the ground range, the ego mask and validity, as
  float16 NPZ files and a manifest stating the conventions.
- **Occupancy voxel ray density:** an Occ3D-style grid (200 × 200 × 16 voxels of 0.4 m). Per voxel it gives the cameras
  that see it, backbone feature cells (feature-stride starvation), expected lidar returns per sweep, and the best
  camera pair's depth σ. On the data rig, 50 % of voxels are feature-starved at stride 16 and 1.8 % are lidar-sparse.
- **Virtual canonical cameras:** for each fisheye, a virtual pinhole or cylindrical camera, or one shared canonical
  camera every camera fills, with OpenCV remap tables. The virtual centre keeps the lens's own resolution, so there
  is no upsampling.
- **Cross-rig domain gap** (Analysis ▸ Compare rigs…): a Rig Contrastive Distance between two variants, a reference
  rig, or a nuScenes or KITTI calibration folder. Its components are viewing-direction coverage, resolution, camera
  heights and depressions, fields of view, topology and ground seen; it also matches cameras. It is an index of
  geometric shift with a heuristic transfer band, not a predicted mAP.
- **Calibration stress tests:** seeded extrinsic schedules (thermal drift, suspension pitch and roll from the
  project's own suspension model, single-camera knocks, vibration) at mild, moderate or severe levels. They come with
  each one's ground error, pixel shift and BEV cell shift, and perturbed nuScenes, Kalibr and KITTI calibration sets
  for out-of-distribution evaluation.
- **3DGS / 3DGUT / Nerfstudio:** Nerfstudio `transforms.json` (OPENCV_FISHEYE), a 3DGRUT COLMAP model and NCore sensor
  parameters, and the rig's timing (rolling-shutter readout, exposure, lidar beam tables) for novel-rig log replay.
- **AV stack:** Autoware `sensors_calibration.yaml` and `sensor_kit_calibration.yaml`; NAVSIM camera infos and
  `SensorConfig`; a HUGSIM camera config; an MMDetection3D multi-view config with ego masks and ego-free crop ROIs; an
  OpenPCDet dataset config; a LeRobot `info.json` with a calibration sidecar. Each schema was read from the project's
  own repository at a cited commit.
- **Stream to Rerun / Foxglove** (Export ▸ Stream to Rerun / Foxglove):
  - the scene as a Foxglove MCAP file: frustums with the true fisheye field, footprints, lidar rings, radar fields,
    the blind volume, ego masks, camera calibrations and TF;
  - a live Foxglove server (foxglove-sdk);
  - sending to Rerun (rerun-sdk).
  Vantage says what to `pip install` when a package is missing.
- **Reference rigs** (File ▸ New from template ▸ Reference rigs):
  - nuScenes (measured from its published calibration);
  - KITTI (measured relative poses);
  - the Tesla HW3 camera suite (estimated positions, stated ranges) on the library vehicles;
  - Waymo (Open Dataset, 5th- and 6th-gen Driver), Argoverse 2, Mobileye SuperVision and Wayve: counts and roles where
    published, not placed.
  Every figure is marked stated, measured or estimated, with its source.

**Known limits**

- **Bridges:**
  - In the domain gap, directions are seen from each camera's centre (no parallax), and a rig read from a folder has
    no body to hide its views.
  - Occupancy treats free space as unobstructed apart from the vehicle.
  - Rerun's camera is a pinhole, with the true fisheye field drawn beside it.
  - HUGSIM and NAVSIM take fisheyes as pinholes with the same focal length.
  - Autoware's `base_link` height is written on the ground; see its README.
- **Research tools:**
  - The BEV map counts a cell for a camera when its centre is visible.
  - The motion warp keeps the body level (no pitch or roll) and uses one readout figure for every camera.
  - A free-running camera's wedge is taken at half a frame.
- **Vehicles:**
  - A template body has the vehicle's dimensions, not its shape. For the real shape, import its 3D model or a scan.
  - The Autoware RX 450h model is 1.58 m high against Lexus's 1.685 m; the spec check shows it.
  - Freightliner states no width, length or overhangs for the Cascadia, so those are drawn.
  - No freely licensed model was found for the other vehicles (only Sketchfab's manual downloads, or game rips).
  - Jaguar states no body width for the I-PACE and Ford no tyre size for the Fusion, so neither is in the library.
- **Hesai figures:** Hesai's datasheets could not be downloaded. The OT128's and AT128's beam-origin heights and the
  XT32's power are estimates, marked in their notes.
- **Sekonix:** no frame rate is stated. 30 fps is onsemi's figure for the AR0231AT sensor.
- **Leopard's IMX728 sheet** is a draft, and its power line repeats the IMX390's.
- **Figures from distributor copies:** the RT3000 v4 figures come from an OxTS datasheet hosted by a distributor;
  SBG's come from its product pages and public manual.
- **The OS1-128's corrected field covers less near the car.** With its 42.4° field (not 45°), the sample's mirror
  cameras see too little of the lidar for a confident drive-log rotation estimate, though it still agrees with the
  outline fit. On the synthetic flex drive, online calibration also reports a small yaw flex (±0.12°) on the right
  mirror camera, which does not flex.
- **Lidar–camera calibration:** the synthetic recovery check's limit is now 6 mm. The solve's own 1σ is 2–3 mm,
  and across seeds the sample's error is 1.6–5.6 mm; the earlier 3 mm limit passed on one seed.
- **A radar's rate in CARLA:** a radar whose period is no multiple of the world step (the DRVEGRD 169's 69.9 ms at
  12.5 ms) has its stamps jitter by one step, and the drive-log check says so.
- **Library figures** are the makers' stated values, not measurements of your units.

**What it does**

Everything in 0.8.1 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record, through every study from coverage to timing, heat and vibration; calibrate and check them
against recordings; hand the calibration to the data pipeline; drive the rig in CARLA with ground truth, faults,
detection quality and campaigns; and let the Copilot, or Claude over MCP, plan any of it for your approval. Now the
Install guide also takes the rig onto the car, and the studies measure the perception the rig will give. Free software
under the GNU General Public License, version 3 or later; the reference stitchers are Apache-2.0.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.9.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.9.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. The bundle was built and self-tested on GitHub's arm64 machines, not yet on
  a Jetson; on a Jetson, OpenGL comes from NVIDIA's driver. Running from source on a Jetson AGX Orin with JetPack 7
  was tested on the device ([docs/install.md](docs/install.md)).
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- New in 0.7.0:
  - **Gradient refinement and log replay need PyTorch**, which the downloads leave out: they say so when started. Run
    Vantage from source with `pip install torch` for them; log replay is practical only on an NVIDIA GPU with CUDA.
  - **Log replay** compares rigs on re-rendered images, not real ones. It scores only what the lidar rebuilt, so its
    absolute recall reads higher than real frames give; traffic lights are mostly not rebuilt and are not assessed; a
    narrower lens cannot be credited with detail the recording never held.
  - **Online self-calibration** uses depth edges by default; its outline and ground factors are off because they gave
    false readings on CARLA drives. It has been checked on CARLA drives only.
  - **SUMO traffic** needs SUMO (`eclipse-sumo`) in the Python that runs the CARLA bridge. The road networks CARLA ships
    for Town01, Town04 and Town05 have no traffic lights (choose *generate*); SUMO's pedestrians are not synchronised.
    CARLA's radar gives every point of a vehicle the vehicle's own velocity, so a turning vehicle's yaw rate is not in
    its radial velocities.
  - The clock-tree, exposure and thermal-vibration figures are typical values with their sources, not measurements of
    your units.
  - A busy camera frame with no calibration board takes up to about 1.5 s to reject in the lidar–camera board
    search (about 2 s in the lens calibration's).
- New in 0.7.1:
  - Saved projects whose sensor mast passes through a roof rack are not changed on load; move the mast, or remove
    and re-add it, to stand it on the rack.
  - The C++ bird's-eye stitcher still clips exposure gains to 0.4–2.5 without saying so.
- New in 0.8.0:
  - The Claude Code terminal needs a pseudo-terminal: Linux and macOS (Windows runs the MCP server, not the
    terminal panel). From source it needs the optional `pyte` package (`sudo apt install python3-pyte` or
    `pip install pyte`); the Linux downloads include it.
  - Claude Code itself is not part of Vantage: install it and sign in with your Claude account. Claude's answers
    and changes can be wrong; each change is an undo step, and runs still need your approval.
  - Tested with Claude Code 2.1. The terminal covers what Claude Code, shells and common tools use; other
    full-screen programs may draw imperfectly.
  - A conversation continued from the history carries a summary of the old one, not the old conversation itself.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.8.1 — 2026-11-03

A fix release: the assistant's **Claude provider works**. Every request with Claude through the API was refused
before it started, because of two limits of Anthropic's API on strict tool schemas. Claude over MCP also gets
stitch seams.

**Fixed**

- **Claude through the API answers.** Anthropic's API takes at most 20 strict tools in a request, with at most 24
  optional parameters among them; Vantage sent 64 strict tools with 107 optional parameters, and every request was
  refused ("Too many strict tools (64)…"). The strict tools are now chosen within both limits, the tools whose input
  matters most first: Copilot plans, design-log entries, then the studies. `propose_changes` and `simulate_changes`
  are too large to be strict. Every tool's input is still checked against its schema before it runs, strict or not.
- **A refusal for a reason not known yet is retried.** If the API refuses the strict schemas for a reason not seen
  before, the request is sent once more without strict tools, and the conversation continues without them.
- **Readable errors.** An error from Anthropic's API now shows its own sentence and the request id, not the SDK's dump
  of the whole reply. The error box no longer escapes the text twice, which showed `&#x27;` for every quote.
- The fake Anthropic server the tests use enforces both limits word for word, so the tests see such a refusal.
- `edit_project` refused seams (`set variant` with `seams`: "cannot set seams"). It now says how to set them.

**What's new**

- **Stitch seams for Claude over MCP**, as the Camera views ▸ Stitch seams page sets them.
  - `edit_project` sets a seam's angle by hand, `{"op": "set", "target": "seam", "id": "QR|MR", "props":
    {"angle_deg": -107}}`, or hands it back to the automatic placement with `"props": {"auto": true}`. Each call is
    one undo step, and a seam must stay between the seams either side of it. The reply carries the stitched view
    before and after: per seam its angle, placement, density and where the standing object vanishes, the total, and
    the stitched-view issue. Camera operations carry it too, since the seams follow the cameras.
  - `get_seams` gives the advised angle per seam from the page's Suggest seams search. Each seam is marked move or
    keep, with every angle the search tried (vanish area and ground below the minimum density). The reply includes the
    `edit_project` operations that apply the advice. It also works on a project file, where no page has run the
    search.
  - `simulate_changes` and `propose_changes` report the stitched view before and after, per seam and in total, so seam
    angles can be compared. Before, −90°, −102° and −107° gave the same figures. A seam can be handed back to the
    automatic placement there too (`"auto": true`), and the in-app assistant gets all of this as well.

**What it does**

Everything in 0.8.0 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record, through every study from coverage to timing, heat and vibration; calibrate and check them
against recordings; hand the calibration to the data pipeline; drive the rig in CARLA with ground truth, faults,
detection quality and campaigns; and let the Copilot plan any of it for your approval. Now Claude, in Claude Code or
Claude Desktop, can also do the work in the window with you. Free software under the GNU General Public License,
version 3 or later; the reference stitchers are Apache-2.0.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.8.1-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.8.1-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- New in 0.7.0:
  - **Gradient refinement and log replay need PyTorch**, which the downloads leave out: they say so when started. Run
    Vantage from source with `pip install torch` for them; log replay is practical only on an NVIDIA GPU with CUDA.
  - **Log replay** compares rigs on re-rendered images, not real ones. It scores only what the lidar rebuilt, so its
    absolute recall reads higher than real frames give; traffic lights are mostly not rebuilt and are not assessed; a
    narrower lens cannot be credited with detail the recording never held.
  - **Online self-calibration** uses depth edges by default; its outline and ground factors are off because they gave
    false readings on CARLA drives. It has been checked on CARLA drives only.
  - **SUMO traffic** needs SUMO (`eclipse-sumo`) in the Python that runs the CARLA bridge. The road networks CARLA ships
    for Town01, Town04 and Town05 have no traffic lights (choose *generate*); SUMO's pedestrians are not synchronised.
    CARLA's radar gives every point of a vehicle the vehicle's own velocity, so a turning vehicle's yaw rate is not in
    its radial velocities.
  - The clock-tree, exposure and thermal-vibration figures are typical values with their sources, not measurements of
    your units.
  - A busy camera frame with no calibration board takes up to about 1.5 s to reject in the lidar–camera board
    search (about 2 s in the lens calibration's).
- New in 0.7.1:
  - Saved projects whose sensor mast passes through a roof rack are not changed on load; move the mast, or remove
    and re-add it, to stand it on the rack.
  - The C++ bird's-eye stitcher still clips exposure gains to 0.4–2.5 without saying so.
- New in 0.8.0:
  - The Claude Code terminal needs a pseudo-terminal: Linux and macOS (Windows runs the MCP server, not the
    terminal panel). From source it needs the optional `pyte` package (`sudo apt install python3-pyte` or
    `pip install pyte`); the Linux downloads include it.
  - Claude Code itself is not part of Vantage: install it and sign in with your Claude account. Claude's answers
    and changes can be wrong; each change is an undo step, and runs still need your approval.
  - Tested with Claude Code 2.1. The terminal covers what Claude Code, shells and common tools use; other
    full-screen programs may draw imperfectly.
  - A conversation continued from the history carries a summary of the old one, not the old conversation itself.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.8.0 — 2026-11-02

Claude works on the rig. Vantage is now an MCP server, so Claude Code or Claude Desktop, on a Claude subscription,
reads and changes the design and runs any of Vantage's jobs. The assistant panel switches between the in-app
assistant and Claude Code running in a terminal beside the 3D view, where Claude's changes land as undo steps while
you talk to it. Conversations are kept on both sides.

**What's new**

- **Claude over MCP** (`vantage --mcp`; standard library only). Add it once:
  `claude mcp add --scope user vantage -- vantage --mcp`.
  - With a Vantage window open, Claude works on the project in it. Each change is one undo step "Claude · …", and the
    reply carries the analysis before and after it. Its proposals, Copilot plans and design-log entries appear in the
    assistant panel for you to apply, approve or accept. The window listens on 127.0.0.1 only and checks a token kept
    in a file only you can read (Preferences ▸ General ▸ Claude).
  - With no window open, Claude works on a `.vantage` file. It is analysed as the app does it and saved after each
    change, with the original kept as `.bak`. Claude never opens a file a window has open, nor overwrites one that
    changed on disk.
  - **74 tools.**
    - The in-app assistant's tools.
    - `edit_project`: anything you can change in the design, as one undo step checked as a whole first. That covers
      cameras, sensors, rig parts and presets, variants, ROI, ECU, analysis and study settings, targets, obstacles,
      the brief and the design log.
    - `run_batch`: any of batch mode's 94 job options, run on the design as it is now in a run folder beside the
      project.
    - Undo and redo of Claude's own steps only; save, export, recent activity, project data and status.
  - Locked cameras and sensors, unit calibrations, stream sources, the fleet, photos, the vehicle model, Copilot
    approvals and the automation settings stay yours. CARLA runs still go through a Copilot plan you approve, and model
    downloads and the automation command are not available to Claude.
- **Claude Code in the assistant panel** (Ctrl+J for the assistant, Ctrl+` for Claude Code). A switch at the top of
  the panel picks the in-app assistant (Groq, or Claude through the API) or Claude Code · MCP: a terminal in which
  Claude Code starts by itself and works on that window first.
  - The terminal is your shell, started in the project's folder. It handles 256 and true colour, box drawing, wide
    characters, copy and paste (Ctrl+Shift+C / Ctrl+Shift+V, bracketed paste) and the xterm keys.
  - It supports the alternate screen and mouse reports that full-screen programs use, so the wheel scrolls Claude's
    conversation. Shift selects text in the terminal, and Shift+wheel scrolls its own history.
  - **Calls to action:** the app's live recommendations appear on this side too. Ask, Start goal and Plan it hand the
    request to Claude Code; Open navigates.
- **Conversations are kept.**
  - Every in-app assistant conversation is saved on this computer, per project, after each answer. History lists them
    to read, copy, delete or continue; a continued conversation sends a summary of the old one with your next question.
  - On the Claude Code side, History continues Claude Code's last conversation or picks one.

**What it does**

Everything in 0.7.1 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record, through every study from coverage to timing, heat and vibration; calibrate and check them
against recordings; hand the calibration to the data pipeline; drive the rig in CARLA with ground truth, faults,
detection quality and campaigns; and let the Copilot plan any of it for your approval. Now Claude, in Claude Code or
Claude Desktop, can also do the work in the window with you. Free software under the GNU General Public License,
version 3 or later; the reference stitchers are Apache-2.0.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.8.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.8.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- New in 0.7.0:
  - **Gradient refinement and log replay need PyTorch**, which the downloads leave out: they say so when started. Run
    Vantage from source with `pip install torch` for them; log replay is practical only on an NVIDIA GPU with CUDA.
  - **Log replay** compares rigs on re-rendered images, not real ones. It scores only what the lidar rebuilt, so its
    absolute recall reads higher than real frames give; traffic lights are mostly not rebuilt and are not assessed; a
    narrower lens cannot be credited with detail the recording never held.
  - **Online self-calibration** uses depth edges by default; its outline and ground factors are off because they gave
    false readings on CARLA drives. It has been checked on CARLA drives only.
  - **SUMO traffic** needs SUMO (`eclipse-sumo`) in the Python that runs the CARLA bridge. The road networks CARLA ships
    for Town01, Town04 and Town05 have no traffic lights (choose *generate*); SUMO's pedestrians are not synchronised.
    CARLA's radar gives every point of a vehicle the vehicle's own velocity, so a turning vehicle's yaw rate is not in
    its radial velocities.
  - The clock-tree, exposure and thermal-vibration figures are typical values with their sources, not measurements of
    your units.
  - A busy camera frame with no calibration board takes up to about 1.5 s to reject in the lidar–camera board
    search (about 2 s in the lens calibration's).
- New in 0.7.1:
  - Saved projects whose sensor mast passes through a roof rack are not changed on load; move the mast, or remove
    and re-add it, to stand it on the rack.
  - The C++ bird's-eye stitcher still clips exposure gains to 0.4–2.5 without saying so.
- New in 0.8.0:
  - The Claude Code terminal needs a pseudo-terminal: Linux and macOS (Windows runs the MCP server, not the
    terminal panel). From source it needs the optional `pyte` package (`sudo apt install python3-pyte` or
    `pip install pyte`); the Linux downloads include it.
  - Claude Code itself is not part of Vantage: install it and sign in with your Claude account. Claude's answers
    and changes can be wrong; each change is an undo step, and runs still need your approval.
  - Tested with Claude Code 2.1. The terminal covers what Claude Code, shells and common tools use; other
    full-screen programs may draw imperfectly.
  - A conversation continued from the history carries a summary of the old one, not the old conversation itself.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.7.1 — 2026-10-31

A fix release. A sensor mast now stands on a roof rack instead of passing through it, the drive-log check's error bars
hold the truth as often as they claim to, the lidar–camera board search rejects empty frames three times faster, and
no side panel hides part of its controls any more.

**Fixed and measured**

- A sensor mast fitted together with a roof rack (or a crossbar or enclosure) now stands on it instead of passing
  through its platform, whichever is added first. Adding a rack under an existing mast lifts the mast, its head and
  the cameras and sensors on them (all variants) as one undo step. A mast on a bare roof is unchanged, and saved
  projects load as they were saved. The thermal and vibration study now follows the load through the rack: on a
  mast over a rack, the crossbar (about 17 Hz) is the softest mount of a lidar on the mast head.
- Drive-log check: honest rotation standard errors. The error of each camera's rotation estimate now comes from the
  scatter of the frames' own optima pooled with a prior of 0.1° per frame, plus the scene error frames close
  together along the drive share (a parked vehicle's frames count as one view) and 0.04° the drive's scenes share as
  a whole; a relative error (without that last part) for comparing windows of one drive, used by online
  calibration. On 38 recorded CARLA drives, successive 1.25 s window estimates now differ within ±1σ / ±2σ 71 % /
  92 % of the time (before 54 % / 81 %), and each drive's estimate lies within ±1σ / ±2σ of CARLA's truth 68 % /
  93 % of the time on yaw and roll (before 34 % / 61 %). Pitch on CARLA carries a systematic −0.12° that no error
  bar holds; it is stated in the check's assumptions. Results and exports add the relative error and the frames'
  independent worth.
- The lidar–camera calibration's board search (`lidar_calib.detect_board` on real data, without a plan) is faster:
  on cluttered board-free 1920×1536 frames, at worst about 1.5 s instead of 4.1 s; on frames where no board can be
  found, at worst 1.3 s instead of 4.2 s. The classic chessboard detector now runs on the whole image only after the
  search has found a board. Every board is found with the same corners and pose as before, and there are still no
  false boards.
- Bird's-eye exposure balancing now reports the cameras whose gains hit the 0.4–2.5 limits, giving the solved and
  the applied gain. This shows in the install check report (`exposure_gains_clipped`, plus a note on stderr), in the
  Install page's bird's-eye caption, and from the Python reference stitcher (`Stitcher.clipped`, plus a warning on
  stderr).
- The Tigor sample, the template projects and the blank project are built with the same uids every time, derived
  from the project name and each object's place in it. Two builds can now be matched object by object. Their
  creation times stay the real ones.
- Side panels never hide part of their controls: where a panel is narrower than its contents it scrolls, and on a
  wide enough window it widens to fit them. Table headers are left-aligned. Pickers that only fill after a run
  (Detection quality, Campaigns) say so and stay off until then, and the charts say a run is in progress with its
  progress. The assistant's fix suggestions for listed issues have short titles that end at a word. A long job name
  in the status bar is shortened in the middle, with the whole name on hover.
- The GitHub workflows (installers, website) and the CI workflow Vantage writes for you use the Node 24 releases of
  the GitHub actions (checkout v7, setup-python v7, upload-artifact v7, download-artifact v8, configure-pages v6,
  upload-pages-artifact v5, deploy-pages v5).
- Internal: the calibration coach now uses public helpers of the observability study and the lidar–camera
  calibration instead of their private functions.
- Website and README: the 70-minute full tour on YouTube (the player loads only when you press play).

**What it does**

Everything in 0.6.0 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record; calibrate and check them against recordings; hand the calibration to the data pipeline;
drive the rig in CARLA with ground truth, faults, detection quality and campaigns; and let the Copilot plan any of it
for your approval. Now also the rig's timing, exposure, heat and vibration, a gradient refinement of the layout,
calibration checked over whole drives and coached live, recorded drives replayed through a rig not yet built, and SUMO
traffic in CARLA. Free software under the GNU General Public License, version 3 or later; the reference stitchers are
Apache-2.0.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.7.1-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.7.1-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- New in 0.7.0:
  - **Gradient refinement and log replay need PyTorch**, which the downloads leave out: they say so when started. Run
    Vantage from source with `pip install torch` for them; log replay is practical only on an NVIDIA GPU with CUDA.
  - **Log replay** compares rigs on re-rendered images, not real ones. It scores only what the lidar rebuilt, so its
    absolute recall reads higher than real frames give; traffic lights are mostly not rebuilt and are not assessed; a
    narrower lens cannot be credited with detail the recording never held.
  - **Online self-calibration** uses depth edges by default; its outline and ground factors are off because they gave
    false readings on CARLA drives. It has been checked on CARLA drives only.
  - **SUMO traffic** needs SUMO (`eclipse-sumo`) in the Python that runs the CARLA bridge. The road networks CARLA ships
    for Town01, Town04 and Town05 have no traffic lights (choose *generate*); SUMO's pedestrians are not synchronised.
    CARLA's radar gives every point of a vehicle the vehicle's own velocity, so a turning vehicle's yaw rate is not in
    its radial velocities.
  - The clock-tree, exposure and thermal-vibration figures are typical values with their sources, not measurements of
    your units.
  - A busy camera frame with no calibration board takes up to about 1.5 s to reject in the lidar–camera board
    search (about 2 s in the lens calibration's).
- New in 0.7.1:
  - Saved projects whose sensor mast passes through a roof rack are not changed on load; move the mast, or remove
    and re-add it, to stand it on the rack.
  - The C++ bird's-eye stitcher still clips exposure gains to 0.4–2.5 without saying so.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.7.0 — 2026-10-31

Eight new studies take the rig from the drawing board to the road: its clock tree, its cameras' exposure and HDR seams,
how heat and vibration move it, a gradient refinement of the whole layout, calibration that keeps itself checked over
a drive, a live coach for the calibration session, and a recorded drive replayed through a rig you have not built.
CARLA drives can take their traffic from SUMO. The installation check takes corners you pick by hand, and the stitchers
that ship with the remap tables are now Apache-2.0, so they can go into a product.

**What's new**

- **Clock tree and time sync** (Analysis ▸ Clock tree and time sync…, `--clock-tree`): the rig's PPS / gPTP / FSYNC time
  distribution with editable oscillators, servos, links and timers (typical values with sources), a fault timeline
  (PPS dropout, grandmaster loss with BMCA, link asymmetry, missed and late FSYNC pulses) as a seeded Monte Carlo,
  every sensor's timestamp error against true time and the lidar, and the projection error it makes in each camera
  through the real lens model, with a heat map over the image and 3D overlay segments.
- **Exposure metering and HDR seams** (Analysis ▸ Exposure metering and HDR seams…): an auto-exposure metering mask
  per camera through its real lens (no body, rig, housings, sky or the dark beyond the image circle), exported as
  PNG, a 0–15 metering grid and weighted AE rectangles (libargus `setAeRegions`); and a clear-sky photometric model
  that predicts each camera's exposure over the campaign and at low sun, a tunnel exit and night, the step across
  each stitch seam and what the bird's-eye gain balancing leaves of it. Batch `--isp OUT_DIR`.
- **Calibration coach** (Calibrate ▸ Live rig ▸ Calibration coach): live next-best-view coaching for lens and
  lidar–camera calibration with a ghost board over the camera's image, per-parameter lock bars from the Fisher
  information, sharp/duplicate gating, a simulated technician, and hand-off of the views to Lens calibration or
  Lidar–camera calibration; batch `--calib-coach`.
- **SUMO traffic in CARLA**: Simulate ▸ CARLA ▸ Traffic runs Eclipse SUMO co-simulated in lockstep (CARLA's own
  co-simulation package) as the background traffic: bundled, generated (cached) or your own net, seeded demand, CARLA
  or SUMO running the lights; SUMO's vehicles carry ground truth and run.json names them (`traffic_source`). Batch
  `--carla-traffic sumo`, `--sumo-net FILE` (exit 7 when SUMO is not in CARLA's Python). SUMO's own time on a 12 s
  drive: 4 s (Town04) to 11 s (Town10HD).
- **Gradient refinement of the rig** (Optimise placement ▸ Refine with gradients): L-BFGS-B with torch gradients on a
  smooth surrogate of the coverage objective (blind ground, ground below the minimum density, critical targets,
  objects on a seam), annealed from soft to sharp, from the current variant or the Pareto candidates; every result
  checked with the exact engine; Add as variant; batch `--refine-rig`.
- **Thermal and vibration drift** (Analysis ▸ Thermal and vibration drift…): how the midday sun warps the rig and how
  the road shakes it. Every camera's and sensor's move and angle change from its garage calibration hour by hour in
  full sun (the exposure study's sun, a clear sky, each rig part's temperatures from an energy balance, expansion,
  bowing and the aluminium rack against the steel roof), camera-lidar and stereo pairs in pixels through the lens;
  each mount's first mode, flex and blur on an ISO 8608 road through a half-car from the suspension tab, flagged in
  the body and wheel-hop bands; cobblestones, an expansion joint and a speed bump. Batch `--thermo-vib`.
- **Log replay** (Simulate ▸ Log replay…): a recorded drive rebuilt as 3D Gaussians (from its lidar and images, or a
  3DGS .ply), validated on held-out frames and sweeps, re-rendered through a proposed rig's lenses, body, rolling
  shutter and lidars, and detection compared between the recorded and the proposed rig per class and range; batch
  `--log-replay DRIVE_DIR OUT_DIR` with `--replay-variant`.
- **Online self-calibration** (Calibrate ▸ Online self-calibration…): every camera's extrinsics relative to the lidar
  over a whole recorded drive, window by window; a knock that stays told from an excursion that comes back and from
  flex with speed, braking, turning or the time of day; the calibration over time as JSON, a nuScenes folder with one
  calibrated_sensor row per segment and a ROS 2 /tf sidecar bag; `--online-calib DRIVE OUT_DIR` (exit 3 on a knock
  beyond the tolerance).

**Fixed and measured**

- Log replay: the recorded rig is now re-rendered with the same rolling shutter as the proposed rig (the recording's
  own readout when the drive states one, else its modules'), so identical cameras compare exactly; a CARLA drive's
  single-instant frames had made single objects flip. The result now counts what the reconstruction leaves out
  (objects the recording's ground truth shows against those the re-render shows, per class and range) and says traffic
  lights are mostly not rebuilt and are not assessed. Measured with YOLOX-S on a 10 s CARLA drive (Town10HD, the data
  rig, 50 moments): on the same 255 vehicles recall is 57.6 % on the re-render and 59.2 % on the real frames; the
  re-render shows 259 of 313 vehicles and 63 of 349 traffic lights.
- The board detectors of the lens calibration and the lidar–camera calibration (`calib.find_board`,
  `lidar_calib.detect_board`) now reject a frame with no board in about 0.05 s instead of 2–15 s. This covers sensor
  noise, dark or black frames and the calibration coach's empty room, at up to 3840×2160. A cheap pre-check looks for
  a two-dimensional group of chessboard-like corners first, and only the parts of the image holding such a group are
  searched.
- The lidar–camera calibration's board search no longer reports grids it assembled from clutter or floor texture.
  Before, it returned such grids in 29 of 48 board-free sample frames, and in 11 of 98 frames instead of the board. A
  found board must now look like a printed checker and fit its pose within 2 px. Every board found before is found
  again with bit-identical corners and pose, and some boards it missed are now found. On cluttered board-free
  1920×1536 frames the search takes a median 0.75 s (worst 4.1 s), down from 4.1 s (worst 13.9 s).
- SUMO traffic: SUMO's vehicles now carry SUMO's velocity in CARLA (physics on, placed one step behind SUMO's pose
  with its speed and yaw rate), so CARLA's radar measures their radial velocity: within 0.02 m/s rms of SUMO's on
  Town10HD with 40 vehicles, where before it saw them as parked (6.2 m/s rms wrong).

**What it does**

Everything in 0.6.0 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record; calibrate and check them against recordings; hand the calibration to the data pipeline;
drive the rig in CARLA with ground truth, faults, detection quality and campaigns; and let the Copilot plan any of it
for your approval. Now also the rig's timing, exposure, heat and vibration, a gradient refinement of the layout,
calibration checked over whole drives and coached live, recorded drives replayed through a rig not yet built, and SUMO
traffic in CARLA. Free software under the GNU General Public License, version 3 or later; the reference stitchers are
Apache-2.0.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.7.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.7.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- New in 0.7.0:
  - **Gradient refinement and log replay need PyTorch**, which the downloads leave out: they say so when started. Run
    Vantage from source with `pip install torch` for them; log replay is practical only on an NVIDIA GPU with CUDA.
  - **Log replay** compares rigs on re-rendered images, not real ones. It scores only what the lidar rebuilt, so its
    absolute recall reads higher than real frames give; traffic lights are mostly not rebuilt and are not assessed; a
    narrower lens cannot be credited with detail the recording never held.
  - **Online self-calibration** uses depth edges by default; its outline and ground factors are off because they gave
    false readings on CARLA drives. It has been checked on CARLA drives only.
  - **SUMO traffic** needs SUMO (`eclipse-sumo`) in the Python that runs the CARLA bridge. The road networks CARLA ships
    for Town01, Town04 and Town05 have no traffic lights (choose *generate*); SUMO's pedestrians are not synchronised.
    CARLA's radar gives every point of a vehicle the vehicle's own velocity, so a turning vehicle's yaw rate is not in
    its radial velocities.
  - The clock-tree, exposure and thermal-vibration figures are typical values with their sources, not measurements of
    your units.
  - A busy camera frame with no calibration board takes up to about 4 s to reject in the lidar–camera board search
    (about 2 s in the lens calibration's).
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.6.0 — 2026-10-29

The assistant now recommends what to do next, live, about what you are working on: the camera you selected, the edit
you just made, the page you are on, the job that just finished. Worked out on this computer; nothing runs or changes
until you choose it.

**What's new**

- **Recommended actions in the assistant, live as you work.** Worked out on this computer from Vantage's own results; computing them sends nothing.
  - **The live strip** at the top of the assistant panel follows what you are doing: the open page, the selection (a camera, a sensor, a rig part, a target, a requirement, a plan), your last edit with the analysis before and after it, and a job that has just finished. It shows one to three recommendations about that thing, a moment (300 ms) after it changes, with stable ids so nothing jumps.
    - *For QR · 3D and top views*: *QR alone sees 3.00 m²: check what its loss or a mounting error costs*. With a camera's minimum density below the target, copies with its pitch changed by ±2° and ±4° are analysed in the background, and a step that raises it without adding blind ground is named: *QR's minimum density is 3.44 px/cm (target 5): try pitch -4°*, with the simulated figures.
    - After an edit: *Your last change added 0.155 m² blind ground: undo it* (it shows History and names the step; it never undoes) or *ask why*.
    - On the CARLA page: *No server on port 2000: start it*; *Image scale 1 with ground truth exceeds the render budget: use 0.8* (the rig, built again at 0.8, renders 196 Mpx); *Check the last CARLA drive with the drive-log check*; *Score detection on the last drive*.
    - After a job: the drive-log check finds a camera rotated → *Ask why ML is off by …°*; detection quality has a weak cell → *Generate data where recall is weak: person 20–40 m in …* (a plan).
  - **The empty chat** lists the design's own recommendations, most useful first: blind ground (the largest patch, where, the nearest camera), a camera's minimum density, a seam where a standing child vanishes, the Issues by name, the worst single-camera mounting error, failing requirements (or none written), perception sectors short of their range, a lidar with no calibration plan, a stale analysis, CARLA never run, the last drive not checked or not scored, a campaign that misses your detection target, a plan waiting or failed, an unhealthy live stream; general starters when little is wrong. Five show; More shows the rest.
  - **Recommended (n)** in the panel's header opens the full list at any time.
  - **Next steps** under each answer: the recommendations worked out again, and up to three follow-ups from the model through the new `suggest_next` tool (Groq and Claude; a strict tool on Claude), checked and deduplicated. A plan card offers revisions from its own warnings and estimate (*Halve the duration: 20 → 10 s*, *Use half-size images: scale 1 → 0.5*, *Add a clear-weather drive to compare*) and, after it ran, the checks that fit it.
  - Each button says what it does: *Ask* and *Start goal* send the prompt as typing would (consent and the daily cap apply), *Plan it* asks the Copilot for a plan card that still needs approval, *Open* only shows a page or points at its button. No recommendation runs anything or changes the design by itself.
  - × dismisses one for this project file (kept in the app's settings, never in the project) until its figures change by more than 15 %.

**Fixed**

- The dividers between the window's panels were 2 px wide and the colour of the background, so a panel was hard to
  resize: they are 6 px wide and light up under the pointer. The assistant panel can be made narrower (from about
  315 px).

**What it does**

Everything in 0.5.0 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record; calibrate and check them against recordings; hand the calibration to the data pipeline;
drive the rig in CARLA with ground truth, faults, detection quality and campaigns; and let the Copilot plan any of it
for your approval. Now the assistant also tells you, as you work, what is worth doing next and why. Free software
under the GNU General Public License, version 3 or later.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.6.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.6.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- Since 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- New in 0.6.0:
  - The pitch suggestion for a selected camera tries only ±2° and ±4° of pitch, and only while the assistant panel is
    open.
  - Whether the last CARLA drive was checked or scored is known for the current session only, and the CARLA server's
    state only once the CARLA page has been opened.
  - The perception-range and requirements recommendations use those pages' last results; they do not run the studies.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.5.0 — 2026-10-28

The assistant becomes the Copilot: say what you want run, and it answers with a plan you check, change and approve
before anything runs. And it can now run on Claude as well as Groq.

**What's new**

- **The Copilot** (Window ▸ Assistant, `/plan …`; Window ▸ Copilot plans… lists every plan). Ask for a run in plain words, for example *a 10 s drive in Town10
  at dusk in rain, 30 cars, 10 walkers, a pedestrian crossing, ground truth on, half-size images*, and the Copilot
  answers with a **plan**: one or more steps, each a CARLA drive, a simulation campaign, detection quality, critical
  targets in CARLA, the CARLA live rig (with faults on a schedule), a designed experiment, a sample dataset, a study
  or an export. The plan card shows:
  - every value, grouped by section, with where it came from (*your request*, *default*, *chosen by the Copilot*,
    *forced by a limit*) and why;
  - the documented limits that apply (*CARLA's lidar ignores rain*, *the as-built check cannot judge mounts on
    CARLA*, an image scale lowered to fit the bridge's render budget);
  - an estimate from Vantage's own estimators: CARLA minutes (from this machine's measured drives when there are
    any), frames and labels, disk, drives, design points;
  - what changed after a follow-up (*more rain*, *only F*, *halve it* revise the plan; they do not start over).

  Every value is said in words, the page's own: *F pitch 25–45° (5 levels) · F lens h05r2, h03r2*, *Blind ground in
  the ROI (m²), less is better*, *F turned pitch +1°*, *at 2 s: QR frozen* (the JSON stays in the value's tooltip).
  *Forced by a limit* means the page changed what was asked (*F pitch 25–95° → 25–90°*, *asked 200; the scenario
  allows 5–90, so 90*); the page filling in its defaults or writing a camera's tag as its uid is still *your request*.
  A setting the step's design, scenario or study does not use (samples on a full factorial, a free drive's traffic in
  a scenario, the step-rate range with a fixed step) is greyed in its own *Not used* section, never forced and not a
  decision of the plan. A follow-up's changes are listed one per setting: *Traffic 30 → 20 vehicles*, *Weather
  HardRainSunset → Vantage fog*, *Factors: added F lens h05r2, h03r2*.

  Double-click a value to change it with the page's own kind of field. A plan that does not validate (the page's
  rules, the render budget, the memory free, a CARLA port of 2000–2010 that is not the project's own, a missing
  detector model) cannot be approved.
- **Nothing runs until you approve.** **Approve and run** checks the plan again, writes an approval record into the
  project (`analysis.copilot`: the plan, your words, the provider and model, the settings and their SHA-256, the time,
  the status) and runs each step through its page's own Run; a CARLA step starts the CARLA page's server as the page
  does, on the project's port. A page's Run reached from a plan refuses without the record. An approved plan never
  changes: an edit is a new version that needs approval again. Undo never removes a record. **Open on its page** fills
  the page's fields as one undo step and runs nothing.
- **Runs you can trace and repeat.** Every output's provenance names the plan (a new `plan` field), and the plan's
  folder holds `copilot_plan.json` with each step's result. **More ▸ Copilot plans** runs an approved plan again from
  its stored settings without asking the model; batch **`--run-plan ID [OUT_DIR]`** does the same headless (exit 10
  when there is no approved, intact plan of that ID or a step no longer validates).
- **Claude as a provider** (Preferences ▸ Assistant ▸ Provider), beside Groq, each with its own key, models, usage and
  cost. Claude runs through Anthropic's official Python SDK: `claude-opus-5-5` by default or `claude-sonnet-5-5`,
  adaptive thinking at effort high when planning and medium for questions, strict tools whose every input is checked
  before it runs, prompt caching (the usage line shows the cache reads), an append-only conversation that passes the
  model's thinking back unchanged, and, on by default, Anthropic's server-side fallback when a request is declined. A
  refusal is shown with its reason and runs nothing.
- **Privacy and cost.** **More ▸ What was sent** shows the last request as it left, with this computer's folders shown
  as `~`; images, recordings, point clouds, keys, stream passwords and the automation command are never sent. The
  first question to a provider asks once. The usage line shows tokens and an estimated cost per conversation (Claude's
  prices built in with their source date; Groq's entered in Preferences); an optional daily token cap stops sending
  when it is used up.

**Changed**

- A Copilot plan puts traffic asked for with a CARLA scenario into the scenario's own Other traffic, the one the
  drive uses: *30 cars and a pedestrian crossing* drives with 30 cars (the page's Traffic is a free drive's and shows
  as not used).
- The assistant no longer writes a sample dataset or runs an experiment itself: both are plan steps you approve.
- The downloads include Anthropic's Python SDK (`anthropic` 2.3.0). From source: `pip install --user
  "anthropic==2.3.0"` or the new `[claude]` extra (where the system Python is externally managed, as on Ubuntu 23.04
  and later, `pip install --user` is refused: use a virtual environment); without it the Groq provider works as
  before.

**Fixed**

- The assistant's lookups showed `&#x27;` for an apostrophe in their names (*Read the Copilot's catalogue*).

- The CARLA page's top tiles no longer cover *The rig in CARLA* (and the live rig's notes no longer cover its fault
  row) in a 900 px window or with the assistant open: each pane of the column scrolls when it is short, and the plan
  pane gets the height its notes need when the first plan shows.

**What it does**

Everything in 0.4.0 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record; calibrate and check them against recordings; hand the calibration to the data pipeline;
drive the rig in CARLA with ground truth, faults, detection quality and campaigns. Now the Copilot plans any of it
from your words, and nothing runs until you approve the plan. Free software under the GNU General Public License,
version 3 or later.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.5.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.5.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- Since 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- New in 0.5.0:
  - Groq's prices are not bundled: a Groq conversation shows a cost only once you enter Groq's prices in Preferences.
  - An estimate is an estimate: CARLA minutes come from this machine's earlier drives (the development machine's
    figures before the first one), the disk from the sample dataset's estimator for the same rig with the ground truth
    as uncompressed PNG (an upper bound).
  - In batch mode a CARLA step needs a server already running (`--run-plan` never starts one), and a live-rig step with
    no duration watches until 5 s after its last fault (10 s without faults).
  - Claude's effort changes between a planning turn and a question; Anthropic documents that a change of the top-level
    effort invalidates the prompt cache of the conversation's messages, so such a turn reads fewer cached tokens.
  - Tested against Groq's real API in a recorded session and against a local stand-in of Anthropic's API: the first
    real Claude request (its betas, strict tools and streamed tool input) has not been made in development.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.4.0 — 2026-10-28

The rig in CARLA as a source of labelled training data and as a test bench: ground truth for every sensor, faults
of known size, standard scenarios, detection quality per rig, critical targets placed as CARLA scenes, CARLA as a
live rig, and campaigns that measure how small a fault Vantage's own checks catch.

**What's new**

- **Ground truth from CARLA** (Simulate ▸ CARLA, `--carla-run … --ground-truth`). Every camera frame gets:
  - a semantic image, an instance image and a range image, rendered by CARLA and taken through the same fisheye remap
    as the colour image;
  - its objects, each with a tight 2D box from its pixels, the full box of its 3D box through the lens, truncation,
    occlusion, range and the 3D box;
  - COCO files.

  Every lidar sweep gets nuScenes-lidarseg and nuScenes-panoptic labels from CARLA's semantic lidar, matched point
  for point. On a real drive:
  - lidar points inside vehicle boxes are 100 % labelled vehicle;
  - ranges agree with the lidar to −0.9 mm median;
  - traffic lights and signs cover 100 % of their pixels.

  `--ground-truth-summary` reads a drive's labels back. Simulate ▸ CARLA's **Ground truth** tab shows them frame by
  frame:
  - semantic labels in CARLA's palette;
  - instances, one colour per object;
  - range on a log scale;
  - the lidar sweep from above in its lidarseg classes;
  - the tight and full boxes, and an object table whose rows highlight the object.

  **Open run…** shows any drive recorded before, with its report and its checks.
- **Faults of known size** (`--faults`):
  - a camera or sensor turned or moved;
  - a clock offset;
  - dropped or frozen frames.

  CARLA records the faulty rig while every calibration file states the plan, exactly as a real faulty rig would, and
  run.json lists what was injected.
- **Scenarios** (`--scenario`): a lead vehicle braking, a cut-in, a pedestrian or cyclist crossing, the ego parked,
  each deterministic with the seed. **Actor scenes** (`--actors`) place walkers, cyclists, cars and props at given
  poses around a parked ego.
- **Detection quality per rig** (Simulate ▸ Detection quality, `--detection-quality`).
  - **The detector:** an off-the-shelf detector (YOLOX-S, Apache-2.0, downloaded on request and never bundled) runs
    through OpenCV on the recorded images.
  - **The scoring:** recall, precision and AP per camera, class and range, against CARLA's ground truth; the
    detection range; recall against pixel height; bootstrap intervals; rig against rig; the fisheye against pinhole
    views cut from it.
  - **Example:** on the sample, pitching every camera 20° up raises vehicle recall at 20–40 m by 12 points and
    lowers it beyond 40 m by 7.
  - **In designed experiments:** detection recall can be a response, so an experiment can ask which pitch
    maximises pedestrian recall.
- **Simulation campaigns** (Simulate ▸ Simulation campaigns, `--campaign`): many CARLA drives, each varied in one
  known way (a fault, a weather, a rig, a scenario, a seed), scored by the drive-log check, rig health, detection and
  image statistics.
  - **Fault detectability:** detection probability against fault size with Wilson intervals, the smallest fault
    caught 90 % of the time, false alarms and estimation accuracy.
  - **Weather sweeps.**
  - **Rig comparisons.**

  On 49 real drives, the drive-log check catches a camera turned 0.35° (front) or 0.52° (mirror) 90 % of the time
  with no false alarm on the clean cameras. The as-built check, which cannot judge a mount on CARLA, is listed as not
  applicable rather than counted as a false alarm. It found every clock offset from 1 ms, every frame drop and every frozen
  interval.
- **Critical targets in CARLA** (Simulate ▸ Critical targets in CARLA, the critical-targets page's In CARLA…): each
  target becomes the nearest CARLA actor (a child or adult walker, a cyclist, a car, a stand-in for a sign), and each
  camera's view of it is measured from CARLA's ground truth and compared with the critical-targets study. On the
  sample, all 30 camera views agree, and pixel heights agree to 2.6 % median. Drives are found at any folder depth.
- **CARLA as a live rig** (Simulate ▸ CARLA live rig, `--carla-live`): CARLA streams every camera as MJPEG, the Live
  rig page watches it as it watches a real rig, and faults can be injected while it streams. Body drift is measured
  against CARLA's own car.

**Fixed**

- **The drive-log check's rotation search** could stay at the plan on textured scenes, where its coarse map is
  nearly flat; on one CARLA route a camera turned 1° read −0.08° with high confidence. It now also searches from its
  fine map, accepting the result only when significantly more frames agree.
- **Kerb edges** seen at a grazing angle, which the lidar sees from higher up, biased the result by up to 0.4°; they
  are now left out.
- **Frames that split into two estimates** now lower the confidence or give no verdict.
- **The drive-log check now finds frozen cameras** (runs of identical images, with their times). The Drive-log
  page draws them in amber on the timeline, and a new Freeze repeats setting sets how many identical frames count.
- **Rig health's capture skew** is judged against the sync plan's trigger offsets: a rig with planned staggered
  triggers is no longer flagged. Live CARLA streams are judged against the live rig's own schedule.
- **The as-built check** reported a lidar-based rotation the lidar did not pin down; it now shows only the axes
  measured.
- **CARLA fog:** a Vantage visibility was mapped to CARLA fog about 1.6× too thin. It is now calibrated: visibility
  ≈ 7000 m / fog density.
- **The CARLA bridge:**
  - it no longer hangs when the server dies (a watchdog ends the run within twice its timeout);
  - it refuses runs above a render budget that crashes the server;
  - it has a `--tidy` mode that clears what a killed run left behind;
  - one CARLA job runs at a time across the app;
  - a cancel always reaches its tidy-up: numpy's worker threads, started before the bridge set its signals
    aside, could take the stop signal and end the bridge without tidying the server.
- **A campaign keeps its drives** when a newer Vantage words its rig file differently: only the rig's content
  keys the drives.

**Changed**

- Vantage's weather model's 5 % contrast threshold is documented as a human observer's: for a detector its fog
  ranges are an upper bound. CARLA renders rain as water on the lens rather than as loss with range.
- `--export` without `--formats` writes the default formats; the two new ones (`sim_campaign`,
  `detection_quality`) are written only when named. 47 export formats, 34 pages.
- New batch flags and exit codes:
  - 8: the detector model is missing;
  - 9: a campaign is incomplete.

**What it does**

Everything in 0.3.0 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record; calibrate and check them against recordings; hand the calibration to the data pipeline;
run designed experiments, drive the rig in CARLA, validate every model and trace every number. Now CARLA also labels
every frame, injects faults of known size, scores a detector per rig, stages critical targets, streams as a live rig
and runs campaigns that measure how small a fault Vantage's own checks catch. Free software under the GNU General
Public License, version 3 or later.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.4.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.4.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- Since 0.3.0: CARLA's cameras need a GPU. CARLA's lidar has no reflectivity and its radar no cross-section.
- New in 0.4.0:
  - CARLA renders a fisheye's views one after another: all six live fisheyes reach about 2.8 fps. One camera at a small
    size keeps real time.
  - **CARLA's car is not your vehicle's body.** The as-built check cannot judge mounts on a CARLA drive. The cameras
    share a small common pitch of −0.04 to −0.10° there.
  - **CARLA's lidar and radar ignore weather.**
  - **Ground truth at full image size** exceeds the render budget, so use image scale 0.5.
  - **The fog calibration** covers one town and CARLA 0.9.16.
  - **Detector:** YOLOX sees fisheye images as they are; pinhole views cut from them find more cars.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.3.0 — 2026-10-27

Research grade: designed experiments over the rig, the planned rig in the CARLA simulator, a validation suite with a
technical reference for every model, and a provenance record on every number Vantage writes.

**What's new**

- **Designed experiments** (Analysis ▸ Experiments): vary camera and sensor poses, lenses and models, the mount
  height, the ROI distance, the load case or the weather over a full factorial, a one-at-a-time sweep, a Latin
  hypercube, Sobol/Saltelli or Morris design, or propagate input distributions by Monte Carlo; the responses are the
  requirements scorecard's metrics (now including critical targets and calibration observability). Sobol first-order
  and total indices with bootstrap intervals (checked against the Ishigami function's exact indices), Morris μ*/σ, main
  effects, two-factor surfaces, Pareto fronts and the best design, added as a variant in one click. Points are cached
  and a cancelled run resumes; cheap metrics take about 3 ms a point. `vantage --experiment spec.json OUT` runs one
  headless.
- **Simulate in CARLA** (Simulate ▸ CARLA): the planned rig in the free CARLA simulator (0.9.16) on the CARLA car
  nearest the vehicle's size, in its towns, traffic and weather, recorded as a nuScenes folder and a ROS 2 bag in the
  sample dataset's layout with ground-truth boxes. Fisheye cameras are rendered as pinhole cube faces and remapped
  through the lens model (within 0.1 px), lidar beams lie on CARLA's channels with the exact azimuth step, each radar
  zone is a CARLA radar; the faces are feathered across their seams, Unreal's vignette is taken out in linear light
  through CARLA's measured camera response, and each lidar point is placed where the sensor was when it fired. The
  server runs headless in its own memory-capped scope (on the NVIDIA GPU of a computer with two); the drive then opens
  in the drive-log check. On an RTX 5080 the sample's six fisheyes, lidar and five radars record 6 s in 28 s, and the
  drive-log check finds every camera within 0.25° of its plan. `--carla-rig` writes the rig for CARLA's own Python, `--carla-run` records a drive (exit 7 when no server
  answers or the run fails).
- **Validation suite** (Help ▸ Validate the models…, `vantage --validate`): 69 checks of 20 models against references
  that share none of their code — OpenCV, analytic footprints, exact ray casting, ITU-R and UN R112 tables, published
  worked examples, Monte Carlo — each with its quantity, reference, measured error, tolerance and verdict, as HTML, JSON
  and CSV; exit 6 when a check fails. The website's **technical reference** (methods.html) documents each model's
  equations, frames, assumptions, parameters and limits with its literature and standards, and the suite's report is
  published next to it.
- **Provenance and reproducing a result**: every JSON Vantage writes (exports, page exports, batch outputs) ends with
  a `provenance` block — the version and a hash of the code, the libraries, the project's and variant's content
  hashes, the study's settings with every default filled in, its seeds, the batch command and each input's SHA-256,
  and a hash of the result. `vantage project.vantage --reproduce result.json` runs it again and compares every number,
  exactly or within `--tolerance`, and says why a result does not reproduce (exit 6). Every random number now comes
  from a seeded generator. The `.vantage` format is documented in `docs/project-format.md` with a JSON Schema, and
  `CITATION.cff` says how to cite Vantage.

**Fixed**

- The body occlusion maps stored, per direction, the distance to the centre of the triangle drawn there rather than
  to the surface itself: 15 % off in the median and over 3× in 5 % of directions (which directions are hidden was
  right). They now store the exact distance (0.15 % median error), in the same time. Two results move with it:
  - a radar outside the body (an open engine bay) no longer treats a surface just ahead of it as its bumper fascia;
    the sample's radar coverage is unchanged;
  - the drive-log check leaves out lidar edges that land on the camera's own vehicle, where the image's edges are
    masked: they pulled the rotation off. On the sample dataset's drive, a correctly mounted mirror camera's apparent
    error falls from up to 0.9° to 0.36°.
- The calibration observability check's agreement band was lopsided: it could reject a correct prediction that came
  out lower than the simulated spread. It is now symmetric.
- The tolerance study and the joint solve could give different numbers for the same project in two sessions (mirrored
  pairs and boards were ordered by random ids); they now follow the project's order.
- The snow attenuation uses ITU-R P.1814's printed constants (a 0.1 % change).
- The drive-log check measured a stream's rate from its median interval: a stream stamped on a coarser clock (a
  15 Hz radar on 80 Hz ticks, intervals of 62.5 and 75 ms) read 16 Hz and was flagged. It now uses the mean of the
  regular intervals, drops left out.
- The drive-log check run from a script (Python, without the analysis engine) did not model the own vehicle: lidar
  edges a mirror camera's own mirror hides were matched to the mirror's image edge, and a correctly mounted mirror
  camera came out 0.4° off and "rotated". It now always models the vehicle, with the checked variant's rig. Whether
  an axis is pinned down is now judged over at least a pixel, so on small images a well-agreed axis is no longer
  called uncertain.
- The road study said "N of M cases pass the load cases' limits" when it counted the cases that exceed them.
- Typographic characters (°, ±, ×, →) in exported PNG images came out as "??".

**Changed**

- `--export` without `--formats` writes the default formats; the two new ones (`experiment`, `sim_rig`) are written
  only when named. 45 export formats, 31 pages.
- New batch exit codes: 6 (a result does not reproduce, or a validation check failed) and 7 (a CARLA run failed).

**What it does**

Everything in 0.2.0 and before (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record; calibrate and check them against recordings; hand the calibration to the data pipeline.
Now with designed experiments over the design, the rig in the CARLA simulator, every model validated against
independent references, and a provenance record on every number. Free software under the GNU General Public License,
version 3 or later.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.3.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.3.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- Since 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.
- New in 0.3.0: CARLA's cameras need a GPU. CARLA's car is not your vehicle's body, so the as-built outline check reports a CARLA
  drive as not checkable; the drive-log rotation check is the cross-check (on CARLA drives the cameras share a pitch of
  about −0.1° whose cause is not known yet; the views' mounting, CARLA's projection and its lidar check out exactly). CARLA's lidar has no reflectivity and its radar no cross-section.
- The validation suite checks the models on the cases it builds against independent references; it does not
  replace measuring a fitted rig.

## 0.2.0 — 2026-10-26

Seven new studies for the rig on the road and in the workshop, and a more accurate installation check and lidar–camera
calibration.

**What's new**

- **Critical targets** (Analysis ▸ Critical targets): place what the rig must see — a child 2 m from the bumper, a
  pedestrian, a car, a traffic light, a sign, a kerb, a lane marking on a curve — and see which cameras, lidars and
  radars resolve each one; then the inverse: how far each camera's yaw, pitch, roll and position may move before a
  target is lost, as a mounting-tolerance sheet for the bracket and the install. The placement optimiser can require
  or weight the targets and adds the best three layouts as variants.
- **Road and body motion** (Analysis ▸ Road and body motion): brake dive, acceleration squat and cornering roll from
  the suspension model, with each forward camera's horizon shift; ramps, crests, garage ramps, speed bumps, kerbs and
  crowned roads in the coverage analysis, the car standing on the road and the road hiding what lies beyond a crest.
- **Calibration observability** (Calibrate ▸ Calibration observability): how precisely the planned boards will pin
  each camera's pose (and camera pairs, lidar–camera pairs, radars with corner reflectors), the weak axis and why,
  and the board moves that help most, checked against simulated calibrations; lidar points and scan lines per object
  and per pixel in each camera's view.
- **Materials, glass and wipers** (Analysis ▸ Materials, glass and wipers): materials on the vehicle's parts; what a
  radar loses through its bumper fascia, paint or a metal grille (and the lidar and radar coverage now uses it: on
  the sample the corner radars lose 2.7 dB through the painted fascia), cavity resonance and ghosting risk; refraction
  and dashboard glare for a camera behind the windscreen; the wiper sweep against each windscreen camera's view.
- **Weather and night** (Analysis ▸ Weather and night): overcast, night with headlamps or street lights, rain, fog and
  snow in the perception range study and in the rendered sample dataset (fog, darkness and headlamp pools in the
  camera images, dropped and false lidar points, weakened radar).
- **Cable harness** (Analysis ▸ Cable harness): every cable routed along the body to an entry grommet and on to the
  compute box, against its link's limit (GMSL2, Automotive Ethernet, CAN, GNSS RF loss, power), as a harness table;
  a stereo pair or trigger line split across deserializers is flagged.
- **Automation** (Export ▸ Automation): on save, regenerate the chosen calibration files and run your own test
  command (approved by you, kept in your settings, never in a project), with the changed files and a history;
  `--watch` for a headless loop and GitHub Actions / GitLab CI templates.

**Fixed**

- The installation check's joint solve stopped short of its optimum (37 of 40 simulated checks) and spread 1.2–3.3×
  wider than its own uncertainty; it now converges every time, matches its uncertainty, and takes 0.15 s instead of
  3.4 s.
- The lidar–camera calibration's predicted precision was 3–5× too optimistic and its solve had a small bias (x −3.3
  mm); both are fixed and the solve is about 9× faster.
- The import wizard counted the mirrors in the vehicle's width unless the part was named exactly "Mirrors"; a camera
  placed on the roof was named "Side right"; a radar deep in the nose was not flagged as inside the body.

**What it does**

Everything in 0.1.0 and 0.1.1 (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the
rig; prove what they record; calibrate and check them against recordings; hand the calibration to the data pipeline.
Free software under the GNU General Public License, version 3 or later.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.2.0-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.2.0-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
- New in 0.2.0: the road surface is used by the coverage analysis and the road study; the optimiser, tolerance study,
  perception range, stitched-objects study, installation check and critical targets still assume flat ground. The
  material, weather, headlamp and cable figures are typical values with their sources stated, not measurements of your
  vehicle, parts or units. The automation command runs with your own permissions, unsandboxed.

## 0.1.1 — 2026-10-25

Vantage on the vehicle: a Linux arm64 download for the data-collection computer itself (an NVIDIA Jetson Orin with
JetPack 6), so the live rig health, the drive-log check and the as-built check run in the field right after a drive,
and camera pipelines that open from the downloads.

**What's new**

- **Linux arm64** (`Vantage-0.1.1-linux-arm64.tar.gz`): built and smoke-tested on Ubuntu 22.04 arm64, the base of
  JetPack 6; installs per user like the x86_64 bundle.
- **GStreamer pipelines from the downloads.** The OpenCV wheels the downloads carry have no GStreamer, so a pipeline
  such as `nvarguscamerasrc sensor-id=0 ! … ! appsink` or `v4l2src device=/dev/video0 ! …` could not open. Vantage
  now runs it in the system's own `gst-launch-1.0` (on a Jetson, the one with NVIDIA's plug-ins) and reads the frames
  back raw; V4L2 devices (`/dev/video0`) open directly as before. Programs of the system that Vantage starts from the
  bundle (GStreamer, ffmpeg, the desktop tools) now get the session's environment instead of the bundle's libraries.
- `--self-test` reports how cameras open on the machine: V4L2, GStreamer (it runs a test pipeline), RTSP/HTTP and
  video files.

**Fixed**

- The installation check and lens calibration found board corners that depended on what had run before in the
  session: OpenCV's checkerboard detector draws on OpenCV's global random generator, and with the OpenCV 5 the
  downloads carry, a check after another camera's check could match one board's grid 75 px off (the joint solve then
  set that board aside). Every detection now starts the generator from the same seed, so the same image always gives
  the same corners.
- A theme or UI-scale change after a chart, plot or panel had been closed called into the deleted widget: an error
  in the log with Qt 6.11, a crash with Qt 6.7 (the Linux arm64 bundle's). Those widgets now disconnect when they go.

**What it does**

Everything in 0.1.0 (below): place cameras, lidars, radars, GNSS antennas and IMUs on the vehicle and the rig; prove
what they record (coverage with every occluder, blind volume, perception range, lidar and radar coverage, timing,
recording and power budgets, GNSS sky, sun and dirt, load cases from the suspension); calibrate and check them
(lens calibration, installation check, lidar–camera calibration, live rig health, drive-log check, as-built check,
fleet); and hand the calibration to the data pipeline (nuScenes, KITTI, ROS, Kalibr and more, each checked against
its tool). Free software under the GNU General Public License, version 3 or later.

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux x86_64 | `Vantage-0.1.1-linux-x86_64.tar.gz` | glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| Linux arm64 | `Vantage-0.1.1-linux-arm64.tar.gz` | glibc 2.35 or later: NVIDIA Jetson Orin with JetPack 6, Ubuntu 22.04 arm64 and newer |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed. On a Jetson, GStreamer
camera pipelines need `gst-launch-1.0` (JetPack installs it; else `sudo apt install gstreamer1.0-tools`).

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- The Linux arm64 bundle needs glibc 2.35 or later: JetPack 6 on a Jetson (Ubuntu 22.04), not JetPack 5 (Ubuntu
  20.04; run from source there). It carries Qt 6.7 rather than 6.11, because PyQt6's later arm64 builds need Ubuntu
  24.04; the whole test suite passes on both. It was built and self-tested on GitHub's arm64 machines, not yet on a
  Jetson; on a Jetson, OpenGL comes from NVIDIA's driver.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.

## 0.1.0 — 2026-10-24

The first public release. Vantage designs the sensor rigs of data-collection vehicles, the cars that record the camera,
lidar and radar data self-driving models are trained on, and proves in simulation what the rig will record before any
hardware is fitted. It is 0.1 because everything has been validated in simulation and on synthetic captures, not yet
on a fitted rig's real captures.

**What it does**

- **Vehicle and rig.** Import the vehicle (.glb .gltf .obj .stl .ply .fbx) or start from a template or the Tata Tigor EV
  sample; add the rig as simple solids (roof rack, sensor mast, enclosure, crossbar). Place cameras from a library of
  17 e-con Systems camera modules and 20 lenses (figures from e-con's product pages, each lens reproducing its stated
  field of view; rectilinear, fisheye and measured Kannala–Brandt models), lidars, radars, GNSS antennas and IMUs, with
  move and rotate handles in 3D and mirrored pairs.
- **What the rig records.** Live ground coverage, pixel density, redundancy and stitch seams with exact occlusion per
  camera by the body, the rig and every sensor housing and other camera module (a radar or lidar in a camera's view
  is flagged with the share of the image it hides); the 3D blind volume; perception range per object and direction; lidar and radar coverage and what the
  vehicle blocks; camera triggers against the lidar sweep; the recording and power budgets; GNSS sky view and lever
  arms; sun glare and lens dirt over a campaign; load cases from a suspension model (springs, tyres, bump stops, measured
  ride-height curves) and the real loads, with every camera's move against its calibration load; Monte Carlo mounting tolerance; a placement optimiser;
  variant comparison; a requirements scorecard with a design-review pack.
- **Calibration.** Lens calibration from checkerboard views, the end-of-line installation check from one image per
  camera with a joint extrinsic solve, lidar–camera calibration, live rig health from RTSP/HTTP, V4L2 and GStreamer
  streams, a drive-log check of recorded ROS 2 bags and nuScenes folders, an as-built check that compares each real
  camera's view of the vehicle in a recording with the simulated one, fits the mounting error and says whether the
  plan's coverage still holds, and a fleet of vehicles calibrated over time.
- **Hand-off.** Exports: mount sheet and reports (PDF, HTML), extrinsics (JSON, YAML, CSV), OpenCV, ROS 2 URDF and
  static TF, Jetson camera config, nuScenes, KITTI, ROS camera_info and Kalibr calibration files (each checked against
  the tool that reads it: the nuScenes and KITTI devkits, pykitti, Kalibr's config reader, ROS 2's camera_info parser), bird's-eye remap
  tables with C++ and Python reference stitchers, a 3D surround-view bowl, parking guidelines, DXF and STEP mount
  points, 3D-printable brackets (STL). A synthetic sample dataset (nuScenes folder and ROS 2 bag) recorded by exactly
  the planned rig. ROS 2 bags are read (MCAP, SQLite) and written (MCAP) without a ROS installation.
- **Batch mode** for scripts and CI: the studies, checks and exports from the command line, with exit codes for failed
  checks (`vantage project.vantage --check review/` runs the requirements scorecard). An optional assistant: a chat
  about the design through a Groq API key of your own. Dark and light themes, undo for every edit.

Vantage is free software under the GNU General Public License, version 3 or later (see LICENSE).

**Downloads**

| System | File | Needs |
|---|---|---|
| Linux | `Vantage-0.1.0-linux-x86_64.tar.gz` | x86_64 with glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |

`SHA256SUMS.txt` lists each file's SHA-256. Every bundle carries its own Python and libraries and can check itself
on your machine: `vantage --self-test` once installed.

**Unsigned builds**

The downloads are not code-signed; Linux asks nothing to approve: check the download against `SHA256SUMS.txt`.

**Known limits**

- Validated in simulation and on synthetic captures only; the first fitted rig will tell how close the planned poses,
  the installation check and the calibrations come in practice.
- Lidar, radar, GNSS and IMU figures in the library are nominal datasheet values (the radars are typical classes, not
  specific products); check them against your units.
- The drift indicator of the live rig health is an indicator, not a measurement: it misses a rotation along a body
  edge (a mirror camera's yaw) and featureless edges, and frame times are when frames reached Vantage, not sensor time.
- STEP import needs the optional gmsh package, which the downloads do not include: run from source with
  `pip install .[step]` for it.
- No Intel Mac, Windows on Arm or Linux arm64 build yet (Windows on Arm runs the x64 build emulated); run from source
  there.
- Without OpenGL 2.1 the 3D view falls back to a slower software renderer.
- ROS 2 bags: rosbag2's whole-file compression (`.mcap.zstd`) is not read (`ros2 bag decompress` first), nor XCDR2
  messages.
- The assistant sends what it reads of the design (figures, issues, the project brief) to Groq; it is off until you
  give it a key, and it proposes design changes for you to apply rather than making them.
