<!-- The source of the website's guide (https://sherin-sef-ai.github.io/Vantage/guide.html): edit this file, then run
     python3 packaging/make_site.py, which writes site/guide.html from it. A "site:section ID | LABEL" line above a
     heading gives the heading its anchor on the site and its label in the page's contents; "site:toc-group" starts a
     group of the contents; "site:steps" draws the next list as step cards. A new "## " heading without a
     site:section line still gets an anchor (GitHub's) and an entry in the contents. -->

# How to use Vantage

This guide teaches Vantage by using it. The tutorial takes the bundled sample, a Tata Tigor EV with six cameras, from its first analysis to the calibration files a dataset needs, quoting the figures the app really gives. After it, every feature is listed with where it lives, what it answers and an example. The [documentation](https://sherin-sef-ai.github.io/Vantage/docs.html) holds the full detail of each, and the [technical reference](https://sherin-sef-ai.github.io/Vantage/methods.html) its equations.

<!-- site:toc-group Start here -->

<!-- site:section what -->
## What Vantage is for

A data-collection vehicle records cameras, lidars, radars, GNSS and an IMU so that a perception team can train and test on what they recorded. What the dataset can contain is decided when the sensors are bolted on: a camera too high misses the kerb, a lidar behind a roof rack loses a third of its points, a seam in the bird's-eye view hides a child, a disk set fills in two hours. Vantage answers those questions on the computer, before anything is bought or drilled, and then checks the real rig against the plan.

| Stage | Questions Vantage answers |
|---|---|
| Design | Where do the cameras go? What does each see? Where is the ground blind, where is it too coarse? Which lens? |
| Studies | How far out are pedestrians resolved? What do rain, night, a loaded boot or a speed bump change? Are the triggers in step with the lidar? Will the disks, links and power keep up? |
| Build | What bracket holds each camera? How long is every cable? Which boards pin the calibration? |
| Calibrate and verify | Which intrinsics does this unit have? Is each camera where the plan put it? Does the first recording show what the plan promised? Has a camera been knocked since? |
| Hand over | Calibration files for nuScenes, KITTI, ROS 2, OpenCV and Kalibr; a sample dataset; a design-review pack; the same checks in CI. |

Every figure is computed on your computer. The AI assistant and Claude are optional. They read the design only through Vantage's tools, and nothing is sent anywhere until you set one up.

<!-- site:section setup -->
## Install and check

Download the file for your system from the [latest release](https://github.com/Sherin-SEF-AI/Vantage/releases/latest). Each bundle carries its own Python, so nothing else needs installing.

```bash
# Linux (x86_64, or arm64 for a Jetson)
tar xf Vantage-*-linux-x86_64.tar.gz && cd Vantage-*-linux-*/
./install.sh                 # menu entry, the .vantage file type, ~/.local/bin/vantage
vantage --self-test          # one line per check, ends with "self-test passed"


# from source, Python 3.10 or later
python3 -m pip install .     # extras: [step] STEP import, [bags] compressed bags, [terminal] Claude Code panel
vantage
```

Vantage is released for Linux only (x86_64, and arm64 for NVIDIA Jetson). Details are in [Install](https://sherin-sef-ai.github.io/Vantage/docs.html#install).

<!-- site:section flow -->
## The workflow

<!-- site:steps -->
- **Vehicle.** Import the body (or start from the sample or a template), set the wheels, glass and the zones where sensors may go.
- **Rig.** Place cameras from the library, add rig parts, lidars, radars, GNSS and an IMU. The analysis follows every edit.
- **Studies.** Check robustness, range, weather, timing, budgets and the requirements. Keep alternatives as variants.
- **Build and verify.** Brackets, harness and boards. Then calibrate, check the installed rig and its drives, and export the calibration.

<!-- site:toc-group Tutorial: the sample rig -->

<!-- site:section t-open | 1 · Open the sample -->
## Tutorial 1 · Open the sample

Start Vantage. The start window lists recent projects, the **Tata Tigor EV** sample and the vehicle library's 21 real vehicles, from the nuScenes ZOE and the KITTI Passat to a Sprinter van and a Cascadia tractor. Open the sample, or from a terminal:

```bash
vantage --sample
```

The sample has a measured body and five **variants**, which are alternative layouts of the same vehicle (the **Variant** box in the toolbar, or **Layout ▸ Switch to**). The active one, *6-cam · v3*, has six STURDeCAM31 cameras with the H05R2 wide lens:

| Tag | Where | Pose in the sample |
|---|---|---|
| `F` | front grille | x 3.23 m, z 0.62 m, pitch 40° down |
| `R` | rear, above the bumper | x −0.80 m, z 0.56 m, yaw 180°, pitch 40° |
| `ML`, `MR` | under the mirrors | x 1.88 m, y ±0.94 m, z 0.95 m, yaw ±65°, pitch 45° |
| `QL`, `QR` | the sides, over the rear axle | x 0, y ±0.88 m, z 0.95 m, yaw ±90°, pitch 50° |

The other variants are *4-cam*, *4-cam, mirror cameras 5° off*, *6-cam front-heavy* and *Data rig · 6-cam + lidar + radars*. The last adds an Ouster OS1-128 lidar on the roof (`L1`) and five radars (`RD1`–`RD5`) at the bumpers' corners and centre.

> A project is one `.vantage` file. Every change is one undo step (<kbd>Ctrl</kbd>+<kbd>Z</kbd>), and the History tab lists them. Save the sample under a new name with <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>S</kbd> before you change it.

<!-- site:section t-move | 2 · Find your way around -->
## Tutorial 2 · Find your way around

![The main window: outliner on the left, 3D and top views in the middle, the inspector and the analysis panels on the right](https://sherin-sef-ai.github.io/Vantage/media/window.jpg)

*The main window with the sample open.*

- **Outliner** (left): the vehicle, rig parts, cameras, sensors, calibration targets and obstacles. Click a camera to select it.
- **Views** (middle): one, two or four views, chosen from 3D, top, through a camera, and the stitched bird's-eye. <kbd>Ctrl</kbd>+<kbd>Space</kbd> maximises a view.
- **Inspector** (right): the selected object's fields. Every number accepts units and arithmetic (`1880/2 mm`, `0.62 + 0.05`, `12°`) and can be scrubbed with the mouse.
- **Analysis panels**: Coverage, Cameras, Tolerance, Issues, History and Log.
- **Assistant** (<kbd>Ctrl</kbd>+<kbd>J</kbd>): recommendations, chat and Claude Code.
- **Command palette** (<kbd>Ctrl</kbd>+<kbd>K</kbd>): type any command's name instead of hunting the menus.
- **Status bar** (bottom): the frame and units, the pointer's coordinates, and at the right **Studies** (which results are out of date, <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>D</kbd>) and **Jobs** (what is running in the background, <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>J</kbd>).

On its first start Vantage shows a short tour: six steps that each point at one part of the window (the menus that open the pages, a study page's Run and out-of-date mark, the Issues tab, Studies, the assistant, the exports), one sentence each. **Next** and **Back** move through it, **Skip** ends it, and nothing waits on it: the window stays usable underneath. It does not come back once you have finished it, or skipped it with **Do not show again** ticked. **Help ▸ Show the tour** replays it at any time.

**On a small screen.** Below 1280 × 720 (a laptop in a vehicle at 1024 × 600) the window switches to a compact layout: the Outliner and the Library share one column as tabs, so do the Inspector and the Camera view, the analysis panels shrink to their row of tabs (click a tab to open them, click the open tab to close them), and the toolbar drops its search field (<kbd>Ctrl</kbd>+<kbd>K</kbd> still opens the command palette). A study page keeps its Run button, status line and out-of-date mark in view at any height, because they sit under the settings and outside what scrolls. The 3D view's **Legend and live metrics** card starts folded, so the car stays in view (click its title to open it); compact keeps its own open or folded state for it, and the full layout's comes back with the full layout. **View ▸ Compact layout** chooses **Automatic**, **Always** or **Never**; the choice is remembered.

**In 3D:** left-drag orbits about the point under the cursor, right-drag pans, the wheel zooms towards the cursor. <kbd>7</kbd> is the top view, <kbd>1</kbd> the front and <kbd>3</kbd> the side. <kbd>F</kbd> frames the selection and <kbd>Home</kbd> frames everything. With a camera selected, <kbd>Ctrl</kbd>+<kbd>0</kbd> looks through it. The navigation ball in the corner of each view does the same with any mouse or touchpad.

> **Try it.** Select `F` in the outliner, press <kbd>Ctrl</kbd>+<kbd>0</kbd> to see its simulated fisheye image, then <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd> for all six camera images, the stitched bird's-eye view and the 3D bowl.

<!-- site:section t-read | 3 · Read the analysis -->
## Tutorial 3 · Read the analysis

Vantage samples the ground around the car (the **ROI**, a band offset from the body) on a 5 cm grid. For every cell and camera it tests the lens, the sensor frame and occlusion by the body, rig and housings, and works out the pixel density. The Coverage panel shows the result. For the sample:

| Figure | Sample | What it means |
|---|---|---|
| ROI | 34.51 m² | the ground being judged |
| Blind in ROI | 0.005 m² | ground no camera sees: two 5 cm cells hugging the body |
| Covered | 99.99 % | seen by at least one camera |
| Seen by ≥ 2 cameras | 53.0 % | redundancy, and the overlap a stitch needs |
| Minimum density | 3.12 px/cm | the coarsest ground still seen; compare with your detector's needs |

The **Cameras** tab breaks it down per camera. For `F`: 7.21 m² seen, 2.918 m² that only it sees, and 2.923 m² of the ROI would go blind without it (that ground and the 0.005 m² blind already). That last figure tells you which camera matters most.

The **Issues** tab lists what needs attention, worst first. The sample has three:

- **Critical**: 0.005 m² of ground in the ROI is blind, mostly below the rear bumper.
- **Warning**: one 8 TB disk set holds 2.0 h of driving, less than the 8 h shift, so a shift needs 4 sets (31.5 TB).
- **Warning**: a 0.9 m child can vanish from the stitched bird's-eye view on 1.22 m², mostly at the `QR | MR` seam, although a camera sees it.

Click an issue to select what it is about. **View ▸ Overlays ▸ Heatmap** colours the ground by best camera, density, redundancy or the objects in the stitched view, with a legend in the corner of the top view.

![The 3D view with the redundancy heatmap, and the Coverage panel with its figures, the ground only each camera sees and the density histogram](https://sherin-sef-ai.github.io/Vantage/media/coverage.jpg)

*The redundancy heatmap and the Coverage panel: the figures, the ground only each camera sees, and the density histogram against the minimum and the target.*

The same numbers come out of batch mode, for scripts:

```bash
vantage --sample --analyse report.json      # metrics, per camera, seams, issues, link budget
```

<!-- site:section t-edit | 4 · Change a camera -->
## Tutorial 4 · Change a camera

With **Live analysis** on (the default), the figures update as you edit. Select `F` and change its pitch in the inspector from `40` to `35`. The analysis reruns at once:

| F pitch | Blind | Covered | Seen by ≥ 2 |
|---|---|---|---|
| 40° (as planned) | 0.005 m² | 99.99 % | 53.0 % |
| 35° (raised 5°) | 0.033 m² | 99.91 % | 53.0 % |
| 45° (lowered 5°) | 0.005 m² | 99.99 % | 53.0 % |

Raising the camera's aim loses ground at the bumper, so press <kbd>Ctrl</kbd>+<kbd>Z</kbd>. The assistant panel's live strip quotes your last edit with the figures before and after, and offers to undo a change that added blind ground.

Other ways to move a camera:

- <kbd>G</kbd> and <kbd>R</kbd> show move and rotate handles in the 3D view. <kbd>Ctrl</kbd> snaps to 1 cm and 5°, <kbd>Shift</kbd> moves finely and <kbd>Esc</kbd> puts the camera back. Dragging along the body keeps it on the surface.
- **Camera ▸ Aim ▸ At ground point**, then click where it should look.
- <kbd>C</kbd> places a new camera where you click on the body. <kbd>Alt</kbd>-click places a mirrored left and right pair.
- The Cameras tab is an editable table that accepts a paste from a spreadsheet.
- <kbd>Ctrl</kbd>+<kbd>L</kbd> locks a camera so that nothing moves it: not you, the optimiser or the assistant.

> **Example.** Raising `F` 8 cm (z 0.62 → 0.70 m) lets it see 7.49 m² instead of 7.21 m² and lifts the redundancy to 53.8 %. The blind area grows to 0.010 m², because the higher camera sees less of the ground right at the bumper. Every change is a trade, and the analysis shows both sides of it.

<!-- site:section t-seams | 5 · The stitch seams -->
## Tutorial 5 · The stitch seams

A surround-view display stitches the cameras into one bird's-eye image. Each **seam** hands the ground from one camera to the next. A standing object is drawn as a smear away from the camera that sees it. At a seam, the smear can fall to a camera that does not see the object, and it vanishes from the stitched image.

Open **Camera views** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>) ▸ **Stitch seams** and press **Suggest seams**. Vantage tries each seam within ±15° and keeps only moves that do not leave more ground below the minimum density. For the sample it moves four seams: `QR | MR` from −98.0° to −110.5°, `ML | QL` from 104.9° to 102.4°, `R | QR` from −155.1° to −157.6° and `F | ML` by half a degree. **Apply** makes that one undo step. The area where the child vanishes falls from 1.22 m² to 1.16 m².

The gain is small because seams can only fix the case where an object *vanishes at a seam*. Most of the remaining trouble on the sample is *cut off* (3.50 m²): the smear leaves the view, which only a camera's height or pitch can change. Choose the **Objects** heatmap to see which is which, and hover over a point to see each camera's smear.

![Camera views: six fisheye images, the stitched bird's-eye view with seam handles, the Stitch seams table and the 3D bowl](https://sherin-sef-ai.github.io/Vantage/media/stitched.jpg)

*Camera views: the six images, the stitched bird's-eye view with a handle on each seam, the Stitch seams table with **Suggest seams**, and the bowl.*

<!-- site:section t-variants | 6 · Compare layouts -->
## Tutorial 6 · Compare layouts

Keep each idea as a **variant** instead of overwriting the last one. The **Layout** menu adds, duplicates, renames and switches variants. **Layout ▸ Compare variants…** shows them side by side with a difference map of best-camera density and a table of every figure. The sample's five variants, compared against *6-cam · v3*:

| Variant | Cameras | Blind | Seen by ≥ 2 | Min density | Blind ground is mostly… |
|---|---|---|---|---|---|
| 6-cam · v3 (reference) | 6 | 0.005 m² | 53.0 % | 3.1 px/cm | below the rear bumper |
| 4-cam | 4 | 0.065 m² | 7.0 % | 2.1 px/cm | at the rear-left corner |
| 4-cam, mirror cameras 5° off | 4 | 0.623 m² | 10.0 % | 2.3 px/cm | at the front-right corner |
| 6-cam front-heavy | 6 | 1.955 m² | 35.0 % | 1.9 px/cm | at the rear-right corner |
| Data rig · 6-cam + lidar + radars | 6 | 0.178 m² | 52.8 % | 3.1 px/cm | below the front bumper |

The two quarter cameras take the redundancy from 7.0 % to 53 %, and a mirror camera mounted 5° wrong costs more than half a square metre. **Make … active** switches to the variant you prefer, and **Export comparison…** writes the table.

![Two variants side by side with a difference map and a table of figures](https://sherin-sef-ai.github.io/Vantage/media/compare.jpg)

*Compare variants.*

<!-- site:section t-robust | 7 · Make it robust -->
## Tutorial 7 · Make it robust

Nobody mounts a camera to the exact degree. **Analysis ▸ Tolerance study** moves every camera at random within your tolerances (for example ±1° in yaw, pitch and roll and ±5 mm in position, over 2,000 samples by default) and reports the spread of the blind area, the minimum density and how far the seams move. Its **tornado** chart ranks which parameter of which camera matters most. That is the mount to make stiff, and the one to check first at installation.

**Layout ▸ Optimise placement…** searches camera poses with an evolutionary search, scored under the same tolerances, and shows the Pareto front of coverage against robustness. Apply a result as a new variant so the original is kept. **Refine with gradients**, on the second tab, then tunes every camera's six pose values continuously. Locked cameras stay put, mirrored pairs move together, and every layout is re-checked with the exact engine.

```bash
vantage rig.vantage --refine-rig refined.json --refine-from "6-cam · v3"
```

<!-- site:section t-sensors | 8 · Lidar, radar, GNSS -->
## Tutorial 8 · Lidar, radar, GNSS

Switch to the *Data rig · 6-cam + lidar + radars* variant. **Vehicle ▸ Add lidar**, **Add radar**, **Add GNSS antenna** and **Add IMU** put sensors where they usually go: a lidar on top of the highest mast, a radar mid-bumper, two GNSS antennas as far apart as the roof allows, and the IMU over the rear axle. Move them like cameras. **Vehicle ▸ Add rig part** adds a roof rack, mast, enclosure or bar, sized to the roof. Rig parts block the cameras' view like the body does.

Each sensor's housing and each camera module is a solid that the other cameras cannot see through, so a lidar on a mast shows up as a dark shape in the cameras behind it. On the data rig, the front radar `RD1` sits 12 cm below `F` and hides 10.7 % of its image, so the blind ground grows from 0.005 m² to 0.178 m², mostly below the front bumper. **Analysis ▸ Lidar and radar coverage** says what this costs the lidar itself. On the data rig, 34 % of `L1`'s points land on the vehicle or the rig, and of the sector checks 27 are covered redundantly, 2 by a single sensor and 3 have a gap.

![A lidar on a sensor mast and five radars with their fields drawn around the car; the inspector shows the lidar model's figures](https://sherin-sef-ai.github.io/Vantage/media/sensors.jpg)

*A lidar on a sensor mast and five radars, with their fields. The inspector shows the lidar model's figures.*

<!-- site:section t-studies | 9 · Run the studies -->
## Tutorial 9 · Run the studies

The **Analysis** menu holds one page per question. Each page has an **Export** button, and each has a batch option that writes the same JSON. These are the data rig's results (`--variant 5` picks it by its place in the list):

| Study | The data rig's answer | Batch |
|---|---|---|
| Perception range | Ahead, a car is resolved to 70.1 m, a pedestrian to 66.3 m and a sign to 47.1 m. The front sector asks for 80 m, so it fails by 9.9 m for cars. Front-left asks for 40 m and passes. | `--perception-range` |
| Sync and timing | The worst camera fires 12.41 ms away from the lidar sweep, which is 17.2 cm of travel at 50 km/h. Suggested trigger lines bring it to 0.94 ms. | `--sync-plan` |
| Recording budget | The disks need 1,443 of their 1,500 MB/s (96 %). One 8 TB set holds 2.0 h, so a shift needs 4 sets (32 TB). The busiest camera link, `F`, carries 1,557 of 6,000 Mbit/s. | `--recording-budget` |
| Power budget | 166.5 W steady and 212.7 W peak. The 600 W DC-DC converter runs at 28 %, and the enclosure must shed 135 W of heat. | `--power-budget` |
| Blind volume | A 0.5 m pole goes undetected on 0.013 m², all within 5 cm of the body. A 0.9 m child and a 1.8 m adult are seen everywhere in the ROI. | `--blind-volume` |

```bash
vantage --sample --variant 5 --perception-range range.json
vantage --sample --variant 5 --sync-plan sync.json
vantage --sample --variant 5 --recording-budget recording.json
```

**Window ▸ Studies…** (or **Studies** in the status bar) lists every study on one page: whether its result is current, out of date, never run, running or failed for the design as it is now, a one-line summary of the result, how long the last run took, and **Open**, **Run** and **Cancel**. Opening the page runs nothing. **Run out of date** runs again the studies whose result is older than the design; **Run all** also runs the ones never run. Both start only studies that need nothing from you, two at a time, the ones that read the coverage analysis after it. A study that needs a CARLA server, a recorded drive, a download, your own command or a choice of yours is listed with **Needs you** and the reason, and never starts from there. See [Studies dashboard](#studies-dashboard).

A study page keeps its result until you run it again. When the design has changed since (a camera moved, another variant is active, a setting of the study itself changed), the page says so under its status line, for example **For Data rig: run again**, and what it shows is still the result of the earlier design. Pages whose study takes a second or two (risk-weighted coverage, FMCW lidar) run again by themselves while they show; the mark goes when the new result is in. An undo back to the design the result was worked out for removes the mark without a run. A study that is running has **Cancel** next to **Run** (Run itself is disabled until the run ends or is cancelled), and it is listed in the status bar at the bottom of the window with its progress; with several running, the first is shown with the number of the others, and the tooltip lists them all. The status bar's cancel button stops all of them. A click on that text, or on **Jobs** beside it, opens the [job centre](#jobs) with every running, queued and recent job. Opening another project while a study runs drops its result.

A study that fails says so on its page in a red line above the buttons, with **Copy** for the whole error message; the line goes with the next run. There is no message box to dismiss.

Changing a setting of the power budget, the risk-weighted coverage or the FMCW lidar study no longer runs the coverage analysis again: only the Issues list is brought up to date.

The [feature list](#f-studies) below describes every study, with an example for each.

<!-- site:section t-reqs | 10 · Write the requirements -->
## Tutorial 10 · Write the requirements

A rig is signed off against written requirements, not a feeling. **Analysis ▸ Requirements scorecard** holds each as a metric, an operator and a target, marked *must* or *should*. An example is "perception range, pedestrians, every sector ≥ 40 m". Start with **Add from the plan**, which proposes the requirements the project already implies (the perception range's required ranges, the minimum density, the recording shift, the blur limit, the power runtime, the GNSS sky threshold). You can also start from a template, or **Suggest from the brief**, which picks out phrases with a number and a unit from the project brief. Nothing is added until you tick it.

**Run** evaluates every requirement from the studies behind it. The verdict passes only when every must requirement passes. **Export** writes `requirements.json`, `requirements.csv` and `review_pack.pdf`, a design-review pack with one page per study used.

```bash
vantage rig.vantage --check review/        # exit 5 when a must requirement fails
```

![The requirements scorecard with must and should rows, values and margins](https://sherin-sef-ai.github.io/Vantage/media/requirements.jpg)

*The requirements scorecard.*

<!-- site:section t-build | 11 · Build it -->
## Tutorial 11 · Build it

- **Analysis ▸ Mount brackets** makes a 3D-printable bracket per camera that holds it at exactly its planned optical centre and angles, on the surface under it. **Generate**, check the preview (which also shows how much of the image the bracket blocks), then export an STL per camera and a sheet.
- **Analysis ▸ Cable harness** routes every cable along the body to the compute box and checks each length against what the link allows, the GNSS cable loss and the voltage drop on power pairs.
- **Calibrate ▸ Target planner** places the calibration boards on the floor. **Calibrate ▸ Calibration observability** then says how firmly those boards will pin each camera's pose, before anything is printed.
- The **Mount sheet** format of **Export ▸ Export** is a PDF for the workshop with every pose.

```bash
vantage rig.vantage --brackets out/        # out/brackets: STL per camera, brackets.json, a sheet
vantage rig.vantage --harness harness.json  # exit 2 when a cable is longer than its link allows
vantage rig.vantage --observability obs/    # each camera's 1σ from the planned boards
```

<!-- site:section t-calib | 12 · Calibrate and verify -->
## Tutorial 12 · Calibrate and verify

Once the rig is built, the Calibrate menu turns it back into numbers and checks them against the plan:

1. **Lens calibration** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>L</kbd>): 10 to 20 views of a hand-held checkerboard give each unit its own fisheye intrinsics. No printed board? **Show the board on a screen…** draws a ChArUco board on a monitor. A 360 stitcher that already aligned the cameras gives its lenses through **Calibrate ▸ Import lenses from a 360 stitcher…**. The **Calibration coach** on the Live rig page shows where to hold the board next.
1. **Camera labels** (**Export ▸ Camera labels…**): every STURDeCAM31 reports the same serial, so print a label per camera and enter its unit id when you calibrate it.
1. **Installation check** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>I</kbd>): one image per camera of the boards on the floor gives each camera's pose, compared with the plan within ±10 mm and ±1° by default.
1. **Lidar–camera calibration**: a board held at several poses that both sensors see gives the lidar's pose relative to a camera.
1. **Live rig**: every stream's frame rate, drops, exposure, sharpness and sync, before and during a drive.
1. **As-built check**: a short drive shows whether each real camera sees what the simulation says it sees, with pose corrections and the coverage as built.
1. **Drive-log check**: a whole recorded drive (ROS 2 bag or nuScenes) against the plan: rates, gaps, timing and the lidar's agreement with each image.
1. **Online self-calibration** follows each camera's rotation relative to the lidar through a drive and finds knocks and flex.
1. **Fleet** tracks the rig on every vehicle built to the design and points out the one that differs.

```bash
vantage rig.vantage --calibrate-lens views_F/ --camera F --board 9x6 --square 60 --serial SN0042 \
        --calib-out F.yaml --save rig.vantage
vantage rig.vantage --install-check captures/ --report install.json --as-built rig-asbuilt.vantage
vantage rig.vantage --drive-log drive.mcap drivecheck/   # exit 3 when a sensor has to be re-mounted
```

<!-- site:section t-handover | 13 · Hand over the data -->
## Tutorial 13 · Hand over the data

**Export ▸ Export** (<kbd>Ctrl</kbd>+<kbd>E</kbd>) previews every file before writing it. Choose the frame (rear axle, front axle, front bumper, ground centre or a custom origin), the units and the angles. The calibration formats are: extrinsics (JSON, YAML, CSV), OpenCV YAML per camera, ROS 2 (URDF and a static TF launch file), ROS `camera_info`, nuScenes `calibrated_sensor`, KITTI and a Kalibr camchain. **Export ▸ Sample dataset** writes a short synthetic drive recorded by exactly this rig, as a nuScenes folder and a ROS 2 bag, so the ingestion pipeline can be tested before the car exists.

```bash
vantage --sample --export out/ --formats extrinsics_json,ros2,nuscenes_calib,opencv_yaml
# out/extrinsics.json  out/vantage_cameras.urdf  out/static_tf.launch.py
# out/nuscenes/calibrated_sensor.json, sensor.json  out/opencv/F.yaml … QR.yaml
vantage --sample --dataset sample_drive/
```

That completes the tutorial. The rest of this page goes through each feature.

<!-- site:toc-group Your own vehicle -->

<!-- site:section own | From a 3D model to a rig -->
## Your own vehicle: from a 3D model to a rig

1. **File ▸ Import ▸ Vehicle model** (<kbd>Ctrl</kbd>+<kbd>I</kbd>), or `vantage car.glb`. It reads glTF/GLB, OBJ, STL, PLY, FBX and, with the optional gmsh package, STEP.
1. The wizard guesses the **units** from the size and asks for the **up and forward axes**. Inside-out meshes are flipped by themselves.
1. Confirm the **wheel centres**, which are found from the wheel parts or picked on the mesh. They set the ground and the origin (the rear-axle centre on the ground, ISO 8855: x forward, y left, z up).
1. Check the **spec** against the datasheet's length, width, height and wheelbase, and confirm which parts are **glass**.
1. Paint **mount zones** with the brush: where cameras may go and where they may not (doors that open, the bonnet's shut line).
1. Drag modules from the **Library** onto the body, or press <kbd>C</kbd> and click. Start with a mirrored pair (<kbd>Alt</kbd>-click), lock what is fixed, and let the analysis guide the rest.

A library vehicle (`vantage --template lincoln_mkz_2017`) gives a body at that vehicle's stated dimensions with a starting layout when there is no model yet. Swap the body later and the rig stays.

> **Conventions to remember.** Metres and degrees. Yaw is positive to the left, and pitch is positive pointing *down*. Pixel density is in px/cm. Exported intrinsics use OpenCV's convention, so the centre of a 1920-wide sensor is cx = 959.5.

<!-- site:toc-group Every feature -->

<!-- site:section f-design | Designing the rig -->
## Every feature: designing the rig

Each entry gives where to find the feature, what it answers and an example. *Reference* links to its full section in the docs.

### Research tools in the 3D view

**Where:** the 3D view; **View ▸ Overlays**; **Heat map**; the toolbar; the **Probe** tool (<kbd>P</kbd>). The view has these tools:

- a bottom-left card of live metrics and a legend of what is on;
- a through-the-lens picture of the camera under the pointer, with the cursor as a crosshair;
- <kbd>Alt</kbd>-drag of seams and guideline markers, with a badge showing the effect;
- the **BEV features** heat map (feature cells per 0.5 m pillar to 50 m: where BEV grids starve);
- the **Stereo σ** heat map (triangulation depth σ of the best camera pair);
- lidar rings coloured by camera pixels per lidar point, and the lidar's timing wedges against each camera;
- footprints warped by a speed and yaw rate typed into the toolbar;
- probes that read every camera.

> **Example.** On the data rig, set **Heat map ▸ BEV features**: at stride 16, 0.8 % of the grid within 10 m is starved, but 78 % within 25 m. Press <kbd>P</kbd> and click 5 m ahead. F's card gives the pedestrian's box in pixels and how far it would move if F drifted 0.2°. Type 15 m/s in the toolbar to see where each camera really samples the ground. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#research-tools)

### Custom hardware

**Where:** **Vehicle ▸ New custom hardware…**, **Camera ▸ New custom camera module…**, the Library panel's **Hardware** list. Add a camera, lens, lidar, radar, GNSS/INS, IMU, compute unit, recorder, switch, time server or converter from its datasheet. The form asks only for what Vantage uses, says which study uses each figure, and checks the figures as you type.

> **Example.** Open the Sprinter template: its eight cameras need more than the default recorder writes. In **New custom hardware…** choose *Recorder*, enter 3000 MB/s and 16 TB, add it, and select it for the rig. The recording study's critical issue clears, and the power budget gains its watts. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#custom-hardware)

### Bridges to the AV research stack

**Where:** **Export ▸ Research**, **Export ▸ AV research stack**, **Export ▸ Stream to Rerun / Foxglove**, **Analysis ▸ Compare rigs…**, **File ▸ New from template ▸ Reference rigs**. Vantage exports:

- per-pixel Plücker rays, occupancy voxel ray density and virtual canonical cameras;
- calibration stress tests and 3DGS / Nerfstudio rigs;
- configs for Autoware, NAVSIM, HUGSIM, MMDetection3D, OpenPCDet and LeRobot;
- the scene to Foxglove or Rerun.

It also scores the domain gap between your rig and nuScenes, KITTI or Tesla's camera suite.

> **Example.** On the data rig, **Analysis ▸ Compare rigs…** against *Reference · Motional (nuTonomy) nuScenes* gives 0.52, a large band, mostly from camera height and depression. A detector trained on nuScenes would see these images from a very different angle. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#research-bridges)

### Vehicle library

**Where:** the Library panel's **Vehicles** list; **File ▸ New from template**; the start window. There are 21 real vehicles with the dimensions their makers state and their sources: the nuScenes Renault ZOE, the KITTI Passat B6 Variant, the Lincoln MKZ, Toyota Prius and Sienna, Chrysler Pacifica Hybrid, Hyundai IONIQ 5, Kia e-Niro, Lexus RX 450h, Tesla Model 3, a Sprinter van, the Tata Nexon.ev, the MG Windsor EV, the MG Comet EV and ZS EV, the Tata Tiago.ev and Punch.ev, the Hyundai Creta Electric and Aura, the Maruti Suzuki Ertiga and a Cascadia tractor with a 53 ft trailer. A new project gets its family's body at the stated length, width, height, wheelbase, overhangs, track and wheel size. The body is shaped, with glass, alloy rims, lamps, black trim and mirror pods. A figure not stated is drawn and named in the design log. **View ▸ Overlays ▸ Range rings** (<kbd>Alt</kbd>+<kbd>R</kbd>) marks 1, 2, 5 and 10 m from the body on the ground. Three vehicles (MKZ, Prius, RX 450h) have freely licensed 3D models that Vantage downloads from their publishers and opens in the import wizard, with the stated figures for the spec check.

> **Example.** Right-click **Toyota Prius** in the Library's Vehicles list and choose **Download its 3D model and import…**. Vantage asks first, downloads the Open Robotics model (CC0, 1.3 MB), and opens the wizard set to centimetres and +Z up, with Toyota's 4.539 × 1.760 × 1.476 m in the spec check. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#vehicle-library)

### Camera library

**Where:** the Library panel; **Camera ▸ Change lens**; **Camera ▸ Edit module…**. There are 36 real modules with 51 lenses: 22 from e-con Systems (STURDeCAM, NileCAM, NeduCAM), and Leopard Imaging, D3 Embedded and Sekonix GMSL cameras, the nuScenes and KITTI cameras with their lenses, Blackfly S and LUCID Triton. Each has the figures from its maker's public pages and the date they were read; a figure the maker does not state is listed as not given. You can add your own modules: rectilinear, equidistant, equisolid, stereographic or measured Kannala–Brandt, imported from JSON, CSV or OpenCV YAML.

> **Example.** To try a narrow lens ahead, select `F` and use **Camera ▸ Change lens** to switch from the STURDeCAM31 H05R2 (128.7° horizontal) to the H03R2 (54.0°). The perception range ahead grows and the ground near the bumper is lost. Undo, or keep it as a variant. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#camera-library)

Both STURDeCAM31 lenses are Boowon's (e-con's release notes name their ISP data after them; no lens part number is published). The camera weighs 45 g with the wide H05R2 and 40 g with the narrow H03R2 (e-con's Module Datasheet Rev 1.4): a lens can carry the camera's weight with it fitted, and brackets and the suspension load use that weight. The H05R2's note gives its drawing's figures (25.0 mm long, front element Ø22.0 mm standing 2.08 mm proud, back focal length 4.03 mm ±5 %, 0.4 mm cover glass) and the thread conflict in e-con's lens datasheet (M12 × 0.4 in its table, M12.0 × P0.5-6g on its drawing). Each camera keeps factory optical-centre data in its EEPROM that the driver does not expose: the principal point is modelled at the centre and must be measured (**Calibrate…**). The maker shows in the lens's tooltip; the notes in **Edit module…**.

**Sensor modes.** A camera can record a crop of its sensor rather than the full frame. The STURDeCAM31 has two modes on the Jetson, 1920 × 1536 and a 1920 × 1080 crop (e-con's device tree: `ISX031_MODE_1920X1080_CROP_30FPS`, same pixel size). Pick it in the Inspector's **Optics ▸ Sensor mode**; the field beside it sets the crop window's first row (the camera decides it and e-con does not say where: a centred window, rows 228–1307, is assumed). Every result follows the mode: the image is 1920 × 1080, the principal point moves with the window, and the field of view and coverage shrink. With the H05R2 the vertical field falls from 99.1° to 70.0° (the lens model), and the Issues list says so for each camera in a crop mode. A unit calibration made at the full frame is mapped into the crop; one made in the crop mode is used as it is; one of any other size is refused, with the reason in the Issues list. Claude reads the mode with `get_camera` and sets it with `edit_project` (`mode_id`, `mode_y0_px`).

### Rig parts

**Where:** **Vehicle ▸ Add rig part**: a roof rack, sensor mast, sensor enclosure or bar, edited in the inspector. Parts block the cameras' view and can carry sensors.

> **Example.** Add a roof rack, then look through `R` (<kbd>Ctrl</kbd>+<kbd>0</kbd>) to see whether its rear bar enters the image. The coverage and blind volume count it at once. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#rig)

### Lidars, radars, GNSS and IMU

**Where:** **Vehicle ▸ Add lidar / Add radar / Add GNSS antenna / Add IMU**; **View ▸ Overlays** draws their fields. Each sensor belongs to the variant, like a camera. The library holds real products only, with their datasheets' figures: Ouster, Hesai, Velodyne (including KITTI's HDL-64E and nuScenes' HDL-32E), RoboSense and Livox lidars; Continental (nuScenes' ARS 408-21) and smartmicro radars; NovAtel and u-blox antennas; OxTS, NovAtel and SBG GNSS/INS units; Xsens and Bosch IMUs.

> **Example.** Add a second radar and move it to a rear corner. **Analysis ▸ Lidar and radar coverage** shows the gap it closes, sector by sector, against the cameras. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#sensors)

### Housings in view

**Where:** the Inspector's **Mount ▸ Housings** row; **Analysis ▸ Housings block cameras** switches the effect off for comparison. Every sensor housing and camera module is a solid in every other camera's view.

> **Example.** On the data rig, `RD1` hides 10.7 % of `F`'s image and `RD4` and `RD5` 0.1 % of `QL`'s and `QR`'s. With housings the rig is blind on 0.178 m², and without them on 0.005 m². Lowering `RD1` from 0.50 m to 0.40 m brings the blind ground down to 0.030 m², and to 0.023 m² at 0.35 m. Moving it 30 cm to the left of `F` instead gets back to 0.005 m².

```bash
vantage rig.vantage --housings housings.json   # exit 2 when a camera sits inside a housing
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#housings)

### Heatmaps and overlays

**Where:** **View ▸ Overlays**. The heatmap colours the ground by best camera, density, redundancy or objects. Other overlays draw frustums, sensor fields, the harness, critical targets, wipers, parking guidelines and the clock tree. **View ▸ Render image** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>R</kbd>) saves a picture of the view.

> **Example.** Pick the Density heatmap: ground below the project's minimum is grey and hatched, with lines at the minimum and the target, so a low-density patch shows at a glance. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#overlays)

### Issues and rules

**Where:** the Issues tab. Blind ground, cable lengths, GMSL port conflicts and link budget, forbidden zones, density below the minimum, objects vanishing at seams, housings in view, misplaced sensors, the recording and power budgets, the GNSS sky, and more. Click one to select what it is about. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#issues)

### Variants and compare

**Where:** the **Layout** menu; **Layout ▸ Compare variants…**. Duplicate before a big change, and compare when you want the case for one layout over another. `--variant` picks one in batch mode, by name or 1-based number. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#variants)

The Compare page has two tabs. **All variants** shows three coverage maps, the density difference of the first two and a table with one row per variant. **Side by side** takes two variants, A and B:

- their coverage maps at one scale, and a **difference map** of the region of interest: ground only B sees (gained), ground only A sees (lost), ground both see where B's best camera has over 10 % more pixels per centimetre (denser) or over 10 % fewer (sparser), ground that is the same, and ground blind in both, each with its area;
- a **metrics** table: blind ground, covered, seen by two or more cameras, minimum density, the share at or above the minimum and the target density, in focus, and the worst single-camera error, each for A and for B, with B − A and which variant is better;
- the **camera poses**, B against A, matched by camera tag: the distance moved, the change in x, y and z in millimetres and in yaw, pitch and roll in degrees, a changed lens, and the cameras only one variant has;
- the **studies** that hold a current result for both variants, with each one's summary. A study's result is kept per variant once it has run with that variant active.

Nothing is computed for this tab that the Compare page does not already work out. **Swap** exchanges A and B. In the sample, the 4-camera variant against the 6-camera one loses 0.07 m² of seen ground and sees 9.47 m² less densely; six of the eight metrics favour the 6-camera variant.

<!-- site:section f-studies | Studies -->
## Every feature: studies

Each study is a page in the **Analysis** menu with an Export button and a batch option. The batch option writes the same JSON with a provenance block (see [Reproducing a result](#f-auto)). The five newest studies (Effective resolution, Motion and shutter, Lidar scan patterns, Traffic occlusion, Compute and links) have pages too, and the Extent occlusion setting is a switch on the Perception range, Risk-weighted coverage and Lidar and radar coverage pages.

<!-- site:section studies-dashboard -->
### Studies dashboard

**Where:** **Window ▸ Studies…**, **Analysis ▸ Studies…**, **Studies** in the status bar, <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>D</kbd>. One row per study:

| Column | What it says |
|---|---|
| State | **Never run**, **Current** (the result is of the design as it is now), **Out of date** (the design has changed since), **Queued**, **Running** or **Failed** |
| Summary | One line of the result it has; **Needs you:** and the reason when it has none and cannot start from here; the error's first line when it failed (the tooltip has all of it) |
| Last run | How long the last run took |
| Open, Run, Cancel | Open goes to the study's page. Run starts it; Cancel takes it out of the queue or stops it |

- The page reads what the app already holds; it computes nothing and opening it starts nothing. A study whose page has not been opened in this session shows **Never run** unless its result is still in memory from the Issues list or a batch of runs.
- **Run out of date** and **Run all** queue the studies that can run unattended. Two run at a time, so the computer stays usable; the rest wait as **Queued** and are in the [job centre](#jobs) too. Studies that read the coverage analysis wait for it to be current.
- **Needs you** covers a CARLA server, a recorded drive, PyTorch and the GPU, a detector download, a study that runs your own commands or writes into a folder you choose, and an input the design lacks (a lidar for the lidar studies, written requirements for the scorecard). The reason says which. Open the page to run it yourself.
- **To run**, **Needs you** and **Current** above the table filter the list. The **Studies** button in the status bar shows how many of the results held are out of date.

<!-- site:section jobs -->
### Jobs

**Where:** **Jobs** in the status bar, a click on the running job's text beside it, **Window ▸ Jobs**, <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>J</kbd>. The panel lists the running jobs, the queued ones and the last fifteen that ended: progress, the time it has taken, the page that started it (click it to go there), **Cancel** for one job and **Cancel all**. A failed job keeps its error; **Copy** puts the whole message on the clipboard. A job dropped because another project was opened says so. Work that a page still starts by itself (the coverage analysis, the blind volume, the perception range) is listed as running without a progress bar. The panel does not block the window; close it with its ✕ or the same shortcut.

### Tolerance study, optimiser and gradient refinement

**Where:** **Analysis ▸ Tolerance study…**; **Layout ▸ Optimise placement…**. **Answers:** how much a mounting error costs, which mount matters most, and the best poses under tolerance. **Stop** on the Optimise page stops that search only; other studies that are running go on. A gradient refinement belongs to the project it was started on: opening another project cancels it.

> **Example.** Set ±1° and ±5 mm, run it and pin the worst case to preview it. If one quarter camera's pitch dominates the tornado, give that mount a pin or a stiffer bracket. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#tolerance)

### Load cases and suspension

**Where:** **Analysis ▸ Load cases…** and its Suspension tab. **Answers:** how far each corner drops with the crew, the rig and the luggage, and so how far every camera moves relative to the road between the calibration load and each case.

```bash
vantage rig.vantage --suspension-data corners.csv --suspension cases.json   # exit 2 when a wheel lifts or the GVM is exceeded
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#loadcases)

### Road and body motion

**Where:** **Analysis ▸ Road and body motion…**. Add a ramp, crest, garage ramp, speed bump, kerb or crowned road. **Answers:** the coverage on that road, when a bump or kerb is first resolved, the clearance driving over it, and each camera's horizon shift under braking, squat and cornering roll.

> **Example.** Add a 10 cm speed bump 8 m ahead and read the distance at which `F` first resolves it and whether the bumper clears it. `--terrain road.json` exits 2 when the body would touch the road. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#terrain)

### Thermal and vibration drift

**Where:** **Analysis ▸ Thermal and vibration drift…**. **Answers:** how far the midday sun bends the rig hour by hour (in pixels for camera–lidar and stereo pairs), each mount's first mode, and the blur on a rough road, a speed bump and an expansion joint.

```bash
vantage rig.vantage --thermo-vib drift/   # exit 2 when a mount resonates in the body or wheel-hop band
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#thermo-vib)

### 3D blind volume

**Where:** **Analysis ▸ Blind volume**. **Answers:** the space up to 2 m that no camera sees, where a 0.5 m pole, a 0.9 m child or a 1.8 m adult can stand unseen, and how far from the body, per direction.

> **Example.** On the data rig a 0.5 m pole is undetected on 0.013 m², all within 5 cm of the body, and a 0.9 m child nowhere in the ROI. Drag the height slider to see where the blind space starts. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#volume)

### Effective resolution


**Where:** **Analysis ▸ Effective resolution…** (after Perception range). The page runs by itself: a map of the region of interest (pick what it shows: the density facing the camera, along the ground, on an upright surface, with the MTF counted, or what limits each cell against the minimum), each camera at its worst cell on the edge of the region, the MTF chart of the camera you pick, and that camera's inputs, each marked datasheet or assumed. Its settings: the height of the point on the upright surface, a motion smear in pixels, defocus on or off, MTF50 or MTF10. Also `--effective-resolution resolution.json` (`--resolution-motion-px`, `--resolution-height`), the export **Effective resolution** and the assistant's `get_effective_resolution`. **Answers:** what the pixels really resolve. The Coverage panel's density is for a small target that faces the camera. This study adds the density along and across the ground (far from the car the road is seen at a few degrees, so a pixel covers much more ground lengthwise than sideways), the density on an upright surface at a set height (0.5 m unless you set it), and what is left once the lens's diffraction, the pixel's size and defocus are counted: the system MTF50 and MTF10 against the sensor's Nyquist frequency. No figure of the coverage analysis changes. Each input is marked as from the data sheet or assumed (the aperture is f/2.0 where the lens states none, and the focus distance is derived from the lens's stated focus range).

> **Example.** `--effective-resolution -` on the sample: 100 % of the ROI reaches 3 px/cm on a target facing the camera, 45 % along the ground, 97 % on a vertical surface 0.5 m up, and 92 % once the lens and pixel MTF are counted. Exit code 3 says that part of the ROI passes facing the camera but not along the ground. [Reference](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/effective-resolution.md)

### Perception range

**Where:** **Analysis ▸ Perception range**. **Answers:** how far out each object class (car, pedestrian, cyclist, sign, or your own) is resolved with enough pixels for your detector, per direction, against the range each sector requires, and the stereo pairs.

> **Example.** On the data rig the front sector asks for 80 m, but cars are resolved to 70.1 m. Try the narrow lens on `F` or a second, narrow forward camera, and watch the front sector's shortfall. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#perception)

### Extent occlusion


**Where:** the **By extent** switch on the Perception range page (beside it the share of an object a detector needs, 50 % and marked assumed until you enter your detector's), on the Risk-weighted coverage page (**Judging**) and on the Lidar and radar coverage page (**Cameras: by extent**, for the camera–lidar fusion figures); off by default, and a result made with it on says so in its status line. In the project file it is `extent_occlusion` (`analysis.perception`, `analysis.risk_coverage`, `analysis.sensor_coverage`); `--extent-occlusion both.json` works the perception range out both ways, side by side, without changing the project; the assistant's `get_object_visibility` says what each camera gets of one object at one place. **Answers:** how much of an object a camera sees past the bonnet, a mirror or a rig bar. By default an object is hidden when the ray to its centre is. With the setting on, a grid of points over the object is tested: it counts as seen when at least half of it shows (an assumed share: set your detector's), and its pixel height is the visible part's.

> **Example.** `--extent-occlusion -` on the sample: the same ranges and sector verdicts both ways; 4 car cells and 26 traffic-sign cells next to the body change. On the Tesla HW3 reference rig the pedestrians' median range moves from 56.55 to 56.49 m. Exit code 3 says that a sector check passes one way and not the other. [Reference](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/extent-occlusion.md)

### Traffic occlusion


**Where:** **Analysis ▸ Traffic occlusion…** (after Critical targets). Tick the scenes to run, add your own neighbours in the table (class, position, heading; the size comes with the class), pick a scene to see its map (what is still seen, hidden behind a neighbour or under one, with the neighbours drawn as boxes), the range per class against the empty road and what each camera and lidar keeps. **3D view** draws the scene's neighbours in the main 3D view as well (View ▸ Overlays ▸ Traffic neighbours). A run takes a few seconds; it runs by itself after an edit while the page shows. Also `--traffic-occlusion traffic/` (`--traffic-scenes`, `--traffic-speed`); the export **Traffic occlusion** (not in the default set: tick it, or name `traffic_occlusion` in `--formats`); the assistant's `get_traffic_occlusion`. **Answers:** what the rig still sees with other vehicles around it. Five fixed scenes (a car ahead at a two-second gap, a truck alongside, a bus crossing at a junction, parked cars along the kerb, stop-and-go) and your own neighbours stand around the car as boxes; per scene you get the ground and the range per class that remain against the empty road, per camera and lidar. Fixed scenes, not a traffic simulation; lane width and gaps are assumed settings.

> **Example.** On the sample the truck alongside leaves the left quarter camera `QL` 2 % of its ground and fails 12 of the 28 sector checks that pass on the empty road. On the data rig the roof lidar, 1.57 m up, keeps 91 % of its ground beside the same truck. A folder gets the JSON, two CSVs and a map per scene; exit code 3 says that a scene gives a finding. [Reference](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/traffic-occlusion.md)

### Weather and night

**Where:** **Analysis ▸ Weather and night…**. The conditions are clear, overcast, night (unlit or lit), light or heavy rain, fog and snow, each with figures you can edit. **Traffic** (right or left; on the Perception range page's weather section) says which side the traffic keeps to: the low beam's cut-off rises on the kerb side, the Thermal cameras at night page puts its pedestrian on that kerb and the wipers' default drive side follows it (left-hand traffic: right-hand drive). **Answers:** the range per object, camera, lidar and radar against clear weather. Picking a condition works the perception range out for it at once. While one condition stays picked, a study that takes more than a couple of seconds waits for **Run** after an edit, and its status line says that what it shows is stale.

```bash
vantage rig.vantage --weather weather.json                          # every condition compared
vantage rig.vantage --perception-range fog.json --condition fog     # one condition
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#weather)

### Critical targets and mounting envelopes

**Where:** **Analysis ▸ Critical targets**. Place what the rig must resolve where it matters, such as a 0.9 m child 2 m ahead of the bumper, a traffic light, a kerb by the front wheel or a lane marking on a curve. **Answers:** which cameras resolve each target, and each camera's *mounting envelope*: where it can sit and still resolve them all.

```bash
vantage rig.vantage --critical-targets critical/   # exit 2 when no camera resolves a target
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#critical)

### Lidar and radar coverage

**Where:** **Analysis ▸ Lidar and radar coverage**. **Answers:** the share of lidar points lost to the vehicle, the ground blind zone, the points on a car 25, 50 and 100 m ahead, the detection range per object and sector against the cameras', and the camera–lidar overlap.

> **Example.** On the data rig 34 % of `L1`'s points hit the vehicle. Raise `L1` 20 cm on a mast (**Vehicle ▸ Add rig part ▸ Sensor mast**) and see what that does to the figure and to the ground blind zone. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#sensor-coverage)

### Lidar scan patterns


**Where:** **Analysis ▸ Lidar scan patterns…** (after Lidar and radar coverage). Per lidar: its points in azimuth and elevation in one frame and over the integration time, the points on the target against the integration time at each range, the vertical gap and the field covered after N frames. **Try as** evaluates every lidar as a generic pattern or another lidar model without changing the project. Under **Pattern of the lidar's model**, put a description on the model (a generic one's, or your own figures as JSON, checked as Claude's `edit_project` checks it) with **Attach to the model**, or take it off with **Clear**: one undo step each; a built-in library model gets a copy, which the lidar then uses. A variant without a lidar says so, with one click to a variant that has one. Also `--lidar-patterns patterns.json` (`--lidar-patterns-as MODEL_ID`); the export **Lidar scan patterns**; the assistant's `get_lidar_scan_patterns`. **Answers:** where each lidar's points really go: its scan pattern (rings with a non-uniform channel table and staggered columns, a two-prism rosette, a raster), the points on a pedestrian-sized target against range and integration time, the vertical gap between scan lines, and the share of the field covered after 1 to 10 frames. A lidar without a pattern description scans even rings, as before. Four generic patterns (not products: every figure assumed) can be tried on a project's lidars without changing it.

> **Example.** `--lidar-patterns - --lidar-patterns-as generic_rosette70` on the data rig: the rosette covers 7 % of its field in one frame and 55 % after ten, where the OS1-128's rings cover the same 34 % every frame. Exit code 3 says that a lidar puts fewer than 8 points on the target at 25 m in one frame. [Reference](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/lidar-scan-patterns.md)

### Sync and timing

**Where:** **Analysis ▸ Sync and timing**. **Answers:** when each camera should fire so that it sees the scene as the spinning lidar sweeps past, the trigger lines, motion blur and the rolling-shutter skew. A stereo pair or a trigger line split over two deserializers is flagged with the port moves that fix it; the deserializers and their ports are the compute platform's (A and B of four ports on the default carrier, A to D on the 16-camera one).

> **Example.** The data rig's worst camera is 12.41 ms off the sweep (17.2 cm at 50 km/h). The suggested trigger lines bring that to 0.94 ms. `--sync-plan sync.json`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#timing)

### Motion and shutter


**Where:** **Analysis ▸ Motion and shutter…** (after Effective resolution). First, per camera, the longest exposure at your speed and the top speed at your exposure (the tightest camera in two large figures); then the findings; beside them the blur map, the motion-limited density on the ground and on a crossing target, and the camera's rolling-shutter figures and inputs. Until you set or confirm the speed and the exposure, the page says which inputs are defaults nobody chose (50 km/h and the Sync and timing page's 2 ms), shows the figures without raising findings, and offers **Use 50 km/h and 2 ms**; typing a value into either field makes it yours. The readout time stays marked assumed until you enter your sensor's. Also `--motion motion.json` (`--motion-speed`, `--motion-yaw-rate`, `--motion-exposure`, `--motion-readout`); the export **Motion and shutter**; the assistant's `get_motion_and_shutter`. **Answers:** how many pixels the image smears by during the exposure at a speed and yaw rate, what pixel density that leaves, the longest exposure and the top speed at which each camera still meets the minimum density, and for a rolling shutter when each row is read, how far an upright object is sheared and how far an uncompensated lidar point lands off. The shutter type is the module's; the readout time is an assumed setting until you enter your sensor's.

> **Example.** `--motion - --motion-speed 10 --motion-exposure 0.5` on the sample: 88 % of the ROI still reaches 3 px/cm (92 % standing still), and the tightest camera keeps its ground up to 0.62 ms or 12 km/h. At the defaults (50 km/h and a 2 ms exposure) none of the ROI does, so set the speed and the exposure you drive with. Exit code 3 says that ground which reaches the minimum density standing still loses it at the set speed. [Reference](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/motion-and-shutter.md)

### Clock tree and time sync

**Where:** **Analysis ▸ Clock tree and time sync**. It draws the GNSS PPS, the grandmaster, gPTP and the deserializers' FSYNC, and lets you put faults on a timeline, such as a PPS dropout or a lost grandmaster. **Answers:** every sensor's timestamp error, and how far it moves lidar points in each image. The tree shows the compute platform's deserializers, each with the cameras on its ports.

```bash
vantage rig.vantage --clock-tree clock/   # exit 3 when lidar points land beyond the limit
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#clock-tree)

### Recording budget

**Where:** **Analysis ▸ Recording budget**. **Answers:** each sensor's data rate (raw, JPEG or H.265), the links, the write speed and the hours per disk set.

> **Example.** The data rig needs 96 % of its disks' sustained write and 4 disk sets per 8 h shift. Switching the cameras to H.265 in the page shows how many sets that saves. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#recording)

### Power budget

**Where:** **Analysis ▸ Power budget**. **Answers:** the steady and peak draw, the DC-DC converter's load, the fuses and power cables, the alternator margin and how long the rig runs with the engine off.

> **Example.** The data rig draws 166.5 W steady and 212.7 W peak, and the 600 W converter runs at 28 %. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#power)

### Compute and links


**Where:** **Analysis ▸ Compute and links…** (after Power budget), or **Choose the platform…** in the **Compute** inspector. Pick each compute unit's platform, add or remove a unit (each one undo step; a camera keeps its physical port, and one on a port the new platform lacks loses it, which the status bar says), and see per unit and deserializer the cameras, the busiest link's load, the CSI-2 load and the free ports, per unit Ethernet, the disks and the power, and the platform's figures, each with its source or why it is assumed. **Try a platform** shows what another platform would give without changing the project, with **Use it**. Also `--compute-links links.json` (`--compute-platform`), the export **Compute and links**, the assistant's `get_compute_links`, and Claude's `edit_project`. **Answers:** what the cameras, lidars and radars plug into: per compute unit and deserializer the cameras on its ports, each link's load against its rate, the CSI-2 load, the free ports, the Ethernet load and the disks' write load. The compute is a **platform** from a small library (the default is the Jetson AGX Orin with 2 × 4-port GMSL2; also a 16-camera Orin carrier, GMSL3 and FPD-Link III carriers, the DRIVE AGX Orin kit, an x86 PC with a frame-grabber card) or one you define, and a project can hold several units (two recorders); a camera's port then counts through the units. The camera limit, the port checks, the power budget's compute power and the recording budget's write rate follow the platform. Every library figure is marked as from a data sheet or assumed.

> **Example.** `--compute-links - --compute-platform drive_agx_orin_devkit` shows the data rig on a 16-port DRIVE AGX Orin without changing the project: its six cameras take 6 of the 16 ports, each link runs at 26 % of 6 Gbit/s, and the disks write at 96 % of their 1,500 MB/s, above the 80 % margin. Exit code 3 says that a link, a CSI-2 output, an Ethernet port or the disks are over capacity, or that a port is wrong. [Reference](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/compute-platforms.md)

### Cable harness

**Where:** **Analysis ▸ Cable harness**; **View ▸ Overlays** draws the routes. **Answers:** each cable's routed length against its link's limit, the GNSS cable loss and the power-pair drop. `--harness harness.json`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#harness)

### GNSS and IMU

**Where:** **Analysis ▸ GNSS and IMU**. **Answers:** the sky each antenna sees (and what blocks the rest), the heading baseline, the INS lever arms and the pose error budget. `--gnss gnss.json`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#gnss)

### Sun glare and dirt

**Where:** **Analysis ▸ Sun glare and dirt**. Set the location, the dates and the daily driving window. **Answers:** which cameras have the sun in the image, when and on which headings, and how exposed each lens is to dirt, spray and rain.

> **Example.** Keep the default location (Munich), choose a winter campaign from 08:00 to 17:00 and the Europe/Berlin time zone. The low sun shows which heading blinds `R` in the afternoon. `--exposure sun.json`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#exposure)

### Exposure metering and HDR seams

**Where:** **Analysis ▸ Exposure metering and HDR seams**. **Answers:** what each camera's auto-exposure should meter (ground only: no body, sky or dark image circle), as PNG masks and weighted AE rectangles for the ISP, and the exposure step across each seam at low sun, a tunnel exit and night.

```bash
vantage rig.vantage --isp isp/   # exit 2 when a seam keeps a critical step after balancing
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#isp)

### Materials, glass and wipers

**Where:** **Analysis ▸ Materials, glass and wipers**. **Answers:** what each radar looks through (two-way loss, derated range, multipath risk), which cameras are behind glass and whether the wipers clear their view. The wipers' drive side (LHD or RHD) is the one you choose; until you do it follows the project's traffic side (left-hand traffic: right-hand drive), and with no traffic side set it is left-hand drive, marked assumed. `--materials materials.json` exits 2 when a radar looks into metal over half its field. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#materials)

### Mount brackets

**Where:** **Analysis ▸ Mount brackets**. **Answers:** a printable bracket per camera that sets its exact pose on the surface under it, and how much of the image the bracket blocks. `--brackets out/`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#brackets)

### Requirements scorecard

**Where:** **Analysis ▸ Requirements scorecard**. **Answers:** does this rig meet what the programme wrote down, and by what margin? It exports a design-review PDF. `--check review/` exits 5 when a must requirement fails. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#requirements)

### Experiments

**Where:** **Analysis ▸ Experiments**. Pick factors (a camera's pose or lens, a sensor's model, the ROI, a load case, the weather) and responses (any scorecard metric). **Answers:** what drives each figure (sensitivity), and the spread of a figure when the factors are uncertain. The estimate and the run are listed with the other jobs in the status bar and can be cancelled there; the number of workers changes how long a run takes, not its figures.

> **Example.** Vary `F`'s pitch from 25° to 45° in 5° steps against both STURDeCAM31 lenses, with the blind area and the pedestrian range ahead as responses. Export the spec and run it headless; an interrupted run resumes:

```bash
vantage rig.vantage --experiment spec.json exp/
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#experiments)

### Risk-weighted coverage

**Where:** **Analysis ▸ Risk-weighted coverage**. Choose the weighting (crash frequency, cost, fatal crashes, functional years lost, or the Euro NCAP scenarios equally). **Answers:** of where pedestrians, cyclists, vehicles and motorcyclists are in the seconds before a crash, how much do the cameras cover, and where is the gap? The sample's data rig covers 99 % of the ground but 88 % of the pedestrian exposure. Add the proposed row to the scorecard to keep it there.

```bash
vantage rig.vantage --risk-coverage risk.json --risk-min pedestrian=85   # exit 3 below 85 %
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#risk-coverage)

### Design agent

**Where:** **Analysis ▸ Design agent**. Type the brief or add the programme's documents, press **Read requirements**, untick what you do not want, enter your prices, press **Run**. **Answers:** three to seven complete rigs that trade cost, power, margin and detection, each checked, explained sensor by sensor and critiqued. Pick one and **Create variant**: a new variant in one undo step, with the reasons in the design log. The **Cameras ≤** field goes up to the camera ports of the project's compute platform (8 on the default one) and follows a change of platform. The options stay until you run again; when the requirements, the prices, the search settings or the design change after a run they are marked (**For … before the last change: run again**), and an undo back removes the mark.

```bash
vantage rig.vantage --read-requirements rows.json odd.pdf --design design/ --save rig.vantage
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#designer)

### Learned detection model

**Where:** **Analysis ▸ Learned detection model**. Collect perception records (Rig perception, Foundation models and Robust perception write them), press **Train** and read the calibration table before trusting a prediction. **Answers:** the predicted recall per class and region of every variant with its interval, and which variants are worth simulating next. Set its weight on the Optimise page to let the search use it.

```bash
vantage rig.vantage --perf-model model/ --perf-save
vantage rig.vantage --suggest-simulations 4
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#perf-model)

<!-- site:section f-surround | Surround view -->
## Every feature: surround view

### Bird's-eye view, seams and remap tables

**Where:** **Camera views** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>). Drag a seam's handle to move it, or use **Stitch seams ▸ Suggest seams**. Exposure balancing and multi-band blending are available. The **Bird's-eye remap tables** export gives each camera float32 sensor coordinates per output pixel, blend weights and a body mask. The **Reference stitcher** export adds a C++ and Python stitcher under the Apache 2.0 licence, for production use. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#birdseye)

### 3D surround-view bowl

**Where:** **Camera views ▸ bowl**. It shows what an in-car display shows: the images on a bowl around the car, whose floor, wall height and reach are saved with the project. It exports as a textured OBJ with per-vertex remap tables. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#bowl)

### Parking guidelines

**Where:** **Camera ▸ Parking guidelines…**, or **View ▸ Overlays ▸ Parking guidelines** (<kbd>Alt</kbd>+<kbd>G</kbd>). It draws static width lines, distance markers and the trajectory at the steering angle, from the vehicle's own wheelbase and track. They export as tables in each camera's pixels. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#guidelines)

![The 3D surround-view bowl with the car in the middle](https://sherin-sef-ai.github.io/Vantage/media/bowl.jpg)

*The bowl, as an in-car display would show it.*

### 360 video stitch

**Where:** **Analysis ▸ 360 video stitch…** (after Motion and shutter). For a rig that records a 360 video: wide cameras round the car stitched into an equirectangular panorama (azimuth across, elevation up and down). The page runs by itself: a panorama map of how many cameras see each direction (red none, amber one, green two or more, darker where the body, a rig part or a housing hides it) or of the best camera's pixels per degree against the panorama's, a table of the cameras and one of the seams. Its settings: which cameras are stitched (by default the cameras of one lens whose axes spread round the car, so the narrow cameras and a 360 camera on a mast stay out), the panorama's width (5760 px is 16 px per degree) and centre (the cameras' centroid unless you set it), where the stitcher sets its seams (far, or a distance) and a nearer distance to compare, the distances of the seam table, the standing object (1.7 m by 0.5 m, a person), whether the car blocks, the off-axis angles of the sampling and the sky limit you need. Also `--stitch360 stitch.json` (`--stitch360-width`, `--stitch360-cameras`, `--stitch360-stitch-m`), the export **360 video stitch** and the assistant's `get_stitch360`. **Answers:** per camera the half field of view across, up and down and to the corner (from the lens model, or the camera's own calibration when it has one) and the px/deg along and across a line through the image centre at chosen angles off the axis, with where it falls under the panorama's; round the horizon which cameras see each azimuth, the overlap at each seam, the degrees seen by two, and any gap (an Issue); per azimuth the top and bottom of what any camera sees, the lowest sky limit and the highest road limit; the share of the sphere seen by one and by two cameras, free and with the car blocking; per seam the baseline across the line of sight, the error at the join in panorama pixels at each distance, where it drops under a pixel, whether a near point falls into the gap (lost) or into both images (doubled), and from how far one camera sees a standing person at the seam whole.

> **Example.** Four STURDeCAM31 cameras with the H05R2 lens on a roof frame at 1.58 m (front, left, rear, right): half field of view 64.46° across, 49.57° up and down, 85.07° to the corner; 15.24 px/deg on the axis, so a 5760 px panorama (16 px/deg) is a little wider than the cameras resolve (about 5590 px matches). The horizon has no gap and 155.8° of it is seen by two cameras; the sky limit drops to +36.1° beside the car and the road limit rises to −44.7° behind it; 77.9 % of the sphere is seen (39.8 % by two), 71.2 % (27.2 %) with the body, a mast and the housings. A seam's join is 158 to 169 px out at 5 m and under a pixel only beyond about 790 to 850 m with the seams set far. [Reference](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/stitch360.md)

### Live stitched views: 360 panorama and 3D bowl views

**What:** remap tables that stitch the cameras live, on the car, into a **360 panorama** (equirectangular: forward in
the middle, the car's left to the left, the sky at the top) or into a **3D bowl view** (the bowl the images are
projected onto, seen by a virtual camera, as an in-car screen shows it), besides the bird's-eye view. Each view is a
table like the bird's-eye one: per output pixel and camera, where to sample and a weight. The panorama takes its
cameras, centre and seams from the **360 video stitch** study, so its seams are the study's. With a vehicle body it is
projected onto the bowl (the floor round the car, then the wall; the sphere at the study's seam distance above the
rim), so the ground near the car joins across the seams; `surface: sphere` uses the study's seam distance
everywhere. Where the body hides a direction from every camera, a roof rig's panorama shows the roof as the best camera sees it;
a body-mounted rig's centre is inside the car, so that region (the car's flanks, the floor under it) is painted dark
grey instead. A bowl view's virtual camera
orbits the body centre: `top` looks straight down, `front`, `rear`, `left` and `right` sit on that side, and the four
corners (`front_left` …) look down at 35°; a custom pose and field of view are allowed, pinhole or fisheye. The car (the vehicle mesh with its rig parts, in the parts' colours with dark glass, smoothly
shaded) is drawn over the body so the view has no hole. **Settings:** the views are saved with the project
(`analysis.stitch_views`; by default a 3840-wide panorama, the top view and the four corners). **Export:**
**360 panorama remap tables** and **3D bowl view remap tables** write one folder per view (`<view>.json`, `.npz`,
`.txt`, per camera `<tag>_map.bin` and `<tag>_weight.bin`, `body_mask.bin`, a bowl view's `car.png`) with the
stitchers in `stitcher/`: `view_stitch.py` (Python and OpenCV: still frames, V4L2, GStreamer or RTSP sources, several
views from one capture, exposure balancing, a video per view) and `bev_stitch.cpp --tables` (C++). Large: a 3840-wide
panorama of four cameras is about 300 MB of tables. **Command line:** `--stitch-frames DIR --view pano|bowl:PRESET|bev
--out FILE` stitches still frames into a view. The assistant's tool `stitch_views` builds a view and stitches the
synthetic parking scene into it (coverage, seams, body and empty pixels, times). [Method](stitch360.md#stitching-the-panorama-live)

**In the window** (`ui/stitchview.py`): **Analysis ▸ 360 video stitch ▸ Stitched preview** stitches camera images into
one view at a time: the 360 panorama, a bowl view (top, front, rear, left, right, the four corners) or the bird's-eye
view, from the synthetic parking scene, the installation check's captures or the project's live streams. Its controls:
the panorama's width and **Projection** (*Bowl*: the floor and wall round the car, so the ground near it lines up;
*Sphere*: the 360 study's seam distance, shown beside it), the bowl view's field of view, **Balance exposure**, **Look
around** (drag to turn a pinhole view cut from the panorama, wheel to zoom; off: the flat panorama with its seams
marked), **Fit** or **1:1** with wheel zoom and drag to pan. A line under the image gives what the tables cover, show
as the body and leave empty, the seams (camera pairs and azimuths), the build time and the stitch time (and the frame
rate when live). The window builds a panorama at most 1920 px wide and a bowl view at most 1280 px; the tables are
built as a job (in the job list, with Cancel), again when the design or a calibration changes, and a result for a
design that changed meanwhile is dropped. Every choice is one undo step saved with the project
(`analysis.stitch_views`); a view whose settings you change is among the views **File ▸ Export** writes. **Save
image…** writes the stitched view as PNG; **Export tables…** writes the view shown, at its saved size, with the
reference stitchers. **Calibrate ▸ Live rig ▸ Stitched** shows the same view from the frames the page receives (their
640 px previews), at most 10 a second and fewer when a stitch takes longer; a stream that drops or stalls is greyed in
the view and named under it. The 3D bowl (**Camera views**) shares the bowl shape, the images and the viewpoints with
the bowl views, and takes **Live streams** as a source too.

**On the phone:** the calibration coach's **Results** pane has a **Stitched** card when at least two cameras have a
live stream: the panorama, the top and corner bowl views or the bird's-eye view, stitched on the Jetson at most 5
times a second, to check the seams beside the car after applying a calibration. [Coach](auto-calibration.md#from-a-phone-the-calibration-coach)

### 360 camera mast

**Where:** **Analysis ▸ 360 camera mast…** (after 360 video stitch). For a consumer 360 camera on a mast above the rig. The camera is a proxy (the library's **Consumer 360 camera (proxy)**: two back-to-back equidistant fisheyes with a 200° field at 16 px/deg, 0.03 m apart, a 46 × 120 × 24 mm body and 0.18 kg, every figure assumed and editable). Set where the mast goes (its axis x, y, the mount surface z, the lens height h above it, lens A's heading, the lens separation, the tube's diameter, how far the body reaches above the lenses) and press **Place on the car**: one undo step adds the two lenses as cameras `360A` and `360B` (no port, no sync line) and the mast and the camera body as rig parts that block like the body; **Move** moves them together, **Take off** removes them, and no other camera changes. **Run** studies each height in the list (default 0.3, 0.5, 0.8 m, with the current and the recommended one added; a few seconds). Its other settings: the clearance limit (2.10 m, a basement car park) and the margin kept under it, whether clearance matters, the least bending mode (30 Hz, assumed), the tube's wall, modulus and density (6061-T6), the camera's mass, the GNSS mask, and for the printable parts the rig frame member's size and direction, the parts' wall and the clamp bolts. Also `--mast360 mast.json` (`--mast360-heights`, `--mast360-clearance`, `--mast360-at`), the export **360 camera mast** and the assistant's `get_mast360`. **Answers:** per height the camera's top against the clearance limit; per direction about the mast the lowest elevation the two lenses see before the body (or a rig part or a housing) blocks it, where that ray meets the ground and what blocks it; the ground neither lens sees within 6 m (a map per height, side by side); which rig cameras see the mast or the camera body and how much of their image it takes (narrow cameras too); the mast's first bending mode and its sway under 1 g; for a GNSS antenna its distance and the sky the mast blocks; and the recommended height with its reasons. **Export** writes the JSON, the per-direction limits as CSV, the maps as PNG and the printable parts as STL: a top adapter that keys the camera to lens A's heading on its 1/4"-20 bolt and, once you give the frame member's size (Vantage does not know the rig frame's tube), a split clamp for the mast's base.

> **Example.** Four wide cameras on a roof frame at 1.58 m on the Tigor body, the mast over the rig centre (1.00, 0.00): at h 0.47 m the top is at 2.075 m, under a 2.10 m limit with 25 mm to spare, the view reaches −31.0° ahead (3.41 m from the mast; the bonnet's front edge stops it) and −46.6° to the side (1.94 m), 25.0 m² of ground is hidden within 6 m, the mast's first mode is 67 Hz, and no rig camera sees the mast. At 0.8 m only 18.5 m² is hidden but the top is at 2.405 m and the mode drops to 24 Hz. [Method](mast360.md)

<!-- site:section f-calib | Calibration and checks -->
## Every feature: calibration and checks

Each camera source can be a file, a live stream (a V4L2 device such as `/dev/video0`, a GStreamer pipeline, an RTSP or HTTP URL) or a synthetic capture to try a page without hardware. Sources are saved with the project.

### Unit lens calibration

**Where:** **Calibrate ▸ Lens calibration** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>L</kbd>). Fit 10 to 20 checkerboard views as `cv::fisheye`, with the RMS per view and advice on corner coverage, or import a calibration from OpenCV, ROS, Kalibr or JSON. `--calibrate-lens DIR --camera F`; `--import-calib files…`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#lens)

The views come from images (**Add images…**, **Folder…**), a video file (**Video…**: a frame every half second, at most 120) or a live stream: the picker lists each camera's stream from the Live rig page and the port's default device. While the views come in, the line under the preview says where the corners are still missing (the image's corners first, then its edges) and how firmly the views pin the lens: the 1σ ray error in the worst part of the image against the coach's requirement (the live calibration coach's model). On a live stream the board is looked for twice a second; with **Grab by itself where corners are still missing** a view is taken whenever the board puts corners in a part of the image that has none yet.

#### A ChArUco board on a screen

A ChArUco board is a chessboard with a small marker in each white square, so every corner has its own number: a view that the image border cuts off still counts, and that is how corners reach the far corners of a fisheye image, where the distortion is strongest. Vantage uses OpenCV's `DICT_5X5_1000` markers at three quarters of the square.

There is no need to print one. **Lens calibration ▸ Show the board on a screen…** plans a board for a monitor:

1. Pick the screen. Give its diagonal or its active width from the monitor's datasheet (or a pixel pitch you measured). The size the monitor reports about itself is used only when nothing else is given, and it is often rounded.
2. Vantage fits whole squares on the screen, every square the same whole number of screen pixels, so the square size in mm is exact: the pixel pitch times its pixels. It warns when a square is under 8 screen pixels (the screen's sub-pixels blur the corners) or when the screen is small for the lens.
3. **Check with a ruler.** The dialog says how long 10 squares should be (for example *160.5 mm*). If you measure something else, type it in: the square size follows the ruler.
4. The plan gives the distances to hold the camera at: from the lens's nearest sharp distance (the H05R2 datasheet's 0.35 m) to the farthest at which the squares are still at least 20 camera pixels where the lens magnifies least (an assumed limit for reading the markers), and how many positions a sweep of the field takes. A 24-inch screen at 0.35 m covers about 74° of the H05R2's 129°.
5. **Show full screen** puts the board on the chosen monitor (Esc closes it). **Use this board** sets the calibration's board to it.

Then move the camera (or the screen) so that the board reaches every part of the image, the four corners too, with the board running off the image there. Turn the display's brightness down if the white squares clip, and switch off any night light or colour filter.

From the command line, a folder of ChArUco views calibrates with `--board charuco:SXxSY` (squares across and down) and `--square MM`:

```bash
vantage rig.vantage --calibrate-lens screen_views/ --camera F --board charuco:33x18 --square 16.05 --save rig.vantage
```

#### Lenses from a 360 stitcher project

If a 360 stitcher (Hugin or PTGui) has already aligned the rig's cameras, it has fitted each image's lens. **Calibrate ▸ Import lenses from a 360 stitcher…** reads a Hugin `.pto` or a PTGui `.pts` (JSON, PTGui 11 or later; an older `.pts` is read when it holds panotools image lines, and Vantage says so clearly when it does not). For each image it converts the stitcher's lens (projection, field of view, the panotools `a b c` polynomial and the `d e` centre shift) to Vantage's Kannala–Brandt model by sampling the stitcher's mapping from the axis to the image's farthest corner and fitting `k1..k4` by least squares; the table shows the fit's largest error in pixels. Each image goes to the camera whose tag its file name contains, else in order; change any of them, or skip one. **Apply** stores them as unit calibrations in one undo step.

The dialog also shows the stitcher's orientations against the plan, in the only terms that mean something: the stitcher's frame is arbitrary (its horizon, its first image), so it compares the angles between every two cameras' optical axes, and each camera's axis after the one rotation that best lays the stitcher's axes on the plan's. The poses are never applied. Shear (`g`, `t`) is reported and left out; cylindrical and equirectangular source images are skipped. `--import-stitcher FILE` does the same in batch mode; the ordinary **Import unit calibrations…** reads `.pto` and `.pts` files too.

#### Without a board: a pan of distant scenery

When there is no board at all, **Calibrate ▸ Lens calibration from a pan…** (or **Calibrate from a pan…** in the lens calibration dialog) measures the lens from footage of the camera turning. If the lens centre stays put while the camera turns, every pair of frames is related by a pure rotation, and only the right focal length, principal point and distortion make every feature match fit one rotation per frame. [Method and accuracy](pan-calibration.md)

1. **Record.** Put the camera on a tripod with the lens over the pivot, or hold it still against your body. Aim at scenery 30 m or more away with plenty of detail (a street, a car park, buildings; not a blank wall or sky, and as little traffic as you can). Turn slowly, about 10° a second: left and right, then up and down, so the scene passes through every part of the image, the corners too. Ten to twenty seconds is plenty. A camera on the car may stay on the car: its own body is found standing still in the image and left out.
2. **Read.** Choose the camera, then the source: **Video** (read at about four frames a second), **Folder** of frames, **Stream** (the camera's live stream: start it, turn the camera, stop when the map is green) or **Synthetic** (a pan rendered through a lens that differs from the library lens, to see what the method does). The map shows which parts of the image have tracked features (green) and which none yet (amber); the lines under it give the frames kept, the share of the image covered, the corners, how far you panned and tilted, and what to do next.
3. **Solve** runs in the background (listed in the status bar; **Stop** cancels it). The result gives each parameter against the library lens with its standard error (±1σ), what the pan pins (each parameter's 1σ as a ray angle; pinned within 0.1°), the difference from the library lens over the image, and advice: features missing in the corners, a pan about one axis only, residuals that look like parallax (the camera moved, or the scenery is too near), a rolling-shutter skew from turning too fast (the readout is assumed 20 ms unless the module states one).
4. **Apply to F** stores the calibration on the camera (one undo step), as a board calibration would; **Save…** writes it as OpenCV YAML or Vantage JSON, **Result…** the whole result as JSON.

The one thing the pan cannot see is a lens centre that moves while the camera turns: with the camera at arm's length, the focal length comes out too long by about the shift over the scenery distance (20 cm at 30 m: about 0.5 %). Turn about the lens. From the command line: `--pan-calib F=pan.mp4 --save rig.vantage` (`--pan-calib-out F.yaml` also writes the calibration).

#### Camera labels in place of serial numbers

Every STURDeCAM31 reports the same placeholder serial, so a calibration cannot be tied to a unit by its serial. **Export ▸ Camera labels…** prints an A4 sheet with, per camera of the variant, a 22 mm label for the camera body (the tag, the unit id and a QR code) and a 60 × 20 mm flag for the cable end (also the name, the lens, the sensor mode, the port and the project). Print at 100 %. The unit id is the camera's calibration's when it has one, else the tag and four characters of the camera's own id (`F-314C`); edit any of them before printing. The QR code holds `{"vl":1,"p":project id,"v":variant,"t":tag,"u":unit id}`.

When you calibrate a camera, its label's unit id goes into the calibration (the **Label (unit id)** field in Lens calibration). If the camera already has a calibration made on another unit, the dialog asks which label is on the camera now. `--labels OUT.pdf` writes the sheet from the command line.

#### Calibrate every camera automatically

**Calibrate ▸ Automatic calibration…** (after Lens calibration from a pan) calibrates every camera of the variant in one run, with as little hand work as possible. Each camera gets a source: the project's stream by default (**Stream**), or a video, a folder of frames, a recording of a drive (a ROS 2 bag, a nuScenes folder, a folder of images per camera), a Hugin `.pto` or PTGui `.pts` project, or `synthetic:board`, `synthetic:pan` or `synthetic:drive` (footage rendered through a known lens, to see what the tool does). A consumer 360 camera (USB or Wi-Fi, off the platform's links) is skipped by default: its maker's stitcher calibrates it, but you can give it a stitcher project.

1. **What each camera can do** is decided from its first frames, and the decision and its evidence are shown: a ChArUco board (or the chessboard set on the left) in at least a quarter of them gives the board calibration; no board, the image turning and one rotation explaining 70 % or more of the moving features gives the calibration from a pan (a part of the image that stays still, the car's body, is left out); the body staying still while the rest moves in a way no turn explains means the car is driving, so the installation check measures the camera's pose from the recording; a stitcher project gives its lenses. Pick a method for a camera yourself to override it.
2. **Collection** takes a frame only when it is useful: exposed, sharp, and for a board a new pose (corners in a part of the image no kept view reached, or the board moved). The status board shows per camera the frames kept, the share of the image covered and the image corners, and what to do next in one line ("tilt down: the bottom-left corner of the image is empty"). It stops by itself when the calibration coach says the lens is pinned (a board) or the pan is complete, at the time limit for a stream (60 s), or when you press **Stop** (what was kept is solved). Two cameras collect at once by default; frames are kept grey and at most 1280 px wide, at most 30 board views a camera.
3. **Solve and check** run in the background. Every fifth board view (or pan keyframe) is left out of the solve and its error under the result reported beside the library lens's on the same views: the held-out check. A result must pass every gate: the focal length within 5 % of the datasheet lens's, the principal point within 5 % of the width and height of the frame's centre, a distortion curve that rises over the lens's field, a record that fits the camera's sensor mode, the RMS under 1 px and the held-out error under its limit. One that fails a gate **needs attention**, with the reason, and is never applied. The right pane shows the picked camera's decision, its coverage map, its figures (against the library lens and the current calibration, what the pan pins) and its gates.
4. **Apply accepted** stores every accepted result as one undo step, each record naming its method, its source, the unit id (the label's: read from a frame when the label is in view, typed in, or the calibration's) and the date. A pose from the installation check is applied only when you tick **Apply the measured pose** for that camera.
5. **Export** writes the report (JSON and PDF, with each camera's coverage map) and per camera the files a pipeline on the Jetson loads: OpenCV YAML, ROS `camera_info` YAML and a Kalibr camchain (the lens part). Records are stored on the full frame; the files are written in the camera's own image, so a camera that records the 1920 × 1080 crop gets its files in the crop. Frames that fit neither the camera's mode nor its full frame are refused with a plain message.

From the command line: `--auto-calib F=board.mp4,ML=pan.mp4 --auto-calib-out calib/ --save rig.vantage` (or `--auto-calib streams`, or `--auto-calib rig.pto`). The assistant's `auto_calibrate` works on files only and never opens a live stream. [Method](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/auto-calibration.md)

### Installation check

**Where:** **Calibrate ▸ Installation check** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>I</kbd>). One image per camera of the floor boards gives each camera's pose by PnP and a joint solve, against the plan's tolerances. It can save an *as-built* variant and remap tables for the measured poses. A capture or a check is listed with the other jobs in the status bar; **Cancel** on the page stops it and keeps what was there before.

> **Example.** Name the images by camera tag (`F.png`, `ML.png`, …) and run `--install-check captures/ --report install.json --lut-out luts/`. If glare hides a board, click its corners by hand and pass them with `--install-picks`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#install-check)

### Lidar–camera calibration

**Where:** **Calibrate ▸ Lidar–camera calibration**. Hold up a checkerboard with a white margin at several poses that both sensors see. **Answers:** the lidar's pose relative to the camera, with its uncertainty, and an overlay per pose to check it.

```bash
vantage rig.vantage --lidar-calib out/ --lidar-calib-pair F L1 --lidar-calib-folder pairs/   # pose01.png + pose01.pcd …
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#lidar-calib)

### Calibration observability

**Where:** **Calibrate ▸ Calibration observability**. **Answers:** before anything is printed, how firmly the planned boards will pin each camera, each pair and each lidar. `--observability obs/ --verify 20` checks the prediction with 20 Monte Carlo trials. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#observability)

### Live rig health and the calibration coach

**Where:** **Calibrate ▸ Live rig**. Press Start to see every stream's frame rate against the module's, its drops, exposure, sharpness and sync, each with a verdict. The **Calibration coach** tab shows a ghost board where the board should be held next, and bars that turn green as the calibration meets its requirement.

```bash
vantage rig.vantage --rig-health 60 health.json   # watch every stream for 60 s
vantage rig.vantage --calib-coach coach/          # how many views the coach needs against random ones
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#live-rig)

### Jetson check

**Where:** **Calibrate ▸ Jetson check…** (after Live rig). **Save script…** writes `vantage-jetson-check.sh`; copy it to the Jetson and run it there as your normal user (`bash vantage-jetson-check.sh`; sudo is not needed). It only reads: it loads no kernel module, sends nothing on the camera bus, starts no stream, changes no boot entry or package and uses no network, and it leaves the kernel command line out of what it writes. Bring back the `report.json` it writes and press **Load report…** (or **Folder…** for its folder, or for a folder of notes and log excerpts, read as best it can). Vantage never connects to the Jetson. **Answers:** why the cameras are not there. Each check gets a verdict (pass, problem, blocking or not, or unknown when the report does not say), its evidence lines and a fix for you to run: e-con's driver built for another kernel than the running one (both named, with the rebuild and the `apt-mark hold` command that stops an update replacing the kernel again), the default boot entry without the camera FDT or overlay while another entry has it (both named, with the lines to copy), no isx031 node in the device tree, the modules not loaded, no `/dev/video*`, deserializer and camera errors in the kernel log, the cameras the driver saw with their bus address, lens id, ISP boot data and firmware version, placeholder serials, the firmware files and the kernel's apt hold. **Copy fix** puts the picked fix and its commands on the clipboard. On the right, the cameras the driver saw sit on the project's ports against the planned lenses (wide H05R2, narrow H03R2): a mismatch, two crossed cables, a planned camera not seen or a camera not planned is an issue with its fix, and **Apply to plan** makes its edit (a lens or two ports swapped) as one undo step. The port of a camera comes from its bus and address: deserializer A is the first bus, link 1 is address 0x43 (assumed, as e-con's device tree numbered them on the survey; check one camera by unplugging it).

```bash
vantage --jetson-script .                         # write vantage-jetson-check.sh here
vantage rig.vantage --jetson-report report.json   # the verdicts and the ports against the plan; exit 3 when one blocks
```

The assistant's `check_jetson_report` reads a report too. Method and the checks: [jetson-check.md](jetson-check.md).

### Drive-log check

**Where:** **Calibrate ▸ Drive-log check**. Open a ROS 2 bag (folder, `.mcap` or `.db3`) or a nuScenes folder. Topics are matched to sensors by tag (`/F/image_raw/compressed` is camera `F`). **Answers:** rates, gaps and timing against the plan, and whether the lidar's edges still line up with each image. Long drives are fine, because the log is streamed rather than loaded whole. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#drive-log)

### As-built check

**Where:** **Calibrate ▸ As-built check…**. A few seconds of driving by the real rig shows whether each camera's outline of the car is where the plan expects it, the pose corrections, and the coverage as built.

```bash
vantage rig.vantage --as-built-check first_drive/ asbuilt/ --save rig.vantage   # exit 3 when the coverage does not hold
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#as-built)

### Online self-calibration

**Where:** **Calibrate ▸ Online self-calibration**. It follows each camera's rotation relative to the lidar through a whole drive in 10 s windows, and finds the moment a camera was knocked. It writes a nuScenes folder with one calibration row per segment and a `/tf` sidecar bag. `--online-calib drive/ online/`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#online-calib)

### Fleet

**Where:** **Calibrate ▸ Fleet**. Add each vehicle and import its records (installation check reports, extrinsics, nuScenes, Kalibr). **Answers:** the latest offsets, the drift over time and the vehicles that differ from the rest.

```bash
vantage rig.vantage --fleet-import car-07 install.json --save rig.vantage
vantage rig.vantage --fleet fleet/
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#fleet)

### Fleet twin

**Where:** **Calibrate ▸ Fleet twin**. Import online self-calibrations or set a watch folder per vehicle. **Answers:** each sensor's drift with its uncertainty, knocks the day they happen, the date each sensor should be recalibrated, and the measured drift as the tolerance for the design (**Use as mounting tolerance**). The twin fits again by itself while the page shows; a drive being calibrated, or the live streams being read for rig health, belongs to the project it was started on: opening another project cancels it and nothing of it is added to the other project's vehicles.

```bash
vantage rig.vantage --fleet-twin-online car-07 online.json --fleet-twin twin/   # exit 3: a sensor is due
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#fleet-twin)

![The as-built check comparing each camera's outline of the vehicle with the plan](https://sherin-sef-ai.github.io/Vantage/media/asbuilt.jpg)

*The as-built check.*

<!-- site:section f-sim | Simulation and data -->
## Every feature: simulation and data

### Sample dataset

**Where:** **Export ▸ Sample dataset**. It writes a seeded synthetic drive (a street with a bend, or a highway, with traffic, cyclists and a pedestrian crossing) recorded by exactly the planned rig, as nuScenes and a ROS 2 bag. It takes about 1.5 min at the defaults. `--dataset out/`, with `--condition night` for another weather. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#sample-dataset)

### ROS 2 bags

Vantage writes and reads ROS 2 bags (MCAP, and SQLite `.db3` for reading) without a ROS installation. `ros2 bag play`, Foxglove and rosbags open them. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#rosbags)

### CARLA: drives, ground truth, faults and scenarios

**Where:** **Simulate ▸ CARLA…**. Point it at a CARLA 0.9.16 folder and its client Python. The planned rig is put on the CARLA car nearest your vehicle's size and recorded at the sync plan's times, with semantic, instance and range ground truth. Scenarios include a lead vehicle braking, a cut-in, and a pedestrian or cyclist crossing. Faults with known answers (a camera turned, a clock offset, dropped or frozen frames) let you test your own checks. A drive that is still recording when you open another project runs to its end and is not taken as that project's run: the page says where it was written, and **Open run…** shows it.

```bash
vantage rig.vantage --carla-run run/ --carla-scenario pedestrian_crossing --carla-ground-truth all
vantage rig.vantage --carla-run run/ --carla-faults '[{"tag": "F", "kind": "rotation", "deg": [0, 0.5, 0]}]'
vantage --ground-truth-summary run/
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#carla) · [Ground truth and faults](https://sherin-sef-ai.github.io/Vantage/docs.html#carla-gt)

### CARLA as a live rig

**Where:** **Simulate ▸ CARLA live rig…**. It streams the planned cameras from CARLA into **Calibrate ▸ Live rig** as if they were the real rig, with faults injected while it runs. Starting it (up to the first frames) and tidying CARLA up after **Stop live** are listed with the other jobs in the status bar; cancelling the start there is the same as **Stop live**. **Stop live** pressed at any moment of the start, opening another project, or closing the window ends the live server: it is never left running.

```bash
vantage rig.vantage --carla-live 30 live/ --live-fault '5:{"tag": "F", "kind": "freeze"}'
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#carla-live)

### Detection quality

**Where:** **Simulate ▸ Detection quality…**. It runs the YOLOX detector (downloaded on request and checked by SHA-256) on a CARLA drive with ground truth. **Answers:** recall, precision, AP and the detection range per camera, class and range, and recordings compared. The evaluation is of the recordings and the settings, not of the design: moving a camera does not mark it, changing a setting or the recordings does (**… Run again**), and undo removes the mark. `--detection-quality det/ --detection-download`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#detection)

### Log replay

**Where:** **Simulate ▸ Log replay**. It rebuilds a recorded drive as 3D Gaussians, checks the rebuild against held-out frames, and renders it through a different rig. **Answers:** what rig B would have seen on the drive rig A recorded. A result is marked when either rig or a setting has changed since the run; undoing the change clears the mark.

```bash
vantage rig.vantage --log-replay run/ replay/ --replay-variant "6-cam front-heavy"   # exit 3 when it does not validate
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#log-replay)

### Simulation campaigns

**Where:** **Simulate ▸ Simulation campaigns…**. It drives the rig in CARLA many times, each drive varied in one known way, and checks every drive as a real recording would be checked. **Answers:** the smallest knock, offset or drop each check finds. Templates: `fault_detectability`, `weather_sweep`, `rig_ab`.

```bash
vantage rig.vantage --campaign camp/ --campaign-template fault_detectability   # run again to resume
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#campaigns)

### Critical targets in CARLA

**Where:** **Simulate ▸ Critical targets in CARLA…**. It stands the critical targets in CARLA and compares what each camera sees with the study, in another renderer. `--critical-carla crit/` exits 3 when a view disagrees. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#critical-carla)

### Rig perception

**Where:** **Simulate ▸ Rig perception…**. Add a CARLA drive of each rig (or drive a perception scene set: the same scenes and seeds for every variant), press **Run**. **Answers:** how well a 3D detector finds each class in each region around the car, rig against rig, with only the differences the data support listed as findings. The result is marked when a setting, the recordings or the vehicle body (the regions sit on its footprint) change after the run; the scene set's own choices and the cameras of the design do not mark it.

```bash
vantage rig.vantage --rig-perception perception/ --perception-recording a/:A --perception-recording b/:B
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#rig-perception)

### Re-drive

**Where:** **Simulate ▸ Log replay ▸ Re-drive**. Open a recorded drive, choose the proposed rig as rig B, press **Calibrate & report**. **Answers:** how much of each new camera's field the existing drive can provide within your error budget, why the rest cannot, and what the old rig saw that the new one will not. **Export re-shot drive** writes the drive as the new rig would have recorded it.

```bash
vantage rig.vantage --redrive drive/ redrive/ --redrive-variant 2   # exit 3: re-collect
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#redrive)

### Foundation models

**Where:** **Simulate ▸ Foundation models…**. Download the models you want (the licence is shown), add a recording or set up a range sweep, type your own classes. **Answers:** how far each detector really finds each class with each camera, against the pixel rule, and how far monocular depth is usable.

The page opens at once: torch and transformers are loaded when a run first needs a model, in the background, not when the page shows. The line beside Download says where the models will run (the GPU when it has memory free, else the CPU; or your choice); the device a run really used, with its free memory, is on the result's **Ran on** tile. Run says what is missing (a recording, a package, a model that is not downloaded) before it starts anything.

```bash
vantage rig.vantage --foundation-range fm/ --foundation-recording drive/ --foundation-models yolox_s
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#foundation)

### Robust perception

**Where:** **Simulate ▸ Robust perception…**. Add a recording with ground truth, choose the sources and the calibration mode, press **Run** (tens of minutes). **Answers:** how much the mounting, thermal, vibration and calibration tolerances change detection, per region, and which source and camera matter. The study runs only from **Run**: when the cameras, the tolerances or a study its sources come from change afterwards, the result stays and is marked (**For … before the last change: run again**).

```bash
vantage rig.vantage --robust-perception robust/ --robust-recording drive/ --robust-min-recall 0.8
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#robust-perception)

![The CARLA page with the planned rig recorded in a CARLA town](https://sherin-sef-ai.github.io/Vantage/media/carla.jpg)

*The planned rig driven in CARLA.*

<!-- site:section f-new | New sensors, hardware and the lab -->
## Every feature: new sensors, hardware and the lab

### Thermal cameras at night

On Analysis ▸ Thermal cameras at night… : Put a thermal camera on the rig (the page's *Add a
thermal camera* places a Teledyne FLIR Boson+ 640 on the front bumper, on its surface with the bracket's standoff,
level and looking ahead; the library also holds the Boson+ 320, the FLIR
ADK, the Tura and Lynred's PICO640S with their datasheet figures) and the page tells you how far each camera detects,
recognises and identifies a pedestrian, a cyclist and a car at night. Thermal cameras are modelled from Planck's law:
the person's clothing temperature from the ISO 7730 heat balance, the background split between the road below the
camera's height and the scene above it, water vapour, fog (by Mie theory for small or large drops) and rain along the
path, and the camera's NETD scaled by its lens's f-number and transmission. Visible cameras are lit by UN R112
headlamps (a typical lamp or the dimmest R112 allows) and counted in electrons. On the sample's data rig a Boson+ 640
with a 32° lens detects a pedestrian at about 700 m on a clear night where the front fisheye sees 43 m in the low beam
(154 m in the high beam). On a hot summer night the road behind the person is warmer than the person and the contrast
inverts; the page says so. A thermal camera behind the windscreen sees nothing, since glass is opaque to the LWIR: mount
it outside or behind a germanium window. These are typical models with cited figures, not measurements of a scene; a
range is what the camera resolves, an upper bound for a trained detector. The range chart and the table list the
thermal cameras first; a result worked out for another state of the design is marked until the page has run again. In batch: `--thermal OUT_DIR` (exit 2 when a thermal camera looks through glass); the assistant and Claude: `get_thermal_night`, `add_thermal_camera`.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#thermal)

### Event cameras

**Event cameras.** Neuromorphic sensors record per-pixel brightness changes as events, microseconds apart,
over a dynamic range of 86–140 dB, instead of frames. Vantage's library has Prophesee's EVK4 HD (Sony IMX636), EVK5
HD (IMX646) and GenX320 with their makers' figures. Analysis ▸ Event cameras renders a short drive through each event
camera and runs an event model on it (ESIM with v2e's noise, the stated latency at each pixel's illuminance, the
readout's cap): the event rate, the data rate in EVT 2.0, 2.1 and 3.0 and whether the camera's link keeps up; how
sharply it places a moving edge where the RGB cameras smear it; and a tunnel exit with a stopped car ahead, where an RGB
camera's exposure has to catch up. A variant without an event camera gets a virtual one beside its front camera. The
study runs when the page first shows; with its default settings it takes about half a minute, so after an edit the
result is marked out of date and **Run** brings it up to date (a run under 8 seconds still follows edits by itself). In
CARLA an event camera records with the simulator's DVS camera, beside a reference view the model runs on, so each drive
says how far the simulator and the model agree.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#event-cameras)

### FMCW lidar

**FMCW lidar.** A coherent FMCW lidar measures with every return its radial velocity. Vantage gives each point of a
lidar's sweep v_r = d · (v_point − v_sensor) from the scene's velocities (a scripted urban or highway scene, or a
CARLA drive with CARLA's own velocities) plus the datasheet's velocity noise, fits the sensor's velocity from the
static points (RANSAC), derives the car's speed and yaw rate, and flags moving points from Doppler alone — telling
apart the motion across the ray that Doppler cannot see. A time-of-flight lidar is evaluated as an FMCW model at its
pose. Under six sun conditions it compares a 905 nm time-of-flight receiver (range at a constant false-alarm rate,
false returns, the sun's disc) with a 1550 nm coherent receiver, which picks up only the light in its oscillator's
mode (Siegman 1966), and counts the interference points other test cars' lidars put in a frame. Figures are
modelled, with the receivers' typical parameters as settings; on real drives the estimators were checked against
CARLA's own radar Doppler (median difference 0.07–0.8 cm/s).

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#fmcw)

### Imaging radar

**Imaging radar.** Analysis ▸ Imaging radar treats every radar as a 4D imaging radar. A MIMO radar's Tx and Rx
antennas form a virtual array (every Tx position plus every Rx position); its beam, tapered uniform, Hann or Taylor,
gives the angular resolution (the −3 dB beamwidth, wider toward the field's edge), the sidelobes that let a car hide a
pedestrian beside it, and any grating lobe that makes a target appear twice. The detection range of each class
follows the radar equation from the datasheet's range (or the chip's link budget), the element pattern and the loss
through the bumper; over the road the reflected path adds or cancels (two-ray), so a target can fade at some ranges.
Behind a bumper fascia, part of every echo bounces between the fascia and the radar's front: the cavity images every
target at twice the fascia's tilt, and the page lists these ghosts and the road's mirror targets, says which the radar
resolves, and advises the gap, tilt, fascia thickness and pitch. *Evaluate as* tries any imaging radar on the rig
without changing it; *Swap* puts it on the radar as one undo step. Figures a maker does not publish (an array layout,
a range) are marked assumed.

When the page has nothing to draw it says what it needs, at the top of its settings, with one button to try it. On a
variant without a radar the button switches to the project's variant that has some (**Try it on …**); where the
radars are zone models (their makers state fields and ranges but no antenna array, so there is no beam to draw; the
ranges, the ghosts and the advice still show) it evaluates them as an imaging radar of the library (**Evaluate as
…**), which leaves the rig as it is. Either is one undo step. A project with no radar at all gets a note naming a
model to add under Rig ▸ Sensors.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#imaging-radar)

### Neural replay

Log replay ▸ Neural replay makes a re-rendered drive closer to its recording, and measures each step on it.

- **Exact lens projection.** Every Gaussian goes through the camera's exact lens by the Unscented Transform,
  as 3DGUT does. Even a 190° fisheye or a rolling shutter needs no approximation.
- **Two opacities.** The lidar gets its own opacity per Gaussian, so glass can be see-through for the camera
  and still give a lidar return.
- **Articulated pedestrians.** Pedestrians are posed per instant from their track and from 2D keypoints of the
  recorded views. You choose the body: Vantage's own, Anny's (CC0), or your own SMPL file if you accept its
  non-commercial licence.
- **Traffic lights.** Traffic lights are drawn as emissive heads showing the state the recording shows.
- **Relighting.** Any re-shot frame can be relit to a wet road, night under your headlamps, or snow, so you can
  judge a rig in conditions you never drove. Relit frames always say so.

Measure rebuilds the drive with both projections. It scores the detector on the re-rendered drive with rigid and
articulated walkers, and on the recorded images at the same instants. On a CARLA pedestrian-crossing drive, the
re-shot drive's pedestrian recall rose from 18 % to 77 %; the real recording gives 83 %.

The re-rendered images are still not recordings. Traffic lights on them are easier to detect than real ones, and
relit frames are what-ifs, not weather recordings.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#neural-replay)

### Your vehicle's body in CARLA, OpenUSD and NCore

**Your own body in CARLA.** CARLA draws its own vehicle — the blueprint nearest yours by size — so a camera looking
at the car sees CARLA's hood, mirrors and roof, not yours. `core.ego_composite` replaces it: every pixel of every
camera is cast exactly through the camera's lens model against your project's body, its rig parts and the other
sensors' housings, and wherever your body is nearer than what CARLA saw it is painted in, lit by CARLA's sun at the
car's heading. CARLA's own car where your body does not reach is filled from the camera's neighbouring frames (moved
through the drive's ego poses; moving objects left out) and inpainted where nothing saw behind it. The lidar loses
the points your body blocks, and the ground truth marks your body as the ego (class 29, instance 65535, its range).
On a recorded drive with ground truth, *Composite my body* writes a copy beside it (`<drive>-ego`, everything
untouched hard-linked; `ego_composite.json` reports what changed). The live CARLA rig does it on every frame
(`sim_ego.npz` beside the rig; `--no-ego` or the setting turns it off) and serves your body as the drift
indicator's reference. With it, the as-built check (best with *Exact body outline*) and the drift indicator measure
the cameras, not the difference between two cars. CARLA's own car still casts its shadow and still collides with
the traffic: those are CARLA's.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#ego-composite)

### Frame, frame modes and aerodynamics

Vantage designs the frame that carries your rig. The Frame page builds the frame from the rig and the sensors standing on it:
- crossbars on roof-rail feet, rails, and posts for the masts;
- a cross member, arm or standoff wherever a sensor has nothing under it;
- a CNC plate under every sensor.

Every profile is a real catalogue section, with its source cited. The page writes the files a workshop needs:
- a cut list, a stock plan and a BOM;
- DXF plates and an STL per part;
- a STEP assembly.

Frame modes meshes the frame in quadratic tetrahedra, with the sensors as rigid masses. It finds the frame's lowest modes and drives them with the road, so you see how much each sensor's mount shakes, measured on this frame rather than estimated for one beam. Aerodynamics is not CFD. It applies published drag coefficients of simple shapes to the rig's own frontal areas, then gives:
- the range the rig costs an EV at 100 and 130 km/h;
- the speeds at which the rig's members shed vortices in step with its modes;
- the wind load on each sensor in a highway crosswind.

On the Aerodynamics page the car's **Cd**, **Frontal area** and **Mass** fields show the figure the model uses. Left at 0 they are worked out (the body family's typical Cd, 0.84 × width × height, the kerb mass plus a 75 kg driver) and marked *auto*, with the source in the tooltip; type a value to set it, and 0 to go back to the worked-out one.

Each of the three models is checked against an independent reference: beam and plate closed forms, catalogue consistency, and a measured roof-rack fuel-economy test.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#frame)

### Trigger firmware, edge watchdog and thermal intrinsics

**Trigger firmware.** Embedded ▸ Trigger firmware turns the sync plan into firmware for a trigger box: every camera
trigger line fires at its planned time after the GNSS PPS edge, so the cameras expose as the lidar sweeps past them.
Four projects are generated:
- a Raspberry Pi Pico in C, whose PIO state machines place every edge on an 8 ns cycle;
- an STM32F411 in C, whose timers place each edge on a 10 ns tick;
- the same Pico design in Rust;
- a Jetson or other Linux board through libgpiod, whose edges are only as good as the kernel wakes the thread.

Each board disciplines its crystal to the PPS: a least-squares fit through the last 16 PPS edges gives its frequency
and the start of each second. It holds over on the learned frequency when the PPS drops out. Before you download
anything, Vantage compiles each project's scheduling core and simulates it against a crystal 30 ppm off and a
jittered PPS, and the page shows how far every pulse lands from the plan. The firmware is not built for the boards
here: each README lists what to install. The boards produce trigger pulses and nothing else. **Generate and check**
runs in the background with Cancel; when a setting or the sync plan changes afterwards, the results are marked as out
of date until you run it again (choosing another target to look at does not make them old). The **Plan's worst**
column is each line's largest misalignment against the lidar's sweep; on a variant without a spinning lidar it says
*no lidar*, because there is no sweep to be aligned to.

**Edge watchdog.** The edge watchdog runs in the car, on a Jetson Orin or any Linux computer, with only NumPy and
OpenCV beside the Vantage package. It reads each camera's stream and judges it with the same checks as Live ▸ Rig
health. A few times a second it also measures where each camera points: the direction the vehicle travels as the
camera sees it, compared with the rest of the rig, and the camera's view of the vehicle's own body. A camera whose
pointing steps by more than a degree and stays there is reported as knocked, with its size. Alerts go to a status page
on the car's network, MQTT, a webhook, the log and an optional buzzer. The page exports the configuration and the
systemd unit, and dry-runs the watchdog on a recorded drive with faults written in.

**Thermal intrinsics.** Calibrate ▸ Thermal intrinsics fits how each camera's focal length, principal point and
distortion move with temperature, from lens calibrations taken at several temperatures. Each fit is a line, or a
quadratic when that predicts a left-out calibration at least 10 % better and its curvature stands 3σ out, with
confidence and prediction intervals. A capture's intrinsics are then compensated for its own temperature, and the
curves travel with the calibration in OpenCV YAML and Kalibr files. Simulate a sweep shows the method on synthetic
data built from published material constants. It is not a measurement: calibrate your own units at several
temperatures before relying on a curve.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#embedded)

### SOTIF matrix, cleaning and de-icing

**SOTIF matrix and the ODD bound.** Vantage lists the triggering conditions ISO 21448 asks a developer to consider:
- rain, fog and snow at stated intensities;
- night, low sun, lens dirt, the blind volume near the car, sensor housings and a tunnel exit.

For each condition, it measures the rig's functional insufficiencies with its own studies:
- the detection range in the ego lane ahead against the stopping distance, per critical class;
- whether a child can hide in front of the bumper;
- which sensors lose their view, and by how much.

Each cell names the study, module and function it came from. The stopping distance follows UN Regulation 157's careful-driver model (0.4 s risk evaluation, 0.75 s to braking, 0.774 g reached in 0.6 s) on the condition's road surface. The highest speed whose stopping distance still fits in the detection range bounds the ODD, and the lowest bound over the included conditions is the ODD speed limit. The report groups the conditions into the standard's known and unknown, hazardous and not hazardous areas. It traces the cells to the requirements scorecard and proposes range requirements for the target speed. It supports a safety case; it is not a certification. The condition for the sun low in a camera's image is called **Low sun ahead** everywhere: in this matrix and its threshold, in Sun glare and dirt, in the ISP scenes and in the requirement metric.

**Cleaning and de-icing.**
- **Placement:** place washer nozzles, air nozzles and lens heaters on the cameras and lidars, from makers' datasheets or your own figures.
- **Spray:** Vantage tests each spray cone against the lens or window and says how much it covers and where it misses.
- **Tank:** from the dirt the exposure study predicts, it works out how often each window needs a clean and how long the tank lasts over a shift. The dirt rates and cleaning doses are stated assumptions.
- **Heaters:** a heat balance fitted to a maker's measured warm-ups, with forced convection at the vehicle's speed, gives the lens temperature and how long a heater takes to clear ice.
- **Power and harness:** the pumps, valves, compressor and heaters go into the power budget, and the tubing and wiring into the harness.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#sotif)

### Project folders and the lab

File ▸ Save as… offers a **project folder** (`name.vantage.d`) beside the `.vantage` file: the same project as stable, sorted text files, one per variant and per study, that git can diff and merge (File ▸ Convert to project folder… turns the open project into one; File ▸ Open project folder… opens one). `vantage diff A B` says what changed between two projects or git revisions by meaning: cameras moved by so many millimetres and turned by so many degrees, lenses swapped, settings changed. `vantage diff --git-setup FOLDER` registers a merge driver, so two edits to different cameras or settings merge cleanly, and the same value changed two ways stays a conflict.

A team can run a **lab server** of its own (`vantage --lab-server ROOT`: files plus SQLite, a backup is the folder). On File ▸ Lab… connect with the token its admin gave your team, register the project, then **Publish** (an immutable, digest-addressed version) or **Sync** (publish your changes, take your colleagues', or merge both three ways; a conflict publishes nothing). The page shows exactly which files a publish sends: never stream passwords, API keys or tokens. Pick a version to see its changes. A publish names the version your copy builds on. When a colleague has published since, nothing is published: the page lists what was published meanwhile and asks whether to **Sync** (merge theirs with yours), **Publish anyway** (their versions stay in the history, but their changes are not in the newest one) or cancel. The project list follows the server: it is fetched again after a publish or a sync, when you return to the page, and with the refresh button beside it. **Run pooled twin** runs the fleet twin over every fleet the other teams share with yours, re-based onto this project's plan; perception records are pooled anonymised, opt-in per project. In batch: `--diff`, `--lab-publish`, `--lab-pull`, `--lab-sync`, `--lab-pooled-twin`.

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#lab)

<!-- site:section f-ai | Assistant and Claude -->
## Every feature: the assistant and Claude

Two optional ways to work with an AI on the design, both in the assistant panel (<kbd>Ctrl</kbd>+<kbd>J</kbd>). Its switch at the top chooses between them:

|  | Assistant (Groq or Claude API) | Claude Code · MCP |
|---|---|---|
| Needs | Your own API key, set in Preferences ▸ Assistant | Claude Code on a Claude subscription (or any MCP client) |
| Changes the design | Through proposals that you apply | Directly, as undo steps named *Claude · …* |
| Runs batch jobs | Through Copilot plans that you approve | Yes, with `run_batch`, on a copy, in a run folder. CARLA still goes through a plan you approve. |

### Setting up the assistant

Create a key with [Groq](https://console.groq.com/keys) or in the Claude Console. Open **Preferences ▸ Assistant** (<kbd>Ctrl</kbd>+<kbd>,</kbd>), tick **Use the assistant**, choose the provider, paste the key and press **Test**. **More ▸ What was sent** shows the last request exactly. The vehicle model, images, recordings, point clouds, keys and stream passwords are never sent. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#assistant)

**What it costs: the ledger and the monthly cap.** Every paid call the assistant makes (the chat, the design agent's document reader, the install coach, a real benchmark run) is written to a ledger on your computer: the UTC time, the provider and model, and the input, output and cache tokens the provider reported, with an estimated cost. No question, answer, key or project name is in it. The line under the conversation shows the month so far ("this month ≈ $1.24 of $20.00 (estimate)"), and `vantage --assistant-ledger` prints the month per model (`--assistant-ledger 2026-10` another month, `--assistant-ledger out.json` as JSON).

- The cost is an **estimate**: tokens times a price table kept in one place in the code, with the day the prices were read (Claude's, 2026-11-25). Groq's prices are not bundled, so a Groq call is priced only with the prices you enter in Preferences. A model that has no price is recorded with its tokens and an unknown cost, never a guess. What you pay is on your provider's invoice.
- **Monthly cap** (Preferences ▸ Assistant, in USD, off by default). When the month's estimated spend reaches it, the next question is refused before anything is sent, with a message that says so; from 80 % the line under the conversation warns. Raise the cap, set it to 0, or wait for the next UTC month. The daily token cap beside it works as before.
- The ledger is `assistant-ledger.jsonl` in Vantage's data folder (`~/.local/share/Vantage`). Deleting it starts the count again; a damaged line is skipped and counted, never fatal.

### Asking questions

The model reads the design only through Vantage's tools, so its numbers come from the analysis. Every lookup is listed under the answer, and you can click one to see what was asked and returned. Questions that work well:

- "Why is the ground below the rear bumper blind?"
- "Which camera would cost the most if it failed?"
- "What sees the point 2 m in front of the left headlamp, and how sharply?"
- "Would lowering the mirror cameras 20 mm help the seam at ML | QL?" (it simulates on a copy, then proposes)
- "Compare the variants and tell me which to take to the design review."

### Agent mode and goals

Switch on **Agent** in the composer, or type `/goal`, and describe an outcome. For example, "no blind ground and at least 4 px/cm everywhere, without moving F". It writes a checklist, runs studies, searches poses, checks each option and proposes the best one. It has up to 30 rounds of tool calls and 4 minutes, and <kbd>Esc</kbd> stops it. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#agent)

### The Copilot: plans you approve

Say what should run, and the Copilot writes a plan that you read and approve. It never runs anything itself.

- "A 10 s drive in Town10 at dusk in rain, 30 cars, 10 walkers, a pedestrian crossing, ground truth on, half-size images."
- "A fault campaign: turn F and ML by 0.1 to 1°, three seeds, plus clean drives."
- "An experiment: F pitch 25–45° by 5° × the two lenses, blind area."
- "Start the live rig and freeze QR after 10 s."
- "How far can F see a cyclist?", "What if the mounts are 2 mm off?", "Train the detection model." The perception studies are plan steps too: approved, they run in the background and land on their page.

An approval belongs to the computer and to the project file it was given in: Vantage signs it with a key kept in your settings folder, so a record written into a project file by anything else is not an approval, and neither is one carried into another project file. A plan approved on another computer, in a project you have since saved under another name, moved or copied, or by an earlier Vantage shows in Copilot ▸ Plans as "approved elsewhere: approve again here"; **Run again** shows its steps and asks before it signs and runs it. A plan approved before the project was first saved reads the same once it is saved: the plan card and the Plans window then show **Approve here**, which checks the plan again and signs it for this computer and this project file without running it.

An approved plan can be run again headless, exactly as approved, on the computer that approved it: `vantage rig.vantage --run-plan ID out/`. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#copilot)

![A Copilot plan with its steps, settings and the approve button](https://sherin-sef-ai.github.io/Vantage/media/copilot.jpg)

*A Copilot plan waiting for approval.*

### Recommended actions

Without any AI, the panel recommends what to look at next, worked out on your computer from Vantage's own results. A live strip follows what you are doing. For a selected camera it might say "QR alone sees 3.02 m²: check what its loss or a mounting error costs", and after an edit "Your last change added 0.155 m² blind ground: undo it". On every page it leads with that page's next step: what is missing first, the page's Run, its findings, the next page and its export. **Recommended (n)** opens the full list. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#recommended)

### Claude over MCP

Vantage is an MCP server, so Claude Code or Claude Desktop can read and change rig designs. Register it once:

```bash
claude mcp add --scope user vantage -- vantage --mcp
# a checkout: … -- python3 /path/to/run_vantage.py --mcp
```

With a Vantage window open, Claude works on the project in it, and every change shows at once as one undo step. With no window, it works on a `.vantage` file and keeps a `.bak` of the file as it was opened. Locked cameras, unit calibrations, stream sources, the fleet and the automation settings stay yours. Things to ask Claude Code:

- "Give me the overview of the open rig and the three things most worth fixing."
- "Try QR's pitch from 30° to 45° with simulate_changes and apply the best if it adds no blind ground."
- "Move the seams to their advised angles and tell me how much less ground the child vanishes on."
- "Run the requirements check with run_batch and summarise what fails and by how much."
- "Export the calibration for nuScenes and ROS 2 in millimetres from the front axle."
- "Duplicate the variant, add a second narrow camera ahead, and compare the front perception range."
- "Import ~/models/van.glb, check the import report, then lay out six cameras on it."
- "Aim F at the ground 8 m ahead, render the 3D view with the camera light on, and show me."
- "Run the validation suite as a background job and tell me when it is done."

Claude can also read the project as resources (`vantage://overview`, `vantage://camera/F`,
`vantage://study/power_budget` …) and use the server's prompts for the common workflows (`/mcp` in Claude Code lists
them).

**Choosing what Claude may use.** Start the server with `--read-only` and Claude is offered, and can run, only the tools that read: nothing changes the project, writes a file or shows a proposal. Finer than that, the tools fall into five groups, and `--allow` and `--deny` choose among them:

| Group | What its tools do |
|---|---|
| `read` | read the design, the analysis and results already there |
| `simulate` | compute on a copy: what-ifs, the optimisers, the design agent, comparisons |
| `edit` | change the project or the window's view, or show a proposal, a plan or a log entry for you to accept |
| `run` | run studies, the validation suite, batch jobs and background jobs |
| `export` | write files beside the project: exports, rendered images, videos |

```bash
claude mcp add --scope user vantage-ro -- vantage --mcp --read-only
claude mcp add --scope user vantage -- vantage --mcp --allow read,simulate,edit --deny save_project
vantage --mcp --show-consent                        # what a client may use now, and each group's tools
vantage --mcp --read-only --save-consent            # make it your standing choice (no flags: clear it)
```

A tool that is not allowed is left out of the list Claude sees, and a call to it answers with an ordinary error that says how you allow it. A standing choice saved with `--save-consent` is held by the Vantage window itself for every client, whatever flags that client's server was started with; the stricter of the two always holds. The same standing choice is in **File ▸ Preferences ▸ Claude (MCP)**: a **Read-only** switch, a box per group with what the group does, and a line saying what is in force (your choice and this window's own flags; a server started with `--read-only`, `--allow` or `--deny` is stricter still, and `vantage --mcp --show-consent` shows what it holds). It is stored when you press OK, and a running server sees it within seconds. A read-only server with no window open needs its project on the command line (`--mcp-project FILE`), since opening another one is not a read.

**Fewer tools in the list.** By default the server lists 103 tools instead of all 134: the 31 tools that only read one study's stored result with no options of their own (`get_power_budget`, `get_sync_plan`, `get_clock_tree` …) are read through one, `get_studies` (`study: "power_budget"`; `study: "list"` names them all). Each of them still works when called by its own name, so existing client set-ups and recorded sessions keep working. `vantage --mcp --tools all` (or `VANTAGE_MCP_TOOLS=all`) lists every tool as before.

**Long results come in pages.** A list that is longer than a page (issues, blind regions, validation checks, the camera library, the design log, recordings, lab versions, the lines of a project diff, the undo history) returns `total` and `next_cursor`; passing `next_cursor` back as `cursor` gives the next page, and `limit` sets the page size. A result that is too long as a whole says so and names a cursor for `read_more`, which returns all of it piece by piece. Nothing is cut without saying how to read the rest.

Preferences ▸ General ▸ Claude turns the window's side of the connection off. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#claude-mcp)

### Claude Code in the panel

Choose **Claude Code · MCP** at the top of the assistant panel, or press <kbd>Ctrl</kbd>+<kbd>&#96;</kbd>. A terminal opens in the project's folder and Claude Code starts in it, connected to this window. Scrolling, mouse, colours, copy and paste (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>C</kbd> / <kbd>V</kbd>) work as in a normal terminal. The **Suggested** menu and the strip of recommendations hand a request straight to Claude. **History** continues an earlier conversation. It runs on Linux and needs the optional `pyte` package.

![The Claude Code terminal inside the assistant panel](https://sherin-sef-ai.github.io/Vantage/media/claude-panel.jpg)

*Claude Code in the assistant panel.*

<!-- site:section f-auto | Exports, automation, CI -->
## Every feature: exports, automation, CI

### Export formats

**Where:** **Export ▸ Export** (<kbd>Ctrl</kbd>+<kbd>E</kbd>). There are documents (mount sheet, HTML and PDF report), every study's JSON, the calibration formats, the surround-view tables and meshes, images, DXF and STEP. Each has an id for `--formats`. Common ones are `extrinsics_json`, `extrinsics_yaml`, `opencv_yaml`, `ros2`, `ros_camera_info`, `nuscenes_calib`, `kitti_calib`, `kalibr_camchain`, `bev_lut`, `bowl_mesh`, `report_pdf` and `mount_sheet_pdf`.

```bash
vantage rig.vantage --export out/ --formats nuscenes_calib,kitti_calib --frame front_axle --units mm --angles rad
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#formats) · [How each dataset format is written](https://sherin-sef-ai.github.io/Vantage/docs.html#datasets)

### Automation

**Where:** **Export ▸ Automation**. With it on, saving the project regenerates the chosen exports into a folder next to it, runs the requirements check, writes `vantage_summary.json` and then runs your own command (for example `make perception-test`). You approve the command once. It is kept in your settings, never in the project file.

```bash
vantage --watch rig.vantage --on-change "make perception-test"   # the same, headless
vantage --watch rig.vantage --watch-runs 1                        # regenerate once, for CI
```

### CI templates

`vantage rig.vantage --ci-templates .` writes a GitHub Actions workflow and a GitLab CI job that run `--export` and `--check` on the project in its repository, and keep the calibration files and the review pack as artifacts. A pull request that moves a camera then shows its effect on the requirements. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#automation)

### Validation

**Help ▸ Validate the models…** or `vantage --validate report/` checks every model against an independent reference (closed forms, OpenCV, ITU-R tables, Monte Carlo) and writes an HTML report. `--validate-quick` takes one to two minutes, and `--validate-models lens,weather` runs only the models named. One model, **Public real rigs**, compares what Vantage says from the published descriptions of the KITTI and nuScenes cars with their published calibrations ([what it checks and what it found](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/validation-public-rigs.md)). The [published report](https://sherin-sef-ai.github.io/Vantage/validation/validation.html) is on this site, and the [technical reference](https://sherin-sef-ai.github.io/Vantage/methods.html) describes the method behind each model. [Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#validation)

### Reproducing a result

Every JSON Vantage writes ends with a **provenance** block: the version and code hash, the library versions, the project's content hash and the study's settings. `--reproduce` runs it again and reports, for each number, whether it reproduces:

```bash
vantage rig.vantage --reproduce range.json repro.json --tolerance 'blind_m2=0.005' '*_pct=0.1%'
```

[Reference](https://sherin-sef-ai.github.io/Vantage/docs.html#provenance) · [Every batch option](https://sherin-sef-ai.github.io/Vantage/docs.html#batch)

<!-- site:toc-group Reference -->

<!-- site:section recipes -->
## Recipes

### Hand the calibration to a nuScenes or ROS 2 pipeline

```bash
vantage rig.vantage --export calib/ --formats nuscenes_calib,ros2,ros_camera_info --variant "Data rig · 6-cam + lidar + radars"
```

Lens calibrations made with **Lens calibration** or imported with `--import-calib` replace the library lens in every format.

### Check the rig will work at night and in rain

```bash
vantage rig.vantage --weather weather.json
vantage rig.vantage --perception-range night.json --condition night
vantage rig.vantage --dataset night_drive/ --condition night
```

### Prepare a design review

1. Write the requirements (**Add from the plan**, then the programme's own).
1. Keep the candidate layouts as variants and **Compare** them.
1. `vantage rig.vantage --check review/ --variant 2` writes `review_pack.pdf` with the verdict, one page per study and the Issues.

### Bring up a new vehicle

```bash
vantage rig.vantage --install-check captures/ --report install.json --as-built rig-asbuilt.vantage
vantage rig.vantage --rig-health 60 health.json
vantage rig.vantage --as-built-check first_drive/ asbuilt/
vantage rig.vantage --fleet-import car-07 install.json --save rig.vantage
```

### Find out whether your checks catch a knocked camera

```bash
vantage rig.vantage --campaign camp/ --campaign-template fault_detectability
```

The campaign's report gives, per check, the smallest turn it detects. If none catches 0.3°, you know before a real drive is wasted.

### Find the drive where a camera moved

```bash
vantage rig.vantage --online-calib drive_0412/ online/   # exit 3: a camera was knocked beyond the tolerance
```

### Ask whether a new rig keeps the data you have

```bash
vantage rig.vantage --redrive drive_0412/ reuse/ --redrive-variant "Cameras 20° up"
```

The report gives each camera's share of its field within the error budget; exit 3 means re-collect.

### Ask Claude to optimise and report

In the Claude Code panel: "Without moving locked cameras, raise the minimum density above 3.5 px/cm with no new blind ground. Simulate first, apply the best as one change, and write what you did in the design log." Every change is one undo step.

<!-- site:section exit -->
## Exit codes

Batch mode returns a code that a CI job can act on:

| Code | Meaning |
|---|---|
| `0` | Done, fine. |
| `1` | Failed with an error (see the output). |
| `2` | Done, but the plan has critical issues or the study's own failure condition is met (a cable too long, a camera inside a housing, a wheel lifted…). |
| `3` | A camera or sensor has to be re-mounted or could not be checked (drive log, as-built, online calibration, rig health, clock tree, CARLA comparisons). |
| `4` | An input could not be read, an output not written, or a calibration matched no camera. |
| `5` | The requirements check failed (`--check`), or no design option meets every must requirement (`--design`). |
| `6` | A validation check failed, or a result does not reproduce. |
| `7` | No CARLA server answered, or the run failed. |
| `8` | The detector model is missing (`--detection-download` fetches it), or a foundation model (`--foundation-download`). |
| `9` | A campaign or scene-set drive failed (run again to resume), or an external detector is not approved on this computer (`--rig-perception`). |
| `10` | No approved, intact Copilot plan of that id, or a step no longer validates. |

<!-- site:section keys -->
## Shortcuts to learn first

| Keys | Command | Keys | Command |
|---|---|---|---|
| <kbd>Ctrl</kbd>+<kbd>K</kbd> | Command palette | <kbd>C</kbd> | Place a camera on the surface |
| <kbd>Ctrl</kbd>+<kbd>J</kbd> | Assistant | <kbd>G</kbd> / <kbd>R</kbd> | Move / rotate |
| <kbd>Ctrl</kbd>+<kbd>&#96;</kbd> | Claude Code | <kbd>Ctrl</kbd>+<kbd>M</kbd> | Mirror to the other side |
| <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd> | Camera views, bird's-eye, bowl | <kbd>Ctrl</kbd>+<kbd>L</kbd> | Lock |
| <kbd>Ctrl</kbd>+<kbd>0</kbd> | Look through the camera | <kbd>F</kbd> / <kbd>Home</kbd> | Frame selection / all |
| <kbd>Ctrl</kbd>+<kbd>E</kbd> | Export | <kbd>F5</kbd> | Run the analysis now |
| <kbd>Ctrl</kbd>+<kbd>I</kbd> | Import a vehicle model | <kbd>7</kbd> / <kbd>1</kbd> / <kbd>3</kbd> | Top / front / side view |
| <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>I</kbd> | Installation check | <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>L</kbd> | Lens calibration |

<kbd>?</kbd> in the app lists every shortcut. The full table is in [the docs](https://sherin-sef-ai.github.io/Vantage/docs.html#shortcuts).

<!-- site:section next -->
## Where to go next

- [The documentation](https://sherin-sef-ai.github.io/Vantage/docs.html): every page, setting and option in full.
- [The technical reference](https://sherin-sef-ai.github.io/Vantage/methods.html): each model's equations, assumptions, limits and references.
- [The validation report](https://sherin-sef-ai.github.io/Vantage/validation/validation.html): every model checked against an independent reference.
- [The project format](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/project-format.md) and [the simulator bridge](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/simulator-bridge.md).
- [The security model](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/security.md): what Vantage trusts, what it treats as data, and the switches for the assistant, Claude over MCP and the lab.
- [Working on Vantage](https://github.com/Sherin-SEF-AI/Vantage/blob/main/docs/development.md): the code, the test tiers (a fast tier that runs on every push, and the slow, window and subprocess tiers) and how to [contribute](https://github.com/Sherin-SEF-AI/Vantage/blob/main/CONTRIBUTING.md).
- [Report a problem or ask for a feature](https://github.com/Sherin-SEF-AI/Vantage/issues).
