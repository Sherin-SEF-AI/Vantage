# Developing Vantage

How to run the tests, how the code is organised, and where everything is. To contribute a change, start with
[CONTRIBUTING.md](../CONTRIBUTING.md).

- [Set-up](#set-up)
- [Running the tests](#running-the-tests)
- [Test tiers](#test-tiers)
- [What the tests cover](#what-the-tests-cover)
- [Lint](#lint)
- [Architecture](#architecture)
- [Layout](#layout)
- [Shared pieces of the core](#shared-pieces-of-the-core)

## Set-up

Python 3.10 or newer, on Linux.

```bash
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[dev]" -c constraints.txt
python run_vantage.py            # the window; `python run_vantage.py --sample --analyse -` for batch mode
```

The `dev` extra brings pytest, pytest-xdist, ruff and hypothesis. `constraints.txt` holds the newest versions the
downloadable bundles are built and tested with, as upper bounds; without `-c constraints.txt` pip takes the newest
releases below the next major version (the bounds in `pyproject.toml`). The optional extras (`step`, `keyring`,
`claude`, `torch`, `terminal`, `bags`) add features; their tests skip when the module is missing.

## Running the tests

```bash
QT_QPA_PLATFORM=offscreen python3 -m pytest tests -q                                             # everything
QT_QPA_PLATFORM=offscreen python3 -m pytest tests -q -m "not slow and not gui and not subprocess"   # the fast tier
QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_power.py -q                               # one file
```

`QT_QPA_PLATFORM=offscreen` makes Qt draw into memory, so no window opens and no display is needed
(`tests/conftest.py` sets it when it is not set). The tests never read or write your own settings: `conftest.py`
points `XDG_CONFIG_HOME` and `XDG_DATA_HOME` at throw-away folders, turns the system keyring off and removes API
keys from the environment; the assistant's tests talk to local stand-ins (`tests/fake_groq.py`,
`tests/fake_anthropic.py`), the simulator's to a fake `carla` module (`tests/fake_carla`) and a fake SUMO
(`tests/fake_sumo`). No test opens a camera, a network stream or a real service.

Everything takes about two hours on a desktop, one file after the other, and some files need several gigabytes of
memory. On a machine that is doing other work, run a file at a time under a memory limit, for example:

```bash
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    env QT_QPA_PLATFORM=offscreen python3 -m pytest -q -p no:cacheprovider tests/test_power.py
```

With pytest-xdist, `-n auto --dist loadfile` runs one test file per core (a file's fixtures are built once; plain
`-n auto` would rebuild them in every worker).

## Test tiers

`pytest` alone runs every test. Five markers (registered in `pyproject.toml`) select parts of the suite:

| Marker | Means | How it is applied |
|---|---|---|
| `slow` | Heavy by its own nature: Monte Carlo runs, optimiser searches, large renders, the CARLA and SUMO stand-ins end to end. A test that takes more than about 3 seconds on the development machine counts. | `pytestmark` on a file that is heavy as a whole, `@pytest.mark.slow` on single tests |
| `gui` | Builds the main window or other Qt widgets (offscreen Qt is enough) | the same |
| `subprocess` | Starts another Python process (`sys.executable`): the command line, the bridges, the MCP server | the same |
| `perf` | Asserts on wall-clock time | on the test; its budgets are multiplied by `VANTAGE_PERF_FACTOR` |
| `release` | Checks that the version, the CHANGELOG, the docs and the release files agree with each other | on the test |

```bash
python3 -m pytest -q -m "not slow and not gui and not subprocess"     # the fast tier: what CI runs on every push
python3 -m pytest -q -m gui                                           # only the window's tests
python3 -m pytest -q -m "perf"                                        # only the timing checks
python3 -m pytest -q -m "not release"                                 # while a release is half made
```

The fast tier is about 2,600 of the 3,700 tests. Measured in one process on a 24-core desktop that was busy with
other work, when the tier held 2,350 tests: 6 min 13 s (November 2026). A shared CI runner is slower per core; CI runs it with pytest-xdist
(`-n auto --dist loadfile`), which was not available on the machine the figure comes from, so the CI time is an
expectation (about ten minutes), not a measurement. The slowest single test of the tier took about 5 seconds in
that run; a fixture that takes longer than that to build puts every test that uses it into `slow`, so the fast
tier never builds it.

**Wall-clock budgets.** A test that asserts on time takes the `perf_factor` fixture and multiplies its budget by it
(`assert took < 0.05 * perf_factor`). The factor is the environment variable `VANTAGE_PERF_FACTOR`: 1 by default
(the budgets are the development machine's), 5 in CI, never below 1. On a slow or busy machine set it yourself:
`VANTAGE_PERF_FACTOR=3 python3 -m pytest ...`. Where a test's point is that something is cached, it counts the
calls of the function behind the cache instead of timing the second call.

**Release checks.** The tests marked `release` compare files with each other and carry no version number of their
own: `vantage.__version__` against `packaging/release.py` and the top entry of `CHANGELOG.md`, `CITATION.cff`
against both, `constraints.txt` against `packaging/requirements-bundle.txt`, the docs against the settings and
flags the code defines. They fail while a release is half made, not because of a code change.

**Property-based tests.** `tests/test_r18_properties.py` states properties (a project's JSON survives a round trip;
a damaged mesh, bag or message ends in the reader's own error) and checks them on generated input: hypothesis's
when it is installed (it searches for a failing input and reduces it to a small one), and on a fixed seeded set
everywhere, so the properties are checked without it too.

**CI** (`.github/workflows/test.yml`): on every push and pull request, ruff and the fast tier on Ubuntu 22.04 with
Python 3.10 and 3.12; every night the whole suite, split over ten jobs that each take every tenth test file of the
sorted list. `.github/workflows/build.yml` builds and smoke-tests the bundles on a version tag.

## What the tests cover

Every model is checked against something independent of it: a closed form, a hand calculation, a published
table, or the tool that reads the file. By area:

**The engine and the vehicle**

- Core engine.
- Loaders (all formats, malformed files).
- Critical targets (pixels and envelopes of a pinhole camera against closed forms, reported limits checked by moving
  the camera just inside and just outside them).
- Housings (depths against exact ray–box and ray–cylinder hits, a lidar's shadow on the ground against its analytic
  projection, no body+rig cube rebuilt when a sensor moves).
- Rig parts (occlusion, mounting, URDF).
- The road (each primitive against its closed form, the ray march against brute force, the road hidden beyond a crest
  against the tangent from the camera, brake dive and roll against hand calculations; flat ground gives the old
  analysis bit for bit).
- Suspension load cases (hand calculations of springs and tyres in series, bump stops, measured curves, roll from
  off-centre loads).
- Load cases.
- Materials (multilayer transmission against the explicit sum of a slab's bounces, a measured painted bumper plate
  reproduced, the glass's ray shift against the textbook plate formula, wiper sweeps against polar geometry).
- Weather (ITU-R P.838-3 against its own table, P.840 against a Rayleigh derivation, the lidar and radar range
  equations against root finding, the headlamp pattern against UN R112's test points; clear weather gives the old
  results bit for bit).

**Cameras, calibration and stitching**

- Every e-con module and lens against its stated fields of view.
- Installation check (known mounting errors recovered from synthetic captures).
- Unit lens calibration (a simulated unit recovered from synthetic board views; every calibration file format).
- The joint solve (misplaced boards).
- Calibration observability (Jacobians against finite differences, covariances against hand-built information
  matrices, predictions against Monte Carlo runs of the real solves).
- The as-built check (synthetic recordings from the sample-dataset generator with cameras mounted wrong on purpose:
  the injected pitch, roll and yaw recovered within their stated errors).
- Exposure balancing and multi-band blending.
- The C++ and Python reference stitchers (compiled and compared pixel by pixel with the app's stitcher; the C++ test
  is skipped without g++).
- Stitching.
- The 3D surround view.
- Perception range (ranges against the lens model's pixel heights).

**Lidars, radars, timing and the rig's hardware**

- Lidars and radars (ring radii, fields and radar range against closed-form geometry, beam-angle files, misplacement
  issues, every sensor frame through the URDF, nuScenes and KITTI files).
- Lidar and radar coverage (points on objects against the beam geometry, roof blocking, verdicts).
- The sync plan (sweep crossings, triggers, groups, blur against hand-worked cases).
- The recording budget (rates, links, disks).
- The cable harness (geodesics on a plane and unfolded across a box's edge, run lengths rebuilt from their parts, the
  RF budget and the power drop against the power budget's).
- Link budget.
- Rig health (statistics on known sequences, synthetic and video-file streams, the drift indicator; no device or
  network stream is opened).
- Stream passwords kept out of project files.
- GStreamer pipelines through the system's gst-launch-1.0 (frames read back exactly, padded rows, errors; run where
  gstreamer1.0-tools is installed).

**Exports and data**

- Exporters (OpenCV reprojection checked against cv2.fisheye).
- The dataset exports (reprojection through every written file).
- The dataset calibration files against the tools that read them (the KITTI devkit's projection, pykitti, Kalibr's
  config reader and camera models, ROS 2's camera_info parser and image_geometry; the tool-based tests run when
  `VANTAGE_DEVKITS` points at them).
- Provenance (content hashes independent of random ids, results bit for bit in two processes, an audit of the sources
  for unseeded random numbers, `--reproduce` on every batch output).

**Simulation, perception and experiments**

- The CARLA bridge (against a fake `carla` module that records what the client asks for: frames, lidar resampling, the
  rig file, a drive end to end read back by the drive-log and as-built checks, the ground truth (masks, COCO, range
  images against the lidar, lidarseg in the devkit's layout), faults changing what is recorded while the calibration
  states the plan, scenarios and actors scenes, a server that stops answering; a live test runs where `VANTAGE_CARLA`
  names a server).
- The live rig (MJPEG read back by OpenCV, faults in rig health's verdicts, the tidy-up).
- Detection quality (YOLOX's decoding on hand-built outputs, matching and AP against hand cases and pycocotools,
  bootstrap coverage, a recording with known answers end to end).
- Simulation campaigns (Wilson intervals' exact coverage, a logistic threshold recovered, a fault campaign through the
  fake bridge, cancel and resume).
- Critical targets in CARLA (the measurement on an analytic frame, the comparison through the fake bridge).
- Designed experiments (Sobol indices against the Ishigami function's analytic values and their interval coverage over
  seeds, Morris on linear and interacting functions, Monte Carlo intervals; responses against the studies run by hand
  on project copies; cancel and resume).
- The validation suite (a quick run of every check, injected model faults caught by the checks meant to catch them,
  seeded reproducibility).

**The application**

- Batch mode.
- Automation (the command's approval, environment and exit code, the process group stopped, changes detected by
  content, pruning that never leaves the folder, `--watch`, the CI templates checked against batch mode's flags).
- Packaging (the spec collects every page, the release workflow, install.sh and uninstall.sh, the self-test).
- Icons.
- The shader renderer (run headless through EGL in a subprocess and checked against the CPU visibility test; skipped
  where there is no EGL OpenGL).
- GUI tests that drive the app with real mouse and keyboard events.
- Regression tests for every bug found in review (`test_regressions_*.py`).

The validation suite itself (`vantage --validate`) checks the models against independent references. The newer studies
(round 14 onwards: perception in the loop, the design agent, the learned rig model, the fleet twin, the thermal,
event, FMCW and imaging-radar sensors, the frame, the firmware, the edge watchdog, the lab server) each have a test
file named after their module, with the same approach: closed forms and hand cases first, then the files they write
read back.

## Lint

```bash
ruff check .
```

`[tool.ruff]` in `pyproject.toml` selects a small baseline that passes today and that CI blocks on: syntax errors
(checked for Python 3.10, the oldest supported version) and the pyflakes rules that find real bugs (undefined names,
comparisons that are always false, `return` outside a function …). Style rules and a formatter are not enforced, and
the code base is not reformatted: lines are up to 120 columns, comments say why. The ignored rules are listed there
with the reason; widen the selection one rule at a time, fixing what it finds. `.pre-commit-config.yaml` runs the
same check, and fixes trailing whitespace and the final newline, on the files of a commit only.

## Architecture

Vantage is one Python package. Its parts depend on each other in one direction:

```
vantage/core        no Qt widgets, no network: the project model, the analysis engine and every study
   ^      ^
   |      +---- vantage/batch (the command line), vantage/validation, vantage/selftest, vantage/edge
   |
vantage/assistant   the design assistant and the Copilot: chat models that read and change a project through tools
vantage/mcp         the MCP server: the same reading and changing, offered to an outside client (Claude)
vantage/sim         the simulator side: the CARLA bridge (runs in CARLA's own Python), SUMO, the live rig server
vantage/lab         the lab server: projects, fleet records and perception records shared by a team
   ^
   |
vantage/ui          the Qt window: the store (undo, signals), the analysis worker, the views and one page per study
```

- **core** holds everything that computes. `core/project.py` is the project (`Project`: the vehicle, the variants
  with their cameras and sensors, the libraries, `analysis`: one settings dictionary per study) and the `.vantage`
  file. `core/analysis.py` is the engine (`Engine.analyse(project)`: occlusion cube maps, coverage, seams), which
  caches by content so a moved camera recomputes only what it changes. Each study is a module of its own
  (`power.py`, `gnss.py`, `critical.py` …). Nothing in core imports `vantage.ui`, so batch mode, the validation
  suite, the edge watchdog and the tests use it without a window. A test holds this
  (`tests/test_r18_followthrough.py`): every module of `vantage.core` is imported in a process where `vantage.ui`,
  `vantage.assistant`, `vantage.mcp` and `PyQt6` cannot be, and every import statement in core, also one inside a
  function, is checked against two short lists in that test (`E_LAZY_UPPER`: modules that still reach into a layer
  above inside a function, none now; `E_LAZY_QT`: the modules that use Qt inside a function for a PDF, a picture or
  a remembered folder). The lists may only shrink. Where core needs something the layer above owns, that layer hands
  it over or the piece moves down: `core.automation.register_font_loader` is called by `ui/theme.py` when it is
  imported (`ensure_app` loads the font files itself until then); the design log's entries are core's own
  (`core/design_log.py`, which `assistant/memory.py` re-exports), because accepting a design option writes them;
  and the palette tables and colour maths are `core/colormaps.py` (re-exported by `ui/colormaps.py`), because the
  rig-perception study draws its region maps with them.
- **ui** shows and edits. `ui/store.py` has the `ProjectStore` (every change is one undoable step and announces which
  part of the project changed) and the `AnalysisController` (runs the engine on a worker thread with a snapshot of
  the project). `ui/mainwindow.py` builds the window and imports a page the first time it is shown
  (`PAGE_CLASSES`); the pages are in `ui/workspaces/`, the dialogs in `ui/dialogs/`, the 3D view in
  `ui/viewport3d.py` and `ui/render_gl.py`.
- **assistant** has no Qt either: the providers (`providers.py`, `claude.py`), the tools a model may call
  (`tools.py`, `rig_tools.py`, `copilot_tools.py`), the Copilot that plans and runs studies after the user approves
  (`copilot.py` and its parts `copilot_*.py`), the design log (`memory.py`) and the page guides (`page_guide.py`). The window drives it from a
  worker thread (`ui/assistant.py` and its parts `ui/assistant_*.py`, see
  [Split modules](#split-modules-and-their-public-faces)); a change a model proposes is applied by the store as one
  undo step.
- **mcp** is the same surface for an outside client: `server.py` speaks the protocol on stdio, `service.py` holds
  the tools, `edits.py` turns changes into operations, `session.py` is either the open window (through
  `ui/mcp_bridge.py`) or a project file, `jobs.py` runs long work in the background.
- **sim** is what talks to a simulator. `carla_bridge.py` (with its parts `carla_*.py`) runs in CARLA's own Python, so
  it imports only the few Qt-free core modules the bundle ships as plain files; `server.py` starts it and reads its
  report; `live.py` serves a simulated rig as camera streams; `sumo_cosim.py` adds SUMO traffic. The contract is
  [simulator-bridge.md](simulator-bridge.md).
- **lab** is a small self-hosted server (`python -m vantage.lab`): `store.py` keeps published projects and records
  on disk, `server.py` is the HTTP API, `client.py` is what the app and batch mode call.

### How a study flows from settings to page to export

Take the power budget (`core/power.py`); every study follows the same path, which is also the list of places to
touch when adding one.

1. **Settings.** A dataclass (`PowerSettings`) with `to_dict` / `from_dict`; `from_dict` accepts anything a file
   may hold and clamps it. The settings live in the project at `project.analysis.power`, so they are saved with the
   project, copied with a snapshot and covered by undo. `docs/project-format.md` names every key (a test checks).
2. **Run.** `run(project, engine=None, settings=None, variant=None, progress=None, cancel=None)` returns a result
   object (`PowerResult`): no Qt, no globals, the same output for the same input (seeded where it samples).
   Expensive studies cache the result on a key of exactly what they read (`core/cache.py`).
3. **Issues.** `issues(project, vg=None)` returns the study's problems for the Issues list. It is called on every
   edit (`core/rules.py` collects all studies), so it must be cheap: a few milliseconds, or from the cache only.
4. **Page.** `ui/workspaces/power_ws.py` has the page (`PowerPage`), registered in `mainwindow.PAGE_CLASSES` and
   reached from the Analysis menu. A field the user edits goes through the store as one undoable edit of
   `project.analysis.power`; the store's change signal makes the page run the study again (long ones on a worker
   thread with progress and cancel) and draw the result. The page keeps no result the project does not imply.
   New pages build on `ui/pagebase.py` (`PageBase`, or `SyncPage` for a study of milliseconds): the page says
   which sections of the project its result reads and how to compute, show and export it, and the base does the
   snapshot, the worker thread (through the window's job list, `ui/jobs.py`), the out-of-date badge and the
   footer with Run, Cancel and Export. Older pages do the same by hand.
5. **Documents.** `summary(result)` is the short dictionary the assistant and MCP tools return; `to_doc(result,
   project)` is the full JSON document with a provenance block (`core/provenance.py`: versions, content hashes,
   seeds); `files(result, project)` lists `(name, bytes)` and `export(result, project, folder)` writes them.
6. **Export.** `core/exporters.py` lists the study as an `ExportFormat` (File ▸ Export and `--export`), built from
   `files()`. Batch mode (`vantage/batch.py`) has the study's flag (`--power-budget OUT.json`) and its exit code.
7. **Everything else that knows the study by name:** the study registry (`core/studies.py`, described under
   [Shared pieces of the core](#shared-pieces-of-the-core)), requirement metrics (`core/requirements.py`: what "the rig
   must …" can be checked against), the assistant's and the MCP server's tools, the page guide, the self-test's
   page list, and `packaging/release.py` (the PyInstaller spec collects the page's module, which nothing imports
   statically). The wiring tests (`tests/test_round14_wiring.py`, `tests/test_round17_wiring.py`) fail when one of
   these is missing for a new study.

Since round 18 a new study registers in three small tables instead of editing `batch.py`, `exporters.py` and
`assistant/tools.py`: a row in `vantage/batch18.py` (`OPTIONS`: the flag, its argparse keywords and the
`module:function` that runs it, or the flag it modifies), a row in `core/exporters18.py` (`FORMATS18`: the study's
module, which provides `export_names`, `run`, `files` and optionally `export_preview`) and a function with its row in
`assistant/r18_tools.py` (offered over MCP too). With them go the decisions the security tests ask for
(`mcp/batchrun.py` `ALLOW` or `DENY`, `mcp/service.py` `HINTS`), the entry in `core/studies.py`, and `ISSUES18` in
`core/rules.py` when the study has `issues()`. `core/resolution.py` is the first study wired this way.

What follows from those decisions for a new tool, with nothing more to write (`tests/test_r18_mcp_features.py`):
its consent group (`mcp.service.group`: from `HINTS`, the assistant catalogue's `kind` and the registry), whether
`--read-only` lists it, and whether the compact tool profile folds it into `get_studies` (a registry study's `tool`
that only reads and takes nothing but `variant`, `cursor`, `limit`). A reader named `get_<name>` is also
`vantage://study/<name>`: name a tool that is not about the project otherwise. A tool that returns a list which can
grow takes `**paging.PARAMS(default)` and returns `paging.paged(doc, key, rows, cursor, limit, default)`
(`assistant/paging.py`: `total`, `next_cursor`, a fixed order); never slice a result without a count and a way to
the rest. Free text from a project, a file or a server inside a result goes through
`assistant.agent.fence_untrusted`; a paid model call is bracketed by `ledger.check()` before it is sent and
`ledger.record_usage()` after (`assistant/ledger.py`), with prices only in `assistant/providers.py`.

### The page base of the window

A study page is built on `PageBase` (`vantage/ui/pagebase.py`), or on `SyncPage` when its study takes a few
milliseconds. The page declares what its result reads and how to work it out; the base owns what pages used to copy
from each other: the splitter with a scrolling side panel and a footer (status, the out-of-date badge, Run, Cancel,
Export), the key of a result, the generation counter, the worker thread, the run when the page shows, the reset when
another project is opened, the theme, and connections that are dropped when the window closes.

```python
from ..pagebase import PageBase, Section as S, study

class MyPage(PageBase):
    title = 'My study'
    blurb = 'One or two plain sentences.'
    depends = {S.VARIANT, S.LIBRARY, study('perception')}   # the project sections the result reads
    settings_key = 'my_study'                               # project.analysis.my_study (or study_id = '<its id in
                                                            # core.studies>': the slot comes from the registry)

    def build_side(self, lay): ...                          # the settings (ui.widgets.Section rows)
    def build_main(self): return widget                     # or a list of widgets: one splitter pane each
    def sync_settings(self): ...                            # fields <- stored settings
    def compute(self, snapshot, engine, progress, cancel):  # worker thread: no widgets, nothing off the store
        return MY.run(snapshot, engine, settings=MY.settings_of(snapshot), progress=progress, cancel=cancel)
    def show_result(self, result): ...                      # main thread; None before the first run
    def write_export(self, result, folder): return MY.export(result, self.ctx.store.project, folder)
```

- **Staleness.** A result is kept with the key it was worked out for. The default key is
  `store.design_key(depends)` plus the study's settings; a page whose core module has a `cache_key(project)` returns
  that from `key()`. `page.stale` (and `is_stale()`) is true when the key of the project as it is differs, and then
  the badge is up: there is no way to show a result of another design unmarked. Do not keep a `_dirty` flag, a
  `_for` key or a comparison with `store.revision` in a page. `design_key` always includes the project generation
  and the active variant, so a study that reads nothing of the design (a list of files, a fleet) needs its own
  `key()`; and it is the same before an edit and after its undo, for every section.
- **Sections.** `store.Section` names the parts of a project (`Section.VARIANT == 'variant'`: the old strings still
  work). A study saves its settings with `page.edit_settings(new_dict, text)`, which is
  `store.edit_study(key, fn, text)`: listeners hear `study:<key>`, not `analysis`, so the coverage analysis does not
  run again (`store.COVERAGE_SECTIONS` lists what it reads; after any other change only the Issues list is collected
  again, `AnalysisController.request_issues()`), and only the pages that depend on that study wake up.
  `store.edit('analysis', …)` still works for pages not converted yet.
- **Jobs.** `window.jobman` (`vantage/ui/jobs.py`, `JobManager`) runs every background job: `start(title, fn,
  on_done, on_failed, kind=, owner=, lane=, bound=)`. A job is bound to the project it started on and dropped when
  another is opened; jobs of one `lane` run one at a time (or a few: `set_lane_limit(lane, n)`); each can be
  cancelled alone; the status bar lists them and the job centre shows them all (Window ▸ Jobs).
  `window.run_job(kind, title, fn, on_done, on_failed)` is the older entry on top of it (not bound unless
  `bound=True`). Do not start a `threading.Thread` from a page.
- **Signals.** Connect to anything that outlives the page (the store, the analysis, `THEME`, a controller on the
  context) with `self.listen(signal, self.bound_method)`, never with a lambda: `shutdown()` disconnects them, and the
  window calls it from `teardown()` when it closes (`closeEvent`, `deleteLater()`).
- **Size.** A `PageBase` page scrolls when the window is smaller than its content; the main window no longer forces
  its size policy to Ignored (it still does for the other pages). The side panel is never narrower than its
  settings need: `side_min_width`, the content's own minimum, and what the widest `Section` row needs (a row does
  not pass its minimum on, so the base asks each row's layout), up to 560 px, past which it scrolls sideways.
- **Hooks.** Besides `compute`, `show_result`, `describe`, `running_text`, `on_current`, `engine_for` and `key`:
  `progress_text(frac, text)` (the status line while the run reports progress; by default the text the study
  reports), `on_result(result)` (arrived, not yet held or drawn), `on_done(result)` (held and drawn),
  `on_project_replaced()`, `on_theme_changed()`, `extra_busy()` (other work of the page that Cancel should stop),
  `should_auto()` (does the page run by itself now: default the class's `auto`).
  Override these, not the private methods (`_progress`, `_done`, `_project_replaced`, `_theme_changed`,
  `_on_maybe_stale`), which older pages still override and which keep working.
- **Class attributes** added in round 18: `restart_on_run` (below), `stale_delay_ms` (the look at an edit waits
  that long: a table cell finishes committing first; the badge follows at once), `display_keys` (settings that only
  change how the result is drawn: an edit of one redraws and does not mark the result out of date; default `key()`
  with `depends` only).
- **Run while a run is in progress.** One rule: the Run button is disabled until the run ends or is cancelled
  (Cancel is beside it). A page that sets `restart_on_run = True` keeps Run enabled, and a click abandons the run
  and starts again. `run()` called by code (the page's own run after an edit) always restarts.
- **Calls a page or another module makes.** `drop_result()` (forget what is held), `take_result(result, key=None)`
  (show a result made elsewhere for the project as it is, as the page's own), `run_now()` (the study on the calling
  thread, back when the result is in: tests and scripts), `run_in_lane(lane)` (the run queued in a JobManager lane:
  the study dashboard), `fit_footer()` (after showing or hiding a footer button of the page's own),
  `start_extra(title, fn, on_done, on_failed)` (a second job of the page: Cancel, `shutdown()` and another project
  being opened look after it) and `cancel_extra()`.
- **Helpers for a page with its own shell.** `pagebase.settings_panel(body, footer)` returns the side panel the
  base builds for itself (scrolling settings as wide as they need, a footer outside what scrolls);
  `pagebase.scrolling(widget)` is the scroll area of a main pane. A wrapped paragraph above a fixed-height widget is
  a `ui.widgets.Note`, which asks for the height its words take (a wrapped `QLabel` asks for a line or two).
- **A failed run** shows a red line with the error and a Copy button (the whole traceback) above the footer's
  buttons until the next run, on every page; a run started by hand also says so in the status bar, and the job
  centre keeps the failed job. No message box.
- **Reserved names.** Every method of `PageBase` and `SyncPage` (`pagebase.RESERVED`) is a name a page must not
  give to an attribute: `self._shown = False` made `showEvent` fail with a printed `TypeError` and the page never
  ran. The base raises a `TypeError` naming the attribute when the page is built.

`tests/test_r18_pagebase.py` shows how a page is tested without a window (`DemoPage`).

### The window's own parts

- **Study dashboard** (`vantage/ui/dashboard.py`, the page `dashboard` in `mainwindow.WINDOW_PAGES`).
  `study_state(study, project, window, runner)` is the one function that decides a study's state (never, current,
  stale, queued, running, failed) without computing anything: the study's page when it is a `PageBase`
  (`busy`, `error`, `result`, `stale`), else `page_guide.page_state`, else the module's `cached` piece when it is a
  pure look-up (`lookup_only`), else what the `StudyRunner` holds. `needs_you(study, guide)` gives the reason a
  study never starts from the dashboard (CARLA, a recording, a download, the user's own command: `NEEDS_YOU`, the
  registry's `needs`, the page guide's `long` and unmet needs). `StudyRunner.queue(ids)` starts the rest in
  dependency order (`run_order`), a `PageBase` page through `run_in_lane('studies')` (the lane runs
  `LANE_LIMIT` = 2 at a time: `JobManager.set_lane_limit`). **A new study appears in the dashboard by being in
  `core.studies._TABLE`.** Give it a page by adding the page class to `mainwindow.PAGE_CLASSES` (built on
  `PageBase`), a `Guide` in `assistant/page_guide.py`, and `page='<page id>'` (the default is the study's id) in
  its table entry: Open, the state, the summary and Run are then the page's. A study that must not start
  unattended goes into `dashboard.NEEDS_YOU` with its reason.
- **Job centre** (`vantage/ui/jobcentre.py`). `JobCentre` lists `JobManager.jobs` and `.history`;
  `ExternalJobs.poll()` adds the work that still runs outside the manager, found by the page guide's `busy` flags.
  A page that starts its work with `self.jobs.start(..., owner=self)` (or is a `PageBase`) is listed with progress
  and Cancel for free.
- **Compact layout** (`vantage/ui/compact.py`): `CompactLayout` on `window.compact`; `window.set_compact_mode('auto' |
  'on' | 'off')`. It only rearranges what the window owns (docks as tabs, the bottom panel as a row of tabs, the
  toolbar and the status bar); pages are not told. The 3D view's legend card keeps a state of its own while compact
  (`view/hud_open_compact`, folded at first: `MainScene._hud_key`).
- **Round 18's pages** (`vantage/ui/pages18.py`, one table like `pages17.py`: key = the study's id, module, class,
  label, core, menu and the action it follows there, text, icon, tip). The window, the assistant's page labels and
  study tables, the page guide (`assistant/page_guide18.py`) and the packaging's page list read it. Their shared
  parts: `ui/gridmap.py` (`GridMap`: a study's figure or classes on its ground grid in plan view, with boxes and the
  car's outline) and `ui/workspaces/common18.py` (`table`, `fill`, `Findings`, `Notice`, `LineChart`, `PointCloud`,
  `basis_word`). A plan's result reaches a page built on the base through `PageBase.take_result` alone
  (`assistant_runner.BASE_KINDS`).
- **MCP consent in the window** (`vantage/ui/mcp_consent_prefs.py`, the Preferences tab "Claude (MCP)"): the boxes
  read `mcp.consent.stored()` and write `mcp.session.set_consent()` on OK only.
- **First-run tour** (`vantage/ui/tour.py`): `STEPS` is a tuple of `Step(key, title, text, target, prepare)`;
  `target(window)` returns the widget (or `(widget, rect)`) to point at, or `None` to leave the step out. Only
  `vantage.app` calls `window.offer_tour()`.
- **Side by side** (`vantage/ui/compare_pair.py`): `diff_cells`, `metric_rows`, `pose_rows` and `study_rows` are
  plain functions on results and variants; `PairView` draws them from `ComparePage.results`.

### Split modules and their public faces

Five modules had grown past 3,000 lines and were split in round 18 by what changes together. Each keeps its name
and stays the **face**: it imports its **parts** (sibling modules) and re-exports every name it had, so
`from vantage.batch import run`, `vantage.sim.carla_bridge.Bridge`, `from vantage.core.exporters import export`, `vantage.assistant.copilot.sign` and `vantage.ui.assistant.AssistantPanel` work as
before, and so does everything that reads or patches a name on the face.

| Face | What stays in it | Parts, lowest first |
|---|---|---|
| `vantage/batch.py` | `run`, `_run`, `_run_plan`, `reproduce` | `batch_common` (writing a document with provenance, stamping, loading the project), `batch_basic` (the first options' documents, install check, calibration import, `--experiment`, `--validate`), `batch_carla` (the CARLA options), `batch14` (round 14's studies, beside `batch17` and `batch18`), `batch_args` (`add_arguments`, `parser`, `wanted`, `_GOES_WITH`), `batch_reproduce` |
| `vantage/sim/carla_bridge.py` | `Bridge.__init__`, `run`, `_run`, `_loop`, `_tidy`; the watchdog, `tidy_server`, the command line, `RENDER_BUDGET_MPX` | `carla_base` (constants, frame conversions, writers), `carla_inputs` (`clean_*`, `load_rig`, `plan`), then one mixin of `Bridge` each with the functions it owns: `carla_faults`, `carla_exposure`, `carla_scene` (with `Scenario`), `carla_sensors`, `carla_recording`, `carla_truth` |
| `vantage/ui/assistant.py` | `AssistantPanel` | `assistant_text` (suggestions, slash commands, `PAGES`, `md_to_html`), `assistant_runner` (`PlanRunner`), `assistant_controller` (`AssistantController`), `assistant_widgets`, `assistant_recs` (recommendations, next steps), `assistant_cards`, `assistant_dialogs`, `assistant_chat` (turns, composer), `assistant_prefs` |
| `vantage/core/exporters.py` | the registry (`GROUPS`, `FORMATS` with round 17's and 18's rows appended in the same order, `format_by_id`) and the dispatch: `_now`, `_context`, `_render`, `_render_files`, `preview`, `export` | `exporters_base` (`ExportOptions`, `ExportFormat`, number formats, the camera model, `_Ctx`), `exporters_names` (the study formats' file lists), `exporters_rig` (extrinsics, OpenCV, URDF, launch, Jetson), `exporters_datasets` (nuScenes, KITTI, camera_info, Kalibr and their lens fits), `exporters_cad` (DXF, STEP), `exporters_report` (the HTML report), `exporters_pdf` (the mount sheet and the PDF report; Qt inside functions only), `exporters_surround` (bird's-eye tables, bowl, guidelines, images, the first study documents) |
| `vantage/assistant/copilot.py` | building and checking a step (`resolve_step`, `build`, `edit_value`, `check_step`, `revalidate` and the checks that read the free memory or look for CARLA), this computer's approvals (`machine_key`, `sign`, `signed_here`, `intact`, `approval_state`, `verify`, `record`, `reapprove`, `approve`), `gate`, `run_study_kind`, `offline_plan` | `copilot_base` (schemas, kinds, `LIMITS_DOC`, flat keys, canonical JSON), `copilot_study` (round 14's studies as plan kinds), `copilot_values` (defaults, cleaning, values in words, unused settings, meaning), `copilot_plan` (`Step`, `Plan`, their hashes, `for_model`), `copilot_checks` (the other checks and estimates), `copilot_runs` (run files and the headless study runners), `copilot_planner` (the deterministic planner) |

The rules, which `tests/test_r18_split.py` enforces:

- A part imports only from parts below it and **never from its face**. For the bridge this is more than tidiness:
  `python -m vantage.sim.carla_bridge` runs the face as `__main__`, and a part importing
  `vantage.sim.carla_bridge` would load a second copy of it.
- New code goes into the part it belongs to; the face then re-exports the name only if something outside uses it.
  A new batch option still registers in `batch18.py`'s table, not in `batch_args.py`.
- **A name that is changed on the face must be read through the face.** `monkeypatch.setattr(batch, 'x', …)` or
  `CB.RENDER_BUDGET_MPX = …` rebinds the face's global only: a function that moved to a part and reads its own
  module's `x` would not see it. So keep such a name in the same module as every function that reads it at call
  time (as `RENDER_BUDGET_MPX` with `parser()`), or patch the part. Before moving a function, search `tests/` for
  patches of the names it reads. The same holds for the callers of such a function: tests replace
  `exporters._now`, `copilot.mem_available_gb`, `copilot._key_path` and `copilot._carla_root_found`, so those, the
  functions that read them and the functions that call those stay in the faces.
- Tests that read a face's source text (`tests/test_hardening_cli.py` reads `batch.py` and `copilot.py`) have a twin
  in `tests/test_r18_split.py` that reads the parts; the determinism audit in `tests/test_provenance.py` lists files
  by path (a plan's `uuid4` id is in `copilot_plan.py`, the signing key's `token_hex` stays in `copilot.py`).
- In `carla_bridge.py` the parts are imported below the block that masks SIGINT and SIGTERM, because every part
  imports numpy and numpy's BLAS threads must inherit the mask.
- The bridge's mixins (`BridgeFaults`, `BridgeSensors` …) hold methods only; all state is set in `Bridge.__init__`,
  and no method name appears in two of them, so the order of the bases decides nothing.
- Ceilings: 1,100 lines for `batch.py`, 1,200 for `carla_bridge.py`, 800 for `ui/assistant.py`, 1,100 for
  `core/exporters.py`, 1,000 for `assistant/copilot.py`, 1,200 for any part. Past a ceiling, split by what changes
  together; do not raise the number.

The export formats keep their order (`tests/test_r18_split.py` holds the list): the Export page and `--export`
list them in `FORMATS`'s order.

## Layout

```
vantage/core   engine: lens models, mesh, loaders, body generator, occlusion, analysis, tolerance, optimiser,
               targets, photos, rules, exporters (and its parts exporters_*), project model, synthetic captures
               (synth), installation check (install), joint extrinsic solve (joint), unit lens calibration
               (calib), stitching,
               exposure balancing and remap tables (stitch), 3D surround-view bowl (bowl), camera visibility
               (visibility), load cases, image sources (capture), stream passwords (credentials), perception
               range (perception), rig parts (rig), live stream health and drift (rig_health), lidar and radar
               library and geometry (sensors), lidar and radar coverage (sensor_coverage), sync and timing plan
               (timing), recording budget (recording), housings as camera occluders (housings), as-built
               check against a recording (asbuilt), suspension and loads (suspension), road primitives and
               body motion (terrain), critical targets and mounting envelopes (critical), materials, radar
               through the fascia and glass (materials), windscreen wipers (wipers), weather and night
               (weather), cable routing and link limits (harness), calibration observability
               (observability), regenerating exports and running the user's checks (automation), designed
               experiments and sensitivity (experiments), provenance blocks and reproducing results
               (provenance), the rig as a simulator needs it (simrig), CARLA's ground truth (groundtruth), the
               detector and its evaluation (detection, detection_eval), simulation campaigns (simcampaign),
               critical targets in CARLA (critical_carla), the live rig's app side (carla_live), and the rest of
               the studies (gnss, power,
               exposure, brackets, dataset, drivescene, rosbag, lidar_calib, drivelog, fleet, requirements);
               the studies' shared result cache (cache) and the table of every study (studies)
vantage/validation  the validation suite: every model against independent references, the report (`--validate`)
vantage/sim    the CARLA bridge, run in CARLA's own Python (carla_bridge: Bridge's flow and the command line; its
               parts carla_base, carla_inputs, carla_faults, carla_exposure, carla_scene, carla_sensors,
               carla_recording, carla_truth; record, frames, tonemap), the live rig server (live) and the server
               (server)
vantage/runtime  reference bird's-eye stitchers shipped with the remap tables (C++17, Python)
vantage/batch  command-line batch mode: the dispatchers (run, _run, _run_plan, reproduce); its parts batch_common
               (what every runner uses), batch_basic (the first options' documents), batch_carla (the CARLA
               options), batch14, batch17, batch18 (one module per round of studies), batch_args (every option,
               modifiers) and batch_reproduce
vantage/mcp    the MCP server for Claude (server, the tools: service, changes as operations: edits, a window or a
               file: session); the window's side is vantage/ui/mcp_bridge
vantage/selftest  --self-test: checks an installation (analysis, exports, cameras, bags, plugins, OpenGL, every page)
                  without a window
vantage/sysenv  the environment for system programs started from the bundle (GStreamer, ffmpeg, desktop tools)
vantage/assistant  the design assistant and the Copilot (providers, tools, plans, the design log, page guides); no Qt
vantage/lab    the lab server (python -m vantage.lab): a team's projects, fleet records and perception records
vantage/edge   the edge watchdog (python -m vantage.edge): stream health and knocked cameras on the car's computer
vantage/workdir  the working folder: where datasets and exports of unsaved projects go
vantage/desktop  the desktop entry and icon (install, uninstall)
vantage/ui     Qt UI: main window, docks, viewports (render_gl: the shader renderer), plan views, camera images,
               charts, dialogs, workspaces, the bowl controller; the Assistant dock (assistant: the panel; its
               parts assistant_text, assistant_runner, assistant_controller, assistant_widgets, assistant_recs,
               assistant_cards, assistant_dialogs, assistant_chat, assistant_prefs)
tests/         pytest suites (tests/fake_carla: a fake carla module for the bridge's tests; tests/fake_sumo; fake_groq.py
               and fake_anthropic.py: local stand-ins for the assistant's providers; conftest.py: throw-away settings)
docs/          the user guide (user-guide.md, generated from site/guide.html), the .vantage project format
               (project-format.md) and its JSON Schema; the simulator bridge contract (simulator-bridge.md) and its schemas
site/          the website: index, the guide (guide.html), docs, the technical reference (methods.html) and the published validation report
packaging/     PyInstaller spec, build script, icons, Linux install scripts and desktop entry,
               the Windows installer script (Inno Setup, kept but not built); .github/workflows/build.yml builds the
               Linux bundles on GitHub; .github/workflows/test.yml runs ruff and the tests
```

## Shared pieces of the core

**Result caches (`vantage/core/cache.py`).** A study that keeps results uses `ResultCache(keep=N)`: the last N results
by key, least recently used dropped first, safe from several threads. `get`, `put`, `pop` and `clear` are single
steps; `get_or_compute(key, compute)` returns the stored result or runs `compute()` once, and a second thread asking
for the same key meanwhile waits for that run instead of starting its own (a `None` result, which is what a cancelled
study returns, is not stored). Do not write a module-level dictionary with its own lock and trimming loop.

A study's `cache_key()` hashes what the study reads: `digest(doc)` is the sha256 of a JSON-like document, and
`design_key(project, variant=None, extra=())` covers the design (the variant, each camera's module, lens and
calibration, the sensor models, the body mesh by content, the rig, the housings, the obstacles) plus whatever the
study adds in `extra` (its schema, its settings, the settings of the studies it reads). A key that cannot be computed
for a half-built project goes through `safe_key(fn, …)`: it gives `None` (nothing cached) and logs the failure on the
logger `vantage.cache` at debug level with the traceback, so a bug in a key is visible once that logger is switched
on (`logging.basicConfig(level=logging.DEBUG)`, or a handler on `logging.getLogger('vantage.cache')`).

**Errors that are caught.** An `except Exception:` that carries on says why on the same line, and catches the
narrowest error that can occur where that is known (a missing optional library is `ImportError`, a project without a
body `AttributeError`). Where carrying on changes what the user gets (a study that reads another study and goes on
without it, a callback that fails on every frame), the handler logs through the module's logger
(`logging.getLogger(__name__)`) with the traceback: at warning level when a figure or a finding is affected (the
standard library prints warnings to stderr without any set-up), at debug level for a nicety. A test
(`test_every_silent_handler_says_why`) fails on a new bare `except Exception: pass` without a reason.

**The study registry (`vantage/core/studies.py`).** Every study is described once: its id (the page's id where it has
a page), label, core module, the `project.analysis` slot of its settings, and the names the other tables use for it
(the Copilot's plan kinds, `run_study`'s studies, the `get_<name>` tools) as aliases. The description looks the
module's functions up on first use, so importing the registry imports no study:

```python
from vantage.core import studies
s = studies.get('blind_volume')            # the same Study as studies.get('volume')
s.run, s.summary, s.to_doc, s.issues       # the module's own functions, None where it has none
s.settings(project)                        # the settings object, however the module spells it
s.call('run', project, engine, cancel=fn)  # drops the keywords this study's run does not take
studies.table()                            # plain rows, to build a table from
studies.problems()                         # {study: the pieces its module lacks}
```

A new study gets one entry in `studies._TABLE`; `tests/test_r18_core_registry.py` checks the table against the pages
(`ui/mainwindow.PAGE_CLASSES`, `ui/pages17.py`, `ui/pages18.py`), the page guide, the Copilot's tables and the tools, and fails when a
study loses a piece it had.

**The project format's version (`vantage/core/project.py`).** `FORMAT_VERSION` is the number `project.json` carries.
Add a field without touching it (readers ignore unknown keys and default missing ones). Raise it only for a change an
older reader would misread, and then add the step to `MIGRATIONS` (format *n* → a function that returns a format
*n* + 1 document and leaves the one it was given alone), a row to the table in `docs/project-format.md` and the field
to `docs/project.schema.json`. `Project.from_data` runs `check_shape` (a wrong-shaped part is a `ValueError` naming
it), then `migrate`; a newer format is refused. `Camera.from_dict` and `Sensor.from_dict` coerce their numbers and
name a bad field.

**Compute platforms (`vantage/core/platforms.py`).** Ports, link rates, the camera limit, the compute power and the
write rate come from the project's platform(s), never from a constant: `platforms.layout(project)` gives the units,
their deserializers and each port's unit; `project.max_cameras()` and `project.ecu.total_ports()` the limits
(`project.MAX_CAMERAS` is only the default platform's 8 and the colour slots). A library platform's figure carries
its basis (`datasheet: source` or `assumed: why`); see [compute-platforms.md](compute-platforms.md).

**Rotations (`vantage/core/mathutil.py`).** `rot_x`, `rot_y` and `rot_z` take radians; `vantage/sim/frames.py` has
functions of the same names that take degrees. New code uses the helpers that say their unit: `rot_x_deg`,
`rot_y_deg`, `rot_z_deg` (one angle or an array of angles), `rot_zyx_deg` (arrays of yaw, pitch, roll),
`rotvec_to_matrix` and `matrix_to_rotvec` (rotation vectors in radians, one or many).

**Occlusion maps and plan masks (`vantage/core/occlusion.py`, `vantage/core/mesh.py`).** What blocks a camera is
looked up in a cube map per camera position: 6 faces of 256 × 256 texels, each with the distance to the first body or
rig triangle along the ray through the texel's centre. `build_cube(geom, pos)` rasterises it with numpy and a depth
test per texel (`build_cube_zbuffer`), so triangles that cross are ordered correctly; a triangle's outline, one texel
wide, also covers the texels it passes through, which keeps silhouettes on the safe side and parts thinner than a
texel in the map. `Mesh.plan_mask` (the cells under the body, for the ROI and the sensor coverage's outline) uses
`mesh.raster_mask`: every cell a triangle reaches into, exactly. A polygon ROI is filled by `analysis._poly_mask`, an
even-odd scanline fill in numpy (the cells whose centre is inside; it differs from the QPainter fill it replaced only
in cells whose centre lies within 1/128 of a cell of the outline, where QPainter's 1/64-cell rounding decided).
None of them uses Qt or a lock, so the coverage analysis runs without PyQt6 installed and worker threads build maps
side by side; `Engine.cubes` (a `CubeCache`) keeps the maps by geometry and exact position.

**Objects with an extent and other occluders (`vantage/core/extent.py`, `vantage/core/traffic_occlusion.py`).**
`perception.object_pixels(..., extent=)` takes an `ExtentSettings`: when it is on, an object is judged by a grid of
samples over it instead of by its centre ray (`extent.visibility`; one cube lookup for all samples, and a pooled
copy of the map, kept on the cube, that answers objects with nothing near them exactly without sampling). It is off
unless a study's settings switch it on ([docs/extent-occlusion.md](extent-occlusion.md)). To put further occluders
into a study, do not write another visibility test: wrap the engine as `traffic_occlusion.SceneEngine` does. It
hands out the engine's cube maps with extra solids (`core.housings.Housing` boxes) composited in by
`traffic_occlusion.scene_cube` (`housings.layer`, `occlusion.composite`, the nearer surface kept), and anything that
takes an engine (`perception.analyse`) or a cube map (`analysis.eval_points`, `sensor_coverage.lidar_view`) then sees
them.

The QPainter rasterisers used until 0.10.0 are kept for comparison: `VANTAGE_OCCLUSION=painter` in the environment
makes `build_cube` and `Mesh.plan_mask` use them (`build_cube_painter`, `Mesh._plan_mask_painter`; one painter at a
time). They differ from the numpy ones where the painter was wrong: it drew triangles far to near, which cannot order
triangles that cross (the nearer one was painted over in up to 0.5 % of the texels of a sample camera), and its pen
ran one cell past some corners of the body's plan (19 of the sample's 2,808 body cells are cells no triangle
touches). `tests/test_r18_occlusion.py` holds both against exact ray casts and cell-by-cell overlap tests.

**The guide and the website (`packaging/make_site.py`).** `docs/user-guide.md` is the source of the website's guide:
edit the Markdown, then run `python3 packaging/make_site.py`, which writes `site/guide.html` inside the page shell
kept in `packaging/site_templates/guide.html`. Never edit `site/guide.html` by hand. The script needs only Python's
standard library and reads a subset of GitHub's Markdown: headings, paragraphs, nested lists, tables, fenced code,
block quotes (drawn as callouts; `> [!WARNING]` gives the warning colour), inline code, bold, italic, links, images
and raw HTML such as `<kbd>`. An image alone in a paragraph, followed by a paragraph in italics, becomes a figure
with its caption, and the image's size is read from the file in `site/`. Three comment lines carry what Markdown
cannot say:

```markdown
<!-- site:toc-group Tutorial: the sample rig -->           starts a group in the page's contents
<!-- site:section t-open | 1 · Open the sample -->          the next heading's anchor, and its label in the contents
<!-- site:steps -->                                         the next list is drawn as numbered cards
```

A `## ` heading without a `site:section` line still gets an anchor (the one GitHub gives it) and an entry in the
contents. Links to the site's own pages are written in full (`https://sherin-sef-ai.github.io/Vantage/docs.html#batch`)
so they work on GitHub, and become relative on the site; links to other files in `docs/` point to GitHub.

`python3 packaging/make_site.py --check` writes nothing and fails when `site/guide.html` is out of date. It also
fails when `site/docs.html`, which is still written by hand, and the Markdown in `docs/` disagree on a tracked fact:
the release's version, the oldest Python, the platform statement, the counts of camera modules, lenses, vehicles, MCP
tools and validation checks, and the options of batch mode (an option named in `docs/command-line.md` must be named
in `docs.html#batch`, and the other way round). The facts and their places are listed in
`packaging/site_templates/docs_facts.json`; `--facts` prints what each place says. `tests/test_r18_docs.py` runs the
same check, and checks that every link to an anchor of the guide, from any page or document, finds it.

Fonts: IBM Plex Sans and IBM Plex Mono, SIL Open Font License 1.1 (`vantage/resources/fonts`).
