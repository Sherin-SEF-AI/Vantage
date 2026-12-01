# Contributing to Vantage

Thank you for helping. Bug reports, fixes, new sensor and camera models, documentation and tests are all welcome.
This page is the short version; [docs/development.md](docs/development.md) has the architecture, the layout of the
code and what the tests cover.

By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md). Security problems are reported privately:
see [SECURITY.md](SECURITY.md).

## Before you start

- **A bug:** open an issue with the bug template (the version, the steps, the project file or "the sample shows it
  too"). A wrong figure is a bug: say which figure and what you believe it should be.
- **A larger change** (a new study, a new file format, a change to what the app reports): open an issue first and
  describe it, so the approach is agreed before you write it.
- **A small fix:** a pull request is enough.

Vantage is licensed GPL-3.0-or-later (the reference stitchers in `vantage/runtime` are Apache-2.0); contributions
are accepted under the same licences.

## Set-up

Linux, Python 3.10 or newer.

```bash
git clone https://github.com/Sherin-SEF-AI/Vantage.git && cd Vantage
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[dev]" -c constraints.txt
python run_vantage.py                      # the window
python run_vantage.py --sample --analyse - # batch mode on the built-in sample
```

`.[dev]` installs the app's requirements plus pytest, pytest-xdist, ruff and hypothesis. `-c constraints.txt` keeps
every package at or below the version the downloadable bundles are tested with; leave it out to try newer releases.
Optional features have extras of their own (`.[dev,bags,terminal,keyring,claude,step,torch]`); their tests skip when
the module is not installed.

Qt needs its system libraries (on Ubuntu: `libegl1 libgl1 libxkbcommon0 libxcb-cursor0` and the other `libxcb-*`
packages `.github/workflows/test.yml` installs). The tests need no display: they run Qt offscreen.

## Running the tests

```bash
# the fast tier: what CI runs on every push and pull request
QT_QPA_PLATFORM=offscreen python -m pytest -q -m "not slow and not gui and not subprocess"

# the tests of what you touched (always), and the whole file's tests of every module you changed
QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_power.py
QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_power.py -k cable

# everything (about two hours, one file after the other; CI does this every night)
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

The fast tier is about 2,600 of the 3,700 tests and took 6 min 13 s in one process on a busy 24-core desktop
when it held 2,350 (measured November 2026); with pytest-xdist add `-n auto --dist loadfile`. It leaves out the window, child processes
and everything heavy, so also run the files of what you changed in full.

### The tiers

`pytest` with no `-m` runs every test. The markers (registered in `pyproject.toml`):

| Marker | A test gets it when | Leave it out with |
|---|---|---|
| `slow` | it is heavy by its own nature (more than about 3 seconds on the development machine): Monte Carlo runs, optimiser searches, large renders, a simulated drive end to end | `-m "not slow"` |
| `gui` | it builds the main window or any other Qt widget | `-m "not gui"` |
| `subprocess` | it starts another Python process (`sys.executable`) | `-m "not subprocess"` |
| `perf` | it asserts on wall-clock time | `-m "not perf"` |
| `release` | it checks that the version, the CHANGELOG, the docs and the release files agree | `-m "not release"` |

Mark a whole file with `pytestmark = pytest.mark.gui` (or a list of markers) below its imports when most of it
belongs to a tier, a single test with `@pytest.mark.slow` otherwise. A new test that is none of these lands in the
fast tier: keep it under a few seconds, or mark it.

### Timing assertions

Do not assert on wall-clock time when a count says the same thing: if the point is "the second call comes from the
cache", count the calls of the function behind the cache (`monkeypatch` a wrapper around it) and assert there were
none. Where the time itself is the point, mark the test `perf`, take the `perf_factor` fixture and multiply the
budget by it:

```python
@pytest.mark.perf
def test_issues_are_cheap(p, perf_factor):
    t0 = time.perf_counter()
    for _ in range(200):
        PW.issues(p)
    assert (time.perf_counter() - t0) / 200 < 0.005 * perf_factor
```

`perf_factor` is the environment variable `VANTAGE_PERF_FACTOR` (1 by default; CI sets 5; never below 1). On a slow
or busy machine: `VANTAGE_PERF_FACTOR=3 python -m pytest ...`.

### Running capped

Some test files need several gigabytes of memory and all the cores they can get. On a machine that is doing other
work (a training job, a simulator), run them under a memory limit, one file at a time, so a runaway test is stopped
instead of the machine:

```bash
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    env QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=4 \
    python -m pytest -q -p no:cacheprovider tests/test_power.py
```

`MemoryMax=2G` is enough for a handful of quick tests chosen with `-k`. The tests never touch your own settings,
keyring or API keys (`tests/conftest.py` points them at throw-away folders), never open a camera or a network
stream, and never need a GPU, CARLA or SUMO: those are replaced by stand-ins in `tests/`.

### Property-based tests

`tests/test_r18_properties.py` checks properties on generated input (a project's JSON survives a round trip; a
damaged mesh, bag or message ends in the reader's own error). With hypothesis installed the input is hypothesis's;
without it the same properties run on a fixed, seeded set. When hypothesis finds a failing input it prints it:
add that input as an ordinary test next to the fix.

## Style

- **Lint:** `ruff check .` must pass. It is a small baseline (`[tool.ruff]` in `pyproject.toml`): syntax valid for
  Python 3.10 and the pyflakes rules that find real bugs. There is no formatter, and the code base is not
  reformatted: do not reformat code you are not changing.
- **Layout:** lines up to 120 columns; match the file you edit.
- **Comments** say why, in plain English. User-facing text is plain and specific, in British spelling
  (colour, metre, optimise), without hype.
- **Determinism:** no unseeded randomness (`numpy.random.default_rng(seed)`, `random.Random(seed)`), no `uuid4` and
  no `hash()` for seeds or keys in anything a result depends on; the same input gives the same output, bit for bit.
  `tests/test_provenance.py` audits the sources for this.
- **Units and frames:** metres and degrees in the ISO 8855 vehicle frame (x forward, y left, z up, origin at the
  rear-axle centre on the ground); pitch is positive down.
- **Layers:** `vantage/core` imports no Qt widgets and nothing from `vantage/ui`; the window, batch mode, the
  assistant and the MCP server all call the same core functions.
- **Nothing commands hardware**, and nothing reads or prints credentials.

Optional, before each commit: `pip install pre-commit && pre-commit install` runs ruff and fixes trailing
whitespace and the final newline on the files you staged, and only those (`.pre-commit-config.yaml`).

## What a pull request needs

1. **Tests** for the change in `tests/`. A model is checked against something independent of it: a closed form, a
   hand calculation, a published table, or the tool that reads the file. A fixed bug gets a test that failed before
   the fix.
2. **The tests of every file you touched pass**, and the fast tier passes. Say in the pull request what you ran.
3. **Docs** where behaviour a user can see changed: `docs/user-guide.md`, `docs/command-line.md`,
   `docs/project-format.md` (every settings key is named there; a test checks), `docs/development.md`.
4. **A line for the CHANGELOG** in the pull request's description, in the user's words. The maintainers add it to
   `CHANGELOG.md` and set the version; please do not edit either.
5. **If a figure the app reports changes** (a coverage area, a range, a budget), say which, with before and after.

Adding a study touches several places (the settings, the page, the export, batch mode, the tools);
"How a study flows from settings to page to export" in [docs/development.md](docs/development.md#architecture)
lists them in order.
