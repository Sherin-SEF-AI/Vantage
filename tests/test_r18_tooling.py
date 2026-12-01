"""Round 18 tooling: the test tiers (markers registered and used as registered), the wall-clock factor, the test
workflow's shape (.github/workflows/test.yml), the lint baseline, and the tested upper bounds (constraints.txt and
pyproject.toml against the versions the bundles are built with). The files are read; nothing is installed or run."""
import ast
import glob
import os
import re
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIERS = ('slow', 'gui', 'subprocess', 'perf', 'release')
BUILTIN_MARKS = {'parametrize', 'skip', 'skipif', 'xfail', 'usefixtures', 'filterwarnings'}
FAST = 'not slow and not gui and not subprocess'

try:
    import tomllib
except ImportError:             # Python < 3.11
    tomllib = None


def _text(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as fh:
        return fh.read()


def _pyproject():
    if tomllib is None:
        pytest.skip('tomllib needs Python 3.11')
    return tomllib.loads(_text('pyproject.toml'))


def _test_files():
    return sorted(glob.glob(os.path.join(ROOT, 'tests', 'test_*.py')))


# =========================================================================== the tiers
def test_the_tier_markers_are_registered(request):
    registered = [m.split(':')[0].strip() for m in request.config.getini('markers')]
    for name in TIERS:
        assert name in registered, name
    doc = _pyproject()['tool']['pytest']['ini_options']
    assert [m.split(':')[0] for m in doc['markers']] == list(TIERS)
    assert all(len(m.split(':', 1)[1].strip()) > 20 for m in doc['markers'])        # each says what it means
    # the default run stays "everything": no -m, no deselection, no path filter in the configuration
    assert not {'addopts', 'testpaths', 'python_files'} & set(doc)


def _marks_used(path):
    """Every pytest.mark.<name> in a test file, from its syntax tree (so prose and strings do not count)."""
    out = set()
    for node in ast.walk(ast.parse(_text(path), path)):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and node.value.attr == 'mark' \
                and isinstance(node.value.value, ast.Name) and node.value.value.id == 'pytest':
            out.add(node.attr)
    return out


def test_every_marker_used_in_the_tests_is_a_known_one():
    """A misspelt tier (pytest.mark.slwo) would silently put a heavy test into the fast tier."""
    unknown = {}
    for path in _test_files():
        extra = _marks_used(path) - BUILTIN_MARKS - set(TIERS)
        if extra:
            unknown[os.path.basename(path)] = sorted(extra)
    assert not unknown, unknown


def _module_marks(path):
    """The tiers a module's `pytestmark = ...` line names."""
    for node in ast.parse(_text(path), path).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pytestmark' for t in node.targets):
            return {n.attr for n in ast.walk(node.value) if isinstance(n, ast.Attribute) and n.attr in TIERS}
    return set()


def test_the_fast_tier_is_a_real_share_of_the_suite():
    """The fast tier must stay meaningful: most test files have tests in it, and the engine's own tests are there.
    (A module-level pytestmark takes the whole file out; a marker on one test takes out that test.)"""
    files = _test_files()
    out = [f for f in files if _module_marks(f) & {'slow', 'gui', 'subprocess'}]
    assert len(files) - len(out) >= 0.6 * len(files), (len(files), len(out))
    for name in ('test_core.py', 'test_rosbag.py', 'test_loaders.py', 'test_sensors.py', 'test_timing.py',
                 'test_power.py', 'test_recording.py', 'test_exporters.py'):
        assert not _module_marks(os.path.join(ROOT, 'tests', name)) & {'slow', 'gui', 'subprocess'}, name
    # the window's own tests are GUI tests as a whole
    for name in ('test_gui.py', 'test_regressions_ui.py'):
        assert 'gui' in _module_marks(os.path.join(ROOT, 'tests', name)), name


# =========================================================================== the wall-clock factor
def test_perf_factor_is_the_environment_variable_never_below_one(perf_factor, monkeypatch):
    conftest = sys.modules.get('conftest')
    if conftest is None or not hasattr(conftest, '_perf_factor'):
        pytest.skip('conftest is not importable by name in this run')
    assert perf_factor == conftest.PERF_FACTOR >= 1.0
    for text, want in (('', 1.0), ('1', 1.0), ('5', 5.0), ('2.5', 2.5), ('0.2', 1.0), ('-3', 1.0), ('fast', 1.0),
                       ('nan', 1.0), ('inf', float('inf'))):
        monkeypatch.setenv('VANTAGE_PERF_FACTOR', text)
        assert conftest._perf_factor() == want, text
    monkeypatch.delenv('VANTAGE_PERF_FACTOR')
    assert conftest._perf_factor() == 1.0


def test_a_test_that_scales_its_budget_is_marked_perf():
    """`* perf_factor` in a test goes with @pytest.mark.perf (so `-m perf` and `-m "not perf"` mean something)."""
    missing = []
    for path in _test_files():
        if os.path.basename(path) == os.path.basename(__file__):
            continue
        tree = ast.parse(_text(path), path)
        module_perf = 'perf' in _module_marks(path)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith('test_'):
                continue
            if 'perf_factor' not in {a.arg for a in fn.args.args}:
                continue
            marked = any('perf' in ast.unparse(d) for d in fn.decorator_list)
            if not (marked or module_perf):
                missing.append(f'{os.path.basename(path)}::{fn.name}')
    assert not missing, missing


# =========================================================================== the test workflow
def _workflow(name):
    doc = yaml.safe_load(_text('.github', 'workflows', name))
    return doc, doc.get('on', doc.get(True))       # YAML 1.1 reads the key `on` as True


def _steps(job):
    return {s.get('name', s.get('uses', '')): s for s in job['steps']}


def _apt_libs(run):
    return set(re.findall(r'\b(lib[a-z0-9.+-]+|gstreamer1\.0-[a-z-]+)\b', run.split('apt-get install', 1)[1]))


def test_the_test_workflow_runs_lint_and_the_fast_tier_on_every_push():
    doc, on = _workflow('test.yml')
    assert {'push', 'pull_request', 'schedule', 'workflow_dispatch'} <= set(on)
    assert on['push'].get('branches') and 'tags' not in on['push']      # a version tag is build.yml's
    assert doc['permissions'] == {'contents': 'read'}
    env = doc['env']
    assert env['QT_QPA_PLATFORM'] == 'offscreen' and str(env['VANTAGE_PERF_FACTOR']) == '5'
    jobs = doc['jobs']
    lint, fast = jobs['lint'], jobs['fast']
    assert any('ruff check' in s.get('run', '') for s in lint['steps'])
    assert fast['runs-on'] == 'ubuntu-22.04' and fast['strategy']['matrix']['python'] == ['3.10', '3.12']
    assert fast['strategy']['fail-fast'] is False
    steps = _steps(fast)
    run = ' '.join(steps['Fast tier']['run'].split())
    assert f'-m "{FAST}"' in run and 'python -m pytest' in run
    assert '-c constraints.txt' in steps['Python packages']['run'] and '[dev' in steps['Python packages']['run']
    # neither job waits for the nightly trigger, and the nightly job does not run on a push
    for job in (lint, fast):
        assert "github.event_name != 'schedule'" in job['if']
    assert "github.event_name == 'schedule'" in jobs['full']['if'] and 'push' not in jobs['full']['if']


def test_the_test_workflow_installs_the_libraries_the_build_does():
    """Offscreen Qt and software OpenGL need the same system libraries in both workflows."""
    build, _ = _workflow('build.yml')
    want = _apt_libs(_steps(build['jobs']['bundle'])['Qt and OpenGL libraries (Linux)']['run'])
    assert {'libegl1', 'libxcb-cursor0', 'libgl1-mesa-dri', 'gstreamer1.0-tools'} <= want
    doc, _ = _workflow('test.yml')
    for name in ('fast', 'full'):
        assert _apt_libs(_steps(doc['jobs'][name])['Qt and OpenGL libraries']['run']) == want, name


def test_the_nightly_shards_cover_every_test_file_once():
    doc, on = _workflow('test.yml')
    assert on['schedule'] and all(re.fullmatch(r'\S+( \S+){4}', s['cron']) for s in on['schedule'])
    full = doc['jobs']['full']
    shards = full['strategy']['matrix']['shard']
    n = int(full['env']['SHARDS'])
    assert shards == list(range(n)) and n >= 4 and full['strategy']['fail-fast'] is False
    steps = _steps(full)
    pick = steps["The shard's test files"]['run']
    assert 'tests/test_*.py' in pick and '(NR - 1) % n == k' in pick and 'sort' in pick
    files = [os.path.relpath(f, ROOT) for f in _test_files()]
    got = [[f for i, f in enumerate(sorted(files)) if i % n == k] for k in shards]      # what the awk line selects
    assert sorted(f for part in got for f in part) == sorted(files) and all(got)
    run = [s for name, s in steps.items() if name.startswith('Full suite')][0]['run']
    assert 'python -m pytest' in run and 'steps.files.outputs.list' in run
    assert not re.search(r'pytest\b.*\s-m\s', run)                    # no marker expression: every tier


def test_workflow_actions_are_pinned_to_major_versions():
    for name in ('test.yml', 'build.yml'):
        doc, _ = _workflow(name)
        uses = [s['uses'] for job in doc['jobs'].values() for s in job['steps'] if 'uses' in s]
        assert uses and all(re.fullmatch(r'[\w.-]+/[\w./-]+@v\d+', u) for u in uses), (name, uses)
    # the two workflows use the same version of an action they share
    a = {u.split('@')[0]: u for j in _workflow('test.yml')[0]['jobs'].values() for s in j['steps']
         if (u := s.get('uses'))}
    b = {u.split('@')[0]: u for j in _workflow('build.yml')[0]['jobs'].values() for s in j['steps']
         if (u := s.get('uses'))}
    assert all(a[k] == b[k] for k in set(a) & set(b)) and set(a) & set(b)


# =========================================================================== the oldest supported Python
def old_fstring_problems(source: str) -> list:
    """Line numbers where an f-string needs Python 3.12 (PEP 701): inside a replacement field, the quote that opened
    the f-string used again, or a backslash. Python 3.10 and 3.11 refuse the whole file for one such line. Reads
    the tokens, so it needs Python 3.12's tokenizer itself."""
    import io
    import tokenize
    start, middle, end = tokenize.FSTRING_START, tokenize.FSTRING_MIDDLE, tokenize.FSTRING_END
    open_quotes, bad = [], []                # the delimiter of every f-string we are inside, outermost first
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == end:
            open_quotes.pop()
            continue
        # a literal part of the outermost f-string is plain text; everything else inside is in an expression
        in_expression = open_quotes and not (tok.type == middle and len(open_quotes) == 1)
        if in_expression and tok.type != tokenize.NL:
            outer = open_quotes if tok.type != middle else open_quotes[:-1]
            if '\\' in tok.string or any(q in tok.string for q in outer):
                bad.append(tok.start[0])
        if tok.type == start:
            open_quotes.append(tok.string.lstrip('rRbBfFuU'))
    return sorted(set(bad))


@pytest.mark.skipif(sys.version_info < (3, 12), reason='reads f-strings with the tokenizer of Python 3.12')
def test_the_sources_use_no_fstring_syntax_newer_than_python_310():
    """pyproject.toml promises Python 3.10. An f-string that reuses its own quote or holds a backslash in an
    expression is a SyntaxError there (three modules could not be imported on 3.10 and 3.11 before round 18)."""
    assert old_fstring_problems("x = f'{d[\"k\"]} {a!r:>{w}} {{literal}} \\n'\n") == []
    assert old_fstring_problems('x = f"""{d["k"]}"""\n') == []                 # one quote inside a triple one: fine
    assert old_fstring_problems("x = f'{d['k']}'\n") == [1]
    assert old_fstring_problems("x = f'{\"a\\'s\"}'\n") == [1]
    assert old_fstring_problems("x = (f'a'\n     f'{\"—\" if v is None else f\"{r[\"k\"]:.0f} km/h\"}')\n") == [2]
    found = {}
    files = [f for pat in ('vantage/**/*.py', 'packaging/**/*.py', 'tests/**/*.py', '*.py')
             for f in glob.glob(os.path.join(ROOT, pat), recursive=True)]
    assert len(files) > 300
    for path in sorted(set(files)):
        with open(path, encoding='utf-8') as fh:
            lines = old_fstring_problems(fh.read())
        if lines:
            found[os.path.relpath(path, ROOT)] = lines
    assert not found, found


def test_the_start_window_can_read_a_projects_thumbnail(tmp_path):
    """core.project.read_thumbnail used `os` without importing it, so the start window's list of recent projects
    raised NameError for every file (found by the undefined-name rule of the lint baseline)."""
    from vantage.core.project import Project, read_thumbnail
    p = Project()
    p.name = 'thumb'
    path = str(tmp_path / 'thumb.vantage')
    p.save(path, b'\x89PNG-not-really')
    png, info = read_thumbnail(path)
    assert png == b'\x89PNG-not-really' and isinstance(info, dict) and info.get('cameras', 0) == 0
    png, info = read_thumbnail(str(tmp_path / 'missing.vantage'))             # a recent file that is gone: no crash
    assert png == b'' and info == {}


# =========================================================================== lint and the dev tools
def test_the_ruff_baseline_and_the_dev_extra():
    doc = _pyproject()
    ruff = doc['tool']['ruff']
    assert ruff['line-length'] == 120 and ruff['target-version'] == 'py310'
    assert doc['project']['requires-python'] == '>=3.10'                 # the target ruff checks the syntax for
    lint = ruff['lint']
    assert {'E9', 'F'} <= set(lint['select'])
    for rule in ('F821', 'F63', 'F7', 'F82', 'F632', 'F704', 'F706', 'F822', 'F823'):      # the bug finders stay on
        assert rule not in lint['ignore'], rule
    dev = ' '.join(doc['project']['optional-dependencies']['dev'])
    for tool in ('pytest', 'pytest-xdist', 'ruff', 'hypothesis'):
        assert tool in dev, tool
    pre = yaml.safe_load(_text('.pre-commit-config.yaml'))
    hooks = {h['id'] for repo in pre['repos'] for h in repo['hooks']}
    assert {'ruff-check', 'end-of-file-fixer', 'trailing-whitespace'} <= hooks
    assert all(re.fullmatch(r'v\d+\.\d+\.\d+', repo['rev']) for repo in pre['repos'])
    assert 'ruff-format' not in hooks                                    # the code base is not reformatted


def _pins():
    """{name: (version, ...)} of packaging/requirements-bundle.txt (PyQt6 has one pin per machine)."""
    pins = {}
    for ln in _text('packaging', 'requirements-bundle.txt').splitlines():
        ln = ln.split('#')[0].strip()
        if ln:
            name, _, ver = ln.partition(';')[0].partition('==')
            pins.setdefault(name.strip().lower(), []).append(ver.strip())
    return pins


def _version(text):
    return tuple(int(x) for x in text.split('.'))


@pytest.mark.release
def test_constraints_are_the_bundle_pins_as_upper_bounds():
    pins = _pins()
    bounds = {}
    for ln in _text('constraints.txt').splitlines():
        ln = ln.split('#')[0].strip()
        if ln:
            name, op, ver = re.fullmatch(r'([A-Za-z0-9_.-]+)(<=)([0-9.]+)', ln).groups()
            assert name.lower() not in bounds, name
            bounds[name.lower()] = ver
    for name, vers in pins.items():
        assert bounds.get(name) == max(vers, key=_version), name     # the newest tested version of each package
    # the app's own requirement is opencv-python; the bundles test the same OpenCV as its headless build
    assert bounds.pop('opencv-python') == bounds['opencv-python-headless']
    assert set(bounds) == set(pins)


@pytest.mark.release
def test_pyproject_bounds_stop_below_the_next_major_version():
    doc = _pyproject()['project']
    pins = _pins()
    pins['opencv-python'] = pins['opencv-python-headless']
    by_date = {'certifi', 'tzdata'}                                   # versioned by date: no major version to stop at
    extras = doc['optional-dependencies']
    reqs = list(doc['dependencies']) + extras['keyring'] + extras['terminal'] + extras['bags']
    seen = set()
    for req in reqs:
        spec = req.split(';')[0].strip()
        name = re.split(r'[<>=!~ ]', spec, maxsplit=1)[0].lower()
        seen.add(name)
        if name in by_date:
            assert '<' not in spec, req
            continue
        m = re.search(r'<(\d+)$', spec)
        assert m, f'{req}: no upper bound'
        tested = max(pins[name], key=_version)
        major = _version(tested)[0]
        assert int(m.group(1)) == major + 1, (req, tested)            # the tested version is inside, the next major out
        low = re.search(r'>=([0-9.]+)', spec)
        if low:
            assert _version(low.group(1)) <= _version(tested), req
    assert {'pyqt6', 'numpy', 'scipy', 'pyopengl', 'pyyaml', 'opencv-python'} <= seen


# =========================================================================== the open-source scaffolding
def test_the_contributor_files_say_what_a_contributor_needs():
    contributing = _text('CONTRIBUTING.md')
    for needle in (f'-m "{FAST}"', 'VANTAGE_PERF_FACTOR', 'constraints.txt', 'ruff check', 'pre-commit',
                   'QT_QPA_PLATFORM=offscreen', 'systemd-run', '.[dev]'):
        assert needle in contributing, needle
    for tier in TIERS:
        assert f'`{tier}`' in contributing, tier
    security = _text('SECURITY.md')
    assert 'security/advisories/new' in security and 'public issue' in security
    assert 'Contributor Covenant' in _text('CODE_OF_CONDUCT.md') and '2.1' in _text('CODE_OF_CONDUCT.md')
    dev = _text('docs', 'development.md')
    for heading in ('## Running the tests', '## Test tiers', '## Architecture', '## Layout'):
        assert heading in dev, heading
    for word in ('vantage/core', 'vantage/ui', 'vantage/assistant', 'vantage/mcp', 'vantage/sim', 'vantage/lab'):
        assert word in dev, word
    home = os.path.expanduser('~')
    for page in ('CONTRIBUTING.md', 'SECURITY.md', 'CODE_OF_CONDUCT.md', 'docs/development.md'):
        assert home not in _text(page), page                           # no machine path in a public page


def test_issue_templates_pull_request_template_and_dependabot():
    bug = yaml.safe_load(_text('.github', 'ISSUE_TEMPLATE', 'bug_report.yml'))
    feature = yaml.safe_load(_text('.github', 'ISSUE_TEMPLATE', 'feature_request.yml'))
    for form in (bug, feature):
        assert form['name'] and form['description'] and form['body']
        ids = [b['id'] for b in form['body'] if b['type'] != 'markdown']
        assert len(ids) == len(set(ids)) and all(b['attributes'].get('label') for b in form['body']
                                                 if b['type'] != 'markdown')
    assert {'version', 'steps'} <= {b.get('id') for b in bug['body']}
    config = yaml.safe_load(_text('.github', 'ISSUE_TEMPLATE', 'config.yml'))
    assert any('security/advisories' in c['url'] for c in config['contact_links'])
    pr = _text('.github', 'PULL_REQUEST_TEMPLATE.md')
    assert 'CHANGELOG' in pr and 'ruff check' in pr and FAST in pr
    bot = yaml.safe_load(_text('.github', 'dependabot.yml'))
    assert bot['version'] == 2
    assert {u['package-ecosystem'] for u in bot['updates']} == {'github-actions', 'pip'}
    assert all(u['schedule']['interval'] in ('weekly', 'monthly') for u in bot['updates'])
