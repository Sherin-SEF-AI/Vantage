"""Round 18, package C1: the shared result cache (core.cache), the study registry (core.studies) and the rotation
helpers with their unit in the name (core.mathutil)."""
import ast
import copy
import logging
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from vantage.core import cache as RC
from vantage.core import mathutil as MU
from vantage.core import samples
from vantage.core import studies as ST

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope='module')
def project():
    return samples.tigor_sample_project()


def _threads(n, fn):
    """Run fn(i) on n threads started together; the exceptions they raised."""
    errors, gate = [], threading.Barrier(n)

    def work(i):
        try:
            gate.wait(10)
            fn(i)
        except Exception as e:                                   # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    assert not any(t.is_alive() for t in ts), 'a thread is stuck'
    return errors


# =========================================================================== ResultCache
def test_cache_keeps_the_last_results_and_drops_the_least_recently_used():
    c = RC.ResultCache(3, 'test')
    for k in 'abc':
        c.put(k, k.upper())
    assert c.get('a') == 'A'                     # a hit makes 'a' the newest
    c.put('d', 'D')
    assert c.keys() == ['c', 'a', 'd'] and 'b' not in c and len(c) == 3
    assert c.get('b') is None and c.get('b', 7) == 7
    c.get('c', touch=False)                      # looked at without touching: still the oldest
    c.put('e', 'E')
    assert c.keys() == ['a', 'd', 'e']
    assert c.pop('a') == 'A' and c.pop('a', 'gone') == 'gone'
    c.clear()
    assert len(c) == 0 and c.keys() == []


def test_cache_answers_like_the_dictionaries_it_replaced():
    c = RC.ResultCache(2)
    c['k'] = [1]                                 # fleet_twin_ws stores its run this way
    assert c['k'] == [1] and 'k' in c and len(c) == 1
    with pytest.raises(KeyError):
        c['missing']
    c['k'] = None                                # None is a value like any other for put/get/in
    assert 'k' in c and c.get('k', 'default') is None
    assert c.put(None, 5) == 5 and len(c) == 1 and c.get(None, 'd') == 'd'      # no key: nothing stored
    assert RC.ResultCache(0).keep == 1


def test_get_or_compute_runs_once_per_key_under_many_threads():
    c = RC.ResultCache(64)
    calls, lock = {}, threading.Lock()

    def compute(k):
        with lock:
            calls[k] = calls.get(k, 0) + 1
        time.sleep(0.02)                         # long enough that every thread asks while it runs
        return ('result', k)
    got = [None] * 48

    def work(i):
        k = i % 6
        got[i] = c.get_or_compute(k, lambda: compute(k))
    assert _threads(48, work) == []
    assert calls == {k: 1 for k in range(6)}
    assert all(got[i] == ('result', i % 6) for i in range(48))
    assert c.get_or_compute(3, lambda: pytest.fail('computed again')) == ('result', 3)
    assert c._pending == {}


def test_different_keys_compute_side_by_side():
    c = RC.ResultCache(8)
    inside, both = threading.Barrier(2), []

    def work(i):
        def compute():
            inside.wait(5)                       # only passes when the two computations overlap
            both.append(i)
            return i
        c.get_or_compute(i, compute)
    assert _threads(2, work) == [] and sorted(both) == [0, 1]


def test_cache_survives_gets_puts_and_clears_from_many_threads():
    c = RC.ResultCache(4)
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def work(i):
            for n in range(1500):
                k = (i + n) % 9
                if n % 97 == 0:
                    c.clear()
                v = c.get(k)
                assert v is None or v == k * 10
                c.put(k, k * 10)
                assert len(c) <= 4
                assert c.get_or_compute(k, lambda: k * 10) == k * 10
        assert _threads(12, work) == []          # no KeyError, no RuntimeError (a dict changed while read)
    finally:
        sys.setswitchinterval(old)
    assert len(c) <= 4


def test_a_failed_computation_is_not_stored_and_a_waiter_computes_itself():
    c = RC.ResultCache(4)
    started, release = threading.Event(), threading.Event()
    out = {}

    def failing():
        started.set()
        release.wait(5)
        raise ValueError('boom')

    def first():
        try:
            c.get_or_compute('k', failing)
        except ValueError as e:
            out['first'] = str(e)

    def second():
        started.wait(5)
        out['second'] = c.get_or_compute('k', lambda: 'ok')
    a, b = threading.Thread(target=first), threading.Thread(target=second)
    a.start()
    b.start()
    started.wait(5)
    time.sleep(0.05)
    release.set()
    a.join(10)
    b.join(10)
    assert out == {'first': 'boom', 'second': 'ok'} and c.get('k') == 'ok' and c._pending == {}


def test_a_cancelled_run_is_not_remembered_and_a_study_may_read_itself():
    c = RC.ResultCache(4)
    assert c.get_or_compute('k', lambda: None) is None and 'k' not in c      # None: cancelled, not an answer
    assert c.get_or_compute('k', lambda: None, store_none=True) is None and 'k' in c
    assert c.get_or_compute(None, lambda: 5) == 5 and len(c) == 1            # no key: computed, not stored
    inner = []

    def outer():
        inner.append(c.get_or_compute('r', lambda: 'inner'))                # the same thread, the same key
        return 'outer'
    assert c.get_or_compute('r', outer) == 'outer' and inner == ['inner'] and c.get('r') == 'outer'


def test_a_failing_key_is_logged_not_swallowed(caplog):
    def key(project):
        return project.no_such_attribute
    with caplog.at_level(logging.DEBUG, logger='vantage.cache'):
        assert RC.safe_key(key, object(), what='the test') is None
    rec = [r for r in caplog.records if r.name == 'vantage.cache']
    assert len(rec) == 1 and 'the test' in rec[0].getMessage() and rec[0].levelno == logging.DEBUG
    assert rec[0].exc_info and rec[0].exc_info[0] is AttributeError
    assert RC.safe_key(lambda a, b=0: a + b, 2, b=3) == 5
    assert RC.digest({'b': 1, 'a': (1, 2)}) == RC.digest({'a': [1, 2], 'b': 1}) and len(RC.digest({})) == 64


def test_design_key_is_stable_and_follows_the_design(project):
    k = RC.design_key(project)
    assert k == RC.design_key(project) and len(k) == 64
    q = copy.deepcopy(project)                   # another object, the same design: the mesh is hashed by content
    assert RC.design_key(q) == k
    q.variant.cameras[0].yaw += 1.0
    assert RC.design_key(q) != k
    assert RC.design_key(project, extra=('sotif', {'a': 1})) != k
    assert RC.design_key(project, extra=('sotif', {'a': 1})) == RC.design_key(project, extra=['sotif', {'a': 1}])
    other = next(v for v in project.variants if v.uid != project.variant.uid)
    assert RC.design_key(project, other) != k
    assert RC.design_key(project, other.uid) == RC.design_key(project, other) == RC.design_key(project, other.name)
    assert set(RC.design_doc(project)) == {'variant', 'cams', 'sensors', 'mesh', 'occluder', 'rig', 'housings',
                                           'obstacles'}


# =========================================================================== the modules' caches
CACHES = {   # module -> its caches (every copied block now is a ResultCache)
    'sotif': ('_CACHE',), 'risk_coverage': ('_CACHE',), 'cleaning': ('_CACHE',), 'imaging_radar': ('_CACHE',),
    'fleet_twin': ('_CACHE',), 'fea': ('_CACHE',), 'calib': ('_cache',), 'exposure': ('_issue_cache',),
    'terrain': ('_CACHE', '_UNDER', '_DRIVE', '_ISSUES'), 'suspension': ('_GEOM_CACHE', '_ISSUE_CACHE'),
    'observability': ('_ISSUE_CACHE',), 'housings': ('_SETS', '_VIEWS'), 'gnss': ('_OCC', '_SKY'),
    'harness': ('_GRAPHS', '_ROUTES', '_ONE'), 'aero': ('_ISSUES',), 'framing': ('_ISSUES',),
    'thermo_vib': ('_ISSUES', '_GRIDS'), 'critical': ('_NOMINAL', '_RESULTS', '_LIDAR', '_LOOKS'),
    'perf_model': ('_LIDAR_CACHE',), 'materials': ('_FM_CACHE', '_RADARS', '_RUNS'), 'dataset': ('_SCENES', '_SIMS'),
    'experiments': ('_MESH_KEYS', '_SESSION'), 'detection_eval': ('_VIEWS',), 'clock_tree': ('_LAST',),
    'asbuilt': ('_LAST',), 'install_guide': ('_inside_cache', '_T_cache'), 'ego_composite': ('_EXACT',),
}


def test_every_copied_cache_block_is_the_shared_cache():
    import importlib
    for name, attrs in CACHES.items():
        mod = importlib.import_module(f'vantage.core.{name}')
        for a in attrs:
            assert isinstance(getattr(mod, a), RC.ResultCache), f'{name}.{a}'


def test_the_public_cache_functions_keep_their_behaviour(project, caplog):
    from vantage.core import cleaning, critical, fea, fleet_twin, risk_coverage, sotif
    for mod in (sotif, risk_coverage, cleaning):
        mod.clear_cache()
        key = mod.cache_key(project)
        assert key == mod.cache_key(project) and len(key) == 64
        assert mod.cached(project) is None
        mod._cache_put(key, 'a result')
        assert mod.cached(project) == 'a result'
        mod.clear_cache()
        assert mod.cached(project) is None
        with caplog.at_level(logging.DEBUG, logger='vantage.cache'):
            assert mod.cached(object()) is None              # no key for a half-built project: no result, logged
        assert any(mod.__name__.rsplit('.', 1)[-1] in r.getMessage() for r in caplog.records)
        caplog.clear()
    assert fea.cached(project) is None
    assert fleet_twin.cached(project) is None
    fleet_twin._CACHE['a key'] = 'kept'                      # the page stores its own run like this
    assert fleet_twin._CACHE.get('a key') == 'kept'
    fleet_twin._CACHE.pop('a key')
    critical.clear_cache()
    assert critical.cached(project) is None


def test_exposure_issues_from_many_threads(project):
    """The regression: issues() read its cache's key and its list in two steps, and another thread's clear() and
    update() between them raised KeyError. Two designs asked for in turn from many threads must each get their own
    list, every time."""
    from vantage.core import exposure as X
    a = project
    b = copy.copy(project)
    b.active_uid = next(v.uid for v in project.variants if v.uid != project.variant.uid)
    assert b.variant is not a.variant
    X._issue_cache.clear()
    want = {0: [(i.severity, i.message) for i in X.issues(a)], 1: [(i.severity, i.message) for i in X.issues(b)]}
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def work(i):
            for n in range(12):
                k = (i + n) % 2
                got = X.issues(a if k == 0 else b)
                assert [(x.severity, x.message) for x in got] == want[k]
        assert _threads(8, work) == []
    finally:
        sys.setswitchinterval(old)
    one = X.issues(a)
    one.append('mine')                                       # a caller's list is its own
    assert 'mine' not in X.issues(a) and len(X._issue_cache) == 1


class _Trap(float):
    """A coordinate that runs a hook the first time it is compared: where another thread can land in issues()."""
    hook = None
    __hash__ = float.__hash__

    def __eq__(self, other):
        h, _Trap.hook = _Trap.hook, None
        if h is not None:
            h()
        return float.__eq__(self, other)


def test_exposure_issues_keep_their_own_list_when_another_design_lands_in_between(project, monkeypatch):
    """The race, made to happen: while issues() of design A compares its key with the cached one, design B's issues()
    replaces the cache (what another thread did). The old code then returned B's list for A (or raised KeyError when
    it landed between B's clear() and update()); the list must be A's."""
    from vantage.core import exposure as X
    for name in ('_dirt_entry', '_sensor_dirt'):             # every device dirty, so each design has its own list
        real = getattr(X, name)
        monkeypatch.setattr(X, name, lambda *a, _real=real, **k: dict(_real(*a, **k), **{'class': 'high'}))
    a = copy.deepcopy(project)
    b = copy.copy(a)
    b.active_uid = next(v.uid for v in a.variants if v.uid != a.variant.uid)
    cam = a.variant.cameras[0]
    x = float(cam.x)

    def msgs(issues):
        return [(i.severity, i.message, tuple(i.uids)) for i in issues]
    X._issue_cache.clear()
    cam.x = _Trap(x)
    A, B = msgs(X.issues(a)), msgs(X.issues(b))
    assert A and B and A != B
    assert msgs(X.issues(a)) == A                            # A's list is the cached one again
    cam.x = _Trap(x)                                         # the same value in a new object: the keys are compared
    _Trap.hook = lambda: X.issues(b)
    try:
        got = msgs(X.issues(a))
        assert _Trap.hook is None                            # B did land in between
    finally:
        _Trap.hook = None
    assert got == A
    assert msgs(X.issues(b)) == B and msgs(X.issues(a)) == A
    X._issue_cache.clear()


def test_the_old_exposure_cache_shape_raised_between_clear_and_update():
    """What the fix removes, on the old shape itself: a reader between get('key') and ['out'] meets a clear()."""
    cache = {}
    cache.update(key='k', out=[1])
    hit = cache.get('key')
    cache.clear()                                            # the other thread, between the two reads
    with pytest.raises(KeyError):
        _ = hit == 'k' and cache['out']
    c = RC.ResultCache(1)
    c.put('k', [1])
    hit = c.get('k')                                         # one step: nothing to land between
    c.clear()
    assert hit == [1]


# =========================================================================== the study registry
# what the modules lacked when the registry was written: a study may gain a piece, none may lose one unnoticed
KNOWN_GAPS = {
    'asbuilt': ('cache_key',), 'automation': ('cache_key',), 'brackets': ('issues', 'cache_key'),
    'campaign': ('issues', 'cache_key'), 'clock_tree': ('cache_key',), 'coverage': ('issues', 'cache_key'),
    'critical': ('cache_key',), 'critical_carla': ('issues', 'cache_key'), 'dataset': ('issues', 'cache_key'),
    'designer': ('issues',), 'detection': ('issues', 'cache_key'), 'drivelog': ('issues', 'cache_key'),
    'edge': ('run', 'issues', 'cache_key'), 'ego_composite': ('issues', 'cache_key'), 'event_camera': ('cache_key',),
    'experiments': ('issues', 'cache_key'), 'exposure': ('cache_key',), 'fea': ('issues',), 'fleet': ('cache_key',),
    'fleet_twin': ('cache_key',), 'foundation': ('issues', 'cache_key'), 'gnss': ('cache_key',),
    'harness': ('cache_key',), 'housings': ('cache_key',), 'isp': ('summary', 'cache_key'),
    'lidar_calib': ('issues', 'cache_key'),
    'load_cases': ('settings_of', 'summary', 'to_doc', 'issues', 'cache_key'), 'materials': ('cache_key',),
    'neural_replay': ('issues', 'cache_key'), 'observability': ('cache_key',), 'online_calib': ('issues', 'cache_key'),
    'optimiser': ('settings_of', 'run', 'summary', 'to_doc', 'issues', 'cache_key'),
    'perception': ('issues', 'cache_key'), 'perf_model': ('issues', 'cache_key'), 'power': ('cache_key',),
    'recording': ('cache_key',), 'redrive': ('issues', 'cache_key'), 'rig_perception': ('issues', 'cache_key'),
    'robust_perception': ('issues', 'cache_key'), 'sim': ('issues', 'cache_key'), 'splat': ('issues', 'cache_key'),
    'stitched_objects': ('summary', 'issues', 'cache_key'), 'suspension': ('cache_key',), 'terrain': ('cache_key',),
    'thermal': ('cache_key',), 'thermal_intrinsics': ('cache_key',), 'timing': ('cache_key',),
    'tolerance': ('settings_of', 'summary', 'to_doc', 'issues', 'cache_key'), 'trigger_fw': ('cache_key',),
    'volume': ('summary', 'issues', 'cache_key'), 'weather': ('issues', 'cache_key'),
}
COMPLETE = ('requirements', 'thermo_vib', 'risk_coverage', 'fmcw', 'imaging_radar', 'sotif', 'cleaning', 'framing',
            'aero')


@pytest.mark.subprocess
def test_importing_the_registry_imports_no_study():
    code = ('import sys; import vantage.core.studies as S; '
            'bad = [m for m in sys.modules if m.startswith("vantage.core.") and m != "vantage.core.studies"]; '
            'assert not bad, bad; assert len(S.REGISTRY) > 50')
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]


def test_registry_self_check():
    pr = ST.problems()
    assert pr.get('', ()) == ()                              # the table itself is sound
    for sid, miss in pr.items():
        assert set(miss) <= set(KNOWN_GAPS.get(sid, ())), f'{sid} lost {set(miss) - set(KNOWN_GAPS.get(sid, ()))}'
    for sid in COMPLETE:
        s = ST.get(sid)
        assert s.missing() == () and all(callable(s.piece(p)) for p in ST.PIECES), sid
    assert set(pr) <= set(KNOWN_GAPS) and not set(COMPLETE) & set(pr)


def test_registry_lookup_and_rows():
    assert ST.get('volume') is ST.REGISTRY['volume'] is ST.get('blind_volume')
    assert ST.get('perf_model_train') is ST.get('perf_model_campaign') is ST.REGISTRY['perf_model']
    assert ST.get('no such study') is None and ST.get('no such study', 0) == 0
    assert [s.id for s in ST.all()] == list(ST.REGISTRY) == ST.ids(aliases=False)
    assert len(set(ST.ids())) == len(ST.ids())               # no id or alias twice
    assert ST.for_module('vantage.core.sensor_coverage') is ST.get('coverage') is ST.for_module('sensor_coverage')
    assert [s.id for s in ST.for_page('splat')] == ['splat', 'redrive', 'neural_replay']
    s = ST.get('sotif')
    from vantage.core import sotif
    assert (s.id, s.label, s.module, s.core, s.page, s.slot) == ('sotif', 'SOTIF matrix', 'vantage.core.sotif',
                                                                 'sotif', 'sotif', 'sotif')
    assert s.mod is sotif and s.run is sotif.run and s.settings_of is sotif.settings_of
    assert s.summary is sotif.summary and s.to_doc is sotif.to_doc and s.issues is sotif.issues
    assert s.cache_key is sotif.cache_key and s.cached is sotif.cached and s.clear_cache is sotif.clear_cache
    assert s.export is sotif.export and s.needs == ('engine',)
    v = ST.get('volume')
    from vantage.core import volume
    assert v.run is volume.analyse_volume and v.name_of('run') == 'analyse_volume' and v.summary is None
    assert v.needs == ('engine', 'analysis') and v.name_of('settings_of') is None and callable(v.settings_of)
    assert ST.get('fea').cache_key is ST.get('fea').mod.inputs_key
    assert ST.get('suspension').settings_of is ST.get('suspension').mod.settings_for
    assert ST.get('splat').needs == ('engine', 'recording', 'torch')
    assert ST.get('edge').run is None
    with pytest.raises(LookupError):
        ST.get('edge').call('run', None)
    with pytest.raises(KeyError):
        s.piece('nonsense')
    rows = ST.table()
    assert [r['id'] for r in rows] == list(ST.REGISTRY)
    row = next(r for r in rows if r['id'] == 'volume')
    assert row['has']['run'] == 'analyse_volume' and row['has']['settings_of'] == '(adapter)'
    assert row['has']['summary'] is None and row['aliases'] == ['blind_volume'] and row['slot'] == 'volume'
    assert set(rows[0]) == {'id', 'label', 'core', 'module', 'page', 'slot', 'settings_class', 'aliases', 'tool',
                            'needs', 'has'}


def test_every_study_reads_its_settings_and_call_drops_unknown_keywords(project):
    for s in ST.all():
        if s.settings_of is None:
            assert 'settings_of' in KNOWN_GAPS[s.id]
            continue
        st = s.settings(project)
        assert st is not None, s.id
        if s.settings_class:
            assert type(st).__name__ == s.settings_class, s.id
    s = ST.get('recording')                                  # run is recording.budget(project, variant, settings)
    res = s.call('run', project, engine=None, cancel=lambda: False, progress=None)
    assert res is not None and isinstance(s.call('summary', res, nonsense=1), (dict, str, list))
    assert s.accepts('run')[0] == 'project' and s.accepts('cache_key') == ()


def _page_classes() -> set:
    """The page ids of ui.mainwindow.PAGE_CLASSES, read from the source (no Qt here), and round 17-19's tables."""
    from vantage.ui import pages17, pages18, pages19
    tree = ast.parse(open(os.path.join(ROOT, 'vantage', 'ui', 'mainwindow.py'), encoding='utf-8').read())
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, 'id', '') == 'PAGE_CLASSES' for t in n.targets))
    return set(ast.literal_eval(node)) | {p['key'] for p in pages17.PAGES + pages18.PAGES + pages19.PAGES}


def test_registry_covers_every_page():
    from vantage.ui import pages17, pages18
    pages = _page_classes()
    assert len(pages) > 55
    covered = {s.page for s in ST.all() if s.page}
    assert not pages - covered - set(ST.NOT_STUDIES), pages - covered - set(ST.NOT_STUDIES)
    assert covered <= pages                                  # and no study names a page that is not there
    assert not set(ST.NOT_STUDIES) & set(ST.REGISTRY)
    for p in pages17.PAGES + pages18.PAGES:                  # round 17's and 18's tables name each page's core module
        if p.get('core'):
            assert ST.get(p['key']).core == p['core'] and ST.get(p['key']).label == p['label'], p['key']


def test_registry_is_a_superset_of_the_assistants_tables():
    """The tables the registry can replace (assistant/copilot.py, assistant/tools.py run_study): every id they use is
    one the registry answers to, with the same module, settings class, slot and page."""
    from vantage.assistant import copilot as CP
    from vantage.assistant import tools as T
    names = set(ST.ids())
    assert set(CP.STUDY_KINDS) <= names and set(CP.STUDIES) <= names and set(T.STUDIES) <= names
    assert set(CP.STUDY_SLOT) <= names and set(CP.STUDY_MODULE) <= names
    for kind in CP.STUDY_KINDS:
        s = ST.get(kind)
        assert s.slot == CP.STUDY_SLOT[kind], kind
        assert (s.core, s.settings_class) == CP.STUDY_MODULE[kind], kind
        assert s.page == CP.KIND_PAGE[kind], kind
        assert isinstance(getattr(s.mod, s.settings_class), type) and callable(s.run), kind
    for kind, page in CP.KIND_PAGE.items():                  # the older plan kinds that are studies
        s = ST.get(kind)
        if s is not None and page:
            assert s.page == page, kind
        if s is not None and CP.KIND_SLOT.get(kind):
            assert s.slot == CP.KIND_SLOT[kind], kind
    # a live session and the two generic kinds are not studies; every other plan kind is
    assert {k for k in CP.KINDS if ST.get(k) is None} <= {'carla_live', 'study', 'export'}
    for study in T.STUDIES:                                  # run_study's names
        assert callable(ST.get(study).run), study


def test_registry_matches_the_page_guide_and_the_tools():
    from vantage.assistant import page_guide as PG
    from vantage.assistant import tools as T
    from vantage.mcp import catalog
    for page, g in PG.GUIDES.items():
        s = ST.get(page)
        if s is None or s.id != page:
            assert page in ST.NOT_STUDIES, page
            continue
        assert s.label == g.label, page
        if g.module or g.settings:
            assert s.core in (g.module, g.settings), page
    for s in ST.all():
        if s.tool:
            assert s.tool in T.BY_NAME, s.tool
    # vantage://study/<name>: every name is a study here, or one of the tools that read the design, not a study
    not_studies = {'camera_labels', 'camera_library', 'carla_live', 'design_log', 'fleet_tolerances', 'issues',
                   'overview', 'page_context', 'project_data', 'recent_activity', 'requirement_metrics', 'rig_health', 'seams',
                   'studies'}
    unknown = {n for n in catalog.study_names() if ST.get(n) is None}
    assert unknown <= not_studies, unknown - not_studies


# =========================================================================== rotations with their unit in the name
def _bits(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _old_rot(yaw):                               # rig.py and thermo_vib.py, as they were
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _old_rots(ypr):                              # fleet.py, as it was
    a = np.radians(np.atleast_2d(np.asarray(ypr, float)))
    cy, sy = np.cos(a[:, 0]), np.sin(a[:, 0])
    cp, sp = np.cos(a[:, 1]), np.sin(a[:, 1])
    cr, sr = np.cos(a[:, 2]), np.sin(a[:, 2])
    Rm = np.empty((len(a), 3, 3))
    Rm[:, 0, 0], Rm[:, 0, 1], Rm[:, 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
    Rm[:, 1, 0], Rm[:, 1, 1], Rm[:, 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
    Rm[:, 2, 0], Rm[:, 2, 1], Rm[:, 2, 2] = -sp, cp * sr, cp * cr
    return Rm


def _old_rot_batch(yaw, pitch, roll):            # critical.py, as it was
    y, p, r = (np.radians(np.atleast_1d(np.asarray(a, float))) for a in (yaw, pitch, roll))
    y, p, r = np.broadcast_arrays(y, p, r)
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    R = np.empty(y.shape + (3, 3))
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def _old_rot_euler(deg, order=0):                # loaders.py, as it was
    rx, ry, rz = (math.radians(float(a)) for a in deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    R = {'X': np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]), 'Y': np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]),
         'Z': np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])}
    seq = {0: 'XYZ', 1: 'XZY', 2: 'YZX', 3: 'YXZ', 4: 'ZXY', 5: 'ZYX'}.get(int(order), 'XYZ')
    M = np.eye(3)
    for ax in seq:
        M = R[ax] @ M
    return M


def _old_small_rotation(w):                      # thermo_vib.py, as it was
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = np.asarray(w, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


ANGLES = list(np.random.default_rng(18).uniform(-720, 720, 400)) + [0.0, -0.0, 90.0, -90.0, 180.0, 360.0, 1e-9, 45, 30]


def test_degree_helpers_equal_the_radian_ones_and_the_simulator_s():
    from vantage.sim import frames
    for a in ANGLES:
        assert _bits(MU.rot_x_deg(a), MU.rot_x(math.radians(a)))
        assert _bits(MU.rot_y_deg(a), MU.rot_y(math.radians(a)))
        assert _bits(MU.rot_z_deg(a), MU.rot_z(math.radians(a)))
        assert _bits(MU.rot_z_deg(a), frames.rot_z(a))       # the simulator's rot_z takes degrees: the unit trap
    assert np.allclose(MU.rot_z_deg(90.0) @ [1, 0, 0], [0, 1, 0])
    assert not np.allclose(MU.rot_z(90.0), MU.rot_z_deg(90.0))                # 90 radians is another rotation
    assert np.allclose(MU.rot_x_deg(90.0) @ [0, 1, 0], [0, 0, 1])
    assert np.allclose(MU.rot_y_deg(90.0) @ [0, 0, 1], [1, 0, 0])
    arr = np.array(ANGLES[:60]).reshape(3, 20)
    for fn in (MU.rot_x_deg, MU.rot_y_deg, MU.rot_z_deg):
        B = fn(arr)
        assert B.shape == (3, 20, 3, 3)
        assert all(np.abs(B[i, j] - fn(arr[i, j])).max() < 1e-15 for i in range(3) for j in range(20))
        assert fn(np.float64(12.5)).shape == (3, 3) and fn(np.array(12.5)).shape == (3, 3)
        assert np.allclose(B @ np.swapaxes(B, -1, -2), np.eye(3)) and np.allclose(np.linalg.det(B), 1.0)


def test_the_private_copies_were_the_same_and_now_delegate():
    """Verified before each copy was pointed at the helper: bit for bit the same matrix, so no figure moves."""
    from vantage.core import critical, fleet, loaders, rig, thermo_vib
    rng = np.random.default_rng(7)
    for a in ANGLES:
        assert _bits(_old_rot(a), MU.rot_z_deg(a)) and _bits(rig._rot(a), _old_rot(a))
        assert _bits(thermo_vib._rot(a), _old_rot(a))
    ypr = rng.uniform(-200, 200, (3000, 3))
    assert _bits(_old_rots(ypr), fleet._rots(ypr)) and _bits(_old_rots(ypr[5]), fleet._rots(ypr[5]))
    assert _bits(_old_rots(ypr[:1]), fleet._rots(ypr[:1])) and _bits(fleet._plan_rot(*ypr[9]), _old_rots(ypr[9])[0])
    assert _bits(_old_rot_batch(ypr[:, 0], ypr[:, 1], ypr[:, 2]), critical._rot_batch(ypr[:, 0], ypr[:, 1], ypr[:, 2]))
    assert _bits(_old_rot_batch(10.0, ypr[:7, 1], -3), critical._rot_batch(10.0, ypr[:7, 1], -3))
    assert _bits(MU.rot_zyx_deg(ypr[:, 0], ypr[:, 1], ypr[:, 2]), _old_rots(ypr))
    for y in ypr[:200]:
        assert np.abs(MU.rot_zyx_deg(*y)[0] - MU.rot_zyx(*y)).max() < 1e-15
    for i in range(300):
        d = rng.uniform(-400, 400, 3)
        assert _bits(_old_rot_euler(d, i % 7), loaders._rot_euler(d, i % 7))
    assert _bits(_old_rot_euler(['10', 20, 30.5]), loaders._rot_euler(['10', 20, 30.5]))
    W = rng.normal(0, 1, (500, 3)) * rng.uniform(0, 3, (500, 1))
    for w in list(W) + [np.zeros(3), [0.1, 0.2, 0.3], np.array([1e-16, 0, 0])]:
        assert _bits(_old_small_rotation(w), thermo_vib.small_rotation(w))
        assert _bits(_old_small_rotation(w), MU.rotvec_to_matrix(w))


def test_rotation_vectors_round_trip():
    rng = np.random.default_rng(3)
    W = rng.normal(0, 1, (800, 3)) * rng.uniform(0, 3, (800, 1))
    R = MU.rotvec_to_matrix(W)
    assert R.shape == (800, 3, 3) and MU.rotvec_to_matrix(W.reshape(8, 100, 3)).shape == (8, 100, 3, 3)
    assert max(np.abs(R[i] - MU.rotvec_to_matrix(W[i])).max() for i in range(800)) < 1e-14   # a few ulp: BLAS
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-13)
    Wn = W[np.linalg.norm(W, axis=1) < math.pi - 1e-3]
    assert np.abs(MU.matrix_to_rotvec(MU.rotvec_to_matrix(Wn)) - Wn).max() < 1e-12
    one = MU.matrix_to_rotvec(MU.rotvec_to_matrix(Wn[3]))
    assert one.shape == (3,) and np.abs(one - Wn[3]).max() < 1e-13
    assert np.abs(MU.matrix_to_rotvec(MU.rotvec_to_matrix(Wn[:50])) - [MU.rodrigues(MU.rotvec_to_matrix(w))
                                                                        for w in Wn[:50]]).max() < 1e-9
    assert _bits(MU.matrix_to_rotvec(np.eye(3)), np.zeros(3)) and _bits(MU.rotvec_to_matrix(np.zeros((2, 3))),
                                                                         np.stack([np.eye(3)] * 2))
    for ax in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [-1, 2, 0.5]):       # the small and the 180° ends
        k = np.array(ax, float) / np.linalg.norm(ax)
        for ang in (math.pi, math.pi - 1e-9, math.pi - 1e-5, math.pi - 2e-3, 3.0, 1e-5, 1e-7, 1e-10, 0.0):
            Rk = MU.rotvec_to_matrix(k * ang)
            w = MU.matrix_to_rotvec(Rk)
            assert np.abs(MU.rotvec_to_matrix(w) - Rk).max() < 1e-12, (ax, ang)
            assert abs(np.linalg.norm(w) - ang) < 1e-9, (ax, ang)
    assert np.allclose(MU.matrix_to_rotvec(MU.rot_z_deg(90.0)), [0, 0, math.pi / 2])
    assert np.allclose(MU.matrix_to_rotvec(MU.rot_z_deg(np.array([90.0, -90.0]))), [[0, 0, math.pi / 2],
                                                                                   [0, 0, -math.pi / 2]])
