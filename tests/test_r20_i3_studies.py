"""Round 20, I3: the sensor and physical studies made robust: settings read from a damaged project file, the cleaning
study's cache key, the tunnel's ray-box test, the event page's auto run and the traffic page on a variant without
cameras."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from vantage.core import samples


# =========================================================================== settings from a damaged file
# (module, settings class, field): a value of the wrong type in a saved project used to raise (a list or a dict in a
# field checked against a dict of choices cannot be hashed; a number where a list or a dict belongs is not iterable)
FIELDS = [
    ('perception', 'PerceptionSettings', 'classes'),
    ('perception', 'PerceptionSettings', 'required'),
    ('sensor_coverage', 'CoverageSettings', 'classes'),
    ('materials', 'MaterialSettings', 'paint'),
    ('thermal_ir', 'ThermalSettings', 'criteria'),
    ('thermal_ir', 'ThermalSettings', 'clothing'),
    ('fmcw_lidar', 'FmcwSettings', 'scene'),
    ('imaging_radar', 'ImagingRadarSettings', 'road'),
    ('cleaning', 'CleaningSettings', 'pump'),
    ('cleaning', 'CleaningSettings', 'dirt'),
    ('perception_scenes', 'SceneSetSettings', 'set_id'),
]
BAD = [[1, 2], [], {'a': 1}, {}, 5, -1e9, True, float('nan'), 'no such thing']


@pytest.mark.parametrize('mod,cls,key', FIELDS)
def test_settings_keep_their_defaults_for_values_of_the_wrong_type(mod, cls, key):
    import importlib
    C = getattr(importlib.import_module(f'vantage.core.{mod}'), cls)
    default = C.from_dict({})
    for bad in BAD:
        s = C.from_dict({key: bad})
        assert getattr(s, key) == getattr(default, key), (key, bad)


@pytest.mark.parametrize('mod,cls', [('perception', 'PerceptionSettings'), ('timing', 'TimingSettings'),
                                     ('stitched_objects', 'Settings'), ('sensor_coverage', 'CoverageSettings')])
def test_a_settings_slot_that_is_not_a_dict_reads_as_the_defaults(mod, cls):
    import importlib
    C = getattr(importlib.import_module(f'vantage.core.{mod}'), cls)
    default = C.from_dict({})
    for bad in ('text', [1, 2], 5, None):
        assert C.from_dict(bad) == default


def test_nested_choices_of_the_wrong_type_are_ignored():
    from vantage.core import cleaning as CL
    from vantage.core import foundation_range as FR
    from vantage.core import sotif as SO
    from vantage.core import thermal_ir as TH
    from vantage.core import traffic_occlusion as TO
    CL.clean_device({'product': ['x'], 'kind': 'washer', 'target': 'F'})          # no TypeError
    n = TO.clean_neighbour({'kind': {'a': 1}, 'x': 8.0, 'y': 3.5})
    assert n is not None and n.kind == 'car'
    st = TH.ThermalSettings.from_dict({'params': {'fog': {'fog': ['x']}}, 'conditions': [['x'], 'fog'],
                                       'classes': [{}], 'windows': {'F': ['x']}})
    assert st.conditions == ['fog'] and st.params == {} and st.windows == {}
    assert st.classes == TH.ThermalSettings().classes
    so = SO.SotifSettings.from_dict({'odd': [['x'], {}], 'roads': {next(iter(SO.TRIGGER)): ['wet']}})
    assert so.odd == [] and so.roads == {}
    fr = FR.FoundationSettings.from_dict({'detectors': [['x'], {'a': 1}]})
    assert fr.detectors == []
    from vantage.core import harness as HN
    assert HN.HarnessSettings.from_dict({'cables': {'F': ['gmsl2'], 'R': 'gmsl2'}}).cables == {'R': 'gmsl2'}


# =========================================================================== the cleaning study's cache key
def test_the_cleaning_key_follows_the_body_and_the_rig_parts():
    """The dirt scores the cleaning study reads come from the body, the rig parts and the housings (core.exposure): a
    new body or a mast used to leave the old result current on the page and in the harness."""
    from vantage.core import cleaning as CL
    from vantage.core.project import RigPart
    p = samples.tigor_sample_project()
    p.active_uid = p.variants[4].uid
    k0 = CL.cache_key(p)
    assert CL.cache_key(p) == k0                                  # stable
    q = samples.tigor_sample_project()
    q.active_uid = q.variants[4].uid
    q.vehicle.mesh.vertices = q.vehicle.mesh.vertices * np.array([1.0, 1.0, 1.05])      # a taller body
    assert CL.cache_key(q) != k0
    r = samples.tigor_sample_project()
    r.active_uid = r.variants[4].uid
    r.rig = list(r.rig) + [RigPart(name='Mast', kind='cylinder', x=1.0, y=0.0, z=1.7, height=0.5, radius=0.015)]
    assert CL.cache_key(r) != k0


# =========================================================================== the tunnel's ray-box test
def test_box_hit_matches_the_nan_aware_reference():
    from vantage.core.event_camera import _box_hit
    rng = np.random.default_rng(7)
    D = rng.normal(size=(5000, 3))
    D[::7, 1] = 0.0                       # rays along a face: 0/0 there
    D[::11, 2] = 0.0
    lo, hi = np.array([5.0, -0.9, 0.0]), np.array([9.5, 0.9, 1.5])
    for P in (np.array([1.0, 0.0, 0.5]), np.array([5.0, -0.9, 1.0])):
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (lo[None] - P[None]) / D, (hi[None] - P[None]) / D
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        ref = np.where((tmax >= tmin) & (tmin > 1e-6), tmin, np.inf)
        assert np.array_equal(_box_hit(P, D, lo, hi), ref)


# =========================================================================== the event page and the traffic page
def test_the_event_page_follows_edits_only_while_a_run_is_quick():
    from vantage.ui.workspaces import event_ws as EW
    auto = EW.EventPage.auto.fget
    assert auto(SimpleNamespace(result=None))                     # the first run when the page shows
    assert auto(SimpleNamespace(result=SimpleNamespace(metrics={'seconds': 1.5})))
    assert not auto(SimpleNamespace(result=SimpleNamespace(metrics={'seconds': EW.AUTO_MAX_S + 20})))
    assert not auto(SimpleNamespace(result=SimpleNamespace(metrics={})))


def test_the_traffic_page_says_why_a_variant_without_cameras_has_no_result():
    """It said "Cancelled" (the base's word for a run that returns nothing)."""
    from vantage.core.analysis import Engine
    from vantage.core.project import Variant
    from vantage.ui.workspaces.traffic_ws import TrafficPage
    p = samples.tigor_sample_project()
    v = Variant(name='empty')
    p.variants.append(v)
    p.active_uid = v.uid
    page = SimpleNamespace(_bodies={})
    with pytest.raises(ValueError, match='no visible camera'):
        TrafficPage.compute(page, p, Engine(), None, lambda: False)
    assert TrafficPage.compute(page, p, Engine(), None, lambda: True) is None     # cancelled: still None


def test_finite_settings_after_damage():
    from vantage.core.perception import PerceptionSettings
    s = PerceptionSettings.from_dict({'required': {'front': float('nan'), 'left': 'x', 'rear': -5}, 'classes': 3})
    assert all(math.isfinite(v) and v >= 0 for v in s.required.values()) and len(s.classes) == 4


# =========================================================================== GNSS sky view: a blocker left with no rays
def test_the_sky_view_survives_a_blocker_hidden_behind_a_nearer_one():
    """Every built-in sensor model on the roof and the bumpers: a part first met by some rays had all of them taken by
    a nearer housing, and the study raised (the minimum distance of no rays). Each blocker listed has rays."""
    from vantage.core import gnss as G
    from vantage.core.analysis import Engine
    from vantage.core.project import Sensor
    from vantage.core.sensors import builtin_sensor_models, default_pose
    p = samples.tigor_sample_project()
    v = p.variants[4]
    p.active_uid = v.uid
    sens = []
    for i, m in enumerate(builtin_sensor_models()):
        pose = default_pose(m.kind, m, p.vehicle.mesh)
        pose['x'] = pose.get('x', 0.0) + 0.01 * i
        sens.append(Sensor(tag=f'S{i}', name=m.name, kind=m.kind, model_id=m.id, **pose))
    v.sensors = sens
    res = G.run(p, Engine())
    assert len(res.antennas) == 2
    for sv in res.antennas:
        for b in sv.blockers:
            assert b['share_all'] > 0 and math.isfinite(b['nearest_m'])


# =========================================================================== the 360 mast standing in a sensor
def _mast_quick():
    from vantage.core import mast360 as MS
    return MS.Mast360Settings.from_dict({'heights_m': [0.5], 'include_current': False, 'az_step_deg': 6.0,
                                         'el_step_deg': 1.0, 'cell_m': 0.25, 'radius_m': 3.0})


@pytest.mark.slow
def test_the_mast_over_the_roof_lidar_is_flagged():
    """The default place is over the cameras' centre, 9 mm clear of the data rig's roof lidar: with the lidar moved
    under it, the tube runs through the lidar, and the study said nothing of it."""
    from vantage.core import mast360 as MS
    p = samples.tigor_sample_project()
    p.active_uid = p.variants[4].uid                  # the data rig: L1 on the roof
    st = _mast_quick()
    pl = MS.placement_of(p, p.variant, st)
    assert MS.clashes(p, p.variant, pl, pl['base_z_m'] + 0.5) == []
    lidar = p.variant.sensors[0]
    lidar.x = pl['x_m'] - 0.03
    res = MS.run(p, settings=st, use_cache=False)
    assert [c['tag'] for c in res.placement['clashes']] == ['L1']
    assert any('run through L1' in n for n in res.notes) and res.findings == []      # not on the car yet: a note
    pl = res.placement
    MS.add_360_mast(p, p.variant, pl['x_m'], pl['y_m'], pl['base_z_m'], 0.5)
    res = MS.run(p, settings=st, use_cache=False)
    clash = [f for f in res.findings if f['kind'] == 'clash']
    assert len(clash) == 1 and clash[0]['severity'] == 'serious' and clash[0]['camera'] == 'L1'
    # moved clear of it: nothing
    MS.add_360_mast(p, p.variant, pl['x_m'] - 0.6, pl['y_m'], None, None)
    res = MS.run(p, settings=st, use_cache=False)
    assert res.placement['clashes'] == [] and not any(f['kind'] == 'clash' for f in res.findings)


# =========================================================================== figures said as they are
def test_the_aero_battery_is_marked_assumed_until_it_is_set():
    """The range figures use a 40 kWh battery no vehicle has stated: the data, the finding and the page say so."""
    from vantage.core import aero as AE
    p = samples.tigor_sample_project()
    p.active_uid = p.variants[4].uid
    veh = AE.vehicle_defaults(p, AE.settings_of(p))
    assert veh['battery_kwh'] == 40.0 and veh['battery_source'].startswith('assumed')
    res = AE.run(p)
    summ = next(f for f in res.findings if f['kind'] == 'summary')
    assert 'kWh (assumed))' in summ['message'] and AE.battery_note(res.vehicle) == ' (assumed)'
    p.analysis.aero = {'battery_kwh': 26.0}
    res = AE.run(p)
    assert res.vehicle['battery_source'] == 'set' and AE.battery_note(res.vehicle) == ''
    assert '26 kWh).' in next(f for f in res.findings if f['kind'] == 'summary')['message']


def test_the_lidar_pattern_counts_the_whole_frame():
    """The page said "60,000 points" for an OS1-128 frame: the picture's thinned count, not the frame's 131 072."""
    from vantage.core import lidar_patterns as LP
    p = samples.tigor_sample_project()
    p.active_uid = p.variants[4].uid
    res = LP.run(p, use_cache=False)
    row = res.lidars[0]
    assert row['frame_points'] == 128 * 1024 and len(res.clouds[row['uid']]['frame']) == 60000


def test_a_radar_range_at_the_end_of_the_search_is_a_lower_bound():
    from vantage.ui.workspaces.imaging_radar_ws import _reach
    st = SimpleNamespace(max_range_m=400.0)
    assert _reach(400.0, st) == '≥ 400' and _reach(399.9, st) == '≥ 400' and _reach(171.2, st) == '171'


def test_the_frame_modes_status_without_a_frame():
    from vantage.ui.workspaces.fea_ws import FEAPage
    empty = SimpleNamespace(variant='Data rig', modes=[], stats={'nodes': 0, 'elements': 0, 'dofs': 0}, seconds=0.0)
    assert FEAPage.describe(None, empty) == 'Data rig: no frame to analyse'
    one = SimpleNamespace(variant='V', modes=[{}], stats={'dofs': 1200}, seconds=1.25)
    assert FEAPage.describe(None, one) == 'V: 1 modes, 1,200 DOFs · 1.2 s'


# =========================================================================== the cleaning study's dirt scores
def test_the_dirt_scores_alone_match_the_exposure_study():
    """The cleaning study ran the whole sun and dirt study (the sun's campaign) for the dirt scores alone; they are now
    worked out on their own, to the same figures."""
    from vantage.core import exposure as EXP
    from vantage.core.analysis import Engine
    p = samples.tigor_sample_project()
    eng = Engine()
    for vi in (0, 4):
        p.active_uid = p.variants[vi].uid
        p.analysis.exposure = {'recessed': [p.variant.cameras[1].uid]}
        ex = EXP.run(p, eng)
        full = {it.uid: float(it.dirt['score']) for it in ex.items if it.kind in ('camera', 'lidar')}
        assert EXP.dirt_scores(p, eng) == full and len(full) == len(p.variant.cameras) + (vi == 4)
        assert EXP.dirt_scores(p) == {it.uid: float(it.dirt['score']) for it in EXP.run(p).items
                                      if it.kind in ('camera', 'lidar')}


def test_the_recorders_write_rate_says_where_it_comes_from():
    """1500 MB/s is the platform library's assumption about one NVMe drive: the recording budget showed it as a
    figure like any other."""
    from vantage.core import recording as RB
    p = samples.tigor_sample_project()
    assert RB.write_source(p).startswith('assumed')
    doc = RB.to_doc(RB.budget(p), p)
    assert doc['totals']['write_available_source'].startswith('assumed')
    p.analysis.recording = {'write_mb_s': 3000.0}
    assert RB.write_source(p) == 'set' and RB.settings_of(p).write_mb_s == 3000.0
    p.analysis.recording = 'damaged'
    assert RB.write_source(p).startswith('assumed')


# =========================================================================== the ISP masks, traced once per design
def test_the_isp_masks_are_traced_once_per_design(monkeypatch):
    """An edit of the exposure-metering settings traced every camera's mask again (most of the study's seconds at the
    full sensor resolution); the masks are kept per design and camera, and a camera edit traces again."""
    from vantage.core import isp_photometrics as I
    from vantage.core.analysis import Engine
    p = samples.tigor_sample_project()
    eng = Engine()
    vg = eng.vehicle_geom(p, p.variant)
    traced = []
    real = I._trace_mask

    def counting(*a, **k):
        traced.append(a[1].tag)
        return real(*a, **k)
    monkeypatch.setattr(I, '_trace_mask', counting)
    I._MASKS.clear()
    cam = p.variant.cameras[0]
    m1 = I.camera_mask(p, eng, cam, 2.0, 96, 77, vg)
    m2 = I.camera_mask(p, eng, cam, 2.0, 96, 77, vg)
    assert traced == ['F'] and np.array_equal(m1, m2) and m1 is not m2
    m2[:] = 0                                                        # a copy: the kept mask is not changed
    assert np.array_equal(I.camera_mask(p, eng, cam, 2.0, 96, 77, vg), m1) and traced == ['F']
    I.camera_mask(p, eng, cam, 3.0, 96, 77, vg)                      # another margin: traced
    assert traced == ['F', 'F']
    cam.pitch += 1.0                                                 # the camera moved: traced again
    m3 = I.camera_mask(p, eng, cam, 2.0, 96, 77, eng.vehicle_geom(p, p.variant))
    assert traced == ['F', 'F', 'F'] and not np.array_equal(m3, m1)
    cam.pitch -= 1.0
    assert np.array_equal(real(eng, cam, I.resolve(p.module_for(cam), p.lens_for(cam)), 2.0, 96, 77, vg), m1)


def test_the_mast_page_says_why_there_is_no_result():
    from vantage.ui.workspaces.mast360_ws import Mast360Page
    with pytest.raises(ValueError, match='no vehicle body'):
        Mast360Page.compute(SimpleNamespace(), samples.blank_project(), None, None, lambda: False)
    assert Mast360Page.compute(SimpleNamespace(), samples.blank_project(), None, None, lambda: True) is None


def test_the_uplink_agrees_with_compute_and_links():
    """The recording budget put the CAN radar's 0.5 Mbit/s on the switch's uplink (126.3 Mbit/s on the data rig)
    where Compute and links does not (125.8): a CAN or serial sensor is not on the switch."""
    from vantage.core import platforms as PL
    from vantage.core import recording as RB
    p = samples.tigor_sample_project()
    p.active_uid = p.variants[4].uid
    rec, pl = RB.budget(p), PL.run(p)
    eth = pl.units[0]['ethernet']
    assert rec.totals['uplink_mbps'] == pytest.approx(eth['load_mbps'])
    assert rec.totals['networked'] == len(eth['sensors']) == 5
    assert 'RD1' not in next(f for f in rec.findings if f['kind'] == 'uplink')['tags']


# =========================================================================== lead follow-ups: the traffic side, one disk verdict
def test_the_thermal_pedestrian_stands_on_the_kerb_of_the_projects_traffic():
    """It stood 1.5 m to the right (right-hand traffic's kerb) in left-hand traffic too, on the dark side of the
    mirrored low beam: F's low-beam range fell from 44 m to 8 m. Left traffic mirrors it; right is unchanged."""
    from vantage.core import thermal_ir as TH
    from vantage.core.analysis import Engine
    eng = Engine()

    def low_beam(p):
        s = TH.summary(TH.run(p, eng))
        return {cid: (c['visible_low_beam'] or {}).get('range_m') for cid, c in s['conditions'].items()}
    right = samples.tigor_sample_project()
    assert TH.settings_of(right).lateral_m == -1.5 and right.analysis.weather == {}       # the sample keeps right
    r = low_beam(right)
    left = samples.tigor_sample_project()
    left.analysis.weather = {'traffic': 'left'}
    assert TH.settings_of(left).lateral_m == 1.5
    lf = low_beam(left)
    assert all(lf[k] == pytest.approx(r[k], rel=0.02) for k in r)                          # the mirror image
    left.analysis.thermal = {'lateral_m': -1.5}                                            # a saved place is kept
    assert TH.settings_of(left).lateral_m == -1.5
    old = low_beam(left)
    assert old['clear_night'] < 0.5 * r['clear_night']


def test_the_wipers_drive_side_follows_the_traffic_side_unless_saved():
    from vantage.core import materials as M
    from vantage.core import wipers as W
    p = samples.tigor_sample_project()
    assert W.drive_default(p) == ('lhd', 'assumed: left-hand drive')
    st, src = W.settings_for(p)
    assert (st.drive, src) == ('lhd', 'assumed: left-hand drive')
    k0 = M._key(p)
    p.analysis.weather = {'traffic': 'left'}
    assert W.settings_for(p)[0].drive == 'rhd' and W.settings_for(p)[1].startswith('from the traffic side')
    assert M._key(p) != k0                                       # the cached materials run follows it
    p.analysis.materials = {'wipers': {'drive': 'lhd', 'layout': 'opposed'}}           # a saved drive is kept
    assert W.settings_for(p) == (W.WiperSettings.from_dict({'drive': 'lhd', 'layout': 'opposed'}), 'set')
    p.analysis.weather = {'traffic': ['left']}                   # junk: the assumption
    p.analysis.materials = {}
    assert W.settings_for(p)[1] == 'assumed: left-hand drive'


def test_one_disk_has_one_verdict():
    """Compute and links put the links' 80 % margin on top of the recording budget's 1.3× headroom: the sample's disk
    (96 % with the headroom) was a warning there and "the disks keep up" on the Recording budget page."""
    from vantage.core import platforms as PL
    from vantage.core import recording as RB
    p = samples.tigor_sample_project()
    for write, want in ((None, 'good'), (1700.0, 'good'), (1200.0, 'critical')):
        p.analysis.recording = {} if write is None else {'write_mb_s': write}
        rec = next(f for f in RB.budget(p).findings if f['kind'] == 'write')['severity']
        pl = PL.run(p).units[0]['storage']['severity']
        assert rec == pl == want, (write, rec, pl)
