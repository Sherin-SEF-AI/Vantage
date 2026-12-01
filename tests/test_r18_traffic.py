"""Round 18, package E2 (part 2): the traffic-occlusion study (core/traffic_occlusion.py): neighbouring vehicles as
occluders in the cube maps, what the rig keeps per scene, its findings, files, batch option, tool and registration."""
import copy
import csv
import io
import json
import os

import numpy as np
import pytest

from vantage.core import extent as EX
from vantage.core import perception as PR
from vantage.core import samples
from vantage.core import traffic_occlusion as TO
from vantage.core.analysis import Engine
from vantage.core.occlusion import CubeDepth

BODY = (-0.8, 3.2, 0.9)
FAST = {'azimuths': 120, 'samples': 60}                 # the perception grid the tests run on (the default: 360 × 120)
QUICK = {'cell_m': 0.5}


def _project(variant=None):
    p = samples.tigor_sample_project()
    if variant is not None:
        p.active_uid = p.variants[variant].uid
    p.analysis.perception = dict(FAST)
    p.analysis.traffic = dict(QUICK)
    return p


@pytest.fixture(scope='module')
def sample():
    p = _project()
    eng = Engine()
    eng.vehicle_geom(p)
    return p, eng


@pytest.fixture(scope='module')
def study(sample):
    p, eng = sample
    TO.clear_cache()
    return TO.run(p, eng)


# ============================================================================ the scenes are data
def test_the_neighbour_sizes_are_the_apps_own_class_sizes():
    from vantage.core.bev_backends import CLASS_PRIORS
    for kind, size in CLASS_PRIORS.items():
        assert TO.SIZES[kind] == tuple(size[:3]), kind
    assert set(TO.SIZES) == set(CLASS_PRIORS) | {'box'}


def test_the_scenes_are_where_the_text_says():
    st = TO.TrafficSettings()
    rear, front, _ = BODY
    mid = 0.5 * (rear + front)
    (car,) = TO.scene_neighbours('car_ahead', st, BODY)
    gap = 50.0 / 3.6 * 2.0
    assert car.kind == 'car' and car.x - car.length / 2 == pytest.approx(front + gap) and car.y == 0.0
    (truck,) = TO.scene_neighbours('truck_alongside', st, BODY)
    assert (truck.kind, truck.x, truck.y, truck.yaw) == ('truck', pytest.approx(mid), 3.5, 0.0)
    assert (truck.length, truck.width, truck.height) == (8.0, 2.5, 3.2)
    (bus,) = TO.scene_neighbours('bus_at_junction', st, BODY)
    assert bus.yaw == 90.0 and bus.y == 0.0
    c = bus.corners()
    assert c[:, 0].min() == pytest.approx(front + 6.0) and c[:, 1].max() - c[:, 1].min() == pytest.approx(11.0)
    parked = TO.scene_neighbours('parked_cars', st, BODY)
    assert len(parked) == 6 and all(n.y == pytest.approx(-(1.75 + 0.5 + 1.85 / 2)) for n in parked)
    assert np.allclose(np.diff([n.x for n in parked]), 6.0) and parked[2].x == pytest.approx(mid)
    jam = TO.scene_neighbours('stop_and_go', st, BODY)
    assert len(jam) == 8 and sorted({n.y for n in jam}) == [-3.5, 0.0, 3.5]
    ahead, behind = jam[0], jam[1]
    assert ahead.x - 2.25 == pytest.approx(front + 2.0) and behind.x + 2.25 == pytest.approx(rear - 2.0)
    assert TO.scene_neighbours('no_such_scene', st, BODY) == [] and TO.scene_neighbours('custom', st, BODY) == []
    # the settings move them
    st2 = TO.TrafficSettings.from_dict({'lane_width_m': 3.0, 'speed_kmh': 100, 'time_gap_s': 1.0, 'jam_gap_m': 1.0})
    assert TO.scene_neighbours('truck_alongside', st2, BODY)[0].y == 3.0
    assert TO.scene_neighbours('car_ahead', st2, BODY)[0].x == pytest.approx(front + 100 / 3.6 + 2.25)
    # every preset keeps clear of the car, on any of the library's bodies' sizes
    for body in (BODY, (-1.2, 4.2, 1.1)):
        for sid in TO.SCENE_IDS:
            for n in TO.scene_neighbours(sid, st, body):
                c = n.corners()
                clear = (c[:, 0].min() > body[1] or c[:, 0].max() < body[0] or c[:, 1].min() > body[2]
                         or c[:, 1].max() < -body[2])
                assert clear, (sid, n.name)
    # the same call gives the same scene: nothing random
    assert [n.to_dict() for n in TO.scene_neighbours('stop_and_go', st, BODY)] == [n.to_dict() for n in jam]
    assert 'truck 8 × 2.5 × 3.2 m at x 1.20, y 3.50 m' in TO.describe_scene('truck_alongside', [truck])


def test_a_neighbours_footprint():
    n = TO.Neighbour('n', 'box', 10.0, 2.0, 90.0, 4.0, 2.0, 1.5)
    c = n.corners()
    assert np.allclose(sorted(c[:, 0]), [9, 9, 11, 11]) and np.allclose(sorted(c[:, 1]), [0, 0, 4, 4])
    inside = n.inside([[10.0, 2.0], [10.9, 3.9], [11.1, 2.0], [10.0, 4.1], [8.0, 2.0]])
    assert inside.tolist() == [True, True, False, False, False]
    a = TO.Neighbour('a', 'box', 0.0, 0.0, 30.0, 4.0, 2.0, 1.0)
    P = a.corners()
    area = 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
    assert area == pytest.approx(8.0)


def test_settings_are_tolerant_and_clamped():
    st = TO.TrafficSettings()
    assert st.scenes == list(TO.SCENE_IDS) and st.extent_occlusion == 'on' and st.scene_ids() == list(TO.SCENE_IDS)
    assert TO.TrafficSettings.from_dict(st.to_dict()).to_dict() == st.to_dict()
    assert TO.TrafficSettings.from_dict(None).to_dict() == st.to_dict()
    s = TO.TrafficSettings.from_dict({
        'scenes': ['stop_and_go', 'nope', 'car_ahead'], 'lane_width_m': 99, 'speed_kmh': 'fast', 'cell_m': 0.0001,
        'extent_occlusion': 'off', 'lidars': 'yes', 'issue_roi_loss_pct': -5,
        'neighbours': [{'kind': 'truck', 'x': 20, 'y': -3}, {'kind': 'ufo', 'x': 1, 'y': 9, 'length': 1e9},
                       {'x': 'a', 'y': 0}, 'junk', {'kind': 'bus', 'x': float('nan'), 'y': 0}]})
    assert s.scenes == ['car_ahead', 'stop_and_go']                 # known ids, in the table's order
    assert s.lane_width_m == 6.0 and s.speed_kmh == 50.0 and s.extent_occlusion == 'off' and s.lidars is True
    assert s.issue_roi_loss_pct == 0.0
    assert (s.ahead_m + s.behind_m) * 2 * s.side_m / s.cell_m ** 2 <= TO.MAX_CELLS * 1.0001
    assert [n['kind'] for n in s.neighbours] == ['truck', 'car']
    assert s.neighbours[0]['length'] == 8.0 and s.neighbours[1]['length'] == 30.0
    assert s.scene_ids() == ['car_ahead', 'stop_and_go', 'custom']
    assert TO.TrafficSettings.from_dict({'scenes': 'truck_alongside, bus_at_junction'}).scenes == \
        ['truck_alongside', 'bus_at_junction']
    assert TO.TrafficSettings.from_dict({'scenes': []}).scene_ids() == []
    assert 'issue_roi_loss_pct' not in s.result_dict() and 'lane_width_m' in s.result_dict()
    assert len(TO.TrafficSettings.from_dict({'neighbours': [{'x': i, 'y': 9} for i in range(100)]}).neighbours) == 40
    p = samples.tigor_sample_project()
    assert TO.settings_of(p).to_dict() == st.to_dict()
    p.analysis.traffic = {'speed_kmh': 80}
    from vantage.core.project import AnalysisSettings
    saved = json.loads(json.dumps(p.to_json()['analysis'], default=str))
    assert saved['traffic'] == {'speed_kmh': 80}                     # the slot is saved with the project
    p.analysis = AnalysisSettings.from_dict(saved)
    assert TO.settings_of(p).speed_kmh == 80.0


# ============================================================================ the neighbours in the cube maps
def test_a_box_enters_the_cube_map_where_it_stands():
    pos = np.array([0.0, 0.0, 1.0])
    box = TO.Neighbour('b', 'box', 10.0, 0.0, 0.0, 2.0, 4.0, 2.0)   # its near face at x = 9, y −2..2, z 0..2
    cube = TO.scene_cube(TO.empty_cube(pos), TO.neighbour_solids([box], 's'))
    d = np.array([[1.0, 0.0, 0.0], [9.0, 1.9, 0.9], [9.0, 2.3, 0.0], [9.0, 0.0, 1.3], [-1.0, 0.0, 0.0], [9.0, 0, -0.8]])
    depth = cube.lookup(d)[0]
    assert depth[0] == pytest.approx(9.0, rel=1e-3)
    assert depth[1] == pytest.approx(np.linalg.norm(d[1]), rel=0.01) and depth[5] == pytest.approx(
        np.linalg.norm(d[5]), rel=0.01)
    assert not np.isfinite(depth[[2, 3, 4]]).any()                  # past its side, over its roof, behind the camera
    assert TO.scene_cube(TO.empty_cube(pos), []).depth.shape == (6, 256, 256)
    base = TO.empty_cube(pos)
    assert TO.scene_cube(base, []) is base
    assert [h.key for h in TO.neighbour_solids([box], 's')] == [h.key for h in TO.neighbour_solids([box], 's')]


def test_what_is_nearer_than_a_neighbour_stays_in_front():
    pos = np.array([0.0, 0.0, 1.0])
    n = 256
    depth = np.full((6, n, n), np.inf, np.float32)
    depth[0, 104:140, 100:140] = 2.0                               # something of the car 2 m ahead, left half
    depth[0, 104:140, 140:156] = 20.0                              # … and something beyond the neighbour
    base = CubeDepth(depth, np.full((6, n, n), 90, np.uint8), pos)
    box = TO.Neighbour('b', 'box', 10.0, 0.0, 0.0, 2.0, 8.0, 3.0)
    cube = TO.scene_cube(base, TO.neighbour_solids([box]))
    assert np.all(cube.depth[0, 104:140, 100:140] == 2.0)          # the car's own part is still the nearest
    assert np.all(cube.depth[0, 104:140, 140:156] < 9.6)           # the neighbour in front of what lay beyond
    assert np.all(base.depth[0, 104:140, 140:156] == 20.0)         # the engine's map is not written to
    assert (cube.hid[0, 104:140, 100:140] == -1).all() and (cube.hid[0, 104:140, 140:156] == 0).all()


def test_a_camera_above_the_roof_sees_past_the_truck():
    (truck,) = TO.scene_neighbours('truck_alongside', TO.TrafficSettings(), BODY)
    solids = TO.neighbour_solids([truck])
    ground = np.array([[1.2, 50.0, 0.0], [1.2, 30.0, 0.0], [1.2, 8.0, 0.0]])
    seen = {}
    for name, pos in (('mirror', np.array([1.9, 0.94, 0.95])), ('roof', np.array([1.2, 0.0, 3.6]))):
        cube = TO.scene_cube(TO.empty_cube(pos), solids)
        d = ground - pos
        dist = np.linalg.norm(d, axis=1)
        seen[name] = (cube.lookup(d)[0] > dist - (0.02 + 0.01 * dist)).tolist()
    # from 3.6 m the line over the far edge of the roof (y 4.75 m, 3.2 m up) meets the ground 42.75 m out
    assert seen['roof'] == [True, False, False] and seen['mirror'] == [False, False, False]
    ped = PR.ObjectClass('Pedestrian', 1.7, 0.5, 24.0)
    cube = TO.scene_cube(TO.empty_cube(np.array([1.2, 0.0, 3.6])), solids)
    v = EX.visibility([1.2, 0.0, 3.6], [[1.2, 30.0], [1.2, 15.0]], ped, cube, EX.ExtentSettings(mode='on', rows=16))
    # at 30 m the truck hides a pedestrian below 3.6 − 0.4·30/4.75 = 1.07 m: 37 % of it shows; at 15 m none of it
    assert v.fraction[0] == pytest.approx(1 - 1.074 / 1.7, abs=1 / 32 + (2 / 256) * 30 / 1.7) and v.fraction[1] == 0.0


def test_the_scene_engine_wraps_the_engines_maps(sample):
    p, eng = sample
    vg = eng.vehicle_geom(p)
    cam = p.variant.cameras[4]                                     # QL, on the left
    nbs = TO.scene_neighbours('truck_alongside', TO.TrafficSettings(), BODY)
    se = TO.SceneEngine(eng, vg, nbs, 'truck_alongside')
    assert se.vehicle_geom(p) is vg and se.vg is vg
    own = eng.cube(cam.pos(), vg)
    cube = se.cube(cam.pos())
    assert se.cube(cam.pos()) is cube and cube is not own
    assert np.all(cube.depth <= own.depth) and (cube.depth < own.depth).any()
    left = np.array([[0.0, 1.0, 0.1]])
    assert not np.isfinite(own.lookup(left)[0][0])
    assert cube.lookup(left)[0][0] == pytest.approx(3.5 - 1.25 - cam.y, rel=0.02)     # the truck's near side
    assert TO.SceneEngine(eng, vg, []).cube(cam.pos()) is own                          # no neighbours: the engine's own


# ============================================================================ the study
def test_the_empty_road_is_the_perception_range_by_extent(sample, study):
    p, eng = sample
    st = PR.PerceptionSettings.from_dict({**FAST, 'extent_occlusion': 'on'})
    pr = PR.analyse(p, eng, settings=st, weather='clear')
    e = study.empty
    for k, cls in enumerate(pr.classes):
        assert e['classes'][cls.name]['ahead_m'] == float(pr.far[k, 0])
        assert e['classes'][cls.name]['median_m'] == float(np.median(pr.far[k]))
    assert e['passed'] == pr.metrics['passed'] and e['checks'] == 32
    assert study.extent == {'mode': 'on', 'min_visible': 0.5, 'samples': [5, 8], 'min_visible_status': 'assumed'}
    res = eng.analyse(p)
    assert e['roi']['covered_pct'] == pytest.approx(res.metrics['covered_pct'], abs=1e-9)
    assert e['roi']['area_m2'] == pytest.approx(res.metrics['roi_area'])
    g = study.grid
    assert (g['nx'], g['ny'], g['cell']) == (180, 60, 0.5)
    assert 0 < e['ground']['seen_m2'] <= e['ground']['map_area_m2'] < 90 * 30


def test_every_scene_loses_and_never_gains(study):
    assert [s['id'] for s in study.scenes] == list(TO.SCENE_IDS)
    for s in study.scenes:
        g = s['ground']
        assert g['seen_m2'] <= g['seen_empty_m2'] and g['lost_m2'] == pytest.approx(g['seen_empty_m2'] - g['seen_m2'])
        assert g['occupied_m2'] + g['shadowed_m2'] == pytest.approx(g['lost_m2']) and 0 < g['lost_pct'] < 100
        foot = sum(n['length'] * n['width'] for n in s['neighbours'])
        assert g['occupied_m2'] == pytest.approx(foot, rel=0.25)   # the ground they stand on (0.5 m cells here)
        r = s['roi']
        assert r['covered_pct'] <= r['covered_empty_pct'] and r['occupied_pct'] + r['shadowed_pct'] == pytest.approx(
            r['lost_pct'])
        assert s['passed'] <= s['passed_empty'] == study.empty['passed']
        for c in s['classes'].values():
            assert 0 <= c['kept_area_pct'] <= 100 and c['ahead_m'] <= c['ahead_empty_m'] + 1e-9
            for d in c['sectors'].values():
                assert d['min_m'] <= d['min_empty_m'] + 1e-9 and 0 <= d['region_lost_pct'] <= 100
                assert d['pass'] == (d['min_m'] >= d['required_m'])
        for c in s['cameras']:
            assert 0 <= c['ground_kept_pct'] <= 100 and c['ground_seen_m2'] <= c['ground_seen_empty_m2'] + 1e-9
            assert all(0 <= d['kept_area_pct'] <= 100 for d in c['classes'].values())
        m = study.maps[s['id']]
        assert m.shape == (60, 180) and set(np.unique(m)) <= {-1, 0, 1, 2, 3}
        assert (m == 3).sum() * 0.25 == pytest.approx(g['occupied_m2']) and (m == 1).sum() * 0.25 == pytest.approx(
            g['seen_m2'])


def test_the_car_ahead_cuts_the_range_ahead_and_nothing_else(study):
    s = study.scene('car_ahead')
    car = s['neighbours'][0]
    rear_from_middle = car['x'] - car['length'] / 2 - 1.2
    for name in ('Car', 'Pedestrian'):
        c = s['classes'][name]
        assert c['ahead_empty_m'] > 55 and rear_from_middle - 4 < c['ahead_m'] < rear_from_middle + 1
        assert c['kept_area_pct'] > 95
        for sec in ('left', 'right', 'rear', 'rear-left', 'rear-right'):
            assert c['sectors'][sec]['min_m'] == c['sectors'][sec]['min_empty_m']
    kept = {c['tag']: c['ground_kept_pct'] for c in s['cameras']}
    assert kept['F'] < 100 and kept['R'] == kept['QL'] == kept['QR'] == 100
    assert s['roi']['lost_pct'] == 0 and not [f for f in study.findings if f['scene'] == 'car_ahead']


def test_the_truck_takes_the_left_side(study):
    s = study.scene('truck_alongside')
    kept = {c['tag']: c['ground_kept_pct'] for c in s['cameras']}
    assert kept['QL'] < 10 and kept['ML'] < 80 and kept['MR'] == kept['QR'] == 100
    ped = s['classes']['Pedestrian']
    assert not ped['sectors']['left']['pass'] and ped['sectors']['left']['pass_empty']
    assert ped['sectors']['left']['region_lost_pct'] > 90
    assert ped['sectors']['right']['min_m'] == ped['sectors']['right']['min_empty_m']
    assert ped['sectors']['right']['region_lost_pct'] == 0 and ped['ahead_m'] == ped['ahead_empty_m']
    assert s['roi']['occupied_pct'] > 5 and s['roi']['lost_pct'] == pytest.approx(
        s['roi']['occupied_pct'] + s['roi']['shadowed_pct'])
    kinds = {f['kind'] for f in study.findings if f['scene'] == 'truck_alongside'}
    assert {'range', 'region'} <= kinds
    msg = next(f['message'] for f in study.findings if f['scene'] == 'truck_alongside' and f['kind'] == 'range')
    assert msg.startswith('Truck alongside in the next lane:') and 'left' in msg and 'required' in msg


def test_the_bus_and_the_jam(study):
    bus, jam = study.scene('bus_at_junction'), study.scene('stop_and_go')
    assert bus['classes']['Car']['ahead_m'] < 12 and bus['ground']['lost_pct'] > 30
    assert {c['tag']: c['ground_kept_pct'] for c in bus['cameras']}['R'] == 100
    assert jam['passed'] == 0 and jam['ground']['lost_pct'] > bus['ground']['lost_pct']
    assert all(c['kept_area_pct'] < 25 for c in jam['classes'].values())


def test_the_roi_finding_and_the_thresholds(sample, study):
    p, eng = sample
    assert not [f for f in study.findings if f['kind'] == 'roi']   # the truck stands on 9.8 %: under the 10 % default
    st = TO.TrafficSettings.from_dict({**QUICK, 'issue_roi_loss_pct': 5, 'issue_region_loss_pct': 100})
    res = TO.run(p, eng, settings=st)
    assert res is not study and [s['ground'] for s in res.scenes] == [s['ground'] for s in study.scenes]
    roi = [f for f in res.findings if f['kind'] == 'roi']
    assert {f['scene'] for f in roi} >= {'truck_alongside'} and all(f['severity'] == 'warning' for f in roi)
    assert 'More than the 5 % this study warns at' in roi[0]['message']
    assert not [f for f in res.findings if f['kind'] == 'region']


def test_issues_come_from_the_cached_result_only(sample, study):
    from vantage.core import rules
    p, eng = sample
    assert 'traffic_occlusion' in rules.ISSUES18
    got = TO.issues(p)
    assert len(got) == len(study.findings) and all(i.action == 'traffic' and i.severity == 'warning' for i in got)
    assert got[0].objects in TO.SCENE_LABEL.values()
    q = copy.deepcopy(p)
    q.analysis.traffic = {'cell_m': 0.5, 'speed_kmh': 77}          # another design: not computed, so nothing
    assert TO.cached(q) is None and TO.issues(q) == []
    for c in q.variant.cameras:
        c.visible = False
    assert TO.issues(q) == []


def test_the_result_is_cached_and_the_same_on_every_run(sample, study):
    p, eng = sample
    assert TO.run(p, eng) is study and TO.cached(p) is study
    assert TO.cache_key(p) == TO.cache_key(copy.deepcopy(p))
    q = copy.deepcopy(p)
    q.analysis.traffic = {**QUICK, 'lane_width_m': 3.25}
    assert TO.cache_key(q) != TO.cache_key(p)
    q = copy.deepcopy(p)
    q.analysis.perception = {**FAST, 'extent_min_visible': 0.3}
    assert TO.cache_key(q) != TO.cache_key(p)                       # the thresholds it borrows are in the key
    st = TO.TrafficSettings.from_dict({**QUICK, 'scenes': ['parked_cars']})
    a = TO.run(p, eng, settings=st, use_cache=False)
    b = TO.run(p, Engine(), settings=st, use_cache=False)           # another engine, other caches: the same figures
    da, db = TO.to_doc(a, p), TO.to_doc(b, p)
    da.pop('seconds'), db.pop('seconds')
    assert da == db and np.array_equal(a.maps['parked_cars'], b.maps['parked_cars'])
    assert da['scenes'][0] == TO.to_doc(study, p)['scenes'][3]      # a scene does not depend on the others
    assert TO.run(p, eng, cancel=lambda: True, use_cache=False) is None


def test_extent_off_judges_by_the_centre(sample, study):
    p, eng = sample
    st = TO.TrafficSettings.from_dict({**QUICK, 'scenes': ['truck_alongside'], 'extent_occlusion': 'off'})
    res = TO.run(p, eng, settings=st)
    assert res.extent['mode'] == 'off'
    pr = PR.analyse(p, eng, settings=PR.PerceptionSettings.from_dict(FAST), weather='clear')
    assert res.empty['classes']['Car']['median_m'] == float(np.median(pr.far[0]))
    assert res.scenes[0]['ground'] == study.scene('truck_alongside')['ground']          # the ground has no extent


def test_the_projects_own_neighbours_are_a_scene(sample):
    p, eng = sample
    st = TO.TrafficSettings.from_dict({**QUICK, 'scenes': [], 'neighbours': [
        {'name': 'van', 'kind': 'box', 'x': 9.0, 'y': 0.5, 'yaw': 10, 'length': 5.0, 'width': 2.0, 'height': 2.6},
        {'kind': 'car', 'x': 1.0, 'y': 0.3}]})
    res = TO.run(p, eng, settings=st)
    (s,) = res.scenes
    assert s['id'] == 'custom' and s['label'] == 'The project\'s own neighbours'
    assert [n['name'] for n in s['neighbours']] == ['van', 'car 2'] and s['neighbours'][1]['length'] == 4.5
    assert any('car 2 overlaps the car\'s own bounding box' in n for n in res.notes)
    assert s['classes']['Car']['ahead_m'] < s['classes']['Car']['ahead_empty_m']
    none = TO.run(p, eng, settings=TO.TrafficSettings.from_dict({**QUICK, 'scenes': []}))
    assert none.scenes == [] and 'only the empty road' in none.notes[0] and TO._text(none).startswith('No traffic')


def test_lidars_are_followed_on_the_data_rig():
    p = _project(variant=4)
    eng = Engine()
    st = TO.TrafficSettings.from_dict({**QUICK, 'scenes': ['truck_alongside', 'bus_at_junction']})
    res = TO.run(p, eng, settings=st)
    assert res.variant == p.variant.name and res.empty['lidar_ground_m2'] > 500
    for s in res.scenes:
        (lid,) = s['lidars']
        assert lid['tag'] == 'L1' and lid['height_m'] > 1.4 and 0 < lid['ground_kept_pct'] < 100
        assert lid['ground_seen_m2'] <= lid['ground_seen_empty_m2']
        assert s['lidar_ground']['kept_pct'] == pytest.approx(lid['ground_kept_pct'])
    truck = res.scene('truck_alongside')
    left = min(c['ground_kept_pct'] for c in truck['cameras'])
    assert truck['lidars'][0]['ground_kept_pct'] > 80 > left        # 1.6 m up it looks over more than a mirror camera
    off = TO.run(p, eng, settings=TO.TrafficSettings.from_dict({**st.to_dict(), 'lidars': False}))
    assert off.scenes[0]['lidars'] == [] and off.scenes[0]['lidar_ground'] is None
    # by variant name from another active variant: the same result
    q = _project()
    r2 = TO.run(q, Engine(), settings=st, variant=p.variant.name, use_cache=False)
    assert r2.variant == p.variant.name and r2.scenes[0]['ground'] == res.scenes[0]['ground']


def test_nothing_to_do_without_a_body_or_a_camera(sample):
    p, eng = sample
    q = copy.deepcopy(p)
    for c in q.variant.cameras:
        c.visible = False
    assert TO.run(q, eng) is None and TO.export_names(q) == []
    from vantage.core.samples import blank_project
    b = blank_project()
    assert TO.run(b, Engine()) is None and TO.export_names(b) == []


# ============================================================================ documents and files
def test_summary_and_document(sample, study):
    p, _ = sample
    s = TO.summary(study)
    assert s['schema'] == TO.SCHEMA and s['text'].startswith('5 traffic scenes; the most ground is lost in "Dense')
    assert [x['id'] for x in s['scenes']] == list(TO.SCENE_IDS) and len(s['findings']) == len(study.findings)
    truck = s['scenes'][1]
    assert truck['classes']['Pedestrian']['sectors_lost'] == ['front-left', 'left', 'rear-left']
    assert {c['tag'] for c in truck['cameras']} == {'F', 'R', 'ML', 'MR', 'QL', 'QR'}
    assert any('assumed' in a for a in s['assumed']) and s['limits'] and len(json.dumps(s)) < 40000
    doc = TO.to_doc(study, p)
    assert doc['schema'] == 'vantage.traffic_occlusion/1' and doc['frame'].startswith('vehicle')
    assert doc['settings']['cell_m'] == 0.5 and doc['sizes']['truck'] == [8.0, 2.5, 3.2]
    assert doc['method'].startswith('Traffic occlusion') and 'core.housings.layer' in doc['method']
    again = json.loads(json.dumps(doc))
    assert again == doc and len(doc['scenes']) == 5
    assert doc['scenes'][0]['text'].startswith('Car ahead at a time gap. car ahead: car 4.5 × 1.85 × 1.5 m')


def test_the_csv_files(study):
    rows = list(csv.reader(io.StringIO(TO.scenes_csv(study))))
    assert tuple(rows[0]) == TO.SCENE_COLUMNS and len(rows) == 1 + 5 * 4 * 8      # scenes × classes × sectors
    r = dict(zip(rows[0], next(x for x in rows[1:] if x[:3] == ['truck_alongside', 'Pedestrian', 'left'])))
    assert r['pass_empty'] == '1' and r['pass'] == '0' and float(r['required_m']) == 25.0
    cams = list(csv.reader(io.StringIO(TO.cameras_csv(study))))
    assert tuple(cams[0]) == TO.CAMERA_COLUMNS and len(cams) == 1 + 5 * 6 * 4     # scenes × cameras × classes
    assert {x[2] for x in cams[1:]} == {'camera'}


def test_the_png_maps_and_the_export(sample, study, tmp_path):
    import cv2
    p, eng = sample
    png = TO.map_png(study, 'truck_alongside')
    assert png[:8] == b'\x89PNG\r\n\x1a\n'
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[0] > 400 and img.shape[1] >= 620
    cols = {tuple(c) for c in img.reshape(-1, 3)[::7].tolist()}
    assert tuple(TO._COLOURS[1][1]) in cols and tuple(TO._COLOURS[2][1]) in cols          # still seen, hidden
    names = TO.export_names(p)
    assert names == list(TO.FILE_NAMES) + [f'traffic_occlusion_{s}.png' for s in TO.SCENE_IDS]
    paths = TO.export(study, p, str(tmp_path / 'out'))
    assert [os.path.basename(x) for x in paths] == names and all(os.path.getsize(x) > 100 for x in paths)
    assert json.loads(open(paths[0], encoding='utf-8').read())['schema'] == TO.SCHEMA
    text = TO.export_preview(TO.files(study, p))
    assert text.startswith('5 traffic scenes') and 'Truck alongside in the next lane: ground kept per camera' in text
    # the Export dialog's format
    from vantage.core import exporters18
    assert exporters18.FORMATS18['traffic_occlusion']['module'] == 'traffic_occlusion'
    files = exporters18.files('traffic_occlusion', p, p.variant, eng)
    assert [n for n, _ in files] == [f'traffic_occlusion/{n}' for n in names]


# ============================================================================ batch, tool, registration
def test_the_batch_option(sample, tmp_path, capsys):
    from vantage import batch, batch18
    from vantage.mcp import batchrun
    assert 'traffic_occlusion' in batch18.ROUND18_OPTIONS and 'traffic_occlusion' in batch.ROUND18_OPTIONS
    assert batch._GOES_WITH[('traffic_scenes', 'traffic_speed')] == ('traffic_occlusion',)
    for flag in ('--traffic-occlusion', '--traffic-scenes', '--traffic-speed'):
        assert flag in batchrun.ALLOW
    args = batch.parser().parse_args(['x.vantage', '--traffic-occlusion'])
    assert args.traffic_occlusion == '-' and args.traffic_scenes is None
    with pytest.raises(SystemExit, match='goes with --traffic-occlusion'):
        batch._modifiers(batch.parser().parse_args(['x.vantage', '--traffic-scenes', 'car_ahead']))
    p, eng = sample
    helpers = {'out': batch._out, 'stamped': batch._stamped, 'progress': batch._progress_line}
    out = tmp_path / 'to'
    args = batch.parser().parse_args(['x.vantage', '--traffic-occlusion', str(out), '--traffic-scenes',
                                      'truck_alongside,car_ahead', '--traffic-speed', '30'])
    assert batch18.run_round18(p, eng, args, helpers) == 3          # the truck's findings
    assert sorted(os.listdir(out)) == sorted(list(TO.FILE_NAMES) + ['traffic_occlusion_car_ahead.png',
                                                                    'traffic_occlusion_truck_alongside.png'])
    doc = json.loads((out / TO.FILE_NAMES[0]).read_text('utf-8'))
    assert doc['settings']['speed_kmh'] == 30.0 and [s['id'] for s in doc['scenes']] == ['car_ahead',
                                                                                       'truck_alongside']
    gap = doc['scenes'][0]['neighbours'][0]['x'] - 2.25 - 3.215
    assert gap == pytest.approx(30 / 3.6 * 2.0, abs=0.01)
    err = capsys.readouterr().err
    assert 'traffic occlusion: empty road:' in err and 'truck_alongside' in err and 'keeps' in err
    one = tmp_path / 'one.json'
    args = batch.parser().parse_args(['x.vantage', '--traffic-occlusion', str(one), '--traffic-scenes', 'car_ahead'])
    assert batch18.run_round18(p, eng, args, helpers) == 0 and json.loads(one.read_text('utf-8'))['schema'] == TO.SCHEMA
    args = batch.parser().parse_args(['x.vantage', '--traffic-occlusion', '--traffic-scenes', 'jam'])
    assert batch18.run_round18(p, eng, args, helpers) == 2 and 'no scene jam' in capsys.readouterr().err
    q = copy.deepcopy(p)
    for c in q.variant.cameras:
        c.visible = False
    args = batch.parser().parse_args(['x.vantage', '--traffic-occlusion'])
    assert batch18.run_round18(q, eng, args, helpers) == 2


def test_the_assistant_tool(sample, study):
    from vantage.assistant import r18_tools as R
    from vantage.assistant import tools as T
    from vantage.mcp import service

    class TC:
        pass
    tc = TC()
    tc.project, tc.engine, tc.cancel = sample[0], sample[1], None
    assert 'get_traffic_occlusion' in T.BY_NAME and service.HINTS['get_traffic_occlusion'] == 'R'
    out = R.get_traffic_occlusion(tc)
    want = TO.summary(study)
    assert {k: v for k, v in out.items() if k != 'seconds'} == {k: v for k, v in want.items() if k != 'seconds'}
    one = R.get_traffic_occlusion(tc, scene='truck_alongside')
    assert [s['id'] for s in one['scenes']] == ['truck_alongside']
    own = R.get_traffic_occlusion(tc, scene='custom', neighbours=[{'kind': 'bus', 'x': 12.0, 'y': 0.0, 'yaw': 90}])
    assert [s['id'] for s in own['scenes']] == ['custom']
    assert 'bus 1: bus 11 × 2.55 × 3.2 m' in own['scenes'][0]['text']
    assert tc.project.analysis.traffic == QUICK                     # nothing is saved
    assert R.get_traffic_occlusion(tc, scene='nope')['scenes'] == list(TO.SCENE_IDS) + ['custom']
    assert 'error' in R.get_traffic_occlusion(tc, neighbours='a truck')
    assert 'error' in R.get_traffic_occlusion(tc, variant='no such variant')
    json.dumps(out)


def test_the_registry_row_and_the_project_slot():
    from vantage.core import studies
    from vantage.core.project import AnalysisSettings
    s = studies.get('traffic')
    assert s is studies.get('traffic_occlusion') and s.page == 'traffic' and s.core == 'traffic_occlusion'
    assert s.slot == 'traffic' and s.tool == 'get_traffic_occlusion' and not s.missing()
    assert 'traffic' not in studies.problems() and not studies.problems().get('')
    assert 'traffic' in AnalysisSettings.__dataclass_fields__
    assert isinstance(s.settings(samples.tigor_sample_project()), TO.TrafficSettings)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schema = json.load(open(os.path.join(here, 'docs', 'project.schema.json'), encoding='utf-8'))
    props = schema['$defs']['analysis']['properties']
    assert props['traffic']['type'] == 'object' and 'traffic_occlusion.py' in props['traffic']['description']
    assert 'resolution' in props and 'compute_platform' in schema['$defs']       # the others' are untouched


def test_the_docs_draw_the_scenes_in_numbers():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(here, 'docs', 'traffic-occlusion.md'), encoding='utf-8').read()
    for sid, label in TO.SCENES:
        assert f'`{sid}`' in text, sid
    for word in ('27.8 m', '3.5 m', '8.0 × 2.5 × 3.2', '11.0 × 2.55 × 3.2', 'assumed', 'traffic.box_shadow',
                 'traffic.truck_hides_target', '--traffic-occlusion', 'get_traffic_occlusion', 'analysis.traffic'):
        assert word in text, word
    cli = open(os.path.join(here, 'docs', 'command-line.md'), encoding='utf-8').read()
    assert '`--traffic-occlusion [OUT.json\\|DIR]`' in cli and '`--extent-occlusion [OUT.json]`' in cli
    fmt = open(os.path.join(here, 'docs', 'project-format.md'), encoding='utf-8').read()
    assert '`analysis.traffic`' in fmt and 'extent_occlusion' in fmt


def test_the_validation_checks_pass():
    from vantage.validation import suite
    res = suite.run(settings=suite.ValidationSettings.from_dict({'models': ['traffic'], 'quick': True}))
    assert [c.id for c in res.checks] == ['traffic.box_shadow', 'traffic.truck_hides_target']
    assert res.ok, [(c.id, c.error, c.tolerance, c.exception) for c in res.failed]
    shadow = res.check('traffic.box_shadow')
    assert all(r['shadow_m2'] == pytest.approx(r['shadow_m2_exact'], rel=0.08) for r in shadow.detail['cases'])
    truck = res.check('traffic.truck_hides_target').detail['cameras']
    assert truck[1]['seen_exact_pct'] > truck[0]['seen_exact_pct'] + 10          # the roof camera sees more


@pytest.mark.slow
def test_the_headline_figures_on_the_sample_at_the_default_grid():
    """The figures docs/traffic-occlusion.md quotes (the sample's 6-camera variant, every default)."""
    p = samples.tigor_sample_project()
    res = TO.run(p, Engine(), use_cache=False)
    by = {s['id']: s for s in res.scenes}
    assert res.empty['passed'] == 28 and res.empty['classes']['Car']['ahead_m'] == pytest.approx(70.1, abs=0.1)
    assert by['car_ahead']['classes']['Car']['ahead_m'] == pytest.approx(29.6, abs=0.5)
    assert by['truck_alongside']['passed'] == 16 and by['truck_alongside']['roi']['covered_pct'] == pytest.approx(
        90.1, abs=0.3)
    assert by['truck_alongside']['ground']['lost_pct'] == pytest.approx(9.1, abs=0.3)
    assert by['bus_at_junction']['ground']['lost_pct'] == pytest.approx(51.5, abs=1.0)
    assert by['parked_cars']['passed'] == 12 and by['stop_and_go']['passed'] == 0
    assert by['stop_and_go']['ground']['lost_pct'] == pytest.approx(73.8, abs=1.0)
    kept = {c['tag']: c['ground_kept_pct'] for c in by['truck_alongside']['cameras']}
    assert kept['QL'] == pytest.approx(2.1, abs=0.5) and kept['ML'] == pytest.approx(61.4, abs=1.0)
