"""Round 20, I1: the design core (lens model, analysis, project file, caches, rules) made correct and robust.

Each test names the bug it holds fixed: what went wrong before and what the fix does."""
import io
import json
import math
import zipfile

import numpy as np
import pytest

from vantage.core import lens as L
from vantage.core import samples
from vantage.core.analysis import Engine
from vantage.core.project import Project, AnalysisSettings, ROI


@pytest.fixture(scope='module')
def library():
    return L.merge_builtins({}, {})


# ======================================================================= lens model: a curve that folds back
FOLDING_KB = (-0.02194794512563676, -0.20527120018232947, 0.5577941372302249, -0.4968706939230101)   # kitti_4mm's


def test_kb_top_finds_where_a_curve_stops_rising():
    top = L.kb_top(FOLDING_KB)
    assert 0.9 < top < 1.0                                     # about 55° for KITTI's barrel curve
    assert L.dr_dtheta(top - 1e-6, 1.0, 'kannala_brandt', FOLDING_KB) > 0
    assert L.dr_dtheta(top + 1e-3, 1.0, 'kannala_brandt', FOLDING_KB) < 0
    assert L.kb_top((0.0, 0.0, 0.0, 0.0)) == math.pi           # rises all the way: no limit


def test_kb_inverse_stays_on_the_rising_part():
    """theta_of_r used Newton's method over [0, π]: for an r past the top of a folding curve (no ray reaches it) it
    returned some angle inside the field, and near the top it could land on the falling branch."""
    top = L.kb_top(FOLDING_KB)
    r_top = float(L.r_of_theta(top, 1.0, 'kannala_brandt', FOLDING_KB))
    t = np.linspace(0.0, top * 0.999, 300)
    r = L.r_of_theta(t, 1.0, 'kannala_brandt', FOLDING_KB)
    back = L.theta_of_r(r, 1.0, 'kannala_brandt', FOLDING_KB)
    assert np.abs(back - t).max() < 1e-9
    past = L.theta_of_r(np.array([r_top * 1.01, r_top * 1.3]), 1.0, 'kannala_brandt', FOLDING_KB)
    assert np.allclose(past, top, atol=1e-9)                   # the top, never an angle on either branch


def test_unproject_marks_pixels_no_ray_reaches(library):
    """KITTI's calibrated lens on the FLIR module it was taken with: the sensor's corners lie past the top of the
    curve. unproject gave those pixels an angle inside the field (109 px off when projected back); they now come
    back past max_theta, and every pixel inside the field round-trips."""
    mods, lenses = library
    ln = lenses['kitti_4mm']
    intr = L.resolve(mods[ln.module_id], ln)
    U, V = np.meshgrid(np.linspace(0, intr.width, 41), np.linspace(0, intr.height, 33))
    d, th = intr.unproject(U.ravel(), V.ravel())
    u, v, th2, ok = intr.project_dirs(d)
    inside = th <= intr.max_theta
    assert inside.any() and (~inside).any()
    assert np.hypot(u - U.ravel(), v - V.ravel())[inside].max() < 1e-6
    assert intr.unproject(np.array([0.0]), np.array([0.0]))[1][0] > intr.max_theta      # the sensor's corner


def test_resolve_ends_the_image_before_a_kb_curve_folds(library):
    """A unit calibration whose Kannala-Brandt terms fold back inside the library lens's image circle: resolve() kept
    the library's circle, so rays past the fold were counted as seen at pixels other rays hold. The image now ends
    half a degree before the fold, as it does for a rectilinear lens's radial curve; no built-in lens is cut by it."""
    mods, lenses = library
    from dataclasses import replace
    m = mods['sturdecam31']
    base = lenses['h05r2']
    unit = replace(base, projection='kannala_brandt', kb=FOLDING_KB, focal_mm=base.focal_mm)
    intr = L.resolve(m, unit)
    assert math.degrees(intr.max_theta) == pytest.approx(math.degrees(L.kb_top(FOLDING_KB)) - 0.5)
    assert math.degrees(L.resolve(m, base).max_theta) > math.degrees(intr.max_theta)


def test_no_builtin_lens_changes_with_the_fold_limit(library, monkeypatch):
    mods, lenses = library
    now = {k: L.resolve(mods.get(ln.module_id) or mods['sturdecam31'], ln).max_theta for k, ln in lenses.items()}
    monkeypatch.setattr(L, 'kb_top', lambda kb: math.pi)
    before = {k: L.resolve(mods.get(ln.module_id) or mods['sturdecam31'], ln).max_theta for k, ln in lenses.items()}
    assert now == before


# ======================================================================= lens and module records from a file
def test_lens_from_dict_drops_junk_and_refuses_no_focal_length():
    """Lens.from_dict turned any list into a tuple: kb 'abc' became ('a', 'b', 'c') and failed deep in the analysis;
    a focal length of 0 put every ray at the image centre."""
    d = L.builtin_lens('h05r2').to_dict()
    ln = L.Lens.from_dict(dict(d, kb='abc', sheet_fov=[129, 'wide', 160], pp_offset_px=[1.0], aspect=0,
                               measured=[[10, 0.5], 'x', [1, 2, 3], [20, 'far']], max_half_deg='big'))
    assert ln.kb == (0.0, 0.0, 0.0, 0.0) and ln.sheet_fov == (0.0, 0.0, 0.0) and ln.pp_offset_px == (0.0, 0.0)
    assert ln.aspect == 1.0 and ln.measured == [(10, 0.5)] and ln.max_half_deg == 0.0
    for bad in (0, -2.6, 'x', None, float('nan'), True):
        with pytest.raises(ValueError, match='focal_mm'):
            L.Lens.from_dict(dict(d, focal_mm=bad))
    assert L.Lens.from_dict(json.loads(json.dumps(d))).to_dict() == d            # a good record reads back as it was


def test_module_from_dict_refuses_no_image_size():
    d = L.builtin_module('sturdecam31').to_dict()
    for k, bad in (('width_px', 0), ('height_px', -5), ('pixel_um', 'small'), ('width_px', 19.5), ('pixel_um', 0)):
        with pytest.raises(ValueError, match=k):
            L.Module.from_dict(dict(d, **{k: bad}))
    m = L.Module.from_dict(dict(d, fps='fast', width_px='1920'))
    assert m.fps == 30.0 and m.width_px == 1920
    assert L.Module.from_dict(json.loads(json.dumps(d))).to_dict() == d


# ======================================================================= settings read from a file
def test_analysis_settings_from_a_hand_edited_file():
    """A grid cell of 0 divided by zero in the analysis, a study's settings given as a list failed when its page
    opened: they take their defaults."""
    a = AnalysisSettings.from_dict({'cell_m': 0, 'min_density': 'lots', 'target_density': -1, 'tol_deg': '2.5',
                                    'volume': [], 'perception': 'none', 'load_cases': {}, 'live': 'yes'})
    assert (a.cell_m, a.min_density, a.target_density, a.tol_deg) == (0.05, 3.0, 5.0, 2.5)
    assert a.volume == {} and a.perception == {} and a.load_cases == [] and a.live is True
    d = AnalysisSettings().to_dict()
    assert AnalysisSettings.from_dict(json.loads(json.dumps(d))).to_dict() == d


def test_roi_from_a_hand_edited_file():
    r = ROI.from_dict({'mode': 'circle', 'distance': float('inf'), 'corners': 3, 'exclude_under_body': 'no',
                       'polygon': [[1, 2], [3], 'x', [4.5, 'y'], [5, 6]]})
    assert (r.mode, r.distance, r.corners, r.exclude_under_body, r.polygon) == ('offset', 2.0, 'round', True,
                                                                                [(1, 2), (5, 6)])
    d = ROI(mode='polygon', distance=3, polygon=[(0, 0), (1, 0), (1, 1)]).to_dict()
    assert ROI.from_dict(json.loads(json.dumps(d))).to_dict() == d


def test_a_grid_too_large_is_refused_with_a_reason():
    """A cell of a millimetre over a wide ROI asked for billions of cells and took the machine's memory."""
    from vantage.core.analysis import GridTooLarge, MAX_GRID_CELLS
    p = samples.tigor_sample_project()
    p.analysis.cell_m = 0.001
    with pytest.raises(GridTooLarge, match='coarser ground resolution'):
        Engine().analyse(p)
    assert MAX_GRID_CELLS >= 4_200_000                          # 50 m round the car at 5 cm still runs


# ======================================================================= the project file
def _saved(tmp_path, project=None):
    p = project or samples.tigor_sample_project()
    path = str(tmp_path / 'p.vantage')
    p.save(path)
    return path


def _rewrite(path, name, data):
    with zipfile.ZipFile(path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    items[name] = data
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for n, b in items.items():
            z.writestr(n, b)


def test_a_part_that_unpacks_too_large_is_not_opened(tmp_path, monkeypatch):
    from vantage.core import project as P
    path = _saved(tmp_path)
    monkeypatch.setitem(P.MEMBER_MAX, 'project.json', 1000)
    with pytest.raises(ValueError, match='project.json in this file unpacks to'):
        Project.load(path)
    monkeypatch.setitem(P.MEMBER_MAX, 'project.json', 256_000_000)
    monkeypatch.setitem(P.MEMBER_MAX, 'mesh.npz', 1000)
    with pytest.raises(ValueError, match='mesh.npz in this file unpacks to'):
        Project.load(path)


def test_damaged_mesh_arrays_are_refused(tmp_path):
    """A face naming a vertex that does not exist failed deep in the geometry, or with a negative index wrapped round
    to another vertex silently."""
    path = _saved(tmp_path)
    q = Project.load(path)
    m = q.vehicle.mesh
    for faces, why in ((np.where(m.faces == 0, -1, m.faces), 'vertex -1'),
                       (np.where(m.faces == 0, len(m.vertices), m.faces), f'vertex {len(m.vertices)}')):
        buf = io.BytesIO()
        np.savez_compressed(buf, vertices=m.vertices.astype(np.float32), faces=faces.astype(np.int32),
                            face_part=m.face_part, face_zone=m.face_zone)
        _rewrite(path, 'mesh.npz', buf.getvalue())
        with pytest.raises(ValueError, match=f'mesh.npz is damaged: a face names {why}'):
            Project.load(path)


def test_the_sample_still_saves_and_opens(tmp_path):
    p = samples.tigor_sample_project()
    q = Project.load(_saved(tmp_path, p))
    assert q.to_json()['variants'] == p.to_json()['variants']
    assert q.vehicle.mesh.n_tris == p.vehicle.mesh.n_tris


# ======================================================================= caches and rules
def test_design_key_follows_part_roles_and_zones():
    """The roles and zones are edited on the shared mesh in place; the mesh's content key was remembered by the mesh
    alone, so every study keyed on the design (resolution, motion, risk-weighted coverage …) kept showing its result
    for the old occluders after a part was set to 'ignored' or a zone painted."""
    from vantage.core.cache import design_key
    from vantage.core.mesh import Zone
    p = samples.tigor_sample_project()
    k0 = design_key(p)
    assert design_key(p) == k0
    m = p.vehicle.mesh
    m.parts[0].role = 'ignored'
    k1 = design_key(p)
    assert k1 != k0
    m.zones = list(m.zones) + [Zone('No cameras here', 'forbidden')]
    k2 = design_key(p)
    assert k2 != k1
    m.face_zone = np.where(np.arange(m.n_tris) < 50, len(m.zones) - 1, m.face_zone).astype(np.int16)
    assert design_key(p) != k2


def test_one_failing_study_leaves_the_other_issues(monkeypatch):
    """collect_issues let any study's exception through, so one bug emptied the whole Issues list."""
    from vantage.core import rules, power
    p = samples.tigor_sample_project()
    eng = Engine()
    res = eng.analyse(p)
    want = rules.collect_issues(p, res, eng.vg, {}, eng)
    own = {i.message for i in power.issues(p)}

    def broken(project):
        raise RuntimeError('a bug in one study')
    monkeypatch.setattr(power, 'issues', broken)
    got = rules.collect_issues(p, res, eng.vg, {}, eng)
    assert got and [i.message for i in got] == [i.message for i in want if i.message not in own]


def test_worst_single_camera_on_a_project_without_a_body():
    from vantage.core.tolerance import worst_single_camera
    p = samples.blank_project()
    assert worst_single_camera(Engine(), p, 5.0, 0.1) == (0.0, '', None)


def test_a_camera_on_a_lens_the_library_lacks_is_an_issue():
    """A camera naming a module or lens the library does not have (an imported layout, a hand-edited file) was
    analysed with the library's first one, silently."""
    from vantage.core import rules
    p = samples.tigor_sample_project()
    c = p.variant.cameras[0]
    c.lens_id, c.module_id = 'h05r3', 'sturdecam32'
    msgs = [i.message for i in rules.collect_issues(p, None, None, {}, None) if c.uid in i.uids]
    assert any("lens 'h05r3' is not in the library" in m for m in msgs)
    assert any("module 'sturdecam32' is not in the library" in m for m in msgs)
    c.lens_id, c.module_id = 'h05r2', 'sturdecam31'
    assert not any('is not in the library' in i.message for i in rules.collect_issues(p, None, None, {}, None))


def test_frame_units_and_log_from_a_hand_edited_file(tmp_path):
    """custom_origin 'abc' failed every view (each point shown goes through it); one malformed design-log entry
    stopped the whole project opening."""
    p = samples.tigor_sample_project()
    data = p.to_json()
    data.update(frame='bonnet', custom_origin='abc', units='inch', log=[[1.0, 'edit', 'ok'], ['broken'], 7])
    q = Project.from_data(data)
    assert (q.frame, q.custom_origin, q.units) == ('rear_axle', [0.0, 0.0, 0.0], 'm')
    assert [e.text for e in q.log] == ['ok']
    data.update(frame='custom', custom_origin=[0.5, 0, 0.1])
    assert Project.from_data(data).origin_offset().tolist() == [0.5, 0.0, 0.1]


def test_texel_index_is_the_per_face_projection():
    """texel_index picks a direction's coordinates out of it (each face's axes are ± world axes) instead of
    multiplying it out face by face: the same texels, about three times faster."""
    from vantage.core import occlusion as O
    rng = np.random.default_rng(11)
    d = np.vstack([rng.normal(size=(20000, 3)), np.eye(3), -np.eye(3), [[1, 1, 0], [1, -1, 1], [-1, -1, -1]]])

    def per_face(dirs, n):
        ad = np.abs(dirs)
        ax = np.argmax(ad, axis=1)
        sign = np.take_along_axis(dirs, ax[:, None], 1)[:, 0] >= 0
        face = ax * 2 + (~sign).astype(int)
        u, v = np.empty(len(dirs)), np.empty(len(dirs))
        for f in range(6):
            m = face == f
            fw, rt, up = O.FACES[f]
            z = dirs[m] @ fw
            u[m], v[m] = (dirs[m] @ rt) / z, (dirs[m] @ up) / z
        return (face, np.clip(((1 - v) * 0.5 * n).astype(int), 0, n - 1),
                np.clip(((u + 1) * 0.5 * n).astype(int), 0, n - 1))
    for n in (64, 256):
        for a, b in zip(O.texel_index(d, n), per_face(d, n)):
            assert np.array_equal(a, b)


def test_the_optimiser_honours_cancel_while_it_builds_its_first_population():
    """The first population (60 layouts by default, about 0.1 s each with six cameras) was built without looking at
    Cancel, so Cancel waited for it; the design agent's time budget overran by as much."""
    from vantage.core.optimiser import Optimiser, OptSettings
    p = samples.tigor_sample_project()
    p.active_uid = p.variants[1].uid
    eng = Engine()
    o = Optimiser(eng, p, OptSettings(generations=3, population=30, under_tolerance=False, cell=0.2))
    n = [0]
    real = o.evaluate

    def counted(c):
        n[0] += 1
        return real(c)
    o.evaluate = counted
    o.run(cancel=lambda: n[0] >= 3)
    assert n[0] == 3 and o.generation == 0 and o.front


def test_underside_follows_part_roles():
    """terrain.underside was cached on the mesh's id and size alone: a part set to 'ignored' on the shared mesh kept
    its triangles in the road clearances (suspension.vehicle_geometry likewise)."""
    from vantage.core import terrain as TR
    p = samples.tigor_sample_project()
    m = p.vehicle.mesh
    before = TR.underside(m)
    body = next(i for i, x in enumerate(m.parts) if x.name == 'Body')
    m.parts[body].role = 'ignored'
    after = TR.underside(m)
    assert len(after) < len(before)


def test_a_calibration_folder_that_is_not_one_says_why(tmp_path, monkeypatch):
    """The cross-rig gap's folder reader let a bare KeyError through ("Could not read that folder: 'rotation'") and
    read a file of any size."""
    from vantage.core import rig_gap as RG
    nu = tmp_path / 'nu'
    nu.mkdir()
    (nu / 'calibrated_sensor.json').write_text(json.dumps([{'token': 'a', 'sensor_token': 's', 'translation': [0, 0, 1],
                                                            'camera_intrinsic': [[800, 0, 800], [0, 800, 450],
                                                                                 [0, 0, 1]]}]))
    with pytest.raises(ValueError, match="nuScenes calibration: 'rotation' is missing"):
        RG.load_rig(str(nu))
    ki = tmp_path / 'ki'
    ki.mkdir()
    (ki / 'calib_cam_to_cam.txt').write_text('calib_time: today\n')
    (ki / 'calib_velo_to_cam.txt').write_text('R: 1 0 0 0 1 0 0 0 1\nT: 0 0 0\n')
    with pytest.raises(ValueError, match='KITTI calibration holds no camera'):
        RG.load_rig(str(ki))
    monkeypatch.setattr(RG, 'CALIB_MAX_BYTES', 10)
    with pytest.raises(ValueError, match='larger than a calibration file'):
        RG.load_rig(str(ki))


def test_a_sensor_standing_on_the_roof_is_not_off_a_frame():
    """The data rig's roof lidar stands on the roof (no rack): the frame study placed no frame for it, as it should,
    and then warned that it was 'not over the frame: mount it on the body', beside 'nothing on the roof to frame'."""
    from vantage.core import framing as FR
    p = samples.tigor_sample_project()
    p.active_uid = next(v for v in p.variants if v.sensors).uid
    r = FR.run(p)
    assert r.members == [] and r.unframed == []
    lid = next(m for m in r.mounts if m['tag'] == 'L1')
    assert lid['status'] == 'on roof'
    assert r.findings[0]['kind'] == 'empty' and 'L1 stands on the roof itself' in r.findings[0]['message']
    assert not [f for f in r.findings if f['severity'] in ('critical', 'serious', 'warning')]
    assert FR.summary(r)['findings'] == []
