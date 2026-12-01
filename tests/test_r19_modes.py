"""Round 19, features 6 and 9: sensor modes (a camera recording a crop of its sensor) and the STURDeCAM31 library
fixes (weight per lens, the lens maker, the lens datasheet's figures in the notes)."""
import numpy as np
import pytest

from vantage.core import calib
from vantage.core import lens as L
from vantage.core import samples
from vantage.core import sensor_modes as SM
from vantage.core.analysis import Engine
from vantage.core.lens import Lens, Module, SensorMode, resolve
from vantage.core.project import Camera, Project

from test_gui import app, win, settle   # noqa: F401 (fixtures)


@pytest.fixture
def proj():
    return samples.tigor_sample_project()


def _f(p):
    return p.variant.by_tag('F')


# ----------------------------------------------------------------------------- the library
def test_sturdecam31_has_the_1080_crop_mode_with_its_source():
    m = L.builtin_module('sturdecam31')
    assert [x.id for x in SM.modes_of(m)] == ['', '1080']
    md = SM.find(m, '1080')
    assert (md.width_px, md.height_px, md.x0_px, md.y0_px, md.scale, md.fps) == (1920, 1080, 0, 228, 1, 30.0)
    assert 'ISX031_MODE_1920X1080_CROP_30FPS' in md.source and 'assumed centred' in md.source
    assert 'ISX031_MODE_1920X1080_CROP_30FPS' not in m.note and '1920 × 1080 crop' in m.note
    # other modules have no modes (the full frame only)
    assert all(not x.modes for x in L.builtin_modules() if x.id != 'sturdecam31')


def test_weight_per_lens_maker_and_sources():
    m = L.builtin_module('sturdecam31')
    wide, narrow = L.builtin_lens('h05r2'), L.builtin_lens('h03r2')
    assert m.weight_g == 40.0                                     # the module's own figure (with the narrow lens)
    assert (wide.maker, narrow.maker) == ('Boowon', 'Boowon')
    assert L.camera_weight_g(m, wide) == 45.0 and L.camera_weight_g(m, narrow) == 40.0
    other = L.builtin_lens('sturdecam34_h01r1')
    assert other.maker == '' and L.camera_weight_g(L.builtin_module('sturdecam34'), other) == 46.3
    assert 'Boowon' in wide.summary() and 'Boowon' in narrow.summary()
    for t in ('Rev 1.15', 'Boowon Wide ISP boot data version 3.1.2.1', 'Rev 1.4', '45 g', 'Fig. 4', '25.0 mm',
              'Ø22.0 mm', '2.08 mm', '4.03 mm ±5 %', '0.4 mm', 'M12 × 0.4', 'M12.0 × P0.5-6g', 'neither is taken',
              '0.35 m to infinity', 'EEPROM', 'must be measured'):
        assert t in wide.note, t
    for t in ('Rev 1.15', 'Boowon Narrow', '40 g', 'EEPROM', '1.28 m to infinity'):
        assert t in narrow.note, t
    assert 'part number' in wide.note                             # none is known, none is made up
    assert '45 g with the wide lens' in m.note


def test_lens_and_module_fields_round_trip_and_old_files():
    wide = L.builtin_lens('h05r2')
    d = wide.to_dict()
    assert d['maker'] == 'Boowon' and d['module_weight_g'] == 45.0
    assert Lens.from_dict(d).maker == 'Boowon' and Lens.from_dict(d).module_weight_g == 45.0
    plain = Lens(id='p')
    assert 'maker' not in plain.to_dict() and 'module_weight_g' not in plain.to_dict()   # written as before
    junk = Lens.from_dict(dict(plain.to_dict(), maker=7, module_weight_g='heavy'))
    assert (junk.maker, junk.module_weight_g) == ('', 0.0)
    m = L.builtin_module('sturdecam31')
    md = m.to_dict()
    assert md['modes'][0]['id'] == '1080' and 'window' not in md
    back = Module.from_dict(md)
    assert back.modes == m.modes and back.window == ()
    assert 'modes' not in Module(id='x').to_dict()                 # a module without modes: as before
    assert Module.from_dict(dict(Module(id='x').to_dict(), modes=[{'id': ''}, 'junk', {'id': 'a', 'width_px': -1},
                                                                  {'id': 'ok', 'width_px': 640, 'height_px': 480}])
                            ).modes == [SensorMode(id='ok', width_px=640, height_px=480)]
    # an older file's unedited copies of the built-ins gain the modes, the maker and the per-lens weight
    old_m = Module.from_dict({k: v for k, v in md.items() if k != 'modes'})
    old_l = Lens.from_dict({k: v for k, v in d.items() if k not in ('maker', 'module_weight_g')})
    mods, lns = L.merge_builtins({'sturdecam31': old_m}, {'h05r2': old_l})
    assert mods['sturdecam31'] is old_m and [x.id for x in old_m.modes] == ['1080']
    assert lns['h05r2'] is old_l and (old_l.maker, old_l.module_weight_g) == ('Boowon', 45.0)
    # a user's own module (not built-in) is left alone
    mine = Module.from_dict(dict(md, builtin=False, modes=[]))
    assert L.merge_builtins({'sturdecam31': mine}, {})[0]['sturdecam31'].modes == []


def test_brackets_and_suspension_weigh_the_camera_with_its_lens(proj):
    from vantage.core import brackets as B
    from vantage.core import suspension as SU
    m = proj.modules['sturdecam31']
    assert B._weight_g(m, proj.lenses['h05r2']) == 45.0 and B._weight_g(m, proj.lenses['h03r2']) == 40.0
    assert B._weight_g(m) == 40.0
    comps = {c['tag']: c for c in SU.rig_components(proj, SU.settings_for(proj))}
    assert comps['F']['mass'] == pytest.approx(0.045 + SU.CAMERA_BRACKET_KG)    # before: 0.040 + bracket


# ----------------------------------------------------------------------------- a camera in a crop mode
def test_crop_mode_shrinks_the_image_and_the_vertical_field(proj):
    f = _f(proj)
    full = resolve(proj.module_for(f), proj.lens_for(f))
    fl = SM.fields(proj, f)
    f.mode_id = '1080'
    crop = resolve(proj.module_for(f), proj.lens_for(f))
    fc = SM.fields(proj, f)
    assert (full.width, full.height, crop.width, crop.height) == (1920, 1536, 1920, 1080)
    assert SM.image_size(proj, f) == (1920, 1080)
    assert crop.f_px == full.f_px and crop.pixel_mm == full.pixel_mm
    assert (crop.cx, crop.cy) == (full.cx, full.cy - 228)         # the centred window: still the image centre
    # H05R2 on the lens model: 99.1° vertical at the full frame, 70.0° in the crop; the horizontal field is the same
    assert fl['vfov_deg'] == pytest.approx(99.13, abs=0.05) and fc['full_vfov_deg'] == pytest.approx(fl['vfov_deg'])
    assert fc['vfov_deg'] == pytest.approx(70.01, abs=0.05)
    assert fc['hfov_deg'] == pytest.approx(fl['hfov_deg'])
    assert L.model_fov(proj.module_for(f), proj.lens_for(f))[1] == pytest.approx(fc['vfov_deg'], abs=0.01)
    # a window the user moves to the top rows: the principal point sits lower in the image
    f.mode_y0_px = 0
    top = resolve(proj.module_for(f), proj.lens_for(f))
    assert top.cy == pytest.approx(768.0) and SM.describe(proj, f)['window_px'] == [0, 0, 1920, 1080]
    f.mode_y0_px = 5000                                         # held on the frame
    assert proj.module_for(f).window[3] == 1536 - 1080
    # a principal point off centre (a lens's pp_offset_px is on the full frame) moves with the window
    f.mode_y0_px = -1
    proj.lenses['h05r2'].pp_offset_px = (6.0, -9.0)
    a = resolve(proj.module_for(f), proj.lens_for(f))
    assert (a.cx, a.cy) == (966.0, 540.0 - 9.0)


def test_the_crop_camera_sees_what_the_full_frame_sees_shifted_by_the_window(proj):
    f = _f(proj)
    full = resolve(proj.module_for(f), proj.lens_for(f))
    f.mode_id = '1080'
    crop = resolve(proj.module_for(f), proj.lens_for(f))
    rng = np.random.default_rng(3)
    d = rng.normal(size=(400, 3))
    d[:, 2] = np.abs(d[:, 2]) + 0.3
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u0, v0, _, ok0 = full.project_dirs(d)
    u1, v1, _, ok1 = crop.project_dirs(d)
    assert np.allclose(u1, u0) and np.allclose(v1, v0 - 228)
    assert np.array_equal(ok1, ok0 & (v0 >= 228) & (v0 <= 228 + 1080)) and ok1.sum() < ok0.sum()


def test_binned_mode_scales_the_focal_length_in_pixels():
    m = Module(id='b', width_px=1920, height_px=1536, pixel_um=3.0,
               modes=[SensorMode(id='bin2', label='2 × 2 binned', width_px=960, height_px=768, scale=2)])
    ln = Lens(id='l', focal_mm=3.0, projection='equidistant', pp_offset_px=(10.0, -4.0))
    a = resolve(m, ln)
    v = SM.apply(m, 'bin2')
    b = resolve(v, ln)
    assert (b.width, b.height) == (960, 768) and b.f_px == pytest.approx(a.f_px / 2)
    assert (b.cx, b.cy) == (pytest.approx(a.cx / 2), pytest.approx(a.cy / 2))
    assert b.max_theta == a.max_theta                            # the image circle stays the lens's
    assert SM.full_module(v).width_px == 1920 and SM.full_module(v).pixel_um == 3.0
    assert SM.apply(m, 'nope') is m and SM.apply(m, '') is m and SM.apply(v, 'bin2') is v
    assert 'binned of 1920 × 1536' in v.summary()


def test_coverage_shrinks_in_the_crop_mode(proj):
    e = Engine()
    f = _f(proj)
    before = e.analyse(proj).per_cam[f.uid]['seen_m2']
    f.mode_id = '1080'
    after = e.analyse(proj).per_cam[f.uid]['seen_m2']
    assert after < before - 0.05, (before, after)


def test_issue_says_by_how_much_and_flags_a_mode_the_module_lacks(proj):
    f = _f(proj)
    assert SM.issues(proj) == []
    f.mode_id = '1080'
    (i,) = SM.issues(proj)
    assert i.severity == 'warning' and i.uids == [f.uid]
    assert '70.0° instead of 99.1°, 29.1° (29 %) less' in i.message and 'centred window assumed' in i.message
    f.mode_y0_px = 100
    assert 'assumed' not in SM.issues(proj)[0].message and 'rows 100–1179' in SM.issues(proj)[0].message
    f.mode_id = 'nope'
    (j,) = SM.issues(proj)
    assert 'not one of' in j.message and proj.module_for(f) is proj.modules['sturdecam31']
    from vantage.core import rules
    assert any('not one of' in x.message for x in rules._round17_issues(proj, None))


# ----------------------------------------------------------------------------- unit calibrations and modes
def _rec(w, h, fx, cx, cy, k):
    return calib.make_record(w, h, fx, fx * 1.001, cx, cy, k, rms_px=0.3, serial='U1', source='test')


def test_a_full_frame_calibration_on_a_crop_camera(proj):
    f = _f(proj)
    k = calib.nominal_record(proj.module_for(f), proj.nominal_lens_for(f))['k']
    f.calib = _rec(1920, 1536, 880.0, 965.2, 760.4, k)
    a = resolve(proj.module_for(f), proj.lens_for(f))
    assert (a.cx, a.cy) == (pytest.approx(965.7), pytest.approx(760.9))
    f.mode_id = '1080'
    b = resolve(proj.module_for(f), proj.lens_for(f))
    assert (b.width, b.height) == (1920, 1080) and b.f_px == pytest.approx(880.0)
    assert (b.cx, b.cy) == (pytest.approx(965.7), pytest.approx(760.9 - 228))
    assert calib.problems(f.calib, proj.module_for(f), proj.nominal_lens_for(f)) == []
    assert calib.fatal_problems(f.calib, proj.module_for(f)) == []
    rows = dict((r[0], r) for r in calib.compare_rows(proj.module_for(f), proj.nominal_lens_for(f), f.calib))
    assert float(rows['cy px'][2]) == pytest.approx(760.4 - 228, abs=0.01)
    # half the full frame's size (whole-image scaling) maps the same way
    f.calib = _rec(960, 768, 440.0, 482.35, 379.95, k)
    c = resolve(proj.module_for(f), proj.lens_for(f))
    assert (c.f_px, c.cx, c.cy) == (pytest.approx(880.0), pytest.approx(965.7), pytest.approx(760.9 - 228))
    assert SM.issues(proj)[0].severity == 'warning'               # (only the field cut, no calibration problem)
    # 1280 × 720 has the crop's aspect: a whole-image scaling of the mode
    f.calib = _rec(1280, 720, 880.0 / 1.5, 965.7 / 1.5 - 0.5, (760.9 - 228) / 1.5 - 0.5, k)
    d = resolve(proj.module_for(f), proj.lens_for(f))
    assert (d.f_px, d.cx, d.cy) == (pytest.approx(880.0), pytest.approx(965.7), pytest.approx(760.9 - 228))


def test_a_calibration_made_in_the_crop_mode(proj):
    f = _f(proj)
    k = calib.nominal_record(proj.module_for(f), proj.nominal_lens_for(f))['k']
    f.calib = _rec(1920, 1080, 878.0, 958.0, 537.0, k)
    f.mode_id = '1080'
    b = resolve(proj.module_for(f), proj.lens_for(f))
    assert (b.f_px, b.cx, b.cy) == (pytest.approx(878.0), pytest.approx(958.5), pytest.approx(537.5))
    # the same unit at the full frame: the window put back (centred, as assumed)
    f.mode_id = ''
    a = resolve(proj.module_for(f), proj.lens_for(f))
    assert (a.width, a.height, a.cx, a.cy) == (1920, 1536, pytest.approx(958.5), pytest.approx(537.5 + 228))
    assert calib.problems(f.calib, proj.module_for(f)) == []


def test_a_calibration_of_another_size_is_refused(proj):
    f = _f(proj)
    k = calib.nominal_record(proj.module_for(f), proj.nominal_lens_for(f))['k']
    f.calib = _rec(1280, 960, 600.0, 640.0, 480.0, k)          # 4:3: neither 16:9 (the crop) nor 5:4 (the frame)
    f.mode_id = '1080'
    nominal = resolve(proj.module_for(f), proj.nominal_lens_for(f))
    used = resolve(proj.module_for(f), proj.lens_for(f))
    assert proj.lens_for(f) is proj.nominal_lens_for(f) and used.f_px == nominal.f_px
    with pytest.raises(SM.RecordSizeError, match='fits neither'):
        SM.record_on_full_frame(f.calib, proj.module_for(f))
    (msg,) = calib.fatal_problems(f.calib, proj.module_for(f))
    assert 'made at 1280 × 960 fits neither this camera\'s 1920 × 1080 mode nor its full 1920 × 1536 frame' in msg
    sev = {i.severity: i.message for i in SM.issues(proj)}
    assert 'fits neither' in sev['serious'] and 'library lens is used' in sev['serious']


def test_calibrating_full_frame_images_of_a_crop_camera(proj):
    f = _f(proj)
    f.mode_id = '1080'
    v = proj.module_for(f)
    assert SM.module_for_images(v, 1920, 1536).height_px == 1536
    assert SM.module_for_images(v, 960, 768).window == ()
    assert SM.module_for_images(v, 1920, 1080) is v
    assert SM.module_for_images(proj.modules['sturdecam31'], 1920, 1080) is proj.modules['sturdecam31']


# ----------------------------------------------------------------------------- the saved field
def test_camera_mode_fields_round_trip_and_old_files_open(proj, tmp_path):
    f = _f(proj)
    assert 'mode_id' not in f.to_dict() and 'mode_y0_px' not in f.to_dict()      # a full-frame camera: as before
    f.mode_id, f.mode_y0_px = '1080', 200
    d = f.to_dict()
    assert (d['mode_id'], d['mode_y0_px']) == ('1080', 200)
    assert Camera.from_dict(d).mode_id == '1080' and Camera.from_dict(d).mode_y0_px == 200
    old = {k: v for k, v in d.items() if k not in ('mode_id', 'mode_y0_px')}
    assert (Camera.from_dict(old).mode_id, Camera.from_dict(old).mode_y0_px) == ('', -1)
    assert Camera.from_dict(dict(old, mode_id=5, mode_y0_px='-7')).mode_id == ''
    assert Camera.from_dict(dict(old, mode_y0_px='-7')).mode_y0_px == -1
    with pytest.raises(ValueError, match='mode_y0_px'):
        Camera.from_dict(dict(old, mode_y0_px='top'))
    path = str(tmp_path / 'm.vantage')
    proj.save(path)
    q = Project.load(path)
    g = q.variant.by_tag('F')
    assert (g.mode_id, g.mode_y0_px) == ('1080', 200) and q.module_for(g).height_px == 1080
    assert [x.id for x in q.modules['sturdecam31'].modes] == ['1080']


def test_mirrored_partner_takes_the_mode():
    from vantage.core.project import mirror_props
    a, b = Camera(tag='A', y=1.0), Camera(tag='B', y=-1.0)
    a.mode_id, a.mode_y0_px = '1080', 10
    mirror_props(a, b, ['mode_id', 'mode_y0_px'])
    assert (b.mode_id, b.mode_y0_px) == ('1080', 10)


# ----------------------------------------------------------------------------- Claude: read and set the mode
def test_edit_project_sets_the_mode_and_refuses_a_wrong_one(proj):
    from vantage.mcp import edits as E
    f = _f(proj)
    E.apply(proj, [{'op': 'set', 'target': 'camera', 'id': 'F', 'props': {'mode_id': '1080', 'mode_y0_px': 300}}])
    assert (f.mode_id, f.mode_y0_px) == ('1080', 300)
    with pytest.raises(E.EditError, match="mode 'nope' is not one of STURDeCAM31"):
        E.apply(proj, [{'op': 'set', 'target': 'camera', 'id': 'F', 'props': {'mode_id': 'nope'}}])
    f.mode_id = '1080'                     # (apply works on the copy the service hands it: put it back here)
    with pytest.raises(E.EditError, match='starts on rows 0 to 456'):
        E.apply(proj, [{'op': 'set', 'target': 'camera', 'id': 'F', 'props': {'mode_y0_px': 900}}])
    f.mode_y0_px = 300
    E.apply(proj, [{'op': 'set', 'target': 'camera', 'id': 'F', 'props': {'mode_id': '', 'mode_y0_px': -1}}])
    assert proj.module_for(f) is proj.modules['sturdecam31']


def test_get_camera_and_overview_show_the_mode(proj):
    from vantage.assistant import tools as T
    from vantage.assistant.tools import ToolContext
    f = _f(proj)
    f.mode_id = '1080'
    e = Engine()
    tc = ToolContext(proj.snapshot(), e.analyse(proj), e.share())
    ov = next(c for c in T.get_overview(tc)['cameras'] if c['tag'] == 'F')
    assert ov['mode'] == '1080 (1920 × 1080)' and ov['vfov_deg'] == pytest.approx(70.0, abs=0.1)
    assert next(c for c in T.get_overview(tc)['cameras'] if c['tag'] == 'R')['mode'] is None
    cam = T.get_camera(tc, 'F')
    m = cam['mode']
    assert (m['id'], m['width_px'], m['height_px'], m['window_px']) == ('1080', 1920, 1080, [0, 228, 1920, 1308])
    assert (m['vfov_deg'], m['full_vfov_deg']) == (70.0, 99.1) and 'assumed centred' in m['source']
    assert [x['id'] for x in m['modes']] == ['', '1080']
    assert cam['sensor']['height_px'] == 1080


# ----------------------------------------------------------------------------- the batch option
def test_batch_sensor_modes_reports_and_tries_modes(proj, capsys):
    from types import SimpleNamespace
    from vantage import batch18
    got = {}
    helpers = {'out': lambda doc, dest: got.update(doc=doc, dest=dest)}
    assert 'sensor_modes' in batch18.ROUND18_OPTIONS and ('sensor_modes_try',) in batch18.goes_with()
    args = SimpleNamespace(sensor_modes='-', sensor_modes_try='F=1080')
    assert SM.batch(proj, None, args, helpers) == 0
    doc = got['doc']
    f = next(c for c in doc['cameras'] if c['camera'] == 'F')
    assert doc['schema'] == SM.SCHEMA and (f['id'], f['height_px'], f['vfov_deg']) == ('1080', 1080, 70.0)
    assert len(doc['issues']) == 1 and '70.0° instead of 99.1°' in doc['issues'][0]['message']
    assert _f(proj).mode_id == ''                                  # the project is not changed
    assert 'F: 1920 × 1080 crop 1920 × 1080, vertical field 70° of 99.1°' in capsys.readouterr().err
    assert SM.batch(proj, None, SimpleNamespace(sensor_modes='-', sensor_modes_try='F=nope'), helpers) == 2
    assert SM.batch(proj, None, SimpleNamespace(sensor_modes='-', sensor_modes_try='Z=1080'), helpers) == 2
    _f(proj).mode_id = '1080'
    _f(proj).calib = _rec(1280, 960, 600.0, 640.0, 480.0, (0.0, 0.0, 0.0, 0.0))
    assert SM.batch(proj, None, SimpleNamespace(sensor_modes='-', sensor_modes_try=None), helpers) == 3
    assert SM.batch(proj, None, SimpleNamespace(sensor_modes='-', sensor_modes_try='F=full'), helpers) == 0


# ----------------------------------------------------------------------------- the camera panel
@pytest.mark.gui
def test_inspector_mode_control(app, win):
    st = win.store
    f = st.variant.by_tag('F')
    st.select_cams([f.uid])
    win.inspector.refresh()
    cam = win.inspector.pages['camera']
    assert [cam.mode.itemData(i) for i in range(cam.mode.count())] == ['', '1080']
    assert cam.mode.currentData() == '' and not cam.mode_row.isEnabled()
    cam.mode.activated.emit(cam.mode.findData('1080'))
    settle(app, win)
    f = st.variant.by_tag('F')
    assert f.mode_id == '1080'
    win.inspector.refresh()
    assert cam.mode.currentData() == '1080' and cam.mode_row.isEnabled() and cam.mode_row.value() == 228
    assert cam.sen_vals['Resolution'].v.text() == '1920 × 1080'
    cam.mode_row.committed.emit(100.0)
    settle(app, win)
    assert st.variant.by_tag('F').mode_y0_px == 100
    assert any('records the 1920 × 1080 crop' in i.message for i in win.ctx.analysis.issues)
    st.undo.undo()
    st.undo.undo()
    settle(app, win)
    assert st.variant.by_tag('F').mode_id == '' and st.variant.by_tag('F').mode_y0_px == -1

