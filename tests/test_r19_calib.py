"""Round 19, package C2: a ChArUco board (shown on a screen), lens import from a 360 stitcher project (Hugin .pto,
PTGui .pts), camera labels with QR codes in place of serial numbers."""
import json
import math
import types

import numpy as np
import pytest

from vantage.core import calib, camera_labels as CL, qr, samples, screen_board as SB, stitcher_lens as SL
from vantage.core.lens import builtin_lenses, builtin_modules, resolve

MOD = builtin_modules()[0]
WIDE = builtin_lenses()[0]          # H05R2
SPEC = calib.CharucoSpec(10, 7, 40.0)


@pytest.fixture(scope='module')
def sample():
    return samples.tigor_sample_project()


@pytest.fixture(scope='module')
def charuco_set():
    """A simulated unit and 20 views of a ChArUco board through it at half resolution, close to half of them cut off
    at the image's corners and edges."""
    truth = calib.simulated_unit(MOD, WIDE, seed=3)
    views = calib.charuco_views(MOD, WIDE, truth, SPEC, n=20, seed=1, partial=0.45)
    return truth, views


# =========================================================================== the board
def test_charuco_spec_layout_and_round_trip():
    s = calib.CharucoSpec(12, 9, 20.0)
    assert s.marker_mm == pytest.approx(15.0) and s.inner == (11, 8) and s.n_corners == 88
    P = s.object_points([0, 1, 11, 87])
    assert np.allclose(P, [[0.02, 0.02, 0], [0.04, 0.02, 0], [0.02, 0.04, 0], [0.22, 0.16, 0]])
    assert calib.CharucoSpec.from_dict(s.to_dict()) == s
    assert calib.parse_board('9x6', 60) == (9, 6)
    assert calib.parse_board('charuco:12x9', 20.0) == s
    assert calib.board_to_dict(s, 0)['type'] == 'charuco'
    for bad in ('9', 'charuco:2x9', 'x', 'charuco:12x9:nope'):
        with pytest.raises(ValueError):
            calib.parse_board(bad, 20.0)
    with pytest.raises(ValueError):
        calib.CharucoSpec(60, 40, 10.0)                  # 1200 markers: more than DICT_5X5_1000 holds
    with pytest.raises(ValueError):
        calib.CharucoSpec.from_dict({'squares_x': 'a'})


def test_board_image_has_whole_pixel_squares():
    img = SPEC.image(24)
    assert img.shape == (7 * 24, 10 * 24)
    assert img[0:24, 0:24].max() == 0                     # the top-left square is black, edge to edge
    assert img[24:48, 24:48].max() == 0
    sq = img[0:24, 24:48]                                 # a white square holds a marker inside a white border
    assert sq[0].min() == 255 and sq[:, 0].min() == 255 and sq.min() == 0


def test_find_charuco_on_a_flat_board_gives_ids_and_places():
    import cv2
    sq = 30
    img = cv2.GaussianBlur(np.pad(SPEC.image(sq), 20, constant_values=255), (0, 0), 0.8)
    corners, ids = calib.find_charuco(img, SPEC)
    assert list(ids) == list(range(SPEC.n_corners))
    want = SPEC.object_points(ids)[:, :2] / (SPEC.square_mm / 1000) * sq + 20 - 0.5
    assert np.abs(corners - want).max() < 0.25
    # a board cut by the image border still gives the corners it shows, with the right ids
    part = img[:, :170]
    c2, i2 = calib.find_charuco(part, SPEC)
    assert 6 <= len(i2) < SPEC.n_corners and np.all(i2 % 9 <= 4)
    assert np.abs(c2 - want[i2]).max() < 0.25
    assert calib.find_charuco(np.full((200, 300), 128, np.uint8), SPEC) is None


@pytest.mark.slow
def test_charuco_detection_through_the_fisheye_matches_the_truth(charuco_set):
    """Every detected corner (whole and partial views) lies where the true lens images that corner id."""
    truth, views = charuco_set
    intr = resolve(MOD, calib.unit_lens(WIDE, MOD, truth))
    poses = calib.charuco_poses(intr, SPEC, 20, np.random.default_rng(1), 0.45)
    bw, bh = (x / 1000 for x in SPEC.size_mm())
    errs, partial = [], 0
    for (name, img), (Rb, C) in zip(views, poses):
        det = calib.find_charuco(img, SPEC, resolve(MOD, WIDE))
        assert det is not None, name
        c, ids = det
        P = (SPEC.object_points(ids) - [bw / 2, bh / 2, 0]) @ Rb.T + C
        u, v, _, _ = intr.project_dirs(P / np.linalg.norm(P, axis=1, keepdims=True))
        e = np.linalg.norm(c - np.c_[u / 2 - 0.5, v / 2 - 0.5], axis=1)
        errs.append(e)
        partial += len(ids) < SPEC.n_corners
    errs = np.concatenate(errs)
    # sub-pixel corners with the right ids; the worst are corners squeezed at the fisheye's edge
    assert np.median(errs) < 0.2 and np.percentile(errs, 99) < 0.6 and errs.max() < 1.2 and partial >= 5


@pytest.mark.slow
def test_charuco_calibration_recovers_the_unit_with_partial_views(charuco_set):
    truth, views = charuco_set
    r = calib.calibrate(views, SPEC, 0, MOD, WIDE, unit_id='F-0001')
    assert r.ok, r.message
    assert r.square_mm == SPEC.square_mm and r.pattern == SPEC and r.rms < 0.35
    assert sum(v.used for v in r.views) >= 12
    assert any(v.used and len(v.ids) < SPEC.n_corners for v in r.views)     # partial views take part
    rec = r.record
    assert rec['unit_id'] == 'F-0001' and calib.clean_record(rec)['unit_id'] == 'F-0001'
    s = MOD.width_px / rec['width']
    fx_err = rec['fx'] * s / truth['fx'] - 1
    c_err = math.hypot((rec['cx'] + 0.5) * s - 0.5 - truth['cx'], (rec['cy'] + 0.5) * s - 0.5 - truth['cy'])
    fit = resolve(MOD, calib.unit_lens(WIDE, MOD, rec))
    true = resolve(MOD, calib.unit_lens(WIDE, MOD, truth))
    pts = np.concatenate([v.corners for v in r.views if v.used])
    _, th = fit.unproject((pts[:, 0] + 0.5) * s, (pts[:, 1] + 0.5) * s)
    field = float(th.max())
    err = calib.model_difference(fit, true, max_theta=field)
    nominal = calib.model_difference(resolve(MOD, WIDE), true, max_theta=field)
    what = (f'ChArUco recovery: fx {100 * fx_err:+.3f} %, centre {c_err:.2f} px, field {math.degrees(field):.1f}°, '
            f'rays {err["rms_px"]:.2f} px RMS / {err["max_px"]:.2f} px max (library lens {nominal["rms_px"]:.1f} px)')
    assert abs(fx_err) < 3e-3 and c_err < 1.5, what
    assert err['rms_px'] < 0.6 and nominal['rms_px'] > 10 * err['rms_px'], what
    # the views cut off by the image border put corners where whole boards do not reach
    intr = resolve(MOD, WIDE)
    whole = calib.corner_coverage([v.corners for v in r.views if v.used and len(v.ids) == SPEC.n_corners], intr,
                                  960, 768)
    every = calib.corner_coverage([v.corners for v in r.views if v.used], intr, 960, 768)
    assert every['frac'] > whole['frac'] + 0.05 and len(every['missing']) < len(whole['missing']), what


def test_corner_coverage_names_what_is_missing():
    intr = resolve(MOD, WIDE)
    w, h = 960, 768
    centre = [np.array([[w / 2 + dx, h / 2 + dy] for dx in (-40, 0, 40) for dy in (-40, 0, 40)], float)]
    cov = calib.corner_coverage(centre, intr, w, h)
    assert cov['missing'][:4] == ['top-left corner', 'top-right corner', 'bottom-left corner', 'bottom-right corner']
    assert 'centre' not in cov['missing'] and 0 < cov['frac'] < 0.1
    grid = [np.array([[u, v] for u in np.linspace(5, w - 5, 30) for v in np.linspace(5, h - 5, 24)])]
    full = calib.corner_coverage(grid, intr, w, h)
    assert full['missing'] == [] and full['frac'] == 1.0 and 'every corner' in full['text']
    assert calib.corner_coverage([], intr, w, h)['text'].startswith('No corners')


@pytest.mark.slow
def test_the_coach_tightens_as_views_reach_the_corners(charuco_set):
    _, views = charuco_set
    intr = resolve(MOD, WIDE)
    det = [calib.find_charuco(img, SPEC) for _, img in views]
    det = [d for d in det if d is not None]
    few = calib.coach_status(det[:3], SPEC, intr, 960, 768)
    many = calib.coach_status(det, SPEC, intr, 960, 768)
    assert many['views'] == len(det) and few['views'] == 3
    assert many['worst_deg'] < few['worst_deg'] and many['frac'] > few['frac']
    assert np.nanmax(many['ray_deg']) == pytest.approx(many['worst_deg'])


def test_video_frames_are_sampled(tmp_path):
    import cv2
    path = str(tmp_path / 'v.avi')
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 10.0, (64, 48))
    for i in range(30):
        wr.write(np.full((48, 64, 3), i * 8, np.uint8))
    wr.release()
    fr = calib.frames_from_video(path, every_s=0.5, max_frames=4)
    assert [n for n, _ in fr] == ['t00000.0s', 't00000.5s', 't00001.0s', 't00001.5s']
    assert fr[0][1].shape == (48, 64, 3)
    with pytest.raises(ValueError):
        calib.frames_from_video(str(tmp_path / 'none.mp4'))


# =========================================================================== the screen
def test_screen_board_for_a_24_inch_monitor_and_the_wide_lens():
    b = SB.plan(SB.Screen(1920, 1080, diagonal_in=24.0), module=MOD, lens=WIDE)
    pitch = 24 * 25.4 / math.hypot(1920, 1080)
    assert b.pitch_mm == pytest.approx(pitch) and 'diagonal' in b.pitch_source
    assert b.square_mm == pytest.approx(b.square_px * pitch)
    assert b.spec.squares_x == 1920 // b.square_px and b.spec.squares_y == 1080 // b.square_px
    assert b.near_m == pytest.approx(0.35) and 'focus_near' in b.near_source        # the H05R2's datasheet focus
    assert b.far_m > b.near_m and not b.warnings
    assert b.ruler_squares == 10 and b.ruler_mm == pytest.approx(10 * b.square_mm)
    img = b.image()
    assert img.shape == (1080, 1920)
    x0, y0 = b.offset_px
    assert img[y0:y0 + b.square_px, x0:x0 + b.square_px].max() == 0 and img[:y0].min() == 255
    doc = SB.summary(b)
    assert doc['board']['dictionary'] == 'DICT_5X5_1000' and doc['distance'].startswith('Hold the camera 0.35')
    json.dumps(doc)


def test_screen_board_pitch_sources_ruler_and_warnings():
    assert SB.Screen(3840, 2160, width_mm=596.7).pitch()[0] == pytest.approx(596.7 / 3840)
    assert SB.Screen(1920, 1080, pitch_mm=0.25, width_mm=500).pitch() == (0.25, 'measured pixel pitch')
    assert 'EDID' in SB.Screen(1920, 1080, reported_mm=(531, 299)).pitch()[1]
    with pytest.raises(ValueError):
        SB.Screen(1920, 1080).pitch()
    with pytest.raises(ValueError):
        SB.Screen(5, 1080)
    tiny = SB.plan(SB.Screen(300, 180, diagonal_in=4.0), square_px=6)
    assert any('under 8' in w for w in tiny.warnings)
    small = SB.plan(SB.Screen(1366, 768, diagonal_in=7.0), module=MOD, lens=WIDE)
    assert any('small for this lens' in w for w in small.warnings) and small.positions[0] >= 3
    b = SB.plan(SB.Screen(1920, 1080, diagonal_in=24.0), module=MOD, lens=WIDE)
    c = SB.corrected(b, b.ruler_mm * 1.01, MOD, WIDE)
    assert c.square_px == b.square_px and c.square_mm == pytest.approx(b.square_mm * 1.01)
    assert c.pitch_source == 'measured pixel pitch'
    with pytest.raises(ValueError):
        SB.corrected(b, b.ruler_mm * 2)
    assert SB.from_dict(b.to_dict()).spec == b.spec


# =========================================================================== QR codes
@pytest.mark.parametrize('n', [1, 9, 17, 30, 47, 64, 85, 107, 122, 153, 180, 213])
def test_qr_decodes_with_opencv(n):
    import cv2
    text = ''.join(chr(33 + (i * 7) % 90) for i in range(n))
    m = qr.encode(text)
    assert m.shape[0] == 17 + 4 * next(v for v in range(1, 11) if n <= qr.capacity(v))
    got, _, _ = cv2.QRCodeDetector().detectAndDecode(qr.to_image(m, 6))
    assert got == text


def test_qr_every_mask_and_the_limits():
    import cv2
    det = cv2.QRCodeDetector()
    for k in range(8):
        assert det.detectAndDecode(qr.to_image(qr.encode('{"vl":1,"t":"F"}', 2, k), 6))[0] == '{"vl":1,"t":"F"}'
    assert qr.capacity(1) == 14 and qr.capacity(10) == 213
    assert qr.rs_remainder([32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17], 10) == \
        [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]       # the standard's worked example (1-M, "01234567")
    with pytest.raises(ValueError):
        qr.encode('x' * 214)
    with pytest.raises(ValueError):
        qr.encode('x' * 20, version=1)


# =========================================================================== camera labels
def test_label_payload_round_trip_and_photo(sample):
    p = sample
    c = p.variant.cameras[0]
    text = CL.payload(p, p.variant, c)
    d = CL.parse_payload(text)
    assert d == {'project_id': CL.project_id(p), 'variant': p.variant.name, 'tag': c.tag,
                 'unit_id': CL.default_unit_id(c)}
    assert CL.default_unit_id(c) == f'{c.tag}-{c.uid[:4].upper()}' and len(text.encode()) <= CL.PAYLOAD_MAX
    assert CL.parse_payload(CL.payload(p, p.variant, c, 'W7'))['unit_id'] == 'W7'
    photo = np.full((400, 500), 200, np.uint8)
    q = qr.to_image(qr.encode(text), 5)
    photo[40:40 + q.shape[0], 60:60 + q.shape[1]] = q
    assert CL.read_label(photo) == d
    for bad in ('', 'hello', '{"vl":2,"t":"F"}', '[1]', '{"vl":1,"t":"F","p":"zz"}', 'x' * 1000):
        with pytest.raises(ValueError):
            CL.parse_payload(bad)
    assert CL.read_label(np.full((100, 100), 255, np.uint8)) is None


def test_label_rows_follow_the_calibration_and_overrides(sample):
    import copy
    p = copy.deepcopy(sample)
    c = p.variant.cameras[1]
    c.calib = calib.clean_record(calib.make_record(1920, 1536, 870, 870, 959.5, 767.5, [0, 0, 0, 0], unit_id='R-77'))
    rows = CL.label_rows(p, unit_ids={p.variant.cameras[0].tag: 'F-01'})
    assert rows[0]['unit_id'] == 'F-01' and rows[1]['unit_id'] == 'R-77' and rows[1]['calibrated_unit'] == 'R-77'
    assert rows[0]['lens'].startswith('H05R2') and '1920 × 1536' in rows[0]['mode'] and rows[0]['port']
    s = CL.summary(p)
    assert s['labels'][1]['calibration_names_this_unit'] and not s['labels'][0]['calibration_names_this_unit']


def test_label_sheet_pdf_writes(sample, tmp_path):
    pdf = CL.labels_pdf(sample)
    assert pdf.startswith(b'%PDF') and len(pdf) > 5000
    lay = CL.layout(len(sample.variant.cameras), ('body', 'cable'))
    assert len(lay) == 2 * len(sample.variant.cameras)
    for i, size, x, y, page in lay:                       # inside the A4 page's margins
        w, h = CL.SIZES[size]
        assert x >= CL.MARGIN - 1e-9 and x + w <= CL.PAGE_W - CL.MARGIN + 1e-9 and y + h <= CL.PAGE_H - CL.MARGIN
    assert max(pg for *_, pg in CL.layout(40, ('cable',))) >= 1          # many labels run onto more pages
    res = CL.run(sample)
    names = [n for n, _ in CL.files(res, sample)]
    assert names == CL.export_names(sample) == ['camera_labels.pdf', 'camera_labels.json']
    assert 'Labels:' in CL.export_preview(CL.files(res, sample))
    assert CL.mm_per_module('body', CL.payload(sample, sample.variant, sample.variant.cameras[0])) > 0.3


def test_a_calibration_keeps_its_unit_id(sample, tmp_path):
    import copy
    from vantage.core.project import Project
    rec = calib.make_record(1920, 1536, 870, 871, 960, 768, [0.01, 0, 0, 0], unit_id='  ML-9  ')
    assert rec['unit_id'] == 'ML-9' and 'unit_id' not in calib.make_record(1, 1, 1, 1, 0, 0, [0] * 4)
    assert calib.clean_unit_id('x' * 40) == 'x' * calib.UNIT_ID_MAX
    y = tmp_path / 'ml.yaml'
    y.write_text(calib.to_opencv_yaml(rec, 'ML'), encoding='utf-8')
    assert calib.read_file(str(y))[0]['unit_id'] == 'ML-9'
    p = copy.deepcopy(sample)
    cam = p.variant.cameras[2]
    cam.calib = calib.clean_record(rec)
    j = tmp_path / 'u.json'
    j.write_text(calib.to_json(p, [cam]), encoding='utf-8')
    back = calib.read_file(str(j))[0]
    assert back['unit_id'] == 'ML-9'
    other = copy.deepcopy(p)
    other.variant.cameras[2].tag = 'ZZ'                  # the tag no longer matches: the label's unit id does
    matched, _ = calib.match([dict(back, hint='nothing', stem='nothing')], other.variant.cameras)
    assert list(matched) == [cam.uid]
    path = str(tmp_path / 'p.vantage')
    p.save(path)
    assert Project.load(path).variant.cameras[2].calib['unit_id'] == 'ML-9'


# =========================================================================== stitcher projects
def _pto(tmp_path, images, name='rig.pto'):
    """A small Hugin project: images = [dict(w, h, f, v, a, b, c, d, e, y, p, r, n)] (a value '=0' links)."""
    lines = ['# hugin project file', 'p f2 w4000 h2000 v360  E0 R0 n"TIFF_m c:LZW"', 'm i0']
    for im in images:
        tok = ' '.join(f'{k}{im[k]}' for k in ('w', 'h', 'f', 'v', 'y', 'p', 'r', 'a', 'b', 'c', 'd', 'e') if k in im)
        lines.append(f'i {tok} g0 t0 Va1 Vb0 Eev0 n"{im["n"]}"')
    lines += ['', '# specify variables that should be optimized', 'v v0', '*']
    path = tmp_path / name
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _plan_angles(cams, spin_deg=37.0):
    """Stitcher yaw/pitch of the cameras' planned axes in a frame turned spin_deg about the vertical."""
    from vantage.core.lidar_calib import world_to_optical
    out = []
    for c in cams:
        d = world_to_optical(c)[2]
        out.append((math.degrees(math.atan2(d[1], d[0])) + spin_deg, math.degrees(math.asin(d[2]))))
    return out


def test_hugin_project_round_trip(tmp_path, sample):
    cams = sample.variant.cameras[:4]
    ang = _plan_angles(cams)
    first = dict(w=1920, h=1536, f=3, v=150.0, a=0.004, b=-0.021, c=0.013, d=6.5, e=-3.25, y=ang[0][0], p=ang[0][1],
                 r=0.0, n='cam_F.jpg')
    rest = [dict(w=1920, h=1536, f=3, v='=0', a='=0', b='=0', c='=0', d='=0', e='=0', y=a[0], p=a[1], r=0.0,
                 n=f'img{i}.jpg') for i, a in enumerate(ang[1:], 1)]
    proj = SL.read(_pto(tmp_path, [first] + rest))
    assert proj.kind == 'hugin' and len(proj.images) == 4
    im = proj.images[2]                                   # linked values come from image 0
    assert (im.projection, im.fov_deg, im.a, im.b, im.c, im.d, im.e) == \
        ('fullframe_fisheye', 150.0, 0.004, -0.021, 0.013, 6.5, -3.25)
    rec, fit = SL.to_record(im)
    assert fit['max_px'] < 0.5 and fit['theta_max_deg'] > 80
    assert (rec['cx'], rec['cy']) == (960 + 6.5 - 0.5, 768 - 3.25 - 0.5) and rec['fx'] == rec['fy']
    # the record reproduces the stitcher's mapping over the image: rays of a pixel grid, radius by both
    intr = resolve(MOD, calib.unit_lens(WIDE, MOD, rec))
    U, V = np.meshgrid(np.linspace(20, 1900, 25), np.linspace(20, 1516, 20))
    _, th = intr.unproject(U.ravel(), V.ravel())
    r_pix = np.hypot(U.ravel() - (rec['cx'] + 0.5), V.ravel() - (rec['cy'] + 0.5))
    assert np.abs(im.radius(th) - r_pix).max() < fit['max_px'] + 0.05
    # an equidistant fisheye without distortion terms is exactly f θ
    plain = SL.StitchImage(0, 'x', 1920, 1536, 'fullframe_fisheye', 180.0)
    rec0, fit0 = SL.to_record(plain)
    assert rec0['fx'] == pytest.approx(1920 / math.pi, rel=1e-9) and max(map(abs, rec0['k'])) < 1e-9
    # cameras: by the file name's tag, the rest in order; the angles between them are the plan's
    asg = SL.assign(proj, cams)
    assert asg[0] == cams[0].uid and sorted(asg.values()) == sorted(c.uid for c in cams)
    pc = SL.pose_comparison(proj, cams, {i: c.uid for i, c in enumerate(cams)})
    assert len(pc['pairs']) == 6 and max(abs(x['difference_deg']) for x in pc['pairs']) < 0.05
    assert pc['fit_rms_deg'] < 0.05
    doc = SL.import_doc(proj, sample)
    assert doc['images'][0]['camera'] == cams[0].tag and doc['images'][0]['fit']['max_px'] < 0.5
    json.dumps(doc)
    # the import dialog's file reader takes .pto too
    recs = calib.read_file(proj.path)
    assert len(recs) == 4 and recs[0]['hint'] == 'cam_F' and recs[0]['fx'] == pytest.approx(rec['fx'])


def test_hugin_projections_and_what_is_skipped(tmp_path):
    ims = [dict(w=4000, h=3000, f=0, v=70, n='rect.jpg'), dict(w=2000, h=2000, f=21, v=190, n='eq.jpg'),
           dict(w=2000, h=1000, f=4, v=360, n='pano.tif'), dict(w=1920, h=1536, f=10, v=140, n='st.jpg')]
    proj = SL.read(_pto(tmp_path, ims))
    assert [i.projection for i in proj.images] == ['rectilinear', 'equisolid', 'equirectangular', 'stereographic']
    assert proj.images[0].focal_px == pytest.approx(2000 / math.tan(math.radians(35)))
    assert not proj.images[2].usable and 'not a camera lens' in proj.images[2].notes[0]
    assert len(SL.records(proj)) == 3
    with pytest.raises(ValueError):
        SL.to_record(proj.images[2])
    rect, fit = SL.to_record(proj.images[0])
    assert fit['max_px'] < 1.0


def test_ptgui_json_round_trip(tmp_path, sample):
    """A PTGui-style JSON project: the lens shared by a group, the positions per image."""
    cams = sample.variant.cameras[:3]
    ang = _plan_angles(cams, spin_deg=-120.0)
    doc = {'ptguiversion': '12.0', 'project': {
        'globallens': {'lenstype': 'fisheye', 'params': {'hfov': 150.0, 'a': 0.004, 'b': -0.021, 'c': 0.013}},
        'imagegroups': [{'size': {'width': 1920, 'height': 1536}, 'images': [{'filename': f'C:\\rig\\{c.tag}.jpg'}],
                         'position': {'params': {'yaw': a[0], 'pitch': a[1], 'roll': 0.0}},
                         'lens': {'shiftx': 6.5, 'shifty': -3.25}} for c, a in zip(cams, ang)]}}
    path = tmp_path / 'rig.pts'
    path.write_text(json.dumps(doc), encoding='utf-8')
    proj = SL.read(str(path))
    assert proj.kind == 'ptgui' and [i.name for i in proj.images] == [f'C:\\rig\\{c.tag}.jpg' for c in cams]
    im = proj.images[1]
    assert (im.projection, im.fov_deg, im.c, im.d, im.e, im.width) == ('fullframe_fisheye', 150.0, 0.013, 6.5,
                                                                       -3.25, 1920)
    asg = SL.assign(proj, cams)
    assert asg == {0: cams[0].uid, 1: cams[1].uid, 2: cams[2].uid}
    pc = SL.pose_comparison(proj, cams, asg)
    assert max(abs(x['difference_deg']) for x in pc['pairs']) < 0.05
    # an image whose size the file does not state takes the camera's, with a warning
    del doc['project']['imagegroups'][0]['size']
    path.write_text(json.dumps(doc), encoding='utf-8')
    proj2 = SL.read(str(path), (1920, 1536))
    assert proj2.images[0].width == 1920 and proj2.warnings


def test_older_and_broken_ptgui_files_are_said_so(tmp_path):
    old = tmp_path / 'old.pts'
    old.write_text('# ptGui project file\n#-imgfile 1920 1536 "F.jpg"\no f3 y0 r0 p0 v150 a0 b0 c0 d0 e0 u10\n',
                   encoding='utf-8')
    proj = SL.read(str(old))
    assert proj.kind == 'ptgui-script' and proj.images[0].width == 1920 and proj.images[0].name == 'F.jpg'
    bad = tmp_path / 'bin.pts'
    bad.write_bytes(b'\x00\x01PTGUI binary\x02' * 20)
    with pytest.raises(ValueError, match='not JSON'):
        SL.read(str(bad))
    js = tmp_path / 'broken.pts'
    js.write_text('{"project": [', encoding='utf-8')
    with pytest.raises(ValueError, match='does not parse'):
        SL.read(str(js))
    big = tmp_path / 'big.pto'
    big.write_bytes(b'#' * (SL.MAX_BYTES + 10))
    with pytest.raises(ValueError, match='MB'):
        SL.read(str(big))
    loop = tmp_path / 'loop.pto'
    loop.write_text('i w100 h100 f3 v=1 n"a"\ni w100 h100 f3 v=0 n"b"\n', encoding='utf-8')
    proj = SL.read(str(loop))                              # links that go round in a circle: no value, skipped
    assert not any(i.usable for i in proj.images)
    nan = tmp_path / 'nan.pto'
    nan.write_text('i w100 h100 f3 v1e999 n"a"\n', encoding='utf-8')
    with pytest.raises(ValueError):
        SL.read(str(nan))


# =========================================================================== batch, export, assistant
def test_batch_options_write_labels_and_import_the_stitcher(tmp_path, sample):
    import copy
    p = copy.deepcopy(sample)
    out = {}
    helpers = {'out': lambda doc, dest: out.setdefault('doc', doc)}
    pdf = tmp_path / 'labels.pdf'
    assert CL.batch(p, None, types.SimpleNamespace(labels=str(pdf)), helpers) == 0
    assert pdf.read_bytes().startswith(b'%PDF')
    assert CL.batch(p, None, types.SimpleNamespace(labels='-'), helpers) == 0 and out['doc']['labels']
    out.clear()
    cams = p.variant.cameras
    path = _pto(tmp_path, [dict(w=1920, h=1536, f=3, v=150, n=f'{c.tag}.jpg') for c in cams[:2]])
    code = SL.batch(p, None, types.SimpleNamespace(import_stitcher=path), helpers)
    assert code == 0 and out['doc']['applied'] == [cams[0].tag, cams[1].tag]
    assert cams[0].calib['source'].startswith('rig.pto') and not cams[2].calib
    assert SL.batch(p, None, types.SimpleNamespace(import_stitcher=str(tmp_path / 'none.pto')), helpers) == 4
    from vantage import batch18
    dests = [d for d, _, _ in batch18.OPTIONS]
    assert 'labels' in dests and 'import_stitcher' in dests
    from vantage.mcp import batchrun
    assert '--labels' in batchrun.ALLOW and '--import-stitcher' in batchrun.ALLOW


def test_export_format_and_assistant_tools(sample, tmp_path):
    from vantage.core import exporters as ex
    from vantage import batch
    f = ex.format_by_id('camera_labels')
    assert f.group == 'Documents' and f.multi and not f.default
    assert f.filename(sample, sample.variant) == ['camera_labels/camera_labels.pdf', 'camera_labels/camera_labels.json']
    paths = ex.export(['camera_labels'], sample, None, ex.ExportOptions(out_dir=str(tmp_path)))
    assert sorted(p.rsplit('/', 1)[-1] for p in paths) == ['camera_labels.json', 'camera_labels.pdf']
    rel, text, size = ex.preview('camera_labels', sample, None, ex.ExportOptions(out_dir=str(tmp_path)))
    assert rel.endswith('camera_labels/camera_labels.pdf') and 'Labels:' in text and size > 5000
    args = batch.parser().parse_args(['x.vantage', '--labels', 'l.pdf', '--import-stitcher', 'r.pto'])
    assert args.labels == 'l.pdf' and args.import_stitcher == 'r.pto'
    assert 'labels' in batch.ROUND18_OPTIONS and 'import_stitcher' in batch.ROUND18_OPTIONS
    from vantage.assistant import r18_tools as R
    from vantage.mcp.service import HINTS
    tc = types.SimpleNamespace(project=sample)
    lab = R.get_camera_labels(tc)
    assert [x['tag'] for x in lab['labels']] == [c.tag for c in sample.variant.cameras]
    plan = R.plan_screen_board(tc, width_px=1920, height_px=1080, diagonal_in=24)
    assert plan['near_m'] == pytest.approx(0.35) and plan['board']['type'] == 'charuco'
    assert 'error' in R.plan_screen_board(tc, camera='nope') and 'error' in R.plan_screen_board(tc)
    names = {t.name for t in R.TOOLS_R18}
    assert {'get_camera_labels', 'plan_screen_board'} <= names
    assert HINTS['get_camera_labels'] == 'R' and HINTS['plan_screen_board'] == 'R'


# =========================================================================== the window
def _pump(app, s=0.2):
    import time
    t = time.time()
    while time.time() - t < s:
        app.processEvents()
        time.sleep(0.005)


def _wait(app, cond, timeout=120.0):
    import time
    t = time.time()
    while not cond() and time.time() - t < timeout:
        _pump(app, 0.05)
    assert cond()


@pytest.fixture(scope='module')
def app():
    from PyQt6.QtWidgets import QApplication
    from vantage.ui.viewport3d import configure_default_format
    configure_default_format()
    a = QApplication.instance() or QApplication([])
    from vantage.ui.theme import THEME, load_fonts
    load_fonts()
    THEME.apply(a, 'dark')
    return a


@pytest.fixture(scope='module')
def win(app):
    from vantage.ui.mainwindow import MainWindow
    w = MainWindow(samples.tigor_sample_project(), soft_3d=True)
    w.resize(1366, 768)
    w.show()
    _wait(app, lambda: w.ctx.analysis.result is not None, 90)
    _pump(app, 0.3)
    yield w
    w.store.undo.setClean()
    w.close()
    w.deleteLater()
    _pump(app, 0.1)


@pytest.mark.gui
@pytest.mark.slow
def test_lens_dialog_calibrates_from_a_charuco_board_with_the_coach(app, win, charuco_set, tmp_path):
    st = win.store
    f = st.variant.by_tag('F')
    st.select_cams([f.uid])
    _pump(app, 0.1)
    d = win.lens_calibration(f.uid)
    _pump(app, 0.1)
    assert d.unit_id.text() == CL.default_unit_id(f) and d.stream_cb.count() >= 1
    sd = d.screen_board()                                # the screen board: plan, show, take it
    _pump(app, 0.1)
    sd.diag.set_value(24.0)
    sd.replan()
    assert sd.board is not None and sd.b_use.isEnabled() and '0.35' in sd.plan_lbl.text()
    sd.show_board()
    _pump(app, 0.2)
    assert sd.window is not None and sd.window.isVisible()
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    QTest.keyClick(sd.window, Qt.Key.Key_Escape)
    _pump(app, 0.1)
    assert not sd.window.isVisible()
    sd.use_board()
    assert d.board_kind.value() == 'charuco' and d.marker.isVisible()
    assert d.cols.value() == sd.board.spec.squares_x and 'DICT_5X5_1000' in d.board_note.text()
    d.set_board(SPEC)                                    # the synthetic set's board
    truth, views = charuco_set
    d._add(list(views))
    _wait(app, lambda: d.coach is not None and not d._coach_busy)
    assert 'views show the board' in d.coach_lbl.text() and d.coach['views'] >= 12
    assert d.preview.corners is not None or d.det
    d.unit_id.setText('F-LAB1')
    d.run()
    _wait(app, lambda: not d.busy and d.result is not None)
    assert d.result.ok, d.result.message
    d.apply()
    _pump(app, 0.2)
    cal = st.variant.by_tag('F').calib
    assert cal['unit_id'] == 'F-LAB1' and 'ChArUco' in cal['source']
    # a second calibration entered for another label: the dialog asks which label is on the camera now
    d.unit_id.setText('F-LAB2')
    d.ask_label = lambda old, new: 'old'
    d.apply()
    _pump(app, 0.2)
    assert st.variant.by_tag('F').calib['unit_id'] == 'F-LAB1' and d.unit_id.text() == 'F-LAB1'
    d.ask_label = lambda old, new: None                  # cancelled: nothing changes
    d.unit_id.setText('F-LAB3')
    n = st.undo.index()
    d.apply()
    assert st.undo.index() == n
    d.save(str(tmp_path / 'F.yaml'))
    assert calib.read_file(str(tmp_path / 'F.yaml'))[0]['unit_id'] == 'F-LAB3'
    st.undo.undo()
    st.undo.undo()
    _pump(app, 0.2)
    assert not st.variant.by_tag('F').calib
    d.close()


@pytest.mark.gui
def test_stitcher_import_and_labels_dialogs(app, win, tmp_path):
    st = win.store
    cams = st.variant.cameras
    ang = _plan_angles(cams[:3])
    path = _pto(tmp_path, [dict(w=1920, h=1536, f=3, v=150, y=a[0], p=a[1], r=0, n=f'{c.tag}.jpg')
                           for c, a in zip(cams[:3], ang)] + [dict(w=1000, h=500, f=4, v=360, n='pano.tif')])
    d = win.import_stitcher(path)
    _pump(app, 0.1)
    assert d.table.rowCount() == 4 and d.combos[0].currentData() == cams[0].uid and not d.combos[3].isEnabled()
    assert 'difference' in d.poses.text() and 'not applied' in d.poses.text()
    assert 'not a camera lens' in d.err.text()
    d.combos[2].setCurrentIndex(0)                       # skip the third image
    n = st.undo.index()
    d.apply()
    _pump(app, 0.2)
    assert st.undo.index() == n + 1                      # one undo step
    assert cams[0].calib and cams[1].calib and not cams[2].calib
    st.undo.undo()
    _pump(app, 0.1)
    assert not st.variant.cameras[0].calib
    ld = win.camera_labels()
    _pump(app, 0.1)
    assert ld.table.rowCount() == len(cams)
    ld.edits[0].setText('F-9')
    ld.size_cable.setChecked(False)
    assert ld.unit_ids()[cams[0].tag] == 'F-9' and ld.sizes() == ('body',)
    out = ld.save(str(tmp_path / 'labels.pdf'))
    assert open(out, 'rb').read(4) == b'%PDF'
    assert 'exp_camera_labels' in win.actions_by_id and 'calib_stitcher' in win.actions_by_id
    ld.close()
    d.close()


def test_batch_calibrate_lens_takes_a_charuco_board(sample, tmp_path):
    import copy
    import cv2
    from vantage.batch_basic import calibrate_lens
    for i in range(2):
        cv2.imwrite(str(tmp_path / f'v{i}.png'), np.pad(SPEC.image(20), 40, constant_values=255))
    args = types.SimpleNamespace(camera='F', board='charuco:10x7', square=40.0, calibrate_lens=str(tmp_path),
                                 serial='', calib_out=None)
    doc, ok = calibrate_lens(copy.deepcopy(sample), args)
    assert not ok and doc['board'] == SPEC.to_dict() and all(v['corners'] == SPEC.n_corners for v in doc['views'])
    args.board = '9x6'
    doc, _ = calibrate_lens(copy.deepcopy(sample), args)
    assert doc['board'] == {'inner_corners': [9, 6], 'square_mm': 40.0}        # a chessboard's, as before
    args.board = 'charuco:2x2'
    with pytest.raises(SystemExit, match='--board'):
        calibrate_lens(copy.deepcopy(sample), args)
