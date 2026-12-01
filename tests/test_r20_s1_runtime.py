"""The live views' files and programs: the generic table format (vantage.view_lut/1), the runtime stitchers
(view_stitch.py and bev_stitch.cpp --tables) against core.stitch.stitch, the export formats pano_lut and bowl_view_lut,
the --stitch-frames batch option and the stitch_views tool (core/stitch_views.py, vantage/runtime)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from vantage.core import stitch as ST
from vantage.core import stitch_views as SV
from vantage.core.lens import resolve
from vantage.core.mathutil import BODY_TO_OPTICAL, rot_zyx
from vantage.core.project import Camera, Variant
from vantage.core.samples import tigor_sample_project
from vantage.core import synth

# a pixel's tolerance between a live stitcher's fixed-point maps and ST.stitch: see test_r20_s1_views.LIVE_TOL
LIVE_TOL = 8

WIDE = {'F': (1.700, 0.045, 1.58, 0.0, 3.6, 0.0), 'ML': (1.000, 0.560, 1.58, 90.0, 13.4, 0.0),
        'R': (0.300, -0.045, 1.58, -179.2, -5.0, 5.4), 'MR': (1.000, -0.560, 1.58, -90.0, 12.6, 0.0)}
NARROW = {'FN': (1.750, 0.0, 1.50, 0.0, 5.0, 0.0), 'RN': (0.250, 0.0, 1.50, 180.0, 5.0, 0.0)}
FRAME = (480, 384)
BOWL = {'kind': 'bowl', 'name': 'bowl_front_left', 'width': 320, 'height': 180, 'params': {'preset': 'front_left'}}


def rig():
    p = tigor_sample_project()
    p.name = 'stitch runtime test rig'
    p.obstacles = []
    v = Variant(name='Roof rig')
    for i, (t, (x, y, z, yaw, pitch, roll)) in enumerate(list(WIDE.items()) + list(NARROW.items())):
        v.cameras.append(Camera(tag=t, name=t, location='Roof rig', slot=i, x=x, y=y, z=z, yaw=yaw, pitch=pitch,
                                roll=roll, module_id='sturdecam31', lens_id='h03r2' if t in NARROW else 'h05r2',
                                port=i + 1))
    p.variants = [v]
    p.active_uid = v.uid
    p.analysis.stitch_views = SV.settings_doc([SV.preset('pano:1024'), SV.ViewSpec.from_dict(BOWL)])
    return p


def frames(p) -> dict:
    """{uid: RGB uint8} of a smooth texture of direction through each camera's lens (directions at infinity)."""
    out = {}
    for c in p.variant.cameras:
        intr = resolve(p.module_for(c), p.lens_for(c))
        d_opt, th = synth.pixel_rays(intr, *FRAME)
        d = d_opt @ (BODY_TO_OPTICAL @ rot_zyx(c.yaw, c.pitch, c.roll).T)
        az, el = np.arctan2(d[:, 1], d[:, 0]), np.arcsin(np.clip(d[:, 2], -1, 1))
        img = np.stack([128 + 60 * np.sin(4 * az) * np.cos(el), 128 + 50 * np.cos(3 * az + 0.4) * np.cos(el),
                        128 + 40 * np.sin(5 * el)], 1)
        out[c.uid] = np.clip(np.round(img), 0, 255).astype(np.uint8).reshape(FRAME[1], FRAME[0], 3)
    return out


@pytest.fixture(scope='module')
def setup():
    from vantage.core.analysis import Engine
    p = rig()
    eng = Engine()
    res = eng.analyse(p)
    pano = SV.build(p, eng, None, SV.preset('pano:1024'))
    bowl = SV.build(p, eng, res, SV.ViewSpec.from_dict(BOWL))
    return p, eng, res, pano, bowl, frames(p)


def _write_frames(p, imgs, folder, ext):
    import cv2
    os.makedirs(folder, exist_ok=True)
    cams = p.variant.cameras
    for c, s in zip(cams, ST.file_tags([c.uid for c in cams], [c.tag for c in cams], p.variant)):
        cv2.imwrite(os.path.join(folder, f'{s}.{ext}'), imgs[c.uid][..., ::-1])


def _read(path):
    import cv2
    return cv2.imread(str(path))[..., ::-1].astype(int)


# ============================================================================ the table format
def test_a_views_files_are_laid_out_like_the_birdseye_ones(setup, tmp_path):
    p, _, _, pano, bowl, _ = setup
    files = dict(SV.view_files(pano, 'pano', p))
    tags = ST.file_tags(pano.uids, pano.tags, p.variant)
    assert set(files) == {'pano.json', 'pano.npz', 'pano.txt', 'body_mask.bin'} | \
        {f'{t}_{k}.bin' for t in tags for k in ('map', 'weight')}
    meta = json.loads(files['pano.json'])
    assert meta['schema'] == 'vantage.view_lut/1' and meta['kind'] == 'pano' and meta['name'] == 'pano'
    assert (meta['width'], meta['height']) == (1024, 512) and meta['convention'] == SV.PANO_CONVENTION
    assert [c['tag'] for c in meta['cameras']] == ['F', 'ML', 'R', 'MR'] and meta['body_shown'] is True
    assert all(set(c['pose']) == {'x', 'y', 'z', 'yaw', 'pitch', 'roll'} for c in meta['cameras'])
    assert meta['seams'] and 'spherical_video' in meta and meta['car'] is None
    man = [ln.split() for ln in files['pano.txt'].decode('utf-8').splitlines() if not ln.startswith('#')]
    assert ['kind', 'pano'] in man and ['width', '1024'] in man and ['body', 'body_mask.bin'] in man
    assert ['paint_body', '0'] in man and meta['paint_body'] is False and meta['centre_inside_body'] is False
    assert [m[1] for m in man if m[0] == 'camera'] == tags
    tot = sum(np.frombuffer(files[f'{t}_weight.bin'], np.uint8).reshape(512, 1024).astype(int) for t in tags)
    assert np.abs(tot[pano.covered] - 255).max() <= 3 and not tot[~pano.covered].any()
    mp = np.frombuffer(files[f'{tags[0]}_map.bin'], np.float32).reshape(512, 1024, 2)
    assert np.array_equal(mp[..., 0], pano.map_x[pano.uids[0]])
    paths = SV.export_view(bowl, str(tmp_path / 'bowl_front_left'), project=p)
    names = {os.path.basename(x) for x in paths}
    assert {'bowl_front_left.json', 'bowl_front_left.txt', 'car.png', 'body_mask.bin'} <= names
    import cv2
    car = cv2.imread(str(tmp_path / 'bowl_front_left' / 'car.png'), cv2.IMREAD_UNCHANGED)
    assert car.shape == (180, 320, 4) and car[..., 3].any()
    doc = json.loads((tmp_path / 'bowl_front_left' / 'bowl_front_left.json').read_text('utf-8'))
    assert doc['kind'] == 'bowl' and doc['car'] == 'car.png' and doc['virtual_camera']['projection'] == 'pinhole'
    assert len(doc['cameras']) == 6 and doc['body_shown'] is False


# ============================================================================ the runtime stitchers
def _runtime(tmp_path):
    st = tmp_path / 'stitcher'
    st.mkdir(exist_ok=True)
    for n, data in ST.runtime_files():
        (st / n).write_bytes(data)
    return st


@pytest.mark.subprocess
def test_view_stitch_py_matches_the_core_stitcher(setup, tmp_path):
    p, _, _, pano, bowl, imgs = setup
    SV.export_view(pano, str(tmp_path / 'pano'), project=p)
    SV.export_view(bowl, str(tmp_path / 'bowl_front_left'), project=p)
    st = _runtime(tmp_path)
    _write_frames(p, imgs, str(tmp_path / 'frames'), 'png')
    r = subprocess.run([sys.executable, str(st / 'view_stitch.py'), '--tables', str(tmp_path / 'pano'),
                        '--tables', str(tmp_path / 'bowl_front_left'), '--frames', str(tmp_path / 'frames'),
                        '--out', f'pano={tmp_path / "a.png"}', '--out', f'bowl_front_left={tmp_path / "b.png"}',
                        '--no-car', '--bench', '2'], capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert 'pano: pano, 4 cameras' in r.stderr and 'bowl_front_left: bowl, 6 cameras' in r.stderr
    assert len([ln for ln in r.stdout.splitlines() if ln.startswith('stitch ') and 'ms per frame' in ln]) == 2
    for out, lut in (('a.png', pano), ('b.png', bowl)):
        d = np.abs(_read(tmp_path / out) - ST.stitch(lut, imgs).astype(int))
        assert d.max() <= LIVE_TOL and d.mean() < 0.05, (out, d.max(), d.mean())
    # the defaults: every table folder next to the stitcher's, the car laid over a bowl view, gains balanced
    r = subprocess.run([sys.executable, str(st / 'view_stitch.py'), '--frames', str(tmp_path / 'frames'), '--out',
                        f'bowl_front_left={tmp_path / "c.png"}', '--balance'], capture_output=True, text=True,
                       cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert len([ln for ln in r.stdout.splitlines() if ln.startswith('gain bowl_front_left ')]) == 6
    ref = SV.composite_car(ST.stitch(bowl, imgs, gains='auto'), bowl).astype(int)
    d = np.abs(_read(tmp_path / 'c.png') - ref)
    assert np.percentile(d, 99.5) <= 1 and d.mean() < 0.1, (d.max(), d.mean())
    bad = subprocess.run([sys.executable, str(st / 'view_stitch.py'), '--frames', str(tmp_path / 'frames'),
                          '--out', str(tmp_path / 'x.png')], capture_output=True, text=True, cwd=str(tmp_path))
    assert bad.returncode == 2 and 'NAME=PATH' in bad.stderr               # two views: name the output


@pytest.mark.subprocess
@pytest.mark.slow
def test_the_cpp_stitcher_reads_any_views_tables(setup, tmp_path):
    p, eng, res, pano, bowl, imgs = setup
    if not shutil.which('g++'):
        pytest.skip('no C++ compiler')
    st = _runtime(tmp_path)
    exe = tmp_path / 'bev_stitch'
    cc = subprocess.run(['g++', '-O2', '-std=c++17', '-Wall', '-Wextra', '-Werror', str(st / 'bev_stitch.cpp'), '-o',
                         str(exe)], capture_output=True, text=True)
    assert cc.returncode == 0, cc.stderr
    _write_frames(p, imgs, str(tmp_path / 'frames'), 'ppm')
    for name, lut in (('pano', pano), ('bowl_front_left', bowl)):
        SV.export_view(lut, str(tmp_path / name), project=p)
        for balance in (False, True):
            out = tmp_path / f'{name}{int(balance)}.ppm'
            r = subprocess.run([str(exe), '--tables', str(tmp_path / name), str(out), '--frames',
                                str(tmp_path / 'frames')] + (['--balance'] if balance else []), capture_output=True,
                               text=True)
            assert r.returncode == 0, r.stderr
            d = np.abs(_read(out) - ST.stitch(lut, imgs, gains='auto' if balance else None).astype(int))
            assert np.percentile(d, 99.9) <= 1 and d.mean() < 0.05, (name, balance, d.max(), d.mean())
    # a manifest named directly, and --paint-body on the panorama's roof
    out = tmp_path / 'painted.ppm'
    r = subprocess.run([str(exe), '--tables', str(tmp_path / 'pano' / 'pano.txt'), str(out), '--frames',
                        str(tmp_path / 'frames'), '--paint-body'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (_read(out)[pano.body] == (38, 38, 36)).all()
    # a body-mounted rig's panorama (centre inside the car): its manifest says paint_body 1, and the C++ program and
    # view_stitch.py paint the body unless told not to
    q = tigor_sample_project()
    qlut = SV.build(q, eng, None, SV.preset('pano:1024'))
    qimgs = frames(q)
    SV.export_view(qlut, str(tmp_path / 'qpano'), 'pano', project=q)
    assert 'paint_body 1' in (tmp_path / 'qpano' / 'pano.txt').read_text('utf-8')
    _write_frames(q, qimgs, str(tmp_path / 'qframes'), 'ppm')
    _write_frames(q, qimgs, str(tmp_path / 'qframes'), 'png')
    body = qlut.body
    for flag, painted in (([], True), (['--no-paint-body'], False)):
        out = tmp_path / f'q{len(flag)}.ppm'
        r = subprocess.run([str(exe), '--tables', str(tmp_path / 'qpano'), str(out), '--frames',
                            str(tmp_path / 'qframes')] + flag, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        got = _read(out)
        assert (got[body] == (38, 38, 36)).all() == painted
        ref = ST.stitch(qlut, qimgs, paint_body=painted).astype(int)
        assert np.percentile(np.abs(got - ref), 99.9) <= 1
        out = tmp_path / f'q{len(flag)}.png'
        r = subprocess.run([sys.executable, str(st / 'view_stitch.py'), '--tables', str(tmp_path / 'qpano'), '--frames',
                            str(tmp_path / 'qframes'), '--out', str(out)] + flag, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert np.abs(_read(out) - ref).max() <= LIVE_TOL
    # the bird's-eye tables with the old command line
    bev = SV.build(p, eng, res, 'bev')
    ST.export_lut(bev, str(tmp_path / 'bev_lut'), p)
    r = subprocess.run([str(exe), str(tmp_path / 'bev_lut'), str(tmp_path / 'bev.ppm'), '--frames',
                        str(tmp_path / 'frames')], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = np.abs(_read(tmp_path / 'bev.ppm') - ST.stitch(bev, imgs).astype(int))
    assert np.percentile(d, 99.9) <= 1
    bad = subprocess.run([str(exe), '--tables', str(tmp_path / 'frames'), str(tmp_path / 'x.ppm')],
                         capture_output=True, text=True)
    assert bad.returncode == 1 and 'manifest' in bad.stderr


def test_the_runtime_files_ship_view_stitch_under_apache():
    from vantage.core.exporters import format_by_id
    files = dict(ST.runtime_files())
    assert 'view_stitch.py' in files and 'LICENSE' in files and 'view_stitch.py' in ST.RUNTIME_FILES
    head = files['view_stitch.py'].decode('utf-8').splitlines()[:2]
    assert head[1].endswith('SPDX-License-Identifier: Apache-2.0')
    src = files['view_stitch.py'].decode('utf-8')
    assert 'import vantage' not in src and 'from vantage' not in src            # standalone: numpy and OpenCV
    assert 'bev_lut/stitcher/view_stitch.py' in format_by_id('bev_stitcher').filename(None, None)
    assert 'Spatial Media' in files['README.md'].decode('utf-8')


# ============================================================================ exports, batch and the tool
def test_the_export_formats_write_one_folder_per_view(setup, tmp_path):
    from vantage.core import exporters as ex
    p, eng, res, *_ = setup
    for fid, label in (('pano_lut', '360 panorama remap tables'),
                       ('bowl_view_lut', '3D bowl view remap tables (presets chosen in the settings)')):
        f = ex.format_by_id(fid)
        assert f.label == label and f.group == 'Surround view' and f.default is False
    paths = ex.export(['pano_lut', 'bowl_view_lut'], p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    names = {os.path.relpath(x, tmp_path).replace(os.sep, '/') for x in paths}
    want = set(ex.format_by_id('pano_lut').filename(p, p.variant)) | \
        set(ex.format_by_id('bowl_view_lut').filename(p, p.variant))
    assert names == want
    assert {'pano_lut/pano/pano.json', 'pano_lut/stitcher/view_stitch.py', 'pano_lut/stitcher/LICENSE',
            'bowl_view_lut/bowl_front_left/car.png', 'bowl_view_lut/stitcher/bev_stitch.cpp'} <= names
    assert not [n for n in names if n.startswith('pano_lut/') and 'bowl' in n]
    _, text, _ = ex.preview('pano_lut', p, res, ex.ExportOptions(out_dir=str(tmp_path), engine=eng))
    assert 'pano: pano 1024 x 512 px' in text and 'F–ML' in text
    q = tigor_sample_project()
    q.vehicle.mesh = None
    assert ex.format_by_id('bowl_view_lut').filename(q, q.variant) == []


@pytest.mark.slow
def test_batch_stitch_frames(setup, tmp_path, capsys):
    from vantage import batch, batch18
    from vantage.mcp import batchrun
    p, eng, _, pano, bowl, imgs = setup
    assert 'stitch_frames' in batch18.ROUND18_OPTIONS
    assert batch._GOES_WITH[('view', 'out')] == ('stitch_frames',)
    for flag in ('--stitch-frames', '--view', '--out'):
        assert flag in batchrun.ALLOW
    with pytest.raises(SystemExit, match='goes with --stitch-frames'):
        batch._modifiers(batch.parser().parse_args(['x.vantage', '--view', 'pano']))
    _write_frames(p, imgs, str(tmp_path / 'frames'), 'jpg')
    helpers = {'out': batch._out, 'stamped': batch._stamped, 'progress': batch._progress_line}
    out = tmp_path / 'o' / 'pano.png'
    args = batch.parser().parse_args(['x.vantage', '--stitch-frames', str(tmp_path / 'frames'), '--view',
                                      'pano:1024', '--out', str(out)])
    assert batch18.run_round18(p, eng, args, helpers) == 0
    cap = capsys.readouterr()
    assert str(out) in cap.out and 'pano (pano) 1024 x 512 px from 4 of 4 cameras' in cap.err
    import cv2
    assert cv2.imread(str(out)).shape == (512, 1024, 3)
    args = batch.parser().parse_args(['x.vantage', '--stitch-frames', str(tmp_path / 'frames'), '--view',
                                      'bowl:front_left', '--out', str(tmp_path / 'b.jpg')])
    assert batch18.run_round18(p, eng, args, helpers) == 0
    assert cv2.imread(str(tmp_path / 'b.jpg')).shape == (720, 1280, 3)
    for argv, code in ((['--view', 'bowl:up'], 4), (['--out', str(tmp_path / 'x.gif')], 4)):
        args = batch.parser().parse_args(['x.vantage', '--stitch-frames', str(tmp_path / 'frames')] + argv)
        assert batch18.run_round18(p, eng, args, helpers) == code
    (tmp_path / 'none').mkdir()
    args = batch.parser().parse_args(['x.vantage', '--stitch-frames', str(tmp_path / 'none'), '--view', 'pano:1024',
                                      '--out', str(tmp_path / 'n.png')])
    assert batch18.run_round18(p, eng, args, helpers) == 4
    assert 'no frame' in capsys.readouterr().err


@pytest.mark.slow
def test_the_stitch_views_tool(setup):
    from vantage.assistant import tools as T
    from vantage.assistant.r18_tools import stitch_views
    from vantage.mcp import service
    p, eng, *_ = setup
    assert service.HINTS['stitch_views'] == 'R' and 'stitch_views' in T.BY_NAME

    class TC:
        project, engine, cancel = p, eng, None
    out = stitch_views(TC(), view='pano', width=1024)
    assert out['kind'] == 'pano' and out['size_px'] == [1024, 512] and out['cameras'] == ['F', 'ML', 'R', 'MR']
    assert 0 < out['covered_pct'] <= 100 and out['body_pct'] > 0 and len(out['seams']) == 4
    assert out['build_s'] >= 0 and out['stitch_s'] >= 0 and set(out['gains']) == {'F', 'ML', 'R', 'MR'}
    out = stitch_views(TC(), view='bowl', preset='rear_left', width=320)
    assert out['kind'] == 'bowl' and out['size_px'] == [320, 180] and out['virtual_camera']['pitch'] == 35.0
    assert all(len(s['cameras']) == 2 and all(t in out['cameras'] for t in s['cameras']) for s in out['seams'])
    assert 'error' in stitch_views(TC(), view='cube') and 'error' in stitch_views(TC(), variant='nope')
    json.dumps(out)


# ============================================================================ lead review: large overlaps
def test_gains_from_more_than_32767_shared_pixels():
    """cv2.remap takes maps under 32767 pixels on a side: the runtime's sparse gain samples are laid out in rows of
    at most 4096, so a large view (two cameras sharing a 1024 x 512 panorama: 131072 samples at every 2nd pixel)
    balances without error. core.stitch (full-size warps) has no such limit, and agrees."""
    import importlib.util
    path = os.path.join(os.path.dirname(ST.__file__), '..', 'runtime', 'view_stitch.py')
    spec = importlib.util.spec_from_file_location('view_stitch_rt', path)
    VS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(VS)
    H, W = 512, 1024
    yy, xx = np.mgrid[0:H, 0:W]
    m = np.stack([(xx + 0.5) * 200 / W, (yy + 0.5) * 100 / H], -1).astype(np.float32)       # sensor 200 x 100
    meta = {'width': W, 'height': H, 'cameras': [
        {'tag': t, 'map': f'{t}_map.bin', 'weight': f'{t}_weight.bin', 'sensor_width': 200, 'sensor_height': 100}
        for t in ('A', 'B')]}
    arrays = {'body_mask': np.zeros((H, W), np.uint8), 'A_map': m, 'B_map': m,
              'A_weight': np.full((H, W), 128, np.uint8), 'B_weight': np.full((H, W), 127, np.uint8)}
    view = VS.View(meta, arrays)
    pairs = view._overlaps()
    assert len(pairs) == 1 and len(pairs[0][2]) > 32767
    rng = np.random.default_rng(3)
    base = (60 + 120 * rng.random((100, 200, 3))).astype(np.float32)
    frames = {'A': np.clip(base * 1.3, 0, 255).astype(np.uint8), 'B': np.clip(base * 0.8, 0, 255).astype(np.uint8)}
    img = view.stitch(frames, balance=True)
    assert img.shape == (H, W, 3)
    g = view.gains
    assert float(np.mean(g['A'] / g['B'])) == pytest.approx(0.8 / 1.3, rel=0.05)
    lut = ST.StitchLUT(0.0, 0.0, 0.0, W, H, ['A', 'B'], ['A', 'B'], {'A': (200, 100), 'B': (200, 100)},
                       {'A': m[..., 0], 'B': m[..., 0]}, {'A': m[..., 1], 'B': m[..., 1]},
                       {'A': np.full((H, W), 0.5, np.float32), 'B': np.full((H, W), 0.5, np.float32)},
                       np.zeros((H, W), bool), np.ones((H, W), bool))
    gc = ST.estimate_gains(lut, frames)
    assert float(np.mean(gc['A'] / gc['B'])) == pytest.approx(float(np.mean(g['A'] / g['B'])), rel=0.01)
