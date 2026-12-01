"""Round 20 (I2): the calibration side's readers of files a user gives and of settings saved in a project, against
junk. A calibration file that is not YAML, nested too deeply or far too large; an empty point cloud; settings of the
wrong type or NaN in the install guide, the pan calibration and the thermal intrinsics; a rig name that would break
the edge watchdog's metrics. Each is a plain ValueError (or the default) instead of a crash."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vantage.core import calib, install_guide as IG, lidar_calib as LC, pan_calib as PC
from vantage.core import thermal_intrinsics as TI


@pytest.mark.parametrize('name,data', [
    ('bad.yaml', b'fx: 1\x00\x01\n'),                         # a control character YAML refuses
    ('bad.txt', b'a: [1, 2\n'),                               # broken syntax
    ('deep.yaml', b'[' * 5000 + b']' * 5000),                 # nested too deeply
    ('latin.yaml', 'fx: caf\xe9\n'.encode('latin-1')),        # not UTF-8
])
def test_a_calibration_file_that_is_not_one_is_a_plain_error(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    with pytest.raises(ValueError) as e:
        calib.read_file(str(p))
    assert name.split('.')[0] in str(e.value) or 'no fisheye calibration' in str(e.value)


def test_a_huge_calibration_file_is_refused_before_it_is_read(tmp_path):
    p = tmp_path / 'big.yaml'
    with open(p, 'wb') as fh:
        fh.truncate(calib.MAX_CALIB_FILE + 1)                 # sparse: no disk used
    with pytest.raises(ValueError, match='larger than'):
        calib.read_file(str(p))


def test_a_good_calibration_file_still_reads(tmp_path):
    from vantage.core import samples
    p = samples.template_project('sedan')
    cam = p.variant.cameras[0]
    rec = calib.simulated_unit(p.module_for(cam), p.nominal_lens_for(cam), seed=3, serial='S3')
    path = tmp_path / 'F.yaml'
    path.write_text(calib.to_opencv_yaml(rec))
    got = calib.read_file(str(path))
    assert len(got) == 1 and abs(got[0]['fx'] - rec['fx']) < 1e-6 and got[0]['hint'] == 'F'


def test_an_empty_point_cloud_file_is_a_plain_error(tmp_path):
    p = tmp_path / 'scan.npy'
    p.write_bytes(b'')
    with pytest.raises(ValueError, match='empty or truncated'):
        LC.read_cloud(str(p))
    np.save(tmp_path / 'ok.npy', np.ones((5, 4)))
    assert LC.read_cloud(str(tmp_path / 'ok.npy')).shape == (5, 4)


def test_install_guide_settings_from_a_project_keep_their_defaults_on_junk():
    d = IG.GuideSettings()
    st = IG.GuideSettings.from_dict({'need_deg': 'x', 'need_mm': float('nan'), 'safety': -2, 'pixel_sigma': None,
                                     'frames_per_board': 7.6, 'chi2_alpha': 5, 'nominal_fraction': 0.8,
                                     'check_boards': ['B1', 3, 'B2'], 'aim_tol_deg': True, 'unknown': 1})
    assert (st.need_deg, st.need_mm, st.safety, st.pixel_sigma, st.chi2_alpha, st.aim_tol_deg) == \
        (d.need_deg, d.need_mm, d.safety, d.pixel_sigma, d.chi2_alpha, d.aim_tol_deg)
    assert st.frames_per_board == 8 and st.nominal_fraction == 0.8 and st.check_boards == ['B1', 'B2']
    for junk in (None, [1, 2], 'x', 5):
        assert IG.GuideSettings.from_dict(junk) == d
    assert IG.GuideSettings.from_dict(st.to_dict()) == st


def test_pan_settings_from_junk():
    d = PC.PanSettings()
    st = PC.PanSettings.from_dict({'max_side': float('inf'), 'ratio': float('nan'), 'max_keyframes': -3,
                                   'min_turn_deg': 4.0, 'seed': 7})
    assert st.max_side == d.max_side and st.ratio == d.ratio and st.max_keyframes == 1
    assert st.min_turn_deg == 4.0 and st.seed == 7
    for junk in (None, [1], 'x'):
        assert PC.PanSettings.from_dict(junk) == d


def test_thermal_settings_choices_from_junk():
    st = TI.ThermalSettings.from_dict({'degree': ['quadratic'], 'lens_material': {'a': 1}, 'housing_material': 3,
                                       'image_scale': None})
    d = TI.ThermalSettings()
    assert (st.degree, st.lens_material, st.housing_material, st.image_scale) == \
        (d.degree, d.lens_material, d.housing_material, d.image_scale)
    assert TI.ThermalSettings.from_dict({'degree': 'linear'}).degree == 'linear'


def test_edge_metrics_escape_a_rig_name_with_quotes():
    from vantage.edge.status_http import metrics
    out = metrics({'rig': 'Tigor "EV"\\roof\nrig', 'cameras': {'F"x': {'fps': 30.0, 'status': 'ok'}}})
    line = next(ln for ln in out.splitlines() if ln.startswith('vantage_edge_fps{'))
    assert line == 'vantage_edge_fps{rig="Tigor \\"EV\\"\\\\roof\\nrig",camera="F\\"x"} 30'
    assert all(not ln or ln.startswith(('#', 'vantage_edge_')) for ln in out.splitlines())
    assert math.isfinite(float(line.rsplit(' ', 1)[1]))


@pytest.mark.parametrize('bad', [
    {'width': 0},                                             # a zero size divided the whole analysis by zero
    {'fx': float('nan')},
    {'k': [0.1, 'x', 0, 0]},
    {'k': [0.1]},
    {'cx': None},
    {'height': '1536'},                                       # a number as text still reads
])
def test_a_damaged_calibration_record_leaves_the_library_lens(bad):
    from vantage.core import samples
    p = samples.template_project('sedan')
    cam = p.variant.cameras[0]
    good = calib.simulated_unit(p.module_for(cam), p.nominal_lens_for(cam), seed=1, serial='S1')
    cam.calib = dict(good, **bad)
    lens = p.lens_for(cam)
    if 'height' in bad:
        assert lens.label == 'unit'
        return
    assert lens is p.nominal_lens_for(cam)
    probs = calib.problems(cam.calib, p.module_for(cam))
    assert probs and calib.fatal_problems(cam.calib, p.module_for(cam)) == probs
    from vantage.core.analysis import Engine
    assert Engine().analyse(p) is not None                    # the analysis runs on (with the library lens)


def test_the_edge_dry_run_drives_without_a_vehicle_body():
    from vantage.core import edge_daemon as ED, samples
    p = samples.template_project('sedan')
    p.vehicle.mesh = None
    r = ED.dry_run(p, seconds=1.0, fps=4.0, width=96)
    assert r.report and r.metrics is not None
