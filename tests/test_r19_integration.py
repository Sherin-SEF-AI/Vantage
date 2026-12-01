"""Round 19's features working together: what only shows when they meet (a 360 unit on a project with a recorder and
ports, a crop-mode camera calibrated from full-frame footage, the mast on a body-mounted rig)."""
from __future__ import annotations

import numpy as np
import pytest

from vantage.core import mast360 as M, pan_calib as PC, recording as REC, rules, samples, sensor_modes as SM
from vantage.core.analysis import Engine
from vantage.core.lens import builtin_lens, builtin_module

MOD = builtin_module('sturdecam31')
WIDE = builtin_lens('h05r2')


@pytest.fixture(scope='module')
def sample_with_360():
    p = samples.tigor_sample_project()
    p.photos.source = ''
    p.active_uid = next(v for v in p.variants if v.sensors).uid
    M.add_360_mast(p)
    return p, None


def test_the_mast_stands_on_the_roof_over_a_body_mounted_rig():
    p = samples.tigor_sample_project()
    p.photos.source = ''
    p.active_uid = next(v for v in p.variants if v.sensors).uid
    cams = [c.z for c in p.variant.cameras]
    x, y, z = M.default_place(p)
    assert float(np.median(cams)) < 1.2 < z                       # bumper and mirror cameras: not a roof plane
    from vantage.core.rig import roof
    assert z >= roof(p.vehicle.mesh)[3] - 1e-6                     # on the roof (or a rack part on it), not inside


def test_a_ground_distance_that_is_not_there_is_said_not_formatted():
    assert M.dist_text(None).startswith('none')
    assert M.dist_text(3.456) == '3.46 m'


def test_a_360_unit_is_not_on_the_platforms_links(sample_with_360):
    p, _ = sample_with_360
    u = M.find_unit(p)
    assert u is not None and rules.off_link(p, u.a) and rules.off_link(p, u.b)
    assert not any(rules.off_link(p, c) for c in p.variant.cameras if c.uid not in (u.a.uid, u.b.uid))
    issues = rules.collect_issues(p, None, None)
    tags = (u.a.tag, u.b.tag)
    assert not [i for i in issues if 'port' in i.message and any(t in i.objects for t in tags)]


def test_a_360_unit_adds_nothing_to_the_recorder(sample_with_360):
    p, _ = sample_with_360
    u = M.find_unit(p)
    rows = {r['tag']: r for r in REC.budget(p).rows}
    for c in (u.a, u.b):
        r = rows[c.tag]
        assert not r['recorded'] and r['mbps'] == 0.0 and 'own card' in r['format']


def test_pan_calibration_takes_full_frame_footage_of_a_crop_camera():
    crop = SM.apply(MOD, '1080')
    assert (crop.width_px, crop.height_px) == (1920, 1080)
    col = PC.PanCollector(crop, WIDE)
    col.add(np.full((192, 240), 120, np.uint8))                    # the full frame's 5:4, scaled down
    assert not col.problem and (col.module.width_px, col.module.height_px) == (1920, 1536)
    col = PC.PanCollector(crop, WIDE)
    col.add(np.full((108, 192), 120, np.uint8))                    # the mode's own 16:9
    assert not col.problem and col.module.height_px == 1080
    col = PC.PanCollector(crop, WIDE)
    col.add(np.full((100, 100), 120, np.uint8))                    # neither: refused, saying why
    assert col.problem and 'aspect' in col.problem


def test_a_360_camera_without_a_board_is_a_warning_not_serious(sample_with_360):
    from vantage.core import observability as OB
    p, _ = sample_with_360
    u = M.find_unit(p)
    eng = Engine()
    res = eng.analyse(p)
    got = [i for i in OB.issues(p, eng.vehicle_geom(p, p.variant), res) if 'board' in i.message
           and i.objects in (u.a.tag, u.b.tag)]
    assert all(i.severity == 'warning' for i in got)
