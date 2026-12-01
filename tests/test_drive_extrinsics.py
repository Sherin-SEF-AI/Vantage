"""Camera extrinsics from a drive (core/drive_extrinsics.py), against a synthetic drive with a known answer
(core/drive_synth.py): a figure of eight through a car park, a roof rig of four wide cameras and two narrow ones
whose as-built poses differ from the plan by up to 30 mm and 1.5°.

The solve starts from the plan and must find the as-built poses. y is compared about the cameras' mean: a drive
cannot tell where the vehicle's centre line runs, so the mean y is held at the plan's (stated in the result)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vantage.core import drive_extrinsics as DE, drive_synth as DS
from vantage.core.analysis import Engine
from vantage.core.project import Camera, Variant
from vantage.core import samples

# the roof rig (cardinal wide cameras at the roof's edges, the narrow ones beside the front and rear ones) on the
# sample's template body
RIG = [('F', 1.80, 0.00, 1.827, 0, 10, 'h05r2'), ('R', -0.10, 0.00, 1.827, 180, 10, 'h05r2'),
       ('ML', 0.85, 0.65, 1.827, 90, 15, 'h05r2'), ('MR', 0.85, -0.65, 1.827, -90, 15, 'h05r2'),
       ('FN', 1.80, 0.10, 1.827, 0, 2, 'h03r2'), ('RN', -0.10, -0.10, 1.827, 180, 2, 'h03r2')]


def _project():
    p = samples.template_project('suv')
    v = Variant(name='roof rig')
    v.cameras = [Camera(tag=t, name=t, x=x, y=y, z=z, yaw=yaw, pitch=pt, lens_id=lens)
                 for t, x, y, z, yaw, pt, lens in RIG]
    p.variants = [v]
    p.active_uid = v.uid
    return p


@pytest.fixture(scope='module')
def drive():
    p = _project()
    eng = Engine()
    tr = DS.make_truth(p, error_mm=30, error_deg=1.5, seed=2, step=1.5)
    obs = DS.simulate_observations(p, eng, tr, seed=2, per_image=130)
    return p, eng, tr, obs


def _start(tr):
    """A smooth starting error, as GNSS heading or visual odometry give."""
    K = len(tr.poses)
    s = np.linspace(0, 1, K)
    init = tr.poses.copy()
    init[:, 0] += 0.25 * np.sin(2 * math.pi * s)
    init[:, 1] += 0.2 * np.cos(3 * math.pi * s) - 0.2
    init[:, 3] += np.radians(1.5) * np.sin(4 * math.pi * s)
    init[0] = tr.poses[0]
    init[:, 2] = 0
    init[:, 4:] = 0
    return init


def _errors(res, tr):
    got = np.array([c.pose() for c in res.cameras])
    err = got - tr.cams
    err[:, 1] = (got[:, 1] - got[:, 1].mean()) - (tr.cams[:, 1] - tr.cams[:, 1].mean())     # y about the mean
    return err


def test_the_solve_finds_every_camera_from_a_measured_length(drive):
    p, eng, tr, obs = drive
    d = float(np.linalg.norm(tr.cams[0, :3] - tr.cams[1, :3]))
    res, _ = DE.solve_observations(obs, tr.tags, tr.uids, tr.plan, _start(tr), DE.Scale('length', pair=(0, 1, d)))
    err = _errors(res, tr)
    plan_err = np.abs(tr.plan - tr.cams)
    assert plan_err[:, :3].max() > 0.02 and plan_err[:, 3:].max() > 1.0          # the plan really is off
    assert np.abs(err[:, :3]).max() < 0.006, np.round(1000 * err[:, :3], 1)          # every position within 6 mm
    assert np.abs(err[:, 3:]).max() < 0.03, np.round(err[:, 3:], 3)                 # every angle within 0.03°
    for c, e in zip(res.cameras, err):                                               # the errors it states hold them
        assert all(abs(1000 * e[i]) < 4 * max(c.sigma_mm[i], 0.5) for i in (0, 2)), (c.tag, c.sigma_mm, e)
    assert res.rms_px < 1.2 and res.ground_points > 300 and not res.findings
    assert res.figures['left_deg'] > 300 and res.figures['right_deg'] > 300


def test_gnss_gives_the_scale_and_the_antennas_place(drive):
    p, eng, tr, obs = drive
    res, _ = DE.solve_observations(obs, tr.tags, tr.uids, tr.plan, _start(tr), DS.gnss_fixes(tr))
    err = _errors(res, tr)
    assert np.abs(err[:, :3]).max() < 0.006 and np.abs(err[:, 3:]).max() < 0.03
    ant = np.array(res.antenna)
    assert np.abs(ant[:2] - tr.antenna[:2]).max() < 0.03, ant                      # the lever arm on the roof


def test_a_drive_without_turns_says_so():
    p = _project()
    eng = Engine()
    tr = DS.make_truth(p, error_mm=20, error_deg=1.0, seed=4, step=1.5)
    straight = np.abs(np.degrees(DE.wrap(np.diff(tr.poses[:, 3])))) < 0.01
    keep = np.r_[True, straight] & (np.arange(len(tr.poses)) < np.argmin(straight) + 1)
    tr.poses = tr.poses[keep]                                                       # only the first straight run
    obs = DS.simulate_observations(p, eng, tr, seed=4, per_image=130)
    d = float(np.linalg.norm(tr.cams[0, :3] - tr.cams[1, :3]))
    res, _ = DE.solve_observations(obs, tr.tags, tr.uids, tr.plan, _start(tr), DE.Scale('length', pair=(0, 1, d)))
    kinds = {f['kind'] for f in res.findings}
    assert 'turns' in kinds
    # x is not measured without turns: it is the plan's, with the plan's error, and the result says so
    sx = np.array([c.sigma_mm[0] for c in res.cameras])
    assert (sx >= 300).all(), sx
    assert any('x is the plan' in n for n in res.notes), res.notes
    ex = 1000 * np.abs(np.array([c.x for c in res.cameras]) - tr.cams[:, 0])
    assert (ex < sx).all(), (ex, sx)


def test_scale_specs():
    assert DE.parse_scale('auto') == ('auto', None)
    assert DE.parse_scale('length:F-R=1.900') == ('length', ('F', 'R', 1.9))
    assert DE.parse_scale('height:F=1.827') == ('height', ('F', 1.827))
    for bad in ('length:F=1', 'length:F-R=0', 'height:F', 'height:F=9', 'metres', 'length:-R=1'):
        with pytest.raises(ValueError):
            DE.parse_scale(bad)
    fr = DE.DriveFrames(tags=['F', 'R'], times=np.arange(3.0), images={}, sizes={})
    with pytest.raises(ValueError, match='measured length'):
        DE.scale_for('auto', fr, ['F', 'R'], DE.DriveSettings())
    with pytest.raises(ValueError, match='not a camera'):
        DE.scale_for('height:X=1.8', fr, ['F', 'R'], DE.DriveSettings())


def test_the_result_becomes_a_variant(drive):
    p, eng, tr, obs = drive
    res, _ = DE.solve_observations(obs, tr.tags, tr.uids, tr.plan, _start(tr), DS.gnss_fixes(tr), covariance=False)
    res.variant_uid = p.variant.uid
    v = DE.apply(p, res, 'as measured')
    assert v.name == 'as measured' and v.uid != p.variant.uid
    for c, f in zip(v.cameras, res.cameras):
        assert c.tag == f.tag and abs(c.x - f.x) < 1e-3 and abs(c.yaw - f.yaw) < 1e-2
    assert [c.x for c in p.variant.cameras] == [r[1] for r in RIG]                  # the plan is left as it was
    doc = res.to_dict()
    assert doc['schema'] == DE.SCHEMA and len(doc['cameras']) == 6 and len(doc['trajectory']) == len(tr.poses)


@pytest.mark.slow
def test_the_whole_pipeline_from_rendered_images():
    """Rendered images of the drive (textured road, parked cars, posts, building walls, the body in view): features,
    matches along each camera and between cameras, tracks, starting poses from the images alone, the solve."""
    p = _project()
    eng = Engine()
    tr = DS.make_truth(p, error_mm=30, error_deg=1.5, seed=3, step=1.5)
    frames = DS.render_drive(p, eng, tr, width=480)
    d = float(np.linalg.norm(tr.cams[0, :3] - tr.cams[1, :3]))
    st = DE.DriveSettings(scale=f'length:F-R={d:.5f}', split_check=False)
    res = DE.run(p, None, st, engine=eng, frames=frames)
    err = _errors(res, tr)
    assert np.abs(err[:, :3]).max() < 0.015, np.round(1000 * err[:, :3], 1)
    assert np.abs(err[:, 3:]).max() < 0.1, np.round(err[:, 3:], 3)
    assert res.points > 1000 and any('visual odometry' in n for n in res.notes)
    assert any('leans 0.3' in n for n in res.notes)                                  # the body's lean, as drawn
