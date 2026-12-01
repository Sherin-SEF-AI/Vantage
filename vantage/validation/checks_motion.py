"""Checks of the motion-and-shutter study (core.motion_blur): the image velocity of the ego motion, the MTF loss of
a smear, and the rolling-shutter skew.

Each reference is worked out here, apart from the code it checks: the motion field of a pinhole camera from its axes,
by hand (translation, and rotation about the vehicle's vertical axis); for the fisheye, finite differences of the
projection of a point as the vehicle really moves past it; a box blur's transfer function by quadrature of its
Fourier integral and the frequency where the product with the still MTF falls to the criterion by bisection; the
rolling-shutter skew by simulating which row is read when, with no linearisation.

What none of them shows: that a real sensor reads its rows at an even rate top to bottom, what the readout time of a
given module is (no datasheet in the library states one: it is an assumed setting), or that the exposure the study
is given is the one the camera chose.
"""
from __future__ import annotations

import math

import numpy as np

from .suite import Outcome, check, figure, rel_err, series

MODEL = 'motion'


def _pinhole(f_mm=4.0, pm=0.003, width=1920, height=1536):
    from ..core.lens import Intrinsics
    return Intrinsics(width=width, height=height, pixel_mm=pm, f_mm=f_mm, projection='rectilinear', kb=(0, 0, 0, 0),
                      cx=width / 2.0, cy=height / 2.0, max_theta=math.radians(89.0), focus_near=0.0,
                      focus_far=math.inf)


def _axes(yaw_deg, pitch_deg):
    """A camera's forward, right and down axes in the vehicle frame from its yaw (counter-clockwise from +x) and
    pitch (positive down), written out by hand: not the app's rotation helpers."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    a = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    r = np.array([math.sin(y), -math.cos(y), 0.0])
    return a, r, np.cross(a, r)


def _pinhole_flow(f_px, C, yaw_deg, pitch_deg, G, Gdot):
    """Image velocity (N, 2) px/s of points G (N, 3) moving at Gdot (N, 3) relative to a pinhole camera at C:
    u = f·Xc/Zc, v = f·Yc/Zc with Xc = r·(G − C), Yc = d·(G − C), Zc = a·(G − C), so

        u̇ = f·(Ẋc·Zc − Xc·Żc)/Zc²        v̇ = f·(Ẏc·Zc − Yc·Żc)/Zc²

    (the motion field of Longuet-Higgins and Prazdny, written for a moving point)."""
    a, r, d = _axes(yaw_deg, pitch_deg)
    X, Y, Z = (G - C) @ r, (G - C) @ d, (G - C) @ a
    Xd, Yd, Zd = Gdot @ r, Gdot @ d, Gdot @ a
    return np.stack([f_px * (Xd * Z - X * Zd) / Z ** 2, f_px * (Yd * Z - Y * Zd) / Z ** 2], 1)


def _scene(rng, n, C, yaw_deg, pitch_deg):
    """Points in front of the camera (within 60° of its axis, 1.5 to 60 m away), vehicle frame."""
    a, r, d = _axes(yaw_deg, pitch_deg)
    depth = rng.uniform(1.5, 60.0, n)
    tx = np.tan(np.radians(rng.uniform(-60.0, 60.0, n)))
    ty = np.tan(np.radians(rng.uniform(-35.0, 35.0, n)))
    return C + depth[:, None] * (a[None, :] + tx[:, None] * r[None, :] + ty[:, None] * d[None, :])


def _flow_err(got, ref):
    """Largest difference of two flow fields, relative to the largest speed in the reference."""
    return float(np.linalg.norm(got - ref, axis=1).max() / max(float(np.linalg.norm(ref, axis=1).max()), 1e-300))


# ============================================================================ translation
@check('motion.flow_translation', MODEL, 'Image velocity of a pinhole camera driving straight',
       'largest difference, relative to the fastest image speed of the case, between the study\'s image velocity of '
       'static points (core.motion_blur.image_flow over ego_point_velocity: the lens model\'s Jacobian through the '
       'app\'s camera frames) and the pinhole motion field worked out from the camera\'s axes, for cameras at any '
       'yaw, pitches −10° to 60°, heights 0.4 to 2.5 m and speeds 5 to 130 km/h; a forward camera\'s closed form '
       '(u̇ = −f·V·y·cos p/Zc², v̇ = f·V·(h − z)/Zc²) is checked too',
       'u̇ = f·(Ẋc·Zc − Xc·Żc)/Zc², v̇ = f·(Ẏc·Zc − Yc·Żc)/Zc² with the camera coordinates taken along axes written '
       'out by hand in the check (Longuet-Higgins and Prazdny 1980)', 1e-9, 'relative',
       refs=('longuet1980', 'hartley2004'))
def _flow_translation(ctx):
    from ..core import motion_blur as MB
    from ..core.analysis import camera_frames
    from ..core.project import Camera
    rng = ctx.rng('motion.flow_translation')
    it = _pinhole()
    f_px = it.f_mm / it.pixel_mm
    worst, rows = 0.0, []
    for k in range(40):
        yaw, pitch = float(rng.uniform(-180.0, 180.0)), float(rng.uniform(-10.0, 60.0))
        C = np.array([float(rng.uniform(-1.0, 4.0)), float(rng.uniform(-1.0, 1.0)), float(rng.uniform(0.4, 2.5))])
        V = float(rng.uniform(5.0, 130.0)) / 3.6
        cam = Camera(tag='T', x=C[0], y=C[1], z=C[2], yaw=yaw, pitch=pitch, roll=0.0)
        _, W2O = camera_frames(cam)
        G = _scene(rng, 80, C, yaw, pitch)
        vel = MB.ego_point_velocity(G, V, 0.0)
        got = MB.image_flow(it, W2O, C, G, vel)
        ref = _pinhole_flow(f_px, C, yaw, pitch, G, np.tile([-V, 0.0, 0.0], (len(G), 1)))
        e = _flow_err(got, ref)
        worst = max(worst, e)
        if k < 6:
            rows.append({'yaw_deg': round(yaw, 1), 'pitch_deg': round(pitch, 1), 'speed_m_s': round(V, 2),
                         'rel_err': e})
    # a forward camera at height h pitched down by p: the closed form with the pitch worked through
    h, p, V = 1.3, 12.0, 20.0
    C = np.array([0.0, 0.0, h])
    cam = Camera(tag='T', x=0.0, y=0.0, z=h, yaw=0.0, pitch=p, roll=0.0)
    _, W2O = camera_frames(cam)
    x = np.geomspace(3.0, 80.0, 40)
    for y in (0.0, 2.5):
        G = np.c_[x, np.full_like(x, y), np.zeros_like(x)]
        got = MB.image_flow(it, W2O, C, G, MB.ego_point_velocity(G, V))
        Zc = x * math.cos(math.radians(p)) + h * math.sin(math.radians(p))
        ref = np.stack([-f_px * V * y * math.cos(math.radians(p)) / Zc ** 2, f_px * V * h / Zc ** 2], 1)
        worst = max(worst, _flow_err(got, ref))
    fig = figure('A forward pinhole camera 1.3 m up at 72 km/h: image speed of the road ahead', 'distance ahead, m',
                 'px/s', [series('study, 2.5 m to the side', x, np.linalg.norm(got, axis=1)),
                          series('closed form', x, np.linalg.norm(ref, axis=1), 'points')], logy=True)
    return Outcome(worst, {'cases': rows, 'f_px': f_px}, fig,
                   note='Shows that the image velocity follows from the projection and the app\'s camera frames (a '
                        'swapped axis or a sign would show as an error of order one). Does not show the car drives '
                        'straight or that the road is flat.')


# ============================================================================ yaw
@check('motion.flow_yaw', MODEL, 'Image velocity while turning',
       'largest difference, relative to the fastest image speed of the case, between the study\'s image velocity '
       'under a yaw rate (points standing still in the world, the vehicle turning about the rear-axle centre) and '
       '(a) the rotational motion field u̇ = ω·(f + u²/f), v̇ = ω·u·v/f of a level pinhole camera on the turning '
       'axis, which does not depend on the depth, (b) the pinhole field from hand-written axes for cameras anywhere '
       'on the car, with the lever arm, and with the speed added',
       'the rotational field of Longuet-Higgins and Prazdny for a rotation about the image\'s vertical axis; and '
       'Ġ = −ω·ẑ × G − V·x̂ put through u̇ = f·(Ẋc·Zc − Xc·Żc)/Zc²', 1e-9, 'relative',
       refs=('longuet1980', 'iso8855'))
def _flow_yaw(ctx):
    from ..core import motion_blur as MB
    from ..core.analysis import camera_frames
    from ..core.project import Camera
    rng = ctx.rng('motion.flow_yaw')
    it = _pinhole()
    f_px = it.f_mm / it.pixel_mm
    worst, rows = 0.0, []
    # (a) on the axis, level: independent of where the point is along its ray
    w = math.radians(25.0)
    C = np.array([0.0, 0.0, 1.4])
    cam = Camera(tag='T', x=0.0, y=0.0, z=1.4, yaw=0.0, pitch=0.0, roll=0.0)
    _, W2O = camera_frames(cam)
    G = _scene(rng, 200, C, 0.0, 0.0)
    got = MB.image_flow(it, W2O, C, G, MB.ego_point_velocity(G, 0.0, w))
    u, v, _, _ = it.project_dirs((G - C) @ W2O.T)
    u, v = u - it.cx, v - it.cy
    ref = np.stack([w * (f_px + u * u / f_px), w * u * v / f_px], 1)
    on_axis = _flow_err(got, ref)
    worst = max(worst, on_axis)
    far = MB.image_flow(it, W2O, C, C + 7.0 * (G - C), MB.ego_point_velocity(C + 7.0 * (G - C), 0.0, w))
    depth_free = _flow_err(far, got)
    worst = max(worst, depth_free)
    # (b) anywhere on the car, any yaw and pitch, with and without speed
    for k in range(40):
        yaw, pitch = float(rng.uniform(-180.0, 180.0)), float(rng.uniform(-10.0, 60.0))
        C = np.array([float(rng.uniform(-1.0, 4.0)), float(rng.uniform(-1.0, 1.0)), float(rng.uniform(0.4, 2.5))])
        w = math.radians(float(rng.uniform(-40.0, 40.0)))
        V = 0.0 if k % 2 else float(rng.uniform(5.0, 80.0)) / 3.6
        cam = Camera(tag='T', x=C[0], y=C[1], z=C[2], yaw=yaw, pitch=pitch, roll=0.0)
        _, W2O = camera_frames(cam)
        G = _scene(rng, 80, C, yaw, pitch)
        got = MB.image_flow(it, W2O, C, G, MB.ego_point_velocity(G, V, w))
        Gdot = np.stack([-V + w * G[:, 1], -w * G[:, 0], np.zeros(len(G))], 1)       # −V·x̂ − ω·ẑ × G
        e = _flow_err(got, _pinhole_flow(f_px, C, yaw, pitch, G, Gdot))
        worst = max(worst, e)
        if k < 6:
            rows.append({'yaw_deg': round(yaw, 1), 'pitch_deg': round(pitch, 1),
                         'yaw_rate_deg_s': round(math.degrees(w), 1), 'speed_m_s': round(V, 2), 'rel_err': e})
    uu = np.linspace(-900.0, 900.0, 37)
    fig = figure('A level pinhole camera on the turning axis at 25°/s: image speed along the middle row',
                 'pixels from the image centre', 'px/s',
                 [series('ω·(f + u²/f)', uu, math.radians(25.0) * (f_px + uu * uu / f_px))])
    return Outcome(worst, {'on_axis': on_axis, 'depth_independence': depth_free, 'cases': rows}, fig,
                   note='Shows the turning part of the motion field, its sign (turning left moves the image to the '
                        'right) and the lever arm of a camera away from the rear axle. Does not show the car turns '
                        'about its rear axle: with side slip the centre moves.')


# ============================================================================ a fisheye, by finite differences
def _moved(G, V, w, t):
    """Static world points G (N, 3), given in the vehicle frame at t = 0, in the vehicle frame at time t: the vehicle
    has driven V·t along its +x and turned by ω·t about its origin (to first order in t the origin moves V·t·x̂)."""
    c, s = math.cos(w * t), math.sin(w * t)
    q = G - np.array([V * t, 0.0, 0.0])
    return np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1], q[:, 2]], 1)      # Rz(−ωt)·q


@check('motion.flow_fisheye', MODEL, 'Image velocity through the fisheye lenses, by finite differences',
       'largest difference, relative to the fastest image speed of the camera, between the study\'s image velocity '
       'and the central difference of the pixel positions of ground and raised points as the vehicle drives and '
       'turns past them (10 µs either side), for every camera of the sample project (Kannala-Brandt fisheyes, pitched '
       '40° to 50°), with the vibration term compared the same way for a rotation of the camera about its own axes',
       'the projection of the same points from the vehicle\'s two neighbouring poses (the vehicle moved by hand: a '
       'shift along x and a rotation about z), differenced; no Jacobian', 1e-6, 'relative', refs=('kannala2006',))
def _flow_fisheye(ctx):
    from ..core import motion_blur as MB
    from ..core.analysis import camera_frames
    from ..core.lens import resolve
    rng = ctx.rng('motion.flow_fisheye')
    p = ctx.sample()
    V, w, dt = 50.0 / 3.6, math.radians(20.0), 1e-5
    worst, rows = 0.0, {}
    for cam in p.variant.cameras:
        it = resolve(p.module_for(cam), p.lens_for(cam))
        _, W2O = camera_frames(cam)
        C = cam.pos()
        # points on the ground and up to 1.5 m, 0.5 to 8 m around the camera, kept where the lens images them
        r, a = rng.uniform(0.5, 8.0, 600), rng.uniform(-math.pi, math.pi, 600)
        G = np.c_[C[0] + r * np.cos(a), C[1] + r * np.sin(a), rng.uniform(0.0, 1.5, 600)]
        _, _, th, ok = it.project_dirs((G - C) @ W2O.T)
        G = G[ok & (th < it.max_theta - 0.05)]
        got = MB.image_flow(it, W2O, C, G, MB.ego_point_velocity(G, V, w))
        ua, va, _, _ = it.project_dirs((_moved(G, V, w, dt) - C) @ W2O.T)
        ub, vb, _, _ = it.project_dirs((_moved(G, V, w, -dt) - C) @ W2O.T)
        ref = np.stack([ua - ub, va - vb], 1) / (2 * dt)
        e = _flow_err(got, ref)
        # vibration: the camera turned by ±ε about its optical x, then y axis; RMS of the two image speeds, /√2 each
        eps = 1e-6
        X = (G - C) @ W2O.T
        sq = np.zeros(len(G))
        for axis in (0, 1):
            k = np.zeros(3)
            k[axis] = 1.0
            # a camera turned by +ε about k sees the points turned by −ε: X' = X − ε·k × X
            ua, va, _, _ = it.project_dirs(X - eps * np.cross(k, X))
            ub, vb, _, _ = it.project_dirs(X + eps * np.cross(k, X))
            sq += ((ua - ub) ** 2 + (va - vb) ** 2) / (2 * eps) ** 2
        ev = float(rel_err(MB.vibration_flow(it, W2O, C, G), np.sqrt(sq / 2.0)).max())
        rows[cam.tag] = {'points': int(len(G)), 'flow_rel_err': e, 'vibration_rel_err': ev,
                         'fastest_px_s': float(np.linalg.norm(ref, axis=1).max())}
        worst = max(worst, e, ev)
    return Outcome(worst, {'cameras': rows, 'speed_km_h': 50.0, 'yaw_rate_deg_s': 20.0}, None,
                   note='Shows the motion field is the exact one for the fisheye model too, lever arm and pitch '
                        'included. Does not show that a real lens follows its model at the edge of its field.')


# ============================================================================ the MTF loss of a smear
def _box_ft(x, n=20001):
    """|∫ cos(2π·x·t) dt| over t in [−½, ½]: the modulus of the Fourier transform of a box of unit width at x cycles
    per width, by the trapezoid rule."""
    t = np.linspace(-0.5, 0.5, n)
    y = np.cos(2 * math.pi * x * t)
    return abs(float(np.sum((y[1:] + y[:-1]) * np.diff(t)) / 2.0))


def _bisect(fn, lo, hi, level, iters=60):
    """The ν in [lo, hi] where the falling fn crosses level."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fn(mid) > level else (lo, mid)
    return 0.5 * (lo + hi)


@check('motion.blur_mtf', MODEL, 'MTF loss of a motion blur',
       'largest relative difference between the share of the still MTF-limited density the study leaves after a '
       'smear (core.motion_blur.MotionFactor: its table of the frequency where the system MTF with '
       'core.resolution\'s motion term falls to MTF50, interpolated) and a direct solve, for smears of 0.1 to 150 '
       'pixels at distances of 0.5 to 10 m with the sample camera\'s optics; the smear-only limit (MTF50 at 0.6034/s '
       'cycles per pixel for a smear of s pixels) and the inverse (the largest smear for a share) are checked too',
       'the still system MTF times the Fourier integral of a box as long as the smear, by quadrature, and the '
       'frequency where the product falls to 0.5 by bisection inside the box\'s first lobe (Boreman: the transfer '
       'function of linear motion is a sinc)', 5e-3, 'relative', refs=('boreman2001',))
def _blur_mtf(ctx):
    from ..core import motion_blur as MB
    from ..core import resolution as RS
    p = ctx.sample()
    cam = p.variant.cameras[0]
    op = RS.optics_of(p.module_for(cam), p.lens_for(cam), RS.ResolutionSettings())
    fac = MB.MotionFactor(op, 0.5, 0.05, 30.0)
    nyq, pm = op.nyquist, op.pixel_mm
    worst, rows = 0.0, []
    xs, got_fig, ref_fig = [], [], []
    for d in (0.5, 2.0, 10.0):
        nu0 = _bisect(lambda v: float(op.mtf(v, d)), 0.0, op.cutoff, 0.5)
        for s in (0.1, 0.4, 0.8, 1.3, 2.2, 4.5, 11.0, 37.0, 150.0):
            top = min(op.cutoff, 1.0 / (s * pm))                         # the box's first zero: one cycle per smear
            nu = _bisect(lambda v: float(op.mtf(v, d)) * _box_ft(v * s * pm), 0.0, top, 0.5)
            ref = min(1.0, nu / nyq) / min(1.0, nu0 / nyq)
            got = float(fac.ratio(np.array([s]), np.array([d]))[0])
            back = float(fac.smear_for(np.array([got]), np.array([d]))[0])
            e = max(abs(got - ref) / ref, abs(back - s) / s if got < 0.999 else 0.0)
            worst = max(worst, e)
            rows.append({'distance_m': d, 'smear_px': s, 'share': got, 'reference': ref, 'rel_err': e})
            if d == 2.0:
                xs.append(s)
                got_fig.append(got)
                ref_fig.append(ref)
    # the smear alone: the root of the box transform, and the table's far end against it
    x50 = _bisect(_box_ft, 0.0, 1.0, 0.5)
    tail = abs(MB.box_mtf50_px() - x50) / x50
    s, d = 400.0, 2.0                       # so long a smear that every other term is 1 where the product crosses
    still = float(RS.factor_of(op.frequency_at(0.5, d if op.focus_m is not None else None), nyq))
    nu_px = float(fac.ratio(np.array([s]), np.array([d]))[0]) * still * 0.5       # cycles per pixel (Nyquist is ½)
    tail = max(tail, abs(nu_px - x50 / s) / (x50 / s))
    worst = max(worst, tail)
    fig = figure('Share of the still density a smear leaves (the sample camera, 2 m away)', 'smear, pixels', 'share',
                 [series('study (table)', xs, got_fig), series('quadrature and bisection', xs, ref_fig, 'points')],
                 logy=True)
    return Outcome(worst, {'cases': rows[:12], 'box_mtf50_cycles': x50, 'smear_only_rel_err': tail}, fig,
                   note='Shows the loss is that of a straight, even smear and that the table and its inverse hold '
                        'it to half a per cent. Does not show a real exposure smears evenly (a turn or a vibration '
                        'faster than the exposure does not) or anything about the lens.')


# ============================================================================ rolling shutter
def _simulate_rows(it, W2O, C, E, V, w, tau, ref_row, iters=80):
    """Where a rolling shutter images static points E (N, 3): each point is seen in the row that is being read when
    its image is in that row. Solved by fixed-point iteration of t = (v(E(t)) − ref_row)·τ with the vehicle moved by
    hand (_moved). Returns (u, v, t) per point."""
    t = np.zeros(len(E))
    for _ in range(iters):
        q = np.stack([_moved(E[k:k + 1], V, w, float(t[k]))[0] for k in range(len(E))])
        u, v, _, _ = it.project_dirs((q - C) @ W2O.T)
        t = (v - ref_row) * tau
    return u, v, t


@check('motion.rolling_skew', MODEL, 'Rolling-shutter skew of an upright object',
       'largest relative difference between the study\'s shear of an upright pole (core.motion_blur.rolling_skew) '
       'and a direct simulation for fronto-parallel targets: a level pinhole camera looking sideways past poles 2 '
       'to 30 m away at 10 to 120 km/h, readouts of 5 to 33 ms; the closed form f²·V·H·τ/Z² and the time between '
       'the two ends are checked too. Oblique, pitched and turning cases (where the image also moves along the '
       'rows) must agree within 5 %',
       'a simulation of the row times: each end of the pole is imaged in the row that is being read when its image '
       'crosses that row (a fixed point, iterated), the vehicle moved by hand; the shear is the head\'s displacement '
       'against the foot\'s, across the pole\'s image, measured against a global shutter that takes the frame when '
       'the pole\'s middle is read', 1e-6, 'relative', refs=('liang2008',))
def _rolling_skew(ctx):
    from ..core import motion_blur as MB
    from ..core.analysis import camera_frames
    from ..core.project import Camera
    rng = ctx.rng('motion.rolling_skew')
    it = _pinhole()
    f_px = it.f_mm / it.pixel_mm
    ref_row = MB.row_reference(it.height, 'middle')
    worst, rows = 0.0, []

    def case(C, yaw, pitch, foot, H, V, w, T):
        cam = Camera(tag='T', x=C[0], y=C[1], z=C[2], yaw=yaw, pitch=pitch, roll=0.0)
        _, W2O = camera_frames(cam)
        head = foot + np.array([0.0, 0.0, H])
        E = np.stack([foot, head])
        mid = 0.5 * (foot + head)
        got = MB.rolling_skew(it, W2O, C, foot[None], head[None], MB.ego_point_velocity(mid[None], V, w), T)
        tau = MB.line_time_s(T, it.height)
        u, v, t = _simulate_rows(it, W2O, C, E, V, w, tau, ref_row)
        # against a global shutter that takes the whole frame when the pole's middle is read
        u0, v0, _, _ = it.project_dirs((_moved(E, V, w, float(t.mean())) - C) @ W2O.T)
        axis = np.array([u0[1] - u0[0], v0[1] - v0[0]])
        axis /= np.linalg.norm(axis)
        disp = np.array([(u[1] - u0[1]) - (u[0] - u0[0]), (v[1] - v0[1]) - (v[0] - v0[0])])
        shear = float(np.linalg.norm(disp - (disp @ axis) * axis))
        return float(got['skew_px'][0]), shear, float(got['dt_s'][0]), float(t[1] - t[0])

    xs, got_fig, ref_fig = [], [], []
    for k in range(30):
        Z, H = float(rng.uniform(2.0, 30.0)), float(rng.uniform(0.8, 2.0))
        V, T = float(rng.uniform(10.0, 120.0)) / 3.6, float(rng.uniform(5.0, 33.0)) / 1000.0
        C = np.array([float(rng.uniform(0.0, 3.0)), 0.5, 1.0])
        foot = np.array([C[0] + float(rng.uniform(-0.3, 0.3)) * Z, C[1] + Z, 0.2])     # the camera looks along +y
        got, sim, dt, dt_sim = case(C, 90.0, 0.0, foot, H, V, 0.0, T)
        closed = f_px ** 2 * V * H * MB.line_time_s(T, it.height) / Z ** 2
        e = max(abs(got - sim) / sim, abs(got - closed) / closed, abs(abs(dt) - abs(dt_sim)) / abs(dt_sim))
        worst = max(worst, e)
        if k < 6:
            rows.append({'range_m': round(Z, 2), 'height_m': round(H, 2), 'speed_m_s': round(V, 2),
                         'readout_ms': round(T * 1000, 1), 'skew_px': got, 'simulated_px': sim, 'rel_err': e})
        xs.append(Z)
        got_fig.append(got)
        ref_fig.append(sim)
    # oblique, pitched, turning: the linear model against the simulation
    general = 0.0
    for k in range(30):
        yaw, pitch = float(rng.uniform(20.0, 160.0)), float(rng.uniform(0.0, 25.0))
        C = np.array([1.5, 0.5, float(rng.uniform(1.0, 1.8))])
        a, _, _ = _axes(yaw, 0.0)
        Z = float(rng.uniform(4.0, 30.0))
        foot = C + Z * a + np.array([0.0, 0.0, -C[2]])
        got, sim, _, _ = case(C, yaw, pitch, foot, 1.7, float(rng.uniform(10.0, 80.0)) / 3.6,
                              math.radians(float(rng.uniform(-15.0, 15.0))), 0.02)
        if sim > 0.5:                                    # a pole the motion barely shears has no relative error
            general = max(general, abs(got - sim) / sim)
    order = np.argsort(xs)
    fig = figure('Skew of an upright pole seen sideways', 'distance, m', 'px',
                 [series('study', np.array(xs)[order], np.array(got_fig)[order]),
                  series('row-time simulation', np.array(xs)[order], np.array(ref_fig)[order], 'points')], logy=True)
    return Outcome(worst, {'cases': rows, 'oblique_pitched_turning_rel_err': general}, fig, ok=general <= 0.05,
                   note='Shows the skew is the image velocity across the object times the time between the rows of '
                        'its ends, exactly for a fronto-parallel target and within a few per cent when the image '
                        'also moves along the rows. Does not show a module\'s readout time (assumed in the library) '
                        'or that it reads top to bottom.')
