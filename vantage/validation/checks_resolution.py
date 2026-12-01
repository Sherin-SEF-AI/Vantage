"""Checks of the effective-resolution study (core.resolution) and of the lens model's Jacobian and distortion terms
(core.lens) that it stands on.

Each reference is worked out here, apart from the code it checks: the ground and wall densities of a pinhole camera
from a closed form derived below; the Jacobian from finite differences of the projection; the facing density from
the analysis's own r(θ) formula; the diffraction MTF from the overlap of two discs by quadrature; the pixel and
defocus MTFs from the Fourier and Hankel integrals of a box and a disc by quadrature; the distortion inverse from
OpenCV.

What none of them shows: that a real lens is as sharp as the diffraction limit (it is not: the study says so), or
that a real unit is focused where the model assumes.
"""
from __future__ import annotations

import math

import numpy as np

from .checks_optics import _cone_dirs, _library
from .suite import Outcome, check, figure, rel_err, series

MODEL = 'resolution'


def undistort_points_iter(cv2, pts, K, D, criteria):
    """OpenCV's iterated undistortion: cv2.undistortPointsIter in OpenCV 4, folded into cv2.undistortPoints (its
    criteria argument) in OpenCV 5."""
    f = getattr(cv2, 'undistortPointsIter', None)
    if f is not None:
        return f(pts, K, D, None, None, criteria)
    return cv2.undistortPoints(pts, K, D, R=None, P=None, criteria=criteria)


# ============================================================================ the pinhole camera over flat ground

def _pinhole_ground(f_px, h, pitch_deg, x, y, z=0.0):
    """∂(u, v)/∂(x, y, z) of a pinhole camera at (0, 0, h) looking along +x, pitched down by p, at the world point
    (x, y, z); u to the image's right, v down. Derived from the camera's axes, not from the app's frames:

        forward a = (cos p, 0, −sin p)      down d = (−sin p, 0, −cos p)      right r = (0, −1, 0)
        Zc = a·(G − C) = x cos p − (z − h) sin p      Yc = d·(G − C) = −x sin p − (z − h) cos p      Xc = −y
        u = f Xc/Zc,  v = f Yc/Zc

    so, on the ground (z = 0: Zc = x cos p + h sin p, Yc = h cos p − x sin p),

        ∂u/∂x = f y cos p / Zc²      ∂u/∂y = −f/Zc        ∂u/∂z = −f y sin p / Zc²
        ∂v/∂x = −f (sin p·Zc + cos p·Yc)/Zc² = −f (h − z)/Zc²        ∂v/∂y = 0
        ∂v/∂z = f (−cos p·Zc + sin p·Yc)/Zc² = −f x / Zc²

    The pitch drops out of ∂v/∂x: straight ahead, a metre of road covers f·h/Zc² pixel rows, whatever the tilt."""
    p = math.radians(pitch_deg)
    Zc = x * math.cos(p) - (z - h) * math.sin(p)
    J = np.zeros(np.shape(x) + (2, 3))
    J[..., 0, 0] = f_px * y * math.cos(p) / Zc ** 2
    J[..., 0, 1] = -f_px / Zc
    J[..., 0, 2] = -f_px * y * math.sin(p) / Zc ** 2
    J[..., 1, 0] = -f_px * (h - z) / Zc ** 2
    J[..., 1, 2] = -f_px * x / Zc ** 2
    return J


@check('resolution.ground_foreshortening', MODEL, 'Pixel density along and across the ground, and on a wall',
       'largest relative difference between the study\'s densities on the ground along and across the viewing '
       'direction and on a vertical surface (core.resolution.surface_density: the lens model\'s Jacobian through the '
       'app\'s camera frames) and a closed form for a pinhole camera at height h pitched down by p, over heights 0.4 '
       'to 2.5 m, pitches −5° to 60° and ground points 1 to 60 m ahead and up to 40° to the side',
       'the derivative of u = f·Xc/Zc, v = f·Yc/Zc for a camera at (0, 0, h) with forward axis (cos p, 0, −sin p), '
       'worked out by hand in the check (straight ahead: f·h/Zc² along the ground, f/Zc across it)',
       1e-9, 'relative', refs=('hartley2004',))
def _ground_foreshortening(ctx):
    from ..core import resolution as RS
    from ..core.analysis import camera_frames
    from ..core.lens import Intrinsics
    from ..core.project import Camera
    rng = ctx.rng('resolution.ground_foreshortening')
    f_mm, pm = 4.0, 0.003
    it = Intrinsics(width=1920, height=1536, pixel_mm=pm, f_mm=f_mm, projection='rectilinear', kb=(0, 0, 0, 0),
                    cx=960.0, cy=768.0, max_theta=math.radians(89.0), focus_near=0.0, focus_far=math.inf)
    f_px = f_mm / pm
    worst, rows = 0.0, []
    xs_fig, along_fig, across_fig, ref_fig = [], [], [], []
    for k in range(40):
        h, p = float(rng.uniform(0.4, 2.5)), float(rng.uniform(-5.0, 60.0))
        cam = Camera(tag='T', x=0.0, y=0.0, z=h, yaw=0.0, pitch=p, roll=0.0)
        _, W2O = camera_frames(cam)
        n = 60
        x = rng.uniform(1.0, 60.0, n)
        y = x * np.tan(np.radians(rng.uniform(-40.0, 40.0, n)))
        t = float(rng.uniform(0.0, 2.0))                               # the height on the wall
        P = np.c_[x, y, np.zeros(n)]
        # keep the points the pinhole images at all (in front of it, inside 80° of the axis)
        Zc = x * math.cos(math.radians(p)) + h * math.sin(math.radians(p))
        keep = Zc > 0.2 * np.linalg.norm(P - cam.pos(), axis=1)
        P, x, y = P[keep], x[keep], y[keep]
        if not len(P):
            continue
        t_al, t_ac = RS.ground_tangents(cam.pos(), P)
        al, ac, ar = RS.surface_density(it, W2O, cam.pos(), P, t_al, t_ac)
        J = _pinhole_ground(f_px, h, p, x, y)
        ref_al = np.linalg.norm(np.einsum('nij,nj->ni', J, t_al), axis=1) / 100
        ref_ac = np.linalg.norm(np.einsum('nij,nj->ni', J, t_ac), axis=1) / 100
        a, b = np.einsum('nij,nj->ni', J, t_al), np.einsum('nij,nj->ni', J, t_ac)
        ref_ar = np.sqrt(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])) / 100
        up = np.array([0.0, 0.0, 1.0])
        Pv = P + up * t
        _, vz, _ = RS.surface_density(it, W2O, cam.pos(), Pv, t_ac, up)
        Jv = _pinhole_ground(f_px, h, p, x, y, t)
        ref_vz = np.linalg.norm(Jv[..., 2], axis=1) / 100
        e = max(float(rel_err(al, ref_al).max()), float(rel_err(ac, ref_ac).max()),
                float(rel_err(ar, ref_ar).max()), float(rel_err(vz, ref_vz).max()))
        worst = max(worst, e)
        if k < 6:
            rows.append({'h_m': round(h, 3), 'pitch_deg': round(p, 2), 'points': int(len(P)), 'rel_err': e})
    # the figure: straight ahead of a level camera at 1.2 m, the two closed forms the docs quote
    h = 1.2
    cam = Camera(tag='T', x=0.0, y=0.0, z=h, yaw=0.0, pitch=0.0, roll=0.0)
    _, W2O = camera_frames(cam)
    x = np.geomspace(1.5, 60.0, 30)
    P = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    t_al, t_ac = RS.ground_tangents(cam.pos(), P)
    al, ac, _ = RS.surface_density(it, W2O, cam.pos(), P, t_al, t_ac)
    worst = max(worst, float(rel_err(al, f_px * h / x ** 2 / 100).max()), float(rel_err(ac, f_px / x / 100).max()))
    # the study's own closed form is the same thing (it is what the docs quote)
    q_al, q_ac = RS.pinhole_ground_density(f_px, h, 0.0, x)
    worst = max(worst, float(rel_err(q_al, f_px * h / x ** 2 / 100).max()), float(rel_err(q_ac, f_px / x / 100).max()))
    fig = figure('A level pinhole camera 1.2 m up: pixel density on the ground straight ahead', 'distance ahead, m',
                 'px/cm', [series('along the ground (study)', x, al), series('f·h/x² (closed form)', x,
                                                                             f_px * h / x ** 2 / 100, 'points'),
                           series('across the ground (study)', x, ac),
                           series('f/x (closed form)', x, f_px / x / 100, 'points')], logy=True)
    return Outcome(worst, {'cases': rows, 'f_px': f_px}, fig,
                   note='Shows that the slant figures follow from the projection and the app\'s camera frames (a '
                        'swapped axis or a sign would show as an error of order one). Does not show that the ground '
                        'is flat, or anything about a real lens.')


# ============================================================================ the Jacobian of every lens model
def _fd_jacobian(it, P, h=1e-6):
    """Central differences of project_dirs at points P (N, 3), step h metres."""
    J = np.zeros(P.shape[:-1] + (2, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        ua, va, _, _ = it.project_dirs(P + e)
        ub, vb, _, _ = it.project_dirs(P - e)
        J[..., 0, k], J[..., 1, k] = (ua - ub) / (2 * h), (va - vb) / (2 * h)
    return J


def _jacobian_cases():
    from ..core.lens import Lens, Module, resolve
    m = Module(id='m', width_px=1920, height_px=1536, pixel_um=3.0)
    cases = []
    for proj, f, reach in (('rectilinear', 4.0, 60.0), ('equidistant', 1.6, 88.0), ('equisolid', 1.7, 88.0),
                           ('stereographic', 1.3, 88.0), ('orthographic', 2.4, 60.0)):
        ln = Lens(id=proj, focal_mm=f, projection=proj, pp_offset_px=(7.3, -4.1), aspect=1.003,
                  max_half_deg=reach + 1.0)
        cases.append((proj, resolve(m, ln), reach))
    for ln, mm in _library():
        if ln.projection == 'kannala_brandt' and len(cases) < 11:
            it = resolve(mm, ln)
            cases.append((f'library {ln.id}', it, min(math.degrees(it.max_theta) - 1.0, 85.0)))
    # a rectilinear lens with radial and tangential terms (the strength of KITTI's calibrated lenses)
    ln = Lens(id='radtan', focal_mm=4.4, projection='rectilinear', pp_offset_px=(-6.0, 9.0), aspect=0.997,
              radtan=(-0.37, 0.20, 0.0022, 0.0014, -0.07))
    it = resolve(Module(id='k', width_px=1392, height_px=512, pixel_um=4.65), ln)
    cases.append(('rectilinear with k1 k2 p1 p2 k3', it, math.degrees(it.max_theta) - 1.0))
    return cases


@check('resolution.jacobian', MODEL, 'The projection\'s Jacobian against finite differences',
       'largest relative difference (largest element difference over the largest element) between '
       'Intrinsics.jacobian, the analytic ∂(u, v)/∂(X, Y, Z), and central finite differences of '
       'Intrinsics.project_dirs, at 600 points per lens model from the axis to the edge of its field, 0.5 to 30 m '
       'away: the five base projections, built-in Kannala–Brandt lenses and a rectilinear lens with radial and '
       'tangential terms',
       'central finite differences of the projection (step 1 µm)', 1e-6, 'relative',
       refs=('kannala2006', 'brown1971'))
def _jacobian(ctx):
    rng = ctx.rng('resolution.jacobian')
    worst, rows = 0.0, {}
    for name, it, reach in _jacobian_cases():
        d = _cone_dirs(rng, 600, reach)
        P = d * rng.uniform(0.5, 30.0, (len(d), 1))
        P = np.vstack([P, [[0.0, 0.0, 2.0]]])                          # and the axis itself
        J, F = it.jacobian(P), _fd_jacobian(it, P)
        e = np.abs(J - F).max(axis=(1, 2)) / np.abs(F).max(axis=(1, 2))
        rows[name] = float(e.max())
        worst = max(worst, rows[name])
    return Outcome(worst, {'per_lens': rows},
                   note='Shows the analytic derivative is the derivative of the projection the app uses, for every '
                        'model. Does not show the projection matches a real lens: the lens checks do that.')


@check('resolution.facing_density', MODEL, 'The Jacobian on a facing target against the analysis\'s density',
       'largest relative difference between the density the Jacobian gives on a small surface square to the line of '
       'sight (the square root of the pixels per cm², core.resolution.surface_density) and the pixel density the '
       'coverage analysis reports (Intrinsics.density_px_per_cm: √(r\'(θ)·r(θ)/sin θ)/range), per lens model from '
       'the axis to the edge of its field',
       'the analysis\'s own density formula, itself checked against a projected square (lens.density)', 1e-9,
       'relative', refs=('kannala2006',))
def _facing_density(ctx):
    from ..core import resolution as RS
    rng = ctx.rng('resolution.facing_density')
    worst, rows = 0.0, {}
    for name, it, reach in _jacobian_cases():
        if any(it.radtan[2:4]):
            # the headline density leaves the tangential terms out (under 2 % for a real lens): radial terms only
            from dataclasses import replace
            it = replace(it, radtan=(it.radtan[0], it.radtan[1], 0.0, 0.0, it.radtan[4]))
        d = _cone_dirs(rng, 400, reach, 0.5)
        R = rng.uniform(0.5, 30.0, len(d))
        t1 = np.cross(d, [0.0, 0.0, 1.0])
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(d, t1)
        _, _, area = RS.surface_density(it, np.eye(3), np.zeros(3), d * R[:, None], t1, t2)
        th = np.arccos(np.clip(d[:, 2], -1, 1))
        e = rel_err(area, it.density_px_per_cm(th, R))
        rows[name] = float(e.max())
        worst = max(worst, rows[name])
    return Outcome(worst, {'per_lens': rows},
                   note='Ties the study\'s figures to the one the app already reports: on a target facing the camera '
                        'they are the same number.')


# ============================================================================ the MTF terms
def _disc_overlap(s, n=200001):
    """The overlap area of two unit discs whose centres are 2s apart, over a disc's area: 4·∫ₛ¹ √(1 − x²) dx / π, by
    the trapezium rule. It is the autocorrelation of a circular pupil: the diffraction-limited MTF."""
    if s >= 1.0:
        return 0.0
    x = np.linspace(s, 1.0, n)
    y = np.sqrt(np.maximum(1.0 - x * x, 0.0))
    return float(4.0 * np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0 / math.pi)


@check('resolution.mtf_diffraction', MODEL, 'Diffraction MTF of a circular aperture',
       'largest absolute difference between core.resolution.mtf_diffraction and the autocorrelation of a circular '
       'pupil, at 60 spatial frequencies from zero to past the cut-off 1/(λN), for f/1.0 to f/8 and 0.45 µm to 10 µm; '
       'the cut-off frequency itself and the value at half the cut-off (0.3910) are checked too',
       'the overlap area of two discs by numerical quadrature (the incoherent transfer function is the pupil\'s '
       'autocorrelation: Goodman)', 1e-6, 'absolute', refs=('goodman2005',))
def _mtf_diffraction(ctx):
    from ..core import resolution as RS
    worst, rows = 0.0, {}
    fig = []
    for N, wl_um in ((1.0, 10.0), (1.6, 0.55), (2.0, 0.55), (2.8, 0.85), (8.0, 0.45)):
        wl = wl_um * 1e-3
        cut = 1.0 / (wl * N)
        nu = np.linspace(0.0, 1.1 * cut, 60)
        got = RS.mtf_diffraction(nu, wl, N)
        ref = np.array([_disc_overlap(v / cut) for v in nu])
        e = float(np.abs(got - ref).max())
        e = max(e, abs(float(RS.mtf_diffraction(0.5 * cut, wl, N)) - 0.39100221895577053))
        e = max(e, float(RS.mtf_diffraction(cut, wl, N)), float(RS.mtf_diffraction(1.5 * cut, wl, N)))
        rows[f'f/{N:g}, {wl_um:g} µm'] = {'cutoff_cy_mm': round(cut, 2), 'abs_err': e}
        worst = max(worst, e)
        if N == 2.0:
            fig = [series('mtf_diffraction, f/2, 0.55 µm', nu, got), series('disc overlap (quadrature)', nu, ref,
                                                                           'points')]
    return Outcome(worst, {'cases': rows}, figure('Diffraction MTF of a circular aperture', 'cycles/mm', 'MTF', fig),
                   note='Shows the formula is the diffraction limit of an unobstructed circular aperture. A real '
                        'lens is below it (aberrations), which the study does not model.')


def _box_ft(nu, w, n=20001):
    """|∫ cos(2πνx) dx| over a box w wide, divided by w: the modulus of a box's Fourier transform, by quadrature."""
    x = np.linspace(-w / 2, w / 2, n)
    y = np.cos(2 * math.pi * nu * x)
    return abs(float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)) / w


def _disc_ft(nu, b, n=20001):
    """|2π∫₀ᴿ J0(2πνr) r dr| / (πR²): the modulus of a uniform disc's Fourier (Hankel) transform, by quadrature."""
    from scipy.special import j0
    R = b / 2
    r = np.linspace(0.0, R, n)
    y = j0(2 * math.pi * nu * r) * r
    return abs(float(2 * math.pi * np.sum((y[1:] + y[:-1]) * np.diff(r)) / 2.0)) / (math.pi * R * R)


@check('resolution.mtf_pixel', MODEL, 'Pixel-aperture, motion and defocus MTF',
       'largest absolute difference between core.resolution.mtf_pixel (and mtf_motion) and the Fourier transform of '
       'a box of the pixel\'s width, and between mtf_defocus and the Fourier transform of a uniform disc of the blur '
       'circle\'s diameter, at 80 frequencies to three cycles per pixel, for pixels of 1.1 to 12 µm and blur circles '
       'of 1 to 20 µm; the first zero of the pixel term (one cycle per aperture width) and its value at Nyquist '
       '(2/π) are checked too',
       'the Fourier integral of a box and the Hankel integral of a disc by numerical quadrature (the sinc and '
       '2·J1(x)/x forms: Boreman)', 1e-6, 'absolute', refs=('boreman2001', 'goodman2005'))
def _mtf_pixel(ctx):
    from ..core import resolution as RS
    worst, rows = 0.0, {}
    fig = []
    for w_um in (1.1, 2.1, 3.0, 4.65, 12.0):
        w = w_um * 1e-3
        nu = np.linspace(0.0, 3.0 / w, 80)
        got = RS.mtf_pixel(nu, w)
        ref = np.array([_box_ft(v, w) for v in nu])
        e = max(float(np.abs(got - ref).max()), float(np.abs(RS.mtf_motion(nu, w) - ref).max()),
                float(RS.mtf_pixel(1.0 / w, w)), abs(float(RS.mtf_pixel(0.5 / w, w)) - 2.0 / math.pi))
        rows[f'pixel {w_um:g} µm'] = e
        worst = max(worst, e)
        if w_um == 3.0:
            fig = [series('mtf_pixel, 3 µm', nu, got), series('box transform (quadrature)', nu, ref, 'points')]
    for b_um in (1.0, 3.6, 5.0, 20.0):
        b = b_um * 1e-3
        nu = np.linspace(0.0, 3.0 / b, 80)
        got = RS.mtf_defocus(nu, b)
        ref = np.array([_disc_ft(v, b) for v in nu])
        e = float(np.abs(got - ref).max())
        rows[f'blur circle {b_um:g} µm'] = e
        worst = max(worst, e)
    # the blur circle itself: a thin lens focused at s images a point at d as a disc (f²/N)·|d − s|/(d·(s − f)),
    # checked against the similar triangles of the thin-lens equation worked through 1/v = 1/f − 1/d
    f, N, s = 2.62, 2.0, 700.0
    for d in (350.0, 1000.0, 5000.0, 1e9):
        v_s, v_d = 1.0 / (1.0 / f - 1.0 / s), 1.0 / (1.0 / f - 1.0 / d)
        ref = (f / N) * abs(v_s - v_d) / v_d                           # aperture f/N, similar triangles at the sensor
        e = abs(float(RS.blur_circle_mm(f, N, s / 1000.0, d / 1000.0)) - ref)
        rows[f'blur at {d / 1000:g} m'] = e
        worst = max(worst, e)
    return Outcome(worst, {'cases': rows}, figure('Pixel-aperture MTF', 'cycles/mm', 'MTF', fig),
                   note='Shows the three geometric terms are the transforms they claim to be. Does not show the '
                        'sensor\'s fill factor is 1 or where a real unit is focused: both are assumed and said so.')


@check('resolution.mtf50', MODEL, 'The frequency at MTF50 and MTF10',
       'largest relative difference between the spatial frequency at which the system MTF falls to 50 % and to 10 % '
       '(core.resolution.Optics.frequency_at: sampling, then bisection) and a root found by SciPy\'s brentq on the '
       'product of the terms written out separately, for five cameras\' optics in focus and at 0.5 to 50 m with the '
       'defocus term',
       'scipy.optimize.brentq on the product of the closed forms, bracketed from a 20,000-point scan for the first '
       'crossing', 1e-6, 'relative', refs=('goodman2005', 'boreman2001'))
def _mtf50(ctx):
    from scipy.optimize import brentq
    from scipy.special import j1
    from ..core import resolution as RS
    worst, rows = 0.0, {}
    cases = [('3 µm, f/2, 2.62 mm, focus 0.7 m', 0.003, 2.62, 2.0, 0.55e-3, 0.7, 0.0),
             ('2.1 µm, f/1.6, 6.6 mm, focus 5 m', 0.0021, 6.6, 1.6, 0.55e-3, 5.0, 0.0),
             ('1.1 µm, f/2 assumed, 3 mm, no focus', 0.0011, 3.0, 2.0, 0.55e-3, None, 0.0),
             ('4.65 µm, f/1.4, 4.4 mm, 1.5 px smear', 0.00465, 4.4, 1.4, 0.55e-3, None, 1.5),
             ('12 µm LWIR, f/1.0, 14 mm', 0.012, 14.0, 1.0, 10e-3, None, 0.0)]
    for name, pm, f, N, wl, focus, smear in cases:
        op = RS.Optics(pixel_mm=pm, f_mm=f, f_number=N, f_number_status='', wavelength_mm=wl, wavelength_status='',
                       fill_factor=1.0, focus_m=focus, focus_status='', smear_mm=smear * pm, lens_nu_e=None,
                       lens_mtf_nyquist=None, lens_mtf_status='')

        def ref_mtf(nu, d):
            s = min(nu * wl * N, 1.0)
            m = (2 / math.pi) * (math.acos(s) - s * math.sqrt(1 - s * s))
            m *= abs(np.sinc(nu * pm))
            if smear:
                m *= abs(np.sinc(nu * smear * pm))
            if focus is not None and d is not None:
                b = (f * f / N) * abs(d * 1000 - focus * 1000) / (d * 1000 * (focus * 1000 - f))
                x = math.pi * b * nu
                m *= 1.0 if x < 1e-9 else abs(2 * j1(x) / x)
            return float(m)
        e = 0.0
        for d in ([None] if focus is None else [None, 0.5, 2.0, 10.0, 50.0]):
            for level in (0.5, 0.1):
                grid = np.linspace(0.0, 1.0 / (wl * N), 20001)
                vals = np.array([ref_mtf(v, d) for v in grid])
                i = int(np.argmax(vals <= level))
                ref = brentq(lambda v: ref_mtf(v, d) - level, grid[i - 1], grid[i], xtol=1e-12, rtol=1e-14)
                got = op.frequency_at(level, d)
                e = max(e, abs(got - ref) / ref)
        rows[name] = e
        worst = max(worst, e)
    return Outcome(worst, {'cases': rows},
                   note='Shows the solver finds the first crossing of the modelled MTF. The modelled MTF is an upper '
                        'bound on a real camera\'s (no lens aberrations).')


# ============================================================================ distortion terms against OpenCV
@check('resolution.radtan_opencv', MODEL, 'Radial and tangential distortion against OpenCV, both ways',
       'largest of two differences for rectilinear lenses with k1, k2, p1, p2, k3 (KITTI\'s four calibrated lenses '
       'and three made-up ones, barrel and pincushion): the pixel distance between Intrinsics.project_dirs and '
       'cv2.projectPoints for 800 points across each image, and the distance, in pixels at the image centre (times '
       'the focal length in pixels), between the ideal image point Intrinsics.unproject gives for a pixel and the '
       'one cv2.undistortPointsIter gives (iterated to 10⁻¹⁴); the model\'s own pixel → ray → pixel round trip too',
       'OpenCV cv2.projectPoints and cv2.undistortPointsIter with the same K and D (the plumb-bob model of Brown)',
       1e-6, 'px', refs=('opencv', 'brown1971'))
def _radtan_opencv(ctx):
    from ..core.lens import Module, lens_from_plumb_bob, resolve
    rng = ctx.rng('resolution.radtan_opencv')
    cases = _radtan_cases()
    try:
        import cv2
    except ImportError:                                   # no OpenCV: the round trip through the model's own inverse
        cv2 = None
    worst, rows = 0.0, {}
    for name, K, D, size, pix in cases:
        it = resolve(Module(id='m', width_px=size[0], height_px=size[1], pixel_um=pix),
                     lens_from_plumb_bob('c', K, D, size, pix))
        u = rng.uniform(0.5, size[0] - 0.5, 800)
        v = rng.uniform(0.5, size[1] - 0.5, 800)
        ray, th = it.unproject(u, v)
        keep = th <= it.max_theta
        u, v, ray = u[keep], v[keep], ray[keep]
        u2, v2, _, ok = it.project_dirs(ray * rng.uniform(1.0, 40.0, (len(ray), 1)))
        e_rt = float(np.hypot(u2 - u, v2 - v).max()) if len(u) else 0.0
        row = {'pixels': int(len(u)), 'round_trip_px': e_rt, 'all_inside': bool(ok.all())}
        e = e_rt
        if cv2 is not None:
            P = ray * rng.uniform(1.0, 40.0, (len(ray), 1))
            uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(K, float),
                                      np.asarray(D, float))
            uv = uv.reshape(-1, 2)
            up, vp, _, _ = it.project_dirs(P)
            e_p = float(np.hypot(up - 0.5 - uv[:, 0], vp - 0.5 - uv[:, 1]).max())
            pts = np.c_[u - 0.5, v - 0.5].reshape(-1, 1, 2)
            crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 1000, 1e-14)
            n = undistort_points_iter(cv2, pts, np.asarray(K, float), np.asarray(D, float), crit)
            n = n.reshape(-1, 2)
            # OpenCV's fixed-point iteration is a reference only where its answer maps back onto the pixel
            back, _ = cv2.projectPoints(np.c_[n, np.ones(len(n))].reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                        np.asarray(K, float), np.asarray(D, float))
            conv = np.hypot(back[:, 0, 0] - (u - 0.5), back[:, 0, 1] - (v - 0.5)) < 1e-6
            mine = ray[:, :2] / ray[:, 2:3]
            e_u = float(np.hypot(*(mine - n)[conv].T).max()) * it.f_px if conv.any() else 0.0
            row.update(project_px=e_p, undistort_px=e_u, opencv_unconverged=int((~conv).sum()))
            e = max(e, e_p, e_u)
        rows[name] = row
        worst = max(worst, e)
    return Outcome(worst, {'cases': rows, 'opencv': cv2 is not None}, ok=all(r['all_inside'] for r in rows.values()),
                   note='Shows the radial and tangential terms are OpenCV\'s, in both directions, so a calibration '
                        'written by OpenCV, ROS or KITTI reads into the lens model exactly. '
                        + ('' if cv2 is not None else 'OpenCV is not installed: only the model\'s own round trip was '
                                                      'checked. ')
                        + 'Does not show such a calibration matches the lens it came from.')


def _radtan_cases():
    """(name, K, D, image size, pixel µm): KITTI's four calibrated cameras when the suite's data is there, and three
    made-up lenses (barrel with strong tangential terms, pincushion, mixed signs)."""
    cases = []
    try:
        from .checks_public_rigs import kitti_reference
        for n, c in sorted(kitti_reference()['cameras'].items()):
            cases.append((f'KITTI cam {n}', np.asarray(c['K'], float), [float(x) for x in c['D']],
                          (int(c['S'][0]), int(c['S'][1])), 4.65))
    except Exception:                                     # noqa: BLE001 — the data file is optional: the others stay
        pass
    K = np.array([[1100.0, 0.0, 955.2], [0.0, 1098.5, 771.9], [0.0, 0.0, 1.0]])
    cases += [('barrel, strong tangential', K, [-0.28, 0.09, 0.004, -0.003, -0.012], (1920, 1536), 3.0),
              ('pincushion', K, [0.11, 0.04, -0.001, 0.0015, 0.008], (1920, 1536), 3.0),
              ('mixed signs', K, [0.21, -0.19, 0.0005, 0.0003, 0.03], (1920, 1536), 3.0)]
    return cases

