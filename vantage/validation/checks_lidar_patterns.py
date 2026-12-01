"""Checks of the lidar scan patterns (core.lidar_patterns): the generated points of a ring lidar against the ring
geometry in closed form, a rosette's coverage of its field against a direct simulation, and the points on a target
that the coverage study counts with against counting generated points.

Each reference is worked out here, apart from the code it checks: a ring's radius on the ground, its points per turn
and their times from the channel table; the rosette as two rotating complex numbers, binned by hand; the points on a
target from the tangent of each beam's angles (rings), and by counting the generator's points over a long time
(rosette, raster).

What none of them shows: that a real unit scans the pattern its description gives (the generic models are not
products), or the first-order prism model's error against a real two-prism scanner.
"""
from __future__ import annotations

import math

import numpy as np

from .suite import Outcome, check, figure, series

MODEL = 'lidar_patterns'


def _models():
    """The lidars the ring checks run over: the generic ring models, the sample's lidar, one turning the other way."""
    from ..core import lidar_patterns as LP
    from ..core import sensors as S
    lib = {m.id: m for m in S.builtin_sensor_models()}
    ccw = LP.with_pattern(LP.generic_model('generic_rings32_dense'), LP.raw_pattern(
        LP.generic_model('generic_rings32_dense')))
    ccw.rotation = 'ccw'
    return [LP.generic_model('generic_rings16'), LP.generic_model('generic_rings32_dense'), ccw,
            lib['ouster_os1_128'], lib['velodyne_vlp16']]


# ============================================================================ rings
@check('lidar_patterns.rings', MODEL, 'Ring geometry of the generated points',
       'largest relative error of the generated points of ring lidars (core.lidar_patterns.pattern_directions: '
       'uniform and non-uniform channel tables, per-channel azimuth offsets, both senses of rotation) against the '
       'ring geometry: every channel\'s points at its table elevation and on a ground circle of radius h/tan(−e) '
       'under a level lidar h up, the spacing h·(cot e₁ − cot e₂) between neighbouring rings, columns one azimuth '
       'step apart starting at the channel\'s offset, the azimuth turning 360° per frame with time, channels × '
       'columns points per frame, and the vertical gap between scan lines at a range',
       'the closed forms, from the model\'s channel table and azimuth step', 1e-8, 'relative', refs=('rep103',))
def _rings(ctx):
    from ..core import lidar_patterns as LP
    worst, rows = 0.0, {}
    h = 1.9
    for m in _models():
        p = LP.pattern_of(m)
        D, T = LP.pattern_directions(m, 0.0, p.frame_s)
        E = m.elevations()
        n_col = m.columns()
        e = abs(len(T) - len(E) * n_col) / (len(E) * n_col)
        el = np.degrees(np.arcsin(D[:, 2]))
        az = np.degrees(np.arctan2(D[:, 1], D[:, 0]))
        ch = np.argmin(np.abs(el[:, None] - E[None, :]), axis=1)
        e = max(e, float(np.abs(el - E[ch]).max()) / 90.0)
        off = np.asarray(p.az_offsets_deg, float) if len(p.az_offsets_deg) == len(E) else np.zeros(len(E))
        sense = -1.0 if m.rotation == 'cw' else 1.0
        radii = {}
        for c in range(len(E)):
            k = ch == c
            # columns one step apart, the grid shifted by the channel's offset
            rel = (az[k] - off[c] + 180.0) % m.h_res
            rel = np.minimum(rel, m.h_res - rel)
            e = max(e, float(rel.max()) / m.h_res, abs(int(k.sum()) - n_col) / n_col)
            # the head turns 360° per frame: azimuth against time is a straight line (modulo a turn)
            turn = (az[k] - az[k][0] - sense * 360.0 * (T[k] - T[k][0]) / p.frame_s + 180.0) % 360.0 - 180.0
            e = max(e, float(np.abs(turn).max()) / 360.0)
            if E[c] < -0.5:                                  # where the beam meets the ground under a level lidar
                d = D[k]
                r = (h / -d[:, 2]) * np.hypot(d[:, 0], d[:, 1])
                ref = h / math.tan(math.radians(-E[c]))
                radii[c] = ref
                e = max(e, float(np.abs(r - ref).max()) / ref)
        cs = sorted(radii)
        for a, b in zip(cs[:-1], cs[1:]):                    # neighbouring rings on the ground
            ref = h * (1.0 / math.tan(math.radians(-E[b])) - 1.0 / math.tan(math.radians(-E[a])))
            e = max(e, abs((radii[b] - radii[a]) - ref) / max(abs(ref), 1e-12))
        g = LP.vertical_gap(m, 40.0, bearing_deg=20.0)
        gaps = np.diff(E)
        e = max(e, abs(g['max_deg'] - gaps.max()) / gaps.max(),
                abs(g['median_deg'] - np.median(gaps)) / np.median(gaps),
                abs(g['max_m'] - 40.0 * math.radians(gaps.max())) / (40.0 * math.radians(gaps.max())),
                abs(g['lines'] - len(E)) / len(E))
        ref = LP.ring_gaps(m, 40.0)
        e = max(e, abs(ref['max_deg'] - gaps.max()) / gaps.max())
        rows[f'{m.id} ({m.rotation})'] = {'channels': int(len(E)), 'columns': int(n_col), 'points': int(len(T)),
                                           'rel_err': e}
        worst = max(worst, e)
    m = LP.generic_model('generic_rings32_dense')
    E = m.elevations()
    low = E < -0.5
    fig = figure('Ground rings of the generic 32-channel lidar 1.9 m up', 'channel elevation, deg', 'radius, m',
                 [series('h/tan(−e)', E[low], h / np.tan(np.radians(-E[low])), 'points')], logy=True)
    return Outcome(worst, {'models': rows, 'height_m': h}, fig,
                   note='Shows the generator puts a ring lidar\'s points where its channel table and azimuth step '
                        'say, in the order the head turns. Does not show a unit\'s table is the maker\'s: import '
                        'each unit\'s own angles.')


# ============================================================================ rosette
def _phasor_cells(d1, d2, f1, f2, ph, pps, t0, t1, r_deg, n):
    """The cells (i, j) of an n × n grid over [−r, r]² degrees that a rosette's points fall in during [t0, t1): the
    deflection as the sum of two rotating complex numbers, sampled at k/pps, binned by hand."""
    k = np.arange(int(math.ceil(t0 * pps - 1e-9)), int(math.ceil(t1 * pps - 1e-9)))
    t = k / pps
    z = d1 * np.exp(1j * (2 * math.pi * f1 * t + ph[0])) + d2 * np.exp(1j * (2 * math.pi * f2 * t + ph[1]))
    step = 2.0 * r_deg / n
    i = np.floor((z.real + r_deg) / step).astype(np.int64)
    j = np.floor((z.imag + r_deg) / step).astype(np.int64)
    ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    return np.unique(i[ok] * n + j[ok]), np.abs(z)


@check('lidar_patterns.rosette_coverage', MODEL, 'A rosette\'s coverage of its field',
       'largest absolute difference between the share of the field a two-prism scanner covers after 1 to 20 frames '
       '(core.lidar_patterns.fov_coverage: generated directions binned in the deflection plane, 0.2° and 0.5° '
       'cells) and a direct simulation, for equal and unequal prisms and three pairs of rates; the distribution of '
       'the points\' angle off the axis must also follow P(ρ ≤ x) = 1 − acos((x² − δ₁² − δ₂²)/(2δ₁δ₂))/π within 0.01',
       'the deflection as two rotating complex numbers δ₁·e^(i·2π·f₁·t) + δ₂·e^(i·2π·f₂·t) sampled at the point '
       'rate and binned by hand in the check (the first-order two-prism model: Marshall 1999)', 2e-3, 'absolute',
       refs=('marshall1999', 'liu2021'))
def _rosette_coverage(ctx):
    from ..core import lidar_patterns as LP
    base = LP.generic_model('generic_rosette70')
    raw = LP.raw_pattern(base)
    worst, rows, cdf_worst = 0.0, [], 0.0
    xs, got_fig, ref_fig = [], [], []
    cases = ((70.0, (17.5, 17.5), (120.0, -77.3), 100_000), (70.0, (20.0, 15.0), (97.0, -61.0), 100_000),
             (40.0, (10.0, 10.0), (121.57, -77.73), 240_000))
    for fov, defl, hz, pps in cases:
        d = dict(raw, fov_deg=fov, deflection_deg=list(defl), rotor_hz=list(hz), points_per_s=pps, seed=7)
        m = LP.with_pattern(base, d)
        p = LP.pattern_of(m)
        ph = LP._phases(p)
        for cell in (0.2, 0.5):
            frames = (1, 2, 5, 10, 20)
            got = LP.fov_coverage(m, frames, cell)
            cells = LP.field_cells(m, cell)
            n = cells['n'][0]
            r = 0.5 * fov
            x = -r + (np.arange(n) + 0.5) * (2 * r / n)
            inside = ((x[:, None] ** 2 + x[None, :] ** 2) <= r * r).reshape(-1)
            seen = np.zeros(n * n, bool)
            last = 0
            for f, g in zip(frames, got):
                idx, _ = _phasor_cells(defl[0], defl[1], hz[0], hz[1], ph, pps, last * p.frame_s, f * p.frame_s, r, n)
                seen[idx] = True
                last = f
                ref = float((seen & inside).sum()) / float(inside.sum())
                e = abs(g['share'] - ref)
                worst = max(worst, e)
                rows.append({'fov_deg': fov, 'deflection_deg': list(defl), 'cell_deg': cell, 'frames': f,
                             'share': g['share'], 'simulated': ref, 'abs_err': e})
                if fov == 70.0 and defl[0] == 17.5 and cell == 0.2:
                    xs.append(f)
                    got_fig.append(g['share'])
                    ref_fig.append(ref)
        # the distribution of the angle off the axis over 20 s, against the closed form
        _, rho = _phasor_cells(defl[0], defl[1], hz[0], hz[1], ph, pps / 10.0, 0.0, 20.0, 0.5 * fov, 4)
        q = np.linspace(abs(defl[0] - defl[1]) + 0.2, defl[0] + defl[1] - 0.2, 60)
        emp = np.searchsorted(np.sort(rho), q) / len(rho)
        cdf_worst = max(cdf_worst, float(np.abs(emp - LP.rosette_radius_cdf(q, defl[0], defl[1])).max()))
    fig = figure('Generic 70° rosette: share of the field covered (0.2° cells)', 'frames (0.1 s each)', 'share',
                 [series('study', xs, got_fig), series('direct simulation', xs, ref_fig, 'points')])
    return Outcome(worst, {'cases': rows[:10], 'radius_distribution_max_diff': cdf_worst}, fig, ok=cdf_worst <= 0.01,
                   note='Shows the generator and the coverage count follow the two-prism model, and that the '
                        'model\'s points are distributed off the axis as the closed form the coverage study uses. '
                        'Does not show a real scanner follows the first-order model, or its prism rates (makers '
                        'do not state them).')


# ============================================================================ points on a target
def _ring_count(m, p, rng_m, bearing, elev, w, hgt):
    """Points per frame of a ring lidar on a rectangle facing it at elevation 0, from the tangent of each beam's
    angles: a beam at azimuth a from the target's bearing and elevation e meets the target's plane, R away, at the
    lateral offset y = R·tan a and the height z = R·tan e / cos a."""
    E = np.radians(m.elevations())
    off = np.asarray(p.az_offsets_deg, float) if len(p.az_offsets_deg) == len(E) else np.zeros(len(E))
    from ..core import sensors as S
    grid = S.scan_azimuths(m)
    n = 0
    for c in range(len(E)):
        a = np.radians((grid + off[c] - bearing + 180.0) % 360.0 - 180.0)
        front = np.abs(a) < math.pi / 2
        y = rng_m * np.tan(a[front])
        z = rng_m * math.tan(E[c]) / np.cos(a[front])
        n += int(((np.abs(y) <= w / 2) & (np.abs(z) <= hgt / 2)).sum())
    return n


@check('lidar_patterns.points_on_target', MODEL, 'Points on a target: the long-run density against counted points',
       'relative difference between the points a rosette and a raster lidar are expected to put on targets '
       '(core.lidar_patterns.PatternCounter.expected: the figure Lidar and radar coverage counts with) and the '
       'points counted from the generator, summed over 24 targets of 0.4 to 2 m at 8 to 80 m anywhere in the field '
       '(8 s of a rosette, 1 s of a raster with a linear and with a sinusoidal sweep). A ring lidar\'s counted '
       'points per frame must equal the count from each beam\'s angles exactly',
       'counting the generated points whose rays meet the target rectangle (core.lidar_patterns.points_on_target); '
       'for rings, the beams with |R·tan a| ≤ w/2 and |R·tan e/cos a| ≤ h/2 from the channel table', 0.03, 'relative',
       refs=('marshall1999',), cost='study')
def _points_on_target(ctx):
    from ..core import lidar_patterns as LP
    rng = ctx.rng('lidar_patterns.points_on_target')
    rows, worst = {}, 0.0
    ros = LP.generic_model('generic_rosette70')
    ras = LP.generic_model('generic_raster120x25')
    sine = LP.with_pattern(ras, dict(LP.raw_pattern(ras), sine=True, interlace=1))
    xs, ys = [], []
    for name, m, T, half_az, half_el in (('rosette', ros, 8.0, 22.0, 22.0), ('raster', ras, 1.0, 55.0, 10.0),
                                         ('raster, sinusoidal sweep', sine, 1.0, 55.0, 10.0)):
        c = LP.counter(m)
        got = ref = 0.0
        for _ in range(24):
            R = float(rng.uniform(8.0, 80.0))
            az, el = float(rng.uniform(-half_az, half_az)), float(rng.uniform(-half_el, half_el))
            w, hgt = float(rng.uniform(0.4, 2.0)), float(rng.uniform(0.4, 2.0))
            n = LP.points_on_target(m, R, az, w, hgt, T, el)
            half_h = math.degrees(math.atan2(hgt / 2, R))
            wdeg = math.degrees(2 * math.atan2(w / 2, R)) / math.cos(math.radians(el))
            _, pt = c.expected(np.array([az]), el - half_h, el + half_h, wdeg)
            e = float(pt[0]) * T / c.window_s
            got += e
            ref += n
            if name == 'rosette':
                xs.append(n)
                ys.append(e)
        err = abs(got - ref) / ref
        rows[name] = {'counted': ref, 'expected': got, 'rel_err': err, 'seconds': T}
        worst = max(worst, err)
    # rings: the generator against the beams' angles, exactly
    exact = 0
    for m in _models():
        p = LP.pattern_of(m)
        for _ in range(12):
            R, b = float(rng.uniform(5.0, 60.0)), float(rng.uniform(-170.0, 170.0))
            w, hgt = float(rng.uniform(0.4, 2.5)), float(rng.uniform(0.4, 2.5))
            exact = max(exact, abs(LP.points_on_target(m, R, b, w, hgt) - _ring_count(m, p, R, b, 0.0, w, hgt)))
    rows['rings: largest difference, points'] = exact
    order = np.argsort(xs)
    fig = figure('Generic 70° rosette: points on 24 targets in 8 s', 'counted', 'expected',
                 [series('targets', np.array(xs)[order], np.array(ys)[order], 'points')], diag=True)
    return Outcome(worst, {'cases': rows}, fig, ok=exact == 0,
                   note='Shows the long-run density the coverage study counts with is the generator\'s, to a few '
                        'per cent over many targets. One target in one frame differs more: a raster\'s lines and a '
                        'rosette\'s petals fall on it or beside it, which is what the points against integration '
                        'time report.')
