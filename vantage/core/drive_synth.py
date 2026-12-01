"""A synthetic calibration drive with a known answer: the test bench of core.drive_extrinsics.

The vehicle drives a figure of eight (two circles joined by straight stretches) through a car park: textured road,
parked cars along the rows, lamp posts and buildings round it. Each camera sees the scene through its own lens model
with the vehicle's body in the way (the engine's occlusion cube maps), at a pose that differs from the plan by a known
error. The rear axle rolls without slipping; the body rolls a little in the turns and pitches with the road's small
bumps. GNSS fixes (an antenna on the roof, east-north-up, turned and moved), wheel odometry and the true poses come
with it.

simulate_observations gives feature observations directly (the solver's test: rays with pixel noise, lost features
and wrong matches); render_drive draws the images (the whole pipeline's test, features and matching included).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .drive_extrinsics import Obs, Scale, rot_zyx_rad
from .mathutil import BODY_TO_OPTICAL


@dataclass
class DriveTruth:
    poses: np.ndarray               # (K, 6) x, y, z m, yaw, pitch, roll rad: the vehicle (rear-axle centre) in the world
    cams: np.ndarray                # (C, 6) x, y, z m, yaw, pitch, roll deg: the cameras as built
    plan: np.ndarray                # (C, 6) the plan the solve starts from
    points: np.ndarray              # (P, 3) the scene
    ground: np.ndarray              # (P,) bool: on the road
    antenna: np.ndarray             # (3,) GNSS antenna in the vehicle frame
    enu: tuple = (0.0, 0.0, 0.0, 0.0)   # yaw rad, east, north, up of the world in east-north-up
    tags: list = field(default_factory=list)
    uids: list = field(default_factory=list)


def figure_eight(radius=8.0, straight=12.0, step=0.5, laps=1, seed=0) -> np.ndarray:
    """(K, 6) rear-axle poses every `step` metres: a straight run, a full circle left, a straight run through the
    middle, a full circle right; z, roll and pitch with the body's small motions."""
    rng = np.random.default_rng(seed)
    pts = []
    x, y, yaw = 0.0, 0.0, 0.0

    def go(length, curv):
        nonlocal x, y, yaw
        n = max(1, int(round(length / step)))
        ds = length / n
        for _ in range(n):
            if abs(curv) < 1e-9:
                x += ds * math.cos(yaw)
                y += ds * math.sin(yaw)
            else:
                yaw1 = yaw + curv * ds
                x += (math.sin(yaw1) - math.sin(yaw)) / curv
                y += -(math.cos(yaw1) - math.cos(yaw)) / curv
                yaw = yaw1
            pts.append((x, y, yaw, curv))

    pts.append((x, y, yaw, 0.0))
    for _ in range(laps):
        go(straight, 0.0)
        go(2 * math.pi * radius, 1.0 / radius)
        go(straight, 0.0)
        go(2 * math.pi * radius, -1.0 / radius)
    P = np.array(pts)
    K = len(P)
    v = 4.0                                                    # m/s: about 15 km/h
    roll = np.radians(0.6) * (v * v * P[:, 3]) / 2.0           # ~0.6° per 2 m/s² of lateral acceleration, outwards
    pitch = np.radians(0.12) * rng.standard_normal(K)
    z = 0.004 * rng.standard_normal(K)
    return np.c_[P[:, 0], P[:, 1], z, P[:, 2], pitch, -roll]


def car_park(poses, seed=0, ground_n=9000, density=1.0) -> tuple[np.ndarray, np.ndarray]:
    """(points (P, 3), on-the-road mask): road texture round the drive, parked cars, posts and building faces."""
    rng = np.random.default_rng(seed)
    lo = poses[:, :2].min(0) - 14.0
    hi = poses[:, :2].max(0) + 14.0
    pts, gnd = [], []
    g = rng.uniform(lo, hi, (int(ground_n * density), 2))
    pts.append(np.c_[g, np.zeros(len(g))])
    gnd.append(np.ones(len(g), bool))
    # parked cars: rows along both long sides, boxes with points on their faces and roofs
    for yrow in (lo[1] + 4.0, hi[1] - 4.0):
        for xc in np.arange(lo[0] + 3.0, hi[0] - 3.0, 2.8):
            if rng.random() < 0.25:
                continue
            L, W, H = 4.4, 1.8, 1.5
            n = int(70 * density)
            u = rng.uniform(-0.5, 0.5, (n, 3))
            face = rng.integers(0, 5, n)
            P = np.c_[u[:, 0] * W, u[:, 1] * L, (u[:, 2] + 0.5) * H]
            P[face == 0, 0] = W / 2
            P[face == 1, 0] = -W / 2
            P[face == 2, 1] = L / 2
            P[face == 3, 1] = -L / 2
            P[face == 4, 2] = H
            P[:, 2] = np.clip(P[:, 2], 0.2, H)
            pts.append(P + [xc, yrow, 0.0])
            gnd.append(np.zeros(n, bool))
    # lamp posts
    for _ in range(int(14 * density)):
        c = rng.uniform(lo, hi)
        if np.min(np.hypot(*(poses[:, :2] - c).T)) < 3.5:
            continue
        n = 30
        pts.append(np.c_[np.full(n, c[0]) + rng.normal(0, 0.05, n), np.full(n, c[1]) + rng.normal(0, 0.05, n),
                         rng.uniform(0.2, 6.0, n)])
        gnd.append(np.zeros(n, bool))
    # buildings on all four sides
    for (a, b) in (((lo[0] - 3, lo[1] - 3), (hi[0] + 3, lo[1] - 3)), ((lo[0] - 3, hi[1] + 3), (hi[0] + 3, hi[1] + 3)),
                   ((lo[0] - 3, lo[1] - 3), (lo[0] - 3, hi[1] + 3)), ((hi[0] + 3, lo[1] - 3), (hi[0] + 3, hi[1] + 3))):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = int(L * 25 * density)
        t = rng.uniform(0, 1, n)
        pts.append(np.c_[a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), rng.uniform(0.3, 9.0, n)])
        gnd.append(np.zeros(n, bool))
    return np.vstack(pts), np.concatenate(gnd)


def _occlusion(project, engine, cams_pose, intrs):
    """Per camera: a function dirs_vehicle (N, 3) -> body depth (inf where the body is not in the way)."""
    out = []
    vg = engine.vehicle_geom(project) if engine is not None else None
    for c, cp in zip(project_cameras(project), cams_pose):
        pos = np.asarray(cp[:3], float)
        cube = engine.cube(pos, vg) if vg is not None else None
        out.append((lambda d, cube=cube: cube.lookup(d)[0]) if cube is not None else
                   (lambda d: np.full(len(d), np.inf)))
    return out


def project_cameras(project, variant=None):
    v = variant or project.variant
    return [c for c in v.cameras if c.visible]


def simulate_observations(project, engine, truth: DriveTruth, sigma_px=0.6, keep=0.7, outliers=0.02, max_range=45.0,
                          per_image=400, seed=0) -> Obs:
    """The features every camera would find of the scene at every keyframe: in the image circle, not behind the body,
    within max_range; each found with probability `keep`, with pixel noise sigma_px, and `outliers` of them a wrong
    match (a ray somewhere else in the image)."""
    from .lens import resolve
    rng = np.random.default_rng(seed)
    cams = project_cameras(project)
    intrs = [resolve(project.module_for(c), project.lens_for(c)) for c in cams]
    T = np.asarray(truth.cams, float)
    Rc = rot_zyx_rad(*np.radians(T[:, 3:]).T)
    W2O = np.einsum('ij,ckj->cik', BODY_TO_OPTICAL, Rc)
    occl = _occlusion(project, engine, T, intrs)
    Rk = rot_zyx_rad(truth.poses[:, 3], truth.poses[:, 4], truth.poses[:, 5])
    X = truth.points
    salience = rng.random(len(X))          # a feature detector finds the same strong points again and again
    ks, cs, ps, rays, fp = [], [], [], [], []
    for k in range(len(truth.poses)):
        Xv = (X - truth.poses[k, :3]) @ Rk[k]
        for ci, intr in enumerate(intrs):
            d = Xv - T[ci, :3]
            dist = np.linalg.norm(d, axis=1)
            near = (dist > 0.8) & (dist < max_range)
            idx = np.nonzero(near)[0]
            if not len(idx):
                continue
            dn = d[idx] / dist[idx, None]
            xo = dn @ W2O[ci].T
            u, v, th, ok = intr.project_dirs(xo)
            ok = ok & (th < intr.max_theta - math.radians(1.0)) & (xo[:, 2] > -0.9)
            body = occl[ci](dn)
            ok &= ~(np.isfinite(body) & (body < dist[idx]))
            ok &= rng.random(len(idx)) < keep
            if ok.sum() > per_image:                       # the image's strongest features
                cut = np.sort(salience[idx[ok]])[-per_image]
                ok &= salience[idx] >= cut
            if not ok.any():
                continue
            u = u[ok] + rng.normal(0, sigma_px, ok.sum())
            v = v[ok] + rng.normal(0, sigma_px, ok.sum())
            bad = rng.random(len(u)) < outliers
            u[bad] = rng.uniform(0, intr.width, bad.sum())
            v[bad] = rng.uniform(0, intr.height, bad.sum())
            r, th2 = intr.unproject(u, v)
            fine = th2 <= intr.max_theta
            ks.append(np.full(fine.sum(), k))
            cs.append(np.full(fine.sum(), ci))
            ps.append(idx[ok][fine])
            rays.append(r[fine])
            fp.append(np.full(fine.sum(), intr.f_px))
    k = np.concatenate(ks)
    c = np.concatenate(cs)
    p = np.concatenate(ps)
    # points seen at least 3 times (a track)
    cnt = np.bincount(p, minlength=len(X))
    keep_o = cnt[p] >= 3
    used, p_new = np.unique(p[keep_o], return_inverse=True)
    o = Obs(k[keep_o], c[keep_o], p_new, np.concatenate(rays)[keep_o], np.concatenate(fp)[keep_o], len(used))
    o.point_ids = used
    return o


def make_truth(project, error_mm=30.0, error_deg=1.5, seed=0, radius=8.0, straight=12.0, step=0.5,
               antenna=(1.0, 0.0, 1.95), enu=(0.6, 412.0, -118.0, 905.0)) -> DriveTruth:
    """The drive, the scene and the cameras as built (the plan plus up to error_mm and error_deg)."""
    rng = np.random.default_rng(seed + 100)
    cams = project_cameras(project)
    plan = np.array([[c.x, c.y, c.z, c.yaw, c.pitch, c.roll] for c in cams], float)
    built = plan.copy()
    built[:, :3] += rng.uniform(-1, 1, (len(cams), 3)) * error_mm / 1000.0
    built[:, 3:] += rng.uniform(-1, 1, (len(cams), 3)) * error_deg
    poses = figure_eight(radius, straight, step, seed=seed)
    X, g = car_park(poses, seed=seed)
    return DriveTruth(poses=poses, cams=built, plan=plan, points=X, ground=g, antenna=np.asarray(antenna, float),
                      enu=tuple(enu), tags=[c.tag for c in cams], uids=[c.uid for c in cams])


def gnss_fixes(truth: DriveTruth, sigma_m=0.02, sigma_z=0.04, seed=0) -> Scale:
    """GNSS fixes at every keyframe: the antenna's place in east-north-up with noise."""
    rng = np.random.default_rng(seed + 7)
    Rk = rot_zyx_rad(truth.poses[:, 3], truth.poses[:, 4], truth.poses[:, 5])
    ant = truth.poses[:, :3] + np.einsum('kij,j->ki', Rk, truth.antenna)
    th, e, n, u = truth.enu
    c, s = math.cos(th), math.sin(th)
    g = np.c_[c * ant[:, 0] - s * ant[:, 1] + e, s * ant[:, 0] + c * ant[:, 1] + n, ant[:, 2] + u]
    g += np.c_[rng.normal(0, sigma_m, (len(g), 2)), rng.normal(0, sigma_z, len(g))]
    return Scale('gnss', gnss=g, gnss_sigma=np.full(len(g), sigma_m))


def odometry(truth: DriveTruth, sigma=0.01, seed=0) -> Scale:
    rng = np.random.default_rng(seed + 9)
    d = np.linalg.norm(np.diff(truth.poses[:, :3], axis=0), axis=1)
    return Scale('odometry', odo=d * (1 + rng.normal(0, sigma, len(d))))


# =========================================================================== rendered images
@dataclass
class Scene:
    """The car park as solids: boxes (cx, cy, yaw rad, length, width, height, tone), posts (x, y, r, h, tone) and the
    walls of the buildings round it (x0, y0, x1, y1 of the inner rectangle, height)."""
    boxes: list
    posts: list
    walls: tuple
    seed: int = 0


def car_park_scene(poses, seed=0) -> Scene:
    rng = np.random.default_rng(seed + 11)
    lo = poses[:, :2].min(0) - 12.0
    hi = poses[:, :2].max(0) + 12.0
    boxes = []
    for yrow in (lo[1] + 3.5, hi[1] - 3.5):
        for xc in np.arange(lo[0] + 3.0, hi[0] - 3.0, 2.8):
            if rng.random() < 0.25:
                continue
            boxes.append((float(xc), float(yrow), math.pi / 2 + rng.normal(0, 0.03), 4.4, 1.8, 1.5,
                          float(rng.uniform(0.25, 0.85))))
    posts = []
    for _ in range(16):
        c = rng.uniform(lo + 2, hi - 2)
        if np.min(np.hypot(*(poses[:, :2] - c).T)) < 4.0:
            continue
        posts.append((float(c[0]), float(c[1]), 0.08, 5.0, float(rng.uniform(0.3, 0.9))))
    return Scene(boxes, posts, (float(lo[0] - 2), float(lo[1] - 2), float(hi[0] + 2), float(hi[1] + 2), 9.0), seed)


def _hash2(i, j, seed):
    x = np.sin(i * 127.1 + j * 311.7 + seed * 74.7) * 43758.5453
    return x - np.floor(x)


def _value_noise(x, y, seed, scales=(0.06, 0.17, 0.5, 1.6)):
    """Multi-octave value noise 0..1 at world coordinates (deterministic: the same surface point always reads the
    same, so features track)."""
    out = np.zeros_like(x)
    tot = 0.0
    for n, s in enumerate(scales):
        u, v = x / s, y / s
        i, j = np.floor(u), np.floor(v)
        fu, fv = u - i, v - j
        fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
        a, b = _hash2(i, j, seed + n), _hash2(i + 1, j, seed + n)
        c, d = _hash2(i, j + 1, seed + n), _hash2(i + 1, j + 1, seed + n)
        val = a + (b - a) * fu + (c - a) * fv + (a - b - c + d) * fu * fv
        wgt = 0.6 ** n
        out += wgt * val
        tot += wgt
    return out / tot


def _render(rays_w, origin, scene: Scene):
    """Grey 0..1 of world rays from origin: road, boxes, posts, walls, sky."""
    n = len(rays_w)
    best = np.full(n, np.inf)
    val = np.full(n, 0.82)                                   # sky
    d = rays_w
    o = np.asarray(origin, float)
    # road
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(d[:, 2] < -1e-6, -o[2] / d[:, 2], np.inf)
    hit = t < best
    if hit.any():
        p = o + t[hit, None] * d[hit]
        best[hit] = t[hit]
        val[hit] = 0.18 + 0.45 * _value_noise(p[:, 0], p[:, 1], scene.seed + 1)
    # walls of the rectangle, seen from inside
    x0, y0, x1, y1, wh = scene.walls
    for axis, c, other in ((0, x0, 1), (0, x1, 1), (1, y0, 0), (1, y1, 0)):
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (c - o[axis]) / d[:, axis]
        z = o[2] + t * d[:, 2]
        ok = (t > 0) & (t < best) & (z > 0) & (z < wh)
        if ok.any():
            p = o + t[ok, None] * d[ok]
            best[ok] = t[ok]
            val[ok] = 0.25 + 0.6 * _value_noise(p[:, other] * 0.7, p[:, 2] * 0.7, scene.seed + 5 + axis)
    # boxes (parked cars), in each box's own frame
    for cx, cy, yaw, L, W, H, tone in scene.boxes:
        c, s = math.cos(yaw), math.sin(yaw)
        ol = np.array([c * (o[0] - cx) + s * (o[1] - cy), -s * (o[0] - cx) + c * (o[1] - cy), o[2]])
        dl = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]]
        lo_b = np.array([-L / 2, -W / 2, 0.0])
        hi_b = np.array([L / 2, W / 2, H])
        with np.errstate(divide='ignore', invalid='ignore'):
            ta = (lo_b - ol) / dl
            tb = (hi_b - ol) / dl
        tmin = np.nanmax(np.minimum(ta, tb), axis=1)
        tmax = np.nanmin(np.maximum(ta, tb), axis=1)
        ok = (tmax >= tmin) & (tmin > 0) & (tmin < best)
        if ok.any():
            p = ol + tmin[ok, None] * dl[ok]
            best[ok] = tmin[ok]
            val[ok] = tone * (0.55 + 0.45 * _value_noise(p[:, 0] + p[:, 2], p[:, 1] + 2 * p[:, 2], scene.seed + 9))
    # posts
    for px, py, r, h, tone in scene.posts:
        ox, oy = o[0] - px, o[1] - py
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        b = 2 * (ox * d[:, 0] + oy * d[:, 1])
        cc = ox * ox + oy * oy - r * r
        disc = b * b - 4 * a * cc
        with np.errstate(invalid='ignore', divide='ignore'):
            t = (-b - np.sqrt(disc)) / (2 * a)
        z = o[2] + t * d[:, 2]
        ok = (disc > 0) & (t > 0) & (t < best) & (z > 0) & (z < h)
        if ok.any():
            best[ok] = t[ok]
            val[ok] = tone * (0.6 + 0.4 * _value_noise(z[ok] * 3.0, z[ok] * 0.5, scene.seed + 13))
    return val


def render_drive(project, engine, truth: DriveTruth, scene: Scene | None = None, width=640, keyframes=None,
                 noise=1.5, seed=0):
    """DriveFrames of the drive (grey images every keyframe, every camera, `width` px wide) through each camera's
    lens at its as-built pose, the vehicle's body in the way (a dark, still surface)."""
    from .drive_extrinsics import DriveFrames
    from .lens import resolve
    from .synth import pixel_rays
    rng = np.random.default_rng(seed + 3)
    scene = scene or car_park_scene(truth.poses, truth.poses.shape[0] % 97)
    cams = project_cameras(project)
    T = np.asarray(truth.cams, float)
    ks = list(range(len(truth.poses))) if keyframes is None else list(keyframes)
    vg = engine.vehicle_geom(project) if engine is not None else None
    images, sizes = {}, {}
    for ci, cam in enumerate(cams):
        intr = resolve(project.module_for(cam), project.lens_for(cam))
        w = int(width)
        h = int(round(width * intr.height / intr.width))
        d_opt, th = pixel_rays(intr, w, h)
        inside = th <= intr.max_theta
        Rc = rot_zyx_rad(*np.radians(T[ci, 3:]))
        O2V = Rc @ BODY_TO_OPTICAL.T
        dv = d_opt @ O2V.T
        body = np.zeros(len(dv), bool)
        if vg is not None:
            bd = engine.cube(T[ci, :3], vg).lookup(dv)[0]
            body = np.isfinite(bd) & (bd > 0.05)
        body_tex = 0.08 + 0.04 * _value_noise(dv[:, 0] * 40, dv[:, 1] * 40 + dv[:, 2] * 40, 77)
        out = []
        for k in ks:
            Rk = rot_zyx_rad(*truth.poses[k, 3:])
            dw = dv @ Rk.T
            org = truth.poses[k, :3] + Rk @ T[ci, :3]
            g = np.full(len(dw), 0.05)
            sel = inside & ~body
            g[sel] = _render(dw[sel], org, scene)
            g[inside & body] = body_tex[inside & body]
            img = g.reshape(h, w) * 255 + rng.normal(0, noise, (h, w))
            out.append(np.clip(img, 0, 255).astype(np.uint8))
        images[cam.tag] = out
        sizes[cam.tag] = (intr.width, intr.height)
    P = truth.poses[ks, :2]
    times = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / 4.0      # figure_eight's 4 m/s
    return DriveFrames(tags=[c.tag for c in cams], times=times, images=images, sizes=sizes,
                       pos=None, motion='frames', source='synthetic drive')
