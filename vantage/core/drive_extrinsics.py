"""Camera extrinsics from a drive: where each camera sits on the vehicle (its position and its angles), without a board.

A short drive (a figure of eight in a flat car park, two or three minutes, scenery 3 to 40 m away) recorded by every
camera of the rig is enough to find each camera's full pose in the vehicle frame (ISO 8855: x forward, y left, z up,
origin at the rear-axle centre on the ground). The lens of each camera must be known first (a unit calibration:
the lens calibration from a pan needs no board either, core.pan_calib).

One least-squares problem holds every unknown: the vehicle's pose at each kept frame, each camera's six extrinsic
parameters, every tracked scene point and, with GNSS, the antenna's place on the vehicle. What fixes each figure:

- what the cameras see of the same static scene from many places: the cameras' poses relative to each other, and
  the vehicle's motion (structure from motion over the whole rig at once);
- the rear axle does not slide sideways (a car rolls on its tyres): the direction of travel at the rear axle is the
  vehicle's x axis, which gives each camera's yaw, and, in turns, the place of the rear axle along x (the one point
  whose motion stays along the heading), which gives each camera's x;
- the vehicle stands on the road and stays about level: with the points found on the road, each camera's height
  above it (z) and its pitch and roll against the road;
- a metric scale: GNSS fixes (their antenna's lever arm is solved as well), wheel odometry, or one measured length
  (between two lenses, or a lens's height above the floor).

The one figure a drive cannot give is where the vehicle's centre line runs (any point of the rear axle moves along
the heading): the cameras' mean y is held at the plan's. Everything else is measured.

Residuals are pixel-equivalent angles (the angle between the observed ray and the predicted one times the camera's
focal length in pixels, over the pixel noise), the constraints are weighted by their own uncertainties, and a Cauchy
loss keeps a wrong match from pulling. The standard errors come from the solution's Gauss-Newton covariance (scene
points marginalised), scaled by the residuals; a second solve on each half of the drive tells how far the figures
move with the data.

Limits: the ground of the drive area must be flat (a slope of a few per cent tilts the result: the fit of the road
points reports it); the scene must be static (parked cars, buildings; moving traffic is rejected as outliers, but a
drive in heavy traffic loses most of its tracks); the vehicle's body is taken as rigid at its attitude standing
still, its lean in turns proportional to the sideways acceleration (one unknown, solved with the rig when the frames'
times are known), its pitch under braking and acceleration averaging out over the drive.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from .mathutil import BODY_TO_OPTICAL

SCHEMA = 'vantage.drive_extrinsics/1'
SCALES = ('auto', 'gnss', 'odometry', 'length', 'height')


class Cancelled(Exception):
    pass


@dataclass
class DriveSettings:
    frames: int = 160                 # frames kept over the drive (each with every camera)
    min_motion_m: float = 0.4         # kept frames this far apart (odometry / GNSS), else by image change
    scale: str = 'auto'               # auto | gnss | odometry | length:A-B=M | height:A=M
    sigma_px: float = 0.8             # pixel noise of a feature
    sigma_slip: float = 0.01          # sideways motion of the rear axle per metre travelled
    sigma_slip_m: float = 0.004       # ... plus this much per step
    sigma_level_deg: float = 1.0      # the vehicle's roll and pitch against the road, per frame
    sigma_ground_m: float = 0.015     # a road point's height
    sigma_plan_m: float = 0.3         # the plan's own error: a weak pull, felt only where the drive holds nothing
    sigma_plan_deg: float = 10.0
    sigma_axle_z_m: float = 0.02      # the rear axle's height above the road
    sigma_gnss_m: float = 0.03        # GNSS fixes across (RTK); the solver scales it by the fixes' own spread
    sigma_gnss_z_m: float = 0.08
    sigma_odo: float = 0.02           # wheel odometry, per metre
    sigma_length_m: float = 0.003     # a measured length
    max_iter: int = 60
    max_side: int = 1280              # images are read at most this wide
    features: int = 1500              # SIFT features per image
    ratio: float = 0.8                # Lowe's ratio test
    split_check: bool = True          # also solve each half of the drive

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d) -> 'DriveSettings':
        s = DriveSettings()
        d = d if isinstance(d, dict) else {}
        for k, v in d.items():
            if k in s.__dataclass_fields__:
                cur = getattr(s, k)
                try:
                    if isinstance(cur, bool):
                        setattr(s, k, bool(v))
                    elif isinstance(cur, int):
                        setattr(s, k, int(v))
                    elif isinstance(cur, float):
                        x = float(v)
                        if math.isfinite(x):
                            setattr(s, k, x)
                    else:
                        setattr(s, k, str(v)[:120])
                except (TypeError, ValueError):
                    pass
        s.frames = min(max(s.frames, 8), 1000)
        return s


def parse_scale(spec: str):
    """('auto'|'gnss'|'odometry', None) or ('length', (A, B, metres)) or ('height', (A, metres)); ValueError."""
    s = (spec or 'auto').strip()
    if s in ('auto', 'gnss', 'odometry'):
        return s, None
    if s.startswith('length:'):
        body = s[7:]
        try:
            pair, m = body.split('=')
            a, b = pair.split('-')
            m = float(m)
        except ValueError:
            raise ValueError(f'{spec}: give length:A-B=METRES, e.g. length:F-R=1.900') from None
        if not (a.strip() and b.strip()) or not (0.05 < m < 20):
            raise ValueError(f'{spec}: two camera tags and a length of 0.05 to 20 m')
        return 'length', (a.strip(), b.strip(), m)
    if s.startswith('height:'):
        try:
            tag, m = s[7:].split('=')
            m = float(m)
        except ValueError:
            raise ValueError(f'{spec}: give height:A=METRES, e.g. height:F=1.827') from None
        if not tag.strip() or not (0.05 < m < 6):
            raise ValueError(f'{spec}: a camera tag and a height of 0.05 to 6 m')
        return 'height', (tag.strip(), m)
    raise ValueError(f'{spec}: the scale is auto, gnss, odometry, length:A-B=M or height:A=M')


# =========================================================================== rotations (radians, vectorised)
def rot_zyx_rad(yaw, pitch, roll) -> np.ndarray:
    """Body -> world for arrays of angles in radians (core.mathutil.rot_zyx's convention: pitch positive down)."""
    y, p, r = np.broadcast_arrays(*(np.asarray(a, float) for a in (yaw, pitch, roll)))
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    R = np.empty(y.shape + (3, 3))
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def euler_of(R) -> tuple:
    """(yaw, pitch, roll) radians of a body -> world rotation (inverse of rot_zyx_rad)."""
    sp = -float(np.clip(R[2, 0], -1, 1))
    pitch = math.asin(sp)
    return math.atan2(R[1, 0], R[0, 0]), pitch, math.atan2(R[2, 1], R[2, 2])


def tangent_basis(rays) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors square to each ray and to each other."""
    a = np.where(np.abs(rays[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = np.cross(rays, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(rays, e1)
    return e1, e2


def wrap(a):
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


# =========================================================================== the observations
@dataclass
class Obs:
    """Every feature observation: keyframe k, camera c (index into the camera list), point p, its optical-frame unit
    ray, and the camera's focal length in pixels (the residuals' scale)."""
    k: np.ndarray
    c: np.ndarray
    p: np.ndarray
    ray: np.ndarray
    fpx: np.ndarray
    n_points: int

    def subset(self, keep) -> 'Obs':
        keep = np.asarray(keep)
        k, c, p = self.k[keep], self.c[keep], self.p[keep]
        used, p_new = np.unique(p, return_inverse=True)
        o = Obs(k, c, p_new, self.ray[keep], self.fpx[keep], len(used))
        o.point_ids = used
        return o


@dataclass
class Scale:
    kind: str                         # gnss | odometry | length | height
    gnss: np.ndarray | None = None    # (K, 3) local east-north-up metres per keyframe (nan: none)
    gnss_sigma: np.ndarray | None = None   # (K,) horizontal σ per fix (m)
    odo: np.ndarray | None = None     # (K-1,) distance travelled between consecutive keyframes (m)
    pair: tuple | None = None         # length: (cam index a, cam index b, metres); height: (cam index, metres)


# =========================================================================== the solver
class Problem:
    """Frame parameters f: the keyframe poses (x, y, z, yaw, pitch, roll) K x 6, the cameras (x, y, z, yaw, pitch,
    roll) C x 6 and, with GNSS, the antenna's lever arm (3) and the drive's place in east-north-up (yaw, east, north,
    up); and the points X (P x 3). Solved by Levenberg-Marquardt on the reduced camera system: the points are
    eliminated in every step (each couples only to its own observations: a Schur complement), the frame system
    (about 6 K + 6 C unknowns) is solved dense. Observation residuals are robust (Cauchy, by reweighting)."""

    def __init__(self, obs: Obs, poses0, cams0, points0, plan_cams, scale: Scale, st: DriveSettings,
                 ground=None, hold_ref_z=None, extras0=None, times=None):
        self.o, self.st, self.scale = obs, st, scale
        self.K, self.C, self.P = len(poses0), len(cams0), len(points0)
        self.plan = np.asarray(plan_cams, float)
        self.ground = np.zeros(self.P, bool) if ground is None else np.asarray(ground, bool)
        self.hold_ref_z = hold_ref_z          # (camera index, z): round 1 holds one camera's height
        self.gnss = scale.kind == 'gnss'
        # with the frames' times: the body's lean in turns, one unknown (degrees of roll per m/s² sideways), so a
        # drive that turns more one way than the other does not put the mean lean into every camera's roll
        self.times = None if times is None else np.asarray(times, float)
        self.lean = self.times is not None and len(self.times) == self.K
        n_ext = (7 if self.gnss else 0) + (1 if self.lean else 0)
        self.nf = 6 * self.K + 6 * self.C + n_ext
        f = np.concatenate([np.asarray(poses0, float).ravel(), np.asarray(cams0, float).ravel()])
        if n_ext:
            e0 = np.zeros(n_ext) if extras0 is None or len(extras0) != n_ext else np.asarray(extras0, float)
            f = np.concatenate([f, e0])
        self.f0 = f
        self.X0 = np.asarray(points0, float).copy()
        self.e1, self.e2 = tangent_basis(obs.ray)
        self.w = obs.fpx / st.sigma_px
        self.pairs = np.arange(self.K - 1)
        self.cov_f = None
        self.fun = None

    @property
    def nx(self):
        return self.nf + 3 * self.P

    def split_f(self, f):
        K, C = self.K, self.C
        return f[:6 * K].reshape(K, 6), f[6 * K:6 * K + 6 * C].reshape(C, 6), f[6 * K + 6 * C:]

    def split(self, x):
        """(poses, cams, points, extras) of a full parameter vector [f, X]."""
        poses, cams, ext = self.split_f(x[:self.nf])
        return poses, cams, x[self.nf:].reshape(self.P, 3), ext

    # ---- one observation's residual from its own pose, camera and point (vectorised over observations)
    def _res_obs(self, pose, cam, X, sel=slice(None)):
        Rk = rot_zyx_rad(pose[:, 3], pose[:, 4], pose[:, 5])
        Rc = rot_zyx_rad(cam[:, 3], cam[:, 4], cam[:, 5])
        Xv = np.einsum('nji,nj->ni', Rk, X - pose[:, :3])
        d = Xv - cam[:, :3]
        xo = np.einsum('ij,nkj,nk->ni', BODY_TO_OPTICAL, Rc, d)              # B2O @ Rc.T @ d
        ray, e1, e2, w = self.o.ray[sel], self.e1[sel], self.e2[sel], self.w[sel]
        dot = np.einsum('ni,ni->n', xo, ray)
        r1 = np.arctan2(np.einsum('ni,ni->n', xo, e1), dot) * w
        r2 = np.arctan2(np.einsum('ni,ni->n', xo, e2), dot) * w
        return np.stack([r1, r2], axis=1)

    def obs_res(self, f, X):
        poses, cams, _ = self.split_f(f)
        o = self.o
        return self._res_obs(poses[o.k], cams[o.c], X[o.p])

    def obs_jac(self, f, X, chunk=60000):
        """(r (N, 2), J_pose (N, 2, 6), J_cam (N, 2, 6), J_X (N, 2, 3)) by central differences per observation."""
        poses, cams, _ = self.split_f(f)
        o = self.o
        N = len(o.k)
        r = np.empty((N, 2))
        Jp = np.empty((N, 2, 6))
        Jc = np.empty((N, 2, 6))
        Jx = np.empty((N, 2, 3))
        h = 1e-6
        for a in range(0, N, chunk):
            sl = slice(a, min(N, a + chunk))
            P6, C6, Xp = poses[o.k[sl]], cams[o.c[sl]], X[o.p[sl]]
            r[sl] = self._res_obs(P6, C6, Xp, sl)
            for j in range(6):
                d = np.zeros(6)
                d[j] = h
                Jp[sl, :, j] = (self._res_obs(P6 + d, C6, Xp, sl) - self._res_obs(P6 - d, C6, Xp, sl)) / (2 * h)
                Jc[sl, :, j] = (self._res_obs(P6, C6 + d, Xp, sl) - self._res_obs(P6, C6 - d, Xp, sl)) / (2 * h)
            for j in range(3):
                d = np.zeros(3)
                d[j] = h
                Jx[sl, :, j] = (self._res_obs(P6, C6, Xp + d, sl) - self._res_obs(P6, C6, Xp - d, sl)) / (2 * h)
        return r, Jp, Jc, Jx

    # ---- the constraints on the frame parameters (no points)
    def cons_res(self, f):
        poses, cams, ext = self.split_f(f)
        st = self.st
        out = []
        a, b = self.pairs, self.pairs + 1
        d = poses[b, :3] - poses[a, :3]
        ym = poses[a, 3] + 0.5 * wrap(poses[b, 3] - poses[a, 3])
        Rm = rot_zyx_rad(ym, 0.5 * (poses[a, 4] + poses[b, 4]), 0.5 * (poses[a, 5] + poses[b, 5]))
        dv = np.einsum('nji,nj->ni', Rm, d)
        s = st.sigma_slip * np.linalg.norm(d, axis=1) + st.sigma_slip_m
        # sideways only: the body bobs on its springs, so "the rear axle never moves up or down" is not a rule to
        # lean on (on a straight drive it quietly moved every camera's x by decimetres); the road holds pitch and z
        out += [dv[:, 1] / s]
        lev = math.radians(st.sigma_level_deg)
        roll = poses[:, 5]
        if self.lean:
            roll = roll - math.radians(ext[-1]) * self.lateral_accel(poses)
        out += [poses[:, 2] / st.sigma_axle_z_m, poses[:, 4] / lev, roll / lev]
        out += [poses[0, :2] / 1e-3, np.atleast_1d(poses[0, 3]) / 1e-5]
        # a weak pull to the plan: nothing where the drive decides, the plan (and its stated error) where it cannot
        out += [((cams[:, :3] - self.plan[:, :3]) / st.sigma_plan_m).ravel(),
                (wrap(cams[:, 3:] - self.plan[:, 3:]) / math.radians(st.sigma_plan_deg)).ravel()]
        out += [np.atleast_1d((cams[:, 1].mean() - self.plan[:, 1].mean()) / 1e-3)]
        if self.hold_ref_z is not None:
            ci, z = self.hold_ref_z
            out += [np.atleast_1d((cams[ci, 2] - z) / 1e-3)]
        Rk = rot_zyx_rad(poses[:, 3], poses[:, 4], poses[:, 5])
        out += Problem._scale_res(self, poses, cams, Rk, ext)
        return np.concatenate(out)

    def lateral_accel(self, poses):
        """(K,) sideways acceleration at each keyframe, m/s² (speed times yaw rate, central differences)."""
        K = self.K
        k0 = np.clip(np.arange(K) - 1, 0, K - 1)
        k1 = np.clip(np.arange(K) + 1, 0, K - 1)
        dt = self.times[k1] - self.times[k0]
        ok = dt > 1e-6
        a = np.zeros(K)
        v = np.linalg.norm(poses[k1, :2] - poses[k0, :2], axis=1)
        yr = wrap(poses[k1, 3] - poses[k0, 3])
        a[ok] = v[ok] * yr[ok] / dt[ok] ** 2
        return a

    def cons_jac(self, f):
        """The constraints' Jacobian by central differences, column by column (they are cheap)."""
        r0 = self.cons_res(f)
        J = np.zeros((len(r0), self.nf))
        h = 1e-6
        # columns that touch the same rows only through their own keyframe/camera: perturb one at a time is simplest
        for j in range(self.nf):
            fp = f.copy()
            fp[j] += h
            fm = f.copy()
            fm[j] -= h
            J[:, j] = (self.cons_res(fp) - self.cons_res(fm)) / (2 * h)
        return r0, J

    def _scale_res(self, poses, cams, Rk, ext):
        sc, st = self.scale, self.st
        if sc.kind == 'gnss':
            lever, (th, tx, ty, tz) = ext[:3], ext[3:7]
            ok = np.isfinite(sc.gnss[:, 0])
            ant = poses[ok, :3] + np.einsum('nij,j->ni', Rk[ok], lever)
            c, s = math.cos(th), math.sin(th)
            e = np.c_[c * ant[:, 0] - s * ant[:, 1] + tx, s * ant[:, 0] + c * ant[:, 1] + ty, ant[:, 2] + tz]
            g = sc.gnss[ok]
            sig = sc.gnss_sigma[ok] if sc.gnss_sigma is not None else np.full(len(g), st.sigma_gnss_m)
            return [(e[:, 0] - g[:, 0]) / sig, (e[:, 1] - g[:, 1]) / sig, (e[:, 2] - g[:, 2]) / (sig + st.sigma_gnss_z_m)]
        if sc.kind == 'odometry':
            d = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
            ok = np.isfinite(sc.odo)
            return [(d[ok] - sc.odo[ok]) / (st.sigma_odo * np.maximum(sc.odo[ok], 0.05) + 0.003)]
        if sc.kind == 'length':
            a, b, m = sc.pair
            return [np.atleast_1d((np.linalg.norm(cams[a, :3] - cams[b, :3]) - m) / st.sigma_length_m)]
        if sc.kind == 'height':
            a, m = sc.pair
            return [np.atleast_1d((cams[a, 2] - m) / st.sigma_length_m)]
        return []

    # ---- cost
    @staticmethod
    def _rho(s):
        return np.log1p(s)                                          # Cauchy, scale 1 (residuals are in σ)

    def cost(self, f, X):
        r = self.obs_res(f, X)
        c = self.cons_res(f)
        g = X[self.ground, 2] / self.st.sigma_ground_m
        return float(np.sum(self._rho(np.sum(r * r, axis=1))) + 0.5 * (c @ c) + 0.5 * (g @ g))

    # ---- one Levenberg-Marquardt run
    def solve(self, max_iter=None, progress=None, cancel=None):
        from scipy.sparse import coo_matrix
        o, K, C, P = self.o, self.K, self.C, self.P
        nf = self.nf
        f, X = self.f0.copy(), self.X0.copy()
        lam = 1e-3
        cost = self.cost(f, X)
        sg2 = 1.0 / self.st.sigma_ground_m ** 2
        iters = max_iter or self.st.max_iter
        pose_cols = 6 * o.k[:, None] + np.arange(6)[None, :]
        cam_cols = 6 * K + 6 * o.c[:, None] + np.arange(6)[None, :]
        fcols = np.c_[pose_cols, cam_cols]                                  # (N, 12)
        for it in range(iters):
            if cancel is not None and cancel():
                raise Cancelled()
            r, Jp, Jc, Jx = self.obs_jac(f, X)
            s = np.sum(r * r, axis=1)
            wgt = 1.0 / (1.0 + s)                                           # Cauchy IRLS weights
            Jf = np.concatenate([Jp, Jc], axis=2)                           # (N, 2, 12)
            sw = np.sqrt(wgt)[:, None, None]
            Jfw, Jxw, rw = Jf * sw, Jx * sw, r * sw[:, :, 0]
            # H_ff from the observations: 12 x 12 blocks summed into the dense frame system
            Hb = np.einsum('nai,naj->nij', Jfw, Jfw)                        # (N, 12, 12)
            rows = np.repeat(fcols[:, :, None], 12, axis=2)
            cols = np.repeat(fcols[:, None, :], 12, axis=1)
            Hff = coo_matrix((Hb.ravel(), (rows.ravel(), cols.ravel())), shape=(nf, nf)).toarray()
            gf = np.zeros(nf)
            np.add.at(gf, fcols.ravel(), np.einsum('nai,na->ni', Jfw, rw).ravel())
            # the constraints
            rc, Jcons = self.cons_jac(f)
            Hff += Jcons.T @ Jcons
            gf += Jcons.T @ rc
            # the points: V (P, 3, 3), g_p, and E (nf x 3P)
            V = np.zeros((P, 3, 3))
            np.add.at(V, o.p, np.einsum('nai,naj->nij', Jxw, Jxw))
            gp = np.zeros((P, 3))
            np.add.at(gp, o.p, np.einsum('nai,na->ni', Jxw, rw))
            if self.ground.any():
                V[self.ground, 2, 2] += sg2
                gp[self.ground, 2] += X[self.ground, 2] * sg2
            Eb = np.einsum('nai,naj->nij', Jfw, Jxw)                        # (N, 12, 3)
            erows = np.repeat(fcols[:, :, None], 3, axis=2)
            ecols = np.repeat((3 * o.p[:, None] + np.arange(3)[None, :])[:, None, :], 12, axis=1)
            E = coo_matrix((Eb.ravel(), (erows.ravel(), ecols.ravel())), shape=(nf, 3 * P)).tocsr()
            while True:
                Hd = Hff + lam * np.diag(np.diag(Hff) + 1e-9)
                Vd = V + lam * (np.einsum('pii->pi', V)[:, :, None] * np.eye(3)[None] + 1e-9 * np.eye(3)[None])
                Vi = np.linalg.inv(Vd)
                Vis = _block_diag_csr(Vi)
                EVi = E @ Vis
                S = Hd - (EVi @ E.T).toarray()
                rhs = -gf + EVi @ gp.ravel()
                try:
                    df = np.linalg.solve(S, rhs)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                dX = -np.einsum('pij,pj->pi', Vi, gp + (E.T @ df).reshape(P, 3))
                f_new, X_new = f + df, X + dX
                c_new = self.cost(f_new, X_new)
                if c_new < cost:
                    f, X = f_new, X_new
                    rel = (cost - c_new) / max(cost, 1e-12)
                    cost = c_new
                    lam = max(lam / 3.0, 1e-7)
                    break
                lam *= 4.0
                if lam > 1e8:
                    rel = 0.0
                    break
            if progress:
                progress(it / iters, cost)
            if lam > 1e8 or rel < 1e-7:
                break
        self.cov_f = self._covariance(Hff, V, E)
        self.f, self.X = f, X
        self.fun = np.concatenate([self.obs_res(f, X).ravel(), self.cons_res(f)])
        return f, X

    @staticmethod
    def _covariance(Hff, V, E):
        """The frame parameters' covariance with the points marginalised, from the undamped reduced system. Computed so
        it does not depend on the numerics' small print: points whose own 3 x 3 block is near singular (rays almost
        parallel: they hold nothing) are left out of the Schur complement; the reduced matrix is scaled to a unit
        diagonal before it is inverted (its entries span some 20 orders of magnitude: the gauge's 1e-5 rad against
        decimetres of x); its eigenvalues are floored relative to the largest, so a figure the data does not hold
        comes out with a large error rather than none (a pseudo-inverse would give it zero)."""
        try:
            ev = np.linalg.eigvalsh(V)                                       # (P, 3), ascending
            ok = ev[:, 0] > 1e-9 * np.maximum(ev[:, 2], 1e-30)
            Vi = np.zeros_like(V)
            Vi[ok] = np.linalg.inv(V[ok])
            S = Hff - (E @ _block_diag_csr(Vi) @ E.T).toarray()
            S = 0.5 * (S + S.T)
            d = 1.0 / np.sqrt(np.maximum(np.diag(S), 1e-300))
            Ss = S * d[:, None] * d[None, :]
            w, U = np.linalg.eigh(Ss)
            w = np.maximum(w, max(float(w.max()), 1e-300) * 1e-12)
            return ((U / w) @ U.T) * d[:, None] * d[None, :]
        except (np.linalg.LinAlgError, ValueError):
            return None

    def x(self):
        return np.concatenate([self.f, self.X.ravel()])

    def obs_residuals(self, x=None):
        """Each observation's residual in pixels."""
        f, X = (self.f, self.X) if x is None else (x[:self.nf], x[self.nf:].reshape(self.P, 3))
        r = self.obs_res(f, X)
        return np.hypot(r[:, 0], r[:, 1]) * self.st.sigma_px


def _block_diag_csr(B):
    """(P, 3, 3) blocks -> a (3P, 3P) block-diagonal CSR matrix."""
    from scipy.sparse import csr_matrix
    P = len(B)
    indptr = np.arange(0, 9 * P + 1, 3)
    indices = (3 * np.arange(P)[:, None, None] + np.zeros((1, 3, 1), int) + np.arange(3)[None, None, :]).ravel()
    return csr_matrix((np.ascontiguousarray(B).reshape(-1), indices, indptr), shape=(3 * P, 3 * P))


# =========================================================================== triangulation
def triangulate(obs: Obs, poses, cams, min_angle_deg=1.0):
    """Each point from its rays (midpoint in the least-squares sense); nan where the rays are within min_angle_deg."""
    Rk = rot_zyx_rad(poses[:, 3], poses[:, 4], poses[:, 5])
    Rc = rot_zyx_rad(cams[:, 3], cams[:, 4], cams[:, 5])
    O2V = np.einsum('ckj,ij->cki', Rc, BODY_TO_OPTICAL)       # optical -> vehicle: Rc @ B2O.T
    dv = np.einsum('nij,nj->ni', O2V[obs.c], obs.ray)
    dw = np.einsum('nij,nj->ni', Rk[obs.k], dv)
    cw = poses[obs.k, :3] + np.einsum('nij,nj->ni', Rk[obs.k], cams[obs.c, :3])
    P = obs.n_points
    A = np.zeros((P, 3, 3))
    bvec = np.zeros((P, 3))
    M = np.eye(3)[None] - dw[:, :, None] * dw[:, None, :]
    np.add.at(A, obs.p, M)
    np.add.at(bvec, obs.p, np.einsum('nij,nj->ni', M, cw))
    X = np.full((P, 3), np.nan)
    ev = np.linalg.eigvalsh(A)
    ok = ev[:, 0] > (math.radians(min_angle_deg) ** 2) * 0.25
    X[ok] = np.linalg.solve(A[ok], bvec[ok][..., None])[..., 0]
    # in front of every camera that sees it
    if ok.any():
        v = X[obs.p] - cw
        behind = np.einsum('ni,ni->n', v, dw) <= 0.3
        bad = np.zeros(P, bool)
        np.logical_or.at(bad, obs.p, behind)
        X[bad] = np.nan
    return X


# =========================================================================== the road
def fit_ground(pts, poses, max_dist_m=25.0, thr_m=0.05, iters=400, seed=0):
    """The road's points: a plane through the lowest dense layer of points near the drive, by RANSAC. Returns (mask,
    (a, b, c) of z = a + b x + c y, slope in per cent)."""
    rng = np.random.default_rng(seed)
    P = len(pts)
    finite = np.isfinite(pts).all(axis=1)
    near = np.zeros(P, bool)
    if finite.any():
        from scipy.spatial import cKDTree
        tr = cKDTree(poses[:, :2])
        d, _ = tr.query(pts[finite, :2])
        near[np.nonzero(finite)[0]] = d < max_dist_m
    cand = np.nonzero(near & (pts[:, 2] < np.nanmedian(poses[:, 2]) + 0.6))[0] if near.any() else np.array([], int)
    if len(cand) < 12:
        return np.zeros(P, bool), (0.0, 0.0, 0.0), 0.0
    # the lowest dense layer: a histogram of heights, the first peak from below
    z = pts[cand, 2]
    lo, hi = np.percentile(z, 1), np.percentile(z, 60)
    best, best_n = None, 0
    Q = pts[cand]
    for _ in range(iters):
        s = Q[rng.choice(len(Q), 3, replace=False)]
        A = np.c_[np.ones(3), s[:, 0], s[:, 1]]
        try:
            coef = np.linalg.solve(A, s[:, 2])
        except np.linalg.LinAlgError:
            continue
        if math.hypot(coef[1], coef[2]) > 0.08 or not (lo - 0.2 <= coef[0] <= hi + 0.2):
            continue
        res = np.abs(Q[:, 2] - (coef[0] + coef[1] * Q[:, 0] + coef[2] * Q[:, 1]))
        n = int((res < thr_m).sum())
        if n > best_n:
            best, best_n = coef, n
    if best is None:
        return np.zeros(P, bool), (0.0, 0.0, 0.0), 0.0
    res = np.abs(Q[:, 2] - (best[0] + best[1] * Q[:, 0] + best[2] * Q[:, 1]))
    inl = res < thr_m
    A = np.c_[np.ones(inl.sum()), Q[inl, 0], Q[inl, 1]]
    coef = np.linalg.lstsq(A, Q[inl, 2], rcond=None)[0]
    mask = np.zeros(P, bool)
    mask[cand[inl]] = True
    return mask, tuple(float(c) for c in coef), 100.0 * math.hypot(coef[1], coef[2])


# =========================================================================== the drive's shape
def drive_figures(poses) -> dict:
    """What the drive gives the solve: travel, turning both ways, straight stretches."""
    d = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
    dyaw = np.degrees(wrap(np.diff(poses[:, 3])))
    rate = dyaw / np.maximum(d, 1e-3)                              # deg per metre
    straight = np.abs(rate) < 1.0
    return {'travel_m': round(float(d.sum()), 1),
            'left_deg': round(float(dyaw[dyaw > 0].sum()), 1), 'right_deg': round(float(-dyaw[dyaw < 0].sum()), 1),
            'straight_m': round(float(d[straight].sum()), 1), 'keyframes': int(len(poses))}


def advice(fig: dict, ground_pts: int, slope_pct: float) -> list:
    """What the drive lacked, as findings."""
    out = []
    if fig['left_deg'] < 90 or fig['right_deg'] < 90:
        out.append({'severity': 'serious', 'kind': 'turns',
                    'message': f'The drive turned {fig["left_deg"]:.0f}° left and {fig["right_deg"]:.0f}° right: '
                               'turn at least a quarter circle each way (a figure of eight) so the rear axle, and so '
                               'each camera\'s x, is found.'})
    if fig['straight_m'] < 8:
        out.append({'severity': 'warning', 'kind': 'straight',
                    'message': f'Only {fig["straight_m"]:.0f} m driven straight: a straight stretch of 10 m or more '
                               'pins the vehicle\'s heading (each camera\'s yaw) best.'})
    if ground_pts < 150:
        out.append({'severity': 'serious', 'kind': 'road',
                    'message': f'Only {ground_pts} points found on the road: each camera\'s height is weakly held. '
                               'Drive where the road has texture (markings, asphalt grain) in daylight.'})
    if slope_pct > 1.5:
        out.append({'severity': 'warning', 'kind': 'slope',
                    'message': f'The road points lie on a {slope_pct:.1f} % slope: the solve takes the road as flat, '
                               'so pitch and height carry part of it. Use a flat car park.'})
    return out


# =========================================================================== results
@dataclass
class CameraFix:
    tag: str
    uid: str
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    sigma_mm: tuple = (0.0, 0.0, 0.0)
    sigma_deg: tuple = (0.0, 0.0, 0.0)
    plan: tuple = (0.0,) * 6
    observations: int = 0
    rms_px: float = 0.0
    split_mm: float | None = None      # the largest change of x, y, z between the two halves of the drive
    split_deg: float | None = None

    def pose(self):
        return (self.x, self.y, self.z, self.yaw, self.pitch, self.roll)

    def delta(self):
        return tuple(a - b for a, b in zip(self.pose(), self.plan))


@dataclass
class DriveResult:
    cameras: list
    scale: str
    rms_px: float
    figures: dict
    ground_points: int
    slope_pct: float
    antenna: tuple | None = None       # GNSS antenna in the vehicle frame (m)
    antenna_sigma_mm: tuple | None = None
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    trajectory: np.ndarray | None = None   # (K, 6) vehicle poses (x, y, z m; yaw, pitch, roll deg)
    points: int = 0
    observations: int = 0
    seconds: float = 0.0
    variant_uid: str = ''

    def to_dict(self) -> dict:
        cams = []
        for c in self.cameras:
            d = asdict(c)
            d['delta'] = [round(v, 4) for v in c.delta()]
            cams.append(d)
        return {'schema': SCHEMA, 'scale': self.scale, 'rms_px': round(self.rms_px, 3), 'figures': self.figures,
                'ground_points': self.ground_points, 'slope_pct': round(self.slope_pct, 2),
                'antenna': None if self.antenna is None else [round(v, 4) for v in self.antenna],
                'antenna_sigma_mm': self.antenna_sigma_mm, 'cameras': cams, 'findings': self.findings,
                'notes': self.notes, 'points': self.points, 'observations': self.observations,
                'seconds': round(self.seconds, 1),
                'trajectory': None if self.trajectory is None else np.round(self.trajectory, 4).tolist()}


def solve_observations(obs: Obs, tags, uids, plan_cams, poses0, scale: Scale, st: DriveSettings | None = None,
                       cams0=None, extras0=None, progress=None, cancel=None, covariance=True, times=None) -> tuple:
    """The solve on given observations (the tracks already built): (DriveResult, solution dict). plan_cams: (C, 6)
    x, y, z (m), yaw, pitch, roll (deg) of the plan; poses0: (K, 6) the vehicle's poses to start from (x, y, z m,
    yaw, pitch, roll rad)."""
    t0 = time.perf_counter()
    st = st or DriveSettings()
    plan = np.asarray(plan_cams, float).copy()
    cams = plan.copy() if cams0 is None else np.asarray(cams0, float).copy()
    cams[:, 3:] = np.radians(cams[:, 3:])
    plan_rad = plan.copy()
    plan_rad[:, 3:] = np.radians(plan_rad[:, 3:])
    poses = np.asarray(poses0, float).copy()

    def stop():
        if cancel is not None and cancel():
            raise Cancelled()

    def prog(f, text):
        if progress:
            progress(f, text)

    # round 0: points from the starting poses; drop observations of points that do not triangulate
    X = triangulate(obs, poses, cams)
    good_pts = np.isfinite(X).all(axis=1)
    o = obs.subset(good_pts[obs.p])
    X = X[o.point_ids]
    stop()
    ext = extras0
    if scale.kind == 'gnss' and ext is None:
        ext = _gnss_align(poses, scale)[:7]
        if times is not None:
            ext = np.r_[ext, 0.0]
    # round 1: one camera's height held at the plan (the road is not yet known), no road points
    ref = int(np.argmax(np.bincount(o.c, minlength=len(cams))))
    prog(0.15, 'solving the rig and the drive')
    pr = Problem(o, poses, cams, X, plan_rad, scale, st, hold_ref_z=(ref, plan_rad[ref, 2]), extras0=ext,
                 times=times)
    f, X = pr.solve(cancel=cancel)
    poses, cams, ext = pr.split_f(f)
    # drop the observations far off, then find the road
    keep = pr.obs_residuals() < max(4.0 * st.sigma_px, 3.0)
    o2 = o.subset(keep)
    X2 = X[o2.point_ids]
    ground, plane, slope = fit_ground(X2, poses)
    prog(0.5, 'the road and the cameras\' heights')
    pr2 = Problem(o2, poses, cams, X2, plan_rad, scale, st, ground=ground, extras0=ext if len(ext) else None,
                  times=times)
    f, X = pr2.solve(cancel=cancel)
    poses, cams, ext = pr2.split_f(f)
    # final: once more without round 2's outliers, the road found again
    keep = pr2.obs_residuals() < max(4.0 * st.sigma_px, 3.0)
    o3 = o2.subset(keep)
    X3 = X[o3.point_ids]
    g3, plane, slope = fit_ground(X3, poses)
    prog(0.75, 'the final solve')
    pr3 = Problem(o3, poses, cams, X3, plan_rad, scale, st, ground=g3, extras0=ext if len(ext) else None,
                  times=times)
    f, X = pr3.solve(cancel=cancel)
    poses, cams, ext = pr3.split_f(f)
    rpx = pr3.obs_residuals()
    rms = float(np.sqrt(np.mean(rpx ** 2)))
    cam_sd = np.zeros((len(cams), 6))
    extra_sd = None
    if covariance and pr3.cov_f is not None:
        # the residuals' own spread (robust: the outliers left are down-weighted, not counted)
        r = pr3.obs_res(f, X).ravel()
        s_eff = max(1.4826 * float(np.median(np.abs(r))), 1e-6)
        sd = np.sqrt(np.clip(np.diag(pr3.cov_f), 0, None)) * s_eff
        K = pr3.K
        cam_sd = sd[6 * K:6 * K + 6 * len(cams)].reshape(len(cams), 6)
        extra_sd = sd[6 * K + 6 * len(cams):]
    fixes = []
    for i, tag in enumerate(tags):
        sel = o3.c == i
        fixes.append(CameraFix(tag=tag, uid=uids[i], x=float(cams[i, 0]), y=float(cams[i, 1]), z=float(cams[i, 2]),
                               yaw=math.degrees(cams[i, 3]), pitch=math.degrees(cams[i, 4]),
                               roll=math.degrees(cams[i, 5]),
                               sigma_mm=tuple(round(1000 * v, 2) for v in cam_sd[i, :3]),
                               sigma_deg=tuple(round(math.degrees(v), 4) for v in cam_sd[i, 3:]),
                               plan=tuple(float(v) for v in plan[i]), observations=int(sel.sum()),
                               rms_px=float(np.sqrt(np.mean(rpx[sel] ** 2))) if sel.any() else 0.0))
    fig = drive_figures(poses)
    gp = int(g3.sum())
    # x needs turns: only in a turn does the rear axle stand out as the one point moving along the heading. Without
    # them the solve still returns a standard error for x, but it rests on the assumptions (the body level, the
    # road flat) rather than on the drive, and can be several times too small: x is the plan's, with the plan's error
    unturned = fig['left_deg'] + fig['right_deg'] < 90.0
    if unturned:
        for f in fixes:
            f.sigma_mm = (max(f.sigma_mm[0], round(1000 * st.sigma_plan_m, 1)),) + tuple(f.sigma_mm[1:])
    res = DriveResult(cameras=fixes, scale=scale.kind, rms_px=rms, figures=fig, ground_points=gp, slope_pct=slope,
                      points=int(o3.n_points), observations=int(len(o3.k)))
    if scale.kind == 'gnss':
        res.antenna = tuple(float(v) for v in ext[:3])
        if extra_sd is not None and len(extra_sd) >= 3:
            res.antenna_sigma_mm = tuple(round(1000 * v, 1) for v in extra_sd[:3])
    traj = poses.copy()
    traj[:, 3:] = np.degrees(traj[:, 3:])
    res.trajectory = traj
    if pr3.lean:
        res.notes.append(f'The body leans {abs(float(ext[-1])):.2f}° per m/s² sideways in the turns (solved with the '
                         'rig, so the drive\'s turns need not balance).')
    res.findings = advice(fig, gp, slope)
    if unturned:
        res.notes.append(f'x is the plan\'s (± {1000 * st.sigma_plan_m:.0f} mm): the drive turned '
                         f'{fig["left_deg"] + fig["right_deg"]:.0f}° in all, and only turns tell where the rear axle is.')
    res.seconds = time.perf_counter() - t0
    return res, {'poses': poses, 'cams': cams, 'points': X, 'obs': o3, 'ground': g3, 'extras': ext,
                 'problem': pr3}


def _gnss_align(poses, scale: Scale) -> np.ndarray:
    """The east-north-up placement (yaw, x, y, z) of the starting poses that best fits the GNSS fixes (lever arm 0)."""
    ok = np.isfinite(scale.gnss[:, 0])
    a = poses[ok, :2]
    b = scale.gnss[ok, :2]
    if len(a) < 2:
        return np.zeros(7)
    ac, bc = a - a.mean(0), b - b.mean(0)
    H = ac.T @ bc
    th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    c, s = math.cos(th), math.sin(th)
    Rz = np.array([[c, -s], [s, c]])
    t = b.mean(0) - Rz @ a.mean(0)
    tz = float(np.nanmedian(scale.gnss[ok, 2] - poses[ok, 2]))
    return np.r_[0.0, 0.0, 0.0, th, t[0], t[1], tz]


# =========================================================================== reading a drive
@dataclass
class DriveFrames:
    """Synchronised frames: K keyframes, each with a grey image per camera tag (None where that camera had none)."""
    tags: list
    times: np.ndarray                       # (K,) s
    images: dict                            # tag -> [grey (h, w) uint8 or None] * K
    sizes: dict                             # tag -> (w, h) as recorded
    pos: np.ndarray | None = None           # (K, 3) odometry or GNSS (east-north-up m) positions, nan where none
    motion: str = 'frames'                  # 'odometry' | 'GNSS' | 'frames'
    source: str = ''
    notes: list = field(default_factory=list)


def read_drive(project, variant, path, st: DriveSettings, overrides=None, progress=None, cancel=None) -> DriveFrames:
    """Frames of every camera at the same instants, from a recording core.asbuilt reads (a ROS 2 bag, a nuScenes
    folder or a folder of images per camera), with the vehicle's positions when it has odometry or GNSS."""
    from . import asbuilt as AB
    sc = AB.scan_recording(path, frames=st.frames, min_motion_m=st.min_motion_m, progress=progress, cancel=cancel)
    if sc is None:
        raise Cancelled()
    m = AB.mapping_for(variant, sc, overrides or {})
    by_tag = {}
    for stream, tag in m.items():
        ss = sc.streams.get(stream)
        if ss is not None and ss.frames and tag not in by_tag:
            by_tag[tag] = ss
    tags = [c.tag for c in variant.cameras if c.visible and c.tag in by_tag]
    if len(tags) < 1:
        raise ValueError('no camera of the variant is in the recording (name the streams after the cameras\' tags)')
    ref = max(tags, key=lambda t: len(by_tag[t].frames))
    times = np.array([f.t_s for f in by_tag[ref].frames])
    images = {t: [] for t in tags}
    sizes = {t: by_tag[t].size for t in tags}
    tol = 0.06
    for t in tags:
        ft = np.array([f.t_s for f in by_tag[t].frames])
        for tk in times:
            j = int(np.argmin(np.abs(ft - tk))) if len(ft) else -1
            images[t].append(by_tag[t].frames[j].grey if j >= 0 and abs(ft[j] - tk) <= tol else None)
    pos = None
    motion = 'frames'
    if sc.motion in ('odometry', 'GNSS'):
        pos = np.array([f.pos if f.pos is not None else (np.nan,) * 3 for f in by_tag[ref].frames], float)
        motion = sc.motion
    return DriveFrames(tags, times, images, sizes, pos, motion, sc.source, list(sc.notes))


# =========================================================================== features and tracks
def _intr_for(project, cam, size):
    from .lens import resolve
    from .sensor_modes import module_for_images
    mod = module_for_images(project.module_for(cam), *size) if size else project.module_for(cam)
    return resolve(mod, project.lens_for(cam))


class _Uf:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        r = a
        while p[r] != r:
            r = p[r]
        while p[a] != r:
            p[a], a = r, p[a]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _essential_inliers(ra, rb, thr_px, f_px, seed=0):
    """Inliers of an essential matrix between two ray sets (both in front: z > 0.2), RANSAC on normalised points."""
    import cv2
    ok = (ra[:, 2] > 0.2) & (rb[:, 2] > 0.2)
    inl = np.zeros(len(ra), bool)
    if ok.sum() < 8:
        return inl, None, None
    a = ra[ok, :2] / ra[ok, 2:3]
    b = rb[ok, :2] / rb[ok, 2:3]
    cv2.setRNGSeed(seed)
    E, mk = cv2.findEssentialMat(a, b, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999,
                                 threshold=thr_px / f_px)
    if E is None or mk is None or E.shape != (3, 3):
        return inl, None, None
    mk = mk.ravel().astype(bool)
    _, R, t, mk2 = cv2.recoverPose(E, a, b, focal=1.0, pp=(0.0, 0.0), mask=mk.astype(np.uint8).copy())
    sel = np.nonzero(ok)[0]
    inl[sel] = mk
    return inl, R, t


def build_observations(project, variant, frames: DriveFrames, engine, st: DriveSettings, progress=None, cancel=None):
    """Features in every image (SIFT inside the lens circle, off the planned body and off whatever stays still while
    the vehicle moves), matched along each camera's frames and between cameras that overlap, joined into tracks.
    Returns (Obs, cams (the variant's cameras in the frames' tag order), intrinsics, pair stats)."""
    import cv2
    from . import asbuilt as AB
    from .pan_calib import sift_offset, _rootsift, match
    cams = [next(c for c in variant.cameras if c.tag == t) for t in frames.tags]
    K = len(frames.times)
    sift = cv2.SIFT_create(nfeatures=st.features * 2)
    off = sift_offset()
    feats = {}                              # (k, ci) -> (pts full-res (n, 2), rays (n, 3), desc)
    intrs = []
    for ci, cam in enumerate(cams):
        size = frames.sizes.get(cam.tag) or None
        intr = _intr_for(project, cam, size)
        intrs.append(intr)
        imgs = frames.images[cam.tag]
        first = next((g for g in imgs if g is not None), None)
        if first is None:
            continue
        ha, wa = first.shape[:2]
        body, circle, _ = AB.sim_mask(project, cam, intr, (ha, wa), engine) if engine is not None else \
            (np.zeros((ha, wa), bool), np.ones((ha, wa), bool), None)
        grow = max(3, int(0.012 * wa))
        body = cv2.dilate(body.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
        valid = circle & ~body
        # a little inside the lens circle's rim
        valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        sx, sy = wa / intr.width, ha / intr.height
        for k, g in enumerate(imgs):
            if cancel is not None and cancel():
                raise Cancelled()
            if g is None:
                continue
            kps, desc = sift.detectAndCompute(g, (valid * 255).astype(np.uint8))
            if desc is None or not kps:
                continue
            xy = np.array([q.pt for q in kps], float)
            resp = np.array([q.response for q in kps], float)
            cell = (np.minimum((xy[:, 1] / ha * 8).astype(int), 7) * 8 + np.minimum((xy[:, 0] / wa * 8).astype(int), 7))
            order = np.lexsort((-resp, cell))
            rank = np.zeros(len(xy), int)
            scc = cell[order]
            start = np.r_[0, np.flatnonzero(np.diff(scc)) + 1]
            for s0, e0 in zip(start, np.r_[start[1:], len(scc)]):
                rank[order[s0:e0]] = np.arange(e0 - s0)
            keep = np.lexsort((-resp, rank))[:st.features]
            xs = xy[keep] - off
            u = (xs[:, 0] + 0.5) / sx - 0.5
            v = (xs[:, 1] + 0.5) / sy - 0.5
            rays, th = intr.unproject(u, v)
            fine = th <= intr.max_theta
            feats[(k, ci)] = (np.c_[u, v][fine], rays[fine], _rootsift(desc[keep][fine]))
        if progress:
            progress(0.3 * (ci + 1) / len(cams), f'features of {cam.tag}')
    # node ids
    base = {}
    n = 0
    for key in sorted(feats):
        base[key] = n
        n += len(feats[key][0])
    uf = _Uf(n)
    static_nodes = np.zeros(n, bool)
    stats = {'temporal': 0, 'cross': 0}
    # along each camera's frames: the next and the one after
    for ci, cam in enumerate(cams):
        for k in range(K):
            for dk in (1, 2):
                a, b = (k, ci), (k + dk, ci)
                if a not in feats or b not in feats:
                    continue
                pa, ra, da = feats[a]
                pb, rb, db = feats[b]
                mm = match(da, db, st.ratio)
                if len(mm) < 12:
                    continue
                flow = np.hypot(*(pa[mm[:, 0]] - pb[mm[:, 1]]).T)
                still = flow < 0.75
                moving = np.median(flow) > 5.0
                inl, _, _ = _essential_inliers(ra[mm[:, 0]], rb[mm[:, 1]], 1.5, intrs[ci].f_px, seed=k)
                if moving:
                    static_nodes[base[a] + mm[still, 0]] = True
                    inl &= ~still
                for i, j in mm[inl]:
                    uf.union(base[a] + i, base[b] + j)
                stats['temporal'] += int(inl.sum())
        if progress:
            progress(0.3 + 0.4 * (ci + 1) / len(cams), f'matching along {cam.tag}')
    # between cameras whose fields overlap, at the same instant: the matches of all keyframes pooled, one RANSAC
    from .lens import resolve  # noqa: F401  (resolve is used through _intr_for)
    W2O = [BODY_TO_OPTICAL @ rot_zyx_rad(*np.radians([c.yaw, c.pitch, c.roll])).T for c in cams]
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            ax_i = W2O[i].T @ np.array([0, 0, 1.0])
            ax_j = W2O[j].T @ np.array([0, 0, 1.0])
            half = math.degrees(intrs[i].max_theta) + math.degrees(intrs[j].max_theta)
            if math.degrees(math.acos(float(np.clip(ax_i @ ax_j, -1, 1)))) > 0.9 * half:
                continue
            pool_a, pool_b, nodes = [], [], []
            for k in range(K):
                a, b = (k, i), (k, j)
                if a not in feats or b not in feats:
                    continue
                mm = match(feats[a][2], feats[b][2], st.ratio)
                if not len(mm):
                    continue
                pool_a.append(feats[a][1][mm[:, 0]])
                pool_b.append(feats[b][1][mm[:, 1]])
                nodes.append(np.c_[base[a] + mm[:, 0], base[b] + mm[:, 1]])
            if not nodes:
                continue
            A, Bv, Nd = np.vstack(pool_a), np.vstack(pool_b), np.vstack(nodes)
            # the plan's relative pose, as a check of the pooled RANSAC (a far-off answer is a wrong set of matches)
            Ra = W2O[j] @ W2O[i].T
            Aj = A @ Ra.T                              # i's rays turned into j's frame by the plan
            ang = np.degrees(np.arccos(np.clip(np.einsum('ni,ni->n', Aj, Bv), -1, 1)))
            near = ang < 25.0                          # the same direction within the plan's error and parallax
            if near.sum() < 15:
                continue
            inl, R, _ = _essential_inliers(A[near], Bv[near], 2.0, min(intrs[i].f_px, intrs[j].f_px))
            if R is None:
                continue
            dR = math.degrees(float(np.linalg.norm(_rotvec(R @ Ra.T))))
            if dR > 8.0:
                continue
            sel = np.nonzero(near)[0][inl]
            for a_, b_ in Nd[sel]:
                uf.union(a_, b_)
            stats['cross'] += int(len(sel))
    # tracks: the connected components; an image seen twice in one track drops the track
    roots = np.array([uf.find(i) for i in range(n)])
    kc = np.empty((n, 2), int)
    for key, b0 in base.items():
        cnt = len(feats[key][0])
        kc[b0:b0 + cnt] = key
    rays = np.vstack([feats[key][1] for key in sorted(feats)]) if feats else np.zeros((0, 3))
    bad_root = np.zeros(n, bool)
    img_id = kc[:, 0] * len(cams) + kc[:, 1]
    order = np.lexsort((img_id, roots))
    r_s, i_s = roots[order], img_id[order]
    dup = (np.diff(r_s) == 0) & (np.diff(i_s) == 0)
    bad_root[r_s[1:][dup]] = True
    bad_root[roots[static_nodes]] = True
    size = np.bincount(roots, minlength=n)
    keep = (size[roots] >= 3) & ~bad_root[roots]
    idx = np.nonzero(keep)[0]
    _, pid = np.unique(roots[idx], return_inverse=True)
    fpx = np.array([intrs[c].f_px for c in kc[idx, 1]])
    o = Obs(kc[idx, 0], kc[idx, 1], pid, rays[idx], fpx, int(pid.max() + 1) if len(pid) else 0)
    stats['tracks'] = o.n_points
    stats['observations'] = len(idx)
    return o, cams, intrs, stats


def _rotvec(R):
    from .mathutil import matrix_to_rotvec
    return matrix_to_rotvec(R)


# =========================================================================== the starting poses
def poses_from_positions(pos, step_min=0.05) -> np.ndarray:
    """(K, 6) starting poses from positions (GNSS or odometry): heading along the motion, level, on the road; the first
    pose moved to the origin with heading 0."""
    P = np.asarray(pos, float)[:, :2].copy()
    K = len(P)
    ok = np.isfinite(P).all(axis=1)
    if ok.sum() < 2:
        raise ValueError('too few positions to start from')
    idx = np.arange(K)
    for d in range(2):
        P[:, d] = np.interp(idx, idx[ok], P[ok, d])
    yaw = np.zeros(K)
    for k in range(K):
        a, b = max(0, k - 2), min(K - 1, k + 2)
        v = P[b] - P[a]
        yaw[k] = math.atan2(v[1], v[0]) if np.linalg.norm(v) > step_min else (yaw[k - 1] if k else 0.0)
    yaw = np.unwrap(yaw)
    c, s = math.cos(-yaw[0]), math.sin(-yaw[0])
    Q = (P - P[0]) @ np.array([[c, -s], [s, c]]).T
    out = np.zeros((K, 6))
    out[:, :2] = Q
    out[:, 3] = yaw - yaw[0]
    return out


def poses_from_images(obs: Obs, cams_plan, K, step_guess=0.5) -> np.ndarray:
    """(K, 6) starting poses from the images alone: each step's turn from the cameras' own relative rotations (the
    essential matrices of the matched rays, turned into the vehicle frame by the plan), its direction from the
    cameras' translations, its length from the road below each camera (the plane at the plan's height)."""
    import cv2
    C = len(cams_plan)
    O2V = [rot_zyx_rad(*np.radians(c[3:])) @ BODY_TO_OPTICAL.T for c in cams_plan]
    poses = np.zeros((K, 6))
    yaw = 0.0
    pos = np.zeros(2)
    lengths = []
    # rays of each (k, c) by point id, for the pairs k, k+1
    key = obs.k * C + obs.c
    order = np.argsort(key, kind='stable')
    ks, starts = np.unique(key[order], return_index=True)
    ends = np.r_[starts[1:], len(order)]
    where = {int(kk): order[s:e] for kk, s, e in zip(ks, starts, ends)}
    steps = []
    for k in range(K - 1):
        turns, dirs, lens = [], [], []
        for c in range(C):
            ia, ib = where.get(k * C + c), where.get((k + 1) * C + c)
            if ia is None or ib is None:
                continue
            common, xa, xb = np.intersect1d(obs.p[ia], obs.p[ib], return_indices=True)
            if len(common) < 15:
                continue
            ra, rb = obs.ray[ia[xa]], obs.ray[ib[xb]]
            ok = (ra[:, 2] > 0.2) & (rb[:, 2] > 0.2)
            if ok.sum() < 12:
                continue
            a = ra[ok, :2] / ra[ok, 2:3]
            b = rb[ok, :2] / rb[ok, 2:3]
            E, mk = cv2.findEssentialMat(a, b, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999,
                                         threshold=2e-3)
            if E is None or E.shape != (3, 3):
                continue
            _, R, t, _ = cv2.recoverPose(E, a, b, focal=1.0, pp=(0.0, 0.0), mask=mk)
            # x_b = R x_a + t (camera a -> camera b); the camera turned by R.T in its own frame
            Rv = O2V[c] @ R.T @ O2V[c].T
            turns.append(math.atan2(Rv[1, 0], Rv[0, 0]))
            tv = -(O2V[c] @ (R.T @ t.ravel()))                 # the camera's motion in the vehicle frame (unit)
            dirs.append(tv / max(np.linalg.norm(tv), 1e-9))
            # the road: rays below the horizon in the vehicle frame, the plane at the plan's height
            dv_a = (O2V[c] @ ra.T).T
            dv_b = (O2V[c] @ rb.T).T
            g = (dv_a[:, 2] < -0.25) & (dv_b[:, 2] < -0.25)
            if g.sum() >= 8 and turns:
                h = cams_plan[c][2]
                cpos = np.asarray(cams_plan[c][:3], float)
                Pa = cpos + dv_a[g] * (h / -dv_a[g, 2:3])           # the road point in vehicle frame a
                Pb = cpos + dv_b[g] * (h / -dv_b[g, 2:3])           # ... and in frame b
                ty = turns[-1]
                Rab = np.array([[math.cos(ty), -math.sin(ty)], [math.sin(ty), math.cos(ty)]])
                t_ab = Pa[:, :2] - Pb[:, :2] @ Rab.T                # frame b's origin in frame a: P_a = R P_b + t
                lens.append(float(np.linalg.norm(np.median(t_ab, axis=0))))
        dyaw = float(np.median(turns)) if turns else 0.0
        if dirs:
            dvec = np.median(np.array(dirs), axis=0)
            heading = math.atan2(dvec[1], dvec[0]) if abs(dvec[0]) + abs(dvec[1]) > 0.1 else 0.0
            if abs(heading) > math.pi / 2:            # reversing is not a calibration drive's; take it as forward
                heading = 0.0
        else:
            heading = 0.0
        L = float(np.median(lens)) if lens else (np.median(lengths) if lengths else step_guess)
        lengths.append(L)
        steps.append((dyaw, heading, L))
        h_abs = yaw + 0.5 * dyaw
        pos = pos + L * np.array([math.cos(h_abs), math.sin(h_abs)])
        yaw += dyaw
        poses[k + 1, :2] = pos
        poses[k + 1, 3] = yaw
    return poses


# =========================================================================== the whole run
def scale_for(spec: str, frames: DriveFrames, tags, st: DriveSettings) -> Scale:
    """The scale of the solve from the settings and what the recording has."""
    kind, arg = parse_scale(spec)
    if kind == 'auto':
        kind = {'GNSS': 'gnss', 'odometry': 'odometry'}.get(frames.motion)
        if kind is None:
            raise ValueError('The recording has no GNSS fixes or odometry to give the scale: give one measured length '
                             '(--drive-scale length:F-R=1.900, between two lenses) or a lens\'s height above the floor '
                             '(--drive-scale height:F=1.827).')
    if kind in ('gnss', 'odometry'):
        want = 'GNSS' if kind == 'gnss' else 'odometry'
        if frames.motion != want or frames.pos is None:
            raise ValueError(f'The recording has no {want} for the scale (it has: {frames.motion}).')
        if kind == 'gnss':
            return Scale('gnss', gnss=frames.pos.copy(), gnss_sigma=np.full(len(frames.pos), st.sigma_gnss_m))
        return Scale('odometry', odo=np.linalg.norm(np.diff(frames.pos, axis=0), axis=1))
    if kind == 'length':
        a, b, m = arg
        if a not in tags or b not in tags:
            raise ValueError(f'{a} and {b}: both must be cameras of the drive ({", ".join(tags)})')
        return Scale('length', pair=(tags.index(a), tags.index(b), m))
    a, m = arg
    if a not in tags:
        raise ValueError(f'{a} is not a camera of the drive ({", ".join(tags)})')
    return Scale('height', pair=(tags.index(a), m))


def _plan_of(cams):
    return np.array([[c.x, c.y, c.z, c.yaw, c.pitch, c.roll] for c in cams], float)


def run(project, source, settings: DriveSettings | None = None, variant=None, engine=None, frames=None,
        overrides=None, progress=None, cancel=None) -> DriveResult:
    """Each camera's pose on the vehicle from a drive: a recording (a ROS 2 bag, a nuScenes folder, a folder of images
    per camera) or frames already read (DriveFrames). The variant's cameras are the plan the solve starts from."""
    t0 = time.perf_counter()
    st = settings or DriveSettings()
    variant = variant or project.variant
    if engine is None:
        from .analysis import Engine
        engine = Engine()

    def prog(f, text):
        if progress:
            progress(f, text)

    if frames is None:
        prog(0.0, 'reading the drive')
        frames = read_drive(project, variant, source, st, overrides, cancel=cancel)
    prog(0.05, 'features and tracks')
    obs, cams, intrs, stats = build_observations(project, variant, frames, engine, st,
                                                 progress=lambda f, t: prog(0.05 + 0.3 * f, t), cancel=cancel)
    if obs.n_points < 50:
        raise ValueError(f'Only {obs.n_points} scene points were tracked: drive where there is texture and parked '
                         'cars or buildings within 3 to 40 m, in daylight.')
    tags = [c.tag for c in cams]
    scale = scale_for(st.scale, frames, tags, st)
    plan = _plan_of(cams)
    K = len(frames.times)
    if frames.pos is not None and np.isfinite(frames.pos).all(axis=1).sum() >= max(3, K // 2):
        poses0 = poses_from_positions(frames.pos)
        start = f'the {frames.motion} positions'
    else:
        poses0 = poses_from_images(obs, plan, K)
        start = 'the images (visual odometry)'
    prog(0.4, 'solving')
    res, sol = solve_observations(obs, tags, [c.uid for c in cams], plan, poses0, scale, st,
                                  progress=lambda f, t: prog(0.4 + 0.45 * f, t), cancel=cancel, times=frames.times)
    if st.split_check and K >= 40:
        prog(0.86, 'each half of the drive')
        halves = []
        # alternate frames, not the first and the second half: a figure of eight's halves turn opposite ways
        for part in (np.arange(K) % 2 == 0, np.arange(K) % 2 == 1):
            keep = part[obs.k]
            o_h = obs.subset(keep)
            o_h.k = np.searchsorted(np.nonzero(part)[0], o_h.k)
            p0 = sol['poses'][part].copy()
            p0[:, :2] -= p0[0, :2]
            c, s = math.cos(-p0[0, 3]), math.sin(-p0[0, 3])
            p0[:, :2] = p0[:, :2] @ np.array([[c, -s], [s, c]]).T
            p0[:, 3] -= p0[0, 3]
            sc_h = _scale_part(scale, part)
            try:
                r_h, _ = solve_observations(o_h, tags, [c.uid for c in cams], plan, p0, sc_h, st,
                                            cams0=np.c_[sol['cams'][:, :3], np.degrees(sol['cams'][:, 3:])],
                                            covariance=False, cancel=cancel, times=frames.times[part])
                halves.append(r_h)
            except (ValueError, np.linalg.LinAlgError):
                halves = []
                break
        if len(halves) == 2:
            for i, cf in enumerate(res.cameras):
                a, b = np.array(halves[0].cameras[i].pose()), np.array(halves[1].cameras[i].pose())
                cf.split_mm = round(1000 * float(np.max(np.abs(a[:3] - b[:3]))), 1)
                cf.split_deg = round(float(np.max(np.abs(a[3:] - b[3:]))), 3)
    res.notes += [f'{stats["tracks"]} scene points tracked, {stats["observations"]} observations ({stats["temporal"]} '
                  f'matches along each camera, {stats["cross"]} between cameras); started from {start}; '
                  f'the scale from {scale.kind}.',
                  'y is the plan\'s centre line: a drive cannot tell where the vehicle\'s centre line runs, so the '
                  'cameras\' mean y is held at the plan\'s; every other figure is measured.']
    res.notes += frames.notes
    res.variant_uid = variant.uid
    res.seconds = time.perf_counter() - t0
    prog(1.0, 'done')
    return res


def _scale_part(scale: Scale, part) -> Scale:
    if scale.kind == 'gnss':
        return Scale('gnss', gnss=scale.gnss[part], gnss_sigma=None if scale.gnss_sigma is None else
                     scale.gnss_sigma[part])
    if scale.kind == 'odometry':
        idx = np.nonzero(part)[0]
        cum = np.r_[0.0, np.cumsum(np.nan_to_num(scale.odo))]
        return Scale('odometry', odo=np.diff(cum[idx]))
    return scale


def apply(project, res: DriveResult, name: str = '') -> object:
    """A new variant: the result's variant with every solved camera at its measured pose (the plan kept as it was)."""
    import copy
    from .project import new_uid
    src = next((v for v in project.variants if v.uid == res.variant_uid), project.variant)
    v = copy.deepcopy(src)
    v.uid = new_uid()
    v.name = name or f'{src.name} · from a drive'
    by_uid = {c.uid: c for c in res.cameras}
    for c in v.cameras:
        f = by_uid.get(c.uid)
        if f is None:
            continue
        c.x, c.y, c.z = round(f.x, 4), round(f.y, 4), round(f.z, 4)
        c.yaw, c.pitch, c.roll = round(f.yaw, 3), round(f.pitch, 3), round(f.roll, 3)
        c.uid = new_uid()
    return v


def table(res: DriveResult) -> list:
    """Rows for a report: tag, measured pose, change from the plan, standard errors, the halves' spread."""
    rows = []
    for c in res.cameras:
        d = c.delta()
        rows.append({'tag': c.tag, 'x': round(c.x, 4), 'y': round(c.y, 4), 'z': round(c.z, 4), 'yaw': round(c.yaw, 3),
                     'pitch': round(c.pitch, 3), 'roll': round(c.roll, 3),
                     'moved_mm': [round(1000 * v, 1) for v in d[:3]], 'turned_deg': [round(v, 3) for v in d[3:]],
                     'sigma_mm': list(c.sigma_mm), 'sigma_deg': list(c.sigma_deg), 'halves_mm': c.split_mm,
                     'halves_deg': c.split_deg, 'observations': c.observations, 'rms_px': round(c.rms_px, 3)})
    return rows


# =========================================================================== batch
def batch(project, eng, args, helpers) -> int:
    """--drive-extrinsics RECORDING [--drive-scale SPEC] [--drive-extrinsics-out FILE.json] [--drive-apply [NAME]]:
    every camera's pose on the vehicle from a drive. RECORDING is a ROS 2 bag, a nuScenes folder, a folder of images
    per camera, or 'synthetic' (a rendered figure of eight through a car park, the cameras off the plan by a known
    error: a demonstration). 0: measured; 3: measured, but the drive lacked turns, road texture or the two halves
    disagree; 4: it failed or the recording cannot be read."""
    import os
    import sys
    st = DriveSettings()
    if getattr(args, 'drive_scale', None):
        st.scale = args.drive_scale
    src = args.drive_extrinsics
    frames = None
    truth = None
    try:
        parse_scale(st.scale)
        if src.startswith('synthetic'):
            from . import drive_synth as DS
            truth = DS.make_truth(project, seed=0, step=1.5)
            frames = DS.render_drive(project, eng, truth, width=480)
            if st.scale == 'auto':
                cams = [c for c in project.variant.cameras if c.visible]
                d = float(np.linalg.norm(truth.cams[0, :3] - truth.cams[1, :3]))
                st.scale = f'length:{cams[0].tag}-{cams[1].tag}={d:.4f}'
        elif not os.path.exists(src):
            print(f'--drive-extrinsics: {src} does not exist', file=sys.stderr)
            return 4
        res = run(project, src, st, engine=eng, frames=frames,
                  progress=helpers['progress']('extrinsics from a drive'))
    except (ValueError, OSError, Cancelled) as e:
        print(f'\n--drive-extrinsics: {e}', file=sys.stderr)
        return 4
    print('', file=sys.stderr)
    doc = res.to_dict()
    doc['table'] = table(res)
    if truth is not None:
        doc['synthetic_truth'] = {t: [round(v, 4) for v in row] for t, row in zip(truth.tags, truth.cams.tolist())}
    helpers['out'](doc, getattr(args, 'drive_extrinsics_out', None) or '-')
    print(f'extrinsics from a drive: {len(res.cameras)} cameras, {res.rms_px:.2f} px RMS, scale from {res.scale}, '
          f'{res.figures["travel_m"]:.0f} m driven ({res.figures["left_deg"]:.0f}° left, '
          f'{res.figures["right_deg"]:.0f}° right)', file=sys.stderr)
    for c in res.cameras:
        d = c.delta()
        print(f'  {c.tag:4s} x {c.x:7.3f}  y {c.y:7.3f}  z {c.z:6.3f} m   yaw {c.yaw:8.2f}  pitch {c.pitch:6.2f}  roll '
              f'{c.roll:6.2f}°   moved {1000 * d[0]:+.0f}/{1000 * d[1]:+.0f}/{1000 * d[2]:+.0f} mm, '
              f'± {max(c.sigma_mm):.0f} mm {max(c.sigma_deg):.2f}°', file=sys.stderr)
    for f in res.findings:
        print(f'  {f["severity"]}: {f["message"]}', file=sys.stderr)
    for n in res.notes:
        print(f'  note: {n}', file=sys.stderr)
    name = getattr(args, 'drive_apply', None)
    if name is not None:
        v = apply(project, res, name)
        project.variants.append(v)
        print(f'added the variant "{v.name}" (--save keeps it)', file=sys.stderr)
    bad_halves = any((c.split_mm or 0) > 20 or (c.split_deg or 0) > 0.2 for c in res.cameras)
    return 3 if bad_halves or any(f['severity'] == 'serious' for f in res.findings) else 0
