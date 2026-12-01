"""Small geometry helpers shared by the engine and the UI.

Conventions (ISO 8855): x forward, y left, z up. Camera body frame uses the same
axes with the optical axis along +x. Orientation is intrinsic Z-Y-X
(yaw, pitch, roll) in degrees, pitch positive *down* (right-hand rotation about +y).
"""
from __future__ import annotations

import math
import numpy as np

DEG = math.pi / 180.0

# body (x fwd, y left, z up) -> OpenCV optical (x right, y down, z forward)
BODY_TO_OPTICAL = np.array([[0.0, -1.0, 0.0],
                            [0.0, 0.0, -1.0],
                            [1.0, 0.0, 0.0]])


def wrap180(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def rot_x(a):
    """Rotation about +x by a RADIANS (rot_x_deg takes degrees)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(a):
    """Rotation about +y by a RADIANS (rot_y_deg takes degrees)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(a):
    """Rotation about +z by a RADIANS (rot_z_deg takes degrees)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def rot_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Body->world rotation for yaw/pitch/roll in degrees (pitch positive down)."""
    return rot_z(yaw * DEG) @ rot_y(pitch * DEG) @ rot_x(roll * DEG)


# ---- rotations with the unit in the name (round 18)
# rot_x, rot_y and rot_z above take RADIANS, while vantage.sim.frames has functions of the same names that take
# degrees, and several modules carried private copies in one unit or the other. The helpers below say their unit, take
# one angle or an array of them, and are what those copies now call. A single angle goes through math.cos/math.sin
# (bit for bit what the copies computed); an array goes through NumPy.
def _axis_rot_deg(deg, axis: int) -> np.ndarray:
    i, j = ((1, 2), (2, 0), (0, 1))[axis]                  # the plane the axis turns: R[i, i] = c, R[i, j] = -s
    if np.ndim(deg) == 0:
        a = math.radians(float(deg))
        c, s = math.cos(a), math.sin(a)
        R = np.zeros((3, 3))
    else:
        a = np.radians(np.asarray(deg, float))
        c, s = np.cos(a), np.sin(a)
        R = np.zeros(a.shape + (3, 3))
    R[..., axis, axis] = 1.0
    R[..., i, i] = c
    R[..., i, j] = -s
    R[..., j, i] = s
    R[..., j, j] = c
    return R


def rot_x_deg(deg) -> np.ndarray:
    """Right-hand rotation about +x by deg DEGREES: (3, 3) for one angle, (..., 3, 3) for an array of angles."""
    return _axis_rot_deg(deg, 0)


def rot_y_deg(deg) -> np.ndarray:
    """Right-hand rotation about +y by deg DEGREES: (3, 3) for one angle, (..., 3, 3) for an array of angles."""
    return _axis_rot_deg(deg, 1)


def rot_z_deg(deg) -> np.ndarray:
    """Right-hand rotation about +z by deg DEGREES: (3, 3) for one angle, (..., 3, 3) for an array of angles."""
    return _axis_rot_deg(deg, 2)


def rot_zyx_deg(yaw, pitch, roll) -> np.ndarray:
    """rot_zyx for arrays of angles in DEGREES (broadcast against each other): (..., 3, 3), at least (1, 3, 3).
    Written out term by term, so a row equals rot_zyx of its angles to rounding."""
    y, p, r = (np.radians(np.atleast_1d(np.asarray(a, float))) for a in (yaw, pitch, roll))
    y, p, r = np.broadcast_arrays(y, p, r)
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


def rotvec_to_matrix(w) -> np.ndarray:
    """The rotation matrix of a rotation vector w (axis times angle, RADIANS), Rodrigues: (3, 3) for one vector,
    (..., 3, 3) for an array (..., 3)."""
    w = np.asarray(w, float)
    if w.ndim == 1:
        th = float(np.linalg.norm(w))
        if th < 1e-15:
            return np.eye(3)
        k = w / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    th = np.linalg.norm(w, axis=-1)
    k = w / np.where(th < 1e-15, 1.0, th)[..., None]
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    R = np.eye(3) + np.sin(th)[..., None, None] * K + (1 - np.cos(th))[..., None, None] * (K @ K)
    R[th < 1e-15] = np.eye(3)
    return R


def matrix_to_rotvec(R) -> np.ndarray:
    """The rotation vector (axis times angle, RADIANS, angle in 0 … π) of a rotation matrix: (3,) for one matrix,
    (..., 3) for an array (..., 3, 3). The inverse of rotvec_to_matrix; exact at small angles (the angle comes from
    atan2 of the sine and cosine parts) and at 180° (the axis from the symmetric part; at exactly 180° either sign
    of the axis is the same rotation)."""
    R = np.asarray(R, float)
    one = R.ndim == 2
    M = R[None] if one else R
    v = np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1)
    s = 0.5 * np.linalg.norm(v, axis=-1)                    # sin of the angle
    c = 0.5 * (np.trace(M, axis1=-2, axis2=-1) - 1.0)       # cos of the angle
    ang = np.arctan2(s, c)
    out = np.zeros(M.shape[:-2] + (3,))
    flip = (c < 0) & (s < 1e-3)                             # within a milliradian of 180°: the skew part fades out
    small = (c > 0) & (s < 1e-7)                            # next to the identity: w is the skew part
    reg = ~flip & ~small
    out[reg] = v[reg] * (ang[reg] / (2.0 * s[reg]))[:, None]
    out[small] = 0.5 * v[small]
    if flip.any():                                          # k kᵀ = (sym(R) − cos·I) / (1 − cos), exact there
        Mf, cf = M[flip], c[flip][:, None, None]
        B = (0.5 * (Mf + np.swapaxes(Mf, -1, -2)) - cf * np.eye(3)) / (1.0 - cf)
        j = np.argmax(np.diagonal(B, axis1=-2, axis2=-1), axis=-1)
        col = B[np.arange(len(B)), :, j]
        k = col / np.linalg.norm(col, axis=-1, keepdims=True)
        sign = np.where(np.einsum('ij,ij->i', k, v[flip]) < 0, -1.0, 1.0)
        out[flip] = k * (sign * ang[flip])[:, None]
    return out[0] if one else out


def euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of rot_zyx -> (yaw, pitch, roll) degrees."""
    sp = -R[2, 0]
    sp = max(-1.0, min(1.0, sp))
    pitch = math.asin(sp)
    if abs(sp) < 0.999999:
        yaw = math.atan2(R[1, 0], R[0, 0])
        roll = math.atan2(R[2, 1], R[2, 2])
    else:  # gimbal lock: put everything into yaw
        yaw = math.atan2(-R[0, 1], R[1, 1])
        roll = 0.0
    return wrap180(yaw / DEG), pitch / DEG, wrap180(roll / DEG)


def quat_from_matrix(R: np.ndarray) -> tuple[float, float, float, float]:
    """(x, y, z, w) quaternion of a rotation matrix."""
    m = R
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    return x / n, y / n, z / n, w / n


def rpy_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """URDF fixed-axis roll/pitch/yaw (radians), R = Rz(y) Ry(p) Rx(r)."""
    yaw, pitch, roll = euler_zyx(R)
    # euler_zyx reports pitch positive down which is the same right-hand rotation as URDF pitch.
    return roll * DEG, pitch * DEG, yaw * DEG


def rodrigues(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis*angle vector."""
    c = (np.trace(R) - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if abs(ang - math.pi) < 1e-6:
        # 180 degrees: axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0))
        ax[1] = math.copysign(ax[1], R[0, 1] if ax[0] > 0 else 1)
        ax[2] = math.copysign(ax[2], R[0, 2] if ax[0] > 0 else R[1, 2])
        return ax / (np.linalg.norm(ax) or 1) * ang
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return v * ang


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.where(n < 1e-15, 1.0, n)
    return v / n


def look_rotation(forward: np.ndarray, up_hint=(0, 0, 1)) -> np.ndarray:
    """Body->world rotation whose +x points along forward, keeping roll level."""
    f = normalize(np.asarray(forward, float))
    up = np.asarray(up_hint, float)
    left = np.cross(up, f)
    if np.linalg.norm(left) < 1e-9:
        left = np.cross(np.array([1.0, 0, 0]), f)
    left = normalize(left)
    z = np.cross(f, left)
    return np.stack([f, left, z], axis=1)


def yaw_pitch_from_dir(d) -> tuple[float, float]:
    d = np.asarray(d, float)
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
    return wrap180(yaw), pitch


def fmt_num(v: float, dp: int = 3) -> str:
    """Fixed precision with a typographic minus and no '-0.000'."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '—'
    t = 0.5 * 10 ** (-dp)
    if abs(v) < t:
        v = 0.0
    s = f'{v:.{dp}f}'
    return s.replace('-', '−')


def parse_number(text: str, unit_kind: str = 'length', default_unit: str = 'm') -> float:
    """Parse '1.88+0.05', '950 mm', '65deg', '−0.8' into a float in base units
    (metres for lengths, degrees for angles). Raises ValueError."""
    import ast
    import operator as op
    import re

    s = text.strip().replace('−', '-').replace('×', '*').replace(',', '.')
    if not s:
        raise ValueError('empty')
    scale = {
        'length': {'m': 1.0, 'mm': 1e-3, 'cm': 1e-2, 'in': 0.0254, 'km': 1e3},
        'angle': {'deg': 1.0, '°': 1.0, 'rad': 180.0 / math.pi},
        'plain': {},
    }[unit_kind]
    base = {'length': default_unit, 'angle': 'deg', 'plain': None}[unit_kind]

    # numbers are in the display unit; a number with its own unit is converted to it: "950 mm" in metres -> "(950*0.001)".
    # (Converting every number and dividing once at the end would scale products and quotients twice.)
    def repl(mo):
        num, unit = mo.group(1), mo.group(2)
        unit = unit.strip().lower() if unit else ''
        if unit in ('', None):
            return f'({num})'
        if unit not in scale:
            raise ValueError(f'unknown unit {unit}')
        f = scale[unit] / (scale.get(base, 1.0) if base else 1.0)
        return f'({num}*{f!r})'

    expr = re.sub(r'(\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+)\s*(mm|cm|km|m|in|deg|rad|°)?', repl, s)
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
           ast.USub: op.neg, ast.UAdd: op.pos}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError('bad expression')

    try:
        tree = ast.parse(expr, mode='eval')
    except (SyntaxError, RecursionError, MemoryError) as e:
        raise ValueError(f'cannot read {text!r}') from e
    if len(expr) > 200:
        raise ValueError('expression too long')
    val = ev(tree)
    if not math.isfinite(val):
        raise ValueError('not finite')
    return val
