"""Per-camera occlusion as a cube map of depth + shade: the body and rig rasterised with a depth buffer in numpy, the
sensor and camera housings composited in.

Each cube face stores, per direction from the camera centre, the distance to the nearest body or rig triangle and a
flat shade value. A texel holds the exact distance along the ray through its centre to the first triangle that ray
hits, t = n·(v0 − pos) / (n·d) (metres, float32): the triangles are depth-tested per texel, so triangles that cross
or lie close together come out right (the painter's order used until 0.10.0 could not order those). A triangle's
outline, one texel wide, covers texels as well (build_cube_zbuffer says how), so silhouettes err on the side of
blocking and nothing thinner than a texel is lost. Only the texel's size limits the depth, not the triangle's: the
centroid's distance, stored until 0.2.0, was 15 % off in the median and over 3× in 5 % of directions. Rotating a
camera does not change its cube map, so tolerance studies and aim changes reuse it; only a position change rebuilds
it.

The rasteriser uses no Qt and takes no lock: worker threads build maps side by side (numpy releases the interpreter
lock in its loops). The QPainter rasteriser is kept as build_cube_painter, for comparison and as a fallback: the
environment variable VANTAGE_OCCLUSION=painter makes build_cube (and Mesh.plan_mask) use it.

Housings (core.housings: every lidar, radar, GNSS antenna and IMU housing and every other camera's module body) are
not rasterised into that static map: a cube map asked for from an occluder that carries housings (HousedOccluder) is
the static body + rig map with each housing composited in, an exact ray test of the housing's solid at the centre of
every texel inside its angular footprint (depth in metres, float, and a shade lit by LIGHT). The static map, each
housing's footprint layer and the composite are cached separately, so moving one sensor recomputes one small layer
per camera and re-merges, and never re-rasterises a body map. The housing whose anchor (a camera's lens, a sensor's
optical centre) lies at the cube's position, within OWN_TOL_M, is that cube's own and left out of it.

Body in front. Where the static map leaves it in doubt (within the occluder's largest triangle radius of the housing's
hit: a texel at a silhouette can hold a triangle whose outline alone crosses it), the texel's ray is tested
exactly against the body and rig triangles near it: a housing texel is
kept only if no triangle lies in front of the hit or less than EMBED_TOL_M behind it (a radar behind a bumper fascia,
a camera module sunk into a panel do not show; the body is kept there). Elsewhere the housing is the nearer surface.
"""
from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict

import numpy as np

FACE_N = 256
NEAR = 0.004
# (forward, right, up) per face; right x up = forward is not required, lookup uses the same basis
FACES = [
    (np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0])),
    (np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])),
    (np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])),
    (np.array([0, -1.0, 0]), np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])),
    (np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0])),
    (np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),
]
LIGHT = np.array([0.35, 0.45, 0.82])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
EMBED_TOL_M = 0.03          # a housing face less than this in front of a body surface is set into the body
OWN_TOL_M = 0.15            # a housing anchored this close to a cube's position is that cube's own


class OccluderGeom:
    """Triangles used for line of sight, prepared once per vehicle."""

    def __init__(self, tri: np.ndarray, normals: np.ndarray, glass: np.ndarray | None = None, version: int = 0):
        self.tri = np.ascontiguousarray(tri, np.float64)
        self.normals = normals
        shade = 70 + 150 * np.clip(normals @ LIGHT, 0, 1) + 25 * np.clip(normals[:, 2], 0, 1)
        if glass is not None:
            shade = np.where(glass, shade * 0.45, shade)
        self.shade = np.clip(shade, 1, 255).astype(np.int32)
        self.centroid = self.tri.mean(axis=1)
        # each triangle's plane: unit normal (zero for a degenerate triangle) and its offset n·v0
        nrm = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        self.plane_n = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 1e-15)
        self.plane_d = np.einsum('ij,ij->i', self.plane_n, self.tri[:, 0])
        self.version = version


class HousedOccluder:
    """A body + rig occluder with a variant's housings (a core.housings.HousingSet): cube maps asked for from it are
    the static maps with the housings composited in. Everything else (triangles, version) is the static occluder's,
    so caches of the body alone stay valid while only a housing moves."""

    def __init__(self, base: OccluderGeom, housings):
        self.base = base
        self.housings = housings

    def __getattr__(self, name):
        if name in ('base', 'housings'):            # not set yet (a copy being made): no recursion
            raise AttributeError(name)
        return getattr(self.base, name)


# each face's right and up vectors are ± a world axis: (the axis, its sign), so a direction's coordinates on its face
# are picked out of it, not multiplied out face by face (the same numbers: the other two terms of each dot were 0)
_RT_AXIS = np.array([int(np.flatnonzero(f[1])[0]) for f in FACES])
_RT_SIGN = np.array([f[1][_RT_AXIS[k]] for k, f in enumerate(FACES)])
_UP_AXIS = np.array([int(np.flatnonzero(f[2])[0]) for f in FACES])
_UP_SIGN = np.array([f[2][_UP_AXIS[k]] for k, f in enumerate(FACES)])


def texel_index(dirs: np.ndarray, n: int):
    """(face, row, column) of the texel each world direction (K, 3) falls in."""
    d = np.asarray(dirs, float)
    ax = np.argmax(np.abs(d), axis=1)
    k = np.arange(len(d))
    lead = d[k, ax]
    face = ax * 2 + (lead < 0)
    z = np.abs(lead)                                         # the direction along the face's forward axis
    u = _RT_SIGN[face] * d[k, _RT_AXIS[face]] / z
    v = _UP_SIGN[face] * d[k, _UP_AXIS[face]] / z
    px = np.clip(((u + 1) * 0.5 * n).astype(int), 0, n - 1)
    py = np.clip(((1 - v) * 0.5 * n).astype(int), 0, n - 1)
    return face, py, px


def texel_dirs(f: int, y0: int, y1: int, x0: int, x1: int, n: int) -> np.ndarray:
    """Unit directions (rows y0..y1, columns x0..x1 inclusive, (h, w, 3)) through the texel centres of face f."""
    fw, rt, up = FACES[f]
    u = (np.arange(x0, x1 + 1) + 0.5) / n * 2 - 1
    v = 1 - (np.arange(y0, y1 + 1) + 0.5) / n * 2
    d = fw[None, None, :] + u[None, :, None] * rt[None, None, :] + v[:, None, None] * up[None, None, :]
    return d / np.linalg.norm(d, axis=2, keepdims=True)


_FACE_DIRS: dict = {}


def face_dirs(n: int) -> np.ndarray:
    """(6, n, n, 3) unit directions through every texel centre of a cube map with n × n texels per face (cached)."""
    d = _FACE_DIRS.get(n)
    if d is None:
        d = np.stack([texel_dirs(f, 0, n - 1, 0, n - 1, n) for f in range(6)])
        d.setflags(write=False)
        _FACE_DIRS[n] = d
    return d


class CubeDepth:
    def __init__(self, depth: np.ndarray, shade: np.ndarray, pos, hid: np.ndarray | None = None, housings=(),
                 base: 'CubeDepth | None' = None):
        self.depth = depth          # (6, N, N) float32 metres (inf = nothing)
        self.shade = shade          # (6, N, N) uint8 (0 = nothing)
        self.pos = np.asarray(pos, float)
        self.hid = hid              # (6, N, N) int8/16: index into housings of what is seen there, -1 body or nothing
        self.housings = list(housings)      # the housings composited in (core.housings.Housing), [] for a static map
        self.base = base            # the static body + rig map this one was composited from (None: it is static)

    @property
    def static(self) -> 'CubeDepth':
        return self.base if self.base is not None else self

    def lookup(self, dirs: np.ndarray):
        """World directions (K,3) -> (depth metres, shade)."""
        face, py, px = texel_index(dirs, self.depth.shape[1])
        return self.depth[face, py, px], self.shade[face, py, px]

    def lookup_ids(self, dirs: np.ndarray):
        """World directions (K,3) -> (depth metres, shade, housing index into self.housings or -1)."""
        face, py, px = texel_index(dirs, self.depth.shape[1])
        hid = self.hid[face, py, px] if self.hid is not None else np.full(len(face), -1, np.int16)
        return self.depth[face, py, px], self.shade[face, py, px], hid


def composite(static: CubeDepth, layers: list, housings: list) -> CubeDepth:
    """The static map with housing layers merged in. layers[k]: [(face, y0, x0, depth (h, w) float32, inf where the
    housing is missed or the body hides it, shade (h, w) uint8)] of housings[k] (core.housings.layer). The nearest
    housing wins; a housing texel replaces the body's (the layer already left out what the body hides)."""
    hd = np.full(static.depth.shape, np.inf, np.float32)
    hs = np.zeros(static.shade.shape, np.uint8)
    hid = np.full(static.depth.shape, -1, np.int8 if len(housings) < 127 else np.int16)
    for k, blocks in enumerate(layers):
        for f, y0, x0, d, s in blocks:
            h, w = d.shape
            sd = hd[f, y0:y0 + h, x0:x0 + w]
            win = d < sd
            sd[win] = d[win]
            hs[f, y0:y0 + h, x0:x0 + w][win] = s[win]
            hid[f, y0:y0 + h, x0:x0 + w][win] = k
    show = np.isfinite(hd)
    return CubeDepth(np.where(show, hd, static.depth).astype(np.float32), np.where(show, hs, static.shade),
                     static.pos, hid, housings, static)


def _clip_near(poly_cam):
    """Sutherland-Hodgman clip of a polygon (list of (x,y,z)) against z >= NEAR."""
    out = []
    n = len(poly_cam)
    for i in range(n):
        a = poly_cam[i]
        b = poly_cam[(i + 1) % n]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + (b - a) * t)
    return out


_paint_lock = threading.Lock()


def tri_distance(tri: np.ndarray, p) -> np.ndarray:
    """Distance from point p to each triangle (M, 3, 3): to its closest point, face, edge or corner (Ericson,
    Real-Time Collision Detection, 5.1.5, vectorised). A degenerate triangle gives its nearest corner's distance."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    p = np.asarray(p, float)
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    dot = lambda u, v: np.einsum('ij,ij->i', u, v)          # noqa: E731
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    conds = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (d6 >= 0) & (d5 <= d6),
             (vc <= 0) & (d1 >= 0) & (d3 <= 0), (vb <= 0) & (d2 >= 0) & (d6 <= 0),
             (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):    # (the regions not taken; degenerate ones)
        v_ab = d1 / (d1 - d3)
        w_ac = d2 / (d2 - d6)
        w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        den = 1.0 / (va + vb + vc)
        v_in, w_in = vb * den, vc * den
        choices = [a, b, c, a + v_ab[:, None] * ab, a + w_ac[:, None] * ac, b + w_bc[:, None] * (c - b)]
        q = np.select([m[:, None] for m in conds], choices, a + v_in[:, None] * ab + w_in[:, None] * ac)
        d = np.linalg.norm(q - p, axis=1)
    corner = np.linalg.norm(tri - p, axis=2).min(axis=1)
    return np.where(np.isfinite(d), np.minimum(d, corner), corner)


def build_cube_painter(geom: OccluderGeom, pos, n: int = FACE_N) -> CubeDepth:
    """The cube map as it was built until 0.10.0, kept for comparison and as a fallback (VANTAGE_OCCLUSION=painter):
    the triangles painted with QPainter far to near (painter's order, not a depth test), one painter at a time. Per
    texel the distance (metres) along the texel's centre ray to the plane of the triangle painted last there and its
    shade; inf and 0 where nothing is hit."""
    from PyQt6.QtGui import QImage, QPainter, QPolygonF, QColor, QPen
    from PyQt6.QtCore import QPointF

    pos = np.asarray(pos, float)
    rel = geom.tri - pos                     # (M,3,3)
    dist = np.linalg.norm(geom.centroid - pos, axis=1)
    # far to near (painter's algorithm) by each triangle's nearest point, ties by the centroid: a large triangle close
    # to the camera at a grazing angle is drawn over the ones behind it (by the centroid alone it often was not)
    order = np.lexsort((-dist, -tri_distance(geom.tri, pos)))
    rel = rel[order]
    shade = geom.shade[order]
    plane_n = geom.plane_n[order]
    plane_h = geom.plane_d[order] - plane_n @ pos            # n·(v0 − pos): the plane's offset from pos
    far = np.linalg.norm(rel, axis=2).max(axis=1)            # a hit on the triangle is no farther than its far corner
    cdist = np.minimum(dist[order], far)
    dirs = face_dirs(n)
    depth = np.full((6, n, n), np.inf, np.float32)
    shade_out = np.zeros((6, n, n), np.uint8)
    half = n / 2.0
    for f, (fw, rt, up) in enumerate(FACES):
        z = rel @ fw                           # (M,3)
        x = rel @ rt
        y = rel @ up
        front = (z >= NEAR).all(axis=1)
        partial = (z >= NEAR).any(axis=1) & ~front
        with np.errstate(divide='ignore', invalid='ignore'):
            px = x / z
            py = y / z
        # cull triangles fully outside the face frustum
        inside = front & ~((px > 1.02).all(1) | (px < -1.02).all(1) | (py > 1.02).all(1) | (py < -1.02).all(1))
        idx_full = np.nonzero(inside)[0]
        idx_part = np.nonzero(partial)[0]
        if len(idx_full) == 0 and len(idx_part) == 0:
            continue
        img = QImage(n, n, QImage.Format.Format_RGB32)
        img.fill(QColor(0, 0, 0))              # 0: nothing; a triangle is painted as its index + 1 (24 bits)
        sx = (px + 1) * half
        sy = (1 - py) * half
        items = []
        for i in idx_full:
            items.append((i, [(sx[i, 0], sy[i, 0]), (sx[i, 1], sy[i, 1]), (sx[i, 2], sy[i, 2])]))
        for i in idx_part:
            poly = _clip_near([np.array([x[i, k], y[i, k], z[i, k]]) for k in range(3)])
            if len(poly) >= 3:
                items.append((i, [((p[0] / p[2] + 1) * half, (1 - p[1] / p[2]) * half) for p in poly]))
        items.sort(key=lambda it: it[0])        # keep far-to-near order
        with _paint_lock:
            p = QPainter(img)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            for i, pts in items:
                k = int(i) + 1
                col = QColor((k >> 16) & 255, (k >> 8) & 255, k & 255)
                p.setBrush(col)
                p.setPen(QPen(col, 1.0))
                p.drawPolygon(QPolygonF([QPointF(a, b) for a, b in pts]))
            p.end()
        ptr = img.constBits()
        ptr.setsize(img.sizeInBytes())
        arr = np.frombuffer(ptr, np.uint8).reshape(n, img.bytesPerLine() // 4, 4)[:, :n]
        ids = (arr[..., 2].astype(np.int64) << 16) | (arr[..., 1].astype(np.int64) << 8) | arr[..., 0]
        hit = ids > 0
        if not hit.any():
            continue
        tid = ids[hit] - 1
        den = np.einsum('ij,ij->i', plane_n[tid], dirs[f][hit])
        with np.errstate(divide='ignore', invalid='ignore'):
            t = plane_h[tid] / den
        # the plane behind the ray or parallel to it (an outline texel past a grazing triangle's edge): the
        # centroid's distance; never beyond the triangle's far corner
        t = np.where(np.isfinite(t) & (t > 0), t, cdist[tid])
        depth[f][hit] = np.minimum(t, far[tid])
        shade_out[f][hit] = shade[tid]
    return CubeDepth(depth, shade_out, pos)


OUTLINE_FRONT = 0.01        # a triangle's outline in a texel is in front of the centre hit when this much nearer
CHUNK = 1 << 18             # texels rasterised at a time: bounds the working arrays (a few MB per thread)
_TIE = 1e-9                 # of a texel: an edge this close to a boundary between texels is on it (rounding aside)
_TEXEL_NORM: dict = {}


def _texel_norm(n: int) -> np.ndarray:
    """|(u, v, 1)| for every texel centre of a cube map with n × n texels per face, face by face and row by row
    (6·n·n,): the same on all six faces (cached)."""
    L = _TEXEL_NORM.get(n)
    if L is None:
        c = (np.arange(n) + 0.5) / n * 2 - 1
        L = np.tile(np.sqrt(1.0 + c[None, :] ** 2 + c[:, None] ** 2).ravel(), 6)
        L.setflags(write=False)
        _TEXEL_NORM[n] = L
    return L


def _fragments(base, x0, ln, w0, wx):
    """The texels of spans (rows of triangles): span k covers ln[k] texels from column x0[k] in the row whose first
    texel has the flat index base[k]; w = w0[k] + wx[k] · column is its affine function along the row. Returns
    (flat texel index, w, span index) per texel."""
    start = np.cumsum(ln) - ln
    sp = np.repeat(np.arange(len(ln)), ln)
    xf = np.arange(int(start[-1] + ln[-1])) + (x0 - start)[sp]
    return xf + base[sp], w0[sp] + wx[sp] * xf, sp


def _chunks(ln) -> np.ndarray:
    """Span indices that cut spans of ln[k] texels into runs of about CHUNK texels: [0, …, len(ln)]."""
    cs = np.cumsum(ln)
    cuts = np.searchsorted(cs, np.arange(1, int(cs[-1] // CHUNK) + 1) * CHUNK)
    return np.unique(np.concatenate([[0], cuts, [len(ln)]]))


def _raster_face(f, q, m, plane_h, near, far, cdist, shade, n, L, depth, shade_out, zo, so, ko):
    """Rasterise the triangles q (K, 3 corners, 3: right, up, forward in face f's frame, the camera at the origin)
    into the flat buffers of the whole cube, with a depth test: the texels whose centre ray hits a triangle into
    depth and shade_out, the texels of a triangle's outline that count (see build_cube_zbuffer) into zo and so (ko:
    the order of the triangle that has each). m (K, 3): the triangles' plane normals in the face's frame; plane_h,
    near, far, cdist, shade: per triangle."""
    half = n / 2.0
    z = q[..., 2]
    front = z >= NEAR
    with np.errstate(divide='ignore', invalid='ignore'):
        sx = (q[..., 0] / z + 1.0) * half
        sy = (1.0 - q[..., 1] / z) * half
    lox, hix = np.where(front, sx, np.inf).min(axis=1), np.where(front, sx, -np.inf).max(axis=1)
    loy, hiy = np.where(front, sy, np.inf).min(axis=1), np.where(front, sy, -np.inf).max(axis=1)
    part = np.flatnonzero(~front.all(axis=1))
    if len(part):
        # a triangle that crosses the near plane: its box on the face is that of the part in front (the corners in
        # front and where its edges cross the plane). Only the box needs it: the edge tests below are exact for any
        # triangle, wherever its corners are
        qp, fp = q[part], front[part]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            cross = fp[:, a] != fp[:, b]
            za, zb = qp[:, a, 2], qp[:, b, 2]
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (NEAR - za) / (zb - za)
                px = ((qp[:, a, 0] + t * (qp[:, b, 0] - qp[:, a, 0])) / NEAR + 1.0) * half
                py = (1.0 - (qp[:, a, 1] + t * (qp[:, b, 1] - qp[:, a, 1])) / NEAR) * half
            lox[part] = np.minimum(lox[part], np.where(cross, px, np.inf))
            hix[part] = np.maximum(hix[part], np.where(cross, px, -np.inf))
            loy[part] = np.minimum(loy[part], np.where(cross, py, np.inf))
            hiy[part] = np.maximum(hiy[part], np.where(cross, py, -np.inf))
    # the texels that hold the corners (texel i holds [i, i + 1): a corner on a boundary is in the texel after it)
    x0, x1 = np.maximum(np.floor(lox + _TIE), 0.0), np.minimum(np.floor(hix + _TIE), n - 1.0)
    y0, y1 = np.maximum(np.floor(loy + _TIE), 0.0), np.minimum(np.floor(hiy + _TIE), n - 1.0)
    ok = (x0 <= x1) & (y0 <= y1)
    if not ok.all():
        sel = np.flatnonzero(ok)
        if not len(sel):
            return
        q, m, plane_h, near, far = q[sel], m[sel], plane_h[sel], near[sel], far[sel]
        cdist, shade = cdist[sel], shade[sel]
        x0, x1, y0, y1 = x0[sel], x1[sel], y0[sel], y1[sel]
    K = len(q)
    # edge functions: the plane through the camera and an edge has the normal e = a × b, and a texel's centre ray d
    # is inside the triangle when e·d has the sign of the triangle's orientation for all three edges. e·d is affine
    # in the texel's column and row (d = (u, v, 1)), so no perspective division and no clipping is needed
    q0, q1, q2 = q[:, 0], q[:, 1], q[:, 2]
    E = np.stack([np.cross(q1, q2), np.cross(q2, q0), np.cross(q0, q1)], axis=1)      # (K, 3 edges, 3)
    det = np.einsum('ij,ij->i', q0, E[:, 0])
    E *= np.where(det < 0, -1.0, 1.0)[:, None, None]
    c1 = 1.0 - 0.5 / half                       # u = column / half − c1, v = c1 − row / half
    A = E[..., 0] / half
    B = -E[..., 1] / half
    C = E[..., 2] + (E[..., 1] - E[..., 0]) * c1
    # a triangle's outline: the line one texel wide along each edge (as a pen draws it: the texels the edge passes
    # through where it crosses their centre line), so half a texel more along each edge's steeper axis. An edge
    # exactly on the boundary between two texels is in the one after it, as a point on the boundary is (the painter
    # had it so): a part seen edge-on in the car's plane of symmetry from a camera on it is one texel wide, not two,
    # and no rounding decides which
    steep = np.where(np.abs(B) >= np.abs(A), B, A)
    off = (0.5 - np.sign(steep) * _TIE) * np.abs(steep)
    # seen edge-on (the camera in the triangle's plane, to rounding) a triangle has no inside, only its outline
    flat = np.abs(det) <= 1e-12 * np.sqrt((q0 * q0).sum(axis=1) * (q1 * q1).sum(axis=1) * (q2 * q2).sum(axis=1))
    # rows of every triangle; per row the columns whose centre is inside (il..ir) and those with the outline (xl..xr)
    h = (y1 - y0 + 1.0).astype(np.intp)
    R = int(h.sum())
    tr = np.repeat(np.arange(K), h)
    yy = np.arange(R) - np.repeat(np.cumsum(h) - h - y0.astype(np.intp), h)
    xl, xr = x0[tr], x1[tr]
    il, ir = xl, xr
    none = flat[tr]
    dead = np.zeros(R, bool)
    for e in range(3):
        a = A[:, e][tr]
        g = B[:, e][tr] * yy + C[:, e][tr]
        o = off[:, e][tr]
        up, dn = a > 0, a < 0                    # the edge bounds the row from the left, from the right
        with np.errstate(divide='ignore', invalid='ignore'):
            r = -g / a
            ro = r - o / a
        il = np.maximum(il, np.where(up, np.ceil(r), -np.inf))
        ir = np.minimum(ir, np.where(dn, np.floor(r), np.inf))
        xl = np.maximum(xl, np.where(up, np.ceil(ro), -np.inf))
        xr = np.minimum(xr, np.where(dn, np.floor(ro), np.inf))
        zero = ~(up | dn)
        none |= zero & (g < 0)
        dead |= zero & (g + o < 0)
    keep = np.flatnonzero((xr >= xl) & ~dead)
    if not len(keep):
        return
    tr, yy, xl, xr = tr[keep], yy[keep], xl[keep].astype(np.intp), xr[keep].astype(np.intp)
    none = none[keep] | (ir[keep] < il[keep])
    il = np.where(none, xr + 1, il[keep]).astype(np.intp)       # no inside in this row: all of it is outline
    ir = np.where(none, xr, ir[keep]).astype(np.intp)
    base = f * n * n + yy * n
    mp = m[tr]
    # the depth along a texel's centre ray to the triangle's plane: h · |d| / (m·d), m·d affine along the row
    w0 = mp[:, 2] + (mp[:, 1] - mp[:, 0]) * c1 - mp[:, 1] / half * yy
    wx = mp[:, 0] / half
    ins = np.flatnonzero(ir >= il)
    if len(ins):
        hp = plane_h[tr[ins]]
        ib, ix, ln, ish = base[ins], il[ins], ir[ins] - il[ins] + 1, shade[tr[ins]]
        iw0, iwx = w0[ins] / hp, wx[ins] / hp
        cuts = _chunks(ln)
        for a, b in zip(cuts[:-1], cuts[1:]):
            lp, w, sp = _fragments(ib[a:b], ix[a:b], ln[a:b], iw0[a:b], iwx[a:b])
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (L[lp] / w).astype(np.float32)
            t[~(t > 0)] = np.inf
            np.minimum.at(depth, lp, t)
            win = np.flatnonzero(depth[lp] == t)
            shade_out[lp[win]] = ish[a:b][sp[win]]
    # the outline: left and right of the inside
    ox = np.concatenate([xl, ir + 1])
    oln = np.concatenate([il - xl, xr - ir])
    out = np.flatnonzero(oln > 0)
    if len(out):
        orow = np.concatenate([np.arange(len(tr)), np.arange(len(tr))])[out]
        lp, w, sp = _fragments(base[orow], ox[out], oln[out], w0[orow], wx[orow])
        ft = tr[orow][sp]
        hp, fa = plane_h[ft], far[ft]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = hp * L[lp] / w
            # the farthest the triangle's plane gets within the texel (m·d is smallest at one of its corners)
            tfar = np.abs(hp) * L[lp] / (np.abs(w) - (0.5 * (np.abs(wx) + np.abs(mp[:, 1]) / half))[orow][sp])
        # the plane behind the ray or parallel to it (a texel past a grazing triangle's edge): the centroid's
        # distance; never nearer than the triangle's nearest point or beyond its farthest corner
        good = (t > 0) & (t < np.inf)
        t = np.minimum(np.maximum(np.where(good, t, cdist[ft]), near[ft]), fa)
        tfar = np.maximum(np.where(good & (tfar > 0), np.minimum(tfar, fa), fa), t)
        # it counts where the centre ray hits nothing, or what it hits lies behind all of the triangle's plane in
        # the texel (another surface in front; the neighbour across a crease meets the hit surface in the texel)
        ahead = np.flatnonzero(tfar < depth[lp] * (1.0 - OUTLINE_FRONT))
        lp, t, ft = lp[ahead], t[ahead], ft[ahead]
        # of several outlines in a texel, the triangle whose nearest point is nearest has it (then the nearer
        # centroid), as the painter's order had: at a silhouette edge that is the triangle facing the camera, not
        # its neighbour round the back, whose plane the ray past the edge would meet first
        key = near[ft] + 1e-9 * cdist[ft]
        np.minimum.at(ko, lp, key)
        win = np.flatnonzero(ko[lp] == key)
        zo[lp[win]] = t[win]
        so[lp[win]] = shade[ft[win]]


def build_cube_zbuffer(geom: OccluderGeom, pos, n: int = FACE_N) -> CubeDepth:
    """The cube map of geom's triangles seen from pos, rasterised with numpy and a depth test. Per texel: the exact
    distance (metres) along the texel's centre ray to the first triangle it hits and that triangle's shade.

    A triangle's outline, the line one texel wide along each of its edges (the texels an edge passes through, as the
    painter's pen drew it), covers texels whose centre ray misses the triangle: silhouettes stay on the safe side by
    up to half a texel and a part thinner than a texel never falls between centre rays. Such a texel stores the
    distance along its centre ray to the triangle's plane, kept within the triangle's own nearest and farthest
    distance. That holds where the centre ray hits nothing, or where what it hits is more than OUTLINE_FRONT behind
    all of the triangle's plane in the texel (another surface in front, not the neighbouring triangle across a
    crease: there the exact hit stays). Where several outlines cross a texel, the triangle with the nearest point
    has it (the painter's order), so the rim of a silhouette is shaded as the side that faces the camera. inf and 0
    where nothing is hit. No Qt, no lock: any number of threads build maps at once."""
    pos = np.asarray(pos, float)
    depth = np.full(6 * n * n, np.inf, np.float32)
    shade_out = np.zeros(6 * n * n, np.uint8)
    rel = geom.tri - pos                                     # (M, 3, 3)
    if len(rel):
        zo = np.full(6 * n * n, np.inf, np.float32)
        so = np.zeros(6 * n * n, np.uint8)
        ko = np.full(6 * n * n, np.inf)
        near = tri_distance(geom.tri, pos)
        far = np.sqrt(np.einsum('ijk,ijk->ij', rel, rel)).max(axis=1)
        cdist = np.minimum(np.linalg.norm(geom.centroid - pos, axis=1), far)
        plane_h = geom.plane_d - geom.plane_n @ pos          # n·(v0 − pos): the plane's offset from pos
        shade = geom.shade.astype(np.uint8)
        L = _texel_norm(n)
        pad = 1.0 + 4.0 / n                                  # two texels: a triangle just outside can reach the rim
        for f, (fw, rt, up) in enumerate(FACES):
            Bf = np.stack([rt, up, fw]).T
            q = rel @ Bf                                     # (M, 3, 3): right, up, forward
            x, y, z = q[..., 0], q[..., 1], q[..., 2]
            kz = pad * z
            sel = np.flatnonzero((z >= NEAR).any(axis=1) & ~((x > kz).all(axis=1) | (x < -kz).all(axis=1)
                                                             | (y > kz).all(axis=1) | (y < -kz).all(axis=1)))
            if len(sel):
                _raster_face(f, q[sel], geom.plane_n[sel] @ Bf, plane_h[sel], near[sel], far[sel], cdist[sel],
                             shade[sel], n, L, depth, shade_out, zo, so, ko)
        take = np.flatnonzero(zo < depth)
        depth[take] = zo[take]
        shade_out[take] = so[take]
    return CubeDepth(depth.reshape(6, n, n), shade_out.reshape(6, n, n), pos)


def build_cube(geom: OccluderGeom, pos, n: int = FACE_N) -> CubeDepth:
    """The cube map of geom's triangles seen from pos: per texel the exact distance (metres) along the texel's centre
    ray to the nearest triangle and its shade; inf and 0 where nothing is hit. The numpy depth-buffer rasteriser
    (build_cube_zbuffer) unless the environment asks for the old QPainter one (VANTAGE_OCCLUSION=painter)."""
    if os.environ.get('VANTAGE_OCCLUSION', '').strip().lower() == 'painter':
        return build_cube_painter(geom, pos, n)
    return build_cube_zbuffer(geom, pos, n)


class CubeCache:
    """LRU of cube maps keyed by (geometry version, position to the micrometre).

    (Until 0.10.0 the key was the position to the millimetre: a map built for one position answered for another
    about a millimetre away, so with body surfaces a centimetre from a lens a result could depend on which of two
    nearby positions was asked for first, for instance on the number of workers of an experiment.)

    For a HousedOccluder the static body + rig map is kept as before and the housings are composited into it: each
    housing's footprint layer is cached on (static map, housing), each composite on (static map, the housings in it),
    so an unchanged camera with unchanged housings costs a dictionary lookup."""

    LAYERS = 384
    COMPOSITES = 32

    def __init__(self, size=64):
        self.size = size
        self._d = {}
        self._order = []
        self._lock = threading.Lock()
        self._layers = OrderedDict()        # (static key, housing key) -> blocks
        self._comp = OrderedDict()          # (static key, housing keys) -> CubeDepth

    @staticmethod
    def _key(geom, pos):
        return (geom.version, tuple(np.round(np.asarray(pos, float), 6).tolist()))

    def peek(self, geom, pos) -> CubeDepth | None:
        """The cube map for this position if its body map is already built (never rasterises one; housings are
        composited in, which is cheap)."""
        base = getattr(geom, 'base', geom)
        key = self._key(base, pos)
        with self._lock:
            cube = self._d.get(key)
        if cube is None:
            return None
        return self._housed(geom, key, cube)

    def get(self, geom, pos) -> CubeDepth:
        base = getattr(geom, 'base', geom)
        key = self._key(base, pos)
        cube = None
        with self._lock:
            if key in self._d:
                self._order.remove(key)
                self._order.append(key)
                cube = self._d[key]
        if cube is None:
            cube = build_cube(base, pos)
            with self._lock:
                if key in self._d:                  # another thread built it meanwhile: keep one entry
                    cube = self._d[key]
                else:
                    self._d[key] = cube
                    self._order.append(key)
                    while len(self._order) > self.size:
                        old = self._order.pop(0)
                        self._d.pop(old, None)
        return self._housed(geom, key, cube)

    def _housed(self, geom, key, cube: CubeDepth) -> CubeDepth:
        """The static map with the occluder's housings (all but the cube's own) composited in."""
        hs = getattr(geom, 'housings', None)
        if hs is None:
            return cube
        inc = hs.around(cube.pos)
        if not inc:
            return cube
        n = cube.depth.shape[1]
        sol = [hs.solids[i] for i in inc]
        ckey = (key, n, tuple(h.key for h in sol))
        with self._lock:
            hit = self._comp.get(ckey)
            if hit is not None:
                self._comp.move_to_end(ckey)
                return hit
        layers = []
        for h in sol:
            lkey = (key, n, h.key)
            with self._lock:
                blocks = self._layers.get(lkey)
                if blocks is not None:
                    self._layers.move_to_end(lkey)
            if blocks is None:
                blocks = hs.layer(h, cube, getattr(geom, 'base', geom))
                with self._lock:
                    self._layers[lkey] = blocks
                    while len(self._layers) > self.LAYERS:
                        self._layers.popitem(last=False)
            layers.append(blocks)
        comp = composite(cube, layers, sol)
        with self._lock:
            if ckey in self._comp:
                return self._comp[ckey]
            self._comp[ckey] = comp
            while len(self._comp) > self.COMPOSITES:
                self._comp.popitem(last=False)
        return comp
