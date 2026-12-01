"""Lens import from a 360 stitcher project (Hugin .pto, PTGui .pts).

A stitcher that aligned the rig's cameras has fitted each image's lens: a projection, a field of view, the panotools
radial polynomial and a shift of the optical centre. This module reads those fits and turns each into a Vantage unit
calibration (core.calib record: Kannala–Brandt, the cv::fisheye model, OpenCV pixel coordinates at the image's size),
so the stitch's lens work is not done twice. It also reads each image's yaw, pitch and roll for a comparison with the
planned poses: the stitcher's frame is arbitrary (its horizon, its first image), so only what is the same in any frame
is compared, the angles between the cameras' optical axes, and the poses are never applied.

The stitcher's lens (panotools, as Hugin and PTGui use it)
- r_ideal(θ) = F · P(θ) pixels, P the projection: rectilinear tan θ; circular and full-frame fisheye θ (equidistant);
  stereographic 2 tan(θ/2); equisolid 2 sin(θ/2); orthographic sin θ; Thoby 1.47 sin(0.713 θ). F from the horizontal
  field of view v across the image's width: F = (w / 2) / P(v / 2).
- The radial polynomial (a, b, c) maps that ideal radius to the source image: with ρ = r_ideal / R, R = min(w, h) / 2,
  r_source = r_ideal · (a ρ³ + b ρ² + c ρ + 1 − a − b − c).
- The optical centre sits d pixels right and e pixels down of the image's centre (panotools' horizontal and vertical
  shift, applied after the radial step). Shear (g, t) is not radially symmetric and has no place in the KB model: it is
  reported, not converted.
- Cylindrical (panoramic) and equirectangular source images are not lenses a camera has; they are skipped with a note.

Conversion to Kannala–Brandt: r_source(θ) is sampled at 400 angles from the axis to the image's farthest corner and
fitted by least squares with r = f θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸), fx = fy = f (panotools pixels are square),
cx = w/2 + d − 0.5, cy = h/2 + e − 0.5 (OpenCV pixel centres). The fit's maximum and RMS error in pixels over that field
are reported with each record.

Files are untrusted: at most MAX_BYTES, MAX_IMAGES images, numbers finite and within bounds, no evaluation of
anything. A PTGui project from version 11 on is JSON; an older .pts is a panotools script ('o' lines), read when it has
them, and said so clearly when it has neither.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

SCHEMA = 'vantage.stitcher_import/1'
MAX_BYTES = 4_000_000
MAX_IMAGES = 64
N_SAMPLES = 400
# Hugin's projection numbers (SrcPanoImage::Projection) -> Vantage's name of the projection
HUGIN_PROJ = {0: 'rectilinear', 1: 'cylindrical', 2: 'circular_fisheye', 3: 'fullframe_fisheye', 4: 'equirectangular',
              8: 'orthographic', 10: 'stereographic', 20: 'thoby', 21: 'equisolid'}
SUPPORTED = ('rectilinear', 'circular_fisheye', 'fullframe_fisheye', 'orthographic', 'stereographic', 'thoby',
             'equisolid')


def proj_r(name: str, th):
    """P(θ): the ideal radius per unit focal length of a projection."""
    th = np.asarray(th, float)
    if name == 'rectilinear':
        return np.tan(np.minimum(th, math.radians(89.9)))
    if name in ('circular_fisheye', 'fullframe_fisheye'):
        return th
    if name == 'stereographic':
        return 2 * np.tan(th / 2)
    if name == 'equisolid':
        return 2 * np.sin(th / 2)
    if name == 'orthographic':
        return np.sin(np.minimum(th, math.pi / 2))
    if name == 'thoby':
        return 1.47 * np.sin(0.713 * th)
    raise ValueError(f'the {name} projection is not a camera lens')


@dataclass
class StitchImage:
    """One source image of a stitcher project with its lens and orientation as the stitcher has them."""
    index: int
    name: str
    width: int
    height: int
    projection: str
    fov_deg: float                    # horizontal field of view across the width
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    d: float = 0.0                    # optical centre right of the image centre, px
    e: float = 0.0                    # and below it, px
    g: float = 0.0                    # shear (not converted)
    t: float = 0.0
    yaw: float = 0.0                  # degrees, the stitcher's frame
    pitch: float = 0.0
    roll: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / float(proj_r(self.projection, math.radians(self.fov_deg) / 2))

    @property
    def usable(self) -> bool:
        return self.projection in SUPPORTED

    def radius(self, th) -> np.ndarray:
        """The stitcher's mapping: source-image radius in pixels from the optical centre of rays at θ (radians)."""
        ri = self.focal_px * proj_r(self.projection, th)
        R = min(self.width, self.height) / 2.0
        rho = ri / R
        return ri * (self.a * rho ** 3 + self.b * rho ** 2 + self.c * rho + 1.0 - self.a - self.b - self.c)

    def corner_theta(self) -> float:
        """θ (radians) of the image's farthest corner from the optical centre, by inverting radius() on a grid (the
        field the conversion covers; capped where the mapping stops rising)."""
        cx, cy = self.width / 2.0 + self.d, self.height / 2.0 + self.e
        far = max(math.hypot(x - cx, y - cy) for x in (0, self.width) for y in (0, self.height))
        top = math.radians(89.0) if self.projection == 'rectilinear' else math.radians(120.0)
        th = np.linspace(0.0, top, 4000)
        r = self.radius(th)
        rising = np.r_[True, np.diff(r) > 0]
        stop = int(np.argmin(rising)) if not rising.all() else len(th)
        th, r = th[:stop], r[:stop]
        k = int(np.searchsorted(r, far))
        return float(th[min(k, len(th) - 1)])


@dataclass
class StitchProject:
    kind: str                         # 'hugin' | 'ptgui' | 'ptgui-script'
    path: str
    images: list
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------- reading
def _num(v, lo=-1e7, hi=1e7) -> float:
    x = float(v)
    if not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f'{v!r} is out of range')
    return x


_TOKEN = re.compile(r'([A-Za-z]+)(=\d+|"[^"]*"|[-+0-9.eE]+)?')


def _tokens(line: str) -> dict:
    out = {}
    for k, v in _TOKEN.findall(line[1:]):
        if k not in out:
            out[k] = v
    return out


def parse_pto(text: str, path: str = '') -> StitchProject:
    """A Hugin project (or any panotools script with 'i' or 'o' image lines). Image sizes come from w/h, or an
    older script's '#-imgfile W H "name"' comment."""
    if len(text) > MAX_BYTES:
        raise ValueError('the project file is too large')
    lines = text.splitlines()
    img_lines = [ln for ln in lines if ln.startswith('i ')]
    kind = 'hugin'
    if not img_lines:
        img_lines = [ln for ln in lines if ln.startswith('o ')]
        kind = 'ptgui-script' if img_lines else kind
    files = [ln for ln in lines if ln.startswith('#-imgfile')]
    if not img_lines:
        raise ValueError('no image lines (i … or o …) in the file: not a Hugin or panotools project')
    if len(img_lines) > MAX_IMAGES:
        raise ValueError(f'{len(img_lines)} images: at most {MAX_IMAGES}')
    raw = [_tokens(ln) for ln in img_lines]
    proj = StitchProject(kind, path, [])

    def value(i, key, default=None):
        v = raw[i].get(key)
        if v is None or v == '':
            return default
        if v.startswith('='):                            # linked to another image's value
            j = int(v[1:])
            if not 0 <= j < len(raw) or j == i:
                raise ValueError(f'image {i}: {key}{v} links to no image')
            return value(j, key, default) if not raw[j].get(key, '').startswith('=') else default
        return v
    for i in range(len(raw)):
        name = (value(i, 'n', '') or '').strip('"')
        w, h = value(i, 'w'), value(i, 'h')
        if (w is None or h is None) and i < len(files):
            m = re.match(r'#-imgfile\s+(\d+)\s+(\d+)\s+"?([^"]*)"?', files[i])
            if m:
                w, h = w or m.group(1), h or m.group(2)
                name = name or m.group(3)
        if w is None or h is None:
            raise ValueError(f'image {i}: no width and height (w, h)')
        f = int(_num(value(i, 'f', 0), 0, 100))
        img = StitchImage(i, os.path.basename(name) or f'image {i}', int(_num(w, 16, 20000)), int(_num(h, 16, 20000)),
                          HUGIN_PROJ.get(f, f'projection {f}'), _num(value(i, 'v', 0), 0, 360))
        for k in ('a', 'b', 'c', 'd', 'e', 'g', 't'):
            setattr(img, k, _num(value(i, k, 0), -1e5, 1e5))
        img.yaw, img.pitch, img.roll = (_num(value(i, k, 0), -1e4, 1e4) for k in ('y', 'p', 'r'))
        _check(img)
        proj.images.append(img)
    return proj


def _check(img: StitchImage):
    if not img.usable:
        img.notes.append(f'{img.projection} is not a camera lens: skipped')
    elif not 0 < img.fov_deg < (179.0 if img.projection == 'rectilinear' else 360.0):
        img.notes.append(f'field of view {img.fov_deg:g}° is not usable: skipped')
        img.projection = 'invalid'
    if img.g or img.t:
        img.notes.append(f'shear g={img.g:g}, t={img.t:g} is not part of the Kannala–Brandt model and is left out')


# PTGui JSON: the keys a lens, an image and a position can use (any case); the tree is searched rather than assumed,
# since its layout differs between versions
_FILE_KEYS = ('filename', 'file', 'path', 'imagefilename')
_LENS_TYPES = (('circular', 'circular_fisheye'), ('fullframe', 'fullframe_fisheye'), ('fisheye', 'fullframe_fisheye'),
               ('rectilinear', 'rectilinear'), ('stereographic', 'stereographic'), ('equisolid', 'equisolid'),
               ('equalarea', 'equisolid'), ('orthographic', 'orthographic'), ('thoby', 'thoby'),
               ('equirect', 'equirectangular'), ('cylind', 'cylindrical'))


def _lens_type(v) -> str | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return HUGIN_PROJ.get(int(v))
    s = re.sub(r'[^a-z]', '', str(v).lower())
    return next((name for key, name in _LENS_TYPES if key in s), None)


def _params(d: dict) -> dict:
    """The lens and orientation figures a JSON mapping states directly (lower-cased keys)."""
    out = {}
    for k, v in d.items():
        kl = str(k).lower()
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            continue
        try:
            if kl in ('hfov', 'fov', 'horizontalfov'):
                out['fov'] = _num(v, 0, 360)
            elif kl in ('a', 'b', 'c', 'g', 't'):
                out[kl] = _num(v, -1e5, 1e5)
            elif kl in ('d', 'shiftx', 'horizontalshift', 'shift_x'):
                out['d'] = _num(v, -1e5, 1e5)
            elif kl in ('e', 'shifty', 'verticalshift', 'shift_y'):
                out['e'] = _num(v, -1e5, 1e5)
            elif kl in ('yaw', 'pitch', 'roll'):
                out[kl] = _num(v, -1e4, 1e4)
            elif kl in ('width', 'imagewidth', 'w'):
                out['w'] = int(_num(v, 16, 20000))
            elif kl in ('height', 'imageheight', 'h'):
                out['h'] = int(_num(v, 16, 20000))
            elif kl in ('lenstype', 'projection', 'lens_type', 'type') and _lens_type(v):
                out['proj'] = _lens_type(v)
            elif kl == 'fisheyefactor' and float(v) != 0.0:
                out['fisheyefactor'] = _num(v)
        except (TypeError, ValueError):
            continue
    return out


def _gather(d: dict, depth=0) -> dict:
    """d's own figures, then those of its non-image child mappings (lens, params, position …), d's own first."""
    out = {}
    if depth > 3:
        return out
    for k, v in d.items():
        if isinstance(v, dict) and not _is_image(v):
            for kk, vv in _gather(v, depth + 1).items():
                out.setdefault(kk, vv)
    own = _params(d)
    out.update(own)
    return out


def _is_image(d) -> bool:
    return isinstance(d, dict) and any(isinstance(d.get(k), str) for k in d if str(k).lower() in _FILE_KEYS)


def parse_pts_json(doc, path: str = '', default_size=None) -> StitchProject:
    """A PTGui (11 or later) JSON project. Each image's lens figures are its own or inherited from the group or
    project it sits in (a PTGui lens is shared by the images taken with it)."""
    proj = StitchProject('ptgui', path, [])
    found: list = []

    def walk(node, ctx, depth):
        if depth > 12 or len(found) > MAX_IMAGES:
            return
        if isinstance(node, dict):
            here = dict(ctx)
            here.update(_gather(node))
            if _is_image(node):
                name = next(node[k] for k in node if str(k).lower() in _FILE_KEYS and isinstance(node[k], str))
                found.append((name, here))
                return
            for v in node.values():
                if isinstance(v, (dict, list)):
                    walk(v, here, depth + 1)
        elif isinstance(node, list):
            for v in node[:1000]:
                walk(v, ctx, depth + 1)
    walk(doc, {}, 0)
    if not found:
        raise ValueError('no images with a file name in this PTGui project')
    if len(found) > MAX_IMAGES:
        raise ValueError(f'more than {MAX_IMAGES} images')
    for i, (name, p) in enumerate(found):
        w, h = p.get('w'), p.get('h')
        if (not w or not h) and default_size:
            w, h = int(default_size[0]), int(default_size[1])
            proj.warnings.append(f'{os.path.basename(name)}: no image size in the file; '
                                 f'{w} × {h} (the camera\'s) assumed')
        if not w or not h:
            raise ValueError(f'{os.path.basename(name)}: no image size in the file')
        img = StitchImage(i, os.path.basename(name), w, h, p.get('proj', 'unknown'), p.get('fov', 0.0),
                          *(p.get(k, 0.0) for k in ('a', 'b', 'c', 'd', 'e', 'g', 't')),
                          p.get('yaw', 0.0), p.get('pitch', 0.0), p.get('roll', 0.0))
        if 'fisheyefactor' in p:
            img.notes.append(f'PTGui\'s fisheye factor {p["fisheyefactor"]:g} is not read: the plain equidistant '
                             'fisheye is assumed')
        if img.projection == 'unknown':
            img.notes.append('no lens type in the file: skipped')
        _check(img)
        proj.images.append(img)
    return proj


def read(path: str, default_size=None) -> StitchProject:
    """A stitcher project from a file: .pto (Hugin) or .pts (PTGui JSON, or an older PTGui panotools script).
    default_size: (w, h) for images whose size the file does not state."""
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise ValueError(f'{os.path.basename(path)} is {size / 1e6:.1f} MB: a stitcher project is far smaller')
    with open(path, 'rb') as fh:
        raw = fh.read(MAX_BYTES + 1)
    text = raw.decode('utf-8', errors='replace')
    ext = os.path.splitext(path)[1].lower()
    stripped = text.lstrip('﻿ \t\r\n')
    if stripped.startswith('{'):
        try:
            doc = json.loads(stripped)
        except ValueError as e:
            raise ValueError(f'{os.path.basename(path)} looks like JSON but does not parse: {e}') from None
        return parse_pts_json(doc, path, default_size)
    if ext == '.pts':
        try:
            return parse_pto(text, path)
        except ValueError:
            raise ValueError(f'{os.path.basename(path)} is not JSON: PTGui writes JSON project files from version 11 '
                             'on, and this one is an older version with no panotools image lines Vantage can read. '
                             'Open and save it in PTGui 11 or later, or export a PTStitcher/Hugin script.') from None
    return parse_pto(text, path)


# ---------------------------------------------------------------- conversion
def kb_fit(img: StitchImage, n: int = N_SAMPLES) -> tuple:
    """(f, [k1..k4], fit dict) of the Kannala–Brandt model closest to the stitcher's mapping over the image."""
    top = img.corner_theta()
    th = np.linspace(top / n, top, n)
    r = img.radius(th)
    A = np.stack([th, th ** 3, th ** 5, th ** 7, th ** 9], 1)
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    f = float(coef[0])
    k = [float(x) / f for x in coef[1:]]
    err = A @ coef - r
    return f, k, {'max_px': float(np.abs(err).max()), 'rms_px': float(np.sqrt(np.mean(err ** 2))),
                  'theta_max_deg': math.degrees(top), 'samples': n}


def to_record(img: StitchImage, source: str = '') -> tuple:
    """(core.calib record, fit dict) of one image's lens; ValueError when the image has no camera lens."""
    from .calib import make_record
    if not img.usable:
        raise ValueError(f'{img.name}: ' + ('; '.join(img.notes) or f'{img.projection} is not supported'))
    f, k, fit = kb_fit(img)
    rec = make_record(img.width, img.height, f, f, img.width / 2.0 + img.d - 0.5, img.height / 2.0 + img.e - 0.5, k,
                      source=source or 'stitcher', date='')
    return rec, fit


def records(proj: StitchProject) -> list:
    """Every usable image's record, with core.calib.read_file's import keys ('hint': the image's file name, 'stem',
    'file') and 'fit' (the conversion's error) and 'index'."""
    out = []
    src = f'{os.path.basename(proj.path) or "stitcher"} ({"Hugin" if proj.kind == "hugin" else "PTGui"})'
    for img in proj.images:
        if not img.usable:
            continue
        rec, fit = to_record(img, src)
        stem = os.path.splitext(img.name)[0]
        rec.update(hint=stem, stem=stem, file=proj.path, fit=fit, index=img.index)
        out.append(rec)
    return out


def assign(proj: StitchProject, cams) -> dict:
    """{image index: camera uid}: an image whose file name contains a camera's tag goes to that camera (core.calib's
    matching), the others to the remaining cameras in order."""
    from .calib import match
    imgs = [i for i in proj.images if i.usable]
    recs = [{'hint': os.path.splitext(i.name)[0], 'stem': os.path.splitext(i.name)[0], 'index': i.index} for i in imgs]
    matched, _ = match(recs, list(cams))
    out = {r['index']: uid for uid, r in matched.items()}
    free = [c.uid for c in cams if c.uid not in out.values()]
    for img in imgs:
        if img.index not in out and free:
            out[img.index] = free.pop(0)
    return out


# ---------------------------------------------------------------- poses
def _axis_stitch(img: StitchImage) -> np.ndarray:
    """The optical axis in the stitcher's frame (any consistent sign convention: only angles between axes are used)."""
    y, p = math.radians(img.yaw), math.radians(img.pitch)
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])


def _axis_plan(cam) -> np.ndarray:
    from .lidar_calib import world_to_optical
    return world_to_optical(cam)[2].astype(float)


def _ang(a, b) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


def pose_comparison(proj: StitchProject, cams, assignment: dict) -> dict:
    """The stitcher's orientations against the plan, in what any frame agrees on: the angle between every two
    cameras' optical axes (stitcher, plan, difference), and each camera's axis after the one rotation that best lays
    the stitcher's axes onto the plan's (Kabsch; its mirror image too, since a stitcher's yaw may turn the other way:
    the closer one is kept). Nothing is applied."""
    by_uid = {c.uid: c for c in cams}
    pairs = [(img, by_uid[assignment[img.index]]) for img in proj.images
             if img.usable and assignment.get(img.index) in by_uid]
    out = {'frame': 'the stitcher\'s frame is arbitrary: only angles between cameras are compared; poses are not '
                    'applied', 'pairs': [], 'cameras': []}
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            (a, ca), (b, cb) = pairs[i], pairs[j]
            s = _ang(_axis_stitch(a), _axis_stitch(b))
            p = _ang(_axis_plan(ca), _axis_plan(cb))
            out['pairs'].append({'cameras': [ca.tag, cb.tag], 'stitcher_deg': round(s, 2), 'plan_deg': round(p, 2),
                                 'difference_deg': round(s - p, 2)})
    if len(pairs) >= 2:
        S = np.array([_axis_stitch(a) for a, _ in pairs])
        P = np.array([_axis_plan(c) for _, c in pairs])
        best = None
        for mirror in (False, True):
            Sm = S * np.array([1.0, -1.0, 1.0]) if mirror else S
            U, _, Vt = np.linalg.svd(Sm.T @ P)
            D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
            R = (U @ D @ Vt).T                           # stitcher -> vehicle
            res = [_ang(R @ s, p) for s, p in zip(Sm, P)]
            rms = math.sqrt(sum(x * x for x in res) / len(res))
            if best is None or rms < best[0]:
                best = (rms, res, mirror)
        out['fit_rms_deg'] = round(best[0], 3)
        out['mirrored'] = best[2]
        for (img, c), r in zip(pairs, best[1]):
            out['cameras'].append({'camera': c.tag, 'image': img.name, 'stitcher_ypr_deg': [img.yaw, img.pitch,
                                                                                            img.roll],
                                   'axis_off_plan_deg': round(r, 2)})
    return out


# ---------------------------------------------------------------- one call for the dialog, the batch and the assistant
def import_doc(proj: StitchProject, project, variant=None, assignment: dict | None = None) -> dict:
    """What the import would do: per image its lens, the converted record, the fit error, the camera it goes to and
    the checks against that camera; the pose comparison; the warnings."""
    from . import calib
    v = variant or project.variant
    cams = list(v.cameras)
    assignment = assign(proj, cams) if assignment is None else assignment
    by_uid = {c.uid: c for c in cams}
    rows = []
    for img in proj.images:
        row = {'index': img.index, 'image': img.name, 'size': [img.width, img.height], 'projection': img.projection,
               'fov_deg': img.fov_deg, 'abc': [img.a, img.b, img.c], 'shift_px': [img.d, img.e],
               'notes': list(img.notes)}
        if img.usable:
            rec, fit = to_record(img)
            row['record'] = calib.clean_record(rec)
            row['fit'] = {k: round(x, 4) if isinstance(x, float) else x for k, x in fit.items()}
            c = by_uid.get(assignment.get(img.index))
            if c is not None:
                row['camera'] = c.tag
                row['checks'] = calib.problems(rec, project.module_for(c), project.nominal_lens_for(c))
        rows.append(row)
    return {'schema': SCHEMA, 'file': os.path.basename(proj.path), 'kind': proj.kind, 'images': rows,
            'poses': pose_comparison(proj, cams, assignment), 'warnings': list(proj.warnings),
            'model': 'Kannala-Brandt (cv::fisheye) fitted to the stitcher\'s panotools mapping; OpenCV pixel '
                     'coordinates at each image\'s size'}


def apply_records(proj: StitchProject, project, assignment: dict, variant=None) -> dict:
    """{camera uid: record} for the assigned usable images (the caller stores them, one undo step)."""
    from . import calib
    v = variant or project.variant
    uids = {c.uid for c in v.cameras}
    out = {}
    src = f'{os.path.basename(proj.path) or "stitcher"} ({"Hugin" if proj.kind == "hugin" else "PTGui"})'
    for img in proj.images:
        uid = assignment.get(img.index)
        if img.usable and uid in uids:
            rec, _ = to_record(img, src)
            out[uid] = calib.clean_record(rec)
    return out


def batch(project, eng, args, helpers) -> int:
    """--import-stitcher FILE: read a Hugin or PTGui project, apply each image's lens as the matching camera's unit
    calibration (by file name, else in order) and print the import document (with the pose comparison). Exit 4 when
    the file cannot be read or no image matches a camera."""
    import sys
    v = project.variant
    cams = list(v.cameras)
    first = cams[0] if cams else None
    size = None
    if first is not None:
        m = project.module_for(first)
        size = (m.width_px, m.height_px)
    try:
        proj = read(args.import_stitcher, size)
    except (OSError, ValueError) as e:
        print(f'import-stitcher: {e}', file=sys.stderr)
        return 4
    assignment = assign(proj, cams)
    doc = import_doc(proj, project, v, assignment)
    recs = apply_records(proj, project, assignment, v)
    for c in v.cameras:
        if c.uid in recs:
            c.calib = recs[c.uid]
    doc['applied'] = [c.tag for c in v.cameras if c.uid in recs]
    helpers['out'](doc, getattr(args, 'stitcher_out', None) or '-')
    return 0 if recs else 4
