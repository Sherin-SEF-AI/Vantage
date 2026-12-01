"""Sensor modes: a camera that records a crop (or a binned copy) of its module's full frame.

A module lists its readout modes besides the full frame (Module.modes, lens.SensorMode); a camera picks one by id
(Camera.mode_id, '' = the full frame) and may set the window's first row itself (Camera.mode_y0_px, -1 = the mode's
own). Project.module_for(cam) hands every part of Vantage the module as the camera sees it in that mode (apply): an
image of the mode's size, pixels `scale` times the full frame's (so the focal length in pixels shrinks with binning),
and a `window` that tells lens.resolve where the window lies on the full frame, so the principal point moves with the
window's offset. The analysis, synthetic captures, the installation check, remaps, link and recording budgets and
the exports all read the camera's module that way, so a crop camera's field of view and coverage really shrink.

A lens, nominal or a unit calibration, is always stated on the full frame (its pp_offset_px from the full frame's
centre, in full-frame pixels). A unit calibration record is made at some resolution: record_on_full_frame maps one
made at the full frame or in the camera's mode (either scaled by a whole-image factor) onto the full frame, and refuses
(RecordSizeError, a plain message) one whose size fits neither.

e-con's STURDeCAM31 has one such mode on the Jetson, 1920 × 1080 (lens.STURDECAM31_MODES): a centred window is
assumed, since the camera's MCU decides which rows it reads out.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .lens import Module, SensorMode, resolve

FULL = ''                      # the mode id of the full frame
CUT_FRAC = 0.05                # a mode that takes this share of the vertical field away is an issue …
CUT_MIN_DEG = 1.0              # … and at least this many degrees
ASPECT_TOL = 0.005             # a record "fits" an image whose aspect matches within this (as calib.problems)


class RecordSizeError(ValueError):
    """A unit calibration made at a size that fits neither the camera's mode nor its full frame."""


# =========================================================================== modes of a module
def full_size(module: Module) -> tuple[int, int]:
    """The full frame (width, height) of a module, or of the module a mode's view was made from."""
    win = getattr(module, 'window', ()) or ()
    return (int(win[0]), int(win[1])) if len(win) == 5 else (int(module.width_px), int(module.height_px))


def full_mode(module: Module) -> SensorMode:
    """The full frame as a mode (id '')."""
    w, h = full_size(module)
    return SensorMode(id=FULL, label='Full frame', width_px=w, height_px=h, x0_px=0, y0_px=0, scale=1,
                      fps=float(module.fps), source='the module\'s full frame')


def _fits(module: Module, m: SensorMode) -> bool:
    w, h = full_size(module)
    return m.x0_px + m.width_px * m.scale <= w and m.y0_px + m.height_px * m.scale <= h


def modes_of(module: Module) -> list[SensorMode]:
    """The full frame first, then the module's own modes whose window lies on its full frame."""
    out, seen = [full_mode(module)], {FULL}
    for m in getattr(module, 'modes', None) or []:
        if isinstance(m, SensorMode) and m.id not in seen and _fits(module, m):
            out.append(m)
            seen.add(m.id)
    return out


def find(module: Module, mode_id: str) -> SensorMode | None:
    """The mode of that id (the full frame for ''), or None when the module has no such mode."""
    return next((m for m in modes_of(module) if m.id == (mode_id or FULL)), None)


def row_range(module: Module, mode: SensorMode) -> tuple[int, int]:
    """The first rows (lowest, highest) a mode's window can start at on the full frame."""
    return 0, max(0, full_size(module)[1] - mode.height_px * mode.scale)


def window(module: Module, mode: SensorMode, y0: int = -1) -> tuple:
    """(full width, full height, x0, y0, scale) of the mode's window; y0 ≥ 0 sets its first row (held on the frame)."""
    w, h = full_size(module)
    lo, hi = row_range(module, mode)
    y = mode.y0_px if y0 is None or int(y0) < 0 else min(max(int(y0), lo), hi)
    return float(w), float(h), float(mode.x0_px), float(y), float(mode.scale)


def apply(module: Module, mode_id: str, y0: int = -1) -> Module:
    """The module as a camera recording in mode mode_id sees it: the mode's image size, pixels `scale` times the full
    frame's, the mode's frame rate, and the window on the full frame (lens.resolve moves the principal point by it).
    The full frame, an unknown mode or a module that is already a mode's view come back as they are."""
    if not mode_id or getattr(module, 'window', ()):
        return module
    m = find(module, mode_id)
    if m is None or m.id == FULL:
        return module
    return replace(module, width_px=int(m.width_px), height_px=int(m.height_px),
                   pixel_um=float(module.pixel_um) * m.scale, fps=float(m.fps or module.fps),
                   window=window(module, m, y0), modes=list(module.modes))


def full_module(module: Module) -> Module:
    """The full-frame module a mode's view was made from (its geometry; the frame rate stays the view's)."""
    win = getattr(module, 'window', ()) or ()
    if len(win) != 5:
        return module
    return replace(module, width_px=int(win[0]), height_px=int(win[1]), pixel_um=float(module.pixel_um) / win[4],
                   window=())


# =========================================================================== a camera's mode
def library_module(project, cam) -> Module:
    """The camera's module as the library holds it (full frame)."""
    return project.modules.get(cam.module_id) or next(iter(project.modules.values()))


def mode_for(project, cam) -> SensorMode:
    """The mode the camera records in (the full frame when it names none, or one its module does not have)."""
    lib = library_module(project, cam)
    return find(lib, getattr(cam, 'mode_id', '') or FULL) or full_mode(lib)


def image_size(project, cam) -> tuple[int, int]:
    """(width, height) of the images the camera records, in its mode."""
    m = project.module_for(cam)
    return int(m.width_px), int(m.height_px)


def check(project, cam) -> str:
    """Why the camera's mode settings do not fit its module ('' when they do): edit_project refuses them."""
    lib = library_module(project, cam)
    mid = getattr(cam, 'mode_id', '') or FULL
    m = find(lib, mid)
    if m is None:
        ids = ', '.join(repr(x.id) for x in modes_of(lib))
        return f'mode {mid!r} is not one of {lib.name}\'s modes ({ids}; \'\' is the full frame)'
    y0 = int(getattr(cam, 'mode_y0_px', -1))
    lo, hi = row_range(lib, m)
    if y0 >= 0 and m.id != FULL and not lo <= y0 <= hi:
        return f'mode_y0_px {y0}: the {m.label or m.id} window starts on rows {lo} to {hi} (-1 = the mode\'s own, {m.y0_px})'
    return ''


def _signed_angles(intr, u, v):
    d, th = intr.unproject(np.asarray(u, float), np.asarray(v, float))
    th = np.minimum(th, intr.max_theta)
    return np.degrees(np.where(np.asarray(v, float) < intr.cy, -th, th))


def vertical_field(intr) -> float:
    """The vertical field (degrees) through the principal point's column, from the lens model: the angle between
    the rays of the top and bottom edges' pixels (each held to the image circle)."""
    a = _signed_angles(intr, [intr.cx, intr.cx], [0.0, float(intr.height)])
    return float(a.max() - a.min())


def fields(project, cam) -> dict:
    """The camera's vertical and horizontal fields in its mode and at the full frame (lens model, its unit calibration
    when it has one), degrees."""
    view = project.module_for(cam)
    lens = project.lens_for(cam)
    full = full_module(view)
    a, b = resolve(view, lens), resolve(full, lens)

    def h_field(intr):
        d, th = intr.unproject(np.array([0.0, float(intr.width)]), np.array([intr.cy, intr.cy]))
        th = np.degrees(np.minimum(th, intr.max_theta))
        return float(th.sum()) if 0 <= intr.cx <= intr.width else float(abs(th[0] - th[1]))
    return {'vfov_deg': vertical_field(a), 'full_vfov_deg': vertical_field(b), 'hfov_deg': h_field(a),
            'full_hfov_deg': h_field(b)}


def describe(project, cam) -> dict:
    """The camera's mode for the assistant and MCP (get_camera, get_overview)."""
    lib = library_module(project, cam)
    m = mode_for(project, cam)
    view = project.module_for(cam)
    win = getattr(view, 'window', ()) or (float(lib.width_px), float(lib.height_px), 0.0, 0.0, 1.0)
    W, H, x0, y0, s = (int(v) for v in win)
    out = {'id': m.id, 'label': m.label, 'width_px': int(view.width_px), 'height_px': int(view.height_px),
           'full_frame_px': [W, H], 'window_px': [x0, y0, x0 + int(view.width_px) * s, y0 + int(view.height_px) * s],
           'scale': s, 'fps': float(view.fps), 'source': m.source,
           'modes': [{'id': x.id, 'label': x.label, 'width_px': x.width_px, 'height_px': x.height_px}
                     for x in modes_of(lib)]}
    if getattr(cam, 'mode_id', '') and m.id != cam.mode_id:
        out['note'] = f'mode {cam.mode_id!r} is not one of {lib.name}\'s: the full frame is used'
    if m.id != FULL:
        out['row_offset_set_by_user'] = int(getattr(cam, 'mode_y0_px', -1)) >= 0
        try:
            f = fields(project, cam)
            out['vfov_deg'], out['full_vfov_deg'] = round(f['vfov_deg'], 1), round(f['full_vfov_deg'], 1)
        except (ValueError, FloatingPointError):
            pass
    return out


# =========================================================================== unit calibrations
def _aspect_fits(rw, rh, w, h) -> bool:
    return abs(rw / rh - w / h) <= ASPECT_TOL * w / h


def record_on_full_frame(rec: dict, module: Module) -> tuple:
    """A unit calibration record (OpenCV pixel coordinates, any resolution) on the module's full frame:
    (fx, fy, cx, cy, full width, full height, full-frame pixel pitch mm), cx and cy in Vantage's pixel coordinates
    (centres at i + ½). module: the camera's module as module_for gives it (a mode's view or the full frame).

    A record made at the full frame (or scaled from it) is scaled onto it; one made in the camera's mode (or scaled
    from it) is placed through the mode's window; on a full-frame camera a record of exactly one of the module's
    modes' sizes is placed through that mode's window. A mode's view refuses (RecordSizeError) a record that fits
    neither its mode nor its full frame; a full-frame camera scales any other record onto its frame, as before modes
    existed (calib.problems flags a wrong aspect)."""
    rw, rh = float(rec['width']), float(rec['height'])
    win = getattr(module, 'window', ()) or ()
    if len(win) == 5:
        W, H, x0, y0, s = (float(v) for v in win)
        w, h = float(module.width_px), float(module.height_px)
        pm = float(module.pixel_um) / s * 1e-3
        full = _aspect_fits(rw, rh, W, H)
        own = _aspect_fits(rw, rh, w, h)
        if own and (not full or (rw, rh) == (w, h) or not (rw, rh) == (W, H)):
            sx, sy = w / rw, h / rh                    # the mode's own image (scaled), through its window
            return (float(rec['fx']) * sx * s, float(rec['fy']) * sy * s, (float(rec['cx']) + 0.5) * sx * s + x0,
                    (float(rec['cy']) + 0.5) * sy * s + y0, W, H, pm)
        if full:
            sx, sy = W / rw, H / rh
            return (float(rec['fx']) * sx, float(rec['fy']) * sy, (float(rec['cx']) + 0.5) * sx,
                    (float(rec['cy']) + 0.5) * sy, W, H, pm)
        raise RecordSizeError(f'A calibration made at {int(rw)} × {int(rh)} fits neither this camera\'s '
                              f'{int(w)} × {int(h)} mode nor its full {int(W)} × {int(H)} frame, so it is not used: '
                              'calibrate in the mode the camera records in, or at the full frame.')
    W, H = float(module.width_px), float(module.height_px)
    pm = module.pixel_um * 1e-3
    if (rw, rh) != (W, H):
        for m in modes_of(module)[1:]:                 # a record made in one of the module's modes
            if (rw, rh) == (float(m.width_px), float(m.height_px)) and not _aspect_fits(rw, rh, W, H):
                return record_on_full_frame(rec, apply(module, m.id))
    sx = W / rw
    sy = H / rh
    fx, fy = float(rec['fx']) * sx, float(rec['fy']) * sy
    cx, cy = (float(rec['cx']) + 0.5) * sx, (float(rec['cy']) + 0.5) * sy
    return fx, fy, cx, cy, W, H, pm


def fit_message(rec: dict, module: Module) -> str:
    """'' when a record can be used on this camera's module (record_on_full_frame), else the reason."""
    try:
        record_on_full_frame(rec, module)
    except RecordSizeError as e:
        return str(e)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return ''                                      # (a malformed record: calib.problems says what is missing)
    return ''


def _through_window(rec: dict, module: Module) -> bool:
    """True when record_on_full_frame places this record through a mode's window rather than by scaling it onto the
    full frame of a full-frame camera."""
    if len(getattr(module, 'window', ()) or ()) == 5:
        return True
    rw, rh = float(rec['width']), float(rec['height'])
    W, H = float(module.width_px), float(module.height_px)
    return (rw, rh) != (W, H) and not _aspect_fits(rw, rh, W, H) and any(
        (rw, rh) == (float(m.width_px), float(m.height_px)) for m in modes_of(module)[1:])


def recast(rec: dict, module: Module) -> dict:
    """The record as the camera's own image sees it (record_in_image) when it goes through a mode's window, else the
    record as it is (a full-frame camera scales it as before). For the record checks (calib.problems)."""
    try:
        return record_in_image(rec, module) if _through_window(rec, module) else rec
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return rec


def module_for_images(module: Module, w: int, h: int) -> Module:
    """The module to calibrate images of w × h against: the full frame when the camera records in a mode but the
    images have the full frame's aspect (a calibration made at the full frame is mapped into the mode later), else the
    module as it is."""
    if len(getattr(module, 'window', ()) or ()) != 5 or h <= 0:
        return module
    W, H = full_size(module)
    if _aspect_fits(w, h, W, H) and not _aspect_fits(w, h, module.width_px, module.height_px):
        return full_module(module)
    return module


def record_in_image(rec: dict, module: Module) -> dict:
    """The record expressed in the camera's own image (its mode, or the full frame): the size, fx, fy, cx, cy
    (OpenCV pixel coordinates) at module's resolution. Raises RecordSizeError as record_on_full_frame."""
    fx, fy, cx, cy, W, H, _ = record_on_full_frame(rec, module)
    win = getattr(module, 'window', ()) or ()
    x0, y0, s = (float(win[2]), float(win[3]), float(win[4])) if len(win) == 5 else (0.0, 0.0, 1.0)
    return dict(rec, width=int(module.width_px), height=int(module.height_px), fx=fx / s, fy=fy / s,
                cx=(cx - x0) / s - 0.5, cy=(cy - y0) / s - 0.5)


# =========================================================================== issues
def issues(project, vg=None) -> list:
    """A camera whose mode takes a noticeable part of its vertical field away (by how much), a mode its module does
    not have, and a unit calibration whose size fits neither the camera's mode nor its full frame."""
    from .rules import Issue
    out = []
    for c in project.variant.cameras:
        mid = getattr(c, 'mode_id', '') or FULL
        lib = library_module(project, c)
        if mid != FULL:
            m = find(lib, mid)
            if m is None:
                out.append(Issue('warning', f'{c.tag}: mode {mid!r} is not one of {lib.name}\'s modes: the full '
                                 f'frame is used.', c.tag, [c.uid]))
            else:
                try:
                    f = fields(project, c)
                except (ValueError, FloatingPointError):
                    f = None
                cut = f['full_vfov_deg'] - f['vfov_deg'] if f else 0.0
                if f and math.isfinite(cut) and cut >= max(CUT_MIN_DEG, CUT_FRAC * f['full_vfov_deg']):
                    view = project.module_for(c)
                    y0, s = int(view.window[3]), int(view.window[4])
                    W, H = full_size(lib)
                    where = (f'rows {y0}–{y0 + view.height_px * s - 1}' +
                             (', a centred window assumed' if int(getattr(c, 'mode_y0_px', -1)) < 0 and
                              'assumed' in m.source else ''))
                    out.append(Issue('warning', f'{c.tag} records the {m.label or m.id} ({view.width_px} × '
                                     f'{view.height_px} of the {W} × {H} frame, {where}): its vertical field is '
                                     f'{f["vfov_deg"]:.1f}° instead of {f["full_vfov_deg"]:.1f}°, {cut:.1f}° '
                                     f'({100 * cut / f["full_vfov_deg"]:.0f} %) less.', c.tag, [c.uid]))
        if c.calib:
            msg = fit_message(c.calib, project.module_for(c))
            if msg:
                out.append(Issue('serious', f'{c.tag}: {msg} The library lens is used instead.', c.tag, [c.uid]))
    return out


# =========================================================================== the batch option
SCHEMA = 'vantage.sensor_modes/1'


def to_doc(project) -> dict:
    """Every camera of the active variant with its mode, image size, window and fields, and the modes' issues."""
    cams = []
    for c in project.variant.cameras:
        cams.append({'camera': c.tag, 'module': library_module(project, c).name, **describe(project, c)})
    return {'schema': SCHEMA, 'variant': project.variant.name, 'cameras': cams,
            'issues': [{'severity': i.severity, 'message': i.message, 'cameras': i.objects} for i in issues(project)]}


def with_modes(project, spec: str):
    """A copy of the project with the modes of 'TAG=ID[,TAG=ID…]' set (ID 'full' or empty: the full frame). Raises
    ValueError naming a camera or a mode that is not there."""
    p = project.snapshot()
    for part in (x.strip() for x in str(spec or '').split(',') if x.strip()):
        tag, sep, mid = part.partition('=')
        c = p.variant.by_tag(tag.strip()) if sep else None
        if c is None:
            raise ValueError(f'{part!r}: TAG=MODE with a camera of {p.variant.name!r} '
                             f'({", ".join(x.tag for x in p.variant.cameras)})')
        c.mode_id = '' if mid.strip().lower() in ('', 'full') else mid.strip()
        why = check(p, c)
        if why:
            raise ValueError(f'{c.tag}: {why}')
    return p


def batch(project, eng, args, helpers) -> int:
    """--sensor-modes [OUT.json], with --sensor-modes-try TAG=ID[,…]. 3: a unit calibration that fits neither its
    camera's mode nor its full frame; 2: an unknown camera or mode in --sensor-modes-try."""
    import sys
    p = project
    spec = getattr(args, 'sensor_modes_try', None)
    if spec:
        try:
            p = with_modes(project, spec)
        except ValueError as e:
            print(f'sensor modes: {e}', file=sys.stderr)
            return 2
    doc = to_doc(p)
    helpers['out'](doc, args.sensor_modes)
    print('sensor modes:', file=sys.stderr)
    for c in doc['cameras']:
        cut = (f', vertical field {c["vfov_deg"]:g}° of {c["full_vfov_deg"]:g}°' if 'vfov_deg' in c else '')
        print(f'  {c["camera"]}: {c["label"] or c["id"] or "full frame"} {c["width_px"]} × {c["height_px"]}{cut}',
              file=sys.stderr)
    for i in doc['issues']:
        print(f'  {i["severity"]}: {i["message"]}', file=sys.stderr)
    return 3 if any(i['severity'] in ('critical', 'serious') for i in doc['issues']) else 0
