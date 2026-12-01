"""A ChArUco calibration board shown on a screen (no Qt).

A monitor is flat to a fraction of a millimetre and its pixels are laid out exactly, so a board drawn on it in whole
screen pixels has a known square size: the pixel pitch times the square's pixels. The pitch comes, best first, from a
pitch the user measured, the screen's stated active width in mm, the size the monitor reports about itself (EDID,
through Qt: sometimes rounded or wrong, so it is checked with a ruler), or the stated diagonal with square pixels
assumed. The user checks it in any case: the length of N squares along the board's top edge, measured with a ruler;
a measured length replaces the pitch (corrected()).

What is checked
- A square of fewer than MIN_SCREEN_SQUARE_PX screen pixels: the screen's own sub-pixel layout and any scaling blur
  the corners (heuristic).
- The lens: at its nearest sharp distance (the lens's focus_near: the H05R2's datasheet states 0.35 m) the board
  must still be read (each square at least MIN_CAMERA_SQUARE_PX camera pixels where the lens magnifies least, near
  its image corner: an assumed threshold for 5 × 5 markers at three quarters of the square) and should cover a fair
  share of the lens's field; a small screen at that distance covers little of a wide lens, so many positions are
  needed to bring corners to the image's corners. The farthest distance at which the squares are still read is
  given with the nearest, and the positions a sweep of the field takes.

The board itself is core.calib's CharucoSpec (dictionary DICT_5X5_1000, OpenCV's current layout), centred on the
screen with a white margin, every square the same whole number of screen pixels.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .calib import CHARUCO_DICT, CharucoSpec

MIN_SCREEN_SQUARE_PX = 8              # heuristic: smaller squares are blurred by the screen's sub-pixels and scaling
MIN_CAMERA_SQUARE_PX = 20.0           # assumed: a square this many camera pixels reads its 5 × 5 marker reliably
DEFAULT_NEAR_M = 0.30                 # assumed nearest distance when the lens states no focus range
MAX_MARKERS = 1000                    # DICT_5X5_1000
FAIR_SHARE = 0.35                     # below this share of the lens's horizontal field at the nearest distance: warn
SCHEMA = 'vantage.screen_board/1'


@dataclass
class Screen:
    """A screen: its resolution in pixels and what is known of its size (any one is enough)."""
    width_px: int
    height_px: int
    width_mm: float = 0.0             # active area, as the screen's datasheet states it
    height_mm: float = 0.0
    diagonal_in: float = 0.0          # stated diagonal (square pixels assumed)
    pitch_mm: float = 0.0             # a measured pixel pitch: wins over everything else
    reported_mm: tuple = (0.0, 0.0)   # the size the monitor reports (EDID via Qt): used when nothing else is given
    name: str = ''

    def __post_init__(self):
        self.width_px, self.height_px = int(self.width_px), int(self.height_px)
        if not (16 <= self.width_px <= 20000 and 16 <= self.height_px <= 20000):
            raise ValueError(f'screen resolution {self.width_px} × {self.height_px} is out of range')

    def pitch(self) -> tuple[float, str]:
        """(pixel pitch mm, where it comes from). ValueError when nothing gives it."""
        def ok(v):
            return isinstance(v, (int, float)) and math.isfinite(v) and v > 0
        if ok(self.pitch_mm):
            return float(self.pitch_mm), 'measured pixel pitch'
        if ok(self.width_mm):
            return self.width_mm / self.width_px, 'stated width'
        if ok(self.height_mm):
            return self.height_mm / self.height_px, 'stated height'
        if ok(self.diagonal_in):
            return self.diagonal_in * 25.4 / math.hypot(self.width_px, self.height_px), \
                'stated diagonal (square pixels assumed)'
        rw = self.reported_mm[0] if len(self.reported_mm) > 0 else 0
        if ok(rw) and rw >= 50:                              # a monitor that reports nothing says 0 (or a token size)
            return rw / self.width_px, 'size the monitor reports (EDID): check it with the ruler'
        raise ValueError('give the screen\'s diagonal, its width in mm or a measured pixel pitch')


@dataclass
class ScreenBoard:
    """The board to show on a screen and what it means for the calibration."""
    spec: CharucoSpec
    square_px: int
    screen: Screen
    pitch_mm: float
    pitch_source: str
    offset_px: tuple                  # top-left of the board on the screen
    ruler_squares: int
    ruler_mm: float
    near_m: float = 0.0               # nearest sharp distance (the lens's focus_near, else assumed)
    near_source: str = ''
    far_m: float = 0.0                # farthest distance at which the squares are still read (0: no lens given)
    field_deg: tuple = (0.0, 0.0)     # the board's angular size at near_m (h, v)
    lens_fov_deg: tuple = (0.0, 0.0)  # the lens's horizontal and vertical field
    positions: tuple = (0, 0)         # board positions across and down a sweep of the field takes at near_m
    warnings: list = field(default_factory=list)

    @property
    def square_mm(self) -> float:
        return self.spec.square_mm

    def ruler_text(self) -> str:
        return (f'Measure {self.ruler_squares} squares along the board\'s top edge with a ruler: they should span '
                f'{self.ruler_mm:.1f} mm. If they do not, enter what you measure: the square size follows it.')

    def distance_text(self) -> str:
        if not self.far_m:
            return ''
        if self.far_m < self.near_m:
            return f'The squares are too small to read at {self.near_m:.2f} m, the nearest sharp distance.'
        return (f'Hold the camera {self.near_m:.2f} to {self.far_m:.2f} m from the screen (nearest: '
                f'{self.near_source}; farthest: squares of {MIN_CAMERA_SQUARE_PX:.0f} camera pixels, assumed).')

    def image(self) -> np.ndarray:
        """The whole screen (height_px, width_px) as grey uint8: the board on white."""
        out = np.full((self.screen.height_px, self.screen.width_px), 255, np.uint8)
        b = self.spec.image(self.square_px)
        x0, y0 = self.offset_px
        out[y0:y0 + b.shape[0], x0:x0 + b.shape[1]] = b
        return out

    def to_dict(self) -> dict:
        return {'schema': SCHEMA, 'board': self.spec.to_dict(), 'square_px': self.square_px,
                'screen': {k: v for k, v in asdict(self.screen).items()}, 'pitch_mm': self.pitch_mm,
                'pitch_source': self.pitch_source, 'offset_px': list(self.offset_px),
                'ruler': {'squares': self.ruler_squares, 'length_mm': round(self.ruler_mm, 3),
                          'text': self.ruler_text()},
                'near_m': round(self.near_m, 3), 'near_source': self.near_source, 'far_m': round(self.far_m, 3),
                'field_deg_at_near': [round(x, 1) for x in self.field_deg],
                'lens_fov_deg': [round(x, 1) for x in self.lens_fov_deg], 'positions': list(self.positions),
                'distance': self.distance_text(), 'warnings': list(self.warnings)}


def _min_magnification(module, lens) -> tuple[float, tuple, float]:
    """(camera pixels per radian where the lens magnifies least inside its image (the image corner of a fisheye),
    (horizontal, vertical) field in degrees, nearest focus m or 0)."""
    from .lens import resolve
    intr = resolve(module, lens)
    us = np.array([0.5, intr.width - 0.5, intr.width / 2, intr.width / 2, 0.5, intr.width - 0.5])
    vs = np.array([intr.height / 2, intr.height / 2, 0.5, intr.height - 0.5, 0.5, 0.5])
    d, th = intr.unproject(us, vs)
    fov_h = math.degrees(float(th[0] + th[1]))
    fov_v = math.degrees(float(th[2] + th[3]))
    # the local magnification (pixels per radian of ray) at the image corner and the centre, the smaller of its two
    # directions: the lens's own Jacobian at a point 1 m along each ray
    J = intr.jacobian(np.stack([d[4], np.array([0.0, 0.0, 1.0])]))
    mags = []
    for k, dd in enumerate((d[4], np.array([0.0, 0.0, 1.0]))):
        e1 = np.cross(dd, [0.0, 1.0, 0.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(dd, [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(dd, e1)
        mags.append(min(np.linalg.norm(J[k] @ e1), np.linalg.norm(J[k] @ e2)))
    corner_ok = bool(th[4] <= intr.max_theta)
    mag = min(mags) if corner_ok else mags[1]
    return float(mag), (fov_h, fov_v), float(getattr(lens, 'focus_near_m', 0.0) or 0.0)


def plan(screen: Screen, square_px: int | None = None, module=None, lens=None,
         min_camera_px: float = MIN_CAMERA_SQUARE_PX, near_m: float | None = None) -> ScreenBoard:
    """The board for this screen. square_px: the square's side in screen pixels (default: the smallest whose squares
    the lens (module + lens) still reads at twice its nearest sharp distance, else a board of about 16 squares
    across). near_m: the nearest distance the camera is held at (default the lens's focus_near, else 0.3 m, assumed)."""
    pitch, source = screen.pitch()
    W, H = screen.width_px, screen.height_px
    mag, fov, focus = (None, (0.0, 0.0), 0.0)
    if module is not None and lens is not None:
        mag, fov, focus = _min_magnification(module, lens)
    if near_m and near_m > 0:
        near, near_src = float(near_m), 'as given'
    elif focus > 0:
        near, near_src = focus, f'the lens\'s focus_near, {focus:.2f} m'
    else:
        near, near_src = DEFAULT_NEAR_M, f'{DEFAULT_NEAR_M:.2f} m, assumed'
    if square_px is None:
        if mag:
            want_mm = min_camera_px * (2 * near) / mag * 1000.0
            square_px = int(math.ceil(want_mm / pitch))
        else:
            square_px = int(W // 16)
        # at least 3 squares down, at most the dictionary's markers, at least the screen's minimum
        square_px = max(MIN_SCREEN_SQUARE_PX, min(square_px, H // 4))
        while (W // square_px) * (H // square_px) // 2 > MAX_MARKERS:
            square_px += 1
    square_px = int(square_px)
    if square_px < 1:
        raise ValueError('the square must be at least one screen pixel')
    sx, sy = W // square_px, H // square_px
    if sx < 3 or sy < 3:
        raise ValueError(f'{square_px} px squares leave {sx} × {sy} squares on a {W} × {H} screen: at least 3 × 3 '
                         'are needed')
    spec = CharucoSpec(sx, sy, square_px * pitch, 0.0, CHARUCO_DICT)
    off = ((W - sx * square_px) // 2, (H - sy * square_px) // 2)
    n = min(10, sx)
    board = ScreenBoard(spec, square_px, screen, pitch, source, off, n, n * spec.square_mm, near, near_src)
    warn = board.warnings
    if square_px < MIN_SCREEN_SQUARE_PX:
        warn.append(f'Each square is {square_px} screen pixels, under {MIN_SCREEN_SQUARE_PX}: the screen\'s '
                    'sub-pixels and any display scaling blur the corners. Use larger squares.')
    if sx * sy < 24:
        warn.append(f'Only {sx} × {sy} squares fit: few corners per view. Use smaller squares or a larger screen.')
    if 'reported' in source:
        warn.append('The square size comes from the size the monitor reports about itself, which is often rounded: '
                    'measure the squares with a ruler.')
    bw, bh = spec.size_mm()
    board.field_deg = (math.degrees(2 * math.atan(bw / 2000.0 / near)), math.degrees(2 * math.atan(bh / 2000.0 / near)))
    if mag:
        board.lens_fov_deg = fov
        board.far_m = spec.square_mm / 1000.0 * mag / min_camera_px
        board.positions = (max(1, math.ceil(fov[0] / max(board.field_deg[0], 1e-6))),
                           max(1, math.ceil(fov[1] / max(board.field_deg[1], 1e-6))))
        if board.far_m < near:
            need = int(math.ceil(min_camera_px * near / mag * 1000.0 / pitch))
            warn.append(f'At {near:.2f} m ({near_src}) a square spans {spec.square_mm / 1000.0 * mag / near:.0f} '
                        f'camera pixels where the lens magnifies least, under the {min_camera_px:.0f} its markers '
                        f'need: use squares of at least {need} screen pixels.')
        share = board.field_deg[0] / fov[0] if fov[0] > 0 else 1.0
        if share < FAIR_SHARE:
            warn.append(f'The screen is small for this lens: at {near:.2f} m, its nearest sharp distance, the board '
                        f'covers {board.field_deg[0]:.0f}° of the lens\'s {fov[0]:.0f}° across ({100 * share:.0f} %). '
                        f'Reaching the image\'s corners takes about {board.positions[0]} × {board.positions[1]} '
                        'positions; a larger screen (or a printed board) needs fewer.')
    return board


def corrected(board: ScreenBoard, measured_mm: float, module=None, lens=None) -> ScreenBoard:
    """The same board with the pixel pitch taken from a ruler: measured_mm is the length of board.ruler_squares
    squares. ValueError for a length more than 20 % from the expected one (a misread ruler or the wrong count)."""
    m = float(measured_mm)
    if not (math.isfinite(m) and m > 0):
        raise ValueError('the measured length must be a positive number of mm')
    if abs(m / board.ruler_mm - 1) > 0.2:
        raise ValueError(f'{m:.1f} mm is more than 20 % from the expected {board.ruler_mm:.1f} mm: count the squares '
                         'again')
    pitch = m / (board.ruler_squares * board.square_px)
    s = board.screen
    scr = Screen(s.width_px, s.height_px, pitch_mm=pitch, name=s.name)
    out = plan(scr, board.square_px, module, lens, near_m=board.near_m if board.near_source == 'as given' else None)
    return out


def from_dict(d: dict) -> ScreenBoard:
    """A screen board back from to_dict (the dialog's last screen; a file a user gives is untrusted)."""
    if not isinstance(d, dict) or not isinstance(d.get('screen'), dict):
        raise ValueError('not a screen board')
    s = d['screen']
    try:
        scr = Screen(int(s['width_px']), int(s['height_px']), float(s.get('width_mm', 0) or 0),
                     float(s.get('height_mm', 0) or 0), float(s.get('diagonal_in', 0) or 0),
                     float(s.get('pitch_mm', 0) or 0), tuple(float(x) for x in (s.get('reported_mm') or (0, 0))[:2]),
                     str(s.get('name', ''))[:80])
        return plan(scr, int(d['square_px']))
    except (KeyError, TypeError) as e:
        raise ValueError(f'screen board: {e}') from None


def summary(board: ScreenBoard) -> dict:
    """The plan as plain JSON for the assistant and the batch."""
    out = board.to_dict()
    out['board_text'] = board.spec.text()
    return out
