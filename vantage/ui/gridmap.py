"""A study's figure on a ground grid, in plan view: the map the round-18 study pages share (effective resolution,
motion and shutter, traffic occlusion).

The grid is a study's own ({'x0', 'y0', 'cell', 'nx', 'ny'}: the corner of its first cell, vehicle frame) with arrays
of (ny, nx): rows along y, columns along x. It is drawn the way the exports' PNGs are (core.resolution.map_png):
forward up, left to the left. Two kinds of map:

    set_values(arr, grid, valid, ...)   a magnitude (px/cm, px): one blue ramp (the density maps' colours), cells of
                                        the region that have no value in neutral grey, a colour bar with the unit
    set_classes(arr, grid, legend)      classes (what limits a cell, what a scene does to it): a colour each, with a
                                        legend of swatches

Over either: the car's bounding box, and boxes with a name (the traffic study's neighbours). The value under the
pointer shows in the chart's tooltip, with the point's position."""
from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPolygonF

from ..core.colormaps import DENSITY, ramp
from .charts import ChartBase
from .colormaps import _theme
from .theme import THEME, mono, sans

LEGEND_ROW = 16
_LUT: dict = {}


def _lut(theme) -> np.ndarray:
    if theme not in _LUT:
        _LUT[theme] = ramp(DENSITY[theme])
    return _LUT[theme]


def plan(a: np.ndarray) -> np.ndarray:
    """A (ny, nx, …) grid array turned for the plan view: forward (x) up, left (y) to the left."""
    return np.ascontiguousarray(np.swapaxes(a, 0, 1)[::-1, ::-1])


class GridMap(ChartBase):
    def __init__(self, empty='No result yet', parent=None):
        super().__init__(parent)
        self.empty = empty
        self.grid = None
        self.kind = ''                     # 'values' | 'classes'
        self.arr = None                    # the array shown, (ny, nx)
        self.valid = None                  # values: the cells that have one
        self.region = None                 # values: the cells of the region (those without a value are grey)
        self.unit = ''
        self.vmin, self.vmax = 0.0, 1.0
        self.log = False
        self.mark = None                   # values: a threshold marked on the colour bar
        self.mark_text = ''
        self.legend = []                   # classes: [(value, label, '#rrggbb')]
        self.boxes = []                    # [(corners (4, 2) in the vehicle frame, name)]
        self.body = None                   # (x_rear, x_front, half_width)
        self.note = ''                     # a muted line under the legend
        self._img = None
        self._img_key = None
        self.setMinimumSize(300, 300)

    # ------------------------------------------------------------------ data
    def clear(self, empty=None):
        if empty is not None:
            self.empty = empty
        self.grid = self.arr = None
        self.kind = ''
        self._img = None
        self.tip = None
        self.update()

    def set_values(self, arr, grid, valid=None, region=None, unit='', title='', vmin=None, vmax=None, log=False,
                   mark=None, mark_text='', boxes=(), body=None, note=''):
        a = np.asarray(arr, np.float32)
        ok = np.isfinite(a) if valid is None else (np.asarray(valid, bool) & np.isfinite(a))
        self.kind, self.arr, self.grid, self.valid = 'values', a, dict(grid), ok
        self.region = ok if region is None else np.asarray(region, bool)
        self.unit, self.title, self.log = unit, title, bool(log)
        vals = a[ok & self.region] if (ok & self.region).any() else a[ok]
        lo = float(vals.min()) if vmin is None and len(vals) else float(vmin or 0.0)
        hi = float(np.quantile(vals, 0.99)) if vmax is None and len(vals) else float(vmax or 1.0)
        if self.log:
            lo = max(lo, 1e-3)
        if not hi > lo:
            hi = lo + (abs(lo) * 0.1 or 1.0)
        self.vmin, self.vmax = lo, hi
        self.mark, self.mark_text = mark, mark_text
        self.boxes, self.body, self.note = list(boxes), body, note
        self._img = None
        self.update()

    def set_classes(self, arr, grid, legend, title='', boxes=(), body=None, note=''):
        self.kind, self.arr, self.grid = 'classes', np.asarray(arr), dict(grid)
        self.legend = [(v, str(t), str(c)) for v, t, c in legend]
        self.title = title
        self.boxes, self.body, self.note = list(boxes), body, note
        self._img = None
        self.update()

    # ------------------------------------------------------------------ geometry
    def _drawable(self) -> bool:
        """A grid with cells to draw: a study's grid of no cells (an empty region) or a cell of 0 divided by zero in
        every paint and every pointer move."""
        g = self.grid
        try:
            return (self.arr is not None and getattr(self.arr, 'size', 0) > 0 and g is not None and
                    int(g['nx']) > 0 and int(g['ny']) > 0 and float(g['cell']) > 0)
        except (KeyError, TypeError, ValueError):
            return False

    def _legend_rows(self) -> int:
        if self.kind == 'classes':
            return len(self.legend)
        return 2

    def _frame(self) -> QRectF:
        """The rectangle the grid is drawn in: as large as fits above the legend, at the grid's aspect ratio."""
        g = self.grid
        top = 24
        bottom = 8 + LEGEND_ROW * self._legend_rows() + (LEGEND_ROW if self.note else 0)
        room = QRectF(8, top, max(self.width() - 16, 10), max(self.height() - top - bottom, 10))
        gw, gh = g['ny'] * g['cell'], g['nx'] * g['cell']           # on screen: y across, x up
        k = min(room.width() / gw, room.height() / gh)
        w, h = gw * k, gh * k
        return QRectF(room.center().x() - w / 2, room.top(), w, h)

    def to_screen(self, x, y) -> QPointF:
        g, r = self.grid, self._frame()
        k = r.width() / (g['ny'] * g['cell'])
        return QPointF(r.left() + (g['y0'] + g['ny'] * g['cell'] - y) * k,
                       r.top() + (g['x0'] + g['nx'] * g['cell'] - x) * k)

    def to_world(self, pos) -> tuple:
        g, r = self.grid, self._frame()
        k = r.width() / (g['ny'] * g['cell'])
        return (g['x0'] + g['nx'] * g['cell'] - (pos.y() - r.top()) / k,
                g['y0'] + g['ny'] * g['cell'] - (pos.x() - r.left()) / k)

    def cell_at(self, pos):
        """(row, column) of the grid cell under a widget position, or None outside the grid."""
        if self.grid is None or not self._drawable():
            return None
        g = self.grid
        x, y = self.to_world(pos)
        i, j = int(math.floor((x - g['x0']) / g['cell'])), int(math.floor((y - g['y0']) / g['cell']))
        return (j, i) if 0 <= i < g['nx'] and 0 <= j < g['ny'] else None

    # ------------------------------------------------------------------ the picture
    def _norm(self, v):
        if self.log:
            lo, hi = math.log(self.vmin), math.log(self.vmax)
            return (np.log(np.maximum(v, 1e-9)) - lo) / max(hi - lo, 1e-9)
        return (v - self.vmin) / max(self.vmax - self.vmin, 1e-9)

    def image(self) -> QImage:
        theme = _theme(None)
        key = (id(self.arr), self.kind, theme, self.vmin, self.vmax, self.log)
        if self._img is not None and self._img_key == key:
            return self._img
        a = self.arr
        rgba = np.zeros(a.shape + (4,), np.uint8)
        if self.kind == 'classes':
            for v, _, col in self.legend:
                c = QColor(col)
                rgba[a == v] = (c.red(), c.green(), c.blue(), 255)
        else:
            lut = _lut(theme)
            grey = THEME.color('muted')
            rgba[self.region & ~self.valid] = (grey.red(), grey.green(), grey.blue(), 90)
            t = np.clip(self._norm(a[self.valid]), 0.0, 1.0)
            rgba[self.valid, :3] = lut[np.round(t * (len(lut) - 1)).astype(int)]
            rgba[self.valid, 3] = 255
        p = plan(rgba)
        h, w = p.shape[:2]
        self._img = QImage(p.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self._img_key = key
        return self._img

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), THEME.color('panel'))
        if self.grid is None or self.arr is None or not self._drawable():
            p.setPen(THEME.color('muted'))
            p.setFont(sans(11))
            p.drawText(QRectF(self.rect()).adjusted(12, 12, -12, -12),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty)
            p.end()
            return
        self.paint_title(p)
        r = self._frame()
        p.drawImage(r, self.image())
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(THEME.color('hair'), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(r)
        if self.body is not None:
            x0, x1, hw = self.body
            p.setPen(QPen(THEME.color('ink'), 1.4))
            p.setBrush(THEME.color('body'))
            p.drawRect(QRectF(self.to_screen(x1, hw), self.to_screen(x0, -hw)).normalized())
        p.setFont(sans(9, QFont.Weight.DemiBold))
        for corners, name in self.boxes:
            poly = QPolygonF([self.to_screen(float(x), float(y)) for x, y in corners])
            p.setPen(QPen(THEME.color('ink'), 1.2))
            p.setBrush(THEME.color('ink', 0.12))
            p.drawPolygon(poly)
            br = poly.boundingRect()
            if name and br.width() > 14 and br.height() > 12:        # the name, where the box has room for one
                p.setPen(THEME.color('ink'))
                p.drawText(br, Qt.AlignmentFlag.AlignCenter,
                           QFontMetricsF(p.font()).elidedText(name, Qt.TextElideMode.ElideRight, br.width() - 2))
        self._paint_legend(p, r)
        self.paint_tip(p)
        p.end()

    def _paint_legend(self, p, r):
        y = r.bottom() + 8
        p.setFont(sans(10))
        if self.kind == 'classes':
            for v, text, col in self.legend:
                p.setPen(QPen(THEME.color('hair'), 1))
                p.setBrush(QColor(col))
                p.drawRect(QRectF(8, y + 3, 11, 11))
                p.setPen(THEME.color('ink2'))
                p.drawText(QRectF(26, y, self.width() - 34, LEGEND_ROW),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                           QFontMetricsF(p.font()).elidedText(text, Qt.TextElideMode.ElideRight, self.width() - 34))
                y += LEGEND_ROW
        else:
            lut = _lut(_theme(None))
            bar = QRectF(8, y + 2, min(self.width() - 16, 260), 9)
            n = max(int(bar.width()), 2)
            for i in range(n):
                c = lut[int(i / (n - 1) * (len(lut) - 1))]
                p.fillRect(QRectF(bar.left() + i, bar.top(), 1.5, bar.height()),
                           QColor(int(c[0]), int(c[1]), int(c[2])))
            p.setFont(mono(10))
            p.setPen(THEME.color('muted'))
            y2 = bar.bottom() + 1
            p.drawText(QRectF(bar.left(), y2, 90, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       f'{self.vmin:.3g} {self.unit}')
            p.drawText(QRectF(bar.right() - 110, y2, 110, 14),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f'{self.vmax:.3g}{"+" if self.arr[self.valid].max(initial=0) > self.vmax else ""} '
                       f'{self.unit}')
            if self.mark is not None and self.vmin < self.mark < self.vmax:
                x = bar.left() + float(self._norm(np.float32(self.mark))) * bar.width()
                p.setPen(QPen(THEME.color('ink'), 1.4))
                p.drawLine(QPointF(x, bar.top() - 3), QPointF(x, bar.bottom() + 3))
                p.setPen(THEME.color('ink2'))
                p.setFont(sans(10))
                p.drawText(QRectF(bar.right() + 10, bar.top() - 3, self.width() - bar.right() - 14, 14),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.mark_text)
            y += 2 * LEGEND_ROW
        if self.note:
            p.setFont(sans(10))
            p.setPen(THEME.color('muted'))
            p.drawText(QRectF(8, y, self.width() - 16, LEGEND_ROW),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       QFontMetricsF(p.font()).elidedText(self.note, Qt.TextElideMode.ElideRight, self.width() - 16))

    # ------------------------------------------------------------------ hover
    def value_text(self, cell) -> str:
        """What the map says about a cell (row, column): the tooltip's first line."""
        j, i = cell
        if self.kind == 'classes':
            v = self.arr[j, i]
            return next((t for k, t, _ in self.legend if k == v), '')
        if not self.valid[j, i]:
            return 'no value here' if self.region[j, i] else ''
        return f'{float(self.arr[j, i]):.2f} {self.unit}'.strip()

    def mouseMoveEvent(self, e):
        cell = self.cell_at(e.position())
        text = self.value_text(cell) if cell is not None else ''
        if text:
            x, y = self.to_world(e.position())
            self.set_tip(e.position(), text, f'x {x:.1f} m, y {y:.1f} m')
        else:
            self.tip = None
        self.update()
