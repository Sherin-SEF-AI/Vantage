"""What the round-18 study pages share (compute and links, effective resolution, motion and shutter, lidar scan
patterns, traffic occlusion): a read-only table and its filling, the list of a study's findings, a neutral notice with
one button, and the word that says where a figure comes from."""
from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QFontMetricsF, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from .. import icons
from ..charts import LabelledChart, nice_ticks
from ..theme import STATUS, THEME, mono, sans
from ..widgets import ROW_H, Note, button

SEVERITY = ('critical', 'serious', 'warning')         # drawn with their icon; anything else is a plain line
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def table(cols, stretch=0, select=False, widths=None) -> QTableWidget:
    """A read-only table: cols is [(heading, tooltip)]; the column `stretch` takes the room, the others fit their
    contents, except those in widths ({column: px}: that wide to start with, the user can drag it; long text is cut
    with its whole in the tooltip)."""
    t = QTableWidget(0, len(cols))
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(ROW_H)
    t.horizontalHeader().setFixedHeight(ROW_H)
    t.setShowGrid(False)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection if select
                       else QAbstractItemView.SelectionMode.NoSelection)
    for c, (head, tip) in enumerate(cols):
        it = QTableWidgetItem(head)
        it.setToolTip(tip)
        t.setHorizontalHeaderItem(c, it)
    hh = t.horizontalHeader()
    for c in range(len(cols)):
        if widths and c in widths:
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Interactive)
            t.setColumnWidth(c, widths[c])
        else:
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c == stretch
                                    else QHeaderView.ResizeMode.ResizeToContents)
    t.setWordWrap(False)
    return t


def fill(t: QTableWidget, rows, right=(), tips=None, muted=()):
    """rows of cell texts into a table(); the columns in `right` are right-aligned (figures); tips: {(row, column):
    tooltip} (default: the cell's own text, for a cut-off one); the columns in `muted` are written muted."""
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for c, v in enumerate(r):
            it = QTableWidgetItem('—' if v is None else str(v))
            it.setToolTip((tips or {}).get((i, c), it.text()))
            if c in right:
                it.setTextAlignment(RIGHT)
            if c in muted:
                it.setForeground(THEME.color('muted'))
            t.setItem(i, c, it)


def fit_rows(t: QTableWidget, most=12):
    """The table as tall as its rows (up to `most`), so a short one leaves the room to what follows."""
    n = min(max(t.rowCount(), 1), most)
    t.setFixedHeight(ROW_H * (n + 1) + 4)


def basis_word(status) -> str:
    """'datasheet', 'assumed', 'set', 'derived' … from a study's status text ("assumed: the Sync and timing study's
    exposure setting", "datasheet (the module)", "set in the study's settings")."""
    s = str(status or '').strip()
    low = s.lower()
    for word in ('assumed', 'datasheet', 'metered', 'derived', 'project'):
        if low.startswith(word):
            return word
    if low.startswith('set in'):
        return 'set'
    return s.split(':')[0].split('(')[0].strip() or '—'


class FindingLine(QWidget):
    """One finding: its severity's icon and its text, wrapped at its full height (a Note: a plain wrapped label is
    squeezed to a line or two in a short window)."""

    def __init__(self, sev='', text='', parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        self.sev = sev
        self.icon = QLabel()
        self.icon.setFixedWidth(14)
        if sev:
            self.icon.setPixmap(icons.pixmap(sev, STATUS.get(sev, '#888888'), 12))
        self.text = Note(text)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        h.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        h.addWidget(self.text, 1)


class Findings(QWidget):
    """A study's findings, worst first, one line each with its severity's icon; a finding of no severity (or all of
    them, with neutral=True) is a plain line. Empty: one muted line saying so."""

    def __init__(self, none_text='No findings.', parent=None):
        super().__init__(parent)
        self.none_text = none_text
        self.lines: list = []
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(4)
        self.empty = Note('', muted=True, small=True)
        self.lay.addWidget(self.empty)

    def set(self, findings, neutral=False, none_text=None):
        """findings: [{'severity', 'message'}] or texts."""
        for w in self.lines:
            self.lay.removeWidget(w)
            w.hide()                                 # (deleteLater: until then it would still paint where it was)
            w.deleteLater()
        self.lines = []
        for f in findings or []:
            sev, text = (f.get('severity', ''), f.get('message', '')) if isinstance(f, dict) else ('', str(f))
            text = text[:1].upper() + text[1:]
            line = FindingLine(sev if (sev in SEVERITY and not neutral) or sev == 'good' else '', text)
            self.lay.addWidget(line)
            self.lines.append(line)
        self.empty.setText('' if self.lines else (self.none_text if none_text is None else none_text))
        self.empty.setVisible(not self.lines)

    def texts(self) -> list:
        return [w.text.text() for w in self.lines]

    def severities(self) -> list:
        """The severity each line is drawn with ('' for a plain line)."""
        return [w.sev for w in self.lines]


class Notice(QWidget):
    """A framed, neutral notice: what the page needs or assumes, in words, and one button that provides it. Not a
    warning: no colour of alarm, so it can sit on a page whose figures rest on defaults nobody chose yet."""

    def __init__(self, text='', button_text='', tip='', parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)                      # the button under the words: it fits a narrow pane too
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        self.text = Note(text, small=True)
        lay.addWidget(self.text)
        self.button = button(button_text or 'OK', 'primary', None, tip or None)
        self.button.setVisible(bool(button_text))
        lay.addWidget(self.button, 0, Qt.AlignmentFlag.AlignLeft)

    def set(self, text, button_text=''):
        self.text.setText(text)
        if button_text:
            self.button.setText(button_text)
        self.button.setVisible(bool(button_text))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(THEME.color('hair'), 1))
        p.setBrush(THEME.color('raised'))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 4, 4)
        p.end()


class LineChart(LabelledChart):
    """Curves over one x axis: series is [(label, xs, ys, colour, width, dashed)] (colour: a QColor or a theme
    token), vlines [(x, text)] marks on the x axis, hline (y, text) a level. From the top: the title, the legend,
    the plot, the x ticks and the x unit. x_log: a logarithmic x axis (integration times)."""

    def __init__(self, title='', parent=None):
        super().__init__(parent)
        self.title = title
        self.series, self.vlines, self.hline = [], [], None
        self.x_unit = self.y_unit = ''
        self.x_log = False
        self.y_top = None
        self.empty = ''
        self.setMinimumSize(280, 200)

    def set_data(self, series, x_unit='', y_unit='', vlines=(), hline=None, x_log=False, y_top=None, subtitle='',
                 empty=''):
        self.series = [(str(n), np.asarray(x, float), np.asarray(y, float), c, w, d) for n, x, y, c, w, d in series]
        self.x_unit, self.y_unit, self.vlines, self.hline = x_unit, y_unit, list(vlines), hline
        self.x_log, self.y_top, self.subtitle, self.empty = bool(x_log), y_top, subtitle, empty
        self.update()

    @staticmethod
    def _colour(c):
        return THEME.color(c) if isinstance(c, str) else c

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.title_row(p)
        if not self.series:
            p.setPen(THEME.color('muted'))
            p.setFont(sans(11))
            p.drawText(QRectF(self.rect()).adjusted(8, 24, -8, -8),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty or 'No result yet')
            p.end()
            return
        # the legend: one row, each name cut where the row is full
        p.setFont(sans(10))
        fm = QFontMetricsF(p.font())
        x = 48.0
        for name, _, _, col, width, dashed in self.series:
            w = fm.horizontalAdvance(name) + 26
            if x + w > self.width() - 4:
                break
            style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
            p.setPen(QPen(self._colour(col), max(width, 1.5), style))
            p.drawLine(QPointF(x, 29), QPointF(x + 14, 29))
            p.setPen(THEME.color('ink2'))
            self.text(p, QRectF(x + 18, 22, w - 18, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                      name)
            x += w + 6
        xs = np.concatenate([s[1] for s in self.series])
        ys = np.concatenate([s[2] for s in self.series])
        ok = np.isfinite(xs) & np.isfinite(ys)
        if not ok.any():
            p.end()
            return
        x0, x1 = float(xs[ok].min()), float(xs[ok].max())
        if self.x_log:
            x0 = max(x0, 1e-6)
        if not x1 > x0:
            x1 = x0 + 1.0
        vmax = self.y_top or max(float(ys[ok].max()), (self.hline[0] if self.hline else 0.0), 1e-9)
        ticks = nice_ticks(vmax, 4)
        top = self.y_top or (ticks[-1] if ticks else vmax)
        R = QRectF(48, 56, max(self.width() - 60, 10), max(self.height() - 56 - 34, 10))
        p.setFont(mono(10))
        p.setPen(THEME.color('muted'))
        self.text(p, QRectF(0, 38, 42, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.y_unit)
        self.grid_y(p, R, ticks, top, fmt=lambda v: f'{v:g}')

        def X(v):
            if self.x_log:
                return R.left() + R.width() * (math.log(max(v, 1e-9)) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return R.left() + R.width() * (v - x0) / (x1 - x0)

        def Y(v):
            return R.bottom() - R.height() * min(max(v / top, 0.0), 1.0)
        p.setPen(QPen(THEME.color('hair'), 1))
        p.drawLine(R.bottomLeft(), R.bottomRight())
        if self.hline is not None:
            y = Y(self.hline[0])
            p.setPen(QPen(THEME.color('muted'), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(R.left(), y), QPointF(R.right(), y))
            p.setFont(sans(10))
            self.text(p, QRectF(R.left() + 4, max(y - 15, R.top()), R.width() - 8, 14),
                      Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.hline[1], elide=True)
        for v, text in self.vlines:
            if not x0 <= v <= x1:
                continue
            p.setPen(QPen(THEME.color('muted'), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(X(v), R.top()), QPointF(X(v), R.bottom()))
            p.setFont(sans(10))
            self.text(p, QRectF(X(v) - 80, R.top(), 76, 14),
                      Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text, skip=True)
        p.setClipRect(R.adjusted(-1, -1, 1, 1))
        for _, sx, sy, col, width, dashed in self.series:
            good = np.isfinite(sx) & np.isfinite(sy)
            pts = [QPointF(X(a), Y(b)) for a, b in zip(sx[good], sy[good])]
            p.setPen(QPen(self._colour(col), width, Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine))
            if len(pts) > 1:
                p.drawPolyline(QPolygonF(pts))
            if len(pts) <= 12:                           # few samples: mark each
                p.setBrush(self._colour(col))
                for q in pts:
                    p.drawEllipse(q, 2.5, 2.5)
        p.setClipping(False)
        if self.x_log:
            marks = sorted({float(v) for s in self.series for v in s[1] if np.isfinite(v) and v > 0})
        else:
            marks = [t for t in nice_ticks(x1, 5) if x0 <= t <= x1]
        self.ticks_x(p, R.bottom() + 5, [(X(t), f'{t:g}') for t in marks])
        p.setFont(mono(10))
        p.setPen(THEME.color('muted'))
        self.text(p, QRectF(0, self.height() - 14, self.width() - 8, 14),
                  Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.x_unit)
        p.end()


class PointCloud(LabelledChart):
    """Many points over two angles (a lidar's azimuth and elevation, degrees): binned into an image, so sixty
    thousand points draw at once. Azimuth grows to the left (the sensor's +y), elevation up."""

    def __init__(self, title='', parent=None):
        super().__init__(parent)
        self.title = title
        self.pts = None
        self.box = None                    # (az0, az1, el0, el1)
        self.empty = 'No lidar to draw'
        self._img = None
        self.setMinimumSize(260, 180)

    def set_data(self, pts, subtitle='', box=None, empty=None):
        self.pts = None if pts is None or not len(pts) else np.asarray(pts, np.float32)
        self.subtitle = subtitle
        if empty is not None:
            self.empty = empty
        if self.pts is not None:
            az, el = self.pts[:, 0], self.pts[:, 1]
            self.box = box or (float(az.min()), float(az.max()), float(el.min()), float(el.max()))
        self._img = None
        self.update()

    def _plot(self) -> QRectF:
        """The plot at one scale for both angles (a circle of directions stays a circle), centred in the room."""
        room = QRectF(40, 24, max(self.width() - 48, 10), max(self.height() - 24 - 30, 10))
        if self.box is None:
            return room
        a0, a1, e0, e1 = self.box
        k = min(room.width() / max(a1 - a0, 1e-6), room.height() / max(e1 - e0, 1e-6))
        w, h = max((a1 - a0) * k, 10.0), max((e1 - e0) * k, 10.0)
        return QRectF(room.center().x() - w / 2, room.top(), w, h)

    def _image(self, w, h) -> QImage:
        key = (w, h, THEME.name)
        if self._img is not None and self._img[0] == key:
            return self._img[1]
        a0, a1, e0, e1 = self.box
        da, de = max(a1 - a0, 1e-6), max(e1 - e0, 1e-6)
        col = np.clip(((a1 - self.pts[:, 0]) / da * (w - 1)).astype(int), 0, w - 1)
        row = np.clip(((e1 - self.pts[:, 1]) / de * (h - 1)).astype(int), 0, h - 1)
        hits = np.zeros((h, w), np.float32)
        np.add.at(hits, (row, col), 1.0)
        c = THEME.color('ink')
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = c.red(), c.green(), c.blue()
        rgba[..., 3] = np.clip(hits * 150.0, 0, 255).astype(np.uint8)
        img = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self._img = (key, img)
        return img

    def paintEvent(self, e):
        p = QPainter(self)
        self.title_row(p)
        R = self._plot()
        if self.pts is None:
            p.setPen(THEME.color('muted'))
            p.setFont(sans(11))
            p.drawText(R, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty)
            p.end()
            return
        p.fillRect(R, THEME.color('viewport'))
        p.drawImage(R, self._image(int(R.width()), int(R.height())))
        p.setPen(QPen(THEME.color('hair'), 1))
        p.drawRect(R)
        a0, a1, e0, e1 = self.box
        p.setFont(mono(10))
        p.setPen(THEME.color('muted'))
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        self.text(p, QRectF(R.left() - 40, R.top() - 2, 36, 14), right, f'{e1:.0f}°')
        self.text(p, QRectF(R.left() - 40, R.bottom() - 12, 36, 14), right, f'{e0:.0f}°')
        self.text(p, QRectF(R.left(), R.bottom() + 3, 60, 14),
                  Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                  f'{a1:.0f}°')
        self.text(p, QRectF(R.right() - 60, R.bottom() + 3, 60, 14), right, f'{a0:.0f}°')
        self.text(p, QRectF(R.left() + 40, R.bottom() + 3, max(R.width() - 80, 0), 14), Qt.AlignmentFlag.AlignCenter,
                  'azimuth (left positive)', elide=True)
        p.end()
