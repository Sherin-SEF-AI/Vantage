"""The PDF documents, drawn with Qt (split out of exporters.py in round 18; exporters.py re-exports every name).

The mount sheet (title block, plan view, camera table, issues) and the report as PDF, with the helpers that draw
them: the bundled fonts, _PdfOut (a PDF writer into memory) and _Sheet (a page in millimetres). Qt is imported inside
the functions only, so vantage.core still imports without PyQt6; these two formats are the ones that need it.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import platforms
from .exporters_base import CAM_COLORS, GRID, HAIR, INK, INK2, MUTED, SEVERITY_STYLE, TINT, _Ctx, _fs, _safe
from .exporters_cad import _outline_polys
from .exporters_report import _camera_rows, _conventions_text, _report_html, _tolerance_lines


# ====================================================================== Qt helpers (PDF)
_FONT_STATE: dict = {}


def _require_app():
    from PyQt6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        raise RuntimeError('PDF export needs a running QGuiApplication (fonts and painting).')


def _families() -> tuple[str, str]:
    """(sans, mono) family names: IBM Plex from vantage/resources/fonts if it loads, else the defaults."""
    if 'families' in _FONT_STATE:
        return _FONT_STATE['families']
    from PyQt6.QtGui import QFont, QFontDatabase
    fdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resources', 'fonts')
    if os.path.isdir(fdir):
        for fn in sorted(os.listdir(fdir)):
            if fn.lower().endswith(('.ttf', '.otf')):
                QFontDatabase.addApplicationFont(os.path.join(fdir, fn))
    fams = set(QFontDatabase.families())
    sans = 'IBM Plex Sans' if 'IBM Plex Sans' in fams else QFont().defaultFamily()
    mono = 'IBM Plex Mono' if 'IBM Plex Mono' in fams else 'monospace'
    _FONT_STATE['families'] = (sans, mono)
    return sans, mono


class _PdfOut:
    """QPdfWriter into memory, A4, zero margins, painter in device units (resolution dpi)."""

    def __init__(self, landscape: bool, title: str, res: int = 300):
        from PyQt6.QtCore import QBuffer, QIODevice, QMarginsF
        from PyQt6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter
        self.buf = QBuffer()
        self.buf.open(QIODevice.OpenModeFlag.WriteOnly)
        self.writer = QPdfWriter(self.buf)
        self.writer.setResolution(res)
        self.writer.setTitle(title)
        self.writer.setCreator('Vantage')
        orient = QPageLayout.Orientation.Landscape if landscape else QPageLayout.Orientation.Portrait
        self.writer.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), orient, QMarginsF(0, 0, 0, 0)))
        self.painter = QPainter(self.writer)
        self.painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        self.res = res
        self.pages = 1

    def new_page(self):
        self.writer.newPage()
        self.pages += 1

    def finish(self) -> bytes:
        self.painter.end()
        data = bytes(self.buf.data())
        self.buf.close()
        return data


class _Sheet:
    """Millimetre drawing helpers on top of a _PdfOut painter."""

    def __init__(self, out: _PdfOut):
        from PyQt6.QtCore import Qt
        self.out = out
        self.p = out.painter
        self.k = out.res / 25.4
        self.sans, self.mono = _families()
        self.Qt = Qt

    def r(self, x, y, w, h):
        from PyQt6.QtCore import QRectF
        return QRectF(x * self.k, y * self.k, w * self.k, h * self.k)

    def pt(self, x, y):
        from PyQt6.QtCore import QPointF
        return QPointF(x * self.k, y * self.k)

    def pen(self, color, wmm=0.2, dash=None):
        from PyQt6.QtGui import QColor, QPen
        pen = QPen(QColor(color))
        pen.setWidthF(wmm * self.k)
        pen.setCapStyle(self.Qt.PenCapStyle.FlatCap)
        pen.setJoinStyle(self.Qt.PenJoinStyle.MiterJoin)
        if dash:
            pen.setDashPattern(dash)
        return pen

    def font(self, size, weight=None, mono=False, caps=False):
        from PyQt6.QtGui import QFont
        f = QFont(self.mono if mono else self.sans)
        f.setPointSizeF(size)
        if weight:
            f.setWeight({'medium': QFont.Weight.Medium, 'semibold': QFont.Weight.DemiBold}.get(weight, QFont.Weight.Normal))
        if caps:
            f.setCapitalization(QFont.Capitalization.AllUppercase)
            f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 108)
        return f

    def flags(self, align='l', valign='c', wrap=False):
        Q = self.Qt
        a = {'l': Q.AlignmentFlag.AlignLeft, 'r': Q.AlignmentFlag.AlignRight, 'c': Q.AlignmentFlag.AlignHCenter}[align]
        b = {'t': Q.AlignmentFlag.AlignTop, 'c': Q.AlignmentFlag.AlignVCenter, 'b': Q.AlignmentFlag.AlignBottom}[valign]
        f = a.value | b.value
        if wrap:
            f |= Q.TextFlag.TextWordWrap.value
        return f

    def text(self, x, y, w, h, s, font, color=INK, align='l', valign='c', wrap=False, elide=False):
        from PyQt6.QtGui import QColor, QFontMetricsF
        self.p.setFont(font)
        self.p.setPen(QColor(color))
        if elide:
            fm = QFontMetricsF(font, self.out.writer)
            s = fm.elidedText(s, self.Qt.TextElideMode.ElideRight, w * self.k)
        self.p.drawText(self.r(x, y, w, h), self.flags(align, valign, wrap), s)

    def text_height(self, s, font, w):
        self.p.setFont(font)
        br = self.p.boundingRect(self.r(0, 0, w, 500), self.flags('l', 't', True), s)
        return br.height() / self.k

    def text_width(self, s, font):
        from PyQt6.QtGui import QFontMetricsF
        return QFontMetricsF(font, self.out.writer).horizontalAdvance(s) / self.k

    def line(self, x1, y1, x2, y2, color=HAIR, wmm=0.2, dash=None):
        self.p.setPen(self.pen(color, wmm, dash))
        self.p.drawLine(self.pt(x1, y1), self.pt(x2, y2))

    def rect(self, x, y, w, h, stroke=None, fill=None, wmm=0.2, radius=0.0):
        from PyQt6.QtGui import QBrush, QColor
        self.p.setPen(self.pen(stroke, wmm) if stroke else self.Qt.PenStyle.NoPen)
        self.p.setBrush(QBrush(QColor(fill)) if fill else self.Qt.BrushStyle.NoBrush)
        if radius:
            self.p.drawRoundedRect(self.r(x, y, w, h), radius * self.k, radius * self.k)
        else:
            self.p.drawRect(self.r(x, y, w, h))

    def label(self, x, y, s, w=80):
        self.text(x, y, w, 3.2, s, self.font(6, 'semibold', caps=True), MUTED, valign='c')


# ====================================================================== mount sheet (PDF)
_MS_COLS = [('Tag', 11, 'l'), ('Location', 38, 'l'), ('X', 15, 'r'), ('Y', 15, 'r'), ('Z', 15, 'r'),
            ('Yaw', 14, 'r'), ('Pitch', 14, 'r'), ('Roll', 13, 'r'), ('Module', 25, 'l'), ('Lens', 22, 'l'),
            ('Port', 14, 'l'), ('Cable', 13, 'r'), ('Routed', 15, 'r'), ('Standoff', 17, 'r'), ('Bracket', 32, 'l')]
_PAGE_W, _PAGE_H, _MX = 297.0, 210.0, 12.0


def _ms_issue(sh: _Sheet, x, y, w, it, draw=True) -> float:
    lab, bg, fg = SEVERITY_STYLE.get(it.severity, (it.severity.upper(), MUTED, '#ffffff'))
    fmsg, fobj = sh.font(7.2), sh.font(6.3)
    tw = w - 18
    h1 = sh.text_height(it.message, fmsg, tw)
    h2 = sh.text_height(it.objects, fobj, tw) if it.objects else 0.0
    h = max(h1 + h2 + 0.6, 4.0)
    if draw:
        sh.rect(x, y + 0.2, 15.5, 3.3, fill=bg, radius=1.65)
        sh.text(x, y + 0.2, 15.5, 3.3, lab, sh.font(5.3, 'semibold'), fg, align='c')
        sh.text(x + 18, y, tw, h1 + 0.5, it.message, fmsg, INK, valign='t', wrap=True)
        if it.objects:
            sh.text(x + 18, y + h1 + 0.2, tw, h2 + 0.5, it.objects, fobj, MUTED, valign='t', wrap=True)
    return h


def _ms_title_block(sh: _Sheet, ctx: _Ctx, page: int, pages: int):
    y, h = 184.0, 14.0
    x0 = _MX
    w_all = _PAGE_W - 2 * _MX
    cells = [('Project', ctx.project.name, 46), ('Variant', ctx.variant.name, 46), ('Vehicle', ctx.vehicle_model, 48),
             ('Frame', ctx.frame_label, 56),
             ('Units', f'{ctx.units} · {"rad" if ctx.angles == "rad" else "deg"}', 24),
             ('Date', ctx.now.strftime('%Y-%m-%d %H:%M'), 30), ('Sheet', f'{page} / {pages}', 23)]
    sh.rect(x0, y, w_all, h, stroke=INK, wmm=0.35)
    x = x0
    for i, (lab, val, cw) in enumerate(cells):
        if i:
            sh.line(x, y, x, y + h, INK2, 0.18)
        sh.label(x + 2, y + 1.6, lab, cw - 4)
        sh.text(x + 2, y + 6.0, cw - 4, 6.0, val, sh.font(8.2, 'medium'), INK, elide=True)
        x += cw


def _ms_header(sh: _Sheet, ctx: _Ctx, cont=False):
    x0, x1 = _MX, _PAGE_W - _MX
    sh.label(x0, 10.5, 'Camera mount sheet' + (' · continued' if cont else ''), 120)
    sh.text(x0, 14.0, 180, 8.5, f'{ctx.variant.name}', sh.font(15, 'semibold'), INK, valign='c', elide=True)
    sh.text(x1 - 120, 10.5, 120, 3.2, 'Vantage · surround-view rig planning', sh.font(6.5), MUTED, align='r')
    sh.text(x1 - 120, 14.5, 120, 4.0, f'{ctx.project.name} · {ctx.vehicle_model}', sh.font(8.5, 'medium'), INK2,
            align='r', elide=True)
    sh.text(x1 - 120, 18.6, 120, 3.6, f'{len(ctx.variant.cameras)} cameras · {ctx.frame_label}', sh.font(7), MUTED,
            align='r', elide=True)
    sh.line(x0, 24.5, x1, 24.5, INK, 0.35)


def _ms_plan(sh: _Sheet, ctx: _Ctx, X, Y, W, H):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QBrush, QColor, QPainterPath, QPolygonF
    p = sh.p
    o = ctx.origin
    sh.rect(X, Y, W, H, stroke=HAIR, wmm=0.25)
    sh.label(X + 3, Y + 1.8, 'Plan view · from above, front to the right', 120)
    res = ctx.result
    outline = [a - o[:2] for a in _outline_polys(ctx)]
    roi = []
    if res is not None and getattr(res, 'grid', None) is not None:
        roi = [np.asarray(b, float)[:, :2] - o[:2] for b in res.grid.boundary if len(b) >= 2]
    cams = []
    for cm in ctx.models:
        c = cm.cam
        d = cm.aim
        hn = math.hypot(d[0], d[1])
        end = None
        if hn > 1e-6:
            dist = 1.5
            if d[2] < -1e-6:
                dist = min(c.z / -d[2] * hn, 1.5)
            end = np.array([c.x, c.y]) - o[:2] + d[:2] / hn * dist
        cams.append((cm, np.array([c.x, c.y]) - o[:2], end, d[:2] / hn if hn > 1e-6 else None))
    ecu = np.array([ctx.project.ecu.x, ctx.project.ecu.y]) - o[:2]
    # compute units after the first (none in a project with one unit: the sheet as it always was)
    more = [(u.name, np.array(u.pos[:2], float) - o[:2]) for u in platforms.layout(ctx.project).units[1:]] \
        if getattr(ctx.project.ecu, 'units', None) else []
    pts = [np.zeros((1, 2)), ecu[None]] + [xy[None] for _, xy in more]
    pts += outline + roi + [c[1][None] for c in cams] + [c[2][None] for c in cams if c[2] is not None]
    P = np.vstack(pts)
    lo, hi = P.min(axis=0) - 0.35, P.max(axis=0) + 0.35
    ix, iy, iw, ih = X + 6, Y + 8, W - 12, H - 17
    s = min(iw / max(hi[0] - lo[0], 1e-3), ih / max(hi[1] - lo[1], 1e-3))     # mm per metre
    cxw, cyw = (lo + hi) / 2
    cx, cy = ix + iw / 2, iy + ih / 2

    def M(x, y):
        return cx + (x - cxw) * s, cy - (y - cyw) * s

    def Q(x, y):
        a, b = M(x, y)
        return QPointF(a * sh.k, b * sh.k)

    # metre grid, labelled in export units
    p.save()
    p.setClipRect(sh.r(X + 0.3, Y + 6.5, W - 0.6, H - 14.5))
    gx0, gx1 = math.floor(cxw - (iw / 2 + 6) / s), math.ceil(cxw + (iw / 2 + 6) / s)
    gy0, gy1 = math.floor(cyw - (ih / 2 + 6) / s), math.ceil(cyw + (ih / 2 + 6) / s)
    for gx in range(gx0, gx1 + 1):
        a, _ = M(gx, 0)
        sh.line(a, Y + 6.5, a, Y + H - 8, GRID if gx else '#dddbd3', 0.15)
    for gy in range(gy0, gy1 + 1):
        _, b = M(0, gy)
        sh.line(X, b, X + W, b, GRID if gy else '#dddbd3', 0.15)
    p.restore()
    fl = sh.font(5.2, mono=True)
    for gx in range(gx0, gx1 + 1):
        a, _ = M(gx, 0)
        if X + 4 < a < X + W - 4:
            sh.text(a - 6, Y + H - 11.5, 12, 3, _fs(gx * ctx.scale, 0), fl, MUTED, align='c')
    for gy in range(gy0, gy1 + 1):
        _, b = M(0, gy)
        if Y + 9 < b < Y + H - 12:
            sh.text(X + 1, b - 1.5, 9, 3, _fs(gy * ctx.scale, 0), fl, MUTED, align='l')

    # ROI boundary
    p.setBrush(sh.Qt.BrushStyle.NoBrush)
    p.setPen(sh.pen(MUTED, 0.25, dash=[5, 4]))
    for b in roi:
        p.drawPolyline(QPolygonF([Q(*v) for v in b]))
    # car outline
    if outline:
        path = QPainterPath()
        for a in outline:
            path.addPolygon(QPolygonF([Q(*v) for v in a]))
            path.closeSubpath()
        p.setPen(sh.pen(INK2, 0.3))
        p.setBrush(QBrush(QColor(TINT)))
        p.drawPath(path)
    # origin marker (crosshair) and an axis triad in the top-right corner
    ox, oy = M(0, 0)
    p.setBrush(sh.Qt.BrushStyle.NoBrush)
    p.setPen(sh.pen(INK, 0.25))
    p.drawEllipse(sh.pt(ox, oy), 1.1 * sh.k, 1.1 * sh.k)
    sh.line(ox - 2.0, oy, ox + 2.0, oy, INK, 0.2)
    sh.line(ox, oy - 2.0, ox, oy + 2.0, INK, 0.2)
    sh.text(ox + 1.3, oy + 0.5, 14, 3, 'origin', sh.font(5.2), INK2)
    tx, ty = X + W - 15.0, Y + 18.0
    fax = sh.font(6, 'semibold')
    _arrow(sh, tx, ty, tx + 8, ty, INK, 0.25, 1.3)
    _arrow(sh, tx, ty, tx, ty - 8, INK, 0.25, 1.3)
    sh.text(tx + 8.6, ty - 1.6, 4, 3.2, 'x', fax, INK)
    sh.text(tx - 1.6, ty - 11.6, 4, 3.2, 'y', fax, INK)
    # ECU
    ex, ey = M(*ecu)
    sh.rect(ex - 1.2, ey - 1.2, 2.4, 2.4, stroke=INK2, fill='#ffffff', wmm=0.22)
    sh.text(ex + 1.8, ey - 1.5, 20, 3, 'ECU', sh.font(5.2, 'semibold'), INK2)
    for uname, uxy in more:
        ux_, uy_ = M(*uxy)
        sh.rect(ux_ - 1.2, uy_ - 1.2, 2.4, 2.4, stroke=INK2, fill='#ffffff', wmm=0.22)
        sh.text(ux_ + 1.8, uy_ - 1.5, 30, 3, uname[:24], sh.font(5.2, 'semibold'), INK2)
    # cameras: aim arrow, marker, tag
    for cm, xy, end, hdir in cams:
        col = CAM_COLORS[cm.cam.slot % len(CAM_COLORS)]
        px, py = M(*xy)
        u = None
        if end is not None:
            ex2, ey2 = M(*end)
            ln = math.hypot(ex2 - px, ey2 - py)
            u = ((ex2 - px) / ln, (ey2 - py) / ln) if ln > 1e-6 else (hdir[0], -hdir[1])
            if ln < 5.0:
                ex2, ey2 = px + u[0] * 5.0, py + u[1] * 5.0
            _arrow(sh, px, py, ex2, ey2, col, 0.35, 1.7)
        else:
            p.setPen(sh.pen(col, 0.3))
            p.setBrush(sh.Qt.BrushStyle.NoBrush)
            p.drawEllipse(sh.pt(px, py), 2.6 * sh.k, 2.6 * sh.k)
        sh.rect(px - 1.35, py - 1.35, 2.7, 2.7, stroke='#ffffff', fill=col, wmm=0.25)
        f = sh.font(6.4, 'semibold')
        tw = sh.text_width(cm.cam.tag, f) + 2.2
        if u is None:
            u = (px - cx, py - cy)
            n = math.hypot(*u) or 1.0
            u = (-u[0] / n, -u[1] / n)
        lx, ly = px - u[0] * (3.2 + tw / 2), py - u[1] * 4.4
        sh.rect(lx - tw / 2, ly - 1.75, tw, 3.5, stroke=col, fill='#ffffff', wmm=0.3, radius=0.6)
        sh.text(lx - tw / 2, ly - 1.75, tw, 3.5, cm.cam.tag, f, INK, align='c')

    # legend and scale bar
    ly = Y + H - 5.2
    lx = X + 4
    fleg = sh.font(5.8)
    sh.rect(lx, ly - 1.1, 2.2, 2.2, fill=CAM_COLORS[0])
    sh.text(lx + 3.2, ly - 1.6, 30, 3.2, 'Camera', fleg, INK2)
    lx += 16
    _arrow(sh, lx, ly, lx + 7, ly, INK2, 0.3, 1.3)
    sh.text(lx + 8.5, ly - 1.6, 50, 3.2, 'Optical axis to the ground', fleg, INK2)
    lx += 41
    sh.line(lx, ly, lx + 7, ly, MUTED, 0.25, dash=[5, 4])
    dist = ctx.project.roi.distance
    sh.text(lx + 8.5, ly - 1.6, 50, 3.2, f'ROI boundary ({dist:.1f} m)' if ctx.project.roi.mode == 'offset'
            else 'ROI boundary', fleg, INK2)
    lx += 36
    sh.text(lx, ly - 1.6, 60, 3.2, f'Grid 1 m, labels in {ctx.units}', fleg, INK2)
    bar = s * 1.0
    bx = X + W - 5 - bar
    sh.line(bx, ly, bx + bar, ly, INK, 0.35)
    for t in (0.0, 0.5, 1.0):
        sh.line(bx + bar * t, ly - (1.0 if t != 0.5 else 0.6), bx + bar * t, ly + 0.0, INK, 0.25)
    sh.text(bx - 14, ly - 1.6, 12.5, 3.2, '1 m' if ctx.units == 'm' else '1000 mm', fleg, INK2, align='r')


def _arrow(sh: _Sheet, x1, y1, x2, y2, color, wmm, head):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QBrush, QColor, QPolygonF
    p = sh.p
    ln = math.hypot(x2 - x1, y2 - y1)
    if ln < 1e-6:
        return
    ux, uy = (x2 - x1) / ln, (y2 - y1) / ln
    bx, by = x2 - ux * head * 1.3, y2 - uy * head * 1.3
    p.setPen(sh.pen(color, wmm))
    p.drawLine(sh.pt(x1, y1), sh.pt(bx + ux * 0.2, by + uy * 0.2))
    p.setPen(sh.Qt.PenStyle.NoPen)
    p.setBrush(QBrush(QColor(color)))
    k = sh.k
    p.drawPolygon(QPolygonF([QPointF(x2 * k, y2 * k), QPointF((bx - uy * head * 0.55) * k, (by + ux * head * 0.55) * k),
                             QPointF((bx + uy * head * 0.55) * k, (by - ux * head * 0.55) * k)]))
    p.setBrush(sh.Qt.BrushStyle.NoBrush)


def _ms_table(sh: _Sheet, ctx: _Ctx, X, Y) -> float:
    u, ua = ctx.units, ctx.angle_unit
    units = {'X': u, 'Y': u, 'Z': u, 'Yaw': ua, 'Pitch': ua, 'Roll': ua, 'Cable': 'm', 'Routed': 'm',
             'Standoff': 'mm'}
    W = sum(c[1] for c in _MS_COLS)
    hh, rh = 6.5, 6.0
    sh.rect(X, Y, W, hh, fill=TINT)
    sh.line(X, Y, X + W, Y, INK, 0.3)
    sh.line(X, Y + hh, X + W, Y + hh, INK2, 0.2)
    fh, fu = sh.font(6.3, 'semibold'), sh.font(5.6)
    x = X
    for name, cw, al in _MS_COLS:
        un = units.get(name)
        if un:
            nw = sh.text_width(name, fh)
            uw = sh.text_width(f' {un}', fu)
            if al == 'r':
                sh.text(x + 1.2, Y, cw - 2.4 - uw, hh, name, fh, INK2, align='r')
                sh.text(x + cw - 1.2 - uw, Y + 0.15, uw, hh, f' {un}', fu, MUTED, align='l')
            else:
                sh.text(x + 1.2, Y, nw, hh, name, fh, INK2)
        else:
            sh.text(x + 1.2, Y, cw - 2.4, hh, name, fh, INK2, align=al)
        x += cw
    fm, ft, fb = sh.font(6.8, mono=True), sh.font(6.8), sh.font(7, 'semibold')
    y = Y + hh
    for r in _camera_rows(ctx):
        x = X
        col = CAM_COLORS[r['slot'] % len(CAM_COLORS)]
        vals = {'Tag': r['tag'], 'Location': r['location'], 'X': r['x'], 'Y': r['y'], 'Z': r['z'], 'Yaw': r['yaw'],
                'Pitch': r['pitch'], 'Roll': r['roll'], 'Module': r['module'], 'Lens': r['lens'], 'Port': r['port'],
                'Cable': r['cable'], 'Routed': r['routed'], 'Standoff': r['standoff'], 'Bracket': r['bracket']}
        for name, cw, al in _MS_COLS:
            v = vals[name]
            if name == 'Tag':
                sh.rect(x + 1.2, y + rh / 2 - 1.2, 2.4, 2.4, fill=col)
                sh.text(x + 4.6, y, cw - 5.2, rh, v, fb, INK, elide=True)
            else:
                mono = name in ('X', 'Y', 'Z', 'Yaw', 'Pitch', 'Roll', 'Cable', 'Routed', 'Standoff')
                color = '#b8312f' if (name == 'Routed' and r['over']) else INK
                sh.text(x + 1.2, y, cw - 2.4, rh, v, fm if mono else ft, color, align=al, elide=True)
            x += cw
        y += rh
        sh.line(X, y, X + W, y, HAIR, 0.15)
    sh.line(X, y, X + W, y, INK2, 0.25)
    if any(r['over'] for r in _camera_rows(ctx)):
        sh.text(X, y + 0.8, W, 3.2, 'Red routed length: longer than the module cable.', sh.font(5.8), '#b8312f')
    return y


def _mount_sheet_pdf(ctx: _Ctx) -> tuple[bytes, int]:
    _require_app()
    out = _PdfOut(True, f'Camera mount sheet · {ctx.project.name} · {ctx.variant.name}')
    sh = _Sheet(out)
    issues, computed = ctx.issues()

    # layout pass for the right column: notes anchored at the bottom, issues fill the space above
    RX, RW = 182.0, _PAGE_W - _MX - 182.0
    fnote = sh.font(6.7)
    notes = [('Conventions', [_conventions_text(ctx)]), ('Tolerance', _tolerance_lines(ctx))]
    blocks, total = [], 0.0
    for head, paras in notes:
        hs = [sh.text_height(t, fnote, RW) for t in paras]
        h = 4.2 + sum(hs) + 1.0 * (len(hs) - 1)
        blocks.append((head, paras, hs, h))
        total += h + 3.0
    notes_top = 124.0 - total + 3.0
    iss_top, iss_bot = 30.5, notes_top - 4.0
    heights = [_ms_issue(sh, 0, 0, RW, it, draw=False) for it in issues]
    fit, used = 0, 0.0
    reserve = 4.0 + (3.5 if computed else 0.0)
    for i, h in enumerate(heights):
        more = len(heights) - i - 1
        need = used + h + 1.8 + (4.0 if more else 0.0)
        if iss_top + reserve + need > iss_bot:
            break
        used += h + 1.8
        fit += 1
    overflow = issues[fit:]
    # continuation sheets: two columns of issues per sheet
    colw = (_PAGE_W - 2 * _MX - 10) / 2
    sheets, page, col, y = [], [], 0, 33.0
    for idx, it in enumerate(overflow):
        h = _ms_issue(sh, 0, 0, colw, it, draw=False)
        if y + h > 180.0 and page:
            if col == 0:
                col, y = 1, 33.0
            else:
                sheets.append(page)
                page, col, y = [], 0, 33.0
        page.append((idx, col, y))
        y += h + 2.0
    if page:
        sheets.append(page)
    pages = 1 + len(sheets)

    _ms_header(sh, ctx)
    _ms_plan(sh, ctx, _MX, 28.0, 164.0, 96.0)
    # issues
    sh.label(RX, iss_top - 2.4, f'Issues ({len(issues)})', RW)
    y = iss_top + 1.6
    if computed:
        sh.text(RX, y, RW, 3.0, 'Computed at export; mount-surface checks not run.', sh.font(5.8), MUTED)
        y += 3.5
    if not issues:
        sh.text(RX, y, RW, 4, 'No open issues.', sh.font(7.2), INK2)
    for it, h in zip(issues[:fit], heights[:fit]):
        _ms_issue(sh, RX, y, RW, it)
        y += h + 1.8
    if overflow:
        more = 'sheet 2' if pages == 2 else f'sheets 2 to {pages}'
        sh.text(RX, y, RW, 3.5, f'+ {len(overflow)} more on {more}', sh.font(6.5, 'semibold'), INK2)
    # conventions and tolerance notes
    y = notes_top
    for head, paras, hs, h in blocks:
        sh.line(RX, y - 1.6, RX + RW, y - 1.6, HAIR, 0.2)
        sh.label(RX, y, head, RW)
        yy = y + 4.2
        for t, th in zip(paras, hs):
            sh.text(RX, yy, RW, th + 0.5, t, fnote, INK, valign='t', wrap=True)
            yy += th + 1.0
        y += h + 3.0
    # camera table
    sh.label(_MX, 127.6, 'Cameras', 40)
    _ms_table(sh, ctx, _MX, 131.5)
    _ms_title_block(sh, ctx, 1, pages)

    for k, page in enumerate(sheets):
        out.new_page()
        _ms_header(sh, ctx, cont=True)
        sh.label(_MX, 28.0, f'Issues, continued ({len(overflow)} of {len(issues)})', 160)
        for idx, col, y in page:
            _ms_issue(sh, _MX + col * (colw + 10), y, colw, overflow[idx])
        _ms_title_block(sh, ctx, k + 2, pages)
    return out.finish(), out.pages


# ====================================================================== report (PDF via QTextDocument)
def _report_pdf(ctx: _Ctx) -> tuple[bytes, int]:
    _require_app()
    from PyQt6.QtCore import QRectF, QSizeF, QUrl
    from PyQt6.QtGui import QColor, QFont, QImage, QTextDocument
    sans, _ = _families()
    doc = QTextDocument()
    dev = QImage(8, 8, QImage.Format.Format_RGB32)      # fixed 96 dpi layout device
    dev.setDotsPerMeterX(3780)
    dev.setDotsPerMeterY(3780)
    doc.documentLayout().setPaintDevice(dev)
    f = QFont(sans)
    f.setPointSizeF(9)
    doc.setDefaultFont(f)
    n_img = [0]
    bars = set()

    def src(key, data):
        if key.startswith('bar:'):
            name = f'vbar://{key[5:]}'
            if name not in bars:
                img = QImage(4, 4, QImage.Format.Format_RGB32)
                img.fill(QColor(key[4:]))
                doc.addResource(QTextDocument.ResourceType.ImageResource.value, QUrl(name), img)
                bars.add(name)
            return name, 4, 4
        img = QImage.fromData(data)
        name = f'vimg://{_safe(key)}-{n_img[0]}'
        n_img[0] += 1
        doc.addResource(QTextDocument.ResourceType.ImageResource.value, QUrl(name), img)
        return name, img.width(), img.height()

    html_text = _report_html(ctx, qt=True, img_src=src)
    doc.setHtml(html_text)
    W, H = 794.0, 1123.0                                 # A4 at 96 dpi
    doc.setPageSize(QSizeF(W, H))
    fmt = doc.rootFrame().frameFormat()
    fmt.setLeftMargin(57)
    fmt.setRightMargin(57)
    fmt.setTopMargin(57)
    fmt.setBottomMargin(68)
    doc.rootFrame().setFrameFormat(fmt)
    n = max(doc.pageCount(), 1)

    out = _PdfOut(False, f'Coverage report · {ctx.project.name} · {ctx.variant.name}')
    p = out.painter
    scale = out.writer.width() / W
    sh = _Sheet(out)
    for i in range(n):
        if i:
            out.new_page()
        p.save()
        p.scale(scale, scale)
        p.translate(0, -i * H)
        doc.drawContents(p, QRectF(0, i * H, W, H))
        p.restore()
        fy = 297.0 - 12.0
        sh.line(15.0, fy - 1.5, 195.0, fy - 1.5, HAIR, 0.2)
        sh.text(15.0, fy - 1.0, 140, 4, f'Vantage · {ctx.project.name} · {ctx.variant.name}', sh.font(6.5), MUTED,
                elide=True)
        sh.text(155.0, fy - 1.0, 40, 4, f'Page {i + 1} of {n}', sh.font(6.5), MUTED, align='r')
    return out.finish(), out.pages
