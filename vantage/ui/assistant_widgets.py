"""Small widgets and style helpers the Assistant's cards, turns and dialogs share (split out of assistant.py in
round 18; assistant.py re-exports every name).

The chat's style sheet for rich text, Rich (a label that shows md_to_html's output), the Spinner, the frame style
and the small formatting helpers of the cards, and open_settings (Preferences on the Assistant tab). The lowest
widget module: it imports only assistant_text, so every other assistant_* module can import it.
"""
from __future__ import annotations

import html
import math

from PyQt6.QtCore import QRectF, QTimer, Qt
from PyQt6.QtGui import QPainter, QPen
from PyQt6.QtWidgets import QFrame, QSizePolicy, QTextBrowser, QWidget

from .theme import THEME, sans
from .assistant_text import md_to_html


def _css() -> str:
    t = THEME.tok
    return (f'p {{ margin: 0 0 7px 0; }} '
            f'h3 {{ font-size: 14px; font-weight: 600; margin: 10px 0 4px 0; }} '
            f'h4 {{ font-size: 13px; font-weight: 600; margin: 9px 0 3px 0; }} '
            f'h5, h6 {{ font-size: 12px; font-weight: 600; margin: 8px 0 2px 0; color: {t["ink2"]}; }} '
            f'ul, ol {{ margin: 0 0 7px 0; }} li {{ margin: 0 0 3px 0; }} '
            f'code {{ font-family: "IBM Plex Mono"; background-color: {t["raised"]}; }} '
            f'pre {{ font-family: "IBM Plex Mono"; background-color: {t["raised"]}; margin: 4px 0 8px 0; }} '
            f'table {{ border-collapse: collapse; margin: 3px 0 9px 0; }} '
            f'th {{ font-weight: 600; background-color: {t["raised"]}; border: 1px solid {t["strong"]}; '
            f'padding: 3px 8px; }} '
            f'td {{ border: 1px solid {t["hair"]}; padding: 3px 8px; }} '
            f'hr {{ color: {t["hair"]}; }} '
            f'a {{ color: {t["ink"]}; }} '
            f'blockquote {{ color: {t["ink2"]}; margin: 0 0 7px 10px; }}')


# ============================================================================================ small widgets
class Spinner(QWidget):
    """A small rotating arc."""

    def __init__(self, size=12, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._a = 0
        self._t = QTimer(self)
        self._t.setInterval(50)
        self._t.timeout.connect(self._tick)
        self._t.start()

    def _tick(self):
        self._a = (self._a + 30) % 360
        self.update()

    def stop(self):
        self._t.stop()
        self.hide()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(1.5, 1.5, self.width() - 3, self.height() - 3)
        p.setPen(QPen(THEME.color('hair'), 1.6))
        p.drawEllipse(r)
        pen = QPen(THEME.color('ink2'), 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(r, -self._a * 16, 100 * 16)


class Rich(QTextBrowser):
    """Rendered Markdown that grows to its content (no scroll bar of its own)."""

    def __init__(self, parent=None, size=12):
        super().__init__(parent)
        self.setOpenExternalLinks(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFont(sans(size))
        self.document().setDocumentMargin(0)
        self.document().setIndentWidth(18)
        self.viewport().setAutoFillBackground(False)
        self.setStyleSheet('QTextBrowser { background: transparent; border: none; font-family: "IBM Plex Sans"; }')
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.document().contentsChanged.connect(self._fit)
        self.text = ''

    def set_markdown(self, text: str):
        self.text = text
        self.document().setDefaultStyleSheet(_css())
        self.setHtml(md_to_html(text))
        self._fit()

    def _fit(self):
        w = max(40, self.viewport().width())
        self.document().setTextWidth(w)
        h = int(math.ceil(self.document().size().height())) + 2
        if h != self.height():
            self.setFixedHeight(h)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


def _qss_frame(name, bg, border, radius=6, left=None):
    lb = f'border-left: 3px solid {left};' if left else ''
    return (f'QFrame#{name} {{ background: {bg}; border: 1px solid {border}; border-radius: {radius}px; {lb} }}'
            f'QFrame#{name} QLabel {{ background: transparent; border: none; }}')


def _cam_dot(slot, tag):
    """'● ML' in the camera's colour."""
    return f'<span style="color:{THEME.cam_hex(slot)}">●</span>&nbsp;<b>{html.escape(tag)}</b>'


def _num(v, unit=''):
    if isinstance(v, str):
        return v
    if v is None:
        return '—'
    av = abs(v)
    d = 3 if av < 10 else 2 if av < 100 else 1
    return f'{v:.{d}f}'.rstrip('0').rstrip('.') + (f' {unit}' if unit and unit not in ('%', '°') else unit)


def open_settings(ctx):
    from .dialogs.misc import PreferencesDialog
    PreferencesDialog(ctx, ctx.window, tab='assistant').exec()
