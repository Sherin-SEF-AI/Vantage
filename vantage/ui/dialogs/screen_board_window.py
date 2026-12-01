"""Show a ChArUco calibration board full screen on a chosen monitor (core.screen_board), from Calibrate ▸ Lens
calibration ▸ Show the board on a screen…: the dialog plans the board from the screen's size and resolution and the
camera's lens; the window draws it pixel for pixel (Esc closes it)."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QImage, QPainter, QColor
from PyQt6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from ...core import screen_board as SB
from ..theme import STATUS
from ..widgets import ScrubSpinBox, button, label
from .base import VDialog


def screen_info(scr) -> dict:
    """A QScreen's resolution in device pixels and the physical size it reports (EDID), in mm."""
    g = scr.geometry()
    dpr = float(scr.devicePixelRatio() or 1.0)
    ps = scr.physicalSize()
    return {'name': scr.name() or 'screen', 'width_px': int(round(g.width() * dpr)),
            'height_px': int(round(g.height() * dpr)), 'reported_mm': (float(ps.width()), float(ps.height())),
            'dpr': dpr}


class ScreenBoardWindow(QWidget):
    """The board, full screen on one monitor, one image pixel per device pixel. Esc (or a click) closes it."""
    closed = pyqtSignal()

    def __init__(self, image, screen=None):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle('Calibration board')
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.img = QImage(image.data, image.shape[1], image.shape[0], image.strides[0],
                          QImage.Format.Format_Grayscale8).copy()
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.scr = screen
        if screen is not None:
            self.setScreen(screen)
            self.setGeometry(screen.geometry())

    def show_full(self):
        if self.scr is not None:
            self.setGeometry(self.scr.geometry())
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#ffffff'))
        img = QImage(self.img)
        img.setDevicePixelRatio(self.devicePixelRatioF() or 1.0)       # one image pixel on one screen pixel
        p.drawImage(0, 0, img)
        p.end()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
            return
        super().keyPressEvent(e)

    def mouseDoubleClickEvent(self, e):
        self.close()

    def closeEvent(self, e):
        self.closed.emit()
        super().closeEvent(e)


class ScreenBoardDialog(VDialog):
    """Plan the board for a monitor and show it. board_chosen(CharucoSpec) when the user takes it for the
    calibration."""
    board_chosen = pyqtSignal(object)

    def __init__(self, module=None, lens=None, parent=None):
        super().__init__(parent, 'Board on a screen', 'a ChArUco board drawn on a monitor', (620, 560))
        self.module, self.lens = module, lens
        self.board = None
        self.window = None
        lay = QVBoxLayout(self.body)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)
        lay.addWidget(label('A monitor is flat and its pixels are exact, so a board drawn on it in whole pixels has a '
                            'known square size. Give the screen\'s diagonal or width (from its datasheet), check the '
                            'squares with a ruler, then show the board and move the camera (or the screen) so that '
                            'the board reaches every part of the image, the corners too: a ChArUco board counts even '
                            'when the image border cuts it.', muted=True, small=True, wrap=True))
        g = QGridLayout()
        g.setVerticalSpacing(3)
        self.screen_cb = QComboBox()
        self.screens = list(QGuiApplication.screens())
        for s in self.screens:
            i = screen_info(s)
            self.screen_cb.addItem(f'{i["name"]} · {i["width_px"]} × {i["height_px"]}')
        self.screen_cb.currentIndexChanged.connect(self._screen_changed)
        self.w_px = ScrubSpinBox('', 'plain', 0, 'px', step=1, width=110)
        self.h_px = ScrubSpinBox('', 'plain', 0, 'px', step=1, width=110)
        self.diag = ScrubSpinBox('', 'plain', 1, 'in', step=0.1, width=110)
        self.width_mm = ScrubSpinBox('', 'plain', 1, 'mm', step=1, width=110)
        self.pitch = ScrubSpinBox('', 'plain', 4, 'mm', step=0.001, width=110)
        self.square_px = ScrubSpinBox('', 'plain', 0, 'px', step=1, width=110)
        self.ruler = ScrubSpinBox('', 'plain', 1, 'mm', step=0.5, width=110)
        rows = (('Screen', self.screen_cb), ('Resolution ↔', self.w_px), ('Resolution ↕', self.h_px),
                ('Diagonal', self.diag), ('Active width', self.width_mm), ('Pixel pitch (measured)', self.pitch),
                ('Square (0: automatic)', self.square_px), ('Ruler: measured length', self.ruler))
        for r, (t, w) in enumerate(rows):
            a = label(t, ink2=True)
            a.setFixedWidth(170)
            g.addWidget(a, r, 0)
            g.addWidget(w, r, 1)
        g.setColumnStretch(2, 1)
        lay.addLayout(g)
        for w in (self.w_px, self.h_px, self.diag, self.width_mm, self.pitch, self.square_px):
            w.committed.connect(lambda *_: self.replan())
        self.ruler.committed.connect(lambda *_: self.apply_ruler())
        self.plan_lbl = label('', wrap=True)
        lay.addWidget(self.plan_lbl)
        self.ruler_lbl = label('', small=True, wrap=True)
        lay.addWidget(self.ruler_lbl)
        self.warn_lbl = label('', small=True, wrap=True)
        self.warn_lbl.setStyleSheet(f'color: {STATUS["warning"]}')
        lay.addWidget(self.warn_lbl)
        lay.addStretch(1)
        self.hint.setText('Esc closes the board')
        b_close = button('Close')
        b_close.clicked.connect(self.reject)
        self.b_show = button('Show full screen', None, 'maximise')
        self.b_show.clicked.connect(self.show_board)
        self.b_use = button('Use this board', 'primary')
        self.b_use.clicked.connect(self.use_board)
        for b in (b_close, self.b_show, self.b_use):
            self.buttons.addWidget(b)
        self._screen_changed(0)

    # ------------------------------------------------------------------ plan
    def _screen_changed(self, i):
        if not (0 <= i < len(self.screens)):
            self.w_px.set_value(1920)
            self.h_px.set_value(1080)
        else:
            info = screen_info(self.screens[i])
            self.w_px.set_value(info['width_px'])
            self.h_px.set_value(info['height_px'])
            self._reported = info['reported_mm']
        self.replan()

    def screen(self) -> SB.Screen:
        return SB.Screen(int(self.w_px.value()), int(self.h_px.value()), width_mm=max(0.0, self.width_mm.value()),
                         diagonal_in=max(0.0, self.diag.value()), pitch_mm=max(0.0, self.pitch.value()),
                         reported_mm=tuple(getattr(self, '_reported', (0.0, 0.0))),
                         name=self.screen_cb.currentText().split(' · ')[0])

    def replan(self):
        sq = int(self.square_px.value())
        try:
            self.board = SB.plan(self.screen(), sq if sq > 0 else None, self.module, self.lens)
        except ValueError as e:
            self.board = None
            self.plan_lbl.setText(str(e))
            self.ruler_lbl.setText('')
            self.warn_lbl.setText('')
            self._sync()
            return
        self._show_plan()

    def apply_ruler(self):
        m = self.ruler.value()
        if self.board is None or m <= 0:
            return
        try:
            self.board = SB.corrected(self.board, m, self.module, self.lens)
        except ValueError as e:
            self.warn_lbl.setText(str(e))
            return
        self.pitch.set_value(self.board.pitch_mm)
        self._show_plan()

    def _show_plan(self):
        b = self.board
        self.plan_lbl.setText(f'{b.spec.squares_x} × {b.spec.squares_y} squares of {b.square_px} screen pixels = '
                              f'{b.square_mm:.3f} mm ({b.pitch_source}, pitch {b.pitch_mm:.4f} mm); markers '
                              f'{b.spec.marker_mm:.2f} mm, {b.spec.dictionary}.\n{b.distance_text()}')
        self.ruler_lbl.setText(b.ruler_text())
        self.warn_lbl.setText('\n'.join('• ' + w for w in b.warnings))
        self._sync()

    def _sync(self):
        self.b_show.setEnabled(self.board is not None)
        self.b_use.setEnabled(self.board is not None)

    # ------------------------------------------------------------------ show
    def show_board(self):
        if self.board is None:
            return
        i = self.screen_cb.currentIndex()
        scr = self.screens[i] if 0 <= i < len(self.screens) else None
        if self.window is not None:
            self.window.close()
        self.window = ScreenBoardWindow(self.board.image(), scr)
        self.window.show_full()

    def use_board(self):
        if self.board is None:
            return
        self.board_chosen.emit(self.board.spec)
        self.accept()

    def done(self, r):
        # the board stays up after "Use this board" (the calibration needs it); Close takes it down
        if r != 1 and self.window is not None:
            self.window.close()
        super().done(r)
