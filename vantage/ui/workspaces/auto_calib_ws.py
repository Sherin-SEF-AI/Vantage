"""Calibrate ▸ Automatic calibration: every camera of the variant calibrated with as little hand work as possible
(core.auto_calib).

Left: the board the cameras may see (ChArUco or chessboard), the collection's limits (time, views, cameras at once,
the held-out check) and the gates a result must pass. Centre: the status board, one row per camera (method, source,
state, frames kept, coverage, key figures, unit id, what to do next), live while the cameras collect; under it the
picked camera's source, method and unit id, and its actions (start, stop, apply, discard, apply the measured pose).
Right: the picked camera's decision and its evidence, its coverage map, its figures and gates.

Calibrate all runs every camera that is not skipped (several at once from streams; each stops by itself at "enough"
or the time limit); Stop collecting solves what was kept. Apply accepted stores every accepted result as one undo
step; a result that fails a gate needs attention and is never applied. Nothing here is saved in the project except
what Apply stores (the sources default to the project's streams)."""
from __future__ import annotations

import copy

import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLineEdit, QSizePolicy, QVBoxLayout,
                             QWidget)

from ...core import auto_calib as AC
from ...core.cache import digest
from ..pagebase import PageBase, Section as S
from ..theme import SEQ, THEME, mono
from ..widgets import Note, ScrubSpinBox, Section, button, label
from .common18 import Findings, fill, fit_rows, table

COLS = (('Camera', 'The camera\'s tag'),
        ('Method', 'Board, pan, pose (installation check) or stitcher import; "auto" until the frames decide'),
        ('Source', 'Where its frames come from: the project\'s stream, a video, a folder, a recording, a stitcher '
                   'project or synthetic footage'),
        ('State', 'to do, collecting, solving, solved, applied, needs attention or skipped'),
        ('Kept', 'Frames kept (board views or pan keyframes) of those seen'),
        ('Coverage', 'Share of the image (inside the lens circle) the kept corners or features reach; image '
                     'corners covered'),
        ('Figures', 'RMS, focal length against the datasheet, the held-out check'),
        ('Unit id', 'The camera label\'s unit id the record names (read from a frame when the label is in view)'),
        ('Next', 'What to do next, or why it needs attention'))
# (key, label, decimals, unit, step, tooltip)
FIELDS = (('square_mm', 'Square', 2, 'mm', 1.0, 'The board\'s square side (a screen board: Calibrate ▸ Lens '
                                                  'calibration ▸ Screen board gives it)'),
          ('seconds', 'Time limit', 0, 's', 10.0, 'A live stream is read for at most this long per camera'),
          ('max_views', 'Views at most', 0, '', 2.0, 'Board views kept per camera at most'),
          ('workers', 'Cameras at once', 0, '', 1.0, 'Cameras collected and solved at the same time'),
          ('focal_tol_pct', 'Focal within', 1, '%', 0.5, 'Gate: the focal length within this of the datasheet '
                                                          'lens\'s'),
          ('centre_frac', 'Centre within', 3, '', 0.005, 'Gate: the principal point within this share of the '
                                                         'width and height from the frame\'s centre'),
          ('rms_max_px', 'RMS at most', 2, 'px', 0.1, 'Gate: the solve\'s RMS at the frames\' resolution'))
STATE_SEV = {'needs attention': 'warning', 'solved': 'good', 'applied': 'good'}


class CoverageMap(QWidget):
    """The coverage grid of the kept corners or features over the image: cells shaded by count, empty cells open."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cov = None
        self.caption = ''
        self.setMinimumSize(220, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set(self, cov, caption=''):
        a = np.asarray(cov if cov is not None else [], float)
        self.cov = a if a.ndim == 2 and a.size else None
        self.caption = caption
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        muted = THEME.color('muted')
        p.setFont(mono(8))
        if self.cov is None:
            p.setPen(muted)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'No coverage yet')
            return
        gy, gx = self.cov.shape
        W = min(self.width() - 8, (self.height() - 22) * gx / gy * 0.8)
        H = W * gy / gx
        x0, y0 = 4, 4
        top = float(self.cov.max()) or 1.0
        acc = QColor(SEQ[7])
        for i in range(gy):
            for j in range(gx):
                r = QRectF(x0 + j * W / gx, y0 + i * H / gy, W / gx - 1, H / gy - 1)
                v = self.cov[i, j]
                if v > 0:
                    c = QColor(acc)
                    c.setAlphaF(0.25 + 0.75 * min(1.0, v / top))
                    p.fillRect(r, c)
                else:
                    p.setPen(muted)
                    p.drawRect(r)
        p.setPen(THEME.color('ink'))
        p.drawText(QRectF(0, y0 + H + 2, self.width(), 16), Qt.AlignmentFlag.AlignLeft, self.caption)


class AutoCalibPage(PageBase):
    title = 'Automatic calibration'
    subtitle = 'every camera, one run'
    blurb = ('Calibrates every camera from what it sees: a board in view gives a board calibration, a slow pan at far '
             'scenery a pan calibration, a drive with the body in view the installation check\'s pose, a stitcher '
             'project its lenses. Results are checked before they are applied.')
    depends = {S.VARIANT, S.LIBRARY, S.STREAMS}
    auto = False
    job_kind = 'auto_calib'
    run_text, run_tip = 'Calibrate all', 'Decide, collect, solve and check every camera that is not skipped'
    export_tip = 'The calibration report (JSON, PDF) and per camera OpenCV YAML, ROS camera_info and a Kalibr camchain'
    export_caption = 'Export the automatic calibration into'
    exported_text = 'Exported the automatic calibration to {folder}'
    split_sizes = (290, 700, 420)

    def init_state(self):
        self.auto_settings = AC.AutoSettings()
        self.plans: dict = {}
        self.session = None                  # the session of the run in progress (its live status, its stops)
        self.picked = ''                     # the camera picked in the status board
        self.poses: set = set()              # cameras whose measured pose is to be applied
        self._only = None                    # the cameras the next run is for (None: every one not skipped)
        self._run_plans = None
        self._run_tags = None
        self._run_prev = None
        self._run_session = None
        self._filling = False

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        s = Section('Board')
        self.f_board = QLineEdit(self.auto_settings.board)
        self.f_board.setToolTip('charuco:SXxSY (squares across and down, dictionary DICT_5X5_1000) or a chessboard\'s '
                                'inner corners COLSxROWS')
        self.f_board.editingFinished.connect(lambda: self.set_option('board', self.f_board.text()))
        s.add(self._row('Board', self.f_board))
        self.fields = {}
        for key, text, dec, unit, step, tip in FIELDS:
            f = ScrubSpinBox()
            f.setDecimals(dec)
            lo, hi = AC.AutoSettings.LIMITS[key]
            f.setRange(lo, hi)
            f.setSingleStep(step)
            if unit:
                f.setSuffix(f' {unit}')
            f.setToolTip(tip)
            f.setValue(float(getattr(self.auto_settings, key)))
            f.valueChanged.connect(lambda v, k=key: self.set_option(k, v))
            self.fields[key] = f
            if key == 'seconds':
                lay.addWidget(s)
                s = Section('Collection')
            if key == 'focal_tol_pct':
                self.f_holdout = QCheckBox('Held-out check (every fifth view)')
                self.f_holdout.setChecked(self.auto_settings.holdout)
                self.f_holdout.toggled.connect(lambda on: self.set_option('holdout', on))
                s.add(self.f_holdout)
                lay.addWidget(s)
                s = Section('Gates')
            s.add(self._row(text, f))
        s.add(Note('A result that fails a gate needs attention and is never applied. Poses from the installation '
                   'check are applied only for the cameras you tick.', muted=True, small=True))
        lay.addWidget(s)

    @staticmethod
    def _row(text, w):
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(label(text, muted=True))
        h.addWidget(w, 1)
        return box

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(520)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        self.t_cams = table(COLS, stretch=8, select=True)
        self.t_cams.itemSelectionChanged.connect(self._picked_row)
        cl.addWidget(self.t_cams)
        cl.addWidget(label('Picked camera', bold=True))
        self.pick_note = Note('Pick a camera in the table.', muted=True, small=True)
        cl.addWidget(self.pick_note)
        row = QHBoxLayout()
        self.f_source = QLineEdit()
        self.f_source.setPlaceholderText('stream, a video, a folder, a recording, a .pto/.pts, synthetic:board')
        self.f_source.editingFinished.connect(lambda: self.set_source(self.picked, self.f_source.text()))
        row.addWidget(label('Source', muted=True))
        row.addWidget(self.f_source, 1)
        for text, tip, how in (('Stream', 'The camera\'s stream in the project', 'stream'),
                               ('Video…', 'A video file of the camera', 'video'),
                               ('Folder…', 'A folder of frames, or of images per camera', 'folder'),
                               ('Stitcher…', 'A Hugin .pto or PTGui .pts project', 'stitcher')):
            b = button(text, 'ghost', None, tip)
            b.clicked.connect(lambda _=False, k=how: self.browse(k))
            row.addWidget(b)
        cl.addLayout(row)
        row = QHBoxLayout()
        self.f_method = QComboBox()
        for m in AC.METHODS:
            self.f_method.addItem(f'{m} · {AC.METHOD_TEXT[m]}', m)
        self.f_method.currentIndexChanged.connect(
            lambda _: self.set_method(self.picked, self.f_method.currentData()))
        self.f_unit = QLineEdit()
        self.f_unit.setPlaceholderText('read from the label, else the calibration\'s')
        self.f_unit.editingFinished.connect(lambda: self.set_unit_id(self.picked, self.f_unit.text()))
        row.addWidget(label('Method', muted=True))
        row.addWidget(self.f_method, 1)
        row.addWidget(label('Unit id', muted=True))
        row.addWidget(self.f_unit, 1)
        cl.addLayout(row)
        row = QHBoxLayout()
        self.b_start = button('Start', None, 'play', 'Calibrate this camera now')
        self.b_start.clicked.connect(lambda: self.start_camera(self.picked))
        self.b_stop = button('Stop', None, 'stop', 'Stop collecting: what was kept is solved')
        self.b_stop.clicked.connect(lambda: self.stop_collecting(self.picked))
        self.b_apply_one = button('Apply', None, 'check', 'Store this camera\'s accepted result (one undo step)')
        self.b_apply_one.clicked.connect(lambda: self.apply_results([self.picked]))
        self.b_discard = button('Discard', 'ghost', 'trash', 'Forget this camera\'s result')
        self.b_discard.clicked.connect(lambda: self.discard(self.picked))
        self.f_pose = QCheckBox('Apply the measured pose')
        self.f_pose.setToolTip('The installation check measured this camera\'s pose from the drive: tick to apply '
                               'its correction with the results (it changes the plan)')
        self.f_pose.toggled.connect(lambda on: self.set_pose(self.picked, on))
        for b in (self.b_start, self.b_stop, self.b_apply_one, self.b_discard):
            row.addWidget(b)
        row.addWidget(self.f_pose)
        row.addStretch(1)
        cl.addLayout(row)
        cl.addStretch(1)
        return w

    def _right(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(340)
        rl = QVBoxLayout(w)
        rl.setContentsMargins(8, 6, 8, 6)
        rl.addWidget(label('Decision', bold=True))
        self.decision = Note('', small=True)
        rl.addWidget(self.decision)
        self.evidence = Note('', small=True, muted=True)
        rl.addWidget(self.evidence)
        rl.addWidget(label('Coverage', bold=True))
        self.cov = CoverageMap()
        rl.addWidget(self.cov)
        rl.addWidget(label('Figures', bold=True))
        self.figures = Note('', small=True)
        self.figures.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.figures)
        rl.addWidget(label('Gates', bold=True))
        self.gates = Findings('No result yet.')
        rl.addWidget(self.gates)
        rl.addStretch(1)
        return w

    def build_footer(self, row):
        self.b_stop_all = button('Stop collecting', None, 'stop', 'Every camera stops collecting; what was kept is '
                                                                  'solved')
        self.b_stop_all.clicked.connect(lambda: self.stop_collecting())
        self.b_apply = button('Apply accepted', 'primary', 'check', 'Store every accepted result (and the poses '
                                                                    'ticked) as one undo step')
        self.b_apply.clicked.connect(lambda: self.apply_results())
        row.addWidget(self.b_stop_all)
        row.addWidget(self.b_apply)
        self.poll = QTimer(self)
        self.poll.setInterval(300)
        self.poll.timeout.connect(self._poll)

    # ------------------------------------------------------------------ plans and settings
    def _ensure_plans(self):
        """A plan for every visible camera of the active variant (new cameras get the defaults)."""
        p = self.ctx.store.project
        defaults = AC.default_plans(p)
        self.plans = {t: self.plans.get(t, d) for t, d in defaults.items()}

    def _changed(self):
        # the plans and the settings are the page's own (not the store's): the key cached per store revision is
        # worked out again, so a result made for other plans shows its badge
        self._key_cache = None
        self.refresh()

    def set_option(self, key, value) -> bool:
        if self._syncing or self._filling:
            return False
        d = self.auto_settings.to_dict()
        d[key] = value
        st = AC.AutoSettings.from_dict(d)
        if key == 'board':
            try:
                st.pattern()
            except ValueError as e:
                self.ctx.msg(str(e), 6000)
                return False
        self.auto_settings = st
        self._changed()
        return True

    def set_source(self, tag, spec) -> bool:
        if self._filling or tag not in self.plans:
            return False
        p = self.plans[tag]
        p.source = str(spec or '').strip()
        kind = AC.source_kind(p.source)
        if kind == 'stitcher' and p.method == 'auto':
            p.method = 'stitcher'
        if p.method == 'skip' and p.source and p.note:
            p.method, p.note = ('stitcher' if kind == 'stitcher' else 'auto'), ''
        self._changed()
        return True

    def set_method(self, tag, method) -> bool:
        if self._filling or tag not in self.plans or method not in AC.METHODS:
            return False
        self.plans[tag].method = method
        self._changed()
        return True

    def set_unit_id(self, tag, text) -> bool:
        if self._filling or tag not in self.plans:
            return False
        from ...core.calib import clean_unit_id
        self.plans[tag].unit_id = clean_unit_id(text)
        self._changed()
        return True

    def set_pose(self, tag, on) -> bool:
        if self._filling or not tag:
            return False
        (self.poses.add if on else self.poses.discard)(tag)
        return True

    def browse(self, kind):
        if not self.picked:
            return
        if kind == 'stream':
            self.set_source(self.picked, 'stream')
            return
        if kind == 'folder':
            path = QFileDialog.getExistingDirectory(self, f'Frames or a recording for camera {self.picked}')
        else:
            filt = ('Stitcher project (*.pto *.pts)' if kind == 'stitcher' else
                    'Video (*.mp4 *.mkv *.avi *.mov *.webm);;Recording (*.mcap *.db3);;All files (*)')
            path, _ = QFileDialog.getOpenFileName(self, f'Source for camera {self.picked}', '', filt)
        if path:
            self.set_source(self.picked, path)

    # ------------------------------------------------------------------ the run
    def key(self):
        p = self.ctx.store.project
        cams = [(c.uid, c.tag, c.module_id, c.lens_id, getattr(c, 'mode_id', ''), getattr(c, 'mode_y0_px', -1))
                for c in p.variant.cameras]
        return (self.ctx.store.design_key({S.LIBRARY, S.STREAMS}),
                digest({'plans': {t: pl.to_dict() for t, pl in sorted(self.plans.items())},
                        'settings': self.auto_settings.to_dict(), 'cameras': cams}))

    def running_text(self, snapshot):
        # (main thread, before the job starts: what the run is for is fixed here)
        self._ensure_plans()
        tags = self._only
        self._only = None
        self._run_plans = copy.deepcopy(self.plans)
        self._run_tags = tags
        self._run_prev = self.result if tags is not None else None
        self.session = self._run_session = AC.Session(self._run_plans, copy.deepcopy(self.auto_settings))
        self.poll.start()
        return (f'Calibrating {", ".join(tags)}…' if tags else 'Deciding what each camera can do, collecting, '
                                                               'solving…')

    def compute(self, snapshot, engine, progress, cancel):
        s = self._run_session
        return s.run(snapshot, engine, tags=self._run_tags, previous=self._run_prev, progress=progress,
                     cancel=cancel)

    def describe(self, res):
        if res is None:
            return 'Give each camera a source (the project\'s streams by default), then Calibrate all.'
        p = self.ctx.store.project
        states = [AC.row_state(p, r) for r in res.rows]
        parts = [f'{states.count(s)} {s}' for s in ('solved', 'applied', 'needs attention', 'skipped')
                 if states.count(s)]
        return f'{res.variant}: ' + (', '.join(parts) or 'nothing run') + f' · {res.seconds:.1f} s'

    def on_done(self, res):
        self.poll.stop()

    def on_project_replaced(self):
        self.plans, self.poses, self.picked, self.session = {}, set(), '', None
        self.poll.stop()

    def start_camera(self, tag) -> bool:
        """Calibrate one camera now (the other rows of the result stay)."""
        if not tag or self.busy:
            return False
        self._only = [tag]
        return self.run()

    def stop_collecting(self, tag=None) -> bool:
        """Stop collecting (one camera, or every one): what was kept is solved."""
        s = self.session
        if s is None or not self.busy:
            return False
        s.stop(tag or None)
        return True

    def _poll(self):
        if not self.busy:
            self.poll.stop()
            return
        self.refresh()

    # ------------------------------------------------------------------ apply, discard
    def apply_results(self, tags=None) -> list:
        """Store the accepted results (of tags, or all) and the ticked poses as one undo step; the lines applied."""
        res = self.result
        if res is None or self.busy:
            return []
        want = [r for r in res.rows if (tags is None or r.tag in tags) and
                (r.accepted or (r.tag in self.poses and r.pose.get('apply')))]
        if not want:
            self.ctx.msg('Nothing to apply: no accepted result' + (' for ' + ', '.join(tags) if tags else ''), 5000)
            return []
        box = {}
        poses = {t for t in self.poses if tags is None or t in tags}

        def fn(p):
            box['lines'] = AC.apply(p, res, tags, poses)
        self.ctx.store.edit([S.VARIANT], fn, 'Automatic calibration · ' + ', '.join(r.tag for r in want))
        lines = box.get('lines', [])
        self.ctx.msg('Applied: ' + '; '.join(lines) + ' (Edit ▸ Undo takes it back)', 6000)
        self.refresh()
        return lines

    def discard(self, tag) -> bool:
        res = self.result
        r = res.row(tag) if res is not None else None
        if r is None or self.busy:
            return False
        r.record, r.figures, r.gates, r.pose, r.live = None, {}, [], {}, {}
        r.state, r.reason = 'to do', ''
        self._changed()
        return True

    # ------------------------------------------------------------------ drawing
    def rows_now(self) -> list:
        """[row dict] as the table shows them: the run's live status while it runs, else the result's rows (their
        state against the project), else the plans."""
        p = self.ctx.store.project
        self._ensure_plans()
        live = {r['tag']: r for r in (self.session.status() if self.busy and self.session is not None else [])}
        res = self.result
        held = {r.tag: dict(r.to_dict(), state=AC.row_state(p, r)) for r in res.rows} if res is not None else {}
        out = []
        for tag, pl in self.plans.items():
            if tag in live:
                out.append(live[tag])
            elif tag in held:
                out.append(held[tag])
            else:
                out.append({'tag': tag, 'method': pl.method, 'method_used': '', 'source_shown':
                            AC.shown_source((p.streams or {}).get(tag, '') if pl.source == 'stream' else pl.source)
                            if pl.source else 'none', 'state': 'skipped' if pl.method == 'skip' else 'to do',
                            'reason': pl.note, 'live': {}, 'figures': {}, 'gates': [], 'unit_id': pl.unit_id,
                            'decision': {}, 'pose': {}, 'advice': [], 'note': ''})
        return out

    def show_result(self, res):
        rows = self.rows_now()
        self._filling = True
        try:
            cells, tips = [], {}
            for i, r in enumerate(rows):
                lv, f = r.get('live') or {}, r.get('figures') or {}
                kept = f'{lv.get("kept", 0)} / {lv.get("frames_seen", 0)}' if lv else ''
                cov = (f'{100 * float(lv.get("coverage_frac") or 0):.0f} %, {lv.get("corners", 0)}/4'
                       if lv.get('coverage') else '')
                figs = []
                if f.get('rms_px') is not None:
                    figs.append(f'RMS {f["rms_px"]:.2f} px')
                if f.get('focal_dev_pct') is not None:
                    figs.append(f'f {f["focal_dev_pct"]:+.1f} %')
                if f.get('held_out'):
                    figs.append(f'held out {f["held_out"]["rms_px"]:.2f} px')
                if r.get('pose', {}).get('correction_deg'):
                    figs.append('pose ' + ', '.join(f'{x:+.2f}°' for x in r['pose']['correction_deg']))
                nxt = r.get('reason') if r['state'] in ('needs attention', 'skipped') else lv.get('next', '')
                method = r.get('method_used') or r.get('method', '')
                cells.append([r['tag'], method + (' (auto)' if r.get('decided') == 'auto' else ''),
                              r.get('source_shown', ''), r['state'], kept, cov, ' · '.join(figs),
                              r.get('unit_id', ''), nxt or ''])
                tips[(i, 8)] = nxt or ''
                tips[(i, 1)] = (r.get('decision') or {}).get('text', '') or AC.METHOD_TEXT.get(method, method)
            fill(self.t_cams, cells, tips=tips)
            fit_rows(self.t_cams, 14)
            tags = [r['tag'] for r in rows]
            if self.picked not in tags:
                self.picked = tags[0] if tags else ''
            if self.picked:
                self.t_cams.selectRow(tags.index(self.picked))
            self.head.setText(self.describe(res) + '.' if res is not None or self.busy else self.describe(None))
            self._show_pick(rows)
        finally:
            self._filling = False

    def refresh_status(self):
        super().refresh_status()
        if hasattr(self, 'b_stop_all'):
            self.b_stop_all.setEnabled(self.busy)
            self.b_apply.setEnabled(not self.busy and self.result is not None and
                                    any(r.accepted for r in self.result.rows))

    def _picked_row(self):
        if self._filling:
            return
        sel = self.t_cams.selectionModel().selectedRows()
        if sel:
            item = self.t_cams.item(sel[0].row(), 0)
            if item is not None:
                self.picked = item.text()
                self._filling = True
                try:
                    self._show_pick(self.rows_now())
                finally:
                    self._filling = False

    def _show_pick(self, rows):
        r = next((x for x in rows if x['tag'] == self.picked), None)
        pl = self.plans.get(self.picked)
        on = r is not None and pl is not None
        for w in (self.f_source, self.f_method, self.f_unit, self.b_start, self.b_discard, self.f_pose):
            w.setEnabled(on and not self.busy)
        self.b_stop.setEnabled(on and self.busy)
        if not on:
            self.pick_note.setText('Pick a camera in the table.')
            self.decision.setText('')
            self.evidence.setText('')
            self.cov.set(None)
            self.figures.setText('')
            self.gates.set([])
            self.b_apply_one.setEnabled(False)
            return
        self.f_source.setText(pl.source)
        self.f_method.setCurrentIndex(max(0, self.f_method.findData(pl.method)))
        self.f_unit.setText(pl.unit_id)
        self.f_pose.setChecked(self.picked in self.poses)
        self.f_pose.setVisible(bool(r.get('pose')))
        res = self.result
        row = res.row(self.picked) if res is not None else None
        self.b_apply_one.setEnabled(not self.busy and row is not None and
                                    (row.accepted or bool(row.pose.get('apply'))))
        self.pick_note.setText(f'{self.picked}: {r["state"]}' + (f' · {r["note"]}' if r.get('note') else '')
                               + (f' · {pl.note}' if pl.note and not r.get('note') else ''))
        dec = r.get('decision') or {}
        self.decision.setText(dec.get('text', '') or 'Not decided yet: the first frames decide the method.')
        ev = dec.get('evidence') or {}
        self.evidence.setText(', '.join(f'{k.replace("_", " ")} {v}' for k, v in ev.items()))
        lv = r.get('live') or {}
        self.cov.set(lv.get('coverage'), (f'{100 * float(lv.get("coverage_frac") or 0):.0f} % of the image, '
                                          f'{lv.get("corners", 0)} of 4 corners' if lv.get('coverage') else ''))
        f = r.get('figures') or {}
        lines = []
        if f:
            lines.append(f'fx {f.get("fx")} fy {f.get("fy")} cx {f.get("cx")} cy {f.get("cy")} px (full frame '
                         f'{f.get("full_frame")})')
            if f.get('vs_library'):
                lines.append(f'Against the library lens: {f["vs_library"]["max_px"]:.1f} px max, '
                             f'{f["vs_library"]["rms_px"]:.1f} px RMS over the image')
            if f.get('vs_current'):
                lines.append(f'Against the current calibration: {f["vs_current"]["max_px"]:.2f} px max')
            if f.get('held_out'):
                h = f['held_out']
                lines.append(f'Held out: {h["rms_px"]:.3f} px RMS ({h["points"]} points; the library lens '
                             f'{h["library_rms_px"]} px)')
            if f.get('pinned') or f.get('loose'):
                lines.append(f'Pinned: {", ".join(f.get("pinned") or []) or "none"}; loose: '
                             f'{", ".join(f.get("loose") or []) or "none"}')
        if r.get('pose'):
            po = r['pose']
            lines.append(f'Installation check ({po.get("recording")}): {po.get("verdict")}, correction '
                         f'{po.get("correction_deg")}° (measured; applied only when ticked)')
        lines += list(r.get('advice') or [])
        if lv.get('stopped_by'):
            lines.append(f'Collection stopped: {lv["stopped_by"]}')
        self.figures.setText('\n'.join(lines))
        self.gates.set([{'severity': 'good' if g['ok'] else 'warning', 'message': f'{g["gate"]}: {g["text"]}'}
                        for g in r.get('gates') or []],
                       none_text=r.get('reason') or 'No result yet.')

    def table_rows(self) -> list:
        t = self.t_cams
        return [[t.item(i, c).text() for c in range(t.columnCount())] for i in range(t.rowCount())]

    def shutdown(self):
        if self.session is not None:
            self.session.stop()
        if hasattr(self, 'poll'):
            self.poll.stop()
        super().shutdown()

    def write_export(self, res, folder):
        from ...core import provenance as PV
        p = self.ctx.store.project
        return PV.stamp_paths(AC.export(res, p, folder), p, folder)
