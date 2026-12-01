"""Two variants side by side (the Compare page's second tab).

Pick variant A and variant B: their coverage maps at the same scale, a difference map (ground gained, lost, seen more
or less densely), every headline metric with its difference and which variant is better, each camera's pose
difference, and the summaries of the studies that hold a current result for both variants.

Nothing is computed here: the maps and the metrics are the coverage results the Compare page already works out for
every variant (ComparePage.results and .worsts), the study summaries come from the study modules' look-up-only caches
(ui.dashboard.lookup_only). The functions at the top take plain results and variants, so they are tested without a
window."""
from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QSplitter, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from . import icons, maps
from .planview import PlanView
from .theme import STATUS, THEME, mono, sans
from .widgets import ROW_H, button, label

DENSITY_CHANGE = 0.10           # a cell both see counts as changed when its best density moves by more than this
GAINED, LOST, DENSER, SPARSER, SAME, BLIND = 'gained', 'lost', 'denser', 'sparser', 'same', 'blind'
KINDS = (GAINED, LOST, DENSER, SPARSER, SAME, BLIND)
KIND_TEXT = {GAINED: 'gained (only B)', LOST: 'lost (only A)', DENSER: 'denser in B', SPARSER: 'sparser in B',
             SAME: 'the same', BLIND: 'blind in both'}
KIND_COLOR = {GAINED: STATUS['good'], LOST: STATUS['critical'], DENSER: '#3987e5', SPARSER: STATUS['serious'],
              SAME: '#6f6e69', BLIND: '#3a2626'}
# (key in AnalysisResult.metrics, label, unit, decimals, which way is better: -1 lower, +1 higher, 0 neither)
METRICS = (('blind_m2', 'Blind ground in the ROI', 'm²', 3, -1),
           ('covered_pct', 'Covered', '%', 1, +1),
           ('multi_pct', 'Seen by two or more cameras', '%', 1, +1),
           ('min_density', 'Minimum density', 'px/cm', 2, +1),
           ('min_ok_pct', 'At or above the minimum density', '%', 1, +1),
           ('target_ok_pct', 'At or above the target density', '%', 1, +1),
           ('in_focus_pct', 'In focus', '%', 1, +1))


# =========================================================================================== plain functions
def diff_cells(res_a, res_b, rel=DENSITY_CHANGE):
    """The ROI's cells of two coverage results, sorted: {'kind': {name: bool array}, 'cells': {name: count},
    'm2': {name: area}, 'cell': metres}, or None when the two are not on the same grid (another ROI or cell size)."""
    if res_a is None or res_b is None:
        return None
    ga, gb = res_a.grid, res_b.grid
    if (ga.nx, ga.ny) != (gb.nx, gb.ny) or abs(ga.cell - gb.cell) > 1e-9 or abs(ga.x0 - gb.x0) > 1e-6 \
            or abs(ga.y0 - gb.y0) > 1e-6:
        return None
    roi = ga.roi & gb.roi
    sa, sb = res_a.count > 0, res_b.count > 0
    both = roi & sa & sb
    da = np.where(both, res_a.best_dens, 1.0)
    db = np.where(both, res_b.best_dens, 1.0)
    ratio = db / np.maximum(da, 1e-9)
    kind = {GAINED: roi & ~sa & sb, LOST: roi & sa & ~sb, DENSER: both & (ratio > 1.0 + rel),
            SPARSER: both & (ratio < 1.0 - rel), BLIND: roi & ~sa & ~sb}
    kind[SAME] = both & ~kind[DENSER] & ~kind[SPARSER]
    cells = {k: int(v.sum()) for k, v in kind.items()}
    a = ga.cell * ga.cell
    return {'kind': kind, 'cells': cells, 'm2': {k: n * a for k, n in cells.items()}, 'cell': ga.cell,
            'roi_cells': int(roi.sum())}


def diff_text(d) -> str:
    """The difference map in one line."""
    if d is None:
        return 'The two variants are not on the same ground grid: no cell-by-cell difference.'
    m = d['m2']
    return (f'B gains {m[GAINED]:.2f} m² and loses {m[LOST]:.2f} m² of seen ground; {m[DENSER]:.2f} m² is seen more '
            f'densely, {m[SPARSER]:.2f} m² less (by more than {DENSITY_CHANGE * 100:.0f} %); {m[BLIND]:.2f} m² is '
            f'blind in both.')


def metric_rows(res_a, res_b, worst_a=None, worst_b=None, va=None, vb=None) -> list:
    """Every headline metric of the two results: [{'key', 'label', 'unit', 'a', 'b', 'delta' (b − a), 'better'
    ('A' | 'B' | '' when equal, unknown or neither way is better), 'text_a', 'text_b', 'text_delta'}]."""
    rows = []

    def add(key, text, unit, nd, way, a, b):
        delta = None if a is None or b is None else b - a
        better = ''
        if delta is not None and way and abs(delta) > 0.5 * 10 ** -nd:
            better = 'B' if (delta > 0) == (way > 0) else 'A'

        def fmt(v, signed=False):
            if v is None:
                return '…'
            s = f'{v:+.{nd}f}' if signed else f'{v:.{nd}f}'
            return s.replace('-', '−')
        rows.append({'key': key, 'label': text, 'unit': unit, 'a': a, 'b': b, 'delta': delta, 'better': better,
                     'text_a': fmt(a), 'text_b': fmt(b), 'text_delta': fmt(delta, True)})
    ma = res_a.metrics if res_a is not None else {}
    mb = res_b.metrics if res_b is not None else {}
    for key, text, unit, nd, way in METRICS:
        add(key, text, unit, nd, way, ma.get(key), mb.get(key))
    add('worst_single', 'Worst single-camera error', 'm²', 3, -1, worst_a[0] if worst_a else None,
        worst_b[0] if worst_b else None)
    if va is not None and vb is not None:
        add('cameras', 'Cameras', '', 0, 0, float(len(va.cameras)), float(len(vb.cameras)))
        add('ports', 'Camera ports in use', '', 0, 0, float(sum(1 for c in va.cameras if c.port)),
            float(sum(1 for c in vb.cameras if c.port)))
    return rows


def _angle(d) -> float:
    return (d + 180.0) % 360.0 - 180.0


def pose_rows(va, vb) -> list:
    """Each camera of the two variants, matched by its tag: [{'tag', 'status' ('same' | 'moved' | 'only A' |
    'only B'), 'd_mm' (distance between the two positions), 'dx', 'dy', 'dz' (mm, B − A), 'd_yaw', 'd_pitch',
    'd_roll' (degrees, B − A), 'lens' ('' or 'A lens → B lens' when it changed)}], A's order then B's extras."""
    a = {c.tag: c for c in va.cameras}
    b = {c.tag: c for c in vb.cameras}
    rows = []
    for tag in list(a) + [t for t in b if t not in a]:
        ca, cb = a.get(tag), b.get(tag)
        if ca is None or cb is None:
            rows.append({'tag': tag, 'status': 'only A' if cb is None else 'only B', 'd_mm': None, 'dx': None,
                         'dy': None, 'dz': None, 'd_yaw': None, 'd_pitch': None, 'd_roll': None, 'lens': ''})
            continue
        dx, dy, dz = ((getattr(cb, k) - getattr(ca, k)) * 1000.0 for k in 'xyz')
        dyaw, dpitch, droll = (_angle(getattr(cb, k) - getattr(ca, k)) for k in ('yaw', 'pitch', 'roll'))
        lens = '' if (ca.module_id, ca.lens_id) == (cb.module_id, cb.lens_id) else f'{ca.lens_id} → {cb.lens_id}'
        moved = math.sqrt(dx * dx + dy * dy + dz * dz) > 0.05 or max(abs(dyaw), abs(dpitch), abs(droll)) > 0.005 \
            or bool(lens)
        rows.append({'tag': tag, 'status': 'moved' if moved else 'same', 'd_mm': math.sqrt(dx * dx + dy * dy + dz * dz),
                     'dx': dx, 'dy': dy, 'dz': dz, 'd_yaw': dyaw, 'd_pitch': dpitch, 'd_roll': droll, 'lens': lens})
    return rows


def study_rows(project, va, vb) -> list:
    """The studies that hold a result of the design as it is for both variants: [{'id', 'label', 'a', 'b'}] with
    each one's summary line. Only look-ups (a study module's cached(project, variant=…) that never computes)."""
    from ..core import studies as ST
    from .dashboard import lookup_only, one_line
    rows = []
    for s in ST.all():
        try:
            fn = s.cached
            if fn is None or not lookup_only(fn) or 'variant' not in s.accepts('cached'):
                continue
            ra, rb = fn(project, variant=va), fn(project, variant=vb)
            if ra is None or rb is None:
                continue
            rows.append({'id': s.id, 'label': s.label, 'a': one_line(s.call('summary', ra)),
                         'b': one_line(s.call('summary', rb))})
        except Exception:                                        # noqa: BLE001 — a study that cannot be read
            continue
    return rows


# =========================================================================================== widgets
class DiffMap(QWidget):
    """The difference map: each ROI cell coloured by what changed from A to B (x forward to the right, y left up,
    as the plan views beside it)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.diff = None
        self.grid = None
        self._img = None
        self.setMinimumSize(220, 200)

    def set_diff(self, diff, grid):
        self.diff, self.grid = diff, grid
        self._img = None
        if diff is not None:
            ny, nx = diff['kind'][SAME].shape
            rgba = np.zeros((ny, nx, 4), np.uint8)
            for k in (BLIND, SAME, SPARSER, DENSER, LOST, GAINED):
                c = QColor(KIND_COLOR[k])
                rgba[diff['kind'][k]] = (c.red(), c.green(), c.blue(), 255)
            rgba = np.ascontiguousarray(rgba[::-1])              # row 0 at the top: the largest y
            self._img = QImage(rgba.data, nx, ny, 4 * nx, QImage.Format.Format_RGBA8888).copy()
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), THEME.color('panel'))
        if self._img is None:
            p.setPen(THEME.color('muted'))
            p.setFont(sans(11))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       'No difference map yet' if self.diff is None else '')
            p.end()
            return
        w, h = self._img.width(), self._img.height()
        s = min((self.width() - 12) / w, (self.height() - 12) / h)
        r = QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)
        p.drawImage(r, self._img)
        g = self.grid
        if g is not None and g.body is not None and g.body.any():       # the body's extent, for orientation
            jj, ii = np.nonzero(g.body)
            x0, x1 = ii.min() * s, (ii.max() + 1) * s
            y0, y1 = (h - 1 - jj.max()) * s, (h - jj.min()) * s
            p.setPen(THEME.color('ink'))
            p.drawRect(QRectF(r.left() + x0, r.top() + y0, x1 - x0, y1 - y0))
        p.end()


class Legend(QWidget):
    """The difference map's colours with the area of each."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.diff = None
        self.setFixedHeight(2 * 16 + 6)

    def set_diff(self, diff):
        self.diff = diff
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setFont(sans(10))
        col_w = max(self.width() / 3, 120)
        for i, k in enumerate(KINDS):
            x = 6 + (i % 3) * col_w
            y = 4 + (i // 3) * 16
            p.fillRect(QRectF(x, y + 2, 10, 10), QColor(KIND_COLOR[k]))
            p.setPen(THEME.color('ink2'))
            area = f' · {self.diff["m2"][k]:.2f} m²' if self.diff is not None else ''
            p.drawText(QRectF(x + 14, y, col_w - 18, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(KIND_TEXT[k] + area, Qt.TextElideMode.ElideRight,
                                                  int(col_w - 18)))
        p.end()


def _table(headers, stretch=0):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(list(headers))
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(ROW_H + 1)
    t.horizontalHeader().setFixedHeight(ROW_H)
    t.setShowGrid(False)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    hh = t.horizontalHeader()
    for c in range(len(headers)):
        hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c == stretch
                                else QHeaderView.ResizeMode.ResizeToContents)
    return t


def _fill(t, rows, mono_from=1):
    t.setRowCount(len(rows))
    for i, vals in enumerate(rows):
        for j, v in enumerate(vals):
            icon = None
            if isinstance(v, tuple):
                v, icon = v
            it = QTableWidgetItem(str(v))
            if j >= mono_from:
                it.setFont(mono(12))
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if icon:
                it.setIcon(icons.status_icon(icon, 12))
            it.setToolTip(str(v))
            t.setItem(i, j, it)
    t.setFixedHeight(min((ROW_H + 1) * (len(rows) + 1) + 6, 260))


class PairView(QWidget):
    """The tab. page: the ComparePage whose results it shows (page.results, page.worsts, page.ctx)."""

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.ctx = page.ctx
        self.a_uid = self.b_uid = None
        self.diff = None
        self.metrics, self.poses, self.studies = [], [], []
        self.setObjectName('base')
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(6)
        self.combo_a, self.combo_b = QComboBox(), QComboBox()
        for text, combo in (('A', self.combo_a), ('B', self.combo_b)):
            top.addWidget(label(text, bold=True))
            combo.setMinimumWidth(150)
            combo.setToolTip(f'Variant {text}')
            top.addWidget(combo)
        self.combo_a.activated.connect(lambda i: self.set_pair(self.combo_a.itemData(i), self.b_uid))
        self.combo_b.activated.connect(lambda i: self.set_pair(self.a_uid, self.combo_b.itemData(i)))
        self.b_swap = button('Swap', 'ghost', None, 'Exchange A and B')
        self.b_swap.clicked.connect(lambda: self.set_pair(self.b_uid, self.a_uid))
        top.addWidget(self.b_swap)
        top.addStretch(1)
        self.status = label('', muted=True, small=True)
        top.addWidget(self.status)
        lay.addLayout(top)
        maps = QSplitter(Qt.Orientation.Horizontal)
        maps.setHandleWidth(2)
        self.plans = []
        self.titles = []
        for k in range(2):
            w, pv, title = self._plan(k)
            self.plans.append(pv)
            self.titles.append(title)
            maps.addWidget(w)
        dw = QWidget()
        dw.setObjectName('panel')
        dl = QVBoxLayout(dw)
        dl.setContentsMargins(0, 0, 0, 2)
        dl.setSpacing(0)
        self.diff_title = label('Difference: A → B')
        self.diff_title.setContentsMargins(8, 4, 8, 2)
        dl.addWidget(self.diff_title)
        self.diff_map = DiffMap()
        dl.addWidget(self.diff_map, 1)
        self.legend = Legend()
        dl.addWidget(self.legend)
        maps.addWidget(dw)
        lay.addWidget(maps, 3)
        self.diff_note = label('', small=True, wrap=True)
        lay.addWidget(self.diff_note)
        lower = QSplitter(Qt.Orientation.Horizontal)
        lower.setHandleWidth(2)
        mw = QWidget()
        ml = QVBoxLayout(mw)
        ml.setContentsMargins(0, 0, 6, 0)
        ml.addWidget(label('Metrics'))
        self.t_metrics = _table(('Metric', 'A', 'B', 'B − A', 'Better'))
        ml.addWidget(self.t_metrics)
        ml.addWidget(label('Studies with a current result for both'))
        self.t_studies = _table(('Study', 'A', 'B'), stretch=2)
        self.t_studies.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        ml.addWidget(self.t_studies)
        self.studies_note = label('', muted=True, small=True, wrap=True)
        ml.addWidget(self.studies_note)
        ml.addStretch(1)
        lower.addWidget(mw)
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(6, 0, 0, 0)
        pl.addWidget(label('Camera poses, B against A'))
        self.t_poses = _table(('Camera', 'Moved mm', 'Δx mm', 'Δy mm', 'Δz mm', 'Δyaw °', 'Δpitch °', 'Δroll °',
                               'Lens'), stretch=8)
        pl.addWidget(self.t_poses)
        self.poses_note = label('', muted=True, small=True, wrap=True)
        pl.addWidget(self.poses_note)
        pl.addStretch(1)
        lower.addWidget(pw)
        lay.addWidget(lower, 2)

    def _plan(self, k):
        w = QWidget()
        w.setObjectName('panel')
        l = QVBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(0)
        title = label('')
        title.setContentsMargins(8, 4, 8, 2)
        l.addWidget(title)
        pv = PlanView(self.ctx, 'compare', interactive=False)
        pv.legend = False
        pv.setMinimumSize(max(pv.minimumWidth(), 220), max(pv.minimumHeight(), 200))
        pv.result_fn = lambda k=k: self.page.results.get(self.a_uid if k == 0 else self.b_uid)
        pv.cameras_fn = lambda k=k: self._cameras(self.a_uid if k == 0 else self.b_uid)
        l.addWidget(pv, 1)
        return w, pv, title

    def _cameras(self, uid):
        v = self.ctx.store.project.variant_by_uid(uid)
        return v.cameras if v is not None else []

    # ------------------------------------------------------------------ choosing
    def sync(self):
        """The combos list the project's variants; a choice that has gone falls back (A: the active variant, B:
        the first other one)."""
        p = self.ctx.store.project
        uids = [v.uid for v in p.variants]
        if self.a_uid not in uids:
            self.a_uid = p.active_uid
        if self.b_uid not in uids or (self.b_uid == self.a_uid and len(uids) > 1):
            self.b_uid = next((u for u in uids if u != self.a_uid), self.a_uid)
        for combo, uid in ((self.combo_a, self.a_uid), (self.combo_b, self.b_uid)):
            combo.blockSignals(True)
            combo.clear()
            for v in p.variants:
                combo.addItem(v.name, v.uid)
            combo.setCurrentIndex(max(0, combo.findData(uid)))
            combo.blockSignals(False)

    def set_pair(self, a_uid, b_uid):
        self.a_uid, self.b_uid = a_uid, b_uid
        self.sync()
        for uid in (self.a_uid, self.b_uid):
            self.page._compute(uid)                 # (kept when its inputs are as they were)
        for pv in self.plans:
            pv._img_key = None
        self.refresh()

    # ------------------------------------------------------------------ showing
    def refresh(self):
        p = self.ctx.store.project
        if self.a_uid is None or self.b_uid is None:
            self.sync()
        va, vb = p.variant_by_uid(self.a_uid), p.variant_by_uid(self.b_uid)
        if va is None or vb is None:
            return
        ra, rb = self.page.results.get(self.a_uid), self.page.results.get(self.b_uid)
        for title, v, r, name in zip(self.titles, (va, vb), (ra, rb), 'AB'):
            title.setText(f'{name} · {v.name}' + ('' if r is not None else ' · working it out…'))
        if ra is not None and rb is not None:
            # one frame for the two maps (each result's own extent differs with its footprints), so one scale
            ea, eb = maps.extent(ra), maps.extent(rb)
            rect = (min(ea[0], eb[0]), min(ea[1], eb[1]), max(ea[2], eb[2]), max(ea[3], eb[3]))
            a, b = self.plans
            a.fit(rect)
            b.fit(rect)
            b.scale, b.centre = a.scale, np.array(a.centre, float)
        for pv in self.plans:
            pv.update()
        self.diff = diff_cells(ra, rb)
        self.diff_map.set_diff(self.diff, ra.grid if self.diff is not None else None)
        self.legend.set_diff(self.diff)
        self.diff_title.setText(f'Difference: {va.name} → {vb.name}')
        waiting = ra is None or rb is None
        self.diff_note.setText('' if waiting else diff_text(self.diff))
        self.status.setText('Working out the coverage of the two variants…' if waiting else
                            f'ROI {p.roi.distance:.1f} m · {p.analysis.cell_m * 100:.0f} cm cells')
        self.metrics = metric_rows(ra, rb, self.page.worsts.get(self.a_uid), self.page.worsts.get(self.b_uid), va, vb)
        _fill(self.t_metrics, [[m['label'] + (f' ({m["unit"]})' if m['unit'] else ''), m['text_a'], m['text_b'],
                                m['text_delta'], (m['better'], 'good') if m['better'] else '']
                               for m in self.metrics])
        self.poses = pose_rows(va, vb)

        def num(v, nd=0):
            if v is None:
                return ''
            return '0' if abs(v) < 0.5 * 10 ** -nd else f'{v:+.{nd}f}'.replace('-', '−')
        _fill(self.t_poses, [[r['tag'] + ('' if r['status'] in ('same', 'moved') else f' ({r["status"]})'),
                              '' if r['d_mm'] is None else f'{r["d_mm"]:.0f}', num(r['dx']), num(r['dy']),
                              num(r['dz']), num(r['d_yaw'], 1), num(r['d_pitch'], 1), num(r['d_roll'], 1), r['lens']]
                             for r in self.poses])
        moved = sum(r['status'] == 'moved' for r in self.poses)
        only = sum(r['status'].startswith('only') for r in self.poses)
        self.poses_note.setText(f'{moved} of {len(self.poses)} cameras differ' +
                                (f'; {only} are in one variant only (matched by tag)' if only else '') + '.')
        self.studies = study_rows(p, va, vb)
        _fill(self.t_studies, [[s['label'], s['a'], s['b']] for s in self.studies], mono_from=9)
        self.t_studies.setVisible(bool(self.studies))
        self.studies_note.setText('' if self.studies else
                                  'No study holds a current result for both variants yet: a study\'s result is kept '
                                  'per variant once it has run with that variant active (Studies ▸ Run all).')
