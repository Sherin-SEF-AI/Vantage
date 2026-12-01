"""Analysis ▸ Compute and links: the compute platform of each unit, and what plugs into it (core.platforms).

Left: the units, each with its platform (any platform of platforms.available(project): the library and the project's
own), a unit added or removed; every change is one undo step through the store, on the compute record, the
variants (cameras keep their physical ports: a camera on a port the new platform does not have loses it, and the page
says which) and the Power and Recording settings that followed the outgoing platform's figures. Below: "Try" a
platform on a unit without changing the project (platforms.with_platforms), with its figures beside the current ones
and one click to use it. Centre: per unit and deserializer the cameras, the busiest link's load, the CSI-2 load and
the free ports; per unit Ethernet, the storage write load and the power; the findings. Right: the platform of the
unit picked, every figure with its basis (datasheet with its source, or assumed with why).

Cheap (no geometry): worked out on the spot after every edit while the page shows (ui.pagebase.SyncPage)."""
from __future__ import annotations

from PyQt6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from ...core import platforms as PL
from ..pagebase import Section as S, SyncPage, study
from ..widgets import ROW_H, Note, ScrubSpinBox, Section, button, label
from .common18 import Findings, basis_word, fill, fit_rows, table

DESER_COLS = (('Unit · deserializer', 'The compute unit and its deserializer (letter)'),
              ('Ports', 'Its camera ports in the project\'s numbering'),
              ('Cameras', 'The cameras on its ports'),
              ('Busiest link', 'The busiest camera\'s link load: its Gbit/s against the link rate'),
              ('CSI-2', 'All its cameras together against its CSI-2 output (lanes × lane rate)'),
              ('Free', 'Ports without a camera'))
UNIT_COLS = (('Unit', ''), ('Platform', ''), ('Cameras', 'Cameras on its ports / its camera ports'),
             ('Ethernet', 'Its lidars and radars against its Ethernet ports'),
             ('Storage', 'What it records (with the container overhead and the write headroom) against its disks'),
             ('Power', 'Its platform\'s top power mode: what the power budget counts'))
# the source of a figure is long text: it shows under the table for the picked row (and in each row's tooltip), not
# in a column the panel's width would cut to a few letters
FIG_COLS = (('Figure', ''), ('Value', ''), ('Basis', 'datasheet: the maker\'s figure, with its source; assumed: a '
                                                     'typical value to replace with yours; project: your own'))
# the sections a platform change touches: the compute record, every variant's cameras' ports, and the Power and
# Recording settings that held the outgoing platform's figures
PLATFORM_KEYS = (S.ECU, S.VARIANTS, study('power'), study('recording'))


def _pct(v):
    if v is None:
        return '—'
    return '∞' if v == float('inf') else f'{v * 100:.0f} %'


class ComputePage(SyncPage):
    title = 'Compute and links'
    subtitle = 'platforms, ports, links'
    blurb = ('What the cameras, lidars and radars plug into: choose each compute unit\'s platform, and see every '
             'deserializer\'s cameras, link and CSI-2 load, the free ports, Ethernet, the disks and the power. Each '
             'figure says whether it is the maker\'s or assumed.')
    depends = None                  # the compute record, every device and its model, the recording settings
    study_id = 'compute_links'
    export_tip = 'JSON (every unit, deserializer, figure and its source) and CSV'
    export_caption = 'Export compute and links into'
    exported_text = 'Exported compute and links to {folder}'
    split_sizes = (330, 600, 440)
    side_min_width = 300

    def init_state(self):
        self.unit_rows = []                  # [(combo, remove button)] per unit
        self.unit_shown = 1                  # the unit whose platform figures show
        self.trial = None                    # the what-if: (unit, platform id, result) or None
        self._sources = []                   # the shown figures' sources, row by row

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        s = Section('Compute units')
        s.add(Note('A unit\'s camera ports follow the ones before it: with 8 ports on the first unit, the second '
                   'unit\'s start at 9. A camera keeps its physical port when a platform changes.', muted=True,
                   small=True))
        self.units_box = QWidget()
        self.units_grid = QGridLayout(self.units_box)
        self.units_grid.setContentsMargins(0, 2, 0, 2)
        self.units_grid.setHorizontalSpacing(4)
        self.units_grid.setVerticalSpacing(2)
        s.add(self.units_box)
        row = QHBoxLayout()
        # labelled, so it does not read as a second platform picker for the units above
        row.addWidget(label('New unit', small=True))
        self.c_add = QComboBox()
        self.c_add.setToolTip('The platform of the unit to add')
        self.b_add = button('Add unit', 'ghost', 'plus', 'Add a compute unit after the others (one undo step)')
        self.b_add.clicked.connect(lambda: self.add_unit(self.c_add.currentData()))
        row.addWidget(self.c_add, 1)
        row.addWidget(self.b_add)
        s.blay.addLayout(row)
        self.limit = Note('', small=True)
        s.add(self.limit)
        lay.addWidget(s)
        s = Section('Try a platform')
        s.add(Note('See a platform on a unit without changing the project.', muted=True, small=True))
        self.c_try_unit = QComboBox()
        self.c_try_unit.currentIndexChanged.connect(self._trial_changed)
        s.row('On', self.c_try_unit)
        self.c_try = QComboBox()
        self.c_try.currentIndexChanged.connect(self._trial_changed)
        s.row('Try', self.c_try)
        self.trial_note = Note('', small=True)
        s.add(self.trial_note)
        self.b_use = button('Use it', 'primary', None, 'Give the unit this platform (one undo step)')
        self.b_use.clicked.connect(lambda: self.use_trial())
        s.add(self.b_use)
        lay.addWidget(s)
        s = Section('Findings from')
        self.f_warn = ScrubSpinBox('', 'plain', 0, '%', step=5.0, width=90)
        self.f_warn.setToolTip('A link, CSI-2 output, Ethernet port or disk busier than this share is flagged')
        self.f_warn.committed.connect(lambda v: self.set_option('warn', v / 100.0))
        s.row('Load above', self.f_warn)
        lay.addWidget(s)

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(440)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        cl.addWidget(label('Deserializers', bold=True))
        self.t_desers = table(DESER_COLS, stretch=2)
        cl.addWidget(self.t_desers)
        cl.addWidget(label('Units', bold=True))
        # every column fits its text (no stretch column for the others to squeeze to a sliver); too wide a table
        # scrolls sideways
        self.t_units = table(UNIT_COLS, stretch=-1)
        self.t_units.horizontalHeader().setStretchLastSection(True)
        cl.addWidget(self.t_units)
        cl.addWidget(label('Findings', bold=True))
        self.findings = Findings('Nothing to report.')
        cl.addWidget(self.findings)
        cl.addStretch(1)
        return w

    def _right(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(360)
        rl = QVBoxLayout(w)
        rl.setContentsMargins(8, 6, 8, 6)
        top = QHBoxLayout()
        top.addWidget(label('Figures of', bold=True))
        self.c_unit = QComboBox()
        self.c_unit.setToolTip('The unit whose platform figures show')
        self.c_unit.currentIndexChanged.connect(self._unit_picked)
        top.addWidget(self.c_unit, 1)
        rl.addLayout(top)
        self.plat_note = Note('', small=True)
        rl.addWidget(self.plat_note)
        # the figure's name takes the room; a long value (a GPU's description) is cut at 140 px, whole in its tooltip
        self.t_figs = table(FIG_COLS, stretch=0, select=True, widths={1: 140})
        self.t_figs.itemSelectionChanged.connect(self._show_source)
        rl.addWidget(self.t_figs)
        self.source = Note('', small=True)
        rl.addWidget(self.source)
        self.assumed = Note(PL.ASSUMPTIONS, muted=True, small=True)
        rl.addWidget(self.assumed)
        rl.addStretch(1)
        return w

    # ------------------------------------------------------------------ the units: each change one undo step
    def _platform_edit(self, fn, text) -> list:
        """fn(project) -> the tags of the cameras that lost their port, as one undo step on the compute record, the
        variants and the two budgets' settings; a message names the cameras that lost their port."""
        box = {}

        def run(p):
            box['lost'] = fn(p) or []
        self.ctx.store.edit(list(PLATFORM_KEYS), run, text)
        lost = box.get('lost', [])
        if lost:
            self.ctx.msg(f'{", ".join(lost)} lost {"its" if len(lost) == 1 else "their"} port: the platform has '
                         f'fewer camera ports. Assign them again (Inspector ▸ Camera ▸ Port).', 8000)
        self.trial = None
        return lost

    def set_platform(self, unit, platform_id) -> bool:
        """Give a unit (1-based) a platform: one undo step. False when it has it already or the id is unknown."""
        p = self.ctx.store.project
        lay = PL.layout(p)
        if self._syncing or not 1 <= unit <= len(lay.units) or PL.find(p, platform_id) is None:
            return False
        if lay.units[unit - 1].platform.id == platform_id and not lay.units[unit - 1].unknown:
            return False
        name = PL.find(p, platform_id).name
        self._platform_edit(lambda q: PL.set_platform(q, platform_id, unit),
                            f'Compute · {lay.units[unit - 1].name} → {name}')
        return True

    def add_unit(self, platform_id=None) -> bool:
        p = self.ctx.store.project
        if len(PL.layout(p).units) >= PL.MAX_UNITS:
            self.ctx.msg(f'A project holds up to {PL.MAX_UNITS} compute units', 4000)
            return False
        pid = platform_id or PL.DEFAULT_ID
        if PL.find(p, pid) is None:
            return False

        def fn(q):
            PL.add_unit(q, pid)
            return []
        self._platform_edit(fn, f'Compute · unit added ({PL.find(p, pid).name})')
        return True

    def remove_unit(self, unit) -> bool:
        p = self.ctx.store.project
        lay = PL.layout(p)
        if not 2 <= unit <= len(lay.units):
            return False
        self._platform_edit(lambda q: PL.remove_unit(q, unit), f'Compute · {lay.units[unit - 1].name} removed')
        if self.unit_shown >= unit:
            self.unit_shown = max(1, self.unit_shown - 1)
        return True

    # ------------------------------------------------------------------ the what-if
    def _trial_changed(self, *_):
        if self._syncing:
            return
        self.try_platform(self.c_try_unit.currentData() or 1, self.c_try.currentData() or '')

    def try_platform(self, unit, platform_id):
        """The study for the project with this platform on that unit, the project unchanged (None: nothing tried)."""
        p = self.ctx.store.project
        lay = PL.layout(p)
        if not platform_id or not 1 <= unit <= len(lay.units) or PL.find(p, platform_id) is None:
            self.trial = None
        else:
            ids = [u.platform.id for u in lay.units]
            ids[unit - 1] = platform_id
            q = PL.with_platforms(p, ids)
            self.trial = (unit, platform_id, PL.run(q))
        self._show_trial()
        return self.trial[2] if self.trial else None

    def use_trial(self) -> bool:
        if self.trial is None:
            return False
        unit, pid, _ = self.trial
        return self.set_platform(unit, pid)

    def _show_trial(self):
        res, t = self.result, self.trial
        self.b_use.setVisible(t is not None)
        if t is None or res is None:
            self.trial_note.setText('')
            return
        unit, pid, tr = t
        p = self.ctx.store.project
        if PL.layout(p).units[unit - 1].platform.id == pid:
            self.trial_note.setText('That is the unit\'s platform now.')
            self.b_use.setVisible(False)
            return

        def worst(r):
            loads = [(b['csi_load'] or 0.0) for u in r.units for b in u['deserializers']]
            links = [(b['link_load'] or 0.0) for u in r.units for b in u['deserializers']]
            bad = sum(1 for f in r.findings if f['severity'] in ('critical', 'serious'))
            return max(loads, default=0.0), max(links, default=0.0), bad
        a, b = worst(res), worst(tr)
        lost = [c for c in tr.totals['unassigned'] if c not in res.totals['unassigned']]
        self.trial_note.setText(
            f'{PL.find(p, pid).name} on unit {unit}: up to {tr.totals["max_cameras"]} cameras (now '
            f'{res.totals["max_cameras"]}), busiest CSI-2 {_pct(b[0])} (now {_pct(a[0])}), busiest link '
            f'{_pct(b[1])} (now {_pct(a[1])}), {b[2]} serious finding{"s" if b[2] != 1 else ""} (now {a[2]}).'
            + (f' {", ".join(lost)} would lose {"its" if len(lost) == 1 else "their"} port.' if lost else ''))

    # ------------------------------------------------------------------ settings
    def set_option(self, key, value) -> bool:
        if self._syncing:
            return False
        old = PL.settings_of(self.ctx.store.project).to_dict()
        new = PL.ComputeLinksSettings.from_dict(dict(old, **{key: value})).to_dict()
        if new == old:
            self._sync_fields()
            return False
        return self.edit_settings(new, f'Compute and links · findings above {new["warn"] * 100:.0f} %')

    def sync_settings(self):
        self._sync_fields()

    def _sync_fields(self):
        p = self.ctx.store.project
        lay = PL.layout(p)
        plats = PL.available(p)
        was, self._syncing = self._syncing, True
        try:
            self.f_warn.set_value(PL.settings_of(p).warn * 100.0)
            # one row per unit: its name, its platform, Remove (never on the first)
            while self.units_grid.count():
                w = self.units_grid.takeAt(0).widget()
                if w is not None:
                    w.hide()
                    w.deleteLater()
            self.unit_rows = []
            for u in lay.units:
                name = label(f'{u.index}. {u.name}', small=True)
                name.setToolTip(f'Camera ports {u.ports_text}' + (f' · {u.location}' if u.location else ''))
                combo = QComboBox()
                for pl in plats:
                    combo.addItem(pl.name, pl.id)
                if u.unknown:
                    combo.addItem(f'{u.unknown} (not defined)', u.unknown)
                combo.setCurrentIndex(max(combo.findData(u.unknown or u.platform.id), 0))
                combo.setToolTip('This unit\'s platform (one undo step)')
                combo.currentIndexChanged.connect(lambda _i, k=u.index, c=combo: self.set_platform(k, c.currentData()))
                rm = button('', 'ghost', 'trash', 'Remove this unit (one undo step); its cameras lose their port')
                rm.setFixedWidth(ROW_H)
                rm.setVisible(u.index > 1)
                rm.clicked.connect(lambda _=False, k=u.index: self.remove_unit(k))
                r = u.index - 1
                self.units_grid.addWidget(name, 2 * r, 0, 1, 2)
                self.units_grid.addWidget(combo, 2 * r + 1, 0)
                self.units_grid.addWidget(rm, 2 * r + 1, 1)
                self.unit_rows.append((combo, rm))
            self.units_grid.setColumnStretch(0, 1)
            for c in (self.c_add, self.c_try):
                keep = c.currentData()
                c.clear()
                if c is self.c_try:
                    c.addItem('—', '')
                for pl in plats:
                    c.addItem(pl.name, pl.id)
                c.setCurrentIndex(max(c.findData(keep), 0))
            self.b_add.setEnabled(len(lay.units) < PL.MAX_UNITS)
            for c in (self.c_try_unit, self.c_unit):
                keep = c.currentData()
                c.clear()
                for u in lay.units:
                    c.addItem(f'{u.index}. {u.name}', u.index)
                c.setCurrentIndex(max(c.findData(keep), 0))
            self.unit_shown = min(self.unit_shown, len(lay.units))
            self.c_unit.setCurrentIndex(self.unit_shown - 1)
            self.limit.setText(PL.limit_text(p))
        finally:
            self._syncing = was

    def _unit_picked(self, *_):
        if self._syncing:
            return
        self.unit_shown = self.c_unit.currentData() or 1
        self._show_figures()

    # ------------------------------------------------------------------ the study
    def key(self):
        return PL.cache_key(self.ctx.store.project)

    def compute(self, project, engine, progress, cancel):
        return PL.run(project)

    def describe(self, res):
        t = res.totals
        bad = sum(1 for f in res.findings if f['severity'] in ('critical', 'serious'))
        return (f'{res.variant}: {t["cameras"]} cameras on {t["ports"]} ports of {t["units"]} '
                f'unit{"s" if t["units"] != 1 else ""}, {t["free_ports"]} free'
                + (f' · {bad} serious finding{"s" if bad != 1 else ""}' if bad else ''))

    def on_current(self, res):
        if self.trial is not None:                   # the what-if against the design as it is now
            self.try_platform(self.trial[0], self.trial[1])

    def on_project_replaced(self):
        self.trial, self.unit_shown = None, 1

    def show_result(self, res):
        if res is None:
            self.head.setText('')
            for t in (self.t_desers, self.t_units, self.t_figs):
                fill(t, [])
            self.findings.set([], none_text='')
            self._show_trial()
            return
        self.head.setText(self.describe(res) + '.')
        rows, tips = [], {}
        many = len(res.units) > 1
        for u in res.units:
            for b in u['deserializers']:
                tags = ' '.join(c['tag'] for c in b['cameras']) or '—'
                i = len(rows)
                rows.append([f'{u["name"]} · {b["letter"]}' if many else b['letter'], b['ports'], tags,
                             '—' if b['link_load'] is None else f'{b["worst_gbps"]:.2f} of {b["link_gbps"]:g} Gbit/s'
                             f' · {_pct(b["link_load"])}',
                             '—' if b['csi_load'] is None else f'{b["used_gbps"]:.2f} of {b["csi_gbps"]:g} Gbit/s · '
                             f'{_pct(b["csi_load"])}', str(len(b['free']))])
                tips[(i, 0)] = f'{b["chip"] or "deserializer"} · {b["link"]} · {b["csi_lanes"]} CSI-2 lanes'
                tips[(i, 5)] = ', '.join(str(x) for x in b['free']) or 'none'
        fill(self.t_desers, rows, right=(3, 4, 5), tips=tips)
        fit_rows(self.t_desers, 16)
        rows = []
        for u in res.units:
            e, s, pw = u['ethernet'], u['storage'], u['power']
            eth = ('—' if not e['sensors'] else f'{e["load_mbps"]:,.0f} Mbit/s · {_pct(e["load"])}'
                   + (' (switch)' if e['shared'] else ''))
            sto = '—' if s['load'] is None else f'{s["needed_mb_s"]:,.0f} MB/s · {_pct(s["load"])}'
            plat = PL.find(self.ctx.store.project, u['platform_id'])
            rows.append([u['name'], plat.short if plat is not None else u['platform'],
                         f'{u["cameras"]} / {u["ports"]}', eth, sto,
                         f'{pw["max_w"]:g} W' if pw['max_w'] else '—'])
        tips = {}
        for i, u in enumerate(res.units):
            tips[(i, 1)] = u['platform']
            s = u['storage']
            if s['load'] is not None:
                tips[(i, 4)] = f'{s["needed_mb_s"]:,.0f} of {s["write_mb_s"]:,.0f} MB/s the disks can write'
        fill(self.t_units, rows, right=(2, 3, 4, 5), tips=tips)
        fit_rows(self.t_units, 8)
        self.findings.set([f for f in res.findings if f['severity'] != 'good']
                          + [{'severity': '', 'message': f['message']} for f in res.findings
                             if f['severity'] == 'good'])
        self._show_figures()
        self._show_trial()

    def _show_figures(self):
        p = self.ctx.store.project
        lay = PL.layout(p)
        if not 1 <= self.unit_shown <= len(lay.units):
            fill(self.t_figs, [])
            self._sources = []
            self._show_source()
            return
        u = lay.units[self.unit_shown - 1]
        pl = u.platform
        self.plat_note.setText(f'{pl.name}' + (f' ({pl.vendor})' if pl.vendor else '')
                               + (' · from the library' if pl.builtin else ' · the project\'s own')
                               + (f'. {pl.note}' if pl.note else '')
                               + (f' The record names "{u.unknown}", which nobody defines: this platform is assumed.'
                                  if u.unknown else ''))
        figs = PL.figures(pl)
        rows, tips = [], {}
        self._sources = [f['source'] or '' for f in figs]
        for i, f in enumerate(figs):
            rows.append([f['label'], f'{f["value"]} {f["unit"]}'.strip(), basis_word(f['basis'])])
            value = f'{f["value"]} {f["unit"]}'.strip()
            tips[(i, 0)] = f'{f["label"]}: {f["source"] or "no source given"}'
            tips[(i, 1)] = value
            tips[(i, 2)] = f['source'] or 'No source given'
        fill(self.t_figs, rows, right=(1,), tips=tips)
        for r in range(self.t_figs.rowCount()):
            it = self.t_figs.item(r, 2)
            if it.text() == 'assumed':
                font = it.font()
                font.setBold(True)
                it.setFont(font)
        fit_rows(self.t_figs, 14)
        self._show_source()

    def _show_source(self):
        """The picked figure's source (or why it is assumed) under the table; with none picked, a hint."""
        rows = self.t_figs.selectionModel().selectedRows() if self.t_figs.selectionModel() else []
        srcs = getattr(self, '_sources', [])
        if rows and rows[0].row() < len(srcs):
            r = rows[0].row()
            self.source.setText(f'{self.t_figs.item(r, 0).text()}: {srcs[r] or "no source given"}')
        else:
            self.source.setText('Pick a figure to see its source, or why it is assumed.' if srcs else '')

    def figure_rows(self) -> list:
        t = self.t_figs
        return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(PL.export(res, self.ctx.store.project, folder), self.ctx.store.project, folder)
