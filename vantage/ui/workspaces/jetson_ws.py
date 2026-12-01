"""Calibrate ▸ Jetson check: why the Jetson's cameras are not there, from a read-only report (core.jetson_check).

Left: Save script… (the read-only bash script the user runs on the Jetson), Load report… / Load folder… (the
report.json it writes, its text copy, its folder, or a folder of notes and log excerpts), Copy fix (the picked
verdict's or port issue's fix, with its commands) and Apply to plan (the picked port issue's edit, one undo step).
Centre: the verdicts (pass / problem / unknown), worst first; under them the picked one's evidence lines and fix.
Right: the cameras the driver saw on the project's ports against the planned lenses, per deserializer, and the
issues with their proposed edits.

Vantage never connects to the Jetson and runs nothing there: a fix is text for the user. The result is worked out on
the spot (ui.pagebase.SyncPage): the report is read once when it is loaded; the port map follows every edit."""
from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QVBoxLayout, QWidget

from ...core import jetson_check as JC
from ...core.cache import digest
from ..pagebase import Section as S, SyncPage
from ..widgets import Note, Section, button, label
from .common18 import fill, fit_rows, table

VERDICT_COLS = (('Verdict', 'pass, problem (blocking: the cameras cannot work until it is fixed) or unknown (the '
                            'report does not say)'),
                ('Check', ''), ('What the report says', ''))
PORT_COLS = (('Port', 'The camera port in the project\'s numbering'),
             ('Deser.', 'The deserializer (letter) the port is on'),
             ('Address', 'The camera\'s bus and address in the kernel log (bus-00aa)'),
             ('Found', 'The lens the driver found: from its lens id, else its ISP boot data version'),
             ('Planned', 'The camera of the plan on this port, with its lens'),
             ('Status', ''))
ISSUE_COLS = (('', ''), ('Issue', ''))
WORD = {'pass': 'pass', 'problem': 'problem', 'unknown': 'unknown'}
KIND_TEXT = {'json': 'the script\'s JSON', 'text': 'the script\'s text copy', 'folder': 'the script\'s folder',
             'notes': 'notes, read as best it can'}


class JetsonPage(SyncPage):
    title = 'Jetson check'
    subtitle = 'driver, boot, cameras'
    blurb = ('Why the Jetson\'s cameras are not there. Save the script, run it on the Jetson (it only reads), load '
             'the report it writes: each check gets a verdict, its evidence and a fix for you to run. Vantage never '
             'connects to the Jetson.')
    depends = {S.VARIANT, S.ECU, S.LIBRARY}
    export_tip = 'JSON (every finding, its evidence, the port map) and the verdicts as text'
    export_caption = 'Export the Jetson check into'
    exported_text = 'Exported the Jetson check to {folder}'
    split_sizes = (300, 560, 480)
    side_min_width = 280

    def init_state(self):
        self.check = None                    # the loaded report's findings (core.jetson_check.JetsonCheck)
        self.report_path = ''
        self._digest = ''
        self._pick = ('', -1)                # the row last picked: ('verdict' | 'issue', row)

    # ------------------------------------------------------------------ layout
    def build_side(self, lay):
        s = Section('On the Jetson')
        s.add(Note('Save the script, copy it to the Jetson and run it as your normal user: "bash '
                   f'{JC.SCRIPT_NAME}". It only reads: no module is loaded, nothing is sent on the camera bus, no '
                   'stream starts, no boot entry or package changes, no network. It writes report.json and '
                   'report.txt into a new folder beside it.', muted=True, small=True))
        self.b_script = button('Save script…', 'primary', 'export', 'Save the read-only check script to copy to '
                                                                     'the Jetson')
        self.b_script.clicked.connect(lambda: self.save_script())
        s.add(self.b_script)
        lay.addWidget(s)
        s = Section('Report')
        row = QHBoxLayout()
        self.b_load = button('Load report…', None, 'import', 'Open report.json or report.txt (or a notes file)')
        self.b_load.clicked.connect(lambda: self.load_report())
        self.b_load_dir = button('Folder…', 'ghost', 'folder', 'Open the script\'s output folder, or a folder of '
                                                              'notes and log excerpts')
        self.b_load_dir.clicked.connect(lambda: self.load_report(folder=True))
        row.addWidget(self.b_load)
        row.addWidget(self.b_load_dir)
        s.blay.addLayout(row)
        self.report_note = Note('No report loaded.', muted=True, small=True)
        s.add(self.report_note)
        lay.addWidget(s)
        s = Section('Fix')
        s.add(Note('Pick a verdict or a port issue. Copy fix puts its fix and commands on the clipboard; run them on '
                   'the Jetson yourself. Apply to plan makes a port issue\'s edit in the project (one undo step).',
                   muted=True, small=True))
        row = QHBoxLayout()
        self.b_copy = button('Copy fix', None, 'copy', 'Copy the picked fix and its commands')
        self.b_copy.clicked.connect(lambda: self.copy_fix())
        self.b_apply = button('Apply to plan', 'ghost', 'check', 'Make the picked port issue\'s edit in the plan '
                                                                 '(one undo step)')
        self.b_apply.clicked.connect(lambda: self.apply_issue())
        row.addWidget(self.b_copy)
        row.addWidget(self.b_apply)
        s.blay.addLayout(row)
        lay.addWidget(s)

    def build_main(self):
        return [self._centre(), self._right()]

    def _centre(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(420)
        cl = QVBoxLayout(w)
        cl.setContentsMargins(8, 6, 8, 6)
        self.head = Note('', ink2=True)
        cl.addWidget(self.head)
        cl.addWidget(label('Verdicts', bold=True))
        self.t_verdicts = table(VERDICT_COLS, stretch=2, select=True)
        self.t_verdicts.itemSelectionChanged.connect(self._verdict_picked)
        cl.addWidget(self.t_verdicts)
        self.evidence = Note('', small=True)
        self.evidence.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cl.addWidget(self.evidence)
        self.fix = Note('', small=True)
        cl.addWidget(self.fix)
        cl.addStretch(1)
        return w

    def _right(self):
        w = QWidget()
        w.setObjectName('panel')
        w.setMinimumWidth(380)
        rl = QVBoxLayout(w)
        rl.setContentsMargins(8, 6, 8, 6)
        rl.addWidget(label('Ports against the plan', bold=True))
        self.map_note = Note('', small=True)
        rl.addWidget(self.map_note)
        self.t_ports = table(PORT_COLS, stretch=4)
        rl.addWidget(self.t_ports)
        rl.addWidget(label('Issues', bold=True))
        self.t_issues = table(ISSUE_COLS, stretch=1, select=True)
        self.t_issues.itemSelectionChanged.connect(self._issue_picked)
        rl.addWidget(self.t_issues)
        self.issue_fix = Note('', small=True)
        rl.addWidget(self.issue_fix)
        self.assumed = Note(JC.MAP_ASSUMPTION, muted=True, small=True)
        rl.addWidget(self.assumed)
        rl.addStretch(1)
        return w

    # ------------------------------------------------------------------ actions
    def save_script(self, path=None) -> str:
        """Write the script to path (a folder gets vantage-jetson-check.sh); without one, ask where. '' when not."""
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, 'Save the Jetson check script', JC.SCRIPT_NAME,
                                                  'Shell script (*.sh)')
            if not path:
                return ''
        try:
            out = JC.write_script(path)
        except OSError as e:
            self.ctx.msg(f'Could not write the script: {e.strerror or e}', 6000)
            return ''
        self.ctx.msg(f'Saved {os.path.basename(out)}: run it on the Jetson with bash, then load its report.json',
                     8000)
        return out

    def load_report(self, path=None, folder=False) -> bool:
        """Read a report (a file or a folder); without a path, ask for one. False when nothing was read."""
        if path is None:
            if folder:
                path = QFileDialog.getExistingDirectory(self, 'Open the Jetson check folder')
            else:
                path, _ = QFileDialog.getOpenFileName(self, 'Open the Jetson check report', '',
                                                      'Jetson check report (*.json *.txt *.md *.log);;All files (*)')
            if not path:
                return False
        try:
            res = JC.check(path)
        except (OSError, ValueError) as e:
            self.ctx.msg(f'Could not read the report: {getattr(e, "strerror", None) or e}', 8000)
            return False
        self.check, self.report_path = res, str(path)
        self._digest = digest([res.findings, res.cameras, res.kernel])
        self._pick = ('', -1)
        self.run()
        return True

    def _picked(self):
        """The picked verdict (a finding dict) or port issue (an issue dict), and which it is."""
        kind, row = self._pick
        res = self.result
        if res is None or row < 0:
            return None, ''
        items = res['check'].findings if kind == 'verdict' else res['map']['issues'] if kind == 'issue' else []
        return (items[row], kind) if row < len(items) else (None, '')

    def fix_text(self) -> str:
        item, kind = self._picked()
        if item is None:
            return ''
        if kind == 'verdict':
            lines = [f'{item["title"]}: {item["message"]}']
            if item['fix']:
                lines.append(f'Fix: {item["fix"]}')
            lines += [f'  {c}' for c in item['commands']]
            return '\n'.join(lines)
        return f'{item["message"]}\nFix: {item["fix"]}'

    def copy_fix(self) -> str:
        t = self.fix_text()
        if t:
            QApplication.clipboard().setText(t)
            self.ctx.msg('Copied the fix: run it on the Jetson yourself', 4000)
        return t

    def apply_issue(self) -> bool:
        """Make the picked port issue's edit in the plan: one undo step. False when there is none to make."""
        item, kind = self._picked()
        if kind != 'issue' or item is None or not item.get('edit'):
            return False
        edit = item['edit']
        box = {}

        def fn(p):
            box['lines'] = JC.apply_edit(p, edit)
        try:
            self.ctx.store.edit([S.VARIANT], fn, 'Jetson check · ' + ', '.join(e['camera'] for e in edit))
        except ValueError as e:
            self.ctx.msg(f'Could not apply it: {e}', 6000)
            return False
        self.ctx.msg('Applied: ' + '; '.join(box.get('lines', [])) + ' (Edit ▸ Undo takes it back)', 6000)
        self._pick = ('', -1)
        return True

    def _verdict_picked(self):
        rows = self.t_verdicts.selectionModel().selectedRows()
        if rows:
            self._pick = ('verdict', rows[0].row())
            self.t_issues.clearSelection()
        self._show_pick()

    def _issue_picked(self):
        rows = self.t_issues.selectionModel().selectedRows()
        if rows:
            self._pick = ('issue', rows[0].row())
            self.t_verdicts.clearSelection()
        self._show_pick()

    def _show_pick(self):
        item, kind = self._picked()
        self.b_copy.setEnabled(item is not None and bool(item.get('fix')))
        self.b_apply.setEnabled(kind == 'issue' and item is not None and bool(item.get('edit')))
        if kind == 'verdict':
            self.evidence.setText('Evidence:\n' + '\n'.join(item['evidence']) if item['evidence'] else
                                  'No evidence line.')
            self.fix.setText(('Fix: ' + item['fix'] + ''.join(f'\n    {c}' for c in item['commands']))
                             if item['fix'] else '')
        elif kind == 'issue':
            self.issue_fix.setText('Fix: ' + item['fix'] + (' Apply to plan makes the edit.' if item['edit'] else ''))
        if kind != 'verdict':
            self.evidence.setText('Pick a verdict to see its evidence and fix.' if self.result is not None else '')
            self.fix.setText('')
        if kind != 'issue':
            self.issue_fix.setText('')

    # ------------------------------------------------------------------ the check
    def key(self):
        return (self._digest, self.ctx.store.design_key(self.depends))

    def compute(self, project, engine, progress, cancel):
        if self.check is None:
            return None
        return {'check': self.check, 'map': JC.port_map(project, self.check)}

    def describe(self, res):
        if res is None:
            return 'Save the script, run it on the Jetson, load its report.'
        c = res['check']
        n = len(c.blocking)
        bad = sum(1 for i in res['map']['issues'] if i['severity'] == 'warning')
        return (f'Kernel {c.kernel or "unknown"}: '
                + (f'{n} blocking problem{"s" if n != 1 else ""}' if n else 'nothing blocks the cameras')
                + f' · {len(c.cameras)} camera{"s" if len(c.cameras) != 1 else ""} seen'
                + (f' · {bad} port issue{"s" if bad != 1 else ""}' if bad else ''))

    def on_project_replaced(self):
        self._pick = ('', -1)

    def show_result(self, res):
        if res is None:
            self.head.setText('No report loaded yet.' if self.check is None else '')
            for t in (self.t_verdicts, self.t_ports, self.t_issues):
                fill(t, [])
            self.map_note.setText('')
            self.report_note.setText('No report loaded.')
            self._show_pick()
            return
        c, pm = res['check'], res['map']
        rep = c.facts.get('report', {})
        kind = KIND_TEXT.get(rep.get('kind'), rep.get('kind'))
        self.report_note.setText(f'{rep.get("name") or "report"} ({kind})'
                                 + (' · ' + '; '.join(rep.get('notes') or []) if rep.get('notes') else ''))
        self.head.setText(self.describe(res) + '.')
        rows, tips = [], {}
        for i, f in enumerate(c.findings):
            word = WORD[f['verdict']] + (' · blocking' if f['blocking'] else '')
            rows.append([word, f['title'], f['message']])
            tips[(i, 2)] = f['message']
        fill(self.t_verdicts, rows, tips=tips)
        for i, f in enumerate(c.findings):                 # a blocking problem in bold, a pass muted
            it = self.t_verdicts.item(i, 0)
            if f['blocking']:
                font = it.font()
                font.setBold(True)
                it.setFont(font)
        fit_rows(self.t_verdicts, 14)
        rows = []
        for r in pm['rows']:
            found = {'wide': 'wide (H05R2)', 'narrow': 'narrow (H03R2)', '': 'unknown'}.get(r['found'], '—') \
                if r['found'] is not None else '—'
            rows.append([r['port'] or '?', r['deserializer'] or '—', r['client'] or '—', found,
                         f'{r["planned"]} · {r["planned_lens"]}' if r['planned'] else '—', r['status']])
        fill(self.t_ports, rows, right=(0,))
        fit_rows(self.t_ports, 16)
        seen = pm['cameras_seen']
        if seen:
            per = '; '.join(f'{d["deserializer"]}: found {d["found"]["wide"]} wide and {d["found"]["narrow"]} narrow, '
                            f'planned {d["planned"]["wide"]} and {d["planned"]["narrow"]}' for d in pm['deserializers'])
            self.map_note.setText(f'{pm["variant"]}: {seen} camera{"s" if seen != 1 else ""} seen by the driver. '
                                  f'{per}.')
        else:
            self.map_note.setText(f'{pm["variant"]}: the kernel log names no camera, so no port can be checked.')
        fill(self.t_issues, [[i['severity'], i['message']] for i in pm['issues']],
             tips={(k, 1): i['message'] + '\nFix: ' + i['fix'] for k, i in enumerate(pm['issues'])})
        fit_rows(self.t_issues, 8)
        kind, row = self._pick
        if kind == 'verdict' and 0 <= row < self.t_verdicts.rowCount():
            self.t_verdicts.selectRow(row)
        elif kind == 'issue' and 0 <= row < self.t_issues.rowCount():
            self.t_issues.selectRow(row)
        else:
            self._pick = ('', -1)
        self._show_pick()

    def verdict_rows(self) -> list:
        t = self.t_verdicts
        return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]

    def port_rows(self) -> list:
        t = self.t_ports
        return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]

    def write_export(self, res, folder):
        from ...core import provenance as PV
        return PV.stamp_paths(JC.export(res['check'], self.ctx.store.project, folder), self.ctx.store.project,
                              folder)
