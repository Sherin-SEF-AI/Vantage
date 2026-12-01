"""The Assistant's dialogs (split out of assistant.py in round 18; assistant.py re-exports every name).

SentDialog (what was sent to the provider), PlansDialog (the project's Copilot plans and their runs),
ChatHistoryDialog (kept conversations), DesignLogDialog (the design log) and edit_brief (the project brief). Each
opens from the panel's menu and works on the controller; they are separate because none takes part in a turn.
"""
from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLineEdit,
                             QPlainTextEdit, QTextBrowser, QVBoxLayout)

from ..assistant import copilot as CP
from ..assistant import memory as M
from ..assistant import providers as PR
from .theme import THEME, mono
from .widgets import button, label
from .assistant_widgets import _qss_frame

if TYPE_CHECKING:                       # names in annotations only: the controller imports this module's parts
    from .assistant_controller import AssistantController


class SentDialog(QDialog):
    """What was sent: the last request's payload, masked, as it left the app."""

    def __init__(self, ctl: AssistantController, parent=None):
        super().__init__(parent)
        self.setWindowTitle('What was sent')
        self.resize(720, 560)
        v = QVBoxLayout(self)
        text = ctl.last_sent()
        who = PR.LABEL[ctl.session.provider] if ctl.session is not None else PR.LABEL[ctl.provider]
        v.addWidget(label(f'The last request to {who}, as sent (machine folders shown as ~; the API key goes in a '
                          'header and is never part of it).' if text else 'Nothing has been sent in this '
                                                                           'conversation yet.', ink2=True, wrap=True))
        self.text = QPlainTextEdit(text)
        self.text.setReadOnly(True)
        self.text.setFont(mono(10))
        v.addWidget(self.text, 1)
        b = QHBoxLayout()
        b.addStretch(1)
        c = button('Copy', 'ghost', 'copy')
        c.clicked.connect(lambda: QApplication.clipboard().setText(self.text.toPlainText()))
        ok = button('Close', 'primary')
        ok.clicked.connect(self.accept)
        b.addWidget(c)
        b.addWidget(ok)
        v.addLayout(b)


class PlansDialog(QDialog):
    """The project's approved plans: each with its status and runs; Run again re-runs one from its stored settings
    (the model is not asked)."""

    def __init__(self, ctl: AssistantController, parent=None):
        super().__init__(parent)
        from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget
        self.ctl = ctl
        self.setWindowTitle('Copilot plans')
        self.resize(760, 420)
        v = QVBoxLayout(self)
        v.addWidget(label('Plans approved in this project, newest first. Run again uses the settings stored with the '
                          'approval; the model is not asked.', ink2=True, wrap=True))
        self.t = QTableWidget(0, 5)
        self.t.setHorizontalHeaderLabels(['Plan', 'Title', 'Steps', 'Status', 'Approved'])
        self.t.verticalHeader().hide()
        self.t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        # (the status says whether the plan was approved elsewhere: never cut short)
        self.t.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        v.addWidget(self.t, 1)
        self.info = label('', small=True, wrap=True)
        v.addWidget(self.info)
        b = QHBoxLayout()
        b.addStretch(1)
        self.b_here = button('Approve here', None, None, 'Approve the plan on this computer, for this project file '
                                                         '(it was approved elsewhere); nothing runs yet')
        self.b_here.clicked.connect(self.approve_here)
        self.b_run = button('Run again', 'primary', None, 'Run this plan again from its stored settings')
        self.b_run.clicked.connect(self.run_again)
        close = button('Close', 'ghost')
        close.clicked.connect(self.accept)
        b.addWidget(self.b_here)
        b.addWidget(self.b_run)
        b.addWidget(close)
        v.addLayout(b)
        self.t.itemSelectionChanged.connect(self._selected)
        self.refresh()

    def _selected(self, *_):
        """Approve here shows for a plan approved elsewhere, with what that means in plain words."""
        from .assistant_cards import ELSEWHERE_TEXT
        i = self.t.currentRow()
        r = self.rows[i] if 0 <= i < len(self.rows) else None
        elsewhere = r is not None and CP.approval_state(r, self._project()) == 'elsewhere'
        self.b_here.setVisible(elsewhere)
        if elsewhere:
            self.info.setText(ELSEWHERE_TEXT + ' Approve here, or Run again, which asks first.')
        elif self.info.text().startswith(ELSEWHERE_TEXT[:20]):
            self.info.setText('')

    def approve_here(self) -> str:
        """Approve the selected plan here (after the user confirms), without running it."""
        i = self.t.currentRow()
        if not 0 <= i < len(self.rows):
            return 'nothing chosen'
        r = self.rows[i]
        if CP.approval_state(r, self._project()) != 'elsewhere':
            return 'already approved here'
        if not self.confirm_here(r, run=False):
            self.info.setText('Not approved here.')
            return 'not approved here'
        why = self.ctl.approve_here(r['id'], r['version'])
        self.refresh()
        self.t.selectRow(i)
        self.info.setText(why or f'Plan {r["id"]} v{r["version"]} is approved on this computer, for this project.')
        return why

    def refresh(self):
        from PyQt6.QtWidgets import QTableWidgetItem
        self.rows = self.ctl.records()
        self.t.setRowCount(0)
        for r in self.rows:
            i = self.t.rowCount()
            self.t.insertRow(i)
            # '' | approved elsewhere: approve again here | does not verify (against the open project: an approval
            # names the project file it was given in)
            note = CP.approval_note(r, self._project())
            for c, text in enumerate((f'{r.get("id")} v{r.get("version")}', r.get('title', ''),
                                      ', '.join(CP.KIND_LABEL.get(s['kind'], s['kind']) for s in r.get('steps') or []),
                                      r.get('status', '') + (f' · {note}' if note else ''),
                                      r.get('approved_utc', ''))):
                self.t.setItem(i, c, QTableWidgetItem(str(text)))
        if self.rows:
            self.t.selectRow(0)
        self.b_run.setEnabled(bool(self.rows))
        self._selected()

    def confirm_here(self, r, run=True) -> bool:
        """Ask the user to approve, on this computer, a plan that was approved elsewhere (and run it, with run)."""
        from PyQt6.QtWidgets import QMessageBox
        steps = '\n'.join(f'  {n + 1}. {CP.KIND_LABEL.get(s.get("kind"), s.get("kind"))}: {s.get("label", "")}'
                          for n, s in enumerate(r.get('steps') or []))
        return QMessageBox.question(
            self, 'Approve this plan here?',
            f'Plan {r.get("id")} v{r.get("version")} "{r.get("title", "")}" was approved on another computer, for '
            f'another project file (this one was copied, moved or saved under a new name since), or by an earlier '
            f'Vantage. It runs:\n\n{steps}\n\nApprove it on this computer, for this project'
            + (', and run it?' if run else '?')
        ) == QMessageBox.StandardButton.Yes

    def _project(self):
        """The project the plans belong to (the controller's), or None for a controller that names none."""
        fn = getattr(self.ctl, 'project', None)
        return fn() if callable(fn) else None

    def run_again(self) -> str:
        i = self.t.currentRow()
        if not 0 <= i < len(self.rows):
            return 'nothing chosen'
        r = self.rows[i]
        # an approval is this computer's and this project file's: ask, then sign it here
        if CP.approval_state(r, self._project()) == 'elsewhere':
            if not self.confirm_here(r):
                self.info.setText('Not approved here: nothing was run.')
                return 'not approved here'
            why = self.ctl.approve_here(r['id'], r['version'])
            if why:
                self.info.setText(why)
                return why
            self.refresh()
            self.t.selectRow(i)
        why = self.ctl.run_record(r['id'], r['version'], via='rerun')
        self.info.setText(why or f'Running plan {r["id"]} v{r["version"]} again from its stored settings…')
        return why


class ChatHistoryDialog(QDialog):
    """The assistant's past conversations (assistant/chats.py): this project's or all, newest first, with the
    transcript; Continue starts a new conversation that carries the chosen one as a hand-over summary."""

    def __init__(self, ctl: AssistantController, panel=None):
        super().__init__(panel)
        from PyQt6.QtWidgets import QListWidget, QListWidgetItem, QSplitter  # noqa: F401
        self.ctl, self.panel = ctl, panel
        self.setWindowTitle('Chat history')
        self.resize(900, 560)
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(label('Conversations with the assistant, kept on this computer only. Continue one to carry it '
                            'on in a new conversation (a summary of it goes with your next question).',
                            ink2=True, wrap=True), 1)
        self.every = QCheckBox('All projects')
        self.every.toggled.connect(self.refresh)
        top.addWidget(self.every)
        v.addLayout(top)
        sp = QSplitter(Qt.Orientation.Horizontal)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._show)
        self.list.itemDoubleClicked.connect(lambda *_: self._continue())
        sp.addWidget(self.list)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(False)
        sp.addWidget(self.view)
        sp.setSizes([300, 600])
        v.addWidget(sp, 1)
        self.empty = label('No conversations yet: they are kept here after each answer.', muted=True, small=True)
        v.addWidget(self.empty)
        bar = QHBoxLayout()
        self.b_del = button('Delete', 'ghost')
        self.b_del.clicked.connect(self._delete)
        bar.addWidget(self.b_del)
        bar.addStretch(1)
        self.b_copy = button('Copy', 'ghost')
        self.b_copy.clicked.connect(self._copy)
        bar.addWidget(self.b_copy)
        self.b_cont = button('Continue', 'primary')
        self.b_cont.clicked.connect(self._continue)
        bar.addWidget(self.b_cont)
        close = button('Close', 'ghost')
        close.clicked.connect(self.close)
        bar.addWidget(close)
        v.addLayout(bar)
        self.recs = []
        self.refresh()

    def refresh(self, *_):
        from ..assistant import chats as CH
        p = self.ctl.ctx.store.project
        self.ctl.save_chat()                           # the conversation on screen is in the list too
        self.recs = CH.listing(p.path, p.name, everything=self.every.isChecked())
        self.list.clear()
        for r in self.recs:
            when = time.strftime('%d %b %Y %H:%M', time.localtime(r.get('updated', 0)))
            extra = f' · {r.get("project", "")}' if self.every.isChecked() else ''
            self.list.addItem(f'{r.get("title", "")}\n{when} · {PR.LABEL.get(r.get("provider"), r.get("provider", ""))}'
                              f'{extra}')
        self.empty.setVisible(not self.recs)
        for b in (self.b_del, self.b_copy, self.b_cont):
            b.setEnabled(bool(self.recs))
        if self.recs:
            self.list.setCurrentRow(0)
        else:
            self.view.clear()

    def _current(self):
        from ..assistant import chats as CH
        i = self.list.currentRow()
        return CH.load(self.recs[i]['id']) if 0 <= i < len(self.recs) else None

    def _show(self, *_):
        rec = self._current()
        self.view.setMarkdown(rec.get('markdown', '') if rec else '')

    def _copy(self):
        rec = self._current()
        if rec:
            QApplication.clipboard().setText(rec.get('markdown', ''))

    def _delete(self):
        from ..assistant import chats as CH
        rec = self._current()
        if rec and CH.delete(rec['id']):
            if rec['id'] == self.ctl.chat_id:
                self.ctl.chat_id = None                # not written back by the refresh
            self.refresh()

    def _continue(self):
        rec = self._current()
        if rec is None or self.ctl.busy:
            return
        rec = self.ctl.continue_chat(rec['id'])
        if rec is not None and self.panel is not None:
            self.panel.note_continued(rec)
        self.close()


class DesignLogDialog(QDialog):
    """The project's design log: list, add, edit and delete entries (each one undo step). Kept in the project file;
    the assistant reads it with every question and never proposes a rejected change again unasked."""

    def __init__(self, ctl: AssistantController, parent=None):
        super().__init__(parent)
        from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget
        self.ctl = ctl
        self.setWindowTitle('Design log')
        self.resize(820, 480)
        v = QVBoxLayout(self)
        v.addWidget(label('Decisions, rejected ideas, constraints and notes, kept with the project. The assistant '
                          'reads them with every question: it respects the constraints and does not propose a '
                          'rejected change again unless you ask. Discarding a proposal adds a rejected entry by '
                          'itself.', ink2=True, wrap=True))
        self.t = QTableWidget(0, 5)
        self.t.setHorizontalHeaderLabels(['Kind', 'Entry', 'About', 'Date', 'By'])
        self.t.verticalHeader().hide()
        self.t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.t.itemSelectionChanged.connect(self._selected)
        self.t.itemDoubleClicked.connect(lambda *_: self.edit_selected())
        v.addWidget(self.t, 1)
        self.empty = label('The design log is empty. Add a decision or a constraint, or discard a proposal.',
                           muted=True, small=True, wrap=True)
        v.addWidget(self.empty)
        # the form: add a new entry, or edit the selected one
        form = QFrame()
        form.setObjectName('logform')
        f = QGridLayout(form)
        f.setContentsMargins(8, 8, 8, 8)
        f.setHorizontalSpacing(8)
        f.setVerticalSpacing(5)
        self.kind = QComboBox()
        for k in M.KINDS:
            self.kind.addItem(M.KIND_LABEL[k], k)
        self.kind.setCurrentIndex(M.KINDS.index('decision'))
        self.text = QLineEdit()
        self.text.setPlaceholderText('e.g. keep F above 0.55 m: the tow bar is in the way')
        self.text.setMaxLength(M.TEXT_MAX)
        self.text.textChanged.connect(lambda *_: self._buttons())
        self.about = QLineEdit()
        self.about.setPlaceholderText('camera or sensor tags, e.g. F, ML')
        f.addWidget(label('Kind', ink2=True, small=True), 0, 0)
        f.addWidget(self.kind, 0, 1)
        f.addWidget(label('About', ink2=True, small=True), 0, 2)
        f.addWidget(self.about, 0, 3)
        f.addWidget(label('Entry', ink2=True, small=True), 1, 0)
        f.addWidget(self.text, 1, 1, 1, 3)
        f.setColumnStretch(3, 1)
        self.note = label('', small=True, wrap=True)
        f.addWidget(self.note, 2, 0, 1, 4)
        v.addWidget(form)
        b = QHBoxLayout()
        self.b_new = button('New', 'ghost', 'plus', 'Clear the form for a new entry')
        self.b_new.clicked.connect(self.new)
        self.b_delete = button('Delete', 'ghost', 'trash', 'Delete the selected entry (Edit ▸ Undo brings it back)')
        self.b_delete.clicked.connect(self.delete_selected)
        b.addWidget(self.b_new)
        b.addWidget(self.b_delete)
        b.addStretch(1)
        self.b_save = button('Add', 'primary', None, 'Add the entry to the design log (one undo step)')
        self.b_save.clicked.connect(self.save)
        close = button('Close', 'ghost')
        close.clicked.connect(self.accept)
        b.addWidget(self.b_save)
        b.addWidget(close)
        v.addLayout(b)
        self.editing = None
        self.rows = []
        t = THEME.tok
        form.setStyleSheet(_qss_frame('logform', t['panel'], t['hair'], 5))
        ctl.log_changed.connect(self.refresh)
        ctl.ctx.store.changed.connect(self._store_changed)
        ctl.ctx.store.project_replaced.connect(self._store_changed)
        self.refresh()

    def _store_changed(self, *_):
        try:
            if self.isVisible():
                self.refresh()
        except RuntimeError:
            pass

    def refresh(self):
        from PyQt6.QtWidgets import QTableWidgetItem
        p = self.ctl.ctx.store.project
        self.rows = list(reversed(self.ctl.log()))           # newest first
        sel = self.editing
        self.t.blockSignals(True)
        self.t.setRowCount(0)
        for e in self.rows:
            i = self.t.rowCount()
            self.t.insertRow(i)
            for c, text in enumerate((M.KIND_LABEL[e['kind']], e['text'], ', '.join(M.about_tags(p, e)), e['date'],
                                      'You' if e['source'] == 'user' else 'Assistant, accepted')):
                it = QTableWidgetItem(text)
                if c == 1:
                    it.setToolTip(e['text'])
                self.t.setItem(i, c, it)
        self.t.blockSignals(False)
        self.empty.setVisible(not self.rows)
        ids = [e['id'] for e in self.rows]
        if sel in ids:
            self.t.selectRow(ids.index(sel))
        else:
            self.editing = None
        self._buttons()

    def _selected(self):
        i = self.t.currentRow()
        if not 0 <= i < len(self.rows):
            return
        e = self.rows[i]
        self.editing = e['id']
        self.kind.setCurrentIndex(M.KINDS.index(e['kind']))
        self.text.setText(e['text'])
        self.about.setText(', '.join(M.about_tags(self.ctl.ctx.store.project, e)))
        self.note.setText('')
        self._buttons()

    def edit_selected(self):
        self._selected()
        self.text.setFocus()

    def _buttons(self):
        self.b_save.setText('Save' if self.editing else 'Add')
        self.b_save.setEnabled(bool(self.text.text().strip()))
        self.b_delete.setEnabled(self.editing is not None)

    def new(self):
        self.editing = None
        self.t.clearSelection()
        self.text.clear()
        self.about.clear()
        self.note.setText('')
        self._buttons()
        self.text.setFocus()

    def _about(self):
        tags = M.tag_to_uid(self.ctl.ctx.store.project)
        names = [a.strip() for a in re.split(r'[,\s]+', self.about.text()) if a.strip()]
        bad = [a for a in names if a.lower() not in tags]
        return [tags[a.lower()] for a in names if a.lower() in tags], bad

    def save(self) -> bool:
        text = self.text.text().strip()
        if not text:
            return False
        about, bad = self._about()
        if bad:
            self.note.setText(f'Not a camera or sensor of this variant: {", ".join(bad)}')
            return False
        kind = self.kind.currentData()
        changes = M.parse_changes(text, [c.tag for c in self.ctl.ctx.store.project.variant.cameras])
        if self.editing:
            ok = self.ctl.edit_log(self.editing, kind=kind, text=text, about=about, changes=changes)
        else:
            e = self.ctl.add_log(kind, text, about, 'user', changes)
            ok = e is not None
            if ok:
                self.editing = e['id']
        self.refresh()
        self.note.setText('Saved. Edit ▸ Undo reverts it.' if ok else 'Nothing was saved.')
        return ok

    def delete_selected(self) -> bool:
        if not self.editing:
            return False
        ok = self.ctl.delete_log(self.editing)
        self.new()
        self.refresh()
        return ok


def edit_brief(ctl: AssistantController, parent=None):
    """The project brief: requirements and constraints the assistant takes into account (saved with the project)."""
    from .dialogs.base import VDialog
    d = VDialog(parent, 'Project brief', 'saved with the project · sent with every question', (580, 440))
    v = QVBoxLayout(d.body)
    v.setContentsMargins(14, 12, 14, 12)
    v.setSpacing(8)
    v.addWidget(label('Requirements, constraints and decisions for this design, in plain language. The assistant '
                      'checks its answers and proposals against them.', ink2=True, wrap=True))
    ed = QPlainTextEdit()
    ed.setPlainText(ctl.brief())
    ed.setPlaceholderText('For example:\n- At least 4 px/cm within 1 m of the bumpers\n- The mirror cameras can move '
                          '±20 mm at most (fixed housing)\n- The rear camera stays in the tailgate handle\n- Pedestrian '
                          'detection uses the stitched view: 0.9 m children must not vanish at the seams')
    ed.setStyleSheet('QPlainTextEdit { font-family: "IBM Plex Sans"; }')
    v.addWidget(ed, 1)
    c = button('Cancel', 'ghost')
    c.clicked.connect(d.reject)
    o = button('Save', 'primary')
    o.clicked.connect(d.accept)
    d.buttons.addWidget(c)
    d.buttons.addWidget(o)
    ed.setFocus()
    if d.exec():
        ctl.set_brief(ed.toPlainText())
        return True
    return False
