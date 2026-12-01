"""Preferences ▸ Claude (MCP): what Claude Code or Claude Desktop may use through the Vantage MCP server.

The user's stored choice (vantage.mcp.consent: <settings folder>/mcp-consent.json, written by set_consent through
vantage.mcp.session) as a read-only switch and one box per group of tools with what the group does (GROUP_ABOUT),
and a line saying what is in force: the stricter of the stored choice and the flags this process was started with.
A server started by Claude with --read-only, --allow or --deny is stricter still; the window cannot see its flags, and
the line says so. The tools denied by name in the stored choice are kept as they are (set from a terminal with
`vantage --mcp --save-consent --deny …`) and listed.

Nothing is written until apply() (the Preferences dialog's OK); a running MCP server sees the new choice within a few
seconds and tells its client that its list of tools changed."""
from __future__ import annotations

from PyQt6.QtWidgets import QCheckBox, QGridLayout, QWidget

from .widgets import Note, ToggleSwitch, label


class McpConsentPrefs(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        from ..mcp import consent as CN
        from ..mcp import session as MS
        self.CN, self.MS = CN, MS
        g = QGridLayout(self)
        g.setContentsMargins(14, 12, 14, 12)
        g.setVerticalSpacing(6)
        g.setHorizontalSpacing(10)
        r = 0
        g.addWidget(Note('What Claude may use in this window and on your project files through the Vantage MCP '
                         'server. Each change Claude makes is an undo step; these choices decide which kinds of '
                         'tool it is offered at all.', muted=True, small=True), r, 0, 1, 2)
        r += 1
        a = label('Read-only', ink2=True)
        a.setFixedWidth(110)
        g.addWidget(a, r, 0)
        self.read_only = ToggleSwitch('Only tools that read: nothing is changed, run or written')
        self.read_only.toggled.connect(self._changed)
        g.addWidget(self.read_only, r, 1)
        r += 1
        a = label('Groups', ink2=True)
        g.addWidget(a, r, 0)
        self.boxes = {}
        for grp in CN.GROUPS:
            cb = QCheckBox(f'{grp.capitalize()}: {CN.GROUP_ABOUT[grp]}')
            cb.setToolTip(f'The {grp} tools: {CN.GROUP_ABOUT[grp]}')
            cb.toggled.connect(self._changed)
            self.boxes[grp] = cb
            g.addWidget(cb, r, 1)
            r += 1
        self.denied = Note('', muted=True, small=True)
        g.addWidget(self.denied, r, 1)
        r += 1
        a = label('In force', ink2=True)
        g.addWidget(a, r, 0)
        self.in_force = Note('', small=True)
        g.addWidget(self.in_force, r, 1)
        r += 1
        g.setRowStretch(r, 1)
        g.setColumnStretch(1, 1)
        self._syncing = False
        self.load()

    # ------------------------------------------------------------------ the stored choice <-> the boxes
    def load(self):
        """The boxes from the stored choice."""
        c = self.CN.stored()
        self._syncing = True
        try:
            self.read_only.setChecked(c.read_only)
            for grp, cb in self.boxes.items():
                cb.setChecked(c.allow is None or grp in c.allow)
        finally:
            self._syncing = False
        self._deny = tuple(c.deny)
        self._changed()

    def choice(self) -> dict:
        """What the boxes say, as set_consent's arguments: allow None when every group is ticked."""
        allow = [g for g, cb in self.boxes.items() if cb.isChecked()]
        return {'read_only': self.read_only.isChecked(),
                'allow': None if len(allow) == len(self.boxes) else allow, 'deny': list(self._deny)}

    def _changed(self, *_):
        if self._syncing:
            return
        ro = self.read_only.isChecked()
        for grp, cb in self.boxes.items():                   # read-only leaves the read tools alone
            cb.setEnabled(not ro or grp == 'read')
        ch = self.choice()
        mine = self.CN.Consent(ch['read_only'], None if ch['allow'] is None else tuple(ch['allow']), tuple(self._deny))
        here = self.CN.from_env()
        force = mine.both(here)
        text = self.CN.describe(force)
        text = text[:1].upper() + text[1:] + '.'
        if not here.open:
            text += f' This window was started with flags of its own ({self.CN.describe(here)}).'
        text += (' A server Claude started with --read-only, --allow or --deny is stricter still: '
                 '`vantage --mcp --show-consent` shows what it holds.')
        if mine != self.CN.stored():
            text += ' Not stored yet: press OK.'
        self.in_force.setText(text)
        self.denied.setText('Denied by name (set from a terminal): ' + ', '.join(self._deny) if self._deny else '')
        self.denied.setVisible(bool(self._deny))

    def apply(self):
        """Store the choice (only when it differs from what is stored: a running server is told of a change)."""
        ch = self.choice()
        cur = self.CN.stored()
        if (ch['read_only'], None if ch['allow'] is None else tuple(ch['allow'])) == (cur.read_only, cur.allow):
            return cur
        out = self.MS.set_consent(**ch)
        self._changed()
        return out
