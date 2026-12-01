"""The Assistant dock's words: suggestions, slash commands, page names and Markdown (split out of assistant.py in
round 18; assistant.py re-exports every name).

The starter suggestions and agent goals, the slash commands with their expansion (expand_slash), the names of the
pages a step or a recommendation points at (PAGES, with round 17's), and md_to_html, the small Markdown the chat
shows. Text only: nothing here builds a widget, so the controller and the tests of the text import it alone.
"""
from __future__ import annotations

import html
import re

from .pages17 import PAGES as _PAGES17                                     # (round 17's pages)
from .pages18 import PAGES as _PAGES18                                     # (round 18's pages)
from .pages19 import PAGES as _PAGES19                                     # (round 19's pages)


SUGGESTIONS = [
    ('Summarise this design', 'Summarise this design: coverage, weak spots and what to look at first.'),
    ('Why is any ground blind?', 'Where is ground blind or below the minimum density, and why? Name the cameras.'),
    ('Which camera matters most?', 'Which camera matters most, and what happens if it fails or is mounted badly?'),
    ('Where can a child go unseen?', 'Where could a 0.9 m child stand next to the car without any camera seeing '
                                     'them, and how could the rig be improved?'),
    ('Explain the issues', 'Explain each item in the Issues list and suggest a fix for each.'),
    ('Write a design review', 'Write a short design review of this camera rig for a colleague: strengths, risks, '
                              'and recommended changes with their measured effect.'),
    ('Plan a CARLA drive', 'Plan a 10 s CARLA drive in Town10 at dusk in light rain with 30 cars and ground truth on, '
                           'for my approval.'),
]
AGENT_GOALS = [
    ('Close every blind patch', 'Get the blind ground to zero without lowering the minimum density anywhere. Keep '
                                'left/right pairs symmetric.'),
    ('Robust to mounting errors', 'Make the rig robust to the mounting tolerance: find which camera\'s error hurts '
                                  'most and reduce that worst case.'),
    ('Fewer vanishing people', 'Reduce where a 0.9 m child vanishes at the stitch seams, without creating blind ground.'),
    ('Pick the best variant', 'Compare the variants, pick the best one for coverage and robustness, and say what would '
                              'make it better still.'),
    ('Check under load', 'Check the rig under the load cases and propose changes if any case is serious.'),
]
SLASH = [  # command, what it does, completion
    ('/goal', 'Work towards a goal on its own (agent mode for this message)', '/goal '),
    ('/optimise', "Search a camera's pose, e.g. /optimise QR", '/optimise '),
    ('/compare', 'Compare all variants and recommend one', '/compare'),
    ('/study', 'Run a study: blind_volume, stitched_objects, load_cases, mounting_tolerance', '/study '),
    ('/show', 'Show something in the app, e.g. /show the blind spots', '/show '),
    ('/review', 'Write a design review', '/review'),
    ('/issues', 'Explain the issues and suggest fixes', '/issues'),
    ('/plan', 'Plan a run for your approval, e.g. /plan a 10 s drive in Town10 in rain', '/plan '),
    ('/brief', 'Edit the project brief', '/brief'),
    ('/new', 'Start a new conversation', '/new'),
]


def expand_slash(text: str):
    """(prompt to send, agent mode or None, local action or None) for a message that starts with a command."""
    t = text.strip()
    if not t.startswith('/'):
        return t, None, None
    cmd, _, rest = t.partition(' ')
    rest = rest.strip()
    cmd = cmd.lower()
    if cmd in ('/new', '/clear'):
        return '', None, 'new'
    if cmd == '/brief':
        return '', None, 'brief'
    if cmd == '/goal':
        return (rest, True, None) if rest else ('', None, 'agent')
    if cmd == '/plan':
        return (f'Plan this for my approval with propose_plan: {rest}' if rest else ''), False, None
    if cmd in ('/optimise', '/optimize'):
        tag = rest.split()[0] if rest else ''
        what = f'camera {tag}' if tag else 'the camera that limits the design most'
        return (f'Optimise {what}: use optimise_camera for the least blind ground while keeping the minimum density, '
                f'check the result, and propose it only if the gain is worth it.' + (f' Notes: {rest}' if len(rest.split()) > 1
                                                                                     else '')), False, None
    if cmd == '/compare':
        return ('Compare all variants of this project with compare_variants and recommend one, with the evidence.'
                + (f' {rest}' if rest else '')), False, None
    if cmd == '/study':
        return (f'Run the {rest or "blind_volume"} study with run_study and explain what it shows for this design.',
                False, None)
    if cmd == '/show':
        return f'Show me in Vantage with show_in_app: {rest or "the weakest spot of this design"}.', False, None
    if cmd == '/review':
        return SUGGESTIONS[5][1], False, None
    if cmd == '/issues':
        return SUGGESTIONS[4][1], False, None
    return t, None, None


KIND_WORD = {'decision': 'decision:', 'rejected': '', 'constraint': 'constraint:', 'note': 'note:'}

PAGES = {'viewports': '3D and top views', 'camviews': 'Camera views', 'tolerance': 'Tolerance study',
         'optimiser': 'Optimiser', 'compare': 'Compare variants', 'photo': 'Photo matching', 'targets': 'Targets',
         'install': 'Installation check', 'guide': 'Install guide', 'volume': 'Blind volume', 'perception': 'Perception range',
         'rig': 'Live rig', 'coverage': 'Lidar and radar coverage', 'timing': 'Sync and timing',
         'clock_tree': 'Clock tree and time sync', 'isp': 'Exposure metering and HDR seams',
         'recording': 'Recording budget', 'power': 'Power budget',
         'gnss': 'GNSS and IMU', 'exposure': 'Sun glare and dirt',
         'fleet': 'Fleet', 'brackets': 'Mount brackets',
         'dataset': 'Sample dataset', 'drivelog': 'Drive-log check',
         'requirements': 'Requirements scorecard', 'lidar_calib': 'Lidar–camera calibration',
         'asbuilt': 'As-built check', 'online_calib': 'Online self-calibration', 'critical': 'Critical targets',
         'materials': 'Materials, glass and wipers',
         'automation': 'Automation', 'terrain': 'Road and body motion', 'thermo_vib': 'Thermal and vibration drift',
         'harness': 'Cable harness',
         'observability': 'Calibration observability', 'experiments': 'Experiments', 'sim': 'CARLA simulator',
         'detection': 'Detection quality', 'campaign': 'Simulation campaigns',
         'critical_carla': 'Critical targets in CARLA', 'splat': 'Log replay',
         'rig_perception': 'Rig perception', 'foundation': 'Foundation models',
         'robust_perception': 'Robust perception', 'risk_coverage': 'Risk-weighted coverage',
         'designer': 'Design agent', 'perf_model': 'Learned detection model', 'fleet_twin': 'Fleet twin'}
PAGES.update({p['key']: p['label'] for p in _PAGES17 + _PAGES18 + _PAGES19})


# ============================================================================================ markdown
_INLINE = [(re.compile(r'\*\*(?=\S)(.+?)(?<=\S)\*\*'), r'<b>\1</b>'),
           (re.compile(r'(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])'), r'<i>\1</i>'),
           (re.compile(r'(?<![\w])_(?=\S)(.+?)(?<=\S)_(?![\w])'), r'<i>\1</i>'),
           (re.compile(r'\[([^\]]+)\]\((https?://[^)\s]+)\)'), r'<a href="\2">\1</a>')]
_LIST = re.compile(r'^(\s*)([-*+•]|\d+[.)])\s+(.*)$')
_RULE = re.compile(r'^\s*([-*_])(\s*\1){2,}\s*$')
_SEP = re.compile(r'^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$')


def _inline(s: str) -> str:
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return f'\x00{len(codes) - 1}\x00'
    s = re.sub(r'`([^`]+)`', keep, s)
    s = re.sub(r'&lt;br\s*/?&gt;', '<br>', html.escape(s, quote=False), flags=re.I)   # models put <br> in table cells
    for rx, rep in _INLINE:
        s = rx.sub(rep, s)
    return re.sub('\x00(\\d+)\x00', lambda m: f'<code>{html.escape(codes[int(m.group(1))], quote=False)}</code>', s)


def _cells(line: str) -> list:
    t = line.strip()
    if t.startswith('|'):
        t = t[1:]
    if t.endswith('|'):
        t = t[:-1]
    return [c.strip() for c in t.split('|')]


def md_to_html(text: str) -> str:
    """The Markdown chat models write (headings, emphasis, code, lists, tables, quotes, rules) as Qt rich text.
    Tolerates half-written text while streaming."""
    lines = text.replace('\r\n', '\n').split('\n')
    out, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s.startswith('```'):
            buf, i = [], i + 1
            while i < n and not lines[i].strip().startswith('```'):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append('<pre>' + html.escape('\n'.join(buf), quote=False) + '</pre>')
            continue
        m = re.match(r'^(#{1,6})\s+(.*)$', s)
        if m:
            lvl = min(len(m.group(1)) + 2, 6)
            out.append(f'<h{lvl}>{_inline(m.group(2).rstrip("#").strip())}</h{lvl}>')
            i += 1
            continue
        if _RULE.match(s):
            out.append('<hr/>')
            i += 1
            continue
        if '|' in s and i + 1 < n and _SEP.match(lines[i + 1]):
            head = _cells(s)
            aligns = []
            for c in _cells(lines[i + 1]):
                aligns.append('right' if c.endswith(':') and not c.startswith(':') else
                              'center' if c.startswith(':') and c.endswith(':') else 'left')
            rows, i = [], i + 2
            while i < n and '|' in lines[i] and lines[i].strip():
                rows.append(_cells(lines[i]))
                i += 1
            al = lambda k: aligns[k] if k < len(aligns) else 'left'
            t = ['<table cellspacing="0" cellpadding="4">', '<tr>' + ''.join(
                f'<th align="{al(k)}">{_inline(c)}</th>' for k, c in enumerate(head)) + '</tr>']
            for r in rows:
                t.append('<tr>' + ''.join(f'<td align="{al(k)}">{_inline(c)}</td>'
                                          for k, c in enumerate(r[:len(head)] + [''] * (len(head) - len(r)))) + '</tr>')
            out.append(''.join(t) + '</table>')
            continue
        if _LIST.match(ln):
            stack = []                                  # [(indent, tag)]
            buf = []
            while i < n:
                m = _LIST.match(lines[i])
                if not m:
                    if lines[i].strip() and stack and lines[i].startswith(' '):   # continuation of an item
                        buf.append(' ' + _inline(lines[i].strip()))
                        i += 1
                        continue
                    break
                ind = len(m.group(1).expandtabs(4))
                tag = 'ol' if m.group(2)[0].isdigit() else 'ul'
                while stack and ind < stack[-1][0]:
                    buf.append(f'</li></{stack.pop()[1]}>')
                if not stack or ind > stack[-1][0]:
                    buf.append(f'<{tag}>')
                    stack.append((ind, tag))
                elif buf and not buf[-1].startswith('<' + tag):
                    buf.append('</li>')
                buf.append('<li>' + _inline(m.group(3)))
                i += 1
            while stack:
                buf.append(f'</li></{stack.pop()[1]}>')
            out.append(''.join(buf))
            continue
        if s.startswith('>'):
            buf = []
            while i < n and lines[i].strip().startswith('>'):
                buf.append(_inline(lines[i].strip()[1:].strip()))
                i += 1
            out.append('<blockquote>' + '<br/>'.join(buf) + '</blockquote>')
            continue
        buf = []
        while i < n and lines[i].strip() and not (lines[i].strip().startswith(('```', '#', '>')) or
                                                  _LIST.match(lines[i]) or _RULE.match(lines[i].strip()) or
                                                  ('|' in lines[i] and i + 1 < n and _SEP.match(lines[i + 1]))):
            buf.append(_inline(lines[i].strip()))
            i += 1
        out.append('<p>' + '<br/>'.join(buf) + '</p>')
    return '\n'.join(out)
