"""Build the website's pages that are written in Markdown, and check the hand-written ones for drift.

    python3 packaging/make_site.py            # write site/guide.html from docs/user-guide.md
    python3 packaging/make_site.py --check    # change nothing; exit 1 when a page is out of date or the docs drifted
    python3 packaging/make_site.py --facts    # print the facts the drift check compares, place by place

One source per page. docs/user-guide.md is the guide: it reads as it is on GitHub, and this script turns it into
site/guide.html inside the page shell kept in packaging/site_templates/guide.html (head, navigation, footer). Lines
such as `<!-- site:section t-open | 1 · Open the sample -->` in the Markdown carry what Markdown cannot say: the
anchor of a heading, its label in the page's contents, the contents' groups, and the one list drawn as step cards.

site/docs.html is still written by hand: its sections do not map one to one onto the files in docs/ (overview.md is
organised differently and shares almost no sentence with it). Until it is generated too, `--check` compares the facts
that both state and that have drifted before (the release's version, the oldest Python, the platform statement, counts
such as camera modules and validation checks, the batch options) between each docs.html section and the Markdown that
covers the same ground, and fails when they disagree. The facts, their places and the differences accepted for now,
each with its reason, are data: packaging/site_templates/docs_facts.json.

Standard library only, so the website's workflow can run it with nothing installed.
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import os
import posixpath
import re
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE_URL = 'https://sherin-sef-ai.github.io/Vantage/'
REPO_URL = 'https://github.com/Sherin-SEF-AI/Vantage/blob/main/'

# the pages built from Markdown: (source, template, output), relative to the repository
PAGES = (('docs/user-guide.md', 'packaging/site_templates/guide.html', 'site/guide.html'),)


class SiteError(Exception):
    """A mistake in a source file that the author has to fix; the message names the file and line."""


# ====================================================================================== Markdown: blocks
# A subset of GitHub's Markdown, enough for the documentation: headings, paragraphs, lists (nested, ordered), tables,
# fenced code, block quotes, rules, raw HTML blocks, and inline code, bold, italic, links, images and raw HTML tags.
# A block is a dict with 't' (its kind) and 'line' (where it starts, 1-based, for error messages).

_BLOCK_TAGS = ('address|article|aside|blockquote|details|dialog|dd|div|dl|dt|fieldset|figcaption|figure|footer|form|'
               'h[1-6]|header|hr|iframe|li|main|nav|ol|p|pre|section|summary|table|tbody|td|tfoot|th|thead|tr|ul|'
               'video|picture|svg')
_RE_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})\s*([^`]*)$')
_RE_HEADING = re.compile(r'^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$')
_RE_RULE = re.compile(r'^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$')
_RE_ITEM = re.compile(r'^( {0,3})([-*+]|\d{1,9}[.)])(?:( +)(.*)|())$')
_RE_QUOTE = re.compile(r'^ {0,3}>[ ]?(.*)$')
_RE_HTML = re.compile(r'^ {0,3}</?(?:%s)(?:[\s/>]|$)' % _BLOCK_TAGS, re.I)
_RE_TABLE_RULE = re.compile(r'^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$')
_RE_DIRECTIVE = re.compile(r'^<!--\s*site:([a-z][a-z-]*)\s*(.*?)\s*-->$', re.S)


def _table_cells(row):
    """The cells of one table row. As on GitHub, a `|` ends a cell even inside a code span unless written `\\|`."""
    row = row.strip()
    if row.startswith('|'):
        row = row[1:]
    if row.endswith('|') and not row.endswith('\\|'):
        row = row[:-1]
    return [c.replace('\\|', '|').strip() for c in re.split(r'(?<!\\)\|', row)]


def _starts_block(lines, i):
    """Does lines[i] start something that ends the paragraph before it?"""
    line = lines[i]
    if _RE_FENCE.match(line) or _RE_HEADING.match(line) or _RE_RULE.match(line) or _RE_QUOTE.match(line):
        return True
    if _RE_HTML.match(line) or line.lstrip().startswith('<!--'):
        return True
    m = _RE_ITEM.match(line)
    if m and m.group(4):                                  # an empty item does not interrupt a paragraph,
        return m.group(2) in '-*+' or m.group(2)[:-1] == '1'    # and of the numbered ones only "1." does
    return _is_table_start(lines, i)


def _is_table_start(lines, i):
    if '|' not in lines[i] or i + 1 >= len(lines) or not _RE_TABLE_RULE.match(lines[i + 1]):
        return False
    return '-' in lines[i + 1] and len(_table_cells(lines[i])) == len(_table_cells(lines[i + 1]))


def _paragraph_line(line):
    """A line of a paragraph without its indentation; two spaces at its end stay, since they ask for a line break."""
    return line.strip() + ('  ' if line.endswith('  ') else '')


def parse_blocks(lines, first_line=1):
    """Markdown lines to a list of blocks."""
    out, i, n = [], 0, len(lines)
    while i < n:
        line, at = lines[i], first_line + i
        if not line.strip():
            i += 1
            continue
        m = _RE_FENCE.match(line)
        if m:
            fence, body, i = m.group(1), [], i + 1
            indent = len(line) - len(line.lstrip(' '))
            while i < n and not re.match(r'^ {0,3}%s{%d,}\s*$' % (re.escape(fence[0]), len(fence)), lines[i]):
                body.append(lines[i][min(indent, len(lines[i]) - len(lines[i].lstrip(' '))):])
                i += 1
            out.append({'t': 'code', 'line': at, 'info': m.group(2).strip(), 'text': '\n'.join(body)})
            i += 1                                                  # the closing fence (or the end of the file)
            continue
        m = _RE_HEADING.match(line)
        if m:
            out.append({'t': 'h', 'line': at, 'level': len(m.group(1)), 'text': (m.group(2) or '').strip()})
            i += 1
            continue
        if _RE_RULE.match(line):
            out.append({'t': 'hr', 'line': at})
            i += 1
            continue
        if line.lstrip().startswith('<!--'):                        # a comment: a directive for this script, or a note
            body = [line]
            while '-->' not in body[-1] and i + 1 < n:
                i += 1
                body.append(lines[i])
            i += 1
            m = _RE_DIRECTIVE.match('\n'.join(body).strip())
            if m:
                out.append({'t': 'directive', 'line': at, 'name': m.group(1), 'arg': m.group(2)})
            continue                                                # other comments are notes to authors: left out
        if _RE_HTML.match(line):                                    # raw HTML runs to the next blank line
            body = []
            while i < n and lines[i].strip():
                body.append(lines[i])
                i += 1
            out.append({'t': 'html', 'line': at, 'text': '\n'.join(body)})
            continue
        if _RE_QUOTE.match(line):
            body = []
            while i < n and lines[i].strip() and (_RE_QUOTE.match(lines[i]) or not _starts_block(lines, i)):
                m = _RE_QUOTE.match(lines[i])
                body.append(m.group(1) if m else lines[i])          # a line without ">" continues the paragraph
                i += 1
            out.append({'t': 'quote', 'line': at, 'blocks': parse_blocks(body, at)})
            continue
        if _RE_ITEM.match(line):
            block, i = _parse_list(lines, i, first_line)
            out.append(block)
            continue
        if _is_table_start(lines, i):
            head, marks, rows, i = _table_cells(line), _table_cells(lines[i + 1]), [], i + 2
            while i < n and lines[i].strip() and '|' in lines[i]:
                cells = _table_cells(lines[i])
                rows.append((cells + [''] * len(head))[:len(head)])
                i += 1
            align = ['center' if c.startswith(':') and c.endswith(':') else 'right' if c.endswith(':') else ''
                     for c in marks]
            out.append({'t': 'table', 'line': at, 'head': head, 'rows': rows, 'align': align})
            continue
        body = [_paragraph_line(line)]
        i += 1
        while i < n and lines[i].strip() and not _starts_block(lines, i):
            body.append(_paragraph_line(lines[i]))
            i += 1
        out.append({'t': 'p', 'line': at, 'text': '\n'.join(body).rstrip()})
    return out


def _parse_list(lines, i, first_line):
    """The list starting at lines[i]: its block and the index after it. Items hold blocks, so lists nest."""
    m = _RE_ITEM.match(lines[i])
    ordered = m.group(2)[0].isdigit()
    block = {'t': 'ol' if ordered else 'ul', 'line': first_line + i, 'items': [], 'loose': False,
             'start': int(m.group(2)[:-1]) if ordered else 1}
    n, blank_before_item = len(lines), False
    while i < n:
        m = _RE_ITEM.match(lines[i])
        if not m or m.group(2)[0].isdigit() != ordered or _RE_RULE.match(lines[i]):
            break
        gap = len(m.group(3) or ' ')
        inset = len(m.group(1)) + len(m.group(2)) + (gap if gap <= 4 else 1)     # where the item's text starts
        body, at, i, blank = [lines[i][inset:] if m.group(4) else ''], first_line + i, i + 1, False
        while i < n:
            line = lines[i]
            if not line.strip():
                blank = True
                body.append('')
                i += 1
                continue
            lead = len(line) - len(line.lstrip(' '))
            if lead >= inset:
                body.append(line[inset:])
            elif not blank and not _starts_block(lines, i):         # a paragraph line that was not indented
                body.append(line.strip())
            else:
                break
            blank = False
            i += 1
        while body and not body[-1].strip():
            body.pop()
        blocks = parse_blocks(body, at)
        if blank_before_item or sum(1 for b in blocks if b['t'] == 'p') > 1:
            block['loose'] = True
        block['items'].append(blocks)
        blank_before_item = blank
    return block, i


# ====================================================================================== Markdown: inline
_ESCAPABLE = '\\`*_{}[]()<>#+-.!|~"\'&$%,/:;=?@^'
_RE_TAG = re.compile(r'</?[A-Za-z][A-Za-z0-9-]*'
                     r'(?:\s+[A-Za-z_:][\w:.-]*(?:\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s"\'=<>`]+))?)*\s*/?>')
_INLINE_TAGS = ('a|abbr|b|bdi|bdo|br|cite|code|data|del|dfn|em|i|img|ins|kbd|mark|q|s|samp|small|span|strong|sub|sup|'
                'time|u|var|wbr|caption|col|colgroup|source')
_RE_KNOWN_TAG = re.compile(r'</?(?:%s|%s)[\s/>]' % (_INLINE_TAGS, _BLOCK_TAGS), re.I)
_RE_AUTOLINK = re.compile(r'<(https?://[^\s<>]+)>')
_RE_ENTITY = re.compile(r'&(?:[A-Za-z][A-Za-z0-9]{1,31}|#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6});')
_RE_STASH = re.compile('\x00(\\d+)\x00')


def esc(text):
    """Text for an HTML page. Quotes are left alone: they only matter inside attributes (see attr)."""
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def attr(text):
    return html.escape(text, quote=True).replace('&#x27;', "'")


def _closing_bracket(s, i):
    """The index of the `]` that closes the `[` at s[i], or -1. Brackets nest; code spans and escapes are skipped."""
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == '\\':
            j += 2
            continue
        if c == '`':
            run = len(s[j:]) - len(s[j:].lstrip('`'))
            end = s.find('`' * run, j + run)
            j = end + run if end >= 0 else j + run
            continue
        if c == '[':
            depth += 1
        elif c == ']':
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


def _link_target(s, i):
    """The `(url "title")` at s[i]: (url, title, index after it), or None when s[i:] is not a link target."""
    if i >= len(s) or s[i] != '(':
        return None
    j = i + 1
    while j < len(s) and s[j] in ' \n':
        j += 1
    if j < len(s) and s[j] == '<':
        end = s.find('>', j)
        if end < 0:
            return None
        url, j = s[j + 1:end], end + 1
    else:
        start, depth = j, 0
        while j < len(s) and not s[j].isspace():
            if s[j] == '(':
                depth += 1
            elif s[j] == ')':
                if depth == 0:
                    break
                depth -= 1
            j += 1
        url = s[start:j]
    while j < len(s) and s[j] in ' \n':
        j += 1
    title = ''
    if j < len(s) and s[j] in '"\'':
        end = s.find(s[j], j + 1)
        if end < 0:
            return None
        title, j = s[j + 1:end], end + 1
        while j < len(s) and s[j] in ' \n':
            j += 1
    if j >= len(s) or s[j] != ')':
        return None
    return url, title, j + 1


class Inline:
    """Inline Markdown to HTML. `link` and `image` let a page rewrite addresses and add an image's size."""

    def __init__(self, link=None, image=None):
        self.link = link or (lambda url: url)
        self.image = image or (lambda url: (url, None))

    def img(self, url, alt, title=''):
        src, size = self.image(url)
        extra = f' title="{attr(title)}"' if title else ''
        if size:
            extra += f' width="{size[0]}" height="{size[1]}"'
        return f'<img src="{attr(src)}" alt="{attr(alt)}" loading="lazy"{extra}>'

    def __call__(self, s):
        stash = []

        def keep(markup):
            stash.append(markup)
            return f'\x00{len(stash) - 1}\x00'

        out, i, n = [], 0, len(s)
        while i < n:
            c = s[i]
            if c == '\\' and i + 1 < n and s[i + 1] in _ESCAPABLE:
                out.append(keep(esc(s[i + 1])))
                i += 2
            elif c == '`':
                run = len(s[i:]) - len(s[i:].lstrip('`'))
                m = re.compile(r'(?<!`)`{%d}(?!`)' % run).search(s, i + run)
                if not m:
                    out.append('`' * run)
                    i += run
                    continue
                code = s[i + run:m.start()].replace('\n', ' ')
                if code.startswith(' ') and code.endswith(' ') and code.strip():
                    code = code[1:-1]
                out.append(keep(f'<code>{esc(code)}</code>'))
                i = m.end()
            elif c == '[' or (c == '!' and s[i + 1:i + 2] == '['):
                open_at = i + (c == '!')
                close = _closing_bracket(s, open_at)
                target = _link_target(s, close + 1) if close >= 0 else None
                if not target:
                    out.append(c)
                    i += 1
                    continue
                url, title, i = target
                label = s[open_at + 1:close]
                if c == '!':
                    out.append(keep(self.img(url, _plain(self(label)), title)))
                else:
                    extra = f' title="{attr(title)}"' if title else ''
                    out.append(keep(f'<a href="{attr(self.link(url))}"{extra}>{self(label)}</a>'))
            elif c == '<':
                m = _RE_AUTOLINK.match(s, i)
                if m:
                    out.append(keep(f'<a href="{attr(self.link(m.group(1)))}">{esc(m.group(1))}</a>'))
                    i = m.end()
                    continue
                m = _RE_TAG.match(s, i)
                if m and _RE_KNOWN_TAG.match(m.group(0)):           # raw HTML: <kbd>, <br>, <sub> …
                    out.append(keep(m.group(0)))
                    i = m.end()
                else:                                               # "<" as text, and placeholders like <target>
                    out.append('&lt;')
                    i += 1
            elif c == '&':
                m = _RE_ENTITY.match(s, i)
                out.append(keep(m.group(0)) if m else '&amp;')
                i = m.end() if m else i + 1
            elif c == '>':
                out.append('&gt;')
                i += 1
            else:
                out.append(c)
                i += 1
        text = ''.join(out)
        # emphasis: the opening mark is followed by text and the closing one preceded by it, as Markdown asks.
        # Underscores count only at the edge of a word, so snake_case names stay as they are.
        text = re.sub(r'\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*', r'<b><i>\1</i></b>', text, flags=re.S)
        text = re.sub(r'\*\*(?=\S)(.+?)(?<=\S)\*\*', r'<b>\1</b>', text, flags=re.S)
        text = re.sub(r'(?<![\w*])__(?=\S)(.+?)(?<=\S)__(?![\w*])', r'<b>\1</b>', text, flags=re.S)
        text = re.sub(r'\*(?=\S)(.+?)(?<=\S)\*', r'<i>\1</i>', text, flags=re.S)
        text = re.sub(r'(?<![\w*])_(?=\S)(.+?)(?<=\S)_(?![\w*])', r'<i>\1</i>', text, flags=re.S)
        text = re.sub(r'(?: {2,}|\\)\n', '<br>\n', text)
        while _RE_STASH.search(text):
            text = _RE_STASH.sub(lambda m: stash[int(m.group(1))], text)
        return text


def _plain(markup):
    """The text of a piece of HTML, for an id, an alt text or a contents label."""
    return html.unescape(re.sub(r'<[^>]+>', '', markup))


def github_slug(text):
    """The anchor GitHub gives a heading with this text (before it numbers duplicates)."""
    text = re.sub(r'[^\w\- ]', '', text.strip().lower())
    return text.replace(' ', '-')


# ====================================================================================== images
def image_size(path):
    """(width, height) of a PNG, JPEG or GIF file, read from its header; None when it cannot be read."""
    try:
        with open(path, 'rb') as f:
            data = f.read(26)
            if data[:8] == b'\x89PNG\r\n\x1a\n':
                return struct.unpack('>II', data[16:24])
            if data[:6] in (b'GIF87a', b'GIF89a'):
                return struct.unpack('<HH', data[6:10])
            if data[:2] != b'\xff\xd8':
                return None
            f.seek(2)
            while True:                                             # JPEG: walk the segments to the frame header
                marker = f.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    return None
                if marker[1] == 0xFF:                               # padding
                    f.seek(-1, os.SEEK_CUR)
                    continue
                if 0xD0 <= marker[1] <= 0xD9 or marker[1] == 0x01:
                    continue
                size = struct.unpack('>H', f.read(2))[0]
                if 0xC0 <= marker[1] <= 0xCF and marker[1] not in (0xC4, 0xC8, 0xCC):
                    height, width = struct.unpack('>HH', f.read(5)[1:])
                    return width, height
                f.seek(size - 2, os.SEEK_CUR)
    except (OSError, struct.error):
        return None


# ====================================================================================== a page
_RE_CAPTION = re.compile(r'^\*(?!\*)(.+)(?<!\*)\*$', re.S)
_RE_ONLY_IMAGE = re.compile(r'^!\[')
_RE_STEP = re.compile(r'^\*\*(.+?)\*\*\s*(.*)$', re.S)
_RE_ALERT = re.compile(r'^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*\n?')


class Page:
    """One Markdown file rendered as the body of a website page: `content` (the article) and `toc` (its contents)."""

    def __init__(self, text, source='', site_dir=None, reserved=()):
        self.source = source                    # the file's name, for error messages and for links to itself
        self.site_dir = site_dir or os.path.join(ROOT, 'site')
        self.blocks = parse_blocks(text.replace('\r\n', '\n').split('\n'))
        self.ids = dict.fromkeys(reserved, 0)   # id -> line, to refuse duplicates (0: an id of the page shell)
        self.slugs = {}                         # GitHub's anchor of a heading -> the id it has on the site
        self.toc = []                           # ('group', text) and ('link', id, label)
        self.title = ''
        self.inline = Inline(self._link, self._image)
        self._assign_ids(self.blocks)
        self.content = '\n'.join(self._render(self.blocks, '    ', top=True))

    def fail(self, block, message):
        raise SiteError(f'{self.source}:{block["line"]}: {message}')

    # ---------------------------------------------------------------- anchors
    def _assign_ids(self, blocks):
        """Give every heading its id before anything is rendered, so links may point forward."""
        pending, seen_slugs = None, {}
        for b in blocks:
            if b['t'] == 'directive' and b['name'] == 'section':
                if pending:
                    self.fail(b, 'two site:section lines in a row; each goes just above its heading')
                ident, _, label = (p.strip() for p in b['arg'].partition('|'))
                if not re.fullmatch(r'[A-Za-z][\w.-]*', ident):
                    self.fail(b, f'site:section needs an id (letters, digits, - _ .), not "{ident}"')
                pending = (b, ident, label)
            elif b['t'] == 'h':
                text = _plain(Inline()(b['text']))
                slug = github_slug(text)
                count = seen_slugs.get(slug, 0)
                seen_slugs[slug] = count + 1
                slug = slug if not count else f'{slug}-{count}'
                if pending:
                    b['id'], b['toc'] = pending[1], pending[2] or text
                    if b['id'] in self.ids:
                        where = f'on line {self.ids[b["id"]]}' if self.ids[b['id']] else 'by the page around the text'
                        self.fail(pending[0], f'the id "{b["id"]}" is already used {where}')
                elif b['level'] == 2:                               # a section nobody named: GitHub's anchor
                    b['id'], b['toc'] = slug, text
                    while b['id'] in self.ids:
                        b['id'] += '-x'
                if 'id' in b:
                    self.ids[b['id']] = b['line']
                    self.slugs[slug] = b['id']
                pending = None
            elif pending and b['t'] != 'directive':
                self.fail(pending[0], 'site:section must be followed by a heading')
        if pending:
            self.fail(pending[0], 'site:section must be followed by a heading')

    # ---------------------------------------------------------------- addresses
    def _link(self, url):
        """A link as the website needs it: pages of the site relative, files of the repository on GitHub."""
        if url.startswith(SITE_URL):
            url = url[len(SITE_URL):] or './'
        own = os.path.basename(self.source)
        if own and url.startswith(own + '#'):
            url = url[len(own):]
        if url.startswith('#'):
            return '#' + self.slugs.get(url[1:], url[1:])
        if re.match(r'^(?:[a-z][a-z0-9+.-]*:|//|/|\./?$)', url, re.I):
            return url
        if re.match(r'^(?:[\w-]+\.html|\./#|media/|validation/|assets/)', url):       # already a site address
            return url
        path, sep, frag = url.partition('#')                        # a file beside the source, e.g. command-line.md
        return REPO_URL + posixpath.normpath(posixpath.join(posixpath.dirname(self.source), path)) + sep + frag

    def _image(self, url):
        if url.startswith(SITE_URL):
            url = url[len(SITE_URL):]
        if re.match(r'^(?:[a-z][a-z0-9+.-]*:|//)', url, re.I):
            return url, None
        return url, image_size(os.path.join(self.site_dir, *url.split('/')))

    # ---------------------------------------------------------------- rendering
    def _render(self, blocks, pad, top=False):
        out, i, n = [], 0, len(blocks)
        steps, intro = None, False
        while i < n:
            b, i = blocks[i], i + 1
            kind = b['t']
            if steps and kind not in ('ul', 'ol'):
                self.fail(steps, 'site:steps must be followed by a list')
            if kind == 'directive':
                if b['name'] == 'toc-group':
                    self.toc.append(('group', b['arg']))
                elif b['name'] == 'steps':
                    steps = b
                elif b['name'] != 'section':
                    self.fail(b, f'unknown directive site:{b["name"]} (there are: section, toc-group, steps)')
            elif kind == 'h':
                level, text = b['level'], self.inline(b['text'])
                if level == 1 and top and not self.title:
                    self.title, intro = _plain(text), True
                    out.append(f'{pad}<h1>{text}</h1>')
                    continue
                if 'id' in b and level == 2 and top:
                    self.toc.append(('link', b['id'], b['toc']))
                    out.append('')
                ident = f' id="{attr(b["id"])}"' if 'id' in b else ''
                out.append(f'{pad}<h{level}{ident}>{text}</h{level}>')
            elif kind == 'p':
                nxt = blocks[i] if i < n else None
                if _RE_ONLY_IMAGE.match(b['text']) and self._figure(b, nxt, out, pad):
                    i += 1 if nxt is not None and nxt.get('caption') else 0
                else:
                    cls = ' class="intro"' if intro else ''
                    out.append(f'{pad}<p{cls}>{self._lines(self.inline(b["text"]), pad)}</p>')
            elif kind == 'code':
                out.append(f'<pre><code>{esc(b["text"])}</code></pre>')
            elif kind == 'hr':
                out.append(f'{pad}<hr>')
            elif kind == 'html':
                out.append(b['text'])
            elif kind == 'quote':
                out.extend(self._callout(b, pad))
            elif kind == 'table':
                out.extend(self._table(b, pad))
            elif kind in ('ul', 'ol'):
                out.extend(self._steps(b, pad) if steps else self._list(b, pad))
                steps = None
            intro = False
        if steps:
            self.fail(steps, 'site:steps must be followed by a list')
        return out

    @staticmethod
    def _lines(markup, pad):
        """Keep the source's line breaks, indented, so the page's diff follows the Markdown's."""
        return markup.replace('\n', '\n' + pad + '  ')

    def _figure(self, b, nxt, out, pad):
        """A paragraph that is one image, and the italic paragraph after it, make a figure with its caption."""
        close = _closing_bracket(b['text'], 1)
        target = _link_target(b['text'], close + 1) if close >= 0 else None
        if not target or b['text'][target[2]:].strip():
            return False
        img = self.inline.img(target[0], _plain(self.inline(b['text'][2:close])), target[1])
        caption = _RE_CAPTION.match(nxt['text']) if nxt is not None and nxt['t'] == 'p' else None
        if caption and '*' in caption.group(1).replace('**', ''):   # "*a* and *b*" is a sentence, not a caption
            caption = None
        out.append(f'{pad}<figure><div class="frame natural">{img}</div>')
        if caption:
            nxt['caption'] = True
            out.append(f'{pad}  <figcaption>{self._lines(self.inline(caption.group(1)), pad)}</figcaption></figure>')
        else:
            out[-1] += '</figure>'
        return True

    def _callout(self, b, pad):
        """A block quote is drawn as a callout box; GitHub's `> [!WARNING]` gives the warning colour."""
        blocks, cls = b['blocks'], 'callout'
        if blocks and blocks[0]['t'] == 'p':
            m = _RE_ALERT.match(blocks[0]['text'])
            if m:
                cls += ' warn' if m.group(1) in ('WARNING', 'CAUTION') else ''
                blocks[0]['text'] = blocks[0]['text'][m.end():]
                if not blocks[0]['text'].strip():
                    blocks = blocks[1:]
        inner = self._render(blocks, pad + '  ')
        if len(inner) == 1 and blocks[0]['t'] == 'p':
            return [f'{pad}<div class="{cls}">{inner[0].strip()}</div>']
        return [f'{pad}<div class="{cls}">'] + inner + [f'{pad}</div>']

    def _table(self, b, pad):
        def row(cells, tag):
            style = [f' style="text-align:{a}"' if a else '' for a in b['align']]
            made = ''.join(f'<{tag}{s}>{self.inline(c)}</{tag}>' for c, s in zip(cells, style))
            return f'{pad}  <tr>{made}</tr>'
        return [f'{pad}<table>', row(b['head'], 'th')] + [row(r, 'td') for r in b['rows']] + [f'{pad}</table>']

    def _list(self, b, pad):
        tag = b['t']
        start = f' start="{b["start"]}"' if tag == 'ol' and b['start'] != 1 else ''
        out = [f'{pad}<{tag}{start}>']
        for blocks in b['items']:
            if not b['loose'] and blocks and blocks[0]['t'] == 'p' and not _RE_ONLY_IMAGE.match(blocks[0]['text']):
                first = self._lines(self.inline(blocks[0]['text']), pad + '  ')      # a tight item: no <p> around it
                rest = self._render(blocks[1:], pad + '    ')
            else:
                first, rest = '', self._render(blocks, pad + '    ')
            if rest:
                out += [f'{pad}  <li>{first}'] + rest + [f'{pad}  </li>']
            else:
                out.append(f'{pad}  <li>{first}</li>')
        out.append(f'{pad}</{tag}>')
        return out

    def _steps(self, b, pad):
        """The list after `site:steps` is drawn as numbered cards: each item's bold start is the card's title."""
        out = [f'{pad}<div class="steps">']
        for blocks in b['items']:
            if len(blocks) != 1 or blocks[0]['t'] != 'p':
                self.fail(b, 'each step is one paragraph: "- **Title.** What happens."')
            m = _RE_STEP.match(blocks[0]['text'])
            if not m:
                self.fail(blocks[0], 'a step starts with its title in bold: "- **Title.** What happens."')
            title = self.inline(m.group(1).rstrip('.:'))
            text = self._lines(self.inline(m.group(2)), pad + '  ')
            out.append(f'{pad}  <div class="step"><h3>{title}</h3><p>{text}</p></div>')
        out.append(f'{pad}</div>')
        return out

    def toc_html(self, pad='    '):
        out = []
        for entry in self.toc:
            if entry[0] == 'group':
                out.append(f'{pad}<p>{esc(entry[1])}</p>')
            else:
                out.append(f'{pad}<a href="#{attr(entry[1])}">{esc(entry[2])}</a>')
        return '\n'.join(out)


def build_page(source, template, root=ROOT):
    """The finished HTML of one page: the Markdown at `source` inside the shell at `template`, both relative to the
    repository at `root`, whose site/ holds the pictures."""
    with open(os.path.join(root, *source.split('/')), encoding='utf-8') as f:
        text = f.read()
    with open(os.path.join(root, *template.split('/')), encoding='utf-8') as f:
        shell = f.read()
    for part in ('toc', 'content'):
        if '{{%s}}' % part not in shell:
            raise SiteError(f'{template}: no {{{{{part}}}}} placeholder')
    page = Page(text, source, os.path.join(root, 'site'), reserved=anchors(shell))
    notice = f'<!-- Generated from {source} by packaging/make_site.py. Edit the Markdown, then run the script. -->'
    parts = {'generated': notice, 'toc': page.toc_html(), 'content': page.content.strip('\n'), 'title': esc(page.title)}
    out = re.sub(r'\{\{(\w+)\}\}', lambda m: parts.get(m.group(1), m.group(0)), shell)
    return out.rstrip('\n') + '\n'


def anchors(page_html):
    """Every id on a page."""
    return set(re.findall(r'\bid="([^"]+)"', page_html))


# ====================================================================================== docs drift
# site/docs.html is written by hand, and so are docs/overview.md, install.md, command-line.md and features.md, which
# cover the same ground in other words. They cannot be generated from one another, so the check below compares the
# facts they all state. The list is data: packaging/site_templates/docs_facts.json.
FACTS_FILE = 'packaging/site_templates/docs_facts.json'
_SYSTEMS = (('Linux', r'\bLinux\b'), ('Windows', r'\bWindows\b'), ('macOS', r'\bmacOS\b|\bMac OS\b|\bOS X\b'))
_ARCHS = (('x86_64', r'\bx86[_-]64\b|\bamd64\b'), ('arm64', r'\barm64\b|\baarch64\b'))


def plain_text(text, is_html):
    """A page's words without its markup, on one line, so one pattern reads HTML and Markdown alike."""
    text = re.sub(r'<!--.*?-->', ' ', text, flags=re.S)
    if is_html:
        text = re.sub(r'<(script|style)\b.*?</\1>', ' ', text, flags=re.S)
    else:
        text = re.sub(r'(?<!!)\[([^\]]*)\]\([^)\s]*\)', r'\1', text)        # a link's text, not its address
        text = re.sub(r'[*`]', '', text)
    text = html.unescape(re.sub(r'<[^>]+>', ' ', text))
    return re.sub(r'\s+', ' ', text).strip()


def read_place(root, place):
    """The plain text of `file` or `file#section`, or None when the file or the section is not there. A section of an
    HTML page is named by its heading's id; a section of a Markdown file by the start of its heading."""
    path, _, anchor = place.partition('#')
    full = os.path.join(root, *path.split('/'))
    if not os.path.exists(full):
        return None
    with open(full, encoding='utf-8') as f:
        text = f.read()
    is_html = path.endswith(('.html', '.htm'))
    if not anchor:
        return plain_text(text, is_html)
    if is_html:
        m = re.search(r'<h([1-6])[^>]*\bid="%s"' % re.escape(anchor), text)
        if not m:
            return None
        end = re.compile(r'<h[1-%s][\s>]|</main>' % m.group(1)).search(text, m.end())
        return plain_text(text[m.start():end.start() if end else len(text)], True)
    out, level, fenced = [], 0, False
    for line in text.split('\n'):
        fenced ^= line.startswith('```')
        m = None if fenced else _RE_HEADING.match(line)
        if m and level and len(m.group(1)) <= level:
            break
        if m and not level and (m.group(2) or '').strip().lower().startswith(anchor.lower()):
            level = len(m.group(1))
        if level:
            out.append(line)
    return plain_text('\n'.join(out), False) if level else None


def _platforms(text):
    """The systems a text says Vantage is offered for, e.g. "Linux (arm64, x86_64)". A system named in a sentence that
    denies it ("no Windows or macOS downloads") does not count."""
    offered = set()
    for sentence in re.split(r'(?<=[.;:!?])\s+|\s\|\s', text):
        denied = re.search(r'\b(?:no|not|never|nor|neither|without|withdrawn)\b', sentence, re.I)
        offered |= {name for name, pattern in _SYSTEMS
                    if re.search(pattern, sentence) and not (denied and name != 'Linux')}
    if not offered:
        return None
    archs = sorted(name for name, pattern in _ARCHS if re.search(pattern, text))
    return ', '.join(sorted(offered)) + (f' ({", ".join(archs)})' if archs else '')


def _truth(root, name):
    """What the code says, for the facts that have one source of truth."""
    if name == 'version':
        path, pattern = os.path.join(root, 'vantage', '__init__.py'), r'^__version__\s*=\s*[\'"]([^\'"]+)[\'"]'
    elif name == 'python':
        path, pattern = os.path.join(root, 'pyproject.toml'), r'^requires-python\s*=\s*[\'"]>=\s*([\d.]+)[\'"]'
    else:
        raise SiteError(f'docs_facts.json: unknown source of truth "{name}" (there are: version, python)')
    with open(path, encoding='utf-8') as f:
        m = re.search(pattern, f.read(), re.M)
    return m.group(1) if m else None


def read_facts(root=ROOT, facts_file=None):
    """(facts, known): every tracked fact as each place states it, [{'id', 'what', 'kind', 'truth', 'source',
    'values': {place: value}}], and the accepted differences. A value is a string, a set of strings for kind "set",
    or None when the place is missing or does not state the fact."""
    with open(facts_file or os.path.join(root, *FACTS_FILE.split('/')), encoding='utf-8') as f:
        spec = json.load(f)
    out = []
    for fact in spec['facts']:
        kind, values = fact.get('kind', 'value'), {}
        pattern = re.compile(fact['pattern']) if 'pattern' in fact else None
        for place in fact['places']:
            text = read_place(root, place)
            if text is None:
                values[place] = None
            elif kind == 'platform':
                values[place] = _platforms(text)
            else:
                found = {m.group(m.lastindex or 0) for m in pattern.finditer(text)}
                values[place] = found if kind == 'set' else (' / '.join(sorted(found)) or None)
        out.append({'id': fact['id'], 'what': fact.get('what', ''), 'kind': kind, 'values': values,
                    'truth': _truth(root, fact['equals']) if 'equals' in fact else None,
                    'source': fact.get('equals')})
    return out, spec.get('known', [])


def docs_drift(root=ROOT, facts_file=None):
    """The tracked facts on which the documents disagree, one line each for a person; empty when they agree.
    A difference listed under "known" in docs_facts.json, with the value it has there, is accepted."""
    facts, known = read_facts(root, facts_file)
    accepted = {(k['fact'], k['place'], k['value']) for k in known}
    out = []
    for fact in facts:
        name, values, what = fact['id'], fact['values'], f' ({fact["what"]})' if fact['what'] else ''
        if fact['kind'] == 'set':
            stated = {p: v for p, v in values.items() if v}
            everything = set().union(*stated.values()) if stated else set()
            for place, have in stated.items():
                missing = sorted(x for x in everything - have if (name, place, x) not in accepted)
                if missing:
                    out.append(f'{name}: {place} does not name {", ".join(missing)}, which '
                               f'{" and ".join(p for p in stated if p != place)} does{what}')
            continue
        stated = {p: v for p, v in values.items() if v is not None and (name, p, v) not in accepted}
        if fact['truth'] is not None:
            out += [f'{name}: {place} says {value}, but the {fact["source"]} is {fact["truth"]}{what}'
                    for place, value in stated.items() if value != fact['truth']]
        elif len(set(stated.values())) > 1:
            out.append(f'{name}: ' + '; '.join(f'{p} says {v}' for p, v in stated.items()) + what)
    return out


def facts_table(root=ROOT, facts_file=None):
    """What `--facts` prints: every tracked fact, place by place."""
    facts, known = read_facts(root, facts_file)
    accepted = {(k['fact'], k['place'], k['value']): k.get('reason', '') for k in known}
    out = []
    for fact in facts:
        truth = f' [the {fact["source"]}: {fact["truth"]}]' if fact['source'] else ''
        out.append(f'{fact["id"]}: {fact["what"]}{truth}')
        union = set().union(*(v for v in fact['values'].values() if isinstance(v, set)))
        for place, value in fact['values'].items():
            if not value:
                shown = 'not stated'
            elif isinstance(value, set):
                lacks = sorted(union - value)
                shown = f'{len(value)} named' + (f', without {", ".join(lacks)}' if lacks else '')
            else:
                shown = value
                if (fact['id'], place, value) in accepted:
                    shown += f'   (known difference: {accepted[(fact["id"], place, value)]})'
            out.append(f'    {place:58s} {shown}')
    return out


# ====================================================================================== command line
def stale_pages(root=ROOT):
    """[(output, built text, text on disk or None)] for each generated page that differs from what is on disk."""
    out = []
    for source, template, dest in PAGES:
        built = build_page(source, template, root)
        path = os.path.join(root, dest)
        current = None
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                current = f.read()
        if current != built:
            out.append((dest, built, current))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Build the website pages written in Markdown; check the docs for drift.')
    ap.add_argument('--check', action='store_true',
                    help='write nothing; exit 1 when a generated page is out of date or the docs disagree on a fact')
    ap.add_argument('--facts', action='store_true', help='print the tracked facts, place by place, and exit')
    ap.add_argument('--root', default=ROOT, help=argparse.SUPPRESS)        # another checkout, for the tests
    args = ap.parse_args(argv)
    try:
        if args.facts:
            print('\n'.join(facts_table(args.root)))
            return 0
        stale = stale_pages(args.root)
        drift = docs_drift(args.root) if args.check else []
    except SiteError as e:
        print(f'make_site: {e}', file=sys.stderr)
        return 2
    for dest, built, current in stale:
        if not args.check:
            with open(os.path.join(args.root, dest), 'w', encoding='utf-8', newline='\n') as f:
                f.write(built)
            print(f'wrote {dest}')
            continue
        print(f'{dest} is out of date: run python3 packaging/make_site.py')
        diff = difflib.unified_diff((current or '').split('\n'), built.split('\n'), dest, 'generated', n=0, lineterm='')
        for k, line in enumerate(diff):
            if k >= 12:
                print('  …')
                break
            print('  ' + line[:160])
    if not stale:
        print('the generated pages are up to date' if args.check else 'nothing to write: the pages are up to date')
    if drift:
        print('the documents disagree (fix the one that is wrong, or record an accepted difference in '
              'packaging/site_templates/docs_facts.json):')
        print('\n'.join('  ' + line for line in drift))
    elif args.check:
        print('the tracked facts agree')
    return 1 if args.check and (stale or drift) else 0


if __name__ == '__main__':
    sys.exit(main())
