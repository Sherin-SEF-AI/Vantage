"""One source for the documentation (packaging/make_site.py): the Markdown converter, the guide page built from
docs/user-guide.md (anchors, contents, figures, links), `--check` and its exit codes, and the drift check that
compares the facts site/docs.html and the Markdown in docs/ both state. The tests marked `release` read the
repository's own documents: they fail when the documents are out of step with each other, not on a code change."""
import glob
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib
from html.parser import HTMLParser

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE_URL = 'https://sherin-sef-ai.github.io/Vantage/'
REPO_URL = 'https://github.com/Sherin-SEF-AI/Vantage/blob/main/'


def _module():
    path = os.path.join(ROOT, 'packaging', 'make_site.py')
    spec = importlib.util.spec_from_file_location('_vantage_packaging_make_site', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _module()


def _text(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as fh:
        return fh.read()


def _page(markdown, site_dir=None):
    return M.Page(markdown, 'docs/user-guide.md', site_dir)


def _body(markdown, site_dir=None):
    """The rendered article with its indentation folded, so a test reads it as plain lines."""
    return re.sub(r'\s*\n\s*', '\n', _page(markdown, site_dir).content).strip()


# ======================================================================================= the converter: blocks
def test_headings_paragraphs_and_the_intro():
    out = _body('# Title\n\nFirst paragraph,\nwrapped.\n\nSecond.\n\n### Small `code` heading ###\n\nText.')
    assert out.split('\n')[0] == '<h1>Title</h1>'
    assert '<p class="intro">First paragraph,\nwrapped.</p>' in out          # only the paragraph under the title
    assert '<p>Second.</p>' in out
    assert '<h3>Small <code>code</code> heading</h3>' in out
    assert _page('# Title\n\ntext').title == 'Title'


def test_bullet_and_numbered_lists_nest_and_follow_a_paragraph_without_a_blank_line():
    out = _body('The page writes:\n- a cut list;\n- a BOM,\n  on two lines;\n\n'
                '1. one\n1. two\n   - inner **bold**\n   - more\n1. three')
    assert '<p>The page writes:</p>\n<ul>\n<li>a cut list;</li>\n<li>a BOM,\non two lines;</li>\n</ul>' in out
    assert ('<ol>\n<li>one</li>\n<li>two\n<ul>\n<li>inner <b>bold</b></li>\n<li>more</li>\n</ul>\n</li>\n'
            '<li>three</li>\n</ol>') in out


def test_a_list_with_blank_lines_between_items_keeps_its_paragraphs_and_a_start_number_is_kept():
    out = _body('3. first\n\n   more of the first\n\n4. second')
    assert out == ('<ol start="3">\n<li>\n<p>first</p>\n<p>more of the first</p>\n</li>\n'
                   '<li>\n<p>second</p>\n</li>\n</ol>')
    assert '<ol>' in _body('1. a\n2. b') and 'start=' not in _body('1. a\n2. b')


def test_a_number_other_than_one_does_not_cut_a_paragraph():
    assert _body('It was measured in\n2026. Then it changed.') == '<p>It was measured in\n2026. Then it changed.</p>'


def test_tables_with_code_escaped_pipes_and_alignment():
    out = _body('| Tag | Where |  n |\n|---|:-:|--:|\n| `F` | front \\| grille | 1 |\n| `ML`, `MR` | mirrors |')
    centre, right = ' style="text-align:center"', ' style="text-align:right"'
    assert f'<tr><th>Tag</th><th{centre}>Where</th><th{right}>n</th></tr>' in out
    assert f'<tr><td><code>F</code></td><td{centre}>front | grille</td><td{right}>1</td></tr>' in out
    assert f'<td><code>ML</code>, <code>MR</code></td><td{centre}>mirrors</td><td{right}></td>' in out
    assert _body('a | b\n\nnot a table') == '<p>a | b</p>\n<p>not a table</p>'       # no rule under it: text


def test_fenced_code_is_kept_verbatim_and_escaped():
    out = _page('```bash\ntar xf a.tar.gz && cd a/   # <dir> & more\n\n  indented *not bold*\n```\n\n'
                '~~~\n# not a heading\n~~~').content
    assert ('<pre><code>tar xf a.tar.gz &amp;&amp; cd a/   # &lt;dir&gt; &amp; more\n\n'
            '  indented *not bold*</code></pre>') in out
    assert '<pre><code># not a heading</code></pre>' in out
    assert '<h1' not in out


def test_raw_html_blocks_pass_through_and_comments_are_left_out():
    out = _body('<div class="x">\n<b>kept</b> *as is*\n</div>\n\n<!-- a note\nto authors -->\n\nAfter.\n\n---')
    assert out == '<div class="x">\n<b>kept</b> *as is*\n</div>\n<p>After.</p>\n<hr>'


def test_block_quotes_become_callouts():
    assert _body('> **Try it.** Press <kbd>P</kbd>.\n> And look.') == \
        '<div class="callout"><p><b>Try it.</b> Press <kbd>P</kbd>.\nAnd look.</p></div>'
    out = _body('> [!WARNING]\n> Glass is opaque.\n>\n> - mount it outside')
    assert out.startswith('<div class="callout warn">\n<p>Glass is opaque.</p>\n<ul>') and out.endswith('</div>')
    assert _body('> [!NOTE]\n> Plain.') == '<div class="callout"><p>Plain.</p></div>'


# ======================================================================================= the converter: inline
@pytest.mark.parametrize('src, want', [
    ('**bold** and *italic* and ***both***', '<b>bold</b> and <i>italic</i> and <b><i>both</i></b>'),
    ('*Camera views with **Suggest seams**, and the bowl.*',
     '<i>Camera views with <b>Suggest seams</b>, and the bowl.</i>'),
    ('`--formats a,b` writes `<out>/x_y.json` & more',
     '<code>--formats a,b</code> writes <code>&lt;out&gt;/x_y.json</code> &amp; more'),
    ("`'*_pct=0.1%'` and *.yaml stay", "<code>'*_pct=0.1%'</code> and *.yaml stay"),
    ('snake_case_name and vantage_summary.json, _really_ and __very__',
     'snake_case_name and vantage_summary.json, <i>really</i> and <b>very</b>'),
    ('5 * 3 * 2 and a < b > c', '5 * 3 * 2 and a &lt; b &gt; c'),
    ('<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>', '<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>'),
    ('<kbd>Ctrl</kbd>+<kbd>&#96;</kbd> and 3&nbsp;m and R&D',
     '<kbd>Ctrl</kbd>+<kbd>&#96;</kbd> and 3&nbsp;m and R&amp;D'),
    ('--aim <target> writes <br> and <span class="x">y</span>',          # a placeholder is text, not a tag
     '--aim &lt;target&gt; writes <br> and <span class="x">y</span>'),
    ('a lone ` backtick and \\*no emphasis\\*', 'a lone ` backtick and *no emphasis*'),
    ('``a ` b`` and `` `x` ``', '<code>a ` b</code> and <code>`x`</code>'),
    ('[the **docs**](docs.html#batch "Batch") and <https://example.org/a?b=1&c=2>',
     '<a href="docs.html#batch" title="Batch">the <b>docs</b></a> and '
     '<a href="https://example.org/a?b=1&amp;c=2">https://example.org/a?b=1&amp;c=2</a>'),
    ('[a (b)](https://example.org/x_(y)) [not a link] (text)',
     '<a href="https://example.org/x_(y)">a (b)</a> [not a link] (text)'),
    ('line one  \nline two', 'line one<br>\nline two'),
])
def test_inline_markdown(src, want):
    assert M.Inline()(src) == want


def test_links_are_rewritten_for_the_site():
    page = _page('# T\n\n<!-- site:section t-open | 1 · Open -->\n## Tutorial 1 · Open the sample\n\n'
                 f'[a]({SITE_URL}docs.html#install) [b]({SITE_URL}) [c](command-line.md#batch-mode) [d](../README.md) '
                 '[e](#tutorial-1--open-the-sample) [f](user-guide.md#tutorial-1--open-the-sample) [g](#t-open) '
                 '[h](https://github.com/x) [i](mailto:a@b.c) [j](methods.html#lens) [k](./#download)')
    hrefs = {name: href for href, name in re.findall(r'<a href="([^"]+)">(\w)</a>', page.content)}
    assert hrefs == {
        'a': 'docs.html#install', 'b': './',
        'c': REPO_URL + 'docs/command-line.md#batch-mode', 'd': REPO_URL + 'README.md',
        'e': '#t-open', 'f': '#t-open', 'g': '#t-open',          # GitHub's anchor of a heading becomes the site's id
        'h': 'https://github.com/x', 'i': 'mailto:a@b.c', 'j': 'methods.html#lens', 'k': './#download'}


class _Balance(HTMLParser):
    """Counts the tags that close something other than what is open."""
    VOID = {'br', 'img', 'hr', 'wbr', 'col', 'source'}

    def __init__(self):
        super().__init__()
        self.open, self.wrong = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if self.open and self.open[-1] == tag:
            self.open.pop()
        else:
            self.wrong.append((tag, self.getpos()))


@pytest.mark.release
@pytest.mark.parametrize('name', sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, 'docs', '*.md'))))
def test_every_markdown_document_converts_to_well_formed_html(name):
    """Other documents are not built into the site today, but whatever an author writes in one must convert: a
    section moved into the guide from another file may not break the page."""
    page = M.Page(_text('docs', name), f'docs/{name}')
    check = _Balance()
    check.feed(page.content)
    assert not check.wrong and not check.open
    prose = re.sub(r'<pre>.*?</pre>|<code>.*?</code>', '', page.content, flags=re.S)
    assert not re.findall(r'\*\*\w|\]\(|^#{1,6} |^```', prose, flags=re.M)           # no Markdown left unconverted
    assert len(page.ids) == len(set(page.ids)) and page.title


# ======================================================================================= directives, anchors, contents
def test_sections_get_their_anchor_and_the_contents_their_groups():
    page = _page('# Guide\n\nIntro.\n\n<!-- site:toc-group Start here -->\n\n<!-- site:section what -->\n'
                 '## What it is for\n\nx\n\n<!-- site:toc-group Tutorial: the sample -->\n'
                 '<!-- site:section t-open | 1 · Open the sample -->\n## Tutorial 1 · Open the sample\n\n'
                 '<!-- site:section deep -->\n### A named subsection\n\n### An unnamed one\n\n'
                 '## A new section & nobody named it\n\ny')
    assert '<h2 id="what">What it is for</h2>' in page.content
    assert '<h2 id="t-open">Tutorial 1 · Open the sample</h2>' in page.content
    assert '<h3 id="deep">A named subsection</h3>' in page.content and '<h3>An unnamed one</h3>' in page.content
    new = 'a-new-section--nobody-named-it'                                   # GitHub's anchor for that heading
    assert f'<h2 id="{new}">A new section &amp; nobody named it</h2>' in page.content
    assert page.toc_html('').split('\n') == [
        '<p>Start here</p>', '<a href="#what">What it is for</a>', '<p>Tutorial: the sample</p>',
        '<a href="#t-open">1 · Open the sample</a>', f'<a href="#{new}">A new section &amp; nobody named it</a>']
    assert 'site:' not in page.content


def test_an_id_of_the_page_around_the_text_cannot_be_taken():
    page = M.Page('## Doc\n\nx', 'docs/user-guide.md', reserved={'doc'})           # <main id="doc"> in the shell
    assert '<h2 id="doc-x">Doc</h2>' in page.content and '<a href="#doc-x">Doc</a>' in page.toc_html()
    with pytest.raises(M.SiteError) as e:
        M.Page('<!-- site:section doc -->\n## Anything', 'docs/user-guide.md', reserved={'doc'})
    assert 'the id "doc" is already used by the page around the text' in str(e.value)
    assert {'doc', 'nav-links'} <= M.anchors(_text('packaging', 'site_templates', 'guide.html'))


def test_the_steps_list_is_drawn_as_cards():
    out = _body('<!-- site:steps -->\n- **Vehicle.** Import the body,\n  set the wheels.\n- **Rig.** Place `cameras`.')
    assert out == ('<div class="steps">\n'
                   '<div class="step"><h3>Vehicle</h3><p>Import the body,\nset the wheels.</p></div>\n'
                   '<div class="step"><h3>Rig</h3><p>Place <code>cameras</code>.</p></div>\n</div>')


@pytest.mark.parametrize('markdown, says', [
    ('<!-- site:section a -->\n## One\n\n<!-- site:section a -->\n## Two', 'already used on line 2'),
    ('<!-- site:section a -->\n\nA paragraph.', 'must be followed by a heading'),
    ('<!-- site:section two words -->\n## One', 'needs an id'),
    ('<!-- site:steps -->\n\nA paragraph.', 'site:steps must be followed by a list'),
    ('<!-- site:steps -->\n- no bold title', 'a step starts with its title in bold'),
    ('<!-- site:sectoin a -->\n## One', 'unknown directive site:sectoin'),
])
def test_a_mistake_in_a_directive_names_the_file_and_line(markdown, says):
    with pytest.raises(M.SiteError) as e:
        _page(markdown)
    assert says in str(e.value) and str(e.value).startswith('docs/user-guide.md:')


# ======================================================================================= images and figures
def _png(path, w, h):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    raw = b''.join(b'\x00' + b'\x00\x00\x00' * w for _ in range(h))
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def test_image_sizes_are_read_from_the_files(tmp_path):
    _png(tmp_path / 'a.png', 31, 17)
    assert M.image_size(str(tmp_path / 'a.png')) == (31, 17)
    (tmp_path / 'b.gif').write_bytes(b'GIF89a' + struct.pack('<HH', 640, 360) + b'\x00' * 20)
    assert M.image_size(str(tmp_path / 'b.gif')) == (640, 360)
    jpeg = (b'\xff\xd8' + b'\xff\xe0' + struct.pack('>H', 16) + b'JFIF\x00' + b'\x00' * 9      # an APP0 segment first
            + b'\xff\xdb' + struct.pack('>H', 4) + b'\x00\x00'
            + b'\xff\xc0' + struct.pack('>HBHH', 11, 8, 900, 1600) + b'\x03\x00\x00\x00' + b'\xff\xd9')
    (tmp_path / 'c.jpg').write_bytes(jpeg)
    assert M.image_size(str(tmp_path / 'c.jpg')) == (1600, 900)
    (tmp_path / 'd.jpg').write_bytes(b'not an image')
    assert M.image_size(str(tmp_path / 'd.jpg')) is None and M.image_size(str(tmp_path / 'missing.png')) is None
    assert M.image_size(os.path.join(ROOT, 'site', 'media', 'window.jpg')) == (1600, 900)      # a real one


def test_an_image_and_its_italic_caption_make_a_figure(tmp_path):
    os.makedirs(tmp_path / 'media')
    _png(tmp_path / 'media' / 'window.png', 160, 90)
    site = str(tmp_path)
    out = _body(f'![The "main" window]({SITE_URL}media/window.png)\n\n'
                '*The main window with **the sample** open.*\n\nNext.', site)
    assert out == ('<figure><div class="frame natural"><img src="media/window.png" alt="The &quot;main&quot; window" '
                   'loading="lazy" width="160" height="90"></div>\n'
                   '<figcaption>The main window with <b>the sample</b> open.</figcaption></figure>\n<p>Next.</p>')
    out = _body('![alt](media/none.png)\n\n*one* and *two* are a sentence.', site)
    assert out == ('<figure><div class="frame natural"><img src="media/none.png" alt="alt" loading="lazy"></div>'
                   '</figure>\n<p><i>one</i> and <i>two</i> are a sentence.</p>')
    assert _body('See ![x](media/window.png) here.', site) == \
        '<p>See <img src="media/window.png" alt="x" loading="lazy" width="160" height="90"> here.</p>'


# ======================================================================================= the guide page
GUIDE_ANCHORS = ('what setup flow t-open t-move t-read t-edit t-seams t-variants t-robust t-sensors t-studies t-reqs '
                 't-build t-calib t-handover own f-design f-studies f-surround f-calib f-sim f-ai f-auto recipes exit '
                 'keys next').split()        # the anchors guide.html had when written by hand: links depend on them


@pytest.mark.release
def test_the_guide_on_disk_is_what_the_markdown_builds():
    assert M.stale_pages() == [], 'site/guide.html is out of date: run python3 packaging/make_site.py'
    page = _text('site', 'guide.html')
    assert page.startswith('<!doctype html>\n<!-- Generated from docs/user-guide.md by packaging/make_site.py.')
    assert '{{' not in page and 'site:' not in page
    assert page.count('<h1>') == 1 and '<p class="intro">This guide teaches Vantage by using it.' in page
    assert '<a href="guide.html" aria-current="page">Guide</a>' in page and page.rstrip().endswith('</html>')


@pytest.mark.release
def test_the_guide_keeps_every_anchor_it_had_and_its_contents_list_every_section():
    page = _text('site', 'guide.html')
    ids = re.findall(r'\bid="([^"]+)"', page)
    assert len(ids) == len(set(ids)), 'an id is used twice'
    assert not [a for a in GUIDE_ANCHORS if a not in ids]
    toc = page[page.index('<aside class="toc"'):page.index('</aside>')]
    sections = re.findall(r'<h2 id="([^"]+)">', page)
    assert re.findall(r'<a href="#([^"]+)">', toc) == sections and len(sections) >= len(GUIDE_ANCHORS)
    assert re.findall(r'<p>(.*?)</p>', toc) == ['Start here', 'Tutorial: the sample rig', 'Your own vehicle',
                                                'Every feature', 'Reference']
    assert '<a href="#t-open">1 · Open the sample</a>' in toc
    assert '<h2 id="t-open">Tutorial 1 · Open the sample</h2>' in page


def _links_to(page_name):
    """{anchor: [files]} for every link to page_name#anchor in the website's pages and the Markdown documents."""
    out = {}
    files = glob.glob(os.path.join(ROOT, 'site', '*.html')) + glob.glob(os.path.join(ROOT, 'docs', '*.md')) \
        + [os.path.join(ROOT, 'README.md')]
    link = re.compile(r'(?<![\w/.-])(?:%s)?%s#([A-Za-z][\w.-]*)' % (re.escape(SITE_URL), re.escape(page_name)))
    for path in sorted(files):
        with open(path, encoding='utf-8') as fh:
            text = fh.read()
        found = link.findall(text)
        if os.path.basename(path) == page_name:
            found += re.findall(r'href="#([^"]+)"', text)                    # the page's links to itself
        for anchor in found:
            out.setdefault(anchor, []).append(os.path.relpath(path, ROOT))
    return out


@pytest.mark.release
def test_every_link_to_a_guide_anchor_finds_it():
    ids = M.anchors(_text('site', 'guide.html'))
    links = _links_to('guide.html')
    assert len(links) >= len(GUIDE_ANCHORS)          # at least the page's own contents
    assert {a: f for a, f in links.items() if a not in ids} == {}


@pytest.mark.release
def test_every_link_from_the_guide_to_the_docs_and_the_methods_finds_its_anchor():
    guide = _text('site', 'guide.html')
    for name in ('docs.html', 'methods.html'):
        ids = M.anchors(_text('site', name))
        wanted = set(re.findall(r'href="%s#([^"]+)"' % re.escape(name), guide))
        assert not sorted(wanted - ids), name
        assert wanted or name != 'docs.html'             # every feature's Reference link goes to the docs
    assert set(re.findall(r'href="\./#([^"]+)"', guide)) <= M.anchors(_text('site', 'index.html'))
    for src in re.findall(r'<img src="([^"]+)"', guide):                     # and every picture is in site/
        assert os.path.exists(os.path.join(ROOT, 'site', *src.split('/'))), src
    figure = (r'<figure><div class="frame natural"><img src="media/[\w-]+\.jpg" alt="[^"]+" loading="lazy" '
              r'width="\d+" height="\d+"></div>\s*<figcaption>')
    assert len(re.findall(figure, guide)) >= 11


@pytest.mark.release
def test_the_markdown_source_reads_cleanly_on_github():
    md = _text('docs', 'user-guide.md')
    assert md.startswith('<!-- The source of the website\'s guide') and 'Generated from site/guide.html' not in md
    prose = re.sub(r'```.*?```', '', md, flags=re.S)
    assert '<kbd>`</kbd>' not in prose               # a lone backtick opens a code span on GitHub: it is written &#96;
    assert not re.findall(r'^<(?:p|ul|li|h\d|div)\b', prose, flags=re.M)     # the guide is Markdown, not pasted HTML
    assert '```html' not in md


# ======================================================================================= --check and idempotence
# These tests work on a small repository of their own, so they test the script and not the state of the documents.
MINI_GUIDE = '''<!-- the guide's source -->

# How to use it

The intro.

<!-- site:toc-group Start here -->

<!-- site:section setup -->
## Install and check

Released for Linux only (x86_64, and arm64). From source, Python 3.10 or later. See
[the docs](https://sherin-sef-ai.github.io/Vantage/docs.html#install).

<!-- site:section recipes -->
## Recipes

`vantage --analyse out.json`
'''
MINI_DOCS_HTML = '''<main class="doc" id="doc"><h1>Using it</h1>
<h2 id="install">Install</h2><p>Released for Linux only (x86_64, and arm64); there are no Windows or macOS
downloads. From source, with Python 3.10 or later. Tagging a version (<code>v1.2.3</code>) builds it.</p>
<h3 id="camera-library">Camera library</h3><p>The library holds 36 camera modules with 52 lenses.</p>
<h2 id="batch">Batch mode</h2><p><code>--analyse FILE</code>, <code>--export DIR</code></p>
</main>'''
MINI_FILES = {
    'docs/user-guide.md': MINI_GUIDE,
    'docs/install.md': '# Installing\n\nFor **Linux only**: x86_64, and arm64. There are no Windows or macOS '
                       'downloads; build it.\n\nWith Python 3.10 or later. Tag a version (`git tag v1.2.3`).\n',
    'docs/overview.md': '# Overview\n\n## 5.3 Camera modules and lenses\n\nThe library holds 36 camera modules and '
                        '52 lenses.\n\n## 6. Next\n\n99 camera modules and 1 lenses are not in this section.\n',
    'docs/command-line.md': '# Command line\n\n## Batch mode (no window)\n\n`--analyse FILE` and `--export DIR`.\n\n'
                            '## Other\n\n`--elsewhere` is in another section.\n',
    'site/docs.html': MINI_DOCS_HTML,
    'vantage/__init__.py': '__version__ = "1.2.3"\n',
    'pyproject.toml': '[project]\nrequires-python = ">=3.10"\n',
    'packaging/site_templates/docs_facts.json': json.dumps({'facts': [
        {'id': 'version', 'what': 'the current release', 'equals': 'version',
         'pattern': r'(?:git tag v|Tagging a version \(\s*v)(\d+\.\d+\.\d+)',
         'places': ['site/docs.html#install', 'docs/install.md', 'docs/missing.md']},
        {'id': 'python', 'equals': 'python', 'pattern': r'Python (3\.\d+) or later',
         'places': ['site/docs.html#install', 'docs/install.md', 'docs/user-guide.md#Install and check']},
        {'id': 'platform', 'kind': 'platform',
         'places': ['site/docs.html#install', 'docs/install.md', 'docs/user-guide.md#Install and check']},
        {'id': 'batch-options', 'what': 'the options of batch mode', 'kind': 'set',
         'pattern': r'(?<![\w-])--[a-z][a-z0-9-]*[a-z0-9]',
         'places': ['site/docs.html#batch', 'docs/command-line.md#Batch mode']},
        {'id': 'camera-modules', 'what': 'camera modules in the library',
         'pattern': r'\b(\d+) camera modules (?:with|and) \d+ lenses',
         'places': ['site/docs.html#camera-library', 'docs/overview.md#5.3 Camera modules']},
    ], 'known': []}),
}


@pytest.fixture
def mini(tmp_path):
    """A small repository with a built guide and documents that agree: its path."""
    root = str(tmp_path / 'repo')
    for name, text in MINI_FILES.items():
        path = os.path.join(root, *name.split('/'))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(text)
    shutil.copy(os.path.join(ROOT, 'packaging', 'site_templates', 'guide.html'),
                os.path.join(root, 'packaging', 'site_templates', 'guide.html'))
    assert M.main(['--root', root]) == 0
    return root


def _edit(root, name, old, new):
    path = os.path.join(root, *name.split('/'))
    with open(path, encoding='utf-8') as fh:
        text = fh.read()
    assert old in text, (name, old)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(text.replace(old, new, 1))


def _guide(root):
    with open(os.path.join(root, 'site', 'guide.html'), encoding='utf-8') as fh:
        return fh.read()


def test_check_fails_when_the_page_is_out_of_date_and_building_twice_changes_nothing(mini, capsys):
    built = _guide(mini)
    assert built.startswith('<!doctype html>\n<!-- Generated from docs/user-guide.md by packaging/make_site.py.')
    assert '<h1>How to use it</h1>\n    <p class="intro">The intro.</p>' in built
    assert ('    <p>Start here</p>\n    <a href="#setup">Install and check</a>\n'
            '    <a href="#recipes">Recipes</a>') in built
    assert '<a href="docs.html#install">the docs</a>' in built and '{{' not in built
    assert M.main(['--check', '--root', mini]) == 0
    said = capsys.readouterr().out
    assert 'the generated pages are up to date' in said and 'the tracked facts agree' in said
    _edit(mini, 'docs/user-guide.md', '## Recipes\n',
          '## Recipes\n\nA sentence only the Markdown has.\n\n## A brand new section\n')
    assert M.main(['--check', '--root', mini]) == 1                          # out of date, and nothing written
    said = capsys.readouterr().out
    assert 'site/guide.html is out of date: run python3 packaging/make_site.py' in said and 'A sentence only' in said
    assert _guide(mini) == built
    assert M.main(['--root', mini]) == 0 and 'wrote site/guide.html' in capsys.readouterr().out
    rebuilt = _guide(mini)
    assert '<p>A sentence only the Markdown has.</p>' in rebuilt
    assert '<h2 id="a-brand-new-section">A brand new section</h2>' in rebuilt
    assert '<a href="#a-brand-new-section">A brand new section</a>' in rebuilt          # and it is in the contents
    assert M.main(['--root', mini]) == 0 and 'nothing to write' in capsys.readouterr().out       # idempotent
    assert _guide(mini) == rebuilt
    assert M.main(['--check', '--root', mini]) == 0
    os.remove(os.path.join(mini, 'site', 'guide.html'))                      # a page never built is out of date too
    assert M.main(['--check', '--root', mini]) == 1


def test_a_mistake_in_the_markdown_fails_the_check_with_its_line(mini, capsys):
    _edit(mini, 'docs/user-guide.md', '<!-- site:section recipes -->', '<!-- site:section setup -->')
    assert M.main(['--check', '--root', mini]) == 2
    assert re.search(r'docs/user-guide\.md:15: the id "setup" is already used on line 10', capsys.readouterr().err)
    _edit(mini, 'docs/user-guide.md', '<!-- site:section setup -->\n## Recipes',
          '<!-- site:section doc -->\n## Recipes')
    assert M.main(['--root', mini]) == 2                                     # <main id="doc"> is the template's
    assert 'the id "doc" is already used by the page around the text' in capsys.readouterr().err
    _edit(mini, 'packaging/site_templates/guide.html', '{{toc}}', '')
    assert M.main(['--root', mini]) == 2 and 'guide.html: no {{toc}} placeholder' in capsys.readouterr().err


@pytest.mark.subprocess
def test_the_script_runs_with_nothing_but_python(mini):
    """The website's workflow runs it before anything is installed: standard library only."""
    script = os.path.join(ROOT, 'packaging', 'make_site.py')
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}

    def run(*args):
        return subprocess.run([sys.executable, '-I', script, *args, '--root', mini], capture_output=True, text=True,
                              timeout=120, env=env, cwd=os.path.dirname(mini))

    done = run('--check')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'the generated pages are up to date' in done.stdout and 'the tracked facts agree' in done.stdout
    _edit(mini, 'docs/user-guide.md', 'The intro.', 'Another intro.')
    done = run('--check')
    assert done.returncode == 1 and 'site/guide.html is out of date' in done.stdout
    done = run('--facts')
    assert done.returncode == 0 and 'batch-options: the options of batch mode' in done.stdout
    imported = set(re.findall(r'^(?:import|from) ([\w.]+)', _text('packaging', 'make_site.py'), flags=re.M))
    assert imported <= {'__future__', 'argparse', 'difflib', 'html', 'json', 'os', 'posixpath', 're', 'struct', 'sys'}


# ======================================================================================= the docs drift check
@pytest.mark.release
def test_the_documents_agree_on_the_tracked_facts_today():
    """site/docs.html against the Markdown in docs/. When this fails, a document says something another does not:
    correct the one that is wrong (python3 packaging/make_site.py --facts shows what each says)."""
    assert M.docs_drift() == []


@pytest.mark.release
def test_every_tracked_fact_is_live():
    facts, known = M.read_facts()
    by_id = {f['id']: f for f in facts}
    assert {'version', 'python', 'platform', 'batch-options', 'mcp-tools', 'camera-modules',
            'validation-checks'} <= set(by_id)
    for fact in facts:                               # stated in two places or more, and every place is there
        assert len([p for p, v in fact['values'].items() if v]) >= 2, fact['id']
        for place in fact['values']:
            assert M.read_place(ROOT, place) is not None, f'{fact["id"]}: no such file or section: {place}'
    from_code = {f['id']: f['truth'] for f in facts if f['source']}
    assert re.fullmatch(r'\d+\.\d+\.\d+', from_code['version']) and from_code['python'] == '3.10'
    assert by_id['platform']['values']['site/docs.html#install'] == 'Linux (arm64, x86_64)'
    assert len(by_id['batch-options']['values']['site/docs.html#batch']) > 150
    for k in known:                                  # an accepted difference says why, and names a tracked place
        assert k['reason'] and k['place'] in by_id[k['fact']]['values'], k


def test_sections_are_read_by_id_and_by_heading(tmp_path):
    root = str(tmp_path)
    os.makedirs(tmp_path / 'docs')
    (tmp_path / 'a.html').write_text(
        '<main><h2 id="one">One</h2><p>36 <b>camera</b> modules</p><h3 id="in">Inner</h3><p>x &amp; y</p>'
        '<h2 id="two">Two</h2><p>later</p></main><footer>foot</footer>', encoding='utf-8')
    assert M.read_place(root, 'a.html#one') == 'One 36 camera modules Inner x & y'
    assert M.read_place(root, 'a.html#in') == 'Inner x & y'
    assert M.read_place(root, 'a.html#two') == 'Two later'
    assert M.read_place(root, 'a.html#three') is None and M.read_place(root, 'b.html') is None
    (tmp_path / 'docs' / 'a.md').write_text(
        '# T\n\n## 5.3 Camera modules and lenses\n\n**36** `camera` [modules](x.md)\n\n'
        '```\n## not a heading\n```\n\n### Inner\n\ny\n\n## Next\n\nz\n', encoding='utf-8')
    assert M.read_place(root, 'docs/a.md#5.3 Camera modules') == \
        '## 5.3 Camera modules and lenses 36 camera modules ## not a heading ### Inner y'
    assert M.read_place(root, 'docs/a.md#next') == '## Next z'
    assert M.read_place(root, 'docs/a.md#Missing') is None


@pytest.mark.parametrize('text, want', [
    ('Released for Linux only: x86_64, and arm64 for NVIDIA Jetson. There are no Windows or macOS downloads; build it.',
     'Linux (arm64, x86_64)'),
    ('Platforms | Linux x86_64 · Linux arm64 (Jetson). No Windows or macOS downloads. | Built with | Python',
     'Linux (arm64, x86_64)'),
    ('Download it for Linux, Windows and macOS.', 'Linux, Windows, macOS'),
    ('It runs on Linux and macOS and needs pyte.', 'Linux, macOS'),
    ('A drive in 10 s windows.', None),
])
def test_the_platform_statement_is_read_with_its_denials(text, want):
    assert M._platforms(text) == want


def test_what_each_place_says(mini):
    facts, known = M.read_facts(mini)
    values = {f['id']: f['values'] for f in facts}
    assert values['version'] == {'site/docs.html#install': '1.2.3', 'docs/install.md': '1.2.3', 'docs/missing.md': None}
    assert values['batch-options'] == {'site/docs.html#batch': {'--analyse', '--export'},
                                       'docs/command-line.md#Batch mode': {'--analyse', '--export'}}
    assert set(values['platform'].values()) == {'Linux (arm64, x86_64)'}
    assert values['camera-modules']['docs/overview.md#5.3 Camera modules'] == '36'     # not the 99 of the next section
    assert [f['truth'] for f in facts if f['source']] == ['1.2.3', '3.10'] and known == []
    table = M.facts_table(mini)
    assert 'version: the current release [the version: 1.2.3]' in table
    assert any(line.split() == ['docs/missing.md', 'not', 'stated'] for line in table)
    assert any(line.split() == ['site/docs.html#batch', '2', 'named'] for line in table)


def test_drift_between_docs_html_and_the_markdown_fails_the_check(mini, capsys):
    assert M.docs_drift(mini) == []
    # a batch option documented in one of the two only
    _edit(mini, 'docs/command-line.md', '`--analyse FILE`', '`--brand-new-option N`, `--analyse FILE`')
    assert M.docs_drift(mini) == ['batch-options: site/docs.html#batch does not name --brand-new-option, which '
                                  'docs/command-line.md#Batch mode does (the options of batch mode)']
    capsys.readouterr()
    assert M.main(['--check', '--root', mini]) == 1
    said = capsys.readouterr().out
    assert 'the documents disagree' in said and '--brand-new-option' in said
    assert 'the generated pages are up to date' in said                      # the page itself was in step
    assert M.main(['--root', mini]) == 0                                     # building does not judge the documents
    assert any('without --brand-new-option' in line for line in M.facts_table(mini))
    _edit(mini, 'site/docs.html', '<code>--analyse FILE</code>',
          '<code>--brand-new-option</code> <code>--analyse</code>')
    assert M.docs_drift(mini) == []
    # a count, the platform statement, the oldest Python and the version against the code
    _edit(mini, 'site/docs.html', '36 camera modules with 52 lenses', '38 camera modules with 52 lenses')
    _edit(mini, 'docs/install.md', 'There are no Windows or macOS downloads',
          'There are Windows and macOS downloads too')
    _edit(mini, 'site/docs.html', 'Python 3.10 or later', 'Python 3.9 or later')
    _edit(mini, 'vantage/__init__.py', '1.2.3', '1.3.0')
    assert M.docs_drift(mini) == [
        'version: site/docs.html#install says 1.2.3, but the version is 1.3.0 (the current release)',
        'version: docs/install.md says 1.2.3, but the version is 1.3.0 (the current release)',
        'python: site/docs.html#install says 3.9, but the python is 3.10',
        'platform: site/docs.html#install says Linux (arm64, x86_64); docs/install.md says Linux, Windows, macOS '
        '(arm64, x86_64); docs/user-guide.md#Install and check says Linux (arm64, x86_64)',
        'camera-modules: site/docs.html#camera-library says 38; docs/overview.md#5.3 Camera modules says 36 '
        '(camera modules in the library)']


def test_an_accepted_difference_is_accepted_only_at_its_value(mini):
    path = os.path.join(mini, 'packaging', 'site_templates', 'docs_facts.json')
    spec = json.loads(MINI_FILES['packaging/site_templates/docs_facts.json'])
    spec['known'] = [{'fact': 'camera-modules', 'place': 'docs/overview.md#5.3 Camera modules', 'value': '35',
                      'reason': 'counted before two were added'},
                     {'fact': 'batch-options', 'place': 'site/docs.html#batch', 'value': '--later',
                      'reason': 'the page follows at the release'}]
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(spec, fh)
    _edit(mini, 'docs/overview.md', 'holds 36 camera modules', 'holds 35 camera modules')
    _edit(mini, 'docs/command-line.md', '`--analyse FILE`', '`--later`, `--analyse FILE`')
    assert M.docs_drift(mini) == []
    assert any('35   (known difference: counted before two were added)' in line for line in M.facts_table(mini))
    _edit(mini, 'docs/overview.md', 'holds 35 camera modules', 'holds 34 camera modules')     # it drifted further
    _edit(mini, 'docs/command-line.md', '`--later`', '`--later`, `--even-later`')
    assert [d.split(' ')[0] for d in M.docs_drift(mini)] == ['batch-options:', 'camera-modules:']
    assert '--even-later' in M.docs_drift(mini)[0] and '--later,' not in M.docs_drift(mini)[0]
    other = str(os.path.join(mini, 'other.json'))                            # a facts file given by its path
    with open(other, 'w', encoding='utf-8') as fh:
        json.dump(dict(spec, known=[]), fh)
    assert len(M.docs_drift(mini, other)) == 2 and '--later' in M.docs_drift(mini, other)[0]
