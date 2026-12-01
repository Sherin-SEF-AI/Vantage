"""The documents against the code (round 18): every model the validation suite checks has its section in the
technical reference (site/methods.html), no page of the website links to an anchor it does not have, and
docs/command-line.md names every option the command line takes and every environment variable a user sets.

These tests read the repository's own documents: they fail when a document is out of step with the code, so they are
marked `release` (they run with the full suite, not on every push)."""
import argparse
import glob
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.release


def _text(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as fh:
        return fh.read()


def _ids(page):
    return set(re.findall(r'\bid="([^"]+)"', page))


# ============================================================================== site/methods.html and the suite
def _models_with_checks():
    from vantage.validation import ValidationSettings, catalogue
    from vantage.validation.suite import MODELS
    have = {c['model'] for c in catalogue(ValidationSettings())}
    return [(mid, title, anchor) for mid, title, _mods, anchor in MODELS if mid in have]


def test_every_validated_model_has_its_method_section():
    """The validation report and the summary table of methods.html link to methods.html#<anchor> for every model
    with checks (suite.MODELS): each needs a section with that id, and inside it the marked region the validation
    run writes that model's table into (python -m vantage.validation OUT --methods site/methods.html)."""
    page = _text('site', 'methods.html')
    sections = re.findall(r'<h2 id="([^"]+)">', page)
    models = _models_with_checks()
    assert len(models) >= 44
    missing = [f'{mid}: no <h2 id="{anchor}"> ({title})' for mid, title, anchor in models if anchor not in sections]
    assert not missing, 'site/methods.html lacks the method section of:\n  ' + '\n  '.join(missing)
    for mid, _title, anchor in models:
        a, b = page.find(f'<!-- validation:{mid} -->'), page.find(f'<!-- /validation:{mid} -->')
        assert 0 <= a < b, f'{mid}: no validation region in site/methods.html'
        start = page.index(f'<h2 id="{anchor}">')
        nxt = page.find('<h2 id="', start + 1)
        assert start < a and (nxt < 0 or b < nxt), f'{mid}: its validation region is not inside its own section'
        assert f'{mid}.' in page[a:b], f'{mid}: its region names none of its checks'


def test_a_method_section_says_what_the_page_promises():
    """'How to read this' promises, per model: what it computes, the validation and the limits."""
    page = _text('site', 'methods.html')
    for _mid, _title, anchor in _models_with_checks():
        start = page.index(f'<h2 id="{anchor}">')
        nxt = page.find('<h2 id="', start + 1)
        sec = page[start:nxt if nxt > 0 else len(page)]
        assert re.search(r'<b>What it (?:computes|checks)\.</b>', sec), anchor
        assert '<h4>Validation</h4>' in sec and '<b>Limits.</b>' in sec, anchor
        assert 'core/' in sec or 'vantage/' in sec, f'{anchor}: names no module'


def test_the_contents_of_the_methods_page_list_every_section_in_order():
    page = _text('site', 'methods.html')
    toc = page[page.index('<aside class="toc"'):page.index('</aside>')]
    assert re.findall(r'<a href="#([^"]+)">', toc) == re.findall(r'<h2 id="([^"]+)">', page)
    ids = re.findall(r'\bid="([^"]+)"', page)
    assert len(ids) == len(set(ids)), 'an id is used twice'


@pytest.mark.parametrize('name', ['methods.html', 'docs.html', 'index.html', 'guide.html'])
def test_no_link_inside_a_page_is_dead(name):
    page = _text('site', name)
    dead = sorted(set(re.findall(r'href="#([^"]+)"', page)) - _ids(page))
    assert not dead, f'site/{name} links to anchors it does not have: {dead}'


def test_every_link_to_the_methods_page_finds_its_anchor():
    """From the other pages, the Markdown documents and the published validation report."""
    ids = _ids(_text('site', 'methods.html'))
    files = (glob.glob(os.path.join(ROOT, 'site', '*.html')) + glob.glob(os.path.join(ROOT, 'docs', '*.md'))
             + glob.glob(os.path.join(ROOT, 'site', 'validation', '*.html')) + [os.path.join(ROOT, 'README.md')])
    dead = {}
    for path in sorted(files):
        with open(path, encoding='utf-8') as fh:
            for anchor in re.findall(r'methods\.html#([A-Za-z][\w.-]*)', fh.read()):
                if anchor not in ids:
                    dead.setdefault(os.path.relpath(path, ROOT), set()).add(anchor)
    assert not dead, dead


def test_the_methods_documents_are_linked_from_the_guide():
    """Each new study's methods note, and the check against the public rigs, is one click from the user guide."""
    guide = _text('docs', 'user-guide.md')
    for doc in ('compute-platforms.md', 'effective-resolution.md', 'motion-and-shutter.md', 'lidar-scan-patterns.md',
                'extent-occlusion.md', 'traffic-occlusion.md', 'validation-public-rigs.md', 'security.md'):
        assert os.path.exists(os.path.join(ROOT, 'docs', doc)), doc
        assert f'/docs/{doc}' in guide, f'docs/user-guide.md does not link docs/{doc}'


# ============================================================================== docs/command-line.md and the parser
def _documented_options():
    return set(re.findall(r'(?<![\w-])--[a-z][a-z0-9-]*[a-z0-9]', _text('docs', 'command-line.md')))


def test_command_line_md_names_every_batch_option():
    """Every option of the batch parser (vantage.batch_args.parser: what `vantage --help` lists under batch mode,
    with --sample and --template) is named in docs/command-line.md; the documents check (make_site.py --check)
    then holds site/docs.html#batch to the same list."""
    from vantage.batch_args import parser
    opts = {s for a in parser()._actions for s in a.option_strings
            if s.startswith('--') and a.help != argparse.SUPPRESS}
    assert len(opts) > 200
    missing = sorted(opts - _documented_options())
    assert not missing, f'docs/command-line.md does not name: {", ".join(missing)}'


def test_command_line_md_names_every_window_and_mcp_option():
    documented = _documented_options()
    for source in (('vantage', 'app.py'), ('vantage', 'mcp', 'server.py')):
        src = _text(*source)
        opts = set()
        for m in re.finditer(r"add_argument\(\s*'(--[a-z][a-z0-9-]*)'([^\n]*)", src):
            if 'SUPPRESS' not in m.group(2):
                opts.add(m.group(1))
        assert opts, source
        missing = sorted(opts - documented)
        assert not missing, f'docs/command-line.md does not name {", ".join(missing)} of {"/".join(source)}'


def test_command_line_md_names_the_environment_variables_a_user_sets():
    """Every VANTAGE_* variable the code names is in docs/command-line.md, or is one the app hands to a command it
    starts (those are listed on the website under Automation), or is in the short list of internal ones."""
    doc = _text('docs', 'command-line.md')
    named = set()
    for path in glob.glob(os.path.join(ROOT, 'vantage', '**', '*.py'), recursive=True):
        with open(path, encoding='utf-8') as fh:
            named |= set(re.findall(r"""['"](VANTAGE_[A-Z0-9_]+)['"]""", fh.read()))
    assert {'VANTAGE_PUBLIC_DATA', 'VANTAGE_OCCLUSION', 'VANTAGE_MCP_READONLY', 'VANTAGE_LAB_URL'} <= named
    internal = {'VANTAGE_MCP_PID',            # set by the window's terminal for the Claude Code it starts
                'VANTAGE_ASSISTANT_URL', 'VANTAGE_CLAUDE_URL',   # test servers for the assistant's clients
                'VANTAGE_LEGACY_GL'}          # a developer's switch for the old 3D renderer
    given = {'VANTAGE_PROJECT', 'VANTAGE_PROJECT_DIR', 'VANTAGE_VARIANT', 'VANTAGE_VARIANT_UID', 'VANTAGE_EXPORT_DIR',
             'VANTAGE_SUMMARY', 'VANTAGE_CHECK_EXIT', 'VANTAGE_TRIGGER', 'VANTAGE_RUN_ID', 'VANTAGE_UNSAVED'}
    site = _text('site', 'docs.html')
    automation = site[site.index('<h2 id="automation">'):site.index('<h2 id="carla">')]
    assert not sorted(v for v in given & named if v not in automation), 'site/docs.html#automation lacks one'
    missing = sorted(v for v in named - internal - given if v not in doc)
    assert not missing, f'docs/command-line.md does not mention: {", ".join(missing)}'
