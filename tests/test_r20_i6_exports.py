"""Round 20, I6: the Export dialog's preview of a format of several files says what is written (vantage.core.exporters).

Before, every multi-file format without a preview of its own (the brackets, the sync plan, the clock tree, GNSS, the
research bridges …) was described as the PDF report: 'A4 portrait · 1 page · metrics, 6 cameras, seams …'."""
import os

import pytest

from vantage.core import exporters as ex
from vantage.core import samples
from vantage.core.analysis import Engine


@pytest.fixture(scope='module')
def sample():
    p = samples.tigor_sample_project()
    eng = Engine()
    return p, eng, eng.analyse(p)


@pytest.mark.parametrize('fid', ['sync_plan', 'clock_tree', 'gnss_imu', 'harness', 'foxglove_mcap'])
def test_the_preview_of_a_multi_file_format_lists_what_is_written(sample, tmp_path, fid):
    p, eng, res = sample
    opts = ex.ExportOptions(out_dir=str(tmp_path / 'exports' / 'v3'), engine=eng)
    rel, text, size = ex.preview(fid, p, res, opts)
    paths = ex.export([fid], p, res, opts)
    written = [os.path.relpath(x, tmp_path / 'exports' / 'v3').replace(os.sep, '/') for x in paths]
    assert not text.startswith('A4 '), text[:80]
    assert rel in {f'exports/v3/{w}' for w in written}                    # the path shown is a file written
    assert size == sum(os.path.getsize(x) for x in paths)                 # the size is all of them
    for w in written:
        assert w.rsplit('/', 1)[-1] in text.split('\n', 1)[0]            # the first line names every file
    shown = rel.rsplit('/', 1)[-1]
    if shown.endswith('.json'):                                           # and the JSON as written (but its time)
        body = open(paths[written.index(rel[len('exports/v3/'):])], encoding='utf-8').read()
        head = text.split(f'{shown}:\n', 1)[1]
        assert head.split('"created')[0] == body.split('"created')[0]


def test_the_pdf_documents_keep_their_description(sample, tmp_path):
    p, eng, res = sample
    opts = ex.ExportOptions(out_dir=str(tmp_path), engine=eng)
    assert ex.preview('report_pdf', p, res, opts)[1].startswith('A4 portrait')
    assert ex.preview('mount_sheet_pdf', p, res, opts)[1].startswith('A4 landscape')


def test_a_long_file_is_cut_in_the_preview_with_a_note():
    files = [('a/a.json', b'{"x": "' + b'y' * (ex.PREVIEW_CHARS + 50) + b'"}'), ('a/a.png', b'\x89PNG')]
    rel, text, size = ex._files_preview(files, 'base')
    assert rel == 'base/a/a.json' and size == len(files[0][1]) + 4
    assert text.endswith('more characters in the file)') and len(text) < ex.PREVIEW_CHARS + 300
    rel, text, size = ex._files_preview([('a/x.npz', b'12'), ('a/y.stl', b'345')], 'base')
    assert rel == 'base/a/x.npz' and text == '2 files · 5 B: x.npz, y.stl' and size == 5
