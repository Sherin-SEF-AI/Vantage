"""Round 20, I6: the batch command line's messages and exit codes on inputs it cannot use (vantage.batch*)."""
import argparse
import os

import pytest

from vantage import batch
from vantage.batch_args import MODES_EPILOG


def _args(**kw):
    ns = argparse.Namespace(path=None, sample=False, template=None)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


@pytest.mark.parametrize('content', [b'', b'{not json', b'{"format": "vantage"}', b'PK\x03\x04garbage'])
def test_a_damaged_project_file_is_said_not_a_traceback(tmp_path, content):
    path = tmp_path / 'broken.vantage'
    path.write_bytes(content)
    with pytest.raises(SystemExit) as e:
        batch.load_project(_args(path=str(path)))
    msg = str(e.value.code)
    assert msg.startswith(f'Cannot open {path}') and 'Traceback' not in msg


def test_a_missing_project_file_is_said(tmp_path):
    with pytest.raises(SystemExit) as e:
        batch.load_project(_args(path=str(tmp_path / 'nowhere.vantage')))
    assert 'no such file' in str(e.value.code)


def test_an_unknown_template_names_the_templates():
    with pytest.raises(SystemExit) as e:
        batch.load_project(_args(template='no_such_car'))
    msg = str(e.value.code)
    assert "No template 'no_such_car'" in msg and 'tigor' in msg and 'renault_zoe_ph1' in msg


def test_reproduce_of_a_result_whose_project_is_damaged_cannot_be_tried(tmp_path, capsys):
    """--reproduce reads the project through load_project: a damaged file is 'cannot be tried' (exit 4), not a crash."""
    from vantage.core import provenance as PV
    from vantage.core import samples
    p = samples.tigor_sample_project()
    good = tmp_path / 'p.vantage'
    p.save(str(good))
    doc = PV.stamp({'schema': 'vantage.analysis/1', 'metrics': {'blind_m2': 1.0}}, p,
                   output={'option': '--analyse', 'name': 'a.json', 'in_folder': False})
    doc[PV.KEY]['command'] = ['vantage', 'p.vantage', '--analyse', 'a.json']
    res = tmp_path / 'a.json'
    import json
    res.write_text(json.dumps(doc))
    bad = tmp_path / 'p2.vantage'
    bad.write_bytes(b'not a zip')
    ns = batch.parser().parse_args([str(bad), '--reproduce', str(res)])
    code = batch.reproduce(ns)
    assert code == 4


def test_help_names_the_other_modes():
    ap = argparse.ArgumentParser(prog='vantage')
    batch.add_arguments(ap)
    text = ap.format_help()
    for mode in ('--mcp', '--coach-server', '--lab-server', '--edge', 'vantage diff'):
        assert mode in MODES_EPILOG
    assert ' '.join(MODES_EPILOG.split()[:4]) in ' '.join(text.split())
    own = argparse.ArgumentParser(prog='x', epilog='mine')
    batch.add_arguments(own)
    assert own.epilog == 'mine'                     # a parser with its own epilog keeps it


@pytest.mark.subprocess
def test_the_command_line_on_a_damaged_file_exits_1_with_one_line(tmp_path):
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = tmp_path / 'broken.vantage'
    path.write_bytes(b'{not json')
    p = subprocess.run([sys.executable, os.path.join(root, 'run_vantage.py'), str(path), '--analyse', '-'],
                       capture_output=True, text=True, timeout=120,
                       env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'})
    assert p.returncode == 1
    assert 'Traceback' not in p.stderr and 'Cannot open' in p.stderr and 'not a zip file' in p.stderr


@pytest.mark.parametrize('argv, says', [(['--sample', '--pos-tol', 'nan', '--analyse', '-'], '--pos-tol'),
                                        (['--sample', '--square', 'inf', '--analyse', '-'], '--square'),
                                        (['--sample', '--observability', '-', '--verify', '-3'], '--verify')])
def test_a_number_that_is_not_one_is_said_before_anything_runs(argv, says):
    from vantage.batch_args import _numbers
    args = batch.parser().parse_args(argv)
    with pytest.raises(SystemExit) as e:
        _numbers(args)
    assert str(e.value.code).startswith(says), e.value.code
    _numbers(batch.parser().parse_args(['--sample', '--observability', '-', '--verify', '3']))     # fine


@pytest.mark.parametrize('seconds', ['inf', 'nan', '0', '-5'])
def test_rig_health_needs_a_positive_number_of_seconds(seconds):
    from vantage.core import samples
    p = samples.tigor_sample_project()
    with pytest.raises(SystemExit) as e:
        batch.rig_health_doc(p, None, [seconds])
    assert 'positive number of seconds' in str(e.value.code)


def test_an_output_that_cannot_be_written_is_said_with_exit_4(tmp_path, capsys):
    """An output path under a file (or without permission, or on a full disk) ended in a traceback and exit 1."""
    from vantage import app
    (tmp_path / 'afile').write_text('x')
    code = app.main(['--sample', '--sync-plan', str(tmp_path / 'afile' / 'sync.json')])
    err = capsys.readouterr().err
    assert code == 4, err
    assert 'Traceback' not in err and 'vantage: ' in err and 'afile' in err
