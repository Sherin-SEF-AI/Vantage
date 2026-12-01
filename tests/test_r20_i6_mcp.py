"""Round 20, I6: the MCP server keeps running and answers plainly on malformed requests and inputs (vantage.mcp)."""
import io
import json

import pytest

from vantage.mcp import catalog as CT
from vantage.mcp import session as SE
from vantage.mcp.server import Router, Server


def _serve(srv, *lines) -> list:
    """The replies of the server's read loop to raw lines (each a JSON-RPC message or not)."""
    out = io.StringIO()
    srv.out = out
    srv.serve(io.StringIO(''.join(x + '\n' for x in lines)))
    return [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]


def test_params_that_are_not_an_object_never_stop_the_server():
    srv = Server(Router(None, 'file'), io.StringIO())
    got = _serve(srv,
                 '{"jsonrpc":"2.0","id":1,"method":"ping","params":[1]}',                    # by position
                 '{"jsonrpc":"2.0","method":"notifications/cancelled","params":"x"}',        # a notification
                 '{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":[1]}}',
                 '{"jsonrpc":"2.0","id":{"a":1},"method":"ping"}',                           # an id that is an object
                 '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":["get_overview"]}}',
                 '{"jsonrpc":"2.0","id":3,"method":"ping"}')                                 # still answering
    by_id = {json.dumps(r.get('id')): r for r in got}
    assert by_id['1']['error']['code'] == -32602 and 'object' in by_id['1']['error']['message']
    assert by_id['null']['error']['code'] == -32600
    assert by_id['2']['error']['code'] == -32602 and 'name' in by_id['2']['error']['message']
    assert by_id['3']['result'] == {}
    assert len(got) == 4                                  # the two notifications get no answer


def test_completion_of_a_malformed_argument_completes_nothing():
    assert CT.complete_all('x', 5, lambda kind: ['F']) == []
    assert CT.complete_all({'type': 'ref/prompt'}, None, lambda kind: ['F']) == []
    srv = Server(Router(None, 'file'), io.StringIO())
    got = _serve(srv, '{"jsonrpc":"2.0","id":6,"method":"completion/complete","params":{"ref":"x","argument":5}}')
    assert got[0]['result']['completion'] == {'values': [], 'total': 0, 'hasMore': False}


def test_the_router_checks_open_project_and_the_job_tools_against_their_schemas():
    r = Router(None, 'file')
    for args in ({'template': 5}, {'sample': 'yes'}, {'path': ['a.vantage']}):
        res = r.call('open_project', args)
        doc = json.loads(res['content'][0]['text'])
        assert res['isError'] and doc['error'].startswith('the input does not match the tool'), args
    res = r.call('open_project', {'sample': True, 'path': None})          # null: not given
    assert not res['isError'], res
    Server(r, io.StringIO())                                               # (the server gives the router its jobs)
    res = r.call('get_job', {'job_id': 'j1', 'wait_s': 'soon'})
    assert res['isError'] and 'wait_s' in json.loads(res['content'][0]['text'])['error']
    res = r.call('start_job', {'tool': 'get_overview', 'arguments': [1]})
    assert res['isError'] and 'arguments' in json.loads(res['content'][0]['text'])['error']


def test_a_damaged_project_file_is_said_on_open(tmp_path, monkeypatch):
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(tmp_path))
    bad = tmp_path / 'broken.vantage'
    bad.write_bytes(b'{"format": "vantage"}')                              # JSON, not the zip a project is
    out = SE.FileSession().open(path=str(bad))
    assert out['error'].endswith('not a Vantage project (not a zip file)'), out


def test_export_files_says_which_formats_were_not_written_beside_the_files(tmp_path, monkeypatch):
    """A format that cannot be written here (a window's image) no longer hides the files the others wrote."""
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(tmp_path))
    r = Router(None, 'file')
    r.call('open_project', {'sample': True})
    res = r.call('export_files', {'formats': ['extrinsics_json', 'viewport_png'], 'folder': str(tmp_path / 'out')})
    doc = json.loads(res['content'][0]['text'])
    assert not res['isError'], doc
    assert doc['files'] == ['extrinsics.json'] and (tmp_path / 'out' / 'extrinsics.json').is_file()
    assert set(doc['not_written']) == {'viewport_png'} and 'viewport' in doc['not_written']['viewport_png']
    res = r.call('export_files', {'formats': ['viewport_png'], 'folder': str(tmp_path / 'out2')})
    assert res['isError'] and 'viewport_png' in json.loads(res['content'][0]['text'])['error']


@pytest.mark.subprocess
def test_the_server_on_a_file_writes_the_pdf_documents(tmp_path):
    """Without the window the server had no Qt application, and the mount sheet and the report (painted with Qt)
    failed: 'PDF export needs a running QGuiApplication'."""
    import os
    import subprocess
    import sys
    from vantage.core import samples
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proj = tmp_path / 'tigor.vantage'
    samples.tigor_sample_project().save(str(proj))
    msgs = [{'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-06-18'}},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
             'params': {'name': 'export_files', 'arguments': {'formats': ['mount_sheet_pdf', 'report_pdf'],
                                                              'folder': str(tmp_path / 'out')}}}]
    env = dict(os.environ, VANTAGE_MCP_ROOTS=str(tmp_path), PYTHONPATH=root, QT_QPA_PLATFORM='xcb')   # (overridden)
    p = subprocess.run([sys.executable, '-m', 'vantage', '--mcp', '--mcp-mode', 'file', '--mcp-project', str(proj)],
                       input=''.join(json.dumps(m) + '\n' for m in msgs), capture_output=True, text=True,
                       timeout=300, env=env, cwd=str(tmp_path))
    reply = next(json.loads(x) for x in p.stdout.splitlines() if json.loads(x).get('id') == 2)
    doc = json.loads(reply['result']['content'][0]['text'])
    assert not reply['result']['isError'], doc
    assert doc['files'] == ['mount-sheet.pdf', 'report.pdf']
    for n in doc['files']:
        assert (tmp_path / 'out' / n).read_bytes().startswith(b'%PDF')


def test_diff_projects_says_a_damaged_file_is_not_a_project(tmp_path, monkeypatch):
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(tmp_path))
    from vantage.core import samples
    good, bad = tmp_path / 'a.vantage', tmp_path / 'b.vantage'
    samples.tigor_sample_project().save(str(good))
    bad.write_bytes(b'not a zip')
    r = Router(None, 'file')
    r.call('open_project', {'sample': True})
    res = r.call('diff_projects', {'a': str(good), 'b': str(bad)})
    doc = json.loads(res['content'][0]['text'])
    assert res['isError'] and doc['error'] == 'a file given is not a Vantage project (not a zip file)', doc
