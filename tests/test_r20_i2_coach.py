"""Round 20 (I2): the calibration coach's server under the inputs and clients a phone on a car's network brings: a
project name the download header could not carry, early refusals that left a request body unread on a kept-alive
connection, a view of a camera with no frame whose phone went away, the pairing token in the request log, HEAD on a
stream, an oversized board, and a server that tidies its threads away."""
from __future__ import annotations

import io
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pytest

from vantage.coach import server as CS
from vantage.core import samples

TOKEN = 'r20-token-5c1e'


@pytest.fixture()
def coach(tmp_path):
    p = samples.template_project('sedan')
    p.name = 'Tigor – roof rig "A"/B'                     # an en dash (not Latin-1), quotes and a slash
    path = str(tmp_path / 'rig.vantage')
    p.save(path)
    project, path = CS.load(path)
    c = CS.Coach(project, path)
    srv = CS.CoachServer(('127.0.0.1', 0), c, TOKEN, quiet=True)
    t = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    t.start()
    yield c, srv, f'http://127.0.0.1:{srv.server_address[1]}'
    c.close()
    srv.shutdown()
    srv.server_close()


def req(base, path, body=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(base + path, data=data, method=method or ('POST' if data is not None else 'GET'))
    if data is not None:
        r.add_header('Content-Type', 'application/json')
    r.add_header('Authorization', 'Bearer ' + TOKEN)
    try:
        with urllib.request.urlopen(r, timeout=20) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _raw(port, data: bytes, wait=1.5) -> bytes:
    """Everything the server sends back on one connection for these bytes, until it closes or goes quiet."""
    s = socket.create_connection(('127.0.0.1', port), timeout=wait)
    s.sendall(data)
    out = b''
    try:
        while True:
            b = s.recv(65536)
            if not b:
                break
            out += b
    except socket.timeout:
        pass
    finally:
        s.close()
    return out


def test_the_results_download_carries_any_project_name(coach):
    """A name with an en dash made the header fail to encode after the 200 status line was queued: the phone got a
    broken answer. Now an ASCII filename plus the UTF-8 one, and no quote or slash of the name in the header."""
    c, _, base = coach
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('report.json', '{}')
    c.results_zip = lambda: buf.getvalue()               # the files themselves are test_coach_server's
    status, headers, body = req(base, '/api/results.zip')
    assert status == 200, body[:200]
    cd = headers['Content-Disposition']
    assert cd.startswith('attachment; filename="') and "filename*=UTF-8''" in cd
    ascii_name = cd.split('filename="', 1)[1].split('"', 1)[0]
    assert ascii_name.endswith('-calibration.zip') and '/' not in ascii_name and '"' not in ascii_name
    assert all(32 <= ord(ch) < 127 for ch in cd)
    assert urllib.parse.unquote(cd.split("filename*=UTF-8''", 1)[1]).startswith('Tigor – roof rig A')
    assert zipfile.ZipFile(io.BytesIO(body)).namelist()


def test_download_name_drops_header_breakers():
    v = CS.download_name('a\r\nSet-Cookie: x=1\x00"\\/b')
    assert '\r' not in v and '\n' not in v and '\x00' not in v
    assert v.startswith('attachment; filename="aSet-Cookie: x=1b-calibration.zip"')
    assert CS.download_name('') .startswith('attachment; filename="project-calibration.zip"')


@pytest.mark.parametrize('headers', [
    b'Content-Type: application/json\r\n',                                          # not paired: 401
    b'Authorization: Bearer ' + TOKEN.encode() + b'\r\nContent-Type: text/plain\r\n',  # not JSON: 415
])
def test_an_early_refusal_closes_the_connection_instead_of_reading_the_body_as_a_request(coach, headers):
    """The unread body used to be parsed as the next request on the kept-alive connection: two answers to one POST."""
    _, srv, _ = coach
    body = b'GET /api/state HTTP/1.1\r\nHost: x\r\n\r\n'           # a body that looks like a request
    out = _raw(srv.server_address[1], b'POST /api/start HTTP/1.1\r\nHost: x\r\n' + headers +
               b'Content-Length: ' + str(len(body)).encode() + b'\r\n\r\n' + body)
    assert out.count(b'HTTP/1.1 ') == 1, out[:600]
    assert out.split(b'\r\n', 1)[0] in (b'HTTP/1.1 401 Unauthorized', b'HTTP/1.1 415 Unsupported Media Type')


def test_a_body_too_large_is_refused_once(coach):
    _, srv, _ = coach
    out = _raw(srv.server_address[1], b'POST /api/plan HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ' +
               TOKEN.encode() + b'\r\nContent-Type: application/json\r\nContent-Length: ' +
               str(CS.MAX_BODY + 1).encode() + b'\r\n\r\n' + b'{"tag": "' + b'x' * 2000)
    assert out.count(b'HTTP/1.1 ') == 1 and b' 400 ' in out.split(b'\r\n', 1)[0], out[:300]


def test_a_view_with_no_frame_ends_when_its_phone_goes_away(coach):
    """A view of a camera that never had a frame never wrote, so a closed phone was not noticed: its thread waited
    for ever (one more per camera switched to) and kept a preview 'watched'."""
    c, srv, _ = coach
    tag = c.cameras()[0].tag
    before = {t.ident for t in threading.enumerate()}
    s = socket.create_connection(('127.0.0.1', srv.server_address[1]), timeout=5)
    s.sendall(f'GET /api/stream/{tag} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {TOKEN}\r\n\r\n'.encode())
    assert s.recv(4096).startswith(b'HTTP/1.1 200')
    handler = [t for t in threading.enumerate() if t.ident not in before]
    assert handler, 'no handler thread for the view'
    s.close()
    t0 = time.monotonic()
    while any(t.is_alive() for t in handler) and time.monotonic() - t0 < 12:
        time.sleep(0.1)
    assert not any(t.is_alive() for t in handler), 'the view outlived its phone'


def test_head_on_a_stream_answers_with_headers_only(coach):
    c, srv, _ = coach
    tag = c.cameras()[0].tag
    for path in ('/api/events', f'/api/stream/{tag}'):
        out = _raw(srv.server_address[1], f'HEAD {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {TOKEN}\r\n'
                   'Connection: close\r\n\r\n'.encode(), wait=3)
        assert out.startswith(b'HTTP/1.1 200') and out.endswith(b'\r\n\r\n'), out[:300]


def test_the_pairing_token_never_reaches_the_request_log(coach, capsys):
    c, srv, base = coach
    srv.quiet = False
    try:
        urllib.request.build_opener(_NoRedirect).open(base + '/pair?t=' + TOKEN, timeout=10)
    except urllib.error.HTTPError:
        pass
    srv.quiet = True
    err = capsys.readouterr().err
    assert '/pair?t=***' in err and TOKEN not in err


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def test_an_oversized_or_impossible_board_is_a_plain_400(coach):
    _, _, base = coach
    status, _, body = req(base, '/api/board.png?w=20000&h=20000&diagonal_in=300')
    assert status == 400 and b'8192' in body
    status, _, body = req(base, '/api/board.png?w=4000&h=3000&diagonal_in=10&square_px=1')
    assert status == 400 and b'markers' in body


def test_errors_shown_on_the_phone_hide_stream_passwords():
    assert CS._masked('Cannot open rtsp://admin:s3cret@10.0.0.5/x') == 'Cannot open rtsp://admin:***@10.0.0.5/x'


def test_close_stops_the_heartbeat_and_the_preview():
    c = CS.Coach(samples.template_project('sedan'))
    tag = c.cameras()[0].tag
    c.set_plan(tag, 'synthetic:board')
    c.preview(tag)
    t0 = time.monotonic()
    while c.frame(tag) is None and time.monotonic() - t0 < 30:
        time.sleep(0.05)
    assert c.frame(tag) is not None
    c.close()
    c._watcher.join(2.0)                                  # noqa: SLF001
    assert not c._watcher.is_alive()                      # noqa: SLF001
    t0 = time.monotonic()
    while any(t.name == f'coach-preview-{tag}' for t in threading.enumerate()) and time.monotonic() - t0 < 10:
        time.sleep(0.05)
    assert not any(t.name == f'coach-preview-{tag}' for t in threading.enumerate())
    assert isinstance(c.frame(tag)['jpeg'], bytes) and np.frombuffer(c.frame(tag)['jpeg'], np.uint8).size


def test_a_preview_that_ends_says_why(monkeypatch):
    """A camera's view before a run that could not be read ended without a word: the phone kept 'No view yet'."""
    from vantage.core import capture

    class Dead:
        def __init__(self, spec, **_):
            self.spec, self.error, self.stamp = spec, '', 0.0

        def start(self):
            self.error = f'Cannot open {capture.mask(self.spec)}'

        def latest(self):
            return None

        def stop(self, wait=True):
            pass
    monkeypatch.setattr(capture, 'LiveSource', Dead)
    p = samples.template_project('sedan')
    tag = p.variant.cameras[0].tag
    p.streams = {tag: 'rtsp://admin:s3cret@10.0.0.5/x'}
    c = CS.Coach(p)
    try:
        c.set_plan(tag, 'stream')
        c.preview(tag)
        t0 = time.monotonic()
        while 'preview:' not in c.message and time.monotonic() - t0 < 10:
            time.sleep(0.05)
        assert c.message.startswith(f'{tag} preview: Cannot open') and 's3cret' not in c.message
    finally:
        c.close()
