"""The calibration coach (vantage/coach): the phone's page and its API over a real HTTP server on a free port. Pairing
and the cookie, the page's files and what they refuse, the plan's checks, a calibration run on synthetic footage
driven from the API with its live views, apply as one undo step saved with a backup, undo, the results zip, the
screen board, the terminal QR code, and the session's preview hook."""
from __future__ import annotations

import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest

from vantage.coach import server as CS
from vantage.core import auto_calib as AC, qr, samples
from vantage.core.project import Project

TOKEN = 'test-token-7f3a'


@pytest.fixture()
def coach(tmp_path):
    p = samples.template_project('sedan')
    path = str(tmp_path / 'rig.vantage')
    p.save(path)
    project, path = CS.load(path)
    c = CS.Coach(project, path)
    srv = CS.CoachServer(('127.0.0.1', 0), c, TOKEN, quiet=True)
    c.test_server = srv
    t = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    t.start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    yield c, base, path
    c.cancel()
    srv.shutdown()
    srv.server_close()


def req(base, path, body=None, auth=True, ctype='application/json', cookie=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    r = urllib.request.Request(base + path, data=data, method='POST' if data is not None else 'GET')
    if data is not None:
        r.add_header('Content-Type', ctype)
    if auth:
        r.add_header('Authorization', 'Bearer ' + TOKEN)
    if cookie:
        r.add_header('Cookie', cookie)
    try:
        with urllib.request.urlopen(r, timeout=20) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _wait(base, cond, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = json.loads(req(base, '/api/state')[2])
        if cond(st):
            return st
        time.sleep(0.2)
    raise AssertionError('timed out: ' + json.dumps(st)[:600])


def _cam(st, tag):
    return next(c for c in st['cameras'] if c['tag'] == tag)


# =========================================================================== pairing and the page's files
def test_pairing_sets_a_strict_cookie_and_the_api_needs_it(coach):
    c, base, _ = coach
    assert req(base, '/api/state', auth=False)[0] == 401
    assert req(base, '/api/state', auth=False, cookie=f'{CS.COOKIE}=wrong')[0] == 401
    assert req(base, '/pair?t=wrong', auth=False)[0] == 403
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(base + '/pair?t=' + TOKEN, timeout=10)
        raise AssertionError('no redirect')
    except urllib.error.HTTPError as e:
        assert e.code == 302 and e.headers['Location'] == '/'
        cookie = e.headers['Set-Cookie']
    assert 'HttpOnly' in cookie and 'SameSite=Strict' in cookie and 'Secure' not in cookie      # plain HTTP here
    st, _, body = req(base, '/api/state', auth=False, cookie=cookie.split(';')[0])
    d = json.loads(body)
    assert st == 200 and d['schema'] == CS.SCHEMA and d['project']['file'] == 'rig.vantage'
    assert [x['tag'] for x in d['cameras']] == ['F', 'R', 'ML', 'MR', 'QL', 'QR']
    assert {s['id'] for s in d['sources']} >= {'stream', 'synthetic:board', 'synthetic:pan'}
    assert [m['id'] for m in d['methods']] == list(CS.PHONE_METHODS)
    # a post needs JSON (a form from another site cannot be one) and the token
    assert req(base, '/api/start', b'a=1', ctype='application/x-www-form-urlencoded')[0] == 415
    assert req(base, '/api/start', {}, auth=False)[0] == 401


def test_the_page_files_are_served_and_nothing_else(coach):
    _, base, _ = coach
    st, h, body = req(base, '/', auth=False)
    assert st == 200 and b'Calibration coach' in body and "script-src 'self'" in h['Content-Security-Policy']
    for f in ('/app.js', '/app.css', '/sw.js', '/icons/icon-192.png', '/icons/mark.svg',
              '/fonts/IBMPlexSans-Regular.ttf'):
        assert req(base, f, auth=False)[0] == 200, f
    man = json.loads(req(base, '/manifest.webmanifest', auth=False)[2])
    assert man['display'] == 'standalone' and any(i.get('purpose') == 'maskable' for i in man['icons'])
    for bad in ('/../server.py', '/fonts/../coach/server.py', '/fonts/OFL.txt', '/nope.html', '/icons/../../app.py'):
        assert req(base, bad, auth=False)[0] == 404, bad
    for f in os.listdir(CS.WEB):                      # nothing of the project (or a path) in the page's own files
        full = os.path.join(CS.WEB, f)
        if os.path.isfile(full) and f.endswith(('.js', '.html', '.css')):
            text = open(full, encoding='utf-8').read()
            assert '/home/' not in text and '/Users/' not in text


# =========================================================================== the plan's checks
def test_a_plan_takes_only_the_offered_sources_and_the_phone_methods(coach, tmp_path):
    c, base, _ = coach
    assert req(base, '/api/plan', {'tag': 'F', 'source': '/etc/passwd'})[0] == 400
    assert req(base, '/api/plan', {'tag': 'F', 'source': 'file:../rig.vantage'})[0] == 400
    st, _, body = req(base, '/api/plan', {'tag': 'F', 'source': 'stream'})
    assert st == 400 and b'no stream' in body
    assert req(base, '/api/plan', {'tag': 'F', 'method': 'pose'})[0] == 400
    assert req(base, '/api/plan', {'tag': 'ZZ', 'method': 'board'})[0] == 404
    assert req(base, '/api/start', {})[0] == 400                 # no camera has a source yet
    st, _, body = req(base, '/api/plan', {'tag': 'F', 'source': 'synthetic:board', 'method': 'board',
                                          'unit_id': 'F-0001'})
    plan = _cam(json.loads(body)['state'], 'F')['plan']
    assert st == 200 and plan == {'source': 'synthetic:board', 'method': 'board', 'unit_id': 'F-0001', 'note': ''}
    # files only from --sources, by name
    d = tmp_path / 'clips'
    d.mkdir()
    (d / 'front.mp4').write_bytes(b'')
    c.sources_dir = os.path.realpath(str(d))
    assert 'file:front.mp4' in {s['id'] for s in c.state()['sources']}
    assert req(base, '/api/plan', {'tag': 'R', 'source': 'file:front.mp4'})[0] == 200
    assert c.plans['R'].source == os.path.join(c.sources_dir, 'front.mp4')
    # settings are clamped as the desktop page clamps them; a bad board is refused
    st, _, body = req(base, '/api/settings', {'seconds': 1e9, 'workers': 0, 'nonsense': 1})
    s = json.loads(body)['state']['settings']
    assert st == 200 and s['seconds'] == 3600.0 and s['workers'] == 1
    assert req(base, '/api/settings', {'board': 'charuco:2x2'})[0] == 400


# =========================================================================== a run from the phone
@pytest.mark.slow
def test_a_run_from_the_phone_solves_applies_saves_and_undoes(coach):
    c, base, path = coach
    req(base, '/api/plan', {'tag': 'F', 'source': 'synthetic:board'})
    req(base, '/api/plan', {'tag': 'ML', 'source': 'synthetic:pan', 'method': 'pan'})
    assert req(base, '/api/start', {'tags': ['F', 'ML']})[0] == 200
    assert req(base, '/api/start', {'tags': ['F']})[0] == 409           # one run at a time
    assert req(base, '/api/plan', {'tag': 'F', 'method': 'pan'})[0] == 409
    st = _wait(base, lambda s: not s['run']['running'] and s['summary'])
    for tag, method in (('F', 'board'), ('ML', 'pan')):
        row = _cam(st, tag)['row']
        assert row['state'] == 'solved' and row['method_used'] == method and row['accepted'], row
        assert all(g['ok'] for g in row['gates']) and row['live']['enough']
        assert 'record' not in row                                        # the phone gets figures, not the record
    # the live views: the last frame of each camera, as JPEG and as MJPEG
    s, h, jpg = req(base, '/api/frame/F.jpg')
    assert s == 200 and h['Content-Type'] == 'image/jpeg' and jpg[:2] == b'\xff\xd8'
    r = urllib.request.Request(base + '/api/stream/F', headers={'Authorization': 'Bearer ' + TOKEN})
    with urllib.request.urlopen(r, timeout=10) as resp:
        assert resp.headers['Content-Type'].startswith('multipart/x-mixed-replace')
        head = resp.read(64)
    assert head.startswith(b'--vframe\r\nContent-Type: image/jpeg')
    assert req(base, '/api/frame/QR.jpg')[0] == 404
    # the results' files
    s, h, z = req(base, '/api/results.zip')
    names = zipfile.ZipFile(io.BytesIO(z)).namelist()
    assert s == 200 and {'auto_calibration.json', 'F_opencv.yaml', 'ML_camera_info.yaml', 'kalibr_camchain.yaml'} <= set(names)
    # apply: one undo step, saved to the file, the file backed up as it was
    before = os.path.getsize(path)
    s, _, body = req(base, '/api/apply', {})
    d = json.loads(body)
    assert s == 200 and len(d['applied']) == 2 and os.path.exists(path + '.bak')
    assert os.path.getsize(path + '.bak') == before
    disk = Project.load(path)
    cal = {x.tag: x.calib for x in disk.variant.cameras}
    assert cal['F'] and cal['ML'] and cal['F']['width'] == 1920 and 'auto calibration' in cal['F']['source']
    assert _cam(d['state'], 'F')['row']['state'] == 'applied' and d['state']['undo']
    assert req(base, '/api/apply', {})[0] == 400                         # nothing left to apply
    s, _, body = req(base, '/api/undo', {})
    assert s == 200 and json.loads(body)['undone'].startswith('undid')
    assert not any(x.calib for x in Project.load(path).variant.cameras if x.tag in ('F', 'ML'))
    assert req(base, '/api/discard', {'tag': 'ML'})[0] == 200
    assert [r.tag for r in c.result.rows] == ['F']


def test_stop_and_cancel_from_the_phone(coach):
    c, base, _ = coach
    c.pace = 5.0                                                      # slow enough to cancel it mid-way
    req(base, '/api/plan', {'tag': 'F', 'source': 'synthetic:board'})
    req(base, '/api/start', {'tags': ['F']})
    _wait(base, lambda s: (_cam(s, 'F')['row'] or {}).get('state') == 'collecting', 30)
    assert req(base, '/api/cancel', {})[0] == 200
    st = _wait(base, lambda s: not s['run']['running'], 30)
    assert st['summary'] is None and st['message'].startswith('cancel')


# =========================================================================== the board on the phone's screen
def test_the_screen_board_for_the_phone(coach):
    _, base, _ = coach
    s, _, body = req(base, '/api/board.json?w=2360&h=1640&diagonal_in=10.9&tag=F')
    d = json.loads(body)
    assert s == 200 and d['board'].startswith('charuco:') and d['square_px'] > 8 and d['camera'] == 'F'
    assert 'squares along' in d['ruler']['text'] and d['pitch_source'].startswith('stated diagonal')
    s2, _, body2 = req(base, '/api/board.json?w=2360&h=1640&diagonal_in=10.9&tag=F&measured_mm='
                       + str(d['ruler']['length_mm'] * 1.02))
    assert abs(json.loads(body2)['square_mm'] / d['square_mm'] - 1.02) < 1e-3
    s, h, png = req(base, '/api/board.png?w=2360&h=1640&diagonal_in=10.9')
    import cv2
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert s == 200 and img.shape == (1640, 2360)
    assert req(base, '/api/board.json?w=10&h=10&diagonal_in=5')[0] == 400
    assert req(base, '/api/board.json?w=2000&h=1000')[0] == 400           # no size given: nothing to measure by
    # the board the phone shows can be the run's
    st, _, body = req(base, '/api/settings', {'board': d['board'], 'square_mm': d['square_mm'],
                                              'marker_mm': d['marker_mm']})
    assert st == 200 and json.loads(body)['state']['settings']['board'] == d['board']


# =========================================================================== small parts
def test_the_terminal_qr_code_is_the_address():
    url = 'http://192.168.1.20:8770/pair?t=' + TOKEN
    text = CS.qr_text(url)
    m = np.pad(qr.encode(url), 2)
    lines = text.split('\n')
    back = np.zeros((2 * len(lines), len(lines[0])), bool)
    for y, line in enumerate(lines):
        for x, ch in enumerate(line):
            back[2 * y, x] = ch in (' ', '▄')                          # dark modules are the blanks
            back[2 * y + 1, x] = ch in (' ', '▀')
    assert (back[:m.shape[0]] == m).all()


def test_the_session_hands_every_frame_to_a_preview_hook():
    p = samples.template_project('sedan')
    seen = []
    s = AC.Session({'F': AC.CameraPlan('F', 'synthetic:board')})
    s.on_frame = lambda tag, g, corners: seen.append((tag, g.shape, None if corners is None else len(corners)))
    res = s.run(p.snapshot(), tags=['F'])
    assert res.rows[0].state == 'solved'
    assert len(seen) >= 10 and all(t == 'F' and len(sh) == 2 for t, sh, _ in seen)
    assert sum(1 for *_, n in seen if n) >= 8                         # the board's corners with the frames that had it

    def boom(*_):
        raise RuntimeError('a preview that fails')
    s2 = AC.Session({'F': AC.CameraPlan('F', 'synthetic:board')})
    s2.on_frame = boom                                                # never stops a calibration
    assert s2.run(p.snapshot(), tags=['F']).rows[0].state == 'solved'


def test_the_command_line_entry_does_not_take_the_batch_option():
    import inspect
    from vantage import app
    src = inspect.getsource(app.main)
    assert "'--coach-server' in _argv" in src and "'--calib-coach' in _argv" not in src
    with pytest.raises(SystemExit) as e:
        CS.main(['--help'])
    assert e.value.code == 0


# =========================================================================== Tailscale
FAKE_TS = '''#!/bin/sh
case "$1" in --socket=*) shift ;; esac
case "$1" in
  status) cat "$FAKE_TS_STATUS" ;;
  serve)
    if [ -n "$FAKE_TS_DENY" ]; then echo "Access denied: serve config denied" >&2; exit 1; fi
    echo "$@" > "$FAKE_TS_LOG"
    exec sleep 60 ;;
esac
'''


@pytest.fixture()
def fake_ts(tmp_path, monkeypatch):
    exe = tmp_path / 'tailscale'
    exe.write_text(FAKE_TS)
    exe.chmod(0o755)
    status = tmp_path / 'status.json'
    monkeypatch.setenv('FAKE_TS_STATUS', str(status))
    monkeypatch.setenv('FAKE_TS_LOG', str(tmp_path / 'serve.log'))

    def set_status(state='Running', certs=True, dns='jetson.tail1234.ts.net.'):
        status.write_text(json.dumps({'BackendState': state, 'CertDomains': [dns.rstrip('.')] if certs else None,
                                      'Self': {'DNSName': dns, 'TailscaleIPs': ['100.101.102.103', 'fd7a:115c::1']}}))
    set_status()
    return str(exe), set_status, tmp_path


def test_tailscale_is_found_and_read(fake_ts, monkeypatch):
    exe, set_status, _ = fake_ts
    info = CS.tailscale_info(exe)
    assert info == {'cmd': [exe], 'dns': 'jetson.tail1234.ts.net', 'ip4': '100.101.102.103', 'https': True}
    assert CS.tailscale_info(exe, '/run/user/ts.sock')['cmd'] == [exe, '--socket=/run/user/ts.sock']
    set_status(certs=False)
    assert CS.tailscale_info(exe)['https'] is False
    set_status(state='NeedsLogin')
    with pytest.raises(SystemExit, match='tailscale up'):
        CS.tailscale_info(exe)
    monkeypatch.setattr(CS.shutil, 'which', lambda _: None)
    monkeypatch.delenv('VANTAGE_TS_EXE', raising=False)
    with pytest.raises(SystemExit, match='not installed'):
        CS.tailscale_info()


def test_tailscale_serve_runs_as_a_child_and_says_why_it_cannot(fake_ts, monkeypatch):
    exe, _, tmp = fake_ts
    info = CS.tailscale_info(exe)
    proc, why = CS.tailscale_serve(info, 8443, 8770, wait_s=0.6)
    try:
        assert proc is not None and why == '' and proc.poll() is None
        assert (tmp / 'serve.log').read_text().split() == ['serve', '--https=8443', 'http://127.0.0.1:8770']
    finally:
        CS.stop_child(proc)
    proc, why = CS.tailscale_serve(info, 8770, 8771, https=False, wait_s=0.6)
    try:
        assert proc is not None and (tmp / 'serve.log').read_text().split()[1] == '--http=8770'
    finally:
        CS.stop_child(proc)
    assert proc.poll() is not None                                   # nothing left running after the coach
    monkeypatch.setenv('FAKE_TS_DENY', '1')
    proc, why = CS.tailscale_serve(info, 8443, 8770, wait_s=2.0)
    assert proc is None and 'denied' in why and 'tailscale set --operator' in why


def test_behind_tailscale_serve_the_cookie_is_secure(coach):
    c, base, _ = coach
    srv_cookie = None

    class Grab(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req_, fp, code, msg, headers, newurl):
            nonlocal srv_cookie
            srv_cookie = headers['Set-Cookie']
            return None
    c.test_server.https_front = True                                   # HTTPS now ends in front of it
    try:
        urllib.request.build_opener(Grab).open(base + '/pair?t=' + TOKEN, timeout=10)
    except urllib.error.HTTPError:
        pass
    assert srv_cookie and '; Secure' in srv_cookie


# =========================================================================== a token kept across restarts, pairing by paste
def test_a_token_file_keeps_the_pairing_across_restarts(tmp_path):
    """--token-file: made on the first start (readable only by the user, its folder 0700), the same token after a
    restart, so the cookie the phone holds (the token itself) still opens the API of the restarted coach."""
    import stat
    f = tmp_path / 'state' / 'coach' / 'token'
    t1, made1 = CS.token_from_file(str(f))
    t2, made2 = CS.token_from_file(str(f))
    assert made1 and not made2 and t1 == t2 and CS.TOKEN_RE.fullmatch(t1)
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600 and stat.S_IMODE(os.stat(f.parent).st_mode) == 0o700
    os.chmod(f, 0o644)                                      # loosened by hand: made private again
    assert CS.token_from_file(str(f))[0] == t1 and stat.S_IMODE(os.stat(f).st_mode) == 0o600
    for junk in ('', 'short', 'has spaces in it but long', 'x' * 129):
        f.write_text(junk)
        with pytest.raises(ValueError, match='delete it for a new one'):
            CS.token_from_file(str(f))
    # two coaches one after the other with the kept token: the first one's cookie opens the second
    p = samples.template_project('sedan')
    path = str(tmp_path / 'rig.vantage')
    p.save(path)
    cookie = None
    for _ in range(2):
        project, path = CS.load(path)
        c = CS.Coach(project, path)
        srv = CS.CoachServer(('127.0.0.1', 0), c, t1, quiet=True)
        th = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        th.start()
        base = f'http://127.0.0.1:{srv.server_address[1]}'
        try:
            if cookie is None:
                try:
                    urllib.request.build_opener(_NoRedirect).open(base + '/pair?t=' + t1, timeout=10)
                except urllib.error.HTTPError as e:
                    cookie = e.headers['Set-Cookie'].split(';')[0]
            assert req(base, '/api/state', auth=False, cookie=cookie)[0] == 200
        finally:
            c.cancel()
            srv.shutdown()
            srv.server_close()


def test_the_pairing_screen_takes_a_pasted_link(coach):
    c, base, _ = coach
    page = req(base, '/', auth=False)[2].decode()
    js = req(base, '/app.js', auth=False)[2].decode()
    assert 'id="pair-form"' in page and 'id="pair-link"' in page and 'id="pair-msg"' in page
    assert "'Bearer ' + t" in js and "location.replace('/pair?t='" in js      # checked first, then paired
    import re
    import shutil
    import subprocess
    if not shutil.which('node'):
        pytest.skip('no node to run the page\'s parser')
    fn = re.search(r'function pairToken\(text\) \{.*?\n\}', js, re.S).group(0)
    cases = {'https://coach.example.ts.net:8443/pair?t=abcdefghijklmnop_-12': 'abcdefghijklmnop_-12',
             '  Open on the phone: http://192.0.2.20:8770/pair?t=ABCDEFGHIJKLMNOPQRST \n': 'ABCDEFGHIJKLMNOPQRST',
             'Zz09-example-token_only': 'Zz09-example-token_only',
             'https://example.com/pair?t=short': '', 'not a link': '', '': ''}
    script = fn + '\nconst cases = ' + json.dumps(list(cases)) + ';\nconsole.log(JSON.stringify(cases.map(pairToken)));'
    r = subprocess.run(['node', '-e', script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == list(cases.values())
