"""Round 20 · S2: the phone coach's stitched view (vantage/coach/stitched.py, /api/stitch/VIEW.mjpg and .jpg, the
Stitched card). A real server on a free port; the cameras' streams are a stand-in monitor with small synthetic frames,
so nothing opens a device and the views build in about a second."""
from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from vantage.coach import server as CS
from vantage.coach import stitched as ST
from vantage.core import samples

TOKEN = 'test-token-s2-91c'


class FakeMonitor:
    """rig_health.RigMonitor's part the producer reads: each camera's preview and its stamp."""
    made = []

    def __init__(self, project, cams):
        self.tags = [c.tag for c in cams]
        rng = np.random.default_rng(7)
        self.frames = {t: rng.integers(30, 220, (96, 120, 3), dtype=np.uint8) for t in self.tags}
        self.drop, self.stall = set(), set()
        self.stopped = False
        self.polls = 0
        FakeMonitor.made.append(self)

    def latest_frames(self, keys=None, preview=False):
        now = time.monotonic()
        return {t: (f, now - (10.0 if t in self.stall else 0.0)) for t, f in self.frames.items()
                if t not in self.drop}

    def poll(self):
        self.polls += 1

    def stop(self, wait=True):
        self.stopped = True


@pytest.fixture()
def coach(tmp_path):
    p = samples.template_project('sedan')
    cams = [c for c in p.variant.cameras if c.visible]
    p.streams = {c.tag: 'synthetic' for c in cams}
    path = str(tmp_path / 'rig.vantage')
    p.save(path)
    project, path = CS.load(path)
    c = CS.Coach(project, path)
    c.stitch.monitor_factory = FakeMonitor
    FakeMonitor.made = []
    srv = CS.CoachServer(('127.0.0.1', 0), c, TOKEN, quiet=True)
    t = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    t.start()
    yield c, f'http://127.0.0.1:{srv.server_address[1]}', srv
    c.close()
    srv.shutdown()
    srv.server_close()


def req(base, path, auth=True, method='GET', timeout=40):
    r = urllib.request.Request(base + path, method=method)
    if auth:
        r.add_header('Authorization', 'Bearer ' + TOKEN)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _until(cond, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_stitched_view_needs_pairing_a_known_view_and_two_streams(coach):
    c, base, _ = coach
    assert req(base, '/api/stitch/pano.mjpg', auth=False)[0] == 401
    assert req(base, '/api/stitch/bev.jpg', auth=False)[0] == 401
    assert not c.stitch.running                                      # nothing started for an unpaired phone
    st, _, body = req(base, '/api/stitch/nonsense.jpg')
    assert st == 404 and 'nonsense' in json.loads(body)['error']
    assert req(base, '/api/stitch/F.mjpg')[0] == 404                # a camera's tag is not a view
    assert req(base, '/api/stream/stitch:pano')[0] == 404           # nor is a view a camera's stream
    state = json.loads(req(base, '/api/state')[2])['stitch']
    assert state['available'] and len(state['live']) == len(c.cameras())
    assert [v['id'] for v in state['views']] == list(ST.VIEW_IDS)
    assert not state['running'] and 'seams' in state['note']
    # with one live stream there is nothing to stitch: refused, said why
    with c.lock:
        keep = dict(c.project.streams)
        c.project.streams = dict(list(keep.items())[:1])
    st, _, body = req(base, '/api/stitch/bev.jpg')
    assert st == 409 and 'two cameras' in json.loads(body)['error']
    assert not json.loads(req(base, '/api/state')[2])['stitch']['available']
    with c.lock:
        c.project.streams = keep
    # HEAD answers with the headers only and starts nothing
    st, h, body = req(base, '/api/stitch/bev.mjpg', method='HEAD')
    assert st == 200 and h['Content-Type'].startswith('multipart/x-mixed-replace') and not c.stitch.running


def test_paired_phone_gets_colour_jpegs_and_the_figures(coach):
    import cv2
    c, base, _ = coach
    st, h, body = req(base, '/api/stitch/bev.jpg')
    assert st == 200 and h['Content-Type'] == 'image/jpeg' and body[:2] == b'\xff\xd8'
    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.ndim == 3 and img.shape[1] <= ST.STITCH_W
    assert np.abs(img[..., 0].astype(int) - img[..., 2].astype(int)).mean() > 1      # colour, not grey
    assert c.stitch.running and FakeMonitor.made and FakeMonitor.made[0].polls > 0
    assert _until(lambda: json.loads(req(base, '/api/state')[2])['stitch'].get('fps') is not None)
    s = json.loads(req(base, '/api/state')[2])['stitch']
    assert s['view'] == 'bev' and s['running'] and s['missing'] == [] and s['size'][0] == img.shape[1]
    assert s['fps'] <= ST.STITCH_HZ * 1.5 and s['ms'] is not None and s['build_s'] is not None
    # a stream that drops and one that stalls: named, and the stitch goes on
    mon = FakeMonitor.made[0]
    mon.drop.add(mon.tags[0])
    mon.stall.add(mon.tags[1])
    assert _until(lambda: set(json.loads(req(base, '/api/state')[2])['stitch']['missing']) >= set(mon.tags[:2]))
    n = c.stitch.frames
    assert _until(lambda: c.stitch.frames > n + 2)


def test_the_stream_is_mjpeg_and_stops_when_nobody_watches(coach):
    c, base, srv = coach
    c.stitch.idle_s = 1.0
    s = socket.create_connection(('127.0.0.1', srv.server_address[1]), timeout=20)
    s.sendall(f'GET /api/stitch/bev.mjpg HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {TOKEN}\r\n\r\n'.encode())
    got = b''
    t0 = time.time()
    while got.count(b'\xff\xd8') < 2 and time.time() - t0 < 30:
        got += s.recv(65536)
    s.close()
    assert b'multipart/x-mixed-replace; boundary=vframe' in got and got.count(b'\xff\xd8') >= 2
    assert b'Content-Type: image/jpeg' in got
    assert _until(lambda: not c.stitch.running, 15)                   # nobody watches: it stops, its readers too
    assert FakeMonitor.made[-1].stopped
    assert not json.loads(req(base, '/api/state')[2])['stitch']['running']


def test_a_view_switch_a_new_calibration_and_the_cameras_other_uses(coach, monkeypatch):
    from vantage.core import stitch_views as SV
    c, base, _ = coach
    builds = []
    real = SV.build

    def counted(project, engine, result, spec, *a, **kw):
        builds.append(spec.name if hasattr(spec, 'name') else spec)
        return real(project, engine, result, spec, *a, **kw)
    monkeypatch.setattr(SV, 'build', counted)
    assert req(base, '/api/stitch/bev.jpg')[0] == 200
    assert builds == ['bev']
    c.stitch.start('bowl_top')                                       # another view: the same producer, new tables
    assert _until(lambda: c.frame(ST.KEY + 'bowl_top') is not None, 60)
    assert builds == ['bev', 'bowl_top'] and len(FakeMonitor.made) == 1
    f = c.frame(ST.KEY + 'bowl_top')
    assert (f['w'], f['h']) == (ST.BOWL_W, 540)
    # a calibration applied (the project's revision moves): the tables are built again
    with c.lock:
        c.fs.rev += 1
    assert _until(lambda: builds.count('bowl_top') == 2, 60)
    # a camera's preview stops the stitched view (both read the cameras) ...
    tag = c.cameras()[0].tag
    c.set_plan(tag, source='synthetic:board')
    c.preview(tag)
    assert not c.stitch.running and FakeMonitor.made[0].stopped and c.preview_tag == tag
    # ... and the stitched view stops the preview (the newest wish wins)
    assert req(base, '/api/stitch/bev.jpg')[0] == 200
    assert c.preview_tag == ''
    # during a calibration run it is refused, and a run stops it
    monkeypatch.setattr(c, 'busy', lambda: True)
    st, _, body = req(base, '/api/stitch/pano.mjpg')
    assert st == 409 and 'calibration is running' in json.loads(body)['error']
    assert _until(lambda: not c.stitch.running, 10)
    monkeypatch.undo()
    # the server closing stops it too
    assert req(base, '/api/stitch/bev.jpg')[0] == 200 and c.stitch.running
    c.close()
    assert _until(lambda: not c.stitch.running, 10)


def test_the_page_has_the_stitched_card_and_a_new_shell(coach):
    c, base, _ = coach
    page = req(base, '/', auth=False)[2].decode()
    js = req(base, '/app.js', auth=False)[2].decode()
    sw = req(base, '/sw.js', auth=False)[2].decode()
    css = req(base, '/app.css', auth=False)[2].decode()
    assert 'id="stitch-box"' in page and 'id="st-view"' in page and 'id="st-img"' in page
    assert "'/api/stitch/'" in js and 'renderStitch' in js and 'stopStitch' in js
    assert 'Paused while a calibration runs' in js                   # never opened during a run
    assert "'vantage-coach-v3'" in sw                                # phones fetch the new shell
    assert '.st-view' in css and 'var(--viewport)' in css


def test_spec_for_keeps_the_saved_view_and_narrows_it():
    from vantage.core import stitch_views as SV
    p = samples.tigor_sample_project()
    assert ST.spec_for(p, 'pano').width == ST.STITCH_W
    assert (ST.spec_for(p, 'bowl_rear_left').width, ST.spec_for(p, 'bowl_rear_left').height) == (ST.BOWL_W, 540)
    p.analysis.stitch_views = {'views': [{'kind': 'pano', 'name': 'pano', 'width': 1024,
                                          'params': {'surface': 'sphere'}}]}
    sp = ST.spec_for(p, 'pano')
    assert sp.width == 1024 and sp.params['surface'] == 'sphere'
    with pytest.raises(KeyError):
        ST.spec_for(p, 'bowl_sideways')
    assert ST.live_tags(p) == [] and SV.KINDS
