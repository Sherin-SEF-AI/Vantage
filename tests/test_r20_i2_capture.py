"""Round 20 (I2): capture and live rig health on what a real rig hands over. Frames in the formats back ends deliver
(BGRA, packed UYVY, 16-bit, a raw buffer), a GStreamer pipeline with a stray quote, a pipeline's own camera password,
the planned view's cache against a new calibration and a moved rig part, thresholds from a file, and a stream that
drops during an automatic calibration. No device or network stream is opened: fakes stand in for them."""
from __future__ import annotations

import os
import threading
import time
import zipfile

import numpy as np
import pytest

from vantage.core import capture as C
from vantage.core import credentials as CR
from vantage.core import rig_health as rh
from vantage.core import samples


# ----------------------------------------------------------------------------- frames as back ends hand them over
def test_frames_become_rgb_whatever_the_back_end_hands_over():
    import cv2
    bgr = np.zeros((4, 6, 3), np.uint8)
    bgr[..., 0] = 200                                            # blue in OpenCV's order
    assert C.to_rgb(bgr)[0, 0].tolist() == [0, 0, 200]
    bgra = np.dstack([bgr, np.full((4, 6), 255, np.uint8)])
    assert C.to_rgb(bgra).shape == (4, 6, 3) and C.to_rgb(bgra)[0, 0].tolist() == [0, 0, 200]
    grey = np.full((4, 6), 77, np.uint8)
    assert C.to_rgb(grey) is not None and C.to_rgb(grey).shape == (4, 6)
    assert C.to_rgb(grey[..., None]).shape == (4, 6)
    # packed UYVY (two channels per pixel): mid grey stays mid grey
    uyvy = np.dstack([np.full((4, 6), 128, np.uint8), np.full((4, 6), 120, np.uint8)])
    rgb = C.to_rgb(uyvy)
    assert rgb.shape == (4, 6, 3) and np.allclose(rgb, cv2.cvtColor(uyvy, cv2.COLOR_YUV2RGB_UYVY))
    # 16-bit by the type's range (as load_image), never per frame
    w16 = np.full((4, 6), 65535, np.uint16)
    assert C.to_rgb(w16).max() == 255 and C.to_rgb(w16 // 2).max() == 127
    with pytest.raises(ValueError):
        C.to_rgb(np.zeros((1, 9000), np.uint8))                 # a raw, undecoded buffer
    with pytest.raises(ValueError):
        C.to_rgb(np.zeros((4, 6, 5), np.uint8))


class _FakeCap:
    def __init__(self, frames):
        self.frames = list(frames)

    def isOpened(self):
        return True

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        time.sleep(0.01)
        return False, None

    def get(self, prop):
        return 0.0

    def set(self, prop, value):
        return False

    def release(self):
        pass


def test_a_stream_of_frames_that_cannot_be_shown_says_so_once(monkeypatch):
    """A 4-channel frame used to raise inside the reader: the thread died silently, the page said only 'the stream
    stopped' and the monitor reopened it for ever."""
    good = np.zeros((8, 8, 4), np.uint8)
    bad = np.zeros((1, 64), np.uint8)
    monkeypatch.setattr(C, '_open', lambda spec: _FakeCap([good, good, bad]))
    src = C.LiveSource('rtsp://admin:pw@10.0.0.5/x')
    src.start()
    src._thread.join(5)                                           # noqa: SLF001
    assert src.frames == 2 and src.latest().shape == (8, 8, 3)
    assert 'cannot be shown' in src.error and 'pw@' not in src.error


def test_a_pipeline_with_a_stray_quote_leaves_no_descriptor_open(monkeypatch):
    monkeypatch.setattr(C.shutil, 'which', lambda name: '/bin/true')
    fds = len(os.listdir('/proc/self/fd'))
    for _ in range(5):
        with pytest.raises(ValueError):
            C.GstPipe('v4l2src device="/dev/video0 ! appsink', timeout=0.1)
    assert len(os.listdir('/proc/self/fd')) == fds


# ----------------------------------------------------------------------------- passwords inside a pipeline
def test_a_pipelines_camera_password_stays_out_of_the_project_file(tmp_path):
    pipe = ('rtspsrc location=rtsp://admin:s3cr:t@10.0.0.5:554/stream1 latency=0 ! rtph264depay ! avdec_h264 ! '
            'videoconvert ! appsink')
    quoted = 'rtspsrc location="rtsp://bob:pa55@cam.local/x" ! decodebin ! appsink'
    p = samples.template_project('sedan')
    p.streams = {'F': pipe, 'R': quoted, 'ML': '/dev/video1'}
    path = str(tmp_path / 'rig.vantage')
    p.save(path)
    with zipfile.ZipFile(path) as z:
        raw = b''.join(z.read(n) for n in z.namelist() if n.endswith('.json'))
    assert b's3cr:t' not in raw and b'pa55' not in raw
    assert b'location=rtsp://admin@10.0.0.5:554/stream1' in raw
    from vantage.core.project import Project
    q = Project.load(path)
    assert CR.resolve(q.streams['F']) == pipe and CR.resolve(q.streams['R']) == quoted
    assert q.streams['ML'] == '/dev/video1' and CR.resolve('/dev/video1') == '/dev/video1'
    assert CR.mask(pipe) == pipe.replace('admin:s3cr:t@', 'admin:***@')


# ----------------------------------------------------------------------------- the planned view's cache
def test_the_planned_view_follows_a_new_calibration_and_a_moved_rig_part():
    """view_key only said whether a camera had a calibration and left the rig parts out: a new calibration on a
    calibrated camera, or a moved roof frame, kept showing (and scoring the drift against) the old outline."""
    from vantage.core import calib
    from vantage.core.project import RigPart
    p = samples.template_project('sedan')
    cam = p.variant.cameras[0]
    k0 = rh.view_key(p, cam)
    cam.calib = calib.simulated_unit(p.module_for(cam), p.nominal_lens_for(cam), seed=1, serial='A')
    k1 = rh.view_key(p, cam)
    cam.calib = calib.simulated_unit(p.module_for(cam), p.nominal_lens_for(cam), seed=2, serial='B')
    k2 = rh.view_key(p, cam)
    assert len({k0, k1, k2}) == 3
    assert rh.view_key(p, cam) == k2                              # stable while nothing changes
    p.rig = [RigPart(uid='r1', name='frame', kind='box', x=1.0, y=0.0, z=1.6, length=1.2, width=1.2, height=0.05)]
    k3 = rh.view_key(p, cam)
    p.rig[0].z = 1.7
    assert len({k2, k3, rh.view_key(p, cam)}) == 3


# ----------------------------------------------------------------------------- thresholds from a file
def test_health_thresholds_from_a_file_cannot_switch_a_check_off():
    st = rh.HealthSettings.from_dict({'fps_warn': float('nan'), 'age_fault_s': -1, 'window_s': 0,
                                      'freeze_frames': '12', 'sync_warn_ms': 'inf', 'drift_warn_px': True,
                                      'dark_mean': 30})
    d = rh.HealthSettings()
    assert (st.fps_warn, st.age_fault_s, st.window_s, st.sync_warn_ms, st.drift_warn_px) == \
        (d.fps_warn, d.age_fault_s, d.window_s, d.sync_warn_ms, d.drift_warn_px)
    assert st.freeze_frames == 12 and isinstance(st.freeze_frames, int) and st.dark_mean == 30.0
    assert rh.HealthSettings.from_dict('junk') == d and rh.HealthSettings.from_dict(st.to_dict()) == st


# ----------------------------------------------------------------------------- a drop during automatic calibration
class _Dropping:
    """A LiveSource stand-in: n frames, then an error (the link dropped); opened again it delivers again."""
    made = []

    def __init__(self, spec, n=3, never=False):
        self.spec, self.error, self.stamp, self._f = spec, '', 0.0, None
        self.n = 0 if never else n
        _Dropping.made.append(self)

    def start(self):
        def run():
            for k in range(self.n):
                time.sleep(0.02)
                self._f = np.full((48, 64, 3), 100 + k, np.uint8)
                self.stamp = time.monotonic()
            time.sleep(0.02)
            self.error = f'{self.spec} stopped delivering frames'
        threading.Thread(target=run, daemon=True).start()

    def latest(self):
        return None if self._f is None else self._f.copy()

    def stop(self, wait=True):
        pass


def test_automatic_calibration_reopens_a_stream_that_drops(monkeypatch):
    from vantage.core import auto_calib as AC
    _Dropping.made = []
    monkeypatch.setattr(C, 'LiveSource', _Dropping)
    src = AC.Source('rtsp://10.0.0.9/cam', AC.AutoSettings.from_dict({'seconds': 30}))
    got = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20:
        f = src.next()
        if f is None:
            break
        got.append(f)
    src.close()
    assert src.reconnects == AC.LIVE_RECONNECTS and len(_Dropping.made) == AC.LIVE_RECONNECTS + 1
    assert len(got) >= 2 * (AC.LIVE_RECONNECTS + 1) and 'stopped delivering' in src.error


def test_a_stream_that_never_delivers_fails_at_once(monkeypatch):
    from vantage.core import auto_calib as AC
    _Dropping.made = []
    monkeypatch.setattr(C, 'LiveSource', lambda spec: _Dropping(spec, never=True))
    src = AC.Source('rtsp://10.0.0.9/cam', AC.AutoSettings.from_dict({'seconds': 30}))
    t0 = time.monotonic()
    assert src.next() is None and time.monotonic() - t0 < 2.0
    assert src.reconnects == 0 and len(_Dropping.made) == 1 and src.error


# ----------------------------------------------------------------------------- the planned frame size of a device
class _FakeVC:
    made = []

    def __init__(self, *a):
        self.args, self.props = a, {}
        _FakeVC.made.append(self)

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return True


def test_a_v4l2_device_is_asked_for_the_cameras_frame_size(monkeypatch):
    """OpenCV asks a V4L2 device for 640 × 480 unless told; the STURDeCAM31's driver then picks one of its modes on
    its own. The monitor and the automatic calibration ask for the camera's module or sensor mode instead."""
    import cv2
    _FakeVC.made = []
    monkeypatch.setattr(cv2, 'VideoCapture', _FakeVC)
    C._open('/dev/video3', (1920, 1080))
    C._open('2', (1920, 1536))
    C._open('rtsp://10.0.0.9/cam', (1920, 1536))                  # a stream carries its own size
    C._open('/dev/video4')
    (a, b, c, d) = _FakeVC.made
    assert a.args == ('/dev/video3', cv2.CAP_V4L2) and a.props == {cv2.CAP_PROP_FRAME_WIDTH: 1920.0,
                                                                    cv2.CAP_PROP_FRAME_HEIGHT: 1080.0}
    assert b.args == (2,) and b.props[cv2.CAP_PROP_FRAME_HEIGHT] == 1536.0
    assert c.props == {} and d.props == {}
    # the monitor passes the camera's module size on
    seen = []
    monkeypatch.setattr(C, '_open', lambda spec, size=None: seen.append((spec, size)) or None)
    p = samples.template_project('sedan')
    cam = p.variant.cameras[0]
    p.streams = {cam.tag: '/dev/video0'}
    mon = rh.RigMonitor()
    mon.configure(p, [cam])
    mon.start()
    mon.streams[cam.tag].source._thread.join(5)                    # noqa: SLF001
    mon.stop()
    m = p.module_for(cam)
    assert seen == [('/dev/video0', (m.width_px, m.height_px))]


def test_the_monitor_hands_every_cameras_newest_frame_in_one_call():
    p = samples.template_project('sedan')
    cams = p.variant.cameras[:2]
    p.streams = {c.tag: 'synthetic:20' for c in cams}
    mon = rh.RigMonitor()
    mon.configure(p, cams)
    mon.start()
    try:
        t0 = time.monotonic()
        while len(mon.latest_frames(preview=True)) < 2 and time.monotonic() - t0 < 60:
            time.sleep(0.05)
        full = mon.latest_frames()
        small = mon.latest_frames(preview=True)
        one = mon.latest_frames(keys={cams[0].tag})
    finally:
        mon.stop()
    m = p.module_for(cams[0])
    assert set(full) == set(small) == {c.tag for c in cams} and set(one) == {cams[0].tag}
    f, t = full[cams[0].tag]
    assert f.shape[:2] == (m.height_px, m.width_px) and 0 < t <= time.monotonic()
    assert small[cams[0].tag][0].shape[1] == rh.PREVIEW_W
