"""Tools ▸ Sample dataset: write a short synthetic drive recorded by exactly the planned rig (cameras, lidars, radars,
GNSS and IMU) as a nuScenes version folder and a ROS 2 bag, to test ingestion, labelling tools and training loaders
before any hardware exists. The settings are saved with the project (undoable); the preview renders one instant in the
background; generating is a background job with progress and Cancel."""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLineEdit, QPlainTextEdit,
                             QProgressBar, QScrollArea, QSlider, QSplitter, QVBoxLayout, QWidget)

from ... import workdir
from ...core import dataset as DSET
from ...core import weather as WX
from ...core.timing import plan_outline
from ..datasetview import CameraGrid, TopView
from ..jobs import JobManager
from ..pagebase import scrolling
from ..theme import THEME, mono
from .. import icons
from ..widgets import fit_width, ScrubSpinBox, SegmentedControl, ToggleSwitch, button, hline, label
from .recording_ws import Tile

JOB = 'dataset'
PREVIEW_WIDTH = 320                        # px across each camera thumbnail
FRAME_S = 0.2                              # wall seconds per frame while playing (a frame renders in about 0.2 s)
PLAY_CACHE = 48                            # played frames kept (about 2.5 MB each), so a loop replays smoothly
# (group, key, label, unit, decimals, step, scale, tip); scale: stored value × scale = shown value
FIELDS = (
    ('Drive', 'duration_s', 'Duration', 's', 1, 0.5, 1.0, 'Length of the recorded drive'),
    ('Drive', 'speed_kmh', 'Speed', 'km/h', 0, 5.0, 1.0,
     'The ego\'s set speed: it starts at 80 % of it and reaches it smoothly within the first 3 s'),
    ('Drive', 'seed', 'Seed', '', 0, 1.0, 1.0, 'The scene\'s layout and traffic: the same seed gives the same drive'),
    ('Cameras', 'image_scale', 'Image size', '%', 0, 5.0, 100.0,
     'Images at this share of each sensor\'s width and height (100 % = full size; the intrinsics are scaled to it)'),
    ('Cameras', 'jpeg_quality', 'JPEG quality', '', 0, 5.0, 1.0, 'JPEG quality of the written images (30 to 100)'),
    ('Lidar', 'lidar_noise_cm', 'Range noise', 'cm', 1, 0.5, 1.0, 'Gaussian range noise of the lidar returns (1 σ)'),
    ('Output', 'keyframe_hz', 'Keyframes', 'Hz', 1, 0.5, 1.0,
     'nuScenes samples (annotated keyframes) per second; the frames between are sweeps'),
    ('Position', 'origin_lat', 'Latitude', '°', 6, 0.001, 1.0,
     'WGS84 latitude of the scene\'s origin (GNSS fixes and the global frame are relative to it)'),
    ('Position', 'origin_lon', 'Longitude', '°', 6, 0.001, 1.0, 'WGS84 longitude of the scene\'s origin'),
    ('Position', 'origin_alt', 'Height', 'm', 1, 1.0, 1.0, 'Ellipsoidal height (WGS84) of the scene\'s origin'),
)
TOGGLES = {
    'Cameras': (('rolling_shutter', 'Rolling shutter',
                 'Each band of rows at its own exposure time over the readout (core.timing\'s readout and exposure); '
                 'off: every row at the middle row\'s time'),
                ('undistort', 'Rectified images',
                 'Write pinhole images whose nuScenes camera_intrinsic is exact (the devkit projects onto them); off: '
                 'the real fisheye images, with the Kannala-Brandt coefficients in vantage_distortion')),
    'Lidar': (('drop_self_hits', 'Drop hits on the own vehicle',
               'Leave out the returns from the own body and rig (a real lidar records them)'),),
    'Output': (('nuscenes', 'nuScenes', 'Write the nuScenes version folder v1.0-vantage'),
               ('rosbag', 'ROS 2 bag', 'Write a rosbag2 bag (MCAP) with every sensor\'s topics, /tf and the ground '
                                       'truth')),
}


def _fmt_bytes(n) -> str:
    return f'{n / 1e9:.2f} GB' if n >= 1e9 else f'{n / 1e6:.1f} MB' if n >= 1e5 else f'{n / 1e3:.0f} kB'


def short_path(path, n=60) -> str:
    """A folder for display: the home folder as ~, a long path as its first two and last two parts."""
    home = os.path.expanduser('~')
    if path == home or path.startswith(home + os.sep):
        path = '~' + path[len(home):]
    parts = path.split(os.sep)
    if len(path) <= n or len(parts) <= 5:
        return path
    return os.sep.join(parts[:3] + ['…'] + parts[-2:])


def _fmt_secs(s) -> str:
    return f'{s / 60:.1f} min' if s >= 90 else f'{s:.0f} s'


class DatasetPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.setObjectName('base')
        # every worker is a job of the window's JobManager (a page without a window has one of its own): the preview
        # is bound to the project (a late one for a replaced project is dropped), the generation is not (the dataset
        # is files on disk and is finished whatever is opened meanwhile), so its callbacks are guarded here
        self.jobs = getattr(getattr(ctx, 'window', None), 'jobman', None) or JobManager(ctx.store, self)
        self._job = None                   # the generation's job, when it runs on the page's own manager
        self._job_gen = None               # the project generation the running generation was started on
        self.result: DSET.DatasetResult | None = None
        self.preview_data = None
        self.playing = False
        self._frames = OrderedDict()                     # (frame key) -> (data, outline), most recently used last
        self._pkey = None
        self._play_t = 0.0
        self._shown_at = 0.0
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._play_step)
        self.busy = False                  # a generation is running
        self._cancelling = False
        self._pgen = 0
        self._pbusy = False
        self._pagain = False
        self._dirty = True
        self._pstale = True
        self._syncing = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self.run_preview)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(2)
        split.addWidget(self._left())
        split.addWidget(scrolling(self._right()))        # a small window scrolls the preview, it is never squeezed
        split.setSizes([330, 1270])
        lay.addWidget(split)
        ctx.store.changed.connect(self._on_change)
        ctx.store.project_replaced.connect(self._on_replaced)
        THEME.changed.connect(self._on_theme)
        self.refresh()

    # ------------------------------------------------------------------ settings panel
    def _left(self):
        w = QWidget()
        w.setObjectName('panel')
        ll = QVBoxLayout(w)
        ll.setContentsMargins(8, 6, 8, 8)
        ll.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(label('Sample dataset'))
        top.addStretch(1)
        top.addWidget(label('nuScenes · ROS 2 bag', muted=True, small=True))
        ll.addLayout(top)
        ll.addWidget(hline())
        ll.addWidget(label('A short synthetic drive recorded by exactly this rig: its cameras, lidars, radars, GNSS '
                           'and IMU, their frames, timing and calibration, written as a nuScenes version folder and a '
                           'ROS 2 bag to test ingestion, labelling tools and loaders before the hardware exists.',
                           muted=True, small=True, wrap=True))
        self.fields, self.toggles = {}, {}
        group, grid = None, None

        def start(g):
            nonlocal grid
            if grid is not None:
                ll.addLayout(grid)
            ll.addSpacing(6)
            ll.addWidget(label(g, bold=True))
            if g == 'Drive':
                self.scene = SegmentedControl([(k, DSET.SCENE_LABEL[k]) for k in DSET.SCENES], 'urban')
                self.scene.setToolTip('Urban: a street with a bend, parked cars, cyclists and pedestrians. Highway: a '
                                      'dual carriageway with faster traffic')
                self.scene.changed.connect(lambda k: self._set(f'{DSET.SCENE_LABEL[k].lower()} scene', scene=k))
                ll.addWidget(self.scene)
                self.weather = QComboBox()
                self.weather.addItem('Weather as on the perception page', '')
                for c in WX.PRESETS:
                    self.weather.addItem(c.name, c.id)
                self.weather.setToolTip('Fog, rain, snow or night in the images, lidar points and radar detections '
                                        '(core.weather); each condition\'s figures are edited on the perception page')
                self.weather.currentIndexChanged.connect(
                    lambda i: self._set('weather ' + self.weather.itemText(i).lower(), weather=self.weather.itemData(i)))
                ll.addWidget(self.weather)
            elif g == 'Output':
                self.names = SegmentedControl([('tags', 'Rig tags'), ('nuscenes', 'nuScenes names')], 'tags')
                self.names.setToolTip('nuScenes channel names. Rig tags: CAM_<TAG>, LIDAR_<TAG>, RADAR_<TAG> as '
                                      'the nuscenes_calib export. nuScenes names: CAM_FRONT … by heading, the '
                                      'highest lidar LIDAR_TOP, RADAR_FRONT … by corner, for loaders and devkit '
                                      'helpers that expect them')
                self.names.changed.connect(lambda k: self._set(
                    'channels named ' + ('as nuScenes' if k == 'nuscenes' else 'by rig tags'), channel_names=k))
                ll.addWidget(self.names)
            elif g == 'Cameras':
                self.rate = SegmentedControl([('lidar', 'Lidar rate'), ('module', 'Module fps')], 'lidar')
                self.rate.setToolTip('Lidar rate: one frame per lidar rotation, at the sync plan\'s trigger time. '
                                     'Module fps: every frame the module delivers (on its trigger line\'s pulses)')
                self.rate.changed.connect(lambda k: self._set(
                    'cameras at the ' + ('lidar rate' if k == 'lidar' else 'module fps'), camera_rate=k))
                ll.addWidget(self.rate)
            for key, text, tip in TOGGLES.get(g, ()):
                t = ToggleSwitch(text)
                t.setToolTip(tip)
                t.clicked.connect(lambda on, k=key, x=text: self._set(f'{x.lower()} {"on" if on else "off"}',
                                                                      **{k: on}))
                ll.addWidget(t)
                self.toggles[key] = t
            grid = QGridLayout()
            grid.setVerticalSpacing(2)
            grid.setHorizontalSpacing(6)
            grid.setColumnStretch(2, 1)
            return grid
        for g, key, text, unit, dec, step, scale, tip in FIELDS:
            if g != group:
                group = g
                grid = start(g)
            f = ScrubSpinBox('', 'plain', dec, unit, step=step, width=118)
            f.setToolTip(tip)
            f.committed.connect(lambda v, k=key, s=scale, t=text, u=unit: self._set(f'{t.lower()} {v:g} {u}'.strip(),
                                                                                  **{k: v / s}))
            a = label(text, ink2=True)
            a.setFixedWidth(104)
            a.setToolTip(tip)
            i = grid.rowCount()
            grid.addWidget(a, i, 0)
            grid.addWidget(f, i, 1)
            self.fields[key] = (f, scale)
        ll.addLayout(grid)
        ll.addSpacing(6)
        ll.addWidget(label('Limits', bold=True))
        self.limits = label(DSET.ASSUMPTIONS, muted=True, small=True, wrap=True)
        ll.addWidget(self.limits)
        ll.addStretch(1)
        bl = QHBoxLayout()
        b_def = self.b_defaults = button('Defaults', 'ghost', None, 'Back to the default dataset settings')
        b_def.clicked.connect(self._defaults)
        bl.addWidget(b_def)
        bl.addStretch(1)
        ll.addLayout(bl)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(w)
        fit_width(sc)
        sc.setMinimumWidth(300)
        return sc

    # ------------------------------------------------------------------ preview, generate, result
    def _right(self):
        right = QSplitter(Qt.Orientation.Vertical)
        right.setHandleWidth(2)
        tw = QWidget()
        tw.setObjectName('panel')
        tl = QVBoxLayout(tw)
        tl.setContentsMargins(10, 8, 10, 8)
        tl.setSpacing(6)
        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.tiles = {}
        for key, caption, tip in (
                ('frames', 'Frames', 'Camera images, lidar sweeps and radar scans the drive records'),
                ('samples', 'Keyframes', 'nuScenes samples: annotated keyframes'),
                ('size', 'Size', 'Approximate size of what is written (both outputs)'),
                ('time', 'Time', 'Approximate time to generate on this machine')):
            t = self.tiles[key] = Tile(caption, tip)
            tiles.addWidget(t, 1)
        tl.addLayout(tiles)
        head = QHBoxLayout()
        head.addWidget(label('Preview', bold=True))
        self.b_play = button('', 'ghost', 'play', 'Play the drive (Space): the preview steps through it at the '
                                                  'chosen speed and loops; frames already played replay at once')
        self.b_play.setFixedWidth(30)
        self.b_play.clicked.connect(self.toggle_play)
        head.addWidget(self.b_play)
        self.t_label = label('t = 0.0 s', mono_=True)
        head.addWidget(self.t_label)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setToolTip('The instant of the drive the preview shows')
        self.slider.valueChanged.connect(self._slider_moved)
        self.slider.sliderReleased.connect(self._slider_released)
        self.slider.sliderPressed.connect(self.stop_play)
        self.slider.setMinimumWidth(160)
        head.addWidget(self.slider, 1)
        self.speed = SegmentedControl([('0.5', '0.5×'), ('1', '1×'), ('2', '2×')], '1')
        self.speed.setToolTip('Playback speed against the drive\'s own time (0.5× shows every lidar sweep)')
        head.addWidget(self.speed)
        self.reach = SegmentedControl([('20', '20 m'), ('40', '40 m'), ('80', '80 m')], '40')
        self.reach.setToolTip('How far the top view reaches from the vehicle')
        self.reach.changed.connect(self._set_reach)
        head.addWidget(self.reach)
        self.b_preview = button('Preview', 'ghost', 'refresh', 'Render this instant of the drive again')
        self.b_preview.clicked.connect(self.run_preview)
        head.addWidget(self.b_preview)
        tl.addLayout(head)
        body = QSplitter(Qt.Orientation.Horizontal)
        body.setHandleWidth(2)
        self.grid = CameraGrid()
        self.grid.setToolTip('The cameras at the preview instant, as written (fisheye or rectified), at preview size')
        self.top = TopView()
        self.top.setToolTip('Lidar points (coloured by height), radar detections and the ground-truth boxes at the '
                            'preview instant, in the vehicle frame')
        self.grid.setMinimumSize(max(self.grid.minimumWidth(), 320), max(self.grid.minimumHeight(), 200))
        self.top.setMinimumSize(max(self.top.minimumWidth(), 220), max(self.top.minimumHeight(), 200))
        body.addWidget(self.grid)
        body.addWidget(self.top)
        body.setSizes([760, 420])
        tl.addWidget(body, 1)
        self.p_status = label('', muted=True, small=True, wrap=True)
        tl.addWidget(self.p_status)
        right.addWidget(tw)
        gw = QWidget()
        gw.setObjectName('panel')
        gl = QVBoxLayout(gw)
        gl.setContentsMargins(10, 6, 10, 8)
        gl.setSpacing(4)
        row = QHBoxLayout()
        self.b_generate = button('Generate', 'primary', 'export',
                                 'Write the drive into a new folder in the working folder (nuscenes/, rosbag/, '
                                 'dataset.json); Generate into… picks another folder')
        self.b_generate.clicked.connect(self._generate_clicked)
        row.addWidget(self.b_generate)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        row.addWidget(self.bar, 1)
        self.b_cancel = button('Cancel', 'ghost', 'stop', 'Stop writing; what was written is removed')
        self.b_cancel.clicked.connect(self.cancel)
        row.addWidget(self.b_cancel)
        self.b_copy = button('Copy snippet', 'ghost', 'copy', 'Copy the devkit snippet and the ros2 bag command')
        self.b_copy.clicked.connect(self._copy)
        row.addWidget(self.b_copy)
        gl.addLayout(row)
        wrow = QHBoxLayout()
        self.where = label('', muted=True, small=True)
        wrow.addWidget(self.where, 1)
        b = button('Generate into…', 'ghost', 'folder', 'Choose any folder for this drive (the working folder stays)')
        b.clicked.connect(self._generate_into)
        wrow.addWidget(b)
        b = button('Working folder…', 'ghost', 'folder', 'Where Vantage writes sample datasets and other outputs '
                                                          '(also in Preferences ▸ General)')
        b.clicked.connect(self._choose_working)
        wrow.addWidget(b)
        gl.addLayout(wrow)
        self.g_status = label('', muted=True, small=True, wrap=True)
        gl.addWidget(self.g_status)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)     # long paths wrap, never clipped
        self.out.setFont(mono(11))
        self.out.setPlaceholderText('What was written appears here, with the snippet to load it.')
        self.out.setMinimumHeight(70)
        gl.addWidget(self.out, 1)
        right.addWidget(gw)
        right.setSizes([640, 240])
        self._update_buttons()
        return right

    # ------------------------------------------------------------------ settings
    @property
    def settings(self) -> DSET.DatasetSettings:
        return DSET.DatasetSettings.from_dict(self.ctx.store.project.analysis.dataset)

    def _set(self, text, **kw):
        """Change settings as one undo step (saved with the project); False when nothing changes."""
        if self._syncing:
            return False
        st = self.settings
        for k, v in kw.items():
            setattr(st, k, v)
        new = DSET.DatasetSettings.from_dict(st.to_dict()).to_dict()
        if new == self.settings.to_dict():
            self._sync_fields()                # a clamped value: show what is stored
            return False

        def fn(p):
            p.analysis.dataset = new
        # the study's own section: the coverage analysis does not read it and does not run again
        self.ctx.store.edit_study('dataset', fn, f'Sample dataset · {text}')
        return True

    def _defaults(self):
        if self.ctx.store.project.analysis.dataset:
            def fn(p):
                p.analysis.dataset = {}
            self.ctx.store.edit_study('dataset', fn, 'Sample dataset · defaults')

    def _sync_fields(self):
        self._syncing = True
        try:
            st = self.settings.to_dict()
            for key, (f, scale) in self.fields.items():
                f.set_value(st[key] * scale)
            self.scene.set_value(st['scene'])
            self.rate.set_value(st['camera_rate'])
            self.names.set_value(st['channel_names'])
            self.weather.setCurrentIndex(max(self.weather.findData(st.get('weather', '')), 0))
            for key, t in self.toggles.items():
                t.blockSignals(True)
                t.setChecked(bool(st[key]))
                t.blockSignals(False)
            v = self.slider.value()
            self.slider.blockSignals(True)
            self.slider.setRange(0, int(round(st['duration_s'] * 10)))
            self.slider.setValue(min(v, self.slider.maximum()))
            self.slider.blockSignals(False)
            self.t_label.setText(f't = {self.slider.value() / 10:.1f} s')
        finally:
            self._syncing = False

    # ------------------------------------------------------------------ state
    def _on_change(self, *_):
        self._pstale = True
        if self.isVisible():
            self.refresh()
            self.timer.start()
        else:
            self._dirty = True

    def _on_replaced(self, *_):
        self.stop_play()
        self._frames.clear()
        self._pgen += 1                        # a preview still rendering is for the old project (its job is dropped)
        self._pbusy = False
        self.preview_data = None
        self.result = None
        self.out.setPlainText('')
        self.out.setToolTip('')
        # a generation still running goes on writing the project that was open before (_job_done says so at its end)
        self.g_status.setText(self._other_text('is still being written') if self.busy else '')
        self.grid.set_empty('No preview yet.')
        self.top.set_empty('No preview yet.')
        self._on_change()

    def _on_theme(self, *_):
        self.grid.update()
        self.top.update()

    def showEvent(self, e):
        super().showEvent(e)
        self.activate()

    def activate(self):
        self._show_where()
        if self._dirty:
            self.refresh()
        if self._pstale or self.preview_data is None:
            self.timer.start()

    def refresh(self):
        """Fields and the estimate (cheap)."""
        self._dirty = False
        self._sync_fields()
        p = self.ctx.store.project
        est = DSET.estimate(p, self.settings)
        self.estimate = est
        if not est['ok']:
            for k in self.tiles:
                self.tiles[k].set('—', '', '')
            self.g_status.setText(est['reason'])
        else:
            st = self.settings
            self.tiles['frames'].set(f'{est["images"] + est["sweeps"] + est["scans"]:,}', 'frames',
                                     f'{est["images"]} images · {est["sweeps"]} sweeps · {est["scans"]} scans')
            self.tiles['samples'].set(f'{est["samples"]}', 'samples', f'at {est["keyframe_hz"]:g} Hz')
            outs = [n for n, on in (('nuScenes', st.nuscenes), ('ROS 2 bag', st.rosbag)) if on]
            self.tiles['size'].set(_fmt_bytes(est['bytes']).split()[0], _fmt_bytes(est['bytes']).split()[1],
                                   ' + '.join(outs) or 'nothing selected', None if outs else 'warning')
            self.tiles['time'].set(f'~{_fmt_secs(est["seconds"]).split()[0]}', _fmt_secs(est['seconds']).split()[1],
                                   'approximate, this machine')
            if not self.busy and not self.result:
                self.g_status.setText(' '.join(est['notes']))
        self._update_buttons()

    def _update_buttons(self):
        ok = getattr(self, 'estimate', {}).get('ok', False)
        st = self.settings
        self.b_generate.setEnabled(ok and not self.busy and (st.nuscenes or st.rosbag))
        self.b_cancel.setEnabled(self.busy)
        self.b_copy.setEnabled(self.result is not None)
        self.b_preview.setEnabled(ok)

    def _engine(self):
        win = self.ctx.window
        return win._shared_engine() if win is not None and hasattr(win, '_shared_engine') else \
            self.ctx.analysis.engine.share()

    # ------------------------------------------------------------------ playing the drive
    def _frame_key(self, t) -> tuple:
        """A rendered frame's identity: the settings, the design (the store's revision) and the instant."""
        st = self.ctx.store
        return (json.dumps(self.settings.to_dict(), sort_keys=True), st.revision, st.project.active_uid,
                int(round(float(t) * 10)))

    def toggle_play(self):
        if self.playing:
            self.stop_play()
        else:
            self.start_play()

    def start_play(self) -> bool:
        if self.playing or self.busy or not getattr(self, 'estimate', {}).get('ok', False):
            return False
        self.playing = True
        self.b_play.setIcon(icons.icon('pause', 12))
        self.b_play.setToolTip('Pause (Space)')
        if self.slider.value() >= self.slider.maximum():
            self.slider.setValue(0)
        self._play_t = self.slider.value() / 10.0 - self._step()      # the first frame shown is the slider's
        self._shown_at = 0.0
        self._play_step()
        return True

    def stop_play(self):
        if not self.playing:
            return
        self.playing = False
        self._play_timer.stop()
        self.b_play.setIcon(icons.icon('play', 12))
        self.b_play.setToolTip('Play the drive (Space)')

    def _step(self) -> float:
        return FRAME_S * float(self.speed.value())

    def _play_step(self):
        """Show the next instant: from the cache at once, else rendered on the thread (_preview_done comes back)."""
        if not self.playing:
            return
        if self.busy or not self.isVisible():
            self.stop_play()
            return
        T = self.slider.maximum() / 10.0
        t = round((self._play_t + self._step()) * 10) / 10
        if t > T + 1e-9:
            t = 0.0                                      # loop
        self._play_t = t
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(t * 10)))
        self.slider.blockSignals(False)
        self.t_label.setText(f't = {t:.1f} s')
        out = self._frames.get(self._frame_key(t))
        if out is not None:
            self._frames.move_to_end(self._frame_key(t))
            self._show_frame(out)
            self._next_frame()
        elif not self.run_preview(t):
            self._play_timer.start(50)                    # a render is still running: try again shortly

    def _next_frame(self):
        """The next step once this frame has been up for FRAME_S (rendering slower than that plays slower)."""
        wait = FRAME_S - (time.monotonic() - self._shown_at) if self._shown_at else 0.0
        self._play_timer.start(int(max(wait, 0.0) * 1000))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit)):
            self.toggle_play()
            e.accept()
            return
        super().keyPressEvent(e)

    def hideEvent(self, e):
        self.stop_play()
        super().hideEvent(e)

    # ------------------------------------------------------------------ preview
    def _slider_moved(self, v):
        self.t_label.setText(f't = {v / 10:.1f} s')

    def _set_reach(self, v):
        self.top.set_reach(float(v))

    def _generate_clicked(self, *_):
        self.generate()

    def _slider_released(self):
        self._pstale = True
        self.run_preview()

    def run_preview(self, t=None):
        """Render the preview instant (the slider's, or t) on a thread; a request while one renders runs again after
        it."""
        if not getattr(self, 'estimate', {}).get('ok', False):
            self.grid.set_empty(self.estimate.get('reason', 'Nothing to record.'))
            self.top.set_empty('')
            return False
        if self._pbusy:
            self._pagain = True
            return False
        p = self.ctx.store.project
        snap = p.snapshot()
        st = self.settings
        t = self.slider.value() / 10.0 if t is None else float(t)
        eng = self._engine()
        self._pgen += 1
        gen = self._pgen
        self._pkey = self._frame_key(t)
        self._pbusy, self._pagain, self._pstale = True, False, False
        self.p_status.setText(f'Rendering the drive at {t:.1f} s…')

        def work(progress, cancel):
            return DSET.preview(snap, eng, st, t, width=PREVIEW_WIDTH), plan_outline(snap.vehicle.mesh)

        def done(out):
            self._preview_done(gen, out)

        def failed(msg):
            self._preview_failed(gen, msg)
        # bound: a preview of a project replaced meanwhile is dropped by the manager; not listed in the job bar
        if self.jobs.start('Dataset preview', work, done, failed, owner=self, bound=True, visible=False) is None:
            self._pbusy = False                # the window is closing
            return False
        return True

    def _preview_done(self, gen, out):
        if gen != self._pgen or out is None:
            return
        self._pbusy = False
        self._frames[self._pkey] = out
        while len(self._frames) > PLAY_CACHE:
            self._frames.popitem(last=False)
        self._show_frame(out)
        if self.playing:
            self._pagain = self._pstale = False         # playing renders fresh frames anyway
            self._next_frame()
            return
        if self._pagain or self._pstale:
            self.timer.start()

    def _show_frame(self, out):
        data, outline = out
        self.preview_data = data
        self.grid.set_cameras(data['cameras'])
        if not data['cameras']:
            self.grid.set_empty('No visible camera.')
        self.top.set_data(data, outline)
        nb = len(data['boxes'])
        self.p_status.setText(f'{data["t"]:.1f} s · {data["speed_kmh"]:.0f} km/h · {len(data["lidar"]):,} lidar '
                              f'points · {sum(len(r["points"]) for r in data["radar"])} radar detections · {nb} '
                              f'annotated object{"s" * (nb != 1)} within {DSET.DS.ANNOT_RANGE_M:g} m')
        self._shown_at = time.monotonic()

    def _preview_failed(self, gen, msg):
        if gen != self._pgen:
            return
        self._pbusy = False
        self.stop_play()
        self.p_status.setText('Preview failed: ' + msg.splitlines()[0])
        if self._pagain:
            self.timer.start()

    # ------------------------------------------------------------------ generate
    def working(self) -> str:
        return workdir.get(self.ctx.settings)

    def _show_where(self):
        folder = workdir.project_dir(self.ctx.store.project, self.working(), 'datasets')
        self.where.setText(f'New datasets go to {short_path(folder)}')
        self.where.setToolTip(self.working())

    def _generate_into(self):
        folder = QFileDialog.getExistingDirectory(self, 'Write the sample dataset into', self.working())
        if folder:
            self.generate(folder)

    def _choose_working(self):
        folder = QFileDialog.getExistingDirectory(self, 'Working folder', self.working())
        if folder:
            workdir.put(self.ctx.settings, folder)
            self._show_where()
            self.ctx.msg(f'Working folder: {short_path(folder)}', 4000)

    def generate(self, folder=None, plan=None) -> bool:
        """Write the dataset into folder (default: a new folder in the working folder) as a background job. plan: the
        Copilot's ticket when an approved plan runs it."""
        if self.busy:
            return False
        if isinstance(plan, dict):              # reached from a Copilot plan: only with its approval record
            from ...assistant import copilot as CP
            ok, why = CP.gate(self.ctx.store.project, plan, 'sample_dataset', self.settings.to_dict())
            if not ok:
                self.g_status.setText(why)
                self.ctx.msg(why, 6000)
                return False
        if folder is None:
            folder = workdir.dataset_dir(self.ctx.store.project, base=self.working())
        p = self.ctx.store.project
        st = self.settings
        try:
            DSET.check_out_dir(folder, st, p)
        except ValueError as e:
            self.g_status.setText(str(e))
            self.ctx.msg(str(e), 6000)
            return False
        snap = p.snapshot()
        eng = self._engine()
        self._for_project = p
        self._cancelling = False
        gen = self._job_gen = self.ctx.store.generation
        self.stop_play()
        self.busy = True
        self.result = None
        self.bar.setValue(0)
        self.out.setPlainText('')
        self.g_status.setText(f'Writing the sample dataset into {short_path(folder)}…')
        self._update_buttons()

        def work(progress, cancel):
            return DSET.generate(snap, eng, st, folder, progress, cancel)

        def done(res):
            self._job_done(gen, res)

        def failed(msg):
            self._job_failed(gen, msg)
        # Not bound to the project: the dataset is files on disk, and is finished whatever is opened meanwhile. The
        # callbacks are guarded instead (_job_done): a dataset of the project before is never shown as this one's.
        win = self.ctx.window
        if win is not None and hasattr(win, 'run_job'):
            ok = win.run_job(JOB, 'Sample dataset', work, done, failed, on_progress=self._progress)
        else:
            self._job = self.jobs.start('Sample dataset', work, done, failed, kind=JOB, owner=self,
                                        on_progress=self._progress, bound=False, exclusive=True)
            ok = self._job is not None
        if ok:
            return True
        self.busy, self._job_gen = False, None
        self.g_status.setText('A sample dataset is already being written.')
        self._update_buttons()
        return False

    def cancel(self):
        if self.busy:
            self._cancelling = True
            job = self.jobs.by_kind(JOB)
            if job is not None:
                self.jobs.cancel(job)
            self.g_status.setText('Cancelling…')

    def _other(self) -> bool:
        """The generation running (or just ended) was started on a project that is no longer the one open."""
        return self._job_gen is not None and self._job_gen != self.ctx.store.generation

    @staticmethod
    def _other_text(what) -> str:
        return f'The sample dataset of the project that was open before {what}.'

    def _progress(self, f, text=''):
        if self.busy:
            self.bar.setValue(int(f * 1000))
            if self._other():
                self.g_status.setText(self._other_text(f'is still being written · {f * 100:.0f} %'))
            elif not self._cancelling:
                self.g_status.setText(f'Writing · {f * 100:.0f} %' + (f' · {text}' if text else ''))

    def _job_done(self, gen, res):
        """The generation's job has ended. Another project was opened while it ran: the dataset is on disk, but it
        is not this project's result (nothing of it is shown as such, nothing is logged in this project)."""
        self._job = None
        if gen == self.ctx.store.generation:
            self._job_gen = None
            self._done(res)
            return
        self.busy, self._job_gen = False, None
        self.bar.setValue(0)
        if res is None:
            self.g_status.setText(self._other_text('was cancelled: what was written so far was removed'))
        else:
            self.g_status.setText(self._other_text(f'was written to {short_path(res.out_dir)}; it is not shown '
                                                   'here'))
            self.ctx.msg(f'Sample dataset written to {short_path(res.out_dir)}', 6000)
        self._update_buttons()

    def _job_failed(self, gen, msg):
        self._job = None
        other = gen != self.ctx.store.generation
        self._job_gen = None
        self._failed(msg)
        if other:
            self.g_status.setText(self._other_text('failed: ' + msg.splitlines()[0]))

    def _done(self, res):
        self.busy = False
        self.bar.setValue(0 if res is None else 1000)
        if res is None:
            self.g_status.setText('Cancelled: what was written so far was removed.')
            self.ctx.msg('Sample dataset cancelled', 4000)
            self._update_buttons()
            return
        self.result = res
        self.out.setPlainText(self._result_text(res))
        self.g_status.setText(f'Written in {res.seconds:.0f} s · {_fmt_bytes(res.sizes["total"])}')
        if getattr(self, '_for_project', None) is self.ctx.store.project:     # not a project opened meanwhile
            self.ctx.store.project.add_log('dataset', f'Sample dataset written to {res.out_dir} · '
                                                      f'{res.counts["samples"]} samples · '
                                                      f'{_fmt_bytes(res.sizes["total"])}')
        self.ctx.msg(f'Sample dataset written to {short_path(res.out_dir)}', 6000)
        self.out.setToolTip(res.out_dir)
        self._update_buttons()

    def show_written(self, res):
        """A dataset the assistant wrote: shown here as if Generate had written it (and logged in the project)."""
        if self.busy or res is None:
            return
        self._for_project = self.ctx.store.project
        self._done(res)

    def _failed(self, msg):
        self.busy = False
        self.bar.setValue(0)
        self.g_status.setText('Failed: ' + msg.splitlines()[0])
        self._update_buttons()

    @staticmethod
    def _result_text(res) -> str:
        c = res.counts
        L = [f'Written to {short_path(res.out_dir)} in {res.seconds:.0f} s · {_fmt_bytes(res.sizes["total"])}']
        if res.nuscenes_dir:
            L.append(f'nuScenes   {os.path.relpath(res.nuscenes_dir, res.out_dir)}/ ({DSET.VERSION}): '
                     f'{c["samples"]} samples, {c["sample_data"]} '
                     f'sample_data, {c["annotations"]} annotations of {c["instances"]} instances · '
                     f'{_fmt_bytes(res.sizes["nuscenes"])}')
        if res.bag_dir:
            topics = len((res.bag or {}).get('topics', {}))
            L.append(f'ROS 2 bag  {os.path.relpath(res.bag_dir, res.out_dir)}/: {c["bag_messages"]} messages on '
                     f'{topics} topics · '
                     f'{_fmt_bytes(res.sizes["rosbag"])}')
        L += ['', 'Load it:', DSET.load_snippet(res), '']
        L += [f'  {ch["channel"] or ch["topic"]:<14} {ch["kind"]:<7} {ch["frames"]:>5} frames'
              + (f' · {ch["keyframes"]} keyframes' if ch['channel'] else '') for ch in res.channels]
        if res.notes:
            L += ['', 'Notes:'] + [f'  {n}' for n in res.notes]
        return '\n'.join(L)

    def _copy(self):
        if self.result is not None:
            QApplication.clipboard().setText(DSET.load_snippet(self.result))
            self.ctx.msg('Copied the load snippet', 3000)
