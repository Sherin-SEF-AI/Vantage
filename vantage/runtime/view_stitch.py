#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sherin Joseph Roy. Licensed under the Apache License 2.0 (LICENSE in this folder), unlike the
# rest of Vantage (GPL-3.0-or-later): embed it in proprietary and production code freely.
"""Vantage live stitcher for any view's remap tables: a 360 panorama, a 3D bowl view, the bird's-eye view.

Needs only numpy and OpenCV. Each --tables folder holds one view's tables as Vantage exports them (<view>.json and
<view>.npz, or bev_lut.json and bev_lut.npz); several views are stitched from the same frames, each camera's frame
read once. Without --tables, every table folder next to this one (or the parent folder itself) is used.

    python3 view_stitch.py --tables ../pano --frames captures/ --out pano.png --balance
    python3 view_stitch.py --tables ../pano --tables ../bowl_front_left --source F=/dev/video0 ... \\
        --out pano=pano.mp4 --out bowl_front_left=bowl.mp4 --balance --show
    python3 view_stitch.py --tables ../pano --frames captures/ --bench 100

A source is anything cv2.VideoCapture opens: a V4L2 device, a GStreamer pipeline (contains '!'), an RTSP URL or a file.
With an OpenCV built with CUDA (e.g. on a Jetson) --cuda does the remapping on the GPU.

Per output pixel p and camera c the tables give where to sample (map_c[p], sensor pixels, pixel centres at i + 0.5,
-1 where the camera does not contribute) and a weight (0..255, all cameras summing to about 255 where covered):

    out[p] = sum_c weight_c[p] * gain_c * frame_c(map_c[p]) / sum_c weight_c[p]

body_mask marks the vehicle: painted a flat colour where no camera is weighted there (the bird's-eye view, a bowl
view), shown as a camera sees it where one is (a roof rig's panorama shows its roof), unless the tables say
paint_body (a panorama whose centre is inside the car: the cameras see only its flanks there); --paint-body and
--no-paint-body decide instead. A bowl view's car.png
(RGBA, the car drawn from the vehicle model) is laid over the view unless --no-car.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

BODY_RGB = (38, 38, 36)
EMPTY_RGB = (20, 20, 20)
EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.pgm', '.ppm')
GAIN_MIN, GAIN_MAX = 0.4, 2.5           # the exposure gains are clipped to this range
SCHEMAS = ('vantage.view_lut/1', 'vantage.bev_lut/1')


def find_table(folder):
    """The table JSON of a folder: <folder name>.json, bev_lut.json, else the one JSON with a table schema; None."""
    names = [os.path.basename(os.path.normpath(folder)) + '.json', 'bev_lut.json']
    try:
        names += sorted(f for f in os.listdir(folder) if f.endswith('.json') and f not in names)
    except OSError:
        return None
    for n in names:
        p = os.path.join(folder, n)
        if not os.path.isfile(p) or os.path.getsize(p) > 4_000_000:
            continue
        try:
            with open(p, encoding='utf-8') as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and doc.get('schema') in SCHEMAS:
            return p
    return None


class View:
    """One view's tables, ready to stitch frames into it fast: fixed-point maps (cv2.convertMaps) cropped to the box
    of output pixels each camera contributes to, uint8 weights, and the overlap samples the exposure gains use."""

    def __init__(self, meta, arrays, name=None, cuda=False, car=None):
        import cv2
        self.cv2 = cv2
        self.meta = meta
        self.name = name or meta.get('name') or 'view'
        self.kind = meta.get('kind', 'bev')
        self.w, self.h = int(meta['width']), int(meta['height'])
        cams = meta['cameras']
        self.tags = [c['tag'] for c in cams]
        self.sensor = {c['tag']: (c['sensor_width'], c['sensor_height']) for c in cams}
        key = {c['tag']: os.path.splitext(c['map'])[0][:-4] for c in cams}           # '<safe>_map.bin'
        self.file_tag = key
        self.body = arrays['body_mask'].astype(bool)
        self.map, self.weight, self.valid, self.box = {}, {}, {}, {}
        for t in self.tags:
            m = np.asarray(arrays[f'{key[t]}_map'], np.float32)
            wt = np.asarray(arrays[f'{key[t]}_weight'])
            if wt.dtype != np.uint8:                                       # float weights 0..1 (a core table)
                wt = np.round(np.clip(wt, 0, 1) * 255).astype(np.uint8)
            self.map[t], self.weight[t] = m, wt
            self.valid[t] = m[..., 0] >= 0
            ys, xs = np.nonzero(wt)
            self.box[t] = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if len(ys) else None
        self.wsum = sum(self.weight[t].astype(np.int32) for t in self.tags) if self.tags else \
            np.zeros((self.h, self.w), np.int32)
        self.cuda = cuda and hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0
        self.paint_body = bool(meta.get('paint_body', False))   # the tables' default: paint all of the body
        self.car = car                                  # RGBA uint8 (h, w, 4) or None
        if car is not None:                             # its pixels and their alpha, once
            self._car_m = car[..., 3] > 0
            self._car_a = car[..., 3][self._car_m].astype(np.float32)[:, None] / 255.0
            self._car_rgb = car[..., :3][self._car_m].astype(np.float32)
        self._maps, self._norm = {}, {}
        self._acc = np.zeros((self.h, self.w, 3), np.float32)
        self._w3 = {t: (None if self.box[t] is None else np.repeat(
            self.weight[t][self.box[t][0]:self.box[t][1], self.box[t][2]:self.box[t][3], None], 3, axis=2))
            for t in self.tags}
        self._pairs = None
        self.gains = {t: np.ones(3, np.float32) for t in self.tags}
        self.clipped = {}       # tag -> (3,) solved gains, before clipping, of the cameras the last estimate clipped

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, folder, cuda=False):
        path = find_table(folder)
        if path is None:
            raise SystemExit(f'{folder}: no Vantage remap tables (<view>.json + <view>.npz) there')
        with open(path, encoding='utf-8') as fh:
            meta = json.load(fh)
        with np.load(os.path.splitext(path)[0] + '.npz', allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        car = None
        if meta.get('car') and os.path.isfile(os.path.join(folder, meta['car'])):
            import cv2
            img = cv2.imread(os.path.join(folder, meta['car']), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4 and img.shape[:2] == (meta['height'],
                                                                                             meta['width']):
                car = img[..., [2, 1, 0, 3]]
        name = meta.get('name') or os.path.basename(os.path.normpath(folder))
        return cls(meta, arrays, name=name, cuda=cuda, car=car)

    # ------------------------------------------------------------------ warping
    def _maps_for(self, tag, w, h):
        k = (tag, w, h)
        if k not in self._maps:
            cv2 = self.cv2
            y0, y1, x0, x1 = self.box[tag]
            sw, sh = self.sensor[tag]
            m = self.map[tag][y0:y1, x0:x1]
            ok = self.valid[tag][y0:y1, x0:x1]
            mx = np.where(ok, m[..., 0] * (w / sw) - 0.5, -1).astype(np.float32)
            my = np.where(ok, m[..., 1] * (h / sh) - 0.5, -1).astype(np.float32)
            if self.cuda:
                self._maps[k] = (cv2.cuda_GpuMat(mx), cv2.cuda_GpuMat(my))
            else:
                # fixed point (1/32 px): faster. OpenCV 4 rounds float maps to this grid anyway; OpenCV 5 samples
                # them exactly, a grey level or two away on sharp detail
                self._maps[k] = cv2.convertMaps(mx, my, cv2.CV_16SC2)
        return self._maps[k]

    def _remap(self, frame, m1, m2):
        cv2 = self.cv2
        if self.cuda:
            g = cv2.cuda.remap(cv2.cuda_GpuMat(frame), m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            return g.download()
        return cv2.remap(frame, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    @staticmethod
    def _rgb(f):
        if f.ndim == 2:
            return np.repeat(f[..., None], 3, axis=2)
        return f

    # ------------------------------------------------------------------ exposure gains
    def _overlaps(self, step=2):
        """Per pair of cameras the output pixels both see (every step-th row and column, off the body)."""
        if self._pairs is None:
            sl = (slice(None, None, step), slice(None, None, step))
            free = ~self.body[sl]
            yy, xx = np.mgrid[0:self.h:step, 0:self.w:step]
            pairs = []
            for i, a in enumerate(self.tags):
                for b in self.tags[i + 1:]:
                    m = self.valid[a][sl] & self.valid[b][sl] & free
                    if m.sum() >= 50:
                        pairs.append((a, b, yy[m], xx[m]))
            self._pairs = pairs
        return self._pairs

    def _sample(self, tag, frame, ys, xs):
        """The frame's pixels at output pixels (ys, xs), as the stitch samples them (float maps, bilinear)."""
        cv2 = self.cv2
        sw, sh = self.sensor[tag]
        h, w = frame.shape[:2]
        m = self.map[tag][ys, xs]
        n = len(m)
        # cv2.remap takes maps under 32767 pixels on a side, and the shared pixels of a large view are more than
        # that: lay the samples out as rows of at most 4096 (the tail padded off the image) and flatten them back
        cols = max(1, min(n, 4096))
        rows = -(-n // cols)
        mx = np.full(rows * cols, -1.0, np.float32)
        my = np.full(rows * cols, -1.0, np.float32)
        mx[:n] = m[:, 0] * (w / sw) - 0.5
        my[:n] = m[:, 1] * (h / sh) - 0.5
        out = cv2.remap(frame, mx.reshape(rows, cols), my.reshape(rows, cols), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT)
        return out.reshape(rows * cols, -1)[:n].astype(np.float32)

    def estimate_gains(self, frames, sigma_n=10.0, sigma_g=0.5):
        """Brown & Lowe gain compensation over the pixels two cameras share (well exposed pixels only). Returns
        {tag: (3,) gains} clipped to GAIN_MIN..GAIN_MAX; self.clipped keeps the solved gains of the cameras clipped."""
        tags = [t for t in self.tags if t in frames]
        idx = {t: i for i, t in enumerate(tags)}
        n = len(tags)
        pairs = []
        for a, b, ys, xs in self._overlaps():
            if a not in idx or b not in idx:
                continue
            A = self._sample(a, frames[a], ys, xs)
            B = self._sample(b, frames[b], ys, xs)
            la, lb = A.mean(1), B.mean(1)
            ok = (la > 8) & (la < 247) & (lb > 8) & (lb < 247)
            if ok.sum() >= 50:
                pairs.append((idx[a], idx[b], int(ok.sum()), A[ok].mean(0), B[ok].mean(0)))
        g = np.ones((n, 3))
        for ch in range(3):
            M = np.zeros((n, n))
            r = np.zeros(n)
            for i, j, N, ma, mb in pairs:
                Ia, Ib = ma[ch], mb[ch]
                M[i, i] += N * (Ia * Ia / sigma_n ** 2 + 1 / sigma_g ** 2)
                M[j, j] += N * (Ib * Ib / sigma_n ** 2 + 1 / sigma_g ** 2)
                M[i, j] -= N * Ia * Ib / sigma_n ** 2
                M[j, i] -= N * Ia * Ib / sigma_n ** 2
                r[i] += N / sigma_g ** 2
                r[j] += N / sigma_g ** 2
            for i in range(n):
                if M[i, i] == 0:
                    M[i, i], r[i] = 1.0, 1.0
            g[:, ch] = np.linalg.solve(M, r) if n else g[:, ch]
        gc = np.clip(g, GAIN_MIN, GAIN_MAX)
        self.clipped = {t: g[idx[t]].astype(np.float32) for t in tags if np.any(gc[idx[t]] != g[idx[t]])}
        return {t: gc[idx[t]].astype(np.float32) for t in tags}

    def clipped_note(self):
        """'F 2.91 -> 2.50, QR 0.31 -> 0.40': the cameras the last estimate clipped, with the channel clipped most
        (solved -> applied), or '' when none were."""
        out = []
        for t, raw in self.clipped.items():
            raw = np.asarray(raw, float)
            ap = np.clip(raw, GAIN_MIN, GAIN_MAX)
            k = int(np.argmax(np.abs(np.log(np.maximum(raw, 1e-9) / ap))))
            out.append(f'{t} {raw[k]:.2f} -> {ap[k]:.2f}')
        return ', '.join(out)

    # ------------------------------------------------------------------ stitching
    def _normaliser(self, present):
        """(1 / sum of the weights of the cameras that delivered a frame, per channel; the flat colours of the
        pixels no camera covers, 0 elsewhere: the body there, empty the rest) for that set of cameras. The stitched
        image is 0 wherever no camera is weighted, so adding the second gives those pixels their colour."""
        k = frozenset(present)
        if k not in self._norm:
            ws = self.wsum if k == frozenset(self.tags) else sum(
                (self.weight[t].astype(np.int32) for t in present), np.zeros((self.h, self.w), np.int32))
            covered = ws > 0
            inv = np.where(covered, 1.0 / np.maximum(ws, 1), 0.0).astype(np.float32)
            base = np.zeros((self.h, self.w, 3), np.uint8)
            base[~covered] = EMPTY_RGB
            base[self.body & ~covered] = BODY_RGB
            if len(self._norm) > 4:
                self._norm.clear()
            self._norm[k] = (cv2_merge3(inv), base)
        return self._norm[k]

    def stitch(self, frames, balance=False, estimate=True, smooth=1.0, paint_body=None, car=True):
        """{tag: RGB or grey uint8 frame} -> RGB uint8 view. balance applies the exposure gains, estimate re-measures
        them first; smooth < 1 blends the new gains into the old ones (no flicker on video). paint_body paints every
        body pixel (else only those no camera is weighted at); None takes the tables' paint_body (a panorama whose
        centre is inside the car paints it). car lays car.png over the view when there is one."""
        if paint_body is None:
            paint_body = self.paint_body
        cv2 = self.cv2
        frames = {t: self._rgb(f) for t, f in frames.items() if t in self.sensor and f is not None}
        if balance and estimate:
            new = self.estimate_gains(frames)
            for t, g in new.items():
                self.gains[t] = (1 - smooth) * self.gains[t] + smooth * g
        acc = self._acc
        acc.fill(0.0)
        present = []
        for t in self.tags:
            f = frames.get(t)
            if f is None:
                continue
            present.append(t)
            if self.box[t] is None:
                continue
            y0, y1, x0, x1 = self.box[t]
            h, w = f.shape[:2]
            m1, m2 = self._maps_for(t, w, h)
            warped = self._remap(f, m1, m2)
            roi = acc[y0:y1, x0:x1]
            if balance:
                cv2.accumulateProduct(warped.astype(np.float32),
                                      self._w3[t].astype(np.float32) * self.gains[t].astype(np.float32), roi)
            else:
                cv2.accumulateProduct(warped, self._w3[t], roi)
        inv, base = self._normaliser(present)
        cv2.multiply(acc, inv, dst=acc)
        if balance:                                     # (without gains every pixel is a mean of samples: <= 255)
            np.minimum(acc, 255.0, out=acc)
        out = acc.astype(np.uint8)                      # truncated, as core.stitch.stitch and bev_stitch.cpp do
        cv2.add(out, base, dst=out)                     # the flat colours where no camera is weighted
        if paint_body:
            out[self.body] = BODY_RGB
        if car and self.car is not None:
            m, a = self._car_m, self._car_a
            out[m] = (out[m] * (1 - a) + self._car_rgb * a).astype(np.uint8)
        return out


def cv2_merge3(a):
    """A float32 (h, w) array as (h, w, 3), contiguous, for OpenCV's per-element operations."""
    return np.ascontiguousarray(np.repeat(a[..., None], 3, axis=2))


def _read(path):
    import cv2
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'cannot read {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _frames_from_dir(folder, tags, file_tag=None):
    out = {}
    files = {os.path.splitext(f)[0].lower(): f for f in os.listdir(folder) if f.lower().endswith(EXTS)}
    for t in tags:
        # the camera tag, or the file-safe name the C++ stitcher and the remap files use
        f = files.get(t.lower()) or files.get((file_tag or {}).get(t, t).lower())
        if f:
            out[t] = _read(os.path.join(folder, f))
    return out


def _open(spec):
    import cv2
    if spec.isdigit():
        return cv2.VideoCapture(int(spec))
    if '!' in spec:
        return cv2.VideoCapture(spec, cv2.CAP_GSTREAMER)
    return cv2.VideoCapture(spec)


def default_tables(here=None):
    """The table folders next to this script's folder: the parent itself when it holds tables (a bird's-eye export),
    else each sub-folder of the parent that does (a panorama or bowl-view export)."""
    parent = os.path.dirname(os.path.dirname(os.path.abspath(here or __file__)))
    if find_table(parent):
        return [parent]
    out = []
    for d in sorted(os.listdir(parent)):
        p = os.path.join(parent, d)
        if os.path.isdir(p) and find_table(p):
            out.append(p)
    return out


def _outputs(specs, names, ap):
    """--out NAME=PATH (or one bare PATH for a single view) -> {view name: path}."""
    out = {}
    for s in specs:
        name, eq, path = s.partition('=')
        if eq and name in names:
            out[name] = path
        elif len(names) == 1:
            out[names[0]] = s
        else:
            ap.error(f'--out {s}: give NAME=PATH with NAME one of {", ".join(names)}')
    return out


def _write_image(path, img):
    import cv2
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or '.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise SystemExit(f'cannot encode {path}')
    buf.tofile(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--tables', action='append', default=[], metavar='DIR',
                    help='a folder of one view\'s remap tables (repeat for several views; default: the table folders '
                         'next to this one)')
    ap.add_argument('--frames', help='folder of still images named after the camera tags (F.png, QR.jpg ...)')
    ap.add_argument('--source', action='append', default=[], metavar='TAG=SPEC', help='live source for one camera')
    ap.add_argument('--out', action='append', default=[], metavar='[VIEW=]PATH',
                    help='output image (stills) or video (live) per view: VIEW=pano.png, or a bare path for one view')
    ap.add_argument('--show', action='store_true', help='show each stitched view in a window')
    ap.add_argument('--balance', action='store_true', help='balance exposure between the cameras')
    ap.add_argument('--every', type=int, default=15, help='live: re-estimate the gains every N frames')
    ap.add_argument('--frames-max', type=int, default=0, help='live: stop after N frames')
    ap.add_argument('--fps', type=float, default=30.0, help='live: the frame rate written into a video')
    ap.add_argument('--bench', type=int, default=0, metavar='N', help='stills: stitch N times and print the time')
    ap.add_argument('--paint-body', dest='paint_body', action='store_const', const=True, default=None,
                    help='paint the vehicle a flat colour in every view (default: as each view\'s tables say)')
    ap.add_argument('--no-paint-body', dest='paint_body', action='store_const', const=False,
                    help='show the vehicle as the cameras see it wherever one does')
    ap.add_argument('--no-car', action='store_true', help='do not lay a bowl view\'s car.png over it')
    ap.add_argument('--cuda', action='store_true', help='remap on the GPU when OpenCV has CUDA')
    a = ap.parse_args(argv)
    import cv2
    folders = a.tables or default_tables()
    if not folders:
        ap.error('no remap tables: give --tables DIR')
    views = [View.load(f, cuda=a.cuda) for f in folders]
    names = [v.name for v in views]
    if len(set(names)) != len(names):
        ap.error('two table folders have the same view name: ' + ', '.join(names))
    outs = _outputs(a.out, names, ap)
    tags = list(dict.fromkeys(t for v in views for t in v.tags))
    file_tag = {t: ft for v in views for t, ft in v.file_tag.items()}
    for v in views:
        print(f'{v.name}: {v.kind}, {len(v.tags)} cameras ({", ".join(v.tags)}) · {v.w} x {v.h} px · '
              f'{"CUDA" if v.cuda else "CPU"} remap', file=sys.stderr)
    opts = dict(paint_body=a.paint_body, car=not a.no_car)
    if a.frames:
        frames = _frames_from_dir(a.frames, tags, file_tag)
        missing = [t for t in tags if t not in frames]
        if missing:
            print(f'no image for {", ".join(missing)}', file=sys.stderr)
        for v in views:
            t0 = time.perf_counter()
            img = v.stitch(frames, balance=a.balance, **opts)
            print(f'{v.name}: stitched in {(time.perf_counter() - t0) * 1000:.1f} ms', file=sys.stderr)
            if a.bench > 0:
                t0 = time.perf_counter()
                for _ in range(a.bench):
                    img = v.stitch(frames, balance=a.balance, estimate=False, **opts)
                ms = (time.perf_counter() - t0) * 1000 / a.bench
                print(f'stitch {v.name} {v.w} x {v.h} from {len(v.tags)} cameras: {ms:.2f} ms per frame')
            if a.balance:
                for t, g in v.gains.items():
                    print(f'gain {v.name} {t:6s} {g[0]:.4f} {g[1]:.4f} {g[2]:.4f}')
                if v.clipped:
                    print(f'warning: {v.name}: gains clipped to {GAIN_MIN}-{GAIN_MAX}: {v.clipped_note()}',
                          file=sys.stderr)
            if v.name in outs:
                _write_image(outs[v.name], img)
            if a.show:
                cv2.imshow(f'Vantage {v.name}', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if a.show:
            cv2.waitKey(0)
        return 0
    if not a.source:
        ap.error('give --frames DIR or one --source TAG=SPEC per camera')
    caps = {}
    for s in a.source:
        tag, _, spec = s.partition('=')
        if tag not in tags:
            ap.error(f'{tag}: not a camera in the tables ({", ".join(tags)})')
        caps[tag] = _open(spec)
        if not caps[tag].isOpened():
            raise SystemExit(f'cannot open {spec}')
    writers = {}
    n = 0
    warned = {}
    t0 = time.perf_counter()
    try:
        while True:
            frames = {}
            for t, c in caps.items():                     # each camera's frame is read once for every view
                ok, f = c.read()
                if ok:
                    frames[t] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if not frames:
                break
            stop = False
            for v in views:
                img = v.stitch(frames, balance=a.balance, estimate=n % max(1, a.every) == 0,
                               smooth=1.0 if n == 0 else 0.3, **opts)
                if set(v.clipped) != warned.get(v.name, set()):      # once per change, not on every estimate
                    warned[v.name] = set(v.clipped)
                    if v.clipped:
                        print(f'warning: frame {n}: {v.name}: gains clipped to {GAIN_MIN}-{GAIN_MAX}: '
                              f'{v.clipped_note()}', file=sys.stderr)
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                if v.name in outs:
                    if v.name not in writers:
                        writers[v.name] = cv2.VideoWriter(outs[v.name], cv2.VideoWriter_fourcc(*'mp4v'), a.fps,
                                                          (v.w, v.h))
                    writers[v.name].write(bgr)
                if a.show:
                    cv2.imshow(f'Vantage {v.name}', bgr)
            if a.show and cv2.waitKey(1) & 0xFF in (27, ord('q')):
                stop = True
            n += 1
            if stop or (a.frames_max and n >= a.frames_max):
                break
    finally:
        for c in caps.values():
            c.release()
        for w in writers.values():
            w.release()
    dt = time.perf_counter() - t0
    print(f'{n} frames in {dt:.1f} s ({n / max(dt, 1e-9):.1f} fps)', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
