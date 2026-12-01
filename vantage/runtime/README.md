# Reference stitchers

Small programs that turn one frame per camera into a stitched view, using the remap tables Vantage exports: the
bird's-eye view (`bev_lut.txt`, `bev_lut.json`, `bev_lut.npz`, `<tag>_map.bin`, `<tag>_weight.bin`, `body_mask.bin`
in the folder above this one), and the live views of round 20 (one folder per view, laid out the same way:
`<view>.json`, `<view>.npz`, `<view>.txt`, `<tag>_map.bin`, `<tag>_weight.bin`, `body_mask.bin` and, for a bowl
view, `car.png`). Use them to see the tables work on the vehicle, and as the reference a production pipeline (NPP,
VPI, CUDA or OpenGL) is checked against: they match Vantage's own stitcher to within a grey level.

## C++ (`bev_stitch.cpp`)

No dependencies; OpenMP when the compiler has it. The `vbev` namespace (`load`, `estimate_gains`, `stitch`) is the
part to embed in a capture loop; `main` reads binary PGM/PPM frames and writes a PPM.

```sh
g++ -O3 -std=c++17 -fopenmp bev_stitch.cpp -o bev_stitch      # or: cmake -B build && cmake --build build
./bev_stitch .. out.ppm F.ppm R.ppm ML.ppm MR.ppm QL.ppm QR.ppm   # frames in bev_lut.txt order
./bev_stitch .. out.ppm --frames captures/ --balance --bench 200  # captures/<tag>.ppm or .pgm; timing
./bev_stitch --tables ../pano pano.ppm --frames captures/          # any view's folder (or its <view>.txt)
```

`--tables DIR` reads any view's manifest (`bev_lut.txt`, else `<folder name>.txt`); the old command line (the table
folder first) still works. `--paint-body` / `--no-paint-body` override the tables' `paint_body` (see below). The C++
program does not lay a bowl view's `car.png` over the view (it reads no PNG); `view_stitch.py` does.

## Python (`view_stitch.py`, `bev_stitch.py`)

numpy and OpenCV only. Stills, or live V4L2 / GStreamer / RTSP sources; `--cuda` remaps on the GPU when OpenCV was
built with CUDA (Jetson).

`view_stitch.py` stitches any view, and several views from one capture (each camera's frame is read once):

```sh
python3 view_stitch.py --tables ../pano --frames captures/ --out pano.png --balance
python3 view_stitch.py --tables ../pano --tables ../bowl_front_left \
    --source F=/dev/video0 --source ML=/dev/video1 --source R=/dev/video2 --source MR=/dev/video3 \
    --out pano=pano.mp4 --out bowl_front_left=bowl.mp4 --balance --show
python3 view_stitch.py --tables ../pano --frames captures/ --bench 100      # time per frame
```

Without `--tables` it takes every table folder next to this one (or the parent folder itself, for the bird's-eye
export). `--out NAME=PATH` names the view (its folder name); a bare path is enough for one view. `--no-car` leaves a
bowl view's car out; `--paint-body` / `--no-paint-body` paint the body or show it, whatever the tables say.

For speed it converts each camera's maps to fixed point once (`cv2.convertMaps`), remaps only the box of output pixels
the camera is weighted in, accumulates with `cv2.accumulateProduct` into one float32 image and estimates the exposure
gains from sparse samples of the pixels two cameras share.

`bev_stitch.py` is the bird's-eye stitcher as before (same options, unchanged):

```sh
python3 bev_stitch.py --frames captures/ --out bev.png --balance
python3 bev_stitch.py --source F=/dev/video0 --source R=/dev/video1 --source ML=/dev/video2 \
    --source MR=/dev/video3 --source QL=/dev/video4 --source QR=/dev/video5 --balance --show
```

## What the tables mean

For output pixel `p` and camera `c`: `map_c[p]` is where to sample that camera, in sensor pixels with pixel centres at
`i + 0.5` (scale by `frame_width / sensor_width` for another resolution, subtract 0.5 for OpenCV-style sampling); -1
where the camera does not contribute. `weight_c[p]` (0..255) is its share; the shares of all cameras sum to about 255.

    out[p] = sum_c weight_c[p] * gain_c * sample(frame_c, map_c[p]) / sum_c weight_c[p]

`--balance` estimates `gain_c` per camera and channel from the pixels two cameras share (Brown and Lowe gain
compensation), so cameras that auto-exposed differently meet without a step in brightness. On video it re-estimates
every few frames and smooths the gains so the view does not flicker.

`body_mask` marks the vehicle. In the bird's-eye view and a bowl view no camera is weighted there and the stitchers
paint it a flat colour (a bowl view's `car.png`, RGBA, goes over it). In a panorama whose centre is over the roof (a
roof rig) the tables show the roof as the best camera sees it; when the centre is inside the car (a body-mounted rig)
the cameras see only its flanks there, and the tables say `paint_body` (`<view>.json`, and `paint_body 1` in the
manifest): both stitchers then paint it dark grey. `--paint-body` and `--no-paint-body` override the tables.

## Views

Each view's `<view>.json` says what its pixels are:

- **`pano`**, the 360 equirectangular panorama, in the vehicle frame (ISO 8855: x forward, y left, z up). Column `u`
  of `W` is azimuth `180 − 360·(u + 0.5)/W` degrees (forward in the middle, the car's left to the left); row `v` of
  `H = W/2` is elevation `90 − 180·(v + 0.5)/H` degrees. The centre, the cameras and the seams are those of
  Vantage's 360 stitch study (`centre`, `seams`). `surface` says what the directions are projected onto: `bowl` (the
  surround view's floor and wall, `bowl`; above the rim the sphere at `stitch_m`, 0 = far) or `sphere` (`stitch_m`).
- **`bowl`**, the 3D bowl seen by a virtual camera (`virtual_camera`: its position, yaw, pitch positive down and roll
  as a Vantage camera, the focal length in pixels and the projection, pinhole or equidistant fisheye, principal point
  at the image centre). Pixels whose ray misses the bowl are empty.
- **`bev`**, the bird's-eye view (`bev_lut.json`): unchanged.

### A 360 video players recognise

An equirectangular MP4 needs spherical-video metadata before YouTube, VLC or a headset treat it as 360. Add it with
Google's Spatial Media Metadata Injector (github.com/google/spatial-media), which writes the standard boxes:

```sh
python spatialmedia -i pano.mp4 pano_360.mp4
```

Do not edit the MP4's boxes by hand. (This is the usual tool; it is not run or tested by Vantage.)

### Timing

Measured on the laptop Vantage is developed on (x86-64, 24 threads, OpenCV 4.13, g++ 15.2 with `-O3 -fopenmp`) while
other work kept it busy (load about 12), so read them as upper bounds: the median of three `--bench` runs, one
stitch per frame without `--balance`, the owner's rig (four STURDeCAM31 with the H05R2 lens on a roof frame and the two
narrow H03R2 cameras, frames at the full 1920 x 1536; the panorama stitches the four wide cameras its study picks).

| view | size | `view_stitch.py` | `bev_stitch.cpp` |
|---|---|---|---|
| panorama | 3840 x 1920 | 69 ms | 21 ms |
| bowl view (front_left) | 1280 x 720 | 11 ms | 7 ms |
| bird's-eye (0.02 m per pixel) | 425 x 328 | 0.5 ms | 7 ms |

A 1920-wide panorama preview stitches in about 15 ms in Python. `--balance` re-estimates the gains every `--every`
frames (15); an estimate costs about 45 ms on the 1920-wide panorama. Building the tables in Vantage takes about 7 to
10 s for a 3840-wide panorama projected onto the bowl (3 to 4 s onto the sphere), about 2 s for a 1920-wide one and
2 to 3.5 s for a 1280 x 720 bowl view.

The CUDA path (`--cuda`) is untested here: this machine has no CUDA device in use.

## Licence

The stitchers, `CMakeLists.txt` and this README are licensed under the **Apache License 2.0** (`LICENSE` in this
folder), not under the GPL that covers the rest of Vantage, so they can be built into proprietary and production
software (an ECU's surround-view pipeline, a data-collection recorder) without opening that software's source. Keep
the licence notice when you copy them.

The remap tables and every other file Vantage exports (calibration, URDF, dataset tables, reports, meshes, images) are
the output of the program, made from your project: they are yours, under no licence of Vantage's, and can be used
anywhere.
