# Effective resolution

The coverage analysis gives one pixel density per ground cell: the pixels per centimetre on a small target that
**faces the camera** at that range. It is the right figure for a calibration board held up to the lens. It overstates
what the pixels resolve in two ordinary cases:

- the surface is seen at a slant (the road far from the car is seen at a few degrees);
- the lens and the pixel aperture blur detail that the pixel count could still sample.

The effective-resolution study puts numbers on both. It reads the coverage analysis's result and reports beside it.
**No figure of the coverage analysis changes.**

Where it is: `--effective-resolution [OUT.json|DIR]` in batch mode, the export format `effective_resolution`, the
assistant and MCP tool `get_effective_resolution`, and two rows in the Issues list once it has run, and the page **Analysis ▸ Effective
resolution** (the map, each camera at its worst edge cell, the MTF chart and the inputs with their status). Result
schema: `vantage.effective_resolution/1`.

## What it reports

Per ground cell of the region of interest and per camera that sees it, in px/cm:

| Figure | Meaning |
|---|---|
| `facing` | the coverage analysis's density: a target turned to the camera |
| `along` | on the ground, along the viewing direction (from the point under the camera outwards): the foreshortened one |
| `across` | on the ground, across the viewing direction |
| `ground` | the square root of the pixels per cm² of ground: comparable with `facing` |
| `vertical` | on an upright surface standing on the cell and turned to the camera, at `target_height_m` (0.5 m by default) |
| `effective` | `facing` times the share the system MTF leaves (below) |
| `effective_along` | `along` times the same share |

Per camera: the figures at its worst cell on the ROI's outer edge (the edge cell with the lowest `along`, among those
where it is the analysis's best camera), the system MTF at the centre of the image, and every input with its status.

Over the ROI: the share that reaches the minimum density (`analysis.min_density`, 3 px/cm by default) by each
figure, and the share that passes `facing` but fails `along` or `effective`.

On the sample project (six 128° cameras, 2 m ROI): 100 % of the ROI reaches 3 px/cm facing the camera and 45 % along
the ground. At the front camera's worst edge cell (2.7 m away, seen at 13° to the ground) the facing density is
3.15 px/cm and the density along the ground 0.81 px/cm.

## Slant: densities from the projection's Jacobian

A camera maps a point **X** = (X, Y, Z) in its optical frame to a pixel (u, v). The pixels a short step d**X**
covers are J·d**X**, with J = ∂(u, v)/∂(X, Y, Z), the 2 × 3 Jacobian of the projection (`Intrinsics.jacobian`).
For a surface through the point with unit tangent directions **t₁**, **t₂**:

- the density along **t₁** is |J·**t₁**| pixels per metre (divided by 100: px/cm);
- the area density is √|det [J·**t₁**, J·**t₂**]|: the square root of the pixels a square metre covers.

The study uses the ground's tangents (along and across the viewing direction) and a vertical surface's (across, and
straight up). The Jacobian is derived from the lens model itself, so the figures are exact for every projection the
app has, including fisheye lenses and lenses with distortion terms. Nothing is estimated with a cosine.

For a radially symmetric lens with image height r(θ) (millimetres, θ the angle off the axis), pixel pitch p, and
ρ = √(X² + Y²), R² = X² + Y² + Z², **e** = (X, Y)/ρ:

    ∂u/∂X = g·eₓ² + q·e_y²     ∂u/∂Y = (g − q)·eₓ·e_y     ∂u/∂Z = k·eₓ
    ∂v/∂X = (g − q)·eₓ·e_y     ∂v/∂Y = g·e_y² + q·eₓ²     ∂v/∂Z = k·e_y        (times fy/fx in the v row)

    g = r′(θ)·Z / (p·R²)        q = r(θ) / (p·ρ)        k = −r′(θ)·ρ / (p·R²)

On the axis q → r′(0)/(p·Z). For a rectilinear lens with distortion terms the chain rule goes through the plumb-bob
model (next section).

**Checks you can do by hand.** For a pinhole camera of focal length f (pixels) at height h, pitched down by p, a
ground point at depth Z along the optical axis, straight ahead:

    along the ground:   f·h/Z² pixels per metre
    across the ground:  f/Z
    up a wall there:    f·x/Z²   (x the ground distance)

The pitch drops out of the first: with Z = x·cos p + h·sin p and Y = h·cos p − x·sin p the image row is v = f·Y/Z and
dv/dx = −f·(sin p·Z + cos p·Y)/Z² = −f·h/Z². So for a level camera the density along the ground falls with the
*square* of the distance and the density across it with the distance: at ten times the range a lane marking is a
hundred times shorter in the image and ten times narrower.

On a target facing the camera the area density from the Jacobian is the coverage analysis's own figure,
√(r′(θ)·r(θ)/sin θ)/(p·range), to rounding. On the ground the area density is that figure times √sin α, α the angle
between the line of sight and the ground, for any lens. The density *along* the view is not a fixed multiple of it: on
a fisheye the radial and tangential sampling differ.

## Distortion terms of a rectilinear lens

A `rectilinear` lens may carry OpenCV's radial and tangential terms, `radtan` = (k1, k2, p1, p2, k3), the model of
Brown (1971) that OpenCV, ROS and KITTI call *plumb bob* or *radtan*. With x = X/Z, y = Y/Z, r² = x² + y²:

    x_d = x·(1 + k1·r² + k2·r⁴ + k3·r⁶) + 2·p1·x·y + p2·(r² + 2x²)
    y_d = y·(1 + k1·r² + k2·r⁴ + k3·r⁶) + p1·(r² + 2y²) + 2·p2·x·y
    u = cx + f·x_d        v = cy + f·(fy/fx)·y_d

- **Projection** (`Intrinsics.project_dirs`) applies it; `r_of_theta` carries the radial part (the tangential terms
  are not a function of θ).
- **The inverse** (`Intrinsics.unproject`) is iterative: Newton's method on both coordinates, started from the
  inverse of the radial curve, stopped when the pixel is reproduced within 10⁻¹² of the focal length. The tests hold
  the round trip pixel → ray → pixel to 10⁻⁶ px, and it agrees with `cv2.undistortPointsIter` to better than
  10⁻⁶ px.
- **Where the model ends.** A radial polynomial fitted to an image stops rising at some angle (about 51° for KITTI's
  lenses). Past it two rays would share a pixel. The lens's field ends half a degree before that angle, and a pixel no
  ray reaches comes back marked as outside the field.
- **Exports.** ROS `camera_info` and the KITTI calibration write the five terms as `plumb_bob`; the nuScenes
  sidecar (`vantage_distortion`) says `plumb_bob` with the five terms; Kalibr's `radtan` holds four terms, so a lens
  with k3 is fitted with the best of Kalibr's other models, as a fisheye is. Reading the written K and D back
  (`lens.lens_from_plumb_bob`) gives the same pixels: to 10⁻⁶ px for the YAML and JSON files, to the seven digits
  KITTI's files hold.
- **Other formats.** The simulator rig's `lens` block and the log replay's camera model carry `radtan`; the
  sample dataset, NAVSIM (`distortion`), Foxglove and Rerun (`D`), NCore (`radial_coeffs`, `tangential_coeffs`) and
  the stack exports' `vantage_lens` sidecar write the five terms; USD cameras get NVIDIA's
  `OmniLensDistortionOpenCvPinholeAPI` attributes and `vantage:lens:radtan`; the edge watchdog's lens table holds the
  radial part in its r(θ) samples and the tangential terms as `tangential`. HUGSIM's pinhole cannot hold them: its
  file's header names the cameras whose images must be undistorted first. Rectified outputs (`undistort`) of such a
  lens are an exact pinhole with zero `D`, as a fisheye's are.
- **Importing KITTI's raw calibration** (`reference_rigs.kitti_project(image='raw')`) makes each lens rectilinear
  with `D_xx`'s five terms, exactly. (Before round 18 the radial curve was followed by a Kannala-Brandt fit to about
  0.3 px and the tangential terms were dropped.)
- All terms zero is the default. A lens without them projects, exports and saves exactly as before; the `radtan` key
  is written into a project file only when a term is not zero.

What is left out is under Limits.

## The system MTF

A pixel count is a sampling rate. A sensor with pixel pitch p cannot represent detail finer than the Nyquist
frequency, 1/(2p) cycles per millimetre (half a cycle per pixel); how much contrast is left *at* that fineness is
another matter. The modulation transfer function (MTF) is the contrast a sinusoidal pattern keeps, against its spatial
frequency ν on the sensor. The study models the system's MTF as a product:

| Term | Formula | Inputs |
|---|---|---|
| Diffraction, circular aperture | (2/π)·(acos s − s·√(1 − s²)), s = ν·λ·N; zero from ν = 1/(λN) | wavelength λ, f-number N |
| Pixel aperture | \|sin(π·ν·w)/(π·ν·w)\| | w = fill factor × pixel pitch |
| Defocus (optional) | \|2·J₁(π·b·ν)/(π·b·ν)\| | blur circle b = (f²/N)·\|d − s\| / (d·(s − f)) |
| Motion blur (optional, off by default) | \|sin(π·ν·m)/(π·ν·m)\| | smear m during the exposure |
| Lens figure (where the library holds one) | exp(−(ν/νₑ)²) | a datasheet MTF at Nyquist |

- **MTF50** and **MTF10** are the lowest frequencies at which the product falls to 50 % and to 10 %. MTF50 tracks
  perceived sharpness; MTF10 is close to the finest detail still visible.
- They are given in cycles/mm, in cycles/pixel and as a share of Nyquist, and as cycles per degree at the image centre
  and at the edge of the horizontal field.
- The **MTF-limited density** is the pixel density times min(1, ν/ν_Nyquist) at the chosen level (`criterion`,
  MTF50 by default): the density of an ideal sampler that resolves as much.

The defocus term changes with the object's distance, so the MTF-limited share is worked out per ground cell.

Example (the sample's camera: 3 µm pixels, f/2, 0.55 µm): the diffraction cut-off is 909 cycles/mm, Nyquist 167. At
Nyquist the diffraction term is 0.77 and the pixel term 0.64, so the system keeps 49 % in focus. MTF50 is at 98 % of
Nyquist, MTF10 at 171 %. At the ROI edge, 2.7 m away, the defocus term brings MTF50 down to 75 % of Nyquist.

## What is a datasheet value and what is assumed

Each camera's result lists every input with its status (`inputs`).

| Input | Source |
|---|---|
| Pixel pitch | the module's (datasheet) |
| f-number | the lens's when the library states it (`datasheet`); otherwise **f/2.0, marked `assumed`** (`assumed_f_number`). Most of the built-in e-con lenses state no aperture |
| Wavelength | **assumed** from the sensor's band: 0.55 µm for a visible or event sensor, 0.85 µm for NIR, 10 µm for LWIR (`wavelength_um` overrides) |
| Fill factor | **assumed** 1 |
| Focus range | the lens's stated range where it has one; without one there is no defocus term |
| Focus distance | **derived, assumed**: no datasheet in the library states it. The stated range is read as a depth of field, which puts the focus at 2·near·far/(near + far): twice the near limit when the far limit is infinity |
| Lens MTF | only FLIR's Boson+ thermal lenses state one (MTF at Nyquist, on axis). It is read as the lens's own MTF and a Gaussian roll-off brings the diffraction term down to it |
| Motion blur | none unless set (`motion_blur_px`, `--resolution-motion-px`) |

The smear a given speed, yaw rate and exposure cause, and a rolling shutter's skew, are worked out by the
[motion-and-shutter study](motion-and-shutter.md).

The focus assumption is consistent with the rest of the app: for the H05R2 lens (2.62 mm, f/2, 0.35 m to infinity) it
gives a blur circle of 4.9 µm at infinity, the 5 µm circle of confusion the module editor's hyperfocal figure uses.

## Findings

Two findings, each a warning in the Issues list once the study has run for the design (its action is `resolution`):

- **Ground slant**: a share of the ROI (1 % or more) passes the minimum density facing the camera but not along the
  ground. The message names the worst point, the camera, the angle to the ground and both densities. Batch mode exits
  with 3.
- **MTF**: a share of the ROI passes by pixel count but not once the MTF is counted.

`issue_density` sets another threshold than the analysis's minimum; `issue_min_pct` the share a finding needs.

## The KITTI library lens

The library's KITTI lens (`kitti_4mm`, `kitti_4mm_mono`) used to be the paper's nominal figure: 4 mm, no distortion.
On the 1392-pixel image that is a 78.0° horizontal field. The dataset's own calibration (raw data, 2011-09-26, K and
D of the four cameras) gives focal lengths of 4.20 to 4.60 mm and, with the barrel distortion, 82.6° to 91.2°. The
paper's "opening angle ~90°" is the horizontal field. The lens is a 4–8 mm varifocal set by hand, so the four units
differ.

The entries are now the calibrated lens: 4.59 mm for the two greyscale cameras and 4.33 mm for the two colour ones
(the mean of each pair), with the four cameras' mean radial curve (k1 −0.37, k2 0.19, k3 −0.06) written as
Kannala–Brandt terms, within 0.6 px. The image ends at the corner of the calibrated 1392 × 512 image (44° and 48° off
the axis); the sensor's corners beyond it were never calibrated. The model's horizontal field is 82.9° and 88.3°.
One car on one day.

## Validation

The validation suite's model `resolution` has seven checks (`--validate-models resolution`). Each reference is worked
out apart from the code it checks.

| Check | Compared with | Band |
|---|---|---|
| `ground_foreshortening` | the closed form for a pinhole camera at height h and pitch p, derived in the check | 10⁻⁹ relative |
| `jacobian` | central finite differences of the projection, for every lens model | 10⁻⁶ relative |
| `facing_density` | the coverage analysis's own density formula | 10⁻⁹ relative |
| `mtf_diffraction` | the overlap of two discs by quadrature (a circular pupil's autocorrelation) | 10⁻⁶ |
| `mtf_pixel` | the Fourier integral of a box and the Hankel integral of a disc by quadrature; the thin-lens blur circle | 10⁻⁶ |
| `mtf50` | SciPy's `brentq` on the product of the terms written out separately | 10⁻⁶ relative |
| `radtan_opencv` | `cv2.projectPoints` and `cv2.undistortPointsIter`, KITTI's four calibrated lenses and three others | 10⁻⁶ px |

They show the formulas are what they claim to be and that the code follows them. They do not show that a real lens
reaches the diffraction limit, or that a real unit is focused where the model assumes.

## Limits

- **No measured MTF of a real lens is in the library.** Aberrations beyond diffraction are not modelled, except the
  roll-off fitted to a datasheet figure where one exists. The MTF figures are an upper bound on what a real lens of
  that aperture resolves. A measured MTF50 (from a slanted-edge chart) replaces all of it.
- **The on-axis MTF is used over the whole field.** No library lens carries an off-axis MTF figure, so the edge row
  differs from the centre only in its angular sampling. Real wide-angle lenses lose contrast towards the edge.
- **Geometric defocus** (a uniform blur disc) overstates the loss when the blur circle is close to the diffraction
  spot, and it rests on the assumed focus distance.
- Demosaicing, an optical low-pass filter, sharpening, compression and noise are left out.
- The ground is the flat plane of the coverage analysis. With a road profile switched on, the visibility follows the
  road and the slant is still that of the flat plane; the result says so.
- The vertical surface takes the ground cell's visibility. The body can hide the point at that height where it does
  not hide the ground.
- **Distortion terms: what is left.** Projection, the inverse, the density, the Jacobian, the coverage analysis,
  every export, the CARLA rig and its ground truth, the ego layers, the log replay's camera model and rasteriser, the
  gradient refinement, the perception studies' pixel density, the ray maps and the edge watchdog read a rectilinear
  lens's `radtan`. Still without them:
  - the 3D view's camera light (a GPU shader), which lights the plain pinhole's field;
  - HUGSIM's camera file, whose format is a pinhole (the header says which cameras are affected);
  - the USD camera's `OmniLensDistortionOpenCvPinholeAPI` attribute names were written from memory of NVIDIA's page
    and could not be checked against Omniverse on the build machine: the same terms are in `vantage:lens:radtan`,
    and a reader that knows neither renders the undistorted pinhole;
  - the headline density (`density_px_per_cm`) and the perception studies' density use the radial terms only; the
    Jacobian has the tangential ones.
  No built-in lens carries tangential terms (the library's KITTI lens follows its radial curve with Kannala-Brandt
  terms); a lens imported from a raw KITTI calibration or made with `lens_from_plumb_bob` does.

## Sources

- J. W. Goodman, *Introduction to Fourier Optics*, 3rd ed., Roberts & Company, 2005, ch. 6: the transfer function of
  a diffraction-limited system; a circular pupil's is its autocorrelation.
- G. D. Boreman, *Modulation Transfer Function in Optical and Electro-Optical Systems*, SPIE Press, 2001: the detector
  footprint, motion and defocus terms of a system MTF.
- D. C. Brown, "Close-range camera calibration", *Photogrammetric Engineering* 37(8), 855–866, 1971: radial and
  decentring distortion.
- J. Kannala and S. S. Brandt, "A generic camera model and calibration method for conventional, wide-angle, and
  fish-eye lenses", *IEEE TPAMI* 28(8), 2006: the fisheye model.
- OpenCV, *Camera Calibration and 3D Reconstruction*: the plumb-bob model's conventions.
- A. Geiger, P. Lenz, C. Stiller and R. Urtasun, "Vision meets robotics: The KITTI dataset", *IJRR* 32(11), 2013, and
  the KITTI raw data calibration of 2011-09-26 (`calib_cam_to_cam.txt`).

The book and paper references are cited from the author's knowledge of them and were not re-read while writing this
page: check a section or page number against the source before you cite it elsewhere.
