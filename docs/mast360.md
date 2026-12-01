# 360 camera mast

A consumer 360 camera (two fisheye lenses back to back in one body) on a mast above a roof rig records a 360 video
from higher up than the rig's own cameras. How high it goes is a trade: higher, the car's body hides less of the
ground round it; higher still, the camera hits a car-park ceiling and the mast shakes. This study puts numbers on the
trade, and makes the camera and its mast real parts of the rig so that every other study sees them. It changes no
other figure until you place the camera on the car.

Where it is: the page **Analysis ▸ 360 camera mast**, `--mast360 [OUT.json|DIR]` in batch mode
(`--mast360-heights H[,H…]`, `--mast360-clearance M`, `--mast360-at X,Y,Z`), the export format `mast360`, the
assistant and MCP tool `get_mast360`, and rows in the Issues list once it has run. Result schema:
`vantage.mast360/1`; the printable parts' file: `vantage.mast360_parts/1`. Settings: `analysis.mast360`
([project format](project-format.md)).

Frame: the vehicle's (ISO 8855: x forward, y left, z up, origin at the rear-axle centre on the ground). Azimuth about
the mast is measured from x towards y (0 ahead, 90 to the left, 180 behind), elevation up positive.

## The camera is a proxy

No product is modelled. The library holds a **Consumer 360 camera (proxy)** module and a **360 fisheye (proxy)** lens
(ids `proxy360`, `proxy360_fisheye`), each note starting with `PROXY`:

| Figure | Value | Basis |
|---|---|---|
| Projection | equidistant, r = f·θ | assumed (typical of consumer 360 lenses) |
| Field | 200° circular per lens | assumed |
| Angular resolution | 16 px/deg (f = 916.7 px; a 5760 px panorama) | assumed; settable on the page |
| Lens separation | 0.03 m, back to back | assumed |
| Body | 46 × 120 × 24 mm (width × height × thickness), 25 mm of it above the lens centres | assumed |
| Mass | 0.18 kg (90 g on each lens's record, so a mass budget counts it once) | assumed |

Edit them in the module editor (the module's size there is one lens's share of the body round its lens, so that the
lens's housing stays inside the body; the whole body is a rig part, below).

## The unit

**Place on the car** on the page (one undo step) adds:

- two cameras, `360A` facing the unit's heading and `360B` facing the other way, `sep` apart along that line, level,
  on the proxy module and lens, with no port and no sync line (a consumer camera records on its own);
- the mast, a rig part (`360 mast (tube)`, a vertical cylinder of the tube's outer diameter) from the mount surface
  `base_z` up to the camera body's underside; it blocks and can carry other parts;
- the camera body, a rig part (`360 camera body (proxy)`, a box) round the lenses, which blocks the other cameras'
  views and the 360 camera's own.

**Move** moves all four together; **Take off** removes them. No other camera, port, sync line or stream changes.
Rig parts belong to the project rather than to a variant, so a project has one 360 mast. `h` is the height of the lens
centres above the mount surface; the camera's top is at `base_z + h + body above the lens`.

## What the study reports, and how

For each mast height in the settings (default 0.3, 0.5 and 0.8 m, with the unit's own height and the recommended one
added), on a copy of the project with the unit moved to that height:

**Clearance.** The camera's top against the clearance limit (default 2.10 m, a basement car park). An issue when the
unit as placed is over it.

**The view down, per direction.** Every `az_step_deg` (1°) about the mast, scanning down from the horizon in
`el_step_deg` (0.1°) steps: the last elevation either lens still sees (inside its image circle, and not blocked in
the engine's occlusion cube map from that lens's own position: the body, the rig parts, the housings), and the ground
distance where that ray lands, lens z / tan(−elevation) on flat ground at z 0. What blocks the next step down is
named: a housing, a rig part (the point lies inside it), or the body's part with the point where the ray meets the
body's own surface. This is the scan of the lead's hand study; ground seen again past a gap lower down shows in the
map, not in the limit.

**Hidden ground.** On a `cell_m` (0.05 m) grid within `radius_m` (6 m) of the mast, a ground point is seen when
either lens sees it (`core.analysis.eval_points`: in the image and nothing nearer on the ray). The hidden area counts
the ground under the car too. "Out to" is the farthest ground distance of the per-direction limit.

**The rig cameras.** Every other visible camera of the variant, wide or narrow: points on the mast (36 round, 40 up)
and on the body's six faces are projected into its lens (in its field; seen when nothing in the cube map is nearer),
and its image is sampled on 192 columns (rows in proportion) inside the image circle, each pixel's ray traced
exactly to the mast's cylinder and the body's box and kept when the cube map has nothing nearer: the share of its
image the mast and the body take.

**Stiffness.** The mast as a cantilever clamped at `base_z`, length L from there to the body's underside, the camera
a point mass M on its top: the first bending mode

    f₁ = (1/2π) · √(3EI / (L³ · (M + 33/140 · m)))

(Rayleigh's estimate: the tube's own mass m moves with 33/140 of its weight), and the top's deflection under 1 g
sideways, δ = M g L³ / (3EI) + w g L⁴ / (8EI) with w the tube's mass per metre. I = π/64 · (D⁴ − d⁴) of the tube.
The tube defaults to aluminium 6061-T6 (E 68.9 GPa, ρ 2700 kg/m³, typical handbook values) 25 × 2 mm. A mode under
`min_mode_hz` (30 Hz by default, assumed: road and body vibration is strongest below it) is an issue. The camera's
centre of mass sits above the tube's top in reality, which lowers the mode a little; the clamp is taken as rigid.

**GNSS.** For each visible GNSS antenna of the variant: its horizontal distance from the mast, and the share of its
sky above the mask (default 10°) whose rays meet the mast, the camera body or the two lenses' housings first
(`core.gnss.sky_view`: solid-angle weighted, each blocked ray given to the nearest thing it meets). Over 1 % is an
issue.

**Sensors in the way.** A visible lidar, radar, GNSS antenna or IMU whose housing (`core.sensors.body_box`) the tube
runs through, between the mount surface and the top of the tallest height studied (in plan within the tube's radius of
the housing): a serious issue once the mast is on the car, a note before (the default place, over the cameras' centre,
is also where a roof lidar tends to sit). The placement lists them under `clashes`.

**The recommendation.** The highest h, to the centimetre, whose top stays under the clearance limit less a margin
(`clearance_margin_m`, 0.02 m: ride height with load, the mast's sway), unless the settings say clearance does not
matter, and whose first mode stays at or above `min_mode_hz`; and at least long enough for the body to clear the
mount by 2 cm. Its reasons are listed: which limit sets it, the stiffness, the hidden ground against the highest and
lowest heights studied, the rig cameras, the GNSS sky.

## The printable parts

`core.mast_bracket` makes, with the same solids and mesher as the camera brackets (closed, consistently wound meshes,
checked edge by edge; binary STL):

- **Top adapter.** A sleeve over the tube's top end (a cross pin hole across lens A's heading: drill the tube on the
  same line) and a plate with a pocket the shape of the camera body's underside (its thickness along lens A, its
  width across), so the camera cannot turn on its 1/4"-20 bolt; the bolt goes up through the plate from a hex pocket
  that holds its head (7/16 in across flats, 5/32 in high: ASME B18.2.1, nominal). A V notch on the rim marks lens A.
- **Base clamp**, saddle and cap round the rig frame member (round or square tube), closed by two M5 (or M4) bolts
  from below with the nuts in hex pockets (ISO 4762 / 4032 figures, as the brackets use), the saddle carrying a
  socket for the mast with a cross pin hole. Vantage does not know the rig frame's tube: until its size is given,
  this part is not made and the parts file says what it needs.

Material: ASA by default (the brackets' choice for outside the car: stands about 95 °C and UV). The parts file lists
each part's size, mass, mesh check and notes, and the mast tube's cut length for the recommended height.

## Reference

The lead's hand study on the owner's rig (four STURDeCAM31 + H05R2 cameras on a roof frame at 1.58 m on the Tigor
template body, the mast at (1.00, 0.00)): the tests reproduce it to 0.3° and 0.05 m.

| h (m) | Lens z | Top z | Ahead | 45° | Side | 135° | Behind | Hidden | Out to | Mode |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.30 | 1.88 | 1.905 | −27.6°, 3.60 m | −29.6°, 3.31 m | −40.1°, 2.23 m | −30.5°, 3.19 m | −27.9°, 3.55 m | 32.1 m² | 4.47 m | 172 Hz |
| 0.47 | 2.05 | 2.075 | −31.0°, 3.41 m | −34.8°, 2.95 m | −46.6°, 1.94 m | −37.0°, 2.72 m | −33.2°, 3.13 m | 25.0 m² | 3.65 m | 67 Hz |
| 0.50 | 2.08 | 2.105 | −31.6°, 3.38 m | −35.4°, 2.93 m | −47.8°, 1.89 m | −37.9°, 2.67 m | −34.2°, 3.06 m | 24.2 m² | 3.62 m | 59 Hz |
| 0.80 | 2.38 | 2.405 | −37.1°, 3.15 m | −43.0°, 2.55 m | −56.1°, 1.60 m | −46.4°, 2.27 m | −42.1°, 2.63 m | 18.5 m² | 3.34 m | 24 Hz |

Ahead the bonnet's front edge (about x 3.2, z 0.73) sets the limit, behind the boot lid. No rig camera has any of
the mast or the 360 body in its lens field at any of these heights. With a 2.10 m limit and the body 25 mm above the
lenses the recommendation is h 0.47 m (top 2.075 m).

## Limits

Only the vehicle, its rig parts and its sensors' and cameras' housings block: cables, the clamp and the environment
are not modelled, and a rig frame that is not a rig part in the project does not block. The ground is flat. The 360
camera's own stitch (the parallax between its two lenses) is not studied here; the 360 video stitch study covers the
rig cameras' panorama. The proxy's figures are assumed: replace them with your camera's.
