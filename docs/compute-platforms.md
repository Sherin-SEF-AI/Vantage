# Compute platforms

What the cameras, lidars and radars plug into is data in Vantage, not an assumption: a **compute platform** describes
one computer of the rig, and a project holds one or more **units** of them (two recorders, say). The link budget, the
port checks, the camera limit, the power budget and the recording budget read it. A project that names no platform is
on the default one, the Jetson AGX Orin with two 4-port GMSL2 deserializers that Vantage assumed before, and reports
exactly what it did.

The code is `vantage/core/platforms.py`; the project file's side is in [project-format.md](project-format.md)
(*The ecu*).

## The model

A platform states:

| part | figures |
|---|---|
| deserializers | how many, the camera ports of each, the link type (GMSL2, GMSL3, FPD-Link III, or any other name), the forward link rate of one camera link (Gbit/s), the CSI-2 lanes and the lane rate each deserializer hands its images over |
| Ethernet | ports and their speeds (for lidars and radars) |
| CPU and GPU | their class, in words (not used in a calculation) |
| power | idle, typical and the top power mode (W); the power budget counts the top power mode |
| storage | NVMe slots, the sustained write of one drive (MB/s), the interface in words |
| basis | for each figure, `datasheet: <source>` or `assumed: <why>` |

**Units and ports.** The first unit is the project's compute record (the Compute inspector); further units follow it.
A camera's port is one number that counts through the units in order: with 8 ports on the first unit and 8 on the
second, ports 1–8 are the first unit's and 9–16 the second's, so the port names the unit, the deserializer and the
link (`Recorder 2 · deserializer A, link 1`). A lidar or radar names its unit at the start of its port text (`2:eth1`,
`U2:eth0`, or the unit's name and a colon); without one it is on the first unit.

**The arithmetic.** A camera's link carries

    width × height × frames per second × bits per pixel × overhead

where the bits per pixel and the overhead factor are the project's (Compute inspector: 16 bit for YUV 4:2:2, 1.10 for
blanking and protocol). The link's capacity is the serial link's rate; a deserializer's CSI-2 output is its lanes ×
its lane rate, shared by its cameras. Worked by hand (the validation check `compute.link_arithmetic` repeats it):

| camera | one link | of the link | four on one quad deserializer | of 4 × 2.5 = 10 Gbit/s CSI-2 |
|---|---|---|---|---|
| 1920 × 1536, 30 fps, 16 bit, × 1.10 | 2 949 120 × 30 × 16 × 1.10 = 1 557 135 360 bit/s = 1.557 Gbit/s | 25.95 % of 6 Gbit/s GMSL2 | 6.229 Gbit/s | 62.29 % |
| 3840 × 2160, 30 fps, 12 bit, × 1.10 | 3 284 582 400 bit/s = 3.285 Gbit/s | 54.74 % | 13.138 Gbit/s | 131.38 %: over |
| 3840 × 2160, 60 fps, 12 bit, × 1.10 | 6 569 164 800 bit/s = 6.569 Gbit/s | 109.49 %: over the GMSL2 link | | |

**Ethernet.** Each lidar and radar whose interface names an Ethernet link (…BASE-T…) loads its unit with what it
sends (the recording budget's figure). With no more such sensors than ports, each has a port of its own and the
busiest sensor is put on the fastest port; with more, they share a switch whose uplink goes into the unit's fastest
port, and their sum is checked against that port.

**Storage.** Each unit records what is connected to it: its cameras by port, its lidars and radars, and on the first
unit the GNSS/IMU/CAN extra and any camera without a port. The unit's write rate is its NVMe slots × the sustained
write per drive. The recording budget's sustained write is the sum over the units until you type your own figure
there; a typed figure is shared between the units in proportion to their own. A unit's disks are judged by the
recording budget's rule: what it records × the write headroom (1.3×) must fit the write rate; the links' 80 % margin
is not put on top of the headroom, so one disk has one verdict on both pages.

**Power.** The power budget's compute figure is the first unit's top power mode until you type your own; every
further unit is a load of its own (`compute:2` …) at its platform's figure, in the enclosure with the first.

**Cables.** A camera's cable runs to the unit its port is on, a lidar's or radar's to the unit its port text names;
a camera without a port, a GNSS antenna and an IMU go to the first unit. This holds for the Manhattan estimate
(`rules.route_length`), the routed harness (each run's `to` names the unit; the JSON lists the further units as
`further_compute_units`, the drawing shows each as a square), the power cable of a lidar or radar, and the wiring
sheet. A further unit's position is its `x`, `y`, `z` in `ecu.units` (the first unit's position until you set one).
With one unit every length is what it was.

**Exports that are a Jetson's.** The Jetson camera config (`jetson_cameras.json`) takes its deserializers and each
camera's deserializer and link from the layout (`A`–`D` on the 4 × 4 platform, `2A` … on a second unit), and its
`/dev/videoN` guess counts from 0 on each unit. With several units it also lists them (`units`) and gives each
camera its `unit`; a camera on a unit that is not a Jetson has no `device`, and a note says so. When no unit is a
Jetson (an x86 PC, a DRIVE AGX) the file is not written: the export says why, the export window's preview shows
"Not available" with the reason, and `--export` without `--formats` leaves it out with a line on stderr. A platform
of your own whose name does not say what it is is written, with a note to check. The default device a live view
offers (`/dev/video<n>`) follows the same count.

## The library

(d) = from the maker's data sheet, (a) = assumed. `get_compute_links` with `library` and the JSON export give every
figure with its source or reason.

| id | platform | camera ports | link, Gbit/s | CSI-2 per deserializer, Gbit/s | Ethernet, Gbit/s | power idle / typical / top, W | NVMe × MB/s |
|---|---|---|---|---|---|---|---|
| `jetson_agx_orin_gmsl2_2x4` | Jetson AGX Orin, 2 × 4-port GMSL2 (the default) | 2 × 4 (a) | GMSL2 6 (d) | 4 × 2.5 = 10 (d) | 1 × 10 (d) | 15 (a) / 30 (a) / 60 (d) | 1 (d) × 1500 (a) |
| `jetson_agx_orin_gmsl2_4x4` | Jetson AGX Orin, 4 × 4-port GMSL2 | 4 × 4 (a) | GMSL2 6 (d) | 4 × 2.5 = 10 (d) | 1 × 10 (d) | 15 (a) / 30 (a) / 60 (d) | 1 (d) × 1500 (a) |
| `jetson_agx_orin_gmsl3_2x2` | Jetson AGX Orin, 2 × 2-port GMSL3 | 2 × 2 (a) | GMSL3 12 (d) | 4 × 2.5 = 10 (a) | 1 × 10 (d) | 15 (a) / 30 (a) / 60 (d) | 1 (d) × 1500 (a) |
| `jetson_agx_orin_fpdlink3_2x4` | Jetson AGX Orin, 2 × 4-port FPD-Link III | 2 × 4 (a) | FPD-Link III 4.16 (d) | 4 × 1.6 = 6.4 (d) | 1 × 10 (d) | 15 (a) / 30 (a) / 60 (d) | 1 (d) × 1500 (a) |
| `drive_agx_orin_devkit` | NVIDIA DRIVE AGX Orin Developer Kit, 4 × 4-port GMSL2 | 4 × 4 (d) | GMSL2 6 (d) | 4 × 2.5 = 10 (d) | 2 × 10, 10 × 1, 6 × 0.1 (a) | 45 (a) / 75 (a) / 100 (a) | 1 (a) × 1500 (a) |
| `x86_ipc_gmsl2_2x4` | x86 industrial PC with an 8-port GMSL2 frame grabber | 2 × 4 (a) | GMSL2 6 (d) | 4 × 2.5 = 10 (d) | 2 × 10, 2 × 1 (a) | 60 (a) / 150 (a) / 300 (a) | 2 (a) × 1500 (a) |
| `x86_ipc_gmsl2_1x4` | x86 industrial PC with a 4-port GMSL2 frame grabber | 1 × 4 (a) | GMSL2 6 (d) | 4 × 2.5 = 10 (d) | 2 × 10, 2 × 1 (a) | 60 (a) / 150 (a) / 300 (a) | 2 (a) × 1500 (a) |

Sources of the data sheet figures:

- **GMSL2 link, 6 Gbit/s**: Analog Devices GMSL2 serializer and deserializer data sheets (MAX96717, MAX96712):
  forward link 3 or 6 Gbit/s.
- **CSI-2, 4 lanes × 2.5 Gbit/s**: Analog Devices MAX96712 data sheet (quad GMSL2/GMSL1 deserializer): MIPI CSI-2
  D-PHY output up to 2.5 Gbit/s per lane, 4 lanes per port.
- **GMSL3 link, 12 Gbit/s**: Analog Devices MAX96792A data sheet (dual GMSL3/GMSL2 deserializer).
- **FPD-Link III, 4.16 Gbit/s and 4 × 1.6 Gbit/s**: Texas Instruments DS90UB960-Q1 data sheet (quad deserializer hub).
- **Jetson AGX Orin**: NVIDIA Jetson AGX Orin series data sheet (12-core Arm Cortex-A78AE, 2048-core Ampere GPU with
  64 Tensor cores, 16 MIPI CSI-2 lanes, module power 15–60 W for the 64GB module; 40 W for the 32GB one) and the
  Developer Kit's carrier board specification (one RJ45 up to 10 GbE, one M.2 Key M slot for NVMe).
- **DRIVE AGX Orin Developer Kit, 16 GMSL cameras in four groups**: NVIDIA's hardware documentation of the kit.

What is assumed, and why:

- **The carrier boards of the Jetson entries.** NVIDIA's developer kit has no GMSL or FPD-Link ports of its own;
  they come on a carrier or an adapter board, and those differ. The entries are layouts the module's 16 CSI-2 lanes
  allow (up to four 4-lane outputs) with the deserializer's own data sheet figures. Check yours and define it if it
  differs.
- **The x86 entries** are a generic industrial GPU computer with a PCIe frame-grabber card: only the deserializer
  figures are from a data sheet.
- **The DRIVE kit's Ethernet ports, power and storage** were not to hand from a public data sheet.
- **The sustained write per drive (1500 MB/s)** is the drive's, not the platform's: the recording budget's figure
  so far, typical of a TLC NVMe drive once its cache is full. Enter your drive's.
- **Idle and typical power** of the Jetson entries are the module's 15 W and 30 W power modes.

These figures were entered from the makers' public data sheets without network access: check a figure you rely on
against the current revision of its data sheet.

## Choosing a platform

- **In the window:** **Analysis ▸ Compute and links** (or **Choose the platform…** in the Compute inspector): a
  platform per unit from the library and the project's own, a unit added or removed, each change one undo step;
  **Try a platform** shows what another would give without changing the project, with **Use it**. Every figure of
  the platform shown says whether it is the maker's (with its source) or assumed.
- **Try one without changing the project:** `vantage rig.vantage --compute-links - --compute-platform
  drive_agx_orin_devkit`, or ask the assistant (`get_compute_links` with `platform`). Several ids, comma-separated,
  are the first unit and further units.
- **In the project file:** set `ecu.platform` to an id and nothing else (see project-format.md: the record takes the
  platform's ports and rates when it is read).
- **From Claude over MCP:** `edit_project` on the `ecu` (`platform`); further units are added in the file or in
  Python.
- **In Python:**

  ```python
  from vantage.core import platforms as PL
  from vantage.core.project import Project

  p = Project.load('rig.vantage')
  PL.set_platform(p, 'drive_agx_orin_devkit')            # the first unit; cameras keep their physical ports
  PL.add_unit(p, 'x86_ipc_gmsl2_2x4', name='Recorder 2')  # its ports follow the first unit's: 17–24
  print(PL.text(PL.run(p)))                              # Compute and links
  p.save('rig.vantage')
  ```

  `set_platform(project, id, unit=1)`, `add_unit(project, id, name, location, pos)` and `remove_unit(project, unit)`
  keep every camera on its physical port and return the tags of the cameras that lost theirs (a unit with fewer
  ports, a unit removed).

The Compute inspector's port table, the camera's port list and the camera limit follow the platform. Its link rate
and CSI-2 fields, and a custom compute item of the hardware library, still set the first unit's own figures: a
figure edited there after the platform was chosen wins over the platform's (a different port count as deserializers
of four ports), and Compute and links says so in a note.

The sync plan's deserializer rule (a stereo pair or a trigger line split over two deserializers, with the port moves
that fix it) and the clock tree's deserializer nodes read the same layout: `core.timing.deserializer_of(port,
project)` names a port's board (`A`, `B`, `C` … on the first unit, `2A` … on a second). On the default platform they
give what they always gave (ports 1–4 on A, 5–8 on B).

A figure typed in the Power budget (compute power) or the Recording budget (sustained write) is yours and stays; one
that is still the platform's follows a change of platform.

## Defining your own platform

In Python (`define_platform` checks the figures and names what is wrong), or as the same object under
`ecu.platforms` in the project file:

```python
PL.define_platform(p, {
    'name': 'Bench recorder',
    'deserializers': [{'count': 3, 'ports': 2, 'link': 'GMSL3', 'link_gbps': 12,
                       'csi_lanes': 2, 'csi_gbps_per_lane': 2.5, 'chip': 'MAX96792A'}],
    'ethernet': [{'count': 2, 'gbps': 10}, {'count': 4, 'gbps': 1}],
    'cpu': 'x86-64, 16 cores', 'gpu': 'one PCIe GPU',
    'power_w': {'idle': 60, 'typical': 180, 'max': 350},
    'storage': {'nvme_slots': 4, 'write_mb_s': 2000, 'interface': 'U.2, PCIe x4'},
    'basis': {'link_gbps': 'datasheet: MAX96792A data sheet', 'power_max_w': 'assumed: the supply\'s rating'},
})                                                       # -> 'bench_recorder'
PL.set_platform(p, 'bench_recorder')
```

A deserializer entry's `count` repeats it; a unit without camera ports has `'deserializers': []`. A figure left out
is "not stated": the power and recording budgets then keep their own figures. A figure of yours without a `basis`
entry is listed as `project`. An id that is also in the library replaces the library's platform in this project only.

## Compute and links

The study that reads all of it (`platforms.run`; registry id `compute_links`). Per unit and deserializer: the
cameras on its ports, the busiest camera's link load against the link rate, the CSI-2 load against the
deserializer's output, the free ports; per unit the Ethernet load, the storage write load against the recording
budget's rate, and the power figures. Findings: more cameras than ports, two cameras on a port, a port no unit has,
a camera without a port, a link or CSI-2 output over its rate or over the margin (80 %, `analysis.compute_links.warn`),
Ethernet over the unit's ports or a unit with none, a unit's disks unable to write its share, a platform id nobody
defines, and the compute record's figures overriding the platform's.

- **Batch:** `--compute-links [OUT.json|DIR]` (a folder gets `compute_links.json` and `compute_links.csv`), with
  `--compute-platform ID[,ID…]` to try platforms; exit 3 on a serious or critical finding, 2 for an unknown id.
- **Export:** format `compute_links` (File ▸ Export, `--export … --formats compute_links`).
- **Assistant and MCP:** `get_compute_links` (`platform`, `library`, `variant`).
- **Issues list:** port conflicts, CSI-2 and link overloads are raised by the rules as before, now for every unit and
  deserializer and naming the platform in use; a port that does not exist is new. From this study come Ethernet over
  a unit's ports, one of several units' disks too slow, and an undefined platform.
- **Validation:** `compute.link_arithmetic` (the table above, to 1e-12) and `compute.gmsl2_link_limit` (every GMSL2
  deserializer of the library at the data sheet's 6 Gbit/s; an 8.3 MP RAW12 camera fits at 30 fps and is flagged at
  60 fps).

## Limits

- A variant holds at most 32 cameras, whatever the platforms offer.
- The link rate is the serial link's line rate. Line coding and packet overhead are part of your `overhead` factor;
  the default 1.10 covers blanking, so a camera within a few per cent of its link's rate deserves a look at the
  serializer's data sheet.
- The Install and Rig pages' "use the camera's default device" still count `/dev/videoN` from port 1 over every
  unit; the lens calibration window, the edge watchdog's configuration and the Jetson camera config count per unit.
- Whether a platform is a Jetson is read from its id, name and CPU text (`platforms.kind_of`): give a platform of
  your own a name that says so.
- A second unit is taken to sit inside or outside the body by the same rule as the first (Cable harness ▸ Compute
  box), and the power distribution is taken to be beside each unit.
- Changing the first unit's port count in the Compute inspector while there are further units shifts their port
  numbers; `set_platform` does not.
- Not modelled: a T1-to-T media converter between an automotive Ethernet sensor and an RJ45 port, PoE budgets, PCIe
  lanes shared between a frame grabber and the NVMe drives, CSI-2 C-PHY, virtual-channel limits of the SoC, CPU and
  GPU load.
- `platform_synced` in the project file is Vantage's own note of which platform the record's figures came from; do
  not edit it.
