"""Compute platforms: what the cameras, lidars and radars plug into, as data, and the "Compute and links" study.

A platform is one computer of the rig with its camera deserializers (how many, the ports of each, the link type and
its forward rate, the CSI-2 lanes and lane rate each deserializer hands its images over), its Ethernet ports (for
lidars and radars), its CPU and GPU class, its power draw and its NVMe storage. LIBRARY holds a few platforms; a
project may define its own (ecu.platforms) and may hold more than one unit (ecu.units): two recorders, say.

Where a project keeps it (project.ECU, the 'ecu' record of the file):
- ecu.platform   the first unit's platform id ('' = DEFAULT_ID: the Jetson AGX Orin with 2 × 4-port GMSL2 that
                 Vantage assumed before platforms existed, so an older project behaves as it did).
- ecu.platforms  the project's own platforms, {id: Platform.to_dict()}; an id that is also in the library replaces
                 the library's entry in this project.
- ecu.units      further units, [{'name', 'platform', 'location', 'x', 'y', 'z'}], after the first.
- ecu.name, ecu.ports, ecu.link_gbps, ecu.csi_gbps_per_deser  the first unit's own figures, as before. set_platform
  writes the platform's figures into them (and notes the platform in ecu.platform_synced); a figure edited afterwards
  (the Compute inspector, a project hardware item) wins over the platform's, for the first unit: a different port
  count gives deserializers of four ports each (A = 1–4, B = 5–8 …), a different link rate or CSI-2 rate applies to
  every deserializer of the unit. When ecu.platform is not ecu.platform_synced (a hand-edited file, or `platform` set
  on its own) the three figures are stale: the platform's apply, and the record takes them when it is next read.

Ports. A camera's port (Camera.port, an integer, 0 = unassigned) counts through the units in order: the first unit's
ports are 1..n1, the second's n1+1..n1+n2, and so on, so the port names the unit and the deserializer. A lidar or
radar names its unit at the start of its port text ('2:eth1', 'U2:eth0', or the unit's name and a colon); without
one it is on the first unit.

Arithmetic (the hand-computed case the validation check 'compute.link_arithmetic' repeats):
    a camera's link load = width × height × frames per second × bits per pixel × overhead
    1920 × 1536 px × 30 fps × 16 bit (YUV 4:2:2) × 1.10 = 2 949 120 × 30 × 16 × 1.10 = 1 557 135 360 bit/s
                                                         = 1.557 Gbit/s, 25.95 % of a 6 Gbit/s GMSL2 link
    four of them on one quad deserializer: 6.229 Gbit/s, 62.29 % of its 4 lanes × 2.5 Gbit/s = 10 Gbit/s CSI-2 output
    3840 × 2160 px × 30 fps × 12 bit (RAW12) × 1.10 = 3.285 Gbit/s per link (fits 6 Gbit/s); four of them make
    13.138 Gbit/s, 131.38 % of the 10 Gbit/s CSI-2 output (over); at 60 fps one link needs 6.569 Gbit/s, over the
    6 Gbit/s GMSL2 forward link.
The link rate is the serial link's line rate and the CSI-2 rate the deserializer's lanes × its lane rate; the coding
and blanking overhead is the project's `overhead` factor (ecu.overhead), the user's figure.

Ethernet. Each lidar and radar whose interface names an Ethernet link (…BASE-T…) loads its unit. With no more
sensors than ports each has a port of its own (the busiest sensor on the fastest port); with more, they share a
switch whose uplink goes into the unit's fastest port, so their sum is checked against that port.

Storage. Each unit records what is connected to it (its cameras by port, its lidars and radars, and on the first unit
the GNSS/IMU/CAN extra and any camera without a port). Its write rate is its NVMe slots × the sustained write rate
per drive; the units' rates are scaled so that they add up to the recording budget's rate (Recording budget ▸
Sustained write), which is the platform's own sum unless the user typed another.

Limits: a T1-to-T media converter, PoE budgets, PCIe lane sharing between deserializers and NVMe, and the CPU/GPU load
are not modelled; the write rate per drive is the drive's, not the platform's (an assumption here). Every figure of
the library is marked 'datasheet' with its source or 'assumed'; they were entered from the makers' public data sheets
without network access: check them against the current revision.

Units: Gbit/s = 10⁹ bit/s, Mbit/s = 10⁶ bit/s, MB/s = 10⁶ bytes/s, W. Cheap (no geometry).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from dataclasses import dataclass, field

SCHEMA = 'vantage.compute_links/1'
DEFAULT_ID = 'jetson_agx_orin_gmsl2_2x4'
HARD_MAX_CAMERAS = 32            # a variant never holds more, whatever the platforms offer (colour slots, list sizes)
MAX_UNITS = 8
LEGACY_PORTS = 4                 # ports per deserializer when only a port count is known (A = 1–4, B = 5–8 …)
LINKS = ('GMSL2', 'GMSL3', 'FPD-Link III')
SEVERITIES = ('critical', 'serious', 'warning', 'note', 'good')
# findings that go to the Issues list from here; port conflicts, CSI-2 and link overloads are rules.collect_issues'
# own, the single recorder's write rate is the recording budget's
ISSUE_KINDS = ('ethernet', 'storage', 'platform')
ASSUMPTIONS = ('A camera\'s link carries width × height × frames per second × the bits per pixel × the overhead '
               'factor (Compute inspector); a deserializer\'s CSI-2 output is its lanes × its lane rate. Library '
               'figures marked "datasheet" are the makers\' stated figures, entered from their public data sheets; '
               'those marked "assumed" are typical values to replace with your own. Lidars and radars on more '
               'Ethernet sensors than ports are taken to share a switch into the unit\'s fastest port. The write '
               'rate per NVMe drive is the drive\'s: an assumption until you enter yours.')

# ---- sources of the library's figures (the makers' public data sheets; entered from them without network access)
_GMSL2 = 'Analog Devices GMSL2 serializer and deserializer data sheets (MAX96717, MAX96712): forward link 3 or 6 Gbit/s'
_MAX96712 = ('Analog Devices MAX96712 data sheet: quad GMSL2/GMSL1 deserializer, MIPI CSI-2 D-PHY output up to '
             '2.5 Gbit/s per lane, 4 lanes per port')
_GMSL3 = 'Analog Devices MAX96792A data sheet: dual GMSL3/GMSL2 deserializer, GMSL3 forward link 12 Gbit/s'
_FPD3 = ('Texas Instruments DS90UB960-Q1 data sheet: quad FPD-Link III deserializer hub, 4.16 Gbit/s forward '
         'channel, CSI-2 output up to 1.6 Gbit/s per lane on 4 lanes')
_ORIN = ('NVIDIA Jetson AGX Orin series data sheet: 12-core Arm Cortex-A78AE, 2048-core Ampere GPU with 64 Tensor '
         'cores, 16 MIPI CSI-2 lanes, module power 15–60 W (64GB)')
_ORIN_KIT = ('NVIDIA Jetson AGX Orin Developer Kit carrier board specification: one RJ45 up to 10 GbE, one M.2 Key M '
             'slot (PCIe x4, NVMe)')
_DRIVE = ('NVIDIA DRIVE AGX Orin Developer Kit hardware documentation: 16 GMSL camera inputs in four groups (A–D), '
          'one quad deserializer per group')
_WRITE = 'assumed: the sustained write of one TLC NVMe drive after its SLC cache (the recording budget\'s figure ' \
         'so far): the drive\'s, not the platform\'s'


def _num(v, default=0.0, lo=None, hi=None) -> float:
    """A figure as a finite float inside [lo, hi] (a hand-edited platform may hold anything)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    if lo is not None:
        v = max(v, lo)
    if hi is not None:
        v = min(v, hi)
    return v


def _int(v, default=0, lo=None, hi=None) -> int:
    return int(round(_num(v, default, lo, hi)))


def family(link: str) -> str:
    """The word a port of this link type goes by in a message: 'GMSL' for GMSL2 and GMSL3, 'FPD-Link', else the
    link's own name ('camera' when it has none)."""
    s = str(link or '').strip()
    if s.upper().startswith('GMSL'):
        return 'GMSL'
    if s.upper().startswith('FPD'):
        return 'FPD-Link'
    return s or 'camera'


# =========================================================================== the model
@dataclass(frozen=True)
class Deserializer:
    """One deserializer of a platform: its camera ports, their serial link and its CSI-2 output."""
    ports: int = 4
    link: str = 'GMSL2'                # GMSL2 | GMSL3 | FPD-Link III (any text for another link)
    link_gbps: float = 6.0             # forward-channel rate of one camera link, Gbit/s
    csi_lanes: int = 4
    csi_gbps_per_lane: float = 2.5
    chip: str = ''

    @property
    def csi_gbps(self) -> float:
        """CSI-2 output of the deserializer: lanes × the lane rate, Gbit/s."""
        return self.csi_lanes * self.csi_gbps_per_lane

    def to_dict(self) -> dict:
        return {'ports': self.ports, 'link': self.link, 'link_gbps': self.link_gbps, 'csi_lanes': self.csi_lanes,
                'csi_gbps_per_lane': self.csi_gbps_per_lane, 'chip': self.chip}

    @staticmethod
    def from_dict(d) -> 'Deserializer':
        d = d if isinstance(d, dict) else {}
        return Deserializer(ports=_int(d.get('ports'), 4, 1, 16), link=str(d.get('link') or 'GMSL2').strip()[:40],
                            link_gbps=_num(d.get('link_gbps'), 6.0, 0.1, 100.0),
                            csi_lanes=_int(d.get('csi_lanes'), 4, 1, 16),
                            csi_gbps_per_lane=_num(d.get('csi_gbps_per_lane'), 2.5, 0.05, 50.0),
                            chip=str(d.get('chip') or '')[:80])


@dataclass(frozen=True)
class Platform:
    """A compute platform. A figure of 0 or '' is not stated. basis: {field: 'datasheet: source' | 'assumed: why'}
    for the fields of FIGURES; a field without an entry is 'assumed' in the library and 'project' (the user's own
    figure) in a project's platform."""
    id: str = ''
    name: str = 'Compute platform'     # in full: 'Jetson AGX Orin, 2 × 4-port GMSL2'
    short: str = ''                    # what a unit of it is called: 'Jetson AGX Orin'
    vendor: str = ''
    deserializers: tuple = ()          # of Deserializer, in port order
    ethernet: tuple = ()               # ((count, Gbit/s), …), fastest first
    cpu: str = ''
    gpu: str = ''
    power_idle_w: float = 0.0
    power_typical_w: float = 0.0
    power_max_w: float = 0.0           # its top power mode: what the power budget counts
    nvme_slots: int = 0
    nvme_write_mb_s: float = 0.0       # sustained write of one drive, MB/s
    storage: str = ''                  # the interface in words: 'M.2 Key M, PCIe x4'
    basis: dict = field(default_factory=dict)
    note: str = ''
    builtin: bool = False

    @property
    def camera_ports(self) -> int:
        return sum(d.ports for d in self.deserializers)

    @property
    def ethernet_ports(self) -> int:
        return sum(n for n, _g in self.ethernet)

    @property
    def write_mb_s(self) -> float:
        """Sustained write of the unit: its NVMe slots striped, MB/s (0: not stated)."""
        return self.nvme_slots * self.nvme_write_mb_s

    def to_dict(self) -> dict:
        groups = []
        for d in self.deserializers:               # equal neighbours are written once, with a count
            if groups and groups[-1][0] == d:
                groups[-1][1] += 1
            else:
                groups.append([d, 1])
        return {'id': self.id, 'name': self.name, 'short': self.short, 'vendor': self.vendor,
                'deserializers': [dict(count=n, **d.to_dict()) for d, n in groups],
                'ethernet': [{'count': n, 'gbps': g} for n, g in self.ethernet],
                'cpu': self.cpu, 'gpu': self.gpu,
                'power_w': {'idle': self.power_idle_w, 'typical': self.power_typical_w, 'max': self.power_max_w},
                'storage': {'nvme_slots': self.nvme_slots, 'write_mb_s': self.nvme_write_mb_s,
                            'interface': self.storage},
                'basis': dict(self.basis), 'note': self.note, 'builtin': self.builtin}

    @staticmethod
    def from_dict(d, pid: str = '') -> 'Platform':
        """Tolerant of junk (a hand-edited file): a missing or bad figure takes its default, numbers are clamped.
        'deserialisers' is read as 'deserializers'; an entry's 'count' repeats it."""
        d = d if isinstance(d, dict) else {}
        boards = []
        raw = d.get('deserializers', d.get('deserialisers'))
        for b in (raw if isinstance(raw, (list, tuple)) else []):
            if not isinstance(b, dict):
                continue
            boards += [Deserializer.from_dict(b)] * _int(b.get('count'), 1, 1, 16)
        eth = []
        for e in (d.get('ethernet') if isinstance(d.get('ethernet'), (list, tuple)) else []):
            if isinstance(e, dict):
                n, g = _int(e.get('count'), 1, 0, 64), _num(e.get('gbps'), 0.0, 0.0, 400.0)
            elif isinstance(e, (list, tuple)) and len(e) >= 2:
                n, g = _int(e[0], 1, 0, 64), _num(e[1], 0.0, 0.0, 400.0)
            else:
                continue
            if n > 0 and g > 0:
                eth.append((n, g))
        pw = d.get('power_w') if isinstance(d.get('power_w'), dict) else {}
        stg = d.get('storage') if isinstance(d.get('storage'), dict) else {}
        basis = {str(k): str(v) for k, v in (d.get('basis') or {}).items()} if isinstance(d.get('basis'), dict) else {}
        name = str(d.get('name') or '').strip()[:120] or 'Compute platform'
        return Platform(id=str(pid or d.get('id') or '').strip()[:60], name=name,
                        short=str(d.get('short') or '').strip()[:60] or name, vendor=str(d.get('vendor') or '')[:60],
                        deserializers=tuple(boards[:16]), ethernet=tuple(sorted(eth, key=lambda e: -e[1])),
                        cpu=str(d.get('cpu') or '')[:120], gpu=str(d.get('gpu') or '')[:120],
                        power_idle_w=_num(pw.get('idle'), 0.0, 0.0, 5000.0),
                        power_typical_w=_num(pw.get('typical'), 0.0, 0.0, 5000.0),
                        power_max_w=_num(pw.get('max'), 0.0, 0.0, 5000.0),
                        nvme_slots=_int(stg.get('nvme_slots', stg.get('nvme')), 0, 0, 16),
                        nvme_write_mb_s=_num(stg.get('write_mb_s'), 0.0, 0.0, 1e5),
                        storage=str(stg.get('interface') or '')[:120], basis=basis, note=str(d.get('note') or '')[:600],
                        builtin=bool(d.get('builtin', False)) and not pid)


# the figures a platform states, for the provenance table: (basis key, label, unit, value(platform))
FIGURES = (
    ('ports', 'Camera ports', '', lambda p: ' + '.join(str(d.ports) for d in p.deserializers) or '0'),
    ('link', 'Camera link', '', lambda p: ', '.join(dict.fromkeys(d.link for d in p.deserializers))),
    ('link_gbps', 'Forward link rate per camera', 'Gbit/s',
     lambda p: ', '.join(dict.fromkeys(f'{d.link_gbps:g}' for d in p.deserializers))),
    ('csi', 'CSI-2 output per deserializer', 'Gbit/s',
     lambda p: ', '.join(dict.fromkeys(f'{d.csi_lanes} × {d.csi_gbps_per_lane:g}' for d in p.deserializers))),
    ('ethernet', 'Ethernet ports', 'Gbit/s', lambda p: ', '.join(f'{n} × {g:g}' for n, g in p.ethernet)),
    ('cpu', 'CPU', '', lambda p: p.cpu),
    ('gpu', 'GPU', '', lambda p: p.gpu),
    ('power_idle_w', 'Power, idle', 'W', lambda p: f'{p.power_idle_w:g}' if p.power_idle_w else ''),
    ('power_typical_w', 'Power, typical', 'W', lambda p: f'{p.power_typical_w:g}' if p.power_typical_w else ''),
    ('power_max_w', 'Power, top power mode', 'W', lambda p: f'{p.power_max_w:g}' if p.power_max_w else ''),
    ('nvme_slots', 'NVMe slots', '', lambda p: str(p.nvme_slots) if p.nvme_slots else ''),
    ('nvme_write_mb_s', 'Sustained write per drive', 'MB/s',
     lambda p: f'{p.nvme_write_mb_s:g}' if p.nvme_write_mb_s else ''),
)


def figures(p: Platform) -> list:
    """Every figure of a platform with where it comes from: [{'field', 'label', 'value', 'unit', 'basis' (datasheet |
    assumed | project), 'source'}]; a figure that is not stated is left out."""
    out = []
    for key, label, unit, fn in FIGURES:
        val = fn(p)
        if not val:
            continue
        text = p.basis.get(key) or (p.basis.get('ports', '') if key == 'link' else '')   # (the link is the layout's)
        kind, _, src = text.partition(':')
        kind = kind.strip().lower()
        if kind not in ('datasheet', 'assumed'):
            kind, src = ('assumed' if p.builtin else 'project'), text
        out.append({'field': key, 'label': label, 'value': val, 'unit': unit, 'basis': kind, 'source': src.strip()})
    return out


# =========================================================================== the library
def _q(n, link='GMSL2', gbps=6.0, lanes=4, lane=2.5, ports=4, chip='MAX96712-class quad deserializer'):
    return (Deserializer(ports, link, gbps, lanes, lane, chip),) * n


def _d(text):
    return f'datasheet: {text}'


_ORIN_BASIS = {'link_gbps': _d(_GMSL2), 'csi': _d(_MAX96712), 'cpu': _d(_ORIN), 'gpu': _d(_ORIN),
               'power_max_w': _d(_ORIN), 'ethernet': _d(_ORIN_KIT), 'nvme_slots': _d(_ORIN_KIT),
               'nvme_write_mb_s': _WRITE,
               'power_idle_w': 'assumed: the module\'s lowest power mode (15 W); the carrier and the deserializers '
                               'add to it',
               'power_typical_w': 'assumed: the module\'s 30 W power mode'}
_ORIN_KW = dict(vendor='NVIDIA', short='Jetson AGX Orin', ethernet=((1, 10.0),),
                cpu='12-core Arm Cortex-A78AE', gpu='2048-core NVIDIA Ampere, 64 Tensor cores',
                power_idle_w=15.0, power_typical_w=30.0, power_max_w=60.0, nvme_slots=1, nvme_write_mb_s=1500.0,
                storage='M.2 Key M, PCIe x4', builtin=True)
_PC_KW = dict(vendor='', short='Industrial PC', ethernet=((2, 10.0), (2, 1.0)),
              cpu='x86-64, 8 cores or more', gpu='one PCIe GPU', power_idle_w=60.0, power_typical_w=150.0,
              power_max_w=300.0, nvme_slots=2, nvme_write_mb_s=1500.0, storage='2 × M.2 NVMe, PCIe x4', builtin=True)
_PC_BASIS = {'link_gbps': _d(_GMSL2), 'csi': _d(_MAX96712), 'nvme_write_mb_s': _WRITE,
             'ports': 'assumed: a PCIe frame-grabber card with quad deserializers; cards differ',
             'ethernet': 'assumed: a typical industrial GPU computer; enter yours',
             'cpu': 'assumed', 'gpu': 'assumed', 'nvme_slots': 'assumed',
             'power_idle_w': 'assumed', 'power_typical_w': 'assumed',
             'power_max_w': 'assumed: a typical industrial GPU computer under load; enter yours'}

_LIBRARY = (
    # what Vantage assumed before platforms were data: the default, so projects without a platform behave as before
    Platform(id=DEFAULT_ID, name='Jetson AGX Orin, 2 × 4-port GMSL2', deserializers=_q(2),
             basis=dict(_ORIN_BASIS, ports='assumed: a carrier with two quad GMSL2 deserializers, each on four of '
                                           'the module\'s 16 CSI-2 lanes (the layout Vantage assumed before '
                                           'platforms were data)'),
             note='The module\'s 16 CSI-2 lanes carry up to four 4-lane deserializer outputs. Power is the 64GB '
                  'module\'s top power mode; the 32GB module\'s is 40 W.', **_ORIN_KW),
    Platform(id='jetson_agx_orin_gmsl2_4x4', name='Jetson AGX Orin, 4 × 4-port GMSL2', deserializers=_q(4),
             basis=dict(_ORIN_BASIS, ports='assumed: a 16-camera carrier with four quad GMSL2 deserializers, each on '
                                           'four of the module\'s 16 CSI-2 lanes'),
             note='All 16 CSI-2 lanes of the module in use: four cameras share each 10 Gbit/s output.', **_ORIN_KW),
    Platform(id='jetson_agx_orin_gmsl3_2x2', name='Jetson AGX Orin, 2 × 2-port GMSL3',
             deserializers=_q(2, 'GMSL3', 12.0, 4, 2.5, 2, 'MAX96792A-class dual deserializer'),
             basis=dict(_ORIN_BASIS, link_gbps=_d(_GMSL3),
                        csi='assumed: 4 lanes × 2.5 Gbit/s D-PHY per deserializer, as the GMSL2 parts; check the '
                            'carrier (C-PHY carries more)',
                        ports='assumed: a carrier with two dual GMSL3 deserializers'),
             note='A 12 Gbit/s link carries more than a 10 Gbit/s 4-lane D-PHY output passes on: two cameras near '
                  'the link rate overload the CSI-2 output.', **_ORIN_KW),
    Platform(id='jetson_agx_orin_fpdlink3_2x4', name='Jetson AGX Orin, 2 × 4-port FPD-Link III',
             deserializers=_q(2, 'FPD-Link III', 4.16, 4, 1.6, 4, 'DS90UB960-Q1 quad deserializer hub'),
             basis=dict(_ORIN_BASIS, link_gbps=_d(_FPD3), csi=_d(_FPD3),
                        ports='assumed: a carrier with two quad FPD-Link III hubs'),
             **_ORIN_KW),
    Platform(id='drive_agx_orin_devkit', name='NVIDIA DRIVE AGX Orin Developer Kit, 4 × 4-port GMSL2',
             vendor='NVIDIA', short='DRIVE AGX Orin', deserializers=_q(4),
             ethernet=((2, 10.0), (10, 1.0), (6, 0.1)), cpu='12-core Arm Cortex-A78AE (Orin SoC)',
             gpu='NVIDIA Ampere (Orin SoC)', power_idle_w=45.0, power_typical_w=75.0, power_max_w=100.0,
             nvme_slots=1, nvme_write_mb_s=1500.0, storage='NVMe', builtin=True,
             basis={'ports': _d(_DRIVE), 'link_gbps': _d(_GMSL2), 'csi': _d(_MAX96712), 'nvme_write_mb_s': _WRITE,
                    'cpu': 'assumed: the Orin SoC\'s CPU as the Jetson AGX Orin data sheet states it; the kit\'s own '
                           'documentation was not to hand',
                    'gpu': 'assumed: the Orin SoC\'s GPU',
                    'ethernet': 'assumed: 2 × 10 GbE, 10 × 1 GbE and 6 × 100 Mbit/s from memory of the kit\'s '
                                'product brief (several are automotive T1 links); check your kit\'s revision',
                    'nvme_slots': 'assumed', 'power_idle_w': 'assumed', 'power_typical_w': 'assumed',
                    'power_max_w': 'assumed: no public figure to hand for the whole kit (the Orin module class is '
                                   '60 W; the kit adds switches, deserializers and a safety MCU); enter yours'}),
    Platform(id='x86_ipc_gmsl2_2x4', name='x86 industrial PC with an 8-port GMSL2 frame grabber', deserializers=_q(2),
             basis=_PC_BASIS, **_PC_KW),
    Platform(id='x86_ipc_gmsl2_1x4', name='x86 industrial PC with a 4-port GMSL2 frame grabber', deserializers=_q(1),
             basis=_PC_BASIS, **_PC_KW),
)
LIBRARY: dict = {p.id: p for p in _LIBRARY}


def library() -> dict:
    """The built-in platforms by id (immutable)."""
    return dict(LIBRARY)


def default() -> Platform:
    return LIBRARY[DEFAULT_ID]


def _ecu(src):
    return getattr(src, 'ecu', src)


def custom(src) -> dict:
    """The project's own platforms by id."""
    raw = getattr(_ecu(src), 'platforms', None)
    return {str(k): Platform.from_dict(v, str(k)) for k, v in raw.items() if isinstance(v, dict)} \
        if isinstance(raw, dict) else {}


def find(src, pid) -> Platform | None:
    """A platform by id for this project (or ECU): the project's own first, then the library; None when neither
    has it. '' is the default platform."""
    pid = str(pid or '').strip() or DEFAULT_ID
    raw = getattr(_ecu(src), 'platforms', None)
    if isinstance(raw, dict) and isinstance(raw.get(pid), dict):
        return Platform.from_dict(raw[pid], pid)
    return LIBRARY.get(pid)


def available(src=None) -> list:
    """Every platform this project can use: the library, then the project's own (which replace a library id)."""
    out = dict(LIBRARY)
    if src is not None:
        out.update(custom(src))
    return list(out.values())


# =========================================================================== a project's units and ports
@dataclass
class Board:
    """A deserializer of a unit with its ports in the project's numbering."""
    unit: int                 # 1-based index of its unit
    letter: str               # 'A', 'B' … within the unit
    name: str                 # unique in the project: 'A' on the first unit, '2A' on the second
    first: int                # its ports, first..last
    last: int
    link: str
    link_gbps: float
    csi_gbps: float
    csi_lanes: int
    chip: str = ''
    unit_name: str = ''

    @property
    def ports(self) -> range:
        return range(self.first, self.last + 1)

    @property
    def ports_text(self) -> str:
        return f'{self.first}–{self.last}'


@dataclass
class Unit:
    index: int                # 1-based
    name: str
    platform: Platform
    boards: list
    location: str = ''
    pos: tuple = (0.0, 0.0, 0.0)
    overrides: list = field(default_factory=list)   # [(figure, the record's value, the platform's)] of the first unit
    unknown: str = ''         # the platform id the record names when neither the project nor the library has it

    @property
    def first(self) -> int:
        return self.boards[0].first if self.boards else 0

    @property
    def n_ports(self) -> int:
        return sum(len(b.ports) for b in self.boards)

    @property
    def ports_text(self) -> str:
        return f'{self.boards[0].first}–{self.boards[-1].last}' if self.boards else '—'


class Layout:
    """The project's compute units in order, with every camera port's unit and deserializer."""

    def __init__(self, units):
        self.units = list(units)
        self.boards = [b for u in self.units for b in u.boards]
        self._by_port = {p: b for b in self.boards for p in b.ports}
        self.total_ports = len(self._by_port)

    def board_of(self, port) -> Board | None:
        try:
            return self._by_port.get(int(port))
        except (TypeError, ValueError):
            return None

    def unit_of(self, port) -> Unit | None:
        b = self.board_of(port)
        return self.units[b.unit - 1] if b is not None else None

    @property
    def link(self) -> str:
        """The link type every camera port shares ('GMSL2'), '' when they differ or there is none."""
        kinds = {b.link for b in self.boards}
        return kinds.pop() if len(kinds) == 1 else ''

    @property
    def family(self) -> str:
        """'GMSL', 'FPD-Link' … when every port is of one family, else 'camera'."""
        fams = {family(b.link) for b in self.boards}
        return fams.pop() if len(fams) == 1 else 'camera'

    def link_gbps(self, port) -> float:
        """The forward link rate of a port; an unassigned or unknown port gets the first deserializer's."""
        b = self.board_of(port) or (self.boards[0] if self.boards else None)
        return b.link_gbps if b is not None else 0.0

    def label(self, port) -> str:
        """A port in words: 'deserializer A, link 1', with the unit's name in front when there are several."""
        b = self.board_of(port)
        if b is None:
            return '—'
        text = f'deserializer {b.letter}, link {int(port) - b.first + 1}'
        return f'{b.unit_name} · {text}' if len(self.units) > 1 else text

    def title(self, b: Board) -> str:
        """A deserializer in a sentence: 'A', or 'A of Recorder 2' when there are several units."""
        return f'{b.letter} of {b.unit_name}' if len(self.units) > 1 else b.letter


def _letter(i: int) -> str:
    return chr(ord('A') + i) if i < 26 else f'{chr(ord("A") + i // 26 - 1)}{chr(ord("A") + i % 26)}'


def _legacy_boards(n_ports: int, proto: Deserializer) -> list:
    """n ports as deserializers of four (the last one with what is left), each like proto."""
    out, left = [], n_ports
    while left > 0:
        k = min(LEGACY_PORTS, left)
        out.append(Deserializer(k, proto.link, proto.link_gbps, proto.csi_lanes, proto.csi_gbps_per_lane, proto.chip))
        left -= k
    return out


def _first_unit(ecu) -> Unit:
    pid = str(getattr(ecu, 'platform', '') or '').strip()
    plat = find(ecu, pid)
    unknown = ''
    if plat is None:
        plat, unknown = default(), pid
    protos = list(plat.deserializers)
    over = []
    csi = [d.csi_gbps for d in protos]
    link = [d.link_gbps for d in protos]
    # the record's own figures count only while they were taken from this platform (else they are another one's)
    own = str(getattr(ecu, 'platform_synced', '') or '').strip() == pid
    ports = _int(getattr(ecu, 'ports', 0), 0, 0, 64) if own else 0
    if ports > 0 and ports != plat.camera_ports:          # the record's own port count: deserializers of four
        over.append(('ports', ports, plat.camera_ports))
        protos = _legacy_boards(ports, protos[0] if protos else Deserializer())
        csi = [d.csi_gbps for d in protos]
        link = [d.link_gbps for d in protos]
    if protos and own:
        rec = _num(getattr(ecu, 'link_gbps', 0.0), 0.0)
        if rec > 0 and abs(rec - protos[0].link_gbps) > 1e-9:
            over.append(('link_gbps', rec, protos[0].link_gbps))
            link = [rec] * len(protos)
        rec = _num(getattr(ecu, 'csi_gbps_per_deser', 0.0), 0.0)
        if rec > 0 and abs(rec - protos[0].csi_gbps) > 1e-9:
            over.append(('csi_gbps_per_deser', rec, protos[0].csi_gbps))
            csi = [rec] * len(protos)
    name = str(getattr(ecu, 'name', '') or '').strip() or plat.short
    boards, port = [], 1
    for i, d in enumerate(protos):
        boards.append(Board(1, _letter(i), _letter(i), port, port + d.ports - 1, d.link, link[i], csi[i],
                            d.csi_lanes, d.chip, name))
        port += d.ports
    return Unit(1, name, plat, boards, str(getattr(ecu, 'location', '') or ''),
                tuple(_num(getattr(ecu, k, 0.0)) for k in 'xyz'), over, unknown)


def layout(src) -> Layout:
    """The compute units of a project (or of its ECU record) with their deserializers and ports."""
    ecu = _ecu(src)
    first = _first_unit(ecu)
    units, port = [first], first.n_ports + 1
    raw = getattr(ecu, 'units', None)
    for u in (raw if isinstance(raw, (list, tuple)) else []):
        if not isinstance(u, dict) or len(units) >= MAX_UNITS:
            continue
        idx = len(units) + 1
        pid = str(u.get('platform') or '').strip()
        plat = find(ecu, pid)
        unknown = ''
        if plat is None:
            plat, unknown = default(), pid
        name = str(u.get('name') or '').strip() or f'{plat.short} {idx}'
        boards = []
        for i, d in enumerate(plat.deserializers):
            boards.append(Board(idx, _letter(i), f'{idx}{_letter(i)}', port, port + d.ports - 1, d.link, d.link_gbps,
                                d.csi_gbps, d.csi_lanes, d.chip, name))
            port += d.ports
        units.append(Unit(idx, name, plat, boards, str(u.get('location') or ''),
                          tuple(_num(u.get(k), first.pos[j]) for j, k in enumerate('xyz')), [], unknown))
    return Layout(units)


def total_ports(src) -> int:
    """Camera ports over every unit."""
    return layout(src).total_ports


def max_cameras(src) -> int:
    """The most cameras a variant of this project holds: the platforms' camera ports, at least one, and never more
    than HARD_MAX_CAMERAS."""
    return max(1, min(total_ports(src), HARD_MAX_CAMERAS))


def port_label(src, port) -> str:
    return layout(src).label(port)


def limit_text(src) -> str:
    """Why no more cameras fit, for a message: 'Up to 8 cameras: the Jetson AGX Orin has 8 GMSL2 ports.'"""
    lay = layout(src)
    n = max(1, min(lay.total_ports, HARD_MAX_CAMERAS))
    if lay.total_ports > HARD_MAX_CAMERAS:
        return f'Up to {n} cameras per variant.'
    kind = lay.link or lay.family
    if len(lay.units) == 1:
        return f'Up to {n} cameras: the {lay.units[0].name} has {lay.total_ports} {kind} ports.'
    return f'Up to {n} cameras: the {len(lay.units)} compute units have {lay.total_ports} {kind} ports.'


def sensor_unit(lay: Layout, sensor) -> Unit:
    """The unit a lidar or radar is connected to: named at the start of its port text ('2:eth1', 'U2:eth0', 'unit 2:
    eth0', or a unit's name and a colon), else the first."""
    text = str(getattr(sensor, 'port', '') or '').strip()
    m = re.match(r'^(?:u|unit)?\s*(\d+)\s*[:/]', text, re.I)
    if m and 1 <= int(m.group(1)) <= len(lay.units):
        return lay.units[int(m.group(1)) - 1]
    low = text.lower()
    for u in sorted(lay.units, key=lambda u: -len(u.name)):
        if low.startswith(u.name.lower() + ':'):
            return u
    return lay.units[0]


def device_unit(src, obj, lay: Layout | None = None) -> Unit:
    """The unit a camera or sensor is cabled to: a camera's by its port, a lidar's or radar's by its port text
    (sensor_unit); a device without a port, a GNSS antenna or an IMU: the first."""
    lay = lay or layout(src)
    port = getattr(obj, 'port', None)
    if isinstance(port, str):
        return sensor_unit(lay, obj)
    return lay.unit_of(port) or lay.units[0]


def kind_of(plat: Platform) -> str:
    """'jetson', 'other' (known not to be one: an x86 PC, a DRIVE AGX) or 'unknown' (a platform of the project's own
    whose name does not say), from the platform's id, names and CPU. For exports that are a Jetson's alone."""
    names = f'{plat.id} {plat.name} {plat.short}'.lower()
    if 'jetson' in names:
        return 'jetson'
    if 'x86' in f'{names} {plat.cpu}'.lower() or 'drive agx' in names or plat.id.startswith('drive_'):
        return 'other'
    return 'unknown'


def power_w(src, unit: int = 1) -> float:
    """What the power budget counts for a unit: its platform's top power mode, W (0: not stated)."""
    us = layout(src).units
    return us[unit - 1].platform.power_max_w if 1 <= unit <= len(us) else 0.0


def write_mb_s(src) -> float:
    """Sustained write of every unit together, MB/s (0: no unit states its storage)."""
    return sum(u.platform.write_mb_s for u in layout(src).units)


def further_power(src) -> list:
    """[(unit index, name, platform name, W)] of the units after the first whose platform states its power: the
    power budget's rows for them (the first unit is its own compute figure)."""
    return [(u.index, u.name, u.platform.name, u.platform.power_max_w) for u in layout(src).units[1:]
            if u.platform.power_max_w > 0]


# =========================================================================== changing a project's compute
def sync_record(ecu, keys=('ports', 'link_gbps', 'csi_gbps_per_deser')) -> None:
    """Write the first unit's platform figures into the record's own fields (the ones older readers use)."""
    plat = find(ecu, getattr(ecu, 'platform', '')) or default()
    b0 = plat.deserializers[0] if plat.deserializers else None
    if 'ports' in keys:
        ecu.ports = plat.camera_ports
    if 'link_gbps' in keys and b0 is not None:
        ecu.link_gbps = b0.link_gbps
    if 'csi_gbps_per_deser' in keys and b0 is not None:
        ecu.csi_gbps_per_deser = b0.csi_gbps
    if 'name' in keys:
        ecu.name = plat.short
    if all(k in keys for k in ('ports', 'link_gbps', 'csi_gbps_per_deser')):
        ecu.platform_synced = str(getattr(ecu, 'platform', '') or '').strip()


def _renumber(project, before: Layout, after: Layout, unit_map=None) -> list:
    """Keep every camera on the same physical port when the units' port counts change: a camera on port k of a unit
    stays on that unit's port k (unassigned when the unit has fewer ports now, or is gone). Returns the tags of the
    cameras that lost their port."""
    lost = []
    for v in getattr(project, 'variants', []):
        for c in v.cameras:
            b = before.board_of(c.port)
            if b is None:
                continue
            old = before.units[b.unit - 1]
            new_idx = (unit_map or {}).get(b.unit, b.unit) if unit_map is not None else b.unit
            new = after.units[new_idx - 1] if new_idx and new_idx <= len(after.units) else None
            k = c.port - old.first
            if new is None or k >= new.n_ports:
                c.port = 0
                lost.append(c.tag)
            else:
                c.port = new.first + k
    return lost


def _unpin(project, power_before: float, write_before: float) -> None:
    """After a platform change: the compute power and the write rate stored in the Power and Recording settings go
    back to the platform's when they are the outgoing platform's figures (the user never typed their own)."""
    an = getattr(project, 'analysis', None)
    for slot, key, old in (('power', 'compute_w', power_before), ('recording', 'write_mb_s', write_before)):
        d = getattr(an, slot, None)
        if isinstance(d, dict) and key in d and abs(_num(d[key], -1.0) - old) < 1e-9:
            d = dict(d)
            d.pop(key)
            setattr(an, slot, d)


def _figures_before(project) -> tuple:
    """(compute power, write rate) the budgets use while nothing is typed: the platform's, else their own defaults."""
    from .power import PowerSettings
    from .recording import RecordingSettings
    return (power_w(project, 1) or PowerSettings().compute_w, write_mb_s(project) or RecordingSettings().write_mb_s)


def set_platform(project, platform_id, unit: int = 1) -> list:
    """Give a unit a platform (a library id or one of the project's own). The first unit's record takes the
    platform's figures (ports, link rate, CSI-2 rate) and its name when it still had the old platform's; cameras
    keep their physical ports. Returns the tags of the cameras that lost their port (the unit has fewer now).
    Raises KeyError for an unknown platform and IndexError for a unit that is not there."""
    ecu = project.ecu
    pid = str(platform_id or '').strip() or DEFAULT_ID
    plat = find(ecu, pid)
    if plat is None:
        raise KeyError(f'no compute platform {pid!r}: one of {", ".join(p.id for p in available(ecu))}')
    before = layout(ecu)
    if not 1 <= unit <= len(before.units):
        raise IndexError(f'no compute unit {unit}: the project has {len(before.units)}')
    figs = _figures_before(project)
    old = before.units[unit - 1]
    if unit == 1:
        if not str(ecu.name or '').strip() or ecu.name == old.platform.short:
            ecu.name = plat.short
        ecu.platform = plat.id
        sync_record(ecu)
    else:
        u = dict(ecu.units[unit - 2])
        if not str(u.get('name') or '').strip() or u.get('name') in (old.platform.short,
                                                                    f'{old.platform.short} {unit}'):
            u['name'] = f'{plat.short} {unit}'
        u['platform'] = plat.id
        ecu.units = list(ecu.units[:unit - 2]) + [u] + list(ecu.units[unit - 1:])
    lost = _renumber(project, before, layout(ecu))
    _unpin(project, *figs)
    return lost


def add_unit(project, platform_id=None, name: str = '', location: str = '', pos=None) -> int:
    """Add a compute unit after the others (its ports follow theirs); returns its 1-based index."""
    ecu = project.ecu
    lay = layout(ecu)
    if len(lay.units) >= MAX_UNITS:
        raise ValueError(f'a project holds up to {MAX_UNITS} compute units')
    pid = str(platform_id or '').strip() or DEFAULT_ID
    plat = find(ecu, pid)
    if plat is None:
        raise KeyError(f'no compute platform {pid!r}: one of {", ".join(p.id for p in available(ecu))}')
    figs = _figures_before(project)
    idx = len(lay.units) + 1
    taken = {u.name for u in lay.units}
    name = str(name or '').strip() or f'{plat.short} {idx}'
    base, n = name, 2
    while name in taken:
        name, n = f'{base} ({n})', n + 1
    x, y, z = (pos if pos is not None else lay.units[0].pos)
    ecu.units = [u for u in (ecu.units or []) if isinstance(u, dict)] + [
        {'name': name, 'platform': plat.id, 'location': str(location or ''), 'x': float(x), 'y': float(y),
         'z': float(z)}]
    _unpin(project, *figs)
    return idx


def remove_unit(project, unit: int) -> list:
    """Remove a further unit (never the first). Its cameras lose their port, the later units' cameras keep theirs
    (renumbered). Returns the tags of the cameras that lost their port."""
    ecu = project.ecu
    before = layout(ecu)
    if not 2 <= unit <= len(before.units):
        raise IndexError(f'no further compute unit {unit}: the project has {len(before.units)} (the first stays)')
    figs = _figures_before(project)
    kept = [u for u in (ecu.units or []) if isinstance(u, dict)]
    del kept[unit - 2]
    ecu.units = kept
    umap = {i: (i if i < unit else None if i == unit else i - 1) for i in range(1, len(before.units) + 1)}
    lost = _renumber(project, before, layout(ecu), umap)
    _unpin(project, *figs)
    return lost


def _slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', str(text).lower()).strip('_')[:40] or 'platform'


def define_platform(project, spec: dict, pid: str | None = None) -> str:
    """Add (or replace) one of the project's own platforms from its figures (Platform.to_dict's shape; docs/
    compute-platforms.md has an example) and return its id. An id that is also in the library replaces the library's
    platform in this project. Raises ValueError naming what is wrong."""
    if not isinstance(spec, dict):
        raise ValueError('a platform is an object of figures (name, deserializers, ethernet, power_w, storage)')
    if not str(spec.get('name') or '').strip():
        raise ValueError('platform: name is missing')
    raw = spec.get('deserializers', spec.get('deserialisers', []))
    if not isinstance(raw, (list, tuple)):
        raise ValueError('platform: deserializers must be a list ([] for a unit without camera ports)')
    for i, b in enumerate(raw):
        if not isinstance(b, dict):
            raise ValueError(f'platform: deserializers[{i}] must be an object')
        for k in ('ports', 'link_gbps', 'csi_lanes', 'csi_gbps_per_lane', 'count'):
            if k in b:
                try:
                    ok = math.isfinite(float(b[k])) and float(b[k]) > 0
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    raise ValueError(f'platform: deserializers[{i}].{k} must be a positive number, not {b[k]!r}')
    pid = _slug(pid or spec.get('id') or spec.get('name'))
    plat = Platform.from_dict(dict(spec, builtin=False), pid)
    if plat.camera_ports > 64:
        raise ValueError(f'platform: {plat.camera_ports} camera ports; a unit holds up to 64')
    ecu = project.ecu
    ecu.platforms = dict(getattr(ecu, 'platforms', None) or {})
    ecu.platforms[pid] = plat.to_dict()
    return pid


# =========================================================================== the study: Compute and links
LIMITS = {'warn': (0.1, 1.0)}


@dataclass
class ComputeLinksSettings:
    warn: float = 0.8                  # a link, CSI-2 output, Ethernet port or disk busier than this share is flagged

    def to_dict(self) -> dict:
        return {'warn': self.warn}

    @staticmethod
    def from_dict(d) -> 'ComputeLinksSettings':
        s = ComputeLinksSettings()
        d = d if isinstance(d, dict) else {}
        if 'warn' in d:
            s.warn = _num(d['warn'], s.warn, *LIMITS['warn'])
        return s


def settings_of(project) -> ComputeLinksSettings:
    return ComputeLinksSettings.from_dict(getattr(getattr(project, 'analysis', None), 'compute_links', None))


@dataclass
class ComputeLinksResult:
    settings: ComputeLinksSettings
    units: list                 # per unit: dict (see run)
    totals: dict
    findings: list              # [{'severity', 'kind', 'message', 'tags', 'uids'}], worst first
    variant: str = ''
    variant_uid: str = ''

    def worst(self) -> str:
        return self.findings[0]['severity'] if self.findings else 'good'

    def unit(self, index):
        return next((u for u in self.units if u['index'] == index), None)


_ETH = re.compile(r'BASE-?[TSLK]', re.I)


def _load_severity(load, warn, over='serious'):
    if load is None:
        return None
    return over if load > 1.0 + 1e-9 else 'warning' if load > warn + 1e-9 else 'good'


def _ethernet(plat: Platform, sensors: list, warn: float) -> dict:
    """The unit's Ethernet ports against its lidars and radars. sensors: [{'tag', 'uid', 'kind', 'mbps', 'link'}]."""
    ports = sorted((g * 1000.0 for n, g in plat.ethernet for _ in range(n)), reverse=True)
    rates = sorted((s['mbps'] for s in sensors), reverse=True)
    total = sum(rates)
    out = {'sensors': sensors, 'load_mbps': total, 'ports': [{'count': n, 'gbps': g} for n, g in plat.ethernet],
           'n_ports': len(ports), 'capacity_mbps': sum(ports), 'fastest_mbps': ports[0] if ports else 0.0,
           'shared': bool(ports) and len(rates) > len(ports), 'load': None, 'severity': None}
    if not sensors:
        return out
    if not ports:
        out['severity'] = 'serious'
        return out
    if out['shared']:                                   # a switch into the fastest port: the sum against it
        out['load'] = total / ports[0]
    else:                                               # a port each: the busiest sensor on the fastest port
        out['load'] = max(r / p for r, p in zip(rates, ports))
    out['severity'] = _load_severity(out['load'], warn)
    return out


def run(project, engine=None, settings: ComputeLinksSettings | None = None, variant=None, progress=None,
        cancel=None) -> ComputeLinksResult:
    """Compute and links of a variant (default the active one). Per unit: index, name, platform_id, platform (its
    name), cpu, gpu, ports, cameras, free_ports, overrides, and
    - deserializers: [{name, letter, ports, link, link_gbps, chip, cameras: [{tag, uid, port, gbps, load}],
      worst_gbps, link_load, used_gbps, csi_gbps, csi_lanes, csi_load, free: [port, …], link_severity,
      csi_severity}]
    - ethernet: {sensors, load_mbps, ports, n_ports, capacity_mbps, fastest_mbps, shared, load, severity}
    - storage: {mb_s (recorded here, with the container overhead), needed_mb_s (× the write headroom), write_mb_s,
      load, nvme_slots, severity}
    - power: {idle_w, typical_w, max_w}
    Cheap; engine, progress and cancel are accepted for the study contract and not needed."""
    from . import recording as RB
    from . import rules as R
    st = settings or settings_of(project)
    v = variant or project.variant
    lay = layout(project)
    rec = RB.budget(project, v)
    rst = rec.settings
    row_of = {r['uid']: r for r in rec.rows}
    cams = [c for c in v.cameras]
    on_port = {}
    for c in cams:
        if c.port:
            on_port.setdefault(c.port, []).append(c)
    # what each unit records, Mbit/s before the container overhead
    recorded = {u.index: 0.0 for u in lay.units}
    for c in cams:
        r = row_of.get(c.uid)
        if r is None:
            continue
        u = lay.unit_of(c.port)
        recorded[u.index if u is not None else 1] += r['mbps']
    eth = {u.index: [] for u in lay.units}
    for s in v.sensors:
        r = row_of.get(s.uid)
        if r is None:
            continue
        u = sensor_unit(lay, s)
        recorded[u.index] += r['mbps']
        if s.kind in ('lidar', 'radar') and _ETH.search(str(r['link'])):
            eth[u.index].append({'tag': s.tag, 'uid': s.uid, 'kind': s.kind, 'mbps': r['link_mbps'],
                                 'link': r['link']})
    recorded[1] += rst.extra_mbps
    plat_write = [u.platform.write_mb_s for u in lay.units]
    scale = rst.write_mb_s / sum(plat_write) if sum(plat_write) > 0 else None
    units = []
    for u in lay.units:
        boards = []
        for b in u.boards:
            here = [c for p in b.ports for c in on_port.get(p, [])]
            rows = [{'tag': c.tag, 'uid': c.uid, 'port': c.port, 'gbps': R.camera_gbps(project, c)} for c in here]
            for r in rows:
                r['load'] = r['gbps'] / b.link_gbps if b.link_gbps > 0 else None
            used = sum(r['gbps'] for r in rows)
            worst = max((r['gbps'] for r in rows), default=0.0)
            link_load = worst / b.link_gbps if b.link_gbps > 0 and rows else None
            csi_load = used / b.csi_gbps if b.csi_gbps > 0 and rows else None
            boards.append({'name': b.name, 'letter': b.letter, 'ports': b.ports_text, 'first': b.first,
                           'last': b.last, 'link': b.link, 'link_gbps': b.link_gbps, 'chip': b.chip, 'cameras': rows,
                           'worst_gbps': worst, 'link_load': link_load, 'used_gbps': used, 'csi_gbps': b.csi_gbps,
                           'csi_lanes': b.csi_lanes, 'csi_load': csi_load,
                           'free': [p for p in b.ports if p not in on_port],
                           'link_severity': _load_severity(link_load, st.warn),
                           'csi_severity': _load_severity(csi_load, st.warn)})
        mb_s = recorded[u.index] * (1.0 + rst.container_overhead) / 8.0
        needed = mb_s * rst.write_headroom
        if scale is not None:
            write = u.platform.write_mb_s * scale
        else:                                           # no unit states its storage: the recording budget's rate
            write = rst.write_mb_s if u.index == 1 else 0.0
        load = needed / write if write > 0 else (None if needed <= 0 else math.inf)
        # the recording budget's rule (core.recording): the needed rate already carries the write headroom, the
        # disks' own margin, so it only has to fit; the links' warn share on top of it (1.3 / 0.8 = 1.6× in all) made
        # the sample's one disk a warning here and "the disks keep up" on the Recording budget page
        sev = None if mb_s <= 0 else 'critical' if load is not None and load > 1.0 + 1e-9 else 'good'
        p = u.platform
        units.append({'index': u.index, 'name': u.name, 'platform_id': p.id, 'platform': p.name,
                      'unknown_platform': u.unknown, 'location': u.location, 'cpu': p.cpu, 'gpu': p.gpu,
                      'ports': u.n_ports, 'ports_text': u.ports_text,
                      'cameras': sum(len(b['cameras']) for b in boards),
                      'free_ports': sum(len(b['free']) for b in boards),
                      'overrides': [{'figure': k, 'record': a, 'platform': b} for k, a, b in u.overrides],
                      'deserializers': boards, 'ethernet': _ethernet(p, eth[u.index], st.warn),
                      'storage': {'mb_s': mb_s, 'needed_mb_s': needed, 'write_mb_s': write, 'load': load,
                                  'nvme_slots': p.nvme_slots, 'interface': p.storage, 'severity': sev},
                      'power': {'idle_w': p.power_idle_w, 'typical_w': p.power_typical_w, 'max_w': p.power_max_w}})
    assigned = sum(1 for c in cams if lay.board_of(c.port) is not None)
    totals = {'units': len(units), 'ports': lay.total_ports, 'max_cameras': max_cameras(project),
              'cameras': len(cams), 'assigned': assigned,
              'unassigned': [c.tag for c in cams if not c.port],
              'off_platform': [c.tag for c in cams if c.port and lay.board_of(c.port) is None],
              'free_ports': lay.total_ports - len({c.port for c in cams if lay.board_of(c.port) is not None}),
              'write_mb_s': rst.write_mb_s, 'write_needed_mb_s': rec.totals['write_needed_mb_s'],
              'power_max_w': sum(u.platform.power_max_w for u in lay.units),
              'link': lay.link, 'family': lay.family}
    res = ComputeLinksResult(st, units, totals, [], v.name, v.uid)
    res.findings = _findings(res, lay, v, on_port)
    return res


def _finding(out, sev, kind, message, tags=(), uids=()):
    out.append({'severity': sev, 'kind': kind, 'message': message, 'tags': list(tags), 'uids': list(uids)})


def _findings(res: ComputeLinksResult, lay: Layout, v, on_port) -> list:
    st, t = res.settings, res.totals
    out = []
    warn = st.warn * 100
    many = len(res.units) > 1
    # ---- platforms the project names but nobody defines; the record's own figures over the platform's
    for u in res.units:
        if u['unknown_platform']:
            _finding(out, 'serious', 'platform',
                     f'{u["name"]} names the compute platform "{u["unknown_platform"]}", which is neither in the '
                     f'library nor defined in this project: the {default().name} is assumed. Define it or choose '
                     'a library platform.')
        for o in u['overrides']:
            what = {'ports': 'camera ports', 'link_gbps': 'Gbit/s link rate',
                    'csi_gbps_per_deser': 'Gbit/s CSI-2 output per deserializer'}[o['figure']]
            _finding(out, 'note', 'override',
                     f'{u["name"]}: the compute record says {o["record"]:g} {what}, the platform '
                     f'({u["platform"]}) {o["platform"]:g}: the record\'s figure is used'
                     + (', as deserializers of four ports.' if o['figure'] == 'ports' else '.'))
    # ---- ports
    n = t['cameras']
    if n > t['ports']:
        _finding(out, 'critical', 'ports', f'{n} cameras, {t["ports"]} camera ports: {n - t["ports"]} cannot be '
                                           'connected. Add a unit or a platform with more ports.')
    for port, cs in sorted(on_port.items()):
        if len(cs) > 1:
            _finding(out, 'serious', 'port_conflict', f'Port {port} ({lay.label(port)}) is assigned to '
                                                      f'{len(cs)} cameras.', [c.tag for c in cs], [c.uid for c in cs])
    if t['off_platform']:
        cs = [c for c in v.cameras if c.tag in t['off_platform']]
        _finding(out, 'serious', 'port_missing',
                 f'{", ".join(c.tag for c in cs)}: port{"s" if len(cs) > 1 else ""} '
                 f'{", ".join(str(c.port) for c in cs)} beyond the {t["ports"]} the compute has.',
                 [c.tag for c in cs], [c.uid for c in cs])
    if t['unassigned']:
        cs = [c for c in v.cameras if not c.port]
        _finding(out, 'warning', 'unassigned', f'{", ".join(c.tag for c in cs)}: no port assigned (counted on no '
                                               'deserializer; recorded on the first unit).',
                 [c.tag for c in cs], [c.uid for c in cs])
    # ---- each deserializer's links and CSI-2 output
    busiest = None
    for u in res.units:
        for b in u['deserializers']:
            where = f'Deserializer {b["letter"]}' + (f' of {u["name"]}' if many else '')
            tags, uids = [c['tag'] for c in b['cameras']], [c['uid'] for c in b['cameras']]
            if b['link_severity'] == 'serious':
                over = [c for c in b['cameras'] if c['gbps'] > b['link_gbps']]
                _finding(out, 'serious', 'link',
                         f'{where}: {", ".join(c["tag"] for c in over)} need{"s" if len(over) == 1 else ""} '
                         f'{max(c["gbps"] for c in over):.2f} Gbit/s, over the {b["link_gbps"]:g} Gbit/s {b["link"]} '
                         'link. Lower the frame rate or the bits per pixel, or use a faster link.',
                         [c['tag'] for c in over], [c['uid'] for c in over])
            elif b['link_severity'] == 'warning':
                _finding(out, 'warning', 'link', f'{where}: the busiest camera uses {b["link_load"] * 100:.0f} % of '
                                                 f'its {b["link_gbps"]:g} Gbit/s {b["link"]} link, above the '
                                                 f'{warn:.0f} % margin.', tags, uids)
            if b['csi_severity'] == 'serious':
                _finding(out, 'serious', 'csi',
                         f'{where} carries {b["used_gbps"]:.2f} Gbit/s, over its {b["csi_gbps"]:g} Gbit/s CSI-2 '
                         f'output ({b["csi_load"] * 100:.0f} %). Move a camera to a deserializer with room or lower '
                         'a frame rate.', tags, uids)
            elif b['csi_severity'] == 'warning':
                _finding(out, 'warning', 'csi', f'{where} uses {b["csi_load"] * 100:.0f} % of its '
                                                f'{b["csi_gbps"]:g} Gbit/s CSI-2 output, above the {warn:.0f} % '
                                                'margin.', tags, uids)
            if b['csi_load'] is not None and (busiest is None or b['csi_load'] > busiest[1]['csi_load']):
                busiest = (where, b)
    if busiest is not None and not any(f['kind'] in ('link', 'csi') for f in out):
        where, b = busiest
        _finding(out, 'good', 'csi', f'Every camera link and CSI-2 output is under {warn:.0f} %: the busiest, '
                                     f'{where[0].lower() + where[1:]}, carries {b["used_gbps"]:.2f} of '
                                     f'{b["csi_gbps"]:g} Gbit/s ({b["csi_load"] * 100:.0f} %).')
    # ---- Ethernet
    for u in res.units:
        e = u['ethernet']
        if not e['sensors']:
            continue
        tags, uids = [s['tag'] for s in e['sensors']], [s['uid'] for s in e['sensors']]
        who = f'{u["name"]}: ' if many else ''
        if not e['n_ports']:
            _finding(out, 'serious', 'ethernet', f'{who}{", ".join(tags)} need{"s" if len(tags) == 1 else ""} '
                                                 f'Ethernet, and the {u["platform"]} states no Ethernet port.',
                     tags, uids)
            continue
        how = (f'{len(tags)} lidars and radars share a switch into its {e["fastest_mbps"] / 1000:g} Gbit/s port'
               if e['shared'] else 'each lidar and radar on a port of its own')
        if e['severity'] == 'serious':
            _finding(out, 'serious', 'ethernet',
                     f'{who}the lidars and radars send {e["load_mbps"]:,.1f} Mbit/s over Ethernet, more than the '
                     f'{u["platform"]} takes ({how}: {e["load"] * 100:.0f} %). Use a unit with a faster port or '
                     'move a sensor to another unit.', tags, uids)
        elif e['severity'] == 'warning':
            _finding(out, 'warning', 'ethernet', f'{who}Ethernet at {e["load"] * 100:.0f} % ({how}), above the '
                                                 f'{warn:.0f} % margin.', tags, uids)
        else:
            _finding(out, 'good', 'ethernet', f'{who}Ethernet at {e["load"] * 100:.0f} %: {e["load_mbps"]:,.1f} '
                                              f'Mbit/s, {how}.')
    # ---- storage: per unit when there are several (a single recorder's is the recording budget's own finding)
    for u in res.units:
        s = u['storage']
        if s['severity'] is None:
            continue
        who = f'{u["name"]}: ' if many else ''
        kind = 'storage' if many else 'storage_total'
        if s['severity'] == 'critical':
            rate = f'{s["write_mb_s"]:,.0f} MB/s' if s['write_mb_s'] > 0 else 'no storage stated'
            _finding(out, 'critical', kind,
                     f'{who}the disks cannot write what is connected here: {s["needed_mb_s"]:,.0f} MB/s needed (with '
                     f'the recording budget\'s headroom), {rate}. Move cameras to another unit, add drives or '
                     'compress.')
        elif s['severity'] == 'warning':
            _finding(out, 'warning', kind, f'{who}the disks write at {s["load"] * 100:.0f} % of their '
                                           f'{s["write_mb_s"]:,.0f} MB/s, above the {warn:.0f} % margin.')
        else:
            _finding(out, 'good', kind, f'{who}the disks keep up: {s["needed_mb_s"]:,.0f} of '
                                        f'{s["write_mb_s"]:,.0f} MB/s ({s["load"] * 100:.0f} %, the recording '
                                        'budget\'s write headroom included).')
    order = {s: i for i, s in enumerate(SEVERITIES)}
    out.sort(key=lambda f: order.get(f['severity'], 9))          # stable: the order above within a severity
    return out


def issues(project, vg=None) -> list:
    """What only this study checks, for the Issues list (cheap): Ethernet over a unit's ports, one of several
    units' disks unable to write its share, a platform the project names that nobody defines. Port conflicts, link
    and CSI-2 overloads are rules.collect_issues' own; a single recorder's write rate is the recording budget's."""
    from . import rules as R
    res = run(project)
    out = []
    for f in res.findings:
        if f['kind'] in ISSUE_KINDS and f['severity'] in ('critical', 'serious', 'warning'):
            out.append(R.Issue(f['severity'], f['message'][0].upper() + f['message'][1:],
                               ', '.join(f['tags']) or f'{res.variant} · compute', list(f['uids'])))
    return out


def cache_key(project, settings: ComputeLinksSettings | None = None, variant=None) -> str:
    """Everything the result depends on: the design, the compute record with its platforms and units, the pixel
    format, and the recording settings it reads."""
    from . import cache as C
    from . import recording as RB
    st = settings or settings_of(project)
    ecu = project.ecu
    return C.design_key(project, variant, {'schema': SCHEMA, 'settings': st.to_dict(), 'ecu': ecu.to_dict(),
                                           'recording': RB.settings_of(project).to_dict()})


# =========================================================================== output
def _r(v, d=3):
    return None if v is None or not math.isfinite(float(v)) else round(float(v), d)


def _pct(v, d=1):
    return None if v is None or not math.isfinite(float(v)) else round(float(v) * 100.0, d)


def summary(res: ComputeLinksResult) -> dict:
    """Compact figures (the assistant, the batch report)."""
    t = res.totals
    units = []
    for u in res.units:
        e, s = u['ethernet'], u['storage']
        units.append({
            'unit': u['index'], 'name': u['name'], 'platform': u['platform'], 'platform_id': u['platform_id'],
            'camera_ports': u['ports_text'], 'cameras': u['cameras'], 'free_ports': u['free_ports'],
            'deserializers': [{'name': b['name'], 'ports': b['ports'], 'link': b['link'],
                               'cameras': [c['tag'] for c in b['cameras']],
                               'busiest_link_gbit_s': _r(b['worst_gbps']), 'link_rate_gbit_s': b['link_gbps'],
                               'link_load_pct': _pct(b['link_load']), 'csi2_gbit_s': _r(b['used_gbps']),
                               'csi2_capacity_gbit_s': _r(b['csi_gbps']), 'csi2_load_pct': _pct(b['csi_load']),
                               'free_ports': b['free']} for b in u['deserializers']],
            'ethernet': {'sensors': [s_['tag'] for s_ in e['sensors']], 'load_mbit_s': _r(e['load_mbps'], 1),
                         'ports_gbit_s': [g for n, g in ((p['count'], p['gbps']) for p in e['ports'])
                                          for _ in range(n)],
                         'shared_through_a_switch': e['shared'], 'load_pct': _pct(e['load'])},
            'storage': {'recorded_mb_s': _r(s['mb_s'], 1), 'write_needed_mb_s': _r(s['needed_mb_s'], 1),
                        'write_available_mb_s': _r(s['write_mb_s'], 1), 'load_pct': _pct(s['load']),
                        'nvme_slots': s['nvme_slots']},
            'power_top_mode_w': u['power']['max_w'] or None})
    return {'variant': res.variant, 'units': units, 'camera_ports': t['ports'], 'max_cameras': t['max_cameras'],
            'cameras': t['cameras'], 'cameras_without_a_port': t['unassigned'], 'free_ports': t['free_ports'],
            'findings': [{'severity': f['severity'], 'message': f['message']} for f in res.findings
                         if f['severity'] != 'good'],
            'assumptions': ASSUMPTIONS}


def to_doc(res: ComputeLinksResult, project=None) -> dict:
    """The JSON export: every unit with its deserializers, Ethernet, storage and power, each platform's figures with
    their sources, and the findings."""
    t = res.totals
    plats = {}
    if project is not None:
        for u in layout(project).units:
            plats.setdefault(u.platform.id, {'name': u.platform.name, 'vendor': u.platform.vendor,
                                             'note': u.platform.note, 'figures': figures(u.platform)})
    units = []
    for u in res.units:
        e, s = u['ethernet'], u['storage']
        units.append({
            'unit': u['index'], 'name': u['name'], 'platform_id': u['platform_id'], 'platform': u['platform'],
            'location': u['location'], 'cpu': u['cpu'], 'gpu': u['gpu'], 'camera_ports': u['ports'],
            'ports': u['ports_text'], 'cameras': u['cameras'], 'free_ports': u['free_ports'],
            'record_overrides': u['overrides'],
            'deserializers': [{
                'name': b['name'], 'ports': b['ports'], 'link': b['link'], 'chip': b['chip'],
                'cameras': [{'tag': c['tag'], 'port': c['port'], 'link_gbit_s': _r(c['gbps'], 4),
                             'link_load_pct': _pct(c['load'], 2)} for c in b['cameras']],
                'link_rate_gbit_s': b['link_gbps'], 'busiest_link_gbit_s': _r(b['worst_gbps'], 4),
                'link_load_pct': _pct(b['link_load'], 2), 'link_status': b['link_severity'],
                'csi2_lanes': b['csi_lanes'], 'csi2_gbit_s': _r(b['used_gbps'], 4),
                'csi2_capacity_gbit_s': _r(b['csi_gbps'], 4), 'csi2_load_pct': _pct(b['csi_load'], 2),
                'csi2_status': b['csi_severity'], 'free_ports': b['free']} for b in u['deserializers']],
            'ethernet': {'sensors': [{'tag': x['tag'], 'kind': x['kind'], 'mbit_s': _r(x['mbps']), 'link': x['link']}
                                     for x in e['sensors']],
                         'load_mbit_s': _r(e['load_mbps']), 'ports': e['ports'],
                         'capacity_mbit_s': _r(e['capacity_mbps']), 'fastest_port_mbit_s': _r(e['fastest_mbps']),
                         'shared_through_a_switch': e['shared'], 'load_pct': _pct(e['load'], 2),
                         'status': e['severity']},
            'storage': {'recorded_mb_s': _r(s['mb_s']), 'write_needed_mb_s': _r(s['needed_mb_s']),
                        'write_available_mb_s': _r(s['write_mb_s']), 'load_pct': _pct(s['load'], 2),
                        'nvme_slots': s['nvme_slots'], 'interface': s['interface'], 'status': s['severity']},
            'power_w': {'idle': u['power']['idle_w'] or None, 'typical': u['power']['typical_w'] or None,
                        'top_mode': u['power']['max_w'] or None}})
    return {'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': res.variant,
            'units_of_measure': 'decimal: Gbit/s = 1e9 bit/s, Mbit/s = 1e6 bit/s, MB = 1e6 bytes',
            'settings': res.settings.to_dict(), 'assumptions': ASSUMPTIONS,
            'totals': {'units': t['units'], 'camera_ports': t['ports'], 'max_cameras': t['max_cameras'],
                       'cameras': t['cameras'], 'cameras_on_a_port': t['assigned'],
                       'cameras_without_a_port': t['unassigned'], 'cameras_on_a_missing_port': t['off_platform'],
                       'free_ports': t['free_ports'], 'write_available_mb_s': _r(t['write_mb_s']),
                       'write_needed_mb_s': _r(t['write_needed_mb_s']), 'power_top_mode_w': t['power_max_w'] or None},
            'units': units, 'platforms': plats,
            'findings': [{'severity': f['severity'], 'kind': f['kind'], 'message': f['message'],
                          'sensors': f['tags']} for f in res.findings]}


CSV_COLUMNS = ('unit', 'platform', 'part', 'name', 'ports', 'connected', 'load', 'capacity', 'measure', 'load_pct',
               'free_ports', 'status')


def to_csv(res: ComputeLinksResult) -> str:
    """One row per deserializer link (its busiest camera), deserializer CSI-2 output, unit Ethernet and unit
    storage."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLUMNS)
    blank = lambda x: '' if x is None else x          # noqa: E731
    for u in res.units:
        for b in u['deserializers']:
            tags = ' '.join(c['tag'] for c in b['cameras'])
            w.writerow([u['name'], u['platform'], f'{b["link"]} link (busiest camera)', b['name'], b['ports'], tags,
                        _r(b['worst_gbps'], 4), b['link_gbps'], 'Gbit/s', blank(_pct(b['link_load'], 2)),
                        len(b['free']), blank(b['link_severity'])])
            w.writerow([u['name'], u['platform'], 'CSI-2 output', b['name'], b['ports'], tags,
                        _r(b['used_gbps'], 4), _r(b['csi_gbps'], 4), 'Gbit/s', blank(_pct(b['csi_load'], 2)),
                        len(b['free']), blank(b['csi_severity'])])
        e, s = u['ethernet'], u['storage']
        w.writerow([u['name'], u['platform'], 'Ethernet' + (' (through a switch)' if e['shared'] else ''), '',
                    ' + '.join(f'{p["count"]} × {p["gbps"]:g} Gbit/s' for p in e['ports']),
                    ' '.join(x['tag'] for x in e['sensors']), _r(e['load_mbps']),
                    _r(e['fastest_mbps'] if e['shared'] else e['capacity_mbps']), 'Mbit/s',
                    blank(_pct(e['load'], 2)), max(e['n_ports'] - len(e['sensors']), 0), blank(e['severity'])])
        w.writerow([u['name'], u['platform'], 'Storage (with the write headroom)', '',
                    f'{s["nvme_slots"]} NVMe' if s['nvme_slots'] else '', '', _r(s['needed_mb_s']),
                    _r(s['write_mb_s']), 'MB/s', blank(_pct(s['load'], 2)), '', blank(s['severity'])])
    return buf.getvalue()


def text(res: ComputeLinksResult) -> str:
    """The summary as lines of plain text (the batch report, the export preview)."""
    lines = []
    for u in res.units:
        lines.append(f'{u["name"]} ({u["platform"]}): {u["cameras"]} cameras on {u["ports"]} ports, '
                     f'{u["free_ports"]} free')
        for b in u['deserializers']:
            tags = ' '.join(c['tag'] for c in b['cameras']) or '—'
            load = (f'link {b["link_load"] * 100:.0f} % of {b["link_gbps"]:g} Gbit/s {b["link"]}, CSI-2 '
                    f'{b["used_gbps"]:.2f} of {b["csi_gbps"]:g} Gbit/s ({b["csi_load"] * 100:.0f} %)'
                    if b['cameras'] else f'{b["link_gbps"]:g} Gbit/s {b["link"]}, CSI-2 {b["csi_gbps"]:g} Gbit/s')
            lines.append(f'  deserializer {b["letter"]} · ports {b["ports"]}: {tags} · {load}')
        e, s = u['ethernet'], u['storage']
        if e['sensors']:
            lines.append(f'  Ethernet: {" ".join(x["tag"] for x in e["sensors"])} · {e["load_mbps"]:,.1f} Mbit/s'
                         + (f' · {e["load"] * 100:.0f} %' if e['load'] is not None else ' · no port')
                         + (' (through a switch)' if e['shared'] else ''))
        if s['severity'] is not None:
            lines.append(f'  storage: {s["needed_mb_s"]:,.0f} of {s["write_mb_s"]:,.0f} MB/s'
                         + (f' ({s["load"] * 100:.0f} %)' if s['load'] is not None and math.isfinite(s['load'])
                            else ''))
    for f in res.findings:
        if f['severity'] not in ('good',):
            lines.append(f'{f["severity"]}: {f["message"]}')
    return '\n'.join(lines)


def files(res: ComputeLinksResult, project=None) -> list:
    """[(name, bytes)]: compute_links.json and compute_links.csv."""
    return [('compute_links.json', (json.dumps(to_doc(res, project), indent=1) + '\n').encode('utf-8')),
            ('compute_links.csv', to_csv(res).encode('utf-8'))]


def export(res: ComputeLinksResult, project, out_dir) -> list:
    """Write compute_links.json and compute_links.csv into out_dir; returns their paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, data in files(res, project):
        path = os.path.join(out_dir, name)
        with open(path, 'wb') as fh:
            fh.write(data)
        paths.append(path)
    return paths


FILE_NAMES = ('compute_links.json', 'compute_links.csv')


def export_names(project, variant=None) -> list:
    """The files an export writes for this variant ([]: nothing is connected, nothing to export)."""
    v = variant or project.variant
    return list(FILE_NAMES) if v.cameras or v.sensors else []


def export_preview(files_) -> str:
    """The Export dialog's preview: a line per unit and deserializer, then the findings."""
    doc = json.loads(files_[0][1])
    lines = []
    for u in doc.get('units') or []:
        lines.append(f'{u["name"]} ({u["platform"]}): {u["cameras"]} cameras on {u["camera_ports"]} ports')
        for b in u.get('deserializers') or []:
            tags = ' '.join(c['tag'] for c in b['cameras']) or '—'
            lines.append(f'  {b["name"]} · ports {b["ports"]}: {tags}'
                         + (f' · CSI-2 {b["csi2_load_pct"]:.0f} %, busiest link {b["link_load_pct"]:.0f} %'
                            if b.get('csi2_load_pct') is not None else ''))
    lines += [f'{f["severity"]}: {f["message"]}' for f in doc.get('findings') or [] if f['severity'] != 'good']
    return '\n'.join(lines)


def with_platforms(project, ids):
    """A copy of the project with these platforms on its units, to try them (the project is not changed): the first
    id is the first unit's, each further id the next unit's (added when the project has fewer units). Raises KeyError
    for an id neither the library nor the project has."""
    q = project.snapshot()
    for i, pid in enumerate(ids, start=1):
        if i <= len(layout(q).units):
            set_platform(q, pid, i)
        else:
            add_unit(q, pid)
    return q


# =========================================================================== batch (vantage/batch18.py)
def batch(project, eng, args, helpers) -> int:
    """--compute-links [OUT.json|DIR], with --compute-platform ID[,ID…]. 3: a serious or critical finding (a link, a
    CSI-2 output, an Ethernet port or a unit's disks over capacity, two cameras on a port, a port that does not
    exist, more cameras than ports); 2: a platform id nobody defines."""
    import sys
    from ..batch18 import write
    p = project
    ids = [x.strip() for x in str(getattr(args, 'compute_platform', None) or '').split(',') if x.strip()]
    if ids:
        try:
            p = with_platforms(project, ids)
        except (KeyError, ValueError) as e:
            print(f'compute and links: {e.args[0] if e.args else e}', file=sys.stderr)
            return 2
    res = run(p, eng)
    write(lambda: to_doc(res, p), args.compute_links, helpers, '--compute-links', lambda dst: export(res, p, dst))
    print('compute and links:', file=sys.stderr)
    for line in text(res).splitlines():
        print(f'  {line}', file=sys.stderr)
    return 3 if any(f['severity'] in ('critical', 'serious') for f in res.findings) else 0


def library_doc(project=None) -> list:
    """The platforms a project can use, each with its figures and their sources (the assistant, the docs)."""
    return [{'id': p.id, 'name': p.name, 'builtin': p.builtin, 'camera_ports': p.camera_ports,
             'note': p.note, 'figures': figures(p)} for p in available(project)]


# =========================================================================== validation
REFERENCES = {
    'adi_gmsl2': 'Analog Devices, MAX96717 (GMSL2 serializer) and MAX96712 (quad GMSL2 deserializer) data sheets: '
                 'forward link rate 3 or 6 Gbit/s; MIPI CSI-2 D-PHY output up to 2.5 Gbit/s per lane.',
    'mipi_csi2': 'MIPI Alliance, Specification for Camera Serial Interface 2 (CSI-2) and D-PHY: the payload a port '
                 'carries is its data lanes × the lane rate.',
}
# the docstring's hand-computed case: (width, height, fps, bits per pixel, overhead) -> bit/s, written out as integers
_HAND = (((1920, 1536, 30, 16, 1.10), 1_557_135_360), ((3840, 2160, 30, 12, 1.10), 3_284_582_400),
         ((3840, 2160, 60, 12, 1.10), 6_569_164_800))


def _hand_project(w, h, fps, bpp, overhead, n=4):
    """A bare project of n equal cameras on ports 1..n of the default platform."""
    from .lens import Module
    from .project import Camera, Project, Variant
    p = Project()
    p.modules['hand'] = Module(id='hand', name='Hand case', width_px=w, height_px=h, fps=float(fps))
    p.ecu.bpp, p.ecu.overhead = bpp, overhead
    v = Variant(name='hand')
    for i in range(n):
        v.cameras.append(Camera(uid=f'hand{i}', tag=f'C{i + 1}', module_id='hand', port=i + 1))
    p.variants = [v]
    p.active_uid = v.uid
    return p


def validation_checks() -> list:
    """Spec dicts for vantage.validation (model 'compute'): fn(ctx) returns a suite Outcome."""
    def _arithmetic(ctx):
        from ..validation.suite import Outcome
        rows, worst = {}, 0.0
        for (w, h, fps, bpp, ovh), bits in _HAND:
            res = run(_hand_project(w, h, fps, bpp, ovh))
            b = res.units[0]['deserializers'][0]
            link, csi = bits / 1e9, 4 * bits / 1e9                 # one link; four cameras on the quad deserializer
            ref = {'link_gbps': link, 'link_load': link / 6.0, 'csi_gbps': csi, 'csi_load': csi / (4 * 2.5)}
            got = {'link_gbps': b['worst_gbps'], 'link_load': b['link_load'], 'csi_gbps': b['used_gbps'],
                   'csi_load': b['csi_load']}
            worst = max([worst] + [abs(got[k] - ref[k]) / ref[k] for k in ref])
            rows[f'{w}x{h}@{fps} {bpp} bit x{ovh}'] = {k: {'model': round(got[k], 9), 'by_hand': round(ref[k], 9)}
                                                        for k in ref}
        return Outcome(worst, {'rows': rows, 'note': 'relative error; the hand-computed bit rates are integers '
                                                     'written out in core.platforms'})

    def _gmsl2(ctx):
        from ..validation.suite import Outcome
        gmsl2 = [d for p in LIBRARY.values() for d in p.deserializers if d.link == 'GMSL2']
        err = max(abs(d.link_gbps - 6.0) for d in gmsl2)
        fits = run(_hand_project(3840, 2160, 30, 12, 1.10, n=1))
        over = run(_hand_project(3840, 2160, 60, 12, 1.10, n=1))
        ok = (not any(f['kind'] == 'link' for f in fits.findings if f['severity'] == 'serious')
              and any(f['kind'] == 'link' and f['severity'] == 'serious' for f in over.findings))
        link = [round(r.units[0]['deserializers'][0]['worst_gbps'], 4) for r in (fits, over)]
        return Outcome(err, {'library GMSL2 deserializers': len(gmsl2),
                             '8.3 MP RAW12 at 30 fps, Gbit/s': link[0], '8.3 MP RAW12 at 60 fps, Gbit/s': link[1],
                             'flagged over the 6 Gbit/s link': '60 fps only' if ok else 'wrong'}, ok=ok)

    return [
        {'id': 'compute.link_arithmetic', 'title': 'Camera link and CSI-2 load against a hand-computed case',
         'quantity': 'largest relative error of a camera\'s link rate and load and of a quad deserializer\'s CSI-2 '
                     'rate and load (Compute and links) for 1920 × 1536 at 30 fps in 16 bit and 3840 × 2160 at 30 and '
                     '60 fps in 12 bit, overhead 1.10, four cameras on one deserializer',
         'reference': 'width × height × frames per second × bits per pixel × overhead worked by hand (the integers '
                      'in the module\'s notes) against a 6 Gbit/s link and 4 lanes × 2.5 Gbit/s',
         'tolerance': 1e-12, 'unit': 'relative', 'refs': ('mipi_csi2', 'adi_gmsl2'), 'fn': _arithmetic,
         'cost': 'cheap'},
        {'id': 'compute.gmsl2_link_limit', 'title': 'The GMSL2 forward link is 6 Gbit/s',
         'quantity': 'largest difference of a library GMSL2 deserializer\'s link rate from the data sheet\'s '
                     '6 Gbit/s; besides, an 8.3 MP RAW12 camera must fit the link at 30 fps (3.28 Gbit/s) and be '
                     'flagged at 60 fps (6.57 Gbit/s)',
         'reference': 'the GMSL2 forward link rate of the serializer and deserializer data sheets',
         'tolerance': 0.0, 'unit': 'Gbit/s', 'refs': ('adi_gmsl2',), 'fn': _gmsl2, 'cost': 'cheap'},
    ]


def validation_references() -> dict:
    """{key: citation} for vantage.validation.references (the keys the checks above cite)."""
    return dict(REFERENCES)
