"""Compute platforms (core.platforms): the library and its sources, a project's units and ports, the rules, the power
and recording budgets and the design agent reading them, the project format's version and migration, the number
coercion of cameras and sensors, and the "Compute and links" study with its wiring.

The default platform must leave every project that names none as it was: checked against the hard-wired rules
written out again here, and against the modules of the commit before platforms (PRE) when git has it."""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import types

import pytest

from vantage.core import platforms as PL
from vantage.core import power, recording, rules, samples
from vantage.core import project as P
from vantage.core.lens import Module
from vantage.core.project import Camera, Project, Sensor, Variant

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = '251842b449ad40db1e5c3dde8d01727722ab813a'       # the last commit with the hard-wired Jetson
CAM_GBPS = 1920 * 1536 * 30 * 16 * 1.10 / 1e9           # the default module on a link: 1.557 Gbit/s
# the messages of rules.collect_issues' own port and link checks (other studies speak of ports and deserializers too)
PORT_WORDS = re.compile(r'^(\d+ cameras exceed |\d+ cameras: a variant holds|[\w-]+ port \d+ is assigned to |'
                        r'.+ has no [\w-]+ port assigned\.|Deserializer .+ carries |A camera on deserializer |'
                        r'.+ port \d+ does not exist)')


def bare(n=0, ports=None, sensors=()) -> Project:
    """A project without a body: n default cameras on ports 1..n (or the given ports), and sensors by model id."""
    p = Project()
    v = Variant(uid='v1', name='Rig')
    for i in range(n):
        v.cameras.append(Camera(uid=f'c{i}', tag=f'C{i + 1}', slot=i % 8,
                                port=(ports[i] if ports is not None else i + 1)))
    for i, mid in enumerate(sensors):
        m = p.sensor_models[mid]
        v.sensors.append(Sensor(uid=f's{i}', tag=f'S{i + 1}', kind=m.kind, model_id=mid))
    p.variants = [v]
    p.active_uid = v.uid
    return p


def port_issues(p) -> list:
    return [(i.severity, i.message, i.objects) for i in rules.collect_issues(p, None, None)
            if PORT_WORDS.search(i.message)]


@pytest.fixture(scope='module')
def sample():
    return samples.tigor_sample_project()


# =========================================================================== the library
def test_library_default_is_the_platform_vantage_assumed():
    d = PL.default()
    assert d.id == PL.DEFAULT_ID == 'jetson_agx_orin_gmsl2_2x4' and d.short == P.ECU().name == 'Jetson AGX Orin'
    assert [(b.ports, b.link, b.link_gbps, b.csi_lanes, b.csi_gbps_per_lane) for b in d.deserializers] == \
        [(4, 'GMSL2', 6.0, 4, 2.5)] * 2
    e = P.ECU()
    assert d.camera_ports == e.ports == P.MAX_CAMERAS == 8
    assert d.deserializers[0].link_gbps == e.link_gbps and d.deserializers[0].csi_gbps == e.csi_gbps_per_deser
    assert d.power_max_w == power.PowerSettings().compute_w == 60.0
    assert d.write_mb_s == recording.RecordingSettings().write_mb_s == 1500.0
    assert d.ethernet == ((1, 10.0),) and recording.RecordingSettings().uplink_gbps == 10.0


def test_every_library_figure_is_marked_datasheet_with_a_source_or_assumed():
    lib = PL.library()
    assert len(lib) >= 5 and all(p.builtin and p.id == k for k, p in lib.items())
    links = {d.link for p in lib.values() for d in p.deserializers}
    assert links == set(PL.LINKS)                        # GMSL2, GMSL3 and FPD-Link III are all in the library
    for p in lib.values():
        figs = PL.figures(p)
        assert {f['field'] for f in figs} >= {'ports', 'link', 'link_gbps', 'csi', 'ethernet', 'power_max_w',
                                              'nvme_slots', 'nvme_write_mb_s'}, p.id
        for f in figs:
            assert f['basis'] in ('datasheet', 'assumed'), (p.id, f)
            if f['basis'] == 'datasheet':
                assert len(f['source']) > 20, (p.id, f)  # a datasheet figure names its data sheet
        assert set(p.basis) <= {f[0] for f in PL.FIGURES}, p.id
        assert p.power_idle_w <= p.power_typical_w <= p.power_max_w
    # the link rates the data sheets state
    for p in lib.values():
        for d in p.deserializers:
            assert d.link_gbps == {'GMSL2': 6.0, 'GMSL3': 12.0, 'FPD-Link III': 4.16}[d.link]
    assert lib['drive_agx_orin_devkit'].camera_ports == 16 and lib['x86_ipc_gmsl2_1x4'].camera_ports == 4
    assert lib['jetson_agx_orin_fpdlink3_2x4'].deserializers[0].csi_gbps == pytest.approx(6.4)


def test_platform_round_trip_and_junk():
    for p in PL.library().values():
        q = PL.Platform.from_dict(json.loads(json.dumps(p.to_dict())), p.id)
        assert (q.deserializers, q.ethernet, q.power_max_w, q.nvme_slots, q.nvme_write_mb_s, q.name, q.short) == \
            (p.deserializers, p.ethernet, p.power_max_w, p.nvme_slots, p.nvme_write_mb_s, p.name, p.short)
        assert not q.builtin                             # a project's copy is the project's
    j = PL.Platform.from_dict({'name': 7, 'deserializers': [{'count': 'x', 'ports': 1e9, 'link_gbps': 'fast'}, 5],
                               'ethernet': [{'count': 2, 'gbps': 'abc'}, [3, 1], None], 'power_w': 'lots',
                               'storage': {'nvme_slots': -3, 'write_mb_s': float('nan')}}, 'j')
    assert j.name == '7' and j.deserializers == (PL.Deserializer(16, 'GMSL2', 6.0, 4, 2.5),)
    assert j.ethernet == ((3, 1.0),) and j.power_max_w == 0 and j.nvme_slots == 0 and j.write_mb_s == 0
    assert PL.Platform.from_dict(None).camera_ports == 0
    assert PL.Platform.from_dict({'deserialisers': [{'count': 2, 'ports': 2}]}).camera_ports == 4   # either spelling
    assert [PL.family(x) for x in ('GMSL2', 'gmsl3', 'FPD-Link III', 'MIPI A-PHY', '')] == \
        ['GMSL', 'GMSL', 'FPD-Link', 'MIPI A-PHY', 'camera']


# =========================================================================== the default behaves as before
def old_link_budget(project):
    """rules.link_budget as it was: two deserializers, ports 1-4 and 5-8, whatever the ECU says."""
    e = project.ecu
    rows = []
    for name, ports in (('A', range(1, 5)), ('B', range(5, 9))):
        cams = [c for c in project.variant.cameras if c.port in ports]
        used = sum(rules.camera_gbps(project, c) for c in cams)
        worst = max((rules.camera_gbps(project, c) for c in cams), default=0.0)
        rows.append((name, f'{min(ports)}–{max(ports)}', [c.tag for c in cams], used, e.csi_gbps_per_deser, worst,
                     e.link_gbps))
    return rows


def old_port_issues(project):
    """The port and link issues of rules.collect_issues as they were, texts and order."""
    out, v = [], project.variant
    cams = v.cameras
    if len(cams) > 8:
        out.append(('critical', f'{len(cams)} cameras exceed the 8 GMSL2 ports on the Jetson AGX Orin.', v.name))
    ports = {}
    for c in cams:
        if c.port:
            ports.setdefault(c.port, []).append(c)
    for port, cs in ports.items():
        if len(cs) > 1:
            out.append(('serious', f'GMSL port {port} is assigned to {len(cs)} cameras.',
                        ', '.join(c.tag for c in cs)))
    for c in cams:
        if not c.port:
            out.append(('warning', f'{c.tag} has no GMSL port assigned.', c.tag))
    for name, _ports, tags, used, cap, worst, link in old_link_budget(project):
        if used > cap:
            out.append(('serious', f'Deserializer {name} carries {used:.2f} Gbps, over its {cap:.1f} Gbps CSI-2 '
                                   'output. Move a camera to the other deserializer or lower the frame rate.',
                        ', '.join(tags)))
        if worst > link:
            out.append(('serious', f'A camera on deserializer {name} needs {worst:.2f} Gbps, over the {link:.1f} '
                                   'Gbps GMSL2 link.', ', '.join(tags)))
    order = {'critical': 0, 'serious': 1, 'warning': 2}
    return sorted(out, key=lambda i: order[i[0]])


def test_default_link_budget_and_issue_texts_are_the_old_ones(sample):
    for v in sample.variants:
        sample.active_uid = v.uid
        assert rules.link_budget(sample) == old_link_budget(sample), v.name
        assert port_issues(sample) == old_port_issues(sample), v.name
    # every old message, provoked on a bare rig: 9 cameras, a shared port, a camera without a port, a deserializer
    # over its CSI-2 output and a camera over its link
    p = bare(9, ports=[1, 1, 2, 3, 4, 5, 6, 0, 8])
    p.modules['big'] = Module(id='big', name='Big', width_px=3840, height_px=2160, fps=60.0)
    for c in p.variant.cameras[:5]:
        c.module_id = 'big'
    got = port_issues(p)
    assert got == old_port_issues(p)
    text = ' | '.join(m for _s, m, _o in got)
    for part in ('9 cameras exceed the 8 GMSL2 ports on the Jetson AGX Orin.', 'GMSL port 1 is assigned to 2 cameras.',
                 'C8 has no GMSL port assigned.', 'Move a camera to the other deserializer or lower the frame rate.',
                 'Gbps GMSL2 link.'):
        assert part in text, part
    assert rules.link_budget(p) == old_link_budget(p)
    # the ECU's own figures still drive the budget, as the Compute inspector edits them
    p.ecu.link_gbps, p.ecu.csi_gbps_per_deser = 3.0, 7.5
    assert rules.link_budget(p) == old_link_budget(p) and port_issues(p) == old_port_issues(p)
    assert P.ECU().deserializer(0) == '—'
    assert [P.ECU().deserializer(k) for k in (1, 4, 5, 8)] == ['deserializer A, link 1', 'deserializer A, link 4',
                                                               'deserializer B, link 1', 'deserializer B, link 4']


def _pre(name):
    """core/<name>.py of the commit before platforms, as a module beside today's (skips when git has no such
    commit)."""
    try:
        r = subprocess.run(['git', 'show', f'{PRE}:vantage/core/{name}.py'], cwd=ROOT, capture_output=True,
                           text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        pytest.skip(f'git is not available: {e}')
    if r.returncode != 0:
        pytest.skip(f'the commit before platforms ({PRE[:8]}) is not in this checkout')
    mod = types.ModuleType(f'vantage.core._pre_platforms_{name}')
    mod.__package__ = 'vantage.core'
    mod.__file__ = f'<{PRE[:8]}:vantage/core/{name}.py>'
    sys.modules[mod.__name__] = mod                      # dataclasses look their module up
    exec(compile(r.stdout, mod.__file__, 'exec'), mod.__dict__)
    return mod


@pytest.mark.slow
def test_default_matches_the_modules_before_platforms(sample):
    """A/B against the commit before: the issues, the link budget and the power and recording summaries of every
    variant of the sample (and of a van with eight cameras), old module against new. A later change that means to
    alter these figures re-pins PRE."""
    old = {n: _pre(n) for n in ('rules', 'power', 'recording')}
    try:
        for proj in (sample, samples.template_project('van')):
            for v in proj.variants:
                proj.active_uid = v.uid
                assert old['rules'].link_budget(proj) == rules.link_budget(proj), v.name
                a = [(i.severity, i.message, i.objects, i.uids, i.action)
                     for i in old['rules'].collect_issues(proj, None, None)]
                b = [(i.severity, i.message, i.objects, i.uids, i.action)
                     for i in rules.collect_issues(proj, None, None)]
                assert a == b, v.name
                assert old['power'].summary(old['power'].run(proj)) == power.summary(power.run(proj)), v.name
                # round 20: a CAN or serial sensor is no longer counted on the switch's uplink (as Compute and links
                # counts it); the uplink is the one recording figure that moved (the data rig's CAN radar: -0.5)
                ra, rn = old['recording'].budget(proj), recording.budget(proj)
                off = sum(r['link_mbps'] for r in rn.rows if r['kind'] != 'camera' and r['recorded']
                          and not recording._on_switch(r))
                sa, sn = old['recording'].summary(ra), recording.summary(rn)
                assert sn.pop('uplink_mbit_s') == pytest.approx(sa.pop('uplink_mbit_s') - off, abs=0.06), v.name
                assert sa == sn, v.name
                assert old['power'].to_csv(old['power'].run(proj)) == power.to_csv(power.run(proj))
                ca = list(csv.DictReader(io.StringIO(old['recording'].to_csv(ra))))
                cn = list(csv.DictReader(io.StringIO(recording.to_csv(rn))))
                up_a, up_n = float(ca[-1].pop('link_mbit_s')), float(cn[-1].pop('link_mbit_s'))
                assert ca == cn and up_n == pytest.approx(up_a - off, abs=1e-3), v.name
    finally:
        for m in old.values():
            sys.modules.pop(m.__name__, None)


# =========================================================================== units, deserializers, ports
def test_a_platform_gives_the_ports_the_limit_and_the_issue_text():
    p = bare(8)
    assert p.max_cameras() == 8 and p.ecu.total_ports() == 8 and PL.limit_text(p) == \
        'Up to 8 cameras: the Jetson AGX Orin has 8 GMSL2 ports.'
    assert PL.set_platform(p, 'drive_agx_orin_devkit') == []
    e = p.ecu
    assert (e.platform, e.platform_synced, e.name, e.ports, e.link_gbps, e.csi_gbps_per_deser) == \
        ('drive_agx_orin_devkit', 'drive_agx_orin_devkit', 'DRIVE AGX Orin', 16, 6.0, 10.0)
    assert p.max_cameras() == 16 and [r[:2] for r in rules.link_budget(p)] == \
        [('A', '1–4'), ('B', '5–8'), ('C', '9–12'), ('D', '13–16')]
    assert e.deserializer(13) == 'deserializer D, link 1' and e.deserializer(17) == '—'
    v = p.variant
    for i in range(8, 17):
        v.cameras.append(Camera(uid=f'c{i}', tag=f'C{i + 1}', port=min(i + 1, 16)))
    got = port_issues(p)
    assert ('critical', '17 cameras exceed the 16 GMSL2 ports on the DRIVE AGX Orin.', 'Rig') in got
    assert ('serious', 'GMSL port 16 is assigned to 2 cameras.', 'C16, C17') in got
    assert not any('Deserializer' in m for _s, m, _o in got)          # 4 × 1.56 Gbit/s on each 10 Gbit/s output
    # more than two deserializers: the advice no longer says "the other"
    for c in v.cameras[:4]:
        c.module_id = 'big'
    p.modules['big'] = Module(id='big', name='Big', width_px=3840, height_px=2160, fps=30.0)
    msg = next(m for _s, m, _o in port_issues(p) if m.startswith('Deserializer A'))
    assert 'over its 10.0 Gbps CSI-2 output. Move a camera to another deserializer' in msg


def test_fpd_link_and_gmsl3_platforms_name_their_link():
    p = bare(3, ports=[1, 1, 0])
    PL.set_platform(p, 'jetson_agx_orin_fpdlink3_2x4')
    p.modules['big'] = Module(id='big', name='Big', width_px=3840, height_px=2160, fps=30.0)   # 4.34 Gbit/s at 16 bit
    p.variant.cameras[0].module_id = 'big'
    text = ' | '.join(m for _s, m, _o in port_issues(p))
    assert 'FPD-Link port 1 is assigned to 2 cameras.' in text and 'C3 has no FPD-Link port assigned.' in text
    assert 'over the 4.2 Gbps FPD-Link III link.' in text
    rows = rules.link_budget(p)
    assert rows[0][4] == pytest.approx(6.4) and rows[0][6] == 4.16
    # GMSL3: a 12 Gbit/s link, two ports per deserializer; the recording budget's camera link follows
    q = bare(4)
    PL.set_platform(q, 'jetson_agx_orin_gmsl3_2x2')
    assert [(r[0], r[1], r[6]) for r in rules.link_budget(q)] == [('A', '1–2', 12.0), ('B', '3–4', 12.0)]
    cam = recording.budget(q).rows[0]
    assert cam['link_capacity_mbps'] == 12000.0 and cam['load'] == pytest.approx(CAM_GBPS / 12.0)
    assert q.max_cameras() == 4 and PL.limit_text(q) == 'Up to 4 cameras: the Jetson AGX Orin has 4 GMSL3 ports.'


def test_two_units_ports_count_through_them():
    p = bare(6, ports=[1, 2, 3, 4, 9, 12], sensors=('ouster_os1_128',))
    assert PL.add_unit(p, 'x86_ipc_gmsl2_2x4', name='Recorder 2', location='Boot') == 2
    lay = PL.layout(p)
    assert [(u.index, u.name, u.platform.id, u.ports_text) for u in lay.units] == \
        [(1, 'Jetson AGX Orin', PL.DEFAULT_ID, '1–8'), (2, 'Recorder 2', 'x86_ipc_gmsl2_2x4', '9–16')]
    assert p.ecu.ports == 8 and p.ecu.total_ports() == p.max_cameras() == 16
    assert [(r[0], r[1], r[2]) for r in rules.link_budget(p)] == \
        [('A', '1–4', ['C1', 'C2', 'C3', 'C4']), ('B', '5–8', []), ('2A', '9–12', ['C5', 'C6']), ('2B', '13–16', [])]
    assert p.ecu.deserializer(12) == 'Recorder 2 · deserializer A, link 4'
    assert p.ecu.deserializer(2) == 'Jetson AGX Orin · deserializer A, link 2'
    assert port_issues(p) == []
    assert PL.limit_text(p) == 'Up to 16 cameras: the 2 compute units have 16 GMSL2 ports.'
    # a lidar names its unit at the start of its port text
    s = p.variant.sensors[0]
    for text, unit in (('', 1), ('eth0', 1), ('2:eth0', 2), ('U2/eth1', 2), ('unit 2: eth0', 2),
                       ('Recorder 2: port 3', 2), ('9:eth0', 1), ('recorder 2', 1)):
        s.port = text
        assert PL.sensor_unit(lay, s).index == unit, text
    # a bigger first unit: every camera stays on its physical port
    p.variant.cameras[5].port = 16
    assert PL.set_platform(p, 'drive_agx_orin_devkit') == []
    assert [c.port for c in p.variant.cameras] == [1, 2, 3, 4, 17, 24]
    # a smaller second unit: the camera on its eighth port loses it
    assert PL.set_platform(p, 'x86_ipc_gmsl2_1x4', unit=2) == ['C6']
    assert [c.port for c in p.variant.cameras] == [1, 2, 3, 4, 17, 0]
    # the over-the-ports issue names the units
    p.variant.cameras += [Camera(uid=f'x{i}', tag=f'X{i}', port=0) for i in range(15)]
    assert ('critical', '21 cameras exceed the 20 GMSL2 ports of the 2 compute units (DRIVE AGX Orin, Recorder 2).',
            'Rig') in port_issues(p)
    del p.variant.cameras[6:]
    # removing the second unit unassigns its cameras
    with pytest.raises(IndexError):
        PL.remove_unit(p, 1)
    assert PL.remove_unit(p, 2) == ['C5'] and p.ecu.units == [] and p.ecu.total_ports() == 16
    with pytest.raises(KeyError):
        PL.add_unit(p, 'no_such_platform')
    with pytest.raises(KeyError):
        PL.set_platform(p, 'no_such_platform')
    with pytest.raises(IndexError):
        PL.set_platform(p, PL.DEFAULT_ID, unit=3)


def test_a_port_no_unit_has_and_the_ceiling():
    p = bare(2, ports=[3, 11])
    got = port_issues(p)
    assert got == [('serious', 'C2: GMSL port 11 does not exist: the Jetson AGX Orin has ports 1 to 8.', 'C2')]
    assert PL.run(p).totals['off_platform'] == ['C2']
    for _ in range(4):
        PL.add_unit(p, 'drive_agx_orin_devkit')
    assert p.ecu.total_ports() == 72 and p.max_cameras() == PL.HARD_MAX_CAMERAS == P.HARD_MAX_CAMERAS == 32
    assert PL.limit_text(p) == 'Up to 32 cameras per variant.'
    p.variant.cameras = [Camera(uid=f'c{i}', tag=f'C{i}', port=i + 1) for i in range(33)]
    assert ('critical', '33 cameras: a variant holds up to 32.', 'Rig') in \
        [(i.severity, i.message, i.objects) for i in rules.collect_issues(p, None, None)]
    for _ in range(PL.MAX_UNITS - 5):
        PL.add_unit(p)
    with pytest.raises(ValueError, match='up to 8 compute units'):
        PL.add_unit(p)


def test_a_project_platform_and_what_is_wrong_with_one():
    p = bare(2)
    spec = {'name': 'Bench recorder', 'deserializers': [{'count': 3, 'ports': 2, 'link': 'GMSL3', 'link_gbps': 12,
                                                         'csi_lanes': 2, 'csi_gbps_per_lane': 2.5}],
            'ethernet': [{'count': 4, 'gbps': 1}], 'power_w': {'idle': 20, 'typical': 60, 'max': 120},
            'storage': {'nvme_slots': 4, 'write_mb_s': 2000, 'interface': 'U.2'},
            'basis': {'link_gbps': 'datasheet: the carrier\'s manual, p. 3'}}
    pid = PL.define_platform(p, spec)
    assert pid == 'bench_recorder' and p.ecu.platforms[pid]['name'] == 'Bench recorder'
    plat = PL.find(p, pid)
    assert plat.camera_ports == 6 and plat.write_mb_s == 8000 and not plat.builtin and plat in PL.available(p)
    by = {f['field']: f for f in PL.figures(plat)}
    assert (by['link_gbps']['basis'], by['link_gbps']['source']) == ('datasheet', 'the carrier\'s manual, p. 3')
    assert by['ports']['basis'] == 'project'             # the user's own figure, not Vantage's assumption
    PL.set_platform(p, pid)
    assert p.ecu.name == 'Bench recorder' and [r[:2] + (r[4],) for r in rules.link_budget(p)] == \
        [('A', '1–2', 5.0), ('B', '3–4', 5.0), ('C', '5–6', 5.0)]
    # a library id defined in the project replaces the library's platform there, and only there
    PL.define_platform(p, dict(spec, name='Mine'), PL.DEFAULT_ID)
    assert PL.find(p, '').name == 'Mine' and PL.find(bare(), '').name == PL.default().name
    for bad, word in (({'deserializers': []}, 'name'), ({'name': 'x', 'deserializers': 'two'}, 'list'),
                      ({'name': 'x', 'deserializers': [{'ports': 0}]}, r'deserializers\[0\].ports'),
                      ({'name': 'x', 'deserializers': [{'link_gbps': 'fast'}]}, r'deserializers\[0\].link_gbps'),
                      ({'name': 'x', 'deserializers': [{'count': 16, 'ports': 16}]}, 'up to 64'), ('x', 'object')):
        with pytest.raises(ValueError, match=word):
            PL.define_platform(p, bad)


def test_record_figures_override_only_their_own_platform():
    p = bare(4)
    PL.set_platform(p, 'drive_agx_orin_devkit')
    assert PL.layout(p).units[0].overrides == []
    # edited afterwards (the Compute inspector, a project hardware item): the edit wins and the study says so
    p.ecu.link_gbps, p.ecu.ports = 3.0, 6
    u = PL.layout(p).units[0]
    assert u.overrides == [('ports', 6, 16), ('link_gbps', 3.0, 6.0)]
    assert [(b.name, b.ports_text, b.link_gbps) for b in u.boards] == [('A', '1–4', 3.0), ('B', '5–6', 3.0)]
    notes = [f['message'] for f in PL.run(p).findings if f['kind'] == 'override']
    assert len(notes) == 2 and 'the compute record says 6 camera ports' in notes[0] and \
        'as deserializers of four ports' in notes[0] and '3 Gbit/s link rate' in notes[1]
    # `platform` set on its own (a hand-edited file, edit_project): the record's figures are another platform's,
    # so the named platform's apply, and the record takes them when it is read again
    q = bare(4)
    q.ecu.platform = 'drive_agx_orin_devkit'
    assert q.ecu.ports == 8 and q.ecu.total_ports() == 16 and PL.layout(q).units[0].overrides == []
    e = P.ECU.from_dict(q.ecu.to_dict())
    assert (e.ports, e.platform_synced, e.name) == (16, 'drive_agx_orin_devkit', 'Jetson AGX Orin')
    assert P.ECU.from_dict({'platform': 'drive_agx_orin_devkit'}).name == 'DRIVE AGX Orin'
    # a platform nobody defines: the default is assumed and the study reports it
    q.ecu.platform = 'gone'
    res = PL.run(q)
    assert q.ecu.total_ports() == 8 and res.units[0]['unknown_platform'] == 'gone'
    assert [i.severity for i in PL.issues(q)] == ['serious'] and '"gone"' in PL.issues(q)[0].message
    e = P.ECU.from_dict(q.ecu.to_dict())                 # left as it is for the user to fix
    assert (e.platform, e.platform_synced, e.ports) == ('gone', '', 8)


# =========================================================================== power and recording read the platform
def test_power_and_recording_read_the_platform_until_a_figure_is_typed():
    p = bare(4)
    assert power.settings_of(p).compute_w == 60.0 and recording.settings_of(p).write_mb_s == 1500.0
    PL.set_platform(p, 'x86_ipc_gmsl2_2x4')
    assert power.settings_of(p).compute_w == 300.0 and recording.settings_of(p).write_mb_s == 3000.0
    res = power.run(p)
    row = next(r for r in res.rows if r['key'] == 'compute')
    assert (row['steady_w'], row['peak_w'], row['model']) == (300.0, 360.0, 'Industrial PC')
    assert recording.budget(p).totals['write_mb_s'] == 3000.0
    # a typed figure is the user's and stays through a platform change; one that is the platform's own follows it
    p.analysis.power = power.settings_of(p).to_dict()            # as the Power page stores after any edit
    p.analysis.recording = dict(recording.settings_of(p).to_dict(), write_mb_s=2200.0)
    PL.set_platform(p, 'drive_agx_orin_devkit')
    assert 'compute_w' not in p.analysis.power and power.settings_of(p).compute_w == 100.0
    assert recording.settings_of(p).write_mb_s == 2200.0
    p.analysis.power = {'compute_w': 85.0}
    PL.set_platform(p, PL.DEFAULT_ID)
    assert power.settings_of(p).compute_w == 85.0
    # a second unit is a load of its own at its platform's figure, in the enclosure with the first
    q = bare(2)
    before = power.run(q)
    PL.add_unit(q, 'x86_ipc_gmsl2_1x4', name='Recorder 2')
    after = power.run(q)
    extra = [r for r in after.rows if r['key'] == 'compute:2']
    assert len(extra) == 1 and (extra[0]['tag'], extra[0]['kind'], extra[0]['source'], extra[0]['steady_w'],
                                extra[0]['circuit'], extra[0]['enclosure']) == \
        ('Recorder 2', 'compute', 'platform', 300.0, 'compute', True)
    assert after.totals['steady_w'] == pytest.approx(before.totals['steady_w'] + 300.0)
    assert [r['key'] for r in after.rows if r['kind'] in ('compute', 'recorder')] == ['compute', 'compute:2',
                                                                                      'recorder']
    assert recording.settings_of(q).write_mb_s == 1500.0 + 3000.0
    json.dumps(power.to_doc(after, q), allow_nan=False)
    # a platform that states no power or storage leaves the budgets' own defaults
    pid = PL.define_platform(q, {'name': 'Bare', 'deserializers': [{'ports': 4}]})
    r = bare(1)
    r.ecu.platforms = q.ecu.platforms
    PL.set_platform(r, pid)
    assert power.settings_of(r).compute_w == 60.0 and recording.settings_of(r).write_mb_s == 1500.0


def test_the_design_agent_bound_comes_from_the_platform():
    from vantage.core import rig_designer as RD
    p = bare(4)
    assert RD.max_cameras(p) == RD.MAX_CAMERAS == 8
    PL.set_platform(p, 'x86_ipc_gmsl2_1x4')
    assert RD.max_cameras(p) == 4
    PL.set_platform(p, 'drive_agx_orin_devkit')
    assert RD.max_cameras(p) == 16
    assert RD.max_cameras(types.SimpleNamespace()) == 8            # a stand-in without a platform


def test_adding_cameras_follows_the_platform():
    from vantage.mcp import edits as E
    p = bare(8)
    with pytest.raises(E.EditError, match='already has 8 cameras'):
        E.apply(p, [{'op': 'add', 'target': 'camera', 'props': {'x': 1.0, 'y': 0.0, 'z': 1.0}}])
    PL.set_platform(p, 'drive_agx_orin_devkit')
    E.apply(p, [{'op': 'add', 'target': 'camera', 'props': {'x': 1.0, 'y': 0.0, 'z': 1.0}}])
    assert len(p.variant.cameras) == 9 and p.variant.cameras[-1].port == 9
    E.apply(p, [{'op': 'set', 'target': 'camera', 'id': p.variant.cameras[-1].tag, 'props': {'port': 16}}])
    with pytest.raises(E.EditError, match='port 17'):
        E.apply(p, [{'op': 'set', 'target': 'camera', 'id': p.variant.cameras[-1].tag, 'props': {'port': 17}}])


# =========================================================================== the project format
def test_format_version_migration_and_newer_files(tmp_path):
    assert P.FORMAT_VERSION == 2 and set(P.MIGRATIONS) == set(range(1, P.FORMAT_VERSION))
    p = bare(3, sensors=('ouster_os1_128',))
    doc = json.loads(json.dumps(p.to_json()))
    assert doc['version'] == 2 and doc['ecu']['platform'] == '' and doc['ecu']['units'] == []
    # a format 1 file: the same document without the compute keys, with and without its version
    v1 = copy.deepcopy(doc)
    for k in ('platform', 'platform_synced', 'platforms', 'units'):
        v1['ecu'].pop(k)
    for ver in (1, None, 'x', True):
        d = dict(v1)
        d.pop('version')
        if ver is not None:
            d['version'] = ver
        keep = copy.deepcopy(d)
        m = P.migrate(d)
        assert d == keep                                 # the given document is not changed
        assert m['version'] == 2 and m['ecu'] == doc['ecu']
        q = Project.from_data(d)
        assert q.ecu.to_dict() == p.ecu.to_dict() and q.max_cameras() == 8
        assert [c.to_dict() for c in q.variant.cameras] == [c.to_dict() for c in p.variant.cameras]
    assert P.migrate(doc) is doc                         # the current format passes through
    assert P.format_version({'version': '2'}) == 2 and P.format_version({'version': 2.0}) == 2
    # a newer format is refused with what to do, from the file and from the folder alike
    for ver in (3, 3.0, '7'):
        with pytest.raises(ValueError, match='written by a newer Vantage .*update Vantage to open it'):
            Project.from_data(dict(doc, version=ver))
    path = str(tmp_path / 'p.vantage')
    p.save(path)
    import zipfile
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read('project.json'))
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('project.json', json.dumps(dict(data, version=9)))
    with pytest.raises(ValueError, match='project format 9; this version reads up to format 2'):
        Project.load(path)
    # units and a project platform survive the file and the folder
    PL.define_platform(p, {'name': 'Mine', 'deserializers': [{'count': 2, 'ports': 2}]})
    PL.set_platform(p, 'drive_agx_orin_devkit')
    PL.add_unit(p, 'mine', name='Second', location='Boot', pos=(0.2, 0.0, 0.4))
    p.variant.cameras[2].port = 18
    for dest in ('q.vantage', 'q.vantage.d'):
        path = str(tmp_path / dest)
        p.save(path)
        q = Project.load(path)
        assert q.ecu.to_dict() == p.ecu.to_dict() and q.ecu.total_ports() == 20
        assert q.ecu.deserializer(18) == 'Second · deserializer A, link 2'
        assert [c.port for c in q.variant.cameras] == [1, 2, 18]
    # undo's section and the worker's snapshot carry them too
    q = Project()
    q.restore('ecu', p.section('ecu'))
    assert q.ecu.to_dict() == p.ecu.to_dict() == p.snapshot().ecu.to_dict()
    # a damaged compute record is read tolerantly
    e = P.ECU.from_dict({'platform': 7, 'platforms': ['x'], 'units': [{'name': 'ok'}, 'junk', 3], 'nope': 1})
    assert (e.platform, e.platforms, e.units) == ('', {}, [{'name': 'ok'}]) and e.total_ports() == 16


def test_cameras_and_sensors_coerce_numbers_and_name_a_bad_field():
    c = Camera.from_dict({'tag': 'F', 'x': '1.25', 'y': 2, 'port': '3', 'slot': 2.0, 'cable_m': ' 15 ', 'new': 1})
    assert (c.x, c.y, c.port, c.slot, c.cable_m) == (1.25, 2.0, 3, 2, 15.0)
    assert all(type(getattr(c, k)) is float for k in ('x', 'y', 'z', 'yaw', 'pitch', 'roll', 'cable_m',
                                                      'standoff_mm', 'route_extra_m'))
    assert type(c.port) is int and type(c.slot) is int
    assert Camera.from_dict(c.to_dict()) == c
    import numpy as np
    n = Camera.from_dict({'x': np.float32(1.5), 'port': np.int64(3), 'slot': np.uint8(2)})     # numpy scalars: plain
    assert (type(n.x), n.x, type(n.port), n.port, type(n.slot)) == (float, 1.5, int, 3, int)
    for field, bad, word in (('x', 'abc', 'x must be a number'), ('z', None, 'z must be a number'),
                             ('yaw', [1], 'yaw must be a number'), ('pitch', True, 'pitch must be a number'),
                             ('roll', float('nan'), 'roll must be a finite number'),
                             ('cable_m', 'inf', 'cable_m must be a finite number'),
                             ('port', 1.5, 'port must be a whole number'), ('slot', 'two', 'slot must be a number')):
        with pytest.raises(ValueError, match=f"Camera 'F': {word}"):
            Camera.from_dict({'tag': 'F', field: bad})
    s = Sensor.from_dict({'tag': 'L1', 'x': '2.5', 'yaw': 90, 'phase_deg': 370, 'pitch': float('nan'), 'z': 'inf'})
    assert (s.x, s.yaw, s.phase_deg, s.pitch, s.z) == (2.5, 90.0, 10.0, 0.0, Sensor().z)    # not finite: the default
    for field, bad in (('x', 'abc'), ('yaw', None), ('phase_deg', {'a': 1}), ('z', False)):
        with pytest.raises(ValueError, match=f"Sensor 'L1': {field} must be a number"):
            Sensor.from_dict({'tag': 'L1', field: bad})
    # the error reaches whoever opens the file, with the camera and the field
    doc = json.loads(json.dumps(bare(2).to_json()))
    doc['variants'][0]['cameras'][1]['x'] = 'left'
    with pytest.raises(ValueError, match="Camera 'C2': x must be a number, not 'left'"):
        Project.from_data(doc)
    # a lidar's phase stays inside [0, 360) and reads back the same (-1e-20 % 360 rounds to 360.0)
    for ph in (-1e-20, 360.0, -0.0, 719.999999, -360.0, 359.99999999999994, 1e300):
        s1 = Sensor.from_dict({'phase_deg': ph})
        assert 0.0 <= s1.phase_deg < 360.0, ph
        assert Sensor.from_dict(json.loads(json.dumps(s1.to_dict()))).phase_deg == s1.phase_deg, ph


def test_a_project_of_the_wrong_shape_is_refused_with_the_field(tmp_path):
    import zipfile
    good = json.loads(json.dumps(bare(2, sensors=('ouster_os1_128',)).to_json()))
    Project.from_data(good)
    for data in ([], None, 'vantage', 3, [{'format': 'vantage'}]):
        with pytest.raises(ValueError, match='Not a Vantage project'):
            Project.from_data(data)
        path = str(tmp_path / 'shape.vantage')
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('project.json', json.dumps(data))
        with pytest.raises(ValueError, match='Not a Vantage project'):
            Project.load(path)
    def at(doc, path, value):
        *head, last = path
        for k in head:
            doc = doc[k]
        doc[last] = value
    for path, value, says in (
            (('variants',), 'x', 'variants must be a list, not text'),
            (('variants',), None, 'variants must be a list, not null'),
            (('variants', 0), 5, r'variants\[0\] must be an object, not a number'),
            (('variants', 0, 'cameras'), {}, r'variants\[0\].cameras must be a list, not an object'),
            (('variants', 0, 'cameras', 1), 'F', r'variants\[0\].cameras\[1\] must be an object, not text'),
            (('variants', 0, 'sensors'), 'L', r'variants\[0\].sensors must be a list'),
            (('variants', 0, 'sensors', 0), None, r'variants\[0\].sensors\[0\] must be an object, not null'),
            (('variants', 0, 'seams'), [], r'variants\[0\].seams must be an object'),
            (('roi',), None, 'roi must be an object, not null'), (('roi',), [], 'roi must be an object, not a list'),
            (('analysis',), 'x', 'analysis must be an object'), (('ecu',), [1], 'ecu must be an object'),
            (('vehicle',), None, 'vehicle must be an object'), (('vehicle', 'landmarks'), [], 'vehicle.landmarks'),
            (('photos',), 7, 'photos must be an object'),
            (('target_settings',), True, 'target_settings must be an object, not true/false'),
            (('targets',), {}, 'targets must be a list'), (('targets',), [3], r'targets\[0\] must be an object'),
            (('obstacles',), 'x', 'obstacles must be a list'), (('rig',), [None], r'rig\[0\] must be an object'),
            (('modules',), [], 'modules must be an object'),
            (('lenses', 'h05r2'), 'x', 'lenses.h05r2 must be an object'),
            (('sensor_models',), 'x', 'sensor_models must be an object'), (('log',), {}, 'log must be a list')):
        doc = copy.deepcopy(good)
        at(doc, path, value)
        with pytest.raises(ValueError, match=f'project.json: {says}'):
            Project.from_data(doc)
        with zipfile.ZipFile(path_ := str(tmp_path / 'field.vantage'), 'w') as z:
            z.writestr('project.json', json.dumps(doc))
        with pytest.raises(ValueError, match=f'project.json: {says}'):
            Project.load(path_)
    # deeper damage than the shape check looks at is still a ValueError, never an AttributeError
    for path, value in ((('vehicle', 'landmarks'), {'a': 1}), (('photos', 'frames'), [{}])):
        doc = copy.deepcopy(good)
        at(doc, path, value)
        with pytest.raises(ValueError, match='project.json is damaged: '):
            Project.from_data(doc)
    # … except where round 20 heals a hand-edited setting: a ROI polygon that is not a list of corners is the default
    # (none), and a design-log entry that is not a record is left out, so one bad line never refuses the whole project
    doc = copy.deepcopy(good)
    at(doc, ('roi', 'polygon'), 5)
    assert not Project.from_data(doc).roi.polygon
    doc = copy.deepcopy(good)
    at(doc, ('log',), [3])
    assert not (Project.from_data(doc).log or [])
    # null where the reader always took "none": still fine
    for k in ('modules', 'lenses', 'sensor_models', 'streams', 'fleet', 'hardware'):
        Project.from_data(dict(good, **{k: None}))


# =========================================================================== the study
def test_compute_and_links_on_the_sample(sample):
    sample.active_uid = next(v for v in sample.variants if v.sensors).uid
    res = PL.run(sample)
    rb = recording.budget(sample)
    assert len(res.units) == 1 and res.variant == sample.variant.name
    u = res.units[0]
    assert (u['name'], u['platform_id'], u['ports'], u['cameras'], u['free_ports']) == \
        ('Jetson AGX Orin', PL.DEFAULT_ID, 8, 6, 2)
    for b, row in zip(u['deserializers'], rules.link_budget(sample)):
        assert (b['name'], b['ports'], [c['tag'] for c in b['cameras']]) == row[:3]
        assert (b['used_gbps'], b['csi_gbps'], b['worst_gbps'], b['link_gbps']) == row[3:]
        assert b['link_load'] == pytest.approx(CAM_GBPS / 6.0) and b['link_severity'] == 'good'
    a, b = u['deserializers']
    assert a['csi_load'] == pytest.approx(4 * CAM_GBPS / 10.0) and a['free'] == [] and b['free'] == [7, 8]
    # Ethernet: the lidar and the Ethernet radars share a switch into the 10 GbE port (the CAN radar is not on it)
    e = u['ethernet']
    kinds = {s.tag: recording.link_capacity_mbps(sample.sensor_model_for(s).interface) for s in sample.variant.sensors}
    assert e['shared'] and e['n_ports'] == 1 and e['fastest_mbps'] == 10000.0
    assert 'RD1' not in [s['tag'] for s in e['sensors']] and kinds['RD1'] == 1.0
    assert e['load_mbps'] == pytest.approx(sum(s['mbps'] for s in e['sensors']))
    assert e['load'] == pytest.approx(e['load_mbps'] / 10000.0) and e['severity'] == 'good'
    # storage: one unit records everything, so its load is the recording budget's
    s = u['storage']
    assert s['mb_s'] == pytest.approx(rb.totals['mb_s']) and s['needed_mb_s'] == \
        pytest.approx(rb.totals['write_needed_mb_s'])
    assert s['write_mb_s'] == 1500.0 and s['load'] == pytest.approx(rb.totals['write_load'])
    assert res.totals['free_ports'] == 2 and res.totals['unassigned'] == [] and res.totals['max_cameras'] == 8
    # nothing new for the Issues list on a rig that fits (the sample's issues are unchanged)
    assert PL.issues(sample) == []
    # the outputs
    doc = json.loads(json.dumps(PL.to_doc(res, sample), allow_nan=False))
    assert doc['schema'] == PL.SCHEMA and doc['totals']['camera_ports'] == 8
    figs = doc['platforms'][PL.DEFAULT_ID]['figures']
    assert {f['basis'] for f in figs} == {'datasheet', 'assumed'}
    assert doc['units'][0]['deserializers'][0]['csi2_load_pct'] == pytest.approx(62.29, abs=0.01)
    sm = PL.summary(res)
    json.dumps(sm, allow_nan=False)
    assert sm['units'][0]['deserializers'][1]['free_ports'] == [7, 8]
    # the one recorder's disks need 96 % of 1500 MB/s with the recording budget's 1.3× headroom: they keep up, as the
    # Recording budget says (round 20: the links' 80 % margin no longer goes on top of the headroom)
    assert sm['findings'] == []
    disk = next(f for f in res.findings if f['kind'] == 'storage_total')
    assert disk['severity'] == 'good' and 'keep up' in disk['message'] and '96 %' in disk['message']
    rec = next(f for f in rb.findings if f['kind'] == 'write')
    assert rec['severity'] == disk['severity'] == 'good'
    rows = PL.to_csv(res).splitlines()
    assert rows[0].split(',') == list(PL.CSV_COLUMNS) and len(rows) == 1 + 2 * 2 + 2
    assert [n for n, _b in PL.files(res, sample)] == list(PL.FILE_NAMES) == PL.export_names(sample)
    assert 'deserializer A · ports 1–4: F R ML MR' in PL.text(res)
    assert PL.export_preview(PL.files(res, sample)).startswith('Jetson AGX Orin (Jetson AGX Orin, 2 × 4-port GMSL2)')
    assert PL.cache_key(sample) == PL.cache_key(sample)
    k0 = PL.cache_key(sample)
    q = sample.snapshot()
    PL.set_platform(q, 'drive_agx_orin_devkit')
    assert PL.cache_key(q) != k0
    assert PL.ComputeLinksSettings.from_dict(PL.settings_of(sample).to_dict()) == PL.settings_of(sample)
    assert PL.ComputeLinksSettings.from_dict({'warn': 7}).warn == 1.0 and \
        PL.ComputeLinksSettings.from_dict({'warn': 'x'}).warn == 0.8


def test_study_findings_per_unit():
    # two units: each records what is connected to it, and each one's disks are judged
    p = bare(6, ports=[1, 2, 3, 4, 9, 10], sensors=('ouster_os1_128',))
    PL.add_unit(p, 'x86_ipc_gmsl2_2x4', name='Recorder 2')
    p.variant.sensors[0].port = '2:eth0'
    res = PL.run(p)
    rb = recording.budget(p)
    u1, u2 = res.units
    assert u1['cameras'] == 4 and u2['cameras'] == 2 and u2['ethernet']['sensors'][0]['tag'] == 'S1'
    assert not u2['ethernet']['shared'] and not u1['ethernet']['sensors']
    assert u1['storage']['write_mb_s'] == 1500.0 and u2['storage']['write_mb_s'] == 3000.0
    assert u1['storage']['mb_s'] + u2['storage']['mb_s'] == pytest.approx(rb.totals['mb_s'])
    assert [f['kind'] for f in res.findings if f['kind'].startswith('storage')] == ['storage', 'storage']
    assert PL.issues(p) == []
    # eight cameras on the small first unit: its one drive cannot write them, the pair as a whole could
    q = bare(8, sensors=('ouster_os1_128',))
    PL.add_unit(q, 'x86_ipc_gmsl2_2x4', name='Recorder 2')
    assert recording.budget(q).totals['write_load'] < 1.0
    iss = PL.issues(q)
    assert [i.severity for i in iss] == ['critical'] and iss[0].message.startswith(
        'Jetson AGX Orin: the disks cannot write what is connected here')
    assert iss[0] in [i for i in rules.collect_issues(q, None, None) if i.message == iss[0].message]
    # a typed write rate is shared between the units in proportion to their own
    q.analysis.recording = {'write_mb_s': 9000.0}
    assert [u['storage']['write_mb_s'] for u in PL.run(q).units] == [3000.0, 6000.0]
    # Ethernet: a lidar on a platform whose only port is too slow, and on one with no port at all
    r = bare(1, sensors=('ouster_os1_128',))
    PL.define_platform(r, {'name': 'Slow box', 'deserializers': [{'ports': 4}],
                           'ethernet': [{'count': 1, 'gbps': 0.1}]})
    PL.set_platform(r, 'slow_box')
    e = PL.run(r).units[0]['ethernet']
    assert e['load'] > 1.0 and e['severity'] == 'serious' and not e['shared']
    assert [(i.severity, i.objects) for i in PL.issues(r)] == [('serious', 'S1')]
    assert 'more than the Slow box takes (each lidar and radar on a port of its own' in PL.issues(r)[0].message
    PL.define_platform(r, {'name': 'Slow box', 'deserializers': [{'ports': 4}]}, 'slow_box')
    assert 'states no Ethernet port' in PL.issues(r)[0].message
    # more sensors than ports: their sum against the fastest port
    t = bare(0, sensors=('ouster_os1_128', 'ouster_os1_128', 'ouster_os1_128'))
    PL.define_platform(t, {'name': 'Two ports', 'deserializers': [], 'ethernet': [{'count': 1, 'gbps': 0.1},
                                                                                {'count': 1, 'gbps': 1}]})
    PL.set_platform(t, 'two_ports')
    e = PL.run(t).units[0]['ethernet']
    assert e['shared'] and e['load'] == pytest.approx(e['load_mbps'] / 1000.0)
    assert t.ecu.total_ports() == 0 and t.max_cameras() == 1
    # the study's own port findings mirror the rules'
    w = bare(3, ports=[1, 1, 0])
    kinds = [f['kind'] for f in PL.run(w).findings]
    assert 'port_conflict' in kinds and 'unassigned' in kinds
    assert PL.issues(w) == []                            # (rules.collect_issues raises those)


def test_trying_platforms_leaves_the_project():
    p = bare(8)
    before = json.dumps(p.to_json()['ecu'], sort_keys=True)
    q = PL.with_platforms(p, ['drive_agx_orin_devkit', 'x86_ipc_gmsl2_1x4'])
    assert q.ecu.total_ports() == 20 and len(PL.layout(q).units) == 2
    assert json.dumps(p.to_json()['ecu'], sort_keys=True) == before and p.ecu.total_ports() == 8
    with pytest.raises(KeyError, match="no compute platform 'nope'"):
        PL.with_platforms(p, ['nope'])


def test_validation_checks_and_the_hand_computed_case():
    from vantage import validation as V
    from vantage.validation import suite as SU
    # the integers of the module's notes, worked again here
    assert 1920 * 1536 == 2_949_120 and 2_949_120 * 30 * 16 * 11 // 10 == 1_557_135_360
    assert 3840 * 2160 * 30 * 12 * 11 // 10 == 3_284_582_400 and 3840 * 2160 * 60 * 12 * 11 // 10 == 6_569_164_800
    assert dict(PL._HAND)[(1920, 1536, 30, 16, 1.10)] == 1_557_135_360
    assert CAM_GBPS == pytest.approx(1.55713536) and 4 * CAM_GBPS / 10.0 == pytest.approx(0.622854144)
    assert 'compute' in V.MODEL_IDS and 'compute' in {m[0] for m in SU.MODULE_MODELS}
    assert SU.MODULE_MODELS[0][0] == 'thermal'           # (the tuple's slice still starts at the first module model)
    r = V.run(settings=V.ValidationSettings(models=('compute',), quick=True))
    assert [c.id for c in r.checks] == ['compute.link_arithmetic', 'compute.gmsl2_link_limit'] and r.ok
    assert all(math.isfinite(c.error) and c.error <= c.tolerance for c in r.checks)
    assert r.checks[1].detail['flagged over the 6 Gbit/s link'] == '60 fps only'
    assert set(PL.REFERENCES) <= set(V.REFERENCES)


# =========================================================================== wiring
@pytest.mark.slow
def test_registry_batch_export_and_tools(tmp_path, sample):
    from vantage import batch, batch18
    from vantage.assistant import tools as T
    from vantage.core import exporters as X
    from vantage.core import studies as ST
    from vantage.mcp import batchrun
    from vantage.mcp import service as SV
    s = ST.get('compute_links')
    assert s is ST.get('compute') is ST.for_module('platforms') and s.missing() == () and s.page == 'compute_links'
    assert (s.label, s.slot, s.tool) == ('Compute and links', 'compute_links', 'get_compute_links')
    assert s.settings(sample) == PL.settings_of(sample) and s.export is PL.export
    assert ST.problems().get('', ()) == () and 'compute_links' not in ST.problems()
    assert ST.get('power').settings_of is power.settings_of and ST.get('recording').settings_of is recording.settings_of
    # the batch options, allowed over MCP
    assert 'compute_links' in batch18.ROUND18_OPTIONS and batch18.goes_with()[('compute_platform',)] == \
        ('compute_links',)
    assert {'--compute-links', '--compute-platform'} <= set(batchrun.ALLOW) and batchrun.undecided() == []
    sample.active_uid = next(v for v in sample.variants if v.sensors).uid
    path = str(tmp_path / 'p.vantage')
    sample.save(path)
    out = str(tmp_path / 'links.json')
    assert batch.run(batch.parser().parse_args([path, '--variant', sample.variant.name, '--compute-links', out])) == 0
    doc = json.load(open(out, encoding='utf-8'))
    assert doc['schema'] == PL.SCHEMA and doc['units'][0]['cameras'] == 6 and doc['variant'] == sample.variant.name
    folder = str(tmp_path / 'links')
    code = batch.run(batch.parser().parse_args([path, '--variant', sample.variant.name, '--compute-links', folder,
                                                '--compute-platform', 'x86_ipc_gmsl2_1x4']))
    assert code == 3 and sorted(os.listdir(folder)) == sorted(PL.FILE_NAMES)      # six cameras, four ports
    tried = json.load(open(os.path.join(folder, 'compute_links.json'), encoding='utf-8'))
    assert tried['totals']['camera_ports'] == 4 and tried['totals']['cameras_without_a_port'] == ['QL', 'QR']
    assert batch.run(batch.parser().parse_args([path, '--compute-links', '-', '--compute-platform', 'nope'])) == 2
    assert Project.load(path).ecu.platform == ''         # trying a platform does not change the project
    # the export format
    fmt = X.format_by_id('compute_links')
    assert fmt.group == 'Documents' and fmt.multi
    # the assistant's and Claude's tool
    t = T.BY_NAME['get_compute_links']
    assert t.name in SV.BY_NAME and SV.BY_NAME[t.name].read_only and SV.HINTS['get_compute_links'] == 'R'
    tc = T.ToolContext(sample.snapshot(), None, None)
    got = t.fn(tc)
    assert got['camera_ports'] == 8 and got['units'][0]['cameras'] == 6 and 'library' not in got
    got = t.fn(tc, platform='drive_agx_orin_devkit, x86_ipc_gmsl2_2x4', library=True)
    assert got['camera_ports'] == 24 and got['tried'] == ['drive_agx_orin_devkit', 'x86_ipc_gmsl2_2x4']
    assert {p['id'] for p in got['library']} >= set(PL.library())
    assert t.fn(tc, platform='nope')['error'].startswith("no compute platform 'nope'")
    assert t.fn(tc, variant='no such variant').get('error')
    json.dumps(got, allow_nan=False)


def test_the_docs_name_the_platforms_and_the_options():
    text = open(os.path.join(ROOT, 'docs', 'compute-platforms.md'), encoding='utf-8').read()
    for p in PL.library().values():
        assert f'`{p.id}`' in text and p.name in text, p.id
    for word in ('datasheet', 'assumed', 'platform_synced', 'define_platform', '--compute-links', 'get_compute_links',
                 '1 557 135 360'):
        assert word in text, word
    cli = open(os.path.join(ROOT, 'docs', 'command-line.md'), encoding='utf-8').read()
    assert '--compute-links' in cli and '--compute-platform' in cli
    fmt = open(os.path.join(ROOT, 'docs', 'project-format.md'), encoding='utf-8').read()
    for word in ('`platform`', '`platforms`', '`units`', '`platform_synced`', '`compute_links`', 'migrate',
                 'written by a newer Vantage'):
        assert word in fmt, word
    schema = json.load(open(os.path.join(ROOT, 'docs', 'project.schema.json'), encoding='utf-8'))
    ecu = schema['$defs']['ecu']['properties']
    assert set(ecu) == set(P.ECU().to_dict()) and 'compute_links' in schema['$defs']['analysis']['properties']
    assert '2' in schema['title'] and schema['properties']['version']['minimum'] == 1
