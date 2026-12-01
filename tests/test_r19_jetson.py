"""Round 19, feature 7: the Jetson check (core/jetson_check.py, ui/workspaces/jetson_ws.py).

The script Vantage writes for the Jetson is checked for syntax and for being read-only, then run here against a fake
root (VANTAGE_JC_ROOT) with stand-in commands, built from the owner's survey: kernel 6.8.12-1029-tegra running, e-con's
modules only under 6.8.12-1021-tegra, the camera overlay only in the non-default JetsonIO boot entry, no isx031 node,
no /dev/video*, and the previous boot's kernel log with four wide cameras on bus 9 and two narrow ones on bus 10."""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import types

import pytest

from vantage.core import jetson_check as JC
from vantage.core.project import Camera, Project, Variant

RUNNING = '6.8.12-1029-tegra'
BUILT = '6.8.12-1021-tegra'
OVERLAY = '/boot/tegra234-p3737-camera-overlay_ecam_isx031.dtbo'
FDT = '/boot/dtb/kernel_tegra234-p3737-0000+p3701-0005-nv-isx031.dtb'
SECRET = 'PARTUUID=feedface-0001'               # the kernel command line: must never reach the report

EXTLINUX = f"""TIMEOUT 30
DEFAULT primary

MENU TITLE L4T boot options

LABEL primary
      MENU LABEL primary kernel
      LINUX /boot/Image
      INITRD /boot/initrd
      APPEND ${{cbootargs}} root={SECRET} rw rootwait

LABEL JetsonIO
\tMENU LABEL Custom Header Config: <CSI Camera e-con ISX031>
\tLINUX /boot/Image
\tFDT {FDT}
\tINITRD /boot/initrd
\tAPPEND ${{cbootargs}} root={SECRET} rw rootwait
\tOVERLAYS {OVERLAY}
"""
WIDE = ('9-0043', '9-0044', '9-0045', '9-0046')
NARROW = ('10-0044', '10-0046')


def _cam_lines(client, wide):
    code, ver = ('FQ', '3.1.2.1') if wide else ('FS', '3.1.1.3')
    return [f'[    8.2] tegra-ubuntu kernel: isx031 {client}: ISP BOOTDATA VERSION: {ver}',
            f'[    8.2] tegra-ubuntu kernel: isx031 {client}: Generated serial number: D1-eECC{code}-DUMMY',
            f'[    8.2] tegra-ubuntu kernel: isx031 {client}: Current Firmware Version: '
            f'ISX031GMSLXXX01110cfe1da1XXXXXXX']


PREVIOUS = '\n'.join([f'[    0.0] tegra-ubuntu kernel: Linux version {BUILT} (builder@ci) #1 SMP PREEMPT',
                      '[    8.1] tegra-ubuntu kernel: max96712 9-0029: deserializer found'] +
                     [ln for c in WIDE for ln in _cam_lines(c, True)] +
                     [ln for c in NARROW for ln in _cam_lines(c, False)]) + '\n'
CURRENT = f'[    0.0] tegra-ubuntu kernel: Linux version {RUNNING} (builder@ci) #1 SMP PREEMPT\n'
LENS_CSV = 'lens_id,firmware\nFQ,ISX031_STURDeCAM31_3.1.2.1.bin\nFS,ISX031_STURDeCAM31_3.1.1.3.bin\n'
DPKG = (f'linux-image-{BUILT} 6.8.12-1021.21 ii \nlinux-image-{RUNNING} 6.8.12-1029.29 ii \n'
        'nvidia-l4t-kernel 39.2.0-20260101 ii \n')


def _write(path, data, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb' if isinstance(data, bytes) else 'w') as fh:
        fh.write(data)
    if mode:
        os.chmod(path, mode)


def fake_root(base, working=False):
    """A Jetson's files as the survey found them (working=True: as they should be once fixed)."""
    r = os.path.join(base, 'root')
    kver = RUNNING if working else BUILT
    for name in ('drivers/media/i2c/isx031_camera.ko', 'drivers/pwm/mcu_pwm.ko'):
        _write(f'{r}/usr/lib/modules/{kver}/updates/{name}',
               b'\x7fELF\x00vermagic=' + kver.encode() + b' SMP preempt mod_unload aarch64\x00')
    _write(f'{r}/usr/lib/modules/{RUNNING}/kernel/fs/ext4.ko', b'\x7fELF')
    _write(f'{r}/usr/lib/modules/{BUILT}/kernel/fs/ext4.ko', b'\x7fELF')
    mods = 'nvgpu 2985984 23 - Live 0x0000000000000000\n'
    if working:
        mods += 'isx031_camera 45056 0 - Live 0x0000000000000000\nmcu_pwm 16384 1 - Live 0x0000000000000000\n'
    _write(f'{r}/proc/modules', mods)
    _write(f'{r}/boot/extlinux/extlinux.conf', EXTLINUX.replace('DEFAULT primary', 'DEFAULT JetsonIO')
           if working else EXTLINUX)
    _write(f'{r}{OVERLAY}', b'\xd0\x0d\xfe\xed')
    _write(f'{r}{FDT}', b'\xd0\x0d\xfe\xed')
    _write(f'{r}/proc/device-tree/model', b'NVIDIA Jetson AGX Orin Developer Kit\x00')
    os.makedirs(f'{r}/proc/device-tree/bus@0/i2c@3180000', exist_ok=True)
    if working:
        _write(f'{r}/proc/device-tree/bus@0/cam_mux/isx031_a@43/status', b'okay\x00')
    os.makedirs(f'{r}/dev', exist_ok=True)
    if working:                                      # (a plain file stands for the device; ls -l shows "-")
        _write(f'{r}/dev/video0', '')
    _write(f'{r}/usr/lib/firmware/ISX031_STURDeCAM31_3.1.2.1.bin', b'\x00' * 64)
    _write(f'{r}/usr/lib/firmware/ISX031_STURDeCAM31_3.1.1.3.bin', b'\x00' * 64)
    _write(f'{r}/usr/lib/firmware/lens_id_configuration.csv', LENS_CSV)
    _write(f'{r}/etc/nv_tegra_release', '# R39 (release), REVISION: 2.0, GCID: 0, BOARD: generic, EABI: aarch64\n')
    os.makedirs(f'{r}/opt/e-con_STURDeCAM31_ISX031_L4T39.2.0_R03/Kernel', exist_ok=True)
    os.makedirs(f'{r}/var/log', exist_ok=True)
    # stand-ins for the commands the script asks (the host's own must not answer: its log is not the Jetson's)
    b = os.path.join(base, 'bin')
    logs = os.path.join(base, 'logs')
    _write(f'{logs}/current.txt', CURRENT)
    _write(f'{logs}/previous.txt', PREVIOUS)
    sh = '#!/bin/sh\n'
    _write(f'{b}/journalctl', sh + f'case "$*" in *"-b -1"*) cat "{logs}/previous.txt";; *) cat "{logs}/current.txt";; '
                              'esac\n', 0o755)
    _write(f'{b}/apt-mark', sh + 'exit 0\n', 0o755)
    _write(f'{b}/dpkg-query', sh + f'case "$*" in *nvidia-l4t-core*) echo "nvidia-l4t-core 39.2.0-20260101";; '
                              f'*) cat "{logs}/dpkg.txt";; esac\n', 0o755)
    _write(f'{logs}/dpkg.txt', DPKG)
    _write(f'{b}/modinfo', sh + 'echo "filename:       $1"\n'
                           'grep -a -o "vermagic=[[:print:]]*" "$1" | sed "s/^vermagic=/vermagic:       /"\n', 0o755)
    _write(f'{b}/dmesg', sh + 'echo "dmesg: read kernel buffer failed: Operation not permitted"\n', 0o755)
    return r, b


def run_script(tmp_path, working=False):
    script = JC.write_script(str(tmp_path))
    root, fbin = fake_root(str(tmp_path / ('ok' if working else 'jet')), working)
    out = tmp_path / ('out-ok' if working else 'out')
    env = {'PATH': fbin + os.pathsep + os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': str(tmp_path),
           'VANTAGE_JC_ROOT': root, 'VANTAGE_JC_KERNEL': RUNNING, 'LANG': 'C'}
    before = _tree(root)
    p = subprocess.run(['bash', script, str(out)], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert _tree(root) == before                       # read-only: the fake root is as it was
    return out, p


def _tree(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            st = os.stat(p)
            out[p] = (st.st_size, st.st_mtime_ns, stat.S_IMODE(st.st_mode))
    return out


# =========================================================================== the script
def test_the_script_is_valid_bash():
    if shutil.which('bash') is None:
        pytest.skip('no bash')
    p = subprocess.run(['bash', '-n'], input=JC.make_script(), capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, p.stderr


def test_the_script_is_read_only():
    s = JC.make_script()
    # no command that changes the machine, its modules, the camera bus, its boot or its packages, or uses a network
    for word in (r'\binsmod\b', r'\bmodprobe\b', r'\brmmod\b', r'i2c', r'\breboot\b', r'\bshutdown\b', r'\btee\b',
                 r'apt(-get)?\s+(install|remove|upgrade|update|purge)', r'\bdpkg\s+-(i|r|P)\b', r'\bdd\b',
                 r'\bmount\b', r'\bsystemctl\b', r'\bcurl\b', r'\bwget\b', r'\bssh\b', r'\bscp\b', r'\bnc\b',
                 r'--stream', r'\bdepmod\b', r'\brm\b', r'\bmv\b', r'\bcp\b', r'\bchmod\b', r'\bln\b', r'/sys/',
                 r'\btouch\b', r'apt-mark\s+(hold|unhold)', r'\bnvpmodel\b', r'\bjetson_clocks\b', r'\bjetson-io'):
        assert not re.search(word, s), word
    code = '\n'.join(ln for ln in s.splitlines() if not ln.lstrip().startswith('#'))
    assert not re.search(r'\bsudo\b', code)
    # every redirection writes into the output folder, the error stream or nowhere
    for m in re.finditer(r'(\d?)(>>?)(&?)\s*("?[^\s;|)]*)', code):
        target = m.group(4)
        if m.group(3) == '&' or target in ('/dev/null', '&1', '&2'):
            continue
        assert target.startswith(('"$S/', '"$OUT/')), (m.group(0), code[max(0, m.start() - 60):m.end() + 20])
    assert 'APPEND' in s and 'left out' in s                    # the kernel command line is dropped
    assert 'apt-mark showhold' in s and '--list-formats-ext' in s and 'journalctl -k -b -1' in s


@pytest.mark.subprocess
def test_the_script_on_a_fake_jetson_writes_a_report_the_parser_reads(tmp_path):
    out, p = run_script(tmp_path)
    assert {'report.json', 'report.txt', 'sections'} <= set(os.listdir(out))
    doc = json.loads((out / 'report.json').read_text())
    assert doc['schema'] == JC.REPORT_SCHEMA and doc['sections']['kernel'].strip() == RUNNING
    text = (out / 'report.json').read_text() + (out / 'report.txt').read_text()
    assert SECRET not in text and 'tegra-ubuntu' not in text    # no command line, no host name
    assert str(tmp_path) not in text                             # the fake root's prefix is not in the paths
    assert f'/usr/lib/modules/{BUILT}/updates/drivers/media/i2c/isx031_camera.ko' in doc['sections']['modules']
    for src in (out, out / 'report.json', out / 'report.txt'):   # the folder, the JSON and its text copy
        res = JC.parse_report(str(src))
        _assert_survey_findings(res)


def _assert_survey_findings(res):
    assert res.kernel == RUNNING
    f = res.finding('driver_kernel')
    assert f['verdict'] == 'problem' and f['blocking'] and RUNNING in f['message'] and BUILT in f['message']
    assert 'apt-mark hold' in f['fix'] and 'Vantage never runs it' in f['fix'] and 'Kernel/' in f['fix']
    b = res.finding('boot_overlay')
    assert b['verdict'] == 'problem' and b['blocking']
    assert '"primary"' in b['message'] and '"JetsonIO"' in b['message']
    assert f'OVERLAYS {OVERLAY}' in b['commands'] and f'FDT {FDT}' in b['commands']
    assert 'never edits' in b['fix']
    for fid in ('device_tree', 'modules_loaded', 'video'):
        assert res.finding(fid)['verdict'] == 'problem', fid
    seen = res.finding('cameras_seen')
    assert seen['verdict'] == 'pass' and '4 wide' in seen['message'] and '2 narrow' in seen['message']
    assert BUILT in seen['message']                              # seen on the previous boot, on the old kernel
    assert res.finding('serials')['verdict'] == 'unknown'
    assert res.finding('firmware')['verdict'] == 'pass'
    assert res.finding('apt_hold')['verdict'] == 'problem' and not res.finding('apt_hold')['blocking']
    assert [c['client'] for c in res.cameras] == list(WIDE + NARROW)
    assert [c['lens'] for c in res.cameras] == ['wide'] * 4 + ['narrow'] * 2
    assert res.cameras[0]['bootdata'] == '3.1.2.1' and res.cameras[0]['code'] == 'FQ'
    assert res.cameras[0]['firmware'] == 'ISX031GMSLXXX01110cfe1da1XXXXXXX' and res.cameras[0]['placeholder']
    assert res.findings[0]['verdict'] == 'problem'               # worst first


@pytest.mark.subprocess
def test_a_working_jetson_passes(tmp_path):
    out, _ = run_script(tmp_path, working=True)
    res = JC.parse_report(str(out / 'report.json'))
    for fid in ('driver_kernel', 'boot_overlay', 'device_tree', 'modules_loaded'):
        assert res.finding(fid)['verdict'] == 'pass', res.finding(fid)
    assert not any(f['id'] in ('driver_kernel', 'boot_overlay') and f['blocking'] for f in res.findings)


# =========================================================================== the parser on text
def _report_text(**over):
    secs = {'kernel': RUNNING,
            'modules': f'kernel {BUILT} updates_files=2\nkernel {RUNNING} updates_files=0\n'
                       f'module /usr/lib/modules/{BUILT}/updates/drivers/media/i2c/isx031_camera.ko\n'
                       f'module /usr/lib/modules/{BUILT}/updates/drivers/pwm/mcu_pwm.ko',
            'lsmod': 'modules_loaded_total=1', 'extlinux': EXTLINUX.replace(f'root={SECRET}', ''),
            'devicetree': 'model=NVIDIA Jetson AGX Orin Developer Kit',
            'video': "ls: cannot access '/dev/video*': No such file or directory",
            'kernlog_current': CURRENT, 'kernlog_previous': PREVIOUS,
            'firmware': 'file /usr/lib/firmware/ISX031_STURDeCAM31_3.1.2.1.bin 64\n'
                        'file /usr/lib/firmware/ISX031_STURDeCAM31_3.1.1.3.bin 64\n'
                        'file /usr/lib/firmware/lens_id_configuration.csv 70\n'
                        '--- /usr/lib/firmware/lens_id_configuration.csv\n' + LENS_CSV,
            'apt': '--- held\n--- kernel packages\n' + DPKG}
    secs.update(over)
    return json.dumps({'schema': JC.REPORT_SCHEMA, 'sections': secs})


def test_the_parser_reads_text_and_reports_both_survey_findings():
    res = JC.parse_report(_report_text())
    _assert_survey_findings(res)
    assert JC.parse_report(_report_text()).findings == res.findings        # deterministic


def test_probe_errors_and_a_matching_driver():
    log = PREVIOUS + '[    9.0] tegra-ubuntu kernel: max96712 10-0029: link B lock timed out\n' \
                     '[    9.1] tegra-ubuntu kernel: isx031 10-0045: probe of 10-0045 failed with error -121\n'
    res = JC.parse_report(_report_text(kernlog_previous=log, kernel=BUILT))
    e = res.finding('probe_errors')
    assert e['verdict'] == 'problem' and len(e['evidence']) == 2
    assert res.finding('driver_kernel')['verdict'] == 'pass'
    assert '10-0029' not in [c['client'] for c in res.cameras]      # a deserializer is not a camera


def test_a_module_whose_vermagic_is_another_kernels():
    res = JC.parse_report(_report_text(
        modules=f'kernel {RUNNING} updates_files=1\nmodule /usr/lib/modules/{RUNNING}/updates/isx031_camera.ko',
        modinfo=f'file /usr/lib/modules/{RUNNING}/updates/isx031_camera.ko\nvermagic:       {BUILT} SMP aarch64'))
    f = res.finding('driver_kernel')
    assert f['blocking'] and BUILT in f['message']


def test_held_kernel_and_an_unreadable_log():
    res = JC.parse_report(_report_text(apt='--- held\nnvidia-l4t-kernel\n--- kernel packages\n' + DPKG,
                                       kernlog_current='', kernlog_previous=''))
    assert res.finding('apt_hold')['verdict'] == 'pass'
    assert res.finding('probe_errors')['verdict'] == 'unknown' and 'adm group' in res.finding('probe_errors')['message']
    assert res.cameras == []


def test_the_owners_text_folder(tmp_path):
    """A REPORT.md with kernlog and modinfo text files, from the earlier hand survey."""
    d = tmp_path / 'jetson-survey'
    d.mkdir()
    (d / 'REPORT.md').write_text(
        '# Jetson camera survey\n\nRunning kernel: `' + RUNNING + '`\n\n'
        f'e-con modules only in /usr/lib/modules/{BUILT}/updates/drivers/media/i2c/isx031_camera.ko and '
        f'/usr/lib/modules/{BUILT}/updates/drivers/pwm/mcu_pwm.ko\n\n'
        '/proc/device-tree has no isx031 nodes; no /dev/video* exists; isx031 is not loaded.\n\n'
        'See rebuild-notes.md for the driver rebuild.\n\n```\n' + EXTLINUX + '```\n')
    (d / 'kernlog-previous.txt').write_text(PREVIOUS)
    (d / 'modinfo-isx031.txt').write_text(f'filename: /usr/lib/modules/{BUILT}/updates/drivers/media/i2c/'
                                          f'isx031_camera.ko\nvermagic:       {BUILT} SMP preempt aarch64\n')
    res = JC.parse_report(str(d))
    assert res.report.kind == 'notes' and res.kernel == RUNNING
    f = res.finding('driver_kernel')
    assert f['blocking'] and 'rebuild-notes.md' in f['fix']
    assert res.finding('boot_overlay')['blocking']
    for fid in ('device_tree', 'video', 'modules_loaded'):
        assert res.finding(fid)['verdict'] == 'problem', fid
    assert len(res.cameras) == 6


def test_untrusted_input_is_bounded(tmp_path):
    with pytest.raises(ValueError):
        JC.parse_report(str(tmp_path))                             # an empty folder
    with pytest.raises(OSError):
        JC.parse_report(str(tmp_path / 'nothing-here'))
    evil = _report_text(extlinux='DEFAULT x"; rm -rf ~\nLABEL x$(reboot)\nOVERLAYS /boot/a b;c.dtbo')
    res = JC.parse_report(evil)
    for e in res.facts['boot_entries']:
        assert re.fullmatch(r'[\w.+,:/@=-]*', e['label']) and all(re.fullmatch(r'[\w.+,:/@=-]*', o)
                                                                  for o in e['overlays'])
    big = tmp_path / 'big.txt'
    big.write_bytes(b'a' * (JC.MAX_FILE + 10))
    rep = JC.load(str(big))
    assert 'cut' in rep.all_text()[-80:]


# =========================================================================== against the plan
def plan(lenses=None, ports=None) -> Project:
    """Four wide cameras on ports 1-4 and two narrow ones on 6 and 8 (as the Jetson has them), or as given."""
    tags = ('F', 'R', 'L', 'B', 'FN', 'RN')
    lenses = lenses or ('h05r2',) * 4 + ('h03r2',) * 2
    ports = ports or (1, 2, 3, 4, 6, 8)
    p = Project()
    v = Variant(uid='v1', name='Rig')
    for i, t in enumerate(tags):
        v.cameras.append(Camera(uid=f'c{i}', tag=t, slot=i, port=ports[i], lens_id=lenses[i]))
    p.variants = [v]
    p.active_uid = v.uid
    return p


def test_the_port_map_matches_the_plan():
    res = JC.parse_report(_report_text())
    pm = JC.port_map(plan(), res)
    assert [(r['port'], r['client'], r['found'], r['planned'], r['status']) for r in pm['rows']] == [
        (1, '9-0043', 'wide', 'F', 'match'), (2, '9-0044', 'wide', 'R', 'match'), (3, '9-0045', 'wide', 'L', 'match'),
        (4, '9-0046', 'wide', 'B', 'match'), (6, '10-0044', 'narrow', 'FN', 'match'),
        (8, '10-0046', 'narrow', 'RN', 'match')]
    assert pm['issues'] == [] and 'assumed' in pm['assumption'].lower()
    assert pm['deserializers'][0]['found'] == {'wide': 4, 'narrow': 0} == pm['deserializers'][0]['planned']
    assert pm['deserializers'][1]['found'] == {'wide': 0, 'narrow': 2}


def test_mismatches_become_issues_with_edits_the_user_applies():
    res = JC.parse_report(_report_text())
    # B (wide) planned on port 6 and FN (narrow) on port 4: their cables look crossed; RN planned on 5, none there
    p = plan(ports=(1, 2, 3, 6, 4, 5))
    before = [c.to_dict() for c in p.variant.cameras]
    pm = JC.port_map(p, res)
    st = {r['planned'] or r['client']: r['status'] for r in pm['rows']}
    assert st['B'] == 'mismatch' and st['FN'] == 'mismatch' and st['L'] == 'match'
    assert st['RN'] == 'not seen' and st['10-0046'] == 'not planned'
    kinds = sorted(i['kind'] for i in pm['issues'])
    assert kinds == ['missing', 'swap', 'unplanned']
    assert [c.to_dict() for c in p.variant.cameras] == before                 # nothing changed by the check
    swap = next(i for i in pm['issues'] if i['kind'] == 'swap')
    assert {e['camera'] for e in swap['edit']} == {'B', 'FN'}
    lines = JC.apply_edit(p, swap['edit'])
    assert len(lines) == 2 and p.variant.cameras[3].port == 4 and p.variant.cameras[4].port == 6
    assert {r['status'] for r in JC.port_map(p, res)['rows'] if r['planned'] in ('B', 'FN')} == {'match'}
    # L planned narrow where a wide camera is: a lens issue, its edit sets the lens found
    p = plan(lenses=('h05r2', 'h05r2', 'h03r2', 'h05r2', 'h03r2', 'h03r2'))
    pm = JC.port_map(p, res)
    (lens,) = pm['issues']
    assert lens['kind'] == 'lens' and 'H05R2' in lens['message'] and 'L' in lens['message']
    assert lens['edit'] == [{'camera': 'L', 'set': {'lens_id': 'h05r2'}}]
    JC.apply_edit(p, lens['edit'])
    assert JC.port_map(p, res)['issues'] == []
    with pytest.raises(ValueError):
        JC.apply_edit(p, [{'camera': 'L', 'set': {'pitch': 3}}])


def test_without_cameras_in_the_log_nothing_is_called_missing():
    res = JC.parse_report(_report_text(kernlog_previous=''))
    pm = JC.port_map(plan(), res)
    assert {r['status'] for r in pm['rows']} == {'not seen'} and pm['issues'] == []


def test_documents_and_the_summary_carry_no_free_text(tmp_path):
    res = JC.parse_report(_report_text())
    s = JC.summary(res, plan())
    blob = json.dumps(s)
    assert 'tegra-ubuntu' not in blob and 'evidence' not in blob and s['blocking'] >= 4
    paths = JC.export(res, plan(), str(tmp_path / 'x'))
    assert [os.path.basename(p) for p in paths] == ['jetson_check.json', 'jetson_check.txt']
    doc = json.loads(open(paths[0]).read())
    assert doc['schema'] == JC.SCHEMA and doc['port_map']['rows']
    t = JC.text(res, plan())
    assert 'PROBLEM' in t and 'port' in t


# =========================================================================== batch, tool, registration
def test_batch_options(tmp_path, capsys):
    rep = tmp_path / 'report.json'
    rep.write_text(_report_text())
    args = types.SimpleNamespace(jetson_script=str(tmp_path), jetson_report=None)
    assert JC.batch(None, None, args, {}) == 0
    assert os.access(tmp_path / JC.SCRIPT_NAME, os.X_OK)
    args = types.SimpleNamespace(jetson_script=None, jetson_report=str(rep))
    assert JC.batch(plan(), None, args, {}) == 3                  # a blocking problem
    out = capsys.readouterr().out
    assert 'Driver built for another kernel' in out and 'port' in out
    ok = tmp_path / 'ok.json'
    ok.write_text(json.dumps({'sections': {'kernel': BUILT}}))
    assert JC.batch(None, None, types.SimpleNamespace(jetson_script=None, jetson_report=str(ok)), {}) == 0
    assert JC.batch(None, None, types.SimpleNamespace(jetson_script=None,
                                                      jetson_report=str(tmp_path / 'none')), {}) == 4


def test_batch_registration_and_mcp_decisions():
    from vantage import batch18
    from vantage.mcp import batchrun as B
    from vantage.mcp import service as SV
    assert {'jetson_script', 'jetson_report'} <= set(batch18.ROUND18_OPTIONS)
    assert '--jetson-script' in B.ALLOW and '--jetson-report' in B.ALLOW
    assert SV.HINTS['check_jetson_report'] == 'R'


def test_the_tool_confines_its_path_and_fences_the_evidence(tmp_path, monkeypatch):
    from vantage.assistant import r18_tools as R
    from vantage.assistant import tools as T
    assert 'check_jetson_report' in T.BY_NAME
    rep = tmp_path / 'report.json'
    rep.write_text(_report_text())
    monkeypatch.setenv('VANTAGE_MCP_ROOTS', str(tmp_path))
    tc = types.SimpleNamespace(project=plan(), working_dir='')
    out = R.check_jetson_report(tc, path=str(rep))
    assert out['blocking'] >= 4 and out['port_map']['rows']
    ev = [e for v in out['verdicts'] for e in v.get('evidence', [])]
    assert ev and all(e.startswith('<<<UNTRUSTED') for e in ev)
    assert 'error' in R.check_jetson_report(tc, path='/etc/hostname')
    assert 'error' in R.check_jetson_report(tc, path=str(tmp_path / 'missing.json'))
    assert 'error' in R.check_jetson_report(tc)


# =========================================================================== the page
@pytest.fixture
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _page(store):
    from vantage.ui.workspaces.jetson_ws import JetsonPage
    msgs = []
    ctx = types.SimpleNamespace(store=store, window=None, analysis=None, msg=lambda t, ms=0: msgs.append(t))
    pg = JetsonPage(ctx)
    pg.msgs = msgs
    return pg


@pytest.mark.gui
def test_the_page_saves_the_script_loads_a_report_and_shows_the_verdicts(qapp, tmp_path):
    from PyQt6.QtWidgets import QApplication

    from vantage.ui.store import ProjectStore
    store = ProjectStore(plan(ports=(1, 2, 3, 6, 4, 5)))
    pg = _page(store)
    try:
        pg.show()
        qapp.processEvents()
        assert pg.result is None and pg.verdict_rows() == []
        path = pg.save_script(str(tmp_path))
        assert os.path.basename(path) == JC.SCRIPT_NAME and open(path).read() == JC.make_script()
        rep = tmp_path / 'report.json'
        rep.write_text(_report_text())
        assert not pg.load_report(str(tmp_path / 'nothing.json')) and pg.result is None
        assert pg.load_report(str(rep))
        rows = pg.verdict_rows()
        assert rows[0][0] == 'problem · blocking' and any(r[1] == 'Driver built for another kernel' for r in rows)
        assert any(r[1] == 'Default boot entry without the camera overlay' for r in rows)
        assert any(r[0] == 'pass' for r in rows)
        ports = pg.port_rows()
        assert ports[0][:4] == ['1', 'A', '9-0043', 'wide (H05R2)'] and 'mismatch' in [r[5] for r in ports]
        assert pg.t_issues.rowCount() == 3
        # Copy fix: the picked verdict's fix and its commands
        i = next(k for k, r in enumerate(rows) if r[1] == 'Default boot entry without the camera overlay')
        pg.t_verdicts.selectRow(i)
        t = pg.copy_fix()
        assert f'OVERLAYS {OVERLAY}' in t and QApplication.clipboard().text() == t
        assert 'Evidence' in pg.evidence.text() and pg.b_copy.isEnabled() and not pg.b_apply.isEnabled()
        # Apply to plan: the swap issue's edit, one undo step; the map follows the edit
        k = next(n for n, x in enumerate(pg.result['map']['issues']) if x['kind'] == 'swap')
        pg.t_issues.selectRow(k)
        assert pg.b_apply.isEnabled() and 'Swap' in pg.copy_fix()
        assert pg.apply_issue()
        qapp.processEvents()
        if pg.is_stale():
            pg.run()
        assert pg.t_issues.rowCount() == 2 and store.project.variant.cameras[3].port == 4
        store.undo.undo()
        qapp.processEvents()
        if pg.is_stale():
            pg.run()
        assert store.project.variant.cameras[3].port == 6 and pg.t_issues.rowCount() == 3
        # the export and what the assistant reads
        paths = pg.write_export(pg.result, str(tmp_path / 'exp'))
        assert {os.path.basename(p) for p in paths} == {'jetson_check.json', 'jetson_check.txt'}
        s = JC.summary(pg.result)
        assert s['blocking'] >= 4 and s['port_map']['rows'] and s['findings'][0]['severity'] == 'serious'
    finally:
        pg.shutdown()
        pg.deleteLater()


def test_the_page_is_registered():
    from vantage.assistant import page_guide as PG
    from vantage.core import studies as ST
    from vantage.ui.pages19 import PAGES
    pg = next(p for p in PAGES if p['key'] == 'jetson_check')
    assert pg['menu'] == 'Calibrate' and pg['after'] == 'live_rig' and pg['core'] == 'jetson_check'
    assert PG.GUIDES['jetson_check'].module == 'jetson_check' and 'jetson_check' in ST.NOT_STUDIES


@pytest.mark.gui                                     # (the batch makes a QApplication)
def test_the_batch_runs_both_options_without_a_project(tmp_path, capsys, qapp):
    from vantage import batch
    rep = tmp_path / 'report.json'
    rep.write_text(_report_text())
    args = batch.parser().parse_args(['--jetson-script', str(tmp_path), '--jetson-report', str(rep)])
    assert batch.wanted(args)
    assert batch.run(args) == 3                       # blocking problems: exit 3
    out = capsys.readouterr().out
    assert JC.SCRIPT_NAME in out and 'PROBLEM' in out and os.path.isfile(tmp_path / JC.SCRIPT_NAME)
