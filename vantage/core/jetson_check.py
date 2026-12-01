"""The Jetson check: why the cameras of a Jetson with e-con's GMSL camera driver are not there, from a read-only report.

Vantage never connects to the Jetson. make_script() writes a bash script the user copies to the Jetson and runs as a
normal user (sudo is optional and never needed). The script only reads: the running kernel, e-con's kernel modules
under /usr/lib/modules/*/updates and their modinfo, the loaded modules (/proc/modules), the boot entries of
/boot/extlinux/extlinux.conf (DEFAULT and each LABEL's LINUX, FDT and OVERLAYS; the kernel command line is left out),
the isx031 nodes of /proc/device-tree, /dev/video* with `v4l2-ctl --info --list-formats-ext`, the kernel log lines
about the cameras (journalctl -k for the current and the previous boot, else /var/log/kern.log, else dmesg), the
ISX031 firmware files and lens_id_configuration.csv, the name of e-con's release folder, the L4T release and the
kernel packages with their apt hold. It loads no module, sends nothing on the camera bus, starts no stream, uses no
network and writes nothing outside its own output folder: report.json and the same as report.txt.

parse_report(path or text) reads that report (the JSON, the text copy, its folder, or a folder of notes and log
excerpts such as the REPORT.md and kernlog/modinfo files of an earlier hand survey, as best it can) and gives the
findings, each a verdict (pass / problem / unknown) with the evidence lines and a plain fix: the driver built for
another kernel than the one running, the default boot entry without the camera overlay while another entry has it, no
device-tree nodes, modules not loaded, no /dev/video*, deserializer probe errors, the cameras the driver saw (bus
address, lens id, ISP boot data and firmware version, placeholder serials), the firmware files and the apt hold of the
kernel. A fix is text and commands for the user to run; Vantage runs nothing.

port_map(project, check) puts the cameras the driver saw on the project's ports (core.platforms: units,
deserializers, ports) and compares the lens found (wide H05R2 / narrow H03R2) with each planned camera's lens: a
mismatch is an issue with a proposed edit (set the planned lens, or swap two planned ports) that the user applies.

Assumed, and said where it shows: the deserializer of a camera is its bus in ascending order (the first bus with a
camera = deserializer A of the first unit), its link the bus address counted from 0x43 (0x43 = link 1 … 0x46 = link
4), the numbering e-con's isx031 device tree used on the owner's Jetson; the lens of a camera comes from its lens id
(lens_id_configuration.csv on the Jetson, else LENS_TYPES), else its ISP boot data version.

The report is untrusted input: read with size limits, no eval, no pickle; every value taken from it is a token of a
strict pattern, and its free text goes to a model only fenced (assistant/r18_tools.check_jetson_report)."""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field

SCHEMA = 'vantage.jetson_check/1'
REPORT_SCHEMA = 'vantage.jetson_report/1'
SCRIPT_VERSION = '1'
SCRIPT_NAME = 'vantage-jetson-check.sh'
MAX_FILE = 8 * 1024 * 1024              # bytes read of one file of a report
MAX_TOTAL = 24 * 1024 * 1024            # … of all files of a folder together
MAX_FILES = 200
MAX_EVIDENCE = 8                        # evidence lines kept per finding
ADDR_BASE = 0x43                        # assumed: the bus address of link 1 (see the module's notes)
VERDICTS = ('problem', 'unknown', 'pass')
SEVERITIES = ('blocking', 'warning', 'note', '')
# the section names of the script's report, in its order (a folder of notes is read into 'notes:<file>' and the
# kernlog_* / modinfo / extlinux names by its file names)
SECTIONS = ('meta', 'kernel', 'release', 'modules', 'lsmod', 'modinfo', 'extlinux', 'boot_files', 'devicetree',
            'video', 'kernlog_current', 'kernlog_previous', 'kernlog_file', 'kernlog_dmesg', 'firmware',
            'econ_release', 'apt')
KERNLOG_LABEL = {'kernlog_current': 'current boot', 'kernlog_previous': 'previous boot',
                 'kernlog_file': 'kern.log', 'kernlog_dmesg': 'dmesg', 'kernlog_notes': 'the notes'}
ECON_RE = re.compile(r'isx031|max929\d|max9671\d|mcu_pwm', re.I)

# The two lenses of the owner's STURDeCAM31 units as the driver tells them apart. Source: the owner's read-only survey
# of the Jetson (2026-11): /usr/lib/firmware/lens_id_configuration.csv maps lens id FQ to ISX031_STURDeCAM31_3.1.2.1.bin
# and FS to …3.1.1.3.bin, and the kernel log's "ISP BOOTDATA VERSION" is 3.1.2.1 on the wide (Boowon) units and
# 3.1.1.3 on the narrow ones. A report's own lens_id_configuration.csv is read first; this table is the fallback.
LENS_TYPES = {
    'wide': dict(lens_id='h05r2', name='H05R2', code='FQ', version='3.1.2.1',
                 source='the owner\'s survey of the Jetson (lens_id_configuration.csv, the kernel log), 2026-11'),
    'narrow': dict(lens_id='h03r2', name='H03R2', code='FS', version='3.1.1.3',
                   source='the owner\'s survey of the Jetson (lens_id_configuration.csv, the kernel log), 2026-11'),
}
MAP_ASSUMPTION = ('Assumed: a camera\'s deserializer is its bus in ascending order (the first bus with a camera is '
                  'deserializer A of the first unit) and its link is its bus address counted from 0x43 (0x43 = link '
                  '1 … 0x46 = link 4), the numbering e-con\'s isx031 device tree used on the survey. Check one camera '
                  'by unplugging it before trusting a port.')


# =========================================================================== the script
_SCRIPT = r'''#!/bin/bash
# Vantage Jetson camera check, script version @VERSION@ (written by Vantage @APP@).
#
# READ-ONLY. Copy it to the Jetson and run it as your normal user:
#     bash @NAME@ [OUTPUT_FOLDER]
# Root is not needed (with it the kernel log can be read where your user may not read it).
# It reads files and asks the system what it has. It writes nothing outside OUTPUT_FOLDER (default: a new folder
# here), loads or unloads no kernel module, sends nothing on the camera bus, starts no video stream, changes no boot
# entry and no package, and uses no network. The kernel command line (it names your disks) is left out.
# Bring OUTPUT_FOLDER/report.json (or report.txt) back to Vantage: Calibrate, Jetson check, Load report.
#
# For a test, VANTAGE_JC_ROOT puts a folder in front of every path read and VANTAGE_JC_KERNEL stands for uname -r.
set -u
export LC_ALL=C
R="${VANTAGE_JC_ROOT:-}"
OUT="${1:-./vantage-jetson-check-$(date +%Y%m%d-%H%M%S)}"
S="$OUT/sections"
mkdir -p "$S" || { echo "Cannot create the folder $OUT" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
rel() { printf '%s\n' "${1#"$R"}"; }
unroot() { if [ -n "$R" ]; then sed "s|$R||g"; else cat; fi; }
ECON='isx031|max929[0-9]|max9671[0-9]|mcu_pwm'
LOGPAT='isx031|max929[0-9]|max9671[0-9]|mcu_pwm|bootdata|boot data|serial|firmware|lens|deser|gmsl|Linux version'
# the host name a log line carries is dropped
nohost() { sed -E -e 's/^(\[[ 0-9.]+\]) [^ ]+ kernel: /\1 kernel: /' \
                  -e 's/^([A-Z][a-z]{2} [ 0-9]{2} [0-9:]{8}) [^ ]+ kernel: /\1 kernel: /' \
                  -e 's/^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.+-]+) [^ ]+ kernel: /\1 kernel: /'; }

echo "Vantage Jetson check: reading (nothing is changed) ..." >&2

{
  echo "script_version=@VERSION@"
  echo "written_by=Vantage @APP@"
  echo "run_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "uid=$(id -u)"
  if id -nG 2>/dev/null | tr ' ' '\n' | grep -qx adm; then echo "adm_group=yes"; else echo "adm_group=no"; fi
  echo "machine=$(uname -m)"
} >"$S/meta.txt" 2>&1

echo "${VANTAGE_JC_KERNEL:-$(uname -r)}" >"$S/kernel.txt" 2>&1

{
  [ -r "$R/etc/nv_tegra_release" ] && head -n 3 "$R/etc/nv_tegra_release"
  [ -r "$R/etc/os-release" ] && grep -E '^(PRETTY_NAME|VERSION_ID)=' "$R/etc/os-release"
  if have dpkg-query; then
    dpkg-query -W -f='${Package} ${Version}\n' nvidia-l4t-core nvidia-jetpack 2>/dev/null
  fi
} >"$S/release.txt" 2>&1

MODDIRS="$R/usr/lib/modules"
if [ -d "$R/lib/modules" ] && ! [ "$R/lib/modules" -ef "$R/usr/lib/modules" ]; then MODDIRS="$MODDIRS $R/lib/modules"; fi
KOS=""
{
  for d in $MODDIRS; do
    [ -d "$d" ] || continue
    for k in "$d"/*; do
      [ -d "$k" ] || continue
      n=0
      [ -d "$k/updates" ] && n=$(find "$k/updates" -name '*.ko*' 2>/dev/null | wc -l)
      echo "kernel $(basename "$k") updates_files=$n"
    done
    find "$d" -path '*/updates/*' -name '*.ko*' 2>/dev/null | grep -E "$ECON" | sort | while read -r f; do
      echo "module $(rel "$f")"
    done
  done
} >"$S/modules.txt" 2>&1
for d in $MODDIRS; do
  [ -d "$d" ] && KOS="$KOS $(find "$d" -path '*/updates/*' -name '*.ko*' 2>/dev/null | grep -E "$ECON" | sort | tr '\n' ' ')"
done

{
  if [ -r "$R/proc/modules" ]; then
    echo "modules_loaded_total=$(wc -l < "$R/proc/modules")"
    grep -E "^($ECON)" "$R/proc/modules"
  else
    echo "cannot read /proc/modules"
  fi
} >"$S/lsmod.txt" 2>&1

{
  for f in $KOS; do
    echo "file $(rel "$f")"
    if have modinfo; then
      modinfo "$f" 2>&1 | grep -E '^(filename|name|version|description|vermagic|srcversion|depends):' | unroot
    fi
    v=$(grep -a -o -m 1 'vermagic=[[:print:]]*' "$f" 2>/dev/null | head -n 1)
    [ -n "$v" ] && echo "embedded $v"
  done
} >"$S/modinfo.txt" 2>&1

{
  f="$R/boot/extlinux/extlinux.conf"
  if [ -r "$f" ]; then
    grep -nE '^[[:space:]]*#?[[:space:]]*(DEFAULT|TIMEOUT|LABEL|MENU[[:space:]]+LABEL|LINUX|INITRD|FDT|FDTDIR|OVERLAYS|APPEND)([[:space:]]|$)' "$f" \
      | sed -E 's/^([0-9]+:[[:space:]]*#?[[:space:]]*APPEND).*/\1 [left out: the kernel command line]/'
  else
    echo "cannot read /boot/extlinux/extlinux.conf"
  fi
} >"$S/extlinux.txt" 2>&1

{
  find "$R/boot" -maxdepth 3 \( -name '*.dtbo' -o -name '*.dtb' \) 2>/dev/null | grep -iE 'isx031|camera|ecam' | sort \
    | while read -r f; do echo "file $(rel "$f")"; done
  echo "dtb_total=$(find "$R/boot" -maxdepth 3 -name '*.dtb' 2>/dev/null | wc -l)"
} >"$S/boot_files.txt" 2>&1

{
  DT="$R/proc/device-tree"
  if [ -d "$DT" ]; then
    [ -r "$DT/model" ] && echo "model=$(tr -d '\000' < "$DT/model")"
    find "$DT" -maxdepth 12 \( -iname '*isx031*' -o -iname '*max9296*' -o -iname '*max96712*' \) 2>/dev/null | sort \
      | head -n 200 | while read -r n; do
        st=""
        [ -r "$n/status" ] && st=" status=$(tr -d '\000' < "$n/status")"
        echo "node $(rel "$n")$st"
      done
  else
    echo "no /proc/device-tree"
  fi
} >"$S/devicetree.txt" 2>&1

{
  ls -l "$R"/dev/video* "$R"/dev/media* 2>&1 | unroot
  for d in "$R"/dev/video*; do
    [ -e "$d" ] || continue
    if have v4l2-ctl && [ -z "$R" ]; then
      echo "--- v4l2-ctl $d"
      v4l2-ctl -d "$d" --info --list-formats-ext 2>&1 | head -n 80
    fi
  done
} >"$S/video.txt" 2>&1

if have journalctl; then
  journalctl -k -b 0 --no-pager -q -o short-monotonic 2>&1 | grep -iE "$LOGPAT" | nohost | head -n 3000 >"$S/kernlog_current.txt"
  journalctl -k -b -1 --no-pager -q -o short-monotonic 2>&1 | grep -iE "$LOGPAT" | nohost | head -n 3000 >"$S/kernlog_previous.txt"
fi
if ! [ -s "$S/kernlog_current.txt" ] && ! [ -s "$S/kernlog_previous.txt" ]; then
  for f in "$R/var/log/kern.log.1" "$R/var/log/kern.log"; do
    [ -r "$f" ] && grep -iE "$LOGPAT" "$f" | nohost | tail -n 3000
  done >"$S/kernlog_file.txt" 2>&1
  if ! [ -s "$S/kernlog_file.txt" ] && have dmesg; then
    dmesg 2>&1 | grep -iE "$LOGPAT|dmesg|denied|not permitted" | head -n 3000 >"$S/kernlog_dmesg.txt"
  fi
fi

{
  for d in "$R/usr/lib/firmware" "$R/lib/firmware"; do
    [ -d "$d" ] || continue
    [ "$d" = "$R/lib/firmware" ] && [ "$R/lib/firmware" -ef "$R/usr/lib/firmware" ] && continue
    find "$d" -maxdepth 2 \( -iname '*isx031*' -o -iname 'lens_id*' \) 2>/dev/null | sort | while read -r f; do
      echo "file $(rel "$f") $(wc -c < "$f" 2>/dev/null)"
    done
    for c in "$d"/lens_id_configuration.csv; do
      [ -r "$c" ] && { echo "--- $(rel "$c")"; head -c 20000 "$c"; echo; }
    done
  done
} >"$S/firmware.txt" 2>&1

{
  for d in "$R/home" "$R/opt" "$R/usr/src"; do
    [ -d "$d" ] || continue
    find "$d" -maxdepth 3 -type d \( -iname '*isx031*' -o -iname '*sturdecam*' -o -iname '*e-con*' -o -iname '*econ*' \) \
      2>/dev/null | head -n 50 | while read -r f; do echo "folder $(basename "$f")"; done
  done
} >"$S/econ_release.txt" 2>&1

{
  if have apt-mark; then echo "--- held"; apt-mark showhold 2>&1; fi
  if have dpkg-query; then
    echo "--- kernel packages"
    dpkg-query -W -f='${Package} ${Version} ${db:Status-Abbrev}\n' 2>/dev/null \
      | grep -iE 'linux-image|linux-modules|linux-headers|l4t-kernel|nvidia-l4t-(core|bootloader|display-kernel)'
  fi
} >"$S/apt.txt" 2>&1

# one JSON string of a file's text (control characters dropped, quotes and backslashes escaped)
jstr() {
  tr -d '\000-\010\013\014\016-\037\177' < "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/\t/\\t/g' -e 's/\r//g' \
    | awk 'BEGIN { ORS = ""; printf "\"" } NR != 1 { printf "\\n" } { printf "%s", $0 } END { printf "\"" }'
}
ORDER="@SECTIONS@"
{
  for n in $ORDER; do
    [ -f "$S/$n.txt" ] || continue
    echo "===== $n ====="
    cat "$S/$n.txt"
  done
} >"$OUT/report.txt"
{
  printf '{"schema": "@SCHEMA@", "script_version": "@VERSION@", "sections": {'
  first=1
  for n in $ORDER; do
    [ -f "$S/$n.txt" ] || continue
    [ "$first" = 1 ] || printf ', '
    first=0
    printf '"%s": ' "$n"
    jstr "$S/$n.txt"
  done
  printf '}}\n'
} >"$OUT/report.json"
echo "Wrote $OUT/report.json and $OUT/report.txt: bring one back to Vantage (Jetson check, Load report)." >&2
'''


def make_script() -> str:
    """The read-only bash script the user runs on the Jetson (see the module's notes)."""
    from .. import __version__
    return (_SCRIPT.replace('@VERSION@', SCRIPT_VERSION).replace('@APP@', __version__)
            .replace('@NAME@', SCRIPT_NAME).replace('@SCHEMA@', REPORT_SCHEMA).replace('@SECTIONS@', ' '.join(SECTIONS)))


def write_script(path) -> str:
    """Write the script to path (a folder gets SCRIPT_NAME in it), executable; the path written."""
    path = str(path)
    if os.path.isdir(path):
        path = os.path.join(path, SCRIPT_NAME)
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(make_script())
    try:
        os.chmod(path, 0o755)
    except OSError:
        pass
    return path


# =========================================================================== reading a report
@dataclass
class Report:
    """A report as read: its sections' text by name (SECTIONS, 'notes:<file>' for a folder of notes)."""
    kind: str = 'text'                  # 'json' (the script's), 'text' (its .txt copy), 'folder', 'notes'
    name: str = ''                      # the file's or folder's base name
    sections: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)       # what could not be read, in words

    def text(self, *names) -> str:
        return '\n'.join(self.sections.get(n, '') for n in names if self.sections.get(n))

    def all_text(self) -> str:
        return '\n'.join(self.sections.values())

    @property
    def scripted(self) -> bool:
        return self.kind in ('json', 'text', 'folder')


def _read(path, budget) -> str:
    size = os.path.getsize(path)
    with open(path, 'rb') as fh:
        raw = fh.read(min(MAX_FILE, max(0, budget[0])))
    budget[0] -= len(raw)
    text = raw.decode('utf-8', errors='replace')
    return text + ('\n[cut: the file is larger than Vantage reads]' if size > len(raw) else '')


_SEC_RE = re.compile(r'^===== ([a-z_]+) =====$', re.M)


def _from_text(text: str) -> tuple:
    """(kind, sections) of a text: the script's JSON, its .txt copy, else free text (notes)."""
    s = text.lstrip()
    if s.startswith('{'):
        try:
            doc = json.loads(s)
        except ValueError:
            doc = None
        if isinstance(doc, dict) and isinstance(doc.get('sections'), dict):
            return 'json', {str(k)[:60]: str(v) for k, v in doc['sections'].items() if isinstance(v, str)}
    marks = list(_SEC_RE.finditer(text))
    if marks and any(m.group(1) in SECTIONS for m in marks):
        out = {}
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            out[m.group(1)] = text[m.end():end].strip('\n')
        return 'text', out
    return 'notes', {'notes': text}


def _note_section(fname: str) -> str:
    low = fname.lower()
    if any(w in low for w in ('kern', 'journal', 'dmesg')):
        return 'kernlog_notes'
    if 'modinfo' in low:
        return 'modinfo'
    if 'extlinux' in low:
        return 'extlinux'
    if 'lsmod' in low:
        return 'lsmod'
    return 'notes:' + re.sub(r'[^\w.-]+', '_', fname)[:60]


def load(src) -> Report:
    """A Report from a path (the script's report.json or report.txt, its output folder, or a folder of notes and log
    excerpts) or from text. OSError when a path cannot be read; ValueError when there is nothing to read."""
    if isinstance(src, Report):
        return src
    if isinstance(src, bytes):
        src = src.decode('utf-8', errors='replace')
    if isinstance(src, str) and ('\n' in src or src.lstrip().startswith('{')) and not os.path.exists(src):
        kind, secs = _from_text(src)
        return Report(kind, '', secs)
    path = os.fspath(src)
    budget = [MAX_TOTAL]
    if os.path.isfile(path):
        kind, secs = _from_text(_read(path, budget))
        if kind == 'notes':
            secs = {_note_section(os.path.basename(path)): secs['notes']}
        return Report(kind, os.path.basename(path), secs)
    if not os.path.isdir(path):
        raise OSError(f'{os.path.basename(path) or path}: no such file or folder')
    name = os.path.basename(os.path.normpath(path))
    for f in ('report.json', 'report.txt'):
        if os.path.isfile(os.path.join(path, f)):
            kind, secs = _from_text(_read(os.path.join(path, f), budget))
            if kind != 'notes':
                return Report(kind, name, secs)
    sec_dir = os.path.join(path, 'sections')
    if os.path.isdir(sec_dir):
        secs = {}
        for n in SECTIONS:
            p = os.path.join(sec_dir, n + '.txt')
            if os.path.isfile(p):
                secs[n] = _read(p, budget)
        if secs:
            return Report('folder', name, secs)
    rep = Report('notes', name, {})
    files = []
    for root, dirs, fnames in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))[:20]
        for f in sorted(fnames):
            if f.lower().endswith(('.md', '.txt', '.log', '.conf', '.csv')) and not f.startswith('.'):
                files.append(os.path.join(root, f))
        if len(files) > MAX_FILES:
            break
    for p in files[:MAX_FILES]:
        if budget[0] <= 0:
            rep.notes.append('the folder holds more text than Vantage reads: the rest was left out')
            break
        try:
            key = _note_section(os.path.relpath(p, path))
            rep.sections[key] = (rep.sections.get(key, '') + '\n' + _read(p, budget)).strip('\n')
        except OSError as e:
            rep.notes.append(f'{os.path.basename(p)}: {e.strerror or e}')
    if not rep.sections:
        raise ValueError(f'{name}: no report.json, report.txt or text files (.md, .txt, .log) in the folder')
    return rep


# =========================================================================== facts
_TOK = re.compile(r'[^\w.+,:/@=-]+')


def _tok(s, n=120) -> str:
    """A value from the report as a safe token: letters, digits and . _ + , : / @ = - only, at most n characters."""
    return _TOK.sub('', str(s or ''))[:n]


_KVER = r'\d+\.\d+(?:\.\d+)?-[\w.+~-]+'
_MODPATH = re.compile(r'(/(?:usr/)?lib/modules/(' + _KVER + r')/updates/\S*?([\w-]+\.ko(?:\.(?:xz|zst|gz))?))(?![\w.])')
_CLIENT = re.compile(r'(?<![\w.:-])(\d{1,3})-(00[0-9a-fA-F]{2})(?![\w])')
_ERR = re.compile(r'fail|error|\berr\b|-EIO|-ENODEV|-ETIMEDOUT|-ENXIO|-EREMOTEIO|(?<![\w.])-1(?:0[0-9]|1[0-9]|2[0-9])\b|'
                  r'timed? ?out|nack|not (?:found|detected|responding)|probe of .* returned', re.I)
_ERR_WHO = re.compile(r'isx031|max929\d|max9671\d|deser|gmsl|mcu_pwm|serializer', re.I)


def running_kernel(rep: Report) -> tuple:
    """(the running kernel's release, the evidence line) or ('', '')."""
    t = rep.sections.get('kernel', '').strip()
    m = re.match(_KVER, t)
    if m:
        return _tok(m.group(0), 64), f'uname -r: {_tok(m.group(0), 64)}'
    allt = rep.all_text()
    m = re.search(r'(?:uname -r|running kernel|kernel running|running:)[^\n]{0,40}?[`\s:=]+(' + _KVER + ')', allt,
                  re.I)
    if m:
        return _tok(m.group(1), 64), _line_of(allt, m.start())
    m = re.search(r'Linux version (' + _KVER + ')', rep.sections.get('kernlog_current', ''))
    if m:
        return _tok(m.group(1), 64), 'current boot: Linux version ' + _tok(m.group(1), 64)
    return '', ''


def _line_of(text, pos) -> str:
    a = text.rfind('\n', 0, pos) + 1
    b = text.find('\n', pos)
    return text[a:b if b >= 0 else len(text)].strip()[:300]


def module_files(rep: Report) -> list:
    """e-con's kernel modules found under a kernel's updates folder: [{'kernel', 'path', 'name'}]."""
    out, seen = [], set()
    for m in _MODPATH.finditer(rep.all_text()):
        path, kernel, name = m.group(1), m.group(2), m.group(3)
        if not ECON_RE.search(name):
            continue
        key = (kernel, name)
        if key in seen:
            continue
        seen.add(key)
        out.append({'kernel': _tok(kernel, 64), 'path': _tok(path, 200), 'name': _tok(name, 80)})
    return out


def kernels_present(rep: Report) -> list:
    """The kernels with a modules folder ('kernel X updates_files=N' lines of the script)."""
    return [_tok(m.group(1), 64) for m in re.finditer(r'^kernel (' + _KVER + ')', rep.sections.get('modules', ''),
                                                       re.M)]


def vermagics(rep: Report) -> list:
    """[{'file', 'vermagic'}] from modinfo (the script's 'file' lines, else any 'vermagic:' line)."""
    out, cur = [], ''
    for line in rep.text('modinfo', 'kernlog_notes').splitlines() + [
            ln for k, v in rep.sections.items() if k.startswith('notes') for ln in v.splitlines()]:
        s = line.strip()
        if s.startswith('file '):
            cur = _tok(s[5:], 200)
            continue
        if s.startswith('filename:'):
            cur = _tok(s.split(':', 1)[1].strip(), 200) or cur
            continue
        m = re.search(r'vermagic[:=]\s*(' + _KVER + ')', s)
        if m:
            item = {'file': cur, 'vermagic': _tok(m.group(1), 64)}
            if item not in out:
                out.append(item)
    return out


def loaded_modules(rep: Report) -> tuple:
    """(the e-con modules loaded, whether the list was read at all)."""
    t = rep.sections.get('lsmod')
    if t is None:                                            # notes: "isx031 is not loaded"
        said = re.search(r'isx031\w*`?\s+(?:is\s+)?not\s+loaded|no\s+(?:e-con\s+|camera\s+)?modules?\s+(?:are\s+|is\s+)?'
                         r'loaded', rep.all_text(), re.I)
        return [], bool(said)
    if 'cannot read' in t:
        return [], False
    names = [_tok(m.group(1), 60) for m in re.finditer(r'^(\w+)\s+\d+\s+\d+', t, re.M) if ECON_RE.search(m.group(1))]
    return sorted(set(names)), True


@dataclass
class BootEntry:
    label: str
    menu: str = ''
    linux: str = ''
    initrd: str = ''
    fdt: str = ''
    overlays: list = field(default_factory=list)
    lines: list = field(default_factory=list)        # its lines as read (APPEND left out)

    @property
    def camera(self) -> list:
        """Its FDT and overlays that name the camera (isx031, a camera overlay)."""
        return [x for x in ([self.fdt] if self.fdt else []) + self.overlays if re.search(r'isx031|camera|ecam', x, re.I)]

    def to_dict(self) -> dict:
        return {'label': self.label, 'menu': self.menu, 'linux': self.linux, 'initrd': self.initrd, 'fdt': self.fdt,
                'overlays': list(self.overlays), 'camera': self.camera}


_EXT_KEYS = ('DEFAULT', 'TIMEOUT', 'LABEL', 'MENU LABEL', 'LINUX', 'INITRD', 'FDT', 'FDTDIR', 'OVERLAYS', 'APPEND')


def boot_entries(rep: Report) -> tuple:
    """(the DEFAULT label, [BootEntry]) of extlinux.conf as the report shows it ('', []) when it does not."""
    text = rep.sections.get('extlinux')
    if text is None:                                         # notes: lines of the keywords anywhere
        text = '\n'.join(v for k, v in rep.sections.items() if k.startswith('notes'))
    default, entries, cur = '', [], None
    for raw in text.splitlines():
        line = re.sub(r'^\s*\d+:', '', raw).strip()          # (grep -n's line numbers)
        line = line.strip('`').strip()
        if not line or line.startswith('#'):
            continue
        m = re.match(r'(MENU\s+LABEL|DEFAULT|TIMEOUT|LABEL|LINUX|INITRD|FDTDIR|FDT|OVERLAYS|APPEND)\b\s*(.*)$', line,
                     re.I)
        if not m:
            continue
        key, val = ' '.join(m.group(1).upper().split()), m.group(2).strip()
        if key == 'DEFAULT':
            default = _tok(val.split()[0] if val else '', 40)
        elif key == 'LABEL':
            cur = BootEntry(_tok(val, 40))
            entries.append(cur)
            cur.lines.append(f'LABEL {cur.label}')
        elif cur is None:
            continue
        elif key == 'MENU LABEL':
            cur.menu = _tok(val, 80)
        elif key == 'LINUX':
            cur.linux = _tok(val, 200)
            cur.lines.append(f'LINUX {cur.linux}')
        elif key == 'INITRD':
            cur.initrd = _tok(val, 200)
            cur.lines.append(f'INITRD {cur.initrd}')
        elif key == 'FDT':
            cur.fdt = _tok(val, 200)
            cur.lines.append(f'FDT {cur.fdt}')
        elif key == 'OVERLAYS':
            cur.overlays = [_tok(x, 200) for x in re.split(r'[,\s]+', val) if x.strip()]
            cur.lines.append('OVERLAYS ' + ','.join(cur.overlays))
    return default, entries


def dt_nodes(rep: Report) -> tuple:
    """([{'path', 'status'}] of isx031 nodes, whether the device tree was read)."""
    t = rep.sections.get('devicetree')
    if t is None:                                            # notes: "no isx031 nodes in /proc/device-tree"
        said = re.search(r'no\s+`?isx031`?\s+(?:device[- ]tree\s+)?nodes?|device[- ]tree[^\n]{0,60}\bno\b[^\n]{0,30}'
                         r'isx031', rep.all_text(), re.I)
        return [], bool(said)
    if 'no /proc/device-tree' in t:
        return [], False
    out = []
    for m in re.finditer(r'^node (\S+)(?: status=(\S+))?', t, re.M):
        if 'isx031' in m.group(1).lower():
            out.append({'path': _tok(m.group(1), 200), 'status': _tok(m.group(2) or '', 20)})
    return out, True


def video_devices(rep: Report) -> tuple:
    """([device names], whether it is known): /dev/video* as the report lists them."""
    t = rep.sections.get('video')
    if t is not None:
        devs = sorted(set(re.findall(r'^c\S*\s.*?(/dev/video\d+)\s*$', t, re.M)))
        return devs, True
    allt = rep.all_text()
    if re.search(r'no\s+`?/dev/video|/dev/video\S*\W+(?:no such file|cannot access|missing|absent)', allt, re.I):
        return [], True
    devs = sorted(set(re.findall(r'^c\S*\s.*?(/dev/video\d+)\s*$', allt, re.M)))
    return (devs, True) if devs else ([], False)


def _kernlog_sections(rep: Report) -> list:
    return [(k, KERNLOG_LABEL[k]) for k in ('kernlog_current', 'kernlog_previous', 'kernlog_file', 'kernlog_dmesg',
                                            'kernlog_notes') if rep.sections.get(k)]


def boot_kernels(rep: Report) -> dict:
    """{section: the kernel that booted} from the log's 'Linux version' lines."""
    out = {}
    for k, _ in _kernlog_sections(rep):
        m = re.search(r'Linux version (' + _KVER + ')', rep.sections[k])
        if m:
            out[k] = _tok(m.group(1), 64)
    return out


def lens_codes(rep: Report) -> tuple:
    """({lens id code: firmware file}, where from): lens_id_configuration.csv as the report holds it, else LENS_TYPES."""
    t = rep.text('firmware')
    m = re.search(r'^--- \S*lens_id_configuration\.csv\s*$', t, re.M)
    table = {}
    if m:
        for line in t[m.end():].splitlines():
            if line.startswith('--- ') or line.startswith('file '):
                break
            bins = re.findall(r'[\w.-]+\.bin', line)
            codes = [c for c in re.split(r'[,;\s]+', line) if re.fullmatch(r'[A-Z0-9]{2}', c)]
            if bins and codes:
                table[_tok(codes[0], 4)] = _tok(bins[0], 80)
    if table:
        return table, 'lens_id_configuration.csv on the Jetson'
    return ({v['code']: f'ISX031_STURDeCAM31_{v["version"]}.bin' for v in LENS_TYPES.values()},
            LENS_TYPES['wide']['source'])


def firmware_files(rep: Report) -> list:
    return [{'path': _tok(m.group(1), 200), 'bytes': int(m.group(2)) if m.group(2) else None}
            for m in re.finditer(r'^file (\S+)(?: (\d+))?\s*$', rep.text('firmware'), re.M)]


def _lens_of_version(v) -> str:
    for kind, d in LENS_TYPES.items():
        if v and d['version'] == v:
            return kind
    return ''


def _bin_version(name) -> str:
    m = re.search(r'(\d+\.\d+\.\d+\.\d+)\.bin', str(name or ''))
    return m.group(1) if m else ''


def cameras(rep: Report, codes: dict | None = None) -> tuple:
    """(the cameras the kernel log names by bus address, the probe-error lines). A camera:
    {'client': '9-0043', 'bus': 9, 'addr': 0x43, 'bootdata', 'serial', 'code', 'firmware', 'bin', 'lens' (wide /
    narrow / ''), 'lens_from', 'placeholder', 'where': [log names], 'lines': [evidence]}."""
    codes = codes if codes is not None else lens_codes(rep)[0]
    cams, errors = {}, []
    for sec, where in _kernlog_sections(rep):
        last, gap = None, 0
        for line in rep.sections[sec].splitlines():
            line = line.strip()
            if not line:
                continue
            m = _CLIENT.search(line)
            low = line.lower()
            if _ERR_WHO.search(line) and _ERR.search(line):
                errors.append({'line': line[:300], 'where': where})
            if m and re.search(r'max9\d{3,4}|deser|serializer', low) and 'isx031' not in low:
                last = None                          # a deserializer's or serializer's own line: not a camera
                continue
            if m:
                last, gap = (int(m.group(1)), int(m.group(2), 16)), 0
            else:
                gap += 1
                if gap > 4:
                    last = None
            if last is None or not re.search(r'isx031|bootdata|boot data|serial|firmware|lens', low):
                continue
            if m is None and not re.search(r'bootdata|boot data|serial|firmware version|lens', low):
                continue
            c = cams.setdefault(last, {'client': f'{last[0]}-{last[1]:04x}', 'bus': last[0], 'addr': last[1],
                                       'bootdata': '', 'serial': '', 'code': '', 'firmware': '', 'bin': '',
                                       'where': [], 'lines': []})
            if where not in c['where']:
                c['where'].append(where)
            hit = False
            v = re.search(r'boot\s*data\s*version\W*(\d+(?:\.\d+){1,3})', line, re.I)
            if v:
                c['bootdata'], hit = _tok(v.group(1), 20), True
            v = re.search(r'serial(?: number| no\.?)?\W{0,3}(?:is\W{0,3})?([A-Za-z0-9]{2}-[\w-]{4,40})', line, re.I)
            if v:
                c['serial'], hit = _tok(v.group(1), 48), True
                s = c['serial']
                if len(s) >= 9 and re.fullmatch(r'[A-Z0-9]{2}', s[7:9]):
                    c['code'] = s[7:9]
            v = re.search(r'firmware version\W*([A-Za-z0-9]{8,64})', line, re.I)
            if v:
                c['firmware'], hit = _tok(v.group(1), 64), True
            v = re.search(r'([\w-]*isx031[\w.-]*\.bin)', line, re.I)
            if v:
                c['bin'], hit = _tok(v.group(1), 80), True
            v = re.search(r'lens\s*id\W*([A-Z0-9]{2})\b', line)
            if v:
                c['code'], hit = v.group(1), True
            if (hit or m) and len(c['lines']) < 12 and f'{where}: {line[:300]}' not in c['lines']:
                c['lines'].append(f'{where}: {line[:300]}')
    out = []
    for key in sorted(cams):
        c = cams[key]
        lens, frm = '', ''
        if c['code'] and c['code'] in codes:
            lens, frm = _lens_of_version(_bin_version(codes[c['code']])), f'lens id {c["code"]} → {codes[c["code"]]}'
        if not lens and c['bin']:
            lens, frm = _lens_of_version(_bin_version(c['bin'])), f'firmware file {c["bin"]}'
        if not lens and c['bootdata']:
            lens, frm = _lens_of_version(c['bootdata']), f'ISP boot data version {c["bootdata"]}'
        c['lens'], c['lens_from'] = lens, (frm if lens else '')
        bd = _lens_of_version(c['bootdata'])
        c['conflict'] = bool(lens and bd and bd != lens)
        c['placeholder'] = bool(re.search(r'dummy|0{6,}|x{6,}', c['serial'], re.I)) if c['serial'] else False
        out.append(c)
    return out, errors


def release_info(rep: Report) -> dict:
    t = rep.text('release')
    m = re.search(r'#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)', t)
    l4t = f'{m.group(1)}.{m.group(2)}' if m else ''
    jp = re.search(r'^nvidia-jetpack (\S+)', t, re.M)
    folders = [_tok(x, 80) for x in re.findall(r'^folder (.+)$', rep.text('econ_release'), re.M)][:12]
    return {'l4t': _tok(l4t, 20), 'jetpack': _tok(jp.group(1), 40) if jp else '', 'econ_folders': folders}


def apt_state(rep: Report) -> dict:
    """{'read': bool, 'held': [packages], 'kernel_packages': [{'name', 'version'}]}."""
    t = rep.sections.get('apt')
    if t is None:
        return {'read': False, 'held': [], 'kernel_packages': []}
    held, pk, part = [], [], ''
    for line in t.splitlines():
        s = line.strip()
        if s.startswith('--- '):
            part = s[4:]
            continue
        if not s:
            continue
        if part == 'held' and re.fullmatch(r'[\w.+:-]+', s):
            held.append(_tok(s, 80))
        elif part == 'kernel packages':
            f = s.split()
            if len(f) >= 2 and (len(f) < 3 or f[2].startswith('i') or f[2].startswith('h')):
                pk.append({'name': _tok(f[0], 80), 'version': _tok(f[1], 60)})
    return {'read': '--- held' in t or '--- kernel packages' in t, 'held': held, 'kernel_packages': pk}


# =========================================================================== findings
def _finding(fid, title, verdict, severity, message, evidence=(), fix='', commands=()):
    return {'id': fid, 'title': title, 'verdict': verdict, 'severity': severity if verdict == 'problem' else
            ('note' if verdict == 'unknown' else ''), 'message': message,
            'evidence': [str(e)[:300] for e in evidence][:MAX_EVIDENCE], 'fix': fix, 'commands': list(commands),
            'blocking': verdict == 'problem' and severity == 'blocking'}


@dataclass
class JetsonCheck:
    """What a report says: its facts, the findings (worst first) and the cameras the driver saw."""
    report: Report
    kernel: str = ''
    facts: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    cameras: list = field(default_factory=list)

    @property
    def blocking(self) -> list:
        return [f for f in self.findings if f['blocking']]

    def finding(self, fid):
        return next((f for f in self.findings if f['id'] == fid), None)


def _rebuild_notes(rep: Report) -> list:
    """File names in the report's notes that look like the owner's rebuild notes."""
    out = []
    for m in re.finditer(r'[\w./-]*rebuild[\w.-]*\.(?:md|txt|sh)', rep.all_text(), re.I):
        n = _tok(os.path.basename(m.group(0)), 80)
        if n and n not in out:
            out.append(n)
    return out[:4]


def _hold_command(apt: dict, kernel: str) -> str:
    names = [p['name'] for p in apt['kernel_packages']
             if re.search(r'l4t-kernel|linux-image|linux-modules|linux-headers', p['name'])
             and (not re.search(r'\d+\.\d+', p['name']) or (kernel and kernel in p['name']))]
    if names:
        return 'sudo apt-mark hold ' + ' '.join(sorted(set(names))[:8])
    return ('sudo apt-mark hold <the kernel packages> (list them with: dpkg -l | grep -E '
            '"linux-image|linux-modules|l4t-kernel")')


def check(src) -> JetsonCheck:
    """The findings of a report (a path, text or a Report): see the module's notes."""
    rep = load(src)
    res = JetsonCheck(rep)
    F = res.findings
    kernel, kev = running_kernel(rep)
    res.kernel = kernel
    mods = module_files(rep)
    vms = vermagics(rep)
    loaded, lsmod_read = loaded_modules(rep)
    default, entries = boot_entries(rep)
    nodes, dt_read = dt_nodes(rep)
    devs, video_known = video_devices(rep)
    codes, codes_from = lens_codes(rep)
    cams, errors = cameras(rep, codes)
    res.cameras = cams
    fw = firmware_files(rep)
    rel = release_info(rep)
    apt = apt_state(rep)
    boots = boot_kernels(rep)
    notes = _rebuild_notes(rep)
    by_kernel: dict = {}
    for m in mods:
        by_kernel.setdefault(m['kernel'], []).append(m['name'])
    res.facts = {'kernel': kernel, 'modules': mods, 'module_kernels': sorted(by_kernel), 'vermagic': vms,
                 'loaded': loaded, 'boot_default': default, 'boot_entries': [e.to_dict() for e in entries],
                 'dt_nodes': nodes, 'video': devs, 'firmware_files': fw, 'lens_codes': codes,
                 'lens_codes_from': codes_from, 'release': rel, 'apt': apt, 'boot_kernels': boots,
                 'report': {'kind': rep.kind, 'name': _tok(rep.name, 80), 'sections': sorted(rep.sections),
                            'notes': list(rep.notes)}}

    # ---- 1. the driver against the running kernel
    hold = _hold_command(apt, kernel)
    see = (' Your notes: ' + ', '.join(notes) + '.') if notes else ''
    if not kernel:
        F.append(_finding('driver_kernel', 'Driver and kernel', 'unknown', '',
                          'The report does not say which kernel runs, so the driver cannot be checked against it.',
                          fix='Run the script on the Jetson and load its report.json.'))
    elif not mods and 'modules' not in rep.sections:
        F.append(_finding('driver_kernel', 'Driver and kernel', 'unknown', '',
                          f'The report does not list the kernel modules folders; the Jetson runs {kernel}.', [kev]))
    elif not mods:
        F.append(_finding('driver_kernel', 'Driver and kernel', 'problem', 'blocking',
                          f'No e-con camera module (isx031, max929x, max96712, mcu_pwm) is installed under any '
                          f'kernel\'s updates folder; the Jetson runs {kernel}.',
                          [kev] + [f'kernels with a modules folder: {", ".join(kernels_present(rep)) or "none listed"}'],
                          fix=f'Install e-con\'s driver for {kernel}: build it from the release package\'s Kernel/ '
                              f'patches for this kernel (or run the package\'s install script) so that isx031_camera.ko'
                              f' lands in /usr/lib/modules/{kernel}/updates/.{see}'))
    elif kernel not in by_kernel:
        other = sorted(by_kernel)
        ev = [kev] + [m['path'] for m in mods][:5]
        F.append(_finding('driver_kernel', 'Driver built for another kernel', 'problem', 'blocking',
                          f'e-con\'s camera driver ({", ".join(sorted({n for k in other for n in by_kernel[k]}))}) '
                          f'is installed only for {", ".join(other)}; the Jetson runs {kernel}, which has none, so '
                          f'no camera driver loads.',
                          ev,
                          fix=(f'Either rebuild e-con\'s driver for {kernel} (the release package\'s Kernel/ patches '
                               f'against this kernel\'s sources, then install the modules under /usr/lib/modules/'
                               f'{kernel}/updates/ and run depmod), or boot the kernel it was built for '
                               f'({other[0]}). Then hold the kernel packages so an update cannot replace the kernel '
                               f'again: run "{hold}" yourself (Vantage never runs it).{see}'),
                          commands=[hold]))
    else:
        bad = [v for v in vms if v['vermagic'] != kernel and kernel in v['file']]
        if bad:
            F.append(_finding('driver_kernel', 'Driver built for another kernel', 'problem', 'blocking',
                              f'The module under {kernel}\'s folder was built for {bad[0]["vermagic"]} (its '
                              f'vermagic): the kernel refuses it.',
                              [kev] + [f'{v["file"]}: vermagic {v["vermagic"]}' for v in bad],
                              fix=f'Rebuild e-con\'s driver against {kernel}\'s sources and install it again.{see}',
                              commands=[hold]))
        else:
            F.append(_finding('driver_kernel', 'Driver and kernel', 'pass', '',
                              f'e-con\'s modules are installed for the running kernel {kernel}.',
                              [kev] + [m['path'] for m in mods if m['kernel'] == kernel][:4]))

    # ---- 2. the boot entry and the camera overlay
    dflt = next((e for e in entries if e.label == default), entries[0] if entries and not default else None)
    with_cam = [e for e in entries if e.camera]
    if not entries:
        F.append(_finding('boot_overlay', 'Camera overlay in the boot entry', 'unknown', '',
                          'The report has no boot entries of /boot/extlinux/extlinux.conf.'))
    elif dflt is not None and dflt.camera:
        F.append(_finding('boot_overlay', 'Camera overlay in the boot entry', 'pass', '',
                          f'The default boot entry "{dflt.label}" loads the camera device tree '
                          f'({", ".join(dflt.camera)}).', [f'DEFAULT {default}'] + dflt.lines))
    elif with_cam:
        o = with_cam[0]
        copy = [ln for ln in o.lines if ln.startswith(('FDT ', 'OVERLAYS '))]
        name = dflt.label if dflt is not None else default or '(none)'
        same = dflt is not None and dflt.linux and dflt.linux == o.linux
        F.append(_finding('boot_overlay', 'Default boot entry without the camera overlay', 'problem', 'blocking',
                          f'The default boot entry "{name}" has no camera FDT or overlay; the entry "{o.label}" has '
                          f'them ({", ".join(o.camera)}) but is not the default, so the cameras are not in the device '
                          f'tree that boots.',
                          [f'DEFAULT {default}'] + (dflt.lines if dflt is not None else []) + o.lines,
                          fix=(f'In /boot/extlinux/extlinux.conf (as root, after a copy: sudo cp '
                               f'/boot/extlinux/extlinux.conf /boot/extlinux/extlinux.conf.bak) either change '
                               f'"DEFAULT {name}" to "DEFAULT {o.label}"'
                               + ('' if same or dflt is None else f' (check that its LINUX line, {o.linux}, is the '
                                  f'kernel you want)')
                               + f', or copy these lines from "{o.label}" into the "{name}" entry: '
                               + ' / '.join(copy) + '. Vantage shows the lines; it never edits the file.'),
                          commands=copy))
    else:
        in_dt = bool(nodes)
        F.append(_finding('boot_overlay', 'Camera overlay in the boot entry', 'pass' if in_dt else 'problem',
                          'blocking', 'No boot entry names a camera FDT or overlay' + (
                              '; the cameras are in the device tree all the same (built into the base DTB).' if in_dt
                              else ', and the device tree has no isx031 node.'),
                          [f'DEFAULT {default}'] + [ln for e in entries for ln in e.lines][:6],
                          fix='' if in_dt else ('Add e-con\'s camera overlay (tegra234-…-camera-overlay_ecam_isx031.'
                                                'dtbo from the release package, in /boot) to the default entry with '
                                                'an OVERLAYS line, or set it up with jetson-io, then boot again.')))

    # ---- 3. device tree
    if not dt_read:
        F.append(_finding('device_tree', 'Camera nodes in the device tree', 'unknown', '',
                          'The report does not list /proc/device-tree.'))
    elif not nodes:
        F.append(_finding('device_tree', 'Camera nodes in the device tree', 'problem', 'blocking',
                          'The running device tree has no isx031 node: the kernel does not know the cameras are there.',
                          [rep.sections.get('devicetree', '').strip()[:200] or 'no node listed'],
                          fix='Boot an entry that loads the camera FDT or overlay (see the boot entry finding).'))
    else:
        off = [n for n in nodes if n['status'] and n['status'] not in ('okay', 'ok')]
        F.append(_finding('device_tree', 'Camera nodes in the device tree', 'problem' if off and len(off) == len(
            nodes) else 'pass', 'blocking', f'{len(nodes)} isx031 node{"s" if len(nodes) != 1 else ""} in the device '
                          f'tree' + (f', {len(off)} disabled' if off else '') + '.',
                          [f'{n["path"]} status={n["status"] or "?"}' for n in nodes]))

    # ---- 4. modules loaded
    if not lsmod_read:
        F.append(_finding('modules_loaded', 'Camera modules loaded', 'unknown', '',
                          'The report does not list the loaded modules.'))
    elif loaded:
        F.append(_finding('modules_loaded', 'Camera modules loaded', 'pass', '',
                          f'Loaded: {", ".join(loaded)}.', [f'/proc/modules: {n}' for n in loaded]))
    else:
        why = ('the driver is not built for this kernel' if F[0]['id'] == 'driver_kernel' and F[0]['blocking'] else
               'the device tree has no camera node' if dt_read and not nodes else 'see the kernel log')
        F.append(_finding('modules_loaded', 'Camera modules not loaded', 'problem', 'blocking',
                          f'No isx031, max929x, max96712 or mcu_pwm module is loaded ({why}).',
                          [_line_of(rep.sections['lsmod'], 0) if 'lsmod' in rep.sections else
                           'the notes say the module is not loaded'],
                          fix='Fix the findings above; the modules load at boot once the driver matches the kernel '
                              'and the device tree has the cameras. Nothing needs loading by hand.'))

    # ---- 5. video devices
    if not video_known:
        F.append(_finding('video', 'Video devices', 'unknown', '', 'The report does not list /dev/video*.'))
    elif devs:
        F.append(_finding('video', 'Video devices', 'pass', '', f'{len(devs)} video device{"s" if len(devs) != 1 else ""}'
                          f': {", ".join(devs)}.', devs))
    else:
        F.append(_finding('video', 'No video devices', 'problem', 'blocking',
                          'There is no /dev/video*: no camera is registered with V4L2.',
                          [ln for ln in (rep.sections.get('video') or '').splitlines() if ln.strip()][:2],
                          fix='It follows from the findings above: once the driver loads and probes the cameras, '
                              'one /dev/videoN appears per camera.'))

    # ---- 6. probe errors
    logs = _kernlog_sections(rep)
    if not logs:
        F.append(_finding('probe_errors', 'Kernel log', 'unknown', '',
                          'The report has no kernel log lines (journalctl, kern.log and dmesg could not be read: '
                          'add your user to the adm group, or run the script with sudo).'))
    elif errors:
        F.append(_finding('probe_errors', 'Deserializer or camera errors in the kernel log', 'problem', 'warning',
                          f'{len(errors)} error line{"s" if len(errors) != 1 else ""} from the cameras or '
                          f'deserializers in the kernel log.', [f'{e["where"]}: {e["line"]}' for e in errors],
                          fix='Read the lines: a timeout or -121 on a camera address is usually its cable, power or '
                              'the deserializer link (a loose FAKRA connector, the wrong port).'))
    else:
        F.append(_finding('probe_errors', 'Deserializer or camera errors in the kernel log', 'pass', '',
                          'No error line from the cameras or deserializers in the kernel log ('
                          + ', '.join(w for _, w in logs) + ').'))

    # ---- 7. the cameras the driver saw
    if cams:
        wide = sum(1 for c in cams if c['lens'] == 'wide')
        narrow = sum(1 for c in cams if c['lens'] == 'narrow')
        unknown = [c['client'] for c in cams if not c['lens']]
        where = sorted({w for c in cams for w in c['where']})
        kern_note = ''
        if 'previous boot' in where and 'current boot' not in where and boots.get('kernlog_previous'):
            kern_note = f' (the previous boot, on {boots["kernlog_previous"]})'
        F.append(_finding('cameras_seen', 'Cameras the driver saw', 'pass' if not unknown else 'unknown', '',
                          f'{len(cams)} camera{"s" if len(cams) != 1 else ""} in the kernel log{kern_note}: {wide} '
                          f'wide (H05R2), {narrow} narrow (H03R2)' + (f', {len(unknown)} of unknown lens '
                                                                      f'({", ".join(unknown)})' if unknown else '')
                          + '.', [f'{c["client"]}: ' + ', '.join(x for x in (
                              c['lens'] and f'{c["lens"]} ({c["lens_from"]})', c['bootdata'] and f'boot data '
                              f'{c["bootdata"]}', c['serial'] and f'serial {c["serial"]}', c['firmware'] and
                              f'firmware {c["firmware"]}') if x) for c in cams]))
        conf = [c for c in cams if c['conflict']]
        if conf:
            F.append(_finding('lens_conflict', 'Lens id and boot data disagree', 'problem', 'warning',
                              'For ' + ', '.join(c['client'] for c in conf) + ' the lens id and the ISP boot data '
                              'version name different lenses: the module may have been fitted with another lens, or '
                              'its firmware loaded for the wrong one.',
                              [ln for c in conf for ln in c['lines']][:MAX_EVIDENCE],
                              fix='Check the lens on that unit and the firmware file the driver loads for its lens id.'))
        ph = [c for c in cams if c['placeholder']]
        if ph:
            F.append(_finding('serials', 'Placeholder serial numbers', 'unknown', '',
                              f'{len(ph)} camera{"s" if len(ph) != 1 else ""} report a serial the driver made up '
                              f'({ph[0]["serial"]}): the units cannot be told apart by serial number.',
                              [f'{c["client"]}: serial {c["serial"]}' for c in ph],
                              fix='Tell the units apart by the camera labels Vantage prints (one per camera), or by '
                                  'their port.'))
    elif logs:
        F.append(_finding('cameras_seen', 'Cameras the driver saw', 'problem', 'warning',
                          'The kernel log names no camera by its bus address (no isx031 line with an address such '
                          'as 9-0043).', fix='The driver did not probe: see the findings above.'))

    # ---- 8. firmware files
    if fw or 'firmware' in rep.sections:
        need = sorted({codes[c['code']] for c in cams if c['code'] in codes}) or sorted(
            {codes[d['code']] for d in LENS_TYPES.values() if d['code'] in codes})
        have_names = {os.path.basename(f['path']) for f in fw}
        missing = [b for b in need if b not in have_names]
        csv_ok = any('lens_id_configuration' in f['path'] for f in fw)
        if missing or not csv_ok:
            F.append(_finding('firmware', 'ISX031 firmware files', 'problem', 'blocking' if cams else 'warning',
                              'Missing in the firmware folder: ' + ', '.join(
                                  missing + ([] if csv_ok else ['lens_id_configuration.csv'])) + '.',
                              [f['path'] for f in fw] or ['no isx031 file listed'],
                              fix='Copy the firmware files from e-con\'s release package to /usr/lib/firmware '
                                  '(the package\'s install script does it).'))
        else:
            F.append(_finding('firmware', 'ISX031 firmware files', 'pass', '',
                              f'The firmware for every lens id is there ({", ".join(need)}), with '
                              f'lens_id_configuration.csv.', [f['path'] for f in fw]))

    # ---- 9. the kernel's apt hold
    if apt['read']:
        kp = [p['name'] for p in apt['kernel_packages']]
        held = [h for h in apt['held'] if re.search(r'kernel|linux-image|linux-modules', h)]
        if held:
            F.append(_finding('apt_hold', 'Kernel packages held', 'pass', '',
                              f'Held: {", ".join(held)}: an update leaves the kernel alone.', held))
        else:
            F.append(_finding('apt_hold', 'Kernel packages not held', 'problem', 'warning',
                              'No kernel package is held: the next apt upgrade can install a newer kernel, which '
                              'e-con\'s driver is not built for (as happened here).' if F[0]['blocking'] else
                              'No kernel package is held: the next apt upgrade can install a kernel e-con\'s driver '
                              'is not built for.', kp[:6],
                              fix=f'Once the cameras work, run "{hold}" yourself (Vantage never runs it); '
                                  f'"sudo apt-mark unhold" the same packages before a planned kernel update.',
                              commands=[hold]))

    # ---- 10. release
    if rel['econ_folders'] or rel['l4t']:
        F.append(_finding('release', 'L4T and e-con release', 'pass', '',
                          (f'L4T {rel["l4t"]}' if rel['l4t'] else 'L4T not stated')
                          + (f', JetPack {rel["jetpack"]}' if rel['jetpack'] else '')
                          + (f'; e-con folders: {", ".join(rel["econ_folders"][:4])}' if rel['econ_folders'] else '')
                          + '. Check that the release package is the one for this L4T.',
                          [f'folder {f}' for f in rel['econ_folders']]))
    order = {'problem': 0, 'unknown': 1, 'pass': 2}
    sev = {'blocking': 0, 'warning': 1, 'note': 2, '': 3}
    F.sort(key=lambda f: (order[f['verdict']], sev.get(f['severity'], 3)))
    return res


def parse_report(src) -> JetsonCheck:
    """The findings of a report: a path (report.json, report.txt, its folder, a folder of notes) or its text."""
    return check(src)


# =========================================================================== against the plan
def _planned_kind(project, cam) -> str:
    lens = project.nominal_lens_for(cam)
    for kind, d in LENS_TYPES.items():
        if lens.id == d['lens_id']:
            return kind
    lab = str(getattr(lens, 'label', '') or '').lower()
    return lab if lab in LENS_TYPES else 'other'


def port_map(project, res: JetsonCheck, variant=None, addr_base: int = ADDR_BASE) -> dict:
    """The cameras the driver saw on the project's ports against the planned cameras of the variant.
    {'rows': [...], 'deserializers': [...], 'issues': [...], 'assumption': MAP_ASSUMPTION}. A row: {'port',
    'deserializer', 'link', 'client', 'found' (wide / narrow / '' / None: nothing seen), 'planned' (tag or ''),
    'planned_lens', 'planned_kind', 'status' (match / mismatch / not planned / not seen / unknown lens / no port)}.
    An issue: {'severity', 'message', 'fix', 'edit': [{'camera': tag, 'set': {field: value}}]} (an edit the user
    applies; nothing is changed here)."""
    from . import platforms as PL
    lay = PL.layout(project)
    v = variant or project.variant
    planned = {c.port: c for c in v.cameras if c.port}
    buses = sorted({c['bus'] for c in res.cameras})
    rows, seen_ports = [], set()
    for c in sorted(res.cameras, key=lambda c: (c['bus'], c['addr'])):
        bi = buses.index(c['bus'])
        b = lay.boards[bi] if bi < len(lay.boards) else None
        link = c['addr'] - addr_base + 1
        port = b.first + link - 1 if b is not None and 1 <= link <= len(b.ports) else None
        cam = planned.get(port) if port else None
        kind = _planned_kind(project, cam) if cam is not None else ''
        if port is None:
            status = 'no port'
        elif cam is None:
            status = 'not planned'
        elif not c['lens']:
            status = 'unknown lens'
        else:
            status = 'match' if kind == c['lens'] else 'mismatch'
        if port:
            seen_ports.add(port)
        rows.append({'port': port, 'deserializer': lay.title(b) if b is not None else '', 'link': link,
                     'client': c['client'], 'found': c['lens'], 'found_from': c.get('lens_from', ''),
                     'planned': cam.tag if cam is not None else '', 'planned_uid': cam.uid if cam is not None else '',
                     'planned_lens': project.nominal_lens_for(cam).name if cam is not None else '',
                     'planned_kind': kind, 'status': status})
    for port in sorted(planned):
        if port in seen_ports:
            continue
        cam = planned[port]
        b = lay.board_of(port)
        rows.append({'port': port, 'deserializer': lay.title(b) if b is not None else '',
                     'link': port - b.first + 1 if b is not None else None, 'client': '', 'found': None,
                     'found_from': '', 'planned': cam.tag, 'planned_uid': cam.uid,
                     'planned_lens': project.nominal_lens_for(cam).name, 'planned_kind': _planned_kind(project, cam),
                     'status': 'not seen'})
    rows.sort(key=lambda r: (r['port'] is None, r['port'] or 0, r['client']))
    issues = _map_issues(rows, bool(res.cameras))
    desers = []
    for b in lay.boards:
        rs = [r for r in rows if r['port'] in b.ports]
        desers.append({'deserializer': lay.title(b), 'ports': b.ports_text,
                       'found': {k: sum(1 for r in rs if r['found'] == k) for k in LENS_TYPES},
                       'planned': {k: sum(1 for r in rs if r['planned'] and r['planned_kind'] == k) for k in
                                   LENS_TYPES}})
    return {'variant': v.name, 'rows': rows, 'deserializers': desers, 'issues': issues,
            'assumption': MAP_ASSUMPTION, 'cameras_seen': len(res.cameras)}


def _map_issues(rows, any_seen) -> list:
    out = []
    mism = [r for r in rows if r['status'] == 'mismatch']
    used = set()
    # two cameras whose cables are crossed: one swap fixes both. Pairs on one deserializer first, then the nearest
    # ports (a heuristic: with more than two mismatches the pairing is a guess, and each pair is offered as one)
    pairs = sorted(((a, b) for i, a in enumerate(mism) for b in mism[i + 1:]
                    if a['found'] == b['planned_kind'] and b['found'] == a['planned_kind']),
                   key=lambda ab: (ab[0]['deserializer'] != ab[1]['deserializer'], abs(ab[0]['port'] - ab[1]['port']),
                                   ab[0]['port']))
    for a, b in pairs:
        if id(a) in used or id(b) in used:
            continue
        used.update((id(a), id(b)))
        out.append({'severity': 'warning', 'kind': 'swap',
                    'message': f'Ports {a["port"]} and {b["port"]} look crossed: the plan has {a["planned"]} '
                               f'({a["planned_lens"]}) on {a["port"]} and {b["planned"]} ({b["planned_lens"]}) '
                               f'on {b["port"]}; the Jetson found a {a["found"]} camera on {a["port"]} and a '
                               f'{b["found"]} one on {b["port"]}.',
                    'fix': f'Swap the two cables on the Jetson, or swap the ports of {a["planned"]} and '
                           f'{b["planned"]} in the plan (Inspector ▸ Camera ▸ Port).',
                    'edit': [{'camera': a['planned'], 'set': {'port': b['port']}},
                             {'camera': b['planned'], 'set': {'port': a['port']}}]})
    for r in mism:
        if id(r) in used:
            continue
        lt = LENS_TYPES[r['found']]
        out.append({'severity': 'warning', 'kind': 'lens',
                    'message': f'Port {r["port"]} (deserializer {r["deserializer"]}, link {r["link"]}): the plan has '
                               f'{r["planned"]} with {r["planned_lens"]} ({r["planned_kind"]}); the Jetson found a '
                               f'{r["found"]} ({lt["name"]}) camera at {r["client"]}.',
                    'fix': f'If the hardware is right, set {r["planned"]}\'s lens to {lt["name"]} (Inspector ▸ Camera '
                           f'▸ Lens); if the plan is right, put a {r["planned_kind"]} camera on port {r["port"]}.',
                    'edit': [{'camera': r['planned'], 'set': {'lens_id': lt['lens_id']}}]})
    for r in rows:
        if r['status'] == 'not planned' and r['found']:
            out.append({'severity': 'note', 'kind': 'unplanned',
                        'message': f'The Jetson has a {r["found"]} camera on port {r["port"]} ({r["client"]}) where '
                                   f'the plan has none.',
                        'fix': f'Give a camera of the plan port {r["port"]} (Inspector ▸ Camera ▸ Port), or check '
                               f'the cable.', 'edit': []})
        elif r['status'] == 'not seen' and any_seen:
            out.append({'severity': 'warning', 'kind': 'missing',
                        'message': f'{r["planned"]} is planned on port {r["port"]} (deserializer {r["deserializer"]}),'
                                   f' but the kernel log names no camera there.',
                        'fix': 'Check its cable, power and connector, and that the plan has its port right.',
                        'edit': []})
        elif r['status'] == 'no port':
            out.append({'severity': 'note', 'kind': 'no_port',
                        'message': f'The camera at {r["client"]} falls outside the project\'s ports (link {r["link"]}'
                                   f' of a deserializer the compute units do not have).',
                        'fix': 'Check the compute platform on Analysis ▸ Compute and links.', 'edit': []})
    return out


def apply_edit(project, edit, variant=None) -> list:
    """Apply an issue's edit ([{'camera': tag, 'set': {field: value}}]) to the variant (default the active one); the
    lines changed. Only a camera's lens_id and port are set. ValueError for an unknown camera or field."""
    v = variant or project.variant
    lines = []
    for e in edit or []:
        cam = next((c for c in v.cameras if c.tag == e.get('camera')), None)
        if cam is None:
            raise ValueError(f'no camera {e.get("camera")!r} in {v.name}')
        for k, val in (e.get('set') or {}).items():
            if k == 'lens_id':
                if val not in project.lenses:
                    raise ValueError(f'no lens {val!r} in the project')
                cam.lens_id = val
            elif k == 'port':
                cam.port = int(val)
            else:
                raise ValueError(f'{k}: only lens_id and port are set from the Jetson check')
            lines.append(f'{cam.tag}: {k} → {val}')
    return lines


# =========================================================================== documents
def summary(res, project=None) -> dict:
    """The check in brief, without free text from the report (its evidence lines go out fenced, by the tool). res: a
    JetsonCheck, or the Jetson check page's result {'check', 'map'}."""
    if isinstance(res, dict) and isinstance(res.get('check'), JetsonCheck):
        out = summary(res['check'])
        pm = res.get('map') or {}
        out['port_map'] = {k: pm.get(k) for k in ('variant', 'rows', 'issues', 'assumption')}
        return out
    out = {'kernel': res.kernel, 'blocking': len(res.blocking),
           'findings': [{'severity': 'serious' if f['blocking'] else 'warning', 'message': f'{f["title"]}: '
                         f'{f["message"]}'} for f in res.findings if f['verdict'] == 'problem'],
           'verdicts': [{k: f[k] for k in ('id', 'title', 'verdict', 'severity', 'message', 'fix', 'commands')}
                        for f in res.findings],
           'cameras': [{k: c[k] for k in ('client', 'lens', 'lens_from', 'bootdata', 'serial', 'firmware',
                                          'placeholder', 'where')} for c in res.cameras],
           'boot': {'default': res.facts.get('boot_default', ''), 'entries': res.facts.get('boot_entries', [])},
           'module_kernels': res.facts.get('module_kernels', [])}
    if project is not None:
        pm = port_map(project, res)
        out['port_map'] = {'rows': pm['rows'], 'issues': pm['issues'], 'assumption': pm['assumption']}
    return out


def to_doc(res: JetsonCheck, project=None) -> dict:
    doc = {'schema': SCHEMA, 'report': res.facts.get('report'), 'kernel': res.kernel, 'findings': res.findings,
           'cameras': res.cameras, 'facts': res.facts}
    if project is not None:
        doc['port_map'] = port_map(project, res)
    return doc


_MARK = {'pass': 'pass   ', 'problem': 'PROBLEM', 'unknown': 'unknown'}


def text(res: JetsonCheck, project=None) -> str:
    """The verdicts as plain text (the batch prints it)."""
    out = [f'Jetson check of {res.facts.get("report", {}).get("name") or "the report"}: running kernel '
           f'{res.kernel or "unknown"}; {len(res.blocking)} blocking problem{"s" if len(res.blocking) != 1 else ""}.']
    for f in res.findings:
        out.append(f'{_MARK[f["verdict"]]}  {f["title"]}: {f["message"]}')
        for e in f['evidence'][:4]:
            out.append(f'           | {e}')
        if f['fix'] and f['verdict'] != 'pass':
            out.append(f'           fix: {f["fix"]}')
    if project is not None:
        pm = port_map(project, res)
        out.append('')
        out.append(f'Ports of {pm["variant"]} against what the Jetson found ({pm["cameras_seen"]} cameras seen):')
        for r in pm['rows']:
            out.append(f'  port {r["port"] if r["port"] else "?":>3}  {r["deserializer"]:<4} {r["client"] or "—":<8} '
                       f'found {r["found"] or ("—" if r["found"] is None else "?"):<7} planned '
                       f'{(r["planned"] + " " + r["planned_lens"]).strip() or "—":<12} {r["status"]}')
        for i in pm['issues']:
            out.append(f'  {i["severity"]}: {i["message"]} Fix: {i["fix"]}')
        if pm['rows']:
            out.append(f'  ({pm["assumption"]})')
    return '\n'.join(out) + '\n'


def export(res: JetsonCheck, project, out_dir) -> list:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    p = os.path.join(out_dir, 'jetson_check.json')
    with open(p, 'w', encoding='utf-8') as fh:
        json.dump(to_doc(res, project), fh, indent=1, ensure_ascii=False)
    paths.append(p)
    p = os.path.join(out_dir, 'jetson_check.txt')
    with open(p, 'w', encoding='utf-8') as fh:
        fh.write(text(res, project))
    paths.append(p)
    return paths


# =========================================================================== batch
def batch_script(project, eng, args, helpers) -> int:
    """`--jetson-script PATH`: write the read-only script (a folder gets vantage-jetson-check.sh). Exit 0; 4 when it
    cannot be written."""
    try:
        path = write_script(args.jetson_script)
    except OSError as e:
        print(f'jetson script: {e.strerror or e}', file=sys.stderr)
        return 4
    print(path)
    return 0


def batch_report(project, eng, args, helpers) -> int:
    """`--jetson-report PATH`: print the verdicts (and, with a project, its ports against what the Jetson found). Exit
    1 when a blocking problem is found, 4 when the report cannot be read, else 0."""
    try:
        res = check(args.jetson_report)
    except (OSError, ValueError) as e:
        print(f'jetson report: {getattr(e, "strerror", None) or e}', file=sys.stderr)
        return 4
    print(text(res, project), end='')
    return 3 if res.blocking else 0          # 3: a fault found (batchrun.EXIT), 1 stays "an error"


def batch(project, eng, args, helpers) -> int:
    """Both options, as given (the batch runs them without a project too)."""
    code = 0
    if getattr(args, 'jetson_script', None):
        code = max(code, batch_script(project, eng, args, helpers))
    if getattr(args, 'jetson_report', None):
        code = max(code, batch_report(project, eng, args, helpers))
    return code
