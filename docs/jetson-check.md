# Jetson check

Why the GMSL cameras of a Jetson with e-con's camera driver are not there, worked out from a report the Jetson writes
about itself. Vantage never connects to the Jetson and runs nothing on it: it writes a **read-only script**, you run
the script on the Jetson, and Vantage reads the report it leaves. Every fix is text and commands for you to run.

The code is `vantage/core/jetson_check.py`; the page is **Calibrate ▸ Jetson check…**; the batch options are
`--jetson-script PATH` and `--jetson-report PATH` ([command-line.md](command-line.md)); the assistant's tool is
`check_jetson_report`.

## The script

**Save script…** (or `--jetson-script .`) writes `vantage-jetson-check.sh`. Copy it to the Jetson and run it as your
normal user:

```bash
bash vantage-jetson-check.sh            # or: bash vantage-jetson-check.sh OUTPUT_FOLDER
```

Root is not needed; with `sudo` the kernel log can be read where your user may not read it (a user in the `adm` group
can read it without). The script only reads, and the test suite checks it for this (no `insmod`, `modprobe`, `rmmod`,
no I²C tool, no `tee` into `/boot`, no `apt install`, no reboot, no network, no stream, and every `>` goes into its
own output folder):

| what | from |
|---|---|
| the running kernel | `uname -r` |
| e-con's modules | `/usr/lib/modules/*/updates` (isx031, max929x, max96712, mcu_pwm), each kernel's count of files there |
| loaded modules | `/proc/modules` (what `lsmod` shows) |
| the modules' build | `modinfo` of each module found, and the `vermagic` written in the file |
| the boot entries | `/boot/extlinux/extlinux.conf`: `DEFAULT` and each `LABEL`'s `LINUX`, `INITRD`, `FDT` and `OVERLAYS`. The `APPEND` lines (the kernel command line, which names your disks) are left out |
| device-tree files | the `.dtb`/`.dtbo` files in `/boot` that name the camera |
| the device tree | `/proc/device-tree`: the isx031 and deserializer nodes and their `status` |
| video devices | `/dev/video*`, `/dev/media*`, and `v4l2-ctl --info --list-formats-ext` of each (a query; nothing streams) |
| the kernel log | the lines about the cameras (isx031, the deserializers, boot data, serial, firmware, lens, `Linux version`) from `journalctl -k` for the current and the previous boot; else `/var/log/kern.log`; else `dmesg`. Host names are dropped |
| firmware | the ISX031 files in `/usr/lib/firmware` and `lens_id_configuration.csv` |
| the release | `/etc/nv_tegra_release`, the L4T and JetPack packages' versions, the names (not the paths) of e-con release folders under `/home`, `/opt` and `/usr/src` |
| the kernel's hold | `apt-mark showhold` and the installed kernel packages (`dpkg-query`) |

It writes `report.json` (schema `vantage.jetson_report/1`: each section's text) and the same as `report.txt` into a
new folder beside it (or OUTPUT_FOLDER). Bring either back and press **Load report…**; **Folder…** takes the folder.
A folder of your own notes and log excerpts (a `REPORT.md` with `kernlog…` and `modinfo…` text files, say) is read too,
as best it can: kernel names, module paths, boot-entry lines, `vermagic` lines and the kernel log's camera lines are
found wherever they are.

## The checks

Each check gives a verdict: **pass**, **problem** (blocking: the cameras cannot work until it is fixed; or a warning)
or **unknown** (the report does not say). The worst come first.

| check | problem when | the fix shown |
|---|---|---|
| Driver and kernel | e-con's modules are installed only under another kernel's `updates` folder than the running kernel's (both named), or a module under the running kernel's folder was built for another (`vermagic`), or none is installed | rebuild e-con's driver for the running kernel from the release package's `Kernel/` patches (and your rebuild notes, when the report names them), or boot the kernel it was built for; then hold the kernel packages with the `apt-mark hold` command shown, which you run |
| Camera overlay in the boot entry | the `DEFAULT` entry has no camera `FDT` or `OVERLAYS` while another entry has them (both named) | change `DEFAULT`, or copy the shown `FDT` / `OVERLAYS` lines into the default entry, after a backup. Vantage never edits the file |
| Camera nodes in the device tree | no isx031 node, or all of them disabled | boot an entry with the camera device tree |
| Camera modules loaded | no isx031, max929x, max96712 or mcu_pwm module loaded | follows from the checks above; nothing needs loading by hand |
| Video devices | no `/dev/video*` | follows from the checks above |
| Kernel log | error lines from the cameras or deserializers (a timeout, `-121`, a failed probe) | cable, power, connector, the port |
| Cameras the driver saw | the log names no camera by bus address | — (pass: per camera its address, lens, boot data, serial and firmware version) |
| Lens id and boot data disagree | a camera's lens id and its ISP boot data version name different lenses | check the lens and the firmware it loads |
| Placeholder serial numbers | (unknown) serials the driver made up, such as `D1-eECCFQ-DUMMY` | tell the units apart by label or port |
| ISX031 firmware files | a firmware file for a lens id seen, or `lens_id_configuration.csv`, is missing | copy them from the release package |
| Kernel packages held | no kernel package is held (a warning) | the `apt-mark hold` command, to run once the cameras work |
| L4T and e-con release | (information) the L4T and JetPack versions and the e-con folders found | check the package is the one for this L4T |

## The lens of each camera

A camera of the kernel log is named by its bus and address (`9-0043`). Its lens comes, in this order, from its **lens
id** (characters 8 and 9 of the serial the driver prints: `D1-eECCFQ-DUMMY` → `FQ`) looked up in the report's
`lens_id_configuration.csv`, from the firmware file the driver names, or from its **ISP boot data version**. The
fallback table, used when the report has no CSV, is from the owner's read-only survey of the Jetson (2026-11), not a
datasheet:

| lens id | firmware file | ISP boot data | lens | Vantage lens |
|---|---|---|---|---|
| FQ | `ISX031_STURDeCAM31_3.1.2.1.bin` | 3.1.2.1 | wide (Boowon) | H05R2 |
| FS | `ISX031_STURDeCAM31_3.1.1.3.bin` | 3.1.1.3 | narrow | H03R2 |

## The ports against the plan

The cameras the driver saw are put on the project's camera ports (the compute units and deserializers of
[compute-platforms.md](compute-platforms.md)) and compared with the planned cameras of the variant. **Assumed:** a
camera's deserializer is its bus in ascending order (the first bus with a camera is deserializer A of the first unit,
the next B), and its link is its address counted from 0x43 (0x43 = link 1 … 0x46 = link 4), as e-con's isx031 device
tree numbered them on the survey. Check one camera by unplugging it before trusting a port.

Each port gets a status: **match**, **mismatch** (the lens found is not the planned one), **not planned** (a camera
where the plan has none), **not seen** (a planned camera the log does not name; only said when the log names some
camera), **unknown lens** or **no port** (an address outside the project's ports). A mismatch is an issue with a
proposed edit: two mismatches that one swap explains (a wide camera planned where a narrow one is found and the
reverse; pairs on one deserializer first, then the nearest ports) are offered as a swap of the two planned ports;
another sets the planned lens to the one found. **Apply to plan** makes the edit as one undo step; nothing changes by
itself.

## Limits

- The report is what the Jetson said when the script ran: a fix is checked by running the script again.
- The port numbering from the bus address is assumed (above). A Jetson with another device tree numbers its cameras
  otherwise.
- The kernel log is searched by words; a driver that prints its lines differently may leave a camera's lens unknown.
- A folder of notes is read by patterns: what it does not state is **unknown**, not a pass.
- The report is untrusted input: files are read up to 8 MB each (24 MB a folder), nothing in it is run or unpickled,
  every value taken from it is a token of a strict pattern, and its lines reach a model only fenced as data.
