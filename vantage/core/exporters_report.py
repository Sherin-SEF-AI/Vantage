"""The report as HTML, and the text the documents share (split out of exporters.py in round 18; exporters.py
re-exports every name).

The report's page (_report_html, with one style sheet for browsers and one for Qt's rich text, which the PDF report
is laid out with), the image list it embeds, and the pieces the mount sheet prints as well: the conventions
paragraph, the camera table's rows and the tolerance lines. No Qt here: the HTML report is written without a
window system.
"""
from __future__ import annotations

import base64
import html
from typing import Callable

import numpy as np

from . import platforms
from . import rules
from .exporters_base import (
    AXES_TEXT, CAM_COLORS, MUTED, ROTATION_TEXT, SEVERITY_STYLE, _Ctx, _fs, _png_size, _port_text,
)
from .exporters_rig import _rig_doc, _sensors


# ====================================================================== shared document text
def _tolerance_lines(ctx: _Ctx) -> list:
    a = ctx.project.analysis
    lines = [f'Install each camera within ±{a.tol_deg:.1f}° of the yaw, pitch and roll listed and within '
             f'±{a.tol_mm:.0f} mm of the position. Values are nominal; calibrate the rig after installation.']
    ws = ctx.opts.worst_single
    if ws:
        blind, uid, pert = (tuple(ws) + (None, None, None))[:3]
        cam = ctx.variant.cam(uid) if uid else None
        if not blind or blind <= 0.0005:
            lines.append('No single camera error within this tolerance opens blind ground in the ROI.')
        elif cam is None:
            lines.append(f'Worst single-camera case leaves {blind:.3f} m² of the ROI blind.')
        else:
            lines.append(f'Worst single-camera case: {cam.tag} {_describe_pert(pert)} leaves {blind:.3f} m² '
                         'of the ROI blind.')
    return lines


def _describe_pert(d) -> str:
    """(dyaw, dpitch, droll, dx, dy, dz) -> 'off by yaw +5.0°, pitch -5.0°' / 'moved 100 mm along the body'."""
    if not d:
        return 'off nominal'
    d = [float(x) for x in d] + [0.0] * max(0, 6 - len(d))
    rot = [f'{name} {"+" if val > 0 else "-"}{abs(val):.1f}°'
           for name, val in zip(('yaw', 'pitch', 'roll'), d[:3]) if abs(val) > 1e-9]
    shift = float(np.linalg.norm(d[3:6]))
    parts = []
    if rot:
        parts.append('off by ' + ', '.join(rot))
    if shift > 1e-9:
        parts.append(f'moved {shift * 1000:.0f} mm along the body')
    return ' and '.join(parts) if parts else 'off nominal'


def _conventions_text(ctx: _Ctx) -> str:
    unit = 'mm' if ctx.units == 'mm' else 'm'
    ang = 'radians' if ctx.angles == 'rad' else 'degrees'
    return (f'Positions: camera optical centre in the {ctx.frame_label} frame ({AXES_TEXT}), origin at the '
            f'{ctx.origin_text}, in {unit}. Angles: {ROTATION_TEXT}, in {ang}; yaw 0 looks forward, positive '
            'turns left.')


def _camera_rows(ctx: _Ctx) -> list:
    rows = []
    lay = platforms.layout(ctx.project)
    for cm in ctx.models:
        c = cm.cam
        rl = rules.route_length(ctx.project, c)
        rows.append({
            'cam': c, 'tag': c.tag, 'slot': c.slot, 'location': c.location or c.name,
            'x': ctx.Ls(c.x - ctx.origin[0]), 'y': ctx.Ls(c.y - ctx.origin[1]), 'z': ctx.Ls(c.z - ctx.origin[2]),
            'yaw': ctx.As(c.yaw), 'pitch': ctx.As(c.pitch), 'roll': ctx.As(c.roll),
            'module': cm.module.name, 'lens': cm.lens.name + (f' ({cm.lens.label})' if cm.lens.label else ''),
            'port': _port_text(c.port, lay), 'cable': _fs(c.cable_m, 1), 'routed': _fs(rl, 2),
            'over': rl > c.cable_m + 1e-6, 'standoff': _fs(c.standoff_mm, 0), 'bracket': c.bracket,
        })
    return rows


def _image_list(ctx: _Ctx) -> list:
    """[(key, caption, png bytes)] in report order."""
    imgs = ctx.images
    out = []
    for key, cap in (('viewport', '3D viewport'), ('bev', "Bird's-eye view"), ('coverage', 'Coverage map')):
        if imgs.get(key):
            out.append((key, cap, imgs[key]))
    for c in ctx.variant.cameras:
        data = imgs.get(f'cam:{c.uid}')
        if data:
            out.append((f'cam:{c.uid}', f'{c.tag} · {c.location or c.name}', data))
    return out


# ====================================================================== report (HTML, shared with the PDF)
_CSS_WEB = """
:root { color-scheme: light; --ink:#1b1b1a; --ink2:#52514e; --muted:#898781; --hair:#e1e0d9; --tint:#f6f5f2; }
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: #ffffff; color: var(--ink);
       font: 14px/1.45 "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 16px 48px; }
.kicker { margin: 0 0 4px; color: var(--muted); font-size: 12px; letter-spacing: .06em; text-transform: uppercase; }
h1 { font-size: 26px; line-height: 1.2; margin: 0 0 4px; font-weight: 600; }
h2 { font-size: 17px; margin: 36px 0 12px; font-weight: 600; padding-bottom: 6px; border-bottom: 1px solid var(--hair); }
.sub { color: var(--ink2); margin: 0 0 4px; }
.note { color: var(--ink2); margin: 8px 0 0; }
.muted { color: var(--muted); }
.wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--hair); text-align: left; vertical-align: top; }
th { font-weight: 600; color: var(--ink2); background: var(--tint); font-size: 12px; white-space: nowrap; }
td.n, th.n { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums;
             font-family: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
th.n { font-family: inherit; font-size: 12px; }
td.warn { color: #b8312f; font-weight: 600; }
table.meta { width: auto; margin-top: 16px; }
table.meta th { background: none; padding: 3px 16px 3px 0; border: 0; font-weight: 500; color: var(--muted); }
table.meta td { padding: 3px 24px 3px 0; border: 0; }
.tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.tile { border: 1px solid var(--hair); border-radius: 8px; padding: 12px 14px; }
.tile .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .l { color: var(--ink2); font-size: 12px; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
.pill { display: inline-block; min-width: 72px; text-align: center; font-size: 11px; font-weight: 600; letter-spacing: .04em;
        padding: 1px 8px; border-radius: 9px; }
ul.issues { list-style: none; padding: 0; margin: 0; }
ul.issues li { display: flex; gap: 12px; align-items: baseline; padding: 8px 0; border-bottom: 1px solid var(--hair); }
ul.issues .obj { color: var(--muted); font-size: 12px; }
figure { margin: 0 0 16px; }
figure img { width: 100%; height: auto; display: block; border: 1px solid var(--hair); border-radius: 6px; background: var(--tint); }
figcaption { color: var(--ink2); font-size: 12px; margin-top: 6px; }
.views { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr)); gap: 12px; }
.views.c2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.views.c3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
td.tag { white-space: nowrap; }
@media (max-width: 720px) {
  main { padding: 20px 16px 32px; }
  .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .tile .v { font-size: 18px; }
  .views.c2, .views.c3 { grid-template-columns: minmax(0, 1fr); }
}
h3 { font-size: 14px; margin: 20px 0 8px; font-weight: 600; }
td.barcell { width: 45%; min-width: 120px; }
.bar { height: 10px; border-radius: 2px; min-width: 1px; }
footer { margin-top: 40px; color: var(--muted); font-size: 12px; }
@media print { main { max-width: none; padding: 0; } h2 { break-after: avoid; } figure, tr, li { break-inside: avoid; } }
"""

_CSS_QT = """
body { font-family: 'IBM Plex Sans'; font-size: 9pt; color: #1b1b1a; }
h1 { font-size: 18pt; font-weight: 600; margin-top: 0px; margin-bottom: 2px; }
h2 { font-size: 11.5pt; font-weight: 600; margin-top: 18px; margin-bottom: 6px; }
p { margin-top: 0px; margin-bottom: 3px; }
.kicker { color: #898781; font-size: 7.5pt; }
.sub { color: #52514e; }
.note { color: #52514e; }
.muted { color: #898781; }
table.t { border-collapse: collapse; }
table.t th { background-color: #f3f2ef; color: #52514e; font-weight: 600; font-size: 7.5pt; text-align: left;
             border-bottom: 1px solid #c3c2b7; }
table.t td { font-size: 8pt; border-bottom: 1px solid #e6e5df; }
td.n { font-family: 'IBM Plex Mono'; font-size: 7.5pt; text-align: right; }
th.n { text-align: right; }
td.warn { color: #b8312f; font-weight: 600; }
table.meta td { font-size: 8.5pt; }
td.ml { color: #898781; }
td.tv { font-size: 15pt; font-weight: 600; }
td.tl { color: #52514e; font-size: 7.5pt; }
.obj { color: #898781; font-size: 7.5pt; }
"""


def _report_html(ctx: _Ctx, qt: bool = False, img_src: Callable | None = None) -> str:
    """The report as HTML. qt=True targets QTextDocument (report PDF): table attributes instead of modern CSS,
    images and histogram bars as document resources supplied through img_src."""
    E = lambda s: html.escape(str(s), quote=True)
    p, v, res = ctx.project, ctx.variant, ctx.result
    m = res.metrics if res is not None else None
    ua, u = ctx.angle_unit, ctx.units
    tags = {c.uid: c.tag for c in v.cameras}
    slot = {c.uid: c.slot for c in v.cameras}
    out = []
    w = out.append

    def table(heads):
        """heads: [(label, numeric)] -> opening tag and header row."""
        if qt:
            row = ''.join(f'<th align="right" nowrap>{E(h)}</th>' if n else f'<th align="left">{E(h)}</th>'
                          for h, n in heads)
            return f'<table class="t" width="100%" cellspacing="0" cellpadding="4"><thead><tr>{row}</tr></thead>\n'
        row = ''.join(f'<th class="n">{E(h)}</th>' if n else f'<th>{E(h)}</th>' for h, n in heads)
        return f'<div class="wrap"><table><thead><tr>{row}</tr></thead><tbody>\n'

    tbl_end = '</table>\n' if qt else '</tbody></table></div>\n'

    def num(val, warn=False):
        cls = 'n warn' if warn else 'n'
        return f'<td class="{cls}" align="right" nowrap>{val}</td>' if qt else f'<td class="{cls}">{val}</td>'

    def sw(s):
        col = CAM_COLORS[s % len(CAM_COLORS)]
        if qt:
            return f'<span style="color:{col}">&#9632;</span>&nbsp;'
        return f'<span class="sw" style="background:{col}"></span>'

    def tagcell(c):
        return f'<td nowrap>{sw(c.slot)}<b>{E(c.tag)}</b></td>' if qt else f'<td class="tag">{sw(c.slot)}<b>{E(c.tag)}</b></td>'

    def pill(sev):
        lab, bg, fg = SEVERITY_STYLE.get(sev, (sev.upper(), MUTED, '#ffffff'))
        if qt:
            return (f'<span style="background-color:{bg}; color:{fg}; font-size:7pt; font-weight:600">'
                    f'&nbsp;{lab}&nbsp;</span>')
        return f'<span class="pill" style="background:{bg};color:{fg}">{lab}</span>'

    def figure(key, cap, data, width):
        src, iw, ih = img_src(key, data) if img_src else ('', 0, 0)
        if qt:
            hgt = f' height="{int(round(width * ih / iw))}"' if iw else ''
            return f'<img src="{E(src)}" width="{width}"{hgt}><br><span class="muted">{E(cap)}</span>'
        dims = f' width="{iw}" height="{ih}"' if iw else ''
        return f'<figure><img src="{src}" alt="{E(cap)}"{dims}><figcaption>{E(cap)}</figcaption></figure>'

    def grid(items, cols, width):
        if not items:
            return
        if qt:
            w('<table width="100%" cellspacing="0" cellpadding="4">')
            for i in range(0, len(items), cols):
                cells = ''.join(f'<td width="{100 // cols}%" valign="top">{figure(*it, width)}</td>'
                                for it in items[i:i + cols])
                w(f'<tr>{cells}</tr>')
            w('</table>\n')
        else:
            w(f'<div class="views c{cols}">' + ''.join(figure(*it, width) for it in items) + '</div>\n')

    title = f'Coverage report · {p.name} · {v.name}'
    if not qt:
        w('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
          '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
          f'<meta name="generator" content="Vantage">\n<title>{E(title)}</title>\n<style>{_CSS_WEB}</style>\n'
          '</head>\n<body>\n<main>\n')
    else:
        w(f'<html><head><style>{_CSS_QT}</style></head><body>\n')

    # ---------------------------------------------------------------- header
    w(f'<p class="kicker">VANTAGE · SURROUND-VIEW COVERAGE REPORT</p>\n<h1>{E(p.name)}</h1>\n')
    w(f'<p class="sub">{E(v.name)} · {E(ctx.vehicle_model)} · {len(v.cameras)} cameras</p>\n')
    if v.note:
        w(f'<p class="note">{E(v.note)}</p>\n')
    meta = [('Project', p.name), ('Variant', v.name), ('Vehicle', ctx.vehicle_model),
            ('Frame', f'{ctx.frame_label} ({AXES_TEXT})'), ('Units', f'{ctx.units}, {ctx.angles}'),
            ('Exported', ctx.now.strftime('%Y-%m-%d %H:%M %Z').strip())]
    if qt:
        w('<table class="meta" cellspacing="0" cellpadding="2" style="margin-top:8px">')
        for i in range(0, len(meta), 2):
            w('<tr>' + ''.join(f'<td class="ml" width="12%">{E(k)}</td><td width="38%">{E(val)}</td>'
                               for k, val in meta[i:i + 2]) + '</tr>')
        w('</table>\n')
    else:
        w('<table class="meta">' + ''.join(f'<tr><th>{E(k)}</th><td>{E(val)}</td></tr>' for k, val in meta)
          + '</table>\n')

    # ---------------------------------------------------------------- summary
    w('<h2>Summary</h2>\n')
    if m is None:
        w('<p class="muted">No analysis result: load a vehicle body to analyse coverage.</p>\n')
    else:
        a = p.analysis
        tiles = [(f'{float(m["covered_pct"]):.2f} %', 'ROI ground covered'),
                 (f'{float(m["blind_m2"]):.3f} m²', 'Blind ground in the ROI'),
                 (f'{float(m["min_density"]):.1f} px/cm', 'Minimum pixel density'),
                 (f'{float(m["multi_pct"]):.2f} %', 'Seen by two or more cameras'),
                 (f'{float(m["min_ok_pct"]):.2f} %', f'At or above {a.min_density:.1f} px/cm (minimum)'),
                 (f'{float(m["target_ok_pct"]):.2f} %', f'At or above {a.target_density:.1f} px/cm (target)'),
                 (f'{float(m["in_focus_pct"]):.2f} %', 'In focus'),
                 (f'{float(m["roi_area"]):.2f} m²', f'ROI area ({float(m["cell"]) * 100:.0f} cm cells, '
                                                    f'z = {_fs(m["z"], 2)} m)')]
        if qt:
            w('<table width="100%" cellspacing="6" cellpadding="6">')
            for i in range(0, len(tiles), 4):
                w('<tr>' + ''.join(f'<td width="25%" style="border:1px solid #e1e0d9">'
                                   f'<span style="font-size:14pt; font-weight:600">{E(val)}</span><br>'
                                   f'<span style="color:#52514e; font-size:7.5pt">{E(lab)}</span></td>'
                                   for val, lab in tiles[i:i + 4]) + '</tr>')
            w('</table>\n')
        else:
            w('<div class="tiles">' + ''.join(f'<div class="tile"><div class="v">{E(val)}</div>'
                                              f'<div class="l">{E(lab)}</div></div>' for val, lab in tiles)
              + '</div>\n')

    # ---------------------------------------------------------------- overview images
    imgs = _image_list(ctx)
    main_imgs = [t for t in imgs if not t[0].startswith('cam:')]
    cam_imgs = [t for t in imgs if t[0].startswith('cam:')]
    if main_imgs:
        w('<h2>Views</h2>\n')
        first = [t for t in main_imgs if t[0] == 'viewport']
        rest = [t for t in main_imgs if t[0] != 'viewport']
        if first:
            w(('<p>' + figure(*first[0], 680) + '</p>\n') if qt else figure(*first[0], 680) + '\n')
        grid(rest, 2, 330)

    # ---------------------------------------------------------------- cameras
    w('<h2>Cameras</h2>\n')
    w(f'<p class="note">{E(_conventions_text(ctx))}</p>\n')
    rows = _camera_rows(ctx)
    w(table([('Tag', False), ('Location', False), (f'X ({u})', True), (f'Y ({u})', True), (f'Z ({u})', True),
             (f'Yaw ({ua})', True), (f'Pitch ({ua})', True), (f'Roll ({ua})', True)]))
    for r in rows:
        w('<tr>' + tagcell(r['cam']) + f'<td>{E(r["location"])}</td>'
          + ''.join(num(r[k]) for k in ('x', 'y', 'z', 'yaw', 'pitch', 'roll')) + '</tr>\n')
    w(tbl_end)
    w('<h3>Hardware and cabling</h3>\n' if not qt else
      '<p style="margin-top:10px; font-weight:600">Hardware and cabling</p>\n')
    w(table([('Tag', False), ('Module', False), ('Lens', False), ('GMSL port', False), ('Cable (m)', True),
             ('Routed (m)', True), ('Standoff (mm)', True), ('Bracket', False)]))
    for r in rows:
        w('<tr>' + tagcell(r['cam']) + f'<td>{E(r["module"])}</td><td>{E(r["lens"])}</td><td>{E(r["port"])}</td>'
          + num(r['cable']) + num(r['routed'], r['over']) + num(r['standoff']) + f'<td>{E(r["bracket"])}</td></tr>\n')
    w(tbl_end)
    if any(r['over'] for r in rows):
        w('<p class="note">Routed lengths in red are longer than the module cable.</p>\n')
    rig = _rig_doc(ctx)
    if rig:
        w('<h3>Rig</h3>\n' if not qt else '<p style="margin-top:10px; font-weight:600">Rig</p>\n')
        w(table([('Part', False), ('Kind', False), (f'X ({u})', True), (f'Y ({u})', True), (f'Z ({u})', True),
                 (f'Size ({u})', True), ('Blocks cameras', False), ('Carries cameras', False)]))
        for r in rig:
            size = (' × '.join(_fs(r[k], ctx.pdp) for k in ('length', 'width', 'height')) if r['kind'] == 'box' else
                    f'⌀{_fs(2 * r["radius"], ctx.pdp)} × {_fs(r.get("height", r.get("length")), ctx.pdp)}')
            w(f'<tr><td>{E(r["name"])}</td><td>{E(r["kind"])}</td>' + ''.join(num(_fs(v, ctx.pdp)) for v in r['centre'])
              + num(size) + f'<td>{"yes" if r["occludes"] else "no"}</td><td>{"yes" if r["mountable"] else "no"}</td></tr>\n')
        w(tbl_end)
    sens = _sensors(ctx)
    if sens:
        head = 'Lidars and radars' if all(sm.has_field for _, _, sm in sens) else 'Lidars, radars, GNSS and IMU'
        w(f'<h3>{head}</h3>\n' if not qt else
          f'<p style="margin-top:10px; font-weight:600">{head}</p>\n')
        w(table([('Tag', False), ('Kind', False), ('Model', False), (f'X ({u})', True), (f'Y ({u})', True),
                 (f'Z ({u})', True), ('Yaw', True), ('Pitch', True), ('Field', False)]))
        for _, s, sm in sens:                     # not m: the report's metrics are m
            w(f'<tr><td>{E(s.tag)}</td><td>{E(s.kind)}</td><td>{E((sm.vendor + " " + sm.name).strip())}</td>'
              + ''.join(num(_fs(ctx.L(v - o), ctx.pdp)) for v, o in zip((s.x, s.y, s.z), ctx.origin))
              + num(f'{s.yaw:.1f}°') + num(f'{s.pitch:.1f}°') + f'<td>{E(sm.summary())}</td></tr>\n')
        w(tbl_end)

    # ---------------------------------------------------------------- per-camera coverage
    w('<h2>Coverage per camera</h2>\n')
    if res is None:
        w('<p class="muted">No analysis result.</p>\n')
    else:
        w('<p class="note">Ground areas in m² over the ROI. "If removed" columns show what the rig loses '
          'without that camera.</p>\n')
        w(table([('Camera', False), ('Sees', True), ('Only it sees', True), ('Best camera for', True),
                 ('Min density (px/cm)', True), ('Blind if removed', True),
                 (f'Below {p.analysis.min_density:.1f} px/cm if removed', True), ('Overlaps', False)]))
        for c in v.cameras:
            pc = res.per_cam.get(c.uid)
            if pc is None:
                w('<tr>' + tagcell(c) + '<td colspan="7" class="muted">Not analysed (hidden)</td></tr>\n')
                continue
            ov = ', '.join(f'{E(tags.get(k, "?"))} {val:.2f}' for k, val in
                           sorted(pc.get('overlaps', {}).items(), key=lambda kv: -kv[1])) or '—'
            w('<tr>' + tagcell(c) + num(f'{pc["seen_m2"]:.2f}') + num(f'{pc["unique_m2"]:.2f}')
              + num(f'{pc["best_m2"]:.2f}') + num(f'{pc["min_dens"]:.1f}') + num(f'{pc["if_removed_blind"]:.2f}')
              + num(f'{pc["if_removed_below"]:.2f}') + f'<td>{ov}</td></tr>\n')
        w(tbl_end)

    # ---------------------------------------------------------------- seams
    w('<h2>Seams</h2>\n')
    if res is None or not res.seams:
        w('<p class="muted">No seams (fewer than two analysed cameras).</p>\n')
    else:
        w(f'<p class="note">Stitching seams as azimuths from the body centre (0 = forward, positive to the left); '
          f'blend width {v.blend_m:.2f} m.</p>\n')
        w(table([('Between', False), (f'Azimuth ({ua})', True), ('Placed', False),
                 ('Median density on seam (px/cm)', True)]))
        for sm in res.seams:
            w(f'<tr><td>{sw(slot.get(sm.a, 0))}{E(tags.get(sm.a, "?"))} · {sw(slot.get(sm.b, 0))}'
              f'{E(tags.get(sm.b, "?"))}</td>' + num(ctx.As(sm.angle))
              + f'<td>{"auto" if sm.auto else "manual"}</td>' + num(f'{sm.density:.1f}') + '</tr>\n')
        w(tbl_end)

    # ---------------------------------------------------------------- histogram
    w('<h2>Pixel density</h2>\n')
    if res is None:
        w('<p class="muted">No analysis result.</p>\n')
    else:
        edges, areas, blind = res.hist
        roi_area = max(float(m['roi_area']), 1e-9)
        mx = max([float(x) for x in areas] + [float(blind), 1e-9])
        mind, tgt = p.analysis.min_density, p.analysis.target_density
        w(f'<p class="note">Best-camera pixel density over the ROI ground; minimum {mind:.1f} px/cm, '
          f'target {tgt:.1f} px/cm.</p>\n')
        w(table([('Density (px/cm)', False), ('Area (m²)', True), ('Share of ROI', True), ('', False)]))
        hrows = [('Blind', float(blind), '#d03b3b')]
        for i, ar in enumerate(areas):
            lo, hi = float(edges[i]), float(edges[i + 1])
            lab = f'below {hi:g}' if lo <= 0 else (f'{lo:g} and above' if hi > 1e6 else f'{lo:g} to {hi:g}')
            col = '#ec835a' if hi <= mind else ('#86b6ef' if lo < tgt else '#2a78d6')
            hrows.append((lab, float(ar), col))
        for lab, ar, col in hrows:
            pct = 100.0 * ar / roi_area
            wb = ar / mx
            bar = ''
            if ar > 0:
                if qt:
                    src, _, _ = img_src(f'bar:{col}', None) if img_src else ('', 0, 0)
                    bar = f'<img src="{E(src)}" width="{max(1, int(round(wb * 300)))}" height="9">'
                else:
                    bar = f'<div class="bar" style="width:{100 * wb:.1f}%;background:{col}"></div>'
            w(f'<tr><td>{E(lab)}</td>' + num(f'{ar:.3f}') + num(f'{pct:.2f} %')
              + (f'<td width="45%">{bar}</td>' if qt else f'<td class="barcell">{bar}</td>') + '</tr>\n')
        w(tbl_end)

    # ---------------------------------------------------------------- issues
    issues, computed = ctx.issues()
    w(f'<h2>Issues ({len(issues)})</h2>\n')
    if computed:
        w('<p class="note">Computed at export; mount-surface checks were not run.</p>\n')
    if not issues:
        w('<p class="muted">No open issues.</p>\n')
    elif qt:
        w('<table width="100%" cellspacing="0" cellpadding="4">')
        for it in issues:
            w(f'<tr><td width="12%" valign="top">{pill(it.severity)}</td><td>{E(it.message)}'
              + (f'<br><span class="obj">{E(it.objects)}</span>' if it.objects else '') + '</td></tr>')
        w('</table>\n')
    else:
        w('<ul class="issues">')
        for it in issues:
            w(f'<li>{pill(it.severity)}<div>{E(it.message)}'
              + (f'<div class="obj">{E(it.objects)}</div>' if it.objects else '') + '</div></li>')
        w('</ul>\n')

    # ---------------------------------------------------------------- tolerance
    w('<h2>Tolerance</h2>\n')
    for line in _tolerance_lines(ctx):
        w(f'<p>{E(line)}</p>\n')

    # ---------------------------------------------------------------- camera views
    if cam_imgs:
        w('<h2 style="page-break-before: always">Camera views</h2>\n' if qt else '<h2>Camera views</h2>\n')
        grid(cam_imgs, 3, 218)

    w(f'<p class="muted" style="margin-top:28px">Generated by Vantage · {E(ctx.stamp)}</p>\n')
    w('</main>\n</body>\n</html>\n' if not qt else '</body></html>\n')
    return ''.join(out)


def _report_html_file(ctx: _Ctx) -> str:
    def src(key, data):
        sz = _png_size(data) or (0, 0)
        return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii'), sz[0], sz[1]
    return _report_html(ctx, qt=False, img_src=src)
