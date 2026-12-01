"""Camera labels: a printed label per camera in place of a serial number.

Every STURDeCAM31 reports the same placeholder serial (D1-eECCFQ-DUMMY on the wide cameras, an …FS… one on the narrow
ones), so a lens calibration cannot be tied to a physical unit by its serial. Vantage prints a label for each camera
of the active variant instead: the big tag (F, ML …), the name, the lens, the sensor mode, the port, the project and
a short unit id, with a QR code (core.qr) of a compact JSON payload. The same unit id goes into the camera's lens
calibration (the record's optional 'unit_id', core.calib), so a calibration names the unit it was made on, and a
photo of the label (read_label) says which camera and unit it is.

Two sizes on an A4 sheet (Qt PDF, core.exporters_pdf helpers), with cut lines:
- 'body': 22 × 22 mm, for the back of a 25 mm camera body: the tag, the unit id and the QR;
- 'cable': 60 × 20 mm, a flag for the cable end: every field and the QR.

The unit id: the one in the camera's lens calibration when it has one, else the tag and the first four characters of
the camera's own id (stable while the camera exists); the user can edit it before printing.

Payload (JSON, at most PAYLOAD_MAX bytes): {"vl": 1, "p": project digest prefix (6 hex: the project's name), "v":
variant, "t": tag, "u": unit id}.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

from . import qr
from .cache import digest

SCHEMA = 'vantage.camera_labels/1'
PAYLOAD_VERSION = 1
PAYLOAD_MAX = 120                      # bytes: a version-5 QR at most, readable at 12 mm by a phone
SIZES = {'body': (22.0, 22.0), 'cable': (60.0, 20.0)}     # mm (w, h)
PAGE_W, PAGE_H, MARGIN, GAP = 210.0, 297.0, 10.0, 3.0


# ---------------------------------------------------------------- unit ids and payloads
def default_unit_id(cam) -> str:
    """The unit id a label carries when the user gives none: the calibration's, else TAG-XXXX from the camera's id."""
    from .calib import clean_unit_id
    u = clean_unit_id((getattr(cam, 'calib', None) or {}).get('unit_id'))
    if u:
        return u
    return clean_unit_id(f'{cam.tag}-{str(cam.uid)[:4].upper()}')


def project_id(project) -> str:
    """The project's short id on a label: the first 6 hex digits of the digest of its name."""
    return digest({'project': str(getattr(project, 'name', '') or '')})[:6]


def payload(project, variant, cam, unit_id: str | None = None) -> str:
    """The QR's JSON text for one camera."""
    from .calib import clean_unit_id
    doc = {'vl': PAYLOAD_VERSION, 'p': project_id(project), 'v': str(variant.name)[:24], 't': str(cam.tag)[:12],
           'u': clean_unit_id(unit_id) if unit_id is not None else default_unit_id(cam)}
    text = json.dumps(doc, separators=(',', ':'), ensure_ascii=False)
    if len(text.encode('utf-8')) > PAYLOAD_MAX:          # a long variant name: shorten it, never the tag or unit
        doc['v'] = doc['v'][:max(0, 24 - (len(text.encode('utf-8')) - PAYLOAD_MAX))]
        text = json.dumps(doc, separators=(',', ':'), ensure_ascii=False)
    return text


def parse_payload(text) -> dict:
    """A label's payload back as {'project_id', 'variant', 'tag', 'unit_id'}; ValueError when the text is not one
    (it may come from any QR code: untrusted, size-limited, JSON only)."""
    if isinstance(text, bytes):
        text = text.decode('utf-8', errors='replace')
    if not isinstance(text, str) or not text or len(text) > 4 * PAYLOAD_MAX:
        raise ValueError('not a Vantage camera label')
    try:
        d = json.loads(text)
    except ValueError:
        raise ValueError('not a Vantage camera label') from None
    if not isinstance(d, dict) or d.get('vl') != PAYLOAD_VERSION or not isinstance(d.get('t'), str):
        raise ValueError('not a Vantage camera label')
    out = {'project_id': str(d.get('p', ''))[:16], 'variant': str(d.get('v', ''))[:64], 'tag': d['t'][:16],
           'unit_id': str(d.get('u', ''))[:32]}
    if not re.fullmatch(r'[0-9a-f]{0,16}', out['project_id']):
        raise ValueError('not a Vantage camera label')
    return out


def read_label(img) -> dict | None:
    """The label in a photo (RGB or grey uint8): parse_payload's dict, or None when no label's QR is read."""
    import cv2
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    try:
        text, _, _ = cv2.QRCodeDetector().detectAndDecode(g)
    except cv2.error:
        return None
    try:
        return parse_payload(text) if text else None
    except ValueError:
        return None


# ---------------------------------------------------------------- what each label says
def _mode_text(project, cam) -> str:
    m = project.module_for(cam)
    try:
        from . import sensor_modes as SM
        mode = SM.mode_for(project, cam)
        if getattr(mode, 'id', ''):
            return f'{mode.label or mode.id} · {m.width_px} × {m.height_px}'
    except Exception:                                    # noqa: BLE001 — a module without modes: its full frame
        pass
    return f'full frame · {m.width_px} × {m.height_px}'


def _port_text(project, cam) -> str:
    if not getattr(cam, 'port', 0):
        return 'port not assigned'
    try:
        from . import platforms
        return platforms.port_label(project, cam.port)
    except Exception:                                    # noqa: BLE001 — a platform the layout cannot name
        return f'port {cam.port}'


def label_rows(project, variant=None, unit_ids: dict | None = None) -> list:
    """One dict per camera of the variant (default the active one), in its order: tag, name, lens, mode, port,
    project, unit_id, payload. unit_ids: {tag or uid: unit id} overriding the default."""
    v = variant or project.variant
    unit_ids = unit_ids or {}
    out = []
    for c in v.cameras:
        u = unit_ids.get(c.uid, unit_ids.get(c.tag))
        from .calib import clean_unit_id
        uid = clean_unit_id(u) if u else default_unit_id(c)
        lens = project.nominal_lens_for(c)
        out.append({'tag': c.tag, 'name': c.name, 'location': c.location,
                    'lens': f'{lens.name}' + (f' ({lens.label})' if lens.label else ''),
                    'mode': _mode_text(project, c), 'port': _port_text(project, c), 'project': project.name,
                    'variant': v.name, 'unit_id': uid, 'calibrated_unit': (c.calib or {}).get('unit_id', ''),
                    'payload': payload(project, v, c, uid)})
    return out


# ---------------------------------------------------------------- the sheet
def layout(n_cams: int, sizes=('body', 'cable'), copies: int = 1) -> list:
    """[(camera index, size, x mm, y mm, page)] of every label on A4 sheets: each size in its own band, left to
    right, top to bottom."""
    out = []
    page, y = 0, MARGIN
    for size in sizes:
        w, h = SIZES[size]
        per_row = max(1, int((PAGE_W - 2 * MARGIN + GAP) // (w + GAP)))
        items = [i for i in range(n_cams) for _ in range(max(1, int(copies)))]
        for k, i in enumerate(items):
            col = k % per_row
            if col == 0 and k:
                y += h + GAP
            if y + h > PAGE_H - MARGIN:
                page, y = page + 1, MARGIN
            out.append((i, size, MARGIN + col * (w + GAP), y, page))
        y += h + 2 * GAP + 4.0                           # a gap between the bands
    return out


def _draw_qr(sh, x, y, side, text):
    m = qr.encode(text)
    n = m.shape[0] + 8                                    # with the quiet zone
    k = side / n
    sh.rect(x, y, side, side, fill='#ffffff')
    from PyQt6.QtGui import QColor
    sh.p.setPen(sh.Qt.PenStyle.NoPen)
    sh.p.setBrush(QColor('#000000'))
    ys, xs = np.nonzero(m)
    for r, c in zip(ys, xs):                              # a hair over a module, so neighbours leave no seam
        sh.p.drawRect(sh.r(x + (c + 4) * k, y + (r + 4) * k, k * 1.02, k * 1.02))


def _tag_font(sh, tag: str, big: float, width_mm: float):
    """The tag's font: big, or smaller until the tag fits width_mm (beside the QR)."""
    pt = big
    f = sh.font(pt, 'semibold')
    while pt > 5 and sh.text_width(tag, f) > width_mm:
        pt *= 0.9
        f = sh.font(pt, 'semibold')
    return f


def _draw_label(sh, row, size, x, y):
    from .exporters_base import INK, INK2, MUTED
    w, h = SIZES[size]
    sh.rect(x, y, w, h, stroke='#9a9a9a', wmm=0.12)
    if size == 'body':
        q = 13.0
        _draw_qr(sh, x + w - q - 0.5, y + 0.5, q, row['payload'])
        sh.text(x + 1.2, y + 0.8, w - q - 2, 9.5, row['tag'], _tag_font(sh, row['tag'], 17, w - q - 2.4), INK, 'l',
                'c')
        sh.text(x + 1.2, y + 14.0, w - 2.4, 3.2, row['unit_id'], sh.font(6.2, 'medium', mono=True), INK, 'l', 'c',
                elide=True)
        sh.text(x + 1.2, y + 17.6, w - 2.4, 3.0, row['lens'], sh.font(4.6), INK2, 'l', 'c', elide=True)
        return
    q = h - 2.0
    _draw_qr(sh, x + w - q - 1.0, y + 1.0, q, row['payload'])
    tw = w - q - 3.5
    sh.text(x + 1.5, y + 0.8, 13.0, 9.0, row['tag'], _tag_font(sh, row['tag'], 16, 13.0), INK, 'l', 'c')
    sh.text(x + 15.0, y + 1.2, tw - 13.5, 3.6, row['name'], sh.font(6.4, 'medium'), INK, 'l', 'c', elide=True)
    sh.text(x + 15.0, y + 4.8, tw - 13.5, 3.2, row['unit_id'], sh.font(6.0, 'medium', mono=True), INK, 'l', 'c',
            elide=True)
    lines = (row['lens'], row['mode'], row['port'], f'{row["project"]} · {row["variant"]}')
    for i, t in enumerate(lines):
        sh.text(x + 1.5, y + 10.0 + i * 2.45, tw, 2.45, t, sh.font(4.6), INK2 if i < 3 else MUTED, 'l', 'c',
                elide=True)


def labels_pdf(project, variant=None, unit_ids: dict | None = None, sizes=('body', 'cable'), copies: int = 1) -> bytes:
    """The label sheet (A4 PDF) of the variant's cameras. Needs a QGuiApplication (as every Vantage PDF)."""
    from .exporters_pdf import _PdfOut, _Sheet, _require_app
    from .exporters_base import MUTED
    _require_app()
    sizes = tuple(s for s in sizes if s in SIZES) or ('body', 'cable')
    rows = label_rows(project, variant, unit_ids)
    out = _PdfOut(False, f'{project.name} · camera labels')
    sh = _Sheet(out)
    if not rows:
        sh.text(MARGIN, MARGIN, 150, 8, 'No camera in this variant.', sh.font(10))
        return out.finish()
    place = layout(len(rows), sizes, copies)
    page = 0
    for i, size, x, y, pg in place:
        while pg > page:
            sh.text(MARGIN, PAGE_H - MARGIN + 2, 190, 4, _footer(project, rows), sh.font(5.5), MUTED)
            out.new_page()
            page += 1
        _draw_label(sh, rows[i], size, x, y)
    sh.text(MARGIN, PAGE_H - MARGIN + 2, 190, 4, _footer(project, rows), sh.font(5.5), MUTED)
    return out.finish()


def _footer(project, rows) -> str:
    return (f'{project.name} · {rows[0]["variant"]} · camera labels: print at 100 % (no "fit to page"); the body label '
            f'is {SIZES["body"][0]:.0f} mm square, the cable flag {SIZES["cable"][0]:.0f} × {SIZES["cable"][1]:.0f} mm')


# ---------------------------------------------------------------- documents, export, batch
def to_doc(project, variant=None, unit_ids: dict | None = None) -> dict:
    rows = label_rows(project, variant, unit_ids)
    return {'schema': SCHEMA, 'project': project.name, 'variant': (variant or project.variant).name,
            'project_id': project_id(project), 'sizes_mm': {k: list(v) for k, v in SIZES.items()},
            'payload': 'JSON {"vl": 1, "p": project id, "v": variant, "t": tag, "u": unit id}',
            'labels': rows}


def summary(project, variant=None) -> dict:
    """For the assistant: every camera's label fields, its payload and whether its calibration names a unit."""
    doc = to_doc(project, variant)
    for r in doc['labels']:
        r['calibration_names_this_unit'] = bool(r['calibrated_unit']) and r['calibrated_unit'] == r['unit_id']
    return doc


def export_names(project, variant=None) -> list:
    v = variant or project.variant
    return ['camera_labels.pdf', 'camera_labels.json'] if v.cameras else []


def run(project, engine=None, variant=None, **_):
    v = variant or project.variant
    return (project, v) if v.cameras else None


def files(res, project=None) -> list:
    p, v = res
    return [('camera_labels.pdf', labels_pdf(p, v)),
            ('camera_labels.json', json.dumps(to_doc(p, v), indent=1, ensure_ascii=False).encode('utf-8'))]


def export_preview(files_) -> str:
    js = next((b for n, b in files_ if n.endswith('.json')), None)
    if js is None:
        return ''
    doc = json.loads(js)
    return 'Labels: ' + ', '.join(f'{r["tag"]} ({r["unit_id"]})' for r in doc['labels'])


def batch(project, eng, args, helpers) -> int:
    """--labels OUT.pdf: the label sheet of the active variant's cameras (a .json path: the label fields instead)."""
    import os
    import sys
    dest = args.labels
    v = project.variant
    if not v.cameras:
        print('labels: no camera in this variant', file=sys.stderr)
        return 2
    if dest == '-' or str(dest).lower().endswith('.json'):
        helpers['out'](to_doc(project, v), dest)
        return 0
    data = labels_pdf(project, v)
    d = os.path.dirname(os.path.abspath(dest))
    os.makedirs(d, exist_ok=True)
    with open(dest, 'wb') as fh:
        fh.write(data)
    print(dest)
    return 0


def mm_per_module(size: str, text: str) -> float:
    """The printed size of one QR module on a label (mm): small enough modules do not read with a phone."""
    n = qr.encode(text).shape[0] + 8
    side = 13.0 if size == 'body' else SIZES['cable'][1] - 2.0
    return side / n if n else math.nan
