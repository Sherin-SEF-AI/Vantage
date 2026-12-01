"""Export formats of round 18's studies, added to exporters.FORMATS: one table row per format, each naming the study's
module, so a study registers here in a few lines and its files come from its own module, the same as its batch option
writes.

A row: id -> dict(folder, group, label, ext, module, default). The module (vantage.core.<module>, imported only when
the format is asked for) provides:

    export_names(project, variant) -> [file names]     ([] = nothing to export in this variant)
    run(project, engine, variant=variant) -> result    (None: nothing, or cancelled)
    files(result, project) -> [(name, bytes)]
    export_preview(files) -> text                      (optional: the Export dialog's preview)"""
from __future__ import annotations

import importlib

FORMATS18 = {
    'effective_resolution': dict(folder='effective_resolution', group='Documents', module='resolution',
                                 label='Effective resolution: density along the ground, on a wall, MTF50 and MTF10',
                                 ext='JSON, CSV, PNG'),
    'compute_links': dict(folder='compute_links', group='Documents', module='platforms',
                          label='Compute and links: ports, link and CSI-2 load, Ethernet, storage',
                          ext='JSON, CSV'),
    'motion_and_shutter': dict(folder='motion_and_shutter', group='Documents', module='motion_blur',
                               label='Motion and shutter: blur, longest exposure, top speed, rolling-shutter skew',
                               ext='JSON, CSV, PNG'),
    'lidar_scan_patterns': dict(folder='lidar_scan_patterns', group='Documents', module='lidar_patterns',
                                label='Lidar scan patterns: points on a target, line gaps, field coverage',
                                ext='JSON, CSV, PNG'),
    'traffic_occlusion': dict(folder='traffic_occlusion', group='Documents', module='traffic_occlusion',
                              label='Traffic occlusion: what the rig keeps beside a truck, behind a car, in a jam',
                              ext='JSON, CSV, PNG', default=False),
    'stitch360': dict(folder='stitch360', group='Documents', module='stitch360',
                      label='360 video stitch: horizon, sphere, sky and road limits, px/deg, seams',
                      ext='JSON, CSV, PNG', default=False),
    'mast360': dict(folder='mast360', group='Documents', module='mast360',
                    label='360 camera mast: heights, hidden ground, rig cameras, printable parts',
                    ext='JSON, CSV, PNG, STL', default=False),
    'camera_labels': dict(folder='camera_labels', group='Documents', module='camera_labels',
                          label='Camera labels: tag, lens, port, unit id and QR per camera (A4 PDF)',
                          ext='PDF, JSON', default=False),
    # round 20: live stitching (core/stitch_views.py); the bowl views' rows come from core/bowl.py's functions
    'pano_lut': dict(folder='pano_lut', group='Surround view', module='stitch_views',
                     label='360 panorama remap tables', ext='JSON, NPZ, BIN, C++, PY', default=False),
    'bowl_view_lut': dict(folder='bowl_view_lut', group='Surround view', module='bowl',
                          label='3D bowl view remap tables (presets chosen in the settings)',
                          ext='JSON, NPZ, BIN, PNG, C++, PY', default=False),
}


def _mod(fmt_id):
    return importlib.import_module(f'{__package__}.{FORMATS18[fmt_id]["module"]}')


def _names(fmt_id, project, variant) -> list:
    return list(_mod(fmt_id).export_names(project, variant))


def export_formats(ExportFormat):
    """The ExportFormat rows (each a folder of files)."""
    return [ExportFormat(k, d['group'], d['label'], d['ext'],
                         (lambda k, d: lambda p, v: [f'{d["folder"]}/{n}' for n in _names(k, p, v)])(k, d), 'binary',
                         multi=True, default=d.get('default', True)) for k, d in FORMATS18.items()]


def files(fmt_id, project, variant, engine) -> list:
    d = FORMATS18[fmt_id]
    if not _names(fmt_id, project, variant):
        return []
    mod = _mod(fmt_id)
    res = mod.run(project, engine, variant=variant)
    return [(f'{d["folder"]}/{n}', b) for n, b in mod.files(res, project)] if res is not None else []


def preview(fmt_id, files_, base, size_text) -> tuple:
    if not files_:
        return f'{base}/', 'Nothing to export in this variant.', 0
    total = sum(len(b) for _, b in files_)
    fn = getattr(_mod(fmt_id), 'export_preview', None)
    try:
        text = fn(files_) if fn is not None else ''
    except Exception as e:                          # noqa: BLE001 — a preview never breaks the dialog
        text = f'({type(e).__name__}: {e})'
    listing = ', '.join(n.rsplit('/', 1)[-1] for n, _ in files_)
    return f'{base}/{files_[0][0]}', f'{len(files_)} files · {size_text(total)}: {listing}\n\n{text}'.rstrip(), total
