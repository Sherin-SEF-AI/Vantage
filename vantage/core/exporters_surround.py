"""Surround-view files, images and the first study documents (split out of exporters.py in round 18; exporters.py
re-exports every name).

The bird's-eye remap tables, the 3D bowl mesh, the reversing guidelines and the stitched-objects check; the PNGs the
window hands over (viewport, bird's-eye, camera views); and the documents of the blind volume, the perception range,
the sensor coverage and the sync plan. Each takes the export context and returns bytes or (name, bytes) pairs; the
dispatcher in exporters.py decides which is called for which format.
"""
from __future__ import annotations

import json
import re

from .lens import resolve
from .project import Camera
from .exporters_base import AXES_TEXT, _Ctx, _json, _png_size, _view_cams, safe_tags


# ====================================================================== images the window hands over
def _image_bytes(ctx: _Ctx, key: str, what: str) -> bytes:
    data = ctx.images.get(key)
    if not data:
        raise ValueError(f'No {what} image to export: the UI did not supply opts.images[{key!r}].')
    data = bytes(data)
    if _png_size(data) is None:
        raise ValueError(f'opts.images[{key!r}] is not PNG data.')
    return data


def _camera_view_files(ctx: _Ctx) -> list:
    tags = safe_tags(ctx.variant)
    out, missing = [], []
    for c in _view_cams(ctx.variant):
        data = ctx.images.get(f'cam:{c.uid}')
        if not data:
            missing.append(c.tag)
            continue
        if _png_size(bytes(data)) is None:
            raise ValueError(f"opts.images['cam:{c.uid}'] ({c.tag}) is not PNG data.")
        out.append((f'views/{tags[c.uid]}.png', bytes(data)))
    if missing:
        raise ValueError(f'No camera view image for {", ".join(missing)}: the UI did not supply '
                         f"opts.images['cam:<uid>'] for {'that camera' if len(missing) == 1 else 'those cameras'}.")
    if not out:
        raise ValueError('No camera views to export: the variant has no visible cameras.')
    return out


def _blind_volume(ctx: _Ctx):
    from . import volume as vol
    from .analysis import Engine
    st = vol.VolumeSettings.from_dict(getattr(ctx.project.analysis, 'volume', None))
    vr = vol.analyse_volume(ctx.project, ctx.opts.engine or Engine(), ctx.result, st.height, st.dz, st.cell or None)
    if vr is None:                  # no vehicle model yet: say so instead of failing the other formats
        doc = {'schema': 'vantage.blind_volume/1', 'project': ctx.project.name, 'variant': ctx.variant.name,
               'note': 'No vehicle model: there is no blind volume to analyse.'}
        return [('blind_volume.json', json.dumps(doc, indent=1) + '\n'),
                ('blind_volume.obj', '# Vantage blind volume: no vehicle model\n')]
    return [('blind_volume.json', json.dumps(vol.to_doc(vr, ctx.project), indent=1) + '\n'),
            ('blind_volume.obj', vol.to_obj(vr))]


def _bowl(ctx: _Ctx):
    if 'bowl' in ctx.meta:
        return ctx.meta['bowl']
    if ctx.result is None:
        raise ValueError('The 3D surround-view bowl needs an analysis result.')
    from . import bowl as bowl_core
    from .analysis import Engine
    eng = ctx.opts.engine or Engine()
    shape = ctx.opts.bowl_shape or bowl_core.BowlShape.from_dict(getattr(ctx.project.analysis, 'bowl', None) or {})
    tex = ctx.opts.bowl_texture
    if tex is None:
        from .synth import parking_world, render_capture
        world = parking_world(ctx.project)
        cams = [c for c in ctx.variant.cameras if c.visible]
        images = {c.uid: render_capture(ctx.project, eng, c, 640, 512, world=world, seed=c.slot, noise=1.0) for c in cams}
        tex = bowl_core.bowl_texture(bowl_core.bowl_lut(ctx.project, eng, ctx.result, shape, 1024, 320), images)
    ctx.meta['bowl'] = bowl_core.export_files(ctx.project, eng, ctx.result, shape, tex)
    return ctx.meta['bowl']


def _json_compact(doc, keys=('pixels', 'ground')) -> str:
    """Like _json, with the (long) arrays under keys written on one line each."""
    store = []

    def walk(o):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if k in keys and isinstance(v, list):
                    store.append(json.dumps(v, separators=(',', ':')))
                    out[k] = f'@@{len(store) - 1}@@'
                else:
                    out[k] = walk(v)
            return out
        if isinstance(o, list):
            return [walk(x) for x in o]
        return o
    return re.sub(r'"@@(\d+)@@"', lambda m: store[int(m.group(1))], _json(walk(doc)))


def _guidelines(ctx: _Ctx):
    """Per visible camera: the parking-guideline table for the ECU (JSON) and a preview of the current guidelines
    over the synthetic parking scene (PNG)."""
    if 'guidelines' in ctx.meta:
        return ctx.meta['guidelines']
    from . import guidelines as G
    from .synth import parking_world
    eng, st = _guideline_setup(ctx)
    tags = safe_tags(ctx.variant)
    world = parking_world(ctx.project)
    files = []
    for c in _view_cams(ctx.variant):
        doc = _guideline_doc(ctx, c, eng, st)
        files.append((f'guidelines/{tags[c.uid]}.json', _json_compact(doc).encode('utf-8')))
        files.append((f'guidelines/{tags[c.uid]}.png',
                      G.preview_png(ctx.project, eng, c, st, list(doc['directions']), world)))
    ctx.meta['guidelines'] = files
    return files


def _guideline_setup(ctx: _Ctx):
    from . import guidelines as G
    from .analysis import Engine
    return ctx.opts.engine or Engine(), G.GuidelineSettings.from_dict(getattr(ctx.project.analysis, 'guidelines', None))


def _guideline_doc(ctx: _Ctx, c: Camera, eng, st) -> dict:
    from .. import __version__
    from . import guidelines as G
    p = ctx.project
    o = G.vehicle_outline(p)
    ox, oy = float(ctx.origin[0]), float(ctx.origin[1])
    table = G.guideline_table(p, eng, c, settings=st, origin=ctx.origin, scale=ctx.scale, dp=ctx.pdp)
    intr = resolve(p.module_for(c), p.lens_for(c))
    return {
        'schema': G.SCHEMA, 'generator': f'Vantage {__version__}', 'created': ctx.stamp,
        'project': p.name, 'variant': ctx.variant.name,
        'camera': {'tag': c.tag, 'name': c.name, 'port': c.port, 'sensor_width': intr.width,
                   'sensor_height': intr.height, 'lens': p.lens_for(c).name, 'unit_calibration': bool(c.calib)},
        'pixel_coordinates': G.PIXEL_TEXT,
        'frame': f'{ctx.frame_label}; origin: {ctx.origin_text}; axes: {AXES_TEXT}', 'units': ctx.units,
        'vehicle': {'wheelbase': ctx.L(o.wheelbase), 'track': ctx.L(o.track), 'width': ctx.L(2 * o.half_width),
                    'front_bumper_x': ctx.L(o.front_x - ox), 'rear_bumper_x': ctx.L(o.rear_x - ox),
                    'rear_axle_x': ctx.L(o.rear_axle_x - ox), 'centre_y': ctx.L(o.centre_y - oy)},
        'steering': {'model': 'kinematic bicycle about the rear axle; turn radius of the rear-axle centre = '
                              'wheelbase / tan(road wheel angle)',
                     'positive': 'turning left (counter-clockwise seen from above)',
                     'road_wheel_angle_max_deg': st.max_deg, 'step_deg': st.step_deg,
                     'steering_ratio': st.ratio or None},
        'guidelines': {'distances': [ctx.L(d) for d in st.distances], 'path_length': ctx.L(st.length),
                       'margin': ctx.L(st.margin_m), 'colors': dict(G.COLORS),
                       'bands': 'red up to the first distance, yellow up to the second, green beyond',
                       'kinds': {'static': 'width lines and distance markers straight back or ahead (no steering)',
                                 'trajectory': 'paths of the bumper corners at this angle',
                                 'distance': 'markers across the trajectory at the travel distances',
                                 'swept': 'outline of the ground the whole body (with the mirrors) passes over'}},
        'directions_note': 'reverse: backing up; forward: driving ahead. Only directions with a guideline visible in '
                           'this camera are listed; a line\'s pixels are its visible pieces.',
        **table,
    }


def _stitched(ctx: _Ctx):
    """stitched_objects.json (map summary, hotspots, seam advice in the export frame and units) and the map PNG."""
    if 'stitched' in ctx.meta:
        return ctx.meta['stitched']
    if ctx.result is None:
        raise ValueError('The objects-in-the-stitched-view map needs an analysis result.')
    from . import stitched_objects as so
    from .analysis import Engine
    eng = ctx.opts.engine or Engine()
    sres = so.analyse(ctx.project, eng, ctx.result)
    doc = so.to_doc(sres, so.advise(ctx.project, eng, ctx.result), L=ctx.L, A=ctx.Ap, origin=ctx.origin)
    head = {'project': ctx.project.name, 'variant': ctx.variant.name, 'created': ctx.stamp, 'frame': ctx.frame,
            'units': ctx.units, 'angles': ctx.angles,
            'azimuth': 'seam azimuths are measured about the body centre, counter-clockwise from +x'}
    doc = {'schema': doc.pop('schema'), **head, **doc}
    ctx.meta['stitched'] = [('stitched_objects.json', _json(doc).encode('utf-8')), ('stitched_objects.png', so.png(sres))]
    return ctx.meta['stitched']


def _perception(ctx: _Ctx):
    """perception_range.json (ranges per direction and object, sector verdicts, stereo pairs in the export frame and
    units) and the plan PNG."""
    if 'perception' in ctx.meta:
        return ctx.meta['perception']
    from . import perception as PR
    from .analysis import Engine
    st = PR.PerceptionSettings.from_dict(getattr(ctx.project.analysis, 'perception', None))
    pr = PR.analyse(ctx.project, ctx.opts.engine or Engine(), ctx.result, st)
    doc = PR.to_doc(pr, ctx.project, L=ctx.L, A=ctx.Ap, origin=ctx.origin)
    head = {'project': ctx.project.name, 'variant': ctx.variant.name, 'created': ctx.stamp, 'frame': ctx.frame,
            'units': ctx.units, 'angles': ctx.angles}
    doc = {'schema': doc.pop('schema'), **head, **{k: v for k, v in doc.items() if k not in ('project', 'variant')}}
    ctx.meta['perception'] = [('perception_range.json', _json(doc).encode('utf-8')),
                              ('perception_range.png', PR.png(pr))]
    return ctx.meta['perception']


def sensor_coverage_doc(ctx: _Ctx, res=None) -> dict:
    """The lidar and radar coverage of the export's variant as JSON, in the export frame, units and angles."""
    from . import sensor_coverage as SC
    from .analysis import Engine
    res = res or SC.run(ctx.project, ctx.opts.engine or Engine(), ctx.variant)
    doc = SC.to_doc(res, ctx.project, L=ctx.L, A=ctx.Ap, origin=ctx.origin)
    head = {'project': ctx.project.name, 'variant': ctx.variant.name, 'created': ctx.stamp, 'frame': ctx.frame,
            'units': ctx.units, 'angles': ctx.angles}
    return {'schema': doc.pop('schema'), **head, **{k: v for k, v in doc.items() if k not in ('project', 'variant')}}


def _sensor_coverage(ctx: _Ctx):
    """sensor_coverage.json (lidar, radar and camera ranges per object and direction, sector verdicts, what the
    vehicle blocks, camera-lidar overlap, ground density) and the plan PNG."""
    if 'sensor_coverage' in ctx.meta:
        return ctx.meta['sensor_coverage']
    from . import sensor_coverage as SC
    from .analysis import Engine
    res = SC.run(ctx.project, ctx.opts.engine or Engine(), ctx.variant)
    ctx.meta['sensor_coverage'] = [('sensor_coverage.json', _json(sensor_coverage_doc(ctx, res)).encode('utf-8')),
                                   ('sensor_coverage.png', SC.png(res))]
    return ctx.meta['sensor_coverage']


def sync_plan_doc(ctx: _Ctx, res=None) -> dict:
    """The sync and timing plan of the export's variant as JSON, in the export frame, units and angles."""
    from . import timing as TM
    res = res or TM.plan(ctx.project, ctx.variant)
    doc = TM.to_doc(res, ctx.project, L=ctx.L, A=ctx.Ap, origin=ctx.origin)
    head = {'project': ctx.project.name, 'variant': ctx.variant.name, 'created': ctx.stamp, 'frame': ctx.frame,
            'units': ctx.units, 'angles': ctx.angles}
    return {'schema': doc.pop('schema'), **head, **{k: v for k, v in doc.items() if k not in ('project', 'variant')}}


def _sync_plan(ctx: _Ctx):
    """sync_plan.json (trigger offsets against the lidar sweep, groups, motion blur) and the dial PNG."""
    from . import timing as TM
    res = TM.plan(ctx.project, ctx.variant)
    return [('sync_plan.json', _json(sync_plan_doc(ctx, res)).encode('utf-8')), ('sync_plan.png', TM.png(res))]


def _lut(ctx: _Ctx):
    if ctx.opts.lut is not None:
        return ctx.opts.lut
    if 'bev_lut' not in ctx.meta:
        if ctx.result is None:
            raise ValueError('The bird\'s-eye remap tables need an analysis result.')
        from .analysis import Engine
        from .stitch import build_lut
        ctx.meta['bev_lut'] = build_lut(ctx.project, ctx.opts.engine or Engine(), ctx.result)
    return ctx.meta['bev_lut']
