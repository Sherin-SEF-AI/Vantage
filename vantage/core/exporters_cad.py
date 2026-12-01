"""Mount points for CAD: DXF (R12) and STEP (AP214) (split out of exporters.py in round 18; exporters.py re-exports
every name).

Each camera's position with an aim line, on a layer or as a named point, in the export frame and units, written as
plain text without a CAD library. _outline_polys (the vehicle outline as polylines) is shared with the mount sheet's
plan view. Separate from the documents because a change here is checked in a CAD program, not by reading a page.
"""
from __future__ import annotations

import numpy as np

from .exporters_base import AIM_LENGTH_M, AXES_TEXT, CAM_ACI, _Ctx, _fs


# ====================================================================== DXF (R12)
def _outline_polys(ctx: _Ctx) -> list:
    res = ctx.result
    if res is None or getattr(res, 'grid', None) is None:
        return []
    out = []
    for pl in res.grid.outline:
        a = np.asarray(pl, float)
        if len(a) >= 2:
            out.append(a[:, :2])
    return out


def _dxf(ctx: _Ctx) -> str:
    s, o, dp = ctx.scale, ctx.origin, ctx.pdp
    out = []

    def g(code, val):
        out.append(f'{code:>3}\n{val}\n')

    def num(v):
        return _fs(v, dp) if dp else _fs(v, 0)

    ents = []          # (kind, data) to compute extents first
    pts = []
    for cm in ctx.models:
        c = cm.cam
        p0 = (c.pos() - o) * s
        p1 = p0 + cm.aim * AIM_LENGTH_M * s
        tp = p0 + np.array([0.04, 0.04, 0.0]) * s
        pts += [p0, p1]
        ents.append(('cam', cm, p0, p1, tp))
    polys = []
    zg = -o[2] * s
    for a in _outline_polys(ctx):
        q = np.column_stack([(a[:, 0] - o[0]) * s, (a[:, 1] - o[1]) * s, np.full(len(a), zg)])
        closed = len(q) > 2 and np.allclose(q[0], q[-1])
        if closed:
            q = q[:-1]
        polys.append((q, closed))
        pts += list(q)
    P = np.array(pts) if pts else np.zeros((1, 3))
    lo, hi = P.min(axis=0), P.max(axis=0)

    g(0, 'SECTION'); g(2, 'HEADER')
    g(9, '$ACADVER'); g(1, 'AC1009')
    g(9, '$DWGCODEPAGE'); g(3, 'ANSI_1252')          # R12 text is 8-bit; the file is written in cp1252
    g(9, '$INSUNITS'); g(70, 4 if ctx.units == 'mm' else 6)
    g(9, '$MEASUREMENT'); g(70, 1)
    g(9, '$EXTMIN'); g(10, num(lo[0])); g(20, num(lo[1])); g(30, num(lo[2]))
    g(9, '$EXTMAX'); g(10, num(hi[0])); g(20, num(hi[1])); g(30, num(hi[2]))
    g(0, 'ENDSEC')

    g(0, 'SECTION'); g(2, 'TABLES')
    g(0, 'TABLE'); g(2, 'LTYPE'); g(70, 1)
    g(0, 'LTYPE'); g(2, 'CONTINUOUS'); g(70, 0); g(3, 'Solid line'); g(72, 65); g(73, 0); g(40, '0.0')
    g(0, 'ENDTAB')
    layers = [('CAMERAS', 7), ('AIM', 1), ('LABELS', 7), ('OUTLINE', 8)]
    g(0, 'TABLE'); g(2, 'LAYER'); g(70, len(layers))
    for name, col in layers:
        g(0, 'LAYER'); g(2, name); g(70, 0); g(62, col); g(6, 'CONTINUOUS')
    g(0, 'ENDTAB')
    g(0, 'TABLE'); g(2, 'STYLE'); g(70, 1)
    g(0, 'STYLE'); g(2, 'STANDARD'); g(70, 0); g(40, '0.0'); g(41, '1.0'); g(50, '0.0'); g(71, 0); g(42, '0.2')
    g(3, 'txt'); g(4, '')
    g(0, 'ENDTAB')
    g(0, 'ENDSEC')

    g(0, 'SECTION'); g(2, 'ENTITIES')
    th = 0.08 * s
    for _, cm, p0, p1, tp in ents:
        col = CAM_ACI[cm.cam.slot % len(CAM_ACI)]
        g(0, 'POINT'); g(8, 'CAMERAS'); g(62, col); g(10, num(p0[0])); g(20, num(p0[1])); g(30, num(p0[2]))
        g(0, 'LINE'); g(8, 'AIM'); g(62, col)
        g(10, num(p0[0])); g(20, num(p0[1])); g(30, num(p0[2]))
        g(11, num(p1[0])); g(21, num(p1[1])); g(31, num(p1[2]))
        g(0, 'TEXT'); g(8, 'LABELS'); g(62, col)
        g(10, num(tp[0])); g(20, num(tp[1])); g(30, num(tp[2])); g(40, num(th) if dp == 0 else _fs(th, 3))
        g(1, cm.cam.tag.replace('\n', ' '))
    for q, closed in polys:
        g(0, 'POLYLINE'); g(8, 'OUTLINE'); g(66, 1); g(10, '0.0'); g(20, '0.0'); g(30, num(zg)); g(70, 1 if closed else 0)
        for v in q:
            g(0, 'VERTEX'); g(8, 'OUTLINE'); g(10, num(v[0])); g(20, num(v[1])); g(30, num(v[2]))
        g(0, 'SEQEND'); g(8, 'OUTLINE')
    g(0, 'ENDSEC')
    g(0, 'EOF')
    return ''.join(out)


# ====================================================================== STEP (AP214)
def _step_str(s: str) -> str:
    out, ext = [], []

    def flush():
        if ext:
            out.append('\\X2\\' + ''.join(f'{ord(ch):04X}' for ch in ext) + '\\X0\\')
            ext.clear()

    for ch in str(s):
        o = ord(ch)
        if o > 0xFFFF:
            ch, o = '?', ord('?')
        if 32 <= o <= 126:
            flush()
            out.append("''" if ch == "'" else ('\\\\' if ch == '\\' else ch))
        else:
            ext.append(' ' if o < 32 else ch)
            if o < 32:
                flush()
    flush()
    return "'" + ''.join(out) + "'"


def _step_real(v, dp: int) -> str:
    s = _fs(v, dp)
    if '.' not in s:
        s += '.'
    return s


def _step(ctx: _Ctx) -> str:
    rows = []

    def add(text):
        rows.append(text)
        return f'#{len(rows)}'

    dp, s, o = ctx.pdp, ctx.scale, ctx.origin
    pt = lambda name, v: add(f"CARTESIAN_POINT({_step_str(name)},({','.join(_step_real(x, dp) for x in v)}))")
    dr = lambda name, v: add(f"DIRECTION({_step_str(name)},({','.join(_step_real(x, 6) for x in v)}))")

    app = add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
    add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,{app})")
    pctx = add(f"PRODUCT_CONTEXT('',{app},'mechanical')")
    prod = add(f"PRODUCT('vantage_camera_mounts',{_step_str('Camera mount points')},"
               f"{_step_str(ctx.project.name + ' / ' + ctx.variant.name)},({pctx}))")
    add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,({prod}))")
    pdf = add(f"PRODUCT_DEFINITION_FORMATION('','',{prod})")
    pdc = add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{app},'design')")
    pd = add(f"PRODUCT_DEFINITION('design','',{pdf},{pdc})")
    pds = add(f"PRODUCT_DEFINITION_SHAPE('','',{pd})")
    if ctx.units == 'mm':
        lu = add('(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))')
    else:
        lu = add('(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))')
    au = add('(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))')
    su = add('(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())')
    unc = add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({'1.E-03' if ctx.units == 'mm' else '1.E-06'}),{lu},"
              "'distance_accuracy_value','confusion accuracy')")
    gctx = add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({unc}))"
               f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({lu},{au},{su}))"
               "REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY'))")
    o_pt = pt('origin', (0.0, 0.0, 0.0))
    o_z = dr('', (0.0, 0.0, 1.0))
    o_x = dr('', (1.0, 0.0, 0.0))
    o_ax = add(f"AXIS2_PLACEMENT_3D({_step_str(ctx.frame_label)},{o_pt},{o_z},{o_x})")
    members, places = [], []
    for cm in ctx.models:
        c = cm.cam
        p0 = (c.pos() - o) * s
        p1 = p0 + cm.aim * AIM_LENGTH_M * s
        cp = pt(c.tag, p0)
        z = dr(f'{c.tag} optical axis', cm.aim)
        x = dr(f'{c.tag} image right', -cm.R[:, 1])
        places.append(add(f"AXIS2_PLACEMENT_3D({_step_str(c.tag)},{cp},{z},{x})"))
        ep = pt(f'{c.tag} aim', p1)
        members += [cp, add(f"POLYLINE({_step_str(c.tag + ' aim')},({cp},{ep}))")]
    items = [o_ax]
    if members:
        items.append(add(f"GEOMETRIC_CURVE_SET('camera mount points',({','.join(members)}))"))
    items += places
    rep = add(f"GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION('camera mounts',({','.join(items)}),{gctx})")
    add(f"SHAPE_DEFINITION_REPRESENTATION({pds},{rep})")

    head = [
        'ISO-10303-21;',
        'HEADER;',
        f"FILE_DESCRIPTION(({_step_str('Vantage camera mount points')},"
        f"{_step_str('frame ' + ctx.frame_label + '; ' + AXES_TEXT + '; z axis = optical axis, x = image right')}),"
        "'2;1');",
        f"FILE_NAME('mount-points.step',{_step_str(ctx.stamp)},('Vantage'),('Vantage'),'Vantage','Vantage','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        'ENDSEC;',
        'DATA;',
    ]
    body = [f'#{i + 1}={r};' for i, r in enumerate(rows)]
    return '\n'.join(head + body + ['ENDSEC;', 'END-ISO-10303-21;']) + '\n'
