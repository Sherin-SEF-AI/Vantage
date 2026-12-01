"""The assistant's tools for round 18's studies.

Each tool is a function here (tc: the ToolContext, then the tool's own arguments; it returns plain JSON, writes
nothing and carries no file path) and one row in _tools(). The MCP server offers every tool of this table too
(mcp.service._assistant_tools); a new one needs its entry in vantage.mcp.service.HINTS (tests/test_r18_security.py).
Keep a registration to the function and its row, so studies added side by side do not collide."""
from __future__ import annotations


def _T():
    from . import tools
    return tools


def _variant(tc, name):
    from .r14_tools import _variant as v
    return v(tc, name)


def _cancel(tc):
    ev = getattr(tc, 'cancel', None)
    return (lambda: ev.is_set()) if ev is not None else None


# =========================================================================== effective resolution
def get_effective_resolution(tc, camera=None, motion_blur_px=None, variant=None, **_):
    """The effective-resolution study on the snapshot (about a second): per camera the facing, along-ground, across-
    ground and vertical-surface density at the ROI edge, the system MTF50 and MTF10 against Nyquist, the inputs that
    are datasheet values and those assumed, the findings; with camera, that camera's rows only."""
    from ..core import resolution as RS
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    st = RS.settings_of(tc.project)
    if motion_blur_px is not None:
        st = RS.ResolutionSettings.from_dict({**st.to_dict(), 'motion_blur_px': motion_blur_px})
    res = RS.run(tc.project, tc.engine, settings=st, variant=v, cancel=_cancel(tc))
    if res is None:
        return {'error': 'cancelled'}
    out = RS.summary(res)
    if camera:
        rows = [c for c in out['cameras'] if str(camera) in (c['tag'], c.get('name'))]
        if not rows:
            return {'error': f'no visible camera {camera!r}: ' + ', '.join(c['tag'] for c in out['cameras'])}
        out['cameras'] = rows
    return out


# =========================================================================== compute and links
def get_compute_links(tc, platform=None, library=None, variant=None, **_):
    """Compute and links on the snapshot (milliseconds): per unit and deserializer the cameras, link and CSI-2 load,
    free ports, Ethernet and storage load; with platform, the same as if the units were those platforms (nothing
    changes); with library, the platforms to choose from with their figures and sources."""
    from ..core import platforms as PL
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    p = tc.project
    ids = [x.strip() for x in str(platform or '').split(',') if x.strip()]
    if ids:
        try:
            p = PL.with_platforms(p, ids)
            v = p.variant_by_uid(v.uid) or p.variant
        except (KeyError, ValueError) as e:
            return {'error': str(e.args[0] if e.args else e), 'platforms': [x.id for x in PL.available(tc.project)]}
    out = PL.summary(PL.run(p, tc.engine, variant=v))
    if ids:
        out['tried'] = ids
        out['note'] = 'evaluated as if the units were these platforms: the project is unchanged'
    if library:
        out['library'] = PL.library_doc(tc.project)
    return out


# =========================================================================== motion and shutter
def get_motion_and_shutter(tc, camera=None, speed_kmh=None, yaw_rate_deg_s=None, exposure_ms=None, readout_ms=None,
                           variant=None, **_):
    """The motion-and-shutter study on the snapshot (under a second): per camera the motion blur at the set speed,
    the longest exposure and the top speed at which it still meets the minimum density, the rolling-shutter row
    times, skew and lidar projection error, each input with where it comes from; with camera, that camera only."""
    from ..core import motion_blur as MB
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    d = MB.settings_of(tc.project).to_dict()
    for k, a in (('speed_kmh', speed_kmh), ('yaw_rate_deg_s', yaw_rate_deg_s), ('exposure_ms', exposure_ms),
                 ('readout_ms', readout_ms)):
        if a is not None:
            d[k] = a
    res = MB.run(tc.project, tc.engine, settings=MB.MotionSettings.from_dict(d), variant=v, cancel=_cancel(tc))
    if res is None:
        return {'error': 'cancelled'}
    out = MB.summary(res)
    if camera:
        rows = [c for c in out['cameras'] if str(camera) in (c['tag'], c.get('name'))]
        if not rows:
            return {'error': f'no visible camera {camera!r}: ' + ', '.join(c['tag'] for c in out['cameras'])}
        out['cameras'] = rows
    return out


# =========================================================================== lidar scan patterns
def get_lidar_scan_patterns(tc, lidar=None, as_model=None, library=None, variant=None, **_):
    """The lidar scan-pattern study on the snapshot (about a second per lidar): each lidar's pattern, the points on
    a target against range and integration time, the vertical gap between scan lines, the share of the field covered
    after N frames; as_model evaluates the lidars as that model (nothing changes); library lists the generic models."""
    from ..core import lidar_patterns as LP
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    lib = LP.library_doc() if library else None
    if not LP.lidars_of(tc.project, v):
        out = {'error': 'no visible lidar in the variant'}
        return dict(out, generic_models=lib) if lib is not None else out
    d = LP.settings_of(tc.project).to_dict()
    if as_model:
        d['as_model'] = str(as_model)
    try:
        res = LP.run(tc.project, tc.engine, settings=LP.LidarPatternSettings.from_dict(d), variant=v,
                     cancel=_cancel(tc))
    except KeyError as e:
        return {'error': str(e.args[0] if e.args else e)}
    if res is None:
        return {'error': 'cancelled'}
    out = LP.summary(res)
    if lidar:
        rows = [r for r in out['lidars'] if str(lidar) in (r['tag'], r.get('name'))]
        if not rows:
            return {'error': f'no visible lidar {lidar!r}: ' + ', '.join(r['tag'] for r in out['lidars'])}
        out['lidars'] = rows
        out['lines'] = [ln for ln in out['lines'] if ln.startswith(rows[0]['tag'] + ' ')]
    if lib is not None:
        out['generic_models'] = lib
    return out


# =========================================================================== traffic occlusion, extent occlusion
def get_traffic_occlusion(tc, scene=None, neighbours=None, speed_kmh=None, variant=None, **_):
    """The traffic-occlusion study on the snapshot (a few seconds): per scene what the rig keeps with the neighbours
    in place against the empty road; scene: only these scenes; neighbours: a scene of the caller's own boxes
    (nothing is saved)."""
    from ..core import traffic_occlusion as TO
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    d = TO.settings_of(tc.project).to_dict()
    if scene:
        ids = [x.strip() for x in str(scene).split(',') if x.strip()]
        bad = [x for x in ids if x not in TO.SCENE_IDS and x != TO.CUSTOM]
        if bad:
            return {'error': f'no scene {", ".join(bad)}', 'scenes': list(TO.SCENE_IDS) + [TO.CUSTOM]}
        d['scenes'] = [x for x in ids if x != TO.CUSTOM]
        if TO.CUSTOM not in ids and neighbours is None:
            d['neighbours'] = []
    if neighbours is not None:
        if not isinstance(neighbours, list) or not all(isinstance(n, dict) for n in neighbours):
            return {'error': 'neighbours: a list of {kind, x, y, yaw, length, width, height} (metres, degrees; '
                             'kind: ' + ', '.join(TO.KINDS) + ')'}
        d['neighbours'] = neighbours
    if speed_kmh is not None:
        d['speed_kmh'] = speed_kmh
    res = TO.run(tc.project, tc.engine, settings=TO.TrafficSettings.from_dict(d), variant=v, cancel=_cancel(tc))
    if res is None:
        return {'error': 'cancelled, or the project has no vehicle body or the variant no visible camera'}
    return TO.summary(res)


def get_object_visibility(tc, x=None, y=None, object_class=None, camera=None, variant=None, **_):
    """What each camera gets of an object standing at a ground point: its pixel height and width, the share of it
    the body, rig and housings leave in view, the visible part's pixels, and the verdicts by its centre and by its
    extent (core.extent). Milliseconds."""
    from ..core import extent as EX
    from ..core import perception as PR
    from ..core.lens import resolve
    from ..core.materials import _project_for
    try:
        v = _variant(tc, variant)
        gx, gy = float(x), float(y)
    except (TypeError, ValueError) as e:
        return {'error': str(e) if variant else 'x and y: the ground point, metres in the vehicle frame'}
    p = _project_for(tc.project, v)
    st = PR.PerceptionSettings.from_dict(getattr(p.analysis, 'perception', None))
    classes = st.object_classes()
    cls = next((c for c in classes if c.name.lower() == str(object_class or classes[0].name).lower()), None)
    if cls is None:
        return {'error': f'no class {object_class!r}: ' + ', '.join(c.name for c in classes)}
    ex = EX.ExtentSettings.from_dict({**st.extent().to_dict(), 'mode': 'on'})
    vg = tc.engine.vehicle_geom(p, v)
    G = [[gx, gy]]
    rows = []
    for c in v.cameras:
        if not c.visible or (camera and str(camera) not in (c.tag, c.name)):
            continue
        intr = resolve(p.module_for(c), p.lens_for(c))
        cube = tc.engine.cube(c.pos(), vg) if vg is not None else None
        o = EX.object_view(c, intr, G, cls, cube, ex)
        h0, _, seen0 = PR.object_pixels(c, intr, G, cls, cube)
        rows.append({'camera': c.tag, 'in_image': bool(o['height_px'][0] > 0),
                     'height_px': round(float(o['height_px'][0]), 1), 'width_px': round(float(o['width_px'][0]), 1),
                     'visible_fraction': round(float(o['visible_fraction'][0]), 3),
                     'visible_height_px': round(float(o['visible_height_px'][0]), 1),
                     'visible_width_px': round(float(o['visible_width_px'][0]), 1),
                     'by_extent': {'seen': bool(o['seen'][0]), 'resolved': bool(o['resolved'][0])},
                     'by_centre': {'seen': bool(seen0[0]), 'resolved': bool(seen0[0] and h0[0] >= cls.min_px)}})
    if not rows:
        return {'error': f'no visible camera {camera!r}' if camera else 'no visible camera in the variant'}
    return {'object': {'class': cls.name, 'height_m': cls.height, 'width_m': cls.width, 'above_ground_m': cls.base,
                       'min_px': cls.min_px, 'x': gx, 'y': gy},
            'rule': {'min_visible': ex.min_visible, 'min_visible_status': 'assumed', 'samples': [ex.cols, ex.rows],
                     'study_setting': st.extent_occlusion},
            'cameras': rows,
            'meaning': ('by_centre: the perception range\'s default test (the ray to the object\'s centre); by_extent: '
                        'at least min_visible of the samples over the object in view, and the visible part\'s pixel '
                        'height against min_px. study_setting says which of the two the perception range uses now.'),
            'limits': list(EX.LIMITS_TEXT)}


# =========================================================================== the assistant's cost ledger
def assistant_spend(tc, month=None, **_):
    """The cost ledger of the in-app assistant's paid API calls (assistant/ledger.py): figures only, no text."""
    from . import ledger as LG
    if month is not None and not (isinstance(month, str) and len(month) == 7 and month[4] == '-'
                                  and month.replace('-', '').isdigit()):
        return {'error': 'month: YYYY-MM (UTC), e.g. 2026-11; leave it out for this month'}
    return LG.month_total(month)


# =========================================================================== round 19: the Jetson check
def check_jetson_report(tc, path=None, variant=None, **_):
    """A Jetson check report (core/jetson_check.py) read from path, which must lie in the folders Vantage may read
    for Claude: the verdicts with their fixes, the cameras the driver saw and the variant's ports against the lenses
    found. The report's own lines go out fenced as data."""
    import os
    from ..core import jetson_check as JC
    from ..mcp.session import PathRefused, mcp_roots, resolve_in_roots
    from .agent import UNTRUSTED_NOTE, fence_untrusted
    if not isinstance(path, str) or not path.strip():
        return {'error': 'path: the report.json (or report.txt, or its folder) the Jetson check script wrote'}
    roots = mcp_roots()
    if getattr(tc.project, 'path', ''):
        roots.append(os.path.dirname(os.path.realpath(tc.project.path)))
    if getattr(tc, 'working_dir', ''):
        roots.append(os.path.realpath(tc.working_dir))
    try:
        real = resolve_in_roots(path, roots)
    except PathRefused:
        return {'error': 'the report lies outside the folders Vantage may read for Claude (the user allows a folder '
                         'with `vantage --mcp --root DIR` or VANTAGE_MCP_ROOTS)'}
    try:
        v = _variant(tc, variant)
        res = JC.check(real)
    except (OSError, ValueError) as e:
        return {'error': str(getattr(e, 'strerror', None) or e)[:300]}
    out = JC.summary(res)
    pm = JC.port_map(tc.project, res, variant=v)
    out['port_map'] = {k: pm[k] for k in ('variant', 'rows', 'deserializers', 'issues', 'assumption')}
    ev = {f['id']: f['evidence'] for f in res.findings}
    for f in out['verdicts']:
        f['evidence'] = [fence_untrusted(e, 'report line', inline=True) for e in ev.get(f['id'], [])]
    out['note'] = ('Fixes are for the user to run on the Jetson; Vantage runs nothing there. A port-map edit is a '
                   'proposal (propose_changes). ' + UNTRUSTED_NOTE)
    return out


# =========================================================================== round 19: the 360 video stitch
def get_stitch360(tc, camera=None, cameras=None, width_px=None, stitch_m=None, variant=None, **_):
    """The 360 video stitch study on the snapshot (about a second): per camera the field of view and px/deg against
    the panorama's, the horizon, the up-and-down limits and the sphere seen with and without the car, per seam the
    error at the join by distance; with camera, that camera's row only."""
    from ..core import stitch360 as SC
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    d = SC.settings_of(tc.project).to_dict()
    if cameras:
        d['cameras'] = [t.strip() for t in (cameras if isinstance(cameras, list) else str(cameras).split(','))
                        if str(t).strip()]
    for k, a in (('pano_width_px', width_px), ('stitch_m', stitch_m)):
        if a is not None:
            d[k] = a
    res = SC.run(tc.project, tc.engine, settings=SC.Stitch360Settings.from_dict(d), variant=v, cancel=_cancel(tc))
    if res is None:
        return {'error': 'cancelled'}
    out = SC.summary(res)
    if camera:
        rows = [c for c in out['cameras'] if str(camera) == c['tag']]
        if not rows:
            return {'error': f'no stitched camera {camera!r}: ' + ', '.join(c['tag'] for c in out['cameras'])}
        out['cameras'] = rows
    return out


# =========================================================================== round 19: the 360 camera mast
def get_mast360(tc, heights=None, clearance_m=None, variant=None, **_):
    """The 360 camera mast study on the snapshot (a few seconds; core.mast360.tool)."""
    from ..core import mast360 as MS
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    return MS.tool(tc, heights=heights, clearance_m=clearance_m, variant=v, cancel=_cancel(tc))



# =========================================================================== round 19: camera labels, screen board
def get_camera_labels(tc, variant=None, **_):
    """The camera labels of a variant (core/camera_labels.py): per camera the printed fields, the unit id, the QR's
    JSON payload and whether its lens calibration names that unit."""
    from ..core import camera_labels as CL
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    return CL.summary(tc.project, v)


def plan_screen_board(tc, width_px=None, height_px=None, diagonal_in=None, width_mm=None, pitch_mm=None,
                      square_px=None, camera=None, variant=None, **_):
    """A ChArUco board for a screen (core/screen_board.py): squares, their exact size, the ruler check, the distances
    the camera's lens reads it at and the warnings. Computes only."""
    from ..core import screen_board as SB
    try:
        v = _variant(tc, variant)
        scr = SB.Screen(int(width_px or 1920), int(height_px or 1080), width_mm=float(width_mm or 0),
                        diagonal_in=float(diagonal_in or 0), pitch_mm=float(pitch_mm or 0))
        cam = next((c for c in v.cameras if c.tag == camera), None) if camera else (v.cameras[0] if v.cameras
                                                                                    else None)
        if camera and cam is None:
            return {'error': f'no camera {camera!r}: ' + ', '.join(c.tag for c in v.cameras)}
        m = tc.project.module_for(cam) if cam is not None else None
        lens = tc.project.nominal_lens_for(cam) if cam is not None else None
        out = SB.summary(SB.plan(scr, int(square_px) if square_px else None, m, lens))
    except (TypeError, ValueError) as e:
        return {'error': str(e)}
    out['camera'] = cam.tag if cam is not None else None
    return out


# =========================================================================== round 19: lens calibration from a pan
def pan_calibrate(tc, camera=None, path=None, variant=None, **_):
    """A camera's lens calibration from a pan of distant scenery (core/pan_calib.py) in a video or a folder of frames
    at path, which must lie in the folders Vantage may read for Claude. Computes only: the camera keeps its lens."""
    import os
    from ..core import pan_calib as PC
    from ..mcp.session import PathRefused, mcp_roots, resolve_in_roots
    if not isinstance(path, str) or not path.strip():
        return {'error': 'path: a video of the pan, or a folder of its frames'}
    roots = mcp_roots()
    if getattr(tc.project, 'path', ''):
        roots.append(os.path.dirname(os.path.realpath(tc.project.path)))
    if getattr(tc, 'working_dir', ''):
        roots.append(os.path.realpath(tc.working_dir))
    try:
        real = resolve_in_roots(path, roots)
        v = _variant(tc, variant)
    except PathRefused:
        return {'error': 'the file lies outside the folders Vantage may read for Claude (the user allows a folder '
                         'with `vantage --mcp --root DIR` or VANTAGE_MCP_ROOTS)'}
    except ValueError as e:
        return {'error': str(e)}
    if not os.path.exists(real):
        return {'error': 'not found'}
    cam = next((c for c in v.cameras if c.tag == camera), None) if camera else (v.cameras[0] if v.cameras else None)
    if cam is None:
        return {'error': f'no camera {camera!r}: ' + ', '.join(c.tag for c in v.cameras)}
    try:
        res = PC.solve(PC.frames_from(real, cancel=_cancel(tc)), tc.project.module_for(cam),
                       tc.project.nominal_lens_for(cam), PC.PanSettings(), cancel=_cancel(tc))
    except (OSError, ValueError) as e:
        return {'error': str(getattr(e, 'strerror', None) or e)[:300]}
    out = PC.to_doc(res, cam.tag, os.path.basename(real))
    out['note'] = ('Computed only: the camera keeps its lens. The user applies it in Calibrate ▸ Lens calibration '
                   'from a pan, or with vantage PROJECT --pan-calib TAG=SOURCE --save.')
    return out


# =========================================================================== round 19: automatic calibration
def auto_calibrate(tc, path=None, camera=None, sources=None, method=None, variant=None, **_):
    """The automatic calibration (core/auto_calib.py) of cameras from files only: path (a video, a folder of frames,
    a recording or a stitcher project) for camera, or sources {tag: path}; each path must lie in the folders Vantage
    may read for Claude. Never opens a live stream. Computes only: the cameras keep their lenses."""
    import os
    from ..core import auto_calib as AC
    from ..mcp.session import PathRefused, mcp_roots, resolve_in_roots
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    want = {}
    if isinstance(sources, dict) and sources:
        want = {str(k): str(x) for k, x in list(sources.items())[:16]}
    elif isinstance(path, str) and path.strip():
        if camera in (None, '', 'all') and path.lower().endswith(AC.STITCHER_EXTS):
            want = {c.tag: path for c in v.cameras if c.visible}
        else:
            cam = camera or (v.cameras[0].tag if v.cameras else '')
            want = {str(cam): path}
    if not want:
        return {'error': 'path (with camera) or sources {tag: path}: a video, a folder of frames, a recording or a '
                         'stitcher project (.pto/.pts); live streams are the user\'s, on the Automatic calibration '
                         'page'}
    if method is not None and method not in AC.METHODS:
        return {'error': f'method: one of {", ".join(AC.METHODS)}'}
    roots = mcp_roots()
    if getattr(tc.project, 'path', ''):
        roots.append(os.path.dirname(os.path.realpath(tc.project.path)))
    if getattr(tc, 'working_dir', ''):
        roots.append(os.path.realpath(tc.working_dir))
    plans = AC.default_plans(tc.project, v)
    run_plans = {}
    for tag, src in want.items():
        if tag not in plans:
            return {'error': f'no visible camera {tag!r}: ' + ', '.join(plans)}
        if src.lower() in ('synthetic:board', 'synthetic:pan', 'synthetic:drive'):
            real = src.lower()
        elif src.strip().lower() == 'stream' or src.lower().startswith('synthetic') or \
                AC.source_kind(src) == 'live' and not os.path.isabs(os.path.expanduser(src)):
            return {'error': f'{tag}: a live stream is never opened from here; give a file or folder, or the user '
                             'runs it on Calibrate ▸ Automatic calibration'}
        else:
            try:
                real = resolve_in_roots(src, roots)
            except PathRefused:
                return {'error': f'{tag}: the file lies outside the folders Vantage may read for Claude (the user '
                                 'allows a folder with `vantage --mcp --root DIR` or VANTAGE_MCP_ROOTS)'}
            if not os.path.exists(real):
                return {'error': f'{tag}: not found'}
        run_plans[tag] = AC.CameraPlan(tag, real, method or ('stitcher' if real.lower().endswith(AC.STITCHER_EXTS)
                                                             else 'auto'))
    st = AC.AutoSettings(seconds=30.0)
    try:
        res = AC.run(tc.project, run_plans, st, getattr(tc, 'engine', None), v, cancel=_cancel(tc))
    except (OSError, ValueError) as e:
        return {'error': str(getattr(e, 'strerror', None) or e)[:300]}
    if res is None:
        return {'error': 'cancelled'}
    out = AC.summary(res)
    for c, r in zip(out['cameras'], res.rows):
        c['decided'] = r.decided
        c['gates'] = [{'gate': g['gate'], 'ok': g['ok'], 'text': g['text']} for g in r.gates]
        c['record'] = r.record if r.accepted else None
    out['note'] = ('Computed only: the cameras keep their lenses. The user applies the accepted results on Calibrate '
                   '▸ Automatic calibration, or with vantage PROJECT --auto-calib SPEC --save.')
    return out


# =========================================================================== round 20: live stitched views
def stitch_views(tc, view='pano', width=None, preset=None, variant=None, **_):
    """A view's remap tables (core/stitch_views.py: the 360 panorama, a 3D bowl view or the bird's-eye view) built for
    the snapshot and the synthetic parking world stitched into it: coverage, seams, body and empty pixels, times."""
    from ..core import stitch_views as SV
    try:
        v = _variant(tc, variant)
    except ValueError as e:
        return {'error': str(e)}
    return SV.tool(tc.project, tc.engine, view=view, width=width, preset_name=preset, variant=v, cancel=_cancel(tc))


def _tools():
    T = _T()
    Tool = T.Tool
    S = {'type': 'string'}
    return [
        Tool('get_effective_resolution', 'Compute the effective resolution',
             'What the pixels resolve, beyond the pixel density on a target facing the camera that get_coverage '
             'reports: per camera, at the worst cell of its part of the ROI edge, the density facing the camera, '
             'along and across the ground (foreshortened at a slant, exact for the lens model) and on a vertical '
             'surface; and the system MTF (diffraction from the f-number, the pixel aperture, defocus from the lens\'s '
             'focus range, optional motion blur): the spatial frequency at MTF50 and MTF10 against Nyquist and the '
             'density that leaves. Says which inputs are datasheet values and which are assumed (f/2.0 when the '
             'lens states no aperture); no measured lens MTF. About a second.',
             {'camera': {**S, 'description': 'one camera\'s tag (default: every visible camera)'},
              'motion_blur_px': {'type': 'number', 'description': 'smear during the exposure, pixels (default 0)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_effective_resolution, 'compute'),
        Tool('get_compute_links', 'Compute the compute and links summary',
             'What the cameras, lidars and radars plug into: per compute unit and deserializer the cameras on its '
             'ports, the busiest camera link against the link rate (GMSL2 6 Gbit/s …), the CSI-2 load against the '
             'deserializer\'s lanes, free ports, the Ethernet load of the lidars and radars and the storage write '
             'load, and the findings. A camera\'s port counts through the units in order. platform evaluates the '
             'rig as if the units were those platforms (nothing changes); library lists the platforms with every '
             'figure marked datasheet (with its source) or assumed. To change the first unit\'s platform: '
             'edit_project on the ecu (platform). Milliseconds.',
             {'platform': {**S, 'description': 'platform ids to try, comma-separated: the first unit\'s, then '
                                               'further units\''},
              'library': {'type': 'boolean', 'description': 'also list the available platforms and their figures'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_compute_links, 'compute'),
        Tool('get_motion_and_shutter', 'Compute motion blur and rolling-shutter effects',
             'What the cameras still resolve while the car moves: per camera the motion blur in pixels during the '
             'exposure at the set speed and yaw rate (exact for the lens model), the pixel density that leaves '
             'against the project\'s minimum, the longest exposure and the top speed at which the camera still '
             'meets it, and for a rolling shutter the time of each row, the skew of an upright object and how far '
             'an uncompensated lidar point lands off (pixels and centimetres). Says where each input comes from: the '
             'shutter type is the module\'s; the readout time is assumed (no library module states one) unless '
             'set; the exposure is the Sync and timing study\'s unless set. Under a second.',
             {'camera': {**S, 'description': 'one camera\'s tag (default: every visible camera)'},
              'speed_kmh': {'type': 'number', 'description': 'vehicle speed, km/h (default the project\'s, 50)'},
              'yaw_rate_deg_s': {'type': 'number', 'description': 'yaw rate, °/s, positive to the left (default 0)'},
              'exposure_ms': {'type': 'number', 'description': 'exposure time, ms (default the project\'s)'},
              'readout_ms': {'type': 'number', 'description': 'rolling-shutter readout, ms (default the project\'s)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_motion_and_shutter, 'compute'),
        Tool('get_lidar_scan_patterns', 'Compute the lidar scan patterns',
             'Where each lidar\'s points really go: its scan pattern (even or non-uniform rings with per-channel '
             'azimuth offsets, a two-prism rosette, a raster), the points it puts on a pedestrian-sized target at '
             '10 to 100 m against the integration time (median, lowest and highest over start times: what matters '
             'for a scanner that never repeats its frame), the vertical gap between scan lines and the share of the '
             'field covered after 1 to 10 frames, counted from generated points. as_model evaluates every lidar as '
             'another model, e.g. a generic pattern (generic_rings16, generic_rings32_dense, generic_rosette70, '
             'generic_raster120x25: not products, every figure assumed); nothing changes. library lists those '
             'models with the sensor-model document a project can hold. About a second per lidar.',
             {'lidar': {**S, 'description': 'one lidar\'s tag (default: every visible lidar)'},
              'as_model': {**S, 'description': 'a sensor model id to evaluate every lidar as (default: its own)'},
              'library': {'type': 'boolean', 'description': 'also list the generic pattern models'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_lidar_scan_patterns, 'compute'),
        Tool('get_traffic_occlusion', 'Compute the traffic occlusion',
             'What the rig still sees with other vehicles around the car: fixed scenes (car_ahead at a time gap, '
             'truck_alongside in the next lane, bus_at_junction crossing ahead, parked_cars along the kerb, '
             'stop_and_go) whose boxes go into the occlusion cube maps as a housing does. Per scene: the ground '
             'lost (under and behind the neighbours), the ROI still covered, per class the range ahead, the sector '
             'checks and the share of the resolved area kept against the empty road, per camera and lidar what it '
             'keeps with its mounting height (a camera above the neighbours\' roofs keeps more), and the findings. '
             'Objects are judged by their extent (half of the object in view, assumed). neighbours runs a scene of '
             'your own boxes; nothing is saved. Fixed scenes, not a traffic simulation. A few seconds.',
             {'scene': {**S, 'description': 'scene ids, comma-separated (default: the project\'s, all five)'},
              'neighbours': {'type': 'array', 'items': {'type': 'object'},
                             'description': 'boxes of your own as the scene "custom": {kind (car, truck, bus, '
                                            'motorcyclist, cyclist, pedestrian, box), x, y (m, the middle of its '
                                            'footprint, vehicle frame), yaw (deg), length, width, height (m, '
                                            'default: the kind\'s)}'},
              'speed_kmh': {'type': 'number', 'description': 'sets the car ahead\'s gap: speed × time gap '
                                                             '(default 50)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_traffic_occlusion, 'compute'),
        Tool('get_object_visibility', 'Compute how much of an object each camera sees',
             'For an object of a perception class standing at a ground point: per camera its height and width in '
             'pixels, the share of it that the body, the rig and the housings leave in view (a grid of samples '
             'over the object against the occlusion cube map), the pixel height and width of the visible part, and '
             'whether it counts as seen and resolved by its centre (the perception range\'s default) and by its '
             'extent (analysis.perception.extent_occlusion = on). Use it to explain a point near the bonnet, a '
             'mirror or a rig bar. Milliseconds.',
             {'x': {'type': 'number', 'description': 'metres forward of the rear axle'},
              'y': {'type': 'number', 'description': 'metres to the left'},
              'object_class': {**S, 'description': 'a perception class name (default the first: Car)'},
              'camera': {**S, 'description': 'one camera\'s tag (default: every visible camera)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_object_visibility, 'compute', ('x', 'y')),
        Tool('assistant_spend', 'Read the assistant\'s spend',
             'The cost ledger of Vantage\'s in-app assistant for a UTC month (default this one): calls, tokens and '
             'the estimated cost per provider and model, the monthly cap and how much of it is used. An estimate '
             'from the tokens each call reported and a dated price table, not an invoice; a model without a price '
             'has its tokens counted and its cost unknown. Figures only: no question or answer is kept.',
             {'month': {**S, 'description': 'YYYY-MM (UTC); default this month'}}, assistant_spend),
        Tool('check_jetson_report', 'Read a Jetson check report',
             'Why a Jetson\'s GMSL cameras (e-con isx031 driver) are not there, from the report of the read-only '
             'script the Jetson check page saves (report.json, report.txt, its folder, or a folder of notes): per '
             'finding a verdict (pass / problem / unknown), whether it blocks, the evidence lines (data, fenced) and '
             'a plain fix with any command for the user to run (a driver built for another kernel than the running '
             'one, the default boot entry without the camera overlay while another entry has it, no device-tree '
             'node, modules not loaded, no /dev/video*, deserializer errors, firmware, the kernel\'s apt hold); the '
             'cameras the driver saw (bus address, lens wide H05R2 / narrow H03R2, boot data and firmware version, '
             'placeholder serials); and the variant\'s camera ports against the lenses found (the port numbering '
             'from the bus address is assumed), mismatches with a proposed edit. Reads only; milliseconds.',
             {'path': {**S, 'description': 'the report file or folder'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             check_jetson_report, 'read', ('path',)),
        Tool('get_stitch360', 'Compute the 360 video stitch',
             'What the wide cameras give an equirectangular 360 video stitched from them: per camera the half field '
             'of view (lens model, calibrated unit lens when present) and px/deg radial and tangential off axis '
             'against the panorama\'s width/360; the horizon seen by each camera and by two or more, overlaps and '
             'gaps; the sky (top) and road (bottom) limits per azimuth; the sphere seen by one and by two, free and '
             'with the body, rig parts and housings blocking; per seam the baseline across the line of sight, the '
             'error at the join in px at each distance (first order), where it drops under 1 px, the seams set far '
             'and set near, and from how far one camera sees a standing person whole. Default cameras: one lens\'s '
             'cameras whose axes spread round the car. Nothing changes. About a second.',
             {'camera': {**S, 'description': 'one stitched camera\'s tag (default: every stitched camera)'},
              'cameras': {**S, 'description': 'the cameras to stitch, comma-separated tags (default: picked)'},
              'width_px': {'type': 'integer', 'description': 'the panorama\'s width (default the project\'s, 5760)'},
              'stitch_m': {'type': 'number', 'description': 'where the seams are set, m (0 = far)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_stitch360, 'compute'),
        Tool('get_mast360', 'Compute the 360 camera mast',
             'The consumer 360 camera (a proxy: two back-to-back 200° fisheyes) on its mast, for each mast height: '
             'the camera\'s top against the clearance limit, per azimuth the lowest elevation the two lenses see and '
             'where that ray meets the ground, with what blocks it (body, rig part, housing), the ground hidden round '
             'the mast, which rig cameras see the mast or its body (share of their image), the mast\'s first bending '
             'mode and 1 g deflection, the GNSS sky it blocks, and the recommended height with its reasons. Works '
             'before the unit is placed (at the settings\' place, else over the cameras, on their rig or the roof). '
             'Nothing changes. A few seconds.',
             {'heights': {**S, 'description': 'mast heights to study, comma-separated metres (lens centre above the '
                                               'mount surface; default the project\'s)'},
              'clearance_m': {'type': 'number', 'description': 'the clearance limit, m above the ground (default '
                                                              '2.10)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             get_mast360, 'compute'),
        Tool('get_camera_labels', 'Read the camera labels',
             'The labels Vantage prints in place of serial numbers (every STURDeCAM31 reports the same placeholder '
             'serial): per camera of the variant its tag, name, lens, sensor mode, port, project, the unit id on the '
             'label (the lens calibration\'s, else TAG-XXXX from the camera\'s id) and the QR code\'s JSON payload '
             '{vl, p: project id, v: variant, t: tag, u: unit id}; whether the camera\'s lens calibration names that '
             'unit. The sheet itself: File > Export > Camera labels, or run_batch --labels OUT.pdf. Milliseconds.',
             {'variant': {**S, 'description': 'variant name (default the active one)'}}, get_camera_labels, 'read'),
        Tool('plan_screen_board', 'Plan a calibration board on a screen',
             'A ChArUco board (DICT_5X5_1000) drawn on a monitor for a lens calibration without a printed board: from '
             'the screen\'s resolution and its diagonal, width or measured pixel pitch, the squares that fit in whole '
             'screen pixels, their exact size in mm, the ruler check (the length of N squares), the nearest sharp '
             'distance (the lens\'s focus_near) and the farthest at which the camera still reads the squares, the '
             'board\'s share of the lens\'s field and the warnings (squares under 8 screen pixels, a screen small for '
             'the lens). Computes only.',
             {'width_px': {'type': 'integer', 'description': 'screen width in pixels (default 1920)'},
              'height_px': {'type': 'integer', 'description': 'screen height in pixels (default 1080)'},
              'diagonal_in': {'type': 'number', 'description': 'stated diagonal, inches'},
              'width_mm': {'type': 'number', 'description': 'stated active width, mm'},
              'pitch_mm': {'type': 'number', 'description': 'measured pixel pitch, mm'},
              'square_px': {'type': 'integer', 'description': 'square side in screen pixels (default: chosen for '
                                                              'the lens)'},
              'camera': {**S, 'description': 'the camera whose lens it is for (default the first)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             plan_screen_board, 'compute'),
        Tool('pan_calibrate', 'Calibrate a lens from a pan',
             'A camera\'s lens calibration without a board, from a video (or a folder of frames) of the camera '
             'turning slowly left-right and up-down at scenery 30 m or more away: SIFT tracks over the kept frames, '
             'a pure-rotation bundle adjustment of the Kannala-Brandt intrinsics (fx, fy, cx, cy, k1-k4). Returns the '
             'calibration record, each parameter\'s standard error, what the data pins and what it does not '
             '(observability), the difference from the library lens, the coverage of the image, and the parallax and '
             'rolling-shutter checks with advice. The path must lie in the folders Vantage may read. Computes only: '
             'the camera keeps its lens. Tens of seconds.',
             {'camera': {**S, 'description': 'the camera\'s tag (default the first)'},
              'path': {**S, 'description': 'a video file of the pan, or a folder of its frames'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             pan_calibrate, 'compute', ('path',)),
        Tool('auto_calibrate', 'Calibrate cameras automatically from files',
             'The automatic calibration of one or more cameras from files (never a live stream): per camera the '
             'method its frames allow, decided and explained (a ChArUco board charuco:10x7 of 40 mm in view: board '
             'calibration; the camera turning at far scenery: calibration from a pan; the body in view while the car '
             'drives, or a ROS 2 bag / nuScenes recording: the installation check\'s pose; a Hugin .pto or PTGui '
             '.pts: its lenses), frames collected until the lens is pinned, the solve, and the checks: RMS, a '
             'held-out set of views, focal length within 5 % of the datasheet, principal point near the centre, a '
             'distortion curve that does not fold back; the state (solved / needs attention with the reason), the '
             'unit id from the camera label and the record. The paths must lie in the folders Vantage may read. '
             'Computes only: the cameras keep their lenses. Tens of seconds per camera.',
             {'path': {**S, 'description': 'a video, a folder of frames, a recording or a stitcher project'},
              'camera': {**S, 'description': 'the camera\'s tag for path (default the first; a stitcher project: '
                                               'every camera)'},
              'sources': {'type': 'object', 'description': '{tag: path} for several cameras at once'},
              'method': {**S, 'description': 'auto (default: decided from the frames), board, pan, pose, stitcher'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             auto_calibrate, 'compute'),
        Tool('stitch_views', 'Build a live stitched view',
             'The remap tables of one live stitched view for the design, and the synthetic parking world (each '
             'camera rendered through its lens model) stitched into it: view pano (the 360 equirectangular '
             'panorama: the 360 stitch study\'s cameras, centre, seams and seam distance; default 1920 wide here), '
             'bowl:PRESET (a virtual camera looking at the 3D bowl: top, front, rear, left, right, front_left, '
             'front_right, rear_left, rear_right; 1280 x 720) or bev (the bird\'s-eye view). Returns the share '
             'covered by the cameras, shown as the body (a panorama shows the roof as the best camera sees it) and '
             'empty, each camera\'s share, the seams, the exposure gains on the scene, the build and stitch times. '
             'Writes nothing: File > Export (pano_lut, bowl_view_lut) writes the tables. A few seconds.',
             {'view': {**S, 'description': 'pano, pano:WIDTH, bev, or bowl:PRESET (default pano)'},
              'width': {'type': 'integer', 'description': 'the view\'s width in pixels (panorama 1024-7680)'},
              'preset': {**S, 'description': 'with view bowl: the bowl preset (default top)'},
              'variant': {**S, 'description': 'variant name (default the active one)'}},
             stitch_views, 'compute'),
    ]


def register(T=None):
    """Add TOOLS_R18 to tools.TOOLS and tools.BY_NAME once (idempotent)."""
    T = T or _T()
    if not hasattr(T, 'BY_NAME'):          # assistant.tools is still being imported (it imports this module near its
        return                             # end): it adds TOOLS_R18 itself, a line later
    have = {t.name for t in T.TOOLS}
    for t in TOOLS_R18:
        if t.name not in have:
            T.TOOLS.append(t)
        T.BY_NAME[t.name] = T.BY_NAME.get(t.name, t)


TOOLS_R18 = _tools()
register()          # (when this module is imported before assistant.tools, tools could not read TOOLS_R18 yet)
