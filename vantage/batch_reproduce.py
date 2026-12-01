"""What --reproduce needs to re-run a result (split out of batch.py in round 18; batch.py re-exports every name).

Which options produce a document that can be re-run, which never can, finding the input files a provenance block
names, and building the command line of the re-run (_reproduction). The comparison itself (reproduce) stays in
batch.py because it calls run(), which calls it.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re

from .batch_args import _GOES_WITH, parser


# ---------------------------------------------------------------------------------------------------- --reproduce
# options that write a result: a re-run keeps only the one that wrote the result being checked
_PRODUCERS = ('analyse', 'load_cases', 'blind_volume', 'perception_range', 'sensor_coverage', 'sync_plan', 'clock_tree',
              'recording_budget', 'power_budget', 'gnss', 'exposure', 'isp', 'fleet', 'brackets', 'dataset',
              'drive_log', 'housings', 'suspension', 'as_built_check', 'online_calib', 'check', 'lidar_calib',
              'observability', 'calib_coach', 'harness', 'terrain', 'thermo_vib', 'critical_targets', 'materials',
              'weather', 'refine_rig', 'export', 'install_check', 'rig_health', 'ci_templates', 'experiment',
              'validate', 'carla_rig', 'ground_truth_summary', 'detection_quality', 'log_replay', 'critical_carla',
              'campaign', 'carla_live')
# what a re-run never does: save a project, write files beside the result, watch a project, run a command
_NEVER = ('report', 'lut_out', 'as_built', 'calib_out', 'save', 'watch', 'on_change', 'reproduce', 'tolerance',
          'carla_run', 'carla_python', 'detection_download', 'run_plan')
# producers whose input comes first and their output second
_IN_OUT = ('drive_log', 'as_built_check', 'experiment', 'ground_truth_summary', 'log_replay', 'online_calib')


class _CannotReproduce(Exception):
    pass


def _find(name, search, sha=None):
    """An input or project recorded by its file name: as given, or next to the result, in this folder or the
    project's. With the recorded SHA-256, the candidate whose content matches it comes first (an output folder can
    hold a file of the input's name, such as the experiment spec an --experiment run writes beside its results)."""
    from .core import provenance as PV
    cands = ([os.path.abspath(name)] if name and os.path.exists(name) else []) + \
        [os.path.join(d, os.path.basename(str(name))) for d in search]
    cands = [c for i, c in enumerate(cands) if os.path.exists(c) and c not in cands[:i]]
    if sha and len(cands) > 1:
        same = next((c for c in cands if PV.path_digest(c).get('sha256') == sha), None)
        if same is not None:
            return same
    return cands[0] if cands else None


def _is_json(text) -> bool:
    try:
        json.loads(str(text))
    except ValueError:
        return False
    return True


def _reproduction(prov, args, tmp, search):
    """(Namespace of the re-run, the file it writes the result to (None: standard output), its command) from a
    result's provenance block."""
    from .core import provenance as PV
    out = dict(prov.get('output') or {})
    cmd = prov.get('command')
    if not cmd:                                     # an export made in the app: the batch exporter makes it again
        st = (prov.get('settings') or {}).get('export') or {}
        if not st.get('format') or not out.get('name'):
            raise _CannotReproduce('the result names no batch command and no export format')
        var = prov.get('variant') or {}
        proj = (prov.get('project') or {}).get('file')
        cmd = ['vantage'] + ([proj] if proj else []) + \
            (['--variant', str(var['index'])] if var.get('index') else []) + \
            ['--export', 'out', '--formats', st['format'], '--frame', str(st.get('frame') or 'rear_axle'),
             '--units', str(st.get('units') or 'm'), '--angles', str(st.get('angles') or 'deg')]
        out.update(option='--export', in_folder=True)
        if not proj and not args.path:
            raise _CannotReproduce(f'the project was not saved when {out["name"]} was exported: give it, '
                                   f'vantage PROJECT.vantage --reproduce …')
    opt = (out.get('option') or '').lstrip('-').replace('-', '_')
    if opt in ('rig_health', 'carla_live'):
        raise _CannotReproduce('the rig health check measures live streams: it cannot be run again')
    if opt == 'campaign':
        raise _CannotReproduce('a simulation campaign drives the CARLA simulator for hours: its analysis is '
                               'recomputed from its drives with --campaign OUT --campaign-phase analyse')
    if opt == 'reproduce':
        raise _CannotReproduce('this is a reproduction report: reproduce the result it checked instead')
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ns = parser().parse_args([str(x) for x in cmd[1:]])
    except SystemExit:
        raise _CannotReproduce('the recorded command cannot be read by this version: '
                               + ' '.join(str(x) for x in cmd)) from None
    if not opt or not hasattr(ns, opt) or getattr(ns, opt) in (None, False):
        raise _CannotReproduce('the result does not say which option wrote it')
    if opt == 'critical_carla' and not ns.critical_carla_drives:
        raise _CannotReproduce('it drove the CARLA simulator: compare its drives again with --critical-carla OUT '
                               '--critical-carla-drives DRIVES')
    # the project: the one given, else the recorded one found by its name (or the sample or template)
    if prov.get('project') is None:
        pass
    elif args.path:
        ns.path, ns.sample, ns.template = args.path, False, None
    elif ns.path:
        found = _find(ns.path, search)
        if found is None:
            raise _CannotReproduce(f'the project {ns.path} is not next to the result nor in this folder: give it, '
                                   f'vantage PROJECT.vantage --reproduce …')
        ns.path = found
    # only the option that wrote the result; nothing saved, watched or run
    for d in _PRODUCERS:
        if d != opt:
            setattr(ns, d, None)
    for d in _NEVER:
        setattr(ns, d, None)
    for mods, mains in _GOES_WITH.items():          # the modifiers of the options left out go with them
        if not any(getattr(ns, m, None) for m in mains):
            for m in mods:
                setattr(ns, m, None)
    if opt == 'export':
        fmt = ((prov.get('settings') or {}).get('export') or {}).get('format') or out.get('format')
        if fmt:
            ns.formats = fmt
    # input files by their recorded names
    missing = []
    for dest, how in PV.INPUT_ARGS.items():
        v = getattr(ns, dest, None)
        if dest in ('path', 'watch') or not v:
            continue
        vals = list(v) if isinstance(v, (list, tuple)) else [v]
        idx = [0] if how == 'first' else range(1, len(vals)) if how == 'rest' else range(len(vals))
        if how == 'json':                           # JSON given on the command line is no file to find
            idx = [i for i in idx if not _is_json(vals[i])]
        opt_ = '--' + dest.replace('_', '-')
        for i in idx:
            sha = next((x.get('sha256') for x in prov.get('inputs') or []
                        if x.get('option') == opt_ and x.get('name') == os.path.basename(str(vals[i]))), None)
            p = _find(vals[i], search, sha)
            if p is None:
                missing.append(str(vals[i]))
            else:
                vals[i] = p
        setattr(ns, dest, vals if isinstance(v, (list, tuple)) else vals[0])
    if missing:
        raise _CannotReproduce('input not found next to the result nor in this folder: ' + ', '.join(missing))
    # where the re-run writes the result
    name = str(out.get('name') or '-')
    if out.get('in_folder'):
        value = os.path.join(tmp, 'out')
        target = os.path.join(value, *name.split('/'))
    else:
        value = target = os.path.join(tmp, name if name.lower().endswith('.json') else 'result.json')
    if opt in _IN_OUT:
        setattr(ns, opt, [getattr(ns, opt)[0], value])
    elif opt in ('install_check', 'calibrate_lens', 'import_calib'):
        ns.report = value
    elif opt == 'fleet_import':
        target = None                               # it writes to the standard output only
    else:
        setattr(ns, opt, value)
    return ns, target, PV.command_of(ns, parser())


def _doc_in(text, schema):
    """The JSON object with this schema printed in text (an output that goes to the standard output only)."""
    dec = json.JSONDecoder()
    for m in re.finditer(r'(?m)^\{', text):
        try:
            doc, _ = dec.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get('schema') == schema:
            return doc
    return None
