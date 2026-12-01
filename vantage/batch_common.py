"""What every runner of batch mode uses (split out of batch.py in round 18; batch.py re-exports all of it).

Writing a document with its provenance block, stamping the files an option wrote, rounding, reading the project and
picking the variant, the one-line progress display. It sits below every other batch_* module so that each of them can
import it without a cycle; nothing here knows any option.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np


def _out(doc, dest):
    doc = _with_provenance(doc, dest)
    text = json.dumps(doc, indent=1, ensure_ascii=False, default=_jsonable)
    if not dest or dest == '-':
        print(text)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
        with open(dest, 'w', encoding='utf-8') as fh:
            fh.write(text + '\n')
        print(f'wrote {dest}', file=sys.stderr)


def _with_provenance(doc, dest):
    """doc with its provenance block (core.provenance) as the last key while a batch run records one."""
    from .core import provenance as PV
    b = PV.current_batch()
    if not isinstance(doc, dict) or b is None:
        return doc
    return PV.stamp(doc, b.get('project'), output=PV.batch_output(doc, dest))


def _stamped(paths, option, folder):
    """The files a folder output wrote, each JSON object among them stamped with its provenance; returns paths."""
    from .core import provenance as PV
    b = PV.current_batch()
    if b is None or not folder:
        return paths
    base = os.path.abspath(folder)
    for p in paths:
        if str(p).lower().endswith('.json') and os.path.isfile(p):
            rel = os.path.relpath(os.path.abspath(p), base).replace(os.sep, '/')
            PV.stamp_path(p, b.get('project'), output={'option': option, 'name': rel, 'in_folder': True})
    return paths


def _stamp_file(path, option):
    """A JSON file written by a batch option (not through _out) stamped with its provenance."""
    from .core import provenance as PV
    b = PV.current_batch()
    if b is not None and path and os.path.isfile(path):
        PV.stamp_path(path, b.get('project'), output={'option': option, 'name': os.path.basename(path),
                                                      'in_folder': False})


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'{type(o).__name__} is not JSON serialisable')


def _r(v, dp=3):
    return round(float(v), dp)


def load_project(args):
    """The project a batch run works on. A file that cannot be read, or a template that does not exist, ends the run
    with a SystemExit that says so (exit 1, as a wrong --variant), never a traceback."""
    import zipfile
    from .core import samples
    from .core.project import Project
    if args.sample:
        return samples.tigor_sample_project()
    if args.template:
        try:
            return samples.template_project(args.template)
        except (KeyError, ValueError) as e:
            from .core import vehicles as VH
            names = sorted(VH.ALIASES) + ['tigor'] + sorted(VH.by_id())
            raise SystemExit(f'No template {args.template!r} ({e}). Templates: {", ".join(names)}; or ref:<rig> for '
                             'a published AV rig.') from None
    if args.path and (args.path.lower().endswith('.vantage') or os.path.isdir(args.path)):
        try:
            return Project.load(args.path)          # a .vantage file or a project folder (core.project_dir)
        except FileNotFoundError:
            raise SystemExit(f'Cannot open {args.path}: no such file.') from None
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
            why = 'not a Vantage project (not a zip file)' if isinstance(e, zipfile.BadZipFile) else \
                (getattr(e, 'strerror', None) or str(e))
            raise SystemExit(f'Cannot open {args.path}: {why}') from None
    if args.path:
        raise SystemExit('Batch mode needs a .vantage project or a project folder (import vehicle models in the app).')
    raise SystemExit('Give a .vantage project, --sample or --template.')


def pick_variant(project, name):
    if not name:
        return
    for i, v in enumerate(project.variants):
        if v.name == name or v.uid == name or str(i + 1) == name:
            project.active_uid = v.uid
            return
    raise SystemExit(f'No variant {name!r}. Variants: ' + ', '.join(v.name for v in project.variants))


def _pick_variant(project, name, what):
    """A variant by name, uid or 1-based index (SystemExit naming the variants when there is none)."""
    v = next((v for i, v in enumerate(project.variants) if name in (v.name, v.uid, str(i + 1))), None)
    if v is None:
        raise SystemExit(f'{what}: no variant {name!r}. Variants: ' + ', '.join(x.name for x in project.variants))
    return v


def _progress_line(label):
    last = [-1.0]

    def progress(f, t=''):
        if f - last[0] >= 0.005 or f >= 1.0:
            last[0] = f
            print(f'\r  {label} {f * 100:5.1f} % {str(t)[:50]:<50}', end='', file=sys.stderr)
    return progress
