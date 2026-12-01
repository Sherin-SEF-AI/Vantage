"""Running an approved Copilot plan step by step (split out of assistant.py in round 18; re-exported there).

PlanRunner takes a plan that has its approval record and runs each step through the page's own Run (a CARLA drive,
a study, an export ...), waits for it, records what it wrote and stops at the first failure or on cancel. It is
separate from the controller because it changes with the pages and step kinds, not with the conversation.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from .. import workdir
from ..assistant import copilot as CP
from ..assistant import tools as T
from .assistant_text import PAGES

log = logging.getLogger(__name__)


# ============================================================================================ running a plan
class PlanRunner(QObject):
    """Runs an approved plan's steps one after another on the UI thread, each through its page's own Run with the
    plan's ticket (the page refuses it without the approval record), polling the page until it is done; the record's
    run and copilot_plan.json in the plan's folder say how each step went."""
    progress = pyqtSignal()
    finished = pyqtSignal(str)
    POLL_MS = 250
    SERVER_WAIT_S = 300.0

    def __init__(self, ctl, pid, version, via='app'):
        super().__init__()
        self.ctl, self.ctx = ctl, ctl.ctx
        self.id, self.version, self.via = pid, int(version), via
        self.i = -1
        self.running = False
        self.status = ''
        self._job = None
        self._phase = ''
        self._t0 = 0.0
        self._project = ctl.ctx.store.project
        self.folder = ''
        self.timer = QTimer(self)
        self.timer.setInterval(self.POLL_MS)
        self.timer.timeout.connect(self._tick)

    def rec(self):
        return CP.find(self._project, self.id, self.version)

    def start(self):
        rec = self.rec()
        self.running = True
        CP.start_run(rec, self.via)
        self.folder = CP.run_folder(self._project, rec, workdir.get(self.ctx.settings))
        self._write()
        self._next()

    def _write(self, step=None, summary=None):
        try:
            CP.write_run_file(self._project, self.rec(), self.folder, step, summary)
        except OSError as e:
            self.ctx.msg(f'The plan\'s record could not be written to its folder: {e}', 6000)

    def _step_run(self):
        return self.rec()['runs'][-1]['steps'][self.i]

    def _fail(self, why):
        st = self._step_run()
        st.update(status='failed', message=str(why)[:600])
        self._write(self.i)
        self._finish('failed')

    def _finish(self, status):
        self.timer.stop()
        self.running = False
        rec = self.rec()
        if rec is not None:
            for s in rec['runs'][-1]['steps']:
                if s['status'] in ('pending', 'running') and status != 'done':
                    s['status'] = 'not run' if s['status'] == 'pending' else status
            CP.finish_run(rec, status)
        self.status = status
        self._write()
        self.ctx.msg(f'Plan {self.id} v{self.version}: {status}', 6000)
        self.finished.emit(status)

    def cancel(self):
        if not self.running:
            return
        job = self._job or {}
        pg = job.get('page')
        try:
            if job.get('stop') is not None:
                job['stop']()
            if job.get('kind') == 'carla_live' and pg is not None:
                pg.stop('the plan was stopped')
            elif pg is not None and hasattr(pg, 'cancel'):
                pg.cancel()
        except Exception:                                   # noqa: BLE001 — stopping must not raise
            pass
        st = self._step_run()
        st.update(status='cancelled', message='stopped by you')
        self._finish('cancelled')

    def _next(self):
        rec = self.rec()
        if rec is None:
            self.running = False
            self.finished.emit('failed')
            return
        self.i += 1
        if self.i >= len(rec['steps']):
            self._finish('done')
            return
        step = rec['steps'][self.i]
        self._step_run().update(status='running')
        self.progress.emit()
        p = self.ctx.store.project
        if p is not self._project:
            self._fail('The project was replaced while the plan ran.')
            return
        # checked again now: the project, the server, the memory or the model may have changed since approval
        again = CP.revalidate(p.snapshot(), CP.Plan(rec['id'], rec['version'], rec['title'],
                                                    steps=[CP.Step.from_dict(step)]),
                              workdir.get(self.ctx.settings), self.ctl._engine())
        if not again.ok:
            self._fail('It does not validate now: ' + ' '.join(again.steps[0].errors[:3]))
            return
        self.ctl._apply_step(rec, self.i, f'Copilot · {rec["title"]} · step {self.i + 1}')
        tk = CP.ticket(rec, self.i)
        try:
            job = self._make_job(step['kind'], step['settings'], tk)
        except Exception as e:                              # noqa: BLE001 — a step that cannot start says why
            self._fail(f'{type(e).__name__}: {e}')
            return
        self._job = job
        self._phase = 'server' if job.get('port') else 'start'
        self._t0 = time.monotonic()
        if job.get('port'):
            from ..sim import server as SV
            if SV.port_open('127.0.0.1', job['port']):
                self._phase = 'start'
            else:
                sim = self.ctx.window.page('sim')
                if not sim.start_server():
                    self._fail(f'No CARLA server answers on port {job["port"]} and the CARLA page could not start '
                               'one: choose the CARLA folder on Simulate ▸ CARLA.')
                    return
        self._tick()
        if self.running and self._job is job:
            self.timer.start()

    def _tick(self):
        job = self._job
        if job is None or not self.running:
            return
        try:
            if self._phase == 'server':
                from ..sim import server as SV
                if SV.port_open('127.0.0.1', job['port']):
                    self._phase = 'start'
                elif time.monotonic() - self._t0 > self.SERVER_WAIT_S:
                    self._fail(f'The CARLA server did not answer on port {job["port"]} within '
                               f'{self.SERVER_WAIT_S:.0f} s.')
                    return
                else:
                    return
            if self._phase == 'start':
                ok, why = job['start']()
                if not ok:
                    self._fail(why or 'The page refused to run it.')
                    return
                self._phase = 'running'
                self._t0 = time.monotonic()
                return
            if self._phase == 'running':
                if not job['done']():
                    if job.get('progress') is not None:
                        f, text = job['progress']()
                        st = self._step_run()
                        msg = f'{100 * f:.0f} %' + (f' · {text}' if text else '')
                        if f is not None and st.get('message') != msg:
                            st['message'] = msg[:300]
                            self.progress.emit()
                    return
                ok, message, summary, out, files = job['result']()
                st = self._step_run()
                st.update(status='done' if ok else 'failed', message=str(message or '')[:600],
                          output=workdir.display(out, workdir.get(self.ctx.settings)) if out else '',
                          summary=self._scrub(summary))
                rec = self.rec()
                if out and os.path.isdir(out):
                    CP.stamp_outputs(self._project, rec, self.i, files, out)
                    try:
                        CP.write_run_file(self._project, rec, out, self.i, summary)
                    except OSError:
                        pass
                self._write(self.i, summary)
                self.progress.emit()
                self._job = None
                self.timer.stop()
                if not ok:
                    self._finish('failed')
                    return
                self._next()
        except Exception as e:                              # noqa: BLE001 — a failed step is said, never silent
            self._fail(f'{type(e).__name__}: {e}')

    @staticmethod
    def _scrub(summary):
        from ..core import provenance as PV
        try:
            return json.loads(json.dumps(PV.scrub(summary), default=str)) if summary is not None else None
        except (TypeError, ValueError):
            return None

    # ---------------------------------------------------------------- each kind: through its page's own Run
    def _make_job(self, kind, settings, tk) -> dict:
        w = self.ctx.window
        p = self.ctx.store.project
        if kind in CP.STUDY_KINDS:
            return self._study_job(kind, settings, tk)
        if kind == 'carla_run':
            pg = w.page('sim')

            def start():
                ok = pg.run(plan=tk)
                return ok, '' if ok else pg.g_status.text()

            def result():
                doc = pg.result or {}
                out = pg.out_dir
                ok = doc.get('status') == 'ok'
                summ = {k: doc.get(k) for k in ('status', 'performance', 'scene', 'scenario', 'faults_injected',
                                                 'notes', 'error') if k in doc}
                files = [os.path.join(out, n) for n in ('run.json', 'dataset.json')] if out else []
                return ok, pg.g_status.text(), summ, out, files
            return {'kind': kind, 'page': pg, 'port': SR_port(settings), 'start': start, 'done': lambda: not pg.busy,
                    'result': result}
        if kind in ('campaign', 'detection', 'critical_carla', 'experiment'):
            name = CP.KIND_PAGE[kind]
            pg = w.page(name)
            before = pg.result
            mod = {'campaign': 'simcampaign', 'detection': 'detection_eval', 'critical_carla': 'critical_carla',
                   'experiment': 'experiments'}[kind]

            def start():
                ok = pg.run(confirm=False, plan=tk) if kind == 'experiment' else pg.run(plan=tk)
                return ok, '' if ok else (getattr(pg, 'status_text', '') or 'The page did not start it.')

            def result():
                import importlib
                M = importlib.import_module(f'..core.{mod}', __package__)
                res = pg.result
                if res is None or res is before:
                    return False, getattr(pg, 'status_text', '') or 'It did not finish.', None, '', []
                ok = bool(getattr(res, 'complete', True))
                out = ''
                if kind == 'campaign':
                    from ..core import simcampaign as SC
                    out = SC.campaign_dir(p, SC.settings_of(p), workdir.get(self.ctx.settings))
                return ok, getattr(pg, 'status_text', ''), M.summary(res), out, []
            port = None
            if kind == 'critical_carla' and pg.runner is None:
                port = SR_port(None, p)
            if kind == 'campaign' and settings.get('server', 'running') == 'running' and pg.runner is None:
                port = SR_port((settings.get('base') or {}), p)
            return {'kind': kind, 'page': pg, 'port': port, 'start': start, 'done': lambda: not pg.busy,
                    'result': result}
        if kind == 'sample_dataset':
            pg = w.page('dataset')

            def start():
                ok = pg.generate(plan=tk)
                return ok, '' if ok else pg.g_status.text()

            def result():
                from ..core import dataset as DSET
                res = pg.result
                if res is None:
                    return False, pg.g_status.text(), None, '', []
                return True, pg.g_status.text(), DSET.summary(res), res.out_dir, [os.path.join(res.out_dir,
                                                                                            'dataset.json')]
            return {'kind': kind, 'page': pg, 'start': start, 'done': lambda: not pg.busy, 'result': result}
        if kind == 'carla_live':
            pg = w.page('sim').live
            job = {'kind': kind, 'page': pg, 'faults': list(settings.get('faults') or []), 'streaming_at': None,
                   'sent': [], 'replies': []}

            def start():
                pg.set_cameras(settings.get('cameras') or [])
                pg.scale.set_value(100.0 * float(settings.get('scale', CP.LIVE_SCALE)))
                ok = pg.start(plan=tk)
                return ok, '' if ok else (pg.status_line.text.text() or 'The live rig did not start.')

            def done():
                if pg.state == 'failed' or (pg.state == 'off' and job['streaming_at'] is None and
                                            time.monotonic() - self._t0 > 2.0):
                    return True
                if pg.state == 'streaming' and job['streaming_at'] is None:
                    job['streaming_at'] = time.monotonic()
                if job['streaming_at'] is None:
                    return False
                t = time.monotonic() - job['streaming_at']
                for f in job['faults']:
                    if f not in job['sent'] and t >= float(f['at_s']):
                        job['sent'].append(f)
                        pg.inject(dict(f['fault']))
                dur = float(settings.get('duration_s') or 0.0)
                if dur and t >= dur:
                    if pg.running:
                        pg.stop('the plan\'s duration is over')
                    return not pg.running
                return len(job['sent']) == len(job['faults']) and not dur

            def result():
                ok = job['streaming_at'] is not None and pg.state != 'failed'
                summ = pg.summary() if hasattr(pg, 'summary') else None
                msg = (f'streamed {", ".join(settings.get("cameras") or [])}; {len(job["sent"])} fault'
                       + ('s' if len(job['sent']) != 1 else '') + ' injected on time'
                       + ('' if settings.get('duration_s') else '; still streaming (stop it on Simulate ▸ CARLA)'))
                return ok, msg if ok else (pg.message or 'the live rig did not start'), summ, pg.folder, []
            job.update(start=start, done=done, result=result)
            return job
        if kind == 'study':
            ok, why = CP.gate(p, tk, 'study', settings)
            if not ok:
                raise RuntimeError(why)
            box = {}
            tc = self.ctl._context()
            args = {k: v for k, v in settings.items() if v not in (None, '')}

            def work():
                try:
                    box['out'] = T.run_study(tc, **args)
                except Exception as e:                      # noqa: BLE001
                    box['out'] = {'error': f'{type(e).__name__}: {e}'}

            def start():
                threading.Thread(target=work, daemon=True, name='copilot-study').start()
                return True, ''

            def result():
                out = box.get('out') or {}
                return 'error' not in out, out.get('error', f'{settings["study"]} computed'), out, '', []
            return {'kind': kind, 'start': start, 'done': lambda: 'out' in box, 'result': result}
        if kind == 'export':
            ok, why = CP.gate(p, tk, 'export', settings)
            if not ok:
                raise RuntimeError(why)
            from ..core import exporters as ex
            base = workdir.get(self.ctx.settings)
            out = os.path.join(base, settings['folder']) if settings.get('folder') else \
                workdir.project_dir(p, base, 'exports', f'{self.id}-v{self.version}')
            box = {}

            def start():
                # on a snapshot with a shared engine, in a thread: a study format or a research bridge takes seconds
                # to minutes, which held the window (and the analysis lock) still while it ran
                an = self.ctx.analysis
                snap, res = p.snapshot(), an.result
                opts = ex.ExportOptions(out_dir=out, frame=settings['frame'], units=settings['units'],
                                        angles=settings['angles'], issues=list(an.issues), engine=an.engine.share())

                def work():
                    try:
                        box['paths'] = ex.export(settings['formats'], snap, res, opts)
                    except Exception as e:                  # noqa: BLE001 (shown)
                        box['error'] = f'The export failed: {e}'
                        box['paths'] = []
                threading.Thread(target=work, daemon=True, name='copilot-export').start()
                return True, ''

            def result():
                if box.get('error'):
                    return False, box['error'], {}, '', []
                paths = box.get('paths') or []
                p.add_log('export', f'{len(paths)} files to {out} (Copilot plan {self.id})')
                return bool(paths), f'{len(paths)} files written', {'files': [os.path.basename(x) for x in paths]}, \
                    out, [x for x in paths if x.endswith('.json')]
            return {'kind': kind, 'start': start, 'done': lambda: 'paths' in box, 'result': result}
        raise KeyError(kind)


    # ---------------------------------------------------------------- round 14's studies: headless, then on the page
    def _study_job(self, kind, settings, tk) -> dict:
        """A study step: the gate first, then the module in a background thread on a snapshot of the project (with
        the step's settings, which _next has just put on the page), its export in the plan's folder; when it is
        done the result goes to the page (which shows it) and so to the read tools."""
        p = self.ctx.store.project
        ok, why = CP.gate(p, tk, kind, settings)
        if not ok:
            raise RuntimeError(why)
        name = CP.KIND_PAGE[kind]
        w = self.ctx.window
        pg = w.page(name) if w is not None and name else None
        if pg is not None and (getattr(pg, 'busy', False) or getattr(pg, 'drive_busy', False)):
            raise RuntimeError(f'{PAGES.get(name, name)} is busy with a run of its own: wait for it or stop it, then '
                               'run the plan again from its record.')
        snap = p.snapshot()
        out = os.path.join(self.folder, f'step-{self.i + 1}-{kind}')
        stop = threading.Event()
        box = {'progress': (0.0, '')}
        eng = self.ctl._engine()
        hooks = dict(getattr(self.ctl, 'hooks', None) or {})

        def progress(f, text=''):
            box['progress'] = (float(f), str(text or ''))

        def work():
            try:
                box['run'] = CP.run_study_kind(snap, kind, settings, out, eng, tk, progress, stop.is_set, hooks)
            except Exception as e:                      # noqa: BLE001 — a failed study is said, never silent
                box['run'] = CP.StudyRun(1, f'{type(e).__name__}: {e}')

        def start():
            threading.Thread(target=work, daemon=True, name=f'copilot-{kind}').start()
            return True, ''

        def result():
            r = box['run']
            if r.ok:
                self._deliver(kind, r)
            msg = r.message + ('' if r.rc in (0, 1) else f' (exit {r.rc}: {CP.STUDY_EXIT.get(r.rc, "")})')
            files = [f for f in r.files if str(f).endswith('.json')]
            return r.ok, msg, r.summary, r.out_dir if r.out_dir and os.path.isdir(r.out_dir) else '', files
        port = None
        if (kind == 'rig_perception' and settings.get('source') == 'carla') or \
                (kind == 'foundation_range' and settings.get('source') == 'sweep') or kind == 'perf_model_campaign':
            if not hooks.get('runner') and not hooks.get('evaluator'):
                port = SR_port(None, p)
        return {'kind': kind, 'page': None, 'stop': stop.set, 'port': port, 'start': start,
                'done': lambda: 'run' in box, 'result': result, 'progress': lambda: box['progress']}

    # a study kind's page and how its own "done" path takes a result (the page shows it, the read tools read it)
    def _deliver(self, kind, r):
        w = self.ctx.window
        p = self.ctx.store.project
        if kind == 'fleet_twin' and r.fleet_slot is not None:
            slot = copy.deepcopy(r.fleet_slot)

            def fn(pj):
                pj.analysis.fleet_twin = copy.deepcopy(slot)
            self.ctx.store.edit('analysis', fn, f'Copilot · plan {self.id} · drives read by the fleet twin\'s watch')
        if w is None or r.result is None:
            return
        name = CP.KIND_PAGE[kind]
        try:
            pg = w.page(name)
        except Exception:                                   # noqa: BLE001 — no page: the record keeps the summary
            return
        res = r.result
        from .pagebase import PageBase
        if isinstance(pg, PageBase) and kind in BASE_KINDS:
            # a page built on the base takes a result made elsewhere in one way: held with the key of the design as it
            # is now, described and drawn as if its Run had made it (no out-of-date badge). The plan ran on a snapshot
            # of this very project, with the settings the plan has just put here
            if not pg.take_result(res):
                log.warning('plan %s: the %s page did not take the result of %s', self.id, name, kind)
            return
        try:
            if kind == 'perf_model_train':
                pg._thread_done(pg._gen, ('perf_model', (p, res)))
            elif kind == 'perf_model_campaign':
                pg._thread_done(pg._gen, ('perf_model_campaign', res))
            elif kind == 'redrive':
                pg._thread_done(pg._gen, ('redrive', res))
        except Exception:                                   # noqa: BLE001 — the page's own path changed: show it
            attr = {'redrive': 'rd_result', 'design': 'res', 'perf_model_campaign': 'campaign_result'}.get(kind,
                                                                                                       'result')
            setattr(pg, attr, res)
            for m in ('refresh', '_rd_show', '_fill_state'):
                if hasattr(pg, m):
                    try:
                        getattr(pg, m)()
                    except Exception:                       # noqa: BLE001 — the result is set; a page that cannot
                        import logging                      # redraw now shows it when it is next opened
                        logging.getLogger(__name__).debug('%s.%s failed after a plan step', type(pg).__name__, m,
                                                          exc_info=True)
                    break


# the plan kinds whose page is built on ui.pagebase.PageBase and whose result is that page's `result`: delivered with
# PageBase.take_result (perf_model_campaign is the perf-model page's second result, redrive the log-replay page's)
BASE_KINDS = frozenset({'rig_perception', 'foundation_range', 'robust_perception', 'risk_coverage', 'design',
                        'perf_model_train', 'fleet_twin'})


def SR_port(settings=None, project=None) -> int:
    """The CARLA port a step uses: its own settings' (a CARLA drive), else the CARLA page's."""
    from ..core import simrig as SR
    base = SR.settings_of(project).to_dict() if project is not None else {}
    return int(SR.SimSettings.from_dict(dict(base, **(settings or {}))).port)
