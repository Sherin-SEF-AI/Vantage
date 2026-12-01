"""Round 20, I6: the window's side of the assistant (vantage.ui.assistant_runner).

An approved Copilot plan's export step ran ex.export on the window's thread, holding the analysis lock: a study
format or a research bridge (seconds to minutes) froze the window. It now exports a snapshot in a thread."""
import json
import os
import threading

import pytest

from vantage.assistant import copilot as CP
from test_gui import app, win, pump, _wait  # noqa: F401  (fixtures)


@pytest.fixture(autouse=True)
def _quiet_machine(monkeypatch):
    """No CARLA server answers anywhere and the machine has memory to spare (as tests/test_copilot.py)."""
    from vantage.sim import server as SV
    monkeypatch.setattr(SV, 'port_open', lambda *a, **k: False)
    monkeypatch.setattr(CP, 'mem_available_gb', lambda: 30.0)


def V(key, value, source='request', reason='you asked for it'):
    return {'key': key, 'value': json.dumps(value), 'source': source, 'reason': reason}


@pytest.mark.gui
def test_a_plan_export_step_runs_off_the_window_thread(app, win, tmp_path, monkeypatch):
    from vantage import workdir
    from vantage.core import exporters as ex
    work = str(tmp_path / 'work')
    os.makedirs(work)
    monkeypatch.setattr(workdir, 'default', lambda: work)
    old = win.ctx.settings.value(workdir.KEY, '')
    workdir.put(win.ctx.settings, work)
    threads, real = [], ex.export

    def export(*a, **k):                                    # which thread exports, and slowly enough to see it
        threads.append(threading.current_thread().name)
        import time
        time.sleep(0.5)
        return real(*a, **k)
    monkeypatch.setattr(ex, 'export', export)
    ctl = win.ctx.assistant
    try:
        p = win.store.project
        plan = CP.build(p, [{'kind': 'export', 'label': 'Extrinsics', 'values': [V('formats', ['extrinsics_json'])]}],
                        'Export', '', working_dir=work)
        assert plan.ok, plan.errors
        assert ctl.approve_plan(plan) == ''
        pump(app, 0.15)
        assert ctl.runner is not None and ctl.runner.running
        assert app.processEvents() is None                  # the window answers while the export runs
        _wait(app, lambda: not ctl.runner.running, 120)
        assert threads == ['copilot-export']
        rec = CP.find(win.store.project, plan.id, plan.version)
        assert rec['status'] == 'done', rec['runs'][-1]
        folder = workdir.project_dir(win.store.project, work, 'exports', f'{plan.id}-v{plan.version}')
        doc = json.loads(open(os.path.join(folder, 'extrinsics.json'), encoding='utf-8').read())
        assert doc['cameras'] and doc['provenance']['plan']['step'] == 0
        assert any('Copilot plan' in str(e) for e in win.store.project.log[-3:])      # logged on the window's side
    finally:
        workdir.put(win.ctx.settings, old)


@pytest.mark.gui
def test_a_failed_plan_export_step_is_said(app, win, tmp_path, monkeypatch):
    from vantage import workdir
    from vantage.core import exporters as ex
    work = str(tmp_path / 'work')
    os.makedirs(work)
    monkeypatch.setattr(workdir, 'default', lambda: work)
    old = win.ctx.settings.value(workdir.KEY, '')
    workdir.put(win.ctx.settings, work)

    def export(*a, **k):
        raise ValueError('the disk is full')
    monkeypatch.setattr(ex, 'export', export)
    ctl = win.ctx.assistant
    try:
        plan = CP.build(win.store.project, [{'kind': 'export', 'label': 'Extrinsics',
                                             'values': [V('formats', ['extrinsics_json'])]}], 'Export', '',
                        working_dir=work)
        assert ctl.approve_plan(plan) == ''
        _wait(app, lambda: not ctl.runner.running, 60)
        rec = CP.find(win.store.project, plan.id, plan.version)
        step = rec['runs'][-1]['steps'][0]
        assert rec['status'] == 'failed' and step['status'] == 'failed'
        assert step['message'] == 'The export failed: the disk is full'
    finally:
        workdir.put(win.ctx.settings, old)


@pytest.mark.subprocess
def test_a_closed_terminal_shell_leaves_no_zombie(tmp_path):
    """Shell.close hung up and looked once (WNOHANG) before the shell had ended: the process stayed a zombie."""
    import sys
    from vantage.ui.terminal import Shell
    if not sys.platform.startswith('linux'):
        pytest.skip('posix_spawn shells are Linux')
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': str(tmp_path), 'TERM': 'xterm-256color'}
    sh = Shell(str(tmp_path), env, argv=['/bin/sh'])
    stubborn = Shell(str(tmp_path), env, argv=['/bin/sh', '-c', 'trap "" HUP; exec sleep 30'])
    pids = [sh.pid, stubborn.pid]
    import time
    time.sleep(0.2)
    for s in (sh, stubborn):
        s.close()
    for pid in pids:
        with pytest.raises(ChildProcessError):              # reaped: no such child any more
            os.waitpid(pid, os.WNOHANG)
