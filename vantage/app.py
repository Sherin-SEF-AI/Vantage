"""Vantage entry point."""
from __future__ import annotations

import argparse
import os
import sys


APP_ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resources', 'icons', 'vantage.png')


def make_app(theme=None, scale=None):
    """The QApplication with Vantage's fonts, theme and icon; returns (app, settings)."""
    from PyQt6.QtCore import QEvent, Qt, QSettings, pyqtSignal
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QApplication
    from .ui.viewport3d import configure_default_format

    class _App(QApplication):
        """Keeps macOS's open-document events: a .vantage double-clicked in Finder (or dropped on the Dock icon)
        arrives as a QFileOpenEvent, not in argv."""
        file_opened = pyqtSignal(str)

        def __init__(self, argv):
            super().__init__(argv)
            self.pending = []

        def event(self, e):
            if e.type() == QEvent.Type.FileOpen and e.file():
                self.pending.append(e.file())
                self.file_opened.emit(e.file())
                return True
            return super().event(e)

    configure_default_format()
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = _App(sys.argv[:1])
    app.setApplicationName('Vantage')
    app.setOrganizationName('Vantage')
    app.setApplicationDisplayName('Vantage')
    app.setDesktopFileName('vantage')              # Wayland matches windows to vantage.desktop by this id
    from .ui.theme import THEME, load_fonts
    from .ui import icons
    load_fonts()
    settings = QSettings('Vantage', 'Vantage')
    THEME.apply(app, theme or settings.value('ui/theme', 'dark'), scale or float(settings.value('ui/scale', 1.0)))
    app.setWindowIcon(QIcon(APP_ICON) if os.path.exists(APP_ICON) else icons.icon('app', 16, THEME.tok['ink']))
    return app, settings


def main(argv=None):
    from . import __version__
    if '--mcp' in (sys.argv[1:] if argv is None else argv):     # the MCP server: stdout is the protocol's alone
        from .mcp.server import main as mcp_main
        return mcp_main(sys.argv[1:] if argv is None else argv)
    _argv = list(sys.argv[1:] if argv is None else argv)
    if '--lab-server' in _argv:                     # the team's lab server (vantage.lab)
        from .lab.server import main as lab_main
        return lab_main(_argv)
    if '--coach-server' in _argv:                    # the calibration coach for a phone beside the car (vantage.coach)
        from .coach.server import main as coach_main
        return coach_main([a for a in _argv if a != '--coach-server'])
    if '--edge' in _argv:                           # the in-car watchdog (vantage.edge): no Qt, no OpenGL
        from .edge.daemon import main as edge_main
        return edge_main([a for a in _argv if a != '--edge'])
    if _argv[:1] in (['diff'], ['merge-file'], ['convert']) or _argv[:1] == ['--merge-file']:
        from .core.project_dir import main as pd_main   # project folders: vantage diff A B, the git merge driver
        if _argv[0] == '--merge-file':
            _argv[0] = 'merge-file'
        return pd_main(_argv)
    for s in (sys.stdout, sys.stderr):              # batch output on a Windows console: never crash on → or ▸
        try:
            s.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog='vantage', description='Vantage · sensor rig planner for autonomous-driving data collection')
    ap.add_argument('--version', action='version', version=f'vantage {__version__}')
    ap.add_argument('--self-test', action='store_true',
                    help='check this installation (analysis, OpenCV, fonts, OpenGL, main window) without a window')
    ap.add_argument('path', nargs='?', help='a .vantage project, or a vehicle model to import')
    ap.add_argument('--sample', action='store_true', help='open the Tata Tigor EV sample project')
    ap.add_argument('--template', help='start from a template: tigor, or a vehicle-library id (lincoln_mkz_2017, '
                    'renault_zoe_ph1, ...; the old sedan, hatchback, suv, van, truck name library vehicles)')
    ap.add_argument('--theme', choices=['dark', 'light', 'system'])
    ap.add_argument('--scale', type=float, help='UI scale, e.g. 1.15')
    ap.add_argument('--software-3d', action='store_true', help='draw the 3D view with QPainter instead of OpenGL')
    ap.add_argument('--no-start', action='store_true', help='skip the start window')
    ap.add_argument('--install-guide', action='store_true',
                    help='open straight on Calibrate ▸ Install guide, full screen (with a project path, or the sample)')
    ap.add_argument('--install-desktop', action='store_true',
                    help='Linux: add Vantage to the app menu with its icon (dock, app grid) and the .vantage file type '
                         'for this user, for a checkout or pip install (the bundle\'s install.sh does this itself)')
    ap.add_argument('--desktop-shortcut', action='store_true',
                    help='Linux: --install-desktop, plus a Vantage launcher on the desktop')
    ap.add_argument('--uninstall-desktop', action='store_true',
                    help='Linux: remove what --install-desktop and --desktop-shortcut added')
    from . import batch
    batch.add_arguments(ap)
    args = ap.parse_args(argv)
    if args.self_test:
        from . import selftest
        return selftest.run()
    if args.install_desktop or args.desktop_shortcut or args.uninstall_desktop:
        from . import desktop
        try:
            done = (desktop.uninstall() if args.uninstall_desktop else
                    desktop.shortcut() if args.desktop_shortcut else desktop.install())
        except (OSError, FileExistsError) as e:
            print(f'vantage: {e}', file=sys.stderr)
            return 1
        print('\n'.join(done) if done else 'nothing to remove')
        return 0
    if batch.wanted(args):
        return batch.run(args)

    if args.software_3d:
        os.environ['VANTAGE_SOFTWARE_3D'] = '1'
    app, settings = make_app(args.theme, args.scale)
    if settings.value('render/software', False, type=bool):
        os.environ['VANTAGE_SOFTWARE_3D'] = '1'     # Preferences ▸ Renderer (applies on restart: this is the restart)
    app.processEvents()                             # macOS delivers the launch's open-document event here
    if not args.path and app.pending:
        args.path = app.pending.pop()
    from .ui.viewport3d import gl_available

    from .core import samples
    from .core.project import Project
    from .ui.mainwindow import MainWindow, install_excepthook, new_project_prefs
    soft = not gl_available()

    project = None
    model_path = None
    if args.sample:
        project = samples.tigor_sample_project()
    elif args.template:
        project = new_project_prefs(samples.template_project(args.template), settings)
    elif args.path:
        if args.path.lower().endswith('.vantage') or os.path.isdir(args.path):
            # a project file (or a project folder, name.vantage.d) that cannot be read: say why in a message and
            # start on a blank project, as the start window does, instead of ending with a traceback
            try:
                project = Project.load(args.path)
            except Exception as e:                  # noqa: BLE001 — shown to the user
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.critical(None, 'Could not open project', f'{os.path.basename(args.path)}: {e}')
                project = samples.blank_project()
        else:
            project = samples.blank_project()
            model_path = args.path
    elif not args.no_start and not args.install_guide:
        from .ui.dialogs.start import StartWindow
        sw = StartWindow(settings)
        if not sw.exec() or not sw.choice:
            return 0
        kind, val = sw.choice
        if kind == 'open':
            try:
                project = Project.load(val)
            except Exception as e:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.critical(None, 'Could not open project', str(e))
                project = samples.blank_project()
        elif kind == 'template':
            project = new_project_prefs(samples.template_project(val), settings)
        elif kind == 'model':
            project = new_project_prefs(samples.blank_project(), settings)
            model_path = val
        else:
            project = new_project_prefs(samples.blank_project(), settings)
    if project is None:
        project = samples.tigor_sample_project()
    w = MainWindow(project, soft_3d=soft)
    install_excepthook(w)                           # an error a slot did not catch: logged and said, the window goes on
    st = settings.value('window/state')
    w.show()
    if not args.install_guide:
        w.offer_tour()                              # the first start's tour, once (ui/tour.py; Help ▸ Show the tour)
    app.pending.clear()
    app.file_opened.connect(lambda p: w.open_project(p) if p.lower().endswith('.vantage')
                            else w.import_vehicle(path=p))
    if model_path:
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(100, lambda: w.import_vehicle(path=model_path))
    if project.path:
        w.add_recent(project.path)
    if args.install_guide:
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, lambda: (w.set_page('guide'), w.showMaximized()))
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
