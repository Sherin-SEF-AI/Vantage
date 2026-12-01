"""The studies, in one table (round 18).

Each study is a core module with the same few functions under slightly different names: where its settings live
(project.analysis.<slot>), run, summary, to_doc, issues, and for some a cache key. The pages, the assistant, the
Copilot and the MCP server each kept their own table of them. This module describes every study once, WITHOUT changing
the modules: a Study is a thin description whose functions are looked up in the study's module the first time they are
asked for (so importing this module imports no study), and None where the module has no such function.

    get('sotif').run(project, engine)            the module's own run, with its own signature
    get('blind_volume') is get('volume')         the other tables' names are aliases
    get('perf_model_train').settings(project)    the settings object, however the module spells it
    table()                                      rows for the tables in assistant/, mcp/ and ui/ to be built from
    problems()                                   which study lacks which piece (a self-check, see the tests)

Ids: a study with a page has the page's id (ui.mainwindow.PAGE_CLASSES: 'coverage', 'splat', 'designer' …). The names
the other tables use (the Copilot's plan kinds, run_study's studies, the get_<name> tools and vantage://study/<name>)
are its aliases. A call keeps the module's own signature; Study.call() drops the keywords a function does not take,
which is enough to run most studies the same way: study.call('run', project, engine, settings=st, cancel=fn).
"""
from __future__ import annotations

import importlib
import inspect
import threading

PIECES = ('settings_of', 'run', 'summary', 'to_doc', 'issues', 'cache_key')      # what problems() looks for
EXTRAS = ('cached', 'clear_cache', 'export')                                     # looked up too, never a problem
# the names a piece goes by in the modules (first found wins); a study's own table entry overrides them
NAMES = {'settings_of': ('settings_of', 'settings_for'), 'run': ('run',), 'summary': ('summary',),
         'to_doc': ('to_doc',), 'issues': ('issues',), 'cache_key': ('cache_key', 'inputs_key'),
         'cached': ('cached', 'cached_run'), 'clear_cache': ('clear_cache',), 'export': ('export',)}
# what a run can need besides the project. 'engine' and 'analysis' are read off run()'s parameters (engine, res);
# the others are stated in the table.
NEEDS = ('engine', 'analysis', 'recording', 'carla', 'torch', 'detector')
_lock = threading.RLock()
_builtin_all = all


class Study:
    """One study: its id, label, core module and where its pieces are. The pieces (settings_of, run, summary, to_doc,
    issues, cache_key, and cached, clear_cache, export) are the module's own functions, or None."""

    def __init__(self, id, label, module, page=None, slot=None, settings_class=None, aliases=(), needs=(), tool=None,
                 names=None):
        self.id = id
        self.label = label
        self.core = module                                   # 'sotif'
        self.module = f'vantage.core.{module}'               # 'vantage.core.sotif'
        self.page = page                                     # the page id, None when it has no page
        self.slot = slot                                     # project.analysis.<slot> holds its settings (a dict)
        self.settings_class = settings_class                 # the settings class's name in the module
        self.aliases = tuple(aliases)
        self.tool = tool                                     # the assistant / MCP tool that reads its result
        self._needs = tuple(needs)
        self._names = dict(names or {})                      # piece -> the function's name here (None: it has none)
        self._found: dict = {}

    def __repr__(self):
        return f'<Study {self.id}: {self.module}>'

    # ------------------------------------------------------------ the module's pieces
    @property
    def mod(self):
        """The study's module (imported on first use)."""
        return importlib.import_module(self.module)

    def name_of(self, piece) -> str | None:
        """The name of the module's function for a piece ('run' -> 'analyse_volume'), None when it has none."""
        self.piece(piece)
        return self._found[piece][0]

    def piece(self, piece):
        """The module's function for a piece (PIECES and EXTRAS), or None."""
        with _lock:
            hit = self._found.get(piece)
            if hit is None:
                if piece not in NAMES:
                    raise KeyError(f'no piece {piece!r} (a study has: {", ".join(PIECES + EXTRAS)})')
                mod = self.mod
                names = (self._names[piece],) if piece in self._names else NAMES[piece]
                name = next((n for n in names if n and callable(getattr(mod, n, None))), None)
                fn = getattr(mod, name) if name else None
                if fn is None and piece == 'settings_of':
                    fn = self._settings_adapter(mod)
                    name = None
                hit = self._found[piece] = (name, fn)
            return hit[1]

    def _settings_adapter(self, mod):
        """For a module without settings_of(): its settings class read from the project's slot, as the pages do."""
        cls = getattr(mod, self.settings_class, None) if self.settings_class else None
        if cls is None or not self.slot or not hasattr(cls, 'from_dict'):
            return None
        slot = self.slot

        def settings_of(project):
            return cls.from_dict(getattr(getattr(project, 'analysis', None), slot, None) or {})
        settings_of.__doc__ = f'{cls.__name__}.from_dict(project.analysis.{slot}) (core.studies; the module has none).'
        return settings_of

    settings_of = property(lambda self: self.piece('settings_of'))
    run = property(lambda self: self.piece('run'))
    summary = property(lambda self: self.piece('summary'))
    to_doc = property(lambda self: self.piece('to_doc'))
    issues = property(lambda self: self.piece('issues'))
    cache_key = property(lambda self: self.piece('cache_key'))
    cached = property(lambda self: self.piece('cached'))
    clear_cache = property(lambda self: self.piece('clear_cache'))
    export = property(lambda self: self.piece('export'))

    # ------------------------------------------------------------ helpers over them
    def settings(self, project):
        """The study's settings object for a project, None when the module has no way to read them."""
        fn = self.settings_of
        return fn(project) if fn is not None else None

    def accepts(self, piece) -> tuple:
        """The parameter names of a piece's function (() when it has none)."""
        fn = self.piece(piece)
        return tuple(inspect.signature(fn).parameters) if fn is not None else ()

    def call(self, piece, *args, **kw):
        """The piece's function with args and the keywords it takes (the others are dropped: one study's run takes
        `cancel`, another does not). Raises LookupError when the study has no such piece."""
        fn = self.piece(piece)
        if fn is None:
            raise LookupError(f'{self.id}: {self.module} has no {piece}')
        par = inspect.signature(fn).parameters
        if not any(p.kind is p.VAR_KEYWORD for p in par.values()):
            kw = {k: v for k, v in kw.items() if k in par}
        return fn(*args, **kw)

    @property
    def needs(self) -> tuple:
        """What a run needs besides the project, in NEEDS' order: 'engine' and 'analysis' (the coverage result) when
        run() takes them, and what the table states ('recording', 'carla', 'torch', 'detector')."""
        par = self.accepts('run')
        got = set(self._needs) | ({'engine'} if 'engine' in par else set()) | ({'analysis'} if 'res' in par else set())
        return tuple(n for n in NEEDS if n in got)

    def missing(self) -> tuple:
        """The pieces (of PIECES) the module does not have."""
        return tuple(p for p in PIECES if self.piece(p) is None)

    def row(self) -> dict:
        """The study as a plain row (see table())."""
        return {'id': self.id, 'label': self.label, 'core': self.core, 'module': self.module, 'page': self.page,
                'slot': self.slot, 'settings_class': self.settings_class, 'aliases': list(self.aliases),
                'tool': self.tool, 'needs': list(self.needs),
                'has': {p: None if self.piece(p) is None else self.name_of(p) or '(adapter)'
                        for p in PIECES + EXTRAS}}


def _s(id, label, module=None, **kw) -> Study:
    kw.setdefault('page', id)
    return Study(id, label, module or id, **kw)


# id (the page's id where there is one), label (the page's name), core module, then: slot (project.analysis), the
# settings class (only needed where the module has no settings_of), the other tables' names, what a run needs from
# outside, the tool that reads the result, and the functions that go by another name.
_TABLE = (
    # ---- analysis
    _s('tolerance', 'Tolerance study', settings_class='TolSettings', aliases=('mounting_tolerance',),
       names={'run': 'run_monte_carlo'}),
    _s('optimiser', 'Optimiser', settings_class='OptSettings'),
    _s('volume', 'Blind volume', slot='volume', settings_class='VolumeSettings', aliases=('blind_volume',),
       names={'run': 'analyse_volume'}),
    _s('perception', 'Perception range', slot='perception', settings_class='PerceptionSettings',
       aliases=('perception_range',), names={'run': 'analyse'}),
    _s('coverage', 'Lidar and radar coverage', 'sensor_coverage', slot='sensor_coverage',
       settings_class='CoverageSettings', aliases=('sensor_coverage',)),
    _s('timing', 'Sync and timing', slot='timing', settings_class='TimingSettings', aliases=('sync_plan',),
       tool='get_sync_plan', names={'run': 'plan'}),
    _s('recording', 'Recording budget', slot='recording', settings_class='RecordingSettings',
       aliases=('recording_budget',), tool='get_recording_budget', names={'run': 'budget'}),
    _s('power', 'Power budget', slot='power', settings_class='PowerSettings', aliases=('power_budget',),
       tool='get_power_budget'),
    _s('gnss', 'GNSS and IMU', slot='gnss', settings_class='GnssSettings', aliases=('gnss_imu',),
       tool='get_gnss_imu'),
    _s('exposure', 'Sun glare and dirt', slot='exposure', settings_class='ExposureSettings',
       aliases=('sun_and_dirt',), tool='get_sun_and_dirt'),
    _s('fleet', 'Fleet', settings_class='FleetSettings', tool='get_fleet'),
    _s('brackets', 'Mount brackets', slot='brackets', settings_class='BracketSettings', tool='get_brackets'),
    _s('dataset', 'Sample dataset', slot='dataset', settings_class='DatasetSettings', aliases=('sample_dataset',),
       tool='get_sample_dataset'),
    _s('drivelog', 'Drive-log check', slot='drivelog', settings_class='DriveLogSettings',
       aliases=('drive_log_check',), needs=('recording',), tool='get_drive_log_check'),
    _s('requirements', 'Requirements scorecard', slot='requirements', settings_class='RequirementsSettings',
       tool='get_requirements'),
    _s('lidar_calib', 'Lidar–camera calibration', slot='lidar_calib', settings_class='LidarCalibSettings'),
    _s('asbuilt', 'As-built check', slot='asbuilt', settings_class='AsBuiltSettings', aliases=('asbuilt_check',),
       needs=('recording',), tool='get_asbuilt_check'),
    _s('online_calib', 'Online self-calibration', slot='online_calib', settings_class='OnlineCalibSettings',
       needs=('recording',), tool='get_online_calib'),
    _s('critical', 'Critical targets', slot='critical', settings_class='CriticalSettings',
       aliases=('critical_targets',), tool='get_critical_targets'),
    _s('materials', 'Materials, glass and wipers', slot='materials', settings_class='MaterialSettings',
       tool='get_materials'),
    _s('automation', 'Automation', slot='automation', settings_class='AutomationSettings', tool='get_automation'),
    _s('terrain', 'Road and body motion', slot='terrain', settings_class='TerrainSettings',
       aliases=('road_and_body_motion',), tool='get_road_and_body_motion'),
    _s('thermo_vib', 'Thermal and vibration drift', slot='thermo_vib', settings_class='ThermoVibSettings',
       aliases=('thermal_and_vibration',), tool='get_thermal_and_vibration'),
    _s('harness', 'Cable harness', slot='harness', settings_class='HarnessSettings', aliases=('cable_harness',),
       tool='get_cable_harness'),
    _s('observability', 'Calibration observability', slot='observability', settings_class='ObservabilitySettings',
       aliases=('calibration_observability',), tool='get_calibration_observability'),
    _s('clock_tree', 'Clock tree and time sync', slot='clock_tree', settings_class='ClockTreeSettings',
       tool='get_clock_tree'),
    _s('isp', 'Exposure metering and HDR seams', 'isp_photometrics', slot='isp', settings_class='IspSettings'),
    _s('experiments', 'Experiments', slot='experiments', settings_class='ExperimentSettings',
       aliases=('experiment',), tool='get_experiment'),
    # ---- simulation and recordings
    _s('sim', 'CARLA simulator', 'simrig', slot='sim', settings_class='SimSettings', aliases=('sim_rig', 'carla_run'),
       tool='get_sim_rig'),                 # run() builds the rig description; the drive itself is the bridge's
    _s('detection', 'Detection quality', 'detection_eval', slot='detection', settings_class='DetectionSettings',
       aliases=('detection_quality',), needs=('recording', 'detector'), tool='get_detection_quality'),
    _s('campaign', 'Simulation campaigns', 'simcampaign', slot='campaign', settings_class='CampaignSettings',
       needs=('carla',), tool='get_campaign'),
    _s('critical_carla', 'Critical targets in CARLA', slot='critical_carla', settings_class='CriticalCarlaSettings',
       needs=('carla',), tool='get_critical_carla'),
    _s('splat', 'Log replay', 'splat_reproject', slot='splat', settings_class='SplatSettings',
       aliases=('log_replay',), needs=('recording', 'torch'), tool='get_log_replay'),
    _s('rig_perception', 'Rig perception', slot='rig_perception', settings_class='RigPerceptionSettings',
       needs=('recording', 'detector'), tool='get_rig_perception'),
    _s('foundation', 'Foundation models', 'foundation_range', slot='foundation', settings_class='FoundationSettings',
       aliases=('foundation_range',), needs=('recording', 'torch'), tool='get_foundation_range'),
    _s('robust_perception', 'Robust perception', slot='robust_perception', settings_class='RobustSettings',
       needs=('recording', 'detector'), tool='get_robust_perception'),
    _s('risk_coverage', 'Risk-weighted coverage', slot='risk_coverage', settings_class='RiskSettings',
       tool='get_risk_coverage'),
    _s('perf_model', 'Learned detection model', slot='perf_model', settings_class='PerfModelSettings',
       aliases=('perf_model_train', 'perf_model_campaign'), tool='get_perf_model'),
    _s('designer', 'Design agent', 'rig_designer', slot='designer', settings_class='DesignerSettings',
       aliases=('design', 'rig_designer')),
    _s('fleet_twin', 'Fleet twin', slot='fleet_twin', settings_class='FleetTwinSettings', tool='get_fleet_twin'),
    # ---- round 17's pages
    _s('thermal', 'Thermal cameras at night', 'thermal_ir', slot='thermal', settings_class='ThermalSettings',
       aliases=('thermal_night', 'thermal_ir'), tool='get_thermal_night'),
    _s('event_camera', 'Event cameras', slot='event_camera', settings_class='EventSettings',
       aliases=('event_cameras',), tool='get_event_cameras'),
    _s('fmcw', 'FMCW lidar', 'fmcw_lidar', slot='fmcw', settings_class='FmcwSettings', aliases=('fmcw_lidar',),
       tool='get_fmcw_lidar'),
    _s('imaging_radar', 'Imaging radar', slot='imaging_radar', settings_class='ImagingRadarSettings',
       tool='get_imaging_radar'),
    _s('sotif', 'SOTIF matrix', slot='sotif', settings_class='SotifSettings', tool='get_sotif'),
    _s('cleaning', 'Cleaning and de-icing', slot='cleaning', settings_class='CleaningSettings', tool='get_cleaning'),
    _s('framing', 'Frame', slot='framing', settings_class='FramingSettings', aliases=('frame',), tool='get_frame'),
    _s('fea', 'Frame modes', slot='fea', settings_class='FEASettings', aliases=('frame_modes',),
       tool='get_frame_modes'),
    _s('aero', 'Aerodynamics', slot='aero', settings_class='AeroSettings', aliases=('aerodynamics',),
       tool='get_aerodynamics'),
    _s('trigger_fw', 'Trigger firmware', 'trigger_firmware', slot='trigger_fw', settings_class='FirmwareSettings',
       aliases=('trigger_firmware',), tool='get_trigger_firmware'),
    _s('edge', 'Edge watchdog', 'edge_daemon', slot='edge_daemon', settings_class='EdgeSettings',
       aliases=('edge_config', 'edge_daemon'), tool='get_edge_config'),
    _s('thermal_intrinsics', 'Thermal intrinsics', slot='thermal_intrinsics', settings_class='ThermalSettings',
       tool='get_thermal_intrinsics'),
    # ---- studies without a page of their own (a dialog, a tab or a tool reads them)
    _s('stitched_objects', 'Objects in the stitched view', slot='stitched', settings_class='Settings', page=None,
       names={'run': 'analyse'}),
    _s('load_cases', 'Load cases', 'loadcases', slot='load_cases', page=None, names={'run': 'evaluate'}),
    _s('suspension', 'Suspension and load cases', slot='suspension', settings_class='SuspensionSettings', page=None,
       tool='get_suspension'),
    _s('housings', 'Housings', slot='housings', settings_class='HousingSettings', page=None, tool='get_housings'),
    _s('weather', 'Weather and night', slot='weather', settings_class='WeatherSettings', page=None),
    _s('redrive', 'Re-drive a recorded drive', slot='redrive', settings_class='RedriveSettings', page='splat',
       needs=('recording', 'torch'), tool='get_redrive'),
    _s('neural_replay', 'Neural replay', slot='neural_replay', settings_class='NeuralSettings', page='splat',
       needs=('recording', 'torch'), tool='get_neural_replay'),
    _s('ego_composite', 'The body in simulation', slot='ego_composite', settings_class='EgoSettings', page='sim',
       tool='get_ego_composite'),
    # ---- round 18 (pages from ui/pages18.py)
    _s('resolution', 'Effective resolution', slot='resolution', settings_class='ResolutionSettings',
       aliases=('effective_resolution',), tool='get_effective_resolution'),
    _s('compute_links', 'Compute and links', 'platforms', slot='compute_links',
       settings_class='ComputeLinksSettings', aliases=('compute',), tool='get_compute_links'),
    _s('motion', 'Motion and shutter', 'motion_blur', slot='motion', settings_class='MotionSettings',
       aliases=('motion_and_shutter',), tool='get_motion_and_shutter'),
    _s('lidar_patterns', 'Lidar scan patterns', slot='lidar_patterns', settings_class='LidarPatternSettings',
       aliases=('lidar_scan_patterns',), tool='get_lidar_scan_patterns'),
    _s('traffic', 'Traffic occlusion', 'traffic_occlusion', slot='traffic', settings_class='TrafficSettings',
       aliases=('traffic_occlusion',), tool='get_traffic_occlusion'),
    # ---- round 19 (pages from ui/pages19.py): each work package appends its entry here
    _s('stitch360', '360 video stitch', slot='stitch360', settings_class='Stitch360Settings',
       aliases=('stitch_360', '360_stitch'), tool='get_stitch360'),
    _s('mast360', '360 camera mast', slot='mast360', settings_class='Mast360Settings',
       aliases=('mast_360', '360_mast'), tool='get_mast360'),
)
# pages that show the design or a session rather than a study with settings and a result (no entry above), and why
NOT_STUDIES = {
    'viewports': 'the 3D and top views', 'camviews': 'the camera views of the base analysis',
    'compare': 'variants side by side', 'photo': 'photo matching (a session with the user\'s photos)',
    'targets': 'calibration targets (edited, not computed)',
    'install': 'the installation check (a session with captures)',
    'guide': 'the install guide (a session with live streams)', 'rig': 'live rig health (a session with live streams)',
    'lab': 'the lab server',
    'jetson_check': 'the Jetson check (a report the user loads from the Jetson)',
    'auto_calib': 'automatic calibration (a session with the cameras\' streams or recordings)',
}

REGISTRY: dict = {s.id: s for s in _TABLE}
_ALIASES: dict = {a: s.id for s in _TABLE for a in s.aliases}


def get(id, default=None):
    """The study with this id or alias ('volume', 'blind_volume', 'perf_model_train' …), else default."""
    s = REGISTRY.get(id)
    if s is None:
        s = REGISTRY.get(_ALIASES.get(id))
    return s if s is not None else default


def all() -> list:                                               # noqa: A001 — the registry's own word for it
    """Every study, in the table's order."""
    return list(REGISTRY.values())


def ids(aliases: bool = True) -> list:
    """Every id get() answers to: the studies' ids and, unless aliases is False, the other tables' names."""
    return list(REGISTRY) + (list(_ALIASES) if aliases else [])


def for_page(page) -> list:
    """The studies shown on a page (its own, then those without a page of their own that it shows)."""
    return [s for s in REGISTRY.values() if s.page == page]


def for_module(core) -> Study | None:
    """The study of a core module by its name ('sensor_coverage' or 'vantage.core.sensor_coverage')."""
    core = str(core).rsplit('.', 1)[-1]
    return next((s for s in REGISTRY.values() if s.core == core), None)


def table() -> list:
    """Every study as a plain row, for the tables the assistant, the Copilot, the MCP server and the pages keep:
    {'id', 'label', 'core', 'module', 'page', 'slot', 'settings_class', 'aliases', 'tool', 'needs', 'has'}, where
    'has' gives the module's function name per piece (None: it has none; '(adapter)': read through the settings class).
    Building it imports every study's module (a second or two the first time): build a table from it once, not per
    call."""
    return [s.row() for s in REGISTRY.values()]


def problems() -> dict:
    """The self-check: {study id: the pieces its module lacks} (of PIECES; studies with everything are left out), and
    under the key '' any fault of the table itself (a module that does not import, a named function or settings
    class that is not there, a slot project.analysis does not have, an id used twice)."""
    out, faults = {}, []
    seen = {}
    for s in REGISTRY.values():
        for name in (s.id,) + s.aliases:
            if name in seen and seen[name] != s.id:
                faults.append(f'{name}: both {seen[name]} and {s.id} answer to it')
            seen[name] = s.id
    if len(REGISTRY) != len(_TABLE):
        faults.append('an id is used twice in the table')
    try:
        from .project import AnalysisSettings
        slots = set(AnalysisSettings.__dataclass_fields__)
    except Exception as e:                                       # noqa: BLE001
        slots = None
        faults.append(f'project.AnalysisSettings: {type(e).__name__}: {e}')
    for s in REGISTRY.values():
        try:
            mod = s.mod
        except Exception as e:                                   # noqa: BLE001 — reported, not raised: a self-check
            faults.append(f'{s.id}: {s.module} does not import ({type(e).__name__}: {e})')
            continue
        for piece, name in s._names.items():
            if name and not callable(getattr(mod, name, None)):
                faults.append(f'{s.id}: {s.module} has no {name}() (named for {piece})')
        if s.settings_class and not isinstance(getattr(mod, s.settings_class, None), type):
            faults.append(f'{s.id}: {s.module} has no class {s.settings_class}')
        if s.slot and slots is not None and s.slot not in slots:
            faults.append(f'{s.id}: project.analysis has no {s.slot}')
        if not _builtin_all(n in NEEDS for n in s._needs):
            faults.append(f'{s.id}: needs {s._needs} (known: {NEEDS})')
        miss = s.missing()
        if miss:
            out[s.id] = miss
    if faults:
        out[''] = tuple(faults)
    return out
