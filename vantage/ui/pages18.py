"""Round 18's pages (the five studies that had none: effective resolution, motion and shutter, traffic occlusion,
lidar scan patterns, compute and links), registered from one table in the form of ui/pages17.py: the main window adds
each page, its action (with tooltip and icon) and its place in its menu, so a page is wired by one entry here.

    key     page id (PAGE_CLASSES, set_page, the page guide); the study's id in core.studies
    module  ui/workspaces module, cls its page class
    label   the page's name (the assistant's page table and its guide; the study's label in core.studies)
    core    the core module whose summary(page.result) the assistant reads
    menu    top-level menu title; after: the action id it follows there (where a user would look for it);
            text, icon (ui/icon_data), tip; docks: the docks the page shows (default none)"""
PAGES = [
    dict(key='resolution', label='Effective resolution', core='resolution', module='resolution_ws',
         cls='ResolutionPage', menu='Analysis', after='perception_range', text='Effective resolution…',
         icon='density',
         tip='What the pixels resolve along the ground, on an upright surface and through the lens: where the pixel '
             'count passes on a target facing the camera and the slant or the lens and pixel MTF do not'),
    dict(key='motion', label='Motion and shutter', core='motion_blur', module='motion_ws', cls='MotionPage',
         menu='Analysis', after='resolution', text='Motion and shutter…', icon='timeline',
         tip='Motion blur at your speed and exposure, the longest exposure and the top speed each camera still meets '
             'the minimum density at, rolling-shutter skew and the error of a lidar point projected into the frame'),
    dict(key='traffic', label='Traffic occlusion', core='traffic_occlusion', module='traffic_ws', cls='TrafficPage',
         menu='Analysis', after='critical_targets', text='Traffic occlusion…', icon='truck',
         tip='What the rig still sees with other vehicles around it: five fixed scenes and your own neighbours, the '
             'ground and the range per class each takes away, per camera and lidar'),
    dict(key='lidar_patterns', label='Lidar scan patterns', core='lidar_patterns', module='lidar_patterns_ws',
         cls='LidarPatternsPage', menu='Analysis', after='sensor_coverage', text='Lidar scan patterns…',
         icon='sensor',
         tip='Where each lidar\'s points really go (rings, a rosette, a raster): points on a target against the '
             'integration time, the vertical gap, the field covered after a few frames'),
    dict(key='compute_links', label='Compute and links', core='platforms', module='compute_ws', cls='ComputePage',
         menu='Analysis', after='power_budget', text='Compute and links…', icon='ecu',
         tip='Choose the compute platform of each unit and see what plugs into it: cameras per deserializer, link '
             'and CSI-2 load, free ports, Ethernet, storage and power, each figure with where it comes from'),
]


def by_menu(menu: str) -> list:
    return [p for p in PAGES if p['menu'] == menu]
