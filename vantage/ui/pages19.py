"""Round 19's pages (lens calibration without a printed board, the 360 video stitch, the 360 camera mast and the
Jetson check), registered from one table in the form of ui/pages18.py: the main window adds each page, its action
(with tooltip and icon) and its place in its menu, so a page is wired by one entry here.

    key     page id (PAGE_CLASSES, set_page, the page guide); the study's id in core.studies when it is a study
    module  ui/workspaces module, cls its page class
    label   the page's name (the assistant's page table and its guide; the study's label in core.studies)
    core    the core module whose summary(page.result) the assistant reads ('' when the page has no study)
    menu    top-level menu title; after: the action id it follows there (where a user would look for it);
            text, icon (ui/icon_data), tip; docks: the docks the page shows (default none)

Each round-19 work package appends its own entry (re-read the file first: other packages add theirs)."""
PAGES = [
    dict(key='stitch360', label='360 video stitch', core='stitch360', module='stitch360_ws', cls='Stitch360Page',
         menu='Analysis', after='motion', text='360 video stitch…', icon='seam',
         tip='What the wide cameras give a 360 video: the horizon and the sphere they cover, the sky and road limits, '
             'their pixels per degree against the panorama\'s, and the error at each seam by distance'),
    dict(key='jetson_check', label='Jetson check', core='jetson_check', module='jetson_ws', cls='JetsonPage',
         menu='Calibrate', after='live_rig', text='Jetson check…', icon='ecu',
         tip='Why the Jetson\'s cameras are not there: save a read-only script, run it on the Jetson, load its '
             'report: the driver against the kernel, the boot entry\'s camera overlay, the cameras the driver saw '
             'and their lenses against the planned ports, each with a fix for you to run'),
    dict(key='mast360', label='360 camera mast', core='mast360', module='mast360_ws', cls='Mast360Page',
         menu='Analysis', after='stitch360', text='360 camera mast…', icon='pole',
         tip='A consumer 360 camera on a mast as part of the rig: place it, then for each mast height the clearance, '
             'the ground its body hides, the rig cameras that see the mast, its stiffness, and printable mast parts'),
    dict(key='auto_calib', label='Automatic calibration', core='auto_calib', module='auto_calib_ws',
         cls='AutoCalibPage', menu='Calibrate', after='pan_calib', text='Automatic calibration…', icon='target',
         tip='Calibrate every camera from what it sees: a board gives a board calibration, a slow pan at far scenery '
             'a pan calibration, a drive with the body in view the installation check\'s pose, a stitcher project '
             'its lenses; frames collected automatically, each result checked (held-out views, gates) before it is '
             'applied as one undo step'),
]


def by_menu(menu: str) -> list:
    return [p for p in PAGES if p['menu'] == menu]
