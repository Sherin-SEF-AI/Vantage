"""The page guide's entries for round 19's pages (ui/pages19.py), kept beside the table that adds them: page_guide
appends them to its list, so the assistant's page strip, page_state and the study dashboard read them like every
other page. Each round-19 work package appends its own entry (re-read the file first)."""
from __future__ import annotations


def guides(G, Need, Next, NEED_CAMERAS, NEED_LIDAR):
    return [
        G('stitch360', '360 video stitch',
          'What wide cameras give a 360 video: the sphere seen by one and by two cameras, the sky and road limits, '
          'px/deg against the panorama\'s, and the seam error by distance; Stitched preview shows the scene, the '
          'captures or the live streams stitched.',
          needs=(NEED_CAMERAS,), result='result', module='stitch360', settings='stitch360', stale='stale',
          run='b_run', run_text='Run', auto=True, export='b_export', before=('viewports', 'resolution'),
          after=(Next('resolution', 'What the same pixels resolve on the ground.'),
                 Next('viewports', 'Turn a camera towards a gap or the sky.')),
          ask='Is there a gap round the horizon, how low is the sky limit, and from how far is the join under a '
              'pixel?'),
        G('jetson_check', 'Jetson check',
          'Why the Jetson\'s cameras are not there, from a read-only script\'s report: the driver against the '
          'kernel, the boot entry\'s camera overlay, the cameras the driver saw and their lenses against the '
          'planned ports, each with a fix to run.',
          result='result', module='jetson_check', stale='stale', auto=True, export='b_export',
          before=('compute_links', 'viewports'),
          after=(Next('rig', 'Live rig health once the cameras stream.'),
                 Next('compute_links', 'The ports and deserializers the cameras are planned on.')),
          ask='What stops the cameras on my Jetson, and what exactly should I run to fix it?'),
        G('mast360', '360 camera mast',
          'A consumer 360 camera on a mast as part of the rig: per mast height the clearance, the ground its body '
          'hides, the rig cameras that see the mast, its stiffness, and the recommended height.',
          needs=(NEED_CAMERAS,), result='result', module='mast360', settings='mast360', stale='stale',
          run='b_run', run_text='Run', export='b_export', before=('stitch360', 'brackets'),
          after=(Next('stitch360', 'The 360 video the rig cameras stitch.'),
                 Next('gnss', 'The GNSS antennas\' sky with the mast in place.')),
          ask='How high can the 360 mast go under 2.1 m, and how much ground does its body hide at that height?'),
        G('auto_calib', 'Automatic calibration',
          'Calibrates every camera from what its frames show (a board, a pan of far scenery, a drive with the body '
          'in view, a stitcher project), checks each result against gates and a held-out set, and applies it.',
          needs=(NEED_CAMERAS,), result='result', module='auto_calib', stale='stale', run='b_run',
          run_text='Calibrate all', export='b_export',
          long='it reads the cameras\' streams or recordings and solves each lens: up to a minute per camera',
          before=('rig', 'jetson_check'),
          after=(Next('stitch360', 'The 360 video with the calibrated lenses.'),
                 Next('asbuilt', 'The as-built check of the poses from a drive.')),
          ask='Which cameras are calibrated, which need attention and why, and what should I do next for them?'),
    ]
