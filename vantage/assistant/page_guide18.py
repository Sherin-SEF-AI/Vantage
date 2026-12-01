"""The page guide's entries for round 18's pages (ui/pages18.py), kept beside the table that adds them: page_guide
appends them to its list, so the assistant's page strip, page_state and the study dashboard read them like every
other page."""
from __future__ import annotations


def guides(G, Need, Next, NEED_CAMERAS, NEED_LIDAR):
    from .page_guide import NEED_MESH
    return [
        G('resolution', 'Effective resolution',
          'What the pixels are worth on the ground and through the lens: the density along the ground, on an '
          'upright surface and once the lens and pixel MTF are counted, beside the figure the coverage analysis '
          'reports for a target facing the camera.',
          needs=(NEED_CAMERAS,), result='result', module='resolution', settings='resolution', stale='stale',
          run='b_run', run_text='Run', auto=True, export='b_export', before=('viewports', 'perception'),
          after=(Next('motion', 'The same figures while the car moves.'),
                 Next('perception', 'The range each class is resolved at.')),
          ask='Where does the pixel count pass and the slant of the ground or the lens does not, and which camera '
              'is it?'),
        G('motion', 'Motion and shutter',
          'What the pixels still resolve while the car moves: motion blur at your speed and exposure, the longest '
          'exposure and the top speed each camera still meets the minimum at, rolling-shutter skew and the error of '
          'a lidar point projected into the frame.',
          needs=(NEED_CAMERAS,), result='result', module='motion_blur', settings='motion_blur', stale='stale',
          run='b_run', run_text='Run', auto=True, export='b_export', before=('resolution', 'timing'),
          after=(Next('timing', 'The exposure and readout the sync plan uses.'),
                 Next('isp', 'The exposure each camera settles on in a scene.')),
          ask='What is the longest exposure each camera can use at my speed, and which camera is the tightest?'),
        G('traffic', 'Traffic occlusion',
          'What the rig still sees with other vehicles around it: fixed traffic scenes and your own neighbours, '
          'the ground and the range per class each takes away, per camera and lidar, against the empty road.',
          needs=(NEED_CAMERAS, NEED_MESH), result='result', module='traffic_occlusion',
          settings='traffic_occlusion', stale='stale', run='b_run', run_text='Run', auto=True, export='b_export',
          before=('perception', 'coverage'),
          after=(Next('perception', 'The range per class on the empty road.'),
                 Next('risk_coverage', 'How often a hazard is where the neighbours hide it.')),
          ask='Which scene costs the most, and which camera or lidar keeps the most of its view in it?'),
        G('lidar_patterns', 'Lidar scan patterns',
          'Where each lidar\'s points really go (even rings, a two-prism rosette, a raster): the points on a target '
          'against the integration time, the vertical gap between scan lines and the field covered after a few '
          'frames.',
          needs=(NEED_LIDAR,), result='result', module='lidar_patterns', settings='lidar_patterns', stale='stale',
          run='b_run', run_text='Run', auto=True, export='b_export', before=('coverage',),
          after=(Next('coverage', 'Where the lidars\' beams land around the car.'),
                 Next('lidar_calib', 'Board poses the lidar puts enough points on.')),
          ask='How long must each lidar gather points to put enough on a pedestrian at 25 m?'),
        G('compute_links', 'Compute and links',
          'The compute platform of each unit and what plugs into it: the cameras on every deserializer with their '
          'link and CSI-2 load, the free ports, Ethernet for lidars and radars, the storage write load and the power.',
          result='result', module='platforms', settings='platforms', stale='stale', auto=True, export='b_export',
          before=('timing', 'recording'),
          after=(Next('recording', 'The write rate against what the rig records.'),
                 Next('power', 'The compute units in the power budget.'),
                 Next('harness', 'Each cable to the unit its port is on.')),
          ask='Which deserializer or link is the busiest, and would another platform give more headroom?'),
    ]
