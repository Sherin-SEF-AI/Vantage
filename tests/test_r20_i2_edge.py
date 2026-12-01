"""Round 20 (I2): the edge watchdog's configuration file, written by Vantage and edited by hand on the Jetson: a
section of the wrong type is a ValueError naming it (the watchdog says why it cannot start), never an AttributeError
from inside the loader."""
from __future__ import annotations

import json

import pytest

from vantage.edge import config as CF

GOOD = {'schema': 'vantage.edge_config/1', 'rig': 'tigor', 'cameras': [{'tag': 'F', 'source': '/dev/video0'}]}


@pytest.mark.parametrize('key,value', [('knock', [1, 2]), ('alerts', 'loud'), ('health', 5),
                                       ('planned_offsets', [['F', 0]]), ('cameras', {'F': {}})])
def test_a_section_of_the_wrong_type_is_named(tmp_path, key, value):
    p = tmp_path / 'edge.json'
    p.write_text(json.dumps(dict(GOOD, **{key: value})))
    with pytest.raises(ValueError) as e:
        CF.load(str(p))
    assert key in str(e.value)


def test_a_good_configuration_still_loads_with_its_defaults():
    cfg = CF.load(dict(GOOD, knock={'enabled': False}, alerts={'raise_s': 2}))
    assert cfg['cameras'][0]['tag'] == 'F' and cfg['knock']['enabled'] is False and cfg['alerts']['raise_s'] == 2.0
    assert cfg['health'] == {} and cfg['planned_offsets'] == {}
