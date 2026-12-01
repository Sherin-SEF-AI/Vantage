"""Property-based tests (round 18): a project's JSON survives a round trip unchanged, and damaged input to the mesh
loaders and the ROS 2 bag readers ends in the module's own clean error, never in a crash.

Each property is a plain function of a source of values `g`. With hypothesis installed (`pip install -e ".[dev]"`,
as CI does) the values are hypothesis's, which searches for a failing input and shrinks it; without it the same
properties run on a fixed, seeded set of inputs, so this file checks something everywhere and skips only its
hypothesis half. Nothing here is random between runs: the fallback's seeds are constants."""
import io
import json
import os
import random
import struct
import tempfile
import zipfile

import pytest

from vantage.core import rosbag as rb
from vantage.core.loaders import LoadedMesh, MeshLoadError, load_mesh
from vantage.core.project import Camera, Project, Sensor, Variant

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
except ImportError:                         # the fallback below still runs
    given = None

needs_hypothesis = pytest.mark.skipif(given is None, reason='hypothesis is not installed (pip install -e ".[dev]")')

MESH_EXTS = ('.obj', '.stl', '.ply', '.glb', '.gltf', '.dae', '.fbx')      # STEP needs gmsh: not a parser of ours
MSG_TYPES = ('std_msgs/msg/Header', 'sensor_msgs/msg/Imu', 'sensor_msgs/msg/Image', 'sensor_msgs/msg/PointCloud2',
             'sensor_msgs/msg/CameraInfo', 'tf2_msgs/msg/TFMessage')
# what a damaged bag may end in: the reader's own ValueError (UnicodeDecodeError is one), or ImportError when a
# chunk names a compression whose optional module is not installed
BAG_ERRORS = (ValueError, ImportError)
TEXTS = ('', 'F', 'Front left', 'caméra', '前', 'a/b\\c', ' spaced ', 'x' * 40, '"quoted"', 'line\nbreak', '\t', '0')


# =========================================================================== where the values come from
class Seeded:
    """Fixed inputs from a seed: the edges first (bounds, zero, tiny and huge values), then values in between."""

    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def integer(self, lo: int, hi: int) -> int:
        return self.r.choice((lo, hi, self.r.randint(lo, hi), self.r.randint(lo, hi)))

    def number(self, lo: float, hi: float) -> float:
        edge = [v for v in (lo, hi, 0.0, -0.0, 1e-12, -1e-12, 1.0, -1.0) if lo <= v <= hi]
        return self.r.choice(edge) if self.r.random() < 0.35 else self.r.uniform(lo, hi)

    def text(self) -> str:
        return self.r.choice(TEXTS)

    def choice(self, seq):
        return self.r.choice(list(seq))

    def flag(self) -> bool:
        return self.r.random() < 0.5

    def blob(self, max_size: int) -> bytes:
        return bytes(self.r.randrange(256) for _ in range(self.r.randint(0, max_size)))


class Drawn:
    """The same interface over hypothesis's data strategy."""

    def __init__(self, data):
        self.d = data

    def integer(self, lo, hi):
        return self.d.draw(st.integers(lo, hi))

    def number(self, lo, hi):
        return self.d.draw(st.floats(lo, hi, allow_nan=False, allow_infinity=False))

    def text(self):
        return self.d.draw(st.text(max_size=24))

    def choice(self, seq):
        return self.d.draw(st.sampled_from(list(seq)))

    def flag(self):
        return self.d.draw(st.booleans())

    def blob(self, max_size):
        return self.d.draw(st.binary(max_size=max_size))


# =========================================================================== a project's JSON, round trip
def a_project(g) -> Project:
    """A project of generated variants, cameras and sensors (ids and times fixed, so two builds are the same)."""
    p = Project()
    p.created = 1_700_000_000.0
    p.name = g.text() or 'untitled'
    p.units = g.choice(('m', 'mm'))
    p.frame = g.choice(('rear_axle', 'front_axle', 'front_bumper', 'centre', 'custom'))
    p.custom_origin = [g.number(-5, 5), g.number(-5, 5), g.number(-5, 5)]
    p.roi.distance = g.number(0.1, 50.0)
    modules, lenses, models = sorted(p.modules), sorted(p.lenses), sorted(p.sensor_models)
    for vi in range(g.integer(0, 3)):
        v = Variant(uid=f'v{vi}', name=g.text(), note=g.text(), blend_m=g.number(0.0, 2.0), created=1_700_000_000.0)
        for ci in range(g.integer(0, 5)):
            v.cameras.append(Camera(
                uid=f'c{vi}{ci}', tag=g.text() or 'C', name=g.text(), location=g.text(), slot=g.integer(0, 7),
                x=g.number(-10, 10), y=g.number(-5, 5), z=g.number(0, 5), yaw=g.number(-180, 180),
                pitch=g.number(-90, 90), roll=g.number(-180, 180), module_id=g.choice(modules),
                lens_id=g.choice(lenses), port=g.integer(0, 8), sync=g.choice('ABCD'), cable_m=g.number(0, 30),
                standoff_mm=g.number(0, 200), snap_normal=g.flag(), locked=g.flag(), visible=g.flag(),
                route_extra_m=g.number(0, 10), route_note=g.text()))
        for si in range(g.integer(0, 3)):
            # (phase_deg stays inside [0, 360): what Sensor.from_dict stores for every value outside it)
            v.sensors.append(Sensor(
                uid=f's{vi}{si}', tag=g.text() or 'L', name=g.text(), kind=g.choice(('lidar', 'radar', 'gnss', 'imu')),
                model_id=g.choice(models), x=g.number(-10, 10), y=g.number(-5, 5), z=g.number(0, 5),
                yaw=g.number(-180, 180), pitch=g.number(-90, 90), roll=g.number(-180, 180),
                phase_deg=g.number(0.0, 359.999), port=g.text(), visible=g.flag(), locked=g.flag()))
        p.variants.append(v)
    if p.variants:
        p.active_uid = g.choice([v.uid for v in p.variants])
    return p


def _doc(p: Project) -> dict:
    """What project.json holds, through real JSON text, without the time of saving."""
    d = json.loads(json.dumps(p.to_json(), allow_nan=False))
    d.pop('saved_at')
    return d


def check_project_round_trip(g):
    p = a_project(g)
    doc = _doc(p)
    q = Project.from_data(json.loads(json.dumps(doc)))
    assert _doc(q) == doc                                        # nothing lost, changed or added
    assert [(c.uid, c.tag, c.x, c.yaw, c.module_id, c.visible) for v in q.variants for c in v.cameras] == \
           [(c.uid, c.tag, c.x, c.yaw, c.module_id, c.visible) for v in p.variants for c in v.cameras]
    assert [(s.uid, s.kind, s.z, s.phase_deg) for v in q.variants for s in v.sensors] == \
           [(s.uid, s.kind, s.z, s.phase_deg) for v in p.variants for s in v.sensors]
    assert q.active_uid == p.active_uid and q.name == p.name and q.custom_origin == p.custom_origin


def check_project_file_round_trip(g):
    """The same through a .vantage file on disk (no body mesh, no thumbnail)."""
    p = a_project(g)
    with tempfile.TemporaryDirectory(prefix='vantage-prop-') as d:
        path = os.path.join(d, 'p.vantage')
        p.save(path, b'')
        q = Project.load(path)
    assert _doc(q) == _doc(p)


# =========================================================================== damaged meshes
_MESH_HEADS = {
    '.obj': b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n',
    '.stl': b'solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n',
    '.ply': b'ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n',
    '.glb': b'glTF' + struct.pack('<II', 2, 64) + struct.pack('<I', 16) + b'JSON' + b'{"asset":{}}    ',
    '.gltf': b'{"asset": {"version": "2.0"}, "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}], ',
    '.dae': b'<?xml version="1.0"?><COLLADA><library_geometries><geometry><mesh>',
    '.fbx': b'Kaydara FBX Binary  \x00\x1a\x00' + struct.pack('<I', 7400),
}


def check_damaged_mesh(g):
    """Any bytes under a mesh extension, alone or after a plausible start of that format: a mesh, or MeshLoadError
    with a message. load_mesh promises exactly that ('all file problems raise MeshLoadError')."""
    ext = g.choice(MESH_EXTS)
    data = (_MESH_HEADS[ext] if g.flag() else b'') + g.blob(400)
    with tempfile.TemporaryDirectory(prefix='vantage-prop-') as d:
        path = os.path.join(d, 'damaged' + ext)
        with open(path, 'wb') as fh:
            fh.write(data)
        try:
            out = load_mesh(path)
        except MeshLoadError as e:
            assert str(e).strip()
        else:
            assert isinstance(out, LoadedMesh)


# =========================================================================== damaged bags and messages
def _valid_bag() -> bytes:
    """The bytes of a small MCAP file as BagWriter writes it (several chunks, two topics)."""
    with tempfile.TemporaryDirectory(prefix='vantage-prop-') as d:
        path = os.path.join(d, 'bag')
        with rb.BagWriter(path, compression='none', chunk_size=1024) as bag:
            bag.add_topic('/h', 'std_msgs/msg/Header')
            bag.add_topic('/imu', 'sensor_msgs/msg/Imu')
            for i in range(6):
                bag.write('/h', 1000 + i, rb.header(1000 + i, 'f' * (i % 5)))
                bag.write('/imu', 1000 + i, {})
        with open(os.path.join(path, 'bag_0.mcap'), 'rb') as fh:
            return fh.read()


_BAG = []


def valid_bag() -> bytes:
    if not _BAG:
        _BAG.append(_valid_bag())
    return _BAG[0]


def a_damaged_bag(g) -> bytes:
    """Pure noise, noise after a real magic number, or a real bag cut short, overwritten in places or bit-flipped."""
    kind = g.integer(0, 5)
    if kind == 0:
        return g.blob(200)
    if kind == 1:
        return rb.MCAP_MAGIC + g.blob(300)
    if kind == 2:
        return b'SQLite format 3\x00' + g.blob(300)
    b = bytearray(valid_bag())
    if kind == 3:
        return bytes(b[:g.integer(0, len(b))]) + g.blob(30)
    for _ in range(g.integer(1, 4)):
        at = g.integer(0, len(b) - 1)
        if kind == 4:
            b[at] ^= 1 << g.integer(0, 7)
        else:
            b[at:at + g.integer(1, 40)] = g.blob(40)
    return bytes(b)


def check_damaged_bag(g):
    """Opening and reading a damaged .mcap or .db3 file: messages (a truncated file gives what was complete, with a
    warning) or the reader's clean error."""
    data = a_damaged_bag(g)
    with tempfile.TemporaryDirectory(prefix='vantage-prop-') as d:
        path = os.path.join(d, 'x.mcap')
        with open(path, 'wb') as fh:
            fh.write(data)
        try:
            with rb.BagReader(path) as bag:
                for topic, t_ns, msg in bag.messages():
                    assert isinstance(topic, str) and isinstance(t_ns, int)
                for _ in bag.messages(skip_corrupt=True):
                    pass
        except BAG_ERRORS as e:
            assert str(e).strip()


def check_damaged_message(g):
    """decode() of arbitrary bytes: a message dict or ValueError, as its docstring says."""
    try:
        out = rb.decode(g.choice(MSG_TYPES), g.blob(160))
    except ValueError as e:
        assert str(e).strip()
    else:
        assert isinstance(out, dict)


def test_the_untouched_bag_reads_back():
    """The bag the damaged ones are made from is itself a good one (else the property above checks nothing)."""
    with tempfile.TemporaryDirectory(prefix='vantage-prop-') as d:
        path = os.path.join(d, 'x.mcap')
        with open(path, 'wb') as fh:
            fh.write(valid_bag())
        with rb.BagReader(path) as bag:
            got = [(topic, t_ns) for topic, t_ns, _ in bag.messages()]
            assert not bag.warnings and bag.topics == {'/h': 'std_msgs/msg/Header', '/imu': 'sensor_msgs/msg/Imu'}
    assert len(got) == 12 and [t for _, t in got] == sorted(t for _, t in got)


# =========================================================================== the fixed inputs (always run)
PROPERTIES = (check_project_round_trip, check_damaged_mesh, check_damaged_bag, check_damaged_message)


@pytest.mark.parametrize('check', PROPERTIES, ids=lambda f: f.__name__)
def test_property_on_fixed_inputs(check):
    for seed in range(60 if check is check_project_round_trip else 150):       # (a project is the slow one to build)
        try:
            check(Seeded(seed))
        except Exception as e:                                   # name the seed: Seeded(seed) reproduces the input
            raise AssertionError(f'{check.__name__} fails for Seeded({seed}): {type(e).__name__}: {e}') from e


def test_project_file_round_trip_on_fixed_inputs():
    for seed in range(12):
        check_project_file_round_trip(Seeded(seed))


def test_the_fixed_inputs_are_fixed():
    """No unseeded randomness: the same seed builds the same project and the same damaged bag."""
    assert _doc(a_project(Seeded(3))) == _doc(a_project(Seeded(3)))
    assert a_damaged_bag(Seeded(5)) == a_damaged_bag(Seeded(5))
    assert any(_doc(a_project(Seeded(s))) != _doc(a_project(Seeded(3))) for s in range(4, 8))


# =========================================================================== a damaged project file
def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


@pytest.mark.parametrize('name, data', [
    ('empty', b''),
    ('noise', bytes(range(256))),
    ('a zip without project.json', _zip({'other.txt': b'x'})),
    ('project.json is not JSON', _zip({'project.json': b'{'})),
    ('project.json is not UTF-8', _zip({'project.json': b'\xff\xfe'})),
    ('another program\'s format', _zip({'project.json': b'{"format": "other"}'})),
    ('a body mesh that is not one', _zip({'project.json': b'{"format": "vantage"}', 'mesh.npz': b'not an npz'})),
])
def test_a_damaged_project_file_is_refused_cleanly(tmp_path, name, data):
    path = tmp_path / 'damaged.vantage'
    path.write_bytes(data)
    with pytest.raises((ValueError, zipfile.BadZipFile)) as e:      # (JSON and UTF-8 errors are ValueErrors)
        Project.load(str(path))
    assert str(e.value).strip()


# =========================================================================== hypothesis (CI, and where installed)
if given is not None:
    _few = settings(max_examples=60, deadline=None)

    @needs_hypothesis
    @_few
    @given(st.data())
    def test_project_json_round_trip(data):
        check_project_round_trip(Drawn(data))

    @needs_hypothesis
    @settings(max_examples=15, deadline=None)
    @given(st.data())
    def test_project_file_round_trip(data):
        check_project_file_round_trip(Drawn(data))

    @needs_hypothesis
    @_few
    @given(st.data())
    def test_a_damaged_mesh_raises_meshloaderror(data):
        check_damaged_mesh(Drawn(data))

    @needs_hypothesis
    @_few
    @given(st.data())
    def test_a_damaged_bag_raises_a_clean_error(data):
        check_damaged_bag(Drawn(data))

    @needs_hypothesis
    @settings(max_examples=200, deadline=None)
    @given(st.data())
    def test_a_damaged_message_raises_valueerror(data):
        check_damaged_message(Drawn(data))
else:
    @needs_hypothesis
    def test_hypothesis_properties():
        """Stands for the five hypothesis tests above, so a run without hypothesis shows them as skipped."""
