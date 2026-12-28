"""The two-rooms world: its rules and images against what eb_jepa's code
computes, and what it draws at random by its properties."""

from std.math import sqrt
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import DT, Tensor
from minigrad.errors import TensorError
from mojepa import (
    Layout,
    RoomsEnv,
    TwoRooms,
    Vec2,
    normalize_location,
    normalize_video,
    unnormalize_location,
)
from mojepa.augment import Random
from fixtures import Case


def _pairs(t: Tensor) raises -> List[Vec2]:
    var v = t.tolist()
    return [Vec2(v[2 * i], v[2 * i + 1]) for i in range(len(v) // 2)]


def _same(got: Vec2, expected: Vec2, what: String) raises:
    if not (abs(got - expected).reduce_max() < 1e-9):
        raise Error(t"{what}: got {got}, eb_jepa has {expected}")


def test_moves() raises:
    var c = Case("rooms")
    var rooms = TwoRooms()
    var at = _pairs(c["at"])
    var actions = _pairs(c["actions"])
    var noise = _pairs(c["noise"])
    var layouts = _pairs(c["layout"])
    var walk = _pairs(c["walk"])
    var bump = _pairs(c["bump"])
    var stopped = 0
    var bounced = 0
    for i in range(len(at)):
        var layout = Layout(Int(layouts[i][0]), Int(layouts[i][1]))
        var next = rooms.walk(at[i], actions[i], layout)
        _same(next, walk[i], String(t"walk {i}"))
        stopped += Int(next[0] == at[i][0])
        next = rooms.bump(at[i], actions[i], layout, noise[i])
        _same(next, bump[i], String(t"bump {i}"))
        bounced += Int(next[0] != (at[i] + actions[i])[0])
    # The cases are not all of one kind.
    assert_true(40 < stopped < 200, String(stopped))
    assert_true(40 < bounced < 200, String(bounced))


def test_straight_moves() raises:
    """Where eb_jepa divides by zero."""
    var rooms = TwoRooms()
    var layout = Layout(32, 30)
    var noise = Vec2(0.1, 0.2)
    # Down to the outer wall, right to the inner one, and through the door.
    _same(
        rooms.bump(Vec2(10, 59), Vec2(0, 5), layout, noise),
        Vec2(10.1, 59.8),
        "down",
    )
    _same(
        rooms.bump(Vec2(30, 10), Vec2(5, 0), layout, noise),
        Vec2(30.9, 10.2),
        "right",
    )
    _same(
        rooms.bump(Vec2(30, 30), Vec2(5, 0), layout, noise),
        Vec2(35, 30),
        "through",
    )
    _same(rooms.walk(Vec2(30, 30), Vec2(5, 0), layout), Vec2(35, 30), "walk")
    _same(rooms.walk(Vec2(32, 30), Vec2(0, 5), layout), Vec2(32, 30), "frame")
    _same(rooms.walk(Vec2(10, 59), Vec2(0, 5), layout), Vec2(10, 59), "border")


def test_images() raises:
    var c = Case("rooms")
    var rooms = TwoRooms()
    rooms.side = 33
    rooms.border = 3
    var at = _pairs(c["dots"])
    var video = rooms.render(at, Layout(15, 20))
    # Truncated after rounding, so a value may differ by 1.
    c.close(video.cast(DT.float32), "video", 1.0)
    var differ = 0
    var expected = c["video"].tolist()
    var got = video.tolist()
    for i in range(len(got)):
        differ += Int(got[i] != expected[i])
    assert_true(differ <= 2, String(differ))
    var normalized = normalize_video(c["video"].slice(2, 0, 2))
    c.close(normalized, "normalized", 1e-5)


def test_locations() raises:
    var at = Vec2(20.0, 50.0)
    var n = normalize_location(at)
    _same(n, Vec2((20 - 31.5863) / 16.102501, (50 - 32.0618) / 16.135301), "n")
    assert_true(abs(unnormalize_location(n) - at).reduce_max() < 1e-5)


def test_batch() raises:
    var rooms = TwoRooms()
    var random = Random(1)
    var b = rooms.batch(3, random)
    assert_equal(b.video.shape(), [3, 2, 17, 65, 65])
    assert_equal(b.actions.shape(), [3, 2, 17])
    assert_equal(b.locations.shape(), [3, 17, 2])
    # The images show the locations, and the actions lead from each to the
    # next, unless a wall stops them.
    var at = _pairs(b.locations)
    var actions = _pairs(b.actions.transpose(1, 2))
    var moved = 0
    for i in range(3):
        var places = List[Vec2]()
        for t in range(17):
            places.append(unnormalize_location(at[17 * i + t]))
        var video = rooms.render(places, b.layouts[i]).cast(DT.float32)
        var d = video - b.video.slice(0, i, i + 1).cast(DT.float32)
        assert_true(d.abs().max().item() <= 1.0)
        for t in range(16):
            var step = places[t + 1] - places[t]
            var gap = abs(step - actions[17 * i + t]).reduce_max()
            if gap < 1e-3:
                moved += 1
            else:
                assert_true(abs(step).reduce_max() == 0.0)
    assert_true(moved > 24, String(moved))
    # The same seed gives the same data, and another gives other data.
    random = Random(1)
    var again = rooms.batch(3, random)
    assert_equal(again.locations.tolist(), b.locations.tolist())
    assert_equal((again.video.ne(b.video)).cast(DT.float32).sum().item(), 0.0)
    var other = rooms.batch(3, random)
    assert_true(other.locations.tolist() != b.locations.tolist())


def test_trajectories() raises:
    """What is drawn stays in the rooms, has the right lengths and turns,
    and passes the door when it is meant to."""
    var rooms = TwoRooms()
    var random = Random(2)
    var lengths = 0.0
    var turns = 0.0
    var count = 0
    var passed = 0
    for _ in range(200):
        var layout = rooms.draw_layout(random)
        assert_true(20 <= layout.wall < 45 and 10 <= layout.door < 55)
        var start = rooms.draw_start(layout, random)
        assert_true(4.0 <= start.reduce_min() and start.reduce_max() <= 60.0)
        var walk = rooms.draw_crossing(layout, random)
        assert_equal(len(walk.actions), 90)
        for i in range(90):
            var a = walk.actions[i]
            var length = sqrt((a * a).reduce_add())
            assert_true(0.2 - 1e-9 <= length <= 1.8 + 1e-9)
            lengths += length
            if i > 0:
                var b = walk.actions[i - 1]
                var product = (a * b).reduce_add()
                turns += product / (length * sqrt((b * b).reduce_add()))
                count += 1
        var at = rooms.positions(walk, layout)
        assert_equal(len(at), 91)
        var left = False
        var right = False
        for p in at:
            assert_true(4.0 <= p.reduce_min() and p.reduce_max() <= 60.0)
            left |= p[0] < Float64(layout.wall - 1)
            right |= p[0] > Float64(layout.wall + 1)
        passed += Int(left and right)
    assert_true(abs(lengths / 18000.0 - 1.0) < 0.02)
    # The mean cosine of a von Mises angle of concentration 5: the ratio
    # of the Bessel functions I1(5) / I0(5).
    assert_true(abs(turns / Float64(count) - 0.8934) < 0.01, String(turns))
    # A wall stops some of them before they reach the door.
    assert_true(passed > 90, String(passed))


def test_fixed_layout() raises:
    var rooms = TwoRooms()
    rooms.fixed = Layout(32, 18)
    var random = Random(0)
    for _ in range(5):
        assert_equal(rooms.draw_layout(random), Layout(32, 18))


def test_environment() raises:
    var env = RoomsEnv(TwoRooms(), seed=0)
    for _ in range(50):
        env.reset()
        var x = env.rooms.wall_sides(env.layout)
        var low = min(env.at[0], env.goal[0])
        var high = max(env.at[0], env.goal[0])
        assert_true(6.6 <= low <= x[0] - 2.6)
        assert_true(x[1] + 2.6 <= high <= 57.4)
        assert_true(not env.reached())
    # Whatever the actions, the dot stays between the outer walls, and
    # changes rooms only through the door.
    var random = Random(3)
    for _ in range(3000):
        var before = env.at
        env.step(Vec2(random.normal(), random.normal()) * 3.0)
        assert_true(env.at.reduce_min() > 3.0 and env.at.reduce_max() < 61.0)
        var x = env.rooms.wall_sides(env.layout)
        if (before[0] < x[0]) != (env.at[0] < x[0]) and (before[0] > x[1]) != (
            env.at[0] > x[1]
        ):
            var door = Float64(env.layout.door)
            assert_true(abs(before[1] - door) < 15.0)
    env.at = env.goal + Vec2(3.0, 3.0)
    assert_true(env.reached())
    assert_equal(env.observe().shape(), [1, 2, 1, 65, 65])
    env.at = env.goal
    var d = (env.observe() - env.observe_goal()).abs().max()
    assert_equal(d.item(), 0.0)


def test_errors() raises:
    var rooms = TwoRooms()
    var random = Random(0)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = rooms.batch(0, random)
    rooms.sample_steps = 91
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = rooms.batch(1, random)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = rooms.render(List[Vec2](), Layout(30, 30))
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = normalize_video(Tensor.ones(2, 65, 65))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
