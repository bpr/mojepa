"""The planners: one round against PyTorch, and whether they find goals in a
world simple enough to know the answer."""

from std.math import sqrt
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor
from minigrad.errors import TensorError
from mojepa import (
    ActionJEPA,
    Planner,
    PlannerConfig,
    PlannerKind,
    PositionHead,
    TwoRooms,
    Vec2,
    evaluate_planning,
    evaluate_unroll,
)
from mojepa.planning import fit_elites
from fixtures import Case


def _narrow() raises -> ActionJEPA:
    Tensor.manual_seed(0)
    return ActionJEPA(channels=[2, 2, 2], features=6, inverse_hidden=4)


def _small(kind: PlannerKind) -> PlannerConfig:
    var c = PlannerConfig(kind)
    c.horizon = 4
    c.rounds = 6
    c.samples = 60
    c.elites = 8
    return c^


def test_fit() raises:
    var c = Case("plan")
    var v = c["actions"].tolist()
    var sequences = List[List[Vec2]]()
    for b in range(12):
        sequences.append(
            [Vec2(v[10 * b + 2 * t], v[10 * b + 2 * t + 1]) for t in range(5)]
        )
    var costs = c["cost"].tolist()
    for name in ["cem", "mppi"]:
        var config = PlannerConfig(PlannerKind.named(name))
        config.elites = 4
        var fit = fit_elites(sequences, costs, config)
        for part in ["mean", "std"]:
            var got = fit.mean.copy() if part == "mean" else fit.std.copy()
            var key = String(t"{name}_{part}")
            var expected = c[key].tolist()
            for i in range(10):
                var d = abs(got[i // 2][i % 2] - expected[i])
                assert_true(d < 1e-8, String(t"{key}[{i}]: off by {d}"))


def test_costs() raises:
    """They are what the model says, whatever the captures and the filled
    up actions."""
    var m = _narrow()
    var start = Tensor.randn(1, 6).realize()
    var goal = Tensor.randn(1, 6).realize()
    var planner = Planner(PlannerConfig())
    for length in [1, 7, 30, 31, 5, 2]:
        var sequences = List[List[Vec2]]()
        var values = List[Float64]()
        for i in range(3):
            sequences.append(
                [
                    Vec2(0.3 * Float64(i), 0.1 * Float64(t % 5) - 0.2)
                    for t in range(length)
                ]
            )
            for axis in range(2):
                for action in sequences[i]:
                    values.append(action[axis])
        var ahead = m.unroll(
            start.expand(3, 6), Tensor.from_list(values, [3, 2, length])
        )
        var expected = (
            (ahead - goal.unsqueeze(0)).square().mean(2).sum(1)
            + (start - goal).square().mean()
        ).tolist()
        var got = planner.costs(m, start, goal, sequences)
        for i in range(3):
            assert_true(
                abs(got[i] - expected[i]) < 1e-4 * expected[i],
                String(t"{length} actions: {got[i]}, not {expected[i]}"),
            )


def test_plans_reach_what_actions_can_reach() raises:
    """For a goal that is where some actions lead, the plan costs hardly
    more than those actions."""
    var m = _narrow()
    var start = Tensor.randn(1, 6).realize()
    var taken: List[Vec2] = [
        Vec2(1.0, -0.5),
        Vec2(1.0, 0.5),
        Vec2(-0.5, 1.0),
        Vec2(0.5, 1.0),
    ]
    var values = [taken[t][axis] for axis in range(2) for t in range(4)]
    var goal = m.unroll(start, Tensor.from_list(values, [1, 2, 4]))
    goal = goal.select(1, 3).realize()
    for kind in [PlannerKind.MPPI, PlannerKind.CEM]:
        var planner = Planner(_small(kind))
        var plan = planner.plan(m, start, goal, 10)
        assert_equal(len(plan.actions), 4)
        assert_equal(len(plan.costs), 6)
        var known = planner.costs(m, start, goal, [taken.copy()])[0]
        var nothing = planner.costs(
            m, start, goal, [List[Vec2](length=4, fill=Vec2(0.0))]
        )[0]
        var found = planner.costs(m, start, goal, [plan.actions.copy()])[0]
        assert_true(
            found < known + 0.2 * (nothing - known),
            String(t"{kind}: {found}, {known} known, {nothing} at rest"),
        )
        assert_true(plan.costs[5] <= plan.costs[0])
        if kind == PlannerKind.CEM:
            for a in plan.actions:
                assert_true(sqrt((a * a).reduce_add()) <= 2.45)
        # Near the end it plans no further than that.
        assert_equal(len(planner.plan(m, start, goal, 2).actions), 2)


def test_evaluations() raises:
    var m = _narrow()
    var rooms = TwoRooms()
    var config = _small(PlannerKind.MPPI)
    config.rounds = 2
    var a = evaluate_planning(m, rooms, config, episodes=2, steps=5, seed=1)
    assert_equal(len(a.distances), 2)
    # The rooms are apart, and 5 steps lead nowhere near the goal.
    assert_true(a.mean_distance() > 0.0)
    assert_true(0.0 <= a.success_rate <= 1.0)
    var b = evaluate_planning(m, rooms, config, episodes=2, steps=5, seed=1)
    assert_equal(a.distances, b.distances)

    rooms.sample_steps = 5
    var head = PositionHead(6, hidden=4)
    var e = evaluate_unroll(m, head, rooms, batches=2, batch_size=3)
    assert_equal(len(e.states), 5)
    assert_equal(e.states[0], 0.0)
    assert_true(e.states[1] > 0.0 and e.positions[0] > 0.0)


def test_errors() raises:
    var m = _narrow()
    var x = Tensor.ones(1, 6).realize()
    var planner = Planner(PlannerConfig())
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = planner.plan(m, x, x, 0)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = planner.costs(m, x, x, List[List[Vec2]]())
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = fit_elites([[Vec2(0.0)]], [1.0], PlannerConfig())
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = PlannerKind.named("gradient")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
