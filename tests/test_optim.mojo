"""Optimizers, clipping, and schedules against PyTorch, and the plan
cache they are designed for."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor, graph
from minigrad.errors import TensorError
from minigrad.nn import BatchNorm, Linear, collect
from mojepa import mse_loss
from mojepa.optim import AdamW, Optimizer, ParamGroup, SGD, clip_grad_norm
from mojepa.schedulers import CosineWithWarmup, WarmupCosineScheduler
from fixtures import Case


def _groups(a: Tensor, b: Tensor) -> List[ParamGroup]:
    return [ParamGroup([a], 1e-2, 0.1), ParamGroup([b], 1e-3)]


def _set_gradients(c: Case, a: Tensor, b: Tensor, i: Int) raises:
    """Gives `a` and `b` the fixtures' gradients of step `i`."""
    a.zero_grad()
    b.zero_grad()
    var loss = (a * c["ga"].select(0, i)).sum() + (
        b * c["gb"].select(0, i)
    ).sum()
    loss.backward()


def _follow[
    O: Optimizer
](c: Case, name: String, i: Int, mut opt: O, a: Tensor, b: Tensor) raises:
    """Prepares step `i` of PyTorch's run."""
    _set_gradients(c, a, b, i)
    opt.set_lr(0, 1e-2 * Float64(1 + i))
    opt.set_lr(1, 1e-3 * Float64(1 + i))


def _compare(c: Case, name: String, i: Int, a: Tensor, b: Tensor) raises:
    c.close(a, String(t"{name}/a{i}"), 1e-6)
    c.close(b, String(t"{name}/b{i}"), 1e-6)


def test_adamw() raises:
    var c = Case("optim")
    var a = c["a0"]
    var b = c["b0"]
    var opt = AdamW(_groups(a, b))
    for i in range(6):
        _follow(c, "adamw", i, opt, a, b)
        opt.step()
        _compare(c, "adamw", i, a, b)


def test_adamw_with_clipping() raises:
    var c = Case("optim")
    var a = c["a0"]
    var b = c["b0"]
    var opt = AdamW(_groups(a, b))
    var norms = c["adamw_clip/norms"].tolist()
    for i in range(6):
        _follow(c, "adamw_clip", i, opt, a, b)
        var norm = clip_grad_norm([a, b], 3.5)
        opt.step([norm])
        assert_true(abs(norm.item() - norms[i]) < 1e-5)
        _compare(c, "adamw_clip", i, a, b)
    with assert_raises(check=lambda (e: TensorError): e.kind == .state):
        opt.zero_grad()
        _ = clip_grad_norm([a, b], 1.0)


def _check_sgd(name: String, momentum: Float64, nesterov: Bool) raises:
    var c = Case("optim")
    var a = c["a0"]
    var b = c["b0"]
    var opt = SGD(_groups(a, b), momentum, nesterov)
    for i in range(6):
        _follow(c, name, i, opt, a, b)
        opt.step()
        _compare(c, name, i, a, b)


def test_sgd() raises:
    _check_sgd("sgd", 0.0, False)
    _check_sgd("sgd_momentum", 0.9, False)
    _check_sgd("sgd_nesterov", 0.9, True)


def test_cosine_with_warmup() raises:
    var c = Case("sched")
    var expected = c["cosine_with_warmup"].tolist()
    var a = Tensor.ones(1).contiguous()
    var b = Tensor.ones(1).contiguous()
    var opt = AdamW([ParamGroup([a], 1e-3), ParamGroup([b], 2e-2)])
    var schedule = CosineWithWarmup(opt, 50)
    for i in range(len(expected) // 2):  # five steps past the end
        for g in range(2):
            var want = expected[2 * i + g]
            assert_true(abs(opt.lr(g) - want) <= 1e-9 * want, String(i))
        schedule.step(opt)


def test_warmup_cosine() raises:
    var expected = Case("sched")["warmup_cosine"].tolist()
    var a = Tensor.ones(1).contiguous()
    var opt = SGD([ParamGroup([a], 1.0)])
    var schedule = WarmupCosineScheduler(10, 40, 0.3, 1e-4)
    for epoch in range(40):
        schedule.step(opt, epoch)
        # eb_jepa takes pi as 3.14159, and the cosine in float32.
        assert_true(abs(opt.lr(0) - expected[epoch]) < 1e-6)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = WarmupCosineScheduler(1, 40, 0.3)


def test_a_schedule_keeps_the_plan() raises:
    """Learning rates change every step; only the first steps plan."""
    Tensor.train()
    var l1 = Linear(8, 16)
    var norm = BatchNorm(16)
    var l2 = Linear(16, 2)
    var params = collect(l1, norm, l2)
    var opt = AdamW([ParamGroup(params.copy(), 1e-2, 1e-4)])
    var schedule = CosineWithWarmup(opt, 60)
    var x = Tensor.randn(32, 8).realize()
    var y = x.slice(1, 0, 2).contiguous().realize()
    var first = 0.0
    var last = 0.0
    var hits = 0
    var plans = 0
    for i in range(60):
        if i == 3:
            hits = graph()[].stats.schedule_hits
            plans = graph()[].stats.schedules
        opt.zero_grad()
        var loss = mse_loss(l2(norm(l1(x)).relu()), y)
        loss.backward()
        _ = clip_grad_norm(params, 1.0)
        opt.step([loss])
        schedule.step(opt)
        last = loss.item()
        if i == 0:
            first = last
    assert_true(last < 0.2 * first, String(t"loss {first} to {last}"))
    var steps = graph()[].stats.schedules - plans
    assert_true(steps >= 57)
    assert_equal(graph()[].stats.schedule_hits - hits, steps)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
