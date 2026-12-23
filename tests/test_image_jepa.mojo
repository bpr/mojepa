"""`image_jepa`'s model and optimizer against PyTorch, and a short
training run. The networks are narrow, to keep the fixtures small."""

from std.math import sqrt
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from fixtures import Case
from minigrad import Tensor, graph
from mojepa import ImageSSL, ResNet18, StateDict, VICRegLoss, eval_mode
from mojepa.optim import LARS, ParamGroup


def _prepare(c: Case, state: StateDict) raises:
    """Gives a model PyTorch's parameters, and turns on gradients."""
    c.fill(state)
    for t in state.tensors:
        if t.cell[].requires_grad == -1:
            _ = t.requires_grad_()


def _near(c: Case, got: Tensor, key: String) raises:
    """Checks a gradient to 3e-5 of its largest entry.

    A gradient that passed through the whole network has that much
    rounding error in every entry, small ones included: PyTorch's own
    differ from its `float64` ones by up to 1e-5.
    """
    var largest = c[key].abs().max().item()
    # Biases before a normalization have a gradient of 0, up to rounding.
    c.close(got, key, 5e-5 + 3e-5 * largest)


def _check_state(c: Case, state: StateDict) raises:
    """Checks the gradient of every parameter, and every running
    estimate."""
    for i in range(len(state)):
        ref name = state.names[i]
        ref t = state.tensors[i]
        if t.requires_grad():
            _near(c, t.grad(), String(t"dp.{name}"))
        else:
            c.close(t, String(t"after.{name}"), 1e-6)


def test_resnet18() raises:
    Tensor.train()
    var c = Case("resnet18")
    var m = ResNet18(width=4)
    assert_equal(m.features_dim(), 32)
    var state = StateDict()
    state.add("", m)
    _prepare(c, state)
    var x = c.input("x0")
    c.backward(m(x), 5e-6)
    _near(c, x.grad(), "d_x0")
    _check_state(c, state)
    with eval_mode():
        c.close(m(c["x0"]), "eval", 5e-6)


def test_image_ssl_with_two_views() raises:
    Tensor.train()
    var c = Case("image_ssl")
    var m = ImageSSL(ResNet18(width=4), 24, 16)
    var state = StateDict()
    state.add("", m)
    _prepare(c, state)
    var a = c.input("x0")
    var b = c.input("x1")
    var y = Tensor.cat([m(a).projections, m(b).projections], 0)
    c.backward(y, 1e-5)
    _near(c, a.grad(), "d_x0")
    _near(c, b.grad(), "d_x1")
    _check_state(c, state)


def test_without_projector() raises:
    var m = ImageSSL(ResNet18(width=2), use_projector=False)
    var y = m(Tensor.ones(2, 3, 8, 8))
    assert_equal(y.projections.shape(), [2, 16])
    assert_equal(y.projections.tolist(), y.features.tolist())


def test_full_size() raises:
    var m = ResNet18()
    assert_equal(m.features_dim(), 512)
    var n = 0
    for p in m.parameters():
        if p.cell[].requires_grad != 0:
            n += p.numel()
    assert_equal(n, 11168832)  # PyTorch's count
    # kaiming_normal_: variance 2 / (512 * 9) in the last convolution.
    ref w = m.blocks[7].conv2.weight
    var want = sqrt(2.0 / (512.0 * 9.0))
    assert_true(abs(w.std().item() / want - 1.0) < 0.01)


def _check_lars(name: String, momentum: Float64) raises:
    var c = Case("lars")
    var ps = List[Tensor]()
    for k in range(5):
        ps.append(c[String(t"p{k}")])
    var opt = LARS(
        [
            ParamGroup([ps[0], ps[1], ps[2]], 0.0, 0.1),
            ParamGroup([ps[3], ps[4]], 0.0, 1e-4),
        ],
        momentum=momentum,
    )
    for i in range(5):
        opt.zero_grad()
        var loss = (ps[0] * c["g0"].select(0, i)).sum()
        for k in range(1, 5):
            loss = loss + (ps[k] * c[String(t"g{k}")].select(0, i)).sum()
        loss.backward()
        opt.set_lr(0, 0.02 * Float64(1 + i))
        opt.set_lr(1, 0.01 * Float64(1 + i))
        opt.step()
        for k in range(5):
            c.close(ps[k], String(t"{name}/p{k}_{i}"), 1e-6)


def test_lars() raises:
    _check_lars("momentum", 0.9)
    _check_lars("plain", 0.0)


def test_lars_at_rate_zero() raises:
    var p = Tensor.ones(2, 2).contiguous()
    var opt = LARS([ParamGroup([p], 0.0)])
    p.square().sum().backward()
    opt.step()
    assert_equal(p.tolist(), [1.0, 1.0, 1.0, 1.0])


def test_training() raises:
    """The loss falls, only the first steps plan, and the state can be
    saved."""
    Tensor.train()
    Tensor.manual_seed(3)
    var m = ImageSSL(ResNet18(width=4), 32, 32)
    var opt = LARS([ParamGroup(m.parameters(), 0.3, 1e-4)])
    var loss_fn = VICRegLoss(cov_coeff=80.0)
    var x = Tensor.randn(16, 3, 12, 12).realize()
    var first = 0.0
    var last = 0.0
    var hits = 0
    var schedules = 0
    for i in range(30):
        if i == 4:
            hits = graph()[].stats.schedule_hits
            schedules = graph()[].stats.schedules
        # Schedules change the rate every step.
        opt.set_lr(0, 0.3 - 0.001 * Float64(i))
        var a = (x + Tensor.randn(16, 3, 12, 12) * 0.1).realize()
        var b = (x + Tensor.randn(16, 3, 12, 12) * 0.1).realize()
        opt.zero_grad()
        var terms = loss_fn(m(a).projections, m(b).projections)
        terms.loss.backward()
        opt.step([terms.loss])
        last = terms.loss.item()
        if i == 0:
            first = last
    assert_true(last < 0.8 * first, String(t"{first} to {last}"))
    assert_equal(
        graph()[].stats.schedule_hits - hits,
        graph()[].stats.schedules - schedules,
    )
    var state = StateDict()
    state.add("model", m)
    state.add("optimizer", opt)
    assert_true("model.backbone.backbone.layer4.1.bn2.running_var" in state)
    assert_true("model.projector.6.bias" in state)
    assert_true("optimizer.momentum_buffer.0" in state)


def test_errors() raises:
    with assert_raises(contains="conv of input"):
        _ = ResNet18(width=2)(Tensor.ones(1, 1, 8, 8))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
