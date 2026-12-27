"""Layers against PyTorch: outputs, and gradients of inputs and
parameters. Includes the layers of `minigrad.nn` that eb_jepa needs."""

from std.math import sqrt
from std.testing import TestSuite, assert_equal, assert_true

from minigrad import Tensor
from minigrad.nn import BatchNorm, Conv2d, LayerNorm, Linear
from mojepa import StateDict, eval_mode
from mojepa.nn import ConvTranspose2d, GRU, init_weights, trunc_normal
from fixtures import Case, prepare


def _check(
    c: Case, y: Tensor, x: Tensor, state: StateDict, atol: Float64
) raises:
    """Checks a layer's output and every gradient."""
    c.backward(y, atol)
    c.close(x.grad(), "d_x0", atol)
    for i in range(len(state)):
        if state.tensors[i].requires_grad():
            c.close(
                state.tensors[i].grad(), String(t"dp.{state.names[i]}"), atol
            )


def test_linear() raises:
    var c = Case("linear")
    var m = Linear(6, 4)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    _check(c, m(x), x, state, 5e-6)


def test_conv_strided() raises:
    var c = Case("conv_strided")
    var m = Conv2d(3, 8, 3, stride=2, padding=1, bias=False)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    _check(c, m(x), x, state, 1e-5)


def test_conv_grouped() raises:
    var c = Case("conv_grouped")
    var m = Conv2d(4, 8, 3, padding=1, groups=4)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    _check(c, m(x), x, state, 1e-5)


def test_conv3d_by_conv2d() raises:
    # minigrad's conv2d takes any number of dimensions; "same" padding of
    # a (1, 3, 3) kernel pads height and width only.
    var c = Case("conv3d")
    var x = c.input("x0")
    var w = c.input("p.weight")
    var b = c.input("p.bias")
    var y = x.pad([0, 0, 0, 0, 0, 0, 1, 1, 1, 1]).conv2d(w, b)
    c.backward(y, 1e-5)
    c.close(x.grad(), "d_x0", 1e-5)
    c.close(w.grad(), "dp.weight", 2e-5)
    c.close(b.grad(), "dp.bias", 2e-5)


def _check_batch_norm(name: String, features: Int) raises:
    var c = Case(name)
    var m = BatchNorm(features)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    _check(c, m(x), x, state, 1e-5)
    c.close(m.running_mean, "after.running_mean")
    c.close(m.running_var, "after.running_var")


def test_batch_norm() raises:
    Tensor.train()
    _check_batch_norm("bn1d", 6)
    _check_batch_norm("bn2d", 3)
    with eval_mode():
        _check_batch_norm("bn2d_eval", 3)
    assert_true(Tensor.training())


def test_layer_norm() raises:
    var c = Case("layernorm")
    var m = LayerNorm(7)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    _check(c, m(x), x, state, 1e-5)


def test_conv_transpose() raises:
    var c = Case("convt")
    var m = ConvTranspose2d(6, 3, 2, 2)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    _check(c, m(x), x, state, 1e-5)


def test_gru() raises:
    var c = Case("gru")
    var m = GRU(3, 5)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    var h = c.input("x1")
    _check(c, m(x, h.select(0, 0)), x, state, 5e-6)
    c.close(h.grad(), "d_x1", 5e-6)


def test_gru_many_inputs() raises:
    """More inputs take a matrix product. Every input twice, with half the
    weight, is the same as before."""
    var c = Case("gru")
    var m = GRU(3, 5)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    var h = c.input("x1").select(0, 0)
    var twice = m.copy()
    twice.weight_ih = Tensor.cat([m.weight_ih * 0.5, m.weight_ih * 0.5], 1)
    var out = twice(Tensor.cat([x, x], 2), h)
    var got = out.tolist()
    var expected = m(x, h).tolist()
    assert_equal(len(got), len(expected))
    for i in range(len(got)):
        assert_true(abs(got[i] - expected[i]) < 1e-6)


def test_trunc_normal() raises:
    Tensor.manual_seed(1)
    var wide = trunc_normal([20000], std=0.02).tolist()
    var narrow = trunc_normal([20000], std=1.0, limit=1.0).tolist()
    var sum = 0.0
    var sum_wide = 0.0
    for i in range(20000):
        assert_true(abs(narrow[i]) <= 1.0)
        sum += narrow[i] * narrow[i]
        sum_wide += wide[i] * wide[i]
    # The standard deviation of a normal truncated at one is 0.5396.
    assert_true(abs(sqrt(sum / 20000) - 0.5396) < 0.01)
    assert_true(abs(sqrt(sum_wide / 20000) - 0.02) < 0.0005)


def test_init_weights_keeps_layers_trainable() raises:
    var m = Linear(3, 2)
    for p in m.parameters():
        _ = p.requires_grad_()
    init_weights(m)
    m(Tensor.ones(4, 3)).sum().backward()
    guard case .some(bias) = m.bias else:
        raise Error("the layer has no bias")
    assert_equal(bias.tolist(), [0.0, 0.0])
    assert_equal(bias.grad().tolist(), [4.0, 4.0])
    assert_true(m.weight.has_grad())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
