"""The vision transformer against torchvision's. The one compared is small,
to keep the fixtures small."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor
from minigrad.errors import TensorError
from mojepa import StateDict, VisionTransformer, vit_b, vit_s
from mojepa.nn import MultiheadAttention
from fixtures import Case


def _check(c: Case, state: StateDict, x: Tensor, y: Tensor) raises:
    """Checks the output `y` for the input `x`, and every gradient."""
    c.backward(y, 5e-6)
    c.close(x.grad(), "d_x0", 1e-5)
    for i in range(len(state)):
        var key = String(t"dp.{state.names[i]}")
        c.close(state.tensors[i].grad(), key, 1e-5)


def _load(c: Case, state: StateDict) raises:
    """Gives a model PyTorch's parameters, and turns on gradients."""
    c.fill(state)
    for t in state.tensors:
        _ = t.requires_grad_()


def test_attention() raises:
    var c = Case("attention")
    var m = MultiheadAttention(12, 3)
    var state = StateDict()
    state.add("", m)
    assert_equal(len(state), 4)
    _load(c, state)
    var x = c.input("x0")
    _check(c, state, x, m(x))


def test_vit() raises:
    var c = Case("vit")
    var m = VisionTransformer(12, 4, 2, 3, 12, 24)
    assert_equal(m.features_dim(), 12)
    var state = StateDict()
    state.add("", m)
    assert_equal(len(state), len(m.parameters()))
    _load(c, state)
    var x = c.input("x0")
    _check(c, state, x, m(x))


def _count(m: VisionTransformer) raises -> Int:
    var n = 0
    for p in m.parameters():
        n += p.numel()
    return n


def _check_std(t: Tensor, expected: Float64) raises:
    var std = t.std().item()
    assert_true(abs(std / expected - 1.0) < 0.05, String(t"{std} {expected}"))


def test_full_sizes() raises:
    var s = vit_s()
    assert_equal(s.features_dim(), 384)
    assert_equal(_count(s), 21375360)  # PyTorch's counts
    var b = vit_b()
    assert_equal(b.features_dim(), 768)
    assert_equal(_count(b), 85218048)
    assert_equal(vit_s(patch_size=2).pos_embedding.shape(), [1, 257, 384])

    # The spread of torchvision's weights.
    ref block = b.blocks[11]
    _check_std(b.conv_proj.weight, (1.0 / 192.0) ** 0.5)
    _check_std(b.pos_embedding, 0.02)
    _check_std(
        block.self_attention.in_proj_weight, (2.0 / (4.0 * 768.0)) ** 0.5
    )
    _check_std(
        block.self_attention.out_proj.weight, (1.0 / (3.0 * 768.0)) ** 0.5
    )
    _check_std(block.fc1.weight, (2.0 / (5.0 * 768.0)) ** 0.5)
    _check_std(block.fc2.weight, (2.0 / (5.0 * 768.0)) ** 0.5)
    guard case .some(bias) = block.fc1.bias else:
        raise Error("the layer has no bias")
    _check_std(bias, 1e-6)
    assert_equal(b.class_token.abs().max().item(), 0.0)


def test_errors() raises:
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = vit_s(patch_size=5)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = MultiheadAttention(12, 5)
    var m = VisionTransformer(8, 4, 1, 2, 8, 8)
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = m(Tensor.ones(2, 3, 8, 12))
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = m(Tensor.ones(2, 1, 8, 8))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
