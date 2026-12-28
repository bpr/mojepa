"""`mojepa.functional` against PyTorch: values and gradients."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import DT, Tensor, autocast
from minigrad.errors import TensorError
from mojepa import (
    adaptive_avg_pool2d,
    binary_cross_entropy,
    conv_transpose2d,
    erf,
    gelu,
    interpolate_bilinear,
    max_pool2d,
    mse_loss,
)
from fixtures import Case, vector


def test_erf() raises:
    var c = Case("erf")
    var x = c.input("x")
    c.backward(erf(x))
    c.close(x.grad(), "d_x")


def test_erf_gradient_at_zero() raises:
    var x = vector([0.0]).requires_grad_()
    erf(x).sum().backward()
    assert_true(abs(x.grad().item() - 1.1283791670955126) < 1e-5)


def test_gelu() raises:
    var c = Case("gelu")
    var x = c.input("x")
    c.backward(gelu(x))
    c.close(x.grad(), "d_x", 4e-6)


def test_16_bits() raises:
    """In 16 bits, a function rounds its result only."""
    var x = (Tensor.randn(300) * 2.0).cast(DT.bfloat16).realize()
    var wide = x.float().contiguous().realize()
    var y = gelu(x)
    assert_true(y.dtype() == DT.bfloat16)
    assert_equal(y.tolist(), gelu(wide).cast(DT.bfloat16).tolist())
    var loss = mse_loss(x, y)
    assert_true(loss.dtype() == DT.float32)
    assert_equal(loss.item(), mse_loss(wide, y.float()).item())
    with autocast():
        var up = conv_transpose2d(
            Tensor.randn(2, 3, 4, 4),
            Tensor.randn(3, 5, 2, 2),
            Tensor.ones(5),
            stride=2,
        )
        assert_true(up.dtype() == DT.bfloat16)


def test_mse_loss() raises:
    var c = Case("mse")
    var a = c.input("a")
    var b = c.input("b")
    c.backward(mse_loss(a, b))
    c.close(a.grad(), "d_a")
    c.close(b.grad(), "d_b")
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = mse_loss(Tensor.ones(3, 1), Tensor.ones(3))


def test_binary_cross_entropy() raises:
    var c = Case("bce")
    var p = c.input("p")
    var y = c.input("y")
    c.backward(binary_cross_entropy(p, y))
    c.close(p.grad(), "d_p")
    c.close(y.grad(), "d_y")


def test_binary_cross_entropy_at_the_ends() raises:
    var p = vector([0.0, 1.0, 0.0, 1.0]).requires_grad_()
    var loss = binary_cross_entropy(p, vector([0.0, 1.0, 1.0, 0.0]))
    loss.backward()
    assert_equal(loss.item(), 50.0)  # (0 + 0 + 100 + 100) / 4
    for g in p.grad().tolist():
        assert_true(abs(g) < 1e30)  # neither NaN nor infinite


def test_max_pool_padding_never_wins() raises:
    var c = Case("max_pool")
    var x = c.input("x")
    c.backward(max_pool2d(x, 3, 2, 1))
    c.close(x.grad(), "d_x")
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = max_pool2d(x, 3, 2, 2)


def test_adaptive_avg_pool() raises:
    var sizes: List[Tuple[Int, Int]] = [(1, 1), (8, 8), (3, 5)]
    for size in sizes:
        var c = Case(String(t"adaptive_{size[0]}_{size[1]}"))
        var x = c.input("x")
        c.backward(adaptive_avg_pool2d(x, size[0], size[1]))
        c.close(x.grad(), "d_x")


def test_interpolate_bilinear() raises:
    var sizes: List[Tuple[Int, Int]] = [(9, 7), (17, 23), (4, 3)]
    for size in sizes:
        var c = Case(String(t"bilinear_{size[0]}_{size[1]}"))
        var x = c.input("x")
        c.backward(interpolate_bilinear(x, size[0], size[1]))
        c.close(x.grad(), "d_x")


def _check_conv_transpose(k: Int, s: Int, p: Int, op: Int) raises:
    var c = Case(String(t"convt_{k}_{s}_{p}_{op}"))
    var x = c.input("x")
    var w = c.input("w")
    var b = c.input("b")
    c.backward(conv_transpose2d(x, w, b, s, p, op), 5e-6)
    c.close(x.grad(), "d_x", 5e-6)
    c.close(w.grad(), "d_w", 1e-5)
    c.close(b.grad(), "d_b", 1e-5)


def test_conv_transpose() raises:
    _check_conv_transpose(2, 2, 0, 0)  # the one-product path
    _check_conv_transpose(3, 2, 1, 1)
    _check_conv_transpose(4, 2, 1, 0)
    _check_conv_transpose(3, 1, 0, 0)
    _check_conv_transpose(2, 3, 0, 0)  # gaps between windows


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
