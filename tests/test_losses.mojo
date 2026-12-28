"""`mojepa.losses` against eb_jepa's losses in PyTorch, and what the
losses are for: embeddings do not collapse."""

from std.math import sqrt
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor, graph
from minigrad.errors import TensorError
from mojepa import BCS, StateDict, VICRegLoss
from mojepa.losses import (
    covariance_loss,
    epps_pulley,
    hinge_std_loss,
    random_directions,
)
from mojepa.optim import AdamW, ParamGroup
from fixtures import Case


def _batches() -> List[String]:
    return ["scaled", "collapsed", "wide"]


def test_hinge_std_loss() raises:
    for batch in _batches():
        var c = Case(String(t"std_{batch}"))
        var x = c.input("x")
        c.backward(hinge_std_loss(x), 1e-6)
        c.close(x.grad(), "d_x", 1e-7)


def test_covariance_loss() raises:
    for batch in _batches():
        var c = Case(String(t"cov_{batch}"))
        var x = c.input("x")
        # Of the collapsed batch, about 1e-13.
        c.backward(covariance_loss(x), 1e-17)
        c.close(x.grad(), "d_x", 1e-7)


def test_epps_pulley() raises:
    for batch in _batches():
        var c = Case(String(t"epps_{batch}"))
        var x = c.input("x")
        c.backward(epps_pulley(x), 1e-6)
        c.close(x.grad(), "d_x", 1e-7)


def test_epps_pulley_tells_normal_samples() raises:
    Tensor.manual_seed(2)
    var normal = Tensor.randn(20000, 1)
    var uniform = (Tensor.rand(20000, 1) - 0.5) * sqrt(12.0)
    var near = epps_pulley(normal).item()
    # Of the same mean and variance: only the shape differs.
    var far = epps_pulley(uniform).item()
    assert_true(near < 5e-4, String(near))
    assert_true(far > 5 * near, String(t"{far} and {near}"))


def test_vicreg() raises:
    for batch in _batches():
        var c = Case(String(t"vicreg_{batch}"))
        var z1 = c.input("z1")
        var z2 = c.input("z2")
        var terms = VICRegLoss(std_coeff=1.0, cov_coeff=80.0)(z1, z2)
        c.backward(terms.loss, 1e-6)
        c.close(z1.grad(), "d_z1", 1e-6)
        c.close(z2.grad(), "d_z2", 1e-6)
        var sum = (
            terms.invariance.item()
            + terms.variance.item()
            + 80.0 * terms.covariance.item()
        )
        assert_true(abs(sum - terms.loss.item()) < 1e-5 * (1.0 + sum))


def test_bcs() raises:
    for batch in _batches():
        var c = Case(String(t"bcs_{batch}"))
        var z1 = c.input("z1")
        var z2 = c.input("z2")
        var directions = Case(String(t"loss_{batch}"))["A"]
        var terms = BCS(24, 10.0).along(z1, z2, directions)
        c.backward(terms.loss, 1e-6)
        c.close(z1.grad(), "d_z1", 1e-6)
        c.close(z2.grad(), "d_z2", 1e-6)


def test_random_directions() raises:
    Tensor.manual_seed(7)
    var expected = Tensor.rand(3).tolist()
    Tensor.manual_seed(7)
    var a = random_directions(5, 400, seed=1)
    assert_equal(Tensor.rand(3).tolist(), expected)  # undisturbed
    assert_equal(a.tolist(), random_directions(5, 400, seed=1).tolist())
    var norms = a.square().sum(0).tolist()
    for n in norms:
        assert_true(abs(n - 1.0) < 1e-6)
    # Uniform on the sphere: the mean of v v^T is I / 5.
    var second = (a.dot(a.transpose()) * (1.0 / 400)).tolist()
    for i in range(25):
        var want = 0.2 if i % 6 == 0 else 0.0
        assert_true(abs(second[i] - want) < 0.05)
    assert_true(a.tolist() != random_directions(5, 400, seed=2).tolist())


def test_bcs_repeats_and_resumes() raises:
    Tensor.manual_seed(4)
    var z1 = Tensor.randn(16, 6).realize()
    var z2 = Tensor.randn(16, 6).realize()
    var a = BCS(8)
    var b = BCS(8)
    var first = a(z1, z2).loss.item()
    var second = a(z1, z2).loss.item()
    assert_true(first != second)  # new directions every call
    assert_equal(b(z1, z2).loss.item(), first)
    var saved = StateDict()
    saved.add("loss", a)
    assert_equal(saved["loss.step"].item(), 2.0)


def _std(z: Tensor) raises -> Float64:
    """The mean standard deviation of the features."""
    return z.std(0).mean().item()


def _train(use_vicreg: Bool, normal: Bool) raises -> Float64:
    """Optimizes two nearly collapsed embeddings directly, and returns how
    much they vary afterwards. Without `normal`, only by the invariance
    term."""
    Tensor.manual_seed(5)
    var z1 = (Tensor.randn(64, 8) * 0.05).realize()
    var z2 = (Tensor.randn(64, 8) * 0.05).realize()
    var opt = AdamW([ParamGroup([z1, z2], 0.02)])
    var vicreg = VICRegLoss()
    var bcs = BCS(64)
    var hits = 0
    var schedules = 0
    for i in range(300):
        if i == 5:
            hits = graph()[].stats.schedule_hits
            schedules = graph()[].stats.schedules
        opt.zero_grad()
        var loss: Tensor
        if use_vicreg:
            var terms = vicreg(z1, z2)
            loss = terms.loss if normal else terms.invariance
        else:
            var terms = bcs(z1, z2)
            loss = terms.loss if normal else terms.invariance
        loss.backward()
        opt.step([loss])
    # New directions every step, but no new plan.
    assert_equal(
        graph()[].stats.schedule_hits - hits,
        graph()[].stats.schedules - schedules,
    )
    assert_true((z1 - z2).square().mean().item() < 0.01)
    return _std(z1)


def test_the_losses_prevent_collapse() raises:
    assert_true(_train(True, False) < 0.06)
    var vicreg = _train(True, True)
    assert_true(0.9 < vicreg < 1.3, String(vicreg))
    var bcs = _train(False, True)
    assert_true(0.8 < bcs < 1.3, String(bcs))


def test_errors() raises:
    var z = Tensor.ones(4, 3)
    var bcs = BCS(4)
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = covariance_loss(Tensor.ones(4, 1))
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = hinge_std_loss(Tensor.ones(1, 3))
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = VICRegLoss()(z, Tensor.ones(4, 2))
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = bcs(z, Tensor.ones(5, 3))
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = bcs(Tensor.ones(4), Tensor.ones(4))
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = BCS(0)
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = epps_pulley(z, points=1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
