"""`video_jepa`'s networks and losses against PyTorch. The networks are
narrow, to keep the fixtures small."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor
from minigrad.errors import TensorError
from mojepa import (
    DetHead,
    ImageDecoder,
    MLPProjector,
    StateDict,
    VCLoss,
    VideoJEPA,
    average_precision,
    eval_mode,
)
from fixtures import Case, check_state, near, prepare


def _narrow() raises -> VideoJEPA:
    return VideoJEPA(hidden=2, features=3, predictor_hidden=2)


def test_loss() raises:
    """The loss and its terms, every gradient, and every running estimate,
    on frames whose size does not halve evenly."""
    Tensor.train()
    var c = Case("video")
    var m = _narrow()
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    var t = m.loss(x, steps=3, vc=VCLoss(10.0, 100.0))
    c.backward(
        Tensor.stack([t.loss, t.prediction, t.variance, t.covariance]), 5e-6
    )
    near(c, x.grad(), "d_x0")
    check_state(c, state)


def test_unroll() raises:
    var c = Case("video")
    var m = _narrow()
    var state = StateDict()
    state.add("", m)
    for i in range(len(state)):
        # As the training pass before it left them.
        ref name = state.names[i]
        var kind = "after" if "running" in name else "p"
        var key = String(t"{kind}.{name}")
        _ = state.tensors[i].assign(c[key])
    with eval_mode():
        var states = m.encode(c["x0"].slice(0, 0, 1))
        c.close(Tensor.stack(m.unroll(states, 3)), "eval", 1e-5)


def test_predictions_do_not_see_the_future() raises:
    """A frame's prediction depends only on the frames that `unroll()`
    says."""
    with eval_mode():
        var m = _narrow()
        var states = Tensor.randn(1, 3, 6, 8, 8).realize()
        var before = m.unroll(states, 3)
        for changed in range(6):
            var parts = List[Tensor]()
            for t in range(6):
                var frame = states.slice(2, t, t + 1)
                parts.append(frame + 1.0 if t == changed else frame)
            var after = m.unroll(Tensor.cat(parts, 2), 3)
            for s in range(3):
                for t in range(2, 6):
                    var d = after[s].select(2, t - 2) - before[s].select(
                        2, t - 2
                    )
                    var moved = d.abs().max().item() > 0.0
                    # The two frames before it, as many steps back as there
                    # are, and the true frames 0 and 1.
                    var last = max(t - 1 - s, 1)
                    var first = max(last - 1, 0)
                    if changed > last:
                        assert_true(not moved, String(t"{changed} {s} {t}"))
                    elif changed >= first:
                        assert_true(moved, String(t"{changed} {s} {t}"))


def test_decoder() raises:
    var c = Case("decoder")
    var m = ImageDecoder(3, hidden=4)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    c.backward(m(x))
    near(c, x.grad(), "d_x0")
    check_state(c, state)


def test_detection_head() raises:
    var c = Case("dethead")
    var m = DetHead(3, 4)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    c.backward(m(x))
    near(c, x.grad(), "d_x0")
    check_state(c, state)


def test_average_precision() raises:
    var c = Case("ap")
    var truth = [v > 0.5 for v in c["truth"].tolist()]
    var got = average_precision(c["scores"].tolist(), truth)
    assert_true(abs(got - c["out"].item()) < 1e-12)
    assert_equal(average_precision([0.1, 0.9], [False, True]), 1.0)
    assert_equal(average_precision([0.9, 0.1], [False, True]), 0.5)
    assert_equal(average_precision([0.5, 0.5], [False, True]), 0.5)
    assert_equal(average_precision([0.5, 0.5], [False, False]), 0.0)
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = average_precision([0.5, 0.5], [False])


def test_full_size() raises:
    var m = VideoJEPA()
    var n = 0
    for p in m.parameters():
        if p.cell[].requires_grad != 0:
            n += p.numel()
    assert_equal(n, 2127088)  # PyTorch's count
    assert_equal(len(m.projector.parameters()), 7)
    # Named as in eb_jepa's checkpoints.
    var state = StateDict()
    state.add("", m)
    assert_true("encoder.layer3.shortcut.1.running_mean" in state)
    assert_true("predictor.predictor.bott.shortcut.0.weight" in state)
    assert_true("regularizer.proj.net.3.weight" in state)
    assert_true("regularizer.proj.net.3.bias" not in state)


def test_errors() raises:
    var m = _narrow()
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = m.unroll(Tensor.ones(1, 3, 2, 8, 8), 1)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = m.loss(Tensor.ones(1, 1, 4, 8, 8), 0, VCLoss(1.0, 1.0))
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = MLPProjector([3])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
