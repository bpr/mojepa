"""`ac_video_jepa`'s networks and losses against PyTorch. The networks are
narrow, to keep the fixtures small."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor
from minigrad.errors import TensorError
from mojepa import ActionJEPA, ActionLoss, PositionHead, StateDict, eval_mode
from fixtures import Case, check_state, near, prepare


def _narrow(*, project: Bool) raises -> ActionJEPA:
    return ActionJEPA(
        channels=[2, 3],
        features=4,
        side=11,
        inverse_hidden=5,
        project=project,
    )


def _check_loss(name: String, *, project: Bool) raises:
    """The loss and its terms, every gradient, and every running
    estimate."""
    Tensor.train()
    var c = Case(name)
    var m = _narrow(project=project)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    var actions = c.input("x1")
    var weights = ActionLoss()
    weights.first_only = project
    var t = m.loss(x, actions, steps=3, weights=weights)
    c.backward(
        Tensor.stack(
            [
                t.loss,
                t.prediction,
                t.variance,
                t.covariance,
                t.similarity,
                t.inverse,
            ]
        ),
        5e-6,
    )
    near(c, x.grad(), "d_x0")
    near(c, actions.grad(), "d_x1")
    # The bias before the projector's normalization has a gradient of 0,
    # and PyTorch's `float32` one is off by 3e-4 there.
    check_state(c, state, atol=3e-4 if project else 5e-5)


def test_loss() raises:
    _check_loss("action", project=False)


def test_loss_with_projector_and_first_only() raises:
    _check_loss("action_proj", project=True)


def test_unroll() raises:
    var c = Case("action")
    var m = _narrow(project=False)
    var state = StateDict()
    state.add("", m)
    c.fill(state)
    with eval_mode():
        var states = m.encode(c["x0"])
        c.close(states, "states", 1e-5)
        c.close(m.unroll(states.select(1, 0), c["x1"]), "ahead", 1e-5)


def test_position_head() raises:
    var c = Case("position")
    var m = PositionHead(4, hidden=6)
    var state = StateDict()
    state.add("", m)
    prepare(c, state)
    var x = c.input("x0")
    c.backward(m(x))
    near(c, x.grad(), "d_x0")
    check_state(c, state)


def test_inverse_term_can_be_off() raises:
    Tensor.train()
    var m = _narrow(project=False)
    var weights = ActionLoss()
    weights.idm_coeff = 0.0
    var t = m.loss(
        Tensor.randn(2, 2, 3, 11, 11), Tensor.randn(2, 2, 3), 2, weights
    )
    assert_equal(t.inverse.item(), 0.0)
    for p in m.parameters():
        if p.cell[].requires_grad == -1:
            _ = p.requires_grad_()
    t.loss.backward()
    assert_true(m.rnn.weight_ih.has_grad())
    assert_true(not m.inverse.linear1.weight.has_grad())


def test_full_size() raises:
    var m = ActionJEPA()
    var n = 0
    for p in m.parameters():
        n += p.numel()
    assert_equal(n, 2547378)  # PyTorch's count
    # `final_ln` is shared: an optimizer gets it once, but it is clipped
    # with the encoder and with the predictor.
    assert_equal(len(m.predictor_parameters()), 6)
    assert_equal(len(m.parameters()), 44)
    # Named as in eb_jepa's checkpoints.
    var state = StateDict()
    state.add("", m)
    assert_true("encoder.stack_blocks.2.blocks.1.conv2.bias" in state)
    assert_true("encoder.final_ln.weight" in state)
    assert_true("predictor.rnn.weight_hh_l0" in state)
    assert_true("regularizer.idm_loss_fn.idm.model.4.weight" in state)


def test_errors() raises:
    var m = _narrow(project=False)
    var x = Tensor.ones(1, 2, 3, 11, 11)
    with assert_raises(check=lambda (e: TensorError): e.kind == .index):
        _ = m.loss(x, Tensor.ones(1, 2, 3), 3, ActionLoss())
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = ActionJEPA(channels=List[Int]())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
