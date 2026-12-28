"""Checkpoints, evaluation modes, and `rearrange`."""

from std.os.path import exists
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import DT, Tensor
from minigrad.errors import TensorError, TensorErrorKind
from minigrad.nn import BatchNorm, Conv2d, Linear, Module, collect
from minigrad.safetensors import safe_load
from mojepa import StateDict, Stateful, eval_mode, mse_loss, no_grad, rearrange
from mojepa.nn import GRU
from mojepa.optim import AdamW, ParamGroup
from mojepa.schedulers import CosineWithWarmup
from mojepa.state import join
from fixtures import Case, vector


struct Net(Module, Stateful):
    var conv: Conv2d
    var norm: BatchNorm
    var head: Linear

    def __init__(out self) raises TensorError:
        self.conv = Conv2d(2, 4, 3, padding=1, bias=False)
        self.norm = BatchNorm(4)
        self.head = Linear(4, 3)

    def __call__(self, x: Tensor) raises -> Tensor:
        return self.head(self.norm(self.conv(x)).relu().mean(2, 3))

    def parameters(self) -> List[Tensor]:
        return collect(self.conv, self.norm, self.head)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        state.add(join(prefix, "conv"), self.conv)
        state.add(join(prefix, "norm"), self.norm)
        state.add(join(prefix, "head"), self.head)


struct Run(Movable):
    """A training run that can be saved and resumed."""

    var net: Net
    var opt: AdamW
    var schedule: CosineWithWarmup

    def __init__(out self) raises TensorError:
        self.net = Net()
        self.opt = AdamW([ParamGroup(self.net.parameters(), 1e-2, 1e-2)])
        self.schedule = CosineWithWarmup(self.opt, 20)

    def state(self) raises TensorError -> StateDict:
        var out = StateDict()
        out.add("net", self.net)
        out.add("opt", self.opt)
        out.add("schedule", self.schedule)
        return out^

    def step(mut self, x: Tensor, y: Tensor) raises -> Float64:
        self.opt.zero_grad()
        var loss = mse_loss(self.net(x), y)
        loss.backward()
        self.opt.step([loss])
        self.schedule.step(self.opt)
        return loss.item()


def test_resumed_run_continues_exactly() raises:
    Tensor.train()
    Tensor.manual_seed(3)
    var x = Tensor.randn(8, 2, 5, 5).realize()
    var y = Tensor.randn(8, 3).realize()
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/run.safetensors")
        var a = Run()
        for _ in range(4):
            _ = a.step(x, y)
        a.state().save(path)
        a.state().save(path)  # replaces the first
        assert_true(not exists(String(t"{path}.partial")))
        var b = Run()
        b.state().load(path)
        b.schedule.apply(b.opt)
        for _ in range(4):
            assert_equal(a.step(x, y), b.step(x, y))
        var sa = a.state()
        var sb = b.state()
        for i in range(len(sa)):
            assert_equal(sa.tensors[i].tolist(), sb.tensors[i].tolist())


def test_names_are_pytorchs() raises:
    var state = StateDict()
    state.add("net", Net())
    state.add("rnn", GRU(2, 3))
    var expected: List[String] = [
        "net.conv.weight",
        "net.norm.weight",
        "net.norm.bias",
        "net.norm.running_mean",
        "net.norm.running_var",
        "net.head.weight",
        "net.head.bias",
        "rnn.weight_ih_l0",
        "rnn.weight_hh_l0",
        "rnn.bias_ih_l0",
        "rnn.bias_hh_l0",
    ]
    assert_equal(state.names, expected)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        state.add("net", Net())


def test_save_round_trip() raises:
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/t.safetensors")
        var state = StateDict()
        # A name to escape, a view that is not in row-major order, a
        # constant, a scalar, and an odd number of bytes before a float.
        state.add('a "b\\', vector([1.0, 2.0, 3.0]))
        state.add("bytes", vector([1.0, 2.0, 3.0]).cast(DT.uint8))
        state.add("view", Tensor.arange(6).reshape(2, 3).permute(1, 0))
        state.add("ones", Tensor.ones(2, 2))
        state.add("double", Tensor.from_list([0.1], [], DT.float64))
        state.save(path)
        var back = safe_load(path)
        assert_equal(len(back), 5)
        for i in range(5):
            ref t = back[state.names[i]]
            assert_equal(t.shape(), state.tensors[i].shape())
            assert_true(t.dtype() == state.tensors[i].dtype())
            assert_equal(t.tolist(), state.tensors[i].tolist())
        var half = StateDict()
        half.add("h", Tensor.ones(2).cast(DT.bfloat16))
        with assert_raises(check=lambda (e: TensorError): e.kind == .dtype):
            half.save(path)
        assert_equal(len(safe_load(path)), 5)  # the old file survives


def test_load_changes_all_or_nothing() raises:
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/t.safetensors")
        var saved = StateDict()
        saved.add("a", vector([1.0, 2.0]))
        saved.add("b", vector([3.0]))
        saved.save(path)

        var wrong = StateDict()
        wrong.add("a", vector([0.0, 0.0]))
        wrong.add("b", vector([0.0, 0.0]))
        with assert_raises(check=lambda (e: TensorError): e.kind == .format):
            wrong.load(path)
        assert_equal(wrong["a"].tolist(), [0.0, 0.0])

        var fewer = StateDict()
        fewer.add("a", vector([0.0, 0.0]))
        with assert_raises(check=lambda (e: TensorError): e.kind == .format):
            fewer.load(path)
        var other = StateDict()
        other.add("a", vector([0.0, 0.0]))
        other.add("c", vector([7.0]))
        with assert_raises(check=lambda (e: TensorError): e.kind == .format):
            other.load(path)
        other.load(path, strict=False)
        assert_equal(other["a"].tolist(), [1.0, 2.0])
        assert_equal(other["c"].tolist(), [7.0])


def test_no_grad() raises:
    var w = vector([2.0]).requires_grad_()
    var target = no_grad(lambda {imm}: w * 3.0)
    (w * target).sum().backward()
    assert_equal(w.grad().item(), 6.0)  # 12 if it flowed through target


def test_eval_mode_restores_after_an_error() raises:
    Tensor.train()
    try:
        with eval_mode():
            assert_true(not Tensor.training())
            raise Error("inside")
    except e:
        assert_equal(String(e), "inside")
    assert_true(Tensor.training())
    Tensor.train(False)
    with eval_mode():
        pass
    assert_true(not Tensor.training())


def test_rearrange() raises:
    var c = Case("rearrange")
    var x = c["x"]
    var flat = rearrange(x, "b c t h w -> (b t) c h w")
    c.close(flat, "flat", 0.0)
    var back = rearrange(flat, "(b t) c h w -> b c t h w", {"b": 2})
    assert_equal(back.tolist(), x.tolist())
    assert_equal(back.shape(), x.shape())
    c.close(
        rearrange(x, "b c t (h h2) w -> t (w c) (h2 b) h", {"h": 5}),
        "mixed",
        0.0,
    )
    assert_equal(rearrange(x, "b c t h w->b 1 (c t h w)").shape(), [2, 1, 360])


def test_rearrange_errors() raises:
    var x = Tensor.ones(4, 6)
    var bad: List[Tuple[String, TensorErrorKind]] = [
        ("a b", TensorErrorKind.value),
        ("a b c -> a b c", TensorErrorKind.shape),
        ("a b -> a", TensorErrorKind.value),
        ("a b -> a c", TensorErrorKind.value),
        ("a b -> a a b", TensorErrorKind.value),
        ("a a -> a", TensorErrorKind.value),
        ("(a b) c -> a b c", TensorErrorKind.value),
        ("1 b -> b", TensorErrorKind.shape),
        ("(a b -> a b", TensorErrorKind.value),
        ("a ... -> a ...", TensorErrorKind.value),
    ]
    for case_ in bad:
        var kind = case_[1]
        with assert_raises(
            check=lambda (e: TensorError) {imm kind}: e.kind == kind
        ):
            _ = rearrange(x, case_[0])
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = rearrange(x, "(a b) c -> a b c", {"a": 3})
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = rearrange(x, "a b -> b a", {"z": 3})


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
