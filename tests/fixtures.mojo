"""What PyTorch computed (`tools/gen_torch_fixtures.py`), and comparison
with it."""

from minigrad import Tensor
from minigrad.safetensors import safe_load
from mojepa import StateDict


def vector(values: List[Float64]) -> Tensor:
    """A `float32` vector (`Tensor([...])` is ambiguous in Mojo 1.4)."""
    return Tensor(values)


def has_gpu() -> Bool:
    """Whether there is a GPU to test; if not, says why."""
    try:
        _ = Tensor.ones(1).to("CUDA")
        return True
    except e:
        print("skipped:", e)
        return False


def check_near(got: Float64, expected: Float64, what: String) raises:
    """Checks a number from the GPU against the CPU's, up to the rounding
    that a few steps of training magnify."""
    if not abs(got - expected) <= 1e-3 * abs(expected):
        raise Error(t"{what}: GPU {got}, CPU {expected}")


struct Case(Movable):
    """The tensors named `name/...` in the fixtures."""

    var name: String
    var all: Dict[String, Tensor]

    def __init__(out self, name: String) raises:
        self.name = name
        self.all = safe_load("tests/data/torch.safetensors")

    def __getitem__(self, key: String) raises -> Tensor:
        var full = String(t"{self.name}/{key}")
        var t = self.all.get(full)
        if not t:
            raise Error(t"no fixture {full}")
        return t.value()

    def input(self, key: String) raises -> Tensor:
        """An input that takes a gradient."""
        return self[key].requires_grad_()

    def close(self, got: Tensor, key: String, atol: Float64 = 2e-6) raises:
        """Checks `got` against a fixture, to `atol` plus 1e-5 of the
        value."""
        assert_close(got, self[key], String(t"{self.name}/{key}"), atol)

    def backward(self, y: Tensor, atol: Float64 = 2e-6) raises:
        """Differentiates `(y * cot).sum()`, as the fixtures did, then
        checks `y`."""
        (y * self["cot"]).sum().backward()
        self.close(y, "out", atol)

    def fill(self, state: StateDict) raises:
        """Gives a layer the parameters PyTorch's had."""
        for i in range(len(state)):
            var key = String(t"p.{state.names[i]}")
            _ = state.tensors[i].assign(self[key])


def assert_close(
    got: Tensor, expected: Tensor, what: String, atol: Float64
) raises:
    """Checks shape and values, to `atol` plus 1e-5 of the value."""
    if got.shape() != expected.shape():
        raise Error(t"{what}: shape {got.shape()}, not {expected.shape()}")
    var a = got.tolist()
    var b = expected.tolist()
    for i in range(len(b)):
        # Written so that a NaN fails.
        if not (abs(a[i] - b[i]) <= atol + 1e-5 * abs(b[i])):
            raise Error(t"{what}[{i}]: got {a[i]}, PyTorch has {b[i]}")


def prepare(c: Case, state: StateDict) raises:
    """Gives a model PyTorch's parameters, and turns on gradients."""
    c.fill(state)
    for t in state.tensors:
        if t.cell[].requires_grad == -1:
            _ = t.requires_grad_()


def near(c: Case, got: Tensor, key: String, atol: Float64 = 5e-5) raises:
    """Checks a gradient to `atol` plus 3e-5 of its largest entry.

    A gradient that passed through the whole network has that much
    rounding error in every entry, small ones included: PyTorch's own
    differ from its `float64` ones by up to 1e-5.
    """
    var largest = c[key].abs().max().item()
    # Biases before a normalization have a gradient of 0, up to rounding.
    c.close(got, key, atol + 3e-5 * largest)


def check_state(c: Case, state: StateDict, atol: Float64 = 5e-5) raises:
    """Checks the gradient of every parameter as `near()` does, and every
    running estimate."""
    for i in range(len(state)):
        ref name = state.names[i]
        ref t = state.tensors[i]
        if t.requires_grad():
            near(c, t.grad(), String(t"dp.{name}"), atol)
        else:
            c.close(t, String(t"after.{name}"), 1e-6)
