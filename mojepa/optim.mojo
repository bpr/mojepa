"""Optimizers with parameter groups (`mojepa.optim`).

minigrad's optimizers put the learning rate into the graph as a constant.
A schedule changes it every step, and minigrad then plans every step anew
and keeps each plan. Here the numbers that change from step to step enter
the graph as tensors, so all steps share one plan.

Each optimizer takes `ParamGroup`s, computes what PyTorch's of the same
name computes, and saves its state with a `StateDict`. A step reads those
numbers on the host, so it cannot run inside a `MiniJit`, which would
replay the first step's.
"""

from std.math import sqrt

from minigrad import DT, Tensor, TensorError
from minigrad.graph import graph

from .state import StateDict, Stateful, join


struct ParamGroup(Copyable):
    """Tensors trained with the same settings."""

    var params: List[Tensor]
    """The tensors, among them any that are only updated by their layer
    (batch normalization's running estimates, marked
    `requires_grad_(False)`)."""
    var lr: Float64
    """The learning rate; a schedule changes it."""
    var weight_decay: Float64
    """The weight decay."""

    def __init__(
        out self,
        var params: List[Tensor],
        lr: Float64,
        weight_decay: Float64 = 0.0,
    ):
        """Creates a group.

        Args:
            params: The tensors.
            lr: The learning rate.
            weight_decay: The weight decay (defaults to 0, where
                PyTorch's `AdamW` has 0.01).
        """
        self.params = params^
        self.lr = lr
        self.weight_decay = weight_decay


trait Optimizer:
    """An optimizer whose learning rates a schedule can set."""

    def num_groups(self) -> Int:
        """Counts the parameter groups.

        Returns:
            The number of groups.
        """
        ...

    def lr(self, group: Int) -> Float64:
        """Reads the learning rate of a group.

        Args:
            group: The index of the group.

        Returns:
            Its learning rate.
        """
        ...

    def set_lr(mut self, group: Int, lr: Float64):
        """Sets the learning rate of a group.

        Args:
            group: The index of the group.
            lr: The learning rate for the next steps.
        """
        ...


struct AdamW(Movable, Optimizer, Stateful):
    """Adam with decoupled weight decay, `torch.optim.AdamW`.

    With a weight decay of 0 it is also `torch.optim.Adam`.
    """

    var groups: List[ParamGroup]
    """The parameters and their settings."""
    var beta1: Float64
    """The decay of the running mean of the gradient."""
    var beta2: Float64
    """The decay of the running mean of the squared gradient."""
    var eps: Float64
    """The term added to the denominator."""
    var _step: Tensor
    """The number of steps taken: an `int64` scalar, to be saved."""
    var _m: List[List[Tensor]]
    """The mean gradient of each trained parameter, by group."""
    var _v: List[List[Tensor]]
    """The mean squared gradient of each trained parameter, by group."""
    var _trained: List[List[Tensor]]
    """The parameters that take gradients, by group."""

    def __init__(
        out self,
        var groups: List[ParamGroup],
        beta1: Float64 = 0.9,
        beta2: Float64 = 0.999,
        eps: Float64 = 1e-8,
    ) raises TensorError:
        """Turns on the gradients of the parameters.

        Args:
            groups: The parameters and their settings.
            beta1: The decay of the running mean of the gradient (defaults to
                0.9).
            beta2: The decay of the running mean of the squared gradient
                (defaults to 0.999).
            eps: The term added to the denominator (defaults to 1e-8).

        Raises:
            TensorError: If the state cannot be allocated.
        """
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._step = _counter()
        self._trained = _trained_params(groups)
        self._m = _zeros_like(self._trained)
        self._v = _zeros_like(self._trained)
        self.groups = groups^

    def num_groups(self) -> Int:
        """Counts the parameter groups.

        Returns:
            The number of groups.
        """
        return len(self.groups)

    def lr(self, group: Int) -> Float64:
        """Reads the learning rate of a group.

        Args:
            group: The index of the group.

        Returns:
            Its learning rate.
        """
        return self.groups[group].lr

    def set_lr(mut self, group: Int, lr: Float64):
        """Sets the learning rate of a group.

        Args:
            group: The index of the group.
            lr: The learning rate for the next steps.
        """
        self.groups[group].lr = lr

    def zero_grad(self):
        """Discards every gradient."""
        _zero_grad(self._trained)

    def step(mut self, also: List[Tensor] = []) raises TensorError:
        """Updates the parameters from their gradients.

        Parameters without a gradient are left alone. The forward and
        backward passes are computed here too.

        Args:
            also: Tensors to compute along with the update, such as the loss,
                whose value then costs nothing to read (defaults to none).

        Raises:
            TensorError: If the update cannot be computed.
        """
        var t = Int(self._step.item()) + 1
        _ = self._step.assign(_scalar(Float64(t), DT.int64))
        # In float64 on the host, as in PyTorch: 1 - 0.999 in float32 is
        # already off by 2e-5.
        var correct1 = 1.0 - self.beta1**t
        var correct2 = _scalar(1.0 / sqrt(1.0 - self.beta2**t))
        var out = _with_buffers(also, self.groups)
        for g in range(len(self.groups)):
            var rate = _scalar(self.groups[g].lr / correct1)
            var decay = self.groups[g].weight_decay
            var keep = _scalar(1.0 - self.groups[g].lr * decay)
            for i in range(len(self._trained[g])):
                var p = self._trained[g][i]
                if not p.has_grad():
                    continue
                var grad = p.grad().detach()
                var m = self._m[g][i]
                var v = self._v[g][i]
                _ = m.assign(m * self.beta1 + grad * (1.0 - self.beta1))
                _ = v.assign(
                    v * self.beta2 + grad.square() * (1.0 - self.beta2)
                )
                var old = p.detach()
                if decay != 0.0:
                    old = old * keep.to(p.device())
                var step = rate.to(p.device()) * m
                _ = p.assign(
                    old - step / (v.sqrt() * correct2.to(p.device()) + self.eps)
                )
                out.append(m)
                out.append(v)
                out.append(p)
        Tensor.realize_all(out)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the step count and the running means.

        They are numbered in the order of the parameters, so the groups
        must be the same when they are loaded. Learning rates are not
        included: a schedule restores them.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "step"), self._step)
        _add_numbered(join(prefix, "exp_avg"), self._m, state)
        _add_numbered(join(prefix, "exp_avg_sq"), self._v, state)


struct SGD(Movable, Optimizer, Stateful):
    """Stochastic gradient descent, `torch.optim.SGD`.

    Weight decay is added to the gradient, before the momentum.
    """

    var groups: List[ParamGroup]
    """The parameters and their settings."""
    var momentum: Float64
    """The decay of the running sum of gradients; 0 for none."""
    var nesterov: Bool
    """Whether to look ahead along the momentum."""
    var _buf: List[List[Tensor]]
    """The running sum of each trained parameter, by group."""
    var _trained: List[List[Tensor]]
    """The parameters that take gradients, by group."""

    def __init__(
        out self,
        var groups: List[ParamGroup],
        momentum: Float64 = 0.0,
        nesterov: Bool = False,
    ) raises TensorError:
        """Turns on the gradients of the parameters.

        Args:
            groups: The parameters and their settings.
            momentum: The decay of the running sum of gradients (defaults to
                0.0).
            nesterov: Whether to look ahead along the momentum (defaults to
                `False`).

        Raises:
            TensorError: If `nesterov` is set without momentum.
        """
        if nesterov and momentum <= 0.0:
            raise TensorError(.value, "SGD: Nesterov momentum needs a momentum")
        self.momentum = momentum
        self.nesterov = nesterov
        self._trained = _trained_params(groups)
        self._buf = List[List[Tensor]]()
        if momentum != 0.0:
            self._buf = _zeros_like(self._trained)
        self.groups = groups^

    def num_groups(self) -> Int:
        """Counts the parameter groups.

        Returns:
            The number of groups.
        """
        return len(self.groups)

    def lr(self, group: Int) -> Float64:
        """Reads the learning rate of a group.

        Args:
            group: The index of the group.

        Returns:
            Its learning rate.
        """
        return self.groups[group].lr

    def set_lr(mut self, group: Int, lr: Float64):
        """Sets the learning rate of a group.

        Args:
            group: The index of the group.
            lr: The learning rate for the next steps.
        """
        self.groups[group].lr = lr

    def zero_grad(self):
        """Discards every gradient."""
        _zero_grad(self._trained)

    def step(mut self, also: List[Tensor] = []) raises TensorError:
        """Updates the parameters from their gradients.

        Parameters without a gradient are left alone. The forward and
        backward passes are computed here too.

        Args:
            also: Tensors to compute along with the update, such as the loss,
                whose value then costs nothing to read (defaults to none).

        Raises:
            TensorError: If the update cannot be computed.
        """
        var out = _with_buffers(also, self.groups)
        for g in range(len(self.groups)):
            var rate = _scalar(self.groups[g].lr)
            var decay = self.groups[g].weight_decay
            for i in range(len(self._trained[g])):
                var p = self._trained[g][i]
                if not p.has_grad():
                    continue
                var d = p.grad().detach()
                if decay != 0.0:
                    d = d + p.detach() * decay
                if self.momentum != 0.0:
                    var buf = self._buf[g][i]
                    _ = buf.assign(buf * self.momentum + d)
                    # A new handle: `buf` itself is the state.
                    d = d + buf * self.momentum if self.nesterov else (
                        buf.detach()
                    )
                    out.append(buf)
                _ = p.assign(p.detach() - rate.to(p.device()) * d)
                out.append(p)
        Tensor.realize_all(out)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the running sums, numbered in the order of the parameters.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        _add_numbered(join(prefix, "momentum_buffer"), self._buf, state)


struct LARS(Movable, Optimizer, Stateful):
    """Layer-wise adaptive rate scaling, as `image_jepa` configures it.

    This is SGD with momentum, but the gradient of a parameter `p`, weight
    decay included, is first scaled by

    `min(eta * |p| / (|grad| + weight_decay * |p| + eps) / lr, 1)`,

    so that a step moves `p` by at most about `eta` of its norm
    ([You et al.](https://arxiv.org/abs/1708.03888)). Vectors (biases, and
    the scales and shifts of normalizations) get neither the scaling nor
    weight decay. Nor does, for a step, a parameter that is zero or has a
    zero gradient.

    eb_jepa's class makes the limit of 1 and the exception for vectors
    optional, and its only use turns both on.
    """

    var groups: List[ParamGroup]
    """The parameters and their settings."""
    var momentum: Float64
    """The decay of the running sum of scaled gradients; 0 for none."""
    var eta: Float64
    """The trust coefficient: a step's size relative to the parameter."""
    var eps: Float64
    """The term added to the denominator."""
    var _buf: List[List[Tensor]]
    """The running sum of each trained parameter, by group."""
    var _trained: List[List[Tensor]]
    """The parameters that take gradients, by group."""

    def __init__(
        out self,
        var groups: List[ParamGroup],
        momentum: Float64 = 0.9,
        eta: Float64 = 0.02,
        eps: Float64 = 1e-8,
    ) raises TensorError:
        """Turns on the gradients of the parameters.

        Args:
            groups: The parameters and their settings.
            momentum: The decay of the running sum of scaled gradients (defaults
                to 0.9).
            eta: The trust coefficient (defaults to 0.02).
            eps: The term added to the denominator (defaults to 1e-8).

        Raises:
            TensorError: If the state cannot be allocated.
        """
        self.momentum = momentum
        self.eta = eta
        self.eps = eps
        self._trained = _trained_params(groups)
        self._buf = List[List[Tensor]]()
        if momentum != 0.0:
            self._buf = _zeros_like(self._trained)
        self.groups = groups^

    def num_groups(self) -> Int:
        """Counts the parameter groups.

        Returns:
            The number of groups.
        """
        return len(self.groups)

    def lr(self, group: Int) -> Float64:
        """Reads the learning rate of a group.

        Args:
            group: The index of the group.

        Returns:
            Its learning rate.
        """
        return self.groups[group].lr

    def set_lr(mut self, group: Int, lr: Float64):
        """Sets the learning rate of a group.

        Args:
            group: The index of the group.
            lr: The learning rate for the next steps.
        """
        self.groups[group].lr = lr

    def zero_grad(self):
        """Discards every gradient."""
        _zero_grad(self._trained)

    def step(mut self, also: List[Tensor] = []) raises TensorError:
        """Updates the parameters from their gradients.

        Parameters without a gradient are left alone. The forward and
        backward passes are computed here too.

        Args:
            also: Tensors to compute along with the update, such as the loss,
                whose value then costs nothing to read (defaults to none).

        Raises:
            TensorError: If the update cannot be computed.
        """
        var out = _with_buffers(also, self.groups)
        for g in range(len(self.groups)):
            var rate = _scalar(self.groups[g].lr)
            var decay = self.groups[g].weight_decay
            for i in range(len(self._trained[g])):
                var p = self._trained[g][i]
                if not p.has_grad():
                    continue
                var d = p.grad().detach()
                if p.ndim() != 1:
                    d = self._scaled(p.detach(), d, rate.to(p.device()), decay)
                if self.momentum != 0.0:
                    var buf = self._buf[g][i]
                    _ = buf.assign(buf * self.momentum + d)
                    # A new handle: `buf` itself is the state.
                    d = buf.detach()
                    out.append(buf)
                _ = p.assign(p.detach() - rate.to(p.device()) * d)
                out.append(p)
        Tensor.realize_all(out)

    def _scaled(
        self, p: Tensor, grad: Tensor, rate: Tensor, decay: Float64
    ) raises TensorError -> Tensor:
        """The gradient of `p` with weight decay, scaled."""
        var p_norm = p.square().sum().sqrt()
        var g_norm = grad.square().sum().sqrt()
        var one = p_norm.ones_like()
        # `rate` may be 0; the quotient is then infinite, and the limit 1.
        var scale = (
            p_norm * self.eta / (g_norm + p_norm * decay + self.eps) / rate
        ).minimum(one)
        var applies = (p_norm * g_norm).ne(0.0)
        return applies.where((grad + p * decay) * scale, grad)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the running sums, numbered in the order of the parameters.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        _add_numbered(join(prefix, "momentum_buffer"), self._buf, state)


def clip_grad_norm(
    params: List[Tensor], max_norm: Float64
) raises TensorError -> Tensor:
    """Scales gradients down so that their joint norm is at most a limit.

    Call it between `backward()` and `step()`. Like PyTorch's
    `clip_grad_norm_`, it multiplies them by `max_norm / (norm + 1e-6)`
    when that is below 1.

    Args:
        params: The tensors; those without a gradient are skipped.
        max_norm: The limit.

    Returns:
        The norm before clipping, not yet computed: pass it to `step()`
        to have it computed there.

    Raises:
        TensorError: If no tensor has a gradient.
    """
    var total: Optional[Tensor] = None
    for p in params:
        if p.has_grad():
            var s = p.grad().detach().square().sum()
            if case .some(sum) = total:
                total = sum + s
            else:
                total = s
    guard case .some(squares) = total else:
        raise TensorError(.state, "clip_grad_norm: no tensor has a gradient")
    var norm = squares.sqrt()
    var scale = (max_norm / (norm + 1e-6)).minimum(norm.ones_like())
    for p in params:
        if p.has_grad():
            _set_grad(p, p.grad() * scale)
    return norm


def _set_grad(p: Tensor, grad: Tensor):
    """Replaces the gradient of `p`, which has one."""
    var g = graph()
    var slot = p.cell[].slot
    var node = grad.uop()
    var old = g[].grad_slots[slot].grad
    # The slot holds a bare node id, which it must count as a reference.
    g[].incref(node.id)
    g[].grad_slots[slot].grad = node.id
    g[].decref(old)
    _ = node^


def _scalar(
    value: Float64, dtype: DT = DT.float32
) raises TensorError -> Tensor:
    """A scalar the graph treats as data, not as a constant."""
    return Tensor.from_list([value], [], dtype)


def _counter() raises TensorError -> Tensor:
    """A step count of 0, to be kept in a `StateDict`."""
    return _scalar(0.0, DT.int64)


def _trained_params(groups: List[ParamGroup]) -> List[List[Tensor]]:
    """The parameters of each group that take gradients, which this turns
    on unless a layer has turned them off."""
    var out = List[List[Tensor]]()
    for group in groups:
        var trained = List[Tensor]()
        for p in group.params:
            if p.cell[].requires_grad == -1:
                _ = p.requires_grad_()
            if p.requires_grad():
                trained.append(p)
        out.append(trained^)
    return out^


def _zeros_like(
    params: List[List[Tensor]],
) raises TensorError -> List[List[Tensor]]:
    """A buffer of zeros for each parameter."""
    var out = List[List[Tensor]]()
    for group in params:
        var zeros = List[Tensor]()
        for p in group:
            zeros.append(p.zeros_like().contiguous().to(p.device()).realize())
        out.append(zeros^)
    return out^


def _with_buffers(also: List[Tensor], groups: List[ParamGroup]) -> List[Tensor]:
    """`also`, and the tensors that layers updated in the forward pass."""
    var out = also.copy()
    for group in groups:
        for p in group.params:
            if not p.requires_grad():
                out.append(p)
    return out^


def _zero_grad(params: List[List[Tensor]]):
    for group in params:
        for p in group:
            p.zero_grad()


def _add_numbered(
    prefix: String, tensors: List[List[Tensor]], mut state: StateDict
) raises TensorError:
    """Adds the tensors as `prefix.0`, `prefix.1`, and so on."""
    var n = 0
    for group in tensors:
        for t in group:
            state.add(join(prefix, String(n)), t)
            n += 1
