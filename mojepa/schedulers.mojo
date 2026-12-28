"""Learning rate schedules (`mojepa.schedulers`).

These are the two eb_jepa uses: `CosineWithWarmup`, stepped after every
optimizer step (`eb_jepa/schedulers.py`), and `WarmupCosineScheduler`,
stepped after every epoch (`examples/image_jepa/main.py`).
"""

from std.math import cos, pi

from minigrad import DT, Tensor, TensorError

from .optim import Optimizer
from .state import StateDict, Stateful, join


struct CosineWithWarmup(Movable, Stateful):
    """A linear warmup to each group's learning rate, then a cosine decay.

    ```mojo
    var schedule = CosineWithWarmup(optimizer, total_steps)
    for batch in range(total_steps):
        ...
        optimizer.step([loss])
        schedule.step(optimizer)
    ```
    """

    var base: List[Float64]
    """The learning rate each group warms up to."""
    var total_steps: Int
    """The number of steps to the end of the decay."""
    var warmup_steps: Int
    """The number of steps of warmup."""
    var min_lr: Float64
    """The learning rate at the end of the decay."""
    var _step: Tensor
    """The number of steps taken: an `int64` scalar, to be saved."""

    comptime START_FACTOR = 1e-8
    """The first learning rate, as a fraction of the group's."""

    def __init__[
        O: Optimizer
    ](
        out self,
        mut optimizer: O,
        total_steps: Int,
        warmup_ratio: Float64 = 0.1,
        min_lr: Float64 = 1e-5,
    ) raises TensorError:
        """Takes the optimizer's learning rates as the peaks, and sets the
        first step's.

        Parameters:
            O: The type of the optimizer.

        Args:
            optimizer: The optimizer.
            total_steps: The number of steps to the end of the decay.
            warmup_ratio: The fraction of the steps that warm up (defaults to
                0.1).
            min_lr: The learning rate at the end of the decay (defaults to
                1e-5).

        Raises:
            TensorError: If `warmup_ratio` leaves no step for the decay.
        """
        self.warmup_steps = Int(warmup_ratio * Float64(total_steps))
        if self.warmup_steps < 0 or self.warmup_steps >= total_steps:
            raise TensorError(
                .value,
                (
                    t"CosineWithWarmup: {self.warmup_steps} warmup steps of"
                    t" {total_steps}"
                ),
            )
        self.base = List[Float64]()
        for g in range(optimizer.num_groups()):
            self.base.append(optimizer.lr(g))
        self.total_steps = total_steps
        self.min_lr = min_lr
        self._step = Tensor.from_list([0.0], [], DT.int64)
        self.apply(optimizer)

    def lr_at(self, step: Int, group: Int = 0) -> Float64:
        """Computes the learning rate of a step.

        Args:
            step: The number of steps taken before it.
            group: The index of the parameter group (defaults to 0).

        Returns:
            The learning rate.
        """
        var base = self.base[group]
        if step < self.warmup_steps:
            var done = Float64(step) / Float64(self.warmup_steps)
            return base * (Self.START_FACTOR + (1.0 - Self.START_FACTOR) * done)
        var done = Float64(step - self.warmup_steps) / Float64(
            self.total_steps - self.warmup_steps
        )
        return self.min_lr + 0.5 * (base - self.min_lr) * (1.0 + cos(pi * done))

    def step[O: Optimizer](mut self, mut optimizer: O) raises TensorError:
        """Moves to the next step and sets its learning rates.

        Parameters:
            O: The type of the optimizer.

        Args:
            optimizer: The optimizer.

        Raises:
            TensorError: If the step count cannot be read.
        """
        _ = self._step.assign(
            Tensor.from_list([self._step.item() + 1.0], [], DT.int64)
        )
        self.apply(optimizer)

    def apply[O: Optimizer](self, mut optimizer: O) raises TensorError:
        """Sets the current learning rates, as after loading a checkpoint.

        Parameters:
            O: The type of the optimizer.

        Args:
            optimizer: The optimizer.

        Raises:
            TensorError: If the optimizer has a different number of groups.
        """
        if optimizer.num_groups() != len(self.base):
            raise TensorError(
                .shape,
                (
                    t"CosineWithWarmup: {optimizer.num_groups()} groups, not"
                    t" {len(self.base)}"
                ),
            )
        var step = Int(self._step.item())
        for g in range(len(self.base)):
            optimizer.set_lr(g, self.lr_at(step, g))

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the step count.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If the name is taken.
        """
        state.add(join(prefix, "step"), self._step)


struct WarmupCosineScheduler(Copyable):
    """A warmup over epochs from a fixed learning rate, then a cosine
    decay; every parameter group gets the same learning rate."""

    var warmup_epochs: Int
    """The number of epochs of warmup."""
    var max_epochs: Int
    """The number of epochs to the end of the decay."""
    var base_lr: Float64
    """The learning rate at the end of the warmup."""
    var min_lr: Float64
    """The learning rate at the end of the decay."""
    var warmup_start_lr: Float64
    """The learning rate of epoch 0."""

    def __init__(
        out self,
        warmup_epochs: Int,
        max_epochs: Int,
        base_lr: Float64,
        min_lr: Float64 = 0.0,
        warmup_start_lr: Float64 = 3e-5,
    ) raises TensorError:
        """Creates the schedule.

        Args:
            warmup_epochs: The number of epochs of warmup, not 1 (where
                eb_jepa divides by zero).
            max_epochs: The number of epochs to the end of the decay.
            base_lr: The learning rate at the end of the warmup.
            min_lr: The learning rate at the end of the decay (defaults to 0.0).
            warmup_start_lr: The learning rate of epoch 0 (defaults to 3e-5).

        Raises:
            TensorError: If `warmup_epochs` is 1, or leaves no epoch for the
                decay.
        """
        if (
            warmup_epochs == 1
            or warmup_epochs < 0
            or warmup_epochs >= max_epochs
        ):
            raise TensorError(
                .value,
                (
                    t"WarmupCosineScheduler: {warmup_epochs} warmup epochs of"
                    t" {max_epochs}"
                ),
            )
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr

    def lr_at(self, epoch: Int) -> Float64:
        """Computes the learning rate for an epoch.

        Args:
            epoch: The epoch, from 0.

        Returns:
            The learning rate.
        """
        if epoch < self.warmup_epochs:
            return self.warmup_start_lr + Float64(epoch) * (
                self.base_lr - self.warmup_start_lr
            ) / Float64(self.warmup_epochs - 1)
        var done = Float64(epoch - self.warmup_epochs) / Float64(
            self.max_epochs - self.warmup_epochs
        )
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + cos(pi * done)
        )

    def step[O: Optimizer](self, mut optimizer: O, epoch: Int):
        """Sets the learning rate of every group.

        eb_jepa calls this after each epoch with that epoch's own index,
        so epoch `e + 1` trains at the learning rate of `e`.

        Parameters:
            O: The type of the optimizer.

        Args:
            optimizer: The optimizer.
            epoch: The epoch.
        """
        for g in range(optimizer.num_groups()):
            optimizer.set_lr(g, self.lr_at(epoch))
