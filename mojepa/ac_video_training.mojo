"""Training `ac_video_jepa` in the two-rooms world
(`mojepa.ac_video_training`).

An `ActionTrainer` holds everything a run needs: the model, the head that
finds the dot in a representation, and their optimizers. There are no files
of data: the world makes new trajectories for every step. After an epoch
the model is evaluated by what it is for, planning.

```mojo
var config = ActionConfig()
config.set("data.batch_size", "32")
var trainer = ActionTrainer(config)
trainer.run()
```

`examples/ac_video_jepa.mojo` is this as a program.
"""

from std.os import makedirs
from std.os.path import exists
from std.time import perf_counter_ns
from std.utils.numerics import isfinite

from minigrad import DT, Device, Tensor, TensorError, autocast

from .ac_video_jepa import ActionJEPA, ActionLoss, ActionTerms, PositionHead
from .augment import Random
from .functional import mse_loss
from .image_training import _fixed, _flag, _integer, _number, _positive
from .optim import AdamW, ParamGroup, clip_grad_norm
from .planning import (
    PlannerConfig,
    PlannerKind,
    PlanningEvaluation,
    UnrollEvaluation,
    evaluate_planning,
    evaluate_unroll,
)
from .schedulers import CosineWithWarmup
from .state import StateDict
from .two_rooms import Layout, TwoRooms, location_mse_scale, normalize_video


struct ActionConfig(Copyable):
    """The settings of a run, by default those of eb_jepa's
    `ac_video_jepa/cfgs`: `train.yaml`, `eval.yaml`, and
    `planning_mppi.yaml`."""

    var seed: Int
    """Determines the initial weights and the training data."""
    var batch_size: Int
    """The trajectories per step."""
    var epoch_size: Int
    """The trajectories per epoch; they are new in every epoch."""
    var rooms: TwoRooms
    """The world."""
    var channels: List[Int]
    """The channels of the encoder's three stacks."""
    var features: Int
    """The size of a representation."""
    var steps: Int
    """How many steps ahead to predict in training."""
    var project: Bool
    """Whether variance and covariance are of projected representations."""
    var weights: ActionLoss
    """The weights of the loss's terms."""
    var epochs: Int
    """The number of epochs."""
    var lr: Float64
    """The model's greatest learning rate."""
    var weight_decay: Float64
    """The model's weight decay."""
    var clip_encoder: Float64
    """The greatest norm of the encoder's gradient; 0 for no limit."""
    var clip_predictor: Float64
    """The greatest norm of the predictor's gradient; 0 for no limit."""
    var plan_every: Int
    """The epochs between evaluations by planning, which takes long; 0 for
    none."""
    var planner: PlannerConfig
    """How to plan."""
    var episodes: Int
    """The episodes of an evaluation by planning."""
    var episode_steps: Int
    """The actions in each."""
    var save_every: Int
    """The epochs between checkpoints that are kept; 0 for none. The
    latest is always saved."""
    var progress_every: Int
    """The steps between lines on progress within an epoch; 0 for none."""
    var use_amp: Bool
    """Whether the model and its loss compute products in `bfloat16`
    (`minigrad.autocast`)."""
    var device: Device
    """Where the model is trained."""
    var out_dir: String
    """The directory for checkpoints and `log.csv`; empty for neither."""

    def __init__(out self):
        """Creates the default settings."""
        self.seed = 1
        self.batch_size = 384
        self.epoch_size = 100000
        self.rooms = TwoRooms()
        self.channels = [16, 32, 32]
        self.features = 512
        self.steps = 8
        self.project = False
        self.weights = ActionLoss()
        self.epochs = 12
        self.lr = 1e-3
        self.weight_decay = 1e-5
        self.clip_encoder = 2.0
        self.clip_predictor = 2.0
        self.plan_every = 1
        self.planner = PlannerConfig()
        self.episodes = 20
        self.episode_steps = 200
        self.save_every = 1
        self.progress_every = 10
        self.use_amp = True
        self.device = Device.CPU
        self.out_dir = "runs/ac_video_jepa"

    def set(mut self, key: String, value: String) raises TensorError:
        """Changes a setting by its name in eb_jepa's configuration.

        Args:
            key: The name, such as `optim.epochs`.
            value: The value, as text.

        Raises:
            TensorError: If there is no such setting, or the value does not fit.
        """
        match key:
            case "meta.seed":
                self.seed = _integer(key, value)
            case "data.batch_size":
                self.batch_size = _positive(key, value)
            case "data.size":
                self.epoch_size = _positive(key, value)
            case "data.sample_length":
                self.rooms.sample_steps = _positive(key, value)
            case "data.n_steps":
                self.rooms.walk_steps = _positive(key, value)
            case "data.cross_wall_rate":
                self.rooms.cross_wall_rate = _number(key, value)
            case "data.fix_wall":
                # eb_jepa's fix_wall_location and fix_door_location.
                self.rooms.fixed = None
                if _flag(key, value):
                    self.rooms.fixed = Layout(32, 18)
            case "model.henc":
                self.channels[1] = _positive(key, value)
            case "model.dstc":
                self.channels[2] = _positive(key, value)
            case "model.features":
                self.features = _positive(key, value)
            case "model.nsteps":
                self.steps = _positive(key, value)
            case "model.regularizer.std_coeff":
                self.weights.std_coeff = _number(key, value)
            case "model.regularizer.cov_coeff":
                self.weights.cov_coeff = _number(key, value)
            case "model.regularizer.sim_coeff_t":
                self.weights.sim_coeff = _number(key, value)
            case "model.regularizer.idm_coeff":
                self.weights.idm_coeff = _number(key, value)
            case "model.regularizer.first_t_only":
                self.weights.first_only = _flag(key, value)
            case "model.regularizer.use_proj":
                self.project = _flag(key, value)
            case "optim.epochs":
                self.epochs = _positive(key, value)
            case "optim.lr":
                self.lr = _number(key, value)
            case "optim.weight_decay":
                self.weight_decay = _number(key, value)
            case "optim.grad_clip_enc":
                self.clip_encoder = _number(key, value)
            case "optim.grad_clip_pred":
                self.clip_predictor = _number(key, value)
            case "meta.plan_every":
                self.plan_every = _integer(key, value)
            case "meta.num_eval_episodes":
                self.episodes = _positive(key, value)
            case "env.n_allowed_steps":
                self.episode_steps = _positive(key, value)
            case "planner.planner_name":
                self.planner.kind = PlannerKind.named(value)
                self.planner.std = PlannerConfig(self.planner.kind).std
            case "planner.plan_length":
                self.planner.horizon = _positive(key, value)
            case "planner.n_iters":
                self.planner.rounds = _positive(key, value)
            case "planner.num_samples":
                self.planner.samples = _positive(key, value)
            case "planner.num_elites":
                self.planner.elites = _positive(key, value)
            case "logging.log_every":
                self.progress_every = _integer(key, value)
            case "logging.save_every_n_epochs":
                self.save_every = _integer(key, value)
            case "training.use_amp":
                self.use_amp = _flag(key, value)
            case "training.dtype":
                if value != "bfloat16":
                    raise TensorError(
                        .value,
                        (
                            t"{key}={value}: only bfloat16 (float16 would need"
                            t" the loss scaled)"
                        ),
                    )
            case "meta.device":
                self.device = Device.named(value)
            case "meta.out_dir":
                self.out_dir = value
            case _:
                raise TensorError(.value, t"no setting '{key}'")


@fieldwise_init
struct ActionMetrics(Copyable):
    """Averages over the steps of an epoch."""

    var loss: Float64
    """The model's loss."""
    var prediction: Float64
    """Its prediction term."""
    var variance: Float64
    """Its variance term, unweighted."""
    var covariance: Float64
    """Its covariance term, unweighted."""
    var similarity: Float64
    """Its temporal similarity term, unweighted."""
    var inverse: Float64
    """Its inverse dynamics term, unweighted."""
    var position: Float64
    """The mean squared error of the position head, in square pixels."""


struct ActionTrainer(Movable):
    """A training run of `ac_video_jepa`, which can be saved and
    resumed."""

    var config: ActionConfig
    """The settings."""
    var model: ActionJEPA
    """The encoder, the predictor, and the networks of the loss."""
    var head: PositionHead
    """Trained to find the dot in a representation."""
    var optimizer: AdamW
    """The model's optimizer."""
    var schedule: CosineWithWarmup
    """Its learning rates."""
    var head_optimizer: AdamW
    """The head's optimizer."""
    var head_schedule: CosineWithWarmup
    """Its learning rates."""
    var _epoch: Tensor
    """The number of epochs finished: an `int64` scalar, to be saved."""

    def __init__(out self, config: ActionConfig) raises TensorError:
        """Draws the initial weights.

        This seeds minigrad's global generator.

        Args:
            config: The settings.

        Raises:
            TensorError: If an epoch is smaller than a batch, or a layer cannot
                be allocated.
        """
        var total = config.epochs * (config.epoch_size // config.batch_size)
        if total == 0:
            raise TensorError(
                .value,
                (
                    t"ActionTrainer: batches of {config.batch_size} from"
                    t" {config.epoch_size} trajectories"
                ),
            )
        Tensor.manual_seed(config.seed)
        self.config = config.copy()
        self.model = ActionJEPA(
            channels=config.channels,
            features=config.features,
            side=config.rooms.side,
            project=config.project,
        )
        self.head = PositionHead(config.features)
        # Before the optimizers are made: they keep their state beside them.
        for p in self.model.parameters() + self.head.parameters():
            _ = p.to_(config.device)
        self.optimizer = AdamW(
            [
                ParamGroup(
                    self.model.parameters(),
                    config.lr,
                    weight_decay=config.weight_decay,
                )
            ]
        )
        self.head_optimizer = AdamW(
            [ParamGroup(self.head.parameters(), 1e-3, weight_decay=1e-5)]
        )
        self.schedule = CosineWithWarmup(self.optimizer, total)
        self.head_schedule = CosineWithWarmup(self.head_optimizer, total)
        self._epoch = Tensor.from_list([0.0], [], DT.int64)

    def epoch(self) raises TensorError -> Int:
        """Counts the epochs finished.

        Returns:
            Their number, which is the index of the next one.

        Raises:
            TensorError: If the count cannot be read.
        """
        return Int(self._epoch.item())

    def train_epoch(mut self) raises TensorError -> ActionMetrics:
        """Trains on new trajectories for an epoch.

        Returns:
            The averages over the epoch's steps.

        Raises:
            TensorError: If the loss is no longer finite.
        """
        var epoch = self.epoch()
        var steps = self.config.epoch_size // self.config.batch_size
        var sums = List[Float64](length=7, fill=0.0)
        var before = Tensor.training()
        Tensor.train(True)
        var start = perf_counter_ns()
        for step in range(steps):
            var values: List[Float64]
            try:
                values = self._step(Random(self.config.seed, epoch, step))
            except e:
                Tensor.train(before)
                raise e^
            if not isfinite(values[0]):
                Tensor.train(before)
                raise TensorError(
                    .numeric,
                    t"epoch {epoch}, step {step}: the loss is {values[0]}",
                )
            for i in range(len(values)):
                sums[i] += values[i]
            var every = self.config.progress_every
            if every > 0 and (step + 1) % every == 0:
                var seconds = Float64(perf_counter_ns() - start) / 1e9
                print(
                    (
                        t"  step {step + 1}/{steps}: loss"
                        t" {_fixed(values[0], 4)}, prediction"
                        t" {_fixed(values[1], 4)}, position"
                        t" {_fixed(values[6], 1)},"
                        t" {_fixed(seconds / Float64(step + 1), 2)} s per step"
                    ),
                    flush=True,
                )
        Tensor.train(before)
        _ = self._epoch.assign(
            Tensor.from_list([Float64(epoch + 1)], [], DT.int64)
        )
        var n = Float64(steps)
        return ActionMetrics(
            loss=sums[0] / n,
            prediction=sums[1] / n,
            variance=sums[2] / n,
            covariance=sums[3] / n,
            similarity=sums[4] / n,
            inverse=sums[5] / n,
            position=sums[6] / n,
        )

    def _step(mut self, var random: Random) raises TensorError -> List[Float64]:
        """Trains on one batch, which `random` determines. Returns the
        fields of `ActionMetrics`."""
        ref c = self.config
        var batch = c.rooms.batch(c.batch_size, random)
        var video = normalize_video(batch.video.to(c.device)).realize()
        var actions = batch.actions.to(c.device)
        var locations = batch.locations.to(c.device)

        var amp = c.use_amp
        var terms: ActionTerms
        with autocast(enabled=amp):
            terms = self.model.loss(video, actions, c.steps, c.weights)
        self.optimizer.zero_grad()
        terms.loss.backward()
        # As in eb_jepa, `encoder.final_ln` counts in both norms, and is
        # clipped twice.
        if c.clip_encoder > 0.0 and c.clip_predictor > 0.0:
            _ = clip_grad_norm(self.model.encoder.parameters(), c.clip_encoder)
            _ = clip_grad_norm(
                self.model.predictor_parameters(), c.clip_predictor
            )
        var read: List[Tensor] = [
            terms.loss,
            terms.prediction,
            terms.variance,
            terms.covariance,
            terms.similarity,
            terms.inverse,
        ]
        self.optimizer.step(read)
        self.schedule.step(self.optimizer)
        var values = [t.item() for t in read]

        # The head sees the first observations, as the new weights
        # represent them.
        var position: Tensor
        with autocast(enabled=amp):
            var states = self.model.encode(video.slice(2, 0, 1)).detach()
            position = (
                mse_loss(self.head(states), locations.slice(1, 0, 1))
                * location_mse_scale()
            )
        self.head_optimizer.zero_grad()
        position.backward()
        self.head_optimizer.step([position])
        self.head_schedule.step(self.head_optimizer)
        values.append(position.item())
        return values^

    def evaluate_unroll(self) raises TensorError -> UnrollEvaluation:
        """Measures how far predictions drift, always on the same
        trajectories.

        Returns:
            The errors.

        Raises:
            TensorError: If they cannot be computed.
        """
        return evaluate_unroll(self.model, self.head, self.config.rooms)

    def evaluate_planning(self) raises TensorError -> PlanningEvaluation:
        """Has the model plan, always in the same episodes.

        Returns:
            How the episodes ended.

        Raises:
            TensorError: If the settings of the planner make no sense.
        """
        return evaluate_planning(
            self.model,
            self.config.rooms,
            self.config.planner,
            episodes=self.config.episodes,
            steps=self.config.episode_steps,
        )

    def state(self) raises TensorError -> StateDict:
        """Collects all that changes during a run.

        Returns:
            The tensors: `model`, `xy_head`, their optimizers and
            schedules, and `epoch`.

        Raises:
            TensorError: If two tensors have the same name.
        """
        var out = StateDict()
        out.add("model", self.model)
        out.add("xy_head", self.head)
        out.add("optimizer", self.optimizer)
        out.add("scheduler", self.schedule)
        out.add("probe_optimizer", self.head_optimizer)
        out.add("probe_scheduler", self.head_schedule)
        out.add("epoch", self._epoch)
        return out^

    def save(self, path: String) raises TensorError:
        """Writes a checkpoint.

        Args:
            path: The file, replaced if it exists.

        Raises:
            TensorError: If it cannot be written.
        """
        self.state().save(path)

    def resume(mut self, path: String) raises TensorError:
        """Continues from a checkpoint.

        With the same settings, training goes on exactly as if it had not
        stopped.

        Args:
            path: A file that `save()` wrote.

        Raises:
            TensorError: If it cannot be read, or is of another model.
        """
        self.state().load(path)
        self.schedule.apply(self.optimizer)
        self.head_schedule.apply(self.head_optimizer)

    def run(mut self) raises TensorError:
        """Trains for the remaining epochs, evaluating and saving after
        each as often as the settings say.

        Raises:
            TensorError: If training fails or a file cannot be written.
        """
        var dir = self.config.out_dir
        var logging = dir.byte_length() > 0
        if logging:
            makedirs(dir, exist_ok=True)
        while self.epoch() < self.config.epochs:
            var epoch = self.epoch()
            var start = perf_counter_ns()
            var m = self.train_epoch()
            var seconds = Float64(perf_counter_ns() - start) / 1e9
            print(
                (
                    t"epoch {epoch}: loss {_fixed(m.loss, 4)}, prediction"
                    t" {_fixed(m.prediction, 4)}, {_fixed(seconds, 1)} s"
                ),
                flush=True,
            )
            # First, because planning takes long.
            if logging:
                self.save(String(t"{dir}/latest.safetensors"))
                var every = self.config.save_every
                if every > 0 and epoch % every == 0:
                    self.save(String(t"{dir}/epoch_{epoch}.safetensors"))
            var unroll = self.evaluate_unroll()
            report_unroll(unroll)
            var planning: Optional[PlanningEvaluation] = None
            var every = self.config.plan_every
            if every > 0 and (epoch + 1) % every == 0:
                start = perf_counter_ns()
                var e = self.evaluate_planning()
                report_planning(e, Float64(perf_counter_ns() - start) / 1e9)
                planning = e^
            if logging:
                _log(
                    String(t"{dir}/log.csv"),
                    epoch,
                    m,
                    unroll,
                    planning,
                    seconds,
                )


def report_unroll(e: UnrollEvaluation):
    """Prints an evaluation of predictions.

    Args:
        e: The evaluation.
    """
    var last = len(e.states) - 1
    print(
        (
            t"  predictions: error {_fixed(e.states[1], 4)} after 1 action,"
            t" {_fixed(e.states[last], 4)} after {last}; of positions"
            t" {_fixed(e.positions[1], 4)} and"
            t" {_fixed(e.positions[last], 4)}"
        ),
        flush=True,
    )


def report_planning(e: PlanningEvaluation, seconds: Float64):
    """Prints an evaluation by planning.

    Args:
        e: The evaluation.
        seconds: How long it took.
    """
    print(
        (
            t"  planning: {_fixed(100.0 * e.success_rate, 0)}% of"
            t" {len(e.distances)} episodes succeed, mean distance"
            t" {_fixed(e.mean_distance(), 1)}, {_fixed(seconds, 1)} s"
        ),
        flush=True,
    )


def _log(
    path: String,
    epoch: Int,
    m: ActionMetrics,
    unroll: UnrollEvaluation,
    planning: Optional[PlanningEvaluation],
    seconds: Float64,
) raises TensorError:
    """Appends a line to the table at `path`."""
    var line = String()
    if not exists(path):
        line += "epoch,loss,prediction,variance,covariance,similarity,inverse"
        line += ",position,success_rate,mean_distance"
        for t in range(len(unroll.states)):
            line += String(t",state_{t}")
        for t in range(len(unroll.positions)):
            line += String(t",position_{t}")
        line += ",seconds\n"
    line += String(t"{epoch},{m.loss},{m.prediction},{m.variance}")
    line += String(t",{m.covariance},{m.similarity},{m.inverse},{m.position}")
    if case .some(e) = planning:
        line += String(t",{e.success_rate},{e.mean_distance()}")
    else:
        line += ",,"
    for v in unroll.states:
        line += String(t",{v}")
    for v in unroll.positions:
        line += String(t",{v}")
    line += String(t",{seconds}\n")
    with open(path, "a") as f:
        f.write(line)
