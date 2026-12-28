"""Training `image_jepa` on CIFAR-10 (`mojepa.image_training`).

An `ImageTrainer` holds everything a run needs: the model, the linear
probe, the optimizer, the schedule, and the loss. The probe is a linear
classifier trained along with the model, on features it cannot influence;
its accuracy on the test images tells how good they are.

```mojo
var config = ImageConfig()
config.set("loss.type", "bcs")
var train = Cifar10.load("data/cifar-10-batches-bin", train=True)
var test = Cifar10.load("data/cifar-10-batches-bin", train=False)
var trainer = ImageTrainer(config)
trainer.run(train, test)
```

`examples/image_jepa.mojo` is this as a program.
"""

from std.os import makedirs
from std.os.path import exists
from std.time import perf_counter_ns
from std.utils.numerics import isfinite

from minigrad import DT, Device, Tensor, TensorError, autocast
from minigrad.nn import Linear, Module

from .cifar10 import Cifar10, ViewBatch
from .image_jepa import AnyBackbone, ImageSSL
from .losses import BCS, VICRegLoss
from .modes import eval_mode
from .optim import LARS, ParamGroup
from .resnet import ResNet18
from .schedulers import WarmupCosineScheduler
from .state import StateDict, Stateful, join
from .vit import vit_b, vit_s


struct ImageConfig(Copyable):
    """The settings of a run, by default those of eb_jepa's
    `image_jepa/cfgs/default.yaml`."""

    var seed: Int
    """Determines the initial weights, the order of images, and views."""
    var batch_size: Int
    """The images per step."""
    var model: String
    """The backbone: `resnet`, `vit_s`, or `vit_b`."""
    var patch_size: Int
    """The height and width of a vision transformer's patches. eb_jepa's
    configuration says 2, but its program ignores that and uses 8, the
    default here."""
    var width: Int
    """The channels of the ResNet's first stage; eb_jepa's is 64."""
    var use_projector: Bool
    """Whether a projector precedes the loss."""
    var proj_hidden_dim: Int
    """The size between the projector's layers."""
    var proj_output_dim: Int
    """The size of the embeddings."""
    var loss: String
    """`vicreg` or `bcs`."""
    var std_coeff: Float64
    """The weight of VICReg's variance term."""
    var cov_coeff: Float64
    """The weight of VICReg's covariance term."""
    var lmbd: Float64
    """The weight of BCS's normality term."""
    var epochs: Int
    """The number of passes over the training images."""
    var lr: Float64
    """The highest learning rate."""
    var probe_lr: Float64
    """The probe's learning rate in the first epoch. After it, the
    schedule gives the probe the model's, as in eb_jepa."""
    var weight_decay: Float64
    """The weight decay."""
    var warmup_epochs: Int
    """The epochs of rising learning rate."""
    var warmup_start_lr: Float64
    """The learning rate at the start of the warmup."""
    var min_lr: Float64
    """The learning rate at the end of the run."""
    var log_every: Int
    """The steps between lines on progress within an epoch; 0 for none."""
    var save_every: Int
    """The epochs between checkpoints that are kept; 0 for none. The
    latest is always saved."""
    var use_amp: Bool
    """Whether the model and its loss compute products in `bfloat16`
    (`minigrad.autocast`)."""
    var device: Device
    """Where the model is trained."""
    var out_dir: String
    """The directory for checkpoints and `log.csv`; empty for neither."""

    def __init__(out self):
        """Creates the default settings."""
        self.seed = 42
        self.batch_size = 256
        self.model = "resnet"
        self.patch_size = 8
        self.width = 64
        self.use_projector = True
        self.proj_hidden_dim = 2048
        self.proj_output_dim = 2048
        self.loss = "vicreg"
        self.std_coeff = 1.0
        self.cov_coeff = 80.0
        self.lmbd = 10.0
        self.epochs = 300
        self.lr = 0.3
        self.probe_lr = 0.1
        self.weight_decay = 1e-4
        self.warmup_epochs = 10
        self.warmup_start_lr = 3e-5
        self.min_lr = 0.0
        self.log_every = 20
        self.save_every = 50
        self.use_amp = True
        self.device = Device.CPU
        self.out_dir = "runs/image_jepa"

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
            case "model.type":
                if value not in ("resnet", "vit_s", "vit_b"):
                    raise TensorError(
                        .value, t"{key}={value}: not resnet, vit_s, or vit_b"
                    )
                self.model = value
            case "model.patch_size":
                self.patch_size = _positive(key, value)
            case "model.width":
                self.width = _positive(key, value)
            case "model.use_projector":
                self.use_projector = _flag(key, value)
            case "model.proj_hidden_dim":
                self.proj_hidden_dim = _positive(key, value)
            case "model.proj_output_dim":
                self.proj_output_dim = _positive(key, value)
            case "loss.type":
                if value not in ("vicreg", "bcs"):
                    raise TensorError(
                        .value, t"{key}={value}: not vicreg or bcs"
                    )
                self.loss = value
            case "loss.std_coeff":
                self.std_coeff = _number(key, value)
            case "loss.cov_coeff":
                self.cov_coeff = _number(key, value)
            case "loss.lmbd":
                self.lmbd = _number(key, value)
            case "optim.epochs":
                self.epochs = _positive(key, value)
            case "optim.lr":
                self.lr = _number(key, value)
            case "optim.probe_lr":
                self.probe_lr = _number(key, value)
            case "optim.weight_decay":
                self.weight_decay = _number(key, value)
            case "optim.warmup_epochs":
                self.warmup_epochs = _integer(key, value)
            case "optim.warmup_start_lr":
                self.warmup_start_lr = _number(key, value)
            case "optim.min_lr":
                self.min_lr = _number(key, value)
            case "logging.log_every":
                self.log_every = _integer(key, value)
            case "logging.save_every":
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


def _integer(key: String, value: String) raises TensorError -> Int:
    """`value` as an integer."""
    try:
        return atol(value)
    except:
        raise TensorError(.value, t"{key}={value}: not an integer")


def _number(key: String, value: String) raises TensorError -> Float64:
    """`value` as a floating-point number."""
    try:
        return atof(value)
    except:
        raise TensorError(.value, t"{key}={value}: not a number")


def _positive(key: String, value: String) raises TensorError -> Int:
    """`value` as an integer above 0."""
    var n = _integer(key, value)
    if n < 1:
        raise TensorError(.value, t"{key}={value}: not positive")
    return n


def _flag(key: String, value: String) raises TensorError -> Bool:
    """`value` as a truth value."""
    if value != "true" and value != "false":
        raise TensorError(.value, t"{key}={value}: not true or false")
    return value == "true"


def _backbone(config: ImageConfig) raises TensorError -> AnyBackbone:
    """The network that `config` names, with new weights."""
    match config.model:
        case "vit_s":
            return vit_s(patch_size=config.patch_size)
        case "vit_b":
            return vit_b(patch_size=config.patch_size)
        case _:
            return ResNet18(width=config.width)


struct LinearProbe(Copyable, Module, Stateful):
    """A linear classifier that measures how good features are."""

    var classifier: Linear
    """The only layer."""

    def __init__(out self, features_dim: Int, classes: Int = 10):
        """Draws the weights as PyTorch does.

        Args:
            features_dim: The size of a feature vector.
            classes: The number of classes (defaults to 10).
        """
        self.classifier = Linear(features_dim, classes)

    def __call__(self, features: Tensor) raises TensorError -> Tensor:
        """Scores the classes.

        Args:
            features: The features, `(N, features_dim)`. Detach them to
                keep the probe from training the network behind them.

        Returns:
            The scores before the softmax, `(N, classes)`.

        Raises:
            TensorError: If the shape of `features` does not fit.
        """
        return self.classifier(features)

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weight and the bias.
        """
        return self.classifier.parameters()

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the weight and the bias within `classifier`.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "classifier"), self.classifier)


@fieldwise_init
struct EpochMetrics(Copyable):
    """Averages over the steps of an epoch."""

    var loss: Float64
    """The self-supervised loss."""
    var invariance: Float64
    """Its invariance term."""
    var regularization: List[Float64]
    """Its other terms, unweighted: VICReg's variance and covariance, or
    BCS's normality."""
    var probe_loss: Float64
    """The probe's cross-entropy on the first views."""
    var probe_accuracy: Float64
    """The percentage of first views it classifies correctly."""


@fieldwise_init
struct Evaluation(Copyable):
    """How well the probe classifies images."""

    var accuracy: Float64
    """The percentage classified correctly."""
    var loss: Float64
    """The cross-entropy, averaged over batches as eb_jepa does."""


struct ImageTrainer(Movable):
    """A training run of `image_jepa`, which can be saved and resumed."""

    var config: ImageConfig
    """The settings."""
    var model: ImageSSL[AnyBackbone]
    """The backbone and the projector."""
    var probe: LinearProbe
    """The classifier trained on the features."""
    var optimizer: LARS
    """The optimizer: group 0 is the model, and group 1 the probe."""
    var schedule: WarmupCosineScheduler
    """The learning rate of each epoch."""
    var bcs: BCS
    """The BCS loss, used if it is the one configured."""
    var _epoch: Tensor
    """The number of epochs finished: an `int64` scalar, to be saved."""

    def __init__(out self, config: ImageConfig) raises TensorError:
        """Draws the initial weights.

        This seeds minigrad's global generator.

        Args:
            config: The settings.

        Raises:
            TensorError: If the settings do not fit together.
        """
        Tensor.manual_seed(config.seed)
        self.config = config.copy()
        self.schedule = WarmupCosineScheduler(
            config.warmup_epochs,
            config.epochs,
            config.lr,
            config.min_lr,
            config.warmup_start_lr,
        )
        self.model = ImageSSL(
            _backbone(config),
            config.proj_hidden_dim,
            config.proj_output_dim,
            use_projector=config.use_projector,
        )
        self.probe = LinearProbe(self.model.backbone.features_dim())
        # Before the optimizer is made: it keeps its state beside them.
        for p in self.model.parameters() + self.probe.parameters():
            _ = p.to_(config.device)
        self.optimizer = LARS(
            [
                ParamGroup(
                    self.model.parameters(), config.lr, config.weight_decay
                ),
                ParamGroup(
                    self.probe.parameters(),
                    config.probe_lr,
                    config.weight_decay,
                ),
            ],
            momentum=0.9,
            eta=0.02,
        )
        self.bcs = BCS(lmbd=config.lmbd)
        self._epoch = Tensor.from_list([0.0], [], DT.int64)

    def epoch(self) raises TensorError -> Int:
        """Counts the epochs finished.

        Returns:
            Their number, which is the index of the next one.

        Raises:
            TensorError: If the count cannot be read.
        """
        return Int(self._epoch.item())

    def batches(self, data: Cifar10) raises TensorError -> List[List[Int]]:
        """Divides images into the batches of the next epoch.

        Args:
            data: The training images.

        Returns:
            The indices of each batch's images, in random order. Those
            left over from the last full batch are in none.

        Raises:
            TensorError: If there is no full batch.
        """
        var size = self.config.batch_size
        if len(data) < size:
            raise TensorError(
                .shape, t"{len(data)} images for batches of {size}"
            )
        var order = data.order(self.config.seed, self.epoch())
        var out = List[List[Int]]()
        for start in range(0, len(order) - size + 1, size):
            out.append(List(Span(order)[start : start + size]))
        return out^

    def train_epoch(mut self, data: Cifar10) raises TensorError -> EpochMetrics:
        """Trains on every image once, in random order.

        As in eb_jepa, images left over from the last full batch are
        skipped, and the learning rates change after the epoch: the first
        one trains at the highest rate, and epoch `e + 1` at the rate that
        the schedule has for `e`.

        Args:
            data: The training images.

        Returns:
            The averages over the epoch.

        Raises:
            TensorError: If there is no full batch, or the loss is no longer
                finite.
        """
        var size = self.config.batch_size
        var batches = self.batches(data)
        var steps = len(batches)
        var epoch = self.epoch()
        var sums = List[Float64]()
        var start = perf_counter_ns()
        var batch = data.views(batches[0], self.config.seed, epoch)
        var before = Tensor.training()
        Tensor.train(True)
        for step in range(steps):
            var values: List[Float64]
            try:
                var read = self._step(batch)
                # A GPU computes the step while the CPU makes the next batch.
                # Reading the results waits for it.
                if step + 1 < steps:
                    batch = data.views(
                        batches[step + 1], self.config.seed, epoch
                    )
                values = [t.item() for t in read]
            except e:
                Tensor.train(before)
                raise e^
            if not isfinite(values[0]):
                Tensor.train(before)
                raise TensorError(
                    .numeric,
                    t"epoch {epoch}, step {step}: the loss is {values[0]}",
                )
            if step == 0:
                sums = List[Float64](length=len(values), fill=0.0)
            for i in range(len(values)):
                sums[i] += values[i]
            var every = self.config.log_every
            if every > 0 and (step + 1) % every == 0:
                var seconds = Float64(perf_counter_ns() - start) / 1e9
                print(
                    (
                        t"  step {step + 1}/{steps}: loss"
                        t" {_fixed(values[0], 4)}, probe"
                        t" {_fixed(100.0 * values[2] / Float64(size), 1)}%,"
                        t" {_fixed(seconds / Float64(step + 1), 2)} s per step"
                    ),
                    flush=True,
                )
        Tensor.train(before)
        self.schedule.step(self.optimizer, epoch)
        _ = self._epoch.assign(
            Tensor.from_list([Float64(epoch + 1)], [], DT.int64)
        )
        var n = Float64(steps)
        return EpochMetrics(
            loss=sums[0] / n,
            probe_loss=sums[1] / n,
            probe_accuracy=100.0 * sums[2] / (n * Float64(size)),
            invariance=sums[3] / n,
            regularization=[sums[i] / n for i in range(4, len(sums))],
        )

    def _step(mut self, batch: ViewBatch) raises TensorError -> List[Tensor]:
        """Trains on one batch. Returns the loss, the probe's loss, the
        number it got right, and the loss's terms, which a GPU may still be
        computing."""
        var device = self.config.device
        var labels = batch.labels.to(device)
        var features: Tensor
        var loss: Tensor
        var terms: List[Tensor]
        with autocast(enabled=self.config.use_amp):
            var a = self.model(batch.view1.to(device))
            var b = self.model(batch.view2.to(device))
            features = a.features
            if self.config.loss == "bcs":
                var l = self.bcs(a.projections, b.projections)
                loss = l.loss
                terms = [l.invariance, l.bcs]
            else:
                var vicreg = VICRegLoss(
                    std_coeff=self.config.std_coeff,
                    cov_coeff=self.config.cov_coeff,
                )
                var l = vicreg(a.projections, b.projections)
                loss = l.loss
                terms = [l.invariance, l.variance, l.covariance]
        # The probe is trained in `float32`, as in eb_jepa.
        var scores = self.probe(features.detach().float())
        var probe_loss = scores.sparse_categorical_crossentropy(labels)
        var right = scores.detach().argmax(1).eq(labels).int().sum()

        self.optimizer.zero_grad()
        (loss + probe_loss).backward()
        var read: List[Tensor] = [loss, probe_loss, right]
        read.extend(terms^)
        self.optimizer.step(read)
        return read^

    def evaluate(self, data: Cifar10) raises TensorError -> Evaluation:
        """Classifies images as they are, with the model's running
        estimates.

        Args:
            data: The images, usually the test images.

        Returns:
            The accuracy and the loss.

        Raises:
            TensorError: If there are no images.
        """
        if len(data) == 0:
            raise TensorError(.value, "evaluate: no images")
        var right = 0.0
        var loss = 0.0
        var batches = 0
        with eval_mode():
            for start in range(0, len(data), self.config.batch_size):
                var end = min(start + self.config.batch_size, len(data))
                var batch = data.batch(start, end)
                var x = batch.x.to(self.config.device)
                var labels = batch.labels.to(self.config.device)
                # The projector is not needed.
                var scores: Tensor
                with autocast(enabled=self.config.use_amp):
                    scores = self.probe(self.model.backbone(x))
                var l = scores.sparse_categorical_crossentropy(labels)
                var r = scores.argmax(1).eq(labels).int().sum()
                Tensor.realize_all([l, r])
                loss += l.item()
                right += r.item()
                batches += 1
        return Evaluation(
            accuracy=100.0 * right / Float64(len(data)),
            loss=loss / Float64(batches),
        )

    def state(self) raises TensorError -> StateDict:
        """Collects all that changes during a run.

        Returns:
            The tensors: `model`, `linear_probe`, `optimizer`, `loss`, and
            `epoch`.

        Raises:
            TensorError: If two tensors have the same name.
        """
        var out = StateDict()
        out.add("model", self.model)
        out.add("linear_probe", self.probe)
        out.add("optimizer", self.optimizer)
        out.add("loss", self.bcs)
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
        if self.epoch() > 0:
            self.schedule.step(self.optimizer, self.epoch() - 1)

    def run(mut self, train: Cifar10, test: Cifar10) raises TensorError:
        """Trains for the remaining epochs, evaluating and saving after
        each.

        Args:
            train: The training images.
            test: The images to evaluate on.

        Raises:
            TensorError: If training fails or a file cannot be written.
        """
        var dir = self.config.out_dir
        var logging = dir.byte_length() > 0
        if logging:
            makedirs(dir, exist_ok=True)
        while self.epoch() < self.config.epochs:
            var epoch = self.epoch()
            var rate = self.optimizer.lr(0)
            var t0 = perf_counter_ns()
            var m = self.train_epoch(train)
            var t1 = perf_counter_ns()
            var e = self.evaluate(test)
            var t2 = perf_counter_ns()
            var seconds = Float64(t1 - t0) / 1e9
            print(
                (
                    t"epoch {epoch}: loss {_fixed(m.loss, 4)}, probe"
                    t" {_fixed(m.probe_accuracy, 2)}% on views,"
                    t" {_fixed(e.accuracy, 2)}% on test images,"
                    t" {_fixed(seconds, 1)} s +"
                    t" {_fixed(Float64(t2 - t1) / 1e9, 1)} s to evaluate"
                ),
                flush=True,
            )
            if not logging:
                continue
            _log(String(t"{dir}/log.csv"), epoch, rate, m, e, seconds)
            self.save(String(t"{dir}/latest.safetensors"))
            var every = self.config.save_every
            if every > 0 and epoch > 0 and epoch % every == 0:
                self.save(String(t"{dir}/epoch_{epoch}.safetensors"))


def _log(
    path: String,
    epoch: Int,
    rate: Float64,
    m: EpochMetrics,
    e: Evaluation,
    seconds: Float64,
) raises TensorError:
    """Appends a line to the table at `path`."""
    var line = String()
    if not exists(path):
        line += "epoch,lr,loss,invariance"
        if len(m.regularization) == 2:
            line += ",variance,covariance"
        else:
            line += ",bcs"
        line += ",probe_loss,probe_acc,test_loss,test_acc,seconds\n"
    line += String(t"{epoch},{rate},{m.loss},{m.invariance}")
    for r in m.regularization:
        line += String(t",{r}")
    line += String(t",{m.probe_loss},{m.probe_accuracy}")
    line += String(t",{e.loss},{e.accuracy},{seconds}\n")
    with open(path, "a") as f:
        f.write(line)


def _fixed(value: Float64, digits: Int) -> String:
    """`value` with a fixed number of digits after the point."""
    if not isfinite(value) or abs(value) > 1e12:
        return String(value)
    var scale = 10**digits
    var n = Int(round(abs(value) * Float64(scale)))
    var fraction = String(n % scale)
    var sign = "-" if value < 0.0 and n > 0 else ""
    var zeros = "0" * (digits - fraction.byte_length())
    return String(t"{sign}{n // scale}.{zeros}{fraction}")
