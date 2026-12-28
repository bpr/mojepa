"""Training `video_jepa` on Moving MNIST (`mojepa.video_training`).

A `VideoTrainer` holds everything a run needs: the model, the decoder and
the detection head that show what it has learned, and the optimizer. How
well the detection head finds digits in *predicted* representations tells
how well the model sees the future.

```mojo
var config = VideoConfig()
config.set("model.steps", "2")
var videos = Videos.load("data/mnist_test_seq.npy")
var data = split_videos(videos^)
var trainer = VideoTrainer(config)
trainer.run(data.train, data.validation)
```

`examples/video_jepa.mojo` is this as a program.
"""

from std.os import makedirs
from std.os.path import exists
from std.time import perf_counter_ns
from std.utils.numerics import isfinite

from minigrad import DT, Device, Tensor, TensorError

from .functional import binary_cross_entropy, mse_loss
from .image_training import _fixed, _integer, _number, _positive
from .losses import VCLoss
from .metrics import average_precision
from .modes import eval_mode
from .moving_mnist import MovingMnist, VideoBatch
from .optim import AdamW, ParamGroup
from .state import StateDict
from .video_jepa import CONTEXT, DetHead, ImageDecoder, VideoJEPA


struct VideoConfig(Copyable):
    """The settings of a run, by default those of eb_jepa's
    `video_jepa/cfgs/default.yaml`."""

    var seed: Int
    """Determines the initial weights and the order of clips."""
    var batch_size: Int
    """The clips per step."""
    var encoder_hidden: Int
    """The channels at the start of the encoder."""
    var features: Int
    """The size of the representation of a pixel."""
    var predictor_hidden: Int
    """The channels at the start of the predictor."""
    var steps: Int
    """How many steps ahead to predict in training."""
    var std_coeff: Float64
    """The weight of the variance term."""
    var cov_coeff: Float64
    """The weight of the covariance term."""
    var epochs: Int
    """The number of passes over the training clips."""
    var lr: Float64
    """The learning rate; a tenth of it for the decoder."""
    var log_every: Int
    """The epochs between evaluations."""
    var save_every: Int
    """The epochs between checkpoints that are kept; 0 for none. The
    latest is always saved."""
    var progress_every: Int
    """The steps between lines on progress within an epoch; 0 for none."""
    var device: Device
    """Where the model is trained."""
    var out_dir: String
    """The directory for checkpoints and `log.csv`; empty for neither."""

    def __init__(out self):
        """Creates the default settings."""
        self.seed = 2025
        self.batch_size = 64
        self.encoder_hidden = 32
        self.features = 16
        self.predictor_hidden = 32
        self.steps = 4
        self.std_coeff = 10.0
        self.cov_coeff = 100.0
        self.epochs = 50
        self.lr = 1e-3
        self.log_every = 1
        self.save_every = 10
        self.progress_every = 20
        self.device = Device.CPU
        self.out_dir = "runs/video_jepa"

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
            case "model.henc":
                self.encoder_hidden = _positive(key, value)
            case "model.dstc":
                self.features = _positive(key, value)
            case "model.hpre":
                self.predictor_hidden = _positive(key, value)
            case "model.steps":
                self.steps = _positive(key, value)
            case "loss.std_coeff":
                self.std_coeff = _number(key, value)
            case "loss.cov_coeff":
                self.cov_coeff = _number(key, value)
            case "optim.epochs":
                self.epochs = _positive(key, value)
            case "optim.lr":
                self.lr = _number(key, value)
            case "logging.log_every":
                self.log_every = _positive(key, value)
            case "logging.save_every":
                self.save_every = _integer(key, value)
            case "logging.progress_every":
                self.progress_every = _integer(key, value)
            case "meta.device":
                self.device = Device.named(value)
            case "meta.out_dir":
                self.out_dir = value
            case _:
                raise TensorError(.value, t"no setting '{key}'")


@fieldwise_init
struct VideoMetrics(Copyable):
    """Averages over the steps of an epoch."""

    var loss: Float64
    """The model's loss."""
    var prediction: Float64
    """Its prediction term."""
    var variance: Float64
    """Its variance term, unweighted."""
    var covariance: Float64
    """Its covariance term, unweighted."""
    var reconstruction: Float64
    """The decoder's mean squared error."""
    var detection: Float64
    """The detection head's cross-entropy."""


@fieldwise_init
struct VideoEvaluation(Copyable):
    """How well the model predicts clips it has not seen. As in eb_jepa,
    these are averages over batches."""

    var reconstruction: Float64
    """The decoder's mean squared error on true representations."""
    var detection: Float64
    """The detection head's cross-entropy on them."""
    var precisions: List[Float64]
    """The average precision of the digits found in predicted
    representations: `precisions[s]` for predictions `s + 1` steps
    ahead, eb_jepa's `AP_s`."""

    def mean_precision(self) -> Float64:
        """Averages the precision over all steps, eb_jepa's `mAP`.

        Returns:
            The mean of `precisions`.
        """
        var sum = 0.0
        for p in self.precisions:
            sum += p
        return sum / Float64(max(len(self.precisions), 1))


struct VideoTrainer(Movable):
    """A training run of `video_jepa`, which can be saved and resumed."""

    var config: VideoConfig
    """The settings."""
    var model: VideoJEPA
    """The encoder, the predictor, and the projector."""
    var decoder: ImageDecoder
    """Trained to show the frame behind a representation."""
    var detector: DetHead
    """Trained to find the digits in a representation."""
    var optimizer: AdamW
    """The optimizer, without weight decay: eb_jepa's Adam. Its groups are
    the model, the decoder, and the detection head."""
    var _epoch: Tensor
    """The number of epochs finished: an `int64` scalar, to be saved."""

    def __init__(out self, config: VideoConfig) raises TensorError:
        """Draws the initial weights.

        This seeds minigrad's global generator.

        Args:
            config: The settings.

        Raises:
            TensorError: If a layer cannot be allocated.
        """
        Tensor.manual_seed(config.seed)
        self.config = config.copy()
        self.model = VideoJEPA(
            hidden=config.encoder_hidden,
            features=config.features,
            predictor_hidden=config.predictor_hidden,
        )
        self.decoder = ImageDecoder(config.features)
        self.detector = DetHead(config.features, config.predictor_hidden)
        # Before the optimizer is made: it keeps its state beside them.
        for p in (
            self.model.parameters()
            + self.decoder.parameters()
            + self.detector.parameters()
        ):
            _ = p.to_(config.device)
        self.optimizer = AdamW(
            [
                ParamGroup(self.model.parameters(), config.lr),
                # Slower, against overfitting.
                ParamGroup(self.decoder.parameters(), config.lr / 10.0),
                ParamGroup(self.detector.parameters(), config.lr),
            ]
        )
        self._epoch = Tensor.from_list([0.0], [], DT.int64)

    def epoch(self) raises TensorError -> Int:
        """Counts the epochs finished.

        Returns:
            Their number, which is the index of the next one.

        Raises:
            TensorError: If the count cannot be read.
        """
        return Int(self._epoch.item())

    def train_epoch(
        mut self, data: MovingMnist
    ) raises TensorError -> VideoMetrics:
        """Trains on every clip once, in random order.

        As in eb_jepa, the last batch may be smaller than the others.

        Args:
            data: The training clips.

        Returns:
            The averages over the epoch's steps.

        Raises:
            TensorError: If there are no clips, or the loss is no longer finite.
        """
        var epoch = self.epoch()
        var batches = _batches(
            data.order(self.config.seed, epoch), self.config.batch_size
        )
        var steps = len(batches)
        if steps == 0:
            raise TensorError(.value, "VideoTrainer: no clips to train on")
        var sums = List[Float64](length=6, fill=0.0)
        var start = perf_counter_ns()
        var batch = data.batch(batches[0])
        var before = Tensor.training()
        Tensor.train(True)
        for step in range(steps):
            var values: List[Float64]
            try:
                var read = self._step(batch)
                # A GPU computes the step while the CPU makes the next batch.
                # Reading the results waits for it.
                if step + 1 < steps:
                    batch = data.batch(batches[step + 1])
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
            for i in range(len(values)):
                sums[i] += values[i]
            var every = self.config.progress_every
            if every > 0 and (step + 1) % every == 0:
                var seconds = Float64(perf_counter_ns() - start) / 1e9
                print(
                    (
                        t"  step {step + 1}/{steps}: loss"
                        t" {_fixed(values[0], 4)}, prediction"
                        t" {_fixed(values[1], 4)},"
                        t" {_fixed(seconds / Float64(step + 1), 2)} s per step"
                    ),
                    flush=True,
                )
        Tensor.train(before)
        _ = self._epoch.assign(
            Tensor.from_list([Float64(epoch + 1)], [], DT.int64)
        )
        var n = Float64(steps)
        return VideoMetrics(
            loss=sums[0] / n,
            prediction=sums[1] / n,
            variance=sums[2] / n,
            covariance=sums[3] / n,
            reconstruction=sums[4] / n,
            detection=sums[5] / n,
        )

    def _step(mut self, batch: VideoBatch) raises TensorError -> List[Tensor]:
        """Trains on one batch. Returns the fields of `VideoMetrics`, which
        a GPU may still be computing."""
        var video = batch.video.to(self.config.device)
        var digits = batch.digits.to(self.config.device)
        var vc = VCLoss(self.config.std_coeff, self.config.cov_coeff)
        var terms = self.model.loss(video, self.config.steps, vc)
        # Encoding again costs nothing, because equal expressions are
        # computed once, but it moves the running estimates again, as
        # eb_jepa's programs do.
        var reconstruction = mse_loss(
            self.decoder(self.model.encode(video).detach()), video
        )
        var detection = binary_cross_entropy(
            self.detector(self.model.encode(video).detach()), digits
        )
        self.optimizer.zero_grad()
        (terms.loss + reconstruction + detection).backward()
        var read: List[Tensor] = [
            terms.loss,
            terms.prediction,
            terms.variance,
            terms.covariance,
            reconstruction,
            detection,
        ]
        self.optimizer.step(read)
        return read^

    def evaluate(self, data: MovingMnist) raises TensorError -> VideoEvaluation:
        """Predicts clips to their end from their first two frames, and
        looks for the digits in the predictions.

        Args:
            data: The clips, usually those kept for validation.

        Returns:
            The averages over the batches.

        Raises:
            TensorError: If there are no clips, or they have fewer than 4
                frames.
        """
        # eb_jepa does not score the last step, which has one frame left.
        var steps = data.frames() - CONTEXT - 1
        if len(data) == 0 or steps < 1:
            raise TensorError(
                .value, t"evaluate: {len(data)} clips of {data.frames()} frames"
            )
        var sums = List[Float64](length=2 + steps, fill=0.0)
        var batches = _batches(
            [i for i in range(len(data))], self.config.batch_size
        )
        with eval_mode():
            for chosen in batches:
                var batch = data.batch(chosen)
                var video = batch.video.to(self.config.device)
                var digits = batch.digits.to(self.config.device)
                var states = self.model.encode(video)
                var read: List[Tensor] = [
                    mse_loss(self.decoder(states), video),
                    binary_cross_entropy(self.detector(states), digits),
                ]
                var ahead = self.model.unroll(states, steps)
                for s in range(steps):
                    # Before frame `s` of them, a prediction looks fewer
                    # than `s + 1` steps ahead.
                    var scores = self.detector.logits(ahead[s])
                    read.append(scores.slice(1, s, scores.shape()[1]))
                Tensor.realize_all(read)
                sums[0] += read[0].item()
                sums[1] += read[1].item()
                for s in range(steps):
                    var truth = batch.digits.slice(
                        1, CONTEXT + s, data.frames()
                    )
                    sums[2 + s] += average_precision(
                        read[2 + s].tolist(),
                        [v > 0.5 for v in truth.tolist()],
                    )
        var n = Float64(len(batches))
        return VideoEvaluation(
            reconstruction=sums[0] / n,
            detection=sums[1] / n,
            precisions=[sums[2 + s] / n for s in range(steps)],
        )

    def state(self) raises TensorError -> StateDict:
        """Collects all that changes during a run.

        Returns:
            The tensors: `model`, `pixel_decoder`, `detection_head`,
            `optimizer`, and `epoch`.

        Raises:
            TensorError: If two tensors have the same name.
        """
        var out = StateDict()
        out.add("model", self.model)
        out.add("pixel_decoder", self.decoder)
        out.add("detection_head", self.detector)
        out.add("optimizer", self.optimizer)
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

    def resume(self, path: String) raises TensorError:
        """Continues from a checkpoint.

        With the same settings, training goes on exactly as if it had not
        stopped.

        Args:
            path: A file that `save()` wrote.

        Raises:
            TensorError: If it cannot be read, or is of another model.
        """
        self.state().load(path)

    def run(
        mut self, train: MovingMnist, validation: MovingMnist
    ) raises TensorError:
        """Trains for the remaining epochs, saving after each and
        evaluating as often as the settings say.

        Args:
            train: The training clips.
            validation: The clips to evaluate on.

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
            var m = self.train_epoch(train)
            var seconds = Float64(perf_counter_ns() - start) / 1e9
            print(
                (
                    t"epoch {epoch}: loss {_fixed(m.loss, 4)}, prediction"
                    t" {_fixed(m.prediction, 4)}, {_fixed(seconds, 1)} s"
                ),
                flush=True,
            )
            if epoch % self.config.log_every == 0:
                start = perf_counter_ns()
                var e = self.evaluate(validation)
                var took = Float64(perf_counter_ns() - start) / 1e9
                var last = len(e.precisions) - 1
                print(
                    (
                        t"  digits found in predictions: mAP"
                        t" {_fixed(e.mean_precision(), 3)}, from"
                        t" {_fixed(e.precisions[0], 3)} at 1 step to"
                        t" {_fixed(e.precisions[last], 3)} at {last + 1},"
                        t" {_fixed(took, 1)} s"
                    ),
                    flush=True,
                )
                if logging:
                    _log(String(t"{dir}/log.csv"), epoch, m, e, seconds)
            if not logging:
                continue
            self.save(String(t"{dir}/latest.safetensors"))
            var every = self.config.save_every
            if every > 0 and epoch > 0 and epoch % every == 0:
                self.save(String(t"{dir}/epoch_{epoch}.safetensors"))


def _batches(order: List[Int], size: Int) -> List[List[Int]]:
    """Divides indices into batches, the last perhaps smaller."""
    var out = List[List[Int]]()
    for start in range(0, len(order), size):
        var end = min(start + size, len(order))
        out.append(List(Span(order)[start:end]))
    return out^


def _log(
    path: String,
    epoch: Int,
    m: VideoMetrics,
    e: VideoEvaluation,
    seconds: Float64,
) raises TensorError:
    """Appends a line to the table at `path`."""
    var line = String()
    if not exists(path):
        line += "epoch,loss,prediction,variance,covariance,reconstruction"
        line += ",detection,val_reconstruction,val_detection,mAP"
        for s in range(len(e.precisions)):
            line += String(t",AP_{s}")
        line += ",seconds\n"
    line += String(t"{epoch},{m.loss},{m.prediction},{m.variance}")
    line += String(t",{m.covariance},{m.reconstruction},{m.detection}")
    line += String(t",{e.reconstruction},{e.detection},{e.mean_precision()}")
    for p in e.precisions:
        line += String(t",{p}")
    line += String(t",{seconds}\n")
    with open(path, "a") as f:
        f.write(line)
