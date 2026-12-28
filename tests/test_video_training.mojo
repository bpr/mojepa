"""Training `video_jepa` on small made-up videos: it learns, predicts, and
goes on from a checkpoint as if it had not stopped."""

from std.os.path import exists
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Device, Tensor, graph
from minigrad.errors import TensorError
from mojepa.augment import Random
from mojepa.moving_mnist import (
    FRAME_BYTES,
    MovingMnistSplit,
    Videos,
    split_videos,
)
from mojepa.video_training import VideoConfig, VideoTrainer
from fixtures import check_near, has_gpu


def _data(videos: Int, seed: Int) raises -> MovingMnistSplit:
    """Videos of 10 frames in which a square moves, cut into clips of 5.
    A quarter of them are for validation."""
    var random = Random(seed)
    var pixels = List[UInt8](length=10 * videos * FRAME_BYTES, fill=0)
    for v in range(videos):
        var y = random.below(50)
        var x = random.below(50)
        var dy = 4 * random.below(2) - 2
        var dx = 4 * random.below(2) - 2
        for t in range(10):
            var at = (t * videos + v) * FRAME_BYTES
            for i in range(12):
                for j in range(12):
                    pixels[at + (y + i) * 64 + x + j] = 255
            if not 0 <= y + dy <= 52:
                dy = -dy
            if not 0 <= x + dx <= 52:
                dx = -dx
            y += dy
            x += dx
    return split_videos(Videos(pixels^, 10, videos), videos // 4)


def _config(epochs: Int) raises -> VideoConfig:
    var c = VideoConfig()
    c.set("model.henc", "4")
    c.set("model.dstc", "4")
    c.set("model.hpre", "4")
    c.set("model.steps", "2")
    c.set("data.batch_size", "4")
    c.set("optim.epochs", String(epochs))
    c.set("optim.lr", "0.01")
    c.set("logging.progress_every", "0")
    c.set("meta.out_dir", "")
    return c^


def _snapshot(trainer: VideoTrainer) raises -> List[Float64]:
    var out = List[Float64]()
    for t in trainer.state().tensors:
        out.extend(t.tolist())
    return out^


def test_learns() raises:
    var data = _data(8, 1)
    assert_equal(len(data.train), 12)
    var trainer = VideoTrainer(_config(12))
    var first = trainer.train_epoch(data.train)
    assert_equal(trainer.epoch(), 1)
    # The loss is the weighted sum of its terms.
    var sum = first.prediction + 10 * first.variance + 100 * first.covariance
    assert_true(abs(sum - first.loss) < 1e-4 * first.loss)
    var before = trainer.evaluate(data.validation)
    var last = first.copy()
    var hits = graph()[].stats.schedule_hits
    var schedules = graph()[].stats.schedules
    for _ in range(11):
        last = trainer.train_epoch(data.train)
    # Only the first steps plan.
    assert_equal(
        graph()[].stats.schedule_hits - hits,
        graph()[].stats.schedules - schedules,
    )
    assert_true(
        last.loss < 0.8 * first.loss, String(t"{first.loss} {last.loss}")
    )
    assert_true(last.detection < first.detection)
    assert_true(last.reconstruction < first.reconstruction)
    var after = trainer.evaluate(data.validation)
    assert_equal(len(after.precisions), 2)
    # Guessing would find the one digit among 64 cells: 0.016.
    assert_true(before.mean_precision() < 0.1)
    assert_true(after.mean_precision() > 0.2, String(after.mean_precision()))


def test_evaluation_changes_nothing() raises:
    var data = _data(8, 2)
    var trainer = VideoTrainer(_config(1))
    var before = _snapshot(trainer)
    Tensor.train(True)
    var a = trainer.evaluate(data.validation)
    assert_true(Tensor.training())
    assert_equal(_snapshot(trainer), before)
    assert_equal(trainer.evaluate(data.validation).precisions, a.precisions)


def test_probes_do_not_train_the_model() raises:
    """The model learns the same whatever the decoder and the detection
    head do."""
    var data = _data(4, 3)
    var results = List[List[Float64]]()
    for scale in [1.0, 5.0]:
        var trainer = VideoTrainer(_config(1))
        for p in trainer.decoder.parameters() + trainer.detector.parameters():
            _ = p.assign((p.detach() * scale).contiguous().realize())
        _ = trainer.train_epoch(data.train)
        var values = List[Float64]()
        for p in trainer.model.parameters():
            values.extend(p.tolist())
        results.append(values^)
    assert_equal(results[0], results[1])


def test_resume() raises:
    var data = _data(4, 4)
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/checkpoint.safetensors")
        var whole = VideoTrainer(_config(4))
        for i in range(4):
            if i == 2:
                whole.save(path)
            _ = whole.train_epoch(data.train)
        var rest = VideoTrainer(_config(4))
        rest.resume(path)
        assert_equal(rest.epoch(), 2)
        for _ in range(2):
            _ = rest.train_epoch(data.train)
        assert_equal(_snapshot(rest), _snapshot(whole))


def test_run_writes_files() raises:
    var data = _data(4, 5)
    with TemporaryDirectory() as dir:
        var config = _config(3)
        config.set("meta.out_dir", String(t"{dir}/run"))
        config.set("logging.log_every", "2")
        config.set("logging.save_every", "2")
        var trainer = VideoTrainer(config)
        trainer.run(data.train, data.validation)
        assert_equal(trainer.epoch(), 3)
        assert_true(exists(String(t"{dir}/run/latest.safetensors")))
        assert_true(exists(String(t"{dir}/run/epoch_2.safetensors")))
        assert_true(not exists(String(t"{dir}/run/epoch_1.safetensors")))
        var lines = List(
            open(String(t"{dir}/run/log.csv"), "r").read().split("\n")
        )
        assert_equal(len(lines), 4)  # a header, epochs 0 and 2, and the end
        assert_equal(
            len(List(lines[0].split(","))), len(List(lines[1].split(",")))
        )
        # A finished run has nothing left to do.
        trainer.run(data.train, data.validation)
        assert_equal(trainer.epoch(), 3)


def test_gpu_agrees() raises:
    """An epoch of three steps and an evaluation on the GPU give the CPU's
    numbers, nothing falls back to the CPU, and a checkpoint moves between
    devices."""
    if not has_gpu():
        return
    var data = _data(8, 6)
    var config = _config(2)
    var cpu = VideoTrainer(config)
    var a = cpu.train_epoch(data.train)
    var at_cpu = cpu.evaluate(data.validation)
    config.set("meta.device", "cuda")
    var staged = graph()[].stats.kernels_staged
    var gpu = VideoTrainer(config)
    for p in gpu.model.parameters():
        assert_true(p.device() == Device.CUDA)
    var b = gpu.train_epoch(data.train)
    var at_gpu = gpu.evaluate(data.validation)
    assert_equal(graph()[].stats.kernels_staged, staged)
    check_near(b.loss, a.loss, "loss")
    check_near(b.prediction, a.prediction, "prediction")
    check_near(b.reconstruction, a.reconstruction, "reconstruction")
    check_near(b.detection, a.detection, "detection")
    check_near(at_gpu.detection, at_cpu.detection, "evaluation")
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/x.safetensors")
        gpu.save(path)
        cpu.resume(path)
        assert_equal(_snapshot(cpu), _snapshot(gpu))


def test_settings() raises:
    var c = VideoConfig()
    c.set("loss.cov_coeff", "1")
    c.set("model.hpre", "8")
    assert_equal(c.cov_coeff, 1.0)
    assert_equal(c.predictor_hidden, 8)
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        c.set("model.width", "8")
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        c.set("model.steps", "0")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
