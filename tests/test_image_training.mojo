"""Training `image_jepa` on small made-up images: it learns, evaluates,
and goes on from a checkpoint as if it had not stopped."""

from std.os.path import exists
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from std.utils.numerics import isfinite

from minigrad import DT, Device, Tensor, graph
from minigrad.errors import TensorError
from mojepa.augment import Random
from mojepa.cifar10 import Cifar10
from mojepa.image_training import ImageConfig, ImageTrainer
from fixtures import check_near, has_gpu


def _data(n: Int, seed: Int) raises TensorError -> Cifar10:
    """Images of two classes: broad stripes across, or down."""
    var random = Random(seed)
    var images = List[UInt8](capacity=n * 3072)
    var labels = List[UInt8](capacity=n)
    for i in range(n):
        var phase = random.below(12)
        labels.append(UInt8(i % 2))
        for c in range(3):
            for y in range(32):
                for x in range(32):
                    var along = y if i % 2 == 0 else x
                    var v = 60 + 130 * ((along + phase) // 6 % 2)
                    images.append(UInt8(v + random.below(40) + 5 * c))
    return Cifar10(images^, labels^)


def _config(loss: String, epochs: Int) raises -> ImageConfig:
    var c = ImageConfig()
    c.set("loss.type", loss)
    c.set("model.width", "4")
    c.set("model.proj_hidden_dim", "32")
    c.set("model.proj_output_dim", "32")
    c.set("data.batch_size", "32")
    c.set("optim.epochs", String(epochs))
    c.set("optim.warmup_epochs", "0")
    c.set("logging.log_every", "0")
    c.set("meta.out_dir", "")
    return c^


def _snapshot(trainer: ImageTrainer) raises -> List[Float64]:
    var out = List[Float64]()
    for t in trainer.state().tensors:
        out.extend(t.tolist())
    return out^


def test_learns() raises:
    var train = _data(256, 1)
    var test = _data(70, 2)  # the last batch is not full
    var trainer = ImageTrainer(_config("vicreg", 6))
    var first = trainer.train_epoch(train)
    assert_equal(trainer.epoch(), 1)
    # The views differ, or their embeddings would be the same.
    assert_true(first.invariance > 1e-4)
    var last = first.copy()
    for _ in range(5):
        last = trainer.train_epoch(train)
    assert_true(last.loss < first.loss, String(t"{first.loss} {last.loss}"))
    var e = trainer.evaluate(test)
    assert_true(e.accuracy > 85.0, String(e.accuracy))
    # The loss is the weighted sum of its terms.
    var sum = (
        last.invariance + last.regularization[0] + 80 * last.regularization[1]
    )
    assert_true(abs(sum - last.loss) < 1e-4 * last.loss)


def test_vision_transformer() raises:
    """A step trains every parameter of ViT-S, under eb_jepa's names."""
    var config = _config("vicreg", 2)
    config.set("model.type", "vit_s")
    config.set("loss.std_coeff", "25")
    config.set("loss.cov_coeff", "1")
    var data = _data(32, 10)
    var trainer = ImageTrainer(config)
    var state = trainer.state()
    assert_true("model.backbone.class_token" in state)
    assert_true(
        "model.backbone.encoder.layers.encoder_layer_11.mlp.3.weight" in state
    )
    var before = List[Tensor]()
    for p in trainer.model.parameters():
        before.append(p.detach())
    var first = trainer.train_epoch(data)
    var after = trainer.model.parameters()
    for i in range(len(after)):
        var change = (after[i].detach() - before[i]).abs().max().item()
        assert_true(change > 0.0, String(t"parameter {i}"))
    assert_true(trainer.train_epoch(data).loss < first.loss)
    _ = trainer.evaluate(data)


def test_evaluation_counts() raises:
    var trainer = ImageTrainer(_config("vicreg", 1))
    var data = _data(70, 3)
    # A probe that always answers class 1.
    _ = trainer.probe.classifier.weight.assign(
        Tensor.zeros(10, 32).contiguous().realize()
    )
    var bias = List[Float64](length=10, fill=0.0)
    bias[1] = 3.0
    guard case .some(b) = trainer.probe.classifier.bias else:
        raise Error("the probe has no bias")
    _ = b.assign(Tensor.from_list(bias, [10]))
    var before = _snapshot(trainer)
    # Whatever the mode, it uses the running estimates and keeps them.
    Tensor.train(True)
    assert_equal(trainer.evaluate(data).accuracy, 50.0)
    assert_true(Tensor.training())
    Tensor.train(False)
    assert_equal(_snapshot(trainer), before)


def test_every_epoch_has_its_own_order() raises:
    var data = _data(40, 9)
    var trainer = ImageTrainer(_config("vicreg", 2))
    var first = trainer.batches(data)
    assert_equal(len(first), 1)  # 8 images are left over
    assert_equal(len(first[0]), 32)
    _ = trainer.train_epoch(data)
    assert_true(trainer.batches(data)[0] != first[0])


def _check_resume(loss: String) raises:
    var data = _data(96, 4)
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/checkpoint.safetensors")
        var whole = ImageTrainer(_config(loss, 4))
        for i in range(4):
            if i == 2:
                whole.save(path)
            _ = whole.train_epoch(data)
        var config = _config(loss, 4)
        config.set("model.width", "4")
        var rest = ImageTrainer(config)
        rest.resume(path)
        assert_equal(rest.epoch(), 2)
        for _ in range(2):
            _ = rest.train_epoch(data)
        assert_equal(_snapshot(rest), _snapshot(whole))


def test_resume_is_exact() raises:
    _check_resume("vicreg")
    _check_resume("bcs")


def test_learning_rates_lag_as_upstream() raises:
    var config = _config("vicreg", 5)
    config.set("optim.warmup_epochs", "2")
    var trainer = ImageTrainer(config)
    var data = _data(32, 5)
    var rates = List[Float64]()
    for _ in range(4):
        rates.append(trainer.optimizer.lr(0))
        _ = trainer.train_epoch(data)
    assert_equal(rates[0], 0.3)
    assert_equal(rates[1], 3e-5)
    assert_equal(rates[2], 0.3)
    assert_equal(rates[3], 0.3)
    assert_equal(trainer.optimizer.lr(1), trainer.optimizer.lr(0))


def test_the_probe_does_not_train_the_model() raises:
    var data = _data(32, 6)
    var config = _config("vicreg", 2)
    var a = ImageTrainer(config)
    config.set("optim.probe_lr", "0.0")
    var b = ImageTrainer(config)
    # Different probes from the start.
    _ = b.probe.classifier.weight.assign(
        (b.probe.classifier.weight.detach() * 3.0).realize()
    )
    _ = a.train_epoch(data)
    _ = b.train_epoch(data)
    var pa = a.model.parameters()
    var pb = b.model.parameters()
    for i in range(len(pa)):
        assert_equal(pa[i].tolist(), pb[i].tolist())


def test_gpu_agrees() raises:
    """Two steps and an evaluation on the GPU give the CPU's numbers, up to
    rounding (a few more steps magnify it, as they do a change of 1e-7 in
    the images), nothing falls back to the CPU, and a checkpoint moves
    between devices."""
    if not has_gpu():
        return
    var train = _data(64, 1)
    var test = _data(70, 2)
    for loss in ["vicreg", "bcs"]:
        var config = _config(String(loss), 3)
        # Rounding to 16 bits magnifies the difference of the last bit.
        config.set("training.use_amp", "false")
        var cpu = ImageTrainer(config)
        var a = cpu.train_epoch(train)
        var at_cpu = cpu.evaluate(test)
        config.set("meta.device", "cuda")
        var staged = graph()[].stats.kernels_staged
        var gpu = ImageTrainer(config)
        for p in gpu.model.parameters():
            assert_true(p.device() == Device.CUDA)
        var b = gpu.train_epoch(train)
        var at_gpu = gpu.evaluate(test)
        assert_equal(graph()[].stats.kernels_staged, staged)
        check_near(b.loss, a.loss, loss)
        check_near(b.invariance, a.invariance, loss)
        check_near(b.probe_loss, a.probe_loss, loss)
        check_near(at_gpu.loss, at_cpu.loss, loss)
        with TemporaryDirectory() as dir:
            var path = String(t"{dir}/x.safetensors")
            gpu.save(path)
            cpu.resume(path)
            assert_equal(_snapshot(cpu), _snapshot(gpu))
            var again = ImageTrainer(config)
            again.resume(path)
            assert_equal(_snapshot(again), _snapshot(gpu))
            assert_equal(
                again.train_epoch(train).loss, gpu.train_epoch(train).loss
            )


def test_run_writes_a_log_and_checkpoints() raises:
    with TemporaryDirectory() as dir:
        var config = _config("bcs", 3)
        config.set("meta.out_dir", String(t"{dir}/a/b"))
        config.set("logging.save_every", "2")
        config.set("model.use_projector", "false")
        var trainer = ImageTrainer(config)
        trainer.run(_data(64, 7), _data(10, 8))
        assert_equal(trainer.epoch(), 3)
        assert_true(exists(String(t"{dir}/a/b/latest.safetensors")))
        assert_true(exists(String(t"{dir}/a/b/epoch_2.safetensors")))
        var log: String
        with open(String(t"{dir}/a/b/log.csv"), "r") as f:
            log = f.read()
        var lines = log.splitlines()
        assert_equal(len(lines), 4)
        assert_true(lines[0].startswith("epoch,lr,loss,invariance,bcs,"))
        for i in range(4):
            assert_equal(len(List(lines[i].split(","))), 10)


def test_mixed_precision() raises:
    """With `bfloat16` products, eb_jepa's default, training goes nearly as
    it does without them, and weights stay in `float32`."""
    var train = _data(128, 1)
    var test = _data(70, 2)
    for loss in ["vicreg", "bcs"]:
        var config = _config(String(loss), 3)
        assert_true(config.use_amp)
        var mixed = ImageTrainer(config)
        config.set("training.use_amp", "false")
        var full = ImageTrainer(config)
        var a = mixed.train_epoch(train)
        var b = full.train_epoch(train)
        assert_true(a.loss != b.loss, "nothing was rounded")
        assert_true(
            abs(a.loss - b.loss) < 0.02 * b.loss, String(t"{a.loss}, {b.loss}")
        )
        assert_true(isfinite(mixed.evaluate(test).loss))
        for p in mixed.model.parameters():
            assert_true(p.dtype() == DT.float32)


def test_errors() raises:
    var c = ImageConfig()
    c.set("training.dtype", "bfloat16")
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        c.set("training.dtype", "float16")
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        c.set("optim.lrr", "1")
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        c.set("loss.type", "simclr")
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        c.set("model.type", "vit_l")
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        c.set("data.batch_size", "0")
    var trainer = ImageTrainer(_config("vicreg", 1))
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = trainer.train_epoch(_data(20, 1))
    # In the last layer: a rectifier would turn NaN into 0.
    guard case .some(ref projector) = trainer.model.projector else:
        raise Error("the model has no projector")
    ref w = projector.fc3.weight
    _ = w.assign((w.detach() / 0.0).contiguous().realize())
    with assert_raises(check=lambda (e: TensorError): e.kind == .numeric):
        _ = trainer.train_epoch(_data(32, 1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
