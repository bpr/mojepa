"""Training `ac_video_jepa`, small: it learns, evaluates, and goes on from a
checkpoint as if it had not stopped."""

from std.os.path import exists
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor, graph
from mojepa.ac_video_training import ActionConfig, ActionTrainer


def _config(epochs: Int) raises -> ActionConfig:
    """Narrow networks in a small world."""
    var c = ActionConfig()
    c.rooms.side = 33
    c.rooms.wall_padding = 12
    c.channels = [4, 4, 4]
    c.features = 16
    c.set("model.nsteps", "3")
    c.set("data.sample_length", "5")
    c.set("data.batch_size", "8")
    c.set("data.size", "64")
    c.set("optim.epochs", String(epochs))
    c.set("optim.lr", "0.003")
    c.set("planner.plan_length", "4")
    c.set("planner.n_iters", "2")
    c.set("planner.num_samples", "10")
    c.set("planner.num_elites", "3")
    c.set("env.n_allowed_steps", "4")
    c.set("meta.num_eval_episodes", "2")
    c.set("logging.log_every", "0")
    c.set("meta.out_dir", "")
    return c^


def _snapshot(trainer: ActionTrainer) raises -> List[Float64]:
    var out = List[Float64]()
    for t in trainer.state().tensors:
        out.extend(t.tolist())
    return out^


def test_learns() raises:
    var trainer = ActionTrainer(_config(12))
    var first = trainer.train_epoch()
    assert_equal(trainer.epoch(), 1)
    # The loss is the weighted sum of its terms.
    var sum = (
        first.prediction
        + 16 * first.variance
        + 8 * first.covariance
        + 12 * first.similarity
        + first.inverse
    )
    assert_true(abs(sum - first.loss) < 1e-4 * first.loss)
    var before = trainer.evaluate_unroll()
    var last = first.copy()
    var hits = graph()[].stats.schedule_hits
    var schedules = graph()[].stats.schedules
    for _ in range(11):
        last = trainer.train_epoch()
    # Only the first steps plan.
    assert_equal(
        graph()[].stats.schedule_hits - hits,
        graph()[].stats.schedules - schedules,
    )
    assert_true(
        last.loss < 0.8 * first.loss, String(t"{first.loss} {last.loss}")
    )
    assert_true(
        last.position < 0.5 * first.position,
        String(t"{first.position} {last.position}"),
    )
    var after = trainer.evaluate_unroll()
    assert_true(after.positions[0] < before.positions[0])


def test_evaluation_changes_nothing() raises:
    var trainer = ActionTrainer(_config(1))
    var before = _snapshot(trainer)
    Tensor.train(True)
    var a = trainer.evaluate_unroll()
    var b = trainer.evaluate_planning()
    assert_true(Tensor.training())
    assert_equal(_snapshot(trainer), before)
    assert_equal(trainer.evaluate_unroll().states, a.states)
    assert_equal(trainer.evaluate_planning().distances, b.distances)


def test_head_does_not_train_the_model() raises:
    var results = List[List[Float64]]()
    for scale in [1.0, 5.0]:
        var trainer = ActionTrainer(_config(1))
        for p in trainer.head.parameters():
            _ = p.assign((p.detach() * scale).contiguous().realize())
        _ = trainer.train_epoch()
        var values = List[Float64]()
        for p in trainer.model.parameters():
            values.extend(p.tolist())
        results.append(values^)
    assert_equal(results[0], results[1])


def test_resume() raises:
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/checkpoint.safetensors")
        var config = _config(4)
        config.set("model.regularizer.use_proj", "true")
        var whole = ActionTrainer(config)
        for i in range(4):
            if i == 2:
                whole.save(path)
            _ = whole.train_epoch()
        var rest = ActionTrainer(config)
        rest.resume(path)
        assert_equal(rest.epoch(), 2)
        assert_equal(rest.optimizer.lr(0), rest.schedule.lr_at(16))
        for _ in range(2):
            _ = rest.train_epoch()
        assert_equal(_snapshot(rest), _snapshot(whole))


def test_run_writes_files() raises:
    with TemporaryDirectory() as dir:
        var config = _config(3)
        config.set("meta.out_dir", String(t"{dir}/run"))
        config.set("meta.plan_every", "2")
        config.set("logging.save_every_n_epochs", "2")
        var trainer = ActionTrainer(config)
        trainer.run()
        assert_equal(trainer.epoch(), 3)
        assert_true(exists(String(t"{dir}/run/latest.safetensors")))
        assert_true(exists(String(t"{dir}/run/epoch_0.safetensors")))
        assert_true(not exists(String(t"{dir}/run/epoch_1.safetensors")))
        assert_true(exists(String(t"{dir}/run/epoch_2.safetensors")))
        with open(String(t"{dir}/run/log.csv"), "r") as f:
            var text = f.read()
            var lines = text.splitlines()
            assert_equal(len(lines), 4)
            var columns = len(lines[0].split(","))
            assert_equal(columns, 21)
            for line in lines:
                assert_equal(len(line.split(",")), columns)
            # Only the second epoch was evaluated by planning.
            assert_equal(String(lines[1].split(",")[8]), "")
            assert_true(String(lines[2].split(",")[8]) != "")


def test_settings() raises:
    var c = ActionConfig()
    c.set("data.fix_wall", "true")
    assert_true(c.rooms.fixed)
    c.set("data.fix_wall", "false")
    assert_true(not c.rooms.fixed)
    c.set("planner.planner_name", "cem")
    assert_equal(c.planner.std, 1.5)
    with assert_raises(contains="not true or false"):
        c.set("data.fix_wall", "yes")
    with assert_raises(contains="no setting 'model.width'"):
        c.set("model.width", "3")
    c.set("data.size", "100")
    with assert_raises(contains="batches of 384 from 100"):
        _ = ActionTrainer(c)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
