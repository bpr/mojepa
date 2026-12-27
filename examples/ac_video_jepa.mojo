"""Trains ac_video_jepa in the two-rooms world, and plans with it.

    pixi run ac-video-jepa [SETTING=VALUE ...]

The settings are those of eb_jepa's `ac_video_jepa/cfgs`, under the same
names, such as `optim.epochs=3` or `planner.planner_name=cem`;
`ActionConfig` in `mojepa/ac_video_training.mojo` lists them. There are
also:

    meta.load_model=true      go on from latest.safetensors in meta.out_dir
    meta.eval_only_mode=true  only evaluate that checkpoint
"""

from std.os.path import exists
from std.sys import argv
from std.time import perf_counter_ns

from mojepa.ac_video_training import (
    ActionConfig,
    ActionTrainer,
    report_planning,
    report_unroll,
)


def main() raises:
    var config = ActionConfig()
    var resume = False
    var evaluate = False
    var args = argv()
    for i in range(1, len(args)):
        var arg = String(args[i])
        var at = arg.find("=").or_else(0)
        if at == 0:
            raise Error(t"'{arg}' is not SETTING=VALUE")
        var key = String(arg[byte=:at])
        var value = String(arg[byte = at + 1 :])
        match key:
            case "meta.load_model":
                resume = value == "true"
            case "meta.eval_only_mode":
                evaluate = value == "true"
            case _:
                config.set(key, value)

    var latest = String(t"{config.out_dir}/latest.safetensors")
    resume = resume or evaluate
    if not resume and config.out_dir.byte_length() > 0 and exists(latest):
        raise Error(
            t"{latest} exists: pass meta.load_model=true to go on from it,"
            t" or another meta.out_dir"
        )
    var trainer = ActionTrainer(config)
    if resume:
        trainer.resume(latest)
        print(t"resuming after {trainer.epoch()} epochs")
    if evaluate:
        report_unroll(trainer.evaluate_unroll())
        var start = perf_counter_ns()
        var e = trainer.evaluate_planning()
        report_planning(e, Float64(perf_counter_ns() - start) / 1e9)
        return
    print(
        t"{config.epochs} epochs of {config.epoch_size} trajectories,"
        t" {config.steps} steps ahead"
    )
    trainer.run()
