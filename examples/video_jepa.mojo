"""Trains video_jepa on Moving MNIST.

    tools/get_moving_mnist.sh
    pixi run video-jepa [SETTING=VALUE ...]

The settings are those of eb_jepa's `video_jepa/cfgs/default.yaml`, under
the same names, such as `optim.epochs=20` or `model.steps=2`;
`VideoConfig` in `mojepa/video_training.mojo` lists them. There are also:

    data.path=FILE        the dataset
    data.train_limit=N    use only the first N training clips
    data.val_limit=N      and the first N validation clips
    meta.load_model=true  go on from latest.safetensors in meta.out_dir
"""

from std.os.path import exists
from std.sys import argv

from mojepa.moving_mnist import Videos, split_videos
from mojepa.video_training import VideoConfig, VideoTrainer


def main() raises:
    var config = VideoConfig()
    var path = String("data/mnist_test_seq.npy")
    var train_limit = 0
    var val_limit = 0
    var resume = False
    var args = argv()
    for i in range(1, len(args)):
        var arg = String(args[i])
        var at = arg.find("=").or_else(0)
        if at == 0:
            raise Error(t"'{arg}' is not SETTING=VALUE")
        var key = String(arg[byte=:at])
        var value = String(arg[byte = at + 1 :])
        match key:
            case "data.path":
                path = value
            case "data.train_limit":
                train_limit = atol(value)
            case "data.val_limit":
                val_limit = atol(value)
            case "meta.load_model":
                resume = value == "true"
            case _:
                config.set(key, value)

    var latest = String(t"{config.out_dir}/latest.safetensors")
    if not resume and config.out_dir.byte_length() > 0 and exists(latest):
        raise Error(
            t"{latest} exists: pass meta.load_model=true to go on from it,"
            t" or another meta.out_dir"
        )
    var data = split_videos(
        Videos.load(path), train_limit=train_limit, validation_limit=val_limit
    )
    var trainer = VideoTrainer(config)
    if resume:
        trainer.resume(latest)
        print(t"resuming after {trainer.epoch()} epochs")
    print(
        t"{len(data.train)} training and {len(data.validation)} validation"
        t" clips, {config.epochs} epochs, {config.steps} steps ahead"
    )
    trainer.run(data.train, data.validation)
