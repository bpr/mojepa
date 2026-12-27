"""Trains image_jepa on CIFAR-10.

    tools/get_cifar10.sh
    pixi run image-jepa [SETTING=VALUE ...]

The settings are those of eb_jepa's `image_jepa/cfgs/default.yaml`, under
the same names, such as `optim.epochs=100` or `loss.type=bcs`;
`ImageConfig` in `mojepa/image_training.mojo` lists them. There are also:

    data.dir=DIR          where the .bin files are
    data.train_limit=N    use only the first N training images
    data.test_limit=N     and the first N test images
    meta.load_model=true  go on from latest.safetensors in meta.out_dir
"""

from std.os.path import exists
from std.sys import argv

from mojepa.cifar10 import Cifar10
from mojepa.image_training import ImageConfig, ImageTrainer


def main() raises:
    var config = ImageConfig()
    var directory = String("data/cifar-10-batches-bin")
    var train_limit = 0
    var test_limit = 0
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
            case "data.dir":
                directory = value
            case "data.train_limit":
                train_limit = atol(value)
            case "data.test_limit":
                test_limit = atol(value)
            case "meta.load_model":
                resume = value == "true"
            case _:
                config.set(key, value)

    var train = Cifar10.load(directory, train=True, limit=train_limit)
    var test = Cifar10.load(directory, train=False, limit=test_limit)
    var trainer = ImageTrainer(config)
    var latest = String(t"{config.out_dir}/latest.safetensors")
    if resume:
        trainer.resume(latest)
        print(t"resuming after {trainer.epoch()} epochs")
    elif config.out_dir.byte_length() > 0 and exists(latest):
        raise Error(
            t"{latest} exists: pass meta.load_model=true to go on from it,"
            t" or another meta.out_dir"
        )
    print(
        t"{len(train)} training and {len(test)} test images,"
        t" {config.epochs} epochs, model {config.model}, loss {config.loss}"
    )
    trainer.run(train, test)
