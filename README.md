# mojepa

A port of [eb_jepa](https://github.com/facebookresearch/eb_jepa)
(energy-based joint-embedding predictive architectures) from PyTorch to
Mojo. All three of its examples are here: `image_jepa` with its ResNet-18
and vision transformers, `video_jepa`, and `ac_video_jepa` with its world
and its planners, on the CPU or an NVIDIA GPU. Trained in full, each gets
about the results of eb_jepa, though the vision transformer does so only with
some seeds; see below.

## Layout

Tensors, automatic differentiation, convolution, `Linear`, `Conv2d`,
`BatchNorm`, and `LayerNorm` come from
[minigrad](https://github.com/bpr/minigrad), used from a checkout beside
this one (`../minigrad`). mojepa adds what eb_jepa needs beyond it:

| Module | Contents |
|---|---|
| `mojepa/functional.mojo` | `erf`, exact `gelu`, losses, padded max pooling, adaptive average pooling, bilinear resizing, transposed convolution |
| `mojepa/nn.mojo` | `ConvTranspose2d`, `GRU`, `MultiheadAttention`, eb_jepa's weight initialization |
| `mojepa/losses.mojo` | `VICRegLoss`, `BCS` (eb_jepa's SIGReg), and `VCLoss`, for video |
| `mojepa/resnet.mojo` | `ResNet18`, for 32 x 32 images, and `ResNet5`, for frames of video |
| `mojepa/unet.mojo` | `ResUNet`, the predictor of `video_jepa` |
| `mojepa/vit.mojo` | `VisionTransformer`, torchvision's, and eb_jepa's sizes `vit_s` and `vit_b` |
| `mojepa/image_jepa.mojo` | `ImageSSL`: a backbone and its projector |
| `mojepa/video_jepa.mojo` | `VideoJEPA`, and the `ImageDecoder` and `DetHead` that show what it learns |
| `mojepa/ac_video_jepa.mojo` | `ActionJEPA`: the Impala encoder, the GRU predictor, and the losses with actions; `PositionHead`, which shows what it learns |
| `mojepa/two_rooms.mojo` | The two-rooms world: its rules, images, and training data, and `RoomsEnv` to act in |
| `mojepa/planning.mojo` | `Planner` (MPPI and the cross-entropy method), and evaluations of plans and predictions |
| `mojepa/augment.mojo` | random views of images, equal to Pillow's pixel by pixel |
| `mojepa/cifar10.mojo` | CIFAR-10, and batches of it |
| `mojepa/moving_mnist.mojo` | Moving MNIST: clips, and maps of where their digits are |
| `mojepa/metrics.mojo` | `average_precision`, scikit-learn's |
| `mojepa/image_training.mojo` | `ImageTrainer`: the training loop, linear probe, evaluation, and checkpoints |
| `mojepa/video_training.mojo` | `VideoTrainer`: the same for `video_jepa` |
| `mojepa/ac_video_training.mojo` | `ActionTrainer`: the same for `ac_video_jepa` |
| `mojepa/optim.mojo` | `AdamW`, `SGD`, and `LARS` with parameter groups, `clip_grad_norm` |
| `mojepa/schedulers.mojo` | eb_jepa's two warmup and cosine schedules |
| `mojepa/state.mojo` | `StateDict`: PyTorch's tensor names, safetensors checkpoints |
| `mojepa/rearrange.mojo` | einops' `rearrange` |
| `mojepa/modes.mojo` | `no_grad`, `eval_mode` |

## Using it from another project

mojepa runs on Linux (x86-64 and ARM) and on macOS (Apple silicon). In a
[pixi](https://pixi.sh) project with Mojo 1.3 or 1.4, add
[Mojo Forge](https://prefix.dev/channels/mojo-forge) to the channels in
`pixi.toml`, and then mojepa, which brings minigrad:

```toml
channels = ["https://conda.modular.com/max", "conda-forge", "https://forge.mojolang.org"]
```

```sh
pixi add mojepa
```

`from mojepa import ImageSSL` then works without any `-I`. The training
programs described next are not in the package: they need a checkout of this
repository, and one of minigrad beside it.

## Training image_jepa

```sh
tools/get_cifar10.sh                                   # 170 MB, into data/
pixi run image-jepa                                    # eb_jepa's default.yaml
pixi run image-jepa loss.type=bcs optim.epochs=100     # or other settings
pixi run image-jepa meta.load_model=true               # go on after a stop
```

It writes `log.csv` and checkpoints to `runs/image_jepa` (`meta.out_dir`).
On 8 cores the default takes two to three days and 4 GB of memory. On an
NVIDIA GPU, add `meta.device=cuda`: about 4 hours on an RTX 5070 Ti, before
mixed precision. It holds about 2 GB there, or 3 with
`training.use_amp=false`.

**Result.** With the default settings but `training.use_amp=false`, on an
A10 and with `MINIGRAD_MATMUL_PRECISION=medium`, the linear probe gets 89.5% of the test
images right after 300 epochs (one seed). eb_jepa
[reports](https://github.com/facebookresearch/eb_jepa/tree/main/examples/image_jepa)
90.1% for the best settings of its search with this loss. The run took 6.7
hours and cost $11 (see "On a cloud GPU").

For a quick look, make it smaller:

```sh
pixi run image-jepa model.width=16 model.proj_hidden_dim=256 \
    model.proj_output_dim=256 data.train_limit=5000 data.test_limit=2000 \
    optim.epochs=10 optim.warmup_epochs=2 meta.out_dir=runs/small
```

For a vision transformer, with the settings of eb_jepa's
`transformers.yaml` (`model.type=vit_b` for the larger one):

```sh
pixi run image-jepa model.type=vit_s data.batch_size=512 \
    loss.std_coeff=25 loss.cov_coeff=1 optim.epochs=100 \
    meta.out_dir=runs/vit_s
```

At this batch size ViT-S holds 4.3 GB of GPU memory.

**Result: it depends on the seed.** The best full run, in mixed precision on an
A10, got 41.9% of the test images right with the linear probe after 100 epochs,
with a loss of 0.790. Another, with the same seed but a version of minigrad that
rounds differently, got stuck early and ended at 23.6%, with 1.169. eb_jepa
publishes no accuracy for its transformers; its own program, run once with the
same settings but in `float16`, gets 41.6%, with a loss of 0.796.

Over the first 25 epochs, 4 of 8 runs trained well, with a loss of about 1.4
by then, and 4 were stuck at 1.9 or more: two of each with minigrad's kernels
before and after they were made faster. eb_jepa's program trained well in 3 of 4
runs, and in the fourth, with `bfloat16`, all its embeddings became equal. These
are too few runs to say whether one fails more often than the other. If the loss
is still near 2 after 20 epochs, try another `meta.seed`. An epoch takes 18 s, as
in PyTorch.

## Training video_jepa

```sh
tools/get_moving_mnist.sh                              # 820 MB, into data/
pixi run video-jepa data.batch_size=4                  # eb_jepa's default.yaml
pixi run video-jepa data.batch_size=4 model.steps=2    # or other settings
pixi run video-jepa data.batch_size=4 meta.load_model=true  # go on
```

The model learns to predict the representations of a video's next frames.
A detection head, which does not train it, finds the digits in them: the
mean average precision (`mAP`) on *predicted* frames, 1 to 7 steps ahead,
is the measure of how well it sees the future. The log and checkpoints go
to `runs/video_jepa`.

**Choose the batch size by memory.** The encoder keeps every frame at 64 x
64, and a step takes about 0.7 GB for each clip of the batch: 0.9 GB at 1,
1.6 GB at 2, and 3.0 GB at 4, measured on the CPU. eb_jepa's default of 64
holds 39 GB of GPU memory, and takes 1.03 s per step on an RTX PRO 6000, or
0.89 s with `MINIGRAD_MATMUL_PRECISION=medium`, both measured before
`tools/gpu_cloud.py` avoided a delay on that cloud. (PyTorch, at 4.1 GB for a
batch of 4 on the CPU, would take some 60 GB.)
Smaller batches are not the same experiment. On 8 cores a step takes about
half a second per clip, so an epoch of all 18,000 clips takes 2 to 3 hours;
`data.train_limit` and `data.val_limit` shorten it.

**Result.** With eb_jepa's settings (50 epochs at a batch of 64), on an RTX
PRO 6000 and with `MINIGRAD_MATMUL_PRECISION=medium`, `mAP` is 0.619 after
the last epoch, from 0.749 at 1 step ahead to 0.411 at 7 (one seed). eb_jepa
[reports](https://github.com/facebookresearch/eb_jepa/tree/main/examples/video_jepa)
0.607 for these loss weights, the best of its table. The highest was 0.696,
after epoch 18; from there it fell while the training loss went on falling.
The run took 3.5 hours of training and cost $15.

## Training ac_video_jepa

```sh
pixi run ac-video-jepa meta.device=cuda                # eb_jepa's train.yaml
pixi run ac-video-jepa data.batch_size=32 meta.plan_every=0   # on the CPU
pixi run ac-video-jepa meta.load_model=true            # go on after a stop
pixi run ac-video-jepa meta.eval_only_mode=true        # only evaluate
```

The model learns what actions do in a world of two rooms, where a dot has
to pass a door. There is nothing to download: the world makes new
trajectories for every step. After an epoch the model plans its way to
goals in the other room, 20 times: the `success_rate` in `log.csv` is the
measure of what it has learned. The log and checkpoints go to
`runs/ac_video_jepa`.

**Memory grows with the batch.** Measured on the CPU, the process takes 0.7
GB at a batch of 8, 1.7 to 1.9 GB at 32 (PyTorch 1.2 GB), and 3.1 GB at 64,
where the tensors themselves take 1.5 GB. That was without mixed precision,
which nearly halves the tensors. eb_jepa's default of 384 holds 6.7 GB of GPU
memory, or 12.1 with `training.use_amp=false`. At 32, a step takes
0.6 to 0.7 seconds on 8 cores, and an epoch of 100,000 trajectories some 35
minutes.

**Planning takes a while on the CPU.** Each action tries 200 sequences of 90
actions 20 times over, which takes 0.5 to 0.6 seconds on 8 cores, and less
near the end of an episode. By that, an evaluation of 20 episodes takes
about half an hour. It is slower beside other
work: with 12 other busy programs on 8 cores, an action usually takes 1 to 2
seconds, and with more, 5 or so. Turn it off with `meta.plan_every=0`, or
make it smaller, with `meta.num_eval_episodes`, `planner.n_iters`, and
`planner.num_samples`.
`planner.planner_name=cem` chooses the other planner.

**Result.** Trained with eb_jepa's settings on an RTX PRO 6000 (12 epochs of
64 seconds), the model reached the goal in 48 of 50 episodes, or 96%; the
[paper](https://arxiv.org/abs/2602.03604) reports 97%. That evaluation took
20 minutes. A run at a batch of 64 instead of 384 reached it in 9 of 20.

## On a cloud GPU

`tools/gpu_cloud.py` runs a command on [Modal](https://modal.com), which
bills by the second, with this checkout and `../minigrad` as they are:

```sh
uv tool install modal && modal setup                   # once
modal run tools/gpu_cloud.py                           # tools/gpu_check.sh
GPU=RTX-PRO-6000 MINUTES=30 modal run tools/gpu_cloud.py --command "..."
```

Start several a few seconds apart, as Modal limits how often. `modal billing
report --for today` shows what they cost. Give a long run `--detach` and
`meta.out_dir=/keep/NAME`: it then goes on without this machine, and `modal
volume get mojepa-runs NAME` fetches what it wrote.

The processors there are several times slower than a desktop's, so what the
CPU does counts. `image_jepa` and `video_jepa` make a batch in several
threads, and the next one while the GPU computes. In mixed precision, the
default of `image_jepa` and `ac_video_jepa`, a step of the first at 256 takes
0.21 s on an A10, and one of the second at 384 takes 0.46 s. For what trains
in `float32`, `MINIGRAD_MATMUL_PRECISION=medium` rounds only the operands of
products to `bfloat16`: those steps then take 0.26 and 0.60 s, instead of
0.42 and 0.70.

Modal's sandbox makes a system call that Mojo's memory allocator relies on a
thousand times slower, which used to take up to half of a step.
`tools/gpu_cloud.py` preloads `tools/getcpu.c` to avoid it.

## Developing

```sh
pixi run test                          # all tests
pixi run test tests/test_optim.mojo    # one file
pixi run format
pixi run fixtures                      # regenerate PyTorch's values (needs uv)
```

The tests compare values and gradients with PyTorch 2.6.0, eb_jepa's
version, from `tests/data/torch.safetensors`. To cover something new, add
a case to `tools/gen_torch_fixtures.py`.

## Differences from PyTorch

- Everything is lazy. Call `backward()` before reading the loss, and pass
  the loss to the optimizer: `opt.step([loss])`.
- `Tensor.gelu()` is minigrad's tanh approximation; `mojepa.gelu` is
  PyTorch's default.
- `ParamGroup`'s weight decay defaults to 0, where `torch.optim.AdamW`'s
  is 0.01.
- `BCS` draws its directions from minigrad's generator, so they are not
  PyTorch's. Its step count can be saved in a checkpoint; eb_jepa's is not.
- `relu()` of NaN is 0, as in tinygrad, where PyTorch's is NaN: a network
  that has diverged may not show it in its loss.
- `video_jepa`'s validation videos and their order are eb_jepa's (NumPy's
  permutation), but the order of training clips is not.
- eb_jepa's `ImageDecoder` ignores the size of the representation it is
  given and always expects 16 channels. Here it takes any `model.dstc`.
- `video_jepa`'s checkpoints hold the decoder and the detection head too;
  eb_jepa's resume starts these anew. Its log has an epoch's averages, not
  the values of the last step, and it writes no videos.
- `VideoJEPA.unroll` predicts from the encoder's representations of all
  frames, eb_jepa's `parallel` mode, which is what `video_jepa` trains
  with. `ActionJEPA.unroll` is the `autoregressive` mode, for
  `ac_video_jepa`.
- `ac_video_jepa`'s representations are vectors, `(B, T, D)`, where
  eb_jepa gives them a height and a width of 1. So the setting
  `spatial_as_samples` would do nothing. `sim_t_after_proj` and
  `idm_after_proj`, which eb_jepa has off, are not here.
- The two-rooms world follows eb_jepa's rules, but its trajectories and
  episodes come from another generator. Expert and wall-bumping
  trajectories, layouts kept for validation, and the `easy` level, all
  off in eb_jepa's configurations, are not here.
- In eb_jepa's environment, a dot that moves exactly up or down into a
  wall gets NaN for a position. Here it bounces off as from any other
  direction.
- `ac_video_jepa` is evaluated after an epoch; eb_jepa also compares
  predictions every 50 steps, and writes pictures of episodes. A resumed
  run goes on with the position head's optimizer; eb_jepa's starts it
  anew.
- Random views use a generator of their own, seeded by the run, the epoch,
  and the image, so they are not those of a PyTorch run.
- Settings are given as `name=value` with eb_jepa's names; there are no
  YAML files, sweeps, or `wandb`.
- eb_jepa's configurations set `model.patch_size` to 2, but its program
  ignores that and cuts patches of 8. Here the setting works, and 8 is its
  default.
- `MultiheadAttention` is self-attention, without a mask, and
  `VisionTransformer` has no dropout and no classifier.
- Training mode is global, not per module.
- Mixed precision (`training.use_amp`, on by default, as in eb_jepa) is in
  `bfloat16` only: `float16` would need the loss scaled. eb_jepa evaluates
  `image_jepa`'s probe in `float16`; here it is `bfloat16` too. As in
  eb_jepa, `video_jepa` trains in `float32`.

## Trying a GPU

```sh
tools/gpu_check.sh           # what this GPU can take, step by step
tools/gpu_check.sh soak 10   # then ten minutes of training
```

The first runs the GPU tests one file at a time, then a few steps of each
model at its full width on made-up data, doubling the batch while the next
one should fit in 60% of the free GPU memory (`MINIGRAD_CUDA_MEMORY=N`, in
MiB, to choose). It prints the time, the memory, and the slowest kernel of
each, and stops at the first failure or error of the driver. It needs no
dataset, and refuses a GPU that drives a display. `DEVICE=cpu` rehearses
it without a GPU.

## License

The MIT License (MIT); see [LICENSE](LICENSE).

eb_jepa, which this is a port of, is under the Apache License 2.0.
`mojepa/augment.mojo` also ports pieces of Pillow, and some code follows
torchvision. Their licenses, and the files concerned, are in
[NOTICE](NOTICE).
