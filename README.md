# mojepa

A port of [eb_jepa](https://github.com/facebookresearch/eb_jepa)
(energy-based joint-embedding predictive architectures) from PyTorch to
Mojo. Early: the layer that replaces PyTorch is here, `image_jepa` with
its ResNet-18 and vision transformers, and `video_jepa`, on the CPU or an
NVIDIA GPU (only `image_jepa` with ResNet-18 has been run on a GPU yet).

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
| `mojepa/augment.mojo` | random views of images, equal to Pillow's pixel by pixel |
| `mojepa/cifar10.mojo` | CIFAR-10, and batches of it |
| `mojepa/moving_mnist.mojo` | Moving MNIST: clips, and maps of where their digits are |
| `mojepa/metrics.mojo` | `average_precision`, scikit-learn's |
| `mojepa/image_training.mojo` | `ImageTrainer`: the training loop, linear probe, evaluation, and checkpoints |
| `mojepa/video_training.mojo` | `VideoTrainer`: the same for `video_jepa` |
| `mojepa/optim.mojo` | `AdamW`, `SGD`, and `LARS` with parameter groups, `clip_grad_norm` |
| `mojepa/schedulers.mojo` | eb_jepa's two warmup and cosine schedules |
| `mojepa/state.mojo` | `StateDict`: PyTorch's tensor names, safetensors checkpoints |
| `mojepa/rearrange.mojo` | einops' `rearrange` |
| `mojepa/modes.mojo` | `no_grad`, `eval_mode` |

## Training image_jepa

```sh
tools/get_cifar10.sh                                   # 170 MB, into data/
pixi run image-jepa                                    # eb_jepa's default.yaml
pixi run image-jepa loss.type=bcs optim.epochs=100     # or other settings
pixi run image-jepa meta.load_model=true               # go on after a stop
```

It writes `log.csv` and checkpoints to `runs/image_jepa` (`meta.out_dir`).
On 8 cores the default takes two to three days. On an NVIDIA GPU, add
`meta.device=cuda`: about 4 hours on an RTX 5070 Ti, holding up to 9 GB of
its memory. For a quick look, make it smaller:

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

By its use at smaller batches on the CPU, ViT-S needs 7 to 8 GB of memory
at this batch size.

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
64, and a step takes about 1.8 GB for each clip of the batch: 1.9 GB at 1,
3.6 GB at 2, and 7.1 GB at 4, measured on the CPU. eb_jepa's default of 64
would take over 100 GB (PyTorch, at 4.1 GB for a batch of 4, some 60 GB).
Smaller batches are not the same experiment. On 8 cores a step takes about
half a second per clip, so an epoch of all 18,000 clips takes 2 to 3 hours;
`data.train_limit` and `data.val_limit` shorten it.

No full training run has been made yet.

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
  with. The `autoregressive` mode is not here yet.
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
- In `float32` only: no autocast.

## Next

1. The first full training run of `image_jepa`, on the GPU.
2. A training run with a ViT backbone.
3. A training run of `video_jepa`, and less memory per clip: minigrad's
   batch normalization keeps two copies of the activations where PyTorch
   keeps one, and padded convolutions keep a padded copy of their input.
4. `ac_video_jepa`: actions, the temporal and inverse-dynamics losses, the
   GRU predictor, Impala, autoregressive rollouts, and planning.

## License

The MIT License (MIT); see [LICENSE](LICENSE).

eb_jepa, which this is a port of, is under the Apache License 2.0.
`mojepa/augment.mojo` also ports pieces of Pillow, and some code follows
torchvision. Their licenses, and the files concerned, are in
[NOTICE](NOTICE).
