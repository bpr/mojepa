# mojepa

A port of [eb_jepa](https://github.com/facebookresearch/eb_jepa)
(energy-based joint-embedding predictive architectures) from PyTorch to
Mojo. Early: the layer that replaces PyTorch is here, and `image_jepa`
with its ResNet-18 and vision transformers, on the CPU or an NVIDIA GPU
(the transformers have not been run on a GPU yet).

## Layout

Tensors, automatic differentiation, convolution, `Linear`, `Conv2d`,
`BatchNorm`, and `LayerNorm` come from
[minigrad](https://github.com/bpr/minigrad), used from a checkout beside
this one (`../minigrad`). mojepa adds what eb_jepa needs beyond it:

| Module | Contents |
|---|---|
| `mojepa/functional.mojo` | `erf`, exact `gelu`, losses, padded max pooling, adaptive average pooling, bilinear resizing, transposed convolution |
| `mojepa/nn.mojo` | `ConvTranspose2d`, `GRU`, `MultiheadAttention`, eb_jepa's weight initialization |
| `mojepa/losses.mojo` | `VICRegLoss`, and `BCS`, eb_jepa's SIGReg |
| `mojepa/resnet.mojo` | `ResNet18`, for 32 x 32 images |
| `mojepa/vit.mojo` | `VisionTransformer`, torchvision's, and eb_jepa's sizes `vit_s` and `vit_b` |
| `mojepa/image_jepa.mojo` | `ImageSSL`: a backbone and its projector |
| `mojepa/augment.mojo` | random views of images, equal to Pillow's pixel by pixel |
| `mojepa/cifar10.mojo` | CIFAR-10, and batches of it |
| `mojepa/image_training.mojo` | `ImageTrainer`: the training loop, linear probe, evaluation, and checkpoints |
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
3. `video_jepa` and `ac_video_jepa`: the temporal and inverse-dynamics
   losses, ResUNet and GRU predictors, Impala, rollouts, and planning.

## License

The MIT License (MIT); see [LICENSE](LICENSE).

eb_jepa, which this is a port of, is under the Apache License 2.0.
`mojepa/augment.mojo` also ports pieces of Pillow, and some code follows
torchvision. Their licenses, and the files concerned, are in
[NOTICE](NOTICE).
