# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.6.0", "torchvision==0.21.0", "pillow==11.0.0", "numpy", "safetensors", "einops", "opencv-python-headless==4.10.0.84", "scikit-learn==1.5.2"]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# ///
"""Write tests/data/torch.safetensors: what PyTorch computes.

    pixi run fixtures        # uv fetches PyTorch into its own cache

The tests compare mojepa with these values. Each case is a group of
tensors named `case/tensor`: its inputs, its outputs, and the gradients
of `(out * cot).sum()` as `case/d_input`. PyTorch 2.6.0 is eb_jepa's pin.
"""

import pathlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from einops import rearrange
from safetensors.torch import save_file

OUT = {}


def put(name, t):
    OUT[name] = t.detach().clone().contiguous()


def case(name, fn, **inputs):
    """Record `fn(**inputs)` and the gradient of every input."""
    ins = {k: v.clone().requires_grad_() for k, v in inputs.items()}
    out = fn(**ins)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()
    put(f"{name}/out", out)
    put(f"{name}/cot", cot)
    for k, v in ins.items():
        put(f"{name}/{k}", v)
        put(f"{name}/d_{k}", v.grad)


def module(name, m, *xs, call=None):
    """Record a layer: its parameters under `case/p.<state dict name>`."""
    for k, v in m.state_dict().items():
        if v.is_floating_point():
            put(f"{name}/p.{k}", v)
    xs = [x.clone().requires_grad_() for x in xs]
    out = call(m, *xs) if call else m(*xs)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()
    put(f"{name}/out", out)
    put(f"{name}/cot", cot)
    for i, x in enumerate(xs):
        put(f"{name}/x{i}", x)
        put(f"{name}/d_x{i}", x.grad)
    for k, p in m.named_parameters():
        put(f"{name}/dp.{k}", p.grad)
    for k, b in m.named_buffers():
        if b.is_floating_point():
            put(f"{name}/after.{k}", b)


def functional():
    r = torch.randn
    case("gelu", lambda x: F.gelu(x), x=torch.cat([torch.linspace(-6, 6, 61), r(20)]))
    case("erf", lambda x: torch.erf(x), x=torch.linspace(-4, 4, 80))
    case("mse", lambda a, b: F.mse_loss(a, b), a=r(5, 7), b=r(5, 7))
    case("bce", lambda p, y: F.binary_cross_entropy(p, y), p=torch.rand(4, 6), y=torch.rand(4, 6))
    # All negative, so zero padding would win a maximum.
    case("max_pool", lambda x: F.max_pool2d(x, 3, 2, 1), x=-r(2, 3, 9, 8).abs() - 1)
    for h, w in [(1, 1), (8, 8), (3, 5)]:
        case(f"adaptive_{h}_{w}", lambda x: F.adaptive_avg_pool2d(x, (h, w)), x=r(2, 3, 16, 11))
    for h, w in [(9, 7), (17, 23), (4, 3)]:
        case(
            f"bilinear_{h}_{w}",
            lambda x: F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False),
            x=r(2, 3, 8, 6),
        )
    for k, s, p, op in [(2, 2, 0, 0), (3, 2, 1, 1), (4, 2, 1, 0), (3, 1, 0, 0), (2, 3, 0, 0)]:
        case(
            f"convt_{k}_{s}_{p}_{op}",
            lambda x, w, b: F.conv_transpose2d(x, w, b, stride=s, padding=p, output_padding=op),
            x=r(2, 4, 5, 6), w=r(4, 3, k, k), b=r(3),
        )
    x = r(2, 3, 4, 5, 6)
    put("rearrange/x", x)
    y = rearrange(x, "b c t h w -> (b t) c h w")
    put("rearrange/flat", y)
    put("rearrange/mixed", rearrange(x, "b c t (h h2) w -> t (w c) (h2 b) h", h=5))


def layers():
    r = torch.randn
    module("linear", nn.Linear(6, 4), r(5, 6))
    module("conv_strided", nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False), r(2, 3, 9, 9))
    module("conv_grouped", nn.Conv2d(4, 8, 3, padding=1, groups=4), r(2, 4, 6, 7))
    module("conv3d", nn.Conv3d(3, 5, (1, 3, 3), padding="same"), r(2, 3, 4, 5, 6))
    module("bn1d", nn.BatchNorm1d(6), r(16, 6) * 2 + 1)
    module("bn2d", nn.BatchNorm2d(3), r(4, 3, 5, 5) * 2 + 1)
    module("bn2d_eval", nn.BatchNorm2d(3).eval(), r(4, 3, 5, 5) * 2 + 1)
    module("layernorm", nn.LayerNorm(7), r(3, 5, 7) * 3)
    module("convt", nn.ConvTranspose2d(6, 3, 2, 2), r(2, 6, 4, 4))
    module("gru", nn.GRU(3, 5), r(4, 2, 3), r(1, 2, 5), call=lambda m, x, h: m(x, h)[0])


def optimizers():
    """Six steps on fixed gradients, with two parameter groups and a
    learning rate that changes every step."""
    a0, b0 = torch.randn(4, 3), torch.randn(5)
    steps = 6
    ga, gb = torch.randn(steps, 4, 3), torch.randn(steps, 5)
    put("optim/a0", a0), put("optim/b0", b0)
    put("optim/ga", ga), put("optim/gb", gb)

    def run(name, make, clip=None):
        a, b = a0.clone().requires_grad_(), b0.clone().requires_grad_()
        opt = make([{"params": [a], "lr": 1e-2, "weight_decay": 0.1},
                    {"params": [b], "lr": 1e-3, "weight_decay": 0.0}])
        base = [g["lr"] for g in opt.param_groups]
        norms = []
        for i in range(steps):
            for g, lr in zip(opt.param_groups, base):
                g["lr"] = lr * (1 + i)
            a.grad, b.grad = ga[i].clone(), gb[i].clone()
            if clip:
                norms.append(nn.utils.clip_grad_norm_([a, b], clip))
            opt.step()
            put(f"optim/{name}/a{i}", a), put(f"optim/{name}/b{i}", b)
        if clip:
            put(f"optim/{name}/norms", torch.stack(norms))

    run("adamw", lambda g: torch.optim.AdamW(g))
    run("adamw_clip", lambda g: torch.optim.AdamW(g), clip=3.5)
    run("sgd", lambda g: torch.optim.SGD(g, lr=1.0))
    run("sgd_momentum", lambda g: torch.optim.SGD(g, lr=1.0, momentum=0.9))
    run("sgd_nesterov", lambda g: torch.optim.SGD(g, lr=1.0, momentum=0.9, nesterov=True))


def schedules():
    """eb_jepa's CosineWithWarmup (eb_jepa/schedulers.py) and image_jepa's
    WarmupCosineScheduler, restated here to need no eb_jepa checkout."""
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    total, ratio, min_lr = 50, 0.1, 1e-5
    ps = [torch.zeros(1, requires_grad=True) for _ in range(2)]
    opt = torch.optim.AdamW([{"params": [ps[0]], "lr": 1e-3}, {"params": [ps[1]], "lr": 2e-2}])
    warm = int(ratio * total)
    sched = SequentialLR(opt, milestones=[warm], schedulers=[
        LinearLR(opt, start_factor=1e-8, end_factor=1.0, total_iters=warm),
        CosineAnnealingLR(opt, T_max=total - warm, eta_min=min_lr)])
    rows = [[g["lr"] for g in opt.param_groups]]
    for _ in range(total + 5):
        opt.step()
        sched.step()
        rows.append([g["lr"] for g in opt.param_groups])
    put("sched/cosine_with_warmup", torch.tensor(rows, dtype=torch.float64))

    warmup, epochs, base, start, low = 10, 40, 0.3, 3e-5, 1e-4
    lrs = []
    for e in range(epochs):
        if e < warmup:
            lrs.append(start + e * (base - start) / (warmup - 1))
        else:
            c = torch.cos(torch.tensor((e - warmup) / (epochs - warmup) * 3.14159))
            lrs.append(float(low + 0.5 * (base - low) * (1 + c)))
    put("sched/warmup_cosine", torch.tensor(lrs, dtype=torch.float64))


# ---- eb_jepa's losses, from eb_jepa/losses.py (Apache-2.0, Meta
# Platforms), with its classes as functions and the random directions as
# an argument.


def hinge_std(x, margin=1.0):
    x = x - x.mean(dim=0, keepdim=True)
    return torch.mean(F.relu(margin - torch.sqrt(x.var(dim=0) + 0.0001)))


def covariance(x):
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / (x.shape[0] - 1)
    n = cov.shape[0]
    return cov.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten().pow(2).mean()


def vicreg(z1, z2, std_coeff, cov_coeff):
    return (
        F.mse_loss(z1, z2)
        + std_coeff * (hinge_std(z1) + hinge_std(z2))
        + cov_coeff * (covariance(z1) + covariance(z2))
    )


def epps_pulley(x, t_min=-3, t_max=3, n_points=10):
    t = torch.linspace(t_min, t_max, n_points)
    exp_f = torch.exp(-0.5 * t**2)
    ecf = (1j * (x.unsqueeze(2) * t)).exp().mean(0)
    return torch.trapz(exp_f * (ecf - exp_f).abs() ** 2, t, dim=1)


def bcs(z1, z2, A, lmbd):
    normality = (epps_pulley(z1 @ A).mean() + epps_pulley(z2 @ A).mean()) / 2
    return F.mse_loss(z1, z2) + lmbd * normality


def losses():
    # Features of very different scales, some above the hinge's margin;
    # then a batch that has nearly collapsed; then more features than
    # samples, as with eb_jepa's projectors.
    scale = torch.logspace(-2, 0.7, 12)
    for name, z in [
        ("scaled", torch.randn(32, 12) * scale + torch.randn(12)),
        ("collapsed", torch.randn(1, 12) + 1e-3 * torch.randn(32, 12)),
        ("wide", torch.randn(16, 40)),
    ]:
        other = z + 0.1 * torch.randn_like(z)
        A = torch.randn(z.shape[1], 24)
        A /= A.norm(p=2, dim=0)
        put(f"loss_{name}/A", A)
        case(f"std_{name}", hinge_std, x=z)
        case(f"cov_{name}", covariance, x=z)
        case(f"epps_{name}", epps_pulley, x=z)
        case(f"vicreg_{name}", lambda z1, z2: vicreg(z1, z2, 1.0, 80.0), z1=z, z2=other)
        case(f"bcs_{name}", lambda z1, z2: bcs(z1, z2, A, 10.0), z1=z, z2=other)


# ---- eb_jepa's image_jepa, from examples/image_jepa/main.py (Apache-2.0,
# Meta Platforms)


class NarrowResNet(torchvision.models.ResNet):
    """torchvision's ResNet with its 64 to 512 channels divided, so that
    the parameters fit in a test."""

    narrow = 16

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        if planes == 64:
            self.inplanes = 64 // self.narrow
        return super()._make_layer(block, planes // self.narrow, blocks, stride, dilate)


class ResNet18(nn.Module):
    def __init__(self, narrow=1):
        super().__init__()
        NarrowResNet.narrow = narrow
        self.backbone = NarrowResNet(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2])
        self.backbone.fc = nn.Identity()
        self.backbone.conv1 = nn.Conv2d(3, 64 // narrow, kernel_size=3, stride=1, padding=2, bias=False)
        self.backbone.bn1 = nn.BatchNorm2d(64 // narrow)
        self.backbone.maxpool = nn.Identity()
        self.features_dim = 512 // narrow

    def forward(self, x):
        return self.backbone(x)


class ImageSSL(nn.Module):
    def __init__(self, backbone, features_dim, hidden, out):
        super().__init__()
        self.backbone = backbone
        self.projector = nn.Sequential(
            nn.Linear(features_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, out))

    def forward(self, x):
        features = self.backbone(x)
        return features, self.projector(features)


def lars_step(groups, state, momentum, eta, eps=1e-8):
    """LARS.step with clip_lr and exclude_bias_n_norm."""
    for g in groups:
        for p in g["params"]:
            d_p = p.grad
            p_norm, g_norm = torch.norm(p.data), torch.norm(p.grad.data)
            if p.ndim != 1 and p_norm != 0 and g_norm != 0:
                lars_lr = p_norm / (g_norm + p_norm * g["weight_decay"] + eps)
                lars_lr *= eta
                lars_lr = min(lars_lr / g["lr"], 1)
                d_p = d_p.add(p, alpha=g["weight_decay"])
                d_p = d_p * lars_lr
            if momentum != 0:
                if p not in state:
                    state[p] = torch.clone(d_p).detach()
                else:
                    state[p].mul_(momentum).add_(d_p)
                d_p = state[p]
            p.data.add_(d_p, alpha=-g["lr"])


def image_jepa():
    # An odd size, so that every stride has to round.
    x1, x2 = torch.randn(4, 3, 11, 11), torch.randn(4, 3, 11, 11)
    m = ResNet18(narrow=16)
    module("resnet18", m, x1)
    m.eval()
    put("resnet18/eval", m(x1))
    # Both views in turn, as in training: the running estimates move twice.
    m = ImageSSL(ResNet18(narrow=16), 32, 24, 16)
    module("image_ssl", m, x1, x2, call=lambda m, a, b: torch.cat([m(a)[1], m(b)[1]]))

    # A matrix that is scaled, one that reaches the limit, a vector, a
    # matrix that starts at zero, and one whose gradient is zero at first.
    start = [torch.randn(3, 4), 40 * torch.randn(3, 4), torch.randn(5), torch.zeros(2, 3), torch.randn(2, 3)]
    grads = [[torch.randn_like(p) for p in start] for _ in range(5)]
    grads[0][4].zero_()
    for i, p in enumerate(start):
        put(f"lars/p{i}", p)
        put(f"lars/g{i}", torch.stack([g[i] for g in grads]))
    for name, momentum in [("momentum", 0.9), ("plain", 0.0)]:
        ps = [p.clone() for p in start]
        groups = [
            {"params": ps[:3], "lr": 0.0, "weight_decay": 0.1},
            {"params": ps[3:], "lr": 0.0, "weight_decay": 1e-4}]
        state = {}
        for i, g in enumerate(grads):
            groups[0]["lr"], groups[1]["lr"] = 0.02 * (1 + i), 0.01 * (1 + i)
            for p, d in zip(ps, g):
                p.grad = d.clone()
            lars_step(groups, state, momentum, 0.02)
            for k, p in enumerate(ps):
                put(f"lars/{name}/p{k}_{i}", p)


def augment():
    """torchvision's transforms of Pillow images, for given parameters."""
    from PIL import Image
    from torchvision.transforms import functional as T

    def planes(im):
        return torch.from_numpy(np.array(im)).permute(2, 0, 1)

    # Smooth, with noise and with some gray, black, and white pixels.
    y, x = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    base = torch.stack([128 + 120 * torch.sin(x / 5 + c) * torch.cos(y / 7 - c) for c in range(3)], 2)
    a = (base + 25 * torch.randn(32, 32, 3)).clamp(0, 255).to(torch.uint8)
    a[0, :8], a[1, :8] = 0, 255
    a[2, :16] = a[2, :16, :1]
    im = Image.fromarray(a.numpy())
    big = Image.fromarray(torch.randint(0, 256, (50, 45, 3), dtype=torch.uint8).numpy())
    put("augment/image", planes(im))
    put("augment/big", planes(big))
    for name, src, rects in [
        ("crop", im, [(0, 0, 32, 32), (3, 5, 17, 21), (9, 0, 15, 13), (0, 1, 32, 31), (31, 31, 1, 1)]),
        ("shrink", big, [(0, 0, 50, 45), (2, 3, 41, 33)]),
    ]:
        put(f"augment/{name}_rects", torch.tensor(rects, dtype=torch.int32))
        put(f"augment/{name}", torch.stack([planes(T.resized_crop(src, *r, [32, 32])) for r in rects]))
    for name, fn, factors in [
        ("brightness", T.adjust_brightness, [0.0, 0.6, 0.83, 1.0, 1.17, 1.4]),
        ("contrast", T.adjust_contrast, [0.0, 0.6, 0.83, 1.0, 1.17, 1.4]),
        ("saturation", T.adjust_saturation, [0.0, 0.8, 0.93, 1.0, 1.07, 1.2]),
        ("hue", T.adjust_hue, [-0.5, -0.1, -0.003, 0.0, 0.05, 0.1]),
    ]:
        put(f"augment/{name}_factors", torch.tensor(factors, dtype=torch.float64))
        put(f"augment/{name}", torch.stack([planes(fn(im, f)) for f in factors]))
    put("augment/gray", planes(torchvision.transforms.Grayscale(3)(im)))
    put("augment/solarize", planes(T.solarize(im, 128)))
    put("augment/mirror", planes(T.hflip(im)))
    normalize = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
    put("augment/normalized", normalize(im))


def vit():
    """torchvision's VisionTransformer without its head, as image_jepa
    builds it, but small."""
    module("attention", nn.MultiheadAttention(12, 3, batch_first=True), torch.randn(2, 5, 12),
           call=lambda m, x: m(x, x, x, need_weights=False)[0])
    m = torchvision.models.VisionTransformer(
        image_size=12, patch_size=4, num_layers=2, num_heads=3, hidden_dim=12, mlp_dim=24)
    m.heads = nn.Identity()
    nn.init.normal_(m.class_token)  # it starts at zero
    module("vit", m, torch.randn(3, 3, 12, 12))


# ---- eb_jepa's video_jepa, from eb_jepa/architectures.py, jepa.py,
# image_decoder.py, and datasets/moving_mnist.py (Apache-2.0, Meta
# Platforms), with 4-dimensional networks called through `frames()`.


def frames(net, x):
    y = net(rearrange(x, "b c t h w -> (b t) c h w"))
    return rearrange(y, "(b t) c h w -> b c t h w", b=x.shape[0])


class ResidualBlock(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.shortcut = nn.Sequential()
        if stride != 1 or i != o:
            self.shortcut = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(out + self.shortcut(x))


class ResNet5(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.conv1 = nn.Conv2d(i, h, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(h)
        self.layer1 = ResidualBlock(h, h)
        self.layer2 = ResidualBlock(h, 2 * h)
        self.layer3 = ResidualBlock(2 * h, o)

    def forward(self, x):
        return self.layer3(self.layer2(self.layer1(F.relu(self.bn1(self.conv1(x))))))


class ResUNet(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.conv1 = nn.Conv2d(i, h, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(h)
        self.enc1 = ResidualBlock(h, h)
        self.enc2 = ResidualBlock(h, 2 * h, 2)
        self.enc3 = ResidualBlock(2 * h, 4 * h, 2)
        self.bott = ResidualBlock(4 * h, 8 * h, 2)
        self.up3 = nn.ConvTranspose2d(8 * h, 4 * h, 2, 2)
        self.dec3 = ResidualBlock(8 * h, 4 * h)
        self.up2 = nn.ConvTranspose2d(4 * h, 2 * h, 2, 2)
        self.dec2 = ResidualBlock(4 * h, 2 * h)
        self.up1 = nn.ConvTranspose2d(2 * h, h, 2, 2)
        self.dec1 = ResidualBlock(2 * h, h)
        self.head = nn.Conv2d(h, o, 1)

    def forward(self, x):
        def join(x, ref):
            if x.shape[-2:] != ref.shape[-2:]:
                x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat([x, ref], dim=1)

        s1 = self.enc1(F.relu(self.bn1(self.conv1(x))))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        d3 = self.dec3(join(self.up3(self.bott(s3)), s3))
        d2 = self.dec2(join(self.up2(d3), s2))
        return self.head(self.dec1(join(self.up1(d2), s1)))


class VideoModel(nn.Module):
    """What main.py builds, with one name for each tensor."""

    def __init__(self, h, d, p):
        super().__init__()
        self.encoder = ResNet5(1, h, d)
        self.predictor = nn.Module()
        self.predictor.predictor = ResUNet(2 * d, p, d)
        self.regularizer = nn.Module()
        self.regularizer.proj = nn.Module()
        self.regularizer.proj.net = nn.Sequential(
            nn.Linear(d, 4 * d), nn.BatchNorm1d(4 * d), nn.ReLU(), nn.Linear(4 * d, 4 * d, bias=False))

    def project(self, x):
        return self.regularizer.proj.net(x.transpose(0, 1).flatten(1).transpose(0, 1))

    def unroll(self, x, nsteps, std_coeff=None, cov_coeff=None):
        """JEPA.unroll in parallel mode: every step's predictions, and the
        losses if there are coefficients."""
        state = frames(self.encoder, x)
        steps, ploss = [], 0.0
        if std_coeff is not None:
            fx = self.project(state)
            var, cov = hinge_std(fx), covariance(fx)
        pred = state
        for _ in range(nsteps):
            pairs = torch.cat((pred[:, :, :-1], pred[:, :, 1:]), dim=1)
            pred = frames(self.predictor.predictor, pairs)[:, :, :-1]
            steps.append(pred)
            pred = torch.cat((state[:, :, :2], pred), dim=2)
            if std_coeff is not None:
                ploss += F.mse_loss(self.project(state), self.project(pred)) / nsteps
        if std_coeff is None:
            return steps
        return std_coeff * var + cov_coeff * cov + ploss, ploss, var, cov


class DetHead(nn.Module):
    def __init__(self, i, h):
        super().__init__()
        self.head = nn.Sequential(nn.Sequential(
            nn.Conv3d(i, h, (1, 3, 3), padding="same"), nn.ReLU(), nn.Conv3d(h, 1, (1, 3, 3), padding="same")))

    def forward(self, x):
        x = torch.stack([F.adaptive_avg_pool2d(x[:, :, t], (8, 8)) for t in range(x.shape[2])], 2)
        return torch.sigmoid(self.head(x).squeeze(1))


def bboxes(img):
    import cv2

    thres = (int(img.min()) + int(img.max())) / 2
    contours, _ = cv2.findContours((img > thres).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(x, y, x + w, y + h) for x, y, w, h in map(cv2.boundingRect, contours)]


def video_jepa():
    from sklearn.metrics import average_precision_score

    # Frames of 11 x 11, so that the U-Net has to resize; few channels, to
    # keep this small.
    m = VideoModel(2, 3, 2)
    x = torch.rand(2, 1, 5, 11, 11)
    module("video", m, x, call=lambda m, x: torch.stack(m.unroll(x, 3, 10.0, 100.0)))
    m.eval()
    put("video/eval", torch.stack(m.unroll(x[:1], 3)))

    states = torch.randn(2, 3, 2, 10, 9)
    decoder = nn.Module()
    decoder.net = nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1), nn.ReLU(), nn.Conv2d(4, 1, 3, 1, 1))
    module("decoder", decoder, states, call=lambda m, x: frames(m.net, x))
    module("dethead", DetHead(3, 4), states)

    # Scores with many ties, and few positives.
    scores = (torch.randn(60) * 4).round() / 4
    truth = (torch.rand(60) < 0.2)
    put("ap/scores", scores), put("ap/truth", truth.int())
    put("ap/out", torch.tensor(average_precision_score(truth.numpy(), scores.numpy(), average="weighted"),
                               dtype=torch.float64))

    # Blobs like digits: strokes, rings, and rings with a dot inside, at
    # the edges and touching, over a background that is not always black.
    rng = np.random.RandomState(0)
    y, x = np.mgrid[:64, :64]
    images, maps = [], []
    for i in range(6):
        im = np.full((64, 64), 3 * (i % 3), dtype=np.uint8)
        for _ in range(1 + i % 4):
            cy, cx, r = rng.randint(0, 64), rng.randint(0, 64), rng.randint(5, 16)
            d = np.hypot(y - cy, x - cx)
            im[(d < r) & (d > r - 3)] = rng.randint(100, 256)
            if rng.rand() < 0.7:
                im[d < 2.5] = 250
        im[rng.randint(0, 64, 6), rng.randint(0, 64, 6)] = 255
        cells = np.zeros((8, 8), dtype=np.int32)
        for x1, y1, x2, y2 in bboxes(im):
            cells[int((y1 + y2) / 2 / 64 * 8), int((x1 + x2) / 2 / 64 * 8)] = 1
        images.append(im), maps.append(cells)
    put("digits/images", torch.from_numpy(np.stack(images)))
    put("digits/maps", torch.from_numpy(np.stack(maps)))
    put("digits/order_300", torch.from_numpy(np.random.RandomState(2025).permutation(300)).int())
    put("digits/order_10000", torch.from_numpy(np.random.RandomState(2025).permutation(10000)[:16]).int())


class ImpalaBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return F.relu(self.conv2(F.relu(self.conv1(x))) + x)


class ImpalaStack(nn.Module):
    def __init__(self, i, c):
        super().__init__()
        self.initial_conv = nn.Conv2d(i, c, 3, padding=1)
        self.blocks = nn.ModuleList([ImpalaBlock(c), ImpalaBlock(c)])

    def forward(self, x):
        x = F.max_pool2d(self.initial_conv(x), 3, 2, 1)
        for block in self.blocks:
            x = block(x)
        return x


class ActionModel(nn.Module):
    """What ac_video_jepa's main.py builds, with one name for each tensor,
    and representations of shape (B, T, D)."""

    def __init__(self, channels, d, side, hidden, project):
        super().__init__()
        self.encoder = nn.Module()
        sizes = [2] + channels
        self.encoder.stack_blocks = nn.ModuleList(
            [ImpalaStack(i, o) for i, o in zip(sizes[:-1], sizes[1:])])
        for _ in channels:
            side = (side + 1) // 2
        self.encoder.mlp = nn.Linear(channels[-1] * side * side, d)
        self.encoder.final_ln = nn.LayerNorm(d)
        self.predictor = nn.Module()
        self.predictor.rnn = nn.GRU(2, d)
        self.regularizer = nn.Module()
        self.regularizer.idm_loss_fn = nn.Module()
        self.regularizer.idm_loss_fn.idm = nn.Module()
        self.regularizer.idm_loss_fn.idm.model = nn.Sequential(
            nn.Linear(2 * d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        if project:
            self.regularizer.projector = nn.Module()
            self.regularizer.projector.net = nn.Sequential(
                nn.Linear(d, 4 * d), nn.BatchNorm1d(4 * d), nn.ReLU(), nn.Linear(4 * d, 4 * d, bias=False))
        self.first_only = project

    def encode(self, x):
        out = []
        for t in range(x.shape[2]):
            h = x[:, :, t]
            for stack in self.encoder.stack_blocks:
                h = stack(h)
            out.append(self.encoder.final_ln(self.encoder.mlp(F.relu(h).flatten(1))))
        return torch.stack(out, 1)

    def unroll(self, state, actions):
        """JEPA.unroll in autoregressive mode, without the first state."""
        out = []
        for t in range(actions.shape[2]):
            _, h = self.predictor.rnn(actions[None, :, :, t], state[None].contiguous())
            state = self.encoder.final_ln(h)[0]
            out.append(state)
        return torch.stack(out, 1)

    def losses(self, x, actions, nsteps):
        """The terms, and their sum with train.yaml's weights."""
        z = self.encode(x)
        b, t, d = z.shape
        flat = z.reshape(-1, d)
        if hasattr(self.regularizer, "projector"):
            flat = self.regularizer.projector.net(flat)
        if self.first_only:
            flat = flat.view(b, t, -1)[:, 0]
        std, cov = hinge_std(flat), covariance(flat)
        sim = (z[:, 1:] - z[:, :-1]).pow(2).mean()
        found = self.regularizer.idm_loss_fn.idm.model(torch.cat([z[:, :-1], z[:, 1:]], 2))
        idm = F.mse_loss(found, actions[:, :, :-1].transpose(1, 2))
        ahead = self.unroll(z[:, 0], actions[:, :, :nsteps])
        pred = sum(F.mse_loss(ahead[:, i], z[:, i + 1]) / nsteps for i in range(nsteps))
        return torch.stack([pred + 16 * std + 8 * cov + 12 * sim + idm, pred, std, cov, sim, idm])


# The two-rooms world: what eb_jepa/datasets/two_rooms computes for one dot,
# with its default sizes, and with the noise as an argument.
LOW, HIGH, SPACE = 4, 60, 4


def crossing(p, q, axis, line):
    a = (q[1] - p[1]) / (q[0] - p[0])
    b = p[1] - a * p[0]
    return a * line + b if axis == 0 else (line - b) / a


def walk(p, action, wall, door):
    """WallDataset.generate_transitions, one step."""
    q = p + action
    for border in LOW, HIGH:
        if (torch.sign(p - border) * torch.sign(q - border) <= 0).any():
            return p
    left, right = wall - 1, wall + 1
    for end, up in (door + SPACE, 1), (door - SPACE, -1):
        if (p[1] - end) * (q[1] - end) < 0 and (q[1] - p[1]) * up > 0 and left < crossing(p, q, 1, end) < right:
            return p
    in_p, in_q = left <= p[0] <= right, left <= q[0] <= right
    if in_p != in_q or ((p[0] <= right) != (q[0] <= right) and (p[0] >= left) != (q[0] >= left)):
        for x in left, right:
            if (x - p[0]) * (x - q[0]) < 0 and not door - SPACE <= crossing(p, q, 0, x) <= door + SPACE:
                return p
    return q


def bump(p, action, wall, door, noise):
    """DotWall._calculate_next_position with check_wall_intersect."""
    q = p + action
    left, right = wall - 1, wall + 1
    for end, up in (door + SPACE, 1), (door - SPACE, -1):
        if (q[1] - p[1]) * up > 0 and (q[1] - end) * up > 0 and (p[1] - end) * up < 0:
            x = crossing(p, q, 1, end)
            if left <= x <= right:
                return torch.stack([x + noise[0], end - up * noise[1].abs()])
    walls = [[LOW, HIGH], [LOW, HIGH]]
    walls[0][1 if wall > p[0] else 0] = left if wall > p[0] else right
    hits = []
    for axis in 0, 1:
        for line in walls[axis]:
            if torch.sign(p[axis] - line) * torch.sign(q[axis] - line) <= 0.1:
                other = crossing(p, q, axis, line)
                if line in (left, right) and axis == 0 and abs(other - door) <= SPACE:
                    continue
                hit = torch.stack([other.new_tensor(line), other][:: 1 if axis == 0 else -1])
                n = noise.clone()
                n[axis] = n[axis].abs() * torch.sign(p[axis] - line)
                hits.append((torch.norm(p - hit), hit + n))
                break
    if not hits:
        return q
    out = hits[0][1] if len(hits) == 1 or hits[0][0] < hits[1][0] else hits[1][1]
    for axis in 0, 1:
        lo, hi = walls[axis]
        out[axis] = lo + 0.3 if out[axis] <= lo else hi - 0.3 if out[axis] >= hi else out[axis]
    return out


def two_rooms():
    # Moves that often meet something: long, from near a wall or the door.
    n = 240
    layout = torch.stack([torch.randint(20, 45, (n,)), torch.randint(10, 55, (n,))], 1)
    at = LOW + 0.01 + (HIGH - LOW - 0.02) * torch.rand(n, 2, dtype=torch.float64)
    at[: n // 2, 0] = layout[: n // 2, 0] + 6 * torch.rand(n // 2, dtype=torch.float64) - 3
    at[: n // 2, 1] = layout[: n // 2, 1] + 11 * torch.rand(n // 2, dtype=torch.float64) - 5.5
    at[n // 2 : 3 * n // 4] = 32 + (28 - 3 * torch.rand(n // 4, 2, dtype=torch.float64)) * (
        torch.randint(0, 2, (n // 4, 2)) * 2 - 1)
    at.clamp_(LOW + 0.01, HIGH - 0.01)
    actions, noise = 3 * torch.randn(n, 2, dtype=torch.float64), 0.5 * torch.randn(n, 2, dtype=torch.float64)
    put("rooms/layout", layout.int()), put("rooms/at", at), put("rooms/actions", actions), put("rooms/noise", noise)
    cases = [(at[i], actions[i], layout[i, 0].item(), layout[i, 1].item()) for i in range(n)]
    put("rooms/walk", torch.stack([walk(*c) for c in cases]))
    put("rooms/bump", torch.stack([bump(*c, noise[i]) for i, c in enumerate(cases)]))

    # A smaller world, to keep the images small.
    side, border, wall, door = 33, 3, 15, 20
    at = torch.tensor([[7.0, 9.0], [15.3, 20.8], [2.1, 30.2]])
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    d = torch.stack([x, y], -1)[None] - at[:, None, None]
    dots = (torch.exp(-d.norm(dim=-1).pow(2) / (2 * 1.3 * 1.3)) * 255).clamp(0, 255).to(torch.uint8)
    walls = ((x - wall).abs() <= 1) & ((y - door).abs() > SPACE)
    for line in border - 1, side - border:
        walls = walls | (x == line) | (y == line)
    video = torch.stack([dots, (walls * 255).to(torch.uint8).expand_as(dots)])[None]
    put("rooms/dots", at), put("rooms/video", video)
    x = video[:, :, :2].float()
    x = x - x.amin((-2, -1), keepdim=True)
    x = x / (x.amax((-2, -1), keepdim=True) + 1e-6)
    mean, std = torch.tensor([0.0026, 0.0989]), torch.tensor([0.0369, 0.2986]) + 1e-6
    put("rooms/normalized", (x - mean.view(1, 2, 1, 1, 1)) / std.view(1, 2, 1, 1, 1))


def planning():
    # Rounds of CEMPlanner and MPPIPlanner, after the actions are drawn.
    actions = torch.randn(5, 12, 2, dtype=torch.float64)  # T, B, A
    cost = 200 * torch.rand(12, dtype=torch.float64)
    put("plan/actions", actions.transpose(0, 1)), put("plan/cost", cost)
    best = torch.topk(-cost, 4).indices
    elite, elite_loss = actions[:, best], cost[best]
    put("plan/cem_mean", elite.mean(1)), put("plan/cem_std", elite.std(1))
    score = torch.exp(0.005 * (cost.min() - elite_loss))
    score /= score.sum()
    mean = (score[None, :, None] * elite).sum(1) / (score.sum() + 1e-9)
    put("plan/mppi_mean", mean)
    put("plan/mppi_std", torch.sqrt((score[None, :, None] * (elite - mean[:, None]) ** 2).sum(1) / (score.sum() + 1e-9)))


def ac_video_jepa():
    # Few channels and a side that does not halve evenly. In float64,
    # because the projector's normalization cancels most of a gradient and
    # leaves PyTorch's float32 ones off by 2e-4.
    for name, project in ("action", False), ("action_proj", True):
        m = ActionModel([2, 3], 4, 11, 5, project).double()
        x, a = torch.randn(3, 2, 5, 11, 11).double(), torch.randn(3, 2, 5).double()
        module(name, m, x, a, call=lambda m, x, a: m.losses(x, a, 3))
        m.eval()
        put(f"{name}/states", m.encode(x))
        put(f"{name}/ahead", m.unroll(m.encode(x)[:, 0], a))
        for k in OUT:
            if k.startswith(name + "/"):
                OUT[k] = OUT[k].float()
    head = nn.Module()
    head.mlp = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    module("position", head, torch.randn(3, 5, 4), call=lambda m, x: m.mlp(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    functional()
    layers()
    optimizers()
    schedules()
    losses()
    image_jepa()
    augment()
    vit()
    video_jepa()
    ac_video_jepa()
    two_rooms()
    planning()  # a new group goes last, so that the others keep their values
    path = pathlib.Path(__file__).parent.parent / "tests/data/torch.safetensors"
    save_file(OUT, path)
    print(f"{len(OUT)} tensors, {path.stat().st_size} bytes, torch {torch.__version__}")
