"""Energy-based JEPA models in Mojo (`mojepa`).

A port of [eb_jepa](https://github.com/facebookresearch/eb_jepa) from
PyTorch. [minigrad](https://github.com/bpr/minigrad) supplies tensors,
automatic differentiation, and the common layers; this package adds what
eb_jepa needs from PyTorch beyond that, computing what PyTorch computes.

Like minigrad, everything is lazy: operations build a graph, and values
are computed when read, or by an optimizer's `step()`.
"""

from .ac_video_jepa import (
    ActionJEPA,
    ActionLoss,
    ActionTerms,
    ImpalaEncoder,
    InverseDynamics,
    PositionHead,
)
from .ac_video_training import ActionConfig, ActionTrainer
from .cifar10 import Cifar10
from .functional import (
    adaptive_avg_pool2d,
    binary_cross_entropy,
    conv_transpose2d,
    erf,
    gelu,
    interpolate_bilinear,
    max_pool2d,
    mse_loss,
    per_frame,
)
from .image_jepa import AnyBackbone, ImageEmbedding, ImageSSL, Projector
from .image_training import ImageConfig, ImageTrainer, LinearProbe
from .losses import BCS, BCSTerms, VCLoss, VCTerms, VICRegLoss, VICRegTerms
from .metrics import average_precision
from .modes import eval_mode, no_grad
from .moving_mnist import MovingMnist, Videos, split_videos
from .planning import (
    Plan,
    Planner,
    PlannerConfig,
    PlannerKind,
    evaluate_planning,
    evaluate_unroll,
)
from .rearrange import rearrange
from .resnet import Backbone, ResNet5, ResNet18
from .state import StateDict, Stateful
from .two_rooms import (
    Layout,
    RoomsBatch,
    RoomsEnv,
    Trajectory,
    TwoRooms,
    Vec2,
    normalize_location,
    normalize_video,
    unnormalize_location,
)
from .unet import ResUNet
from .video_jepa import DetHead, ImageDecoder, MLPProjector, VideoJEPA
from .video_training import VideoConfig, VideoTrainer
from .vit import VisionTransformer, vit_b, vit_s
