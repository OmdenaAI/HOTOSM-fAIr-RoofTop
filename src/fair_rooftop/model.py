"""DINOv2 ViT-S/14 with registers and a mask-pooled linear head (design doc §4)."""

import timm
from torch import Tensor, nn

from fair_rooftop.params import CLASSES, INPUT_SIZE, PATCH

BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"


class RoofClassifier(nn.Module):
    """Returns CLS logits (N, C) and per-patch logits (N, C, grid, grid); pool them with the roof weights.

    The register tokens are not used. Pooling happens outside the graph (pool_logits_torch in training,
    fair_rooftop.postprocess.pool_logits in serving), so the ONNX input stays 3-band RGB.
    """

    def __init__(
        self,
        n_classes: int = len(CLASSES),
        backbone: str = BACKBONE,
        img_size: int = INPUT_SIZE,
        drop_path: float = 0.1,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, img_size=img_size, num_classes=0, drop_path_rate=drop_path
        )
        dim = self.backbone.num_features
        self.cls_head = nn.Linear(dim, n_classes)
        self.tok_head = nn.Linear(dim, n_classes, bias=False)
        self.grid = img_size // PATCH
        self.n_classes = n_classes

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        tokens = self.backbone.forward_features(image)  # (N, 1 + registers + grid*grid, D)
        cls_logits = self.cls_head(tokens[:, 0])
        patches = tokens[:, -self.grid * self.grid :]  # row-major patch tokens
        token_logits = self.tok_head(patches).transpose(1, 2)
        return cls_logits, token_logits.reshape(image.shape[0], self.n_classes, self.grid, self.grid)


def pool_logits_torch(cls_logits: Tensor, token_logits: Tensor, weights: Tensor) -> Tensor:
    """Same formula as fair_rooftop.postprocess.pool_logits: cls + sum(w * tok) / sum(w)."""
    pooled = (token_logits * weights[:, None]).sum((2, 3)) / weights.sum((1, 2))[:, None]
    return cls_logits + pooled
