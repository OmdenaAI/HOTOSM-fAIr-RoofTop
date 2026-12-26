"""DINOv2 ViT-S/14 with registers and a mask-pooled linear head (design doc §4)."""

from pathlib import Path
from typing import BinaryIO

import timm
import torch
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


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[RoofClassifier, dict]:
    """The model of a best.pt or last.pt in eval mode, and the whole checkpoint (`config`, `epoch`, ...)."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = RoofClassifier(backbone=state["config"].get("backbone", BACKBONE), pretrained=False).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state


def export_onnx(model: RoofClassifier, f: str | BinaryIO, opset: int = 18) -> None:
    """ONNX graph for fAIr: input `image` (N, 3, H, W) float32, outputs `cls_logits` and `token_logits`.

    The batch axis is dynamic. Uses the legacy exporter (dynamo=False), checked at opset 18 (design doc §4).
    """
    was_training = model.training
    model.eval()
    dummy = torch.zeros(1, 3, model.grid * PATCH, model.grid * PATCH)
    try:
        torch.onnx.export(
            model,
            (dummy,),
            f,
            input_names=["image"],
            output_names=["cls_logits", "token_logits"],
            dynamic_axes={"image": {0: "batch"}, "cls_logits": {0: "batch"}, "token_logits": {0: "batch"}},
            opset_version=opset,
            dynamo=False,
        )
    finally:
        model.train(was_training)


def export_checkpoint(checkpoint: Path, path: Path) -> None:
    """Write a checkpoint's model to `path` as ONNX (`export_onnx`)."""
    model, _ = load_checkpoint(checkpoint)
    export_onnx(model, str(path))
