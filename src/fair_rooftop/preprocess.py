"""Model input and roof weights from a window's pixels (design doc §5, steps 5 and 6)."""

import numpy as np
from PIL import Image

from fair_rooftop.params import GRID, IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

_MEAN = np.asarray(IMAGENET_MEAN, np.float32)[:, None, None]
_STD = np.asarray(IMAGENET_STD, np.float32)[:, None, None]


def to_input(rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """uint8 (H, W, 3) -> float32 (3, size, size): bicubic resize, [0, 1], ImageNet normalisation."""
    img = Image.fromarray(rgb, "RGB").resize((size, size), Image.BICUBIC)
    x = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
    return ((x - _MEAN) / _STD).astype(np.float32)


def roof_weights(mask: np.ndarray, grid: int = GRID) -> np.ndarray:
    """bool (H, W) -> float32 (grid, grid): the share of each patch covered by roof (area average)."""
    img = Image.fromarray(mask.astype(np.float32), "F").resize((grid, grid), Image.BOX)
    return np.array(img, np.float32)  # a copy: PyTorch warns about the read-only view of a PIL image
