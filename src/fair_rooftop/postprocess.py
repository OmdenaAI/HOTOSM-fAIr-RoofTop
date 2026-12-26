"""Turning the ONNX outputs into a class per roof, in numpy (design doc §4).

The model returns CLS logits (N, C) and per-patch logits (N, C, G, G). The head is linear, so pooling the
per-patch logits under the roof weights equals a linear head on [CLS, roof-weighted mean of patch tokens].
"""

import numpy as np

from fair_rooftop.params import MIN_COVER


def pool_logits(cls_logits: np.ndarray, token_logits: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """cls + sum(w * tok) / sum(w), per roof: (N, C), (N, C, G, G), (N, G, G) -> (N, C)."""
    pooled = (token_logits * weights[:, None]).sum((2, 3)) / weights.sum((1, 2))[:, None]
    return cls_logits + pooled


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


def classify(probs: np.ndarray, cover: np.ndarray, threshold: float) -> list[tuple[int, float] | None]:
    """Top class number and its probability per roof, or None for a dropped roof (design doc §10).

    As agreed with HOT, a roof is dropped when under MIN_COVER of it is imaged or its top probability is
    below threshold.
    There is no no-data class.
    """
    top = probs.argmax(1)
    conf = probs[np.arange(len(probs)), top]
    return [
        (int(k), float(c)) if v >= MIN_COVER and c >= threshold else None
        for k, c, v in zip(top, conf, cover, strict=True)
    ]
