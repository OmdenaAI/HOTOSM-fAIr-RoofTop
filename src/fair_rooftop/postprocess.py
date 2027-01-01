"""Turning the ONNX outputs into a class per roof, in numpy (design doc §4).

The model returns CLS logits (N, C) and per-patch logits (N, C, G, G). The head is linear, so pooling the
per-patch logits under the roof weights equals a linear head on [CLS, roof-weighted mean of patch tokens].
"""

import numpy as np

from fair_rooftop.params import MIN_COVER, UNKNOWN


def pool_logits(cls_logits: np.ndarray, token_logits: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """cls + sum(w * tok) / sum(w), per roof: (N, C), (N, C, G, G), (N, G, G) -> (N, C)."""
    pooled = (token_logits * weights[:, None]).sum((2, 3)) / weights.sum((1, 2))[:, None]
    return cls_logits + pooled


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


def classify(probs: np.ndarray, cover: np.ndarray, threshold: float) -> list[tuple[int, float | None]]:
    """Top class number and its probability per roof (design doc §10).

    UNKNOWN with the probability when that is below `threshold`; UNKNOWN with None when under MIN_COVER of the
    roof is imaged, because the model's answer then says nothing about the roof.
    """
    top = probs.argmax(1)
    conf = probs[np.arange(len(probs)), top]
    return [
        (UNKNOWN, None) if v < MIN_COVER else (int(k) if c >= threshold else UNKNOWN, float(c))
        for k, c, v in zip(top, conf, cover, strict=True)
    ]
