"""Classification metrics (design doc §7). Torch-free."""

import math
from collections.abc import Mapping

import numpy as np

from fair_rooftop.params import CLASSES, CONFIDENCE_THRESHOLD
from fair_rooftop.window import ORIGIN

THRESHOLDS = tuple(round(0.30 + 0.05 * k, 2) for k in range(9))  # that `tune_threshold` tries: 0.30 to 0.70
MIN_ANSWERED = 0.9  # share of the validation roofs that a threshold above the default must still answer


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = len(CLASSES)) -> np.ndarray:
    """Counts with rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Precision, recall and F1 per class; a zero denominator gives 0."""
    tp = np.diag(cm).astype(np.float64)
    pred, true = cm.sum(0), cm.sum(1)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    recall = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"precision": precision, "recall": recall, "f1": f1}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = len(CLASSES)) -> float:
    """Mean F1 over the classes present in y_true. Predictions into absent classes still count as errors
    against the true class (they lower its recall)."""
    cm = confusion(y_true, y_pred, n_classes)
    present = cm.sum(1) > 0
    return float(per_class(cm)["f1"][present].mean())


def _supported(support: np.ndarray, min_support: int) -> np.ndarray:
    return support >= max(1, min_support)


def report(
    y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...] = CLASSES, min_support: int = 1
) -> dict:
    """Per-class precision, recall, F1 and support, macro-F1 (present classes), accuracy and the confusion
    matrix (rows = true class), as plain Python types for JSON.

    `macro_f1_supported` averages only the classes with at least `min_support` roofs; the present classes
    below it are listed in `small_classes` (their F1 rests on a handful of roofs)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion(y_true, y_pred, len(classes))
    stats = per_class(cm)
    support = cm.sum(1)
    keep = _supported(support, min_support)
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.diag(cm).sum() / max(1, len(y_true))),
        "macro_f1": macro_f1(y_true, y_pred, len(classes)) if len(y_true) else float("nan"),
        "macro_f1_supported": float(stats["f1"][keep].mean()) if keep.any() else float("nan"),
        "min_support": int(min_support),
        "small_classes": [name for k, name in enumerate(classes) if 0 < support[k] < min_support],
        "classes": {
            name: {
                "precision": float(stats["precision"][k]),
                "recall": float(stats["recall"][k]),
                "f1": float(stats["f1"][k]),
                "support": int(support[k]),
            }
            for k, name in enumerate(classes)
        },
        "confusion": cm.tolist(),
    }


def roof_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Per class, the roofs that have it, that are predicted as it, and both. The counts of several groups of
    roofs can be added up before `scores_from_counts`."""
    cm = confusion(y_true, y_pred)
    columns = {"true": cm.sum(1), "predicted": cm.sum(0), "right": np.diag(cm)}
    return {f"{name}_{key}": int(v[k]) for key, v in columns.items() for k, name in enumerate(CLASSES)}


def scores_from_counts(counts: Mapping[str, float]) -> dict[str, float]:
    """`accuracy`, `macro_f1` and `<class>_f1` of the classes present, from `roof_counts`; the same numbers as
    `report`. Raises on counts of no roofs."""
    present = [name for name in CLASSES if counts[f"{name}_true"]]
    if not present:
        raise ValueError("there are no roofs to score")
    f1 = {
        f"{name}_f1": 2 * counts[f"{name}_right"] / (counts[f"{name}_true"] + counts[f"{name}_predicted"])
        for name in present
    }
    right = sum(counts[f"{name}_right"] for name in CLASSES)
    total = sum(counts[f"{name}_true"] for name in CLASSES)
    return {"accuracy": right / total, "macro_f1": sum(f1.values()) / len(f1), **f1}


def tune_threshold(
    train_confidence: np.ndarray,
    train_right: np.ndarray,
    val_confidence: np.ndarray,
    val_right: np.ndarray,
    default: float = CONFIDENCE_THRESHOLD,
) -> dict[str, float]:
    """The confidence threshold for a fine-tuned model: the best of THRESHOLDS on the training roofs, kept
    only if it also beats `default` on the validation roofs.

    A right answer earns 1, a wrong one costs 1 and an unknown roof is 0; accuracy cannot tune a threshold,
    which never changes a class. To beat `default`, the gain must be at least 2 roofs and more than the square
    root of the roofs whose answer changes, which is about what chance gives. Ties go to the threshold nearest
    `default`.
    """

    def points(confidence: np.ndarray, right: np.ndarray, threshold: float) -> int:
        answered = confidence >= threshold
        return int((answered & right).sum()) - int((answered & ~right).sum())

    best = max(
        THRESHOLDS, key=lambda t: (points(train_confidence, train_right, t), -abs(round(t - default, 2)))
    )
    gain = points(val_confidence, val_right, best) - points(val_confidence, val_right, default)
    changed = int(((val_confidence >= best) != (val_confidence >= default)).sum())
    answers_enough = best <= default or (val_confidence >= best).mean() >= MIN_ANSWERED
    threshold = best if gain >= 2 and gain > math.sqrt(changed) and answers_enough else default
    return {
        "threshold": threshold,
        "train_best": best,
        "val_score": points(val_confidence, val_right, threshold) / len(val_right),
        "val_score_default": points(val_confidence, val_right, default) / len(val_right),
        "val_answered": float((val_confidence >= threshold).mean()),
    }


def block_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    classes: tuple[str, ...] = CLASSES,
    min_support: int = 1,
) -> dict:
    """95 % percentile intervals of macro-F1, supported macro-F1, accuracy and per-class P/R/F1, drawing
    whole blocks with replacement (neighbouring roofs are not independent, so drawing single roofs would
    give intervals that are too narrow). A class absent from a draw is left out of that draw's
    per-class values; `macro_f1_supported` keeps the classes supported in the full set."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    _, block_idx = np.unique(np.asarray(blocks), return_inverse=True)
    n_blocks = int(block_idx.max()) + 1 if len(block_idx) else 0
    members = [np.flatnonzero(block_idx == b) for b in range(n_blocks)]
    k = len(classes)
    keep = _supported(confusion(y_true, y_pred, k).sum(1), min_support)
    rng = np.random.default_rng(seed)
    acc, mf1, mf1s = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    cls = {m: np.full((n_boot, k), np.nan) for m in ("precision", "recall", "f1")}
    for b in range(n_boot):
        idx = np.concatenate([members[j] for j in rng.integers(0, n_blocks, n_blocks)])
        cm = confusion(y_true[idx], y_pred[idx], k)
        stats = per_class(cm)
        present = cm.sum(1) > 0
        acc[b] = np.diag(cm).sum() / len(idx)
        mf1[b] = stats["f1"][present].mean()
        mf1s[b] = stats["f1"][keep & present].mean() if (keep & present).any() else np.nan
        for m in cls:
            cls[m][b, present] = stats[m][present]

    def ci(v):
        v = v[~np.isnan(v)]
        if not len(v):
            return {"lo": None, "hi": None}
        return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}

    return {
        "n_boot": int(n_boot),
        "n_blocks": n_blocks,
        "macro_f1": ci(mf1),
        "macro_f1_supported": ci(mf1s),
        "accuracy": ci(acc),
        "classes": {name: {m: ci(cls[m][:, j]) for m in cls} for j, name in enumerate(classes)},
    }


def _scores(cm: np.ndarray, keep: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """(macro-F1, supported macro-F1, accuracy, per-class F1 with NaN for absent classes) of a confusion."""
    stats = per_class(cm)
    present = cm.sum(1) > 0
    f1 = np.where(present, stats["f1"], np.nan)
    sup = keep & present
    return (
        float(stats["f1"][present].mean()) if present.any() else np.nan,
        float(stats["f1"][sup].mean()) if sup.any() else np.nan,
        float(np.diag(cm).sum() / max(1, cm.sum())),
        f1,
    )


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    classes: tuple[str, ...] = CLASSES,
    min_support: int = 1,
) -> dict:
    """The change from model A to model B on the same roofs (B minus A) in macro-F1, supported macro-F1,
    accuracy and per-class F1, each with a 95 % interval from one block bootstrap: every draw scores both
    models on the same blocks, so the interval is of the difference itself, which is narrower than two
    separate intervals suggest. A class absent from y_true gets no delta."""
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    _, block_idx = np.unique(np.asarray(blocks), return_inverse=True)
    n_blocks = int(block_idx.max()) + 1 if len(block_idx) else 0
    members = [np.flatnonzero(block_idx == b) for b in range(n_blocks)]
    k = len(classes)
    keep = _supported(confusion(y_true, pred_a, k).sum(1), min_support)

    def diff(idx):
        sa = _scores(confusion(y_true[idx], pred_a[idx], k), keep)
        sb = _scores(confusion(y_true[idx], pred_b[idx], k), keep)
        return [b - a for a, b in zip(sa, sb, strict=True)]

    point = diff(np.arange(len(y_true)))
    rng = np.random.default_rng(seed)
    draws = [
        diff(np.concatenate([members[j] for j in rng.integers(0, n_blocks, n_blocks)])) for _ in range(n_boot)
    ]

    def summary(delta, values):
        values = np.asarray(values, np.float64)
        values = values[~np.isnan(values)]
        if delta != delta or not len(values):  # NaN: the class is absent
            return {"delta": None, "lo": None, "hi": None}
        return {
            "delta": float(delta),
            "lo": float(np.percentile(values, 2.5)),
            "hi": float(np.percentile(values, 97.5)),
        }

    names = ("macro_f1", "macro_f1_supported", "accuracy")
    out = {"n_boot": int(n_boot), "n_blocks": n_blocks}
    out.update({m: summary(point[j], [d[j] for d in draws]) for j, m in enumerate(names)})
    out["classes"] = {
        name: {"f1": summary(point[3][c], [d[3][c] for d in draws])} for c, name in enumerate(classes)
    }
    return out


def merc_block(bounds_merc: tuple[float, ...], zoom: int) -> str:
    """ "z/x/y" of the XYZ tile holding the centre of EPSG:3857 bounds (minx, miny, maxx, maxy)."""
    cx, cy = (bounds_merc[0] + bounds_merc[2]) / 2, (bounds_merc[1] + bounds_merc[3]) / 2
    n = 2**zoom
    x = math.floor((cx + ORIGIN) / (2 * ORIGIN) * n)
    y = math.floor((ORIGIN - cy) / (2 * ORIGIN) * n)
    return f"{zoom}/{x}/{y}"
