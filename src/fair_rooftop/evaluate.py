"""Classification metrics (design doc §7). Torch-free."""

import numpy as np

from fair_rooftop.params import CLASSES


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


def report(y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...] = CLASSES) -> dict:
    """Per-class precision, recall, F1 and support, macro-F1 (present classes), accuracy and the confusion
    matrix (rows = true class), as plain Python types for JSON."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion(y_true, y_pred, len(classes))
    stats = per_class(cm)
    support = cm.sum(1)
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.diag(cm).sum() / max(1, len(y_true))),
        "macro_f1": macro_f1(y_true, y_pred, len(classes)) if len(y_true) else float("nan"),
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
