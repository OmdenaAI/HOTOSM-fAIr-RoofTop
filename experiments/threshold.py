"""Choose the confidence threshold below which serving drops a building.

    python -m experiments.threshold <runs>/base-v2/eval/best-base-val-roofs.csv

Reads the per-roof predictions `experiments.run eval` writes. The rule: the highest
threshold at which the dropped roofs are wrong at least as often as they are right, at both zooms. Choose on
base/val only; give a test set's CSV to see what a threshold does there, not to choose one.
"""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fair_rooftop.params import ZOOMS

GRID = [round(0.05 * k, 2) for k in range(20)]  # 0.00 to 0.95

Scores = tuple[np.ndarray, np.ndarray]  # per roof: is the predicted class right, confidence


def read_scores(path: Path) -> dict[int, Scores]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        z: (
            np.array([r["true"] == r[f"pred_z{z}"] for r in rows], dtype=bool),
            np.array([float(r[f"conf_z{z}"]) for r in rows]),
        )
        for z in ZOOMS
    }


def sweep(scores: Scores, thresholds: Sequence[float]) -> list[dict]:
    """For each threshold: the share of roofs kept, their accuracy, and the right and wrong roofs dropped."""
    right, confidence = scores
    out = []
    for t in thresholds:
        kept = confidence >= t
        out.append(
            {
                "threshold": t,
                "kept": float(kept.mean()),
                "accuracy_kept": float(right[kept].mean()) if kept.any() else float("nan"),
                "dropped_right": int((right & ~kept).sum()),
                "dropped_wrong": int((~right & ~kept).sum()),
            }
        )
    return out


def choose_threshold(scores: dict[int, Scores], thresholds: Sequence[float] = GRID) -> float:
    """The highest threshold whose dropped roofs are wrong at least as often as right, at every zoom."""
    return max(
        t
        for t in thresholds
        if all(r["dropped_wrong"] >= r["dropped_right"] for s in scores.values() for r in sweep(s, [t]))
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roofs", type=Path, help="best-<group>-<split>-roofs.csv of one run")
    args = ap.parse_args(argv)
    scores = read_scores(args.roofs)
    print("| zoom | threshold | kept | accuracy of kept | dropped: right | dropped: wrong |")
    print("|---|--:|--:|--:|--:|--:|")
    for z, s in scores.items():
        for r in sweep(s, GRID):
            print(
                f"| z{z} | {r['threshold']:.2f} | {r['kept']:.1%} | {r['accuracy_kept']:.3f} "
                f"| {r['dropped_right']} | {r['dropped_wrong']} |"
            )
    print(f"\nchosen threshold: {choose_threshold(scores):.2f}")


if __name__ == "__main__":
    main()
