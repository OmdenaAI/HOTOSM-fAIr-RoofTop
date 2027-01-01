"""Does a fine-tune on the fAIr package's example beat the base model, whatever the split and the seed?

    python -m experiments.nairobi_runs --hot <fAIr-guru-td-roof-type> --weights best.pt --out <folder>

Seven fine-tunes as the package's pipeline makes them: fair-py-ops' `spatial_split` of the chips with a
labelled roof, the crops of `build_area_cache`, then `finetune` and `fit_threshold`. There are five splits,
and two more training seeds on the first. Only the chips differ: fAIr compresses them once more, as JPEG.

The area follows a rule set before any run. It is all of labelled Nairobi, unless a run there does not beat
the base model on its validation roofs (a higher macro-F1 and no lower accuracy); then it is the smaller
north-east part. The test roofs are scored after that choice, so they play no part in it.

Each run keeps <out>/<area>/<run>/: best.pt, metrics.csv and val.json. A run that has val.json is not
repeated. <out>/result.json has all numbers, and they end the output too, as a table and as a line of JSON.
"""

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import NamedTuple

import torch

from experiments.fair_area import classes_of, fetch_chips
from experiments.nairobi_example import AREAS, build, in_area, read_hot
from fair_rooftop.area import build_area_cache, labelled_chips
from fair_rooftop.dataset import RoofCache
from fair_rooftop.evaluate import scores_from_counts
from fair_rooftop.params import CLASSES
from fair_rooftop.train import chip_counts, finetune, fit_threshold, score_checkpoint
from fair_rooftop.window import chip_tile

SPLITS = {
    42: (None, 0, 1),
    52: (None,),
    62: (None,),
    72: (None,),
    82: (None,),
}  # training seeds; None: split's
VAL_RATIO, TEST_RATIO = 0.2, 0.1  # as the package, like SETTINGS
SETTINGS = {"epochs": 10, "batch_size": 64, "learning_rate": 3e-4}
AVOID = {"train": ("val", "test"), "val": ("test",), "test": ()}  # the sides that must not see a side

log = logging.getLogger(__name__)


class Area(NamedTuple):
    name: str
    folder: Path
    chips: Path
    labels: Path  # a folder with one GeoJSON, as fAIr hands it over
    features: list[dict]


def write_json(path: Path, content: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content))
    os.replace(tmp, path)


def prepare(name: str, hot: tuple, out: Path) -> Area:
    """The chips and the labels of an area, with class numbers as fAIr gives them."""
    area = Area(name, out / name, out / name / "chips", out / name / "labels", build(*hot, name)[0])
    for feature in area.features:
        feature["properties"]["label"] = CLASSES.index(feature["properties"]["class"])
    area.labels.mkdir(parents=True, exist_ok=True)
    write_json(area.labels / "labels.geojson", {"type": "FeatureCollection", "features": area.features})
    tiles = {chip_tile(f"{tile_id}.tif")[1:] for tile_id in hot[1]["tile_id"]}
    fetch_chips("nairobi", {tile for tile in tiles if in_area(tile, name)}, area.chips)
    log.info("%s: %d labelled roofs", name, len(area.features))
    return area


def split_area(area: Area, seed: int) -> dict:
    from fair.stac.splits import spatial_split

    chips = labelled_chips(area.chips, area.features)
    return spatial_split(chips, VAL_RATIO, TEST_RATIO, seed, labels=str(area.labels))


def side_cache(area: Area, split: dict, side: str, out: Path) -> RoofCache:
    avoid = [chip for other in AVOID[side] for chip in split[f"{other}_chip_names"]]
    return build_area_cache(area.chips, area.features, split[f"{side}_chip_names"], avoid, out / side)


def run_name(split_seed: int, train_seed: int | None) -> str:
    return f"split{split_seed}" + ("" if train_seed is None else f"-seed{train_seed}")


def train_split(area: Area, split_seed: int, train_seeds: tuple, weights: Path, device: str) -> list[dict]:
    """Fine-tune on one split with each seed; the rows have the validation scores, not the test scores."""
    folders = [area.folder / run_name(split_seed, seed) for seed in train_seeds]
    if all((folder / "val.json").exists() for folder in folders):
        return [json.loads((folder / "val.json").read_text()) for folder in folders]
    split = split_area(area, split_seed)
    crops = area.folder / f"crops{split_seed}"
    train, val = (side_cache(area, split, side, crops) for side in ("train", "val"))
    base = score_checkpoint(weights, val, device)
    rows = []
    for folder, given in zip(folders, train_seeds, strict=True):
        shutil.rmtree(folder, ignore_errors=True)  # of a run that was cut off: nothing is resumed
        seed = split["seed"] if given is None else given
        start = time.time()
        tuned = finetune(train, val, weights, folder, **SETTINGS, seed=seed, device=device)
        row = {
            "run": folder.name,
            "split_seed": split["seed"],
            "train_seed": seed,
            "chips": {side: len(split[f"{side}_chip_names"]) for side in AVOID},
            "train_classes": classes_of(train),
            "val_classes": classes_of(val),
            "best_epoch": tuned.best_epoch,
            "epochs_run": tuned.epochs_run,
            "seconds": round(time.time() - start, 1),
            "val": {"base": base, "tuned": score_checkpoint(folder / "best.pt", val, device)},
            "threshold": fit_threshold(folder / "best.pt", train, val, seed=seed, device=device),
        }
        (folder / "last.pt").unlink(missing_ok=True)  # only needed to resume
        write_json(folder / "val.json", row)
        rows.append(row)
    shutil.rmtree(crops)  # some GB
    return rows


def passes(row: dict) -> bool:
    """Whether the fine-tuned model beats the base model on the validation roofs."""
    base, tuned = row["val"]["base"], row["val"]["tuned"]
    return tuned["macro_f1"] > base["macro_f1"] and tuned["accuracy"] >= base["accuracy"]


def score_test(area: Area, split_seed: int, rows: list[dict], weights: Path, device: str) -> None:
    """Add to the rows of one split the scores of base and fine-tuned on its test roofs."""
    from fair.stac.splits import block_intervals, sum_counts

    def headline(counts: dict) -> dict:
        scores = scores_from_counts(counts)
        return {key: scores[key] for key in ("accuracy", "macro_f1")}

    split = split_area(area, split_seed)
    crops = area.folder / f"crops{split_seed}"
    test = side_cache(area, split, "test", crops)
    base = chip_counts(weights, test, device)
    for row in rows:
        tuned = chip_counts(area.folder / row["run"] / "best.pt", test, device)
        row["test"] = {
            "classes": classes_of(test),
            "base": scores_from_counts(sum_counts(base)),
            "tuned": scores_from_counts(sum_counts(tuned)),
            "intervals": block_intervals(tuned, headline, split["block_size"], baseline_counts=base),
        }
    shutil.rmtree(crops)


def run_all(hot: tuple, weights: Path, out: Path, device: str) -> dict:
    """All runs on the area that the rule picks, with the validation scores of every area tried."""
    validation = {}
    for name in AREAS:
        area = prepare(name, hot, out)
        by_split = {
            seed: train_split(area, seed, train_seeds, weights, device)
            for seed, train_seeds in SPLITS.items()
        }
        rows = [row for split_rows in by_split.values() for row in split_rows]
        validation[name] = {row["run"]: row["val"] for row in rows}
        failed = [row["run"] for row in rows if not passes(row)]
        log.info(
            "%s: %d of %d runs beat the base model on validation", name, len(rows) - len(failed), len(rows)
        )
        if not failed:
            break
    for seed, split_rows in by_split.items():
        score_test(area, seed, split_rows, weights, device)
    return {"area": name, "passed": not failed, "validation": validation, "runs": rows}


def markdown(rows: list[dict]) -> str:
    """One line per run. Each score is base → tuned; the change on test has its 95 % interval."""

    def score(row: dict, side: str, key: str) -> str:
        return " → ".join(f"{row[side][model][key]:.3f}" for model in ("base", "tuned"))

    def interval(row: dict, key: str) -> str:
        found = row["test"]["intervals"]["change"].get(key)
        return "{:+.3f} to {:+.3f}".format(*found) if found else "-"

    lines = [
        "| run | val roofs | val accuracy | val macro-F1 | test roofs | test accuracy | change "
        "| test macro-F1 | change | threshold | best/run | min |",
        "|---|--:|---|---|--:|---|---|---|---|--:|--:|--:|",
    ]
    for row in rows:
        cells = [
            row["run"],
            str(sum(row["val_classes"].values())),
            score(row, "val", "accuracy"),
            score(row, "val", "macro_f1"),
            str(sum(row["test"]["classes"].values())),
            score(row, "test", "accuracy"),
            interval(row, "accuracy"),
            score(row, "test", "macro_f1"),
            interval(row, "macro_f1"),
            f"{row['threshold']['threshold']:.2f}",
            f"{row['best_epoch']}/{row['epochs_run']}",
            f"{row['seconds'] / 60:.1f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hot", type=Path, required=True, help="local copy of hotosm/fAIr-guru-td-roof-type")
    ap.add_argument("--weights", type=Path, required=True, help="the base model's best.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = run_all(read_hot(args.hot), args.weights, args.out, args.device)
    write_json(args.out / "result.json", result)
    print(f"area: {result['area']}; every run beats the base model on validation: {result['passed']}")
    print(markdown(result["runs"]))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
