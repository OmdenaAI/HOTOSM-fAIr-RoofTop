"""Does a fine-tune beat the base model when it runs as it will in fAIr: one area, one zoom?

    python -m experiments.fair_area --roofs roofs_final.parquet --patches patches.json --weights best.pt \\
        --out <folder>

Repeats experiments/small_area.py on the same HOT patches (`--patches` is its patches.json), at zoom 19 only
and through the functions that fAIr calls. An area's folder holds the chips of the patch's own z18 blocks and
no margin, as a mapper's dataset would. `split_chips` splits it anew, `build_area_cache` crops it, `finetune`
trains, and `score_checkpoint` scores the base and the tuned model on the area's validation roofs and on the
hot/test roofs of the same town.

Each run writes <out>/runs/<area>-<settings>/: best.pt, metrics.csv, run.log and result.json. A run that has
result.json is not repeated. The chips are fetched once, to <out>/chips/.
"""

import argparse
import io
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import rasterio
import torch
from PIL import Image

from fair_rooftop.area import BLOCK_ZOOM, build_area_cache, split_chips
from fair_rooftop.dataset import RoofCache
from fair_rooftop.evaluate import merc_block, paired_bootstrap, report
from fair_rooftop.model import load_checkpoint
from fair_rooftop.params import CLASSES
from fair_rooftop.train import evaluate_cache, finetune, score_checkpoint
from fair_rooftop.window import TILE_SIZE, Window, bounds, chip_index, to_mercator, window_transform

ZOOM = 19
OAM = "https://tiles.openaerialmap.org"
TILES = {
    "nairobi": f"{OAM}/69ed845c45781de300a01b24/0/69ed845c45781de300a01b25/{{z}}/{{x}}/{{y}}",
    "stellenbosch": f"{OAM}/69398bde91e1cc75b4a054f5/0/69398bde91e1cc75b4a054f6/{{z}}/{{x}}/{{y}}",
}
FETCHERS = 3  # tiles asked for at the same time
RETRY_AFTER = (2, 10)  # seconds
N_BOOT, MIN_SUPPORT = 1000, 20  # as in small_area.py

log = logging.getLogger(__name__)

Tile = tuple[int, int]  # (x, y) at ZOOM


class Settings(NamedTuple):
    """What a mapper can set in fAIr, and the seed."""

    epochs: int
    batch_size: int
    learning_rate: float
    val_ratio: float
    seed: int

    @property
    def tag(self) -> str:
        return f"e{self.epochs}-b{self.batch_size}-lr{self.learning_rate:g}-v{self.val_ratio:g}-s{self.seed}"


def block_tiles(blocks: Iterable[str]) -> set[Tile]:
    """The ZOOM tiles of "18/x/y" blocks."""
    n = 2 ** (ZOOM - BLOCK_ZOOM)
    corners = [[int(v) * n for v in block.split("/")[1:]] for block in blocks]
    return {(x + i, y + j) for x, y in corners for i in range(n) for j in range(n)}


def chip_name(x: int, y: int) -> str:
    return f"OAM-{x}-{y}-{ZOOM}.tif"


def count_roofs(features: list[dict], chip_names: Iterable[str]) -> int:
    """How many roofs have their centre on one of the chips."""
    centres = (merc_block(bounds(to_mercator(f["geometry"])), ZOOM).split("/")[1:] for f in features)
    names = set(chip_names)
    return sum(chip_name(*xy) in names for xy in centres)


def _hot(roofs, site: str, split: str):
    return roofs[(roofs["group"] == "hot") & (roofs["site"] == site) & (roofs["split"] == split)]


def site_features(roofs, site: str, split: str) -> list[dict]:
    """The labelled footprints of one HOT town and split of roofs_final.parquet, as fAIr hands them over."""
    return [
        {
            "type": "Feature",
            "properties": {"roof_id": r.roof_id, "block": r.block, "label": CLASSES.index(r.cls_final)},
            "geometry": r.geometry.__geo_interface__,
        }
        for r in _hot(roofs, site, split).itertuples()
    ]


def tiles_of_test_roofs(roofs, site: str) -> set[Tile]:
    """The chips that the training set holds for a town's hot/test roofs."""
    return {(x, y) for tiles in _hot(roofs, site, "test")["tiles_z19"] for x, y in json.loads(tiles)}


def fetch_tile(url: str) -> np.ndarray | None:
    """RGB of a tile, or None where the photo has no tile."""
    request = urllib.request.Request(url, headers={"User-Agent": "xyz-tile-fetcher/1.0"})
    for wait in (*RETRY_AFTER, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")) if data else None
        except OSError as e:  # HTTPError and timeouts too
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                return None
            if wait is None:
                raise
            time.sleep(wait)


def write_chip(folder: Path, x: int, y: int, rgb: np.ndarray) -> None:
    """The tile as a georeferenced GeoTIFF without a mask: the library reads pure black as missing."""
    path = folder / chip_name(x, y)
    tmp = path.with_suffix(".tmp")
    profile = {"driver": "GTiff", "width": TILE_SIZE, "height": TILE_SIZE, "count": 3, "dtype": "uint8"}
    transform = window_transform(Window(x * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, ZOOM))
    with rasterio.open(tmp, "w", **profile, crs="EPSG:3857", transform=transform, compress="deflate") as dst:
        dst.write(rgb.transpose(2, 0, 1))
    os.replace(tmp, path)


def fetch_chips(site: str, tiles: set[Tile], folder: Path) -> None:
    """Write the chips of `tiles` that `folder` does not have yet."""
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(tile: Tile) -> bool:
        x, y = tile
        if not (folder / chip_name(x, y)).exists():
            rgb = fetch_tile(TILES[site].format(z=ZOOM, x=x, y=y))
            if rgb is None:
                return False
            write_chip(folder, x, y, rgb)
        return True

    with ThreadPoolExecutor(FETCHERS) as pool:
        found = sum(pool.map(fetch, sorted(tiles)))
    log.info("%s: %d of %d chips have imagery", folder.name, found, len(tiles))


def predictions(checkpoint: Path, cache: RoofCache, device: str) -> np.ndarray:
    """The class of every roof, which `score_checkpoint` does not give and the bootstrap needs."""
    model, _ = load_checkpoint(checkpoint, device)
    return evaluate_cache(model, cache, ZOOM, 128, device, amp=device == "cuda")["y_pred"]


def compare(base: Path, tuned: Path, cache: RoofCache, device: str) -> dict:
    """The change from base to tuned on the roofs of `cache`, with its paired block-bootstrap interval, and
    the macro-F1 of both over the classes with at least MIN_SUPPORT roofs."""
    a, b = (predictions(checkpoint, cache, device) for checkpoint in (base, tuned))
    blocks = np.array([r["block"] for r in cache.roofs])
    change = paired_bootstrap(cache.labels, a, b, blocks, n_boot=N_BOOT, min_support=MIN_SUPPORT)
    supported = [report(cache.labels, p, min_support=MIN_SUPPORT)["macro_f1_supported"] for p in (a, b)]
    return {"macro_f1_supported": supported} | {
        f"{key}_change": change[key] for key in ("accuracy", "macro_f1", "macro_f1_supported")
    }


def classes_of(cache: RoofCache) -> dict[str, int]:
    return dict(Counter(CLASSES[k] for k in cache.labels))


def run_area(
    area: str, patch: dict, roofs, weights: Path, out: Path, settings: Settings, device: str
) -> dict:
    """Fine-tune on one patch and score base and tuned; returns and saves the numbers."""
    run = out / "runs" / f"{area}-{settings.tag}"
    result = run / "result.json"
    if result.exists():
        return json.loads(result.read_text())
    run.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run / "run.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logging.getLogger().addHandler(handler)
    try:
        row = _run_area(area, patch, roofs, weights, out, run, settings, device)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    result.write_text(json.dumps(row, indent=2))
    (run / "last.pt").unlink(missing_ok=True)  # only needed to resume
    return row


def _run_area(
    area: str, patch: dict, roofs, weights: Path, out: Path, run: Path, settings: Settings, device: str
) -> dict:
    site = patch["site"]
    chips, test_chips = out / "chips" / area, out / "chips" / f"{site}-test"
    fetch_chips(site, block_tiles(patch["train"]["blocks"] + patch["val"]["blocks"]), chips)
    fetch_chips(site, tiles_of_test_roofs(roofs, site), test_chips)
    features, test_features = (site_features(roofs, site, split) for split in ("train", "test"))

    split = split_chips(chips, features, settings.val_ratio, settings.seed)
    train = build_area_cache(chips, features, split["train"], split["val"], run / "train")
    val = build_area_cache(chips, features, split["val"], [], run / "val")
    test_names = [p.name for p in chip_index(test_chips).values()]
    test = build_area_cache(test_chips, test_features, test_names, [], run / "test")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    tuned = finetune(
        train,
        val,
        weights,
        run,
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        seed=settings.seed,
        device=device,
    )
    seconds = time.time() - start
    peak = torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None

    best = run / "best.pt"
    counts = {side: count_roofs(features, names) for side, names in split.items()}
    return {
        "area": area,
        "settings": settings._asdict(),
        "labelled": sum(counts.values()),
        "split": counts,
        "kept": {"train": train.n_roofs, "val": val.n_roofs},
        "classes": {"train": classes_of(train), "val": classes_of(val), "test": classes_of(test)},
        "best_epoch": tuned.best_epoch,
        "epochs_run": tuned.epochs_run,
        "train_losses": tuned.train_losses,
        "val_losses": tuned.val_losses,
        "seconds": round(seconds, 1),
        "peak_gpu_mib": peak,
        "scores": {
            name: {
                model: score_checkpoint(checkpoint, cache, device)
                for model, checkpoint in (("base", weights), ("tuned", best))
            }
            for name, cache in (("val", val), ("test", test))
        },
        "test": {"roofs": test.n_roofs, **compare(weights, best, test, device)},
    }


def markdown(rows: list[dict]) -> str:
    """One line per run; each score is base → tuned, with the 95 % interval of the change on test. The last
    macro-F1 counts only the classes with at least MIN_SUPPORT test roofs."""

    def score(row: dict, name: str, key: str) -> str:
        return " → ".join(f"{row['scores'][name][model][key]:.3f}" for model in ("base", "tuned"))

    def change(row: dict) -> str:
        return "{delta:+.3f} ({lo:+.3f} to {hi:+.3f})".format(**row["test"]["accuracy_change"])

    lines = [
        "| area | settings | labelled | split train/val | kept train/val | val accuracy | val macro-F1 | "
        "test accuracy | change | test macro-F1 | supported | best epoch | epochs | minutes | peak GPU MiB |",
        "|---|---|--:|--:|--:|---|---|---|---|---|---|--:|--:|--:|--:|",
    ]
    for r in rows:
        cells = [
            r["area"],
            Settings(**r["settings"]).tag,
            r["labelled"],
            "{train}/{val}".format(**r["split"]),
            "{train}/{val}".format(**r["kept"]),
            score(r, "val", "accuracy"),
            score(r, "val", "macro_f1"),
            score(r, "test", "accuracy"),
            change(r),
            score(r, "test", "macro_f1"),
            " → ".join(f"{f1:.3f}" for f1 in r["test"]["macro_f1_supported"]),
            r["best_epoch"],
            r["epochs_run"],
            f"{r['seconds'] / 60:.1f}",
            "-" if r["peak_gpu_mib"] is None else f"{r['peak_gpu_mib']:.0f}",
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roofs", type=Path, required=True, help="roofs_final.parquet of step 9")
    ap.add_argument("--patches", type=Path, required=True, help="patches.json of small_area.py")
    ap.add_argument("--weights", type=Path, required=True, help="the base model's best.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--areas", nargs="+", help="patch names; all of --patches if left out")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import geopandas as gpd

    roofs = gpd.read_parquet(args.roofs)
    patches = json.loads(args.patches.read_text())
    settings = Settings(args.epochs, args.batch_size, args.learning_rate, args.val_ratio, args.seed)
    rows = [
        run_area(area, patches[area], roofs, args.weights, args.out, settings, args.device)
        for area in args.areas or patches
    ]
    print(markdown(rows))


if __name__ == "__main__":
    main()
