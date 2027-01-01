"""The base model's test scores on the roofs that fAIr's own split would have let into the test.

    python -m experiments.gap_scores --roofs roofs_final.parquet --predictions best-base-test-roofs.csv

`spatial_split` of fair-py-ops keeps a gap of GAP tiles at zoom 19 between the test tiles and all others. Our
base split has no such gap: it keeps whole blocks apart, and blocks can touch. This scores the saved
predictions (`experiments.run eval`) again, without the test roofs whose tile is within the gap of a tile that
holds a training or validation roof. A roof's tile is the one with the centre of its bounding box.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from fair_rooftop.evaluate import block_bootstrap, merc_block, report
from fair_rooftop.params import CLASSES
from fair_rooftop.window import bounds, to_mercator

GAP = 1  # tiles, as `spatial_split` at zoom 19
ZOOMS = (19, 20)  # of the predictions

Tile = tuple[int, int]


def centre_tile(geometry) -> Tile:
    _, x, y = merc_block(bounds(to_mercator(geometry.__geo_interface__)), 19).split("/")
    return int(x), int(y)


def near(tiles: set[Tile], gap: int = GAP) -> set[Tile]:
    """The tiles and all tiles within `gap` of them, corners included."""
    reach = range(-gap, gap + 1)
    return {(x + dx, y + dy) for x, y in tiles for dx in reach for dy in reach}


def outside_gap(roofs, roof_ids: list[str]) -> np.ndarray:
    """Which of the base test roofs are not within the gap of a base training or validation roof."""
    base = roofs[roofs["group"] == "base"]
    tiles = {r.roof_id: (r.split, centre_tile(r.geometry)) for r in base.itertuples()}
    taken = near({tile for split, tile in tiles.values() if split in ("train", "val")})
    wrong = [roof_id for roof_id in roof_ids if tiles.get(roof_id, ("none",))[0] != "test"]
    if wrong:
        raise ValueError(
            f"{len(wrong)} predicted roofs are not base test roofs of this table, e.g. {wrong[0]}"
        )
    return np.array([tiles[roof_id][1] not in taken for roof_id in roof_ids])


def markdown(rows: list[dict], keep: np.ndarray) -> str:
    """The scores of all test roofs and of those kept, with 95 % block-bootstrap intervals."""
    lines = ["| zoom | roofs | n | accuracy | macro-F1 | " + " | ".join(CLASSES) + " |"]
    lines.append("|--:|---|--:|---|---|" + "--:|" * len(CLASSES))
    true = np.array([CLASSES.index(row["true"]) for row in rows])
    blocks = np.array([row["block"] for row in rows])
    for zoom in ZOOMS:
        pred = np.array([CLASSES.index(row[f"pred_z{zoom}"]) for row in rows])
        for name, mask in (("all", np.ones(len(rows), bool)), ("outside the gap", keep)):
            scores = report(true[mask], pred[mask])
            ci = block_bootstrap(true[mask], pred[mask], blocks[mask])
            cells = [str(zoom), name, str(scores["n"])]
            cells += [
                f"{scores[k]:.3f} ({ci[k]['lo']:.3f}-{ci[k]['hi']:.3f})" for k in ("accuracy", "macro_f1")
            ]
            by_class = scores["classes"].values()
            cells += [f"{c['f1']:.3f} ({c['support']})" if c["support"] else "-" for c in by_class]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roofs", type=Path, required=True, help="roofs_final.parquet of step 9")
    ap.add_argument("--predictions", type=Path, required=True, help="the per-roof CSV of run.py eval")
    args = ap.parse_args(argv)
    import geopandas as gpd

    with args.predictions.open(newline="") as f:
        rows = list(csv.DictReader(f))
    keep = outside_gap(gpd.read_parquet(args.roofs), [row["roof_id"] for row in rows])
    print(markdown(rows, keep))
    sites = [
        Counter(row["source"] for row, kept in zip(rows, keep, strict=True) if kept or all_)
        for all_ in (1, 0)
    ]
    print("roofs by source, kept of all:", {s: f"{sites[1][s]} of {n}" for s, n in sites[0].items()})


if __name__ == "__main__":
    main()
