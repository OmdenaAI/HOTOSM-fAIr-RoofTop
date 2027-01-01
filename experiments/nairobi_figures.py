"""The two figures of experiments/nairobi_runs.py: a map of the first split, and the test scores of all runs.

    python -m experiments.nairobi_figures --hot <fAIr-guru-td-roof-type> --result result.json --out <folder>

Writes split-map.png and test-scores.png. The map makes the split again with fair-py-ops, over the same
imagery at zoom MAP_ZOOM.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from experiments import fair_area
from experiments.fair_area import ZOOM, chip_name
from experiments.nairobi_example import build, in_area, read_hot
from experiments.nairobi_runs import SPLITS, TEST_RATIO, VAL_RATIO, write_json
from fair_rooftop.evaluate import merc_block
from fair_rooftop.params import CLASSES
from fair_rooftop.window import TILE_SIZE, bounds, chip_tile, to_mercator

MAP_ZOOM = 17
SIDES = {"train": ("Training", "#ec4647"), "val": ("Validation", "#257de0"), "test": ("Test", "#f2a600")}
BASE, TUNED, INK, MUTED, GRID = "#9c9c9c", "#257de0", "#191919", "#666666", "#e4e4e4"

Tile = tuple[int, int]  # (x, y) at ZOOM


def first_split(hot: tuple, area: str) -> tuple[dict[str, set[Tile]], set[Tile]]:
    """(the tiles of each side of the first split, all tiles of the area)."""
    from fair.stac.splits import spatial_split

    features = build(*hot, area)[0]
    chips = set()
    for feature in features:
        feature["properties"]["label"] = CLASSES.index(feature["properties"]["class"])
        _, x, y = merc_block(bounds(to_mercator(feature["geometry"])), ZOOM).split("/")
        chips.add(chip_name(int(x), int(y)))
    with tempfile.TemporaryDirectory() as labels:
        write_json(Path(labels) / "labels.geojson", {"type": "FeatureCollection", "features": features})
        split = spatial_split(sorted(chips), VAL_RATIO, TEST_RATIO, next(iter(SPLITS)), labels=labels)
    sides = {side: {chip_tile(name)[1:] for name in split[f"{side}_chip_names"]} for side in SIDES}
    tiles = {chip_tile(f"{tile_id}.tif")[1:] for tile_id in hot[1]["tile_id"]}
    return sides, {tile for tile in tiles if in_area(tile, area)}


def backdrop(tiles: set[Tile]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """The imagery around the tiles, white where there is none, and its (left, right, bottom, top)."""
    n = 2 ** (ZOOM - MAP_ZOOM)
    xs, ys = ([v // n for v in values] for values in zip(*tiles, strict=True))
    left, right, top, bottom = min(xs), max(xs) + 1, min(ys), max(ys) + 1
    image = np.full(((bottom - top) * TILE_SIZE, (right - left) * TILE_SIZE, 3), 255, np.uint8)
    for x in range(left, right):
        for y in range(top, bottom):
            rgb = fair_area.fetch_tile(fair_area.TILES["nairobi"].format(z=MAP_ZOOM, x=x, y=y))
            if rgb is not None:
                r, c = (y - top) * TILE_SIZE, (x - left) * TILE_SIZE
                image[r : r + TILE_SIZE, c : c + TILE_SIZE] = np.where(rgb.any(2, keepdims=True), rgb, 255)
    return image, (left * n, right * n, bottom * n, top * n)


def split_map(sides: dict[str, set[Tile]], tiles: set[Tile], path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    image, extent = backdrop(tiles)
    fig, ax = plt.subplots(figsize=(11, 7.4))
    ax.imshow(image, extent=extent)
    gap = {"facecolor": "none", "edgecolor": "white", "hatch": "////", "linewidth": 0}
    for side, held in (*sides.items(), ("gap", tiles.difference(*sides.values()))):
        style = gap if side == "gap" else {"color": SIDES[side][1], "alpha": 0.5, "linewidth": 0}
        for x, y in held:
            ax.add_patch(Rectangle((x, y), 1, 1, **style))
    handles = [
        Patch(color=color, alpha=0.6, label=f"{name}, {len(sides[side])} tiles")
        for side, (name, color) in SIDES.items()
    ]
    left_out = len(tiles) - sum(map(len, sides.values()))
    handles.append(
        Patch(facecolor="#777777", edgecolor="white", hatch="////", label=f"Not used, {left_out} tiles")
    )
    xs, ys = zip(*tiles, strict=True)
    ax.set(xlim=(min(xs) - 0.5, max(xs) + 1.5), ylim=(max(ys) + 3, min(ys) - 0.5))
    ax.axis("off")
    lat = math.atan(math.sinh(math.pi * (1 - 2 * ys[0] / 2**ZOOM)))
    metres = 2 * math.pi * 6378137 * math.cos(lat) / 2**ZOOM  # of a tile's side
    x0, y0 = min(xs), max(ys) + 2.4
    ax.plot([x0, x0 + 500 / metres], [y0, y0], color=INK, linewidth=3, solid_capstyle="butt")
    ax.text(x0 + 500 / metres + 0.3, y0, "500 m", va="center", color=INK, fontsize=10)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncols=4,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(0.5, 0.005, "Imagery: HOT, OpenAerialMap, CC BY 4.0", ha="center", color=MUTED, fontsize=8)
    fig.subplots_adjust(0.01, 0.08, 0.99, 0.99)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_label(row: dict) -> str:
    extra = row["run"].partition("-seed")[2]
    return f"Split {row['split_seed']}" + (f", training seed {extra}" if extra else "")


def test_scores(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, key, title in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro F1"), strict=True):
        base, tuned = ([row["test"][model][key] for row in rows] for model in ("base", "tuned"))
        for y, (a, b) in enumerate(zip(base, tuned, strict=True)):
            ax.plot([a, b], [y, y], color=GRID, linewidth=3, zorder=1)
        for values, color, name in ((base, BASE, "Base model"), (tuned, TUNED, "Fine-tuned")):
            ax.scatter(
                values,
                range(len(rows)),
                s=80,
                color=color,
                edgecolor="white",
                linewidth=1.5,
                label=name,
                zorder=2,
            )
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=MUTED)
        ax.spines[:].set_visible(False)
    names = [f"{run_label(row)} ({sum(row['test']['classes'].values()):,} roofs)" for row in rows]
    axes[0].set_yticks(range(len(rows)), names, color=INK)
    axes[0].invert_yaxis()
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False, labelcolor=INK
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hot", type=Path, required=True, help="local copy of hotosm/fAIr-guru-td-roof-type")
    ap.add_argument("--result", type=Path, required=True, help="result.json of nairobi_runs.py")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    result = json.loads(args.result.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    test_scores(result["runs"], args.out / "test-scores.png")
    split_map(*first_split(read_hot(args.hot), result["area"]), args.out / "split-map.png")


if __name__ == "__main__":
    main()
