"""Training-set plan (step 9): which roof goes to which group and split.

Groups (data/class_mapping.md, decisions of 2026-12-08):
  base       all training sources except HOT: Nacala, Kakuma (outline filter applied), Kampala,
             Monrovia, and the filter-kept tiles/concrete roofs of five Dar scenes
  hot        HOT's guru set, kept apart for the fine-tuning experiment
  test_dar   the other Dar scenes (hard test set)
  test_acc   Accra (hard test set)
  test_ptn   Port-au-Prince (evaluation only, after its visual check)

base and hot are split by z17 block (about 300 m) into train / val / test, keeping each class
close to the target shares, so that neighbouring buildings never sit on both sides of a split. A block
has one split for every source, and a roof whose crop window reaches a block of another split is dropped.
"""
import json
import math
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from .geo import TILE_SIZE, crop_window, to_mercator
from .taxonomy import FINAL_CLASSES, final_class

DAR_TRAIN_SCENES = ("dar_63c3f9", "dar_385a0e", "dar_24a7d8", "dar_f883a0", "dar_0a4c40")
BASE_SOURCES = ("nacala", "kakuma", "oc_kam", "oc_mon")
TEST_SOURCES = {"oc_dar": "test_dar", "oc_acc": "test_acc", "oc_ptn": "test_ptn"}
SPLIT_GROUPS = ("base", "hot")
# Training reads a context window around each crop window: min side and scale times this. Mirrors
# fair_rooftop.dataset.CONTEXT (not imported: the study does not depend on fair_rooftop); a test there pins it.
CONTEXT = 1.25


def assign_groups(roofs, kakuma_flagged=(), audit_keep=None):
    """Add cls_final, group, clean and drop columns. Rows with a drop reason are not used.

    kakuma_flagged: roof_ids flagged by the step-7 outline filter.
    audit_keep: {roof_id: kept} from the step-8 keep.csv files. clean is that verdict for audited
                roofs and NA for every other roof.
    """
    df = roofs.copy()
    df["cls_final"] = df["class_raw"].map(final_class)
    df["group"] = None
    df["drop"] = None
    df["clean"] = df["roof_id"].map(audit_keep or {}).astype("boolean")

    df.loc[df["dataset"] == "hot", "group"] = "hot"
    df.loc[df["dataset"].isin(BASE_SOURCES), "group"] = "base"
    for dataset, group in TEST_SOURCES.items():
        df.loc[df["dataset"] == dataset, "group"] = group

    # Dar training scenes: only the audited roofs the filter kept go to base; the rest is unused.
    dar_train = (df["dataset"] == "oc_dar") & df["site"].isin(DAR_TRAIN_SCENES)
    kept = df["clean"].fillna(False).astype(bool)  # NA = not audited = not kept
    df.loc[dar_train & kept, "group"] = "base"
    df.loc[dar_train & ~kept, "drop"] = "Dar training scene, not a filter-kept roof"

    df.loc[df["roof_id"].isin(set(kakuma_flagged)), "drop"] = "Kakuma outline flagged (step 7)"
    df.loc[df["group"].isna() & df["drop"].isna(), "drop"] = "source not used"
    df.loc[df["cls_final"].isna() & df["drop"].isna(), "drop"] = "no final class (ignored tag)"
    return df


def cap_class(df, cls="metal", cap=3000, seed=0):
    """Keep at most `cap` roofs of `cls` per dataset and group; mark the rest dropped."""
    df = df.copy()
    live = df["drop"].isna() & (df["cls_final"] == cls)
    rng = np.random.default_rng(seed)
    for _, idx in df[live].groupby(["dataset", "group"]).groups.items():
        if len(idx) > cap:
            extra = rng.choice(np.asarray(idx), len(idx) - cap, replace=False)
            df.loc[extra, "drop"] = f"{cls} cap ({cap} per source)"
    return df


def split_blocks(df, test=0.15, val=0.10, block_zoom=17, seed=0, min_side=24.0, scale=1.6, context=CONTEXT):
    """Add split (train / val / test) and split_block columns; drop roofs whose window crosses splits.

    base and hot are split by XYZ block at `block_zoom` (z17 is about 300 m), so that neighbouring
    buildings stay on one side. A block gets one split for every dataset of base and hot, so imagery
    of the same place from two sources never lands on both sides. Blocks holding a roof of a
    test-only group (every group other than base and hot, split = "test") are test. The other blocks
    are assigned greedily, largest first: each goes to the split it brings closest to its targets
    per dataset and class (distance weighted by 1 / count, so rare classes and small sources count
    as much as metal). This keeps every class of every source near the target shares. If the test-only
    blocks alone exceed the test target of a class, train and val split what is left of it val : train.

    A roof whose crop window (side max(min_side, scale x longest side), times `context` for the
    context window read in training) reaches into a block of another split would share imagery
    with that split: it is marked dropped.
    """
    from .geo import block_id

    df = df.copy()
    df["split"] = None
    df["split_block"] = [block_id(x, y, block_zoom) for x, y in zip(df["lon"], df["lat"])]
    live = df["drop"].isna()
    split_live = live & df["group"].isin(SPLIT_GROUPS)
    test_only = live & ~df["group"].isin(SPLIT_GROUPS)
    df.loc[test_only, "split"] = "test"
    shares = {"test": test, "val": val, "train": 1 - test - val}
    rng = np.random.default_rng(seed)
    assign = dict.fromkeys(df.loc[test_only, "split_block"], "test")
    part = df[split_live]
    if len(part):
        counts = pd.crosstab(part["split_block"], [part["dataset"], part["group"], part["cls_final"]])
        total = counts.sum()
        weight = 1 / total
        filled = {s: pd.Series(0.0, index=counts.columns) for s in shares}
        filled["test"] += counts[counts.index.isin(list(assign))].sum()
        # Where the test-only blocks already overfill test, train and val share the rest in their own
        # proportion. With goals of the full total, train could not be filled and val would get nothing.
        forced = filled["test"].copy()
        over = forced > shares["test"] * total
        goal = {s: (share * total).where(~over, (total - forced) * share / (1 - test)) for s, share in shares.items()}
        goal["test"] = goal["test"].where(~over, forced)
        order = counts.index[np.lexsort((rng.random(len(counts)), -counts.sum(axis=1).to_numpy()))]
        for block in order:
            if block in assign:
                continue
            n = counts.loc[block]

            def change(s):  # how much closer (negative) or further this block moves split s from its targets
                return float((weight * ((filled[s] + n - goal[s]).abs() - (filled[s] - goal[s]).abs())).sum())

            best = min(shares, key=lambda s: (change(s), s != "train"))
            filled[best] += n
            assign[block] = best
        df.loc[part.index, "split"] = part["split_block"].map(assign)

    used = df[df["split"].notna()]
    reach = window_blocks(used, block_zoom, min_side, scale, context)
    crosses = [any(assign.get(b, s) != s for b in blocks) for blocks, s in zip(reach, used["split"])]
    df.loc[used.index[crosses], "drop"] = "crop window reaches a block in another split"
    return df


def drop_rejected(df, splits=("train", "val")):
    """Drop the roofs a step-8 class review rejected (clean is False) from `splits`.

    Training and early stopping see only labels the review kept. Test keeps every roof with its clean
    flag, so evaluation reports all roofs and the checked subset side by side. Run after split_blocks.
    """
    df = df.copy()
    rejected = df["drop"].isna() & df["split"].isin(splits) & df["clean"].eq(False).fillna(False).astype(bool)
    df.loc[rejected, "drop"] = "rejected by the class review (step 8)"
    return df


def window_blocks(df, zoom, min_side=24.0, scale=1.6, context=CONTEXT):
    """Per roof, the block ids at `zoom` its crop window (times `context`) touches.

    Uses the geometry column when there is one, else the lon / lat point.
    """
    import shapely

    from .geo import _TO_MERC, ORIGIN

    geom = getattr(df, "geometry", None)
    if geom is not None:
        minx, miny, maxx, maxy = shapely.bounds(np.asarray(geom, dtype=object)).T
    else:
        minx = maxx = df["lon"].to_numpy(float)
        miny = maxy = df["lat"].to_numpy(float)
    x0, y0 = _TO_MERC.transform(minx, miny)
    x1, y1 = _TO_MERC.transform(maxx, maxy)
    stretch = 1.0 / np.cos(np.radians(df["lat"].to_numpy(float)))  # ground metres -> Mercator metres
    half = np.maximum(min_side * stretch, scale * np.maximum(x1 - x0, y1 - y0)) * context / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    n = 2 ** zoom
    tx0, tx1 = (np.floor((np.stack([cx - half, cx + half]) + ORIGIN) / (2 * ORIGIN) * n)).astype(int)
    ty0, ty1 = (np.floor((ORIGIN - np.stack([cy + half, cy - half])) / (2 * ORIGIN) * n)).astype(int)
    return [{f"{zoom}/{x}/{y}" for x in range(a, b + 1) for y in range(c, d + 1)}
            for a, b, c, d in zip(tx0, tx1, ty0, ty1)]


def roof_tiles(geom, lat, zoom, min_side=24.0, scale=1.6, context=CONTEXT):
    """XYZ tiles (x, y) covering the roof's context window: the crop window with min side and scale times
    `context`, the imagery training reads (experiments/extract_crops.py). Returns (tiles, window side).

    The window is padded by one pixel on each side: fair_rooftop takes the latitude of the bounding-box
    centre, the plan passes the centroid's, and that can move the window's edges by one pixel.
    context=1.0 gives the tiles of the crop window itself.
    """
    px0, py0, size = crop_window(to_mercator(geom), lat, zoom, min_side * context, scale * context)
    x0, y0 = (px0 - 1) // TILE_SIZE, (py0 - 1) // TILE_SIZE
    x1, y1 = (px0 + size) // TILE_SIZE, (py0 + size) // TILE_SIZE
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)], size


def export_units(roofs, zooms):
    """The blocks the export renders: [(group, split, block, {(z, x, y): [roof index, ...]})], each tile of a
    group/split owned by the first block (in block order) whose roofs touch it."""
    units = []
    for (group, split), part in roofs.groupby(["group", "split"]):
        owner, members = {}, defaultdict(list)
        for i, row in part.sort_values("block").iterrows():
            for z in zooms:
                for x, y in json.loads(row[f"tiles_z{z}"]):
                    owner.setdefault((z, x, y), row["block"])
                    members[(z, x, y)].append(i)
        per_block = defaultdict(dict)
        for key, block in owner.items():
            per_block[block][key] = members[key]
        units += [(group, split, block, owned) for block, owned in per_block.items()]
    return units


def part_path(ts, group, split, block):
    """A block's stats file; it is written last, so its presence marks the block as exported."""
    return ts / "parts" / group / split / (re.sub(r"\W", "_", block) + ".parquet")


def write_block_stats(out, rows, empty):
    """Write a block's .empty.json, then its stats parquet (the commit marker), each to a temp name first."""
    out.parent.mkdir(parents=True, exist_ok=True)
    _replace(out.with_suffix(".empty.json"), lambda tmp: tmp.write_text(json.dumps(empty)))
    stats = pd.DataFrame(rows, columns=["roof_id", "zoom", "roof_px", "valid_px"])
    _replace(out, stats.to_parquet)


def _replace(path, write):
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def blocks_without_stats(ts, units):
    """(group, split, block) of every planned block whose stats file is not on disk."""
    return [(g, s, b) for g, s, b, _ in units if not part_path(ts, g, s, b).exists()]


def counts_table(df):
    live = df[df["drop"].isna()]
    t = pd.crosstab([live["group"], live["split"]], live["cls_final"]).reindex(columns=FINAL_CLASSES, fill_value=0)
    t["total"] = t.sum(axis=1)
    return t


def human_bytes(n):
    if n <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    i = min(int(math.log(n, 1024)), len(units) - 1)
    return f"{n / 1024 ** i:.1f} {units[i]}"
