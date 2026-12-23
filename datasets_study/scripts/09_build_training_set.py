"""Step 9: build the training set in fAIr's dataset layout.

Three stages, run in order (each is safe to re-run):

  --stage plan    Apply the class mapping and the decided rules to the step-1 roof index, cap metal,
                  split base and HOT by z17 block. Writes training_set/roofs_final.parquet,
                  plan.md (counts per group, split and class; drop reasons; chip count and size).
  --stage export  Write the imagery chips: every 256 px XYZ tile at each zoom that a roof's context
                  window (crop window times trainset.CONTEXT, what training reads) touches, as
                  <group>/<split>/oam/OAM-{x}-{y}-{z}.tif (EPSG:3857 GeoTIFF,
                  JPEG q90, internal nodata mask). Work is done block by block; a block is skipped on
                  re-run only if its stats file exists and every one of its chips is on disk (tiles
                  with no imagery are listed in parts/.../<block>.empty.json). Roof pixels are counted by
                  pixel-centre inclusion; a roof with no pixel centre at a zoom (subpixel) is counted with
                  all_touched on every tile, as fair_rooftop.window.roof_mask draws it in the crop cache.
  --stage finish  Drop roofs whose imagery covers < --min-cover of the roof at any zoom, write
                  <group>/<split>/osm/labels.geojson, summary.md and one contact sheet per class.
                  Stops if any planned block has no stats file or any chip a roof needs is missing
                  from disk (re-run export to repair).

Inputs under --out (the study root on Drive): index/roofs.parquet (step 1),
results/audit_kakuma/flags.csv (step 7), results/audit_*/keep.csv (step 8).

    python scripts/09_build_training_set.py --out "$OUT" --stage plan
    python scripts/09_build_training_set.py --out "$OUT" --cache "$CACHE" --stage export
    python scripts/09_build_training_set.py --out "$OUT" --stage finish
"""
import argparse
import glob
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from roofstudy.geo import TILE_SIZE, to_mercator, window_transform
from roofstudy.store import Store, setup_logging
from roofstudy.taxonomy import FINAL_CLASSES
from roofstudy.trainset import (CONTEXT, assign_groups, blocks_without_stats, cap_class, counts_table, drop_rejected,
                                export_units, human_bytes, part_path, roof_tiles, split_blocks, write_block_stats)

log = logging.getLogger("training_set")
TILE_BYTES = 27_000  # measured mean size of a 256 px JPEG q90 GeoTIFF chip (with mask), for the plan estimate


# ---------------------------------------------------------------- plan
def read_audits(root):
    """{roof_id: kept} from every step-8 keep.csv under results/."""
    keep = {}
    for path in sorted(glob.glob(str(root / "results" / "audit_*" / "keep.csv"))):
        k = pd.read_csv(path)
        keep.update(zip(k["roof_id"].astype(str), k["keep"].astype(str).str.lower() == "true"))
        log.info("audit %s: %d roofs, %d kept", Path(path).parent.name, len(k), (k["keep"].astype(str) == "True").sum())
    return keep


def plan(args, store, ts):
    import geopandas as gpd

    roofs = gpd.read_parquet(store.roofs)
    flags_path = store.root / "results" / "audit_kakuma" / "flags.csv"
    if not flags_path.exists():
        raise SystemExit(f"missing {flags_path}: the Kakuma outline filter (step 7, --summarise) is a decided rule. "
                         "Run step 7 or copy its flags.csv there.")
    f = pd.read_csv(flags_path)
    flagged = set(f.loc[f["flag"].astype(str) == "True", "roof_id"])
    log.info("Kakuma outline filter: %d of %d outlines flagged", len(flagged), len(f))
    df = assign_groups(roofs, flagged, read_audits(store.root))
    df = cap_class(df, "metal", args.metal_cap, args.seed)
    df = split_blocks(df, args.test_share, args.val_share, seed=args.seed, min_side=args.min_side, scale=args.scale)
    df = drop_rejected(df)  # step-8 rejects leave train and val; test keeps them, flagged clean=False

    live = df[df["drop"].isna()].copy()
    tiles = {}
    for z in args.zooms:
        # tiles of the context window (CONTEXT times the crop window) that training reads, not just the crop
        per_roof = [roof_tiles(g, lat, z, args.min_side, args.scale, CONTEXT)[0]
                    for g, lat in zip(live.geometry, live["lat"])]
        live[f"tiles_z{z}"] = [json.dumps(t) for t in per_roof]
        for (group, split), idx in live.groupby(["group", "split"]).groups.items():
            ts_set = {tuple(t) for i in idx for t in json.loads(live.at[i, f"tiles_z{z}"])}
            tiles[(group, split, z)] = len(ts_set)
    live.to_parquet(ts / "roofs_final.parquet")

    counts = counts_table(df)
    drops = df["drop"].fillna("used").value_counts().rename_axis("reason").to_frame("roofs")
    by_source = pd.crosstab([df.loc[df["drop"].isna(), "group"], df.loc[df["drop"].isna(), "dataset"]],
                            df.loc[df["drop"].isna(), "cls_final"]).reindex(columns=FINAL_CLASSES, fill_value=0)
    chips = pd.DataFrame([{"group": g, "split": s, "zoom": z, "chips": n} for (g, s, z), n in tiles.items()])
    chip_table = chips.pivot_table(index=["group", "split"], columns="zoom", values="chips", aggfunc="sum")
    chip_table.columns = [f"z{c} chips" for c in chip_table.columns]
    total = int(chips["chips"].sum())
    counts.to_csv(ts / "plan_counts.csv")
    lines = ["# Training set plan", "",
             f"Metal capped at {args.metal_cap} per source; base and HOT split by z17 block (about 300 m), "
             "one split per block for every source, roofs whose window crosses splits dropped "
             f"(test {args.test_share:.0%}, val {args.val_share:.0%}); zooms {', '.join(map(str, args.zooms))}.", "",
             "## Roofs per group, split and class", "", counts.to_markdown(), "",
             "## Roofs per group and source", "", by_source.to_markdown(), "",
             "## What happened to every roof of the index", "", drops.to_markdown(), "",
             "## Chips to export", "", chip_table.to_markdown(), "",
             f"Total {total:,} chips, about {human_bytes(total * TILE_BYTES)} on Drive.", ""]
    (ts / "plan.md").write_text("\n".join(lines))
    print("\n".join(lines))


# ---------------------------------------------------------------- export
class Imagery:
    """Renders one 256 px XYZ tile from the imagery references of the roofs on it."""

    def __init__(self, cache):
        from roofstudy.render import NacalaFiles, TileFetcher

        self.fetcher = TileFetcher(os.path.join(cache, "tiles"))
        self.nacala = NacalaFiles(os.path.join(cache, "nacala"))

    @staticmethod
    def refs(row):
        if row.img_kind == "tms":
            return [("tms", r) for r in json.loads(row.img_ref)]
        if row.dataset == "nacala":
            return [("nacala", row.img_ref)]
        return [("raster", row.img_ref)]

    def tile(self, refs, x, y, z):
        from roofstudy.render import render_raster, render_tms

        px0, py0 = x * TILE_SIZE, y * TILE_SIZE
        rgb = np.zeros((TILE_SIZE, TILE_SIZE, 3), np.uint8)
        valid = np.zeros((TILE_SIZE, TILE_SIZE), bool)
        for kind, ref in refs:  # composite: later references only fill what earlier ones miss
            if kind == "tms":
                r, v = render_tms(ref, px0, py0, TILE_SIZE, z, self.fetcher)
            else:
                path = self.nacala.path(ref) if kind == "nacala" else ref
                r, v = render_raster(path, px0, py0, TILE_SIZE, z)
            fill = v & ~valid
            rgb[fill] = r[fill]
            valid |= v
            if valid.all():
                break
        return rgb, valid


def write_chip(path, rgb, valid, x, y, z):
    import rasterio
    from rasterio.io import MemoryFile

    profile = dict(driver="GTiff", width=TILE_SIZE, height=TILE_SIZE, count=3, dtype="uint8", crs="EPSG:3857",
                   transform=window_transform(x * TILE_SIZE, y * TILE_SIZE, z), compress="JPEG",
                   photometric="YCBCR", jpeg_quality=90, tiled=True, blockxsize=TILE_SIZE, blockysize=TILE_SIZE)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(rgb.transpose(2, 0, 1))
            dst.write_mask(valid.astype(np.uint8) * 255)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(mem.read())
        tmp.rename(path)


def read_valid(path):
    import rasterio

    with rasterio.open(path) as src:
        return src.dataset_mask() > 0


def export(args, store, ts):
    import geopandas as gpd
    from roofstudy.render import roof_mask, subpixel

    roofs = gpd.read_parquet(ts / "roofs_final.parquet")
    imagery = Imagery(args.cache)
    units = export_units(roofs, args.zooms)  # (group, split, block, {(z, x, y): [roof index, ...]})

    if args.redo:  # delete the chips and stats of every block with a roof from these datasets
        redo = [u for u in units if roofs.loc[[i for idx in u[3].values() for i in idx], "dataset"].isin(args.redo).any()]
        for group, split, block, owned in tqdm(redo, desc="deleting blocks to redo"):
            for key in owned:
                (ts / group / split / "oam" / chip_name(*key)).unlink(missing_ok=True)
            for path in (part_path(ts, group, split, block), part_path(ts, group, split, block).with_suffix(".empty.json")):
                path.unlink(missing_ok=True)
        log.info("redo %s: deleted %d blocks", ",".join(args.redo), len(redo))
    on_disk = {gs: chips_on_disk(ts, *gs) for gs in {u[:2] for u in units}}

    def done(unit):
        group, split, block, owned = unit
        if not part_path(ts, group, split, block).exists():
            return False
        empty = read_empty(ts, group, split, block)  # None for blocks from runs before .empty.json existed
        return all(chip_name(*key) in on_disk[(group, split)] or (empty is not None and key in empty)
                   for key in owned)

    todo = [u for u in units if not done(u)]
    repair = sum(part_path(ts, *u[:3]).exists() for u in todo)
    log.info("%d blocks, %d left to export (%d of them had chips missing from disk)", len(units), len(todo), repair)
    merc, touched = {}, {}

    def run(unit):
        group, split, block, owned = unit
        oam = store._dir("training_set", group, split, "oam")
        rows, empty = [], []
        for (z, x, y), idx in owned.items():
            refs = list(dict.fromkeys(r for i in idx for r in Imagery.refs(roofs.loc[i])))
            path = oam / chip_name(z, x, y)
            if path.exists():  # written by an earlier, interrupted run
                valid = read_valid(path)
            else:
                rgb, valid = imagery.tile(refs, x, y, z)
                if valid.any():
                    write_chip(path, rgb, valid, x, y, z)
                else:
                    empty.append([z, x, y])
            for i in idx:
                if i not in merc:
                    merc[i] = to_mercator(roofs.geometry.loc[i])
                if (i, z) not in touched:  # subpixel roofs use all_touched on every tile, as the crop cache does
                    touched[(i, z)] = subpixel(merc[i], z)
                m = roof_mask(merc[i], x * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, z, touched[(i, z)])
                if m.any():
                    rows.append((roofs.at[i, "roof_id"], z, int(m.sum()), int((m & valid).sum())))
        write_block_stats(part_path(ts, group, split, block), rows, empty)
        return len(owned)

    errors = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(run, u): u for u in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="blocks"):
            try:
                fut.result()
            except Exception as err:  # keep going; the block is retried on the next run
                errors += 1
                log.warning("block %s/%s/%s failed: %s", *futures[fut][:3], err)
    log.info("export done, %d blocks failed (re-run to retry)", errors)


def chip_name(z, x, y):
    return f"OAM-{x}-{y}-{z}.tif"


def chips_on_disk(ts, group, split):
    oam = ts / group / split / "oam"
    return set(os.listdir(oam)) if oam.exists() else set()


def read_empty(ts, group, split, block):
    """Tiles of a block that had no imagery, as a set of (z, x, y); None if the block has no record."""
    path = part_path(ts, group, split, block).with_suffix(".empty.json")
    return {tuple(k) for k in json.loads(path.read_text())} if path.exists() else None


def missing_chips(roofs, ts, zooms):
    """Per roof, the number of its tiles whose chip is neither on disk nor recorded as having no imagery."""
    missing = pd.Series(0, index=roofs.index)
    for (group, split), part in roofs.groupby(["group", "split"]):
        on_disk = chips_on_disk(ts, group, split)
        empty = set()
        for path in (ts / "parts" / group / split).glob("*.empty.json"):
            empty |= {tuple(k) for k in json.loads(path.read_text())}
        for i, row in part.iterrows():
            missing[i] = sum(chip_name(z, x, y) not in on_disk and (z, x, y) not in empty
                             for z in zooms for x, y in json.loads(row[f"tiles_z{z}"]))
    return missing


# ---------------------------------------------------------------- finish
def finish(args, store, ts):
    import geopandas as gpd

    roofs = gpd.read_parquet(ts / "roofs_final.parquet")
    parts = glob.glob(str(ts / "parts" / "*" / "*" / "*.parquet"))
    if not parts:
        raise SystemExit("no exported blocks: run --stage export first")
    unfinished = blocks_without_stats(ts, export_units(roofs, args.zooms))
    if unfinished:
        hit = pd.DataFrame(unfinished, columns=["group", "split", "block"]).groupby(["group", "split"]).size()
        raise SystemExit(f"{len(unfinished):,} blocks have no stats file (export failed or was cut short before "
                         f"committing them):\n{hit.to_string()}\nRe-run --stage export: it re-renders those blocks.")
    missing = missing_chips(roofs, ts, args.zooms)
    if missing.any():
        hit = roofs[missing > 0].groupby(["group", "split"]).size()
        raise SystemExit(f"{int(missing.sum()):,} chips are missing from disk, needed by {int((missing > 0).sum()):,} "
                         f"roofs:\n{hit.to_string()}\nRe-run --stage export: it re-renders blocks with missing chips.")
    px = pd.concat([pd.read_parquet(p) for p in parts]).groupby(["roof_id", "zoom"])[["roof_px", "valid_px"]].sum()
    cover = (px["valid_px"] / px["roof_px"]).unstack("zoom")
    cover.columns = [f"cover_z{z}" for z in cover.columns]
    roofs = roofs.join(cover, on="roof_id")
    cols = [f"cover_z{z}" for z in args.zooms]
    for c in cols:
        if c not in roofs:
            roofs[c] = np.nan
    roofs["exported"] = roofs[cols].ge(args.min_cover).all(axis=1)

    keep = ["roof_id", "cls_final", "dataset", "site", "class_raw", "block", "clean", *cols, "geometry"]
    for (group, split), part in roofs[roofs["exported"]].groupby(["group", "split"]):
        out = store._dir("training_set", group, split, "osm") / "labels.geojson"
        labels = part[keep].rename(columns={"cls_final": "roof_material", "dataset": "source"})
        labels["clean"] = labels["clean"].astype("object").where(labels["clean"].notna(), None)
        labels.to_file(out, driver="GeoJSON")
    roofs.drop(columns=[c for c in roofs if c.startswith("tiles_z")]).to_parquet(ts / "roofs_exported.parquet")

    done = roofs[roofs["exported"]]
    counts = pd.crosstab([done["group"], done["split"]], done["cls_final"]).reindex(columns=FINAL_CLASSES, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    lost = roofs[~roofs["exported"]].groupby(["group", "split"]).size().rename("roofs without imagery")
    n_chips = len(glob.glob(str(ts / "*" / "*" / "oam" / "*.tif")))
    lines = ["# Training set", "", f"{len(done):,} roofs with imagery over at least {args.min_cover:.0%} of the roof "
             f"at every zoom; {n_chips:,} chips.", "", "## Roofs per group, split and class", "", counts.to_markdown(),
             "", "## Roofs dropped for missing imagery", "", lost.to_frame().to_markdown(), ""]
    (ts / "summary.md").write_text("\n".join(lines))
    contact_sheets(done, ts, args)
    print("\n".join(lines))


def contact_sheets(done, ts, args, per_class=24, cell=200):
    """One sheet per class: random exported roofs of base/train, cut from the written chips."""
    import rasterio
    from roofstudy.geo import crop_window
    from roofstudy.render import roof_mask, subpixel
    from roofstudy.review import draw_sheets

    z = max(args.zooms)
    sheets = ts / "contact_sheets"
    sheets.mkdir(exist_ok=True)
    for cls in FINAL_CLASSES:
        pick = done[(done["cls_final"] == cls) & (done["split"] == "train")]
        pick = pick.sample(min(per_class, len(pick)), random_state=args.seed)
        crops = []
        for _, row in pick.iterrows():
            geom = to_mercator(row.geometry)
            px0, py0, size = crop_window(geom, row["lat"], z, args.min_side, args.scale)
            rgb = np.zeros((size, size, 3), np.uint8)
            for x, y in json.loads(row[f"tiles_z{z}"]):  # tiles of the context window, a superset
                gx, gy = x * TILE_SIZE - px0, y * TILE_SIZE - py0
                sx0, sy0, sx1, sy1 = max(gx, 0), max(gy, 0), min(gx + TILE_SIZE, size), min(gy + TILE_SIZE, size)
                path = ts / row["group"] / row["split"] / "oam" / chip_name(z, x, y)
                # skip a context tile outside the crop window, or a tile with no imagery (finish has checked
                # the rest are on disk)
                if sx0 >= sx1 or sy0 >= sy1 or not path.exists():
                    continue
                with rasterio.open(path) as src:
                    tile = src.read().transpose(1, 2, 0)
                rgb[sy0:sy1, sx0:sx1] = tile[sy0 - gy:sy1 - gy, sx0 - gx:sx1 - gx]
            crops.append((row["roof_id"], rgb, roof_mask(geom, px0, py0, size, z, subpixel(geom, z))))
        if crops:
            d = sheets / cls
            d.mkdir(exist_ok=True)
            draw_sheets(crops, d, cell=cell, cols=6, rows=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="study root on Drive (holds index/ and results/)")
    ap.add_argument("--cache", default="/content/cache", help="local cache for imagery downloads")
    ap.add_argument("--stage", choices=["plan", "export", "finish"], required=True)
    ap.add_argument("--zooms", default="19,20")
    ap.add_argument("--metal-cap", type=int, default=3000, help="max metal roofs per source and group")
    ap.add_argument("--test-share", type=float, default=0.15)
    ap.add_argument("--val-share", type=float, default=0.10)
    ap.add_argument("--min-side", type=float, default=24.0, help="crop window: minimum side in metres")
    ap.add_argument("--scale", type=float, default=1.6, help="crop window: times the roof's longest side")
    ap.add_argument("--min-cover", type=float, default=0.9, help="share of the roof that must have imagery")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--redo", default="", help="export: comma-separated datasets whose blocks are deleted and re-rendered")
    args = ap.parse_args()
    args.zooms = [int(z) for z in args.zooms.split(",")]
    args.redo = [d for d in args.redo.split(",") if d]
    setup_logging()

    store = Store(args.out)
    ts = store._dir("training_set")
    {"plan": plan, "export": export, "finish": finish}[args.stage](args, store, ts)


if __name__ == "__main__":
    main()
