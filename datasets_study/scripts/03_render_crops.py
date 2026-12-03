"""Step 3: render every sampled roof as fAIr would see it, at each zoom.

A crop is a square on the zoom's global XYZ pixel grid, centred on the roof, at least
--min-side metres wide. Saved with the roof mask (roof pixels that have imagery).
Roofs whose imagery covers less than --min-valid of the roof are dropped.

Output: <out>/crops/z<zoom>/part-NNNN.parquet (roof_id, rgb_png, mask_png, valid_frac, size).
Re-running skips roofs already rendered, so a Colab disconnect only loses the current part.
"""
import argparse
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm.auto import tqdm

from roofstudy.geo import crop_window, to_mercator
from roofstudy.render import NacalaFiles, TileFetcher, encode_png, render_raster, render_tms, roof_mask
from roofstudy.store import Store, setup_logging

log = logging.getLogger("render")

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "TRUE",
    "GDAL_CACHEMAX": "512",
}


def render_one(row, zoom, args, fetcher, nacala):
    geom = to_mercator(row.geometry)
    px0, py0, size = crop_window(geom, row.lat, zoom, args.min_side, args.scale)
    if size > args.max_px:
        return None, "too large"
    roof = roof_mask(geom, px0, py0, size, zoom)
    if roof.sum() == 0:
        return None, "empty mask"
    best = None
    if row.img_kind == "tms":
        refs = json.loads(row.img_ref)
    elif row.dataset == "nacala":
        refs = [nacala.path(row.img_ref)]
    else:
        refs = [row.img_ref]
    for ref in refs:
        if row.img_kind == "tms":
            rgb, valid = render_tms(ref, px0, py0, size, zoom, fetcher)
        else:
            rgb, valid = render_raster(ref, px0, py0, size, zoom)
        frac = float((roof & valid).sum() / roof.sum())
        if best is None or frac > best[2]:
            best = (rgb, roof & valid, frac)
        if frac >= args.min_valid:
            break
    rgb, mask, frac = best
    if frac < args.min_valid:
        return None, f"imagery covers {frac:.0%} of roof"
    return {"roof_id": row.roof_id, "rgb_png": encode_png(rgb), "mask_png": encode_png(mask.astype("uint8") * 255),
            "valid_frac": frac, "size": size}, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/content/cache", help="fast local cache for tiles and Nacala GeoTIFFs")
    ap.add_argument("--zooms", default="19,20")
    ap.add_argument("--min-side", type=float, default=24.0, help="minimum crop side in ground metres")
    ap.add_argument("--scale", type=float, default=1.6, help="crop side as a multiple of the roof's longest side")
    ap.add_argument("--max-px", type=int, default=768, help="skip roofs whose crop would be larger")
    ap.add_argument("--min-valid", type=float, default=0.9)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--part-size", type=int, default=500)
    ap.add_argument("--limit", type=int, help="render only the first N sampled roofs (smoke test)")
    args = ap.parse_args()
    setup_logging()
    os.environ.update({k: v for k, v in GDAL_ENV.items() if k not in os.environ})

    store = Store(args.out)
    sample = store.read_sample().sort_values(["img_ref", "roof_id"])
    if args.limit:
        sample = sample.groupby(["dataset", "cls"]).head(max(1, args.limit // 40)).head(args.limit)
    fetcher = TileFetcher(os.path.join(args.cache, "tiles"))
    nacala = NacalaFiles(os.path.join(args.cache, "nacala"))

    refs = sorted(sample.loc[sample["dataset"] == "nacala", "img_ref"].unique())
    for ref in tqdm(refs, desc="Nacala GeoTIFFs"):  # one at a time: these are large downloads
        nacala.path(ref)

    for zoom in map(int, args.zooms.split(",")):
        out_dir = store.crops_dir(zoom)
        done = set()
        parts = sorted(out_dir.glob("part-*.parquet"))
        for p in parts:
            done.update(pd.read_parquet(p, columns=["roof_id"])["roof_id"])
        todo = sample[~sample["roof_id"].isin(done)]
        log.info("z%d: %d done, %d to render", zoom, len(done), len(todo))
        part_no, failures = len(parts), []
        rows = list(todo.itertuples(index=False))
        with ThreadPoolExecutor(args.workers) as pool:
            for start in range(0, len(rows), args.part_size):
                chunk = rows[start:start + args.part_size]
                results = list(tqdm(pool.map(lambda r: _safe(render_one, r, zoom, args, fetcher, nacala), chunk),
                                    total=len(chunk), desc=f"z{zoom} part {part_no}"))
                ok = [res for res, _ in results if res]
                failures += [(r.roof_id, r.dataset, r.cls, err) for r, (res, err) in zip(chunk, results) if err]
                if ok:
                    pd.DataFrame(ok).to_parquet(out_dir / f"part-{part_no:04d}.parquet")
                    part_no += 1
        if failures:
            fail = pd.DataFrame(failures, columns=["roof_id", "dataset", "cls", "reason"])
            fail.to_csv(out_dir / "failures.csv", mode="a", header=not (out_dir / "failures.csv").exists(),
                        index=False)
            log.info("z%d: %d roofs dropped\n%s", zoom, len(fail),
                     fail.groupby(["dataset", "cls"]).size().to_string())


def _safe(fn, row, *a):
    try:
        return fn(row, *a)
    except Exception as err:  # one bad roof or tile must not stop a long Colab run
        return None, f"error: {type(err).__name__}: {err}"[:300]


if __name__ == "__main__":
    main()
