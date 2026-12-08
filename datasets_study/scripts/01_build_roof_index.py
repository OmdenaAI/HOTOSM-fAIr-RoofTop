"""Step 1: download the labels of every source and build one roof index.

Output: <out>/index/roofs.parquet (one row per labelled roof) and index/class_counts.csv.

    python scripts/01_build_roof_index.py --out /content/drive/MyDrive/fAIr-RoofTop/datasets-study
"""
import argparse
import logging

import geopandas as gpd
import pandas as pd

from roofstudy.geo import block_id, ground_area_m2, to_mercator
from roofstudy.sources import LOADERS
from roofstudy.store import Store, setup_logging

log = logging.getLogger("build_index")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output root (Drive folder on Colab)")
    ap.add_argument("--label-cache", help="where label files are cached (default: <out>/label_cache)")
    ap.add_argument("--sources", default="hot,open_cities,nacala,kakuma")
    ap.add_argument("--cities", default="dar,acc,kam,mon,ptn", help="Open Cities city codes")
    ap.add_argument("--block-zoom", type=int, default=16, help="XYZ zoom that defines a neighbourhood block")
    args = ap.parse_args()
    setup_logging()

    store = Store(args.out)
    cache = args.label_cache or str(store.root / "label_cache")
    frames = []
    for name in args.sources.split(","):
        log.info("loading %s", name)
        if name == "open_cities":
            gdf = LOADERS[name](cache, set(args.cities.split(",")))
        else:
            gdf = LOADERS[name](cache)
        log.info("%s: %d labelled roofs", name, len(gdf))
        frames.append(gdf)
    roofs = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)
    roofs = roofs.drop_duplicates("roof_id")

    cent = roofs.geometry.representative_point()
    roofs["lon"], roofs["lat"] = cent.x, cent.y
    roofs["block"] = [block_id(x, y, args.block_zoom) for x, y in zip(roofs["lon"], roofs["lat"])]
    roofs["area_m2"] = [ground_area_m2(to_mercator(g), lat) for g, lat in zip(roofs.geometry, roofs["lat"])]
    roofs.to_parquet(store.roofs)

    counts = pd.crosstab(roofs["dataset"], roofs["cls"], margins=True)
    counts.to_csv(store.roofs.parent / "class_counts.csv")
    log.info("wrote %s\n%s", store.roofs, counts.to_string())


if __name__ == "__main__":
    main()
