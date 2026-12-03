"""Step 2: pick a balanced study sample, favouring mixed neighbourhoods.

For every (dataset, class) with at least --min-count roofs, take up to --per-class roofs.
Roofs in blocks (about 600 m) that hold several classes are drawn first, so classes are
compared under the same camera, light and surroundings ("similar neighbourhoods").

Output: <out>/index/sample.parquet and index/sample_counts.csv.
"""
import argparse
import logging

import numpy as np
import pandas as pd

from roofstudy.store import Store, setup_logging

log = logging.getLogger("sample")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=300, help="max roofs per dataset and class")
    ap.add_argument("--min-count", type=int, default=25, help="skip a dataset-class with fewer roofs")
    ap.add_argument("--min-area", type=float, default=6.0, help="skip roofs smaller than this (m2)")
    ap.add_argument("--mixed-weight", type=float, default=3.0,
                    help="extra draw weight per additional class present in the roof's block")
    ap.add_argument("--exclude", default="other",
                    help="comma list of classes to leave out ('other' = unknown raw tag values, a mixed bag)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_logging()

    import geopandas as gpd

    store = Store(args.out)
    roofs = gpd.read_parquet(store.roofs)
    roofs = roofs[(roofs["area_m2"] >= args.min_area) & ~roofs["cls"].isin(args.exclude.split(","))]
    classes_in_block = roofs.groupby(["dataset", "block"])["cls"].nunique().rename("block_classes")
    roofs = roofs.join(classes_in_block, on=["dataset", "block"])

    rng = np.random.default_rng(args.seed)
    picked = []
    for (dataset, cls), group in roofs.groupby(["dataset", "cls"]):
        if len(group) < args.min_count:
            log.info("skip %s/%s: only %d roofs", dataset, cls, len(group))
            continue
        n = min(args.per_class, len(group))
        w = 1.0 + args.mixed_weight * (group["block_classes"].to_numpy() - 1)
        idx = rng.choice(len(group), size=n, replace=False, p=w / w.sum())
        picked.append(group.iloc[idx])
    sample = pd.concat(picked).reset_index(drop=True)
    sample = gpd.GeoDataFrame(sample, geometry="geometry", crs=4326)
    sample.to_parquet(store.sample)

    counts = pd.crosstab(sample["dataset"], sample["cls"], margins=True)
    counts.to_csv(store.sample.parent / "sample_counts.csv")
    mixed = (sample["block_classes"] > 1).mean()
    log.info("sample: %d roofs, %.0f%% in mixed-class blocks\n%s", len(sample), 100 * mixed, counts.to_string())


if __name__ == "__main__":
    main()
