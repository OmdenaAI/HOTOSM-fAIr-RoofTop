"""Build the crop cache for training from the step-9 training set.

    python -m experiments.extract_crops --training-set /content/training_set --cache /content/cache/crops \\
        --groups base,hot --splits train,val,test --workers 8

For every roof of <training-set>/<group>/<split>/osm/labels.geojson and every zoom, it mosaics the
chips of the roof's context window (fair_rooftop.dataset.CONTEXT times the crop window), draws the roof
mask, and writes them to <cache>/<group>/<split>/. Roofs whose crop window has imagery over less than
MIN_COVER of the roof at either zoom are skipped. The CLI skips a split that already has summary.json.
"""

import argparse
import json
import logging
import math
from multiprocessing import Pool
from pathlib import Path

from fair_rooftop.dataset import CacheWriter, roof_items
from fair_rooftop.params import CLASSES, MIN_COVER
from fair_rooftop.window import chip_index

log = logging.getLogger(__name__)

_CHIPS: dict = {}


def _init(chips):
    global _CHIPS
    _CHIPS = chips


def _plain(value):
    """JSON-safe property value: numpy scalars to Python, NaN to None."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _work(geom):
    return roof_items(geom, _CHIPS)


def build_cache(
    training_set: Path, cache_root: Path, group: str, split: str, workers: int = 1, max_skipped: float = 0.01
) -> dict:
    """Write the cache of one group/split; returns and saves {"written": n, "skipped_cover": k}.

    Step 9 exported only roofs with cover >= MIN_COVER, so a skipped roof means chips are missing (for
    example a half-copied training set). More than `max_skipped` of the roofs skipped raises, and no
    summary.json is written, so the split is rebuilt next time."""
    import geopandas as gpd

    src = Path(training_set) / group / split
    out = Path(cache_root) / group / split
    labels = gpd.read_file(src / "osm" / "labels.geojson")
    chips = chip_index(src / "oam")
    geoms = [g.__geo_interface__ for g in labels.geometry]
    props = labels.drop(columns="geometry").to_dict("records")

    writer = CacheWriter(out)
    written = skipped = 0
    if workers > 1:
        with Pool(workers, initializer=_init, initargs=(chips,)) as pool:
            results = pool.imap(_work, geoms, chunksize=16)
            written, skipped = _write(writer, props, results)
    else:
        _init(chips)
        written, skipped = _write(writer, props, map(_work, geoms))
    writer.close()
    summary = {"written": written, "skipped_cover": skipped}
    if skipped > max_skipped * len(props):
        raise ValueError(
            f"{group}/{split}: {skipped} of {len(props)} roofs lack imagery: missing chips in {src / 'oam'}? "
            "Re-copy the training set and run again."
        )
    if skipped:
        log.warning("%s/%s: %d roofs skipped for low cover (missing chips?)", group, split, skipped)
    (out / "summary.json").write_text(json.dumps(summary))
    log.info("%s/%s: %s", group, split, summary)
    return summary


def _write(writer, props, results):
    written = skipped = 0
    for prop, (items, cover) in zip(props, results, strict=True):
        if cover < MIN_COVER:
            skipped += 1
            continue
        roof = {k: _plain(v) for k, v in prop.items()}
        writer.add(roof, CLASSES.index(roof["roof_material"]), items)
        written += 1
    return written, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--training-set", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--groups", default="base,hot")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for group in args.groups.split(","):
        for split in args.splits.split(","):
            if not (args.training_set / group / split / "osm" / "labels.geojson").exists():
                continue
            if (args.cache / group / split / "summary.json").exists():
                log.info("%s/%s: cache exists, skipped", group, split)
                continue
            build_cache(args.training_set, args.cache, group, split, args.workers)


if __name__ == "__main__":
    main()
