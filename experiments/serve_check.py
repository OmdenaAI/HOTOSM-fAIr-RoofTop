"""Does the serving code with the real weights give the answers the evaluation gave?

    python -m experiments.serve_check --onnx <runs>/base-v2/best.onnx \\
        --split-dir /content/training_set/hot/test \\
        --roofs <runs>/base-v2/eval/best-hot-test-roofs.csv --out <drive>/small_area/serve_check.json

Runs `fair_rooftop.serve.predict_session` on the chips and footprints of one training-set split, at z19 and at
z20, and compares each roof's class and confidence with the per-roof CSV of `experiments.run eval`. Then times
it as fAIr does: the 25 chips of `sample/` nearest its centre, on 2 threads. Runs on the CPU.
"""

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

from fair_rooftop.params import CLASSES, CONFIDENCE_THRESHOLD, UNKNOWN, ZOOMS
from fair_rooftop.serve import predict_session
from fair_rooftop.window import ORIGIN, TILE_SIZE, bounds, resolution, to_mercator

SAMPLE = Path(__file__).parents[1] / "sample"
THREADS = 2

log = logging.getLogger(__name__)


def link_chips(oam: Path, zoom: int, out: Path) -> Path:
    """A folder with links to the chips of one zoom, as a fAIr request holds them."""
    out.mkdir(parents=True, exist_ok=True)
    for chip in Path(oam).glob(f"OAM-*-{zoom}.tif"):
        link = out / chip.name
        if not link.exists():
            link.symlink_to(chip.resolve())
    return out


def labelled_buildings(split_dir: Path) -> dict:
    """The split's footprints without their labels; `osm_id` carries the roof id through serving."""
    labels = json.loads((Path(split_dir) / "osm" / "labels.geojson").read_text())
    features = [
        {
            "type": "Feature",
            "properties": {"osm_id": f["properties"]["roof_id"]},
            "geometry": f["geometry"],
        }
        for f in labels["features"]
    ]
    return {"type": "FeatureCollection", "features": features}


def check_split(session: Any, split_dir: Path, roofs_csv: Path, work: Path) -> dict:
    """For each zoom: how many roofs serving answered, how many got the evaluation's class, and the largest
    confidence gap."""
    with open(roofs_csv, newline="") as f:
        expected = {r["roof_id"]: r for r in csv.DictReader(f)}
    buildings = labelled_buildings(split_dir)
    out = {}
    for z in ZOOMS:
        chips = link_chips(Path(split_dir) / "oam", z, Path(work) / f"z{z}")
        features = predict_session(session, chips, buildings, threshold=0.0)["features"]
        known = [f["properties"] for f in features if f["properties"]["roof_material"] != UNKNOWN]
        got = {p["osm_id"]: p for p in known}
        both = [i for i in expected if i in got]
        different = [i for i in both if got[i]["roof_material"] != CLASSES.index(expected[i][f"pred_z{z}"])]
        gaps = [abs(got[i]["confidence"] - float(expected[i][f"conf_z{z}"])) for i in both]
        right = sum(got[i]["roof_material"] == CLASSES.index(expected[i]["true"]) for i in both)
        out[str(z)] = {
            "roofs": len(expected),
            "served": len(both),
            "same_class": len(both) - len(different),
            "different": different,
            "max_confidence_gap": max(gaps, default=None),
            "accuracy": right / len(both) if both else None,
            "kept_at_threshold": sum(got[i]["confidence"] >= CONFIDENCE_THRESHOLD for i in both),
        }
    return out


def unpack_sample(image: Path, zoom: int, out: Path, nearest: int) -> Path:
    """Cut the sample's COG back into OAM-<x>-<y>-<z>.tif chips: the `nearest` ones to its centre."""
    import rasterio

    out.mkdir(parents=True, exist_ok=True)
    side = TILE_SIZE * resolution(zoom)
    with rasterio.open(image) as src:
        x0, y0 = round((src.bounds.left + ORIGIN) / side), round((ORIGIN - src.bounds.top) / side)
        cols, rows = src.width // TILE_SIZE, src.height // TILE_SIZE
        tiles = [(i, j) for i in range(cols) for j in range(rows)]
        tiles.sort(key=lambda t: ((t[0] - (cols - 1) / 2) ** 2 + (t[1] - (rows - 1) / 2) ** 2, t))
        for i, j in tiles[:nearest]:
            win = rasterio.windows.Window(i * TILE_SIZE, j * TILE_SIZE, TILE_SIZE, TILE_SIZE)
            profile = {
                "driver": "GTiff",
                "width": TILE_SIZE,
                "height": TILE_SIZE,
                "count": src.count,
                "dtype": "uint8",
                "crs": src.crs,
                "transform": src.window_transform(win),
            }
            with rasterio.open(out / f"OAM-{x0 + i}-{y0 + j}-{zoom}.tif", "w", **profile) as dst:
                dst.write(src.read(window=win))
    return out


def _on_chips(geometry: dict, zoom: int, tiles: set[tuple[int, int]]) -> bool:
    x0, y0, x1, y1 = bounds(to_mercator(geometry))
    side = TILE_SIZE * resolution(zoom)
    return (int(((x0 + x1) / 2 + ORIGIN) / side), int((ORIGIN - (y0 + y1) / 2) / side)) in tiles


def time_sample(session: Any, work: Path) -> dict:
    """Seconds `predict_session` takes on the 25 central chips of the sample and the buildings on them."""
    import geopandas as gpd

    chips = unpack_sample(SAMPLE / "image.tif", 19, Path(work) / "sample", nearest=25)
    tiles = {tuple(int(v) for v in p.stem.split("-")[1:3]) for p in chips.glob("*.tif")}
    labels = gpd.read_parquet(SAMPLE / "labels.parquet")
    features = [
        {"type": "Feature", "properties": {"osm_id": i}, "geometry": g.__geo_interface__}
        for i, g in zip(labels["osm_id"], labels.geometry, strict=True)
        if _on_chips(g.__geo_interface__, 19, tiles)
    ]
    start = time.perf_counter()
    out = predict_session(session, chips, {"type": "FeatureCollection", "features": features})
    seconds = time.perf_counter() - start
    true = dict(zip(labels["osm_id"], map(CLASSES.index, labels["roof_material"]), strict=True))
    right = sum(f["properties"]["roof_material"] == true[f["properties"]["osm_id"]] for f in out["features"])
    return {
        "chips": len(tiles),
        "buildings": len(features),
        "answered": sum(f["properties"]["roof_material"] != UNKNOWN for f in out["features"]),
        "right": right,
        "threads": THREADS,
        "seconds": round(seconds, 1),
    }


def main(argv=None):
    import onnxruntime as ort

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--roofs", type=Path, required=True, help="per-roof CSV of the same split")
    ap.add_argument("--work", type=Path, default=Path("/content/serve_check"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    result = {
        "onnx": str(args.onnx),
        "check": check_split(session, args.split_dir, args.roofs, args.work),
        "sample": time_sample(session, args.work),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
