"""Step 10: build the model's sample dataset (fAIr's toy dataset for CI) from HOT's guru roof-type set.

fAIr ships one sample per model: chips that fill a rectangle of web-mercator tiles at one zoom, the labels,
and a dataset STAC item; CI needs at least 25 chips and at most 5 MB once packed. The default block is
5 x 6 z19 tiles of Stellenbosch (HOT project 40695), which holds all five classes in HOT's data (metal,
concrete, tiles, sheeting, other; HOT has no thatch). HOT's labels are cut at tile edges, so the pieces
of each OSM building are merged back into one polygon. Buildings with an ignored tag are left out, since
every sample label must carry a class.

Writes --out/chips/OAM-{x}-{y}-{z}.tif, --out/labels/labels.geojson and --out/stac-item.json. With
--pack (needs the fAIr-models package), fair.sample.pack_sample turns them into image.tif (one COG) and
labels.parquet, the form that goes in models/<model>/sample/.

    python scripts/10_build_sample.py --hot ../data/fAIr-guru-td-roof-type --out sample [--pack]
"""
import argparse
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import shapely.geometry
from PIL import Image

from roofstudy.geo import TILE_SIZE, window_transform
from roofstudy.taxonomy import FINAL_CLASSES, final_class

SPLITS = ("train", "validation", "test")
LABEL_PROPERTY = "roof_material"


def tile_bounds(x, y, z):
    """(west, south, east, north) in degrees of an XYZ tile."""
    n = 2 ** z

    def lon(tx):
        return tx / n * 360 - 180

    def lat(ty):
        return float(np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ty / n)))))

    return lon(x), lat(y + 1), lon(x + 1), lat(y)


def write_chip(path, jpeg, x, y, z):
    import rasterio

    rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    if rgb.shape[:2] != (TILE_SIZE, TILE_SIZE):
        raise ValueError(f"tile {x},{y},{z} is {rgb.shape[:2]}, not {TILE_SIZE} px")
    with rasterio.open(path, "w", driver="GTiff", width=TILE_SIZE, height=TILE_SIZE, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=window_transform(x * TILE_SIZE, y * TILE_SIZE, z)) as dst:
        dst.write(rgb.transpose(2, 0, 1))


def build(args):
    hot, out = Path(args.hot), Path(args.out)
    keys = {(args.x0 + i, args.y0 + j) for i in range(args.cols) for j in range(args.rows)}
    tiles = pd.concat(pd.read_parquet(hot / "data" / f"{s}-00000-of-00001.parquet",
                                      columns=["image", "tile_x", "tile_y", "tile_z", "project_id", "imagery_url"])
                      for s in SPLITS)
    in_block = np.array([k in keys for k in zip(tiles["tile_x"], tiles["tile_y"])], dtype=bool)
    tiles = tiles[(tiles["project_id"] == args.project).to_numpy() & in_block]
    if len(tiles) != len(keys):
        raise SystemExit(f"the block has {len(keys)} tiles but HOT's data holds {len(tiles)} of them")
    z = int(tiles["tile_z"].iloc[0])

    chips = out / "chips"
    chips.mkdir(parents=True, exist_ok=True)
    for t in tiles.itertuples():
        write_chip(chips / f"OAM-{t.tile_x}-{t.tile_y}-{z}.tif", t.image["bytes"], t.tile_x, t.tile_y, z)

    labels = pd.read_parquet(hot / "stac" / f"project-{args.project}" / "labels.parquet")
    labels = labels[labels["tile_id"].isin({f"OAM-{x}-{y}-{z}" for x, y in keys})].copy()
    labels["geometry"] = shapely.from_wkb(labels["geometry"])
    labels[LABEL_PROPERTY] = labels["class"].map(final_class)
    features, ignored = [], 0
    for osm_id, parts in labels.groupby("osm_id"):
        cls = parts[LABEL_PROPERTY].iloc[0]
        if cls is None:
            ignored += 1
            continue
        geom = shapely.make_valid(shapely.union_all(parts["geometry"].to_numpy()))
        features.append({"type": "Feature", "geometry": shapely.geometry.mapping(geom),
                         "properties": {LABEL_PROPERTY: cls, "osm_id": int(osm_id),
                                        "tags": json.loads(parts["tags"].iloc[0])}})
    (out / "labels").mkdir(exist_ok=True)
    (out / "labels" / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    west, _, _, north = tile_bounds(args.x0, args.y0, z)
    _, south, east, _ = tile_bounds(args.x0 + args.cols - 1, args.y0 + args.rows - 1, z)
    counts = pd.Series([f["properties"][LABEL_PROPERTY] for f in features]).value_counts()
    now = datetime.now(timezone.utc).isoformat()
    imagery = tiles["imagery_url"].iloc[0]
    item = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": [
            "https://stac-extensions.github.io/label/v1.0.1/schema.json",
            "https://stac-extensions.github.io/file/v2.1.0/schema.json",
            "https://stac-extensions.github.io/version/v1.2.0/schema.json",
            "https://hotosm.github.io/fAIr-models/schemas/v1.0.0/dataset/schema.json",
        ],
        "id": args.id,
        "geometry": {"type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north],
                                                          [west, north], [west, south]]]},
        "bbox": [west, south, east, north],
        "properties": {
            "title": args.id,
            "description": f"Sample for the roof material classifier: {args.cols} x {args.rows} zoom-{z} tiles of "
                           "Stellenbosch, South Africa, from HOT's guru roof-type training data.",
            "label:type": "vector",
            "label:tasks": ["classification"],
            "label:classes": [{"name": LABEL_PROPERTY, "classes": FINAL_CLASSES}],
            "label:properties": [LABEL_PROPERTY],
            "label:description": "OSM building footprints; `roof_material` is the OSM roof:material tag mapped to "
                                 "six classes (datasets_study/roofstudy/class_map.csv). Counts: "
                                 + ", ".join(f"{c} {n}" for c, n in counts.items()) + ".",
            "keywords": ["building", "roof", "classification", "polygon"],
            "fair:user_id": "anonymous",
            "fair:chip_count": len(tiles),
            "fair:geometry_type": "polygon",
            "fair:source_imagery": imagery,
            "version": "1",
            "deprecated": False,
            "license": "ODbL-1.0",
            "providers": [{"name": "Humanitarian OpenStreetMap Team", "roles": ["producer", "licensor"],
                           "url": "https://www.hotosm.org"}],
            "created": now,
            "updated": now,
            "datetime": now.replace("+00:00", "Z"),
        },
        "links": [{"rel": "source", "href": imagery, "title": "Imagery for input image"},
                  {"rel": "license", "href": "https://opendatacommons.org/licenses/odbl/1-0/",
                   "title": "Labels: ODbL-1.0 (OpenStreetMap); imagery: CC-BY-4.0 (OpenAerialMap)"}],
        "assets": {
            "chips": {"href": "chips", "type": "image/tiff; application=geotiff", "title": "Chips", "roles": ["data"]},
            "labels": {"href": "labels/labels.geojson", "type": "application/geo+json", "title": "Training labels",
                       "roles": ["labels"]},
        },
    }
    (out / "stac-item.json").write_text(json.dumps(item, indent=2) + "\n")
    print(f"{len(tiles)} chips, {len(features)} buildings ({ignored} with an ignored tag left out): "
          + ", ".join(f"{c} {n}" for c, n in counts.items()))
    if args.pack:
        from fair.sample import pack_sample

        pack_sample(out / "stac-item.json")
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
        print(f"packed: {sorted(p.name for p in out.iterdir())}, {size / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hot", required=True, help="local copy of hotosm/fAIr-guru-td-roof-type")
    ap.add_argument("--out", required=True)
    ap.add_argument("--project", type=int, default=40695, help="HOT tasking-manager project (40695 = Stellenbosch)")
    ap.add_argument("--x0", type=int, default=289591)
    ap.add_argument("--y0", type=int, default=314703)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--id", default="roof-material-sample")
    ap.add_argument("--pack", action="store_true", help="pack with fair.sample.pack_sample (needs fAIr-models)")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
