"""The fine-tune example of the fAIr package: HOT's labelled roofs in Nairobi, as whole buildings.

    python -m experiments.nairobi_example --hot <fAIr-guru-td-roof-type> --item <finetune-example.json>

`--hot` is a local copy of hotosm/fAIr-guru-td-roof-type. Writes the labels beside the item, as
finetune-example.geojson, and refreshes the item's area, classes and counts; its texts are yours to change.

HOT cuts its labels at the tile edges, so the pieces of a building are joined again. Left out are:
- buildings that touch the edge of HOT's tiles, whose outline may be cut there for good;
- roofs of other classes than CLASSES: too few in Nairobi to score;
- tags that name two materials, which class_map.csv ignores.
"""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

from experiments.fair_area import ZOOM
from fair_rooftop.evaluate import merc_block
from fair_rooftop.window import bounds, chip_tile, to_mercator

PROJECT = "project-50793"  # Dandora and its surroundings, Nairobi
CLASS_MAP = Path(__file__).parents[1] / "datasets_study" / "roofstudy" / "class_map.csv"
CLASSES = ("concrete", "metal", "tiles")
AREAS = ("all", "north-east")
NORTH_EAST = (315864, 263959)  # the smaller area: tiles from this x eastward and up to this y, going south
DECIMALS = 7  # of a degree: about 1 cm
TOUCHES = 1e-7  # degrees


def read_hot(folder: Path):
    """(labels, tiles) of the project, as HOT publishes them."""
    import geopandas as gpd

    return tuple(
        gpd.read_parquet(folder / "stac" / PROJECT / f"{name}.parquet") for name in ("labels", "tiles")
    )


def read_class_map() -> dict[str, str]:
    with CLASS_MAP.open() as f:
        return {row["raw_value"].strip().lower(): row["final_class"] for row in csv.DictReader(f)}


def rounded(geometry) -> dict:
    """GeoJSON of a geometry, with DECIMALS."""

    def walk(part):
        return [walk(p) for p in part] if isinstance(part, list | tuple) else round(part, DECIMALS)

    geo = geometry.__geo_interface__
    return {"type": geo["type"], "coordinates": walk(geo["coordinates"])}


def in_area(tile: tuple[int, int], area: str) -> bool:
    return area == "all" or (tile[0] >= NORTH_EAST[0] and tile[1] <= NORTH_EAST[1])


def build(labels, tiles, area: str) -> tuple[list[dict], object]:
    """(the buildings as GeoJSON features in the order of their OSM ids, the ground of their tiles)."""
    import shapely

    class_map = read_class_map()
    edge = shapely.union_all(tiles.geometry.to_numpy()).boundary
    features = []
    for (osm_id, _), pieces in labels.groupby(["osm_id", "osm_type"]):
        cls = class_map.get(pieces["class"].iloc[0].strip().lower())
        building = shapely.union_all(pieces.geometry.to_numpy())
        if cls not in CLASSES or building.distance(edge) < TOUCHES:
            continue
        geometry = rounded(building)
        _, x, y = map(int, merc_block(bounds(to_mercator(geometry)), ZOOM).split("/"))
        if in_area((x, y), area):
            properties = {"class": cls, "osm_id": int(osm_id)}
            features.append({"type": "Feature", "properties": properties, "geometry": geometry})
    chosen = [in_area(chip_tile(f"{tile_id}.tif")[1:], area) for tile_id in tiles["tile_id"]]
    return features, shapely.union_all(tiles.geometry.to_numpy()[chosen])


def refresh(item: dict, features: list[dict], area) -> None:
    """Put the area, classes and counts of `features` in the STAC item."""
    counts = Counter(f["properties"]["class"] for f in features)
    by_count = sorted(counts, key=lambda name: (-counts[name], name))
    item["geometry"] = rounded(area)
    item["bbox"] = [round(v, DECIMALS) for v in area.bounds]
    item["properties"] |= {
        "dataset:labels": len(features),
        "label:classes": [{"name": "class", "classes": sorted(counts)}],
        "label:overviews": [
            {
                "property_key": "class",
                "counts": [{"name": name, "count": counts[name]} for name in by_count],
            }
        ],
    }


def write_json(path: Path, content: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2) + "\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hot", type=Path, required=True, help="local copy of hotosm/fAIr-guru-td-roof-type")
    ap.add_argument("--item", type=Path, required=True, help="the package's finetune-example.json")
    ap.add_argument("--area", choices=AREAS, default="all")
    args = ap.parse_args(argv)
    item = json.loads(args.item.read_text())
    features, area = build(*read_hot(args.hot), args.area)
    refresh(item, features, area)
    write_json(args.item.with_suffix(".geojson"), {"type": "FeatureCollection", "features": features})
    write_json(args.item, item)
    print(f"{len(features)} buildings: {item['properties']['label:overviews'][0]['counts']}")


if __name__ == "__main__":
    main()
