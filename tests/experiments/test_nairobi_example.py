import json

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely")

from experiments import nairobi_example  # noqa: E402
from experiments.fair_area import chip_name  # noqa: E402

WEST_X, SOUTH_Y = nairobi_example.NORTH_EAST  # the corner tile of the smaller area
SIDE = 360 / 2**19  # the width of a tile, in degrees
COLUMNS = ("tile_id", "osm_type", "osm_id", "class", "geometry")


def tile(x, y):
    def corner(tx, ty):
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - ty / 2**18))))
        return tx * SIDE - 180, float(lat)

    return shapely.box(*corner(x, y + 1), *corner(x + 1, y))


def part(x, y, left, top, right, bottom):
    """A rectangle inside a tile, in shares of its width and height from the top left."""
    west, south, east, north = tile(x, y).bounds
    w, h = east - west, north - south
    return shapely.box(west + left * w, north - bottom * h, west + right * w, north - top * h)


def tile_id(x, y):
    return chip_name(x, y).removesuffix(".tif")


def hot_frames(rows, tiles):
    """HOT's two tables for one project: `rows` are (x, y, osm_id, raw class, geometry)."""
    labels = [(tile_id(x, y), "ways_poly", osm_id, raw, geom) for x, y, osm_id, raw, geom in rows]
    boxes = {"tile_id": [tile_id(*t) for t in tiles], "geometry": [tile(*t) for t in tiles]}
    return gpd.GeoDataFrame(labels, columns=COLUMNS, crs=4326), gpd.GeoDataFrame(boxes, crs=4326)


@pytest.fixture
def hot():
    """Three tiles in a row, the first one west of the smaller area."""
    a, b, c = ((WEST_X - 1 + i, SOUTH_Y) for i in range(3))
    rows = [
        (*a, 1, "metal", part(*a, 0.2, 0.2, 0.4, 0.4)),
        (*b, 2, "metal_sheet", part(*b, 0.8, 0.4, 1, 0.6)),  # one building, cut in two
        (*c, 2, "metal_sheet", part(*c, 0, 0.4, 0.1, 0.6)),
        (*b, 3, "roof_tiles", part(*b, 0.2, 0.2, 0.4, 0.4)),
        (*c, 4, "concrete", part(*c, 0.3, 0.3, 0.5, 0.5)),
        (*c, 5, "concrete", part(*c, 0.9, 0.3, 1, 0.5)),  # cut by the edge of the area
        (*c, 6, "plastic", part(*c, 0.6, 0.6, 0.7, 0.7)),  # sheeting
        (*c, 7, "metal_sheet;concrete", part(*c, 0.6, 0.8, 0.7, 0.9)),
    ]
    return hot_frames(rows, [a, b, c])


def by_id(features):
    return {f["properties"]["osm_id"]: f for f in features}


def test_pieces_become_one_building_and_raw_tags_become_classes(hot):
    features, _ = nairobi_example.build(*hot, "all")
    got = by_id(features)
    assert {i: f["properties"]["class"] for i, f in got.items()} == {
        1: "metal",
        2: "metal",
        3: "tiles",
        4: "concrete",
    }
    joined = shapely.geometry.shape(got[2]["geometry"])
    assert joined.geom_type == "Polygon" and joined.is_valid
    assert joined.bounds[2] - joined.bounds[0] == pytest.approx(0.3 * SIDE, abs=2e-7)


def test_buildings_cut_by_the_edge_of_the_imagery_and_rare_classes_are_left_out(hot):
    features, _ = nairobi_example.build(*hot, "all")
    assert not {5, 6, 7} & by_id(features).keys()


def test_the_smaller_area_keeps_the_roofs_centred_on_its_tiles(hot):
    features, area = nairobi_example.build(*hot, "north-east")
    assert by_id(features).keys() == {2, 3, 4}
    assert area.bounds[0] == pytest.approx(tile(WEST_X, SOUTH_Y).bounds[0])


def test_coordinates_have_seven_decimals(hot):
    features, _ = nairobi_example.build(*hot, "all")
    for f in features:
        for ring in f["geometry"]["coordinates"]:
            assert all(round(v, 7) == v for point in ring for v in point)


def test_main_writes_the_labels_and_refreshes_the_numbers_of_the_item(hot, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(nairobi_example, "read_hot", lambda folder: hot)
    item = tmp_path / "finetune-example.json"
    item.write_text(
        json.dumps(
            {
                "geometry": None,
                "bbox": [],
                "properties": {
                    "title": "kept",
                    "dataset:labels": 332,
                    "label:classes": [{"name": "class", "classes": ["sheeting"]}],
                    "label:overviews": [],
                },
            }
        )
    )
    nairobi_example.main(["--hot", "unused", "--item", str(item)])

    features = json.loads(item.with_suffix(".geojson").read_text())["features"]
    assert [f["properties"]["osm_id"] for f in features] == [1, 2, 3, 4]
    got = json.loads(item.read_text())
    assert got["properties"]["title"] == "kept"
    assert got["properties"]["dataset:labels"] == 4
    assert got["properties"]["label:classes"] == [
        {"name": "class", "classes": ["concrete", "metal", "tiles"]}
    ]
    counts = got["properties"]["label:overviews"][0]["counts"]
    assert counts == [
        {"name": "metal", "count": 2},
        {"name": "concrete", "count": 1},
        {"name": "tiles", "count": 1},
    ]
    area = shapely.geometry.shape(got["geometry"])
    assert got["bbox"] == pytest.approx(area.bounds)
    assert "4 buildings" in capsys.readouterr().out
