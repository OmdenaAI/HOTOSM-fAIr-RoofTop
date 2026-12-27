import math

import pytest

from fair_rooftop.dataset import CONTEXT
from fair_rooftop.params import MAX_SIDE_M
from fair_rooftop.window import (
    Window,
    bbox_center_lat,
    bounds,
    crop_window,
    read_footprint,
    resolution,
    tile_box,
    to_mercator,
    too_large,
    window_tiles,
)


def square(lon, lat, side_m):
    d_lat = side_m / 111320.0 / 2
    d_lon = side_m / (111320.0 * math.cos(math.radians(lat))) / 2
    return [
        [lon - d_lon, lat - d_lat],
        [lon + d_lon, lat - d_lat],
        [lon + d_lon, lat + d_lat],
        [lon - d_lon, lat + d_lat],
        [lon - d_lon, lat - d_lat],
    ]


def poly(lon, lat, side_m):
    return {"type": "Polygon", "coordinates": [square(lon, lat, side_m)]}


MULTI = {
    "type": "MultiPolygon",
    "coordinates": [[square(40.6851, -14.5432, 8)], [square(40.6856, -14.5432, 8)]],
}

# (geometry, lat, zoom, (px0, py0, size), tiles), from datasets_study roofstudy.geo.crop_window and the tiles
# of that crop window (min_side 24 m, scale 1.6) on 2026-12-10
GOLDEN = {
    "small_nairobi_z20": (
        poly(36.8012, -1.2834, 6),
        -1.2834,
        20,
        (161658611, 135174699, 161),
        [(631478, 528026), (631479, 528026)],
    ),
    "small_nairobi_z19": (
        poly(36.8012, -1.2834, 6),
        -1.2834,
        19,
        (80829305, 67587349, 81),
        [(315739, 264013)],
    ),
    "big_accra_z20": (
        poly(-0.2051, 5.6037, 40),
        5.6037,
        20,
        (134064578, 130032413, 431),
        [(x, y) for y in (507939, 507940) for x in (523689, 523690, 523691)],
    ),
    "big_accra_z19": (
        poly(-0.2051, 5.6037, 40),
        5.6037,
        19,
        (67032289, 65016206, 216),
        [(261844, 253969), (261845, 253969), (261844, 253970), (261845, 253970)],
    ),
    "mid_nacala_z20": (
        poly(40.6851, -14.5432, 15),
        -14.5432,
        20,
        (164554653, 145180196, 167),
        [(642791, 567110), (642792, 567110)],
    ),
    "multi_nacala_z19": (
        MULTI,
        -14.5432,
        19,
        (82277290, 72589968, 343),
        [(x, y) for y in (283554, 283555) for x in (321395, 321396, 321397)],
    ),
}


@pytest.mark.parametrize("name", list(GOLDEN))
def test_crop_window_matches_roofstudy(name):
    geom, lat, zoom, expected, tiles = GOLDEN[name]
    win = crop_window(bounds(to_mercator(geom)), lat, zoom)
    assert win == Window(*expected, zoom)
    assert window_tiles(win) == tiles


def test_min_side_floor():
    win = crop_window(bounds(to_mercator(poly(10.0, 0.0, 6))), 0.0, 20)
    assert win.size == math.ceil(24.0 / resolution(20))


def test_multipolygon_bounds():
    minx, miny, maxx, maxy = bounds(to_mercator(MULTI))
    one = bounds(to_mercator({"type": "Polygon", "coordinates": MULTI["coordinates"][0]}))
    two = bounds(to_mercator({"type": "Polygon", "coordinates": MULTI["coordinates"][1]}))
    assert (minx, maxx) == (one[0], two[2])
    assert maxx - minx > 50


@pytest.mark.parametrize(
    "bad", [(257000.0, 9858000.0), (14.5, 120.9), (36.8, 90.1), (-180.1, 0), (math.nan, 0), (0, math.inf)]
)
def test_coordinates_that_are_not_degrees_raise(bad):
    ring = [[36.8, -1.28], list(bad), [36.9, -1.28], [36.8, -1.28]]
    for geom in (
        {"type": "Polygon", "coordinates": [ring]},
        {"type": "MultiPolygon", "coordinates": [*MULTI["coordinates"], [ring]]},
    ):
        with pytest.raises(
            ValueError, match=rf"longitude first, then latitude, in degrees, got \({bad[0]}, {bad[1]}\)"
        ):
            to_mercator(geom)


def test_the_ends_of_the_degree_ranges_are_legal():
    corners = [[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]
    assert all(map(math.isfinite, bounds(to_mercator({"type": "Polygon", "coordinates": [corners]}))))


def _too_large(geom):
    return too_large(bounds(to_mercator(geom)), bbox_center_lat(geom))


@pytest.mark.parametrize("lat", [0.0, 60.0])
def test_the_size_limit_is_in_ground_metres(lat):
    assert not _too_large(poly(30.0, lat, MAX_SIDE_M - 1))
    assert _too_large(poly(30.0, lat, MAX_SIDE_M + 1))


def test_the_longest_side_counts():
    (west, south), _, (east, north) = square(30.0, 60.0, MAX_SIDE_M + 1)[:3]
    d_lon, d_lat = (east - west) / 50, (north - south) / 50
    for e, n in ((east, south + d_lat), (west + d_lon, north)):  # a strip to the east, one to the north
        ring = [[west, south], [e, south], [e, n], [west, n], [west, south]]
        assert _too_large({"type": "Polygon", "coordinates": [ring]})


def test_a_footprint_across_the_180th_meridian_is_too_large():
    ring = [[179.9, -17.0], [-179.9, -17.0], [-179.9, -16.9999], [179.9, -16.9999], [179.9, -17.0]]
    assert _too_large({"type": "Polygon", "coordinates": [ring]})


@pytest.mark.parametrize(
    "geom",
    [
        None,
        "POINT (36.8 -1.28)",
        [36.8, -1.28],
        {},
        {"coordinates": [square(36.8, -1.28, 8)]},
        {"type": None, "coordinates": [square(36.8, -1.28, 8)]},
        {"type": "Point", "coordinates": [36.8, -1.28]},
        {"type": "GeometryCollection", "geometries": [poly(36.8, -1.28, 8)]},
        {"type": "Polygon", "coordinates": []},
        {"type": "Polygon"},
    ],
)
def test_what_is_not_a_polygon_is_no_footprint(geom):
    assert read_footprint(geom, 1) is None


RING = square(36.8, -1.28, 8)
UNREADABLE = {
    "empty ring": ("Polygon", [[]]),
    "empty parts": ("MultiPolygon", [[], [[]]]),
    "a ring too few": ("Polygon", RING),
    "a ring too many": ("Polygon", [[RING]]),
    "a polygon named multi": ("MultiPolygon", [RING]),
    "one number": ("Polygon", 36.8),
    "one number, multi": ("MultiPolygon", 36.8),
    "text": ("Polygon", "36.8 -1.28"),
    "numbers as text": ("Polygon", [[[str(lon), str(lat)] for lon, lat in RING]]),
    "no latitude": ("Polygon", [[[lon] for lon, _ in RING]]),
    "null position": ("Polygon", [[*RING, None]]),
    "null number": ("Polygon", [[*RING, [36.8, None]]]),
}


@pytest.mark.parametrize("case", list(UNREADABLE))
def test_coordinates_that_cannot_be_read_name_the_building(case):
    kind, coordinates = UNREADABLE[case]
    with pytest.raises(ValueError) as error:
        read_footprint({"type": kind, "coordinates": coordinates}, 7)
    assert str(error.value) == (
        f"building 7: cannot read the coordinates of this {kind}: expected rings of "
        f"[longitude, latitude] pairs of numbers, got {str(coordinates)[:80]}"
    )


def test_an_empty_ring_beside_a_good_one_is_read():
    whole = read_footprint({"type": "Polygon", "coordinates": [RING]}, 1)
    holed = read_footprint({"type": "Polygon", "coordinates": [RING, []]}, 1)
    assert bounds(holed) == bounds(whole)


def test_bbox_center_lat():
    assert bbox_center_lat(MULTI) == pytest.approx(-14.5432, abs=1e-9)


def test_tile_box_contains_window():
    _, lat, zoom, expected, _ = GOLDEN["big_accra_z20"]
    win = Window(*expected, zoom)
    px0, py0, px1, py1 = tile_box(win)
    assert px0 <= win.px0 and py0 <= win.py0
    assert px1 >= win.px0 + win.size and py1 >= win.py0 + win.size
    assert px0 % 256 == py0 % 256 == px1 % 256 == py1 % 256 == 0


def test_context_matches_the_exported_tiles():
    # datasets_study roofstudy.trainset.CONTEXT = 1.25 sizes the window whose tiles step 9 exports and the
    # split footprint; the crop cache reads a window CONTEXT times the crop window. A larger CONTEXT here
    # would read tiles that were never exported (mosaic fills them black): change both and re-export.
    assert CONTEXT == 1.25
