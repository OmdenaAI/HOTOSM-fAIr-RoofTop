"""Crop windows on the global Web-Mercator pixel grid, the same grid fAIr's XYZ tiles use.

This is the only crop implementation: training (through the crop cache) and serving both call it.
Geometries are GeoJSON-like dicts (Polygon or MultiPolygon); no shapely.
"""

import math
from typing import NamedTuple

import numpy as np
from pyproj import Transformer

from fair_rooftop.params import MIN_SIDE_M, SCALE

TILE_SIZE = 256
ORIGIN = math.pi * 6378137.0  # half the width of the Web-Mercator square, in metres

_TO_MERC = Transformer.from_crs(4326, 3857, always_xy=True)


class Window(NamedTuple):
    """A square window in global pixel coordinates of one zoom level."""

    px0: int
    py0: int
    size: int
    zoom: int


def resolution(zoom: int) -> float:
    """Web-Mercator metres per pixel (true ground size is this times cos(lat))."""
    return 2 * ORIGIN / (TILE_SIZE * 2**zoom)


def _polygons(geom: dict) -> list:
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return list(geom["coordinates"])
    raise ValueError(f"expected a Polygon or MultiPolygon, got {geom['type']}")


def to_mercator(geom: dict) -> dict:
    """GeoJSON Polygon or MultiPolygon from EPSG:4326 to EPSG:3857."""

    def ring(coords):
        xs, ys = _TO_MERC.transform([c[0] for c in coords], [c[1] for c in coords])
        return [[float(x), float(y)] for x, y in zip(xs, ys, strict=True)]

    polys = [[ring(r) for r in p] for p in _polygons(geom)]
    if geom["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": polys[0]}
    return {"type": "MultiPolygon", "coordinates": polys}


def bounds(geom: dict) -> tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy) over every ring of every part."""
    pts = np.array([c[:2] for p in _polygons(geom) for r in p for c in r], dtype=np.float64)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def bbox_center_lat(geom4326: dict) -> float:
    """Latitude of the bounding-box centre of a lon/lat geometry."""
    _, miny, _, maxy = bounds(geom4326)
    return (miny + maxy) / 2


def crop_window(
    bounds_merc: tuple[float, float, float, float],
    lat: float,
    zoom: int,
    min_side_m: float = MIN_SIDE_M,
    scale: float = SCALE,
) -> Window:
    """Square window centred on a roof, snapped to the pixel grid of `zoom`.

    The side is the larger of `min_side_m` ground metres and `scale` times the roof's longest bounding-box
    side. Same arithmetic as datasets_study roofstudy.geo.crop_window, which cut the training chips.
    """
    stretch = 1.0 / math.cos(math.radians(lat))  # ground metres -> Mercator metres
    minx, miny, maxx, maxy = bounds_merc
    side_merc = max(min_side_m * stretch, scale * max(maxx - minx, maxy - miny))
    res = resolution(zoom)
    size = int(math.ceil(side_merc / res))
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    px0 = int(math.floor((cx + ORIGIN) / res - size / 2))
    py0 = int(math.floor((ORIGIN - cy) / res - size / 2))
    return Window(px0, py0, size, zoom)


def window_tiles(win: Window) -> list[tuple[int, int]]:
    """XYZ tiles (x, y) the window touches, row by row."""
    x0, y0 = win.px0 // TILE_SIZE, win.py0 // TILE_SIZE
    x1, y1 = (win.px0 + win.size - 1) // TILE_SIZE, (win.py0 + win.size - 1) // TILE_SIZE
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def tile_box(win: Window) -> tuple[int, int, int, int]:
    """Pixel box (px0, py0, px1, py1) of the union of the window's tiles."""
    x0, y0 = win.px0 // TILE_SIZE, win.py0 // TILE_SIZE
    x1, y1 = (win.px0 + win.size - 1) // TILE_SIZE, (win.py0 + win.size - 1) // TILE_SIZE
    return x0 * TILE_SIZE, y0 * TILE_SIZE, (x1 + 1) * TILE_SIZE, (y1 + 1) * TILE_SIZE
