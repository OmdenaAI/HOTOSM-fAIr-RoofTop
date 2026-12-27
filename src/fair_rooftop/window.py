"""Crop windows on the global Web-Mercator pixel grid, the same grid fAIr's XYZ tiles use.

This is the only crop implementation: training (through the crop cache) and serving both call it.
Geometries are GeoJSON-like dicts (Polygon or MultiPolygon); no shapely.
"""

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import MaskFlags
from rasterio.features import rasterize
from rasterio.transform import Affine

from fair_rooftop.params import MAX_SIDE_M, MIN_SIDE_M, SCALE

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


def is_footprint(geom: Any) -> bool:
    """Whether a geometry is a polygon with coordinates; serving and fine-tuning skip the rest."""
    return (
        isinstance(geom, dict)
        and geom.get("type") in ("Polygon", "MultiPolygon")
        and bool(geom.get("coordinates"))
    )


def read_footprint(geom: Any, number: int) -> dict | None:
    """The polygon of building `number` of a file (from 1) in EPSG:3857, None if it is not a polygon.

    Serving and fine-tuning both read a mapper's file here, so both skip and refuse the same geometries.
    """
    if not is_footprint(geom):
        return None
    try:
        return to_mercator(geom)
    except ValueError as error:
        raise ValueError(f"building {number}: {error}") from None


def _polygons(geom: dict) -> list:
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    raise ValueError(f"expected a Polygon or MultiPolygon, got {geom['type']}")


def to_mercator(geom: dict) -> dict:
    """GeoJSON Polygon or MultiPolygon from EPSG:4326 to EPSG:3857.

    Serving and fine-tuning both pass here, so this is where a file in metres and coordinates that cannot be
    read are refused.
    """
    polygons = _polygons(geom)
    try:
        points = [(lon, lat) for p in polygons for r in p for lon, lat, *_ in r]
        # `not` around the ranges, so that nan is outside too
        outside = [(lon, lat) for lon, lat in points if not (-180 <= lon <= 180 and -90 <= lat <= 90)]
    except (TypeError, ValueError):
        points = []
    if not points:
        raise ValueError(
            f"cannot read the coordinates of this {geom['type']}: expected rings of [longitude, latitude] "
            f"pairs of numbers, got {str(geom['coordinates'])[:80]}"
        )
    if outside:
        lon, lat = outside[0]
        raise ValueError(
            "expected footprints in EPSG:4326, longitude first, then latitude, in degrees, "
            f"got ({lon}, {lat}): check the coordinate system and the order in the file"
        )

    def ring(coords):
        xs, ys = _TO_MERC.transform([c[0] for c in coords], [c[1] for c in coords])
        return [[float(x), float(y)] for x, y in zip(xs, ys, strict=True)]

    polys = [[ring(r) for r in p] for p in polygons]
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


def too_large(bounds_merc: tuple[float, float, float, float], lat: float) -> bool:
    """Whether the longest side of a footprint's bounding box is over MAX_SIDE_M ground metres.

    Ask before `mosaic`: the crop's pixels grow with the square of the side, and one outline of a whole area
    can fill the memory. A footprint across the 180th meridian counts as nearly as wide as the Earth.
    """
    minx, miny, maxx, maxy = bounds_merc
    return max(maxx - minx, maxy - miny) * math.cos(math.radians(lat)) > MAX_SIDE_M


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


_CHIP_NAME = re.compile(r"OAM-(\d+)-(\d+)-(\d+)\.tif$")


def chip_tile(name: str) -> tuple[int, int, int] | None:
    """(z, x, y) of a chip's file name, or None if it is not named OAM-{x}-{y}-{z}.tif."""
    m = _CHIP_NAME.match(name)
    if m is None:
        return None
    x, y, z = (int(v) for v in m.groups())
    return z, x, y


def chip_index(folder: Path) -> dict[tuple[int, int, int], Path]:
    """{(z, x, y): path} for the OAM-{x}-{y}-{z}.tif chips in a folder."""
    index = {}
    for path in Path(folder).iterdir():
        tile = chip_tile(path.name)
        if tile:
            index[tile] = path
    return index


def chips_zoom(chips: dict, folder: Path, allowed: tuple[int, ...]) -> int:
    """The zoom of a folder's chips (`chip_index`), which must all be of one zoom, one of `allowed`."""
    zooms = sorted({z for z, _, _ in chips})
    if not zooms:
        raise ValueError(f"no OAM-<x>-<y>-<z>.tif chips in {folder}")
    if len(zooms) > 1:
        raise ValueError(f"expected chips of one zoom in {folder}, got zooms {zooms}")
    if zooms[0] not in allowed:
        raise ValueError(f"zoom {zooms[0]} is not supported; use chips of one of the zooms {allowed}")
    return zooms[0]


def check_rgb8(src: rasterio.DatasetReader, path) -> None:
    """Enforce the imagery contract: at least 3 bands, bands 1-3 uint8 (8-bit RGB).

    Checked from metadata before any read, so 16-bit or float imagery is refused instead of being
    silently narrowed to uint8 (uint16 300 would wrap to 44). There is no rescaling policy: convert
    such imagery to 8-bit RGB first. Raises ValueError naming the file, its band count and dtypes.
    """
    if src.count < 3 or any(dtype != "uint8" for dtype in src.dtypes[:3]):
        raise ValueError(
            f"{path}: expected 8-bit RGB (>= 3 bands, bands 1-3 uint8), "
            f"got {src.count} band{'s' if src.count != 1 else ''} with dtypes {list(src.dtypes)}"
        )


def _read_chip(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """RGB (256, 256, 3) uint8 and valid (256, 256) bool for one chip.

    The chip must be 8-bit RGB (see check_rgb8); anything else raises ValueError.
    """
    with rasterio.open(path) as src:
        check_rgb8(src, path)
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
        if all(MaskFlags.all_valid in flags for flags in src.mask_flag_enums):
            valid = rgb.any(-1)  # no mask in the file: pure black is missing imagery
        else:
            valid = src.dataset_mask() > 0
    return rgb, valid


def mosaic(win: Window, chips: Mapping[tuple[int, int, int], Path]) -> tuple[np.ndarray, np.ndarray]:
    """Paste the chips under a window. Pixels outside every chip are invalid and black.

    Every chip must be 8-bit RGB; a chip of another dtype or with fewer than 3 bands raises ValueError.
    """
    rgb = np.zeros((win.size, win.size, 3), np.uint8)
    valid = np.zeros((win.size, win.size), bool)
    for x, y in window_tiles(win):
        path = chips.get((win.zoom, x, y))
        if path is None:
            continue
        chip_rgb, chip_valid = _read_chip(path)
        gx0, gy0 = max(win.px0, x * TILE_SIZE), max(win.py0, y * TILE_SIZE)
        gx1 = min(win.px0 + win.size, (x + 1) * TILE_SIZE)
        gy1 = min(win.py0 + win.size, (y + 1) * TILE_SIZE)
        dst = (slice(gy0 - win.py0, gy1 - win.py0), slice(gx0 - win.px0, gx1 - win.px0))
        src = (
            slice(gy0 - y * TILE_SIZE, gy1 - y * TILE_SIZE),
            slice(gx0 - x * TILE_SIZE, gx1 - x * TILE_SIZE),
        )
        rgb[dst] = chip_rgb[src]
        valid[dst] = chip_valid[src]
    rgb[~valid] = 0
    return rgb, valid


def window_transform(win: Window) -> Affine:
    res = resolution(win.zoom)
    return Affine(res, 0, -ORIGIN + win.px0 * res, 0, -res, ORIGIN - win.py0 * res)


def roof_mask(geom_merc: dict, win: Window) -> np.ndarray:
    """The roof drawn on the window grid. A roof smaller than one pixel is drawn with all_touched."""

    def draw(all_touched):
        return rasterize(
            [(geom_merc, 1)],
            out_shape=(win.size, win.size),
            transform=window_transform(win),
            fill=0,
            dtype="uint8",
            all_touched=all_touched,
        ).astype(bool)

    mask = draw(False)
    return mask if mask.any() else draw(True)


def roof_cover(mask: np.ndarray, valid: np.ndarray) -> float:
    """Share of the roof's pixels that have imagery."""
    roof = int(mask.sum())
    return float((mask & valid).sum()) / roof if roof else 0.0
