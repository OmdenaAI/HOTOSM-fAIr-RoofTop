"""A tiny training set in the step-9 layout (datasets_study/scripts/09_build_training_set.py).

<root>/<group>/<split>/oam/OAM-{x}-{y}-{z}.tif: 256 px RGB, EPSG:3857, JPEG-in-GeoTIFF with an internal mask.
<root>/<group>/<split>/osm/labels.geojson: one feature per roof with the step-9 properties.
"""

import json
import math
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.transform import Affine

from fair_rooftop.params import ZOOMS
from fair_rooftop.window import (
    ORIGIN,
    TILE_SIZE,
    bbox_center_lat,
    bounds,
    crop_window,
    resolution,
    to_mercator,
    window_tiles,
)

_TO_LONLAT = Transformer.from_crs(3857, 4326, always_xy=True)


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


def tile_corner_lonlat(near_lon, near_lat, zoom=20):
    """Lon/lat of the z`zoom` tile corner nearest to a point."""
    x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(near_lon, near_lat)
    res = resolution(zoom)
    px = round((x + ORIGIN) / res / TILE_SIZE) * TILE_SIZE
    py = round((ORIGIN - y) / res / TILE_SIZE) * TILE_SIZE
    return _TO_LONLAT.transform(px * res - ORIGIN, ORIGIN - py * res)


def _roof(i, material, geometry):
    return {
        "roof_id": f"toy-{i}",
        "roof_material": material,
        "source": "toy",
        "site": "toy",
        "class_raw": material,
        "block": f"toy-block-{i % 3}",
        "clean": None,
        "cover_z19": 1.0,
        "cover_z20": 1.0,
        "geometry": geometry,
    }


CORNER = tile_corner_lonlat(36.8020, -1.2800)
TOY_ROOFS = [
    _roof(0, "metal", {"type": "Polygon", "coordinates": [square(36.8000, -1.2800, 8)]}),
    _roof(1, "metal", {"type": "Polygon", "coordinates": [square(36.8010, -1.2800, 20)]}),
    # straddles four z20 tiles
    _roof(2, "concrete", {"type": "Polygon", "coordinates": [square(*CORNER, 12)]}),
    # courtyard: a 30 m square with a 10 m hole
    _roof(
        3,
        "concrete",
        {
            "type": "Polygon",
            "coordinates": [square(36.8030, -1.2800, 30), square(36.8030, -1.2800, 10)[::-1]],
        },
    ),
    _roof(4, "tiles", {"type": "Polygon", "coordinates": [square(36.8000, -1.2810, 15)]}),
    _roof(
        5,
        "tiles",
        {
            "type": "MultiPolygon",
            "coordinates": [[square(36.8010, -1.2810, 8)], [square(36.80115, -1.2810, 8)]],
        },
    ),
    _roof(6, "thatch", {"type": "Polygon", "coordinates": [square(36.8020, -1.2810, 6)]}),
    _roof(7, "thatch", {"type": "Polygon", "coordinates": [square(36.8030, -1.2810, 40)]}),
]


def roof_windows(roof):
    """{zoom: Window} for a toy roof, as the model code computes them."""
    geom = roof["geometry"]
    merc = bounds(to_mercator(geom))
    lat = bbox_center_lat(geom)
    return {z: crop_window(merc, lat, z) for z in ZOOMS}


def chip_pixels(z, x, y):
    rng = np.random.default_rng([z, x, y])
    base = rng.integers(30, 225, size=3)
    noise = rng.integers(-25, 26, size=(TILE_SIZE, TILE_SIZE, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def write_chip(path: Path, rgb: np.ndarray, x: int, y: int, z: int) -> None:
    """Same profile as write_chip in datasets_study/scripts/09_build_training_set.py."""
    res = resolution(z)
    transform = Affine(res, 0, -ORIGIN + x * TILE_SIZE * res, 0, -res, ORIGIN - y * TILE_SIZE * res)
    profile = dict(
        driver="GTiff",
        width=TILE_SIZE,
        height=TILE_SIZE,
        count=3,
        dtype="uint8",
        crs="EPSG:3857",
        transform=transform,
        compress="JPEG",
        photometric="YCBCR",
        jpeg_quality=90,
        tiled=True,
        blockxsize=TILE_SIZE,
        blockysize=TILE_SIZE,
    )
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(rgb.transpose(2, 0, 1))
            dst.write_mask(np.full((TILE_SIZE, TILE_SIZE), 255, np.uint8))
        path.write_bytes(mem.read())


def write_training_set(root: Path, group: str, split: str, roofs=TOY_ROOFS, drop_chips=frozenset()) -> Path:
    """Write the toy set under root/group/split and return that directory."""
    out = Path(root) / group / split
    (out / "oam").mkdir(parents=True, exist_ok=True)
    (out / "osm").mkdir(parents=True, exist_ok=True)
    tiles = set()
    for roof in roofs:
        for z, win in roof_windows(roof).items():
            tiles.update((z, x, y) for x, y in window_tiles(win))
    for z, x, y in sorted(tiles - set(drop_chips)):
        write_chip(out / "oam" / f"OAM-{x}-{y}-{z}.tif", chip_pixels(z, x, y), x, y, z)
    features = [
        {
            "type": "Feature",
            "properties": {k: v for k, v in roof.items() if k != "geometry"},
            "geometry": roof["geometry"],
        }
        for roof in roofs
    ]
    (out / "osm" / "labels.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features})
    )
    return out
