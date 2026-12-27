"""Web-Mercator helpers. Crops are cut on the same global pixel grid that fAIr's XYZ tiles use."""
import math

from pyproj import Transformer
from shapely.ops import transform as shp_transform

EARTH_RADIUS = 6378137.0
ORIGIN = math.pi * EARTH_RADIUS  # half the width of the Web-Mercator square, in metres
TILE_SIZE = 256

_TO_MERC = Transformer.from_crs(4326, 3857, always_xy=True)


def resolution(zoom):
    """Web-Mercator metres per pixel at a zoom level (true ground size is this times cos(lat))."""
    return 2 * ORIGIN / (TILE_SIZE * 2 ** zoom)


def to_mercator(geom):
    return shp_transform(_TO_MERC.transform, geom)


def tile_of(lon, lat, zoom):
    x, y = _TO_MERC.transform(lon, lat)
    n = 2 ** zoom
    tx = int((x + ORIGIN) / (2 * ORIGIN) * n)
    ty = int((ORIGIN - y) / (2 * ORIGIN) * n)
    return tx, ty


def block_id(lon, lat, zoom=16):
    """Neighbourhood id: the XYZ tile at `zoom` (z16 is about 600 m at the equator)."""
    tx, ty = tile_of(lon, lat, zoom)
    return f"{zoom}/{tx}/{ty}"


def crop_window(geom_merc, lat, zoom, min_side_m, scale):
    """Square pixel window centred on a roof, snapped to the global pixel grid of `zoom`.

    Returns (px0, py0, size) in global pixel coordinates. The side is the larger of
    `min_side_m` ground metres and `scale` times the roof's longest bounding-box side.
    """
    stretch = 1.0 / math.cos(math.radians(lat))  # ground metres -> Mercator metres
    minx, miny, maxx, maxy = geom_merc.bounds
    side_merc = max(min_side_m * stretch, scale * max(maxx - minx, maxy - miny))
    res = resolution(zoom)
    size = int(math.ceil(side_merc / res))
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    px0 = int(math.floor((cx + ORIGIN) / res - size / 2))
    py0 = int(math.floor((ORIGIN - cy) / res - size / 2))
    return px0, py0, size


def window_transform(px0, py0, zoom):
    from rasterio.transform import Affine

    res = resolution(zoom)
    return Affine(res, 0, -ORIGIN + px0 * res, 0, -res, ORIGIN - py0 * res)


def ground_area_m2(geom_merc, lat):
    """Approximate true area of a Mercator geometry near latitude `lat`."""
    return geom_merc.area * math.cos(math.radians(lat)) ** 2
