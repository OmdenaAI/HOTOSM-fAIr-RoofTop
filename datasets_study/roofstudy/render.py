"""Render roof crops the way fAIr sees imagery: Web-Mercator XYZ pixels at a given zoom.

- TMS sources (HOT, Kakuma: OpenAerialMap) are fetched as served, tile by tile, then stitched.
- Raster sources (Open Cities COGs, Nacala GeoTIFFs) are warped onto the same pixel grid with
  nearest-neighbour resampling from the nearest overview, then JPEG q85 round-tripped, which is
  close to what HOT's TiTiler serves.
"""
import hashlib
import io
import json
import math
import threading
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from rasterio import features as rio_features
from requests.adapters import HTTPAdapter, Retry

from .geo import ORIGIN, TILE_SIZE, crop_window, resolution, to_mercator, window_transform

JPEG_QUALITY = 85
_local = threading.local()


def _session():
    if not hasattr(_local, "session"):
        s = requests.Session()
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
                                                          status_forcelist=(429, 500, 502, 503, 504))))
        _local.session = s
    return _local.session


class TileFetcher:
    """XYZ tile download with an on-disk cache. A missing tile (404) is cached as empty."""

    def __init__(self, cache_dir):
        self.cache = Path(cache_dir)

    def get(self, template, z, x, y):
        url = template.format(z=z, x=x, y=y)
        path = self.cache / hashlib.sha1(url.encode()).hexdigest()[:2] / hashlib.sha1(url.encode()).hexdigest()
        if path.exists():
            data = path.read_bytes()
        else:
            r = _session().get(url, timeout=60)
            if r.status_code in (204, 404):
                data = b""
            else:
                r.raise_for_status()
                data = r.content
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not data:
            return None
        img = Image.open(io.BytesIO(data))
        if img.size != (TILE_SIZE, TILE_SIZE):
            img = img.resize((TILE_SIZE, TILE_SIZE), Image.BILINEAR)
        return np.asarray(img.convert("RGBA"))


def render_tms(template, px0, py0, size, zoom, fetcher):
    """Return (rgb uint8 HxWx3, valid bool HxW) for a window in global pixel coordinates."""
    rgba = np.zeros((size, size, 4), np.uint8)
    tx0, ty0 = px0 // TILE_SIZE, py0 // TILE_SIZE
    tx1, ty1 = (px0 + size - 1) // TILE_SIZE, (py0 + size - 1) // TILE_SIZE
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            tile = fetcher.get(template, zoom, tx, ty)
            if tile is None:
                continue
            gx0, gy0 = tx * TILE_SIZE, ty * TILE_SIZE
            sx0, sy0 = max(px0, gx0), max(py0, gy0)
            sx1, sy1 = min(px0 + size, gx0 + TILE_SIZE), min(py0 + size, gy0 + TILE_SIZE)
            rgba[sy0 - py0:sy1 - py0, sx0 - px0:sx1 - px0] = tile[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
    rgb = rgba[..., :3]
    # JPEG tiles carry no alpha: treat pure black (TiTiler's nodata fill) as missing too.
    valid = (rgba[..., 3] > 0) & (rgb.max(axis=2) > 0)
    return rgb, valid


def render_raster(path, px0, py0, size, zoom):
    """Return (rgb uint8 HxWx3, valid bool HxW) for a window of a GeoTIFF.

    The raster must be 8-bit RGB: at least 3 bands, bands 1-3 uint8. Anything else raises ValueError
    before any read, rather than being silently narrowed to uint8 (uint16 300 would wrap to 44).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    transform = window_transform(px0, py0, zoom)
    with rasterio.open(path) as src:
        if src.count < 3 or any(dtype != "uint8" for dtype in src.dtypes[:3]):
            raise ValueError(f"{path}: expected 8-bit RGB (>= 3 bands, bands 1-3 uint8), "
                             f"got {src.count} band{'s' if src.count != 1 else ''} with dtypes {list(src.dtypes)}")
        with WarpedVRT(src, crs="EPSG:3857", transform=transform, width=size, height=size,
                       resampling=Resampling.nearest) as vrt:
            bands = vrt.read(indexes=[1, 2, 3])
            valid = vrt.dataset_mask() > 0
            if src.count >= 4:
                valid &= vrt.read(4) > 0
    # Rasters with no nodata or mask (Nacala) report every pixel valid, even outside the image, where
    # the warp fills 0: treat pure black as missing, as render_tms does.
    valid &= bands.max(axis=0) > 0
    rgb = np.ascontiguousarray(bands.transpose(1, 2, 0))  # uint8: checked above
    rgb[~valid] = 0
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=JPEG_QUALITY)
    rgb = np.asarray(Image.open(buf).convert("RGB"))
    return rgb, valid


def roof_mask(geom_merc, px0, py0, size, zoom, all_touched=False):
    """The roof drawn on a window: pixel-centre inclusion, or every touched pixel with `all_touched`."""
    transform = window_transform(px0, py0, zoom)
    return rio_features.rasterize([(geom_merc, 1)], out_shape=(size, size), transform=transform,
                                  fill=0, all_touched=all_touched, dtype=np.uint8).astype(bool)


def subpixel(geom_merc, zoom):
    """True if no pixel centre of the `zoom` grid falls inside the roof: such a roof is drawn with all_touched.

    Decided on the whole roof (its bounding pixel window), never per tile, so a normal roof's centre-less
    sliver on a neighbouring tile stays empty. Mirrors fair_rooftop.window.roof_mask, which falls back to
    all_touched when centre inclusion leaves its crop window (which holds the whole roof) empty.
    """
    res = resolution(zoom)
    minx, miny, maxx, maxy = geom_merc.bounds
    px0, py0 = math.floor((minx + ORIGIN) / res), math.floor((ORIGIN - maxy) / res)
    px1, py1 = math.ceil((maxx + ORIGIN) / res), math.ceil((ORIGIN - miny) / res)
    shape = (max(py1 - py0, 1), max(px1 - px0, 1))
    return not rio_features.rasterize([(geom_merc, 1)], out_shape=shape, transform=window_transform(px0, py0, zoom),
                                      fill=0, all_touched=False, dtype=np.uint8).any()


def render_roof(row, zoom, fetcher, nacala, min_side=24.0, scale=1.6, max_px=768, min_valid=0.9):
    """Render one roof row of the index. Tries each image reference until one covers the roof.

    Returns ((rgb, roof_mask_with_imagery, valid_fraction, size, (px0, py0, valid)), None) or (None, reason).
    """
    geom = to_mercator(row.geometry)
    px0, py0, size = crop_window(geom, row.lat, zoom, min_side, scale)
    if size > max_px:
        return None, "too large"
    roof = roof_mask(geom, px0, py0, size, zoom)
    if roof.sum() == 0:
        return None, "empty mask"
    if row.img_kind == "tms":
        refs = json.loads(row.img_ref)
    elif row.dataset == "nacala":
        refs = [nacala.path(row.img_ref)]
    else:
        refs = [row.img_ref]
    best = None
    for ref in refs:
        if row.img_kind == "tms":
            rgb, valid = render_tms(ref, px0, py0, size, zoom, fetcher)
        else:
            rgb, valid = render_raster(ref, px0, py0, size, zoom)
        frac = float((roof & valid).sum() / roof.sum())
        if best is None or frac > best[2]:
            best = (rgb, roof & valid, frac, valid)
        if frac >= min_valid:
            break
    rgb, mask, frac, valid = best
    if frac < min_valid:
        return None, f"imagery covers {frac:.0%} of roof"
    return (rgb, mask, frac, size, (px0, py0, valid)), None


class NacalaFiles:
    """Extract only the Nacala GeoTIFFs we need from the remote zip archives (they are deflated)."""

    def __init__(self, cache_dir):
        self.cache = Path(cache_dir)
        self._lock = threading.Lock()

    def path(self, ref):
        spec = json.loads(ref)
        dest = self.cache / spec["member"].replace("/", "__")
        with self._lock:
            if not dest.exists():
                from remotezip import RemoteZip

                dest.parent.mkdir(parents=True, exist_ok=True)
                with RemoteZip(spec["zip"]) as z, open(dest.with_suffix(".part"), "wb") as out:
                    with z.open(spec["member"]) as member:
                        while chunk := member.read(1 << 22):
                            out.write(chunk)
                dest.with_suffix(".part").rename(dest)
        return str(dest)


def encode_png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


def decode_png(data):
    return np.asarray(Image.open(io.BytesIO(data)))
