import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from roofstudy.geo import TILE_SIZE
from roofstudy.render import render_raster


def test_raster_without_mask_is_invalid_outside_image_and_on_black(tmp_path):
    """Nacala GeoTIFFs: 3 bands, no nodata, black outside the drone footprint."""
    z, x, y = 20, 600_000, 500_000
    size = 2 * TILE_SIZE  # covers tiles x and x+1 at z20, in EPSG:3857
    res = 2 * np.pi * 6378137 / (TILE_SIZE * 2 ** z)
    left, top = -np.pi * 6378137 + x * TILE_SIZE * res, np.pi * 6378137 - y * TILE_SIZE * res
    data = np.full((3, TILE_SIZE, size), 120, np.uint8)
    data[:, :, :TILE_SIZE // 2] = 0  # black fill in the left half of tile x
    path = tmp_path / "img.tif"
    with rasterio.open(path, "w", driver="GTiff", width=size, height=TILE_SIZE, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=from_origin(left, top, res, res)) as dst:
        dst.write(data)

    _, valid = render_raster(str(path), x * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, z)
    assert abs(valid.mean() - 0.5) < 0.02  # black half is missing, image half is valid
    _, valid = render_raster(str(path), (x + 1) * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, z)
    assert valid.mean() > 0.98
    _, valid = render_raster(str(path), (x + 5) * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, z)
    assert not valid.any()  # outside the image


@pytest.mark.parametrize(
    "count, dtype, value, match",
    [(3, "uint16", 300, "uint16"), (3, "float32", 0.5, "float32"), (1, "uint8", 120, "1 band")],
)
def test_raster_refuses_non_8bit_rgb(tmp_path, count, dtype, value, match):
    """uint16 300 would wrap to 44 and floats truncate: the raster is refused, not silently cast."""
    z, x, y = 20, 600_000, 500_000
    res = 2 * np.pi * 6378137 / (TILE_SIZE * 2 ** z)
    left, top = -np.pi * 6378137 + x * TILE_SIZE * res, np.pi * 6378137 - y * TILE_SIZE * res
    path = tmp_path / "img.tif"
    with rasterio.open(path, "w", driver="GTiff", width=TILE_SIZE, height=TILE_SIZE, count=count, dtype=dtype,
                       crs="EPSG:3857", transform=from_origin(left, top, res, res)) as dst:
        dst.write(np.full((count, TILE_SIZE, TILE_SIZE), value, dtype))
    with pytest.raises(ValueError, match=match) as err:
        render_raster(str(path), x * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, z)
    assert "img.tif" in str(err.value)


def _merc_box(px0, py0, px1, py1, zoom):
    """A Mercator box from global pixel coordinates (fractions allowed) at `zoom`."""
    from shapely.geometry import box

    from roofstudy.geo import ORIGIN, resolution

    res = resolution(zoom)
    return box(-ORIGIN + px0 * res, ORIGIN - py1 * res, -ORIGIN + px1 * res, ORIGIN - py0 * res)


def _tile_pixels(geom, zoom, all_touched):
    """Roof pixels summed over the XYZ tiles around the roof, the way the step-9 export counts them."""
    from roofstudy.geo import ORIGIN, resolution
    from roofstudy.render import roof_mask

    res = resolution(zoom)
    minx, miny, maxx, maxy = geom.bounds
    tx0, tx1 = int((minx + ORIGIN) / res) // TILE_SIZE - 1, int((maxx + ORIGIN) / res) // TILE_SIZE + 1
    ty0, ty1 = int((ORIGIN - maxy) / res) // TILE_SIZE - 1, int((ORIGIN - miny) / res) // TILE_SIZE + 1
    return {(x, y): int(roof_mask(geom, x * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, zoom, all_touched).sum())
            for x in range(tx0, tx1 + 1) for y in range(ty0, ty1 + 1)}


def test_subpixel_roof_gets_pixels_at_both_zooms():
    """A 4.5 cm roof between pixel centres: centre inclusion draws nothing, so the export uses all_touched,
    as fair_rooftop.window.roof_mask does on the crop window."""
    from roofstudy.geo import crop_window
    from roofstudy.render import roof_mask, subpixel

    # 0.3 z20 pixels square, in the top-left corner of a z20 (and z19) pixel, away from its centre
    px, py = 600_000 * TILE_SIZE + 10, 500_000 * TILE_SIZE + 10
    geom = _merc_box(px + 0.05, py + 0.05, px + 0.35, py + 0.35, 20)
    for z in (19, 20):
        cx0, cy0, size = crop_window(geom, 0.0, z, 24.0, 1.6)
        assert not roof_mask(geom, cx0, cy0, size, z).any()  # centre inclusion misses it on the crop window too
        assert subpixel(geom, z)
        assert sum(_tile_pixels(geom, z, subpixel(geom, z)).values()) >= 1


def test_roof_sliver_on_neighbour_tile_gets_no_all_touched_pixels():
    """A normal roof spilling 0.3 px over a tile edge: the sliver holds no pixel centre, so the neighbour
    tile gets no roof pixels (the fallback is decided per roof, not per tile) and the per-tile counts
    add up to the roof drawn whole."""
    from roofstudy.render import roof_mask, subpixel

    z = 20
    edge = 600_001 * TILE_SIZE  # left edge of tile x = 600001
    py = 500_000 * TILE_SIZE + 100
    geom = _merc_box(edge - 12, py, edge + 0.3, py + 8, z)
    assert not subpixel(geom, z)
    counts = _tile_pixels(geom, z, subpixel(geom, z))
    assert counts[(600_001, 500_000)] == 0
    whole = roof_mask(geom, edge - 64, py - 64, 128, z)
    assert sum(counts.values()) == whole.sum() == 12 * 8
