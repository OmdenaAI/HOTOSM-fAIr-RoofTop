import numpy as np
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
