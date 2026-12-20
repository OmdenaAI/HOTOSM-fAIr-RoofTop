import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from fair_rooftop.window import (
    ORIGIN,
    TILE_SIZE,
    Window,
    chip_index,
    mosaic,
    resolution,
    roof_cover,
    roof_mask,
    to_mercator,
    window_tiles,
)
from tests.toydata import TOY_ROOFS, roof_windows, square, write_training_set

CORNER_ROOF = TOY_ROOFS[2]
HOLE_ROOF = TOY_ROOFS[3]
MULTI_ROOF = TOY_ROOFS[5]


def read_chip(path):
    with rasterio.open(path) as src:
        return src.read().transpose(1, 2, 0)


def test_chip_index_parses_names(toy_set):
    index = chip_index(toy_set / "oam")
    z, x, y = next(iter(index))
    assert index[(z, x, y)].name == f"OAM-{x}-{y}-{z}.tif"
    assert {k[0] for k in index} == {19, 20}


def test_mosaic_matches_chip_pixels(toy_set):
    win = roof_windows(CORNER_ROOF)[20]
    tiles = window_tiles(win)
    assert len(tiles) == 4
    index = chip_index(toy_set / "oam")
    rgb, valid = mosaic(win, index)
    assert rgb.shape == (win.size, win.size, 3) and rgb.dtype == np.uint8
    assert valid.all()
    for x, y in tiles:
        chip = read_chip(index[(20, x, y)])
        # overlap of this tile with the window, in window and in chip coordinates
        gx0, gy0 = max(win.px0, x * TILE_SIZE), max(win.py0, y * TILE_SIZE)
        gx1 = min(win.px0 + win.size, (x + 1) * TILE_SIZE)
        gy1 = min(win.py0 + win.size, (y + 1) * TILE_SIZE)
        got = rgb[gy0 - win.py0 : gy1 - win.py0, gx0 - win.px0 : gx1 - win.px0]
        want = chip[gy0 - y * TILE_SIZE : gy1 - y * TILE_SIZE, gx0 - x * TILE_SIZE : gx1 - x * TILE_SIZE]
        np.testing.assert_array_equal(got, want)


def test_mosaic_missing_chip_is_invalid(tmp_path):
    win = roof_windows(CORNER_ROOF)[20]
    x, y = window_tiles(win)[0]
    split = write_training_set(tmp_path, "base", "train", drop_chips={(20, x, y)})
    rgb, valid = mosaic(win, chip_index(split / "oam"))
    missing = (slice(0, (x + 1) * TILE_SIZE - win.px0), slice(0, (y + 1) * TILE_SIZE - win.py0))
    assert not valid[missing[1], missing[0]].any()
    assert (rgb[missing[1], missing[0]] == 0).all()
    assert valid.any()


def test_roof_mask_hole_excluded():
    win = roof_windows(HOLE_ROOF)[20]
    mask = roof_mask(to_mercator(HOLE_ROOF["geometry"]), win)
    c = win.size // 2
    assert not mask[c, c]
    assert mask.sum() > 0


def test_roof_mask_multipolygon_has_both_parts():
    win = roof_windows(MULTI_ROOF)[20]
    mask = roof_mask(to_mercator(MULTI_ROOF["geometry"]), win)
    c = win.size // 2
    cols = np.flatnonzero(mask[c])
    assert mask[c, c] == 0  # the gap between the two parts
    assert cols.min() < c < cols.max()


def test_roof_mask_subpixel_roof_not_empty():
    geom = {"type": "Polygon", "coordinates": [square(36.80, -1.28, 0.05)]}
    win = Window(*roof_windows({"geometry": geom})[19][:3], 19)
    mask = roof_mask(to_mercator(geom), win)
    assert mask.dtype == bool
    assert mask.sum() >= 1


@pytest.mark.parametrize("drop", [False, True])
def test_cover_drops_with_missing_chip(tmp_path, drop):
    win = roof_windows(CORNER_ROOF)[20]
    x, y = window_tiles(win)[0]
    split = write_training_set(tmp_path, "base", "train", drop_chips={(20, x, y)} if drop else set())
    _, valid = mosaic(win, chip_index(split / "oam"))
    cover = roof_cover(roof_mask(to_mercator(CORNER_ROOF["geometry"]), win), valid)
    if drop:
        assert 0.0 < cover < 1.0
    else:
        assert cover == 1.0


def _write_plain_chip(path, data, x, y, z):
    """A chip with arbitrary band count and dtype on the tile grid, for the 8-bit RGB contract."""
    res = resolution(z)
    transform = Affine(res, 0, -ORIGIN + x * TILE_SIZE * res, 0, -res, ORIGIN - y * TILE_SIZE * res)
    count, dtype = data.shape[0], data.dtype.name
    profile = dict(driver="GTiff", width=TILE_SIZE, height=TILE_SIZE, count=count, dtype=dtype)
    with rasterio.open(path, "w", crs="EPSG:3857", transform=transform, **profile) as dst:
        dst.write(data)


@pytest.mark.parametrize(
    "data, match",
    [
        (np.full((3, TILE_SIZE, TILE_SIZE), 300, np.uint16), "uint16"),
        (np.full((3, TILE_SIZE, TILE_SIZE), 0.5, np.float32), "float32"),
        (np.full((1, TILE_SIZE, TILE_SIZE), 120, np.uint8), "1 band"),
    ],
)
def test_mosaic_refuses_non_8bit_rgb_chip(tmp_path, data, match):
    """uint16 300 would wrap to 44 and floats truncate: the chip is refused, not silently cast."""
    win = roof_windows(CORNER_ROOF)[20]
    x, y = window_tiles(win)[0]
    path = tmp_path / f"OAM-{x}-{y}-20.tif"
    _write_plain_chip(path, data, x, y, 20)
    with pytest.raises(ValueError, match=match) as err:
        mosaic(win, {(20, x, y): path})
    assert path.name in str(err.value)
