import numpy as np
import pytest

from experiments.extract_crops import roof_items
from fair_rooftop import augment
from fair_rooftop.augment import augment_crop, colour_jitter, jittered_window, rotate_flip
from fair_rooftop.dataset import CONTEXT, CacheWriter, RoofCache, make_sample
from fair_rooftop.params import MIN_SIDE_M, SCALE
from fair_rooftop.window import (
    Window,
    bbox_center_lat,
    bounds,
    chip_index,
    crop_window,
    tile_box,
    to_mercator,
)
from tests.toydata import TOY_ROOFS


def windows(roof, zoom):
    geom = roof["geometry"]
    b, lat = bounds(to_mercator(geom)), bbox_center_lat(geom)
    base = crop_window(b, lat, zoom)
    ctx = crop_window(b, lat, zoom, MIN_SIDE_M * CONTEXT, SCALE * CONTEXT)
    return b, lat, base, ctx


def box(base, ctx):
    tx0, ty0, tx1, ty1 = tile_box(base)
    return (
        max(ctx.px0, tx0),
        max(ctx.py0, ty0),
        min(ctx.px0 + ctx.size, tx1),
        min(ctx.py0 + ctx.size, ty1),
    )


@pytest.mark.parametrize("roof", TOY_ROOFS, ids=lambda r: r["roof_id"])
@pytest.mark.parametrize("zoom", [19, 20])
def test_jittered_window_inside_ctx_and_tiles(roof, zoom):
    b, lat, base, ctx = windows(roof, zoom)
    x0, y0, x1, y1 = box(base, ctx)
    rng = np.random.default_rng(0)
    for _ in range(500):
        w = jittered_window(b, lat, zoom, ctx, base, rng)
        assert w.zoom == zoom
        assert x0 <= w.px0 and w.px0 + w.size <= x1
        assert y0 <= w.py0 and w.py0 + w.size <= y1


def test_jittered_window_scale_range():
    b, lat, base, ctx = windows(TOY_ROOFS[7], 20)  # 40 m: the scale, not the 24 m floor, sets the size
    x0, y0, x1, y1 = box(base, ctx)
    rng = np.random.default_rng(1)
    free = 0
    for _ in range(500):
        w = jittered_window(b, lat, 20, ctx, base, rng)
        if w.size < min(x1 - x0, y1 - y0):
            free += 1
            assert 1.4 / 1.6 - 0.02 <= w.size / base.size <= 1.8 / 1.6 + 0.02
    assert free > 100


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_rotate_flip_keeps_roof_under_weights(k, flip):
    image = np.zeros((3, 224, 224), np.float32)
    image[:, 3 * 14 + 7, 5 * 14 + 2] = 10.0
    weights = np.zeros((16, 16), np.float32)
    weights[3, 5] = 1.0
    img2, w2 = rotate_flip(image, weights, k, flip)
    assert img2.shape == image.shape and w2.shape == weights.shape
    r, c = np.unravel_index(img2[0].argmax(), (224, 224))
    assert (r // 14, c // 14) == np.unravel_index(w2.argmax(), (16, 16))


def test_colour_jitter_zero_strength_is_identity():
    rgb = np.random.default_rng(2).integers(0, 256, (50, 50, 3), dtype=np.uint8)
    out = colour_jitter(rgb, np.random.default_rng(3), brightness=0, contrast=0, saturation=0, hue=0)
    np.testing.assert_array_equal(out, rgb)


def test_colour_jitter_changes_pixels():
    rgb = np.random.default_rng(2).integers(0, 256, (50, 50, 3), dtype=np.uint8)
    out = colour_jitter(rgb, np.random.default_rng(3))
    assert out.dtype == np.uint8 and out.shape == rgb.shape
    assert not np.array_equal(out, rgb)


@pytest.fixture
def cache(toy_set, tmp_path):
    chips = chip_index(toy_set / "oam")
    w = CacheWriter(tmp_path / "cache")
    for k, roof in enumerate(TOY_ROOFS):
        items, _ = roof_items(roof["geometry"], chips)
        w.add({"roof_id": roof["roof_id"]}, k % 6, items)
    w.close()
    return RoofCache.open(tmp_path / "cache")


def test_make_sample_with_rng_shapes(cache):
    image, weights, label = make_sample(cache, 3, 19, np.random.default_rng(4))
    assert image.shape == (3, 224, 224) and image.dtype == np.float32
    assert weights.shape == (16, 16) and weights.dtype == np.float32
    assert weights.sum() > 0 and label == 3


def test_augment_falls_back_when_roof_leaves_window(cache, monkeypatch):
    ctx = cache.ctx(7, 20)
    monkeypatch.setattr(augment, "jittered_window", lambda *a: Window(ctx.px0, ctx.py0, 8, 20))
    _, weights = augment_crop(cache, 7, 20, np.random.default_rng(5))
    assert weights.sum() > 0
