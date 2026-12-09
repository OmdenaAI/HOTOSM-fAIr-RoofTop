import numpy as np
import pytest

from fair_rooftop.dataset import CacheItem, CacheWriter, RoofCache
from fair_rooftop.window import Window


def item(zoom, seed, ctx_size=40, base_size=30):
    rng = np.random.default_rng(seed)
    ctx = Window(1000 + seed, 2000 + seed, ctx_size, zoom)
    off = (ctx_size - base_size) // 2
    base = Window(ctx.px0 + off, ctx.py0 + off, base_size, zoom)
    rgb = rng.integers(0, 256, (ctx_size, ctx_size, 3), dtype=np.uint8)
    mask = rng.random((ctx_size, ctx_size)) > 0.5
    return CacheItem(zoom, ctx, base, (1.0, 2.0, 3.0, 4.0), -1.28, rgb, mask)


def roof(rid):
    return {"roof_id": rid, "roof_material": "metal", "block": "b", "clean": None}


@pytest.fixture
def written(tmp_path):
    w = CacheWriter(tmp_path)
    items = {}
    for k, (rid, label) in enumerate([("A", 0), ("B", 3), ("C", 5)]):
        pair = [item(19, 10 * k, 20, 16), item(20, 10 * k + 1)]
        items[rid] = pair
        w.add(roof(rid), label, pair)
    w.close()
    return tmp_path, items


def test_roundtrip_crop_equals_written(written):
    root, items = written
    cache = RoofCache.open(root)
    for i, rid in enumerate("ABC"):
        for it in items[rid]:
            off = it.base.px0 - it.ctx.px0, it.base.py0 - it.ctx.py0
            rgb, mask = cache.crop(i, it.zoom)
            s = it.base.size
            np.testing.assert_array_equal(rgb, it.rgb[off[1] : off[1] + s, off[0] : off[0] + s])
            np.testing.assert_array_equal(mask, it.mask[off[1] : off[1] + s, off[0] : off[0] + s])
            assert cache.ctx(i, it.zoom) == it.ctx
            assert cache.geometry(i, it.zoom) == ((1.0, 2.0, 3.0, 4.0), -1.28)


def test_zooms_share_roof_order(written):
    cache = RoofCache.open(written[0])
    assert cache.n_roofs == 3
    assert [r["roof_id"] for r in cache.roofs] == ["A", "B", "C"]
    assert cache.labels.tolist() == [0, 3, 5] and cache.labels.dtype == np.int64
    for i in range(3):
        assert cache.base(i, 19).zoom == 19 and cache.base(i, 20).zoom == 20
        assert cache.roofs[i]["label"] == cache.labels[i]


def test_add_requires_both_zooms(tmp_path):
    w = CacheWriter(tmp_path)
    with pytest.raises(ValueError):
        w.add(roof("A"), 0, [item(19, 0)])
    with pytest.raises(ValueError):
        w.add(roof("A"), 0, [item(19, 0), item(19, 1)])


def test_base_must_be_inside_ctx(tmp_path):
    bad = item(20, 1)._replace(base=Window(0, 0, 30, 20))
    with pytest.raises(ValueError):
        CacheWriter(tmp_path).add(roof("A"), 0, [item(19, 0), bad])


def test_crop_outside_ctx_raises(written):
    cache = RoofCache.open(written[0])
    ctx = cache.ctx(0, 20)
    with pytest.raises(ValueError):
        cache.crop(0, 20, Window(ctx.px0 + 20, ctx.py0, ctx.size, 20))


def test_crop_custom_window(written):
    root, items = written
    cache = RoofCache.open(root)
    it = items["B"][1]
    win = Window(it.ctx.px0 + 2, it.ctx.py0 + 5, 10, 20)
    rgb, _ = cache.crop(1, 20, win)
    np.testing.assert_array_equal(rgb, it.rgb[5:15, 2:12])


def test_reopen_after_close_uses_memmap(written):
    cache = RoofCache.open(written[0])
    assert isinstance(cache._pixels, np.memmap)
