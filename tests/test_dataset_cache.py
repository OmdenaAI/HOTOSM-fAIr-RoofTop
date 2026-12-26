import json
import pickle

import numpy as np
import pytest

from fair_rooftop.dataset import CacheItem, CacheWriter, RoofCache, roof_items
from fair_rooftop.window import Window, chip_index
from tests.toydata import TOY_ROOFS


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


def _toy_cache(root, chips, **zooms):
    w = CacheWriter(root, **zooms)
    for k, toy in enumerate(TOY_ROOFS):
        items, cover = roof_items(toy["geometry"], chips, **zooms)
        assert cover == 1.0
        w.add(roof(toy["roof_id"]), k % 6, items)
    w.close()
    return RoofCache.open(root)


def test_one_zoom_cache_round_trips(toy_set, tmp_path):
    chips = chip_index(toy_set / "oam")
    both = _toy_cache(tmp_path / "both", chips)
    one = _toy_cache(tmp_path / "one", chips, zooms=(19,))
    assert both.zooms == (19, 20) and one.zooms == (19,)
    assert one.n_roofs == both.n_roofs == len(TOY_ROOFS)
    for i in range(one.n_roofs):
        assert one.base(i, 19) == both.base(i, 19) and one.ctx(i, 19) == both.ctx(i, 19)
        assert one.geometry(i, 19) == both.geometry(i, 19)
        for a, b in zip(one.crop(i, 19), both.crop(i, 19), strict=True):
            np.testing.assert_array_equal(a, b)


def test_roof_items_needs_chips_of_its_zooms_only(toy_set):
    chips = {key: path for key, path in chip_index(toy_set / "oam").items() if key[0] == 19}
    geom = TOY_ROOFS[0]["geometry"]
    assert roof_items(geom, chips, zooms=(19,))[1] == 1.0
    assert roof_items(geom, chips)[1] == 0.0  # the lowest cover over the zooms


def test_one_zoom_writer_refuses_other_zooms(tmp_path):
    w = CacheWriter(tmp_path, zooms=(19,))
    with pytest.raises(ValueError, match="19"):
        w.add(roof("A"), 0, [item(20, 0)])
    with pytest.raises(ValueError, match="19"):
        w.add(roof("A"), 0, [item(19, 0), item(20, 1)])


def test_reading_a_zoom_the_cache_lacks_raises(tmp_path):
    w = CacheWriter(tmp_path, zooms=(19,))
    w.add(roof("A"), 0, [item(19, 0)])
    w.close()
    with pytest.raises(ValueError, match="zoom 20"):
        RoofCache.open(tmp_path).crop(0, 20)


def test_zooms_survive_pickling(written):
    assert pickle.loads(pickle.dumps(RoofCache.open(written[0]))).zooms == (19, 20)


def test_open_refuses_an_index_that_does_not_match_the_roofs(written):
    root = written[0]
    roofs = json.loads((root / "roofs.json").read_text())
    for wrong in (roofs[:2], roofs[:1], [*roofs, roofs[0]], []):
        (root / "roofs.json").write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="6 rows"):
            RoofCache.open(root)


def test_open_refuses_roofs_with_different_zooms(written):
    root = written[0]
    index = np.load(root / "index.npy")
    index["zoom"][2:4] = (18, 19)
    np.save(root / "index.npy", index)
    with pytest.raises(ValueError, match="same zooms"):
        RoofCache.open(root)


def test_open_refuses_an_index_that_repeats_a_zoom(written):
    root = written[0]
    index = np.load(root / "index.npy")
    index["zoom"] = 19
    np.save(root / "index.npy", index)
    with pytest.raises(ValueError, match="same zooms"):
        RoofCache.open(root)


def test_open_refuses_roofs_without_rows(written):
    root = written[0]
    np.save(root / "index.npy", np.load(root / "index.npy")[:0])
    with pytest.raises(ValueError, match="0 rows .* 3 roofs"):
        RoofCache.open(root)


@pytest.mark.parametrize("zooms", [(), (19, 19)])
def test_writer_refuses_empty_or_repeated_zooms(tmp_path, zooms):
    with pytest.raises(ValueError, match="different zooms"):
        CacheWriter(tmp_path / "cache", zooms=zooms)
    assert not (tmp_path / "cache").exists()


def test_cache_without_roofs_opens(tmp_path):
    CacheWriter(tmp_path).close()
    cache = RoofCache.open(tmp_path)
    assert cache.n_roofs == 0 and cache.zooms == () and len(cache.labels) == 0
