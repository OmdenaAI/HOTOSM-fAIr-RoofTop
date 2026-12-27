import json

import numpy as np
import pytest

from experiments.extract_crops import build_cache
from fair_rooftop.dataset import RoofCache, make_sample
from fair_rooftop.params import CLASSES, ZOOMS
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.window import (
    bbox_center_lat,
    bounds,
    chip_index,
    crop_window,
    mosaic,
    roof_mask,
    to_mercator,
    window_tiles,
)
from tests.toydata import TOY_ROOFS, roof_windows, write_training_set

pytest.importorskip("geopandas")


def test_cache_sample_equals_serving_sample(tmp_path):
    root = tmp_path / "ts"
    split = write_training_set(root, "base", "train")
    summary = build_cache(root, tmp_path / "cache", "base", "train")
    assert summary == {"written": len(TOY_ROOFS), "skipped_cover": 0}
    cache = RoofCache.open(tmp_path / "cache" / "base" / "train")
    chips = chip_index(split / "oam")
    for i, roof in enumerate(TOY_ROOFS):
        geom = roof["geometry"]
        merc = to_mercator(geom)
        for z in ZOOMS:
            win = crop_window(bounds(merc), bbox_center_lat(geom), z)
            rgb, _ = mosaic(win, chips)
            image, weights, label = make_sample(cache, i, z)
            assert np.array_equal(image, to_input(rgb))
            assert np.array_equal(weights, roof_weights(roof_mask(merc, win)))
            assert label == CLASSES.index(roof["roof_material"])


def test_low_cover_roof_skipped(tmp_path):
    corner = TOY_ROOFS[2]
    x, y = window_tiles(roof_windows(corner)[20])[0]
    write_training_set(tmp_path / "ts", "base", "train", drop_chips={(20, x, y)})
    summary = build_cache(tmp_path / "ts", tmp_path / "cache", "base", "train", max_skipped=0.2)
    assert summary == {"written": len(TOY_ROOFS) - 1, "skipped_cover": 1}
    out = tmp_path / "cache" / "base" / "train"
    assert json.loads((out / "summary.json").read_text()) == summary
    ids = [r["roof_id"] for r in RoofCache.open(out).roofs]
    assert corner["roof_id"] not in ids


def test_labels_follow_classes_order(tmp_path):
    write_training_set(tmp_path / "ts", "base", "train")
    build_cache(tmp_path / "ts", tmp_path / "cache", "base", "train", workers=2)
    cache = RoofCache.open(tmp_path / "cache" / "base" / "train")
    assert [r["roof_id"] for r in cache.roofs] == [r["roof_id"] for r in TOY_ROOFS]
    assert cache.labels.tolist() == [CLASSES.index(r["roof_material"]) for r in TOY_ROOFS]
    assert cache.roofs[0]["clean"] is None


def test_many_low_cover_roofs_fail_loudly(tmp_path):
    # a half-copied training set: most z20 chips missing -> most roofs lose cover
    drop = {(20, x, y) for roof in TOY_ROOFS for x, y in window_tiles(roof_windows(roof)[20])[:1]}
    write_training_set(tmp_path / "ts", "base", "train", drop_chips=drop)
    with pytest.raises(ValueError, match="missing chips"):
        build_cache(tmp_path / "ts", tmp_path / "cache", "base", "train")
    assert not (tmp_path / "cache" / "base" / "train" / "summary.json").exists()
