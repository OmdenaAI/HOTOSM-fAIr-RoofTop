"""One area from fAIr's chips and labels: the split by ground blocks and the crop caches."""

import json
import logging

import numpy as np
import pytest
from pyproj import Transformer

from fair_rooftop import dataset
from fair_rooftop.area import build_area_cache, labelled_chips, split_chips
from fair_rooftop.dataset import make_sample
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.window import (
    ORIGIN,
    bbox_center_lat,
    bounds,
    chip_index,
    crop_window,
    mosaic,
    resolution,
    roof_mask,
    to_mercator,
    window_tiles,
)
from tests.toydata import chip_pixels, square, write_chip

BLOCK_X, BLOCK_Y = 157868, 132003  # a z18 tile near Nairobi, about 153 m wide
BLOCK_M = 256 * resolution(18)
_TO_LONLAT = Transformer.from_crs(3857, 4326, always_xy=True)


def roof(bx, by, east_m, south_m=BLOCK_M / 2, label=0, side_m=8, **properties):
    """A labelled square roof centred `east_m`, `south_m` from the north-west corner of block (bx, by)."""
    x = -ORIGIN + (BLOCK_X + bx) * BLOCK_M + east_m
    y = ORIGIN - (BLOCK_Y + by) * BLOCK_M - south_m
    return {
        "type": "Feature",
        "properties": {"label": label, **properties},
        "geometry": {"type": "Polygon", "coordinates": [square(*_TO_LONLAT.transform(x, y), side_m)]},
    }


def block_chips(bx, by, zoom=19):
    """The (x, y) of every chip of block (bx, by)."""
    k = 2 ** (zoom - 18)
    x0, y0 = (BLOCK_X + bx) * k, (BLOCK_Y + by) * k
    return [(x0 + i, y0 + j) for j in range(k) for i in range(k)]


def names(tiles, zoom=19):
    return sorted(f"OAM-{x}-{y}-{zoom}.tif" for x, y in tiles)


def write_chips(folder, blocks, zoom=19):
    folder.mkdir()
    for b in blocks:
        for x, y in block_chips(*b, zoom):
            write_chip(folder / f"OAM-{x}-{y}-{zoom}.tif", chip_pixels(zoom, x, y), x, y, zoom)
    return folder


def name_chips(folder, blocks, zoom=19):
    """Empty chip files: enough for the split, which reads only their names."""
    folder.mkdir()
    for b in blocks:
        for name in names(block_chips(*b, zoom), zoom):
            (folder / name).touch()
    return folder


GRID_BLOCKS = [(bx, by) for bx in range(4) for by in range(3)]
UNLABELLED = (3, 2)


def grid_roofs():
    """Five roofs in every block of the grid but one: three metal, two thatch."""
    return [
        roof(*b, east_m=30 + 20 * k, label=0 if k < 3 else 3)
        for b in GRID_BLOCKS
        if b != UNLABELLED
        for k in range(5)
    ]


@pytest.mark.parametrize("zoom", [19, 20])
def test_split_keeps_blocks_whole(tmp_path, zoom):
    folder = name_chips(tmp_path / "chips", GRID_BLOCKS, zoom)
    split = split_chips(folder, grid_roofs(), val_ratio=0.25, seed=0)
    assert set(split) == {"train", "val"}
    sides = {
        b: [s for s in split if set(names(block_chips(*b, zoom), zoom)) & set(split[s])] for b in GRID_BLOCKS
    }
    assert sides.pop(UNLABELLED) == []
    assert all(len(s) == 1 for s in sides.values())  # every labelled block is on exactly one side
    assert len(split["train"]) + len(split["val"]) == 11 * 4 ** (zoom - 18)  # with all of its chips
    assert sum(s == ["val"] for s in sides.values()) == 3  # a quarter of 55 roofs, in blocks of 5


def test_split_is_repeatable(tmp_path):
    folder = name_chips(tmp_path / "chips", GRID_BLOCKS)
    roofs = grid_roofs()
    first = split_chips(folder, roofs, val_ratio=0.25, seed=3)
    assert split_chips(folder, roofs[::-1], val_ratio=0.25, seed=3) == first
    assert any(split_chips(folder, roofs, val_ratio=0.25, seed=s) != first for s in range(4, 8))


def test_no_train_crop_reads_a_val_chip(tmp_path):
    folder = write_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    # The crop window reaches 12 m from the centre of a small roof, the cached context window 15 m.
    from_edge = {"far": 60, "context": 13.5, "crop": 5}
    roofs = [roof(0, 0, BLOCK_M - d, name=n) for n, d in from_edge.items()]
    roofs += [roof(1, 0, d, name=n) for n, d in from_edge.items()]
    split = split_chips(folder, roofs, val_ratio=0.5, seed=0)
    train = build_area_cache(folder, roofs, split["train"], split["val"], tmp_path / "train")
    val = build_area_cache(folder, roofs, split["val"], [], tmp_path / "val")

    everything = build_area_cache(folder, roofs, split["train"], [], tmp_path / "all")
    assert [r["name"] for r in everything.roofs] == ["far", "context", "crop"]

    def reads_val(win):
        return bool(set(names(window_tiles(win))) & set(split["val"]))

    assert [reads_val(everything.base(i, 19)) for i in range(3)] == [False, False, True]
    assert [reads_val(everything.ctx(i, 19)) for i in range(3)] == [False, True, True]
    assert [r["name"] for r in train.roofs] == ["far"]
    assert not reads_val(train.ctx(0, 19))
    assert [r["name"] for r in val.roofs] == ["far", "context", "crop"]


@pytest.mark.parametrize("zoom", [19, 20])
def test_cached_roof_is_the_serving_crop(tmp_path, zoom):
    folder = write_chips(tmp_path / "chips", [(0, 0)], zoom)
    roofs = [roof(0, 0, 50, label=5, osm_id=7), roof(0, 0, 90, label=2, side_m=20)]
    cache = build_area_cache(folder, roofs, names(block_chips(0, 0, zoom), zoom), [], tmp_path / "train")
    assert cache.zooms == (zoom,)
    assert cache.labels.tolist() == [5, 2]
    assert cache.roofs[0]["osm_id"] == 7
    for i, feature in enumerate(roofs):
        merc = to_mercator(feature["geometry"])
        win = crop_window(bounds(merc), bbox_center_lat(feature["geometry"]), zoom)
        image, weights, _ = make_sample(cache, i, zoom)
        assert np.array_equal(image, to_input(mosaic(win, chip_index(folder))[0]))
        assert np.array_equal(weights, roof_weights(roof_mask(merc, win)))


def test_one_block_raises(tmp_path):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    with pytest.raises(ValueError, match="label a larger area"):
        split_chips(folder, [roof(0, 0, 40), roof(0, 0, 90)], val_ratio=0.2, seed=0)


def test_no_labelled_roof_raises(tmp_path):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    for roofs in ([], [roof(5, 5, 40)]):
        with pytest.raises(ValueError, match="no labelled roof"):
            split_chips(folder, roofs, val_ratio=0.2, seed=0)


@pytest.mark.parametrize("bad", [6, -1, 1.5, "metal", None])
def test_label_out_of_range_raises(tmp_path, bad):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    roofs = [roof(0, 0, 40), roof(1, 0, 40, label=bad)]
    message = f"building 2 has label {bad!r}.* 0 \\(metal\\).* 5 \\(other\\)"
    with pytest.raises(ValueError, match=message):
        split_chips(folder, roofs, val_ratio=0.2, seed=0)
    with pytest.raises(ValueError, match=message):
        build_area_cache(folder, roofs, names(block_chips(0, 0)), [], tmp_path / "train")


def test_footprints_in_metres_raise(tmp_path):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    metres = roof(1, 0, 40)
    metres["geometry"] = to_mercator(metres["geometry"])
    x, y = metres["geometry"]["coordinates"][0][0]
    roofs = [roof(0, 0, 40), metres]
    message = rf"^building 2: .*EPSG:4326.*degrees.*, got \({x}, {y}\)"
    with pytest.raises(ValueError, match=message):
        split_chips(folder, roofs, val_ratio=0.2, seed=0)
    with pytest.raises(ValueError, match=message):
        build_area_cache(folder, roofs, names(block_chips(0, 0)), [], tmp_path / "train")


def test_a_broken_polygon_raises_with_its_number(tmp_path):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    broken = {"type": "Feature", "properties": {"label": 0}, "geometry": {"type": "Polygon"}}
    broken["geometry"]["coordinates"] = [[]]
    roofs = [roof(0, 0, 40), roof(1, 0, 40), broken]
    message = r"^building 3: cannot read the coordinates .*, got \[\[\]\]$"
    with pytest.raises(ValueError, match=message):
        split_chips(folder, roofs, val_ratio=0.2, seed=0)
    with pytest.raises(ValueError, match=message):
        build_area_cache(folder, roofs, names(block_chips(0, 0)), [], tmp_path / "train")


ACROSS_180 = [[179.9, -1.29], [-179.9, -1.29], [-179.9, -1.27], [179.9, -1.27], [179.9, -1.29]]


@pytest.mark.parametrize("ring", [None, ACROSS_180])
def test_polygons_too_large_for_a_building_are_ignored(tmp_path, monkeypatch, caplog, ring):
    folder = write_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    roofs = [roof(0, 0, 60), roof(1, 0, 60)]
    split = split_chips(folder, roofs, val_ratio=0.5, seed=0)
    alone = build_area_cache(folder, roofs, split["train"], split["val"], tmp_path / "alone")

    def small_mosaic(win, chips):
        assert win.size < 10_000  # before it allocates the pixels
        return mosaic(win, chips)

    monkeypatch.setattr(dataset, "mosaic", small_mosaic)
    outline = roof(0, 0, 60, side_m=2000)
    del outline["properties"]["label"]  # an outline of the area has no roof class
    if ring:
        outline["geometry"]["coordinates"] = [ring]
    message = "polygons left out as too large for a building (over 500 m): 1"
    with caplog.at_level(logging.INFO):
        assert split_chips(folder, [outline, *roofs], val_ratio=0.5, seed=0) == split
        assert message in caplog.text
        caplog.clear()
        cache = build_area_cache(folder, [outline, *roofs], split["train"], split["val"], tmp_path / "train")
        assert message in caplog.text
    assert cache.n_roofs == alone.n_roofs == 1
    for name in ("pixels.u8", "masks.u8", "index.npy", "roofs.json"):
        assert (cache.root / name).read_bytes() == (alone.root / name).read_bytes()


def test_roofs_off_the_chips_are_ignored_by_the_split(tmp_path):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    roofs = [roof(0, 0, 40), roof(1, 0, 40)]
    split = split_chips(folder, roofs, val_ratio=0.5, seed=0)
    assert split_chips(folder, [*roofs, roof(7, 7, 40)], val_ratio=0.5, seed=0) == split
    assert sorted(split["train"] + split["val"]) == names(block_chips(0, 0) + block_chips(1, 0))


def test_labels_that_are_not_polygons_are_skipped(tmp_path):
    folder = write_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    roofs = [roof(0, 0, 60), roof(1, 0, 60)]
    split = split_chips(folder, roofs, val_ratio=0.5, seed=0)
    others = [{"type": "Feature", "properties": {"label": 0}}]
    others += [
        {"type": "Feature", "properties": {"label": 0}, "geometry": g}
        for g in (
            None,
            {"type": "Point", "coordinates": [36.8, -1.28]},
            {"type": "Polygon", "coordinates": []},
            {"coordinates": [square(36.8, -1.28, 8)]},
            "POINT (36.8 -1.28)",
        )
    ]
    assert split_chips(folder, others + roofs, val_ratio=0.5, seed=0) == split
    cache = build_area_cache(folder, others + roofs, split["train"], split["val"], tmp_path / "train")
    assert cache.n_roofs == 1


def test_empty_after_cover_filter_raises(tmp_path):
    folder = write_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    roofs = [roof(0, 0, 50), roof(0, 0, 100), roof(0, 0, BLOCK_M - 5), roof(1, 0, 60)]
    for name in names(block_chips(0, 0)):
        (folder / name).unlink()
    # Two roofs lack imagery; the third is too close to block (1, 0), whatever its imagery.
    with pytest.raises(ValueError, match="left for train.*of 3.* 2 .*too little imagery.* 1 .*too close"):
        build_area_cache(
            folder, roofs, names(block_chips(0, 0)), names(block_chips(1, 0)), tmp_path / "train"
        )
    with pytest.raises(ValueError, match="left for val"):
        build_area_cache(folder, roofs, names(block_chips(0, 0)), [], tmp_path / "val")


def test_a_roof_with_too_little_imagery_is_left_out(tmp_path):
    folder = write_chips(tmp_path / "chips", [(0, 0)])
    roofs = [roof(0, 0, 40, name="whole"), roof(0, 0, 2, name="cut")]  # a quarter of `cut` is off the chips
    cache = build_area_cache(folder, roofs, names(block_chips(0, 0)), [], tmp_path / "train")
    assert [r["name"] for r in cache.roofs] == ["whole"]


def test_zoom_18_is_refused_for_training(tmp_path):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)], zoom=18)
    roofs = [roof(0, 0, 40), roof(1, 0, 40)]
    with pytest.raises(ValueError, match=r"zoom 18 .*\(19, 20\)"):
        split_chips(folder, roofs, val_ratio=0.5, seed=0)
    with pytest.raises(ValueError, match=r"zoom 18 .*\(19, 20\)"):
        build_area_cache(folder, roofs, names(block_chips(0, 0, 18), 18), [], tmp_path / "train")


def test_a_name_that_is_not_a_chip_is_refused(tmp_path):
    folder = write_chips(tmp_path / "chips", [(0, 0)])
    with pytest.raises(ValueError, match="val.tif"):
        build_area_cache(folder, [roof(0, 0, 40)], names(block_chips(0, 0)), ["val.tif"], tmp_path / "train")


def test_chip_names_of_another_zoom_are_refused(tmp_path):
    folder = write_chips(tmp_path / "chips", [(0, 0)])
    own, other = names(block_chips(0, 0)), names(block_chips(1, 0, 20), 20)
    for chip_names, avoid in ((own, other), (other, [])):
        with pytest.raises(ValueError, match=r"OAM-\d+-\d+-20.tif is a zoom 20 chip.* zoom 19"):
            build_area_cache(folder, [roof(0, 0, 40)], chip_names, avoid, tmp_path / "train")


def test_inputs_are_not_changed(tmp_path):
    folder = write_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    roofs = [roof(0, 0, 60), roof(1, 0, 60)]
    before = json.dumps(roofs)
    split = split_chips(folder, roofs, val_ratio=0.5, seed=0)
    build_area_cache(folder, roofs, split["train"], split["val"], tmp_path / "train")
    assert json.dumps(roofs) == before


def test_labelled_chips_hold_the_centre_of_a_labelled_roof(tmp_path):
    folder = name_chips(tmp_path / "chips", [(0, 0), (1, 0)])
    nw, ne, _, se = block_chips(0, 0)
    q = BLOCK_M / 4
    # the third roof reaches from the last chip of block (0, 0) into the next one; its centre is in the first
    roofs = [roof(0, 0, q, q), roof(0, 0, q + 9, q), roof(0, 0, BLOCK_M - 1, 3 * q), roof(5, 5, q, q)]
    assert labelled_chips(folder, roofs) == names([nw, se])
    assert labelled_chips(folder, [*roofs, roof(0, 0, 3 * q, q)]) == names([nw, ne, se])
    with pytest.raises(ValueError, match="no labelled roof lies on the chips"):
        labelled_chips(folder, roofs[-1:])
