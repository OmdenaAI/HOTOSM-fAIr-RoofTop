import json
import math
from pathlib import Path

import pandas as pd
import pytest
from pyproj import Transformer
from shapely.geometry import Polygon, box

from roofstudy.geo import ORIGIN, TILE_SIZE, resolution, tile_of, to_mercator
from roofstudy.trainset import (
    assign_groups,
    blocks_without_stats,
    cap_class,
    drop_rejected,
    export_units,
    part_path,
    roof_tiles,
    split_blocks,
    write_block_stats,
)


def roofs(rows):
    df = pd.DataFrame(rows, columns=["roof_id", "dataset", "site", "class_raw", "block"])
    # one z17 block (about 300 m) per distinct block name, laid out on a line
    codes = df["block"].astype("category").cat.codes
    df["lon"], df["lat"] = 34.0 + codes * 0.01, 3.7
    return df


def test_groups_and_drops():
    df = assign_groups(roofs([
        ("hot:1", "hot", "nairobi", "metal", "b1"),
        ("kakuma:1", "kakuma", "kakuma", "thatch", "b2"),
        ("kakuma:2", "kakuma", "kakuma", "thatch", "b2"),
        ("oc_dar:63c3f9:1", "oc_dar", "dar_63c3f9", "tiles", "b3"),     # training scene, kept
        ("oc_dar:63c3f9:2", "oc_dar", "dar_63c3f9", "tiles", "b3"),     # training scene, rejected
        ("oc_dar:63c3f9:3", "oc_dar", "dar_63c3f9", "metal", "b3"),     # training scene, not audited
        ("oc_dar:aaaaaa:1", "oc_dar", "dar_aaaaaa", "metal", "b4"),     # test scene
        ("oc_acc:x:1", "oc_acc", "acc_x", "metal", "b5"),
        ("nacala:1", "nacala", "a", "metal;thatch", "b6"),               # mixed tag
    ]), kakuma_flagged={"kakuma:2"},
        audit_keep={"oc_dar:63c3f9:1": True, "oc_dar:63c3f9:2": False})
    got = df.set_index("roof_id")
    assert got.loc["hot:1", "group"] == "hot" and pd.isna(got.loc["hot:1", "drop"])
    assert got.loc["kakuma:1", "group"] == "base"
    assert got.loc["kakuma:2", "drop"].startswith("Kakuma")
    assert got.loc["oc_dar:63c3f9:1", "group"] == "base" and pd.isna(got.loc["oc_dar:63c3f9:1", "drop"])
    assert got.loc["oc_dar:63c3f9:2", "drop"].startswith("Dar training scene")
    assert got.loc["oc_dar:63c3f9:3", "drop"].startswith("Dar training scene")
    assert got.loc["oc_dar:aaaaaa:1", "group"] == "test_dar" and pd.isna(got.loc["oc_dar:aaaaaa:1", "drop"])
    assert got.loc["oc_acc:x:1", "group"] == "test_acc"
    assert got.loc["nacala:1", "drop"].startswith("no final class")


def test_rejected_roofs_leave_train_and_val_but_stay_in_test():
    df = assign_groups(roofs([
        ("kakuma:1", "kakuma", "kakuma", "thatch", "b1"),   # kept by the review
        ("kakuma:2", "kakuma", "kakuma", "thatch", "b1"),   # rejected, in train
        ("kakuma:3", "kakuma", "kakuma", "plastic", "b2"),   # rejected, in val
        ("kakuma:4", "kakuma", "kakuma", "thatch", "b3"),   # rejected, in test
        ("kakuma:5", "kakuma", "kakuma", "metal", "b1"),    # not reviewed
    ]), audit_keep={"kakuma:1": True, "kakuma:2": False, "kakuma:3": False, "kakuma:4": False})
    df["split"] = df["block"].map({"b1": "train", "b2": "val", "b3": "test"})
    got = drop_rejected(df).set_index("roof_id")
    assert pd.isna(got.loc["kakuma:1", "drop"]) and pd.isna(got.loc["kakuma:5", "drop"])
    assert got.loc["kakuma:2", "drop"] == got.loc["kakuma:3", "drop"] == "rejected by the class review (step 8)"
    assert pd.isna(got.loc["kakuma:4", "drop"]) and not got.loc["kakuma:4", "clean"]


def test_cap_keeps_other_classes():
    rows = [(f"k:{i}", "kakuma", "k", "metal", f"b{i}") for i in range(50)]
    rows += [(f"t:{i}", "kakuma", "k", "thatch", f"b{i}") for i in range(5)]
    df = cap_class(assign_groups(roofs(rows)), cap=10)
    live = df[df["drop"].isna()]
    assert (live["cls_final"] == "metal").sum() == 10
    assert (live["cls_final"] == "thatch").sum() == 5


def test_split_never_shares_a_block():
    rows = [(f"n:{i}", "nacala", "a", ["metal_sheet", "thatch", "asbestos"][i % 3], f"b{i // 7}")
            for i in range(2100)]
    df = split_blocks(assign_groups(roofs(rows)))
    assert df.groupby("split_block")["split"].nunique().max() == 1
    share = df["split"].value_counts(normalize=True)
    assert share["test"] == pytest.approx(0.15, abs=0.04) and share["val"] == pytest.approx(0.10, abs=0.04)
    assert set(df.loc[df["split"] == "test", "cls_final"]) == {"metal", "thatch", "other"}


def test_test_groups_are_test_only():
    df = split_blocks(assign_groups(roofs([("oc_acc:x:1", "oc_acc", "acc_x", "metal", "b1")])))
    assert df["split"].iloc[0] == "test"


def test_roof_tiles_cover_the_roof():
    # 10 m square roof near the equator: z19 tiles are about 76 m, z20 about 38 m
    lon, lat = 34.85, 3.74
    d = 10 / 111_320
    tiles19, _ = roof_tiles(box(lon, lat, lon + d, lat + d), lat, 19)
    tiles20, _ = roof_tiles(box(lon, lat, lon + d, lat + d), lat, 20)
    assert 1 <= len(tiles19) <= 4 and 1 <= len(tiles20) <= 4


def src_context_window(geom, zoom, min_side=24.0, scale=1.6, context=1.25):
    """fair_rooftop.window.crop_window of the context window as experiments/extract_crops.py cuts it:
    bounds of the Mercator geometry, latitude of the lon/lat bounding-box centre, side times `context`."""
    minx, miny, maxx, maxy = to_mercator(geom).bounds
    lat = (geom.bounds[1] + geom.bounds[3]) / 2
    side = max(min_side * context / math.cos(math.radians(lat)), scale * context * max(maxx - minx, maxy - miny))
    res = resolution(zoom)
    size = int(math.ceil(side / res))
    px0 = int(math.floor(((minx + maxx) / 2 + ORIGIN) / res - size / 2))
    py0 = int(math.floor((ORIGIN - (miny + maxy) / 2) / res - size / 2))
    return px0, py0, size


def test_roof_tiles_cover_the_context_window_across_a_tile_edge():
    # a 2 m roof centred 210 px into a z19 tile: its crop window (24 m, about 80 px) ends inside the tile,
    # its context window (x 1.25, about 100 px) reaches into the east neighbour, which must be exported too
    zoom, lat = 19, -14.54
    res = resolution(zoom)
    tx, ty = tile_of(40.68, lat, zoom)
    cx = (tx * TILE_SIZE + 210) * res - ORIGIN
    cy = ORIGIN - (ty * TILE_SIZE + 128) * res
    to_lonlat = Transformer.from_crs(3857, 4326, always_xy=True).transform
    lon0, lat0 = to_lonlat(cx - 1, cy - 1)
    lon1, lat1 = to_lonlat(cx + 1, cy + 1)
    geom = box(lon0, lat0, lon1, lat1)
    roof_lat = geom.centroid.y  # step 9 passes the centroid latitude of the roof index

    base, _ = roof_tiles(geom, roof_lat, zoom, context=1.0)
    assert base == [(tx, ty)]
    tiles, _ = roof_tiles(geom, roof_lat, zoom)
    assert (tx + 1, ty) in tiles
    px0, py0, size = src_context_window(geom, zoom)
    needed = {(x, y) for y in range(py0 // TILE_SIZE, (py0 + size - 1) // TILE_SIZE + 1)
              for x in range(px0 // TILE_SIZE, (px0 + size - 1) // TILE_SIZE + 1)}
    assert needed <= set(tiles)


def test_roof_tiles_cover_the_src_context_window():
    # the plan's latitude (centroid) differs from fair_rooftop's (bounding-box centre) for an L-shaped roof;
    # the tile set must still cover the context window fair_rooftop cuts, wherever the roof sits on the grid
    zoom = 20
    m = 1 / 111_320
    for i in range(200):
        lon, lat = 40.68 + i * 7.3 * m, -14.54 + i * 3.1 * m
        geom = Polygon([(lon, lat), (lon + 12 * m, lat), (lon + 12 * m, lat + 3 * m), (lon + 3 * m, lat + 3 * m),
                        (lon + 3 * m, lat + 12 * m), (lon, lat + 12 * m)])
        tiles, _ = roof_tiles(geom, geom.centroid.y, zoom)
        px0, py0, size = src_context_window(geom, zoom)
        needed = {(x, y) for y in range(py0 // TILE_SIZE, (py0 + size - 1) // TILE_SIZE + 1)
                  for x in range(px0 // TILE_SIZE, (px0 + size - 1) // TILE_SIZE + 1)}
        assert needed <= set(tiles), i


def test_split_with_one_dominant_block():
    # like Kampala: one block holds 40% of the roofs (all metal); small blocks mix metal and tiles
    rows = [(f"k:{i}", "oc_kam", "kam", "metal", "big") for i in range(800)]
    rows += [(f"k:s{i}", "oc_kam", "kam", ["metal", "tiles"][i % 2], f"b{i // 12}") for i in range(1200)]
    df = split_blocks(assign_groups(roofs(rows)))
    assert set(df.loc[df["block"] == "big", "split"]) == {"train"}  # the big block does not swamp test
    tiles = df[df["cls_final"] == "tiles"]["split"].value_counts(normalize=True)
    assert tiles["test"] == pytest.approx(0.15, abs=0.02) and tiles["val"] == pytest.approx(0.10, abs=0.02)


def test_split_is_one_per_block_across_datasets():
    # Nacala and Kampala imagery over the same blocks, with different class mixes per source: a block
    # gets one split whichever dataset a roof comes from. A block holding a test-only roof (Accra) is test.
    rows = [(f"n:{i}", "nacala", "a", ["metal", "thatch"][i % 2], f"b{i // 10}") for i in range(400)]
    rows += [(f"k:{i}", "oc_kam", "kam", ["metal", "tiles", "metal"][i % 3], f"b{(i * 7) % 40}") for i in range(400)]
    rows += [(f"h:{i}", "hot", "h", "metal", f"b{i % 40}") for i in range(80)]
    rows += [("oc_acc:x:1", "oc_acc", "acc_x", "metal", "b3")]
    df = split_blocks(assign_groups(roofs(rows)))
    assert df.groupby("split_block")["split"].nunique().max() == 1
    assert set(df.loc[df["block"] == "b3", "split"]) == {"test"}
    for dataset in ("nacala", "oc_kam"):
        share = df.loc[df["dataset"] == dataset, "split"].value_counts(normalize=True)
        assert share["test"] == pytest.approx(0.15, abs=0.08) and share["val"] == pytest.approx(0.10, abs=0.08)


def test_val_is_filled_when_test_only_blocks_overfill_test():
    # 24 of 40 blocks of a training city also hold a test-only roof, so 60% of its tiles are forced into
    # test (target 15%). Train and val share what is left 75:10; val must not end up empty.
    rows = [(f"k:{i}", "oc_kam", "kam", "tiles", f"b{i // 10}") for i in range(400)]
    rows += [(f"oc_acc:x:{b}", "oc_acc", "acc_x", "metal", f"b{b}") for b in range(24)]
    df = split_blocks(assign_groups(roofs(rows)))
    n = df.loc[df["dataset"] == "oc_kam", "split"].value_counts()
    assert n["test"] == 240
    assert n["val"] == pytest.approx(160 * 0.10 / 0.85, abs=10)


def test_roof_whose_window_crosses_into_another_split_is_dropped():
    # 40 z17 blocks side by side; each holds roofs at its centre and one roof 4 m inside its east edge,
    # whose crop and context window (at least 24 m x 1.25) reach into the next block.
    zoom, lat = 17, 3.7
    x0, _ = tile_of(34.0, lat, zoom)
    m = 1 / 111_320  # about a metre in degrees near the equator
    rows = []
    for b in range(40):
        west, east = [(x0 + b + k) / 2 ** zoom * 360 - 180 for k in (0, 1)]
        for i in range(10):
            lon = (west + east) / 2 + (i - 5) * 3 * m
            rows.append((f"n:{b}:{i}", "nacala", "a", ["metal", "thatch"][(b + i) % 2], box(lon, lat, lon + 2 * m, lat + 2 * m)))
        lon = east - 4 * m
        rows.append((f"n:{b}:edge", "nacala", "a", "metal", box(lon - 3 * m, lat, lon + 3 * m, lat + 6 * m)))
    df = pd.DataFrame(rows, columns=["roof_id", "dataset", "site", "class_raw", "geometry"])
    df["lon"] = [g.centroid.x for g in df["geometry"]]
    df["lat"] = [g.centroid.y for g in df["geometry"]]
    df = split_blocks(assign_groups(df)).set_index("roof_id")
    block_split = [df.loc[f"n:{b}:0", "split"] for b in range(40)]
    assert len(set(block_split)) == 3
    assert df.loc[~df.index.str.endswith("edge"), "drop"].isna().all()
    for b in range(39):
        edge = df.loc[f"n:{b}:edge"]
        if block_split[b] == block_split[b + 1]:
            assert pd.isna(edge["drop"])
        else:
            assert edge["drop"].startswith("crop window reaches a block in another split")


def export_roofs():
    """roofs_final-like rows: two blocks in base/train share tile (19, 1, 1); one block in base/val."""
    return pd.DataFrame({
        "roof_id": ["a", "b", "c"],
        "group": ["base", "base", "base"],
        "split": ["train", "train", "val"],
        "block": ["17/1/1", "17/1/2", "17/9/9"],
        "tiles_z19": [json.dumps([[1, 1], [2, 1]]), json.dumps([[1, 1], [3, 1]]), json.dumps([[1, 1]])],
    })


def test_export_units_one_owner_per_tile():
    units = {(g, s, b): owned for g, s, b, owned in export_units(export_roofs(), [19])}
    assert set(units) == {("base", "train", "17/1/1"), ("base", "train", "17/1/2"), ("base", "val", "17/9/9")}
    assert units[("base", "train", "17/1/1")] == {(19, 1, 1): [0, 1], (19, 2, 1): [0]}
    assert units[("base", "train", "17/1/2")] == {(19, 3, 1): [1]}
    assert units[("base", "val", "17/9/9")] == {(19, 1, 1): [2]}


def test_blocks_without_stats_lists_unwritten_blocks(tmp_path):
    units = export_units(export_roofs(), [19])
    write_block_stats(part_path(tmp_path, "base", "train", "17/1/1"), [("a", 19, 10, 10)], [])
    # chips and .empty.json of a block that died before its stats were written do not count
    part_path(tmp_path, "base", "val", "17/9/9").parent.mkdir(parents=True, exist_ok=True)
    part_path(tmp_path, "base", "val", "17/9/9").with_suffix(".empty.json").write_text("[]")
    assert blocks_without_stats(tmp_path, units) == [("base", "train", "17/1/2"), ("base", "val", "17/9/9")]


def test_write_block_stats_is_atomic(tmp_path, monkeypatch):
    out = part_path(tmp_path, "base", "train", "17/1/1")
    write_block_stats(out, [("a", 19, 10, 8)], [[19, 2, 1]])
    assert pd.read_parquet(out)["valid_px"].tolist() == [8]
    assert json.loads(out.with_suffix(".empty.json").read_text()) == [[19, 2, 1]]

    def crash(self, path, *a, **k):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", crash)
    with pytest.raises(OSError):
        write_block_stats(out, [("a", 19, 10, 10)], [])
    assert pd.read_parquet(out)["valid_px"].tolist() == [8]  # the committed file is untouched
    out.unlink()
    with pytest.raises(OSError):
        write_block_stats(out, [("a", 19, 10, 10)], [])
    assert not out.exists()  # a crash never leaves a stats file that looks complete
    assert [p.name for p in out.parent.iterdir()] == [out.with_suffix(".empty.json").name]
