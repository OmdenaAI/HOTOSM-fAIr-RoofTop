import pandas as pd
import pytest
from shapely.geometry import box

from roofstudy.geo import tile_of
from roofstudy.trainset import assign_groups, cap_class, roof_tiles, split_blocks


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
