import pandas as pd
import pytest
from shapely.geometry import box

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
