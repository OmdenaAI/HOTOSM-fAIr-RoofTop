import json
import logging

import numpy as np
import pytest
from torch.utils.data import DataLoader, Subset

from experiments import fair_area
from fair_rooftop import train as train_mod
from fair_rooftop.evaluate import merc_block
from fair_rooftop.model import RoofClassifier
from fair_rooftop.params import CLASSES
from fair_rooftop.train import save_checkpoint
from fair_rooftop.window import (
    _read_chip,
    bbox_center_lat,
    bounds,
    chip_index,
    chip_tile,
    crop_window,
    to_mercator,
    window_tiles,
)
from tests.toydata import chip_pixels, square, tile_corner_lonlat

gpd = pytest.importorskip("geopandas")
pd = pytest.importorskip("pandas")
shape = pytest.importorskip("shapely.geometry").shape

SITE = "nairobi"
MEET = tile_corner_lonlat(36.8020, -1.2800, zoom=18)  # where four blocks meet


def blocks_of(features):
    return sorted({merc_block(bounds(to_mercator(f["geometry"])), 18) for f in features})


def toy_roofs(split):
    """Rows of a step-9 roof table: six small roofs in each block around MEET, metal and concrete by turns."""
    rows = []
    for b in range(4):
        for k in range(6):
            lon = MEET[0] + (1 if b % 2 else -1) * (0.0001 + 0.00015 * k)
            lat = MEET[1] + (1 if b // 2 else -1) * 0.0003
            geometry = shape({"type": "Polygon", "coordinates": [square(lon, lat, 6)]})
            geom = geometry.__geo_interface__
            win = crop_window(bounds(to_mercator(geom)), bbox_center_lat(geom), 19)
            rows.append(
                {
                    "roof_id": f"{split}-{b}-{k}",
                    "group": "hot",
                    "site": SITE,
                    "split": split,
                    "block": f"16/{b}/0",
                    "cls_final": CLASSES[k % 2],
                    "tiles_z19": json.dumps(window_tiles(win)),
                    "geometry": geometry,
                }
            )
    return rows


@pytest.fixture
def roofs():
    return gpd.GeoDataFrame(toy_roofs("train") + toy_roofs("test"), crs=4326)


def test_the_chips_of_a_block_are_its_four_zoom_19_tiles():
    assert fair_area.block_tiles(["18/10/20", "18/11/20"]) == {
        (20, 40), (20, 41), (21, 40), (21, 41), (22, 40), (22, 41), (23, 40), (23, 41),
    }  # fmt: skip


def test_features_are_the_hot_roofs_of_one_site_and_split_with_class_numbers(roofs):
    other = roofs.iloc[:1].assign(site="stellenbosch")
    features = fair_area.site_features(pd.concat([roofs, other]), SITE, "train")
    assert len(features) == 24
    assert {f["properties"]["label"] for f in features} == {0, 1}
    json.dumps(features)  # plain Python values, as in a GeoJSON file


def test_roofs_are_counted_on_the_chip_that_holds_their_centre(roofs):
    features = fair_area.site_features(roofs, SITE, "train")
    names = {fair_area.chip_name(*xy) for xy in fair_area.block_tiles(blocks_of(features))}
    assert fair_area.count_roofs(features, names) == 24
    assert fair_area.count_roofs(features, set()) == 0


def test_a_written_chip_is_what_the_library_reads(tmp_path):
    rgb = chip_pixels(19, 5, 7)
    rgb[:10] = 0  # tiles have no mask: black is missing imagery
    fair_area.write_chip(tmp_path, 5, 7, rgb)
    (path,) = chip_index(tmp_path).values()
    assert chip_tile(path.name) == (19, 5, 7)
    read, valid = _read_chip(path)
    assert np.array_equal(read, rgb)
    assert not valid[:10].any() and valid[10:].all()


def test_chips_on_disk_are_not_fetched_again_and_a_missing_tile_leaves_no_chip(tmp_path, monkeypatch):
    asked = []

    def fetch(url):
        asked.append(url)
        return None if url.endswith("/6") else chip_pixels(19, 5, 7)

    monkeypatch.setattr(fair_area, "fetch_tile", fetch)
    for _ in range(2):
        fair_area.fetch_chips(SITE, {(5, 6), (5, 7)}, tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["OAM-5-7-19.tif"]
    assert sorted(u[-7:] for u in asked) == ["/19/5/6", "/19/5/6", "/19/5/7"]


def test_one_area_runs_from_tiles_to_scores(roofs, tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)  # as main does
    monkeypatch.setattr(fair_area, "fetch_tile", lambda url: chip_pixels(*map(int, url.split("/")[-3:])))
    monkeypatch.setattr(train_mod, "DataLoader", lambda data, **kw: DataLoader(Subset(data, range(4)), **kw))
    monkeypatch.setattr(fair_area, "N_BOOT", 5)
    monkeypatch.setattr(fair_area, "MIN_SUPPORT", 5)
    weights = tmp_path / "base.pt"
    model = RoofClassifier(pretrained=False)
    save_checkpoint({"model": model.state_dict(), "config": {"pretrained": False}, "epoch": 0}, weights)
    features = fair_area.site_features(roofs, SITE, "train")
    blocks = blocks_of(features)
    patch = {"site": SITE, "train": {"blocks": blocks[:3]}, "val": {"blocks": blocks[3:]}}
    settings = fair_area.Settings(epochs=1, batch_size=4, learning_rate=3e-4, val_ratio=0.25, seed=0)

    def run():
        return fair_area.run_area("toy", patch, roofs, weights, tmp_path / "out", settings, "cpu")

    row = run()
    assert row["labelled"] == 24 and row["split"] == {"train": 18, "val": 6}
    assert row["kept"]["val"] == 6 and 0 < row["kept"]["train"] < 18  # some reach the validation chips
    assert row["test"]["roofs"] == 24
    assert {name: set(by_model) for name, by_model in row["scores"].items()} == {
        "val": {"base", "tuned"},
        "test": {"base", "tuned"},
    }
    (folder,) = (tmp_path / "out" / "runs").iterdir()
    assert (folder / "best.pt").exists() and not (folder / "last.pt").exists()
    assert "too close to the validation area" in (folder / "run.log").read_text()
    assert "| toy | e1-b4-lr0.0003-v0.25-s0 | 24 | 18/6 |" in fair_area.markdown([row])

    monkeypatch.setattr(fair_area, "finetune", None)
    assert run() == row  # a finished run is read, not repeated
