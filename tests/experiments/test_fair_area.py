import http.client
import io
import json
import logging

import numpy as np
import pytest
import torch
from PIL import Image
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


def test_a_download_that_breaks_off_is_asked_for_again(monkeypatch):
    png = io.BytesIO()
    Image.fromarray(chip_pixels(19, 5, 7)).save(png, "PNG")
    answers = [http.client.IncompleteRead(b""), io.BytesIO(png.getvalue())]

    def urlopen(request, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fair_area.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fair_area, "RETRY_AFTER", (0,))
    assert np.array_equal(fair_area.fetch_tile("https://example.org/19/5/7"), chip_pixels(19, 5, 7))


@pytest.fixture
def toy_run(roofs, tmp_path, monkeypatch, caplog):
    """Runs a toy area for real, with epochs of one batch of 4; `epochs` counts the epochs trained."""
    caplog.set_level(logging.INFO)  # as main does
    epochs = []

    def loader(data, **settings):
        epochs.append(1)
        return DataLoader(Subset(data, range(4)), **settings)

    monkeypatch.setattr(train_mod, "DataLoader", loader)
    monkeypatch.setattr(fair_area, "fetch_tile", lambda url: chip_pixels(*map(int, url.split("/")[-3:])))
    monkeypatch.setattr(fair_area, "N_BOOT", 5)
    monkeypatch.setattr(fair_area, "MIN_SUPPORT", 5)
    weights = tmp_path / "base.pt"
    model = RoofClassifier(pretrained=False)
    save_checkpoint({"model": model.state_dict(), "config": {"pretrained": False}, "epoch": 0}, weights)
    blocks = blocks_of(fair_area.site_features(roofs, SITE, "train"))
    patch = {"site": SITE, "train": {"blocks": blocks[:3]}, "val": {"blocks": blocks[3:]}}
    settings = fair_area.Settings(epochs=1, batch_size=4, learning_rate=3e-4, val_ratio=0.25, seed=0)

    def run():
        return fair_area.run_area("toy", patch, roofs, weights, tmp_path / "out", settings, "cpu")

    run.epochs = epochs
    run.folder = tmp_path / "out" / "runs" / "toy-e1-b4-lr0.0003-v0.25-s0"
    return run


def test_one_area_runs_from_tiles_to_scores(toy_run, monkeypatch):
    row = toy_run()
    assert row["labelled"] == 24 and row["split"] == {"train": 18, "val": 6}
    assert row["kept"]["val"] == 6 and 0 < row["kept"]["train"] < 18  # some reach the validation chips
    assert row["test"]["roofs"] == 24
    assert {name: set(by_model) for name, by_model in row["scores"].items()} == {
        "val": {"base", "tuned"},
        "test": {"base", "tuned"},
    }
    assert (toy_run.folder / "best.pt").exists() and not (toy_run.folder / "last.pt").exists()
    assert "too close to the validation area" in (toy_run.folder / "run.log").read_text()
    assert "| toy | e1-b4-lr0.0003-v0.25-s0 |" in fair_area.markdown([row])

    monkeypatch.setattr(fair_area, "finetune", None)
    assert toy_run() == row  # a finished run is read, not repeated


def test_an_unfinished_run_starts_afresh(toy_run, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(fair_area, "score_checkpoint", None)  # stops after the training
        with pytest.raises(TypeError):
            toy_run()
    assert (toy_run.folder / "last.pt").exists() and not (toy_run.folder / "result.json").exists()
    assert "stopped by TypeError" in (toy_run.folder / "run.log").read_text()
    toy_run.epochs.clear()
    toy_run()
    assert len(toy_run.epochs) == 1  # trained again, so that `seconds` and the peak cover the training


def toy_row(area, settings):
    scores = {"accuracy": 0.5, "macro_f1": 0.25}
    return {
        "area": area,
        "settings": settings._asdict(),
        "scores": {name: {"base": scores, "tuned": scores} for name in ("val", "test")},
        "test": {"accuracy_change": {"delta": 0.0, "lo": -0.1, "hi": 0.1}},
        "best_epoch": 1,
        "epochs_run": 2,
        "seconds": 90,
        "peak_gpu_mib": {"allocated": 1000.0, "reserved": 1100.0},
    }


@pytest.fixture
def toy_main(roofs, tmp_path, monkeypatch):
    """Calls main for areas a, b and c with training replaced; b runs out of memory."""

    def fake(area, patch, roofs, weights, out, run, settings, device):
        (run / "metrics.csv").write_text("epoch")
        (run / "best.pt").write_text("weights")
        if area == "b":
            raise torch.OutOfMemoryError("CUDA out of memory.\nTried to allocate")
        return toy_row(area, settings)

    monkeypatch.setattr(fair_area, "_run_area", fake)
    monkeypatch.setattr(gpd, "read_parquet", lambda path: roofs)
    patches = tmp_path / "patches.json"
    patches.write_text(json.dumps({area: {} for area in "abc"}))
    paths = [f"--patches={patches}", f"--out={tmp_path / 'out'}", f"--copy-to={tmp_path / 'drive'}"]
    return lambda *args: fair_area.main(["--roofs=r", "--weights=w", *paths, *args])


def test_a_failing_area_does_not_stop_the_next_one(toy_main, tmp_path):
    with pytest.raises(SystemExit, match="b-e10-b64-lr0.0003-v0.2-s42"):
        toy_main()
    drive = tmp_path / "drive"
    on_drive = {str(p.relative_to(drive)) for p in drive.rglob("*") if p.is_file()}
    tag = "e10-b64-lr0.0003-v0.2-s42"
    assert on_drive == {
        *(f"{area}-{tag}/{name}" for area in "ac" for name in ("result.json", "metrics.csv", "run.log")),
        *(f"b-{tag}/{name}" for name in ("metrics.csv", "run.log")),
    }  # no weights


def test_a_drive_that_fails_does_not_stop_the_runs(toy_main, tmp_path):
    (tmp_path / "drive").write_text("a file, not a folder")
    toy_main("--areas", "a", "c")
    assert len(list((tmp_path / "out" / "runs").glob("*/result.json"))) == 2


def test_the_report_ends_with_the_runs_that_are_missing(toy_main, tmp_path, capsys):
    with pytest.raises(SystemExit):
        toy_main()
    toy_main("--areas", "a", "--seed", "7")
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        toy_main("--report", "5")
    assert stop.value.code == 1
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" | ")[:2] for line in lines if line.startswith(("| a", "| b", "| c"))] == [
        ["| area", "settings"],
        ["| a", "e10-b64-lr0.0003-v0.2-s42"],
        ["| a", "e10-b64-lr0.0003-v0.2-s7"],
        ["| c", "e10-b64-lr0.0003-v0.2-s42"],
    ]
    assert lines[-4:] == [
        f"3 results are in {tmp_path / 'drive'}",
        "3 of 5 runs have a result",
        "MISSING b-e10-b64-lr0.0003-v0.2-s42: OutOfMemoryError: CUDA out of memory.",
        "MISSING 1 more, never started",
    ]


def test_the_report_of_a_complete_set_names_no_missing_run(toy_main, capsys):
    toy_main("--areas", "a", "c")
    with pytest.raises(SystemExit) as stop:
        toy_main("--report", "2")
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert out.endswith("2 of 2 runs have a result\n") and "MISSING" not in out
