import csv
import json

import numpy as np
import pytest
import rasterio

from experiments import serve_check
from fair_rooftop.params import CLASSES
from fair_rooftop.serve import predict_session
from tests.test_serve import LinearSession
from tests.toydata import TOY_ROOFS, write_training_set


@pytest.fixture
def split(tmp_path):
    return write_training_set(tmp_path / "ts", "hot", "test")


def eval_csv(path, split, work, change=None):
    """What `run eval` writes, taken from the serving code; `change` edits one roof's row."""
    rows = {r["roof_id"]: {"roof_id": r["roof_id"], "true": r["roof_material"]} for r in TOY_ROOFS}
    buildings = serve_check.labelled_buildings(split)
    for z in (19, 20):
        chips = serve_check.link_chips(split / "oam", z, work / f"make-{z}")
        for f in predict_session(LinearSession(), chips, buildings, threshold=0.0)["features"]:
            p = f["properties"]
            rows[p["osm_id"]] |= {f"pred_z{z}": CLASSES[p["roof_material"]], f"conf_z{z}": p["confidence"]}
    for roof_id, new in (change or {}).items():
        rows[roof_id] |= new
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(next(iter(rows.values()))))
        w.writeheader()
        w.writerows(rows.values())
    return path


def test_same_answers_as_the_evaluation(split, tmp_path):
    ref = eval_csv(tmp_path / "ref.csv", split, tmp_path)
    out = serve_check.check_split(LinearSession(), split, ref, tmp_path / "work")
    for z in ("19", "20"):
        assert out[z]["roofs"] == out[z]["served"] == out[z]["same_class"] == len(TOY_ROOFS)
        assert out[z]["max_confidence_gap"] < 1e-3
    with open(ref, newline="") as f:
        rows = list(csv.DictReader(f))
    for z in ("19", "20"):
        assert out[z]["accuracy"] == sum(r[f"pred_z{z}"] == r["true"] for r in rows) / len(rows)


def test_a_different_answer_is_reported(split, tmp_path):
    ref = eval_csv(tmp_path / "ref.csv", split, tmp_path)
    with open(ref, newline="") as f:
        was = next(r for r in csv.DictReader(f) if r["roof_id"] == "toy-3")["pred_z19"]
    other = next(c for c in CLASSES if c != was)
    ref = eval_csv(tmp_path / "ref2.csv", split, tmp_path / "b", {"toy-3": {"pred_z19": other}})
    out = serve_check.check_split(LinearSession(), split, ref, tmp_path / "work")
    assert out["19"]["same_class"] == len(TOY_ROOFS) - 1 and out["19"]["different"] == ["toy-3"]
    assert out["20"]["same_class"] == len(TOY_ROOFS)


def test_link_chips_keeps_one_zoom(split, tmp_path):
    folder = serve_check.link_chips(split / "oam", 19, tmp_path / "z19")
    names = [p.name for p in folder.iterdir()]
    assert names and all(n.endswith("-19.tif") for n in names)


def test_unpacked_sample_chips_have_the_images_pixels(tmp_path):
    from pathlib import Path

    sample = Path(__file__).parents[2] / "sample"
    chips = serve_check.unpack_sample(sample / "image.tif", 19, tmp_path / "chips", nearest=25)
    files = sorted(chips.glob("*.tif"))
    assert len(files) == 25
    with rasterio.open(sample / "image.tif") as src, rasterio.open(files[0]) as chip:
        win = rasterio.windows.from_bounds(*chip.bounds, src.transform)
        want = src.read(window=win.round_offsets().round_lengths())
        got = chip.read()
        assert chip.crs == src.crs
        _, x, y, _ = files[0].stem.split("-")
        assert rasterio.transform.array_bounds(256, 256, chip.transform) == pytest.approx(chip.bounds)
        assert np.array_equal(got, want)
        assert int(x) > 0 and int(y) > 0


def test_labelled_buildings_carry_the_roof_id(split):
    buildings = serve_check.labelled_buildings(split)
    assert [f["properties"]["osm_id"] for f in buildings["features"]] == [r["roof_id"] for r in TOY_ROOFS]
    assert json.dumps(buildings)
