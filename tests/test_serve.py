"""Serving: chips + building footprints -> one material per building (design doc §10)."""

import copy
import json
import logging

import numpy as np
import pytest

from fair_rooftop.params import CLASSES, GRID
from fair_rooftop.postprocess import pool_logits, softmax
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.serve import predict_session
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
from tests.toydata import TOY_ROOFS, chip_pixels, roof_windows, square, write_chip, write_training_set

RNG = np.random.default_rng(0)
W_CLS = RNG.normal(size=(len(CLASSES), 3)).astype(np.float32)
W_TOK = RNG.normal(size=(len(CLASSES), 3)).astype(np.float32)


class LinearSession:
    """An onnxruntime stand-in with the exported graph's input and outputs: a fixed linear model of the mean
    colour of the image (cls) and of each patch (tokens), so its answer depends on the pixels it is given."""

    def __init__(self):
        self.batches = []

    def run(self, names, feeds):
        assert names == ["cls_logits", "token_logits"]
        x = feeds["image"]
        assert x.dtype == np.float32
        self.batches.append(len(x))
        n, c, h, _ = x.shape
        p = h // GRID
        patches = x.reshape(n, c, GRID, p, GRID, p).mean((3, 5))
        return [x.mean((2, 3)) @ W_CLS.T, np.einsum("ncij,kc->nkij", patches, W_TOK)]


class LabelSession:
    """An onnxruntime stand-in that answers `labels` in order, one per building, whatever the pixels are."""

    def __init__(self, labels):
        self.logits = 10 * np.eye(len(CLASSES), dtype=np.float32)[labels]

    def run(self, names, feeds):
        n = len(feeds["image"])
        cls, self.logits = self.logits[:n], self.logits[n:]
        return [cls, np.zeros((n, len(CLASSES), GRID, GRID), np.float32)]


def buildings(roofs=TOY_ROOFS):
    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"osm_id": 100 + i, "name": "x"}, "geometry": r["geometry"]}
            for i, r in enumerate(roofs)
        ],
    }


@pytest.fixture
def chips(tmp_path):
    """{zoom: chip folder}: a fAIr request holds the chips of one zoom."""
    oam = write_training_set(tmp_path, "base", "train") / "oam"
    folders = {}
    for z in (19, 20):
        folders[z] = tmp_path / f"z{z}"
        folders[z].mkdir()
        for path in oam.glob(f"OAM-*-{z}.tif"):
            path.rename(folders[z] / path.name)
    return folders


@pytest.mark.parametrize("zoom", [19, 20])
def test_each_building_gets_the_training_pipeline_answer(chips, zoom):
    session = LinearSession()
    out = predict_session(session, chips[zoom], buildings(), threshold=0.0)

    index = chip_index(chips[zoom])
    assert [f["properties"]["osm_id"] for f in out["features"]] == [100 + i for i in range(len(TOY_ROOFS))]
    for feature, roof in zip(out["features"], TOY_ROOFS, strict=True):
        merc = to_mercator(roof["geometry"])
        win = crop_window(bounds(merc), bbox_center_lat(roof["geometry"]), zoom)
        image = to_input(mosaic(win, index)[0])[None]
        cls, tok = LinearSession().run(["cls_logits", "token_logits"], {"image": image})
        probs = softmax(pool_logits(cls, tok, roof_weights(roof_mask(merc, win))[None]))[0]
        assert feature["properties"]["roof_material"] == int(probs.argmax())
        assert feature["properties"]["confidence"] == pytest.approx(float(probs.max()), abs=1e-4)
        assert feature["geometry"] == roof["geometry"]


def test_roof_material_is_the_class_number(chips):
    session = LabelSession([CLASSES.index(r["roof_material"]) for r in TOY_ROOFS])
    out = predict_session(session, chips[20], buildings())
    for feature, roof in zip(out["features"], TOY_ROOFS, strict=True):
        p = feature["properties"]
        assert type(p["roof_material"]) is int
        assert CLASSES[p["roof_material"]] == roof["roof_material"]
    assert json.loads(json.dumps(out)) == out


def test_output_has_only_the_agreed_properties(chips):
    out = predict_session(LinearSession(), chips[20], buildings(), threshold=0.0)
    assert out["type"] == "FeatureCollection"
    assert all(set(f["properties"]) == {"roof_material", "confidence", "osm_id"} for f in out["features"])


def test_osm_id_is_null_when_the_input_has_none(chips):
    given = buildings(TOY_ROOFS[:1])
    given["features"][0]["properties"] = None
    out = predict_session(LinearSession(), chips[20], given, threshold=0.0)
    assert out["features"][0]["properties"]["osm_id"] is None


def test_buildings_below_the_threshold_are_left_out(chips):
    everything = predict_session(LinearSession(), chips[20], buildings(), threshold=0.0)["features"]
    conf = sorted(f["properties"]["confidence"] for f in everything)
    cut = (conf[3] + conf[4]) / 2
    kept = predict_session(LinearSession(), chips[20], buildings(), threshold=cut)["features"]
    assert kept == [f for f in everything if f["properties"]["confidence"] > cut]
    assert len(kept) == 4


def test_default_threshold_is_the_one_chosen_on_base_val(chips):
    everything = predict_session(LinearSession(), chips[20], buildings(), threshold=0.0)["features"]
    kept = predict_session(LinearSession(), chips[20], buildings())["features"]
    assert kept == [f for f in everything if f["properties"]["confidence"] >= 0.5]
    assert 0 < len(kept) < len(everything)


def test_building_without_enough_imagery_never_reaches_the_model(chips):
    corner = TOY_ROOFS[2]  # straddles four z20 tiles, so losing one leaves about 75 % of the roof
    x, y = window_tiles(roof_windows(corner)[20])[0]
    (chips[20] / f"OAM-{x}-{y}-20.tif").unlink()
    session = LinearSession()
    out = predict_session(session, chips[20], buildings(), threshold=0.0)
    assert 102 not in [f["properties"]["osm_id"] for f in out["features"]]
    assert sum(session.batches) == len(TOY_ROOFS) - 1


def test_model_runs_in_batches_of_at_most_16_and_keeps_the_order(chips):
    many = buildings(TOY_ROOFS * 5)
    session = LinearSession()
    out = predict_session(session, chips[20], many, threshold=0.0)
    assert session.batches == [16, 16, 8]
    assert [f["properties"]["osm_id"] for f in out["features"]] == [100 + i for i in range(40)]


def test_features_that_are_not_polygons_are_skipped(chips):
    given = buildings(TOY_ROOFS[:1])
    point = {"type": "Point", "coordinates": [36.8, -1.28]}
    empty = {"type": "Polygon", "coordinates": []}
    for geometry in (point, None, empty):
        given["features"].insert(0, {"type": "Feature", "properties": {}, "geometry": geometry})
    out = predict_session(LinearSession(), chips[20], given, threshold=0.0)
    assert [f["properties"]["osm_id"] for f in out["features"]] == [100]


def test_no_building_on_the_imagery_gives_an_empty_collection(chips):
    far = {"geometry": {"type": "Polygon", "coordinates": [square(10.0, 45.0, 10)]}}
    session = LinearSession()
    for given in (buildings([]), buildings([far])):
        out = predict_session(session, chips[20], given, threshold=0.0)
        assert out == {"type": "FeatureCollection", "features": []}
    assert session.batches == []


def test_input_buildings_are_not_changed(chips):
    given = buildings()
    before = copy.deepcopy(given)
    predict_session(LinearSession(), chips[20], given, threshold=0.0)
    assert given == before


def test_chips_must_be_one_zoom(chips, tmp_path):
    with pytest.raises(ValueError, match="no OAM"):
        (tmp_path / "empty").mkdir()
        predict_session(LinearSession(), tmp_path / "empty", buildings(), threshold=0.0)
    path = next(chips[19].iterdir())
    path.rename(chips[20] / path.name)
    with pytest.raises(ValueError, match="one zoom"):
        predict_session(LinearSession(), chips[20], buildings(), threshold=0.0)


def test_zoom_18_warns(tmp_path, caplog):
    for roof in TOY_ROOFS:
        geom = roof["geometry"]
        win = crop_window(bounds(to_mercator(geom)), bbox_center_lat(geom), 18)
        for x, y in window_tiles(win):
            write_chip(tmp_path / f"OAM-{x}-{y}-18.tif", chip_pixels(18, x, y), x, y, 18)
    with caplog.at_level(logging.WARNING):
        out = predict_session(LinearSession(), tmp_path, buildings(), threshold=0.0)
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "zoom 18" in caplog.text and "use zoom 19 or 20 chips" in caplog.text
    assert [f["properties"]["osm_id"] for f in out["features"]] == [100 + i for i in range(len(TOY_ROOFS))]


@pytest.mark.parametrize("zoom", [19, 20])
def test_training_zooms_do_not_warn(chips, caplog, zoom):
    predict_session(LinearSession(), chips[zoom], buildings(), threshold=0.0)
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_zoom_17_is_refused(tmp_path):
    (tmp_path / "OAM-1-1-17.tif").touch()
    with pytest.raises(ValueError, match=r"zoom 17 .*\(18, 19, 20\)"):
        predict_session(LinearSession(), tmp_path, buildings(), threshold=0.0)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_threshold_must_be_a_probability(chips, bad):
    with pytest.raises(ValueError, match="threshold"):
        predict_session(LinearSession(), chips[20], buildings(), threshold=bad)
