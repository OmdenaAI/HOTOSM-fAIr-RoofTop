import numpy as np
import pytest

from fair_rooftop.evaluate import confusion, macro_f1, paired_bootstrap, per_class, report


def test_confusion_hand_example():
    cm = confusion(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]))
    assert cm.shape == (6, 6)
    assert cm[0].tolist() == [1, 1, 0, 0, 0, 0]
    assert cm[1, 1] == 1 and cm[2, 2] == 1 and cm.sum() == 4


def test_per_class_zero_denominators():
    stats = per_class(confusion(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2])))
    np.testing.assert_allclose(stats["precision"][:3], [1.0, 0.5, 1.0])
    np.testing.assert_allclose(stats["recall"][:3], [0.5, 1.0, 1.0])
    assert stats["f1"][3:].tolist() == [0.0, 0.0, 0.0]


def test_macro_f1_hand_example():
    assert macro_f1(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2])) == pytest.approx(7 / 9)


def test_macro_f1_ignores_absent_true_classes():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 5, 1, 1])
    # class 0: P 1, R 0.5 -> F1 2/3; class 1: F1 1; class 5 is absent from y_true and not averaged
    assert macro_f1(y_true, y_pred) == pytest.approx((2 / 3 + 1) / 2)


def test_report_hand_example():
    import json

    from fair_rooftop.evaluate import report

    rep = report(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]))
    json.dumps(rep)  # plain Python types only
    assert rep["n"] == 4
    assert rep["accuracy"] == pytest.approx(0.75)
    assert rep["macro_f1"] == pytest.approx(7 / 9)
    assert list(rep["classes"]) == ["metal", "concrete", "tiles", "thatch", "sheeting", "other"]
    assert rep["classes"]["metal"] == pytest.approx(
        {"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2}
    )
    assert rep["classes"]["concrete"] == pytest.approx(
        {"precision": 0.5, "recall": 1.0, "f1": 2 / 3, "support": 1}
    )
    assert rep["classes"]["thatch"]["support"] == 0
    assert rep["confusion"][0] == [1, 1, 0, 0, 0, 0]
    assert sum(map(sum, rep["confusion"])) == 4


def test_report_supported_macro_leaves_out_small_classes():
    from fair_rooftop.evaluate import report

    y_true = np.array([0] * 25 + [1] * 25 + [2] * 3)
    y_pred = np.array([0] * 25 + [1] * 20 + [0] * 5 + [1] * 3)
    rep = report(y_true, y_pred, min_support=20)
    f1 = {k: v["f1"] for k, v in rep["classes"].items()}
    assert rep["min_support"] == 20
    assert rep["small_classes"] == ["tiles"]
    assert rep["macro_f1_supported"] == pytest.approx((f1["metal"] + f1["concrete"]) / 2)
    assert rep["macro_f1"] == pytest.approx((f1["metal"] + f1["concrete"] + f1["tiles"]) / 3)


def test_block_bootstrap_perfect_predictions():
    from fair_rooftop.evaluate import block_bootstrap

    y = np.array([0, 1, 2, 0, 1, 2])
    ci = block_bootstrap(y, y, np.array(["a", "a", "b", "b", "c", "c"]), n_boot=50)
    assert ci["macro_f1"] == {"lo": 1.0, "hi": 1.0}
    assert ci["accuracy"] == {"lo": 1.0, "hi": 1.0}
    assert ci["classes"]["metal"]["f1"] == {"lo": 1.0, "hi": 1.0}


def test_block_bootstrap_resamples_whole_blocks():
    from fair_rooftop.evaluate import block_bootstrap

    # block a: 50 roofs all right; block b: 50 roofs all wrong. Drawing whole blocks gives accuracy 0, 0.5
    # or 1; drawing single roofs would give a narrow range around 0.5.
    y_true = np.zeros(100, np.int64)
    y_pred = np.r_[np.zeros(50, np.int64), np.ones(50, np.int64)]
    blocks = np.array(["a"] * 50 + ["b"] * 50)
    ci = block_bootstrap(y_true, y_pred, blocks, n_boot=400, seed=1)
    assert ci["accuracy"] == {"lo": 0.0, "hi": 1.0}
    assert ci["n_blocks"] == 2


def test_block_bootstrap_is_seeded():
    from fair_rooftop.evaluate import block_bootstrap

    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(0, 6, 300), rng.integers(0, 6, 300)
    blocks = rng.integers(0, 30, 300)
    assert block_bootstrap(y_true, y_pred, blocks, seed=3) == block_bootstrap(y_true, y_pred, blocks, seed=3)


def test_merc_block_is_the_xyz_tile_of_the_bounds_centre():
    import math

    from fair_rooftop.evaluate import merc_block
    from fair_rooftop.window import bounds, to_mercator

    lon, lat, z = 39.27, -6.81, 17
    geom = {
        "type": "Polygon",
        "coordinates": [
            [[lon, lat], [lon + 1e-5, lat], [lon + 1e-5, lat + 1e-5], [lon, lat + 1e-5], [lon, lat]]
        ],
    }
    n = 2**z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    assert merc_block(bounds(to_mercator(geom)), z) == f"{z}/{x}/{y}"


def _paired_case():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    blocks = np.repeat(np.arange(40), 10).astype(str)
    worse = np.where(rng.random(400) < 0.5, (y + 1) % 4, y)  # half wrong
    return y, worse, blocks


def test_paired_bootstrap_of_a_model_against_itself_is_zero():
    y, a, blocks = _paired_case()
    d = paired_bootstrap(y, a, a, blocks, n_boot=200)
    assert d["macro_f1"] == {"delta": 0.0, "lo": 0.0, "hi": 0.0}
    assert d["classes"]["metal"]["f1"]["delta"] == 0.0


def test_paired_bootstrap_sees_a_better_model():
    y, a, blocks = _paired_case()
    d = paired_bootstrap(y, a, y, blocks, n_boot=200)
    want = 1.0 - report(y, a)["macro_f1"]
    assert d["macro_f1"]["delta"] == pytest.approx(want)
    assert 0 < d["macro_f1"]["lo"] <= want <= d["macro_f1"]["hi"]
    assert d["accuracy"]["lo"] > 0 and d["n_blocks"] == 40
    assert d == paired_bootstrap(y, a, y, blocks, n_boot=200)
    # classes absent from y_true get no delta
    assert d["classes"]["sheeting"]["f1"] == {"delta": None, "lo": None, "hi": None}


def test_paired_bootstrap_supported_drops_small_classes():
    y, a, blocks = _paired_case()
    y = y.copy()
    y[:5] = 5  # five "other" roofs
    d = paired_bootstrap(y, a, y, blocks, n_boot=50, min_support=20)
    full = report(y, a, min_support=20)
    assert d["macro_f1_supported"]["delta"] == pytest.approx(1.0 - full["macro_f1_supported"])
