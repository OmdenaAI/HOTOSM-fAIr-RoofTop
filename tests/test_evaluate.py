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


def counts(pairs):
    from fair_rooftop.evaluate import roof_counts

    y_true, y_pred = zip(*pairs, strict=True)
    return roof_counts(np.array(y_true), np.array(y_pred))


def test_scores_from_counts_are_the_scores_of_the_report():
    from fair_rooftop.evaluate import scores_from_counts

    rng = np.random.default_rng(3)
    y_true, y_pred = rng.integers(0, 3, 50), rng.integers(0, 5, 50)
    parts = [counts(list(zip(y_true[i::4], y_pred[i::4], strict=True))) for i in range(4)]
    summed = {k: sum(p[k] for p in parts) for k in parts[0]}
    rep = report(y_true, y_pred)
    got = scores_from_counts(summed)
    assert set(got) == {"accuracy", "macro_f1", "metal_f1", "concrete_f1", "tiles_f1"}  # the classes present
    assert got["accuracy"] == pytest.approx(rep["accuracy"])
    assert got["macro_f1"] == pytest.approx(rep["macro_f1"])
    assert got["tiles_f1"] == pytest.approx(rep["classes"]["tiles"]["f1"])


def test_counts_of_different_chips_have_the_same_keys():
    assert counts([(0, 0)]).keys() == counts([(5, 1)]).keys()  # HOT's sum_counts adds them key by key
    assert all(type(v) is int for v in counts([(0, 0)]).values())


def test_no_roofs_cannot_be_scored():
    from fair_rooftop.evaluate import roof_counts, scores_from_counts

    with pytest.raises(ValueError, match="no roofs"):
        scores_from_counts(roof_counts(np.zeros(0, int), np.zeros(0, int)))


def tuned(train, val):
    """`train` and `val` are lists of (confidence, right, how many such roofs)."""
    from fair_rooftop.evaluate import tune_threshold

    def arrays(rows):
        n = [r[2] for r in rows]
        return np.repeat([r[0] for r in rows], n), np.repeat([r[1] for r in rows], n).astype(bool)

    return tune_threshold(*arrays(train), *arrays(val))


SURE = (0.95, True, 90)


def test_threshold_rises_past_answers_that_are_mostly_wrong():
    wrong = [SURE, (0.57, False, 9), (0.57, True, 1)]
    assert tuned(wrong, wrong)["threshold"] == 0.6


def test_threshold_falls_to_keep_answers_that_are_mostly_right():
    right = [SURE, (0.42, True, 9), (0.42, False, 1)]
    assert tuned(right, right)["threshold"] == 0.4


def test_equal_thresholds_give_the_one_nearest_the_default():
    sure = [SURE]
    got = tuned(sure, sure)
    assert got["threshold"] == 0.5 and got["train_best"] == 0.5


def test_a_gain_that_chance_can_give_is_refused():
    train = [SURE, (0.42, True, 9)]
    assert tuned(train, [SURE, (0.42, True, 1)])["threshold"] == 0.5  # one roof
    assert tuned(train, [SURE, (0.42, True, 2)])["threshold"] == 0.4  # two roofs, both right
    # 100 answers change and 10 more are right than wrong: as much as tossing a coin can give
    assert tuned(train, [SURE, (0.42, True, 55), (0.42, False, 45)])["threshold"] == 0.5
    assert tuned(train, [SURE, (0.42, True, 60), (0.42, False, 40)])["threshold"] == 0.4


def test_a_higher_threshold_must_still_answer_most_roofs():
    wrong = [(0.95, True, 80), (0.57, False, 20)]
    got = tuned(wrong, wrong)
    assert (got["train_best"], got["threshold"]) == (0.6, 0.5)  # it would answer 80 %


def test_tuning_reports_both_scores():
    got = tuned([SURE, (0.42, True, 10)], [SURE, (0.42, True, 10)])
    assert got == {
        "threshold": 0.4,
        "train_best": 0.4,
        "val_score": pytest.approx(1.0),
        "val_score_default": pytest.approx(0.9),
        "val_answered": pytest.approx(1.0),
    }
