import numpy as np
import pytest

from fair_rooftop.evaluate import confusion, macro_f1, per_class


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
