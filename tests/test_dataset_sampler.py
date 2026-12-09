import numpy as np

from fair_rooftop.dataset import plan_epoch

LABELS = np.array([0] * 900 + [1] * 100)


def test_plan_is_pure():
    a = plan_epoch(LABELS, 500, seed=42, epoch=3)
    assert a.shape == (500, 2) and a.dtype == np.int64
    np.testing.assert_array_equal(a, plan_epoch(LABELS, 500, seed=42, epoch=3))
    assert not np.array_equal(a, plan_epoch(LABELS, 500, seed=42, epoch=4))
    assert not np.array_equal(a, plan_epoch(LABELS, 500, seed=7, epoch=3))


def test_class_shares_follow_inverse_sqrt():
    plan = plan_epoch(LABELS, 200_000, seed=0, epoch=0)
    share = (LABELS[plan[:, 0]] == 1).mean()
    want = (100 * 100**-0.5) / (900 * 900**-0.5 + 100 * 100**-0.5)
    assert abs(share - want) < 0.01


def test_zoom_split_even():
    plan = plan_epoch(LABELS, 200_000, seed=0, epoch=0)
    assert set(np.unique(plan[:, 1])) == {19, 20}
    assert abs((plan[:, 1] == 19).mean() - 0.5) < 0.01
