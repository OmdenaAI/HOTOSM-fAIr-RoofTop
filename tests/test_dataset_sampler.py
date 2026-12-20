import numpy as np

from fair_rooftop.dataset import plan_epoch, plan_mixed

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


REPLAY = np.array([0] * 50 + [2] * 50 + [3] * 100)


def test_mixed_plan_without_replay_is_the_plain_plan():
    mixed = plan_mixed(LABELS, None, 500, 0.0, seed=42, epoch=3)
    assert mixed.shape == (500, 3) and mixed.dtype == np.int64
    assert (mixed[:, 0] == 0).all()
    np.testing.assert_array_equal(mixed[:, 1:], plan_epoch(LABELS, 500, seed=42, epoch=3))


def test_mixed_plan_draws_the_replay_share_from_the_second_set():
    mixed = plan_mixed(LABELS, REPLAY, 1000, 0.25, seed=42, epoch=3)
    assert mixed.shape == (1000, 3)
    replay = mixed[mixed[:, 0] == 1]
    assert len(replay) == 250
    assert replay[:, 1].max() < len(REPLAY) and mixed[mixed[:, 0] == 0][:, 1].max() < len(LABELS)
    # interleaved, so every batch sees both sets
    assert 0.15 < (mixed[:100, 0] == 1).mean() < 0.35
    np.testing.assert_array_equal(mixed, plan_mixed(LABELS, REPLAY, 1000, 0.25, seed=42, epoch=3))
    assert not np.array_equal(mixed, plan_mixed(LABELS, REPLAY, 1000, 0.25, seed=42, epoch=4))


def test_mixed_plan_needs_replay_labels_for_a_replay_share():
    import pytest

    with pytest.raises(ValueError):
        plan_mixed(LABELS, None, 100, 0.25, seed=0, epoch=0)
    with pytest.raises(ValueError):
        plan_mixed(LABELS, REPLAY, 100, 1.0, seed=0, epoch=0)
