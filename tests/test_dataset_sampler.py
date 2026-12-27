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


# plan_mixed before it took `zooms`: base training must keep these exact plans
PLAN_BEFORE_ZOOMS = [
    *([0, 262, 20], [0, 668, 20], [0, 943, 20], [0, 717, 20], [0, 937, 20], [0, 566, 19]),
    *([0, 507, 19], [0, 746, 20], [0, 410, 20], [0, 976, 20], [0, 759, 20], [0, 165, 20]),
]
REPLAY_PLAN_BEFORE_ZOOMS = [
    *([0, 507, 20], [1, 33, 19], [1, 164, 19], [0, 717, 20], [1, 26, 20], [0, 410, 20]),
    *([0, 943, 20], [0, 746, 20], [0, 937, 20], [0, 566, 19], [0, 262, 20], [0, 668, 20]),
]


def test_two_zoom_plan_unchanged():
    np.testing.assert_array_equal(plan_mixed(LABELS, None, 12, 0.0, seed=42, epoch=3), PLAN_BEFORE_ZOOMS)
    np.testing.assert_array_equal(
        plan_mixed(LABELS, REPLAY, 12, 0.25, seed=42, epoch=3), REPLAY_PLAN_BEFORE_ZOOMS
    )


def test_plan_mixed_one_zoom():
    for replay_labels, fraction in ((None, 0.0), (REPLAY, 0.25)):
        plan = plan_mixed(LABELS, replay_labels, 1000, fraction, seed=42, epoch=3, zooms=(19,))
        assert plan.shape == (1000, 3) and (plan[:, 2] == 19).all()
        assert (plan[:, 0] == 1).sum() == 1000 * fraction
