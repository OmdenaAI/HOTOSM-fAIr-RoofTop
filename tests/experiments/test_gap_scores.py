import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")

from experiments import gap_scores  # noqa: E402
from tests.experiments.test_nairobi_example import part  # noqa: E402

X, Y = 1000, 2000


def table(rows):
    """A roof table with one roof in the middle of each given tile."""
    return gpd.GeoDataFrame(
        {
            "roof_id": [r[0] for r in rows],
            "group": [r[1] for r in rows],
            "split": [r[2] for r in rows],
            "geometry": [part(X + r[3], Y + r[4], 0.4, 0.4, 0.6, 0.6) for r in rows],
        },
        crs=4326,
    )


def test_test_roofs_next_to_a_training_or_validation_tile_are_left_out():
    roofs = table(
        [
            ("train", "base", "train", 0, 0),
            ("val", "base", "val", 9, 0),
            ("other", "hot", "train", 5, 0),  # the base model did not see it
            ("same", "base", "test", 0, 0),
            ("corner", "base", "test", 1, 1),
            ("two away", "base", "test", 2, 0),
            ("beside val", "base", "test", 8, 0),
            ("beside other", "base", "test", 5, 1),
        ]
    )
    ids = ["same", "corner", "two away", "beside val", "beside other"]
    assert gap_scores.outside_gap(roofs, ids).tolist() == [False, False, True, False, True]
    with pytest.raises(ValueError, match="1 predicted roofs are not base test roofs"):
        gap_scores.outside_gap(roofs, ["same", "train"])


def test_the_table_scores_all_roofs_and_those_outside_the_gap():
    rows = [
        {"true": t, "pred_z19": p, "pred_z20": t, "block": str(k)}
        for k, (t, p) in enumerate([("metal", "metal"), ("metal", "concrete"), ("concrete", "concrete")])
    ]
    lines = gap_scores.markdown(rows, np.array([True, False, True])).splitlines()[2:]
    got = [[c.strip().split(" (")[0] for c in line.split("|")[1:5]] for line in lines]
    assert got == [
        ["19", "all", "3", "0.667"],
        ["19", "outside the gap", "2", "1.000"],
        ["20", "all", "3", "1.000"],
        ["20", "outside the gap", "2", "1.000"],
    ]
