import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

from experiments.touching import group_of, score, touching_classes  # noqa: E402

M = 1 / 111_320  # degrees per metre at the equator


def index(rows):
    """rows: (roof_id, dataset, raw tag, x0, x1) of 10 m deep roofs, metres east of 0, 0."""
    return gpd.GeoDataFrame(
        {
            "roof_id": [r[0] for r in rows],
            "dataset": [r[1] for r in rows],
            "class_raw": [r[2] for r in rows],
            "lat": 0.0,
        },
        geometry=[box(r[3] * M, 0, r[4] * M, 10 * M) for r in rows],
        crs=4326,
    )


def test_neighbours_are_labelled_touching_roofs_of_the_same_dataset():
    ix = index(
        [
            ("a", "d", "metal", 0, 10),
            ("b", "d", "tiles", 10.2, 20),  # 0.2 m gap: touches a
            ("c", "d", "thatch", 22, 30),  # 2 m from b
            ("dup", "d", "concrete", 0, 9),  # a second outline of a
            ("other", "e", "thatch", 10, 12),  # another dataset
            ("untagged", "d", "no such tag", -5, 0),
        ]
    )
    near = touching_classes(ix, ["a", "b", "c"], gap=0.5)
    assert near == {"a": {"tiles"}, "b": {"metal"}, "c": set()}


def test_groups():
    assert group_of("metal", {"metal", "tiles"}) == "different"
    assert group_of("metal", {"metal"}) == "same"
    assert group_of("metal", set()) == "alone"


def test_score_counts_errors_that_took_the_neighbours_class():
    preds = ["metal"] * 7 + ["tiles"] * 2 + ["thatch"]
    rows = [
        {"roof_id": str(i), "true": "metal", "block": str(i % 3), "pred_z19": p} for i, p in enumerate(preds)
    ]
    r = score(rows, {str(i): {"tiles"} for i in range(10)}, 19, n_boot=20)
    assert r["different"]["accuracy"] == pytest.approx(0.7)
    assert (r["different"]["wrong"], r["different"]["given_neighbour_class"]) == (3, 2)
    assert r["different"]["recall"]["metal"] == {"roofs": 10, "recall": pytest.approx(0.7)}
    assert r["same"] == {"roofs": 0} and r["alone"] == {"roofs": 0}
