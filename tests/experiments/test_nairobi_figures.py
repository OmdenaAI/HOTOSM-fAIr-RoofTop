import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("geopandas")
pytest.importorskip("shapely")

from experiments import nairobi_figures  # noqa: E402
from tests.experiments.test_nairobi_example import SOUTH_Y, WEST_X, hot_frames, part  # noqa: E402


def test_the_map_has_the_first_split_and_the_tiles_it_left_out(monkeypatch):
    tiles = [(WEST_X + i, SOUTH_Y) for i in range(5)]
    rows = [(*t, i, "metal", part(*t, 0.4, 0.4, 0.6, 0.6)) for i, t in enumerate(tiles[:4])]
    asked = []

    def spatial_split(names, val_ratio, test_ratio, seed, labels):
        asked.append((len(names), val_ratio, test_ratio, seed))
        return {"train_chip_names": names[:2], "val_chip_names": names[2:3], "test_chip_names": names[3:]}

    monkeypatch.setitem(sys.modules, "fair.stac.splits", SimpleNamespace(spatial_split=spatial_split))
    sides, area = nairobi_figures.first_split(hot_frames(rows, tiles), "all")
    assert asked == [(4, 0.2, 0.1, 42)]  # the tile without a roof is not split
    assert sides == {"train": set(tiles[:2]), "val": {tiles[2]}, "test": {tiles[3]}}
    assert area == set(tiles)


def test_runs_are_named_by_their_split_and_extra_seed():
    names = [nairobi_figures.run_label({"run": r, "split_seed": 46}) for r in ("split42", "split42-seed0")]
    assert names == ["Split 46", "Split 46, training seed 0"]
