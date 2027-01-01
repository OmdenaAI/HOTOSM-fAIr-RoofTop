import json
import sys
from types import SimpleNamespace

import pytest
from torch.utils.data import DataLoader, Subset

pytest.importorskip("geopandas")
pytest.importorskip("shapely")

from experiments import fair_area, nairobi_runs  # noqa: E402
from experiments.nairobi_example import AREAS  # noqa: E402
from fair_rooftop import train as train_mod  # noqa: E402
from fair_rooftop.model import RoofClassifier  # noqa: E402
from fair_rooftop.params import CLASSES  # noqa: E402
from fair_rooftop.train import save_checkpoint  # noqa: E402
from tests.experiments.test_nairobi_example import SOUTH_Y, WEST_X, hot_frames, part  # noqa: E402
from tests.toydata import chip_pixels  # noqa: E402

N_RUNS = sum(map(len, nairobi_runs.SPLITS.values()))
LOW, HIGH = ({"accuracy": v, "macro_f1": v} for v in (0.5, 0.9))


@pytest.fixture
def hot():
    """A row of tiles, two west of the smaller area and six in it, each with a metal and a concrete roof."""
    tiles = [(WEST_X - 2 + i, SOUTH_Y) for i in range(8)]
    rows = []
    for i, t in enumerate(tiles):
        rows.append((*t, 2 * i, "metal", part(*t, 0.45, 0.3, 0.55, 0.4)))
        rows.append((*t, 2 * i + 1, "concrete", part(*t, 0.45, 0.6, 0.55, 0.7)))
    return hot_frames(rows, tiles)


@pytest.fixture
def hot_split(monkeypatch):
    """Stands in for fair-py-ops, which the tests don't install: the last chip is test, the one two before
    it val. Returns the arguments of its calls."""
    calls = []

    def spatial_split(names, val_ratio, test_ratio, seed, labels):
        calls.append((val_ratio, test_ratio, seed))
        given = json.loads((nairobi_runs.Path(labels) / "labels.geojson").read_text())["features"]
        assert {f["properties"]["label"] for f in given} == {
            CLASSES.index("metal"),
            CLASSES.index("concrete"),
        }
        *rest, val, _, test = sorted(names)
        parts = {"train": rest[:-1], "val": [val], "test": [test]}
        return {"seed": seed + 4, "block_size": 4} | {f"{k}_chip_names": v for k, v in parts.items()}

    def block_intervals(counts, metrics, block_size, baseline_counts):
        assert counts.keys() == baseline_counts.keys() and block_size == 4
        scores = metrics(next(iter(counts.values())))
        return {"change": dict.fromkeys(scores, [-0.1, 0.1]), "groups": 2}

    def sum_counts(counts):
        rows = list(counts.values())
        return {key: sum(row[key] for row in rows) for key in rows[0]}

    fake = SimpleNamespace(
        spatial_split=spatial_split, block_intervals=block_intervals, sum_counts=sum_counts
    )
    monkeypatch.setitem(sys.modules, "fair.stac.splits", fake)
    return calls


@pytest.fixture
def toy_main(hot, hot_split, tmp_path, monkeypatch):
    """Calls main on the toy tiles with the real model, crops and scores, one epoch of four roofs."""
    monkeypatch.setattr(nairobi_runs, "read_hot", lambda folder: hot)
    monkeypatch.setattr(fair_area, "fetch_tile", lambda url: chip_pixels(*map(int, url.split("/")[-3:])))
    monkeypatch.setattr(nairobi_runs, "SETTINGS", {"epochs": 1, "batch_size": 4, "learning_rate": 3e-4})
    monkeypatch.setattr(nairobi_runs, "SPLITS", {42: (None, 0)})
    monkeypatch.setattr(train_mod, "DataLoader", lambda data, **kw: DataLoader(Subset(data, range(4)), **kw))
    weights = tmp_path / "base.pt"
    model = RoofClassifier(pretrained=False)
    save_checkpoint({"model": model.state_dict(), "config": {"pretrained": False}, "epoch": 0}, weights)
    args = ["--hot=unused", f"--weights={weights}", f"--out={tmp_path / 'out'}", "--device=cpu"]
    return lambda: nairobi_runs.main(args)


def test_the_runs_are_five_splits_and_two_more_training_seeds():
    assert N_RUNS == 7
    assert list(nairobi_runs.SPLITS) == [42, 52, 62, 72, 82]


def test_a_run_passes_only_with_a_higher_macro_f1_and_no_lower_accuracy():
    def row(accuracy, macro_f1):
        return {"val": {"base": LOW, "tuned": {"accuracy": accuracy, "macro_f1": macro_f1}}}

    assert nairobi_runs.passes(row(0.5, 0.6))
    assert not nairobi_runs.passes(row(0.9, 0.5))
    assert not nairobi_runs.passes(row(0.49, 0.9))


def fake_training(monkeypatch, tuned):
    """Replaces the runs: `tuned` gives the validation scores of an area. Returns what was done, in order."""
    done = []

    def train_split(area, split_seed, train_seeds, *_):
        done.append(("train", area.name, split_seed))
        return [
            {"run": f"s{split_seed}-t{t}", "val": {"base": LOW, "tuned": tuned(area.name)}}
            for t in train_seeds
        ]

    def score_test(area, split_seed, rows, *_):
        done.append(("test", area.name, split_seed))

    monkeypatch.setattr(nairobi_runs, "train_split", train_split)
    monkeypatch.setattr(nairobi_runs, "score_test", score_test)
    monkeypatch.setattr(nairobi_runs, "prepare", lambda name, *_: SimpleNamespace(name=name))
    return done


@pytest.mark.parametrize("good, chosen", [("all", "all"), ("north-east", "north-east"), (None, "north-east")])
def test_test_roofs_are_scored_only_on_the_area_that_validation_chose(monkeypatch, tmp_path, good, chosen):
    done = fake_training(monkeypatch, lambda name: HIGH if name == good else LOW)
    result = nairobi_runs.run_all(None, None, tmp_path, "cpu")
    assert result["area"] == chosen and result["passed"] == (good is not None)
    first_test = next(i for i, step in enumerate(done) if step[0] == "test")
    assert all(step[0] == "train" for step in done[:first_test])
    assert [step[1:] for step in done[first_test:]] == [(chosen, seed) for seed in nairobi_runs.SPLITS]
    tried = AREAS[: AREAS.index(chosen) + 1]
    assert list(result["validation"]) == list(tried)


def test_main_runs_from_hots_labels_to_the_table(toy_main, hot_split, tmp_path, capsys, monkeypatch):
    toy_main()
    out = capsys.readouterr().out
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert json.loads(out.splitlines()[-1]) == result
    assert set(hot_split) == {(0.2, 0.1, 42)}
    rows = result["runs"]
    assert [row["train_seed"] for row in rows] == [
        46,
        0,
    ]  # the seed that the split settled on, then the extra
    for row in rows:
        assert row["test"]["classes"] == {"metal": 1, "concrete": 1}
        assert row["test"]["base"].keys() == row["test"]["tuned"].keys()
        assert 0.3 <= row["threshold"]["threshold"] <= 0.7
        assert f"| {row['run']} |" in out
    assert not list((tmp_path / "out").rglob("pixels.u8"))  # the crops are large

    monkeypatch.setattr(nairobi_runs, "finetune", None)
    toy_main()
    assert json.loads((tmp_path / "out" / "result.json").read_text()) == result  # finished runs are read
