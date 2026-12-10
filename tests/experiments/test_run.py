import json
from pathlib import Path

import pytest

from experiments import run
from experiments.extract_crops import roof_items
from fair_rooftop.dataset import CacheWriter
from fair_rooftop.train import TrainConfig
from fair_rooftop.window import chip_index
from tests.toydata import TOY_ROOFS

pytest.importorskip("yaml")

BASE = Path(__file__).parents[2] / "experiments" / "configs" / "base.yaml"


def test_base_config_loads_and_matches_defaults():
    conf = run.load_config(BASE)
    assert conf["data"] == {"group": "base", "train_split": "train", "val_split": "val"}
    assert TrainConfig.from_dict(conf["hyperparameters"]) == TrainConfig()


def test_unknown_top_key_raises(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "data: {group: base, train_split: train, val_split: val}\nhyperparameters: {}\nmlflow: true\n"
    )
    with pytest.raises(ValueError):
        run.load_config(path)


@pytest.fixture
def toy_caches(toy_set, tmp_path):
    chips = chip_index(toy_set / "oam")
    for split in ("train", "val"):
        w = CacheWriter(tmp_path / "cache" / "base" / split)
        for k, roof in enumerate(TOY_ROOFS):
            items, _ = roof_items(roof["geometry"], chips)
            w.add({"roof_id": roof["roof_id"]}, k % 4, items)
        w.close()
    return tmp_path / "cache"


def tiny_config(tmp_path, epochs=2):
    path = tmp_path / f"tiny{epochs}.yaml"
    path.write_text(
        "data: {group: base, train_split: train, val_split: val}\n"
        f"hyperparameters: {{epochs: {epochs}, samples_per_epoch: 8, batch_size: 4, val_batch_size: 8,\n"
        "  pretrained: false, amp: false, workers: 0, warmup_epochs: 0}\n"
    )
    return path


def test_cli_train_smoke(toy_caches, tmp_path):
    runs = tmp_path / "runs"
    run.main(["train", str(tiny_config(tmp_path)), "toy-1", "--cache", str(toy_caches), "--runs", str(runs)])
    out = runs / "toy-1"
    assert json.loads((out / "config.json").read_text())["hyperparameters"]["epochs"] == 2
    env = json.loads((out / "env.json").read_text())
    assert set(env) >= {"git_sha", "python", "torch", "timm", "cuda_device"}
    assert len((out / "metrics.csv").read_text().strip().splitlines()) == 3


def test_resume_with_different_config_raises(toy_caches, tmp_path):
    runs = tmp_path / "runs"
    args = ["--cache", str(toy_caches), "--runs", str(runs)]
    run.main(["train", str(tiny_config(tmp_path, 1)), "toy-2", *args])
    with pytest.raises(ValueError):
        run.main(["train", str(tiny_config(tmp_path, 2)), "toy-2", *args])


def test_cli_eval_reproduces_best_epoch_val_scores(toy_caches, tmp_path):
    import csv

    runs = tmp_path / "runs"
    args = ["--cache", str(toy_caches), "--runs", str(runs)]
    run.main(["train", str(tiny_config(tmp_path)), "toy-3", *args])
    run.main(["eval", "toy-3", *args])

    out = json.loads((runs / "toy-3" / "eval" / "best-base-val.json").read_text())
    assert (out["run_id"], out["checkpoint"], out["group"], out["split"]) == ("toy-3", "best", "base", "val")
    assert sorted(out["zooms"]) == ["19", "20"]
    with open(runs / "toy-3" / "metrics.csv") as f:
        row = next(r for r in csv.DictReader(f) if int(r["epoch"]) == out["epoch"])
    for zoom in ("19", "20"):
        rep = out["zooms"][zoom]
        assert rep["n"] == len(TOY_ROOFS)
        assert sum(map(sum, rep["confusion"])) == len(TOY_ROOFS)
        assert rep["macro_f1"] == pytest.approx(float(row[f"val_f1_z{zoom}"]))


def test_cli_eval_missing_checkpoint_names_it(toy_caches, tmp_path):
    with pytest.raises(FileNotFoundError, match="best.pt"):
        run.main(["eval", "nope", "--cache", str(toy_caches), "--runs", str(tmp_path / "runs")])
