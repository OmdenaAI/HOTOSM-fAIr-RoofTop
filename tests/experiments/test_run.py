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


CONFIGS = BASE.parent


@pytest.mark.parametrize("suffix, base", [("", "base-v1"), ("-v2", "base-v2")])
def test_finetune_configs_start_from_their_base_run(suffix, base):
    ft = run.load_config(CONFIGS / f"hot-ft{suffix}.yaml")
    rp = run.load_config(CONFIGS / f"hot-ft-replay{suffix}.yaml")
    for conf in (ft, rp):
        assert conf["data"]["group"] == "hot"
        assert conf["hyperparameters"]["init_from"] == f"{base}/best.pt"
        TrainConfig.from_dict(conf["hyperparameters"])
    assert "replay" not in ft["data"] and TrainConfig.from_dict(ft["hyperparameters"]).replay_fraction == 0
    assert rp["data"]["replay"] == "base/train" and rp["hyperparameters"]["replay_fraction"] == 0.25
    # the two runs differ only in the replay
    rest = {k: v for k, v in rp["hyperparameters"].items() if k != "replay_fraction"}
    assert rest == ft["hyperparameters"]


@pytest.mark.parametrize(
    "data, hyper",
    [
        ("replay: base/train", "{}"),
        ("", "{replay_fraction: 0.25}"),
        ("replay: base", "{replay_fraction: 0.25}"),
    ],
)
def test_replay_set_and_share_go_together(tmp_path, data, hyper):
    path = tmp_path / "c.yaml"
    path.write_text(
        f"data: {{group: hot, train_split: train, val_split: val, {data}}}\nhyperparameters: {hyper}\n"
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


def test_cli_finetune_starts_from_a_run_and_replays(toy_caches, tmp_path):
    import hashlib
    import shutil

    shutil.copytree(toy_caches / "base", toy_caches / "hot")
    runs = tmp_path / "runs"
    args = ["--cache", str(toy_caches), "--runs", str(runs)]
    run.main(["train", str(tiny_config(tmp_path, 1)), "toy-base", *args])
    ft = tmp_path / "ft.yaml"
    ft.write_text(
        "data: {group: hot, train_split: train, val_split: val, replay: base/train}\n"
        "hyperparameters: {epochs: 1, samples_per_epoch: 8, batch_size: 4, val_batch_size: 8,\n"
        "  pretrained: false, amp: false, workers: 0, warmup_epochs: 0,\n"
        "  init_from: toy-base/best.pt, replay_fraction: 0.5}\n"
    )
    run.main(["train", str(ft), "toy-ft", *args])
    env = json.loads((runs / "toy-ft" / "env.json").read_text())
    base = runs / "toy-base" / "best.pt"
    assert env["init_from"] == str(base)
    assert env["init_from_sha256"] == hashlib.sha256(base.read_bytes()).hexdigest()
    assert len((runs / "toy-ft" / "metrics.csv").read_text().strip().splitlines()) == 2


def test_cli_finetune_with_a_missing_base_raises(toy_caches, tmp_path):
    ft = tmp_path / "ft.yaml"
    ft.write_text(
        "data: {group: base, train_split: train, val_split: val}\n"
        "hyperparameters: {epochs: 1, pretrained: false, workers: 0, init_from: nowhere/best.pt}\n"
    )
    with pytest.raises(FileNotFoundError):
        run.main(["train", str(ft), "toy-x", "--cache", str(toy_caches), "--runs", str(tmp_path / "runs")])


@pytest.mark.parametrize(
    "data",
    [
        "{group: base, train_split: train, val_split: train}",
        "{group: base, train_split: train, val_split: ./train}",
        "{group: base, train_split: train, val_split: alias}",  # alias -> train (symlink)
        "{group: base, train_split: train, val_split: val, replay: base/val}",
    ],
)
def test_train_refuses_validating_on_a_training_cache(toy_caches, tmp_path, data):
    (toy_caches / "base" / "alias").symlink_to(toy_caches / "base" / "train")
    path = tmp_path / "c.yaml"
    replay = ", replay_fraction: 0.5" if "replay" in data else ""
    path.write_text(
        f"data: {data}\n"
        "hyperparameters: {epochs: 1, samples_per_epoch: 8, batch_size: 4, val_batch_size: 8,\n"
        f"  pretrained: false, amp: false, workers: 0, warmup_epochs: 0{replay}}}\n"
    )
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="held out"):
        run.main(["train", str(path), "toy-x", "--cache", str(toy_caches), "--runs", str(runs)])
    assert not (runs / "toy-x").exists()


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


# labels.geojson stores the step-8 flag as text, as the real export does
CLEAN = (None, "True", "False")


@pytest.fixture
def toy_caches_with_props(toy_set, tmp_path):
    """train and val caches whose roofs carry source, block and the step-8 clean flag, like labels.geojson."""
    chips = chip_index(toy_set / "oam")
    for split in ("train", "val"):
        w = CacheWriter(tmp_path / "cache" / "base" / split)
        for k, roof in enumerate(TOY_ROOFS):
            items, _ = roof_items(roof["geometry"], chips)
            props = {
                "roof_id": roof["roof_id"],
                "source": "a" if k % 2 else "b",
                "site": "s",
                "block": f"blk{k % 3}",
                "clean": CLEAN[k % 3],
            }
            w.add(props, k % 4, items)
        w.close()
    return tmp_path / "cache"


def _train_and_eval(cache, tmp_path, run_id, *eval_args):
    runs = tmp_path / "runs"
    args = ["--cache", str(cache), "--runs", str(runs)]
    run.main(["train", str(tiny_config(tmp_path)), run_id, *args])
    run.main(["eval", run_id, *args, "--n-boot", "50", *eval_args])
    return runs / run_id / "eval"


def test_cli_eval_adds_block_intervals_sources_and_checked_subset(toy_caches_with_props, tmp_path):
    ev = _train_and_eval(toy_caches_with_props, tmp_path, "toy-4", "--min-support", "2")
    out = json.loads((ev / "best-base-val.json").read_text())
    n = len(TOY_ROOFS)
    # "checked" leaves out the roofs the class review rejected; roofs it never saw (None) count
    checked = sum(1 for k in range(n) if CLEAN[k % 3] != "False")
    assert checked < n
    for zoom in ("19", "20"):
        rep = out["zooms"][zoom]
        assert rep["min_support"] == 2
        assert rep["ci"]["n_blocks"] == 3
        lo, hi = rep["ci"]["macro_f1"]["lo"], rep["ci"]["macro_f1"]["hi"]
        assert lo <= hi
        assert sorted(rep["by_source"]) == ["a", "b"]
        assert sum(r["n"] for r in rep["by_source"].values()) == n
        assert rep["subsets"]["checked"]["n"] == checked
        assert "ci" in rep["subsets"]["checked"]


def test_cli_eval_writes_per_roof_predictions(toy_caches_with_props, tmp_path):
    import csv

    ev = _train_and_eval(toy_caches_with_props, tmp_path, "toy-5")
    with open(ev / "best-base-val-roofs.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(TOY_ROOFS)
    assert {
        "roof_id",
        "source",
        "site",
        "block",
        "clean",
        "true",
        "pred_z19",
        "conf_z19",
        "pred_z20",
        "conf_z20",
    } <= set(rows[0])
    out = json.loads((ev / "best-base-val.json").read_text())
    cm = out["zooms"]["19"]["confusion"]
    right = sum(r["true"] == r["pred_z19"] for r in rows)
    assert right == sum(cm[k][k] for k in range(len(cm)))
    assert all(0 < float(r["conf_z19"]) <= 1 for r in rows)


def test_cli_eval_far_from_drops_roofs_in_blocks_of_other_caches(toy_caches_with_props, tmp_path):
    # val holds the same roofs as train, so every val roof shares a z17 block with a train roof
    ev = _train_and_eval(toy_caches_with_props, tmp_path, "toy-6", "--far-from", "base/train")
    out = json.loads((ev / "best-base-val.json").read_text())
    assert out["far_from"] == ["base/train"]
    assert out["far_excluded"] == len(TOY_ROOFS)
    assert out["zooms"]["19"]["subsets"]["far"] == {"n": 0}
    import csv

    with open(ev / "best-base-val-roofs.csv") as f:
        assert {r["far"] for r in csv.DictReader(f)} == {"False"}


def test_cli_table_collects_eval_files(toy_caches_with_props, tmp_path):
    ev = _train_and_eval(toy_caches_with_props, tmp_path, "toy-7")
    run.main(["table", "toy-7", "--runs", str(tmp_path / "runs")])
    text = (ev / "summary.md").read_text()
    assert "base/val" in text and "macro-F1" in text and "metal" in text


def _perfect_copy(runs, src, dst):
    """A second run whose per-roof predictions are all right: what `compare` should score as the gain."""
    import csv
    import shutil

    shutil.copytree(runs / src / "eval", runs / dst / "eval")
    for path in (runs / dst / "eval").glob("*-roofs.csv"):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["pred_z19"] = r["pred_z20"] = r["true"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def test_cli_compare_scores_the_change_between_runs(toy_caches_with_props, tmp_path):
    runs = tmp_path / "runs"
    ev = _train_and_eval(toy_caches_with_props, tmp_path, "toy-a", "--min-support", "2")
    _perfect_copy(runs, "toy-a", "toy-b")
    run.main(["compare", "toy-a", "toy-b", "--runs", str(runs), "--n-boot", "50", "--min-support", "2"])
    out = json.loads((runs / "compare" / "toy-a-vs-toy-b.json").read_text())
    ref = json.loads((ev / "best-base-val.json").read_text())
    row = next(r for r in out["rows"] if r["set"] == "base/val" and r["subset"] == "all" and r["zoom"] == 19)
    assert row["run"] == "toy-b" and row["roofs"] == len(TOY_ROOFS)
    assert row["ref"]["macro_f1"] == pytest.approx(ref["zooms"]["19"]["macro_f1"])
    assert row["new"]["macro_f1"] == 1.0
    assert row["delta"]["macro_f1"]["delta"] == pytest.approx(1.0 - ref["zooms"]["19"]["macro_f1"])
    subsets = {r["subset"] for r in out["rows"]}
    # the toy set mixes sources a and b (one site): split by source, not site
    assert {"all", "checked", "source a", "source b"} == subsets
    text = (runs / "compare" / "toy-a-vs-toy-b.md").read_text()
    assert "base/val" in text and "toy-b" in text and "metal" in text


def test_cli_compare_refuses_different_roofs(toy_caches_with_props, tmp_path):
    import csv

    runs = tmp_path / "runs"
    _train_and_eval(toy_caches_with_props, tmp_path, "toy-c")
    _perfect_copy(runs, "toy-c", "toy-d")
    path = runs / "toy-d" / "eval" / "best-base-val-roofs.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows[1:])
    args = ["compare", "toy-c", "toy-d", "--runs", str(runs), "--n-boot", "10"]
    with pytest.raises(ValueError):
        run.main(args)
    run.main([*args, "--common"])  # base-v1 and base-v2 split the roofs differently: score the shared ones
    out = json.loads((runs / "compare" / "toy-c-vs-toy-d.json").read_text())
    assert out["common"] is True
    assert next(r for r in out["rows"] if r["subset"] == "all")["roofs"] == len(rows) - 1
