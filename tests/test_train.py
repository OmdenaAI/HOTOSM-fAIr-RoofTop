import csv
import math
import pickle

import pytest
import torch

from experiments.extract_crops import roof_items
from fair_rooftop import train as train_mod
from fair_rooftop.dataset import CacheWriter, RoofCache
from fair_rooftop.model import RoofClassifier
from fair_rooftop.train import TrainConfig, lr_factor, param_groups, save_checkpoint, train
from fair_rooftop.window import chip_index
from tests.toydata import TOY_ROOFS

TINY = dict(
    epochs=2,
    samples_per_epoch=8,
    batch_size=4,
    val_batch_size=8,
    pretrained=False,
    amp=False,
    workers=0,
    warmup_epochs=0,
)


@pytest.fixture
def toy_cache(toy_set, tmp_path):
    chips = chip_index(toy_set / "oam")
    w = CacheWriter(tmp_path / "cache")
    for k, roof in enumerate(TOY_ROOFS):
        items, _ = roof_items(roof["geometry"], chips)
        w.add({"roof_id": roof["roof_id"]}, k % 4, items)
    w.close()
    return RoofCache.open(tmp_path / "cache")


def read_metrics(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_layer_decay_groups():
    model = RoofClassifier(pretrained=False)
    groups = param_groups(model, TrainConfig())
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    blocks = model.backbone.blocks
    assert lr_of[id(blocks[11].mlp.fc1.weight)] == pytest.approx(2e-5)
    assert lr_of[id(blocks[0].mlp.fc1.weight)] == pytest.approx(2e-5 * 0.75**11)
    assert lr_of[id(model.backbone.patch_embed.proj.weight)] == pytest.approx(2e-5 * 0.75**12)
    assert lr_of[id(model.backbone.norm.weight)] == pytest.approx(2e-5)
    assert lr_of[id(model.cls_head.weight)] == lr_of[id(model.tok_head.weight)] == pytest.approx(1e-3)
    wd_of = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert wd_of[id(blocks[0].mlp.fc1.weight)] == 0.05
    assert wd_of[id(blocks[0].mlp.fc1.bias)] == 0.0
    assert wd_of[id(model.backbone.cls_token)] == 0.0


def test_lr_factor_warmup_and_cosine():
    assert lr_factor(0, 100, 10) == 0.0
    assert lr_factor(5, 100, 10) == pytest.approx(0.5)
    assert lr_factor(10, 100, 10) == pytest.approx(1.0)
    assert lr_factor(55, 100, 10) == pytest.approx(0.5)
    assert lr_factor(100, 100, 10) == pytest.approx(0.0, abs=1e-12)
    assert lr_factor(0, 100, 0) == 1.0


def test_unknown_config_key_raises():
    assert TrainConfig.from_dict({"epochs": 3}).epochs == 3
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"epoch": 3})


def test_train_writes_outputs(toy_cache, tmp_path):
    out = tmp_path / "run"
    result = train(TrainConfig(**TINY), toy_cache, toy_cache, out, device="cpu")
    assert (out / "best.pt").stat().st_size > 0 and (out / "last.pt").stat().st_size > 0
    rows = read_metrics(out / "metrics.csv")
    assert [r["epoch"] for r in rows] == ["0", "1"]
    assert set(rows[0]) == {
        "epoch",
        "train_loss",
        "val_f1_z19",
        "val_f1_z20",
        "val_score",
        "lr_backbone",
        "seconds",
    }
    assert all(math.isfinite(float(r["train_loss"])) for r in rows)
    assert result.epochs_run == 2
    assert 0 <= result.best_epoch <= 1 and 0.0 <= result.best_score <= 1.0
    best = torch.load(out / "best.pt", weights_only=True)
    assert set(best) >= {"model", "config", "epoch", "score"}


def test_resume_continues(toy_cache, tmp_path):
    out = tmp_path / "run"
    train(TrainConfig(**{**TINY, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    result = train(TrainConfig(**TINY), toy_cache, toy_cache, out, device="cpu")
    assert [r["epoch"] for r in read_metrics(out / "metrics.csv")] == ["0", "1"]
    assert result.epochs_run == 2


def test_save_checkpoint_atomic(tmp_path, monkeypatch):
    path = tmp_path / "best.pt"
    save_checkpoint({"v": 1}, path)

    def broken_save(obj, f, *a, **k):
        with open(f, "wb") as fh:
            fh.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(train_mod.torch, "save", broken_save)
    with pytest.raises(OSError):
        save_checkpoint({"v": 2}, path)
    monkeypatch.undo()
    assert torch.load(path, weights_only=True) == {"v": 1}


def test_cache_pickles_small(toy_cache):
    data = pickle.dumps(toy_cache)
    assert len(data) < 50_000
    again = pickle.loads(data)
    assert (again.crop(0, 20)[0] == toy_cache.crop(0, 20)[0]).all()


def test_train_with_loader_workers(toy_cache, tmp_path):
    out = tmp_path / "run"
    result = train(
        TrainConfig(**{**TINY, "epochs": 1, "workers": 2}), toy_cache, toy_cache, out, device="cpu"
    )
    assert result.epochs_run == 1
    assert len(read_metrics(out / "metrics.csv")) == 1


def test_resume_drops_metrics_rows_after_last_checkpoint(toy_cache, tmp_path):
    out = tmp_path / "run"
    train(TrainConfig(**{**TINY, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    # Drive synced metrics.csv for an epoch whose last.pt never arrived
    with open(out / "metrics.csv", "a") as f:
        f.write("1,0.5,0.1,0.1,0.1,1e-5,3.0\n")
    train(TrainConfig(**TINY), toy_cache, toy_cache, out, device="cpu")
    assert [r["epoch"] for r in read_metrics(out / "metrics.csv")] == ["0", "1"]


def test_resume_keeps_newer_best(toy_cache, tmp_path):
    out = tmp_path / "run"
    train(TrainConfig(**{**TINY, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    best = torch.load(out / "best.pt", weights_only=True)
    best["score"] = 2.0  # a best.pt newer than last.pt's best_score; no real epoch can beat it
    torch.save(best, out / "best.pt")
    result = train(TrainConfig(**TINY), toy_cache, toy_cache, out, device="cpu")
    assert torch.load(out / "best.pt", weights_only=True)["score"] == 2.0
    assert result.best_score == 2.0


def test_train_logs_each_epoch(toy_cache, tmp_path, caplog):
    caplog.set_level("INFO", logger="fair_rooftop.train")
    train(TrainConfig(**TINY), toy_cache, toy_cache, tmp_path / "run", device="cpu")
    lines = [r.getMessage() for r in caplog.records if r.name == "fair_rooftop.train"]
    assert sum("epoch" in m and "val" in m for m in lines) == 2
