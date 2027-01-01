import csv
import math
import pickle

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from fair_rooftop import train as train_mod
from fair_rooftop.dataset import CacheWriter, RoofCache, make_sample, roof_items
from fair_rooftop.model import RoofClassifier, pool_logits_torch
from fair_rooftop.params import CLASSES, ZOOMS
from fair_rooftop.train import (
    TrainConfig,
    chip_counts,
    finetune,
    fit_threshold,
    lr_factor,
    param_groups,
    save_checkpoint,
    score_checkpoint,
    train,
)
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


def write_cache(toy_set, root, zooms=ZOOMS, n_classes=4):
    chips = chip_index(toy_set / "oam")
    w = CacheWriter(root, zooms)
    for k, roof in enumerate(TOY_ROOFS):
        items, _ = roof_items(roof["geometry"], chips, zooms)
        w.add({"roof_id": roof["roof_id"]}, k % n_classes, items)
    w.close()
    return RoofCache.open(root)


@pytest.fixture
def toy_cache(toy_set, tmp_path):
    return write_cache(toy_set, tmp_path / "cache")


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
        "val_loss",
        "val_accuracy",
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


def _saved_base(tmp_path):
    """A stand-in base checkpoint whose weights differ from what seed 42 initialises."""
    torch.manual_seed(123)
    model = RoofClassifier(pretrained=False)
    path = tmp_path / "base-run" / "best.pt"
    path.parent.mkdir()
    save_checkpoint({"model": model.state_dict(), "config": {}, "epoch": 0, "score": 0.0}, path)
    return model.state_dict(), path


FROZEN = dict(TINY, epochs=1, backbone_lr=0.0, head_lr=0.0)  # learning rate 0: weights stay as loaded


def test_init_from_starts_from_the_checkpoint_weights(toy_cache, tmp_path):
    base, path = _saved_base(tmp_path)
    train(TrainConfig(**FROZEN, init_from=str(path)), toy_cache, toy_cache, tmp_path / "ft", device="cpu")
    got = torch.load(tmp_path / "ft" / "last.pt", weights_only=True)["model"]
    assert all(torch.equal(got[k], base[k]) for k in base)
    # without init_from the same run starts from fresh weights
    train(TrainConfig(**FROZEN), toy_cache, toy_cache, tmp_path / "fresh", device="cpu")
    fresh = torch.load(tmp_path / "fresh" / "last.pt", weights_only=True)["model"]
    assert not torch.equal(fresh["cls_head.weight"], base["cls_head.weight"])


def test_resume_reads_last_not_init(toy_cache, tmp_path):
    _, path = _saved_base(tmp_path)
    out = tmp_path / "ft"
    cfg = dict(TINY, init_from=str(path))
    train(TrainConfig(**{**cfg, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    after_one = torch.load(out / "last.pt", weights_only=True)["model"]
    # a second call with no epochs left must keep last.pt's weights, not reload the base
    train(TrainConfig(**{**cfg, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    again = torch.load(out / "last.pt", weights_only=True)["model"]
    assert all(torch.equal(again[k], after_one[k]) for k in after_one)


def test_replay_needs_a_replay_cache(toy_cache, tmp_path):
    with pytest.raises(ValueError):
        train(TrainConfig(**TINY, replay_fraction=0.5), toy_cache, toy_cache, tmp_path / "r", device="cpu")


def test_replay_trains_on_both_caches(toy_cache, tmp_path, monkeypatch):
    seen = []
    real = train_mod.make_sample

    def spy(cache, i, zoom, rng=None):
        if rng is not None:
            seen.append(id(cache))
        return real(cache, i, zoom, rng)

    monkeypatch.setattr(train_mod, "make_sample", spy)
    replay = RoofCache.open(toy_cache.root)  # a second cache object stands in for base train
    cfg = TrainConfig(**{**TINY, "epochs": 1, "samples_per_epoch": 16}, replay_fraction=0.5)
    train(cfg, toy_cache, toy_cache, tmp_path / "r", device="cpu", replay_cache=replay)
    assert seen.count(id(replay)) == 8 and seen.count(id(toy_cache)) == 8


def test_base_training_unchanged(toy_cache, tmp_path):
    """The numbers of this run before fine-tuning on one area was added."""
    result = train(TrainConfig(**{**TINY, "epochs": 3}), toy_cache, toy_cache, tmp_path / "run", device="cpu")
    assert (result.best_epoch, result.epochs_run) == (0, 3)
    assert result.best_score == pytest.approx(4 / 15)
    rows = read_metrics(tmp_path / "run" / "metrics.csv")
    assert [float(r["val_f1_z19"]) for r in rows] == pytest.approx([4 / 15] * 3)
    assert [float(r["val_f1_z20"]) for r in rows] == pytest.approx([4 / 15, 1 / 12, 1 / 12])
    assert [float(r["val_score"]) for r in rows] == pytest.approx([4 / 15, 0.175, 0.175])
    assert [float(r["train_loss"]) for r in rows] == pytest.approx([1.87195, 1.39568, 1.86393], rel=1e-3)


def test_resumes_a_run_from_before_val_loss(toy_cache, tmp_path):
    out = tmp_path / "run"
    train(TrainConfig(**{**TINY, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    old = [{k: v for k, v in r.items() if k != "val_loss"} for r in read_metrics(out / "metrics.csv")]
    with open(out / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(old[0]))
        writer.writeheader()
        writer.writerows(old)
    result = train(TrainConfig(**TINY), toy_cache, toy_cache, out, device="cpu")
    rows = read_metrics(out / "metrics.csv")
    assert {k: rows[0][k] for k in old[0]} == old[0] and rows[0]["val_loss"] == ""
    assert result.train_losses == [float(r["train_loss"]) for r in rows]
    assert math.isnan(result.val_losses[0]) and math.isfinite(result.val_losses[1])


def test_a_run_restarted_without_a_checkpoint_drops_old_metrics(toy_cache, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    # an older version was stopped between the first metrics row and the first last.pt
    (out / "metrics.csv").write_text(
        "epoch,train_loss,val_f1_z19,val_f1_z20,val_score,lr_backbone,seconds\n0,9.0,0.1,0.1,0.1,1e-5,3.0\n"
    )
    result = train(TrainConfig(**{**TINY, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    (row,) = read_metrics(out / "metrics.csv")
    assert result.train_losses == [float(row["train_loss"])] and result.train_losses != [9.0]
    assert result.val_losses == [float(row["val_loss"])]


def test_losses_have_one_value_per_epoch(toy_cache, tmp_path):
    out = tmp_path / "run"
    first = train(TrainConfig(**{**TINY, "epochs": 1}), toy_cache, toy_cache, out, device="cpu")
    assert len(first.train_losses) == len(first.val_losses) == 1
    result = train(TrainConfig(**TINY), toy_cache, toy_cache, out, device="cpu")  # resumed
    assert len(result.train_losses) == len(result.val_losses) == 2
    assert result.train_losses[:1] == first.train_losses and result.val_losses[:1] == first.val_losses
    assert all(math.isfinite(v) for v in result.train_losses + result.val_losses)


def test_val_loss_is_the_training_loss_on_the_plain_crops(toy_cache, tmp_path):
    base, path = _saved_base(tmp_path)
    cfg = TrainConfig(**{**FROZEN, "val_batch_size": 3}, init_from=str(path))
    result = train(cfg, toy_cache, toy_cache, tmp_path / "ft", device="cpu")
    model = RoofClassifier(pretrained=False).eval()
    model.load_state_dict(base)
    losses = []
    for zoom in ZOOMS:
        samples = [make_sample(toy_cache, i, zoom) for i in range(toy_cache.n_roofs)]
        image, weights = (torch.from_numpy(np.stack([s[k] for s in samples])) for k in (0, 1))
        with torch.no_grad():
            logits = pool_logits_torch(*model(image), weights)
        label = torch.tensor([s[2] for s in samples])
        losses.append(F.cross_entropy(logits, label, label_smoothing=cfg.label_smoothing).item())
    assert result.val_losses == [pytest.approx(sum(losses) / 2, rel=1e-4)]


@pytest.mark.parametrize("zoom", ZOOMS)
def test_one_zoom_cache_trains(toy_set, tmp_path, zoom):
    cache = write_cache(toy_set, tmp_path / "cache", zooms=(zoom,))
    result = train(TrainConfig(**{**TINY, "epochs": 1}), cache, cache, tmp_path / "run", device="cpu")
    (row,) = read_metrics(tmp_path / "run" / "metrics.csv")
    other = {19: 20, 20: 19}[zoom]
    assert float(row[f"val_f1_z{zoom}"]) == float(row["val_score"]) == result.best_score
    assert row[f"val_f1_z{other}"] == ""


def test_one_class_area_trains(toy_set, tmp_path):
    cache = write_cache(toy_set, tmp_path / "cache", zooms=(19,), n_classes=1)
    _, path = _saved_base(tmp_path)
    cfg = TrainConfig(**TINY, init_from=str(path), keep_init=True)
    result = train(cfg, cache, cache, tmp_path / "run", device="cpu")
    assert all(math.isfinite(v) for v in [result.best_score, *result.train_losses, *result.val_losses])
    scores = score_checkpoint(tmp_path / "run" / "best.pt", cache, device="cpu")
    assert set(scores) == {"accuracy", "macro_f1", "metal_f1"}
    assert all(math.isfinite(v) for v in scores.values())


def test_a_replay_cache_must_have_the_training_zooms(toy_set, toy_cache, tmp_path):
    replay = write_cache(toy_set, tmp_path / "replay", zooms=(19,))
    cfg = TrainConfig(**TINY, replay_fraction=0.5)
    with pytest.raises(ValueError, match="replay cache .* zoom 20"):
        train(cfg, toy_cache, toy_cache, tmp_path / "run", device="cpu", replay_cache=replay)


def test_keep_init_needs_init_from(toy_cache, tmp_path):
    with pytest.raises(ValueError, match="init_from"):
        train(TrainConfig(**TINY, keep_init=True), toy_cache, toy_cache, tmp_path / "run", device="cpu")


@pytest.fixture
def short_epochs(monkeypatch):
    """Cuts every epoch to its first batch of 4; returns the settings each DataLoader was made with."""
    seen = []

    def loader(dataset, **settings):
        seen.append(settings)
        return DataLoader(Subset(dataset, range(4)), **settings)

    monkeypatch.setattr(train_mod, "DataLoader", loader)
    return seen


def test_base_kept_when_nothing_beats_it(toy_cache, tmp_path, short_epochs):
    base, path = _saved_base(tmp_path)
    out = tmp_path / "ft"
    settings = dict(epochs=5, batch_size=4, learning_rate=0.0, seed=1, device="cpu")
    result = finetune(toy_cache, toy_cache, path, out, **settings)
    assert result.best_epoch == -1
    assert (
        result.epochs_run == len(result.train_losses) == len(result.val_losses) == 4
    )  # warm-up 1, then patience 3
    best = torch.load(out / "best.pt", weights_only=True)
    assert best["epoch"] == -1 and best["score"] == result.best_score
    assert best["model"].keys() == base.keys()
    assert all(torch.equal(best["model"][k], base[k]) for k in base)
    assert score_checkpoint(out / "best.pt", toy_cache, "cpu") == score_checkpoint(path, toy_cache, "cpu")
    assert finetune(toy_cache, toy_cache, path, out, **settings) == result  # finished: nothing is trained


def test_an_epoch_that_beats_the_base_replaces_it(toy_cache, tmp_path, short_epochs, monkeypatch):
    base, path = _saved_base(tmp_path)
    scores = iter([0.5, 0.4, 0.6])  # the base, then two epochs
    real = train_mod.evaluate_cache
    monkeypatch.setattr(
        train_mod,
        "evaluate_cache",
        lambda model, cache, zoom, *a, **k: (
            real(model, cache, zoom, *a, **k) | {"macro_f1": next(scores) if zoom == 19 else 0.5}
        ),
    )
    out = tmp_path / "ft"
    result = finetune(
        toy_cache, toy_cache, path, out, epochs=2, batch_size=4, learning_rate=1e-3, seed=1, device="cpu"
    )
    assert (result.best_epoch, result.best_score) == (1, pytest.approx(0.55))
    best = torch.load(out / "best.pt", weights_only=True)
    assert best["epoch"] == 1
    assert not torch.equal(best["model"]["cls_head.weight"], base["cls_head.weight"])


@pytest.fixture
def scripted(metal_cache, tmp_path, short_epochs, monkeypatch):
    """Fine-tunes with validation results from a list: (macro-F1, loss, roofs right of 10) of the base model,
    then of each epoch."""
    _, path = _saved_base(tmp_path)

    def run(results, epochs=None, resume_after=None):
        script = iter(results)

        def evaluate(*_args, **_kwargs):
            f1, loss, right = next(script)
            y_true = np.zeros(10, np.int64)
            return {
                "macro_f1": f1,
                "loss": loss,
                "y_true": y_true,
                "y_pred": (np.arange(10) >= right).astype(int),
            }

        monkeypatch.setattr(train_mod, "evaluate_cache", evaluate)
        settings = dict(
            epochs=epochs or len(results) - 1, batch_size=4, learning_rate=1e-3, seed=1, device="cpu"
        )
        if resume_after is not None:
            finetune(metal_cache, metal_cache, path, tmp_path / "ft", **{**settings, "epochs": resume_after})
        return finetune(metal_cache, metal_cache, path, tmp_path / "ft", **settings)

    return run


def test_a_falling_loss_keeps_training_but_never_picks_the_epoch(scripted):
    falling = [(0.5, 2.0 - i / 10, 5) for i in range(7)]
    result = scripted(falling)
    assert result.epochs_run == 6  # patience 3 would stop after 4 on the score alone
    assert (result.best_epoch, result.best_score) == (-1, 0.5)


def test_the_loss_must_fall_below_the_lowest_so_far(scripted):
    # the base's loss is the first to beat; epoch 1 beats it, the epochs after it only beat the base
    result = scripted([(0.5, 2.0, 5), (0.5, 3.0, 5), (0.5, 1.0, 5), *[(0.5, 1.5, 5)] * 5])
    assert result.epochs_run == 5


def test_the_warm_up_does_not_count_as_waiting(scripted):
    assert scripted([(0.5, 2.0, 5)] * 8).epochs_run == 4


def test_a_resumed_run_remembers_the_lowest_loss_and_the_base(scripted):
    results = [(0.5, 2.0, 5), (0.5, 1.0, 5), *[(0.5, 1.5, 5)] * 2, (0.9, 1.5, 4), (0.9, 1.5, 9)]
    result = scripted(results, resume_after=2)
    assert (result.epochs_run, result.best_epoch) == (4, -1)


def test_an_epoch_with_fewer_roofs_right_than_the_base_is_refused(scripted):
    result = scripted([(0.5, 2.0, 9), (0.9, 3.0, 8), (0.8, 3.0, 9), (0.95, 3.0, 8)])
    assert (result.best_epoch, result.best_score) == (1, 0.8)


def test_refused_epochs_count_as_waiting(scripted):
    result = scripted([(0.5, 2.0, 9), *[(0.9, 3.0, 8)] * 6])
    assert (result.best_epoch, result.epochs_run) == (-1, 4)


def test_finetune_uses_no_workers(toy_cache, tmp_path, short_epochs):
    _, path = _saved_base(tmp_path)
    finetune(
        toy_cache,
        toy_cache,
        path,
        tmp_path / "ft",
        epochs=1,
        batch_size=4,
        learning_rate=1e-4,
        seed=1,
        device="cpu",
    )
    assert [s["num_workers"] for s in short_epochs] == [0]


def test_score_lists_only_present_classes(toy_cache, tmp_path):
    result = train(TrainConfig(**{**TINY, "epochs": 1}), toy_cache, toy_cache, tmp_path / "run", device="cpu")
    scores = score_checkpoint(tmp_path / "run" / "best.pt", toy_cache, device="cpu")
    f1 = [scores[f"{c}_f1"] for c in CLASSES[:4]]
    assert set(scores) == {"accuracy", "macro_f1", *(f"{c}_f1" for c in CLASSES[:4])}
    assert scores["macro_f1"] == result.best_score == pytest.approx(sum(f1) / 4)
    assert 0 <= scores["accuracy"] <= 1


def test_scoring_a_cache_without_roofs_raises(tmp_path):
    _, path = _saved_base(tmp_path)
    CacheWriter(tmp_path / "empty").close()
    with pytest.raises(ValueError, match="no roofs"):
        score_checkpoint(path, RoofCache.open(tmp_path / "empty"), device="cpu")


def _broken(path):
    """The checkpoint with one weight matrix turned to NaN: its predictions are all class 0, metal."""
    state = torch.load(path, weights_only=True)
    state["model"]["cls_head.weight"].fill_(math.nan)
    save_checkpoint(state, path.with_name("broken.pt"))
    return path.with_name("broken.pt")


@pytest.fixture
def metal_cache(toy_set, tmp_path):
    return write_cache(toy_set, tmp_path / "metal", zooms=(19,), n_classes=1)


def test_an_epoch_with_nan_loss_never_replaces_the_base(metal_cache, tmp_path, short_epochs, monkeypatch):
    base, path = _saved_base(tmp_path)
    monkeypatch.setattr(train_mod, "lr_factor", lambda *a: math.nan)  # every weight is NaN after one step
    out = tmp_path / "ft"
    result = finetune(
        metal_cache, metal_cache, path, out, epochs=5, batch_size=4, learning_rate=1e-3, seed=1, device="cpu"
    )
    assert result.best_epoch == -1 and result.best_score < 1
    assert result.epochs_run == 4 and all(math.isnan(v) for v in result.val_losses)  # warm-up 1, patience 3
    best = torch.load(out / "best.pt", weights_only=True)["model"]
    assert all(torch.equal(best[k], base[k]) for k in base)


def test_starting_weights_with_nan_loss_are_refused(metal_cache, tmp_path, short_epochs):
    broken = _broken(_saved_base(tmp_path)[1])
    out = tmp_path / "ft"
    with pytest.raises(ValueError, match="broken.pt gives no valid predictions"):
        finetune(
            metal_cache,
            metal_cache,
            broken,
            out,
            epochs=1,
            batch_size=4,
            learning_rate=1e-3,
            seed=1,
            device="cpu",
        )
    assert not (out / "best.pt").exists()


def test_scoring_a_checkpoint_with_nan_loss_raises(metal_cache, tmp_path):
    broken = _broken(_saved_base(tmp_path)[1])
    with pytest.raises(ValueError, match="broken.pt gives no valid predictions"):
        score_checkpoint(broken, metal_cache, device="cpu")


@pytest.mark.parametrize(("device", "advised"), [("cuda", True), ("cpu", False)])
def test_only_a_graphics_card_run_is_told_to_use_the_cpu(metal_cache, monkeypatch, device, advised):
    broken_scores = {19: {"loss": math.nan}}
    monkeypatch.setattr(train_mod, "_evaluate_zooms", lambda *a: broken_scores)
    with pytest.raises(ValueError, match="broken.pt gives no valid predictions.*damaged") as error:
        train_mod._evaluate_checkpoint(
            "broken.pt", None, metal_cache, TrainConfig(**TINY), torch.device(device), amp=False
        )
    assert ("run on the CPU" in str(error.value)) is advised
    assert ("graphics card" in str(error.value)) is advised


def test_an_empty_validation_cache_is_refused_before_training(toy_cache, tmp_path):
    CacheWriter(tmp_path / "empty").close()
    with pytest.raises(ValueError, match="no roofs"):
        train(TrainConfig(**TINY), toy_cache, RoofCache.open(tmp_path / "empty"), tmp_path / "run", "cpu")
    assert not (tmp_path / "run").exists()


def test_training_samples_are_writable(toy_cache):
    """torch.from_numpy warns about read-only arrays, which a mapper would see in the log."""
    for epoch in range(8):  # a rotation by 0 degrees passes the resized arrays on without a copy
        image, weights, _ = make_sample(toy_cache, 0, 19, np.random.default_rng(epoch))
        assert image.flags.writeable and weights.flags.writeable


def test_chip_counts_add_up_to_the_scores_of_the_checkpoint(toy_set, tmp_path):
    from fair_rooftop.evaluate import scores_from_counts

    cache = write_cache(toy_set, tmp_path / "z19", zooms=(19,))
    _, path = _saved_base(tmp_path)
    counts = chip_counts(path, cache, "cpu")
    assert len(counts) > 1
    assert set(counts) <= {p.name for p in (toy_set / "oam").glob("OAM-*-19.tif")}
    summed = {k: sum(c[k] for c in counts.values()) for k in next(iter(counts.values()))}
    assert scores_from_counts(summed) == pytest.approx(score_checkpoint(path, cache, "cpu"))


def test_the_base_model_keeps_the_default_threshold(metal_cache, tmp_path, monkeypatch):
    base, path = _saved_base(tmp_path)
    save_checkpoint({"model": base, "config": {}, "epoch": -1, "score": 0.0}, path)
    monkeypatch.setattr(train_mod, "evaluate_cache", lambda *a: pytest.fail("no roof should be read"))
    assert fit_threshold(path, metal_cache, metal_cache, seed=1, device="cpu") == {"threshold": 0.5}


def test_threshold_is_fitted_on_a_sample_of_the_training_roofs(metal_cache, tmp_path, monkeypatch):
    _, path = _saved_base(tmp_path)
    monkeypatch.setattr(train_mod, "TUNE_ROOFS", 3)
    read = []

    def evaluate(model, cache, zoom, batch_size, device, amp, smoothing, roofs=None):
        n = cache.n_roofs if roofs is None else len(roofs)
        read.append(n)
        zeros = np.zeros(n, np.int64)
        return {"loss": 1.0, "y_true": zeros, "y_pred": zeros, "confidence": np.full(n, 0.42)}

    monkeypatch.setattr(train_mod, "evaluate_cache", evaluate)
    got = fit_threshold(path, metal_cache, metal_cache, seed=1, device="cpu")
    assert read == [3, metal_cache.n_roofs] and metal_cache.n_roofs > 3
    assert got["threshold"] == 0.4  # every roof is right at a confidence of 0.42


def test_evaluating_some_roofs_gives_their_answers(metal_cache):
    torch.manual_seed(0)
    model = RoofClassifier(pretrained=False)
    everything = train_mod.evaluate_cache(model, metal_cache, 19, 8, "cpu")
    some = train_mod.evaluate_cache(model, metal_cache, 19, 8, "cpu", roofs=np.array([1, 4]))
    np.testing.assert_allclose(some["confidence"], everything["confidence"][[1, 4]], rtol=1e-4)
    assert len(some["y_true"]) == 2
