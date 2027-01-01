"""Training loop (design doc §6): layer-decayed AdamW, cosine schedule, early stopping, resume.

Fine-tuning starts from a checkpoint's weights (`init_from`) and may draw a share of each epoch from a replay
set (`replay_fraction`). `finetune` is the fixed recipe for one mapper's area; `score_checkpoint` scores the
result and the base model alike."""

import csv
import dataclasses
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from fair_rooftop.dataset import RoofCache, make_sample, plan_mixed
from fair_rooftop.evaluate import macro_f1, merc_block, report, roof_counts, tune_threshold
from fair_rooftop.model import BACKBONE, RoofClassifier, load_checkpoint, pool_logits_torch
from fair_rooftop.params import CONFIDENCE_THRESHOLD, ZOOMS

TUNE_ROOFS = 1000  # training roofs that `fit_threshold` reads: about 80 s on a laptop's processor

log = logging.getLogger(__name__)

METRICS_FIELDS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_accuracy",
    "val_f1_z19",  # empty when the validation cache lacks the zoom
    "val_f1_z20",
    "val_score",
    "lr_backbone",
    "seconds",
]


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 64
    samples_per_epoch: int = 20000
    backbone_lr: float = 2e-5
    head_lr: float = 1e-3
    layer_decay: float = 0.75
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    label_smoothing: float = 0.1
    drop_path: float = 0.1
    patience: int = 5  # epochs in a row with no new best score and no new lowest loss; the warm-up is free
    min_delta: float = 0.0
    amp: bool = True
    seed: int = 42
    workers: int = 4
    pretrained: bool = True
    backbone: str = BACKBONE
    val_batch_size: int = 128
    init_from: str | None = None  # checkpoint whose weights a fine-tune starts from (e.g. the base best.pt)
    replay_fraction: float = 0.0  # share of each epoch drawn from the replay cache
    keep_init: bool = False  # score init_from's weights first, as epoch -1; best.pt keeps them until beaten

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown training settings {unknown}")
        return cls(**d)


@dataclass
class TrainResult:
    best_epoch: int
    best_score: float
    epochs_run: int
    train_losses: list[float]  # one per epoch, those before a resume included; NaN if metrics.csv has none
    val_losses: list[float]


def _layer_id(name: str, n_blocks: int) -> int:
    """-1 for embeddings and tokens, b for block b, n_blocks for the final norm."""
    if name.startswith("backbone.blocks."):
        return int(name.split(".")[2])
    if name.startswith("backbone.norm") or name.startswith("backbone.fc_norm"):
        return n_blocks
    return -1


def param_groups(model: RoofClassifier, cfg: TrainConfig) -> list[dict]:
    """AdamW groups: block b gets backbone_lr * layer_decay ** (last - b), embeddings one step lower, the
    final norm backbone_lr, the heads head_lr. No weight decay on 1-D parameters and on the tokens."""
    n_blocks = len(model.backbone.blocks)
    groups: dict[tuple[float, float], list] = {}
    for name, param in model.named_parameters():
        if name.startswith(("cls_head", "tok_head")):
            lr = cfg.head_lr
        else:
            layer = min(_layer_id(name, n_blocks), n_blocks - 1)
            lr = cfg.backbone_lr * cfg.layer_decay ** (n_blocks - 1 - layer)
        no_decay = param.ndim <= 1 or name.endswith(("cls_token", "reg_token", "pos_embed"))
        groups.setdefault((lr, 0.0 if no_decay else cfg.weight_decay), []).append(param)
    return [{"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up from 0 to 1 over `warmup` steps, then cosine from 1 to 0 at `total`."""
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def save_checkpoint(state: dict, path: Path) -> None:
    """Write to a temporary file first; the old checkpoint is replaced only by a complete new one."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    if tmp.stat().st_size == 0:
        raise OSError(f"{tmp} is empty")
    os.replace(tmp, path)


class _PlanDataset(Dataset):
    """Rows of (set, roof, zoom) from `plan_mixed`; set indexes `caches`."""

    def __init__(self, caches: list[RoofCache], plan: np.ndarray, seed: int, epoch: int):
        self.caches, self.plan, self.seed, self.epoch = caches, plan, seed, epoch

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, k):
        c, i, zoom = (int(v) for v in self.plan[k])
        rng = np.random.default_rng([self.seed, self.epoch, k])
        image, weights, label = make_sample(self.caches[c], i, zoom, rng)
        return torch.from_numpy(image), torch.from_numpy(weights), label


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


@torch.no_grad()
def evaluate_cache(
    model,
    cache: RoofCache,
    zoom: int,
    batch_size: int,
    device,
    amp: bool = False,
    label_smoothing: float = 0.0,
    roofs: np.ndarray | None = None,
) -> dict:
    """Macro-F1 and mean cross-entropy (`loss`) of the plain (unaugmented) crops of every roof in a cache at
    one zoom, or of the numbers in `roofs`, with each roof's predicted class (`y_pred`) and its probability
    (`confidence`)."""
    roofs = np.arange(cache.n_roofs) if roofs is None else roofs
    y_true = cache.labels[roofs]
    device = torch.device(device)
    model.eval()
    preds, confs, loss_sum = [], [], 0.0
    for start in range(0, len(roofs), batch_size):
        samples = [make_sample(cache, int(i), zoom) for i in roofs[start : start + batch_size]]
        image = torch.from_numpy(np.stack([s[0] for s in samples])).to(device)
        weights = torch.from_numpy(np.stack([s[1] for s in samples])).to(device)
        with _autocast(device, amp):
            cls, tok = model(image)
        logits = pool_logits_torch(cls.float(), tok.float(), weights)
        label = torch.tensor([s[2] for s in samples], device=device)
        loss_sum += F.cross_entropy(logits, label, label_smoothing=label_smoothing, reduction="sum").item()
        conf, pred = logits.softmax(1).max(1)
        preds.append(pred.cpu().numpy())
        confs.append(conf.cpu().numpy())
    y_pred = np.concatenate(preds) if preds else np.zeros(0, np.int64)
    confidence = np.concatenate(confs) if confs else np.zeros(0, np.float32)
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "loss": loss_sum / max(1, len(roofs)),
        "y_true": y_true,
        "y_pred": y_pred,
        "confidence": confidence,
    }


def _check_has_roofs(cache: RoofCache) -> None:
    if not cache.n_roofs:
        raise ValueError(f"the crop cache {cache.root} has no roofs, so there is nothing to score on")


def _evaluate_zooms(model, cache: RoofCache, cfg: TrainConfig, device, amp: bool) -> dict[int, dict]:
    """`evaluate_cache` at every zoom the cache has, with the training loss."""
    return {
        zoom: evaluate_cache(model, cache, zoom, cfg.val_batch_size, device, amp, cfg.label_smoothing)
        for zoom in cache.zooms
    }


def _zoom_mean(by_zoom: dict[int, dict], key: str) -> float:
    return float(np.mean([r[key] for r in by_zoom.values()]))


def _n_correct(by_zoom: dict[int, dict]) -> int:
    """Right answers over all zooms; a count, because a mean of accuracies can differ by rounding alone."""
    return sum(int((r["y_true"] == r["y_pred"]).sum()) for r in by_zoom.values())


def _is_valid(by_zoom: dict[int, dict]) -> bool:
    """Whether the loss is finite. The scores do not show it: NaN logits count as class 0, so a broken model
    looks perfect where every roof is metal."""
    return math.isfinite(_zoom_mean(by_zoom, "loss"))


def _evaluate_checkpoint(
    checkpoint: Path | str, model, cache: RoofCache, cfg: TrainConfig, device: torch.device, amp: bool
) -> dict[int, dict]:
    """`_evaluate_zooms` of the model loaded from `checkpoint`; raises if its loss is not finite."""
    by_zoom = _evaluate_zooms(model, cache, cfg, device, amp)
    _check_valid(checkpoint, by_zoom, device)
    return by_zoom


def _check_valid(checkpoint: Path | str, by_zoom: dict[int, dict], device: torch.device) -> None:
    if not _is_valid(by_zoom):
        cause, advice = "the file is damaged", "Use another checkpoint"
        if device.type != "cpu":
            cause += " or this graphics card cannot run it"
            advice += ", or run on the CPU"
        loss = _zoom_mean(by_zoom, "loss")
        raise ValueError(f"{checkpoint} gives no valid predictions (its loss is {loss}): {cause}. {advice}")


def _truncate_metrics(path: Path, last_epoch: int) -> None:
    """Keep only rows up to `last_epoch`: a row can outlive its last.pt (crash, or Drive syncing the small
    CSV before the checkpoint)."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= last_epoch]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _append_metrics(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _read_losses(path: Path, epochs: int) -> tuple[list[float], list[float]]:
    """The training and validation loss of the first `epochs` epochs from metrics.csv, which also has the
    epochs before a resume. NaN where it has none: `val_loss` is newer than some runs."""
    rows = {}
    if path.exists():
        with open(path, newline="") as f:
            rows = {int(r["epoch"]): r for r in csv.DictReader(f)}

    def column(name: str) -> list[float]:
        return [float(rows.get(epoch, {}).get(name) or "nan") for epoch in range(epochs)]

    return column("train_loss"), column("val_loss")


def _save_best(path: Path, model: RoofClassifier, cfg: TrainConfig, epoch: int, score: float) -> None:
    state = {"model": model.state_dict(), "config": dataclasses.asdict(cfg), "epoch": epoch, "score": score}
    save_checkpoint(state, path)


def train(
    cfg: TrainConfig,
    train_cache: RoofCache,
    val_cache: RoofCache,
    out_dir: Path,
    device: str | None = None,
    replay_cache: RoofCache | None = None,
) -> TrainResult:
    """Train, keeping last.pt (resumable) and best.pt (best val score) in out_dir; resumes from last.pt.
    A new run starts from `cfg.init_from`'s weights when set (optimizer, schedule and epochs start fresh);
    `cfg.replay_fraction` of each epoch is drawn from `replay_cache`. Crops are drawn at the zooms of
    `train_cache`; the score is the macro-F1 on `val_cache`, averaged over its zooms. With `cfg.keep_init` an
    epoch must also get at least as many of its roofs right as the starting weights: macro-F1 can rise on a
    few rare roofs while many common ones turn wrong. Training goes on while the validation loss still reaches
    new lows, but the loss never picks the epoch."""
    if cfg.replay_fraction > 0:
        if replay_cache is None:
            raise ValueError("replay_fraction > 0 needs a replay cache")
        lacking = sorted(set(train_cache.zooms) - set(replay_cache.zooms))
        if lacking:
            raise ValueError(
                f"the replay cache {replay_cache.root} has no crops at zoom {lacking[0]}, which the training "
                f"cache has: build it again with zooms {train_cache.zooms}"
            )
    if cfg.keep_init and not cfg.init_from:
        raise ValueError("keep_init keeps the weights of a checkpoint: set init_from to that checkpoint")
    _check_has_roofs(val_cache)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = cfg.amp and device.type == "cuda"
    torch.manual_seed(cfg.seed)

    model = RoofClassifier(backbone=cfg.backbone, drop_path=cfg.drop_path, pretrained=cfg.pretrained).to(
        device
    )
    optimizer = torch.optim.AdamW(param_groups(model, cfg))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    # the group holding the top block's weights, whose learning rate metrics.csv reports
    top_group = next(
        g
        for g, group in enumerate(optimizer.param_groups)
        if group["base_lr"] == cfg.backbone_lr and group["weight_decay"] > 0
    )

    steps_per_epoch = math.ceil(cfg.samples_per_epoch / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch

    start_epoch, best_score, best_epoch, bad_epochs = 0, -math.inf, -1, 0
    lowest_loss, init_correct = math.inf, 0
    last_path, best_path, metrics_path = (out_dir / n for n in ("last.pt", "best.pt", "metrics.csv"))
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_score, best_epoch, bad_epochs = state["best_score"], state["best_epoch"], state["bad_epochs"]
        # a last.pt from before v0.3.0 has neither, so its run goes on without that check
        lowest_loss, init_correct = state.get("lowest_loss", math.inf), state.get("init_correct", 0)
        if best_path.exists():  # best.pt is written before last.pt and may be newer
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            if best["score"] > best_score:
                best_score, best_epoch = best["score"], best["epoch"]
    elif cfg.init_from:
        model.load_state_dict(torch.load(cfg.init_from, map_location=device, weights_only=True)["model"])
        log.info("starting from the weights of %s", cfg.init_from)
        if cfg.keep_init:
            val = _evaluate_checkpoint(cfg.init_from, model, val_cache, cfg, device, amp)
            best_score, lowest_loss = _zoom_mean(val, "macro_f1"), _zoom_mean(val, "loss")
            init_correct = _n_correct(val)
            _save_best(best_path, model, cfg, best_epoch, best_score)
            log.info(
                "their val macro-F1 is %.4f; to replace them, an epoch must beat it and get %d or more right",
                best_score,
                init_correct,
            )
    _truncate_metrics(metrics_path, start_epoch - 1)

    epoch = start_epoch - 1
    for epoch in range(start_epoch, cfg.epochs):
        if bad_epochs >= cfg.patience:
            epoch -= 1
            break
        t0 = time.time()
        model.train()
        replay_labels = replay_cache.labels if replay_cache is not None else None
        plan = plan_mixed(
            train_cache.labels,
            replay_labels,
            cfg.samples_per_epoch,
            cfg.replay_fraction,
            cfg.seed,
            epoch,
            train_cache.zooms,
        )
        loader = DataLoader(
            _PlanDataset([train_cache, replay_cache], plan, cfg.seed, epoch),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.workers,
            pin_memory=device.type == "cuda",
        )
        losses = []
        for b, (image, weights, label) in enumerate(loader):
            factor = lr_factor(epoch * steps_per_epoch + b, total_steps, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            image, weights, label = image.to(device), weights.to(device), label.to(device)
            with _autocast(device, amp):
                cls, tok = model(image)
            logits = pool_logits_torch(cls.float(), tok.float(), weights)
            loss = F.cross_entropy(logits, label, label_smoothing=cfg.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())

        val = _evaluate_zooms(model, val_cache, cfg, device, amp)
        score, val_loss, correct = _zoom_mean(val, "macro_f1"), _zoom_mean(val, "loss"), _n_correct(val)
        improved = _is_valid(val) and score > best_score + cfg.min_delta
        if improved and correct < init_correct:
            log.info("epoch %d: not kept, %d right, the start had %d", epoch, correct, init_correct)
            improved = False
        if improved:
            best_score, best_epoch = score, epoch
            _save_best(best_path, model, cfg, epoch, score)
        new_low = val_loss < lowest_loss  # False for NaN
        if new_low:
            lowest_loss = val_loss
        bad_epochs = 0 if improved or new_low or epoch < cfg.warmup_epochs else bad_epochs + 1
        _append_metrics(
            metrics_path,
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_loss": val_loss,
                "val_accuracy": correct / sum(len(r["y_true"]) for r in val.values()),
                **{f"val_f1_z{zoom}": val[zoom]["macro_f1"] for zoom in ZOOMS if zoom in val},
                "val_score": score,
                "lr_backbone": optimizer.param_groups[top_group]["lr"],
                "seconds": round(time.time() - t0, 1),
            },
        )
        save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "lowest_loss": lowest_loss,
                "init_correct": init_correct,
                "config": dataclasses.asdict(cfg),
            },
            last_path,
        )
        log.info(
            "epoch %d: loss %.4f, val loss %.4f, val macro-F1 %s (score %.4f; best %.4f, epoch %d) %.0f s",
            epoch,
            float(np.mean(losses)) if losses else float("nan"),
            val_loss,
            " ".join(f"z{zoom} {r['macro_f1']:.4f}" for zoom, r in val.items()),
            score,
            best_score,
            best_epoch,
            time.time() - t0,
        )
    train_losses, val_losses = _read_losses(metrics_path, epoch + 1)
    return TrainResult(
        best_epoch=best_epoch,
        best_score=float(best_score),
        epochs_run=epoch + 1,
        train_losses=train_losses,
        val_losses=val_losses,
    )


def finetune(
    train_cache: RoofCache,
    val_cache: RoofCache,
    init_from: Path,
    out_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: str | None = None,
) -> TrainResult:
    """Fine-tune the checkpoint `init_from` on one mapper's area, with the recipe tested in
    experiments/configs/small-area.yaml; `learning_rate` is the heads', the backbone gets a thirtieth.

    <out_dir>/best.pt holds the best epoch's weights, or `init_from`'s own if no epoch has a higher macro-F1
    on `val_cache` with at least as many roofs right (`best_epoch` is then -1). A run that was cut off
    resumes, so give each new run its own `out_dir`.
    """
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        samples_per_epoch=1000,
        backbone_lr=learning_rate / 30,
        head_lr=learning_rate,
        layer_decay=0.75,
        weight_decay=0.05,
        warmup_epochs=1,
        label_smoothing=0.1,
        drop_path=0.1,
        patience=3,
        seed=seed,
        workers=0,  # fAIr's container has 64 MB of shared memory, too little for loader workers
        pretrained=False,  # the weights come from init_from
        init_from=str(init_from),
        keep_init=True,
    )
    return train(cfg, train_cache, val_cache, out_dir, device)


def score_checkpoint(checkpoint: Path, cache: RoofCache, device: str | None = None) -> dict[str, float]:
    """`accuracy`, `macro_f1` and `<class>_f1` of a checkpoint on the plain crops of a cache, averaged over
    the cache's zooms. Only classes that the cache's roofs have get an F1."""
    _check_has_roofs(cache)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, state = load_checkpoint(checkpoint, device)
    cfg = TrainConfig.from_dict(state["config"])
    amp = cfg.amp and device.type == "cuda"  # same arithmetic as the validation pass in training
    by_zoom = {}
    for zoom, r in _evaluate_checkpoint(checkpoint, model, cache, cfg, device, amp).items():
        rep = report(r["y_true"], r["y_pred"])
        f1 = {f"{name}_f1": c["f1"] for name, c in rep["classes"].items() if c["support"]}
        by_zoom[zoom] = {"accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], **f1}
    return {key: _zoom_mean(by_zoom, key) for key in by_zoom[cache.zooms[0]]}


def _predict_checkpoint(
    checkpoint: Path, caches: list[tuple[RoofCache, np.ndarray | None]], device: str | None
) -> list[dict]:
    """`evaluate_cache` of a checkpoint on each (one-zoom cache, roofs); raises if a loss is not finite."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, state = load_checkpoint(checkpoint, device)
    cfg = TrainConfig.from_dict(state["config"])
    amp = cfg.amp and device.type == "cuda"
    out = []
    for cache, roofs in caches:
        _check_has_roofs(cache)
        (zoom,) = cache.zooms
        out.append(
            evaluate_cache(model, cache, zoom, cfg.val_batch_size, device, amp, cfg.label_smoothing, roofs)
        )
        _check_valid(checkpoint, {zoom: out[-1]}, device)
    return out


def chip_counts(checkpoint: Path, cache: RoofCache, device: str | None = None) -> dict[str, dict[str, int]]:
    """`evaluate.roof_counts` of a checkpoint for each chip of a one-zoom cache, by chip name. Summed over the
    chips, `evaluate.scores_from_counts` gives the numbers of `score_checkpoint`."""
    (r,) = _predict_checkpoint(checkpoint, [(cache, None)], device)
    (zoom,) = cache.zooms
    tiles = [merc_block(cache.geometry(i, zoom)[0], zoom).split("/") for i in range(cache.n_roofs)]
    chips = np.array([f"OAM-{x}-{y}-{z}.tif" for z, x, y in tiles])
    return {
        str(chip): roof_counts(r["y_true"][chips == chip], r["y_pred"][chips == chip])
        for chip in np.unique(chips)
    }


def fit_threshold(
    checkpoint: Path, train_cache: RoofCache, val_cache: RoofCache, seed: int, device: str | None = None
) -> dict[str, float]:
    """`evaluate.tune_threshold` for a checkpoint that `finetune` wrote, on up to TUNE_ROOFS random training
    roofs and all validation roofs. If the checkpoint holds the starting weights, the default stays and no
    roof is read: that threshold was chosen for them on far more roofs."""
    if torch.load(checkpoint, map_location="cpu", weights_only=True)["epoch"] == -1:
        return {"threshold": CONFIDENCE_THRESHOLD}
    order = np.random.default_rng(seed).permutation(train_cache.n_roofs)
    results = _predict_checkpoint(
        checkpoint, [(train_cache, np.sort(order[:TUNE_ROOFS])), (val_cache, None)], device
    )
    return tune_threshold(*(v for r in results for v in (r["confidence"], r["y_true"] == r["y_pred"])))
