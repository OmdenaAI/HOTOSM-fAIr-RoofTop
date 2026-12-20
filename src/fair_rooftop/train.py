"""Training loop (design doc §6): layer-decayed AdamW, cosine schedule, early stopping, resume.

Fine-tuning starts from a checkpoint's weights (`init_from`) and may draw a share of each epoch from a replay
set (`replay_fraction`)."""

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
from fair_rooftop.evaluate import macro_f1
from fair_rooftop.model import BACKBONE, RoofClassifier, pool_logits_torch

log = logging.getLogger(__name__)

METRICS_FIELDS = ["epoch", "train_loss", "val_f1_z19", "val_f1_z20", "val_score", "lr_backbone", "seconds"]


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
    patience: int = 5
    min_delta: float = 0.0
    amp: bool = True
    seed: int = 42
    workers: int = 4
    pretrained: bool = True
    backbone: str = BACKBONE
    val_batch_size: int = 128
    init_from: str | None = None  # checkpoint whose weights a fine-tune starts from (e.g. the base best.pt)
    replay_fraction: float = 0.0  # share of each epoch drawn from the replay cache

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
def evaluate_cache(model, cache: RoofCache, zoom: int, batch_size: int, device, amp: bool = False) -> dict:
    """Macro-F1 of the plain (unaugmented) crops of every roof in a cache at one zoom, with every roof's
    predicted class (`y_pred`) and its probability (`confidence`)."""
    device = torch.device(device)
    model.eval()
    preds, confs = [], []
    for start in range(0, cache.n_roofs, batch_size):
        samples = [make_sample(cache, i, zoom) for i in range(start, min(start + batch_size, cache.n_roofs))]
        image = torch.from_numpy(np.stack([s[0] for s in samples])).to(device)
        weights = torch.from_numpy(np.stack([s[1] for s in samples])).to(device)
        with _autocast(device, amp):
            cls, tok = model(image)
        conf, pred = pool_logits_torch(cls.float(), tok.float(), weights).softmax(1).max(1)
        preds.append(pred.cpu().numpy())
        confs.append(conf.cpu().numpy())
    y_pred = np.concatenate(preds) if preds else np.zeros(0, np.int64)
    confidence = np.concatenate(confs) if confs else np.zeros(0, np.float32)
    return {
        "macro_f1": macro_f1(cache.labels, y_pred),
        "y_true": cache.labels,
        "y_pred": y_pred,
        "confidence": confidence,
    }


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
    `cfg.replay_fraction` of each epoch is drawn from `replay_cache`."""
    if cfg.replay_fraction > 0 and replay_cache is None:
        raise ValueError("replay_fraction > 0 needs a replay cache")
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
    last_path = out_dir / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_score, best_epoch, bad_epochs = state["best_score"], state["best_epoch"], state["bad_epochs"]
        best_path = out_dir / "best.pt"
        if best_path.exists():  # best.pt is written before last.pt and may be newer
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            if best["score"] > best_score:
                best_score, best_epoch = best["score"], best["epoch"]
        _truncate_metrics(out_dir / "metrics.csv", state["epoch"])
    elif cfg.init_from:
        model.load_state_dict(torch.load(cfg.init_from, map_location=device, weights_only=True)["model"])
        log.info("starting from the weights of %s", cfg.init_from)

    epoch = start_epoch - 1
    for epoch in range(start_epoch, cfg.epochs):
        if bad_epochs >= cfg.patience:
            epoch -= 1
            break
        t0 = time.time()
        model.train()
        replay_labels = replay_cache.labels if replay_cache is not None else None
        plan = plan_mixed(
            train_cache.labels, replay_labels, cfg.samples_per_epoch, cfg.replay_fraction, cfg.seed, epoch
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

        f19 = evaluate_cache(model, val_cache, 19, cfg.val_batch_size, device, amp)["macro_f1"]
        f20 = evaluate_cache(model, val_cache, 20, cfg.val_batch_size, device, amp)["macro_f1"]
        score = (f19 + f20) / 2
        if score > best_score + cfg.min_delta:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            save_checkpoint(
                {
                    "model": model.state_dict(),
                    "config": dataclasses.asdict(cfg),
                    "epoch": epoch,
                    "score": score,
                },
                out_dir / "best.pt",
            )
        else:
            bad_epochs += 1
        _append_metrics(
            out_dir / "metrics.csv",
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_f1_z19": f19,
                "val_f1_z20": f20,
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
                "config": dataclasses.asdict(cfg),
            },
            last_path,
        )
        log.info(
            "epoch %d: loss %.4f, val macro-F1 z19 %.4f z20 %.4f (score %.4f; best %.4f, epoch %d) %.0f s",
            epoch,
            float(np.mean(losses)) if losses else float("nan"),
            f19,
            f20,
            score,
            best_score,
            best_epoch,
            time.time() - t0,
        )
    return TrainResult(best_epoch=best_epoch, best_score=float(best_score), epochs_run=epoch + 1)
