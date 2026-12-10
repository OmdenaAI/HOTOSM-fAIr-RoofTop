"""Colab entry point: train a run from a config, then score its checkpoint per class.

    python -m experiments.run train experiments/configs/base.yaml base-v1
    python -m experiments.run eval base-v1 --group base --split val

Caches are read from <cache>/<group>/<split> (built by experiments.extract_crops); run outputs go to
<runs>/<run id>: config.json, env.json, metrics.csv, last.pt, best.pt. Re-running the same command after a
disconnect resumes from last.pt; a different config for an existing run id is refused.

`eval` scores <checkpoint>.pt on the plain crops of one cache at z19 and z20 and writes
<runs>/<run id>/eval/<checkpoint>-<group>-<split>.json: per-class precision, recall, F1, support, macro-F1,
accuracy and the confusion matrix (rows = true class) for each zoom.
"""

import argparse
import json
import logging
import platform
import subprocess
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive/fAIr-RoofTop")
CACHE_ROOT = Path("/content/cache/crops")
CONFIG_KEYS = ("data", "hyperparameters")
DATA_KEYS = ("group", "train_split", "val_split")

log = logging.getLogger(__name__)


def load_config(path: Path) -> dict:
    """Read a run config; unknown or missing keys raise."""
    import yaml

    conf = yaml.safe_load(Path(path).read_text())
    if not isinstance(conf, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    unknown = sorted(set(conf) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown config keys {unknown}")
    data = conf.get("data") or {}
    if sorted(data) != sorted(DATA_KEYS):
        raise ValueError(f"{path}: data needs exactly {list(DATA_KEYS)}, got {sorted(data)}")
    conf["hyperparameters"] = conf.get("hyperparameters") or {}
    return conf


def env_info() -> dict:
    import timm
    import torch

    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    return {
        "git_sha": sha,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "cuda_device": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def cmd_train(config: Path, run_id: str, cache: Path, runs: Path) -> None:
    from fair_rooftop.dataset import RoofCache
    from fair_rooftop.train import TrainConfig, train

    conf = load_config(config)
    cfg = TrainConfig.from_dict(conf["hyperparameters"])
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != conf:
        raise ValueError(f"{out} was started with a different config; use a new run id")
    saved.write_text(json.dumps(conf, indent=2))
    (out / "env.json").write_text(json.dumps(env_info(), indent=2))
    data = conf["data"]
    train_cache = RoofCache.open(cache / data["group"] / data["train_split"])
    val_cache = RoofCache.open(cache / data["group"] / data["val_split"])
    log.info("train %d roofs, val %d roofs -> %s", train_cache.n_roofs, val_cache.n_roofs, out)
    result = train(cfg, train_cache, val_cache, out)
    log.info("done: %s", result)


def cmd_eval(run_id: str, group: str, split: str, checkpoint: str, cache: Path, runs: Path) -> Path:
    import torch

    from fair_rooftop.dataset import RoofCache
    from fair_rooftop.evaluate import report
    from fair_rooftop.model import RoofClassifier
    from fair_rooftop.params import CLASSES
    from fair_rooftop.train import TrainConfig, evaluate_cache

    run_dir = runs / run_id
    path = run_dir / f"{checkpoint}.pt"
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint {path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=device, weights_only=True)
    cfg = TrainConfig.from_dict(state["config"])
    model = RoofClassifier(backbone=cfg.backbone, pretrained=False).to(device)
    model.load_state_dict(state["model"])
    data = RoofCache.open(cache / group / split)
    amp = cfg.amp and device.type == "cuda"  # same arithmetic as the validation pass in training

    zooms = {}
    for zoom in (19, 20):
        res = evaluate_cache(model, data, zoom, cfg.val_batch_size, device, amp)
        zooms[str(zoom)] = report(res["y_true"], res["y_pred"])
    out = {
        "run_id": run_id,
        "checkpoint": checkpoint,
        "epoch": state["epoch"],
        "group": group,
        "split": split,
        "zooms": zooms,
    }
    dest = run_dir / "eval" / f"{checkpoint}-{group}-{split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))

    log.info("%s epoch %d on %s/%s (%d roofs)", checkpoint, state["epoch"], group, split, data.n_roofs)
    log.info("%-10s %8s %8s %8s", "class", "support", "F1 z19", "F1 z20")
    for name in CLASSES:
        z19, z20 = zooms["19"]["classes"][name], zooms["20"]["classes"][name]
        log.info("%-10s %8d %8.3f %8.3f", name, z19["support"], z19["f1"], z20["f1"])
    log.info("%-10s %8s %8.3f %8.3f", "macro", "", zooms["19"]["macro_f1"], zooms["20"]["macro_f1"])
    log.info("-> %s", dest)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("config", type=Path)
    t.add_argument("run_id")
    t.add_argument("--cache", type=Path, default=CACHE_ROOT)
    t.add_argument("--runs", type=Path, default=DRIVE_ROOT / "runs")
    e = sub.add_parser("eval")
    e.add_argument("run_id")
    e.add_argument("--group", default="base")
    e.add_argument("--split", default="val")
    e.add_argument("--checkpoint", default="best", choices=["best", "last"])
    e.add_argument("--cache", type=Path, default=CACHE_ROOT)
    e.add_argument("--runs", type=Path, default=DRIVE_ROOT / "runs")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "train":
        cmd_train(args.config, args.run_id, args.cache, args.runs)
    elif args.cmd == "eval":
        cmd_eval(args.run_id, args.group, args.split, args.checkpoint, args.cache, args.runs)


if __name__ == "__main__":
    main()
