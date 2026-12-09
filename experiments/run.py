"""Colab entry point: train a run from a config.

    python -m experiments.run train experiments/configs/base.yaml base-v1

Caches are read from <cache>/<group>/<split> (built by experiments.extract_crops); run outputs go to
<runs>/<run id>: config.json, env.json, metrics.csv, last.pt, best.pt. Re-running the same command after a
disconnect resumes from last.pt; a different config for an existing run id is refused.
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("config", type=Path)
    t.add_argument("run_id")
    t.add_argument("--cache", type=Path, default=CACHE_ROOT)
    t.add_argument("--runs", type=Path, default=DRIVE_ROOT / "runs")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "train":
        cmd_train(args.config, args.run_id, args.cache, args.runs)


if __name__ == "__main__":
    main()
