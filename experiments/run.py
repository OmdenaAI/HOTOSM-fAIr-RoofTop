"""Colab entry point: train a run from a config, then score its checkpoint per class.

    python -m experiments.run train experiments/configs/base.yaml base-v1
    python -m experiments.run eval base-v1 --group base --split val

Caches are read from <cache>/<group>/<split> (built by experiments.extract_crops); run outputs go to
<runs>/<run id>: config.json, env.json, metrics.csv, last.pt, best.pt. Re-running the same command after a
disconnect resumes from last.pt; a different config for an existing run id is refused.

`eval` scores <checkpoint>.pt on the plain crops of one cache at z19 and z20 and writes
<runs>/<run id>/eval/<checkpoint>-<group>-<split>.json: per-class precision, recall, F1, support, macro-F1,
accuracy and the confusion matrix (rows = true class) for each zoom, with 95 % block-bootstrap intervals,
a report per source and the "checked" / "far" subsets; per-roof predictions go to <same name>-roofs.csv.

    python -m experiments.run eval base-v1 --group test_dar --split test \\
        --far-from base/train,base/val,base/test
    python -m experiments.run table base-v1      # every eval JSON of the run -> eval/summary.md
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


CHECKED_CLASSES = ("tiles", "concrete")  # Dar classes audited in step 8; scored on clean roofs in "checked"
FAR_ZOOM = 17  # the split block size (about 300 m)
BOOT_ZOOM = 16  # blocks drawn by the bootstrap when a roof has no `block` property


def _roof_blocks(cache, zoom: int) -> list[str]:
    from fair_rooftop.evaluate import merc_block

    return [merc_block(cache.geometry(i, 19)[0], zoom) for i in range(cache.n_roofs)]


def _scored(y_true, y_pred, blocks, n_boot: int, min_support: int) -> dict:
    from fair_rooftop.evaluate import block_bootstrap, report

    if not len(y_true):
        return {"n": 0}
    rep = report(y_true, y_pred, min_support=min_support)
    rep["ci"] = block_bootstrap(y_true, y_pred, blocks, n_boot=n_boot, min_support=min_support)
    return rep


def cmd_eval(
    run_id: str,
    group: str,
    split: str,
    checkpoint: str,
    cache: Path,
    runs: Path,
    n_boot: int = 1000,
    min_support: int = 20,
    far_from: tuple[str, ...] = (),
) -> Path:
    """Score <checkpoint>.pt on one cache. For each zoom: the full report with block-bootstrap intervals,
    one report per source, and the subsets "checked" (tiles and concrete only where the step-8 audit kept
    them, when the cache has audited roofs) and "far" (roofs whose z17 block holds no roof of the
    `far_from` caches, e.g. test_dar away from the Dar scenes in base). Per-roof predictions go to a CSV
    next to the JSON."""
    import csv

    import numpy as np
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

    roofs = data.roofs
    blocks = np.array(
        [r.get("block") or b for r, b in zip(roofs, _roof_blocks(data, BOOT_ZOOM), strict=True)], dtype=str
    )
    sources = np.array([str(r.get("source", "")) for r in roofs], dtype=str)
    clean = [r.get("clean") for r in roofs]  # labels.geojson writes the flag as "True"/"False" text
    subsets = {}
    if any(c is not None for c in clean):
        audited = {CLASSES.index(c) for c in CHECKED_CLASSES}
        subsets["checked"] = np.array(
            [lab not in audited or str(c) == "True" for lab, c in zip(data.labels, clean, strict=True)]
        )
    far_excluded = None
    if far_from:
        near = set()
        for name in far_from:
            near |= set(_roof_blocks(RoofCache.open(cache / name), FAR_ZOOM))
        subsets["far"] = np.array([b not in near for b in _roof_blocks(data, FAR_ZOOM)])
        far_excluded = int((~subsets["far"]).sum())

    zooms, preds = {}, {}
    for zoom in (19, 20):
        res = evaluate_cache(model, data, zoom, cfg.val_batch_size, device, amp)
        y_true, y_pred = res["y_true"], res["y_pred"]
        preds[zoom] = res
        rep = _scored(y_true, y_pred, blocks, n_boot, min_support)
        rep["by_source"] = {
            s: report(y_true[sources == s], y_pred[sources == s], min_support=min_support)
            for s in sorted(set(sources))
        }
        rep["subsets"] = {
            name: _scored(y_true[m], y_pred[m], blocks[m], n_boot, min_support) for name, m in subsets.items()
        }
        zooms[str(zoom)] = rep
    out = {
        "run_id": run_id,
        "checkpoint": checkpoint,
        "epoch": state["epoch"],
        "group": group,
        "split": split,
        "zooms": zooms,
    }
    if far_from:
        out["far_from"] = list(far_from)
        out["far_excluded"] = far_excluded
    dest = run_dir / "eval" / f"{checkpoint}-{group}-{split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))

    fields = ["roof_id", "source", "site", "block", "clean", "true"]
    fields += [f"{k}_z{z}" for z in (19, 20) for k in ("pred", "conf")]
    with open(dest.with_name(f"{dest.stem}-roofs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for i, roof in enumerate(roofs):
            row = {k: roof.get(k) for k in ("roof_id", "source", "site", "clean")}
            row["block"] = blocks[i]
            row["true"] = CLASSES[data.labels[i]]
            for z in (19, 20):
                row[f"pred_z{z}"] = CLASSES[preds[z]["y_pred"][i]]
                row[f"conf_z{z}"] = round(float(preds[z]["confidence"][i]), 4)
            w.writerow(row)

    log.info("%s epoch %d on %s/%s (%d roofs)", checkpoint, state["epoch"], group, split, data.n_roofs)
    log.info("%-10s %8s %8s %8s", "class", "support", "F1 z19", "F1 z20")
    for name in CLASSES:
        z19, z20 = zooms["19"]["classes"][name], zooms["20"]["classes"][name]
        log.info("%-10s %8d %8.3f %8.3f", name, z19["support"], z19["f1"], z20["f1"])
    for z in ("19", "20"):
        ci = zooms[z]["ci"]["macro_f1"]
        log.info("z%s macro-F1 %.3f (95%% %.3f-%.3f)", z, zooms[z]["macro_f1"], ci["lo"], ci["hi"])
    log.info("-> %s", dest)
    return dest


def _fmt(value, ci=None) -> str:
    if value is None or value != value:  # None or NaN
        return "–"
    if ci and ci.get("lo") is not None:
        return f"{value:.3f} ({ci['lo']:.3f}–{ci['hi']:.3f})"
    return f"{value:.3f}"


def cmd_table(run_id: str, runs: Path) -> Path:
    """Collect every <runs>/<run id>/eval/*.json into eval/summary.md: one row per set, subset and zoom
    (macro-F1 over all present classes and over the classes with at least min_support roofs, accuracy,
    all with 95 % block-bootstrap intervals), then per-class F1 and recall."""
    from fair_rooftop.params import CLASSES

    ev = runs / run_id / "eval"
    rows, cls_rows = [], []
    for path in sorted(ev.glob("*.json")):
        out = json.loads(path.read_text())
        name = f"{out['group']}/{out['split']}"
        for zoom, rep in out["zooms"].items():
            parts = [("all", rep)] + list(rep.get("subsets", {}).items())
            for subset, r in parts:
                if not r.get("n"):
                    continue
                ci = r.get("ci", {})
                label = name if subset == "all" else f"{name} ({subset})"
                small = ", ".join(r.get("small_classes", [])) or "–"
                rows.append(
                    f"| {label} | {out['checkpoint']} | z{zoom} | {r['n']} "
                    f"| {_fmt(r['macro_f1'], ci.get('macro_f1'))} "
                    f"| {_fmt(r.get('macro_f1_supported'), ci.get('macro_f1_supported'))} "
                    f"| {_fmt(r['accuracy'], ci.get('accuracy'))} | {small} |"
                )
                cells = []
                for c in CLASSES:
                    s = r["classes"][c]
                    cells.append(
                        f"{s['f1']:.2f} / {s['recall']:.2f} ({s['support']})" if s["support"] else "–"
                    )
                cls_rows.append(f"| {label} | z{zoom} | " + " | ".join(cells) + " |")
    text = "\n".join(
        [
            f"# {run_id}: evaluation summary",
            "",
            "95 % intervals by block bootstrap. `macro-F1 (supported)` leaves out the classes in `small`.",
            "",
            "| set | checkpoint | zoom | roofs | macro-F1 | macro-F1 (supported) | accuracy | small |",
            "|---|---|---|--:|---|---|---|---|",
            *rows,
            "",
            "Per class: F1 / recall (roofs).",
            "",
            "| set | zoom | " + " | ".join(CLASSES) + " |",
            "|---|---|" + "---|" * len(CLASSES),
            *cls_rows,
            "",
        ]
    )
    dest = ev / "summary.md"
    dest.write_text(text)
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
    e.add_argument("--n-boot", type=int, default=1000)
    e.add_argument("--min-support", type=int, default=20)
    e.add_argument(
        "--far-from", default="", help="comma-separated group/split caches, e.g. base/train,base/val"
    )
    tb = sub.add_parser("table")
    tb.add_argument("run_id")
    tb.add_argument("--runs", type=Path, default=DRIVE_ROOT / "runs")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "train":
        cmd_train(args.config, args.run_id, args.cache, args.runs)
    elif args.cmd == "eval":
        far = tuple(x for x in args.far_from.split(",") if x)
        cmd_eval(
            args.run_id,
            args.group,
            args.split,
            args.checkpoint,
            args.cache,
            args.runs,
            args.n_boot,
            args.min_support,
            far,
        )
    elif args.cmd == "table":
        cmd_table(args.run_id, args.runs)


if __name__ == "__main__":
    main()
