"""Colab entry point: train a run from a config, then score its checkpoint per class.

    python -m experiments.run train experiments/configs/base.yaml base-v1
    python -m experiments.run train experiments/configs/hot-ft.yaml hot-ft     # fine-tune from base-v1
    python -m experiments.run eval base-v1 --group base --split val

Caches are read from <cache>/<group>/<split> (built by experiments.extract_crops); run outputs go to
<runs>/<run id>: config.json, env.json, metrics.csv, last.pt, best.pt. Re-running the same command after a
disconnect resumes from last.pt; a different config for an existing run id is refused. A fine-tune config
names the checkpoint it starts from (`init_from`, relative to <runs>; its SHA-256 goes to env.json) and may
mix in a replay set (`data.replay: <group>/<split>` with `replay_fraction`).

`eval` scores <checkpoint>.pt on the plain crops of one cache at z19 and z20 and writes
<runs>/<run id>/eval/<checkpoint>-<group>-<split>.json: per-class precision, recall, F1, support, macro-F1,
accuracy and the confusion matrix (rows = true class) for each zoom, with 95 % block-bootstrap intervals,
a report per source and the "checked" / "far" subsets; per-roof predictions go to <same name>-roofs.csv.

    python -m experiments.run eval base-v1 --group test_dar --split test \\
        --far-from base/train,base/val,base/test
    python -m experiments.run table base-v1      # every eval JSON of the run -> eval/summary.md

`compare` reads the per-roof CSVs of a reference run (the base model) and of one or more fine-tuned runs
scored on the same sets, and writes <runs>/compare/<ref>-vs-<runs>.md and .json: for every set, subset
(all, checked, far, each site) and zoom, both scores and the change with a paired block-bootstrap interval.

    python -m experiments.run compare base-v1 hot-ft hot-ft-replay
    python -m experiments.run compare base-v1 base-v2 --common   # different splits: the shared test roofs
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
OPTIONAL_DATA_KEYS = ("replay",)  # "<group>/<split>" mixed into each epoch, with replay_fraction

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
    if not set(DATA_KEYS) <= set(data) <= set(DATA_KEYS + OPTIONAL_DATA_KEYS):
        raise ValueError(
            f"{path}: data needs {list(DATA_KEYS)} (optional {list(OPTIONAL_DATA_KEYS)}), got {sorted(data)}"
        )
    conf["hyperparameters"] = conf.get("hyperparameters") or {}
    replay = data.get("replay")
    if replay is not None and len(str(replay).split("/")) != 2:
        raise ValueError(f"{path}: data.replay must be <group>/<split>, got {replay!r}")
    if (replay is not None) != bool(conf["hyperparameters"].get("replay_fraction")):
        raise ValueError(f"{path}: data.replay and hyperparameters.replay_fraction go together")
    return conf


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    import dataclasses

    from fair_rooftop.dataset import RoofCache
    from fair_rooftop.train import TrainConfig, train

    conf = load_config(config)
    data = conf["data"]
    train_dir = cache / data["group"] / data["train_split"]
    val_dir = cache / data["group"] / data["val_split"]
    replay_dir = cache / data["replay"] if data.get("replay") else None
    for name, other in (("train", train_dir), ("replay", replay_dir)):
        if other is not None and other.resolve() == val_dir.resolve():
            raise ValueError(f"val cache {val_dir} is the {name} cache; validation must be held out")
    cfg = TrainConfig.from_dict(conf["hyperparameters"])
    env = env_info()
    if cfg.init_from:
        init = Path(cfg.init_from)
        init = init if init.is_absolute() else runs / init
        if not init.exists():
            raise FileNotFoundError(f"init_from {init} does not exist")
        cfg = dataclasses.replace(cfg, init_from=str(init))
        env["init_from"], env["init_from_sha256"] = str(init), _sha256(init)
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != conf:
        raise ValueError(f"{out} was started with a different config; use a new run id")
    saved.write_text(json.dumps(conf, indent=2))
    (out / "env.json").write_text(json.dumps(env, indent=2))
    train_cache = RoofCache.open(train_dir)
    val_cache = RoofCache.open(val_dir)
    replay_cache = RoofCache.open(replay_dir) if replay_dir else None
    log.info("train %d roofs, val %d roofs -> %s", train_cache.n_roofs, val_cache.n_roofs, out)
    if replay_cache is not None:
        log.info(
            "replay %s (%d roofs), %.0f %% of each epoch",
            data["replay"],
            replay_cache.n_roofs,
            100 * cfg.replay_fraction,
        )
    result = train(cfg, train_cache, val_cache, out, replay_cache=replay_cache)
    log.info("done: %s", result)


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
    one report per source, and the subsets "checked" (every roof but those the step-8 class review
    rejected, when the cache has reviewed roofs) and "far" (roofs whose z17 block holds no roof of the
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
        subsets["checked"] = np.array([str(c) != "False" for c in clean])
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
    fields += ["far"] if far_from else []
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
            if far_from:
                row["far"] = bool(subsets["far"][i])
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


MAX_SPLIT = 6  # most sources or sites a comparison splits a set into


def _read_roofs(path: Path) -> dict[str, dict]:
    import csv

    with open(path, newline="") as f:
        return {r["roof_id"]: r for r in csv.DictReader(f)}


def _subsets(rows: list[dict], new_rows: list[dict]) -> dict:
    """Masks of the roofs each comparison row covers: all, checked (when either run has the step-8 flag), far
    (when both runs were scored with --far-from), each source when the set mixes sources (base: Kakuma's
    thatch shows there), else each site when there are a few (HOT: Nairobi, Stellenbosch)."""
    import numpy as np

    out = {"all": np.ones(len(rows), bool)}
    flags = [(r.get("clean"), n.get("clean")) for r, n in zip(rows, new_rows, strict=True)]
    if any(a or b for a, b in flags):  # a later review may have flagged roofs only in the newer run
        out["checked"] = np.array(["False" not in f for f in flags])
    if all(r.get("far") for r in rows) and all(r.get("far") for r in new_rows):
        out["far"] = np.array([r["far"] == "True" for r in rows])
    for key in ("source", "site"):
        values = sorted({r.get(key) or "" for r in rows})
        if 1 < len(values) <= MAX_SPLIT:
            out.update({f"{key} {v}": np.array([(r.get(key) or "") == v for r in rows]) for v in values})
            break
        if len(values) > 1:  # too many to read (Dar scenes); no finer rows
            break
    return out


def _arrow(a, b, d=None) -> str:
    if a is None or a != a:
        return "–"
    text = f"{a:.3f} → {b:.3f}"
    if d and d.get("delta") is not None:
        star = " *" if d["lo"] > 0 or d["hi"] < 0 else ""
        text += f" ({d['delta']:+.3f}, {d['lo']:+.3f}…{d['hi']:+.3f}){star}"
    return text


def cmd_compare(
    ref: str,
    new: list[str],
    runs: Path,
    checkpoint: str = "best",
    n_boot: int = 1000,
    min_support: int = 20,
    common: bool = False,
) -> Path:
    """Score the change from `ref` to each run in `new` on every set both were evaluated on. The runs must
    have scored the same roofs, unless `common`: then only the roofs both scored count, so runs trained on
    different splits meet on roofs that neither trained on."""
    import numpy as np

    from fair_rooftop.evaluate import paired_bootstrap, report
    from fair_rooftop.params import CLASSES

    ref_files = sorted((runs / ref / "eval").glob(f"{checkpoint}-*-roofs.csv"))
    if not ref_files:
        raise FileNotFoundError(f"no {checkpoint}-*-roofs.csv in {runs / ref / 'eval'}; run eval first")
    rows_out = []
    for path in ref_files:
        group, split = path.stem[len(checkpoint) + 1 : -len("-roofs")].rsplit("-", 1)
        ref_roofs = _read_roofs(path)
        for run_id in new:
            other = runs / run_id / "eval" / path.name
            if not other.exists():
                log.warning("%s has no %s; skipped", run_id, path.name)
                continue
            new_roofs = _read_roofs(other)
            ids = [i for i in ref_roofs if i in new_roofs]
            if not common and set(new_roofs) != set(ref_roofs):
                raise ValueError(f"{ref} and {run_id} scored different roofs in {path.name}; see --common")
            if not ids or any(ref_roofs[i]["true"] != new_roofs[i]["true"] for i in ids):
                raise ValueError(f"{ref} and {run_id} share no roofs or disagree on labels in {path.name}")
            a_rows, b_rows = [ref_roofs[i] for i in ids], [new_roofs[i] for i in ids]
            y = np.array([CLASSES.index(r["true"]) for r in a_rows])
            blocks = np.array([r["block"] for r in a_rows], dtype=str)
            for subset, m in _subsets(a_rows, b_rows).items():
                if not m.any():
                    continue
                for zoom in (19, 20):
                    pa = np.array([CLASSES.index(r[f"pred_z{zoom}"]) for r in a_rows])
                    pb = np.array([CLASSES.index(r[f"pred_z{zoom}"]) for r in b_rows])
                    ra = report(y[m], pa[m], min_support=min_support)
                    rb = report(y[m], pb[m], min_support=min_support)
                    d = paired_bootstrap(
                        y[m], pa[m], pb[m], blocks[m], n_boot=n_boot, min_support=min_support
                    )
                    keys = ("macro_f1", "macro_f1_supported", "accuracy")
                    rows_out.append(
                        {
                            "set": f"{group}/{split}",
                            "subset": subset,
                            "zoom": zoom,
                            "run": run_id,
                            "roofs": int(m.sum()),
                            "small_classes": ra["small_classes"],
                            "ref": {k: ra[k] for k in keys}
                            | {"classes": {c: ra["classes"][c] for c in CLASSES}},
                            "new": {k: rb[k] for k in keys}
                            | {"classes": {c: rb["classes"][c] for c in CLASSES}},
                            "delta": d,
                        }
                    )
    head = [
        f"# {' and '.join(new)} against {ref}",
        "",
        f"Each cell: {ref} → run (change, 95 % paired block-bootstrap interval); * marks a change whose",
        "interval leaves out 0. `macro-F1 (supported)` leaves out the classes in `small`.",
        "",
        "| set | subset | zoom | run | roofs | macro-F1 (supported) | macro-F1 | accuracy | small |",
        "|---|---|---|---|--:|---|---|---|---|",
    ]
    cls_head = [
        "",
        "Per-class F1.",
        "",
        "| set | subset | zoom | run | " + " | ".join(CLASSES) + " |",
        "|---|---|---|---|" + "---|" * len(CLASSES),
    ]
    lines, cls_lines = [], []
    for r in rows_out:
        a, b, d = r["ref"], r["new"], r["delta"]
        lead = f"| {r['set']} | {r['subset']} | z{r['zoom']} | {r['run']} |"
        lines.append(
            f"{lead} {r['roofs']} "
            + "".join(
                f"| {_arrow(a[k], b[k], d[k])} " for k in ("macro_f1_supported", "macro_f1", "accuracy")
            )
            + f"| {', '.join(r['small_classes']) or '–'} |"
        )
        cells = []
        for c in CLASSES:
            ca, cb = a["classes"][c], b["classes"][c]
            cells.append(_arrow(ca["f1"], cb["f1"], d["classes"][c]["f1"]) if ca["support"] else "–")
        cls_lines.append(f"{lead} " + " | ".join(cells) + " |")
    dest = runs / "compare" / f"{ref}-vs-{'-'.join(new)}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(head + lines + cls_head + cls_lines + [""]))
    meta = {"ref": ref, "runs": new, "checkpoint": checkpoint, "n_boot": n_boot, "min_support": min_support}
    meta["common"] = common
    dest.with_suffix(".json").write_text(json.dumps(meta | {"rows": rows_out}, indent=2))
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
    cp = sub.add_parser("compare")
    cp.add_argument("ref", help="the reference run, e.g. base-v1")
    cp.add_argument("new", nargs="+", help="runs to compare against it, e.g. hot-ft hot-ft-replay")
    cp.add_argument("--runs", type=Path, default=DRIVE_ROOT / "runs")
    cp.add_argument("--checkpoint", default="best", choices=["best", "last"])
    cp.add_argument("--n-boot", type=int, default=1000)
    cp.add_argument("--min-support", type=int, default=20)
    cp.add_argument("--common", action="store_true", help="score only the roofs both runs scored")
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
    elif args.cmd == "compare":
        cmd_compare(
            args.ref, args.new, args.runs, args.checkpoint, args.n_boot, args.min_support, args.common
        )


if __name__ == "__main__":
    main()
