"""Does fine-tuning on one small area beat the base model there?

    python -m experiments.small_area

fAIr asks that a fine-tune on labels of one area beats the base model on held-out labels of that area. This
cuts `--count` compact patches of about `--size` roofs out of each site of hot/train (whole z18 blocks, about
150 m, that no other patch uses), holds a fifth of each patch out as val, fine-tunes the base model on each
patch with configs/small-area.yaml, and scores the result on the site's hot/test roofs, which are in other
blocks. base/test shows what the fine-tune forgets.

Everything is written to --out: patches.json, one run folder per patch, summary.md and .json (each patch on
its own site) and compare/ (every set and class). The base run in --runs is only read; its per-roof
predictions are copied to <out>/<base run>/eval/. A rerun resumes: a finished run is not trained again.
"""

import argparse
import csv
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from experiments.run import (
    CACHE_ROOT,
    DRIVE_ROOT,
    _roof_blocks,
    cmd_compare,
    cmd_eval,
    cmd_train,
    load_config,
)
from fair_rooftop.dataset import CacheItem, CacheWriter, RoofCache
from fair_rooftop.evaluate import paired_bootstrap, report
from fair_rooftop.params import CLASSES, ZOOMS

CONFIG = Path(__file__).parent / "configs" / "small-area.yaml"
BLOCK_ZOOM = 18
VAL_SHARE = 0.2
SPLIT_DRAWS = 200
TEST_SETS = (("hot", "test"), ("base", "test"))

log = logging.getLogger(__name__)


def pick_patches(blocks: np.ndarray, size: int, count: int) -> list[np.ndarray]:
    """Roof indices of `count` disjoint patches: each grows from a seed block over the nearest unused blocks
    until it has `size` roofs. The first seed is the block nearest the roofs' centre, each next one the
    unused block farthest from the earlier seeds."""
    if len(blocks) < size * count:
        raise ValueError(f"{len(blocks)} roofs are too few for {count} patches of {size}")
    names, inverse, n = np.unique(blocks, return_inverse=True, return_counts=True)
    xy = np.array([[int(v) for v in b.split("/")[1:]] for b in names], dtype=float)
    free = np.ones(len(names), bool)
    seeds, patches = [], []
    for _ in range(count):
        if not seeds:
            spread = -np.linalg.norm(xy - np.average(xy, axis=0, weights=n), axis=1)
        else:
            spread = np.min([np.linalg.norm(xy - xy[s], axis=1) for s in seeds], axis=0)
        seed = int(np.argmax(np.where(free, spread, -np.inf)))
        seeds.append(seed)
        order = [b for b in np.argsort(np.linalg.norm(xy - xy[seed], axis=1), kind="stable") if free[b]]
        used = order[: int(np.searchsorted(np.cumsum(n[order]), size)) + 1]
        if n[used].sum() < size:
            raise ValueError(f"no {size} unused roofs left for patch {len(patches) + 1}")
        free[used] = False
        patches.append(np.flatnonzero(np.isin(inverse, used)))
    return patches


def split_patch(
    blocks: np.ndarray, labels: np.ndarray, share: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """(train, val) indices: whole blocks go to val. Of `SPLIT_DRAWS` random draws of blocks, the one whose
    val is closest to `share` of every class wins."""
    names, inverse = np.unique(blocks, return_inverse=True)
    counts = np.zeros((len(names), len(CLASSES)))
    np.add.at(counts, (inverse, labels), 1)
    want = share * counts.sum(0)
    rng = np.random.default_rng(seed)
    best, best_gap = None, np.inf
    for _ in range(SPLIT_DRAWS):
        order = rng.permutation(len(names))
        k = int(np.searchsorted(np.cumsum(counts[order].sum(1)), want.sum())) + 1
        chosen = order[: min(k, len(names) - 1)]
        gap = np.abs(counts[chosen].sum(0) - want).sum()
        if gap < best_gap:
            best, best_gap = chosen, gap
    in_val = np.isin(inverse, best)
    return np.flatnonzero(~in_val), np.flatnonzero(in_val)


def write_subset(cache: RoofCache, roofs, out: Path) -> None:
    """A new crop cache with the given roofs of `cache`, pixels unchanged."""
    writer = CacheWriter(out)
    for i in roofs:
        items = []
        for z in ZOOMS:
            ctx = cache.ctx(i, z)
            rgb, mask = cache.crop(i, z, ctx)
            items.append(CacheItem(z, ctx, cache.base(i, z), *cache.geometry(i, z), rgb, mask))
        writer.add(cache.roofs[i], int(cache.labels[i]), items)
    writer.close()


def patch_config(name: str) -> dict:
    """The committed config, trained on the patch's cache."""
    conf = load_config(CONFIG)
    conf["data"]["group"] = name
    return conf


def write_config(conf: dict, path: Path) -> None:
    import yaml

    path.write_text(yaml.safe_dump(conf))  # not JSON: YAML reads its 1e-05 as text


def _describe(cache: RoofCache, roofs: np.ndarray, blocks: np.ndarray) -> dict:
    counts = np.bincount(cache.labels[roofs], minlength=len(CLASSES))
    return {
        "roofs": len(roofs),
        "classes": {c: int(k) for c, k in zip(CLASSES, counts, strict=True) if k},
        "blocks": sorted(set(blocks[roofs].tolist())),
    }


def build(cache_root: Path, size: int, count: int) -> dict[str, dict]:
    """Write <cache>/<site>-<k>/{train,val} for every patch; returns what each holds."""
    cache = RoofCache.open(cache_root / "hot" / "train")
    blocks = np.array(_roof_blocks(cache, BLOCK_ZOOM))
    sites = np.array([r["site"] for r in cache.roofs])
    out = {}
    for site in sorted(set(sites)):
        here = np.flatnonzero(sites == site)
        for k, patch in enumerate(pick_patches(blocks[here], size, count), start=1):
            roofs = here[patch]
            train, val = split_patch(blocks[roofs], cache.labels[roofs], VAL_SHARE, seed=0)
            name = f"{site}-{k}"
            out[name] = {"site": site}
            for split, part in (("train", roofs[train]), ("val", roofs[val])):
                write_subset(cache, part, cache_root / name / split)
                out[name][split] = _describe(cache, part, blocks)
    return out


def _val_scores(checkpoint: Path, val: RoofCache) -> dict[int, float]:
    """macro-F1 of a checkpoint on a patch's val at each zoom."""
    import torch

    from fair_rooftop.model import RoofClassifier
    from fair_rooftop.train import TrainConfig, evaluate_cache

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    cfg = TrainConfig.from_dict(state["config"])
    model = RoofClassifier(backbone=cfg.backbone, pretrained=False).to(device)
    model.load_state_dict(state["model"])
    amp = cfg.amp and device.type == "cuda"
    return {z: evaluate_cache(model, val, z, cfg.val_batch_size, device, amp)["macro_f1"] for z in ZOOMS}


def _site_rows(path: Path, site: str) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["roof_id"]: r for r in csv.DictReader(f) if r["site"] == site}


def _scores(rep: dict) -> dict:
    classes = {c: rep["classes"][c]["f1"] for c in CLASSES if rep["classes"][c]["support"]}
    return {k: rep[k] for k in ("accuracy", "macro_f1", "macro_f1_supported")} | {"f1": classes}


def summarise(
    out: Path, base_run: str, patches: dict, val: dict, n_boot: int, min_support: int
) -> list[dict]:
    """Base model against each patch's fine-tune on the hot/test roofs of the patch's own site."""
    rows = []
    for name, patch in patches.items():
        csv_name = Path("eval") / "best-hot-test-roofs.csv"
        base = _site_rows(out / base_run / csv_name, patch["site"])
        tuned = _site_rows(out / name / csv_name, patch["site"])
        if list(base) != list(tuned):
            raise ValueError(f"{base_run} and {name} scored different roofs")
        y = np.array([CLASSES.index(r["true"]) for r in base.values()])
        blocks = np.array([r["block"] for r in base.values()], dtype=str)
        for z in ZOOMS:
            a, b = (np.array([CLASSES.index(r[f"pred_z{z}"]) for r in s.values()]) for s in (base, tuned))
            delta = paired_bootstrap(y, a, b, blocks, n_boot=n_boot, min_support=min_support)
            before = report(y, a, min_support=min_support)
            rows.append(
                {
                    "patch": name,
                    "zoom": z,
                    "train": patch["train"]["roofs"],
                    "roofs": len(y),
                    "small_classes": before["small_classes"],
                    "base": _scores(before),
                    "tuned": _scores(report(y, b, min_support=min_support)),
                    "delta": {k: delta[k] for k in ("accuracy", "macro_f1", "macro_f1_supported")},
                    "val_base": val[name]["base"][z],
                    "val_tuned": val[name]["tuned"][z],
                }
            )
    return rows


def _cell(row: dict, key: str) -> str:
    d = row["delta"][key]
    text = f"{row['base'][key]:.3f} → {row['tuned'][key]:.3f}"
    if d.get("delta") is None:
        return text
    star = " *" if d["lo"] > 0 or d["hi"] < 0 else ""
    return f"{text} ({d['delta']:+.3f}, {d['lo']:+.3f}…{d['hi']:+.3f}){star}"


def markdown(rows: list[dict], base_run: str) -> str:
    lines = [
        f"# Fine-tuning {base_run} on small areas",
        "",
        f"Each cell: {base_run} → fine-tuned on the patch, on hot/test roofs of the same town (change,",
        "95 % paired block-bootstrap interval); * marks a change whose interval leaves out 0.",
        "",
        "| patch | train | zoom | test | accuracy | macro-F1 (supported) | macro-F1 | val macro-F1 |",
        "|---|--:|---|--:|---|---|---|---|",
    ]
    for r in rows:
        cells = " | ".join(_cell(r, k) for k in ("accuracy", "macro_f1_supported", "macro_f1"))
        lines.append(
            f"| {r['patch']} | {r['train']} | z{r['zoom']} | {r['roofs']} | {cells} "
            f"| {r['val_base']:.3f} → {r['val_tuned']:.3f} |"
        )
    return "\n".join([*lines, ""])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE_ROOT)
    ap.add_argument("--runs", type=Path, default=DRIVE_ROOT / "runs", help="holds the base run; only read")
    ap.add_argument("--out", type=Path, default=DRIVE_ROOT / "small_area")
    ap.add_argument("--base-run", default="base-v2")
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-support", type=int, default=20)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    base_eval = args.out / args.base_run / "eval"
    base_eval.mkdir(parents=True, exist_ok=True)
    for group, split in TEST_SETS:
        name = f"best-{group}-{split}-roofs.csv"
        shutil.copyfile(args.runs / args.base_run / "eval" / name, base_eval / name)

    patches = build(args.cache, args.size, args.count)
    (args.out / "patches.json").write_text(json.dumps(patches, indent=2))
    configs = args.out / "configs"
    configs.mkdir(exist_ok=True)
    val = {}
    for name in patches:
        conf = patch_config(name)
        init = args.runs / conf["hyperparameters"]["init_from"]
        conf["hyperparameters"]["init_from"] = str(init)
        path = configs / f"{name}.yaml"
        write_config(conf, path)
        cmd_train(path, name, args.cache, args.out)
        held_out = RoofCache.open(args.cache / name / "val")
        val[name] = {
            "base": _val_scores(init, held_out),
            "tuned": _val_scores(args.out / name / "best.pt", held_out),
        }
        for group, split in TEST_SETS:
            cmd_eval(name, group, split, "best", args.cache, args.out, args.n_boot, args.min_support)
    rows = summarise(args.out, args.base_run, patches, val, args.n_boot, args.min_support)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))
    (args.out / "summary.md").write_text(markdown(rows, args.base_run))
    cmd_compare(args.base_run, list(patches), args.out, n_boot=args.n_boot, min_support=args.min_support)
    log.info("-> %s", args.out / "summary.md")


if __name__ == "__main__":
    main()
