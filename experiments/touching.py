"""Does a touching roof of another material pull a roof's prediction towards it?

    python -m experiments.touching base-v2 --index <study>/index/roofs.parquet

Reads the per-roof CSVs that `experiments.run eval` wrote for a run's test sets and the roof index (step 1 of
the dataset study), and puts every scored roof in one of three groups by the roofs within `--gap` metres:

- different: at least one touching roof is labelled with another final class;
- same: it touches roofs, all of its own class;
- alone: nothing touches it.

Writes <runs>/<run id>/eval/touching.md and .json: accuracy per group with 95 % block-bootstrap intervals,
recall per class (the groups hold different class mixes, so compare within a class), and for the `different`
group how many roofs were given the neighbour's class. Neighbours come from the same dataset, whether or not
they are in the test set; a second outline of the same building (overlap above half) is not a neighbour.
"""

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from experiments.run import DRIVE_ROOT
from fair_rooftop.evaluate import CLASSES, block_bootstrap

CLASS_MAP = Path(__file__).parents[1] / "datasets_study" / "roofstudy" / "class_map.csv"
GROUPS = ("different", "same", "alone")
DUPLICATE = 0.5  # share of the smaller outline: above it, two outlines are the same building
MIN_ROOFS = 10  # groups and classes below this many roofs are not scored

log = logging.getLogger(__name__)


def final_classes(raw, class_map: Path = CLASS_MAP) -> list:
    """Final class of each raw tag by the step-9 table; None for a tag it leaves out."""
    with open(class_map, newline="") as f:
        table = {r["raw_value"].strip().lower(): r["final_class"] for r in csv.DictReader(f)}
    found = (table.get(str(v).strip().lower()) for v in raw)
    return [c if c in CLASSES else None for c in found]


def touching_classes(index, roof_ids, gap: float) -> dict[str, set]:
    """{roof_id: final classes of the labelled roofs of its dataset within `gap` metres}."""
    index = index.reset_index(drop=True)
    cls = np.array(final_classes(index["class_raw"]), dtype=object)
    geoms = index.geometry.to_crs(3857)
    want = np.flatnonzero(index["roof_id"].isin(set(roof_ids)).to_numpy())
    # Mercator stretches distances by 1 / cos(latitude)
    reach = geoms.iloc[want].buffer(gap / np.cos(np.radians(index["lat"].to_numpy()[want])))
    out = {index.at[i, "roof_id"]: set() for i in want}
    dataset, ids, shapes = index["dataset"].to_numpy(), index["roof_id"].to_numpy(), geoms.to_numpy()
    for k, j in zip(*geoms.sindex.query(reach, predicate="intersects"), strict=True):
        i = want[k]
        if i == j or cls[j] is None or dataset[i] != dataset[j]:
            continue
        smaller = min(shapes[i].area, shapes[j].area)
        if smaller > 0 and shapes[i].intersection(shapes[j]).area > DUPLICATE * smaller:
            continue
        out[ids[i]].add(cls[j])
    return out


def group_of(true: str, neighbours: set) -> str:
    if neighbours - {true}:
        return "different"
    return "same" if neighbours else "alone"


def score(rows: list[dict], neighbours: dict[str, set], zoom: int, n_boot: int) -> dict:
    """Accuracy and per-class recall of each group, and how often `different` roofs took a neighbour's."""
    group = np.array([group_of(r["true"], neighbours[r["roof_id"]]) for r in rows])
    true = np.array([CLASSES.index(r["true"]) for r in rows])
    pred = np.array([CLASSES.index(r[f"pred_z{zoom}"]) for r in rows])
    blocks = np.array([r["block"] for r in rows])
    out = {}
    for g in GROUPS:
        m = group == g
        out[g] = {"roofs": int(m.sum())}
        if m.sum() < MIN_ROOFS:
            continue
        out[g]["accuracy"] = float((true[m] == pred[m]).mean())
        out[g]["ci"] = block_bootstrap(true[m], pred[m], blocks[m], n_boot)["accuracy"]
        out[g]["recall"] = {
            c: {"roofs": int(k.sum()), "recall": float((pred[k] == j).mean())}
            for j, c in enumerate(CLASSES)
            if (k := m & (true == j)).sum() >= MIN_ROOFS
        }
    wrong = [
        r for r, g in zip(rows, group, strict=True) if g == "different" and r[f"pred_z{zoom}"] != r["true"]
    ]
    out["different"]["wrong"] = len(wrong)
    out["different"]["given_neighbour_class"] = sum(
        r[f"pred_z{zoom}"] in neighbours[r["roof_id"]] for r in wrong
    )
    return out


def to_markdown(run_id: str, gap: float, results: dict) -> str:
    lines = [f"# {run_id}: roofs that touch a roof of another material", ""]
    lines += [f"Touching = within {gap} m. Accuracy with 95 % block-bootstrap intervals.", ""]
    lines += ["| Set | Zoom | " + " | ".join(GROUPS) + " | Wrong next to another material | Got its class |"]
    lines += ["|---|--:|" + "--:|" * (len(GROUPS) + 2)]
    for name, zooms in results.items():
        for z, r in zooms.items():
            cells = []
            for g in GROUPS:
                s = f"n={r[g]['roofs']}"
                if "accuracy" in r[g]:
                    ci = r[g]["ci"]
                    s = f"{r[g]['accuracy']:.3f} ({ci['lo']:.3f}-{ci['hi']:.3f}), {s}"
                cells.append(s)
            d = r["different"]
            row = [name, z, *cells, d["wrong"], d["given_neighbour_class"]]
            lines.append("| " + " | ".join(map(str, row)) + " |")
    lines += ["", "## Recall per class (roofs)", ""]
    lines += ["| Set | Zoom | Class | " + " | ".join(GROUPS) + " |", "|---|--:|---|" + "--:|" * len(GROUPS)]
    for name, zooms in results.items():
        for z, r in zooms.items():
            for c in CLASSES:
                got = [r[g].get("recall", {}).get(c) for g in GROUPS]
                if any(got):
                    cells = [f"{x['recall']:.3f} ({x['roofs']})" if x else "-" for x in got]
                    lines.append(f"| {name} | {z} | {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    import geopandas as gpd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--index", type=Path, default=DRIVE_ROOT / "datasets-study" / "index" / "roofs.parquet")
    ap.add_argument("--runs", type=Path, default=DRIVE_ROOT / "runs")
    ap.add_argument("--gap", type=float, default=0.5, help="metres between outlines that count as touching")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ev = args.runs / args.run_id / "eval"
    files = sorted(ev.glob("best-*-test-roofs.csv"))
    if not files:
        raise FileNotFoundError(f"no best-*-test-roofs.csv in {ev}; run eval first")
    index = gpd.read_parquet(args.index)
    results = {}
    for path in files:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        near = touching_classes(index, [r["roof_id"] for r in rows], args.gap)
        known = [r for r in rows if r["roof_id"] in near]
        if len(known) < len(rows):
            log.warning(
                "%s: %d of %d roofs are not in the index", path.name, len(rows) - len(known), len(rows)
            )
        if known:
            name = path.name.removeprefix("best-").removesuffix("-test-roofs.csv")
            results[name] = {z: score(known, near, z, args.n_boot) for z in (19, 20)}
    text = to_markdown(args.run_id, args.gap, results)
    (ev / "touching.json").write_text(json.dumps({"gap_m": args.gap, "sets": results}, indent=1))
    (ev / "touching.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
