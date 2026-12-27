"""Step 8: which roofs of one noisy class really are that class? (built for Dar es Salaam's tiles)

Dar's labels are noisy (within-dataset F1 about 0.4), but 83% of all tiles roofs come from Dar. This
step keeps a clean subset of one class of one dataset, in two passes:

1. Render every roof of --dataset/--cls as in step 3, embed it with frozen DINOv2 (as in step 4),
   and draw a random sample as numbered review sheets. Label them by eye in review_labels.csv
   (roof_id, label), with label = the class the roof really is (for example tiles / metal /
   concrete / other) or "unclear".
2. Run again with --summarise. It reports the share of each label with a 95% interval, then fits a
   logistic filter on the embeddings (keep = label equals --cls, cross-validated by z16 block). It
   picks the lowest cut whose kept roofs reach --precision, and writes keep.csv: every roof with its
   filter probability and whether it is kept.

Output: <out>/results/audit_<dataset>_<cls>/embeddings.npz, review_NN.jpg, review_ids.csv,
review_labels.csv, summary.md, keep.csv.
"""

import argparse
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from roofstudy.features import DinoEmbedder
from roofstudy.render import NacalaFiles, TileFetcher, render_roof
from roofstudy.review import draw_sheets, wilson
from roofstudy.store import Store, setup_logging

log = logging.getLogger("audit_class")


def embed_all(todo, args, fetcher, nacala, embedder, keep_crops):
    def run(row):
        try:
            out, err = render_roof(row, args.zoom, fetcher, nacala, min_side=args.min_side)
        except Exception as e:  # a broken COG read must not stop the run
            return row.roof_id, None, f"{type(e).__name__}: {e}"[:200]
        return row.roof_id, out, err

    ids, embs, errors, crops = [], [], [], {}
    rows = list(todo.itertuples(index=False))
    with ThreadPoolExecutor(args.workers) as pool:
        for s in tqdm(range(0, len(rows), args.batch), desc="render + embed"):
            done = [r for r in pool.map(run, rows[s:s + args.batch])]
            ok = [(rid, out) for rid, out, err in done if out is not None]
            errors += [{"roof_id": rid, "error": err} for rid, out, err in done if out is None]
            if not ok:
                continue
            embs.append(embedder([o[0] for _, o in ok], [o[1] for _, o in ok]))
            ids += [rid for rid, _ in ok]
            if keep_crops:
                crops.update({rid: (o[0], o[1]) for rid, o in ok})
    return np.array(ids), np.concatenate(embs), pd.DataFrame(errors, columns=["roof_id", "error"]), crops


def cv_probability(X, y, groups, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def model():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))

    p = np.full(len(y), np.nan)
    n = min(5, int(np.bincount(y).min()), len(set(groups)))
    for tr, te in StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(X, y, groups):
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p, model().fit(X, y)


def pick_cut(p, y, precision):
    """Lowest probability cut whose kept roofs reach the target precision (None if none does)."""
    for cut in np.unique(p):
        kept = p >= cut
        if kept.sum() >= 10 and y[kept].mean() >= precision:
            return float(cut)
    return None


def summarise(out_dir, roofs, cls, precision, flagged=frozenset()):
    """flagged: roof_ids the step-7 outline filter drops. They never reach training, so judged roofs among
    them are left out of the shares and the filter fit: the cut is set on the roofs step 9 can use."""
    from sklearn.metrics import roc_auc_score

    path = out_dir / "review_labels.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw["label"] = raw["label"].str.strip().str.lower()
    lab = raw[raw["label"] != ""]
    n_flagged = int(lab["roof_id"].isin(flagged).sum())
    lab = lab[~lab["roof_id"].isin(flagged)]
    data = np.load(out_dir / "embeddings.npz")
    ids, X = data["ids"], data["emb"]
    pos = {r: i for i, r in enumerate(ids)}
    lab = lab[lab["roof_id"].isin(pos)]
    n = len(lab)
    judged = lab[lab["label"] != "unclear"]
    y = (judged["label"] == cls).to_numpy().astype(int)
    if len(set(y)) < 2:
        raise SystemExit(
            f"Cannot fit the filter from {path}: {len(raw)} rows, {(raw['label'] != '').sum()} with a label, "
            f"{n} of those match an embedded roof_id, {len(judged)} are not 'unclear', "
            f"{int(y.sum())} say '{cls}'.\n"
            "Fill the label column (one word per roof, e.g. " + cls + " / metal / empty / unclear), keep the "
            "roof_id column as written, and make sure the file on Drive is saved. The filter needs judged "
            f"roofs that are {cls} and roofs that are not.")
    lines = [f"# Is it really {cls}? {roofs['dataset'].iloc[0]}, {len(roofs)} roofs labelled {cls}", "",
             f"{n} random roofs judged by eye"
             + (f" ({n_flagged} more judged roofs are step-7 flagged and left out)." if n_flagged else "."), "", "| Judged as | Roofs | Share | 95% interval |",
             "|---|--:|--:|--:|"]
    for label, k in lab["label"].value_counts().items():
        lo, hi = wilson(k, n)
        lines.append(f"| {label} | {k} | {k / n:.0%} | {lo:.0%}-{hi:.0%} |")

    rows = [pos[r] for r in judged["roof_id"]]
    blocks = roofs.set_index("roof_id").loc[judged["roof_id"], "block"].to_numpy()
    p, model = cv_probability(X[rows], y, blocks)
    cut = pick_cut(p, y, precision)
    lines += ["", f"## Filter (logistic on DINOv2, cross-validated by block on {len(y)} judged roofs)", "",
              f"- AUC: {roc_auc_score(y, p):.2f}"]
    p_all = model.predict_proba(X)[:, 1]
    keep = pd.DataFrame({"roof_id": ids, "p_" + cls: p_all})
    if cut is None:
        lines.append(f"- No cut reaches {precision:.0%} precision on the judged roofs; nothing kept.")
        keep["keep"] = False
    else:
        kept = p >= cut
        lines += [f"- Cut {cut:.2f} keeps {kept.mean():.0%} of judged roofs with precision {y[kept].mean():.0%} "
                  f"(target {precision:.0%}) and recall {y[kept].sum() / y.sum():.0%}.",
                  f"- Unfiltered precision (share that really is {cls}): {y.mean():.0%}."]
        keep["keep"] = keep["p_" + cls] >= cut
        # judged roofs: the eye beats the filter
        verdict = dict(zip(judged["roof_id"], judged["label"] == cls))
        keep["judged"] = keep["roof_id"].map(lab.set_index("roof_id")["label"])
        keep.loc[keep["roof_id"].isin(verdict), "keep"] = keep["roof_id"].map(verdict)
        keep["keep"] = keep["keep"].astype(bool)
        meta = roofs.set_index("roof_id")[["site", "block"]]
        keep = keep.join(meta, on="roof_id")
        by_site = keep.groupby("site")["keep"].agg(["sum", "count"]).sort_values("sum", ascending=False)
        lines += [f"- Kept for training: **{int(keep['keep'].sum())} of {len(keep)}** rendered roofs "
                  f"({len(roofs) - len(keep)} could not be rendered).", "",
                  "### Kept roofs by scene", "", by_site.rename(columns={"sum": "kept", "count": "roofs"})
                  .to_markdown()]
    keep.to_csv(out_dir / "keep.csv", index=False)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/content/cache")
    ap.add_argument("--dataset", default="oc_dar")
    ap.add_argument("--cls", default="tiles")
    ap.add_argument("--zoom", type=int, default=20)
    ap.add_argument("--min-side", type=float, default=24.0)
    ap.add_argument("--review", type=int, default=240, help="random roofs drawn on review sheets")
    ap.add_argument("--precision", type=float, default=0.9, help="target share of kept roofs that are --cls")
    ap.add_argument("--dino-model", default="facebook/dinov2-base")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="only N random roofs (test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarise", action="store_true", help="read review_labels.csv, fit the filter")
    args = ap.parse_args()
    setup_logging()

    import geopandas as gpd

    store = Store(args.out)
    roofs = gpd.read_parquet(store.roofs)
    roofs = roofs[(roofs["dataset"] == args.dataset) & (roofs["cls"] == args.cls)]
    out_dir = store._dir("results", f"audit_{args.dataset}_{args.cls}")
    if args.summarise:
        flags_path = store.root / "results" / f"audit_{args.dataset}" / "flags.csv"
        flagged = frozenset()
        if flags_path.exists():  # step-7 outline flags of this dataset
            f = pd.read_csv(flags_path)
            flagged = frozenset(f.loc[f["flag"].astype(str) == "True", "roof_id"].astype(str))
            log.info("leaving out %d step-7 flagged roofs (%s)", len(flagged), flags_path)
        summarise(out_dir, roofs, args.cls, args.precision, flagged)
        return

    todo = roofs.sample(frac=1, random_state=args.seed)
    if args.limit:
        todo = todo.head(args.limit)
    fetcher = TileFetcher(os.path.join(args.cache, "tiles"))
    nacala = NacalaFiles(os.path.join(args.cache, "nacala"))  # downloads a GeoTIFF on its first roof
    embedder = DinoEmbedder(args.dino_model)
    # the review sample first, so its sheets can be judged while the rest renders
    review = todo.head(args.review)
    ids, emb, errors, crops = embed_all(review, args, fetcher, nacala, embedder, keep_crops=True)
    order = [r for r in review["roof_id"] if r in crops]
    draw_sheets([(r, *crops[r]) for r in order], out_dir, cell=256)
    if not (out_dir / "review_labels.csv").exists():
        pd.DataFrame({"roof_id": order, "label": ""}).to_csv(out_dir / "review_labels.csv", index=False)
    log.info("%d review roofs on sheets in %s", len(order), out_dir)
    rest = todo.iloc[args.review:]
    if len(rest):
        ids2, emb2, errors2, _ = embed_all(rest, args, fetcher, nacala, embedder, keep_crops=False)
        ids, emb, errors = np.concatenate([ids, ids2]), np.concatenate([emb, emb2]), pd.concat([errors, errors2])
    np.savez_compressed(out_dir / "embeddings.npz", ids=ids.astype(str), emb=emb)
    errors.to_csv(out_dir / "render_errors.csv", index=False)
    log.info("embedded %d of %d roofs (%d errors) in %s", len(ids), len(todo), len(errors), out_dir)


if __name__ == "__main__":
    main()
