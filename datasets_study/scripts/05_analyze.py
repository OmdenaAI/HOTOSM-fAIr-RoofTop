"""Step 5: how distinguishable are the roof classes? Visual projections plus statistics.

For each feature set (DINOv2 embeddings, all hand-crafted, colour only, texture only):
  - PCA, t-SNE and UMAP plots, coloured by class and by dataset
  - linear probe with block-grouped CV: per-class F1, macro-F1, confusion matrix
  - pairwise class AUC (which pairs a model can and cannot tell apart)
  - class-centroid dendrogram (which classes sit close together)
  - dataset identity within each class, and train-on-A / test-on-B transfer
  - the probe and pairwise AUC again inside each dataset, so the source cannot inflate them
On the hand-crafted features: KS statistic D between classes and between datasets.

Output: <out>/results/z<zoom>/ with PNG figures, CSV tables and summary.md.
Existing t-SNE/UMAP figures are kept (they are the slow part); pass --redo-projections to redraw.
"""
import argparse
import logging

import numpy as np
import pandas as pd

from roofstudy import analysis as A
from roofstudy import plots as P
from roofstudy.features import FEATURE_GROUPS
from roofstudy.store import Store, setup_logging
from roofstudy.taxonomy import CLASS_ORDER

log = logging.getLogger("analyze")

# Starting thresholds for the hints in summary.md; they are judgement calls, not standards.
AUC_HARD = 0.80
F1_WEAK = 0.50
IDENTITY_MARGIN = 0.30


def projections(X, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    Z = StandardScaler().fit_transform(X)
    Zp = PCA(n_components=min(50, Z.shape[1]), random_state=seed).fit_transform(Z)
    out = {"pca": Zp[:, :2],
           "tsne": TSNE(perplexity=30, init="pca", random_state=seed).fit_transform(Zp)}
    try:
        import umap

        out["umap"] = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed).fit_transform(Zp)
    except ImportError:
        log.warning("umap-learn not installed; skipping UMAP")
    return out


def md(df, floatfmt=".2f"):
    return df.to_markdown(floatfmt=floatfmt)


def analyse_set(name, X, meta, res_dir, zoom, min_n, redo_projections):
    y, ds, grp = meta["cls"].to_numpy(), meta["dataset"].to_numpy(), meta["block"].to_numpy()
    d = res_dir / name
    d.mkdir(exist_ok=True)
    if redo_projections or not (d / "tsne.png").exists():  # t-SNE/UMAP are the slow part
        for proj, xy in projections(X).items():
            P.scatter_pair(xy, y, ds, f"{proj.upper()} of {name} features, z{zoom}", d / f"{proj}.png")
    else:
        log.info("keeping existing projections for %s (--redo-projections to redraw)", name)

    table, cm, macro = A.probe_report(X, y, grp, CLASS_ORDER)
    table.to_csv(d / "probe_per_class.csv")
    cm.to_csv(d / "confusion.csv")
    P.heatmap(cm, f"Linear probe confusion (row = true), {name}, z{zoom}", d / "confusion.png", cmap="Blues",
              vmin=0, vmax=1)

    auc = A.pairwise_auc(X, y, grp, CLASS_ORDER, min_n)
    auc.to_csv(d / "pairwise_auc.csv")
    P.heatmap(auc, f"Pairwise class AUC (0.5 = can't tell apart), {name}, z{zoom}", d / "pairwise_auc.png",
              cmap="RdYlGn", vmin=0.5, vmax=1)

    cents = A.class_centroids(X, y, ds)
    P.dendrogram(cents, f"Class similarity, {name}, z{zoom}", d / "dendrogram.png")

    ident = A.dataset_identity(X, y, ds, grp, min_n)
    ident.to_csv(d / "dataset_identity.csv", index=False)
    cross = A.cross_dataset(X, y, ds, grp, min_n)
    cross.to_csv(d / "cross_dataset.csv", index=False)
    sil = A.silhouettes(X, y, ds)
    sil.to_csv(d / "silhouette.csv", index=False)

    w_f1, w_auc = A.within_dataset(X, y, ds, grp, CLASS_ORDER, min_n)
    w_f1.to_csv(d / "within_dataset_f1.csv", index=False)
    w_auc.to_csv(d / "within_dataset_auc.csv", index=False)
    w_mat, w_where = A.within_auc_matrix(w_auc, CLASS_ORDER)
    w_mat.to_csv(d / "within_pairwise_auc.csv")
    w_where.to_csv(d / "within_pairwise_auc_datasets.csv")
    if len(w_mat):
        P.heatmap(w_mat, f"Pairwise AUC inside each dataset (blank = no dataset has both), {name}, z{zoom}",
                  d / "within_pairwise_auc.png", cmap="RdYlGn", vmin=0.5, vmax=1)
    if len(w_f1):
        f1_grid = w_f1.pivot(index="dataset", columns="class", values="f1")
        f1_grid = f1_grid[[c for c in CLASS_ORDER if c in f1_grid.columns]]
        P.heatmap(f1_grid, f"Per-class F1 of a probe trained and tested inside each dataset, {name}, z{zoom}",
                  d / "within_dataset_f1.png", cmap="RdYlGn", vmin=0, vmax=1)
    return {"table": table, "macro": macro, "auc": auc, "ident": ident, "cross": cross, "sil": sil,
            "w_f1": w_f1, "w_auc": w_auc, "w_mat": w_mat}


def within_f1_grid(w_f1):
    """Dataset x class F1, plus each dataset's class count and macro-F1."""
    grid = w_f1.pivot(index="dataset", columns="class", values="f1")
    grid = grid[[c for c in CLASS_ORDER if c in grid.columns]]
    info = w_f1.drop_duplicates("dataset").set_index("dataset")[["classes_in_test", "macro_f1"]]
    return grid.join(info)


def hints(r):
    lines = []
    auc = r["w_mat"] if len(r["w_mat"]) else r["auc"]  # within-dataset AUC: the source cannot inflate it
    pairs = [(a, b, auc.loc[a, b]) for i, a in enumerate(auc.index) for b in auc.columns[i + 1:]
             if not np.isnan(auc.loc[a, b]) and auc.loc[a, b] < AUC_HARD]
    for a, b, v in sorted(pairs, key=lambda t: t[2]):
        lines.append(f"- **{a} vs {b}**: within-dataset AUC {v:.2f} < {AUC_HARD}. Hard to separate: "
                     "candidates to merge.")
    for cls, row in r["table"].iterrows():
        if row["f1"] < F1_WEAK:
            lines.append(f"- **{cls}**: probe F1 {row['f1']:.2f} < {F1_WEAK}. Weak on its own: candidate for 'other'.")
    for _, row in r["ident"].iterrows():
        if row["balanced_accuracy"] - row["chance"] > IDENTITY_MARGIN:
            lines.append(f"- **{row['class']}**: the source dataset is recognisable "
                         f"(balanced accuracy {row['balanced_accuracy']:.2f} vs chance {row['chance']:.2f}). "
                         "Risk that the class is learned as a place.")
    return lines or ["- No pair or class crossed the thresholds."]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zoom", type=int, default=19)
    ap.add_argument("--classes", help="comma list to keep (default: all sampled classes)")
    ap.add_argument("--min-n", type=int, default=20, help="min roofs for a class (or dataset-class) to enter a test")
    ap.add_argument("--redo-projections", action="store_true",
                    help="redraw PCA/t-SNE/UMAP even if the figures exist (slow)")
    args = ap.parse_args()
    setup_logging()

    store = Store(args.out)
    sample = store.read_sample().drop(columns="geometry")
    hand = pd.read_parquet(store.features(args.zoom, "handcrafted"))
    meta = sample.merge(hand[["roof_id"]], on="roof_id")
    if args.classes:
        meta = meta[meta["cls"].isin(args.classes.split(","))]
    hand = hand.set_index("roof_id").loc[meta["roof_id"]]
    res_dir = store.results(args.zoom)

    sets = {
        "handcrafted": hand.to_numpy(),
        "colour": hand[FEATURE_GROUPS["colour"]].to_numpy(),
        "texture": hand[FEATURE_GROUPS["texture"]].to_numpy(),
    }
    dino_path = store.features(args.zoom, "dino")
    if dino_path.exists():
        z = np.load(dino_path)
        emb = pd.DataFrame(z["emb"], index=z["ids"])
        meta = meta[meta["roof_id"].isin(emb.index)]
        sets = {k: v[np.isin(hand.index, meta["roof_id"])] for k, v in sets.items()}
        hand = hand.loc[meta["roof_id"]]
        sets = {"dino": emb.loc[meta["roof_id"]].to_numpy(), **sets}
    meta = meta.reset_index(drop=True)
    y, ds = meta["cls"].to_numpy(), meta["dataset"].to_numpy()

    results = {}
    for name, X in sets.items():
        log.info("analysing %s (%d roofs x %d features)", name, *X.shape)
        results[name] = analyse_set(name, X, meta, res_dir, args.zoom, args.min_n, args.redo_projections)

    ks_c = A.ks_between_classes(hand, y, CLASS_ORDER, args.min_n)
    ks_c.to_csv(res_dir / "ks_between_classes.csv", index=False)
    if len(ks_c):
        best = ks_c.loc[ks_c.groupby(["class_a", "class_b"])["D"].idxmax()]
        best.to_csv(res_dir / "ks_best_feature_per_pair.csv", index=False)
        labels = [c for c in CLASS_ORDER if c in set(best["class_a"]) | set(best["class_b"])]
        mat = pd.DataFrame(np.nan, index=labels, columns=labels)
        for r in best.itertuples():
            mat.loc[r.class_a, r.class_b] = mat.loc[r.class_b, r.class_a] = r.D
        P.heatmap(mat, f"Best single hand-crafted feature, KS D between classes, z{args.zoom}",
                  res_dir / "ks_between_classes.png", cmap="RdYlGn", vmin=0, vmax=1)
    ks_d = A.ks_between_datasets(hand, y, ds, args.min_n)
    ks_d.to_csv(res_dir / "ks_between_datasets.csv", index=False)
    shift = pd.DataFrame(columns=["class", "dataset_a", "dataset_b", "median_D"])
    if len(ks_d):
        shift = (ks_d[ks_d["feature"].isin(FEATURE_GROUPS["colour"] + FEATURE_GROUPS["texture"])]
                 .groupby(["class", "dataset_a", "dataset_b"])["D"].median().rename("median_D").reset_index())
    shift.to_csv(res_dir / "dataset_shift_median_D.csv", index=False)
    P.feature_boxes(hand, y, ["L_mean", "a_mean", "b_mean", "sat_mean", "edge_mean", "glcm_contrast",
                              "lbp_9", "log_area_m2", "compactness"], CLASS_ORDER, res_dir / "feature_boxes.png")

    counts = pd.crosstab(meta["dataset"], meta["cls"], margins=True)
    head = results.get("dino", results["handcrafted"])
    lines = [f"# Roof class separability, zoom {args.zoom}", "",
             f"{len(meta)} roofs from {meta['dataset'].nunique()} datasets. Cross-validation keeps each "
             "z16 block (about 600 m) in one fold.", "", "## Roofs analysed", "", counts.astype(str).to_markdown(), "",
             "## Macro-F1 of a linear probe, per feature set", "",
             md(pd.Series({k: v["macro"] for k, v in results.items()}, name="macro_f1").to_frame()), "",
             f"## Per-class probe scores ({'dino' if 'dino' in results else 'handcrafted'})", "",
             md(head["table"]), "",
             "## Pairwise AUC, all datasets pooled", "",
             "Can be inflated: when two classes come mostly from different datasets, the probe can "
             "separate the datasets instead of the materials. Compare with the within-dataset table below.", "",
             md(head["auc"]), "",
             "## Pairwise AUC inside each dataset", "",
             "Each probe sees one dataset only; values are averaged over the datasets that hold both classes "
             "(weighted by the smaller class). Blank = no dataset holds both, so the pair cannot be judged "
             "without the source effect. Per-dataset values: `<feature set>/within_dataset_auc.csv`.", "",
             md(head["w_mat"]) if len(head["w_mat"]) else "No dataset holds two classes.", "",
             "## Per-class F1 inside each dataset", "",
             "A probe trained and tested inside one dataset, on that dataset's classes. Low values point at "
             "classes that look alike there, or at noisy labels (check the contact sheets).", "",
             md(within_f1_grid(head["w_f1"])) if len(head["w_f1"]) else "No dataset holds two classes.", "",
             "## Does the source dataset show through? (within each class)", "",
             md(head["ident"]) if len(head["ident"]) else "Not enough classes shared by two datasets.", "",
             "## Train on one dataset, test on another", "",
             md(head["cross"]) if len(head["cross"]) else "No dataset pair shares two classes.", "",
             "## Silhouette: do roofs group by class or by dataset?", "", md(head["sil"]), "",
             "## Biggest colour/texture shift between datasets for the same class (median KS D)", "",
             md(shift.sort_values("median_D", ascending=False).head(15)), "",
             "## Hints for step 3 (thresholds are starting values)", "", *hints(head), "",
             "Figures: `<feature set>/{pca,tsne,umap,confusion,pairwise_auc,within_pairwise_auc,within_dataset_f1,"
             "dendrogram}.png`, "
             "`ks_between_classes.png`, `feature_boxes.png`; contact sheets from step 6."]
    (res_dir / "summary.md").write_text("\n".join(lines))
    log.info("wrote %s", res_dir / "summary.md")


if __name__ == "__main__":
    main()
