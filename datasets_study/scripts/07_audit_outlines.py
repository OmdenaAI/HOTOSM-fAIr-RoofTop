"""Step 7: do the label outlines sit on a visible building? (built for Kakuma's empty outlines)

Kakuma's labels are OSM from October 2024; its imagery is from November 2022. Huts are moved and
rebuilt, so some outlines sit on bare ground. This step measures how many, two ways:

1. Automatic score for every roof of --dataset. The crop is rendered as in step 3 and the roof
   area is compared with the bare ground around it (other labelled buildings are masked out):
     - colour_de   CIELAB distance between the roof's median colour and the ground's median colour
     - edge_ratio  gradient strength along the outline divided by gradient strength on the ground
     - shift_gain  best colour_de with the outline moved by one to two roof widths in 8 directions,
                   minus colour_de at the label: high when the building sits next to its outline
2. A random sample drawn as numbered review sheets, to label by eye. Put the labels in
   review_labels.csv (roof_id, label with label = present / shifted / empty / unclear), then run
   again with --summarise: it reports the empty share with a 95% interval and how well each score
   finds the empty outlines, so the score can filter the full dataset.

Output: <out>/results/audit_<dataset>/scores.csv, review_NN.jpg, review_ids.csv, summary.md.
"""
import argparse
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

from roofstudy.geo import to_mercator
from roofstudy.render import TileFetcher, render_roof, roof_mask
from roofstudy.store import Store, setup_logging

log = logging.getLogger("audit")
LABELS = ("present", "shifted", "empty", "unclear")


def scores(rgb, roof, valid, others):
    """Contrast between a roof outline and the bare ground around it (see module docstring)."""
    from scipy import ndimage as ndi
    from skimage.color import rgb2lab
    from skimage.filters import sobel

    lab = rgb2lab(rgb)
    r_eq = math.sqrt(roof.sum() / math.pi)
    near = ndi.binary_dilation(roof | others, iterations=2)
    ground = valid & ~near
    if ground.sum() < 20:
        return {}
    g_med = np.median(lab[ground], axis=0)

    def de(mask):
        return float(np.linalg.norm(np.median(lab[mask], axis=0) - g_med)) if mask.sum() >= 5 else np.nan

    grad = sobel(lab[..., 0])
    edge = ndi.binary_dilation(roof, iterations=1) ^ ndi.binary_erosion(roof, iterations=1)
    ring = ndi.binary_dilation(roof, iterations=max(3, int(r_eq))) & ground
    at_label = de(roof)
    best = at_label
    for k in (2.0, 4.0):  # one and two roof widths away (r_eq is a radius)
        d = k * r_eq
        for a in range(8):
            dy, dx = round(d * math.sin(a * math.pi / 4)), round(d * math.cos(a * math.pi / 4))
            moved = ndi.shift(roof, (dy, dx), order=0, cval=0) & valid
            if moved.sum() < 0.8 * roof.sum() or (moved & others).sum() > 0.3 * moved.sum():
                continue  # off the image, or onto another labelled building
            best = np.nanmax([best, de(moved)])
    return {"colour_de": at_label, "edge_ratio": float(grad[edge].mean() / (grad[ring].mean() + 1e-6)),
            "shift_gain": float(best - at_label), "roof_px": int(roof.sum())}


def audit_one(row, others_tree, others_geoms, zoom, fetcher, min_side):
    out, err = render_roof(row, zoom, fetcher, None, min_side=min_side, scale=3.0, max_px=1024)
    if out is None:
        return {"roof_id": row.roof_id, "error": err}, None
    rgb, roof, frac, size, (px0, py0, valid) = out
    geom = to_mercator(row.geometry)
    from shapely.geometry import box

    from roofstudy.geo import window_transform

    t = window_transform(px0, py0, zoom)
    win = box(t.c, t.f + t.e * size, t.c + t.a * size, t.f)
    near = [others_geoms[i] for i in others_tree.query(win) if not others_geoms[i].equals(geom)]
    others = np.zeros_like(roof)
    for g in near:
        others |= roof_mask(g, px0, py0, size, zoom)
    s = scores(rgb, roof, valid, others & ~roof)
    return {"roof_id": row.roof_id, "valid_frac": frac, **s}, (rgb, roof)


def outline(rgb, roof, cell):
    from scipy import ndimage as ndi

    img = rgb.copy()
    edge = roof ^ ndi.binary_erosion(roof, iterations=1)
    img[edge] = (255, 230, 0)
    return Image.fromarray(img).resize((cell, cell), Image.NEAREST)


def draw_sheets(crops, out_dir, cell=200, cols=6, rows=5):
    per = cols * rows
    ids = []
    for s in range(0, len(crops), per):
        sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
        d = ImageDraw.Draw(sheet)
        for k, (rid, rgb, roof) in enumerate(crops[s:s + per]):
            x, y = (k % cols) * cell, (k // cols) * cell
            sheet.paste(outline(rgb, roof, cell - 4), (x + 2, y + 2))
            num = s + k
            d.rectangle([x + 2, y + 2, x + 34, y + 20], fill="black")
            d.text((x + 6, y + 5), str(num), fill="white")
            ids.append({"number": num, "sheet": s // per, "roof_id": rid})
        sheet.save(out_dir / f"review_{s // per:02d}.jpg", quality=90)
    pd.DataFrame(ids).to_csv(out_dir / "review_ids.csv", index=False)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


SCORE_COLS = ["colour_de", "edge_ratio", "shift_gain"]


def _design(df):
    X = df[SCORE_COLS].copy()
    X["log_px"] = np.log1p(df["roof_px"])
    return X.to_numpy()


def filter_estimate(judged, y, sc, out_dir, keep_present=0.95):
    """Combine the scores in a logistic model, cross-validated on the labelled roofs. The cut keeps
    `keep_present` of the outlines judged present; report what it removes, then apply it to every roof."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = judged[SCORE_COLS + ["roof_px"]].notna().all(axis=1).to_numpy()
    if ok.sum() < 30 or len(set(y[ok])) < 2:
        return []
    X, yy = _design(judged[ok]), y[ok]
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    p = cross_val_predict(model, X, yy, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    cut = float(np.quantile(p[~yy], keep_present))
    caught = float((p[yy] > cut).mean())
    model.fit(X, yy)
    full = sc[sc[SCORE_COLS + ["roof_px"]].notna().all(axis=1)].copy()
    full["p_not_on_building"] = model.predict_proba(_design(full))[:, 1]
    flagged = float((full["p_not_on_building"] > cut).mean())
    full["flag"] = full["p_not_on_building"] > cut
    full[["roof_id", "cls", "p_not_on_building", "flag"]].to_csv(out_dir / "flags.csv", index=False)
    by_cls = full.groupby("cls")["flag"].agg(["mean", "size"])
    return ["", "## Filter for the full dataset", "",
            f"Logistic model on the three scores plus roof size, 5-fold cross-validated on the labelled roofs: "
            f"AUC {roc_auc_score(yy, p):.2f}. A cut that keeps {keep_present:.0%} of the outlines judged present "
            f"removes {caught:.0%} of the empty or shifted ones.", "",
            f"Applied to all {len(full)} scored roofs, it flags {flagged:.0%} "
            "(written to `flags.csv`).", "",
            by_cls.rename(columns={"mean": "share flagged", "size": "roofs"}).to_markdown(floatfmt=".2f")]


def summarise(out_dir, roofs):
    from sklearn.metrics import roc_auc_score

    sc = pd.read_csv(out_dir / "scores.csv")
    lab = pd.read_csv(out_dir / "review_labels.csv")
    lab = lab[lab["label"].isin(LABELS)].merge(sc, on="roof_id")
    judged = lab[lab["label"] != "unclear"]
    lines = [f"# Outline audit: {len(lab)} roofs labelled by eye", "",
             "| label | roofs | share | 95% interval |", "|---|---:|---:|---:|"]
    for name in LABELS:
        k, n = int((lab["label"] == name).sum()), len(lab)
        lo, hi = wilson(k, n)
        lines.append(f"| {name} | {k} | {k / n:.0%} | {lo:.0%}–{hi:.0%} |")
    by_cls = pd.crosstab(lab["cls"], lab["label"], margins=True)
    lines += ["", "## By class", "", by_cls.astype(str).to_markdown(), ""]
    y = (judged["label"] != "present").to_numpy()  # empty or shifted: the outline is not on the building
    lines += ["## How well the automatic scores find outlines not on a building", "",
              "AUC over the labelled roofs (unclear excluded). Low colour_de and edge_ratio, and high shift_gain, point "
              "to an outline not on its building.", "",
              "| score | AUC |", "|---|---:|"]
    for col, sign in (("colour_de", -1), ("edge_ratio", -1), ("shift_gain", 1)):
        ok = judged[col].notna()
        if ok.sum() and len(set(y[ok])) == 2:
            lines.append(f"| {col} | {roc_auc_score(y[ok], sign * judged.loc[ok, col]):.2f} |")
    lines += filter_estimate(judged, y, sc, out_dir)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/content/cache")
    ap.add_argument("--dataset", default="kakuma")
    ap.add_argument("--zoom", type=int, default=20)
    ap.add_argument("--min-side", type=float, default=24.0)
    ap.add_argument("--review", type=int, default=240, help="random roofs drawn on review sheets")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="score only N random roofs (test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarise", action="store_true", help="read review_labels.csv and report")
    args = ap.parse_args()
    setup_logging()

    import geopandas as gpd
    from shapely import STRtree

    store = Store(args.out)
    roofs = gpd.read_parquet(store.roofs)
    roofs = roofs[roofs["dataset"] == args.dataset]
    out_dir = store._dir("results", f"audit_{args.dataset}")
    if args.summarise:
        summarise(out_dir, roofs)
        return

    # every building of the dataset, any class, so neighbours are masked out of the ground
    geoms = [to_mercator(g) for g in roofs.geometry]
    tree = STRtree(geoms)
    todo = roofs.sample(frac=1, random_state=args.seed)
    if args.limit:
        todo = todo.head(args.limit)
    review_ids = set(todo["roof_id"].head(args.review))
    fetcher = TileFetcher(os.path.join(args.cache, "tiles"))

    def run(row):
        try:
            return audit_one(row, tree, geoms, args.zoom, fetcher, args.min_side)
        except Exception as err:
            return {"roof_id": row.roof_id, "error": f"{type(err).__name__}: {err}"[:200]}, None

    rows, crops = [], {}
    with ThreadPoolExecutor(args.workers) as pool:
        for rec, crop in tqdm(pool.map(run, todo.itertuples(index=False)), total=len(todo), desc="audit"):
            rows.append(rec)
            if crop is not None and rec["roof_id"] in review_ids:
                crops[rec["roof_id"]] = crop
    sc = pd.DataFrame(rows).merge(roofs[["roof_id", "cls"]], on="roof_id")
    sc.to_csv(out_dir / "scores.csv", index=False)
    order = [r for r in todo["roof_id"].head(args.review) if r in crops]
    draw_sheets([(r, *crops[r]) for r in order], out_dir)
    if not (out_dir / "review_labels.csv").exists():
        pd.DataFrame({"roof_id": order, "label": ""}).to_csv(out_dir / "review_labels.csv", index=False)
    log.info("scored %d roofs (%d errors); %d on review sheets in %s", len(sc), sc.get("error").notna().sum()
             if "error" in sc else 0, len(order), out_dir)


if __name__ == "__main__":
    main()
