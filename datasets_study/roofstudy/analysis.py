"""Separability statistics. All cross-validation splits keep whole neighbourhood blocks together,
so a score never comes from a test roof whose next-door neighbour was in training.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def _probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))


def _folds(y, groups, n_splits):
    n = min(n_splits, int(pd.Series(y).value_counts().min()), len(set(groups)))
    if n < 2:
        return []
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))


def cv_predict(X, y, groups, n_splits=5):
    """Out-of-fold predictions of a linear probe; NaN-free only for rows that were in a test fold."""
    pred = np.full(len(y), None, dtype=object)
    proba = None
    classes = np.unique(y)
    for tr, te in _folds(y, groups, n_splits):
        if len(np.unique(y[tr])) < 2:  # few blocks: a fold can lose a class entirely
            continue
        model = _probe().fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
        p = model.predict_proba(X[te])
        if proba is None:
            proba = np.full((len(y), len(classes)), np.nan)
        cols = [list(classes).index(c) for c in model.classes_]
        proba[np.ix_(te, cols)] = p
    return pred, proba, classes


def probe_report(X, y, groups, order):
    pred, _, _ = cv_predict(X, y, groups)
    keep = pred != None  # noqa: E711  (object array)
    labels = [c for c in order if c in set(y)]
    p, r, f, n = precision_recall_fscore_support(y[keep], pred[keep].astype(str), labels=labels, zero_division=0)
    table = pd.DataFrame({"precision": p, "recall": r, "f1": f, "n": n}, index=labels)
    cm = confusion_matrix(y[keep], pred[keep].astype(str), labels=labels, normalize="true")
    macro = f1_score(y[keep], pred[keep].astype(str), labels=labels, average="macro", zero_division=0)
    return table, pd.DataFrame(cm, index=labels, columns=labels), macro


def pairwise_auc(X, y, groups, order, min_n=20):
    """Binary probe AUC for each pair of classes: 0.5 = indistinguishable, 1.0 = fully separable."""
    labels = [c for c in order if (y == c).sum() >= min_n]
    out = pd.DataFrame(np.nan, index=labels, columns=labels)
    for a, b in itertools.combinations(labels, 2):
        idx = np.where((y == a) | (y == b))[0]
        yy = (y[idx] == a).astype(int)
        scores = np.full(len(idx), np.nan)
        for tr, te in _folds(yy, groups[idx], 5):
            if len(np.unique(yy[tr])) < 2:
                continue
            scores[te] = _probe().fit(X[idx][tr], yy[tr]).predict_proba(X[idx][te])[:, 1]
        ok = ~np.isnan(scores)
        if ok.sum() and len(set(yy[ok])) == 2:
            out.loc[a, b] = out.loc[b, a] = roc_auc_score(yy[ok], scores[ok])
    return out


def dataset_identity(X, y, datasets, groups, min_n=20):
    """Within each class, how well a probe tells which dataset a roof came from.

    Balanced accuracy far above chance means each dataset has its own look; a class that only
    comes from one or two datasets is then at risk of being learned as "that dataset".
    """
    rows = []
    for cls in np.unique(y):
        m = y == cls
        counts = pd.Series(datasets[m]).value_counts()
        keep_ds = counts[counts >= min_n].index
        if len(keep_ds) < 2:
            continue
        idx = np.where(m & np.isin(datasets, keep_ds))[0]
        pred, _, _ = cv_predict(X[idx], datasets[idx], groups[idx])
        ok = pred != None  # noqa: E711
        if not ok.any():
            continue
        truth, guess = datasets[idx][ok], pred[ok].astype(str)
        bal = np.mean([np.mean(guess[truth == d] == d) for d in keep_ds])
        rows.append({"class": cls, "datasets": len(keep_ds), "balanced_accuracy": bal, "chance": 1 / len(keep_ds)})
    return pd.DataFrame(rows)


def cross_dataset(X, y, datasets, groups, min_n=20):
    """Train on dataset A, test on dataset B, on the classes both have; compare with B's own CV score."""
    rows = []
    names = sorted(set(datasets))
    for a, b in itertools.permutations(names, 2):
        ca = {c for c in np.unique(y[datasets == a]) if ((datasets == a) & (y == c)).sum() >= min_n}
        cb = {c for c in np.unique(y[datasets == b]) if ((datasets == b) & (y == c)).sum() >= min_n}
        shared = sorted(ca & cb)
        if len(shared) < 2:
            continue
        tr = np.isin(y, shared) & (datasets == a)
        te = np.isin(y, shared) & (datasets == b)
        transfer = f1_score(y[te], _probe().fit(X[tr], y[tr]).predict(X[te]), average="macro", zero_division=0)
        pred, _, _ = cv_predict(X[te], y[te], groups[te])
        ok = pred != None  # noqa: E711
        within = f1_score(y[te][ok], pred[ok].astype(str), average="macro", zero_division=0) if ok.any() else np.nan
        rows.append({"train": a, "test": b, "classes": "+".join(shared), "macro_f1_transfer": transfer,
                     "macro_f1_within_test": within, "drop": within - transfer})
    return pd.DataFrame(rows)


def silhouettes(X, y, datasets):
    from sklearn.metrics import silhouette_score

    Z = StandardScaler().fit_transform(X)
    return pd.DataFrame([
        {"grouping": "by class", "silhouette_cosine": silhouette_score(Z, y, metric="cosine", random_state=SEED)},
        {"grouping": "by dataset", "silhouette_cosine": silhouette_score(Z, datasets, metric="cosine",
                                                                          random_state=SEED)},
    ])


def class_centroids(X, y, datasets):
    """Class centroids that weight each dataset equally (so Dar's metal does not define 'metal')."""
    Z = StandardScaler().fit_transform(X)
    cents = {}
    for cls in np.unique(y):
        per_ds = [Z[(y == cls) & (datasets == d)].mean(0) for d in np.unique(datasets[y == cls])]
        cents[cls] = np.mean(per_ds, axis=0)
    return pd.DataFrame(cents).T


def ks_between_classes(F, y, order, min_n=20):
    """KS statistic D (0 = same distribution, 1 = no overlap) per feature for each class pair."""
    labels = [c for c in order if (y == c).sum() >= min_n]
    rows = []
    for a, b in itertools.combinations(labels, 2):
        for col in F.columns:
            d = ks_2samp(F[col][y == a], F[col][y == b]).statistic
            rows.append({"class_a": a, "class_b": b, "feature": col, "D": d})
    return pd.DataFrame(rows)


def ks_between_datasets(F, y, datasets, min_n=20):
    """For each class, KS D per feature between every pair of datasets that have the class.

    This is the dataset-shift view: same roof type, different source.
    """
    rows = []
    for cls in np.unique(y):
        names = [d for d in np.unique(datasets) if ((y == cls) & (datasets == d)).sum() >= min_n]
        for a, b in itertools.combinations(names, 2):
            for col in F.columns:
                d = ks_2samp(F[col][(y == cls) & (datasets == a)], F[col][(y == cls) & (datasets == b)]).statistic
                rows.append({"class": cls, "dataset_a": a, "dataset_b": b, "feature": col, "D": d})
    return pd.DataFrame(rows)


def within_dataset(X, y, datasets, groups, order, min_n=20):
    """Separability measured inside each dataset, so the source cannot help the probe.

    Pooled scores can be inflated when two classes come mostly from different datasets: the probe
    then separates the datasets, not the materials. Here every probe sees one dataset only.
    Returns (per-class F1 rows, pairwise AUC rows), both in long form with a `dataset` column.
    """
    f1_rows, auc_rows = [], []
    for name in sorted(set(datasets)):
        in_ds = datasets == name
        labels = [c for c in order if (in_ds & (y == c)).sum() >= min_n]
        if len(labels) < 2:
            continue
        idx = np.where(in_ds & np.isin(y, labels))[0]
        table, _, macro = probe_report(X[idx], y[idx], groups[idx], labels)
        for cls, row in table.iterrows():
            f1_rows.append({"dataset": name, "class": cls, "f1": row["f1"], "n": int(row["n"]),
                            "classes_in_test": len(labels), "macro_f1": macro})
        auc = pairwise_auc(X[idx], y[idx], groups[idx], labels, min_n)
        for a, b in itertools.combinations(labels, 2):
            auc_rows.append({"dataset": name, "class_a": a, "class_b": b, "auc": auc.loc[a, b],
                             "n_pair": int(min((y[idx] == a).sum(), (y[idx] == b).sum()))})
    return pd.DataFrame(f1_rows), pd.DataFrame(auc_rows)


def within_auc_matrix(auc_rows, order):
    """Class x class matrix of within-dataset AUC, averaged over the datasets that hold both
    classes (weighted by the smaller class count). NaN = no dataset holds both."""
    if not len(auc_rows):
        return pd.DataFrame(), pd.DataFrame()
    ok = auc_rows.dropna(subset=["auc"])
    labels = [c for c in order if c in set(ok["class_a"]) | set(ok["class_b"])]
    mean = pd.DataFrame(np.nan, index=labels, columns=labels)
    where = pd.DataFrame("", index=labels, columns=labels)
    for (a, b), g in ok.groupby(["class_a", "class_b"]):
        v = np.average(g["auc"], weights=g["n_pair"])
        mean.loc[a, b] = mean.loc[b, a] = v
        where.loc[a, b] = where.loc[b, a] = "+".join(g["dataset"])
    return mean, where
