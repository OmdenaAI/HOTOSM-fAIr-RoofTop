"""Figures for the study. Classes keep the same colours everywhere (see taxonomy.CLASS_COLOURS)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .taxonomy import CLASS_COLOURS  # noqa: E402

DATASET_COLOURS = ["#1b6ca8", "#d1495b", "#00798c", "#edae49", "#66a182", "#8d6a9f", "#2e4057", "#c0843d"]


def _legend(ax, handles_labels, title):
    ax.legend(*zip(*handles_labels), title=title, fontsize=8, title_fontsize=9, loc="best", markerscale=1.5,
              frameon=False)


def scatter_pair(xy, y, datasets, title, path):
    """Same 2-D projection twice: coloured by class (left) and by dataset (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    hl = []
    for cls in [c for c in CLASS_COLOURS if c in set(y)]:
        m = y == cls
        h = axes[0].scatter(xy[m, 0], xy[m, 1], s=7, alpha=0.7, c=CLASS_COLOURS[cls], linewidths=0)
        hl.append((h, f"{cls} ({m.sum()})"))
    _legend(axes[0], hl, "class")
    hl = []
    for i, ds in enumerate(sorted(set(datasets))):
        m = datasets == ds
        h = axes[1].scatter(xy[m, 0], xy[m, 1], s=7, alpha=0.7, c=DATASET_COLOURS[i % len(DATASET_COLOURS)],
                            linewidths=0)
        hl.append((h, f"{ds} ({m.sum()})"))
    _legend(axes[1], hl, "dataset")
    axes[0].set_title("coloured by roof class")
    axes[1].set_title("coloured by dataset")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def heatmap(df, title, path, fmt="{:.2f}", cmap="viridis", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * df.shape[1], 1.0 + 0.7 * df.shape[0]))
    vals = df.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(df.shape[1]), df.columns, rotation=45, ha="right")
    ax.set_yticks(range(df.shape[0]), df.index)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            if not np.isnan(vals[i, j]):
                light = (vals[i, j] - lo) / (hi - lo + 1e-9) < 0.5
                ax.text(j, i, fmt.format(vals[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if light else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def dendrogram(centroids, title, path):
    from scipy.cluster.hierarchy import dendrogram as dg
    from scipy.cluster.hierarchy import linkage

    fig, ax = plt.subplots(figsize=(7, 4))
    dg(linkage(centroids.to_numpy(), method="average", metric="cosine"), labels=list(centroids.index), ax=ax,
       color_threshold=0)
    ax.set_ylabel("cosine distance between class centroids")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def feature_boxes(F, y, features, order, path):
    labels = [c for c in order if c in set(y)]
    cols = 3
    rows = int(np.ceil(len(features) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows))
    for ax, feat in zip(np.ravel(axes), features):
        data = [F[feat][y == c] for c in labels]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True)
        for patch, c in zip(bp["boxes"], labels):
            patch.set_facecolor(CLASS_COLOURS[c])
            patch.set_alpha(0.8)
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=40, ha="right", fontsize=8)
        ax.set_title(feat, fontsize=10)
    for ax in np.ravel(axes)[len(features):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
