"""Training data: the crop cache, samples and the epoch plan. Torch-free.

The crop cache holds, for each roof and zoom, the pixels and roof mask of a context window 1.25 times the
crop window, so augmentation can re-window without reading chips. On disk, in one directory:

- `pixels.u8`: the context windows' RGB bytes, (H, W, 3) each, concatenated.
- `masks.u8`: the context windows' roof masks, (H, W) bytes of 0 or 1, concatenated.
- `index.npy`: one row per (roof, zoom), roofs in order and zooms in `ZOOMS` order.
- `roofs.json`: the roofs' properties, each with its `label`.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from fair_rooftop.params import ZOOMS
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.window import Window

CONTEXT = 1.25  # context window = crop window with min side and scale times this

INDEX_DTYPE = np.dtype(
    [
        ("roof", "i4"),
        ("zoom", "i1"),
        ("ctx", "i8", (3,)),
        ("base", "i8", (3,)),
        ("bounds", "f8", (4,)),
        ("lat", "f8"),
        ("pix_off", "i8"),
        ("mask_off", "i8"),
    ]
)


class CacheItem(NamedTuple):
    """One roof at one zoom: `rgb` (H, W, 3) uint8 and `mask` (H, W) bool cover `ctx`."""

    zoom: int
    ctx: Window
    base: Window
    bounds_merc: tuple[float, float, float, float]
    lat: float
    rgb: np.ndarray
    mask: np.ndarray


def _inside(win: Window, ctx: Window) -> bool:
    return (
        win.zoom == ctx.zoom
        and ctx.px0 <= win.px0
        and ctx.py0 <= win.py0
        and win.px0 + win.size <= ctx.px0 + ctx.size
        and win.py0 + win.size <= ctx.py0 + ctx.size
    )


class CacheWriter:
    """Appends roofs to a new cache directory; `close` writes the index."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._pix = open(self.root / "pixels.u8", "wb")  # closed in close()
        self._msk = open(self.root / "masks.u8", "wb")
        self._rows: list[tuple] = []
        self._roofs: list[dict] = []

    def add(self, roof: dict, label: int, items: Sequence[CacheItem]) -> None:
        """Add one roof with one item per zoom in ZOOMS (any order)."""
        by_zoom = {it.zoom: it for it in items}
        if len(items) != len(ZOOMS) or sorted(by_zoom) != sorted(ZOOMS):
            raise ValueError(f"need one item per zoom {ZOOMS}, got zooms {[it.zoom for it in items]}")
        for z in ZOOMS:
            it = by_zoom[z]
            if not _inside(it.base, it.ctx):
                raise ValueError(f"roof {roof.get('roof_id')}: base window {it.base} is not inside {it.ctx}")
            if it.rgb.shape != (it.ctx.size, it.ctx.size, 3) or it.mask.shape != (it.ctx.size, it.ctx.size):
                raise ValueError(f"roof {roof.get('roof_id')}: pixels do not match context window {it.ctx}")
        index = len(self._roofs)
        for z in ZOOMS:
            it = by_zoom[z]
            pix_off, mask_off = self._pix.tell(), self._msk.tell()
            self._pix.write(np.ascontiguousarray(it.rgb, np.uint8).tobytes())
            self._msk.write(np.ascontiguousarray(it.mask, np.uint8).tobytes())
            self._rows.append((index, z, it.ctx[:3], it.base[:3], it.bounds_merc, it.lat, pix_off, mask_off))
        self._roofs.append({**roof, "label": int(label)})

    def close(self) -> None:
        self._pix.close()
        self._msk.close()
        np.save(self.root / "index.npy", np.array(self._rows, dtype=INDEX_DTYPE))
        (self.root / "roofs.json").write_text(json.dumps(self._roofs))


class RoofCache:
    """Read-only view of a cache directory (memory-mapped)."""

    def __init__(self, root: Path, index: np.ndarray, roofs: list[dict]):
        self.root = Path(root)
        self._index = index
        self.roofs = roofs
        self.n_roofs = len(roofs)
        self.labels = np.array([r["label"] for r in roofs], dtype=np.int64)
        self._pixels = np.memmap(self.root / "pixels.u8", dtype=np.uint8, mode="r")
        self._masks = np.memmap(self.root / "masks.u8", dtype=np.uint8, mode="r")

    def __getstate__(self):
        """Pickle without the memory maps (DataLoader workers reopen them instead of copying the data)."""
        return {"root": self.root, "index": self._index, "roofs": self.roofs}

    def __setstate__(self, state):
        self.__init__(state["root"], state["index"], state["roofs"])

    @classmethod
    def open(cls, root: Path) -> "RoofCache":
        root = Path(root)
        index = np.load(root / "index.npy")
        roofs = json.loads((root / "roofs.json").read_text())
        if len(index) != len(roofs) * len(ZOOMS):
            raise ValueError(f"{root}: index has {len(index)} rows for {len(roofs)} roofs")
        return cls(root, index, roofs)

    def _row(self, i: int, zoom: int):
        row = self._index[i * len(ZOOMS) + ZOOMS.index(zoom)]
        assert row["roof"] == i and row["zoom"] == zoom
        return row

    def base(self, i: int, zoom: int) -> Window:
        return Window(*(int(v) for v in self._row(i, zoom)["base"]), zoom)

    def ctx(self, i: int, zoom: int) -> Window:
        return Window(*(int(v) for v in self._row(i, zoom)["ctx"]), zoom)

    def geometry(self, i: int, zoom: int) -> tuple[tuple[float, ...], float]:
        """(bounds in EPSG:3857, latitude) of the roof, as used for its windows."""
        row = self._row(i, zoom)
        return tuple(float(v) for v in row["bounds"]), float(row["lat"])

    def crop(self, i: int, zoom: int, win: Window | None = None) -> tuple[np.ndarray, np.ndarray]:
        """RGB (S, S, 3) uint8 and roof mask (S, S) bool of `win` (default: the crop window)."""
        row = self._row(i, zoom)
        ctx = Window(*(int(v) for v in row["ctx"]), zoom)
        win = win or Window(*(int(v) for v in row["base"]), zoom)
        if not _inside(win, ctx):
            raise ValueError(f"window {win} is not inside the cached context {ctx}")
        n = ctx.size
        pix = self._pixels[row["pix_off"] : row["pix_off"] + n * n * 3].reshape(n, n, 3)
        msk = self._masks[row["mask_off"] : row["mask_off"] + n * n].reshape(n, n)
        y0, x0 = win.py0 - ctx.py0, win.px0 - ctx.px0
        sl = (slice(y0, y0 + win.size), slice(x0, x0 + win.size))
        return np.array(pix[sl]), np.array(msk[sl]).astype(bool)


def make_sample(
    cache: RoofCache, i: int, zoom: int, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """(image (3, 224, 224) float32, roof weights (16, 16) float32, label) for roof `i` at `zoom`.

    Without `rng` this is exactly the serving input of the roof's crop window; with `rng` it is augmented.
    """
    if rng is not None:
        from fair_rooftop.augment import augment_crop

        image, weights = augment_crop(cache, i, zoom, rng)
        return image, weights, int(cache.labels[i])
    rgb, mask = cache.crop(i, zoom)
    return to_input(rgb), roof_weights(mask), int(cache.labels[i])


def plan_epoch(
    labels: np.ndarray, n: int, seed: int, epoch: int, zooms: tuple[int, ...] = ZOOMS, power: float = 0.5
) -> np.ndarray:
    """(n, 2) int64 rows of (roof index, zoom) for one epoch.

    Roofs are drawn with replacement, weighted by count(class) ** -power (small classes are seen more);
    the zoom is drawn uniformly. A pure function of its arguments: resuming an epoch replays the same plan.
    """
    rng = np.random.default_rng([seed, epoch])
    labels = np.asarray(labels)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weight = counts[inverse].astype(np.float64) ** -power
    roofs = rng.choice(len(labels), size=n, replace=True, p=weight / weight.sum())
    zoom = rng.choice(np.asarray(zooms, dtype=np.int64), size=n)
    return np.stack([roofs.astype(np.int64), zoom], axis=1)


def plan_mixed(
    labels: np.ndarray,
    replay_labels: np.ndarray | None,
    n: int,
    replay_fraction: float,
    seed: int,
    epoch: int,
) -> np.ndarray:
    """(n, 3) int64 rows of (set, roof index, zoom) for one fine-tuning epoch: set 0 is the training set,
    set 1 the replay set (e.g. base train), which gets round(n * replay_fraction) rows. Each set is
    planned by `plan_epoch` (the replay set with seed + 1), then the rows are interleaved. Without a
    replay share the rows are exactly `plan_epoch`'s. A pure function of its arguments."""
    if not 0.0 <= replay_fraction < 1.0:
        raise ValueError(f"replay_fraction must be in [0, 1), got {replay_fraction}")
    n_replay = round(n * replay_fraction)
    main = plan_epoch(labels, n - n_replay, seed, epoch)
    rows = np.concatenate([np.zeros((len(main), 1), np.int64), main], axis=1)
    if n_replay == 0:
        return rows
    if replay_labels is None:
        raise ValueError("a replay share needs the replay set's labels")
    replay = plan_epoch(replay_labels, n_replay, seed + 1, epoch)
    rows = np.concatenate([rows, np.concatenate([np.ones((n_replay, 1), np.int64), replay], axis=1)])
    return rows[np.random.default_rng([seed, epoch, 1]).permutation(n)]
