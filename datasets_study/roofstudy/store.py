"""Where every step reads and writes. All outputs live under one root (a Google Drive folder on Colab)."""
import glob
import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "rasterio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class Store:
    def __init__(self, out):
        self.root = Path(out)

    def _dir(self, *parts):
        p = self.root.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def roofs(self):
        return self._dir("index") / "roofs.parquet"

    @property
    def sample(self):
        return self._dir("index") / "sample.parquet"

    def crops_dir(self, zoom):
        return self._dir("crops", f"z{zoom}")

    def features(self, zoom, kind):
        suffix = "parquet" if kind == "handcrafted" else "npz"
        return self._dir("features") / f"z{zoom}_{kind}.{suffix}"

    def results(self, zoom, *sub):
        return self._dir("results", f"z{zoom}", *sub)

    def read_sample(self):
        return gpd.read_parquet(self.sample)

    def read_crops(self, zoom, columns=None):
        parts = sorted(glob.glob(str(self.crops_dir(zoom) / "part-*.parquet")))
        if not parts:
            raise FileNotFoundError(f"no crops for z{zoom}; run 03_render_crops.py first")
        return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)
