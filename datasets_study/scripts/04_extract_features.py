"""Step 4: hand-crafted features and DINOv2 embeddings for every rendered crop.

Output per zoom: <out>/features/z<zoom>_handcrafted.parquet and z<zoom>_dino.npz (ids, emb).
DINOv2 runs on the GPU when there is one; on CPU it is slow but works.
"""
import argparse
import logging

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from roofstudy.features import DinoEmbedder, handcrafted
from roofstudy.geo import to_mercator
from roofstudy.render import decode_png
from roofstudy.store import Store, setup_logging

log = logging.getLogger("features")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zooms", default="19,20")
    ap.add_argument("--dino-model", default="facebook/dinov2-base", help="'' to skip embeddings")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    setup_logging()

    store = Store(args.out)
    sample = store.read_sample().set_index("roof_id")
    embedder = DinoEmbedder(args.dino_model) if args.dino_model else None

    for zoom in map(int, args.zooms.split(",")):
        crops = store.read_crops(zoom)
        crops = crops[crops["roof_id"].isin(sample.index)]
        rows = []
        for r in tqdm(crops.itertuples(index=False), total=len(crops), desc=f"z{zoom} hand-crafted"):
            s = sample.loc[r.roof_id]
            feats = handcrafted(decode_png(r.rgb_png), decode_png(r.mask_png) > 0, to_mercator(s.geometry), s.lat)
            if feats:
                rows.append({"roof_id": r.roof_id, **feats})
        pd.DataFrame(rows).to_parquet(store.features(zoom, "handcrafted"))
        log.info("z%d: hand-crafted features for %d roofs", zoom, len(rows))

        if embedder is None:
            continue
        ids, embs = [], []
        for start in tqdm(range(0, len(crops), args.batch), desc=f"z{zoom} DINOv2"):
            chunk = crops.iloc[start:start + args.batch]
            rgbs = [decode_png(b) for b in chunk["rgb_png"]]
            masks = [decode_png(b) > 0 for b in chunk["mask_png"]]
            embs.append(embedder(rgbs, masks))
            ids += chunk["roof_id"].tolist()
        np.savez_compressed(store.features(zoom, "dino"), ids=np.array(ids), emb=np.concatenate(embs))
        log.info("z%d: embeddings for %d roofs", zoom, len(ids))


if __name__ == "__main__":
    main()
