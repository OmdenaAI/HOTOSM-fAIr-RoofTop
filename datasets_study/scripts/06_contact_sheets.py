"""Step 6: contact sheets, one per dataset and class, for looking at the roofs and auditing labels.

Each cell is one rendered crop with the roof outline in yellow. Sheets are cut from the
same crops the statistics use, so what you see is what was measured.

Output: <out>/results/z<zoom>/contact_sheets/<dataset>__<class>.jpg
"""
import argparse
import logging

import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from roofstudy.render import decode_png
from roofstudy.store import Store, setup_logging

log = logging.getLogger("sheets")


def cell(rgb_png, mask_png, size):
    rgb = decode_png(rgb_png).copy()
    edge = find_boundaries(decode_png(mask_png) > 0, mode="inner")
    rgb[edge] = (255, 230, 0)
    return Image.fromarray(rgb).resize((size, size), Image.NEAREST)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zoom", type=int, default=19)
    ap.add_argument("--n", type=int, default=48, help="roofs per sheet")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--cell", type=int, default=160, help="cell size in pixels")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_logging()

    store = Store(args.out)
    meta = store.read_sample()[["roof_id", "dataset", "cls"]]
    crops = store.read_crops(args.zoom).merge(meta, on="roof_id")
    out = store.results(args.zoom, "contact_sheets")
    rng = np.random.default_rng(args.seed)
    for (dataset, cls), g in crops.groupby(["dataset", "cls"]):
        g = g.iloc[rng.permutation(len(g))[: args.n]]
        rows = int(np.ceil(len(g) / args.cols))
        sheet = Image.new("RGB", (args.cols * args.cell, rows * args.cell + 28), "white")
        ImageDraw.Draw(sheet).text((6, 6), f"{dataset} / {cls} / z{args.zoom} / {len(g)} roofs", fill="black")
        for i, r in enumerate(g.itertuples(index=False)):
            sheet.paste(cell(r.rgb_png, r.mask_png, args.cell),
                        ((i % args.cols) * args.cell, 28 + (i // args.cols) * args.cell))
        sheet.save(out / f"{dataset}__{cls}.jpg", quality=90)
        # Keep the ids so a reviewer can note wrong labels by position.
        g[["roof_id"]].reset_index(drop=True).to_csv(out / f"{dataset}__{cls}.ids.csv", index_label="position")
    log.info("wrote contact sheets to %s", out)


if __name__ == "__main__":
    main()
