"""Review sheets for judging roofs by eye, and the Wilson interval for the shares judged."""

import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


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
