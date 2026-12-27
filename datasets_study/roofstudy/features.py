"""Two kinds of features per roof crop.

1. Hand-crafted, computed on roof pixels only, grouped so they can be explained:
   colour (CIELAB, HSV), texture (LBP, GLCM, edges) and shape (area, compactness, elongation).
2. Embeddings from a frozen DINOv2 backbone (Apache-2.0), mean-pooled over the patches that
   fall on the roof, plus the CLS token.
"""
import math

import numpy as np
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import sobel

LBP_P, LBP_R = 8, 1
FEATURE_GROUPS = {"colour": [], "texture": [], "shape": []}


def _register(group, names):
    for n in names:
        if n not in FEATURE_GROUPS[group]:
            FEATURE_GROUPS[group].append(n)
    return names


COLOUR = _register("colour", ["L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std",
                              "sat_mean", "val_mean", "hue_cos", "hue_sin"])
TEXTURE = _register("texture", [f"lbp_{i}" for i in range(LBP_P + 2)]
                    + ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "edge_mean"])
SHAPE = _register("shape", ["log_area_m2", "compactness", "elongation"])


def handcrafted(rgb, mask, geom_merc, lat):
    """Features of the roof pixels. Returns None if the roof covers fewer than 9 valid pixels."""
    if mask.sum() < 9:
        return None
    img = rgb.astype(np.float64) / 255.0
    lab = rgb2lab(img)[mask]
    hsv = rgb2hsv(img)[mask]
    hue = hsv[:, 0] * 2 * math.pi
    weight = hsv[:, 1] + 1e-6  # grey pixels have no meaningful hue
    out = dict(zip(COLOUR, [*lab.mean(0), *lab.std(0), hsv[:, 1].mean(), hsv[:, 2].mean(),
                            float(np.average(np.cos(hue), weights=weight)),
                            float(np.average(np.sin(hue), weights=weight))]))

    grey = (np.dot(img, [0.299, 0.587, 0.114]) * 255).astype(np.uint8)
    lbp = local_binary_pattern(grey, LBP_P, LBP_R, method="uniform")[mask]
    hist = np.bincount(lbp.astype(int), minlength=LBP_P + 2)[: LBP_P + 2] / lbp.size
    out.update(zip(TEXTURE[: LBP_P + 2], hist))

    rows, cols = np.where(mask)
    patch = grey[rows.min():rows.max() + 1, cols.min():cols.max() + 1] // 8  # 32 grey levels
    glcm = graycomatrix(patch, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                        symmetric=True, normed=True)
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        out[f"glcm_{prop}"] = float(np.nan_to_num(graycoprops(glcm, prop).mean()))
    out["edge_mean"] = float(sobel(grey / 255.0)[mask].mean())

    cos2 = math.cos(math.radians(lat)) ** 2
    area = max(geom_merc.area * cos2, 1e-3)
    perim = max(geom_merc.length * math.sqrt(cos2), 1e-3)
    rect = geom_merc.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    sides = sorted({round(math.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1])), 6) for i in range(4)})
    elong = sides[-1] / sides[0] if len(sides) > 1 and sides[0] > 0 else 1.0
    out.update(log_area_m2=math.log10(area), compactness=4 * math.pi * area / perim ** 2, elongation=elong)
    return out


class DinoEmbedder:
    """Frozen DINOv2 on 224x224 crops; returns [CLS | mean of roof patches] per crop."""

    def __init__(self, model_name="facebook/dinov2-base", device=None):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.patch = self.model.config.patch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, rgbs, masks, size=224):
        torch = self.torch
        from PIL import Image

        grid = size // self.patch
        x = np.stack([np.asarray(Image.fromarray(r).resize((size, size), Image.BICUBIC)) for r in rgbs])
        m = np.stack([np.asarray(Image.fromarray(k.astype(np.uint8) * 255).resize((grid, grid), Image.BOX))
                      for k in masks]).astype(np.float32) / 255.0
        x = (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        with torch.no_grad():
            tokens = self.model(pixel_values=x.to(self.device)).last_hidden_state.cpu()
        cls_tok, patches = tokens[:, 0], tokens[:, 1:1 + grid * grid]
        w = torch.from_numpy(m.reshape(len(rgbs), -1))
        w = torch.where(w.sum(1, keepdim=True) > 0, w, torch.ones_like(w))  # tiny roof: use all patches
        roof = (patches * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True)
        return torch.cat([cls_tok, roof], dim=1).numpy()
