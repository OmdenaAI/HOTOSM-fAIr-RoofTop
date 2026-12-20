"""Training augmentation, torch-free (design doc §6): window jitter, colour jitter, rotations and flips."""

import numpy as np
from PIL import Image, ImageEnhance

from fair_rooftop.params import MIN_SIDE_M, SCALE
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.window import Window, crop_window, tile_box

SCALE_RANGE = (1.4, 1.8)
SHIFT = 0.05  # centre shift, as a share of the window side


def jittered_window(bounds_merc, lat: float, zoom: int, ctx: Window, base: Window, rng) -> Window:
    """A crop window with a random scale and centre shift, kept inside the cached context and the exported
    chips (the tiles of the base window)."""
    scale = rng.uniform(*SCALE_RANGE)
    win = crop_window(bounds_merc, lat, zoom, MIN_SIDE_M * scale / SCALE, scale)
    dx, dy = (round(v * win.size) for v in rng.uniform(-SHIFT, SHIFT, 2))
    tx0, ty0, tx1, ty1 = tile_box(base)
    x0, y0 = max(ctx.px0, tx0), max(ctx.py0, ty0)
    x1, y1 = min(ctx.px0 + ctx.size, tx1), min(ctx.py0 + ctx.size, ty1)
    size = min(win.size, x1 - x0, y1 - y0)
    px0 = int(np.clip(win.px0 + dx, x0, x1 - size))
    py0 = int(np.clip(win.py0 + dy, y0, y1 - size))
    return Window(px0, py0, size, zoom)


def colour_jitter(rgb: np.ndarray, rng, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02) -> np.ndarray:
    """Random brightness, contrast and saturation factors in [1 - s, 1 + s] and a hue shift in [-hue, hue]."""
    img = Image.fromarray(rgb, "RGB")
    for enhancer, strength in (
        (ImageEnhance.Brightness, brightness),
        (ImageEnhance.Contrast, contrast),
        (ImageEnhance.Color, saturation),
    ):
        if strength:
            img = enhancer(img).enhance(rng.uniform(1 - strength, 1 + strength))
    if hue:
        shift = int(round(rng.uniform(-hue, hue) * 255))
        if shift:
            hsv = np.asarray(img.convert("HSV")).copy()
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + shift) % 256
            img = Image.fromarray(hsv, "HSV").convert("RGB")
    return np.asarray(img, np.uint8).copy()


def rotate_flip(image: np.ndarray, weights: np.ndarray, k: int, flip: bool) -> tuple[np.ndarray, np.ndarray]:
    """The same 90-degree rotation and horizontal flip on a CHW image and its GxG roof weights."""
    image = np.rot90(image, k, axes=(1, 2))
    weights = np.rot90(weights, k)
    if flip:
        image, weights = image[:, :, ::-1], weights[:, ::-1]
    return np.ascontiguousarray(image), np.ascontiguousarray(weights)


def augment_crop(cache, i: int, zoom: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Augmented (image, roof weights) of roof `i` at `zoom` from a RoofCache."""
    bounds_merc, lat = cache.geometry(i, zoom)
    win = jittered_window(bounds_merc, lat, zoom, cache.ctx(i, zoom), cache.base(i, zoom), rng)
    rgb, mask = cache.crop(i, zoom, win)
    if not mask.any():  # the roof left the window: use the plain crop window
        rgb, mask = cache.crop(i, zoom)
    image = to_input(colour_jitter(rgb, rng))
    return rotate_flip(image, roof_weights(mask), int(rng.integers(4)), bool(rng.integers(2)))
