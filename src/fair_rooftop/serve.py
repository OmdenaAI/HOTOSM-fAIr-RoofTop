"""One roof material per building footprint, from fAIr's chips and an ONNX session (design doc §10)."""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from fair_rooftop.params import CONFIDENCE_THRESHOLD, MIN_COVER, SERVE_ZOOMS, ZOOMS
from fair_rooftop.postprocess import classify, pool_logits, softmax
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.window import (
    bbox_center_lat,
    bounds,
    chip_index,
    crop_window,
    mosaic,
    roof_cover,
    roof_mask,
    to_mercator,
)

BATCH = 16

log = logging.getLogger(__name__)


def chips_zoom(chips: dict, folder: Path, allowed: tuple[int, ...]) -> int:
    """The zoom of a folder's chips (`chip_index`), which must all be of one zoom, one of `allowed`."""
    zooms = sorted({z for z, _, _ in chips})
    if not zooms:
        raise ValueError(f"no OAM-<x>-<y>-<z>.tif chips in {folder}")
    if len(zooms) > 1:
        raise ValueError(f"expected chips of one zoom in {folder}, got zooms {zooms}")
    if zooms[0] not in allowed:
        raise ValueError(f"zoom {zooms[0]} is not supported; use chips of one of the zooms {allowed}")
    return zooms[0]


def _is_footprint(geometry: dict | None) -> bool:
    return bool(geometry and geometry["type"] in ("Polygon", "MultiPolygon") and geometry["coordinates"])


def _sample(geometry: dict, zoom: int, chips: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """(model input, roof weights, cover) of one building: the crop the training cache holds."""
    merc = to_mercator(geometry)
    win = crop_window(bounds(merc), bbox_center_lat(geometry), zoom)
    rgb, valid = mosaic(win, chips)
    mask = roof_mask(merc, win)
    return to_input(rgb), roof_weights(mask), roof_cover(mask, valid)


def _predict_batch(session: Any, batch: list[tuple], threshold: float) -> list[dict]:
    features, images, weights, covers = zip(*batch, strict=True)
    cls, tok = session.run(["cls_logits", "token_logits"], {"image": np.stack(images)})
    probs = softmax(pool_logits(cls, tok, np.stack(weights)))
    out = []
    for feature, result in zip(features, classify(probs, np.array(covers), threshold), strict=True):
        if result is None:
            continue
        material, confidence = result
        properties = {
            "roof_material": material,
            "confidence": round(confidence, 4),
            "osm_id": (feature.get("properties") or {}).get("osm_id"),
        }
        out.append({"type": "Feature", "properties": properties, "geometry": feature["geometry"]})
    return out


def predict_session(
    session: Any, chip_folder: Path, buildings: dict, threshold: float = CONFIDENCE_THRESHOLD
) -> dict:
    """GeoJSON FeatureCollection with the `roof_material`, `confidence` and `osm_id` of each building.

    `roof_material` is the class number, the index into CLASSES: fAIr's map colours only numbers.
    `chip_folder` holds the OAM-<x>-<y>-<z>.tif chips of one zoom of SERVE_ZOOMS and `buildings` is a
    FeatureCollection of footprints in EPSG:4326. A building is left out when under MIN_COVER of it is imaged
    or its confidence is below `threshold`; features that are not polygons are skipped.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    chips = chip_index(chip_folder)
    zoom = chips_zoom(chips, chip_folder, SERVE_ZOOMS)
    if zoom not in ZOOMS:
        trained = " or ".join(str(z) for z in ZOOMS)
        log.warning(
            "zoom %d: answers are less reliable, the model was not trained on it; use zoom %s chips if you can",
            zoom,
            trained,
        )
    out, batch = [], []
    skipped = low_cover = 0
    for feature in buildings["features"]:
        geometry = feature["geometry"]
        if not _is_footprint(geometry):
            skipped += 1
            continue
        image, weights, cover = _sample(geometry, zoom, chips)
        if cover < MIN_COVER:
            low_cover += 1
            continue
        batch.append((feature, image, weights, cover))
        if len(batch) == BATCH:
            out += _predict_batch(session, batch, threshold)
            batch = []
    if batch:
        out += _predict_batch(session, batch, threshold)
    log.info(
        "%d buildings: %d classified, %d without enough imagery, %d not polygons",
        len(buildings["features"]),
        len(out),
        low_cover,
        skipped,
    )
    return {"type": "FeatureCollection", "features": out}
