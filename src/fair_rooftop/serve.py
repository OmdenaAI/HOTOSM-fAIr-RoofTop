"""One roof material per building footprint, from fAIr's chips and an ONNX session (design doc §10)."""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from fair_rooftop.params import CONFIDENCE_THRESHOLD, MAX_SIDE_M, MIN_COVER, SERVE_ZOOMS, ZOOMS
from fair_rooftop.postprocess import classify, pool_logits, softmax
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.window import (
    TILE_SIZE,
    Window,
    bbox_center_lat,
    bounds,
    chip_index,
    chips_zoom,
    crop_window,
    mosaic,
    read_footprint,
    roof_cover,
    roof_mask,
    tile_box,
    too_large,
)

BATCH = 16

log = logging.getLogger(__name__)


def _features(buildings: Any) -> list[dict]:
    """The features of a FeatureCollection; raises on other JSON, which a mapper's own file can hold."""
    if isinstance(buildings, dict):
        features = buildings.get("features")
        kind = buildings.get("type")
        found = f"a {kind}" if kind else "an object without a type"
        if isinstance(features, list | tuple):
            wrong = [type(f).__name__ for f in features if not isinstance(f, dict)]
            if not wrong:
                return features
            found = f"a {wrong[0]} among the features"
        elif kind == "FeatureCollection":
            found += " without a list of features"
    else:
        found = f"a {type(buildings).__name__}"
    raise ValueError(
        "expected the footprints as a GeoJSON FeatureCollection in EPSG:4326 "
        f"(longitude and latitude in degrees), got {found}"
    )


def _touches(win: Window, corners: np.ndarray) -> bool:
    """Whether a window touches a chip; `corners` are the chips' top-left pixels, (n, 2).

    The window's tiles are not listed: near a pole, where Web Mercator stretches, a small footprint can have
    millions.
    """
    x0, y0, x1, y1 = tile_box(win)
    x, y = corners.T
    return bool(((x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)).any())


def _sample(
    merc: dict, win: Window, chips: dict, corners: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(model input, roof weights, cover) of one building: the crop the training cache holds.

    `merc` is the building in EPSG:3857 and `win` its crop window. None if the crop touches no chip: most of
    the buildings, when an area is served in blocks of chips.
    """
    if not _touches(win, corners):
        return None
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
    or its confidence is below `threshold`. Features that are not polygons, and polygons over MAX_SIDE_M long,
    are skipped, but a file with features and no polygon at all raises.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    features = _features(buildings)
    chips = chip_index(chip_folder)
    zoom = chips_zoom(chips, chip_folder, SERVE_ZOOMS)
    if zoom not in ZOOMS:
        trained = " or ".join(str(z) for z in ZOOMS)
        log.warning(
            "zoom %d: not a training zoom, so answers are less reliable; use zoom %s chips if you can",
            zoom,
            trained,
        )
    corners = np.array([(x, y) for _, x, y in chips]) * TILE_SIZE
    out, batch = [], []
    skipped = large = low_cover = 0
    for n, feature in enumerate(features, start=1):
        geometry = feature.get("geometry")
        merc = read_footprint(geometry, n)
        if merc is None:
            skipped += 1
            continue
        box, lat = bounds(merc), bbox_center_lat(geometry)
        if too_large(box, lat):
            large += 1
            continue
        sample = _sample(merc, crop_window(box, lat, zoom), chips, corners)
        if sample is None or sample[-1] < MIN_COVER:
            low_cover += 1
            continue
        batch.append((feature, *sample))
        if len(batch) == BATCH:
            out += _predict_batch(session, batch, threshold)
            batch = []
    if features and skipped == len(features):
        raise ValueError(
            f"none of the {len(features)} features is a polygon: use a file of building outlines, not points"
        )
    if batch:
        out += _predict_batch(session, batch, threshold)
    log.info(
        "%d buildings: %d classified, %d without enough imagery, %d not polygons, "
        "%d left out as too large for a building (over %d m)",
        len(features),
        len(out),
        low_cover,
        skipped,
        large,
        MAX_SIDE_M,
    )
    return {"type": "FeatureCollection", "features": out}
