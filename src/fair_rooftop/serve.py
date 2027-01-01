"""One roof material per building footprint, from fAIr's chips and an ONNX session (design doc §10)."""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from fair_rooftop.params import CONFIDENCE_THRESHOLD, MAX_SIDE_M, MIN_COVER, SERVE_ZOOMS, UNKNOWN, ZOOMS
from fair_rooftop.postprocess import classify, pool_logits, softmax
from fair_rooftop.preprocess import roof_weights, to_input
from fair_rooftop.window import (
    ORIGIN,
    TILE_SIZE,
    Window,
    bbox_center_lat,
    bounds,
    chip_index,
    chips_zoom,
    crop_window,
    mosaic,
    read_footprint,
    resolution,
    roof_cover,
    roof_mask,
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


Box = tuple[float, float, float, float]  # minx, miny, maxx, maxy in EPSG:3857


def _overlaps(a: Box, b: Box) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _chips_box(chips: dict, zoom: int) -> Box:
    """The box around the chips."""
    tiles = np.array([(x, y) for _, x, y in chips])
    side = TILE_SIZE * resolution(zoom)
    (x0, y0), (x1, y1) = tiles.min(0), tiles.max(0) + 1
    return x0 * side - ORIGIN, ORIGIN - y1 * side, x1 * side - ORIGIN, ORIGIN - y0 * side


def _sample(merc: dict, win: Window, chips: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """(model input, roof weights, cover) of one building: the crop the training cache holds.

    `merc` is the building in EPSG:3857 and `win` its crop window.
    """
    rgb, valid = mosaic(win, chips)
    mask = roof_mask(merc, win)
    return to_input(rgb), roof_weights(mask), roof_cover(mask, valid)


def _classify_batch(
    session: Any, batch: list[tuple], threshold: float
) -> dict[int, tuple[int, float | None]]:
    """{building number: (class number, confidence)}."""
    numbers, images, weights, covers = zip(*batch, strict=True)
    cls, tok = session.run(["cls_logits", "token_logits"], {"image": np.stack(images)})
    probs = softmax(pool_logits(cls, tok, np.stack(weights)))
    return dict(zip(numbers, classify(probs, np.array(covers), threshold), strict=True))


def _result(feature: dict, material: int, confidence: float | None) -> dict:
    properties = {
        "roof_material": material,
        "confidence": None if confidence is None else round(confidence, 4),
        "osm_id": (feature.get("properties") or {}).get("osm_id"),
    }
    return {"type": "Feature", "properties": properties, "geometry": feature["geometry"]}


def predict_session(
    session: Any, chip_folder: Path, buildings: dict, threshold: float = CONFIDENCE_THRESHOLD
) -> dict:
    """GeoJSON FeatureCollection with the `roof_material`, `confidence` and `osm_id` of each building on the
    imagery, in the order given.

    `roof_material` is the class number, the index into CLASSES: fAIr's map colours only numbers.
    `chip_folder` holds the OAM-<x>-<y>-<z>.tif chips of one zoom of SERVE_ZOOMS and `buildings` is a
    FeatureCollection of footprints in EPSG:4326. A building is UNKNOWN when its confidence is below
    `threshold`, and UNKNOWN with the confidence None when the model did not see it: under MIN_COVER of it is
    imaged, or it is over MAX_SIDE_M long. Buildings outside the box around the chips, and features that are
    not polygons, are left out, but a file with features and no polygon at all raises.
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
    area = _chips_box(chips, zoom)
    answers: dict[int, tuple[int, float | None]] = {}
    batch = []
    skipped = outside = large = low_cover = 0
    for n, feature in enumerate(features):
        geometry = feature.get("geometry")
        merc = read_footprint(geometry, n + 1)
        if merc is None:
            skipped += 1
            continue
        box, lat = bounds(merc), bbox_center_lat(geometry)
        if not _overlaps(box, area):
            outside += 1
            continue
        answers[n] = (UNKNOWN, None)
        if too_large(box, lat):
            large += 1
            continue
        sample = _sample(merc, crop_window(box, lat, zoom), chips)
        if sample[-1] < MIN_COVER:
            low_cover += 1
            continue
        batch.append((n, *sample))
        if len(batch) == BATCH:
            answers |= _classify_batch(session, batch, threshold)
            batch = []
    if features and skipped == len(features):
        raise ValueError(
            f"none of the {len(features)} features is a polygon: use a file of building outlines, not points"
        )
    if batch:
        answers |= _classify_batch(session, batch, threshold)
    unknown = sum(material == UNKNOWN for material, _ in answers.values())
    log.info(
        "%d features: %d classified, %d unknown (%d below the threshold, %d without enough imagery, "
        "%d too large for a building, over %d m); left out: %d outside the chips, %d not polygons",
        len(features),
        len(answers) - unknown,
        unknown,
        unknown - low_cover - large,
        low_cover,
        large,
        MAX_SIDE_M,
        outside,
        skipped,
    )
    # A dict keeps the place of a key that is written again, so the answers are in the order given.
    return {"type": "FeatureCollection", "features": [_result(features[n], *a) for n, a in answers.items()]}
