"""One mapper's area, from fAIr's chips and labelled footprints to a train and a validation crop cache.

Torch-free. The split is by ground, not by roof: whole blocks go to one side, so that the validation score is
not measured on the photo the model was trained on.
"""

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from fair_rooftop.dataset import CacheWriter, RoofCache, roof_items
from fair_rooftop.evaluate import merc_block
from fair_rooftop.params import CLASSES, MAX_SIDE_M, MIN_COVER, ZOOMS
from fair_rooftop.window import (
    bbox_center_lat,
    bounds,
    chip_index,
    chip_tile,
    chips_zoom,
    read_footprint,
    too_large,
    window_tiles,
)

BLOCK_ZOOM = 18  # a block is one tile of this zoom, about 150 m wide
SPLIT_DRAWS = 200

log = logging.getLogger(__name__)

Tile = tuple[int, int, int]  # (z, x, y), as in `chip_index`


class LabelledRoof(NamedTuple):
    feature: dict
    label: int
    chip: Tile  # the chip that holds the centre of the roof's bounding box


def _labelled_roofs(features: list[dict], zoom: int) -> list[LabelledRoof]:
    """The features that are footprints of buildings, in order; raises on a label that is not a class number.

    A polygon too large for a building needs no label: it can be the outline of the area.
    """
    roofs = []
    large = 0
    for n, feature in enumerate(features, start=1):
        geometry = feature.get("geometry")
        merc = read_footprint(geometry, n)
        if merc is None:
            continue
        box = bounds(merc)
        if too_large(box, bbox_center_lat(geometry)):
            large += 1
            continue
        label = (feature.get("properties") or {}).get("label")
        if label not in range(len(CLASSES)):
            known = ", ".join(f"{k} ({name})" for k, name in enumerate(CLASSES))
            raise ValueError(f"building {n} has label {label!r}; use one of {known}")
        z, x, y = merc_block(box, zoom).split("/")
        roofs.append(LabelledRoof(feature, int(label), (int(z), int(x), int(y))))
    if large:
        log.info("polygons left out as too large for a building (over %d m): %d", MAX_SIDE_M, large)
    return roofs


def _block(chip: Tile) -> str:
    z, x, y = chip
    shift = z - BLOCK_ZOOM
    return f"{BLOCK_ZOOM}/{x >> shift}/{y >> shift}"


def _tiles(chip_names: Iterable[str], zoom: int) -> set[Tile]:
    """The tiles of chips of one folder, whose chips are at `zoom`. A validation chip that was skipped, or
    that never matches because of its zoom, would let training see it, so either name raises."""
    tiles = {name: chip_tile(name) for name in chip_names}
    unknown = [name for name, tile in tiles.items() if tile is None]
    if unknown:
        raise ValueError(f"expected chip names like OAM-<x>-<y>-<z>.tif, got {unknown[0]}")
    for name, (z, _, _) in tiles.items():
        if z != zoom:
            raise ValueError(
                f"{name} is a zoom {z} chip, but the chips of this area are at zoom {zoom}: "
                "use chip names of this area's folder"
            )
    return set(tiles.values())


def _roofs_on_chips(chip_folder: Path, features: list[dict]) -> tuple[dict[Tile, Path], list[LabelledRoof]]:
    """(the chips, the labelled roofs with their centre on one); raises if there is no such roof."""
    chips = chip_index(chip_folder)
    zoom = chips_zoom(chips, chip_folder, ZOOMS)
    roofs = [r for r in _labelled_roofs(features, zoom) if r.chip in chips]
    if not roofs:
        raise ValueError(f"no labelled roof lies on the chips in {chip_folder}: label roofs inside this area")
    return chips, roofs


def labelled_chips(chip_folder: Path, features: list[dict]) -> list[str]:
    """The names of the chips that hold the centre of a labelled roof: the chips worth splitting.

    `features` are as in `split_chips`. Give `build_area_cache` the chips of each side of a split: a roof
    belongs to the one chip that holds its centre, so to one side.
    """
    chips, roofs = _roofs_on_chips(chip_folder, features)
    return sorted({chips[r.chip].name for r in roofs})


def split_blocks(
    blocks: np.ndarray, labels: np.ndarray, share: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """(train, val) indices: whole blocks go to val. Of `SPLIT_DRAWS` random draws of blocks, the one whose
    val is closest to `share` of every class wins. Each side gets at least one block."""
    names, inverse = np.unique(blocks, return_inverse=True)
    if len(names) < 2:
        raise ValueError(
            "all labelled roofs are in one block of about 150 m, so none can be held out for validation: "
            "label a larger area"
        )
    counts = np.zeros((len(names), len(CLASSES)))
    np.add.at(counts, (inverse, labels), 1)
    want = share * counts.sum(0)
    rng = np.random.default_rng(seed)
    best, best_gap = None, np.inf
    for _ in range(SPLIT_DRAWS):
        order = rng.permutation(len(names))
        k = int(np.searchsorted(np.cumsum(counts[order].sum(1)), want.sum())) + 1
        chosen = order[: min(k, len(names) - 1)]
        gap = np.abs(counts[chosen].sum(0) - want).sum()
        if gap < best_gap:
            best, best_gap = chosen, gap
    in_val = np.isin(inverse, best)
    return np.flatnonzero(~in_val), np.flatnonzero(in_val)


def split_chips(chip_folder: Path, features: list[dict], val_ratio: float, seed: int) -> dict[str, list[str]]:
    """The chip names of the `train` and `val` sides of an area, about `val_ratio` of its roofs in val.

    `features` are GeoJSON footprints in EPSG:4326 with the class number in `properties.label`. A roof belongs
    to the chip that holds its centre. The sides share no block, and blocks without a labelled roof are on
    neither.
    """
    chips, roofs = _roofs_on_chips(chip_folder, features)
    blocks = np.array([_block(r.chip) for r in roofs])
    train, val = split_blocks(blocks, np.array([r.label for r in roofs]), val_ratio, seed)
    split = {}
    for side, part in (("train", train), ("val", val)):
        held = set(blocks[part])
        split[side] = sorted(path.name for tile, path in chips.items() if _block(tile) in held)
        log.info("%s: %d roofs in %d blocks, %d chips", side, len(part), len(held), len(split[side]))
    return split


def build_area_cache(
    chip_folder: Path, features: list[dict], chip_names: list[str], avoid: list[str], out: Path
) -> RoofCache:
    """Write the crops of the roofs that belong to `chip_names` to a new cache in `out`.

    Crops are read from the whole folder. `avoid` holds the chips of the sides that must not see this one: the
    validation and test chips for the training side, the test chips for validation. A roof is left out if its
    context window, all of which augmentation can read, reaches one of them. A roof is also left out when
    under MIN_COVER of it is imaged. If no roof is left this raises, and `out` then holds an empty cache.
    """
    chips = chip_index(chip_folder)
    zoom = chips_zoom(chips, chip_folder, ZOOMS)
    own, avoided = _tiles(chip_names, zoom), _tiles(avoid, zoom)
    roofs = [r for r in _labelled_roofs(features, zoom) if r.chip in own]
    writer = CacheWriter(out, zooms=(zoom,))
    low_cover = too_close = 0
    for roof in roofs:
        items, cover = roof_items(roof.feature["geometry"], chips, (zoom,))
        if any((zoom, x, y) in avoided for x, y in window_tiles(items[0].ctx)):
            too_close += 1
        elif cover < MIN_COVER:
            low_cover += 1
        else:
            writer.add(roof.feature["properties"], roof.label, items)
    writer.close()
    cache = RoofCache.open(out)
    counts = (
        f"of {len(roofs)} labelled roofs, {low_cover} left out for too little imagery and {too_close} "
        "for being too close to the chips to avoid"
    )
    if not cache.n_roofs:
        raise ValueError(
            f"no roof is left for {cache.root.name}: {counts}. Label more roofs or a larger area"
        )
    log.info("%s: %d roofs; %s", cache.root.name, cache.n_roofs, counts)
    return cache
