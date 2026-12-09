"""Merge raw roof tag values from every source into one set of study classes.

The study keeps every class that has enough roofs, including small ones such as
wood, so that the separability analysis can decide what to merge or group into
"other". Unknown raw values become "other" and keep their raw value in `class_raw`.
"""

SYNONYMS = {
    "metal": "metal", "metal_sheet": "metal", "metal_sheets": "metal", "metal sheet": "metal",
    "cgi": "metal", "iron": "metal", "iron_sheet": "metal", "iron_sheets": "metal",
    "corrugated": "metal", "corrugated_iron": "metal", "tin": "metal", "aluminium": "metal",
    "zinc": "metal", "metal_panel": "metal", "metal_panels": "metal", "copper": "metal",
    "concrete": "concrete", "cement": "concrete",
    "roof_tiles": "tiles", "tiles": "tiles", "tile": "tiles", "clay_tiles": "tiles",
    "ceramic": "tiles", "clay": "tiles",
    "thatch": "thatch", "grass": "thatch", "palm_leaves": "thatch", "reed": "thatch", "straw": "thatch",
    "plastic": "sheeting", "tarpaulin": "sheeting", "nylon_paper": "sheeting", "canvas": "sheeting",
    "fabric": "sheeting",
    "asbestos": "asbestos", "eternit": "asbestos", "fibre_cement": "asbestos",
    "wood": "wood",
    "no roof": "no_roof", "no_roof": "no_roof",
}

# Display order and colours (same palette as the class-distribution artifact).
CLASS_ORDER = ["metal", "concrete", "tiles", "thatch", "sheeting", "asbestos", "wood", "no_roof", "other"]
CLASS_COLOURS = {
    "metal": "#257de0", "concrete": "#f47230", "thatch": "#00b894", "tiles": "#f2a600",
    "sheeting": "#ee7fac", "asbestos": "#008a17", "wood": "#8c6d46", "no_roof": "#7a7a7a",
    "other": "#b5b5b5",
}


def normalise(raw):
    """Return the study class for a raw tag value, or None when the roof has no usable label."""
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if value in ("", "none", "null", "nan", "yes"):
        return None
    return SYNONYMS.get(value, "other")


# ---------------------------------------------------------------- final classes (training set)
# Decided with HOT on 2026-12-08: six classes. The raw-value table is class_map.csv (a copy of
# data/class_mapping.csv); values not in it are ignored rather than guessed.
FINAL_CLASSES = ["metal", "concrete", "tiles", "thatch", "sheeting", "other"]
IGNORE = "ignore"


def _load_final_map():
    import csv
    from importlib import resources

    with resources.files(__package__).joinpath("class_map.csv").open() as f:
        table = {row["raw_value"].strip().lower(): row["final_class"] for row in csv.DictReader(f)}
    bad = set(table.values()) - set(FINAL_CLASSES) - {IGNORE}
    if bad:
        raise ValueError(f"class_map.csv has unknown classes: {sorted(bad)}")
    return table


FINAL_MAP = _load_final_map()


def final_class(raw):
    """Final class for a raw roof tag, or None when the roof is left out of the training set.

    Rules (data/class_mapping.md): values are lower-cased and trimmed; a value in the table maps as
    the table says ("ignore" -> None); a multi-value tag ("a;b") maps only if every part maps to the
    same class; anything else is unknown and left out.
    """
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if value in FINAL_MAP:
        cls = FINAL_MAP[value]
        return None if cls == IGNORE else cls
    if ";" in value:
        parts = {final_class(p) for p in value.split(";") if p.strip()}
        if len(parts) == 1 and None not in parts:
            return parts.pop()
    return None
