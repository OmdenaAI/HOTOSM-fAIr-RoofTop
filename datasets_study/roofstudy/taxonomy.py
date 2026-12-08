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
