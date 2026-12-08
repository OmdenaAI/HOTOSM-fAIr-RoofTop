import csv
from importlib import resources

import pytest

from roofstudy.taxonomy import FINAL_CLASSES, final_class


def table():
    with resources.files("roofstudy").joinpath("class_map.csv").open() as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("row", table(), ids=lambda r: r["raw_value"])
def test_every_table_value_maps_as_written(row):
    want = None if row["final_class"] == "ignore" else row["final_class"]
    assert final_class(row["raw_value"]) == want


@pytest.mark.parametrize("raw,want", [
    ("Metal_Sheet ", "metal"),           # case and spaces
    ("Plastic", "sheeting"),             # Kakuma capitalised value
    ("no_roof", "other"),                # Nacala mater_id 5
    ("metal sheet", "metal"),            # Kakuma spelling
    ("asbestos", "other"),               # merged into other
    ("wood", "other"),
    ("metal;corrugated_iron", "metal"),  # every part maps to the same class
    ("metal;thatch", None),              # mixed classes
    ("metal;unknown_thing", None),       # one part unknown
    ("mud", None),                       # unknown value: ignored, never guessed
    ("", None), (None, None), ("null", None),
])
def test_rules(raw, want):
    assert final_class(raw) == want


def test_only_final_classes_come_out():
    assert {final_class(r["raw_value"]) for r in table()} - {None} <= set(FINAL_CLASSES)
