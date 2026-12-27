"""The serving and data modules must never import torch, timm or the experiments-only libraries."""

import importlib.util
import subprocess
import sys

import pytest

HEAVY = ("torch", "timm", "yaml", "shapely", "geopandas", "pandas")
CODE = "import sys, {mod}; print(sorted(m for m in {heavy!r} if m in sys.modules))"
LIGHT_MODULES = [
    "fair_rooftop",
    "fair_rooftop.params",
    "fair_rooftop.window",
    "fair_rooftop.preprocess",
    "fair_rooftop.postprocess",
    "fair_rooftop.serve",
    "fair_rooftop.dataset",
    "fair_rooftop.augment",
    "fair_rooftop.evaluate",
    "fair_rooftop.area",
]


@pytest.mark.parametrize("mod", LIGHT_MODULES)
def test_light_modules_stay_light(mod):
    if importlib.util.find_spec(mod) is None:
        pytest.skip(f"{mod} is not written yet")
    out = subprocess.run(
        [sys.executable, "-c", CODE.format(mod=mod, heavy=HEAVY)], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_version():
    import fair_rooftop

    assert fair_rooftop.__version__ == "0.2.1"
