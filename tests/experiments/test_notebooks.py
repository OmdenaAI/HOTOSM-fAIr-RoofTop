import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).parents[2] / "experiments" / "notebooks"


def code_cells(name="colab_train.ipynb"):
    nb = json.loads((NOTEBOOKS / name).read_text())
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def python_only(source):
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%")))


@pytest.mark.parametrize("name", sorted(p.name for p in NOTEBOOKS.glob("*.ipynb")))
def test_notebook_cells_compile(name):
    cells = code_cells(name)
    assert cells
    for k, cell in enumerate(cells):
        compile(python_only("".join(cell["source"])), f"cell {k}", "exec")
        assert not cell.get("outputs"), "commit the notebook without outputs"


def test_parameters_cell_defines_run_settings():
    first = ast.parse("".join(code_cells()[0]["source"]))
    names = {t.id for node in first.body if isinstance(node, ast.Assign) for t in node.targets}
    assert {"RUN_ID", "CONFIG", "REPO_SHA", "WORKERS", "TS", "BASE_RUN"} <= names


def test_staging_copies_to_a_temporary_folder_first():
    staging = next("".join(c["source"]) for c in code_cells() if "copytree" in "".join(c["source"]))
    assert ".partial" in staging and ".rename(" in staging


def test_eval_cell_scores_best_checkpoint_on_val():
    sources = ["".join(c["source"]) for c in code_cells()]
    assert any("experiments.run eval $RUN_ID --group base --split val" in s for s in sources)
    assert any("best-base-val.json" in s for s in sources)


def test_test_sets_are_staged_cached_scored_and_tabulated():
    sources = ["".join(c["source"]) for c in code_cells()]
    joined = "\n".join(sources)
    assert any("TEST_GROUPS" in s and "copytree" in s for s in sources)
    assert "--splits test" in joined
    for group in ("base", "hot", "test_dar", "test_acc", "test_ptn"):
        assert f'"{group}"' in joined
    assert "experiments.run eval $RUN_ID --group $group --split test" in joined
    assert "--far-from base/train,base/val,base/test" in joined
    assert "experiments.run table $RUN_ID" in joined
    assert "summary.md" in joined


def test_finetune_runs_are_compared_with_the_base_run():
    first = ast.parse("".join(code_cells()[0]["source"]))
    names = {t.id for node in first.body if isinstance(node, ast.Assign) for t in node.targets}
    assert "BASE_RUN" in names
    joined = "\n".join("".join(c["source"]) for c in code_cells())
    # the base run is rescored with the current code when its CSVs predate the far column
    assert "experiments.run eval $BASE_RUN" in joined
    assert "experiments.run compare $BASE_RUN $RUN_ID" in joined
    assert "{BASE_RUN}-vs-{RUN_ID}.md" in joined


def test_the_t4_cell_runs_the_highest_settings_of_the_design():
    (cell,) = code_cells("colab_fair_area.ipynb")
    source = "".join(cell["source"])
    assert source.startswith('REPO_SHA = ""') and "assert REPO_SHA" in source
    for setting in ("--epochs 50", "--batch-size 128", "--learning-rate 1e-3", "--val-ratio 0.5"):
        assert setting in source


def test_the_t4_cell_saves_every_run_on_drive_and_ends_with_the_report():
    (cell,) = code_cells("colab_fair_area.ipynb")
    lines = [line.rstrip() for line in cell["source"]]
    assert lines[-1] == "!python -m $RUN --report 19"  # the highest settings, and six areas with three seeds
    (out,) = (line for line in lines if line.startswith("OUT = "))
    assert "--copy-to {DRIVE}/fair_area/{REPO_SHA[:7]}" in out  # results of another commit are not reused


def test_the_nairobi_cell_pins_what_it_downloads():
    (cell,) = code_cells("colab_nairobi_runs.ipynb")
    source = "".join(cell["source"])
    names = ("REPO_SHA", "HOT_SHA", "WEIGHTS_SHA")
    pins = {name: source.split(f'{name} = "', 1)[1].split('"', 1)[0] for name in names}
    assert all(len(pin) == 40 and set(pin) <= set("0123456789abcdef") for pin in pins.values())
    assert "fair-py-ops==0.11.0" in source  # the split of the fAIr package
