# HOTOSM-fAIr-RoofTop

Roof-material classifier for HOT's [fAIr](https://github.com/hotosm/fAIr): one material per existing building
footprint (metal, concrete, tiles, thatch, sheeting, other). The plan is `docs/plan.md`; the model design is
`docs/superpowers/specs/2026-12-09-rooftop-model-design.md`.

- `datasets_study/`: the dataset study and the training-set build (steps 1-10).
- `src/fair_rooftop/`: the model library (crop pipeline, training, evaluation, export).
- `experiments/`: one-off base-training code and the Colab notebook (not installed).

## Model code

```bash
uv sync --extra train --extra test                    # CPU torch wheels
uv run --with geopandas --with pyyaml pytest -q       # offline tests
uv run ruff check . && uv run ruff format --check .
```
