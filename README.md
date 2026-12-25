# HOTOSM-fAIr-RoofTop

Roof-material classifier for HOT's [fAIr](https://github.com/hotosm/fAIr): one material per existing building
footprint (metal, concrete, tiles, thatch, sheeting, other). The plan is `docs/plan.md`; the model design is
`docs/design/2026-12-09-rooftop-model-design.md`.

- `datasets_study/`: the dataset study and the training-set build (steps 1-10), with its Colab notebook in
  `datasets_study/notebooks/`.
- `src/fair_rooftop/`: the model library (crop pipeline, training, evaluation, export, serving).
- `experiments/`: one-off base-training code and the Colab notebook (not installed).
- `docs/`: `plan.md` (the plan agreed with HOT), `design/` (design docs), `plans/` (implementation plans).

## Model code

```bash
uv sync --extra train --extra test                    # CPU torch wheels
uv run --with geopandas --with pyyaml pytest -q       # offline tests
uv run ruff check . && uv run ruff format --check .
```

## Dataset study

```bash
cd datasets_study && uv run --with pytest pytest -q tests
```

## Branches

`dev` is the working branch: every new piece of work starts from `dev` and comes back to it through a pull
request. Merged branches are kept, not deleted, as a record.

| Branch | Role | Status |
|---|---|---|
| `main` | Initial commit; future releases | Kept as is for now |
| `dev` | Working branch: all finished work lands here | Active |
| `datasets-study` | Dataset study (steps 1-8) | Finished, merged into `dev` |
| `training-set` | Training-set build (steps 9-10) | Finished, merged into `dev` |
| `model` | Model v1: DINOv2 ViT-S/14, base run, evaluation, fine-tuning | Finished, merged into `dev` |
| `bug-fixes` | BUG-23 to BUG-28 (step-9 export and training checks) | Finished, merged into `dev` |
| `datasets_study_vol2` | Kakuma thatch/sheeting label review (step 8) and step-9 drop of review rejects | Finished, merged into `dev` |
| `feat/serving` | Prediction code for fAIr, confidence threshold, `base-v2` locked | Finished, merged into `dev` |
| `exp/small-area` | Fine-tune test on small areas; serving checked with the real weights | Finished, merged into `dev` |
| `feat/license` | MIT licence for the code | Finished, merged into `dev` |
| `feat/results-notes` | base-v2 results: base val scores and the int8 check | Open pull request |

New branches start from `dev` and are named by kind:

- `fix/BUG-<n>-<short-name>` for a bug from the tracker, e.g. `fix/BUG-29-empty-tiles`;
- `feat/<short-name>` for new work, e.g. `feat/model_v2`;
- `exp/<short-name>` for an experiment that may never be merged.

Every pull request into `dev` runs the checks in `.github/workflows/checks.yml` (model tests, dataset-study
tests, ruff).

## Licences

- **Code:** MIT, see [`LICENSE`](LICENSE).
- **`base-v2` weights:** CC-BY-SA-4.0, on [Hugging Face](https://huggingface.co/OmarHelmy/fair-rooftop).
- **`sample/` data:** labels ODbL-1.0 (OpenStreetMap), imagery CC-BY-4.0 (OpenAerialMap).
