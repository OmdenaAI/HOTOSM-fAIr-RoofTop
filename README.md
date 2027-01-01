# HOTOSM-fAIr-RoofTop

Roof-material classifier for HOT's [fAIr](https://github.com/hotosm/fAIr): one material per existing building
footprint (metal, concrete, tiles, thatch, sheeting, other). The plan is `docs/plan.md`; the model design is
`docs/design/2026-12-09-rooftop-model-design.md`.

- `datasets_study/`: the dataset study and the training-set build (steps 1-10), with its Colab notebook in
  `datasets_study/notebooks/`.
- `src/fair_rooftop/`: the model library (crop pipeline, training, evaluation, export, serving).
- `experiments/`: one-off base-training code and the Colab notebook (not installed).
- `docs/`: `plan.md` (the plan agreed with HOT), `design/` (design docs), `plans/` (implementation plans).

## Using the library

New in v0.3.0 (not released yet):

- **Breaking:** `serve.predict_session` returns every building on the imagery. One without an answer has the
  `roof_material` `params.UNKNOWN` (-1) instead of being left out. Its `confidence` is the model's when that is below
  the threshold, and null when the model did not see it: under 90 % imaged, or longer than 500 m.
- `train.finetune` keeps the base model unless an epoch has a higher macro F1 and at least as many validation roofs
  right.
- Training stops after `patience` epochs in a row with neither a new best score nor a new lowest validation loss. The
  warm-up does not count. Before, only the score counted.
- `area.labelled_chips` names the chips to split when another tool makes the split, such as fAIr's `spatial_split`.
  `train.chip_counts` and `evaluate.scores_from_counts` score a model chip by chip.
- `train.fit_threshold` fits the confidence threshold of a fine-tuned model to its area. It keeps 0.5 unless another
  threshold is clearly better on the validation roofs.

New in v0.2.1: prediction and fine-tuning check a footprint file better. Answers for normal buildings are the same.

- Polygons longer than 500 m, such as the outline of an area, are left out. One of them could fill the memory.
- A polygon that cannot be read raises an error with its number in the file.
- Prediction refuses a file without any polygon, such as a file of points.

New in v0.2.0:

- `serve.predict_session` returns the class as a number instead of a name (the index into `params.CLASSES`) and
  also accepts zoom 18 chips, with a warning.
- One area can be fine-tuned from its own zoom 19 or 20 chips and labelled footprints: `area.py` splits it and cuts
  the crops, `train.finetune` trains from a base checkpoint. The design is
  `docs/design/2026-12-26-fair-package-design.md`.

```bash
# prediction only, without torch; install onnxruntime as well to run the model
pip install "fair-rooftop @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-RoofTop@v0.2.1"
# with training; `uv pip install` takes the CPU torch unless you add --no-sources
pip install "fair-rooftop[train] @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-RoofTop@v0.2.1"
```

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
| `feat/results-notes` | base-v2 results: base val scores and the int8 check | Finished, merged into `dev` |
| `feat/fair-finetune` | Library v0.2.0: class numbers, zoom 18, fine-tuning one area at one zoom | Finished, merged into `dev` |
| `feat/footprint-checks` | Library v0.2.1: too large, broken and missing polygons in a footprint file | Finished, merged into `dev` |
| `feat/v0.3.0-review` | HOT's review of the fAIr package: unknown buildings, training rules, scores per chip, threshold fitting | Finished, merged into `dev` |
| `feat/nairobi-example` | The fine-tune example of the fAIr package: all labelled Nairobi, and the script for its seven runs | In progress |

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
