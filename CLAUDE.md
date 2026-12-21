# CLAUDE.md

Rules for agents working on the RoofTop model code (`src/fair_rooftop`, `experiments`, `tests`).

- The serving path (`fair_rooftop.{params,window,preprocess,postprocess}`) imports numpy, Pillow, rasterio,
  pyproj and the stdlib only. `fair_rooftop.{dataset,augment,evaluate}` are torch-free too.
  `tests/test_imports.py` enforces it. Only `model.py` and `train.py` import torch or timm.
- `window.py` + `preprocess.py` are the only crop implementation; training (via the crop cache) and serving
  both call them. With augmentation off, a cached sample equals the direct-from-chips sample bit for bit.
- Anything a mapper's fine-tune or serving needs lives in `src/fair_rooftop/`; one-off base-training code lives
  in `experiments/` (not installed).
- `src/` never imports yaml, shapely, geopandas, pandas, pyarrow or mlflow; those are experiments-only.
- torch, torchvision and timm are pinned with `==`; rerun `pytest -m integration` on any bump.
- `plan_epoch` stays a pure function of (labels, n, seed, epoch); never store RNG state for resume.
- Never delete or overwrite a checkpoint before the new file is fully on disk (`.tmp`, then `os.replace`).
- Tag claims in docs as [V] verified, [P] proposed, [?] unknown.
- `datasets_study/` is the finished dataset study and the step-9 training-set build: change it only when the
  user approves it for a given task. Any change to the step-9 plan or export means step 9 must be re-run and
  the crop caches rebuilt; say so in the commit and pull request.
- Branches: start new work from `dev` on a `fix/BUG-<n>-...`, `feat/...` or `exp/...` branch and open a pull
  request into `dev`. Never commit to `main` or `dev` directly, never force-push them, and never delete a
  branch. The branch table is in `README.md`.

Commands: `uv sync --extra train --extra test`, `uv run --with geopandas --with pyyaml pytest -q`,
`uv run ruff check . && uv run ruff format --check .`.
