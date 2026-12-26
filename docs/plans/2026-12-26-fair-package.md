# RoofTop in fAIr: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Release `fair-rooftop` v0.2.0 with single-zoom fine-tuning, then a ready pull request that adds `models/dinov2_roof_material/` to `hotosm/fAIr-models`.

**Architecture:** The library does the cropping, splitting, training, scoring, export and serving. The fAIr folder only reads fAIr's inputs, calls the library and logs the results, like `models/dinov3_damage`.

**Tech Stack:** Python ≥ 3.12, torch 2.11.0, timm 1.0.32, onnxruntime, ZenML, `fair-py-ops` 0.8.3, Docker, uv, just.

**Spec:** `docs/design/2026-12-26-fair-package-design.md`

**Where:** Tasks 1 to 6 in this repo on `feat/fair-finetune`. Tasks 7 to 11 in the worktree `../fAIr-models-rooftop` on `feat/dinov2-roof-material`, made from `upstream/develop` a650b52.

## Global Constraints

- `CLAUDE.md` holds: only `model.py` and `train.py` import torch or timm; `src/` never imports yaml, shapely, geopandas, pandas, pyarrow or mlflow; `window.py` and `preprocess.py` stay the only crop code; `plan_epoch` stays a pure function; checkpoints are written to `.tmp`, then `os.replace`.
- Base training must not change: with both zooms and no new option set, plans, cached pixels and scores stay the same.
- Defaults for epochs, batch size, learning rate, `val_ratio` and the threshold live in `stac-item.json` only; the library takes them as required arguments in its fine-tune functions.
- Classes, index = label: metal, concrete, tiles, thatch, sheeting, other.
- Weights: `https://huggingface.co/OmarHelmy/fair-rooftop/resolve/16875ceb75efa602268a36ce002ed353285511f7/best.pt` and `/best.onnx`.
- No `Co-Authored-By` or "Generated with Claude Code" lines in commits or pull requests.
- fAIr-models is public: no personal paths, hostnames or tokens. Conventional Commits. One model folder per pull request.

## Review Focus

1. A small area whose labelled roofs sit in one 150 m block: a clear error that says to label a larger area, not a crash. (Task 3)
2. A dataset holding one class only, such as all metal: trains and scores without NaN. (Task 4)
3. An area where no epoch beats the base model: the base weights come back unchanged. (Task 4)
4. OSM returns no buildings, or footprints without `osm_id`: an empty or complete FeatureCollection, not an error. (Task 7)
5. Docker's default 64 MB shared memory: fine-tuning must not need DataLoader workers. (Task 4)

---

### Task 1: Serving output, zoom 18 and serving time

**Files:** Modify `src/fair_rooftop/params.py`, `src/fair_rooftop/serve.py`, `experiments/serve_check.py`; Test `tests/test_serve.py`

**Interfaces:** Produces `SERVE_ZOOMS = (18, 19, 20)` in `params`; `predict_session(...)` features have `roof_material: int`.

- [x] **Step 1: Time the real test first.** Done 2026-12-26: about 276 s for CI's 2,809 Banepa buildings (99 ms model, 4 ms crop, 2 threads). Under 300 s, so no speed work now; Task 7 times the container.
- [ ] **Step 2: Failing tests:** `test_roof_material_is_the_class_number` (`type(p["roof_material"]) is int` and `CLASSES[p["roof_material"]]` is the toy roof's class); `test_zoom_18_warns` (`caplog` holds "zoom 18"; every toy building answered); `test_zoom_17_is_refused` (`ValueError`, message names 17 and `(18, 19, 20)`).
- [ ] **Step 3:** Run `uv run --with geopandas --with pyyaml pytest -q tests/test_serve.py`. Expected: the three fail.
- [ ] **Step 4:** Implement; `serve_check.py` compares numbers.
- [ ] **Step 5:** Same command passes. Commit `feat: serve class numbers and accept zoom 18`.

### Task 2: Caches with one zoom

**Files:** Modify `src/fair_rooftop/dataset.py`, `experiments/extract_crops.py`; Test `tests/test_dataset_cache.py`, `tests/test_dataset_sampler.py`

**Interfaces:** Produces
- `CacheWriter(root: Path, zooms: tuple[int, ...] = ZOOMS)`
- `RoofCache.zooms: tuple[int, ...]`, read from the index
- `roof_items(geom: dict, chips: Mapping, zooms: tuple[int, ...] = ZOOMS) -> tuple[list[CacheItem], float]`, moved here from `extract_crops.py`, which imports it
- `plan_mixed(..., zooms: tuple[int, ...] = ZOOMS)`

- [ ] **Step 1: Failing tests:** `test_one_zoom_cache_round_trips` (write z19 only; `cache.zooms == (19,)`; crop equals the same roof's z19 crop in a two-zoom cache, bit for bit); `test_plan_mixed_one_zoom` (all rows have zoom 19); `test_two_zoom_plan_unchanged` (`plan_mixed` equals an array saved from today's code).
- [ ] **Step 2:** Run both files, see them fail. **Step 3:** Implement. **Step 4:** Whole suite passes. **Step 5:** Commit `feat: crop caches with any zooms`.

### Task 3: An area from fAIr's chips and labels

**Files:** Create `src/fair_rooftop/area.py` (torch-free); Modify `experiments/small_area.py`, `tests/test_imports.py`; Test `tests/test_area.py`

**Interfaces:** Produces
- `split_blocks(blocks: np.ndarray, labels: np.ndarray, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]`, `small_area.split_patch` moved here; the experiment imports it
- `split_chips(chip_folder: Path, features: list[dict], val_ratio: float, seed: int) -> dict[str, list[str]]` with keys `train` and `val`, chip file names
- `build_area_cache(chip_folder: Path, features: list[dict], chip_names: list[str], avoid: list[str], out: Path) -> RoofCache`

A feature is GeoJSON with `properties.label` 0 to 5. A roof belongs to the chip holding its bbox centre; a block is that chip's z18 tile. Blocks without labelled roofs are left out. `avoid` holds the validation chips: a roof whose crop reaches one is dropped.

- [ ] **Step 1: Failing tests:** `test_split_keeps_blocks_whole`; `test_split_is_repeatable`; `test_no_train_crop_reads_a_val_chip`; `test_one_block_raises` (`ValueError` matching "label a larger area"); `test_no_labelled_roof_raises`; `test_label_out_of_range_raises` (label 6); `test_empty_after_cover_filter_raises` (chips missing; message names the split).
- [ ] **Step 2:** See them fail. **Step 3:** Implement. **Step 4:** Whole suite passes. **Step 5:** Commit `feat: split and crop one area from fAIr's chips`.

### Task 4: Fine-tune, score and export

**Files:** Modify `src/fair_rooftop/train.py`, `src/fair_rooftop/model.py`, `experiments/configs/small-area.yaml`; Test `tests/test_train.py`, `tests/test_export.py`

**Interfaces:** Produces
- `TrainConfig.keep_init: bool = False`: scores the starting weights as epoch -1 and keeps them as `best.pt`
- `TrainResult.train_losses`, `TrainResult.val_losses: list[float]`; `metrics.csv` gains `val_loss`
- `finetune(train_cache, val_cache, init_from: Path, out_dir: Path, *, epochs: int, batch_size: int, learning_rate: float, seed: int, device: str | None = None) -> TrainResult`
- `score_checkpoint(checkpoint: Path, cache: RoofCache, device: str | None = None) -> dict[str, float]` with `accuracy`, `macro_f1` and `<class>_f1` for the classes in the cache
- `export_checkpoint(checkpoint: Path, path: Path) -> None`

`finetune` fixes the rest from `small-area.yaml`: samples_per_epoch 1000, backbone rate = `learning_rate` / 30, layer_decay 0.75, weight_decay 0.05, warmup 1, label_smoothing 0.1, drop_path 0.1, patience 3; plus `keep_init=True`, `workers=0`. Validation loss uses the training loss. `train` scores the zooms the cache has.

- [ ] **Step 1: Failing tests:** `test_base_kept_when_nothing_beats_it` (learning rate 0: `best_epoch == -1`, state dict equal to `init_from`); `test_losses_have_one_value_per_epoch`; `test_one_zoom_cache_trains`; `test_one_class_area_trains` (all metal; losses and scores finite); `test_finetune_uses_no_workers` (patched `DataLoader` sees `num_workers == 0`); `test_score_lists_only_present_classes`; `test_export_checkpoint_matches_torch` (difference < 1e-4); `test_base_training_unchanged` (two-zoom toy run gives today's best score).
- [ ] **Step 2:** See them fail. **Step 3:** Implement. **Step 4:** Whole suite, `pytest -m integration` and ruff pass. **Step 5:** Commit `feat: fine-tune one area from a base checkpoint`.

### Task 5: Six HOT areas at one zoom, and the T4 run

**Files:** Create `experiments/fair_area.py`, `docs/results/<date>-one-zoom.md`

**Interfaces:** Consumes Tasks 3 and 4. Produces the fine-tune example's patch name and the checked setting ranges.

- [ ] **Step 1:** Write the runner: the patches of `patches.json`, z19 chips from the two public HOT tile URLs, labels from `roofs_final.parquet`, then `split_chips` → `finetune` with the design's defaults → `score_checkpoint` on hot/test roofs of the same town, base and tuned.
- [ ] **Step 2:** Run all six on this machine's GTX 1650. If batch 64 does not fit in 4 GB, run them on Colab. Expected: accuracy above the base model in every area.
- [ ] **Step 3:** If an area is worse, or the split leaves under 40 validation roofs, stop and report before changing the recipe.
- [ ] **Step 4:** Colab T4 cell for the user: one area at epochs 50, batch 128, learning rate 1e-3, `val_ratio` 0.5; prints peak memory and minutes. Lower a maximum that fails and rerun.
- [ ] **Step 5:** Pick the example: largest gain on its own validation roofs and on hot/test, labels checked by eye. Write the results with [V] tags. Commit.

### Task 6: Release v0.2.0

**Files:** Modify `pyproject.toml` (0.2.0), `src/fair_rooftop/__init__.py`, `README.md`, `README.md` branch table, `docs/plan.md` (class number, zoom 18, the six settings), `docs/results/2026-12-24-small-area.md` (link)

- [ ] **Step 1:** All checks of `.github/workflows` pass locally. **Step 2:** Push, open the pull request into `dev`, CI green.
- [ ] **Step 3:** The user reviews and merges. **Step 4:** Tag the merge commit `v0.2.0` and publish the GitHub release. **Step 5:** `uv pip install "fair-rooftop @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-RoofTop@v0.2.0"` works in a clean environment, without torch.

### Task 7: `predict.py` and the serving image

**Files:** Create `models/dinov2_roof_material/{__init__.py,predict.py,Dockerfile,Dockerfile.dockerignore,tests/__init__.py,tests/conftest.py,tests/test_serve.py}`

**Interfaces:** Produces `buildings_geojson_uri(params) -> str | None`; `predict(session, input_images, params, buildings_path: Path | None = None) -> dict`; `preprocess(image_path)`; `postprocess(raw_output)`.

- [ ] **Step 1: Failing tests:** `test_predict_uses_given_footprints`; `test_predict_falls_back_to_osm` (patched `fair.osm.fetch_osm` gets `{"building": ["*"]}` and the chips' area); `test_no_buildings_returns_empty_collection`; `test_footprint_without_osm_id`; `test_only_https_footprints`.
- [ ] **Step 2:** Implement on `chips_area`, `fetch_osm`, `resolve_directory` and `predict_session`. No default, zoom or threshold check here.
- [ ] **Step 3:** Dockerfile from `dinov3_damage`, five stages, library pinned by one `ARG` to the tag; `inference` without torch.
- [ ] **Step 4:** Build `inference`, run it with 2 CPUs and 3 GiB, and time Banepa at z18 and Nacala at z19. Expected: under 600 s and under 120 s. Commit.

### Task 8: `pipeline.py`

**Files:** Create `models/dinov2_roof_material/{pipeline.py,tests/test_steps.py}`

**Interfaces:** The steps of `dinov3_damage/pipeline.py`, same names and order.

- [ ] **Step 1: Tests:** `test_split_dataset`, `test_train_model`, `test_evaluate_model`, `test_export_onnx`, plus `test_every_training_setting_reaches_the_library` (patched `finetune` receives each `training.` key of the item except `val_ratio`, which `split_chips` receives).
- [ ] **Step 2:** Implement. `split_info` has both chip lists and `strategy: spatial`; `evaluate_model` scores base and tuned on the same cache; `run_inference` fetches the footprints once.
- [ ] **Step 3:** Tests pass in the `test` image. Commit.

### Task 9: Item, sample, splits, example and README

**Files:** Create `models/dinov2_roof_material/{stac-item.json,README.md,splits.geojson,finetune-example.json,finetune-example.geojson,sample/}`

- [ ] **Step 1:** Item with the design's settings, scores, preview, classes, colours and `fair:osm_tags` (from `datasets_study/roofstudy/class_map.csv`).
- [ ] **Step 2:** `fair dataset build --from-preview` makes the sample; `splits.geojson` from the base z17 blocks of `roofs_final.parquet`; the example from Task 5.
- [ ] **Step 3:** README with HOT's eight sections: held-out scores, the Nacala caveat, weak spots (concrete read as metal, asbestos, forgetting thatch after a large fine-tune) and licences.
- [ ] **Step 4:** `just validate` passes. Compare each output, default and description with the code by hand. Commit.

### Task 10: Every check, and the map

- [ ] **Step 1:** In parallel: `just lint`, `just test`, `just validate`, the model tests in the `test` image.
- [ ] **Step 2:** `just build`, `just example`, `just test-serve` for `dinov2_roof_material`. Copy the measured parameters and FLOPs into the item. If another project's container holds a port, ask the user.
- [ ] **Step 3:** `just down`, `just try dinov2_roof_material`. Expected: the fine-tuned model beats the base model in View details.
- [ ] **Step 4:** In try-now, both models in Nacala and in the example area: colours, legend, cut shapes, tiny fragments, empty ground. Save screenshots.
- [ ] **Step 5:** Run `.agents/skills/review-model` on the diff. Fix what it finds and rerun the affected checks.

### Task 11: The pull request

- [ ] **Step 1:** Fill in the whole template: labels link, imagery URL, zoom, score table, screenshots. Tick only what ran.
- [ ] **Step 2:** `git diff --stat upstream/develop` shows only `models/dinov2_roof_material/`.
- [ ] **Step 3:** Show the user the text and the screenshots. Open the pull request only after they say so.
