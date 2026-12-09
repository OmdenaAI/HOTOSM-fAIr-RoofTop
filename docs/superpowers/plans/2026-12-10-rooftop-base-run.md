# RoofTop base run: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the code needed to start RoofTop's base training run on Colab. The model is DINOv2 ViT-S/14 reg4 with a mask-pooled linear head. The work covers the crop pipeline, the crop cache, the sampler and augmentation, the model, the training loop, the run entry point and the notebook.

**Architecture:** The package is `src/fair_rooftop/`, laid out as in HOTOSM-fAIr-Trees.
- **Torch-free:** the crop window, chip mosaic, roof mask, preprocessing, numpy pooling, cache format, sampler, augmentation and metrics.
- **torch + timm:** only the model and the training loop.
- **`experiments/`** (not installed) reads `labels.geojson` with geopandas, builds the crop cache, and runs training from YAML configs.
- **Colab** runs it all from `experiments/notebooks/colab_train.ipynb`.

**Tech Stack:**
- Python ≥ 3.12, uv, hatchling, ruff, pytest.
- Core: numpy, Pillow, rasterio, pyproj.
- `train` extra: torch == 2.11.0, timm (pinned in Task 1), onnx.
- Experiments only: geopandas, pyyaml, pyarrow.

**Spec:** `docs/superpowers/specs/2026-12-09-rooftop-model-design.md` (approved 2026-12-10). This plan covers its §9 "Sprint 6 scope". The rest gets a follow-up plan once the base run is going: `evaluate.py` in full, `eval_sets.py`, `export.py` with parity, `serve.py`, CI, fine-tune and replay.

## Global Constraints

**Values:**
- Classes, in this order (index = label): `("metal", "concrete", "tiles", "thatch", "sheeting", "other")`.
- Zooms 19 and 20.
- Crop window: `min_side_m=24.0`, `scale=1.6`. `MIN_COVER = 0.9`.
- Model input: 224 px, patch 14, grid 16. ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- Backbone: timm `vit_small_patch14_reg4_dinov2.lvd142m`, `img_size=224`, `drop_path_rate=0.1`. 384-dim tokens; 1 CLS token and 4 registers (`num_prefix_tokens == 5`).
- Base-run hyperparameters:
  - AdamW, weight decay 0.05, layer decay 0.75 over 12 blocks.
  - Peak learning rates: backbone 2e-5, heads 1e-3.
  - Cosine schedule, 1 warm-up epoch, label smoothing 0.1.
  - Batch 64, 20,000 roofs per epoch, up to 30 epochs.
  - Early stopping: patience 5, score = mean of base/val macro-F1 at z19 and z20.
  - Seed 42.
- Augmentation: random 90° rotations and flips; brightness, contrast and saturation ±0.2, hue ±0.02; window `scale` ∈ [1.4, 1.8], centre shift ±5 % of the side, clamped to the exported chips.
- Class sampling weight ∝ 1 / √(class count). Zoom drawn 50/50.

**Rules for the code:**
- The serving modules `fair_rooftop.{params,window,preprocess,postprocess}` import only numpy, Pillow, rasterio, pyproj and the stdlib.
- `dataset`, `augment` and `evaluate` are torch-free too. Only `model.py` and `train.py` import torch or timm.
- `src/` never imports yaml, shapely, geopandas, pandas, pyarrow or mlflow.
- `window.py` + `preprocess.py` are the only crop implementation. With augmentation off, a cached sample equals the direct-from-chips sample bit for bit.
- Never delete or overwrite a checkpoint before the new file is fully on disk (write to `.tmp`, then `os.replace`).
- Commits are made only on branch `model`, and every message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `docs/` is committed in this repo. `datasets_study/` is not modified.
- ruff: line length 110, rules `E F I UP B`, excluding `datasets_study` and `notebooks`.

## Review Focus

These are inputs the spec implies but no spec-level test covers. Each line names the task that pins it.

1. **MultiPolygon footprints** (OSM buildings can be multipolygons): the bounds, mask and cover use every part. Task 3 and Task 4.
2. **A window whose neighbouring chip is missing:** the missing area reads as invalid black pixels, there is no crash, and the cover drops. Task 4.
3. **A polygon with a hole** (courtyard): the hole is not roof in the mask. Task 4.
4. **A z19/z20 cache mismatch:** roof `i` must be the same roof and label at both zooms. Task 7.
5. **A Colab disconnect mid-run:** resuming reuses the same epoch plan and never loses `best.pt`. Task 9 (the plan is a pure function) and Task 13 (resume and atomic checkpoints).

---

### Task 1: ONNX/CPU check (throwaway spike; nothing goes into `src/`)

**Files:**
- Create (scratchpad, not committed): `/tmp/claude-1000/s/808029731243/scratchpad/onnx_check/check.py`
- Modify: `docs/superpowers/specs/2026-12-09-rooftop-model-design.md` §4, §8 and §10. Record the measured results and change the matching tags from [P] or [?] to [V].

**Interfaces:**
- Produces: the timm version to pin in Task 2; confirmation that the opset-18 export works; CPU ms per roof on 2 threads; the `num_prefix_tokens` value and the token-grid shape.

- [ ] **Step 1:** Create a venv with `uv venv` in the scratchpad (Python 3.12) and install CPU `torch==2.11.0` (index `https://download.pytorch.org/whl/cpu`), the latest `timm`, `onnx` and `onnxruntime`. Record the exact versions.
- [ ] **Step 2:** Write `check.py`. It builds the Task 12 model inline (backbone + `cls_head` Linear(384, 6) + `tok_head` Linear(384, 6, bias=False)) with `pretrained=True`, and returns `(cls_logits, token_logits[N,6,16,16])`. It then:
  - exports with `torch.onnx.export(..., opset_version=18, dynamo=False, dynamic_axes={"image": {0: "batch"}})` and runs `onnx.checker.check_model`;
  - runs onnxruntime with `intra_op_num_threads=2` on 16 random inputs and compares against torch: max abs diff of the pooled softmax under random roof weights;
  - times batch 1 and batch 16, taking the median of 10 runs;
  - prints the ONNX file size, `num_prefix_tokens` and the shape of `forward_features`.
- [ ] **Step 3:** Run it. Pass: the checker passes, pooled-probability diff < 1e-4, same argmax, and the shape is `(N, 261, 384)`. If opset 18 fails, retry with `dynamo=True` and record which works.
- [ ] **Step 4:** Write the results into the spec (§4 export line, §8 step 1, §10 CPU budget), tagged [V] with the versions used. Commit `docs/superpowers/specs/...` with the message "ONNX/CPU check: results".

### Task 2: Repo skeleton

**Files:**
- Create: `pyproject.toml`, `uv.lock`, `CLAUDE.md`, `src/fair_rooftop/__init__.py`, `src/fair_rooftop/params.py`, `tests/test_imports.py`, `experiments/__init__.py`, `experiments/requirements.txt`
- Modify: `.gitignore` (add `.venv-*/`, `.pytest_cache/`, `.ruff_cache/`, `*.pt`, `*.onnx`, `runs/`, `cache/`), `README.md` (a short "Model code" section with the install and test commands)

**Interfaces:**
- Produces: `fair_rooftop.__version__ == "0.1.0"`.
- Produces `fair_rooftop.params` constants:
  - `CLASSES`, `NO_DATA = "no_data"`, `ZOOMS = (19, 20)`;
  - `MIN_SIDE_M = 24.0`, `SCALE = 1.6`, `MIN_COVER = 0.9`;
  - `INPUT_SIZE = 224`, `PATCH = 14`, `GRID = 16`;
  - `IMAGENET_MEAN`, `IMAGENET_STD` (values in Global Constraints).

- [ ] **Step 1:** Write `pyproject.toml`, modelled on Trees' (shown in the spec §11):
  - name `fair-rooftop`, hatchling, `packages = ["src/fair_rooftop"]`, `requires-python = ">=3.12"`;
  - core dependencies `numpy>=1.26`, `Pillow>=10.0`, `rasterio>=1.3`, `pyproj>=3.6`;
  - extra `train` = `torch==2.11.0`, `timm==<Task 1 version>`, `onnx>=1.17`;
  - extra `test` = `onnxruntime>=1.18`, `pytest>=8.0`, `ruff>=0.6`;
  - uv source: torch from the pytorch-cpu index;
  - pytest `testpaths=["tests"]`, `pythonpath=["."]`, `addopts="-m 'not integration'"`, marker `integration`;
  - ruff settings from Global Constraints.

  `experiments/requirements.txt` holds `geopandas`, `pyarrow`, `pyyaml` under the header "Experiment-only tools. Never add these to pyproject.toml."
- [ ] **Step 2:** Write `CLAUDE.md` with the rules in the spec §11 plus the command lines:
  - `uv sync --extra train --extra test`
  - `uv run --with geopandas --with pyyaml pytest -q`
  - `uv run ruff check . && uv run ruff format --check .`
- [ ] **Step 3: Write the failing test** in `tests/test_imports.py`. Parametrise over `fair_rooftop`, `fair_rooftop.params`, `.window`, `.preprocess`, `.postprocess`, `.dataset`, `.augment` and `.evaluate`. Run each in a subprocess (as Trees' `test_serving_imports_stay_light` does) and assert that none of `torch`, `timm`, `yaml`, `shapely`, `geopandas`, `pandas` appears in `sys.modules`. Modules that don't exist yet are skipped with `pytest.importorskip` until their task creates them. Add `test_version`.
- [ ] **Step 4:** Run `uv sync --extra train --extra test && uv run pytest -q`. Expected: FAIL (no package yet). Create `__init__.py` and `params.py`. Run again. Expected: PASS. Run `uv run ruff check . && uv run ruff format --check .`; it should be clean.
- [ ] **Step 5:** Commit everything above with the message "Model package skeleton".

### Task 3: Crop window geometry (`window.py`, part 1)

**Files:**
- Create: `src/fair_rooftop/window.py`, `tests/test_window_geometry.py`

**Interfaces:**
- Produces, in `fair_rooftop.window`:
  - `TILE_SIZE = 256`, `ORIGIN = math.pi * 6378137.0`
  - `class Window(NamedTuple): px0: int; py0: int; size: int; zoom: int` (global pixel coordinates)
  - `resolution(zoom: int) -> float`
  - `to_mercator(geom: dict) -> dict`: GeoJSON Polygon or MultiPolygon, EPSG:4326 → EPSG:3857, using pyproj with `always_xy=True`
  - `bounds(geom: dict) -> tuple[float, float, float, float]`: bounds over all rings and parts
  - `bbox_center_lat(geom4326: dict) -> float`
  - `crop_window(bounds_merc, lat, zoom, min_side_m=MIN_SIDE_M, scale=SCALE) -> Window`: the same arithmetic as `datasets_study/roofstudy/geo.py:crop_window`, but taking bounds instead of a shapely geometry
  - `window_tiles(win: Window) -> list[tuple[int, int]]`: the (x, y) tiles the window touches, row-major
  - `tile_box(win: Window) -> tuple[int, int, int, int]`: the pixel box (px0, py0, px1, py1) of the union of `window_tiles(win)`

- [ ] **Step 1: Make the golden values.** Run `roofstudy.geo.crop_window` and `roofstudy.trainset.roof_tiles` on 6 hand-made roofs: lat −1.28, 6.6 and −15.0; a 6 m and a 40 m roof; one MultiPolygon; zoom 19 and 20. Run them in a throwaway env (`PYTHONPATH=datasets_study uv run --no-project --with shapely --with pyproj python -c ...`) with the same `lat` passed explicitly. Paste the printed `(px0, py0, size)` and tile lists into the test as literals.
- [ ] **Step 2: Write the failing tests.**
  - `test_crop_window_matches_roofstudy`: parametrised over the 6 cases; equality of `Window` and `window_tiles` with the literals.
  - `test_min_side_floor`: a 6 m roof at lat 0, z20 → `size == ceil(24 / resolution(20))`.
  - `test_multipolygon_bounds`: two squares 50 m apart → the bounds span both.
  - `test_tile_box_contains_window`.
- [ ] **Step 3:** Run `uv run pytest tests/test_window_geometry.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 4:** Implement the functions above.
- [ ] **Step 5:** Run the tests; expected: PASS. Run ruff. Commit with the message "window: crop window geometry, matches roofstudy".

### Task 4: Chip mosaic, roof mask and cover (`window.py`, part 2) plus the toy data

**Files:**
- Modify: `src/fair_rooftop/window.py`
- Create: `tests/toydata.py`, `tests/conftest.py`, `tests/test_window_pixels.py`

**Interfaces:**
- Consumes: Task 3.
- Produces, in `fair_rooftop.window`:
  - `chip_index(folder: Path) -> dict[tuple[int, int, int], Path]`: key (z, x, y), parsed from `OAM-{x}-{y}-{z}.tif`.
  - `mosaic(win: Window, chips: Mapping[tuple[int, int, int], Path]) -> tuple[np.ndarray, np.ndarray]`: RGB `(size, size, 3)` uint8 and valid `(size, size)` bool. A pixel is valid when it is inside a chip and the chip's mask marks it valid. The mask is `dataset_mask() > 0` when the chip has an internal mask, else `rgb.any(-1)`.
  - `roof_mask(geom_merc: dict, win: Window) -> np.ndarray`: bool `(size, size)`, via `rasterio.features.rasterize` on the window transform. If the result is empty, rasterise again with `all_touched=True`.
  - `roof_cover(mask: np.ndarray, valid: np.ndarray) -> float`: valid roof pixels ÷ roof pixels.
- Produces, in `tests/toydata.py`, for this and later tasks:
  - `TOY_ROOFS`: 8 roofs near lon 36.80, lat −1.28, two per class for metal, concrete, tiles and thatch. Sizes 6–40 m. One MultiPolygon, one polygon with a hole, one at a 4-tile corner at z20.
  - `write_training_set(root: Path, group: str, split: str, roofs=TOY_ROOFS, drop_chips: set[tuple[int, int, int]] = frozenset()) -> Path`. It writes the step-9 layout:
    - `oam/OAM-x-y-z.tif`: 256 px JPEG-in-GeoTIFF, EPSG:3857, internal mask, seeded random RGB; one chip for every tile any roof's window touches at z19 and z20, except `drop_chips`;
    - `osm/labels.geojson`: plain `json`, with properties `roof_id`, `roof_material`, `source`, `site`, `class_raw`, `block`, `clean`, `cover_z19`, `cover_z20`.

    Chips are written like `write_chip` in `datasets_study/scripts/09_build_training_set.py:142`.
  - The `conftest.py` fixture `toy_set(tmp_path)` returns `write_training_set(tmp_path, "base", "train")`.

- [ ] **Step 1: Write the failing tests.**
  - `test_chip_index_parses_names`.
  - `test_mosaic_matches_chip_pixels`: a window that straddles 4 chips → each quadrant equals the source chip's pixels read with rasterio.
  - `test_mosaic_missing_chip_is_invalid`: `drop_chips` holds one of the 4 → those pixels are `valid == False` and RGB 0; no exception.
  - `test_roof_mask_hole_excluded`: the courtyard centre pixel is False.
  - `test_roof_mask_multipolygon_has_both_parts`.
  - `test_roof_mask_subpixel_roof_not_empty`: a 0.05 m square at z19 → `mask.sum() >= 1`.
  - `test_cover_drops_with_missing_chip`: the corner roof with one chip dropped → cover < 1.0, and exactly 1.0 with all chips.
- [ ] **Step 2:** Run `uv run pytest tests/test_window_pixels.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the four functions and `tests/toydata.py`.
- [ ] **Step 4:** Run all tests; expected: PASS. Run ruff. Commit with the message "window: chip mosaic, roof mask, cover; toy training set for tests".

### Task 5: Model input and roof weights (`preprocess.py`)

**Files:**
- Create: `src/fair_rooftop/preprocess.py`, `tests/test_preprocess.py`

**Interfaces:**
- Produces:
  - `to_input(rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray`: uint8 HxWx3 → float32 `(3, size, size)`. Order: `PIL.Image.resize((size, size), Image.BICUBIC)`, then `/ 255`, then `(x - mean) / std`.
  - `roof_weights(mask: np.ndarray, grid: int = GRID) -> np.ndarray`: bool HxW → float32 `(grid, grid)`, the share of each cell covered by roof. Computed as `Image.fromarray(mask.astype(np.float32), "F").resize((grid, grid), Image.BOX)`.

- [ ] **Step 1: Write the failing tests.**
  - `test_to_input_shape_dtype`.
  - `test_to_input_is_normalised_not_0_255`: max of `abs` < 3 for random uint8.
  - `test_to_input_known_pixel`: a uniform (124, 116, 104) image → every channel ≈ 0 within 2e-2.
  - `test_roof_weights_full_and_empty`: all-True → all 1.0; one True pixel in a 160 px window → sum > 0 and exactly one non-zero cell.
  - `test_roof_weights_left_half`: the left half of the mask True → columns 0–7 are 1.0 and columns 8–15 are 0.0 (window size 224).
- [ ] **Step 2:** Run; expected FAIL. Implement. Run; expected PASS. Run ruff. Commit with the message "preprocess: model input and roof weight grid".

### Task 6: Numpy pooling (`postprocess.py`)

**Files:**
- Create: `src/fair_rooftop/postprocess.py`, `tests/test_postprocess.py`

**Interfaces:**
- Produces:
  - `pool_logits(cls_logits: np.ndarray, token_logits: np.ndarray, weights: np.ndarray) -> np.ndarray`. Shapes are `(N, C)`, `(N, C, G, G)` and `(N, G, G)`, returning `(N, C)`. The formula is `cls + Σ w·tok / Σ w` (spec §4).
  - `softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray`, numerically stable.

- [ ] **Step 1: Write the failing tests.**
  - `test_pool_uniform_weights_is_mean`.
  - `test_pool_single_cell`: one non-zero weight → `cls + tok[..., i, j]`.
  - `test_pool_equals_linear_on_pooled_features`: random features `F (N, G, G, D)`, CLS `(N, D)` and matrices `Wc`, `Wp`, `b`; pooling the per-token logits equals `Wc·cls + Wp·(weighted mean F) + b` to 1e-5.
  - `test_softmax_rows_sum_to_one_large_logits`: logits of ±1e4 → finite results that sum to 1.
- [ ] **Step 2:** Run; expected FAIL. Implement. Run; expected PASS. Commit with the message "postprocess: numpy mask pooling".

### Task 7: Crop cache format (`dataset.py`, part 1)

**Files:**
- Create: `src/fair_rooftop/dataset.py`, `tests/test_dataset_cache.py`

**Interfaces:**
- Consumes: `Window`, `crop_window`, `tile_box` (Task 3).
- Produces:
  - `CONTEXT = 1.25`, the context window: `crop_window(bounds, lat, zoom, MIN_SIDE_M * CONTEXT, SCALE * CONTEXT)`.
  - `class CacheItem(NamedTuple): zoom: int; ctx: Window; base: Window; bounds_merc: tuple[float, float, float, float]; lat: float; rgb: np.ndarray; mask: np.ndarray`. `rgb` and `mask` cover `ctx`.
  - `class CacheWriter` with `__init__(self, root: Path)`, `add(self, roof: dict, label: int, items: Sequence[CacheItem]) -> None` (needs one item per zoom in `ZOOMS`; raises `ValueError` otherwise, or if `base` is not inside `ctx`), and `close(self) -> None`.
  - `class RoofCache` with:
    - `open(cls, root: Path) -> RoofCache`
    - attributes `n_roofs: int`, `labels: np.ndarray` (int64, `(n_roofs,)`), `roofs: list[dict]`
    - `base(self, i: int, zoom: int) -> Window`, `ctx(self, i: int, zoom: int) -> Window`, `geometry(self, i: int, zoom: int) -> tuple[tuple[float, ...], float]` (bounds_merc, lat)
    - `crop(self, i: int, zoom: int, win: Window | None = None) -> tuple[np.ndarray, np.ndarray]`: rgb and mask of `win` (default `base`) sliced from the context. Raises `ValueError` if `win` is not inside `ctx`.
  - **On-disk format** in `root`:
    - `pixels.u8`: concatenated HxWx3 raw bytes.
    - `masks.u8`: concatenated HxW, bytes 0 or 1.
    - `index.npy`: a structured array with one row per (roof, zoom). Fields: `roof i4`, `zoom i1`, `ctx i8[3]` (px0, py0, size), `base i8[3]`, `bounds f8[4]`, `lat f8`, `pix_off i8`, `mask_off i8`.
    - `roofs.json`: a list of the roof property dicts plus `"label"`.
    - Readers use `np.memmap` (mode `"r"`).

- [ ] **Step 1: Write the failing tests** with synthetic items (no chips):
  - `test_roundtrip_crop_equals_written`.
  - `test_zooms_share_roof_order`: roofs added in order A, B, C → for each `i`, `roofs[i]["roof_id"]` and `labels[i]` are the same whichever zoom is read, and `base(i, 19).zoom == 19`.
  - `test_add_requires_both_zooms`.
  - `test_base_must_be_inside_ctx`.
  - `test_crop_outside_ctx_raises`.
  - `test_reopen_after_close_uses_memmap`: `isinstance(cache._pixels, np.memmap)`.
- [ ] **Step 2:** Run; expected FAIL. Implement. Run; expected PASS. Run ruff. Commit with the message "dataset: crop cache format".

### Task 8: Cache builder (`experiments/extract_crops.py`) and the cache-equals-serving rule

**Files:**
- Create: `experiments/extract_crops.py`, `tests/experiments/__init__.py`, `tests/experiments/test_extract_crops.py`
- Modify: `src/fair_rooftop/dataset.py` (add `make_sample`)

**Interfaces:**
- Consumes: Tasks 3–5 and 7; `tests/toydata.write_training_set`.
- Produces:
  - In `experiments/extract_crops.py`:
    - `build_cache(training_set: Path, cache_root: Path, group: str, split: str, workers: int = 1) -> dict`. It reads `<training_set>/<group>/<split>/osm/labels.geojson` with geopandas, keeps roofs in file order and labels them `CLASSES.index(roof_material)`. For each zoom it computes `bbox_center_lat`, `crop_window` (base) and the context window, then `mosaic` + `roof_mask` on the context. It skips roofs whose base-window `roof_cover < MIN_COVER` at either zoom, and writes to `<cache_root>/<group>/<split>/`. It returns `{"written": n, "skipped_cover": k}` and also writes that dict to `summary.json`.
    - CLI: `python -m experiments.extract_crops --training-set DIR --cache DIR --groups base,hot --splits train,val,test --workers 8`.
    - The workers (a `multiprocessing` Pool) compute the items; the parent process writes them in file order.
  - In `fair_rooftop.dataset`: `make_sample(cache: RoofCache, i: int, zoom: int, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, int]` returns (image `(3, 224, 224)` float32, weights `(16, 16)` float32, label). With `rng=None` it calls only `cache.crop`, `to_input` and `roof_weights`. With an `rng` it calls `augment.augment_crop` (Task 10); until Task 10 exists, a non-None `rng` raises `NotImplementedError`.

- [ ] **Step 1: Write the failing tests** (they need geopandas; run with `--with geopandas`):
  - `test_cache_sample_equals_serving_sample`: on `toy_set`, for every roof and both zooms, `make_sample(cache, i, z)` equals bit for bit (`np.array_equal`) the result of `chip_index`, `mosaic(base_window)`, `to_input`, `roof_mask` and `roof_weights` called directly.
  - `test_low_cover_roof_skipped`: drop one chip under the corner roof → `skipped_cover == 1` and the roof is absent from `roofs.json`.
  - `test_labels_follow_classes_order`.
- [ ] **Step 2:** Run `uv run --with geopandas pytest tests/experiments/test_extract_crops.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Run; expected PASS. Run ruff. Commit with the message "extract_crops: crop cache builder; cache sample equals serving sample".

### Task 9: Epoch sampler (`dataset.py`, part 3)

**Files:**
- Modify: `src/fair_rooftop/dataset.py`
- Create: `tests/test_dataset_sampler.py`

**Interfaces:**
- Produces: `plan_epoch(labels: np.ndarray, n: int, seed: int, epoch: int, zooms: tuple[int, ...] = ZOOMS, power: float = 0.5) -> np.ndarray`, shape `(n, 2)` int64 with columns (roof index, zoom).
  - Roof weight ∝ `count[label] ** -power`; draws are with replacement; the zoom is uniform over `zooms`.
  - RNG: `np.random.default_rng([seed, epoch])`. It is a pure function: no state is kept.

- [ ] **Step 1: Write the failing tests.**
  - `test_plan_is_pure`: the same arguments give equal arrays; a different epoch gives a different array.
  - `test_class_shares_follow_inverse_sqrt`: labels with counts {0: 900, 1: 100}, n = 200,000 → the class-1 share ≈ (100·100^-0.5)/(900·900^-0.5 + 100·100^-0.5) = 0.25, within ±0.01.
  - `test_zoom_split_even`: the z19 share is 0.5 ± 0.01.
- [ ] **Step 2:** Run; expected FAIL. Implement. Run; expected PASS. Commit with the message "dataset: pure epoch sampler".

### Task 10: Augmentation (`augment.py`)

**Files:**
- Create: `src/fair_rooftop/augment.py`, `tests/test_augment.py`
- Modify: `src/fair_rooftop/dataset.py` (`make_sample` with an `rng` now calls `augment_crop`)

**Interfaces:**
- Consumes: `crop_window`, `tile_box`, `Window` (Task 3); `RoofCache` (Task 7); `to_input` and `roof_weights` (Task 5).
- Produces:
  - `jittered_window(bounds_merc, lat: float, zoom: int, ctx: Window, base: Window, rng) -> Window`.
    - It draws `scale ~ U(1.4, 1.8)`, calls `crop_window(bounds, lat, zoom, MIN_SIDE_M * scale / SCALE, scale)` and shifts `px0`/`py0` by `round(U(-0.05, 0.05) * size)`.
    - It then clamps into the intersection of `ctx` and `tile_box(base)`: if the window is larger than that box, `size` shrinks to fit; otherwise `px0`/`py0` move inside it.
  - `colour_jitter(rgb: np.ndarray, rng, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02) -> np.ndarray`, uint8 in and out. PIL `ImageEnhance` handles brightness, contrast and colour; hue is shifted in HSV via `Image.convert("HSV")`.
  - `rotate_flip(image: np.ndarray, weights: np.ndarray, k: int, flip: bool) -> tuple[np.ndarray, np.ndarray]` applies the same `np.rot90(k)` and horizontal flip to the CHW image and the GxG weights.
  - `augment_crop(cache: RoofCache, i: int, zoom: int, rng) -> tuple[np.ndarray, np.ndarray]` returns (image, weights). Order: `jittered_window`, then `cache.crop`, `colour_jitter`, `to_input`, `roof_weights`, `rotate_flip` (k ~ {0, 1, 2, 3}, flip ~ {False, True}).

- [ ] **Step 1: Write the failing tests.**
  - `test_jittered_window_inside_ctx_and_tiles`: 500 draws on a toy roof → always inside the box.
  - `test_jittered_window_scale_range`: on a 40 m roof, size / base size ∈ [1.4/1.6 − 0.02, 1.8/1.6 + 0.02] whenever the window isn't clamped.
  - `test_rotate_flip_keeps_roof_under_weights`: a marked pixel in the image under a marked weight cell stays aligned for all 8 (k, flip) pairs.
  - `test_colour_jitter_zero_strength_is_identity`.
  - `test_make_sample_with_rng_shapes` (shapes and dtypes).
- [ ] **Step 2:** Run; expected FAIL. Implement. Run; expected PASS. Run ruff. Commit with the message "augment: window jitter, colour jitter, rotations and flips".

### Task 11: Metrics for early stopping (`evaluate.py`, minimal)

**Files:**
- Create: `src/fair_rooftop/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 6) -> np.ndarray`: rows are the true class, columns the predicted class.
  - `per_class(cm: np.ndarray) -> dict[str, np.ndarray]` with keys `precision`, `recall`, `f1`. Zero denominators give 0.0.
  - `macro_f1(y_true, y_pred, n_classes: int = 6) -> float`: the mean F1 over the classes **present in `y_true`**. Predictions into absent classes still lower the true class's recall.

- [ ] **Step 1: Write the failing tests.**
  - `test_confusion_hand_example`: `y_true=[0,0,1,2]`, `y_pred=[0,1,1,2]` → `cm[0] = [1,1,0,...]`.
  - `test_macro_f1_hand_example`: F1 by class = (2/3, 2/3, 1) → macro 7/9.
  - `test_macro_f1_ignores_absent_true_classes`: `y_true` is only 0 and 1, and one prediction is 5 → the mean is over classes 0 and 1 only, with class 0's recall lowered.
- [ ] **Step 2:** Run; expected FAIL. Implement. Run; expected PASS. Commit with the message "evaluate: confusion matrix and macro-F1 over present classes".

### Task 12: Model (`model.py`)

**Files:**
- Create: `src/fair_rooftop/model.py`, `tests/test_model.py`

**Interfaces:**
- Consumes: `pool_logits` (Task 6) for the parity test.
- Produces:
  - `BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"`.
  - `class RoofClassifier(nn.Module)`:
    - `__init__(self, n_classes: int = 6, backbone: str = BACKBONE, img_size: int = 224, drop_path: float = 0.1, pretrained: bool = True)`;
    - attributes `backbone`, `cls_head` (Linear(D, C)), `tok_head` (Linear(D, C, bias=False)) and `grid` (= img_size // 14);
    - `forward(self, image) -> tuple[Tensor, Tensor]` returning `cls_logits (N, C)` and `token_logits (N, C, grid, grid)`. It uses `backbone.forward_features`, takes token 0 as CLS, skips the register tokens and reshapes the last `grid²` tokens row-major.
  - `pool_logits_torch(cls_logits, token_logits, weights) -> Tensor`: the same formula as Task 6.

- [ ] **Step 1: Write the failing tests** (`pretrained=False`, so they run offline):
  - `test_forward_shapes`: batch 2 → `(2, 6)` and `(2, 6, 16, 16)`.
  - `test_registers_not_in_grid`: spy on `forward_features` output; set the register tokens (indices 1–4) to large values → `token_logits` doesn't change.
  - `test_torch_pool_matches_numpy`: random logits and weights → `pool_logits_torch` equals `pool_logits` within 1e-6.
  - `test_patch_order_row_major`: put a distinct feature in patch-token index `1 + 4 + (3 * 16 + 5)` → the largest change in `token_logits` is at `[..., 3, 5]`.
- [ ] **Step 2:** Run `uv run pytest tests/test_model.py -v`; expected FAIL. Implement. Run; expected PASS. Run ruff. Commit with the message "model: ViT-S/14 reg4 with CLS and per-token heads".

### Task 13: Training loop (`train.py`)

**Files:**
- Create: `src/fair_rooftop/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `RoofCache`, `make_sample`, `plan_epoch` (Tasks 7–9); `RoofClassifier`, `pool_logits_torch` (Task 12); `macro_f1` (Task 11).
- Produces:
  - `@dataclass TrainConfig`. Fields and defaults: `epochs=30`, `batch_size=64`, `samples_per_epoch=20000`, `backbone_lr=2e-5`, `head_lr=1e-3`, `layer_decay=0.75`, `weight_decay=0.05`, `warmup_epochs=1`, `label_smoothing=0.1`, `drop_path=0.1`, `patience=5`, `min_delta=0.0`, `amp=True`, `seed=42`, `workers=4`, `pretrained=True`, `backbone=BACKBONE`, `val_batch_size=128`. `TrainConfig.from_dict(d)` raises on unknown keys.
  - `param_groups(model: RoofClassifier, cfg: TrainConfig) -> list[dict]`:
    - learning rate for block `b` (0..11) = `backbone_lr * layer_decay ** (11 - b)`;
    - patch embedding, position embedding, CLS and register tokens use `backbone_lr * layer_decay ** 12`;
    - the final norm uses `backbone_lr`;
    - the heads use `head_lr`;
    - weight decay is 0 for 1-D parameters and the tokens.
  - `lr_factor(step: int, total: int, warmup: int) -> float`: linear warm-up to 1, then cosine to 0.
  - `save_checkpoint(state: dict, path: Path) -> None`: write `path.with_suffix(".tmp")`, check its size > 0, then `os.replace`.
  - `evaluate_cache(model, cache: RoofCache, zoom: int, batch_size: int, device) -> dict`, returning `{"macro_f1": float, "y_true": ndarray, "y_pred": ndarray}`. No augmentation.
  - `train(cfg: TrainConfig, train_cache: RoofCache, val_cache: RoofCache, out_dir: Path, device: str | None = None) -> TrainResult`, with `@dataclass TrainResult: best_epoch: int; best_score: float; epochs_run: int`.
    - Each epoch: `plan_epoch(train_cache.labels, samples_per_epoch, seed, epoch)` → a torch `Dataset` over the plan calling `make_sample(..., rng=np.random.default_rng([seed, epoch, k]))` → a DataLoader with `workers`. The loss is cross-entropy on `pool_logits_torch` with label smoothing. Mixed precision runs only on CUDA when `amp`.
    - After each epoch: val macro-F1 at z19 and z20, and `score = mean`. Append a `metrics.csv` row: `epoch, train_loss, val_f1_z19, val_f1_z20, val_score, lr_backbone, seconds`. Save `last.pt` (model, optimizer, scaler, epoch, best_score, bad_epochs), and `best.pt` (model weights + cfg) when `score > best + min_delta`.
    - Stop after `patience` epochs without improvement. If `out_dir/last.pt` exists, resume from it.

- [ ] **Step 1: Write the failing tests.** Fixture: build caches from `toy_set` via `build_cache` (train and val use the same toy roofs). Config `epochs=2, samples_per_epoch=8, batch_size=4, val_batch_size=8, pretrained=False, amp=False, workers=0, warmup_epochs=0`.
  - `test_layer_decay_groups`: the block 11 learning rate is `2e-5`, block 0 is `2e-5 * 0.75**11`, the heads are `1e-3`, and every parameter is in exactly one group.
  - `test_lr_factor_warmup_and_cosine`: values at step 0, at the end of warm-up and at the end.
  - `test_train_writes_outputs`: after `train`, `best.pt`, `last.pt` and `metrics.csv` exist (2 rows), and the result has `epochs_run == 2`.
  - `test_resume_continues`: run with `epochs=1`, then with `epochs=2` on the same `out_dir` → `metrics.csv` has epochs 0 and 1 once each.
  - `test_save_checkpoint_atomic`: monkeypatch `torch.save` to raise after writing a partial `.tmp` → the existing `best.pt` is unchanged.
  - `test_unknown_config_key_raises`.
- [ ] **Step 2:** Run `uv run --with geopandas pytest tests/test_train.py -v`; expected FAIL. Implement. Run; expected PASS (under ~60 s on CPU). Run the full suite and ruff. Commit with the message "train: base training loop with layer decay, early stopping and resume".

### Task 14: Run entry point and base config (`experiments/run.py`)

**Files:**
- Create: `experiments/run.py`, `experiments/configs/base.yaml`, `tests/experiments/test_run.py`

**Interfaces:**
- Consumes: `TrainConfig`, `train` (Task 13); `RoofCache` (Task 7).
- Produces:
  - `DRIVE_ROOT = Path("/content/drive/MyDrive/fAIr-RoofTop")`, `CACHE_ROOT = Path("/content/cache/crops")`.
  - `load_config(path: Path) -> dict`. Top-level keys are `data` (`group`, `train_split`, `val_split`) and `hyperparameters` (TrainConfig fields). Unknown keys raise.
  - `env_info() -> dict` with `git_sha`, `python`, `torch`, `timm`, `cuda_device` (or None).
  - CLI: `python -m experiments.run train CONFIG RUN_ID [--cache DIR] [--runs DIR]`. The defaults are `CACHE_ROOT` and `DRIVE_ROOT / "runs"`. It writes `config.json` and `env.json` into `runs/RUN_ID/`, then calls `train`.
  - `base.yaml`: `data: {group: base, train_split: train, val_split: val}` and `hyperparameters` set to the Global Constraints values.

- [ ] **Step 1: Write the failing tests.**
  - `test_base_config_loads_and_matches_defaults`: `TrainConfig.from_dict(conf["hyperparameters"]) == TrainConfig()`.
  - `test_unknown_top_key_raises`.
  - `test_cli_train_smoke`: on the toy caches with a temporary config (2 epochs, `pretrained: false`) → `config.json`, `env.json` and `metrics.csv` appear under `--runs`.
- [ ] **Step 2:** Run with `--with pyyaml --with geopandas`; expected FAIL. Implement. Run; expected PASS. Run ruff. Commit with the message "experiments: run entry point and base config".

### Task 15: Colab notebook and the hand-off to the base run

**Files:**
- Create: `experiments/notebooks/colab_train.ipynb`, `tests/experiments/test_notebooks.py`

**Interfaces:**
- Consumes: the Task 8 CLI and the Task 14 CLI.

- [ ] **Step 1: Write the failing test.** `test_notebook_cells_compile`: every code cell, after removing lines that start with `!` or `%`, compiles with `compile()`. A parameters cell exists and defines `RUN_ID`, `CONFIG` and `REPO_SHA`.
- [ ] **Step 2: Write the notebook.** It follows `notebooks/datasets_study_colab.ipynb` (GITHUB_TOKEN secret, private-repo clone) and Trees' `colab_train.ipynb` (REPO_SHA, outputs on Drive). Cells:
  1. Parameters: `RUN_ID = "base-v1"`, `CONFIG = "experiments/configs/base.yaml"`, `REPO_SHA = ""`, `WORKERS = 8`, and `TS = "/content/drive/MyDrive/fAIr-RoofTop/datasets-study/training_set"`.
  2. Mount Drive. Clone at `REPO_SHA` with the token (assert `REPO_SHA` is set). `pip install -e ".[train]" -r experiments/requirements.txt`. Print the torch, timm and GPU versions.
  3. Copy `TS/{base,hot}` to `/content/training_set` (local disk), unless it's already there.
  4. Build the cache for base train/val and hot train/val with `python -m experiments.extract_crops` (it skips a split whose `summary.json` exists), then print the summaries.
  5. `!python -m experiments.run train $CONFIG $RUN_ID`. A note says that re-running this cell after a disconnect resumes from `last.pt` on Drive.
  6. Show `metrics.csv`.
- [ ] **Step 3:** Run `uv run pytest tests/experiments/test_notebooks.py -v`; expected PASS. Run the full suite with `--with geopandas --with pyyaml` plus ruff; everything should be green. Commit with the message "Colab notebook for the base run".
- [ ] **Step 4: Hand-off.** Ask the user before pushing branch `model` (pushing is outward-facing). Once it's pushed, give them the commit SHA for `REPO_SHA` and the one thing to check after epoch 0: the seconds per epoch in `metrics.csv`. If an epoch takes more than about 20 minutes on their GPU, lower `samples_per_epoch` before letting it run.
