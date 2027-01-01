# RoofTop model: design

2026-12-09 · branch `model` · Status: draft for approval · Claims are tagged [V] verified, [P] proposed, [?] unknown.

## 1. Intent

RoofTop gives every existing building footprint in a fAIr request one roof material: metal, concrete, tiles, thatch, sheeting or other. HOT maps for humanitarian use, so every class counts equally (macro-F1). This design covers the model, its input and output, the training and evaluation code, and the repo layout. The task, classes, datasets and splits are fixed in `docs/plan.md` (agreed with HOT) and are not reopened here.

**Goals**

- A base model trained without HOT data, then fine-tuned on HOT, scored before and after on HOT test, base test, test_dar, test_acc and test_ptn, at z19 and z20.
- A torch-free serving path (numpy + ONNX Runtime) that a fAIr model pack can call, using the same crop code as training.
- Code laid out as in `HOTOSM-fAIr-Trees`: `src/fair_rooftop/` (installed), `experiments/` (one-off base training), `tests/`.

**Non-goals (this round)**

- The fAIr adapter (`models/rooftop_material/` in the fAIr-models fork: `pipeline.py`, STAC item, Dockerfile, sample). It is the next ticket; this design only makes sure the library can back it.
- Training straight from fAIr's layout (a chip folder at one zoom + `labels.geojson`). This round, training reads only the crop cache built in `experiments/` (decided by the user, 2026-12-09). `dataset.py` and `train.py` may change in the adapter ticket; `window.py` and `preprocess.py` already are the code a fAIr fine-tune will call.
- Pixel maps, roof shape, zoom 21, feeding both zooms to one prediction.
- Hyperparameter search beyond the ablations in §8.

**Anti-goals** (failures even if the code runs)

- Training crops that differ from serving crops (other window, other resize, other normalisation).
- Any weight or data under a non-commercial or copyleft-software licence in the release chain.
- torch, timm, shapely or geopandas imported by the serving path.
- A test score computed on roofs from a block the model trained on.

## 2. Constraints

- **Licence:** weights are CC-BY-SA-4.0 (Nacala imagery). DINOv2 weights are Apache-2.0 [V: project licence review, `data/dataset_selection_discussion.md` §10].
- **fAIr contract** [V: fAIr-models `develop` at 27831fe, `docs/contributing/model.md`, `models/dinov3_damage`]:
  - ONNX input is 3-band RGB float32 `[-1, 3, H, W]`. A request carries one zoom.
  - The building-damage model reads footprints from `buildings_geojson_uri` or, when that is empty, from OSM. It returns `damage_class`, `confidence` and `osm_id`, with a `nodata` class of value -1 for footprints under 90 % imaged.
  - Inference runs on CPU in a distroless image, without torch. The default pod has 2 CPUs and 3 GiB of memory.
- **Compute:** training runs in Colab from scripts in this repo. Outputs go to Drive. The private repo is cloned with a `GITHUB_TOKEN` secret.
- **Data:** `<Drive>/training_set/<group>/<split>/oam/OAM-{x}-{y}-{z}.tif`, built by `datasets_study/scripts/09_build_training_set.py`.
  - Chips are 256 px RGB, EPSG:3857, JPEG q90 inside a GeoTIFF, with an internal mask marking pixels that have no imagery.
  - `osm/labels.geojson` holds `roof_material`, `source`, `site`, `class_raw`, `block`, `clean`, `cover_z19` and `cover_z20`. Every exported roof has cover ≥ 0.9 at both zooms.
- **Time:** Sprint 6 ends 2026-12-13.

## 3. Approaches

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | DINOv2 ViT-S/14 reg4, full fine-tune, mask-pooled linear head | Self-supervised features did well in our study (frozen DINOv2-base macro-F1 0.66 at z20). Fine-tuning DINOv2-S matched ResNet-50 on roof materials in arXiv 2605.26381. 22 M parameters. | **Chosen** by the user, 2026-12-09 |
| B | DINOv2 ViT-B/14 | ~4× the CPU cost of A; no study shows a gain on this task | Fallback if A underfits |
| C | ConvNeXt-Tiny v1 (ImageNet) | Best at 32–54 cm in arXiv 2509.18182. ImageNet weights are a licence question for HOT. | Not in this round |
| D | EfficientNet-B0 / ResNet-50 | Cheap, older | Not in this round |

The literature table and the licence exclusions are in `docs/plan.md`, section Model.

## 4. Model

- **Backbone:** timm `vit_small_patch14_reg4_dinov2.lvd142m`, created with `img_size=224` (position embeddings interpolated once at creation) and `drop_path_rate=0.1`. Output: one CLS token, 4 register tokens and 16 × 16 patch tokens, 384 dims each [V: ONNX check 2026-12-10, timm 1.0.32: `num_prefix_tokens == 5`, `forward_features` → `(N, 261, 384)`].
- **Head:** two linear maps to 6 classes: `cls_head` on the CLS token (with bias) and `tok_head` on every patch token (no bias). Register tokens are not used.
- **Pooled logits:** with `m` the roof-weight grid (16 × 16, see §5),

  `logits = cls_head(CLS) + Σᵢ mᵢ · tok_head(tᵢ) / Σᵢ mᵢ`

  The head is linear, so this equals a linear head on `[CLS, mask-weighted mean of patch tokens]`, the design of our dataset study and of the Nacala paper.
- **ONNX graph:** input `image` `[N, 3, 224, 224]`. Outputs `cls_logits` `[N, 6]` and `token_logits` `[N, 6, 16, 16]`. The mask never enters the graph; `postprocess` pools in numpy.
- **Pooling formula:** one function, `pool_logits(cls_logits, token_logits, weights)`. It is written once for numpy arrays; the torch training forward uses the same formula, and a test checks that both agree.
- **Export:** `torch.onnx.export` at opset 18, dynamic batch axis, then `onnx.checker.check_model`; returns bytes [V: ONNX check 2026-12-10 with torch 2.11.0, the legacy exporter (`dynamo=False`), onnx 1.23.2, onnxruntime 1.32.0: the checker passes, the file is 82.7 MB, and torch vs ONNX + numpy pooling differ by at most 1.0e-6 in probability with the same top class on 16 inputs].

## 5. Input pipeline (one implementation, training and serving)

All of this lives in `src/fair_rooftop/window.py` and `preprocess.py`, torch-free.

1. **Window:** `crop_window(geom_merc, lat, zoom, min_side_m=24, scale=1.6)`, a fresh copy of `datasets_study/roofstudy/geo.py`.
   - `lat` is the latitude of the polygon's bounding-box centre (computable without shapely). Step 9 used the representative point; the two differ by metres, so a window can differ by at most a pixel. Training (cache) and serving both use the bounding-box centre, so they agree with each other [builder's call].
   - A test checks that it gives the same windows as `roofstudy.geo.crop_window` on sample roofs.
2. **Mosaic:** read every chip the window touches at that zoom. Paste each chip by its tile `x, y` (from the `OAM-x-y-z` name, or from its georeference) into the window, together with its validity mask (internal mask, else "not pure black"). Pixels outside every chip are invalid.
3. **Roof mask:** rasterise the polygon (EPSG:3857) on the window grid with `rasterio.features.rasterize`.
   - If it comes out empty (a roof smaller than one pixel), rasterise again with `all_touched=True`.
4. **Cover:** valid roof pixels ÷ roof pixels. Below `min_cover` (0.9) the roof is "no data" and is not sent to the model.
5. **Image:** resize the RGB window to 224 × 224 with PIL bicubic, scale to [0, 1], normalise with ImageNet mean and std, and output CHW float32. Invalid pixels stay as read (black) [P].
6. **Roof weights:** area-average the window's roof mask to 16 × 16, giving the share of each patch covered by roof. The weights always sum to > 0 after step 3.

Window sizes are roughly 160–400 px at z20 and 80–200 px at z19 [P: from the 24 m floor and the study's size table], so most crops are upsampled to 224.

**Training cache.** Reading about 36,000 chips per epoch from Drive is too slow.
- `experiments/extract_crops.py` runs steps 1–4 once per roof and zoom. It stores the native-resolution window and the roof mask, plus a margin so augmentation can re-window.
- **Rule:** with augmentation off, the tensor built from the cache must equal, bit for bit, the tensor `serve.py` builds from the chips (a test checks this). The storage format is left to the builder.

## 6. Training (`src/fair_rooftop/train.py`, driven by `experiments/run.py` + YAML configs)

**Samples.** One item is a roof. Each time a roof is drawn, its zoom is drawn too (z19 or z20, 50/50). Val and test score each zoom separately.

**Augmentation** (`augment.py`, torch-free, training only):
- 90° rotations and flips.
- Colour jitter: brightness, contrast and saturation ±0.2, hue ±0.02.
- Window jitter: `scale` ∈ [1.4, 1.8] and a centre shift of up to ±5 % of the side, recomputed with `crop_window` on the cached margin. A jittered window is clamped to the cached area: it never reaches pixels the exported chips don't cover [builder's call].

**Class balance.** Roofs are drawn with weight ∝ 1 / √(class count). The loss is plain cross-entropy with label smoothing 0.1 [P].

**Optimiser and schedule:**
- AdamW, weight decay 0.05, layer-wise learning-rate decay 0.75 over the 12 blocks.
- Peak learning rate 2e-5 for the top block and 1e-3 for the heads.
- Cosine schedule with 1 epoch of warm-up. Mixed precision on GPU.
- Batch 64. Epoch length 20,000 roofs.
- Seed fixed and logged.

**Base run** (`configs/base.yaml`): base/train, up to 30 epochs. Early stopping on base/val with patience 5; the score is the mean of macro-F1 at z19 and at z20. Since v0.3.0 an epoch with a new lowest validation loss also counts as progress, and the warm-up does not count as waiting; `base-v2` was trained before this.

**Shipped weights:** fAIr ships the **base model** as RoofTop's starting checkpoint; mappers fine-tune from it (decided by the user, 2026-12-09). The HOT fine-tune is therefore the stand-in for a mapper's fine-tune: it shows what fine-tuning on one place gains there and loses elsewhere.

**Fine-tune** (`configs/hot_finetune.yaml`):
- Starts from the best base checkpoint and trains on hot/train for up to 10 epochs. Peak learning rates 1e-5 (backbone) and 5e-4 (heads).
- Early stopping on hot/val, using macro-F1 over the classes present in HOT.
- **Replay** (`configs/hot_finetune_replay.yaml`): each batch is 30 % base/train roofs. Run it if thatch F1 on **base/val** falls by more than 0.05 after fine-tuning. The decision uses val, not test, so base test stays an unbiased measure of forgetting [builder's call].

**Checkpoints.**
- Written to Drive under `runs/<RUN_ID>/`: `best.pt`, `last.pt` (resumable), `config.json`, `env.json` and `metrics.csv`.
- A checkpoint is never deleted before the next one is on disk with the right size (Trees rule).
- Small result files are copied into `experiments/results/<RUN_ID>/` and committed.

**Hyperparameters the fAIr fine-tune will expose** (in the adapter ticket): `training.epochs`, `training.batch_size`, `training.learning_rate` (the backbone peak) and `inference.confidence_threshold`, as fAIr requires. `params.py` holds the defaults and checks.

## 7. Evaluation (`src/fair_rooftop/evaluate.py`, `experiments/eval_sets.py`)

**Runs.** For each checkpoint (base; fine-tuned; replay if run), each test set (hot/test, base/test, test_dar, test_acc, test_ptn) and each zoom (19, 20), compute:
- macro-F1 over the classes present in that set's ground truth. A prediction into a class the set lacks still counts as an error for the true class.
- per-class precision, recall and F1, and the confusion matrix (6 × 6, plus a no-data count).
- a second "checked" score, as `docs/plan.md` asks: every roof except those the step-8 class review rejected (`clean == False`); roofs nobody reviewed are kept [V].
- for test_ptn (metal only), metal recall only.
- 95 % confidence intervals by resampling the `block` column of `labels.geojson` (z16, about 600 m; coarser than the z17 split blocks, so the intervals are slightly conservative), 1,000 draws [builder's call].

**Outputs.**
- `eval.json` for each run.
- A before/after table in `experiments/results/README.md`, produced by a script, as in Trees.

## 8. Experiments in order

1. **ONNX/CPU check** (throwaway, scratchpad, before any repo code). **Done 2026-12-10 [V]:** export, checker and parity pass (see §4). CPU on 2 threads (Intel i5-10300H laptop): 86.5 ms per roof at batch 1, 96.1 ms per roof at batch 16.
   - Export A, run `onnx.checker`.
   - Check torch against ONNX + numpy pooling.
   - Time one crop and a batch of 16 on 2 threads.
2. **Base run**, then evaluate it.
3. **Fine-tune**, then evaluate again. Run replay if thatch F1 on base/val drops by more than 0.05.
4. **Ablations if time allows:** CLS only (no mask pooling); 336 px input (24 × 24 grid).

## 9. Sprint 6 scope (ends 2026-12-13)

Decided by the user, 2026-12-09: the goal is the **base run started on Colab**.

1. ONNX/CPU check (§8 step 1).
2. Repo skeleton: `pyproject.toml`, `CLAUDE.md`, the import guard.
3. `window.py`, `preprocess.py`, `postprocess.py` (pooling), `experiments/extract_crops.py`, `dataset.py`, `augment.py`, `model.py`, `train.py`, `experiments/run.py`, `configs/base.yaml` and the Colab notebook. Each comes with its tests, written first.
4. Start the base run.

While it trains (this sprint if time allows, otherwise next): `evaluate.py` and `eval_sets.py`, `export.py` with the parity test, `serve.py`, CI, the fine-tune and replay, and the results README.

## 10. Serving (`src/fair_rooftop/serve.py`, for the later fAIr pack)

`predict_session(session, chip_folder, buildings, threshold=0.5) -> FeatureCollection`

**Inputs:**
- `chip_folder`: the `OAM-{x}-{y}-{z}.tif` chips of one request. The zoom is read from their names and must be 19 or 20, or 18 with a warning since v0.2.0.
- `buildings`: GeoJSON polygons in EPSG:4326. Features that are not polygons are skipped.
  - A polygon whose bounding box is longer than 500 m on the ground (`MAX_SIDE_M`) is not cropped, also in fine-tuning, since v0.2.1. The longest roof of the base training table is 290 m [V]; the limit itself is a choice [P].
  - A file with features but no polygon raises an error, since v0.2.1 [V]. No features, or no building on the chips, gives an empty answer.
  - A polygon whose coordinates cannot be read raises an error with its number in the file, also in fine-tuning, since v0.2.1 [V].
- For each polygon: the window, mosaic and cover steps of §5. Roofs with cover ≥ 0.9 are preprocessed and sent to the model in batches of 16. Then `pool_logits`, softmax, and the top class with its probability as `confidence`.

**Output properties:**
- `roof_material`: the class number, 0 to 5, since v0.2.0 (`2026-12-26-fair-package-design.md`), or -1 (`UNKNOWN`) for a building without an answer, since v0.3.0.
- `confidence`: the top-class probability; null when the model did not see the building.
- `osm_id`, copied from the input when it has one.

**Unknown buildings.** Since v0.3.0 every footprint that overlaps the box around the chips comes back, in the order given. HOT had asked to drop buildings without an answer [V: 2026-12-10], then asked to keep and mark them [V: HOT, 2026-12-31, https://github.com/hotosm/fAIr-models/pull/122#issuecomment-8223050203]. A building is unknown when:
- under 90 % of its footprint is imaged (confidence null).
- it is longer than `MAX_SIDE_M` (confidence null).
- its confidence is below `confidence_threshold`; the confidence stays in the output. The default is 0.50, chosen on base/val (`docs/results/2026-12-22-base-v2.md`) [V]; it goes into the STAC item [P].

**CPU budget.** The target was under 50 ms per roof on 2 threads. Measured: about 90 ms per roof on a laptop CPU [V] (94 ms through `predict_session`, crops included), so 1,000 buildings take about 1.5 minutes per request. That is acceptable for a batch job, but it misses the target. If HOT needs faster, options for the fAIr pack ticket are dynamic int8 quantisation of the ONNX graph, or ORT graph optimisation [P].

## 11. Repo layout and rules (mirrors HOTOSM-fAIr-Trees)

```
pyproject.toml                 fair-rooftop; hatchling; uv.lock; ruff (line 110, E F I UP B); Python ≥ 3.12
CLAUDE.md                      rules below
.github/workflows/ci.yml       uv sync --locked; ruff check + format --check; pytest; Python 3.12 and 3.13
src/fair_rooftop/
  params.py  window.py  preprocess.py  postprocess.py  serve.py     serving path: torch-free
  dataset.py  augment.py  evaluate.py                               torch-free
  model.py  train.py  export.py                                     torch + timm
experiments/
  configs/{base,hot_finetune,hot_finetune_replay}.yaml
  extract_crops.py  run.py  eval_sets.py  build_results_readme.py
  notebooks/colab_train.ipynb  (RUN_ID, CONFIG, REPO_SHA, GITHUB_TOKEN clone, Drive outputs)
  results/<RUN_ID>/{config,env,eval}.json, metrics.csv, README.md
tests/
  test_*.py                    offline, CPU, toy chips made in conftest
  experiments/                 tests for experiments code
  integration/                 opt-in (-m integration): timm weights, torch-vs-ONNX parity
```

**Dependencies:**
- Core: numpy, Pillow, rasterio, pyproj.
- Extra `train`: torch and timm pinned with `==`, plus onnx.
- Extra `test`: onnxruntime, pytest, ruff.
- Experiments only: pyyaml, pandas, geopandas, pyarrow.

**Rules (CLAUDE.md):**
- The serving path imports numpy, Pillow, rasterio, pyproj and the stdlib only; `tests/test_imports.py` enforces this.
- `window.py` + `preprocess.py` are the only crop implementation.
- Anything a mapper's fine-tune or serving needs lives in `src/`; one-off base-training code lives in `experiments/`.
- `src/` never imports yaml, shapely, geopandas or mlflow.
- torch and timm are pinned with `==`; rerun `pytest -m integration` after any bump.
- Docs tag claims [V], [P] or [?].

Kept from this repo rather than from Trees: `docs/plan.md` and this spec are committed, commits carry the Co-Authored-By line, and `datasets_study/` stays untouched.

**Tests (written first):**
- crop window parity with `roofstudy`
- mosaic across tile borders and with missing chips
- mask rasterisation, including sub-pixel roofs
- roof-weight grid sums
- cover and no-data
- normalisation guard (output is not 0–255)
- numpy and torch pooling agree
- cache tensor equals serving tensor
- augmentation keeps shape and the label
- metrics against hand-computed confusion matrices, absent-class handling and block bootstrap
- `plan_epoch`-style sampling is a pure function of (roofs, config, seed, epoch)
- import guard
- integration: export → onnxruntime → same top class and probabilities within 1e-4

## 12. Open questions

Answered by HOT on 2026-12-10 [V]:
- `mlm:tasks` is `classification`.
- No `no_data` class. Roofs under 90 % cover are dropped. Changed by HOT on 2026-12-31: they come back as unknown (§10).
- Low-confidence buildings are dropped. Changed by HOT on 2026-12-31, in the same way (§10).
- The Colab GPU is an L4, which the numbers in §6 assume.

Settled on 2026-12-24: the default `confidence_threshold` is 0.50, chosen on base/val.

## 13. Left to the builder

- The training-cache format and sharding.
- Data-loader worker count.
- The exact layer-decay grouping code.
- Logging (MLflow is optional and lives in `experiments/` only).
- The toy-chip generator for tests.
