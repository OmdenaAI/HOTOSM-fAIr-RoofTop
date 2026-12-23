# Datasets study: how distinguishable are the roof classes?

This is step 2 of the class-selection plan agreed with HOT:

1. Find the most common classes across the datasets (done: class-distribution survey).
2. **Study the class distribution and the samples, visually and statistically, to see how
   distinguishable the classes are.** This folder.
3. Reduce the problem to 4 or 5 classes and group the minor ones into "other", keeping the
   classes humanitarian work needs.

Run it on Colab with [`notebooks/datasets_study_colab.ipynb`](notebooks/datasets_study_colab.ipynb).
Outputs go to Google Drive.

## Sources

| Dataset | Labels | Imagery used for the crops |
|---|---|---|
| HOT `fAIr-guru-td-roof-type` | OSM `roof:material`, from the dataset's `labels.parquet` (Hugging Face) | OpenAerialMap XYZ tiles, as fAIr serves them |
| Open Cities AI Challenge (Dar, Accra, Kampala, Monrovia, Pointe-Noire) | OSM `roof:material` / `building:roof` in the challenge label files (source.coop) | The challenge GeoTIFFs, read remotely and warped to the XYZ grid |
| Nacala-Roof-Material | Authors' checked label (`mater_id`) in the dataset archives (ERDA) | The dataset's GeoTIFFs, only the ones needed are downloaded |
| KakumaAerial | OSM `roof:material` in the Zenodo labels file | OpenAerialMap XYZ tiles of the Nov 2022 flights |

Raw tag values are merged into study classes in [`roofstudy/taxonomy.py`](roofstudy/taxonomy.py).
Small classes such as wood are kept on purpose: step 2 decides what to merge.

## How a roof is studied

- **Same view as fAIr.** Each roof is cut from Web-Mercator pixels at zoom 19 (about 30 cm) and
  zoom 20 (about 15 cm). OAM sources come as served; GeoTIFF sources are resampled
  nearest-neighbour from overviews and JPEG q85 round-tripped, close to HOT's TiTiler.
- **Similar neighbourhoods.** Every roof gets a block id, the XYZ z16 tile (about 600 m). The sample
  favours blocks that hold several classes, and every cross-validation keeps a block in one fold.
- **Features.**
  - Hand-crafted, on roof pixels only: colour (CIELAB, HSV), texture (LBP, GLCM, edges), shape
    (area, compactness, elongation).
  - DINOv2-base embeddings (frozen, Apache-2.0), pooled over the roof's patches.

## What the analysis reports (`05_analyze.py`)

| Output | Question it answers |
|---|---|
| PCA, t-SNE, UMAP, coloured by class **and** by dataset | Do roofs group by material, or by where they came from? |
| Linear probe: per-class F1, macro-F1, confusion matrix | Which classes can a simple model already tell apart? |
| Pairwise class AUC, all datasets pooled | Which pairs are hard? Can be inflated by the source |
| Per-class F1 and pairwise AUC inside each dataset | Same questions with the source held fixed; the merge hints use this |
| Class-centroid dendrogram | Which classes sit close together? |
| Dataset identity within a class | Is "thatch" really "Nacala"? (shortcut risk) |
| Train on dataset A, test on B | Does a class carry over to a new place? |
| Silhouette by class vs by dataset | Is the source a stronger signal than the material? |
| KS statistic D on hand-crafted features | Which single feature separates two classes; how far the same class shifts between datasets |

Read `results/z19/summary.md` first. Its hints use starting thresholds
(AUC < 0.80, probe F1 < 0.50) that are judgement calls, not standards.

## Running locally

```bash
cd datasets_study
pip install -e ".[dino,umap]"
python scripts/01_build_roof_index.py --out ./out
python scripts/02_sample_roofs.py --out ./out
python scripts/03_render_crops.py --out ./out --cache ./cache --limit 200   # quick test
python scripts/04_extract_features.py --out ./out
python scripts/05_analyze.py --out ./out --zoom 19
python scripts/06_contact_sheets.py --out ./out --zoom 19
python scripts/07_audit_outlines.py --out ./out --cache ./cache --dataset kakuma   # then label, then --summarise
python scripts/08_audit_class.py --out ./out --cache ./cache --dataset oc_dar --cls tiles   # then label, then --summarise
python scripts/08_audit_class.py --out ./out --cache ./cache --dataset kakuma --cls thatch   # and --cls sheeting
python scripts/09_build_training_set.py --out ./out --stage plan      # then --stage export, then --stage finish
python -m pytest tests                                                  # class mapping and split rules
```

## Outline audit (`07_audit_outlines.py`)

Kakuma's OSM outlines (2024) are newer than its imagery (2022), so some sit on bare ground. The audit
scores every outline of a dataset against the ground around it (colour difference, edge strength, and
whether a building sits one or two roof widths away), and draws a random sample on numbered review
sheets. Label those in `review_labels.csv` (present / shifted / empty / unclear) and rerun with
`--summarise` for the empty share with a 95% interval, how well each score finds empty outlines, and
`flags.csv`: a per-roof flag from a model on the scores, cut to keep 95% of the good outlines.
The 235 Kakuma labels from the first audit (zoom 20, seed 0) are in `labels/kakuma_review_labels.csv`;
copy them into the audit folder to reuse them.

## Class audit (`08_audit_class.py`)

Dar es Salaam's labels are noisy, but most tiles roofs come from Dar. This step keeps a clean
subset of one class of one dataset. It renders every roof of `--dataset`/`--cls`, embeds it with
frozen DINOv2, and draws a random sample on numbered review sheets (the sample is rendered first, so
it can be judged while the rest renders). Write what each sampled roof really is into
`review_labels.csv` (for example tiles / metal / concrete / empty / unclear) and rerun with
`--summarise`. It reports each label's share with a 95% interval, fits a logistic filter on the
embeddings (cross-validated by z16 block), cuts it where the kept roofs reach `--precision`
(default 90% really `--cls`), and writes `keep.csv` with a probability and a keep flag per roof.
Judged roofs keep the reviewer's verdict.

**Kakuma thatch and sheeting (2026-12-21).** base-v1 predicted about 40% of Kakuma's test thatch as
sheeting, and on contact sheets most of those roofs look like smooth white or grey plastic domes, not
textured thatch: the OSM tag (2024) often names what is under a plastic cover, or what the hut was
before. Both classes are audited (`--dataset kakuma --cls thatch`, `--cls sheeting`) with one rule:
**a roof is the material seen from above** (plastic over thatch is sheeting), since that is all the
model sees.

When the dataset has step-7 outline flags (`results/audit_<dataset>/flags.csv`), flagged roofs are left
out of the judged shares and the filter fit: they never reach training, and empty outlines would
otherwise set the cut. The first run (zoom 20, seed 0) was judged by Claude from the review sheets
(labels thatch / sheeting / metal / empty / unclear), not by a person; the labels are in
`labels/kakuma_thatch_review_labels.csv` and `labels/kakuma_sheeting_review_labels.csv`. Copy them into
the audit folders to reuse them. The filters they gave are in `labels/kakuma_thatch_keep.csv` and
`labels/kakuma_sheeting_keep.csv`: copy each to `results/audit_kakuma_<class>/keep.csv` before step 9 to
skip step 8. Results on roofs that pass step 7:

- [V] **Thatch:** 79 of 136 judged roofs (58%) are thatch, 40 are sheeting. The filter separates them
  only moderately (AUC 0.75) and no cut reaches 90%, so thatch runs with `--precision 0.8`: about 233
  of 1,049 roofs kept, 80% thatch. Kakuma thatch is a small share of all thatch (Nacala has most).
- [V] **Sheeting:** 107 of 124 judged roofs (86%) are sheeting; the filter is sharp (AUC 0.98) and the
  default 90% cut keeps about 885 of 996 with no judged sheeting lost.

```
python scripts/08_audit_class.py --out ./out --cache ./cache --dataset kakuma --cls thatch      # then label
python scripts/08_audit_class.py --out ./out --dataset kakuma --cls thatch --summarise --precision 0.8
python scripts/08_audit_class.py --out ./out --cache ./cache --dataset kakuma --cls sheeting    # then label
python scripts/08_audit_class.py --out ./out --dataset kakuma --cls sheeting --summarise
```

**Nacala, no filter (2026-12-22).** base-v1 confused metal and "other" mostly in Nacala. Claude looked at the
first 60 review roofs of asbestos, no_roof and metal (by eye, no labels file): about 92-95% of each look
right, so a filter would mainly lose rare "other" roofs and none is used. [V] The confusion is asbestos
read as metal (33 of 167 test and val asbestos roofs at z20, against 3 of 260 no_roof). In the other
direction, many "metal" roofs read as other are walls without a roof, so there the label is wrong.

## Training set (`09_build_training_set.py`)

Builds the training set in fAIr's dataset layout (RGB GeoTIFF chips `OAM-{x}-{y}-{z}.tif` in `oam/`,
building outlines with their class in `osm/labels.geojson`) for per-building classification. The
rules are the decisions in `data/class_mapping.md` (2026-12-08), implemented in `roofstudy/trainset.py`:

- **Classes:** metal, concrete, tiles, thatch, sheeting, other, mapped from raw tags by
  `roofstudy/class_map.csv` (`taxonomy.final_class`). Unknown and mixed-class tags are left out.
- **Groups:** `base` = Nacala, Kakuma (step-7 flagged outlines dropped), Kampala, Monrovia, and the
  step-8 filter-kept roofs of five Dar scenes (63c3f9, 385a0e, 24a7d8, f883a0, 0a4c40; their other
  roofs are not used). `hot` = HOT's guru set, kept apart for the fine-tuning experiment.
  `test_dar` (the other Dar scenes), `test_acc` and `test_ptn` are test-only.
- **Splits:** `base` and `hot` are split by z17 block (about 300 m) into train / val / test
  (75 / 10 / 15 % of every class of every source; blocks are assigned largest first to the split that
  brings the shares closest to target), so neighbouring buildings never sit on both sides. A block has
  one split for every source, and blocks holding a test-only roof are test. Where those blocks alone
  exceed 15% of a class (Dar tiles and concrete), train and val split the rest 75 : 10. A roof whose crop window
  (times 1.25, the training context) reaches a block of another split is dropped ("crop window reaches
  a block in another split"), so no imagery is shared across splits.
- **Metal** is capped at 3,000 roofs per source and group (`--metal-cap`).
- **Chips:** every 256 px tile at z19 and z20 that a roof's context window touches: the crop window
  (1.6 x the roof, at least 24 m) times 1.25, the imagery training reads around each crop. Roofs whose imagery covers less than 90% of the roof at any zoom are dropped at the
  finish stage. `labels.geojson` keeps `clean` (the step-8 verdict, where a roof was audited), so test
  scores for Dar tiles and concrete can use only the clean roofs.
- **Step-8 rejects** (`clean` is False) are dropped from train and val ("rejected by the class review
  (step 8)"), so training and early stopping see only labels the review kept. Test keeps them with
  `clean` = False, so evaluation can score all roofs and the checked subset.

Run `--stage plan` first and read `training_set/plan.md` (roofs and chips per group and split, Drive
size), then `--stage export` (long; resumes by block and re-renders any chip missing from Drive; `--redo nacala` deletes and re-renders every block with a roof from that dataset), then `--stage finish`.

## Sample dataset (`10_build_sample.py`)

fAIr ships one small sample per model (`models/<model>/sample/`): chips filling a rectangle of tiles at
one zoom, packed as one COG (`image.tif`), labels as `labels.parquet`, and a dataset STAC item. fAIr's
CI needs at least 25 chips and at most 5 MB. The sample is cut from HOT's guru roof-type set: a 5 x 6
block of z19 tiles in Stellenbosch with all five classes HOT has (no thatch), 1,174 buildings. HOT's
labels are cut at tile edges, so each OSM building's pieces are merged back into one polygon.

```bash
PYTHONPATH=<fAIr-models checkout> python scripts/10_build_sample.py --hot <fAIr-guru-td-roof-type> --out ../sample --pack
```

The packed result is in `sample/` at the repo root. It passes fAIr's checks: `validate_item`, the STAC
schemas, 30 chips, 1.1 MB, and every label maps to a model class with `adapt_features`.

## Output layout

```text
<out>/
  label_cache/          downloaded label files
  index/                roofs.parquet, class_counts.csv, sample.parquet, sample_counts.csv
  crops/z19, crops/z20  part-NNNN.parquet (PNG crop + roof mask per roof), failures.csv
  features/             z19_handcrafted.parquet, z19_dino.npz, ...
  results/z19, z20      summary.md, <feature set>/*.png|csv, ks_*.csv, contact_sheets/
  results/audit_kakuma  scores.csv, review_NN.jpg, review_ids.csv, review_labels.csv, summary.md
  results/audit_kakuma_thatch, audit_kakuma_sheeting  as audit_oc_dar_tiles
  results/audit_oc_dar_tiles  embeddings.npz, review_NN.jpg, review_ids.csv, review_labels.csv, summary.md, keep.csv
  training_set/         roofs_final.parquet, plan.md, summary.md, contact_sheets/<class>/, parts/ (export progress)
  training_set/<group>/<split>/oam/OAM-{x}-{y}-{z}.tif, .../osm/labels.geojson
```

## Licences

The crops are derived from CC-BY-4.0 and CC-BY-SA-4.0 imagery (Nacala). They stay in your Drive for
analysis and are not redistributed.
