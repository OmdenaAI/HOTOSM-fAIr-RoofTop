# Datasets study: how distinguishable are the roof classes?

This is step 2 of the class-selection plan agreed with HOT:

1. Find the most common classes across the datasets (done: class-distribution survey).
2. **Study the class distribution and the samples, visually and statistically, to see how
   distinguishable the classes are.** This folder.
3. Reduce the problem to 4 or 5 classes and group the minor ones into "other", keeping the
   classes humanitarian work needs.

Run it on Colab with [`notebooks/datasets_study_colab.ipynb`](../notebooks/datasets_study_colab.ipynb).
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

## Output layout

```text
<out>/
  label_cache/          downloaded label files
  index/                roofs.parquet, class_counts.csv, sample.parquet, sample_counts.csv
  crops/z19, crops/z20  part-NNNN.parquet (PNG crop + roof mask per roof), failures.csv
  features/             z19_handcrafted.parquet, z19_dino.npz, ...
  results/z19, z20      summary.md, <feature set>/*.png|csv, ks_*.csv, contact_sheets/
  results/audit_kakuma  scores.csv, review_NN.jpg, review_ids.csv, review_labels.csv, summary.md
  results/audit_oc_dar_tiles  embeddings.npz, review_NN.jpg, review_ids.csv, review_labels.csv, summary.md, keep.csv
```

## Licences

The crops are derived from CC-BY-4.0 and CC-BY-SA-4.0 imagery (Nacala). They stay in your Drive for
analysis and are not redistributed.
