# RoofTop Base Model — fAIr Model Plan

v2 · Dec 9, 2026 · @Omar · Status: v1 sections agreed with HOT; the Model section is proposed

## Summary

RoofTop classifies the **roof material of each existing building footprint** into six classes: metal, concrete, tiles, thatch, sheeting, other. fAIr gives the model building polygons and imagery; the model returns the same polygons with a material attribute. The training data mixes four open sources with HOT's own guru set: a base model is trained without HOT, then fine-tuned on HOT, and both are tested on cities they never saw. The weights will be **CC-BY-SA-4.0** (Nacala imagery). The proposed model is a **DINOv2 ViT-S/14** (Apache-2.0) fine-tuned on each roof's crop, with the roof mask used to pool the image features (see Model).

## HOT notes and decisions

- **Task:** one material per building, not a pixel map. Roof shape is out of scope (decided 2026-12-08).
- **Use case:** general humanitarian mapping, so every class counts equally (macro-F1).
- **Classes:** asbestos and no-roof are not classes of their own (too few, almost all from one source). They go to "other" with wood and the rare materials.
- **Training scheme (HOT engineer):** train a base model without HOT's data, fine-tune on HOT, and test before and after fine-tuning on areas the model never saw. HOT's data has no thatch, so forgetting is measured on a multi-source test that has thatch.
- **Licence:** CC-BY-SA-4.0 weights are acceptable; no non-commercial (NC) source is used.

## Task definition and output contract

| Item | Value |
|---|---|
| fAIr task type | Classification of existing geometries with attributes |
| Input | Building polygons (from OSM or a fAIr building model) and the imagery tiles under them |
| Output | The same polygons, each with `roof_material` (the class number, 0 to 5) and a confidence |
| Imagery | Web-Mercator XYZ tiles, 256 px, zoom 19 and 20 (about 30 and 15 cm per pixel); prediction also accepts zoom 18, with a warning |
| Unknown or mixed tags | Not a class: those buildings are left out of training and scoring |

## Classes

Class numbers in the output: metal 0, concrete 1, tiles 2, thatch 3, sheeting 4, other 5.

| Class | Merged OSM `roof:material` values |
|---|---|
| metal | metal, metal_sheet, cgi, corrugated iron, iron sheets, aluminium, … |
| concrete | concrete, cement |
| tiles | roof_tiles, tiles, clay_tiles, ceramic |
| thatch | thatch, grass |
| sheeting | plastic, canvas, fabric, nylon_paper, polythene |
| other | wood, asbestos, eternit, no roof, under construction, asphalt, glass, slate, … |

The full mapping (96 values) is `datasets_study/roofstudy/class_map.csv`.

## Datasets: candidates and choice

| Dataset | Region | Licence | Classes it brings | Decision |
|---|---|---|---|---|
| HOT guru roof-type | Stellenbosch (ZA), Nairobi (KE) | CC-BY-4.0 imagery, ODbL labels | metal, concrete, tiles, sheeting | **Fine-tuning set** (own train/val/test) |
| Nacala (drone) | Mozambique | CC-BY-SA-4.0 imagery | thatch, metal, asbestos, no roof | **Base** — largest thatch source |
| KakumaAerial | Kenya (refugee camp) | CC-BY-4.0 | metal, thatch, plastic sheeting | **Base** — only real sheeting source; ~20% bad outlines filtered out |
| Open Cities: Kampala, Monrovia | Uganda, Liberia | CC-BY-4.0 | mostly metal, some tiles | **Base** |
| Open Cities: Dar es Salaam | Tanzania | CC-BY-4.0 / ODbL | tiles, concrete (noisy labels) | **Base:** filtered tiles and concrete of 5 scenes. **Rest: test only** |
| Open Cities: Accra, Pointe-Noire | Ghana, Congo | CC-BY-4.0 | all / metal only | **Test only** |
| Bonn, RoofNet | Germany / global | NC imagery | — | Excluded (NC, satellite) |
| Caribbean (DrivenData, GFDRR) | Caribbean | Competition terms / unreleased | — | Excluded |

There is no separate pretraining dataset: the **base set** plays that role (only the weights reach fAIr), and **HOT's guru set** is the fAIr fine-tuning and test data. The full comparison is in `data/dataset_selection_discussion.md`.

**Label cleaning:** Kakuma outlines that sit on empty ground are dropped (step-7 filter, 2,249 of 11,001). Dar tiles and concrete were checked by eye and filtered to about 90% precision (step 8). Kakuma thatch and sheeting were filtered the same way, thatch to about 80%, with the rule that a roof is the material seen from above. Pointe-Noire was checked by eye: 92% of judged roofs are metal (step 8b).

## Training data (fAIr layout)

Chips are `<group>/<split>/oam/OAM-{x}-{y}-{z}.tif` with `osm/labels.geojson`. Metal is capped at 3,000 roofs per source. Base and HOT are split **by area** (z17 blocks, about 300 m) into 75 / 10 / 15 per class, so neighbouring roofs never fall in two splits.

| Group | Train | Val | Test | Use |
|---|--:|--:|--:|---|
| base | 16,818 | 1,639 | 3,201 | Base model |
| hot | 3,209 | 386 | 553 | Fine-tuning, HOT test |
| test_dar / test_acc / test_ptn | — | — | 4,329 / 3,470 / 1,206 | Unseen cities |

34,811 roofs on 34,568 chips (export of 2026-12-22). Results of the models trained on it: `docs/results/2026-12-22-base-v2.md`.

## Evaluation plan

- **Main metric:** macro-F1 over the six classes, plus per-class F1 and the confusion matrix.
- **Before and after fine-tuning**, on: HOT test, base test (has thatch: measures forgetting), the unseen cities Accra and Pointe-Noire, and the Dar scenes not used in training (Dar is not fully unseen: 5 of its scenes are in base).
- Every set is also scored without the roofs the step-8 class review rejected ("checked"). Pointe-Noire is metal only, so only metal recall is reported there.
- If fine-tuning makes thatch worse, replay base data during fine-tuning.

## Model (proposed)

**Choice: DINOv2 ViT-S/14 with registers** (timm `vit_small_patch14_reg4_dinov2`, Apache-2.0, 22 M parameters), fully fine-tuned. A linear head reads the image token and the image features under the roof mask. The engineering design is in `docs/design/2026-12-09-rooftop-model-design.md`.

### Candidates

| | Backbone | Licence of weights | Size, CPU cost at 224 px | Decision |
|---|---|---|---|---|
| **A** | **DINOv2 ViT-S/14 reg** | Apache-2.0 | 22 M, ~6 GFLOPs [P] | **Chosen** |
| B | DINOv2 ViT-B/14 | Apache-2.0 | 86 M, ~23 GFLOPs, ~350 MB ONNX [P] | ~4× the CPU cost of A for a gain no paper shows on this task |
| C | ConvNeXt-Tiny v1 | MIT code, ImageNet-1k weights | 28 M, ~4.5 GFLOPs [P] | Strong at 30–50 cm in one study; needs HOT to accept ImageNet-trained weights |
| D | EfficientNet-B0 / ResNet-50 | BSD-3 code, ImageNet weights | 5–25 M | Cheap baseline only |
| — | DINOv3, ConvNeXt V2, SegFormer, YOLO | DINOv3 Licence, CC-BY-NC, NVIDIA NC, AGPL | — | Excluded by licence |
| — | SatlasPretrain, Clay, RemoteCLIP | ODC-BY (to ask), ViT-L size, CC-BY-NC data | — | Not used: frozen remote-sensing models scored below fine-tuned general ones |

### Evidence

| Source | Setting | Result |
|---|---|---|
| Our dataset study (frozen DINOv2-base, roof-masked pooling, 8 classes) | z20 / z19, 6,399 roofs, area-grouped CV | macro-F1 0.66 / 0.63; handcrafted features 0.53 / 0.50 |
| [Building inspection, 2026](https://arxiv.org/html/2605.26381) | DINOv2-S, 7 roof materials, aerial/satellite | mAP: frozen 0.548, **fine-tuned 0.729**; ResNet-50 0.721; 518 px input +1.9 over 224 px |
| [Nacala-Roof-Material, 2024](https://arxiv.org/html/2406.04949) | Frozen DINOv2-base + roof-masked pooling, drone | CV F1 0.770 |
| [Saint Vincent and the Grenadines, 2025](https://arxiv.org/html/2509.18182v1) | 32–54 cm, 4 classes | macro-F1: ConvNeXt-S 0.822, ViT-B 0.818; frozen remote-sensing models 0.60–0.70 |
| [Tingzon et al., 2023](https://arxiv.org/html/2312.10306) | Caribbean aerial, CNNs | F1 88–92 % in-domain, **64 % on an unseen island** |

The scores use different classes, pixel sizes and metrics: read them for trends. Fine-tuning beats a frozen backbone by a wide margin, a small DINOv2 matches a ResNet-50, and every study loses a lot on unseen regions.

### Input design

- **Crop:** the same window as the training set: a square around the roof, 1.6× its longest side and at least 24 m, cut from the chips and resized to 224 px. The roof sits in the centre with its surroundings visible.
- **Mask:** the roof polygon is drawn on the same window and reduced to the 16 × 16 grid of image patches. The model returns a score per patch; the scores under the roof are averaged with the image token's score. fAIr's 3-band input rule holds: the mask is applied after the model, in plain numpy.
- **Zoom:** each training roof has a z19 and a z20 crop of the same ground area; each epoch uses one of them at random. Every test is scored at both zooms. A fAIr request has one zoom: z20 recommended, z19 the lowest the model was trained on. Prediction also accepts z18, with a warning, because fAIr's CI test runs there. A mapper's fine-tune uses the one zoom of its dataset, z19 or z20.
- **Missing imagery:** a roof with imagery over less than 90 % of its footprint comes back as unknown (-1), the same way low-confidence buildings do. Unknown is not a class of the model.

### Output

Each input polygon comes back with `roof_material` (the class number, see Classes; fAIr's map colours only numbers), `confidence` (0–1) and `osm_id` when the input has it. Buildings below the confidence threshold, under 90 % imaged or longer than 500 m come back as unknown: `roof_material` is -1 (HOT's decision of 2026-12-31). The model declares `mlm:tasks: classification`. Polygons come from a GeoJSON the user gives, or from OSM buildings in the area, as in fAIr's building-damage model.

### Training

1. **Base:** this is the checkpoint fAIr ships; mappers fine-tune from it. Trained on base train, stopped on base val (mean macro-F1 of z19 and z20). Classes are sampled toward balance because concrete, tiles and sheeting are small.
2. **Fine-tune:** from the base weights, on HOT train, stopped on HOT val. If thatch F1 on base **val** falls by more than 0.05, fine-tune again with base roofs mixed in (replay). The decision uses val so that base test stays an unbiased measure of forgetting.
3. **Ablations if time allows:** image token only (no mask), and 336 px input.

**Settings in fAIr:** a mapper can change six: epochs, batch size, learning rate, validation share, confidence threshold and the footprints to use. Their defaults and ranges are in `docs/design/2026-12-26-fair-package-design.md`; the four training ranges are [V]: their highest values ran together on a T4, on one area, and stopped early after 8 epochs (`docs/results/2026-12-26-one-zoom.md`).

## Risks and open points

- **Classes tied to one place:** thatch is Nacala and Kakuma, sheeting is almost all Kakuma, "other" is 90% Nacala. Scores on new regions may be lower; the unseen-city tests show it.
- **Small classes:** about 660 concrete, 930 tiles and 740 sheeting roofs in base train.
- **Label noise** in Open Cities tags (Dar, Accra): used only as filtered subsets or as hard tests.
- **HOT's answers (2026-12-10):** the task type is `classification`; training runs on a Colab L4. The threshold is 0.50, set on base val (2026-12-24).
- **Unknown buildings (2026-12-31):** HOT first asked to drop buildings without an answer and to have no "no data" class (2026-12-10). In the review of the fAIr package it asked for the opposite: keep every footprint and mark these ([comment](https://github.com/hotosm/fAIr-models/pull/122#issuecomment-8223050203)).
- **No paper tests DINOv2 on 15–30 cm African roofs:** the model's real score is unknown until the base run.
- **Locked (2026-12-24):** `base-v2` is the model fAIr ships (`docs/results/2026-12-22-base-v2.md`).
- **Small-area fine-tune (2026-12-24):** about 250 roofs of one neighbourhood are enough to beat `base-v2` there, in six areas out of six (`docs/results/2026-12-24-small-area.md`). One zoom is enough for it, as in a fAIr dataset (tested at zoom 19 only), though the gain on the town's test roofs is clear in three of the six areas only (2026-12-26, `docs/results/2026-12-26-one-zoom.md`).
- **Next:** the fAIr model folder, which installs this library from its tag `v0.2.1` and uses the public `base-v2` weights on Hugging Face (pipeline, Dockerfile, STAC item, README, tests, sample).
