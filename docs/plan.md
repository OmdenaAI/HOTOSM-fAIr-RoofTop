# RoofTop Base Model — fAIr Model Plan

Draft v1 · Dec 9, 2026 · @Omar · Status: for HOT sign-off

## Summary

RoofTop classifies the **roof material of each existing building footprint** into six classes: metal, concrete, tiles, thatch, sheeting, other. fAIr gives the model building polygons and imagery; the model returns the same polygons with a material attribute. The training data mixes four open sources with HOT's own guru set: a base model is trained without HOT, then fine-tuned on HOT, and both are tested on cities they never saw. The weights will be **CC-BY-SA-4.0** (Nacala imagery). The model choice is the next step and is not part of this document.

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
| Output | The same polygons, each with `roof_material` (one of the six classes) and a confidence |
| Imagery | Web-Mercator XYZ tiles, 256 px, zoom 19 and 20 (about 30 and 15 cm per pixel) |
| Unknown or mixed tags | Not a class: those buildings are left out of training and scoring |

## Classes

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
| Open Cities: Accra, Port-au-Prince | Ghana, Haiti | CC-BY-4.0 | all / metal only | **Test only** |
| Bonn, RoofNet | Germany / global | NC imagery | — | Excluded (NC, satellite) |
| Caribbean (DrivenData, GFDRR) | Caribbean | Competition terms / unreleased | — | Excluded |

There is no separate pretraining dataset: the **base set** plays that role (only the weights reach fAIr), and **HOT's guru set** is the fAIr fine-tuning and test data. The full comparison is in `data/dataset_selection_discussion.md`.

**Label cleaning:** Kakuma outlines that sit on empty ground are dropped (step-7 filter, 2,249 of 11,001). Dar tiles and concrete were checked by eye and filtered to about 90% precision (step 8). Port-au-Prince was checked by eye: 92% of judged roofs are metal (step 8b).

## Training data (fAIr layout)

Chips are `<group>/<split>/oam/OAM-{x}-{y}-{z}.tif` with `osm/labels.geojson`. Metal is capped at 3,000 roofs per source. Base and HOT are split **by area** (z17 blocks, about 300 m) into 75 / 10 / 15 per class, so neighbouring roofs never fall in two splits.

| Group | Train | Val | Test | Use |
|---|--:|--:|--:|---|
| base | ~18,800 | ~2,300 | ~3,500 | Base model |
| hot | ~3,400 | ~450 | ~690 | Fine-tuning, HOT test |
| test_dar / test_acc / test_ptn | — | — | ~4,300 / 3,470 / 1,206 | Unseen cities |

About 36,000 chips (~0.9 GB). Final counts follow the last export run.

## Evaluation plan

- **Main metric:** macro-F1 over the six classes, plus per-class F1 and the confusion matrix.
- **Before and after fine-tuning**, on: HOT test, base test (has thatch: measures forgetting), and the unseen cities Dar, Accra and Port-au-Prince.
- Dar tiles and concrete are also scored on their filter-checked roofs only. Port-au-Prince is metal only, so only metal recall is reported there.
- If fine-tuning makes thatch worse, replay base data during fine-tuning.

## Risks and open points

- **Classes tied to one place:** thatch is Nacala and Kakuma, sheeting is almost all Kakuma, "other" is 90% Nacala. Scores on new regions may be lower; the unseen-city tests show it.
- **Small classes:** about 660 concrete, 930 tiles and 740 sheeting roofs in base train.
- **Label noise** in Open Cities tags (Dar, Accra): used only as filtered subsets or as hard tests.
- **Next:** choose the model, build pre/post-processing, baseline run, STAC item, toy dataset for CI.
