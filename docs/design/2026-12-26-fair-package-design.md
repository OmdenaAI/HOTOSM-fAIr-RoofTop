# RoofTop in fAIr: package design (2026-12-26)

Approved by the user on 2026-12-26, with their working rules (below). [V] verified, [P] proposed, [?] unknown.

## Why

Mappers should be able to run `base-v2` in fAIr and fine-tune it on their own area. Sprint 7, tickets 5 and 6.

## Goals and non-goals

- **Goal:** a pull request to `hotosm/fAIr-models` that adds `models/dinov2_roof_material/`, passes HOT's checks, and
  whose default fine-tune clearly beats `base-v2` on held-out roofs of a new area.
- **Not in scope:** new base weights, new classes, finding buildings (the model grades footprints it is given).
- **Failure even if CI passes:** a default view where the answers look wrong, a fine-tune that makes an area worse,
  or fine-tuning code that lives in the fAIr folder instead of this library.

## Approaches

1. **Thin folder over a tagged library release (chosen).** Same shape as our Trees model. Costs a library release first.
2. **Copy the crop and training code into the fAIr folder.** One pull request, but two crop implementations, which
   `CLAUDE.md` forbids.
3. **Prediction only.** Fastest, but mappers could not fine-tune, which is the point.

## The user's rules for this work

- Start from the latest `develop`; copy the closest model (`dinov3_damage`), keeping its file and step names.
- Thin package: no default, limit or check defined twice; nothing rebuilt that fAIr has; every training setting is
  passed through to the library.
- Release the library first, then pin its tag. `FAIR_PY_OPS_VERSION=0.8.3`, as the other models.
- At most 10 settings, each clear to a mapper; the maximum values run together on a T4.
- The STAC item matches the code: every output, default and description.
- Split by area. Base and fine-tuned models are scored on the same held-out roofs. An empty validation set is a clear
  error.
- The default area is one the model trained on and does well in. The fine-tune area is one it never trained on, taken
  from the HOT experiments.
- Look at the map as a mapper would; measure serving time early (CI stops at 600 s).
- Run every check, review with HOT's `review-model` skill, fill in the whole template, tick only what was run.

## Library (this repo, released as v0.2.0)

- **Output:** `roof_material` becomes the class number 0 to 5 instead of text. fAIr's map colours only numeric classes;
  the names and colours are in the STAC item. This replaces the text output in `docs/plan.md`.
- **Zooms:** serving accepts z18 with a warning, because CI's smoke test runs there. Training zooms stay 19 and 20.
- **Single-zoom fine-tuning** from a chip folder and labelled footprints. A fAIr dataset has one zoom.
- **Split:** whole z18 blocks (about 150 m), the split of the small-area experiments. A training roof whose crop reaches
  a validation chip is dropped.
- **Base weights are scored first** and returned when no epoch beats them. Validation loss is recorded per epoch.
- **Recipe:** `experiments/configs/small-area.yaml`. Only epochs, batch size, learning rate and validation share are
  settings; the backbone's rate stays 1/30 of the head's.

## fAIr folder

- **Default view and sample: Nacala, Mozambique**, 40.69439, -14.52011, zoom 19 (19 to 20), OpenAerialMap photo of
  2021-10-27 (CC BY-SA 4.0). [V] `base-v2` trained on 8,215 roofs in Nacala and is right on 94.1 % (z19) and 94.8 % (z20)
  of 1,375 held-out ones. [V] Run as try-now would: 397 of 481 buildings answered in 50 s (2 threads, other runs going),
  311 of the 369 with an OSM material tag agree (84 %). Most of this view is training data, so it is a demonstration,
  not a score.
  - Not Stellenbosch: never trained on, 74.7 % right.
  - Not Kakuma: 96 to 98 % right, but many OSM outlines there are on empty ground in the photo.
- **Footprints:** `buildings_geojson_uri`, else `fair.osm.fetch_osm` with `building=*`.
- **Settings (6):**

| Key | Default | Range |
|---|---|---|
| `training.epochs` | 10 | 1 to 50 [V] |
| `training.batch_size` | 64 | 1 to 128 [V] |
| `training.learning_rate` | 3e-4 | 1e-5 to 1e-3 [V] |
| `training.val_ratio` | 0.2 | 0.1 to 0.5 [V] |
| `inference.confidence_threshold` | 0.5 | 0 to 1 |
| `inference.buildings_geojson_uri` | "" | - |

  [V] for the training ranges means: the four highest values ran together on a T4, on one area, and stopped early after
  8 epochs (`docs/results/2026-12-26-one-zoom.md`). The lowest values were not tried.

- **Scores in the item:** all 3,201 base test roofs at z19: accuracy 0.930, macro-F1 0.890. The README also gives the
  score without the 119 roofs the label review rejected (0.957, 0.940) and says why. My call: the plain score needs no
  explanation.
- **Metrics:** `accuracy` and `macro_f1`. Per-class F1 is logged only for classes the held-out roofs have, because a
  0 for an absent class would read as a failure. My call.
- **Fine-tune example:** nairobi-3, one of the six HOT patches, chosen from the single-zoom rerun
  (`docs/results/2026-12-26-one-zoom.md`).
- **`splits.geojson`:** the z17 blocks of base train, val and test. [V] 456 blocks, none in two splits.

## Licences [V]

| Part | Licence |
|---|---|
| Library code | MIT |
| DINOv2 ViT-S/14 weights | Apache-2.0 |
| Kakuma, Kampala, Monrovia | CC-BY-4.0 |
| Nacala | CC-BY-SA-4.0 |
| Dar es Salaam scenes | ODbL-1.0 |
| `base-v2` weights | CC-BY-SA-4.0 |

OSM labels are ODbL; the README says so next to the sample and the fine-tune example.

## Risks

- [V] CI's serving test asks for 2,809 buildings at z18. Timed on 304 of them (laptop, 2 threads): 99 ms per building in
  the model, 4 ms to crop, so about 276 s of the 600 s limit, before the OSM download. A CI machine at less than half
  this speed would fail. Timed again in the container.
- [V] One zoom is enough: all 18 runs at zoom 19 (six areas, three seeds, some with the same split) beat `base-v2` on a
  Colab T4. The gain on the town's test roofs is clear in three areas only (`docs/results/2026-12-26-one-zoom.md`).
