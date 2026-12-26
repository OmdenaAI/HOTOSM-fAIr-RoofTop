# Fine-tuning on a small area, and serving with the real weights (2026-12-24)

Two checks before the fAIr pull request, run on one Colab L4 at commit `915e6ec` (the serving check at
`3ca1876`, same serving code). Outputs are on Drive in `fAIr-RoofTop/small_area/`; `runs/` was only read. All
numbers are measured [V].

The repeat at one zoom, as fAIr will run it: [`2026-12-26-one-zoom.md`](2026-12-26-one-zoom.md).

## Does a small fine-tune beat `base-v2`?

**Yes, in all six areas.** fAIr asks for this: a fine-tune on labels of one area must beat the base model on
held-out labels of that area.

- **Areas:** three compact patches in each HOT town, 312 to 335 labelled roofs each, a fifth of them held out as
  val. In the 2026-12-09 roof table such patches are about 0.5 to 0.9 km across.
- **Recipe:** `experiments/configs/small-area.yaml`: the `hot-ft-v2` settings with a shorter epoch, fixed before
  the first run. No replay of base roofs. An epoch takes about 4 seconds; one seed each.
- **Test:** the HOT test roofs of the same town, in other z17 blocks (about 300 m) than any training roof.

| Area | Trained on | Accuracy z19 | Accuracy z20 | macro-F1 z19 | macro-F1 z20 |
|---|--:|---|---|---|---|
| nairobi-1 | 245 | 0.740 → 0.786 | 0.773 → 0.832 | 0.716 → 0.794 | 0.752 → 0.839 * |
| nairobi-2 | 257 | 0.740 → 0.796 * | 0.773 → 0.849 * | 0.716 → 0.789 * | 0.752 → 0.851 * |
| nairobi-3 | 264 | 0.740 → 0.793 * | 0.773 → 0.849 * | 0.716 → 0.801 * | 0.752 → 0.856 * |
| stellenbosch-1 | 250 | 0.747 → 0.823 | 0.743 → 0.819 * | 0.287 → 0.694 * | 0.287 → 0.691 * |
| stellenbosch-2 | 265 | 0.747 → 0.859 | 0.743 → 0.847 * | 0.287 → 0.813 * | 0.287 → 0.825 * |
| stellenbosch-3 | 255 | 0.747 → 0.795 * | 0.743 → 0.799 * | 0.287 → 0.550 * | 0.287 → 0.551 * |

macro-F1 is over the classes with at least 20 test roofs: metal and concrete in Nairobi (304 roofs), metal,
tiles and sheeting in Stellenbosch (249). * marks a change whose 95% paired block-bootstrap interval leaves
out 0. The towns are small, so few blocks are drawn and the intervals are rough.

**What it learns.** Only what the area holds:

| Class, z20 F1 | base-v2 | After fine-tuning |
|---|--:|---|
| Nairobi concrete (124 roofs) | 0.66 | 0.82 to 0.83 |
| Stellenbosch sheeting (20) | 0.00 | 0.74 to 0.77 |
| Stellenbosch tiles (34) | 0.00 | 0.43 (14 tiles roofs in training), 0.80 (29), 0.00 (none) |

Stellenbosch concrete (6 test roofs) and Nairobi "other" (2) are too few to judge.

**What it forgets.** Less than the large fine-tune. On base test, "checked", z20:

| | base-v2 | six small fine-tunes |
|---|--:|---|
| macro-F1 | 0.954 | 0.892 to 0.933 |
| thatch F1 | 0.98 | 0.96 to 0.98 |
| sheeting F1 | 0.97 | 0.75 to 0.97 |

`hot-ft-v2`, trained on 3,209 roofs without replay, lost thatch completely (z19 F1 0.978 → 0.011); the lowest
thatch F1 of the small runs is 0.94 (z19). So a mapper's small fine-tune does not need replay to keep thatch.
A large one still does.

A patch fine-tune helps its own town. In the other town, accuracy moves by -0.026 to +0.033.

## Serving code with the real `base-v2` weights

`experiments/serve_check.py` ran `predict_session` with `runs/base-v2/best.onnx` on the CPU, on the chips and
footprints of HOT test, and compared each roof with the per-roof CSV of the evaluation (PyTorch, L4, 16-bit).

| Zoom | Roofs | Same class | Largest confidence gap | Kept at 0.50 |
|---|--:|--:|--:|--:|
| z19 | 553 | 553 | 0.025 | 525 |
| z20 | 553 | 553 | 0.001 | 525 |

**Speed:** the 25 central chips of `sample/`, 917 buildings, take 71.5 s on 2 onnxruntime threads. fAIr flags a
model over 120 s. Its container has 2 CPUs and 3 GiB, which this run did not enforce. 862 buildings were
answered and 823 of them match the label (95.5%); the sample is mostly metal.

## How to run

With `hot` and `base/test` of the training set extracted to `/content/training_set`:

```bash
python -m experiments.extract_crops --training-set /content/training_set --cache /content/cache/crops \
    --groups hot,base --splits train,test
python -m experiments.serve_check --onnx <runs>/base-v2/best.onnx --split-dir /content/training_set/hot/test \
    --roofs <runs>/base-v2/eval/best-hot-test-roofs.csv --out <drive>/small_area/serve_check.json
python -m experiments.small_area
```
