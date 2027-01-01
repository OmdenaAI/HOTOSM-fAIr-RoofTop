# The Nairobi fine-tune example, seven runs (2027-01-01)

HOT asked for a larger fine-tune example and for a test split of its own in the review of the fAIr package
([pull request 122](https://github.com/hotosm/fAIr-models/pull/122)). The example is now all of labelled Dandora,
Nairobi: 13,288 roofs, of which 12,306 metal, 904 concrete and 78 tiles. The seven runs were made on a Colab T4 at commit
`ab4a24c` with `experiments/notebooks/colab_nairobi_runs.ipynb`. [V] marks a measured number, [P] an estimate.

**Fine-tuning helps with metal and concrete, not with tiles [V].** On the test roofs, accuracy and macro-F1 rise in all
seven runs. Concrete F1 goes from 0.48-0.60 to 0.62-0.74. But no tuned model gets a single one of the 6 to 10 tiles
roofs in its test right, and in three of the five splits `base-v2` did get some. The test areas are few, so for
accuracy the 95 % interval of the gain includes 0 in four of the five splits.

## Scores [V]

Five splits by fair-py-ops' `spatial_split`, which keeps one zoom-19 tile free around the test tiles, and two more
training seeds on the first. Default settings: 10 epochs, batch 64, learning rate 3e-4, validation 0.2, test 0.1. Each
cell is base → tuned, with every roof answered. In brackets, the 95 % block-jackknife interval of the change.

| Split | Test roofs | Test accuracy | Always "metal" | Test macro-F1 | Concrete F1 | Tiles F1 (roofs) |
|---|--:|---|--:|---|---|---|
| 46 | 1,506 | 0.932 → 0.964 (-0.071 to +0.135) | 0.944 | 0.537 → 0.574 (-0.150 to +0.223) | 0.555 → 0.741 | 0.087 → 0 (9) |
| 46, training seed 0 | 1,506 | 0.932 → 0.959 (-0.061 to +0.116) | 0.944 | 0.537 → 0.562 (-0.168 to +0.218) | 0.555 → 0.709 | 0.087 → 0 (9) |
| 46, training seed 1 | 1,506 | 0.932 → 0.963 (-0.069 to +0.130) | 0.944 | 0.537 → 0.571 (-0.158 to +0.225) | 0.555 → 0.732 | 0.087 → 0 (9) |
| 53 | 1,476 | 0.929 → 0.955 (-0.056 to +0.109) | 0.939 | 0.543 → 0.560 (-0.068 to +0.102) | 0.605 → 0.703 | 0.059 → 0 (10) |
| 63 | 1,454 | 0.922 → 0.959 (-0.080 to +0.154) | 0.943 | 0.486 → 0.557 (+0.019 to +0.123) | 0.494 → 0.691 | 0 → 0 (7) |
| 76 | 1,203 | 0.931 → 0.953 (-0.113 to +0.158) | 0.955 | 0.518 → 0.532 (-0.184 to +0.212) | 0.496 → 0.621 | 0.095 → 0 (6) |
| 82 | 919 | 0.855 → 0.919 (+0.058 to +0.070) | 0.899 | 0.469 → 0.548 (+0.020 to +0.138) | 0.479 → 0.688 | 0 → 0 (7) |

Split 46 is what fAIr makes with its default seed, 42.

![Test scores of the seven runs](2027-01-01-nairobi-example/test-scores.png)

![The tiles of split 46](2027-01-01-nairobi-example/split-map.png)

| Split | Validation roofs | Validation accuracy | Validation macro-F1 | Best epoch / epochs run | Threshold | Minutes |
|---|--:|---|---|--:|--:|--:|
| 46 | 2,087 | 0.915 → 0.945 | 0.579 → 0.770 | 4 / 8 | 0.50 | 2.4 |
| 46, training seed 0 | 2,087 | 0.915 → 0.931 | 0.579 → 0.780 | 6 / 10 | 0.40 | 3.1 |
| 46, training seed 1 | 2,087 | 0.915 → 0.944 | 0.579 → 0.775 | 7 / 10 | 0.50 | 3.0 |
| 53 | 2,279 | 0.907 → 0.957 | 0.572 → 0.720 | 6 / 10 | 0.35 | 3.2 |
| 63 | 2,252 | 0.921 → 0.964 | 0.606 → 0.873 | 4 / 10 | 0.45 | 3.2 |
| 76 | 2,714 | 0.943 → 0.970 | 0.615 → 0.880 | 5 / 9 | 0.50 | 3.1 |
| 82 | 2,508 | 0.940 → 0.966 | 0.624 → 0.727 | 7 / 10 | 0.45 | 3.3 |

## What to know about these scores [V]

- **Validation flatters the tuned model.** Its tiles F1 is 0.41 to 0.86 there and 0 on the test. The best epoch is
  chosen on the validation roofs, and only the test has a gap to the training tiles.
- **Accuracy says little here.** Always answering "metal" scores between 0.899 and 0.955. The tuned model beats that in
  four of the five splits, `base-v2` in none.
- **The intervals are rough.** A test has only 3 or 4 groups of tiles, so some intervals reach beyond what is possible.
  The five splits share roofs, so they are not five independent tests.
- **The area was chosen by a rule fixed before the runs:** all of Nairobi, unless a run there did not beat `base-v2` on
  validation. None failed, and the test roofs were scored only after that.
- **The tiles were used as the imagery server sends them.** fAIr compresses them once more (JPEG, quality 75).

All numbers, rounded to four decimals, are in `2027-01-01-nairobi-example/result.json`. The figures come from
`experiments/nairobi_figures.py`.
