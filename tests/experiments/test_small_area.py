import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import run, small_area
from experiments.extract_crops import roof_items
from fair_rooftop import train as train_mod
from fair_rooftop.dataset import CacheWriter, RoofCache
from fair_rooftop.params import ZOOMS
from fair_rooftop.train import TrainConfig
from fair_rooftop.window import chip_index
from tests.toydata import TOY_ROOFS

pytest.importorskip("yaml")


def grid(n, roofs_per_block):
    return [f"18/{x}/{y}" for x in range(n) for y in range(n) for _ in range(roofs_per_block)]


def test_patches_are_disjoint_whole_blocks_of_at_least_the_asked_size():
    blocks = np.array(grid(10, 5))
    patches = small_area.pick_patches(blocks, size=60, count=3)
    assert [len(p) for p in patches] == [60, 60, 60]
    assert len(set(np.concatenate(patches))) == 180
    for p in patches:
        assert np.isin(blocks, blocks[p]).sum() == len(p)  # no block is cut


def test_a_patch_is_compact():
    blocks = np.array(grid(10, 5))
    for p in small_area.pick_patches(blocks, size=60, count=3):
        xy = np.array([[int(v) for v in b.split("/")[1:]] for b in set(blocks[p])])
        assert (np.ptp(xy, axis=0) <= 5).all()  # 12 blocks: not spread over the 10 x 10 town


def test_too_few_roofs_for_the_patches_raises():
    with pytest.raises(ValueError, match="roofs"):
        small_area.pick_patches(np.array(grid(3, 5)), size=20, count=3)


def test_val_split_holds_whole_blocks_and_keeps_the_class_shares():
    blocks = np.array(grid(4, 20))
    labels = np.tile([0] * 15 + [1] * 5, 16)
    train, val = small_area.split_blocks(blocks, labels, share=0.25, seed=0)
    assert not set(blocks[train]) & set(blocks[val])
    assert len(train) + len(val) == len(blocks)
    assert len(val) == 80
    assert (labels[val] == 1).sum() == 20
    again = small_area.split_blocks(blocks, labels, share=0.25, seed=0)
    assert np.array_equal(again[1], val)


@pytest.fixture
def toy_cache(toy_set, tmp_path):
    chips = chip_index(toy_set / "oam")
    for group, split in (("hot", "train"), ("hot", "test"), ("base", "test")):
        w = CacheWriter(tmp_path / "cache" / group / split)
        for k, roof in enumerate(TOY_ROOFS):
            items, _ = roof_items(roof["geometry"], chips)
            w.add({"roof_id": roof["roof_id"], "site": "toy", "source": "hot"}, k % 2, items)
        w.close()
    return tmp_path / "cache"


def test_a_subset_cache_holds_the_same_pixels(toy_cache, tmp_path):
    full = RoofCache.open(toy_cache / "hot" / "train")
    small_area.write_subset(full, [5, 2], tmp_path / "sub")
    sub = RoofCache.open(tmp_path / "sub")
    assert [r["roof_id"] for r in sub.roofs] == ["toy-5", "toy-2"]
    assert sub.labels.tolist() == [1, 0]
    for k, i in enumerate((5, 2)):
        for z in ZOOMS:
            assert sub.base(k, z) == full.base(i, z) and sub.ctx(k, z) == full.ctx(i, z)
            assert sub.geometry(k, z) == full.geometry(i, z)
            for a, b in zip(sub.crop(k, z, sub.ctx(k, z)), full.crop(i, z, full.ctx(i, z)), strict=True):
                assert np.array_equal(a, b)


def test_config_of_a_patch_is_the_committed_one_with_its_group():
    conf = small_area.patch_config("nairobi-1")
    assert conf["data"] == {"group": "nairobi-1", "train_split": "train", "val_split": "val"}
    committed = run.load_config(small_area.CONFIG)
    assert conf["hyperparameters"] == committed["hyperparameters"]
    # the recipe of the HOT fine-tune, but for the epoch length: a patch has a tenth of its roofs
    hot = run.load_config(small_area.CONFIG.with_name("hot-ft-v2.yaml"))["hyperparameters"]
    changed = {k for k in hot if hot[k] != conf["hyperparameters"][k]}
    assert changed == {"samples_per_epoch"}


def test_finetune_fixes_the_recipe_of_the_config(monkeypatch):
    want = TrainConfig.from_dict(run.load_config(small_area.CONFIG)["hyperparameters"])
    seen = []
    monkeypatch.setattr(train_mod, "train", lambda cfg, *a, **k: seen.append(cfg))
    train_mod.finetune(
        None,
        None,
        Path(want.init_from),
        Path("out"),
        epochs=want.epochs,
        batch_size=want.batch_size,
        learning_rate=want.head_lr,
        seed=want.seed,
    )
    got = dataclasses.asdict(seen[0])
    assert (got.pop("workers"), got.pop("keep_init")) == (0, True)  # the only two that differ
    assert got == pytest.approx({k: v for k, v in dataclasses.asdict(want).items() if k in got})


def test_a_written_config_reads_back_the_same(tmp_path):
    conf = small_area.patch_config("nairobi-1")
    small_area.write_config(conf, tmp_path / "c.yaml")
    back = run.load_config(tmp_path / "c.yaml")
    assert back == conf and back["hyperparameters"]["backbone_lr"] == 1e-5  # a number, not the text "1e-05"


def test_end_to_end_on_the_toy_set(toy_cache, tmp_path, monkeypatch):
    tiny = tmp_path / "tiny.yaml"

    def write(init):
        tiny.write_text(
            "data: {group: hot, train_split: train, val_split: val}\n"
            f"hyperparameters: {{epochs: 1, samples_per_epoch: 4, batch_size: 4, val_batch_size: 8, {init}\n"
            "  pretrained: false, amp: false, workers: 0, warmup_epochs: 0}\n"
        )

    runs = tmp_path / "runs"
    write("")
    small_area.write_subset(RoofCache.open(toy_cache / "hot" / "train"), range(8), toy_cache / "hot" / "val")
    run.cmd_train(tiny, "base-v2", toy_cache, runs)
    for group in ("hot", "base"):
        run.cmd_eval("base-v2", group, "test", "best", toy_cache, runs, n_boot=5, min_support=1)
    before = {p: p.read_bytes() for p in runs.rglob("*") if p.is_file()}

    write("init_from: base-v2/best.pt,")
    monkeypatch.setattr(small_area, "CONFIG", tiny)
    monkeypatch.setattr(small_area, "BLOCK_ZOOM", 21)  # the toy roofs lie within one z18 block
    out = tmp_path / "small_area"
    small_area.main(
        [f"--cache={toy_cache}", f"--runs={runs}", f"--out={out}"]
        + ["--size=4", "--count=1", "--n-boot=5", "--min-support=1"]
    )
    assert {p: p.read_bytes() for p in runs.rglob("*") if p.is_file()} == before  # existing runs untouched
    patches = json.loads((out / "patches.json").read_text())
    assert patches["toy-1"]["train"]["roofs"] + patches["toy-1"]["val"]["roofs"] >= 4
    summary = json.loads((out / "summary.json").read_text())
    assert {(r["patch"], r["zoom"]) for r in summary} == {("toy-1", 19), ("toy-1", 20)}
    row = summary[0]
    assert row["roofs"] == 8 and {"base", "tuned", "delta", "val_base", "val_tuned"} <= set(row)
    assert "| toy-1 |" in (out / "summary.md").read_text()
