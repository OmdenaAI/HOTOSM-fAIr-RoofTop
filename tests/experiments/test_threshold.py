import csv

import pytest

from experiments.threshold import choose_threshold, main, read_scores, sweep


def write_roofs(path, rows):
    """rows of (true, pred, confidence), the same at both zooms unless z20 has its own (pred, confidence)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["roof_id", "true", "pred_z19", "conf_z19", "pred_z20", "conf_z20"])
        for i, (true, pred, conf, *z20) in enumerate(rows):
            w.writerow([f"r{i}", true, pred, conf, *(z20 or (pred, conf))])
    return path


RIGHT, WRONG = ("metal", "metal"), ("concrete", "metal")


def test_sweep_counts_what_each_threshold_drops(tmp_path):
    path = write_roofs(tmp_path / "r.csv", [(*RIGHT, 0.9), (*RIGHT, 0.5), (*WRONG, 0.4), (*WRONG, 0.8)])
    row = sweep(read_scores(path)[19], [0.5])[0]
    assert row["threshold"] == 0.5
    assert row["kept"] == 0.75  # a roof at exactly the threshold is kept, as in serving
    assert row["accuracy_kept"] == pytest.approx(2 / 3)
    assert (row["dropped_right"], row["dropped_wrong"]) == (0, 1)


def test_highest_threshold_whose_dropped_roofs_are_mostly_wrong(tmp_path):
    rows = [(*WRONG, 0.42), (*RIGHT, 0.47), (*RIGHT, 0.62), (*RIGHT, 0.67), (*RIGHT, 0.9)]
    scores = read_scores(write_roofs(tmp_path / "r.csv", rows))
    assert choose_threshold(scores, [0.4, 0.45, 0.5, 0.65, 0.7]) == 0.5


def test_every_zoom_must_agree(tmp_path):
    rows = [(*WRONG, 0.42, "metal", 0.95), (*RIGHT, 0.9, "metal", 0.42)]
    scores = read_scores(write_roofs(tmp_path / "r.csv", rows))
    assert choose_threshold(scores, [0.0, 0.4, 0.45]) == 0.4


def test_one_right_roof_among_the_least_confident_does_not_stop_the_search(tmp_path):
    rows = [(*RIGHT, 0.32), (*WRONG, 0.42), (*WRONG, 0.43), (*RIGHT, 0.62), (*RIGHT, 0.63), (*RIGHT, 0.9)]
    scores = read_scores(write_roofs(tmp_path / "r.csv", rows))
    assert choose_threshold(scores, [0.0, 0.35, 0.5, 0.65]) == 0.5


def test_main_prints_the_table_and_the_choice(tmp_path, capsys):
    path = write_roofs(tmp_path / "r.csv", [(*WRONG, 0.42), (*RIGHT, 0.57), (*RIGHT, 0.58), (*RIGHT, 0.9)])
    main([str(path)])
    out = capsys.readouterr().out
    assert "| z19 | 0.50 |" in out and "| z20 | 0.50 |" in out
    assert "chosen threshold: 0.55" in out
