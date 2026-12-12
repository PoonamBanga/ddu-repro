import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

_spec = importlib.util.spec_from_file_location("plot", Path(__file__).resolve().parents[1] / "scripts" / "plot.py")
plot = importlib.util.module_from_spec(_spec)
sys.modules["plot"] = plot  # dataclasses look their module up here
_spec.loader.exec_module(plot)


def test_lr_drops_are_reported_as_epochs_completed():
    # train.py logs the LR after scheduler.step(): with milestones [3, 5] the record for 0-indexed
    # epoch 2 already shows the lower rate, although epochs 0, 1, 2 (three epochs) ran at 0.1.
    lrs = [0.1, 0.1, 0.01, 0.01, 0.001, 0.001]
    rows = [{"epoch": e, "lr": lr} for e, lr in enumerate(lrs)]
    assert plot.lr_drops(rows) == [3, 5]


def test_lr_drops_ignore_a_constant_rate():
    assert plot.lr_drops([{"epoch": e, "lr": 0.1} for e in range(4)]) == []


def test_arm_is_read_from_the_run_name():
    assert plot.arm_of("sn_seed0") == "sn"
    assert plot.arm_of("nosn_seed2") == "nosn"
    with pytest.raises(ValueError):
        plot.arm_of("ensemble_nosn")


def _fake_run(tmp_path, name, lr_drop_at=3, epochs=5):
    run_dir = tmp_path / "runs" / name
    run_dir.mkdir(parents=True)
    with open(run_dir / "log.jsonl", "w") as f:
        for e in range(epochs):
            rec = {"epoch": e, "train_loss": 1.0 / (e + 1), "train_acc": 0.5 + 0.1 * e,
                   "lr": 0.1 if e + 1 < lr_drop_at else 0.01}
            if e % 2:
                rec["test_acc"] = 0.4 + 0.1 * e
            f.write(json.dumps(rec) + "\n")
    return plot.Run(run_dir, tmp_path / "results" / name)


def test_seeds_get_line_styles_within_each_arm(tmp_path):
    runs = [_fake_run(tmp_path, n) for n in ["sn_seed0", "sn_seed1", "nosn_seed0"]]
    assert plot.seed_styles(runs) == {"sn_seed0": "-", "sn_seed1": "--", "nosn_seed0": "-"}


def test_training_plot_writes_a_png(tmp_path):
    runs = [_fake_run(tmp_path, n) for n in ["sn_seed0", "nosn_seed0"]]
    path = tmp_path / "training.png"
    plot.plot_training(runs, path)
    assert path.stat().st_size > 0


def _results(svhn_density, c100_density):
    return {"ood_auroc": {
        "svhn_test": {"gda_density": svhn_density, "softmax_entropy": 0.9},
        "cifar100_test": {"gda_density": c100_density, "softmax_entropy": 0.8}}}


def test_summary_rows_collect_every_seed_and_the_ensemble(tmp_path):
    by_arm = {"sn": [_results(0.97, 0.91), _results(0.96, 0.90)], "nosn": [_results(0.93, 0.88)]}
    ensemble = {"members": ["a", "b", "c"], "ood_auroc": {
        o: {"predictive_entropy": 0.95, "mutual_information": 0.94} for o in plot.OODS}}
    rows = plot.summary_rows(by_arm, ensemble)
    labels = [label for label, _, _ in rows]
    assert labels == ["SN: GDA density", "SN: softmax entropy", "no SN: GDA density", "no SN: softmax entropy",
                      "3-ensemble (no SN): predictive entropy", "3-ensemble (no SN): mutual info."]
    assert rows[0][2]["svhn_test"] == [0.97, 0.96]
    assert rows[2][2]["cifar100_test"] == [0.88]
    path = tmp_path / "auroc_summary.png"
    plot.plot_auroc_summary(rows, path)
    assert path.stat().st_size > 0
