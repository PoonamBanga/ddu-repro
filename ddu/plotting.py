"""What plot.py and plot_dirty_mnist.py share: colours and style, finding a run's files, and the
training-curve figure."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .utils import feature_cache_path  # noqa: E402

# First three slots of a categorical palette validated for colour-vision deficiency (all pairs).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e3e3e3"

ARMS = {"sn": ("SN", BLUE), "nosn": ("no SN", ORANGE)}  # colour = arm in the training and AUROC figures
SEED_STYLES = ["-", "--", ":"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 10.5, "legend.frameon": False,
})


def arm_of(name: str) -> str:
    # Claim 3 runs: dmnist_sn_seed0; runs without residual connections: no_residual_sn_seed0
    base = name.removeprefix("dmnist_").removeprefix("no_residual_")
    for arm in ARMS:
        if base.startswith(arm + "_"):
            return arm
    raise ValueError(f"run '{name}': name must start with 'sn_' or 'nosn_' (after an optional 'dmnist_' or "
                     "'no_residual_') to tell its arm")


@dataclass
class Run:
    run_dir: Path
    results_dir: Path
    name: str = field(init=False)
    arm: str = field(init=False)

    def __post_init__(self):
        self.name = self.run_dir.name
        self.arm = arm_of(self.name)

    @property
    def log(self) -> list:
        return read_log(self.run_dir / "log.jsonl")

    @property
    def results(self):
        path = self.results_dir / "results.json"
        return json.loads(path.read_text()) if path.exists() else None

    def has_features(self, set_names) -> bool:
        return all(feature_cache_path(self.results_dir, name).exists() for name in set_names)


def find_runs(run_dirs, results_root) -> list:
    """The runs in the order they are drawn: SN before no SN, then by name."""
    runs = [Run(Path(run_dir), Path(results_root) / Path(run_dir).name) for run_dir in run_dirs]
    return sorted(runs, key=lambda run: (list(ARMS).index(run.arm), run.name))


def read_log(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def lr_drops(rows) -> list:
    """Epoch counts after which the learning rate dropped.

    train.py logs the LR *after* scheduler.step(), i.e. the rate the next epoch will use, so a
    change first seen in the record for 0-indexed epoch e means epochs 0..e ran at the old rate:
    the drop is after e + 1 epochs (150 and 250 for milestones [150, 250]).
    """
    return [r["epoch"] + 1 for prev, r in zip(rows, rows[1:]) if r["lr"] < prev["lr"]]


def seed_styles(runs) -> dict:
    """Line style per run: within each arm, runs get solid, dashed, dotted in the order given."""
    seen, styles = {}, {}
    for run in runs:
        i = seen.get(run.arm, 0)
        seen[run.arm] = i + 1
        styles[run.name] = SEED_STYLES[i % len(SEED_STYLES)]
    return styles


def plot_training(runs, path):
    fig, (ax_loss, ax_train, ax_test) = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    styles = seed_styles(runs)
    drops, last_epoch = set(), 0
    for run in runs:
        rows = run.log
        drops.update(lr_drops(rows))
        color, ls = ARMS[run.arm][1], styles[run.name]
        x = [r["epoch"] + 1 for r in rows]
        last_epoch = max(last_epoch, max(x))
        ax_loss.plot(x, [r["train_loss"] for r in rows], color=color, ls=ls, lw=1.8, label=run.name)
        ax_train.plot(x, [100 * r["train_acc"] for r in rows], color=color, ls=ls, lw=1.8)
        test = [(r["epoch"] + 1, 100 * r["test_acc"]) for r in rows if "test_acc" in r]
        ax_test.plot(*zip(*test), color=color, ls=ls, lw=1.8, marker="o", ms=3.5)

    ax_loss.set_yscale("log")
    ax_loss.set_ylabel("Cross-entropy loss (log scale)")
    ax_loss.set_title("Training loss")
    ax_train.set_ylabel("Accuracy (%)")
    ax_train.set_title("Training accuracy")
    ax_test.set_ylabel("Accuracy (%)")
    ax_test.set_title("Test accuracy (logged every 10 epochs)")
    # LR labels where the panels have no data: top of the loss panel, bottom of the accuracy panels.
    for ax, y, va in ((ax_loss, 1, "top"), (ax_train, 0, "bottom"), (ax_test, 0, "bottom")):
        ax.set_xlabel("Epochs completed")
        ax.set_xlim(0, last_epoch)
        for e in sorted(drops):
            ax.axvline(e, color=TEXT_2, ls=":", lw=1.2)
            ax.annotate(f"LR ÷10 at {e}", (e, y), xycoords=("data", "axes fraction"),
                        xytext=(3, -3 if va == "top" else 3), textcoords="offset points", va=va,
                        fontsize=8, color=TEXT_2)
    fig.legend(loc="outside lower center", ncol=min(len(runs), 6))
    fig.suptitle("Training curves (blue: SN, orange: no SN; line style: seed)")
    fig.savefig(path, dpi=150)
    plt.close(fig)
