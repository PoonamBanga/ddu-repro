"""Figures for any set of runs, written as PNGs to report/figures/. Rerun it as runs finish.

    python scripts/plot.py runs/sn_seed0
    python scripts/plot.py runs/sn_seed* runs/nosn_seed* --ensemble results/ensemble_nosn

  training.png        train loss, train and test accuracy vs epoch; SN and no-SN runs in
                      different colours, seeds in different line styles; LR drops marked
  gda_density.png     GDA log-density on CIFAR-10 test vs SVHN vs CIFAR-100, one panel per run
                      (rows: SN, no SN), to compare the two arms side by side (Claim 2)
  roc_<run>.png       ROC curves for softmax entropy, MSP and GDA density, both OOD sets
  auroc_summary.png   mean ± std AUROC over seeds for SN vs no SN vs the deep ensemble
                      (Claims 1 and 2); only once both arms and --ensemble have results

Run names must start with "sn_" or "nosn_", as in the README; that is how a run's arm is found.
Plot the no_residual_* runs on their own, with --out report/figures/no_residual, so they are not
mixed with the main runs and do not overwrite their figures.
Each run's evaluate.py output is read from <results-root>/<run name>/. The histograms and ROC
curves need the cached features in its features/ folder (not in git); runs without them are
skipped. The GDA is refitted from those features exactly as evaluate.py does, and the AUROCs are
checked against results.json, so a figure can't silently disagree with the reported numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from ddu.gmm import GaussianDensity  # noqa: E402
from ddu.metrics import entropy, ood_auroc, softmax  # noqa: E402

# First three slots of a categorical palette validated for colour-vision deficiency (all pairs).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e3e3e3"

ARMS = {"sn": ("SN", BLUE), "nosn": ("no SN", ORANGE)}  # colour = arm in training.png and auroc_summary.png
ENSEMBLE_COLOR = AQUA
SEED_STYLES = ["-", "--", ":"]
OODS = ["svhn_test", "cifar100_test"]
SETS = {"cifar10_test": ("CIFAR-10 test (in-dist.)", BLUE),  # colour = dataset in gda_density.png
        "svhn_test": ("SVHN test (OOD)", ORANGE),
        "cifar100_test": ("CIFAR-100 test (OOD)", AQUA)}
# Colour = score in roc_<run>.png. Line style is a second cue: the two softmax curves nearly coincide.
SCORES = {"softmax_entropy": ("Softmax entropy", BLUE, "-"),
          "msp": ("Max softmax prob.", ORANGE, "--"),
          "gda_density": ("GDA density (DDU)", AQUA, "-")}
SHORT = {"cifar10_test": "C10", "svhn_test": "SVHN", "cifar100_test": "C100"}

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

    @property
    def has_features(self) -> bool:
        return all((self.results_dir / "features" / f"{n}.npz").exists() for n in ["cifar10_train", *SETS])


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


def load_scores(results_dir):
    """Recompute evaluate.py's uncertainty scores from the cached features (higher = more uncertain)."""
    results_dir = Path(results_dir)
    res = json.loads((results_dir / "results.json").read_text())
    feats = {name: np.load(results_dir / "features" / f"{name}.npz") for name in ["cifar10_train", *SETS]}
    train = feats["cifar10_train"]
    gda = GaussianDensity(res["covariance"]).fit(train["features"], train["labels"], classes=np.arange(10))
    if len(train["labels"]) != res["gda_fit_images"] or gda.jitter_ != res["gda_jitter"]:
        raise RuntimeError(f"{results_dir}: GDA refit does not match results.json: are the features from this run?")

    log_density, scores = {}, {}
    for name in SETS:
        probs = softmax(feats[name]["logits"])
        log_density[name] = gda.log_density(feats[name]["features"])
        scores[name] = {"softmax_entropy": entropy(probs), "msp": -probs.max(1), "gda_density": -log_density[name]}

    for ood, by_score in res["ood_auroc"].items():
        for s, reported in by_score.items():
            got = ood_auroc(scores["cifar10_test"][s], scores[ood][s])
            if abs(got - reported) > 1e-6:
                raise RuntimeError(f"{results_dir}: AUROC {ood}/{s} recomputed {got:.6f}, results.json {reported:.6f}")
    return res, log_density, scores


def plot_density_grid(densities, path):
    """densities: list of (run, {set name: log-densities}). One row per arm, one column per seed."""
    rows = [arm for arm in ARMS if any(run.arm == arm for run, _ in densities)]
    ncols = max(sum(run.arm == arm for run, _ in densities) for arm in rows)
    width = max(7.0, 4.4 * ncols)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(width, 1.0 + 3.4 * len(rows)), squeeze=False,
                             layout="constrained")
    col = {arm: 0 for arm in rows}
    for run, log_density in densities:
        ax = axes[rows.index(run.arm), col[run.arm]]
        col[run.arm] += 1
        pooled = np.concatenate(list(log_density.values()))
        lo, hi = np.percentile(pooled, [1, 99.9])  # a few extreme OOD values would squash everything else
        bins = np.linspace(lo, hi, 70)
        outside = []
        for name, (label, color) in SETS.items():
            x = log_density[name]
            outside.append(f"{SHORT[name]} {int(((x < lo) | (x > hi)).sum())}")
            ax.hist(np.clip(x, lo, hi), bins=bins, density=True, histtype="step", lw=1.8, color=color)
        ax.set_title(f"{run.name} ({ARMS[run.arm][0]})\noff axis, piled at edges: {' · '.join(outside)}", fontsize=9)
        ax.set_ylabel("Density")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))  # long tick labels overlap with more
    for r, arm in enumerate(rows):
        for c in range(col[arm], ncols):
            axes[r, c].axis("off")
    # One legend, inside the first panel: its upper left is empty (OOD mass is low-density, at the left).
    handles = [Line2D([], [], color=color, lw=1.8, label=label) for label, color in SETS.values()]
    axes[0, 0].legend(handles=handles, loc="upper left", fontsize=8.5)
    fig.supxlabel("GDA log-density (higher = more in-distribution); x range per panel: 1st-99.9th percentile",
                  fontsize=9)
    fig.suptitle("GDA log-density of penultimate features, Gaussians fitted on the 45k CIFAR-10 training images",
                 fontsize=10.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(scores, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, layout="constrained")
    n_id = len(scores["cifar10_test"]["msp"])
    for ax, ood in zip(axes, OODS):
        for s, (label, color, ls) in SCORES.items():
            y = np.r_[np.zeros(n_id), np.ones(len(scores[ood][s]))]
            fpr, tpr, _ = roc_curve(y, np.r_[scores["cifar10_test"][s], scores[ood][s]])
            auroc = 100 * ood_auroc(scores["cifar10_test"][s], scores[ood][s])
            ax.plot(fpr, tpr, color=color, lw=2, ls=ls, label=f"{label}: AUROC {auroc:.2f}")
        ax.plot([0, 1], [0, 1], color=TEXT_2, ls=":", lw=1.2, label="Chance")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False positive rate (CIFAR-10 test flagged as OOD)")
        ax.set_title(f"CIFAR-10 vs {SETS[ood][0].split(' test')[0]}")
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0].set_ylabel("True positive rate (OOD flagged)")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_rows(results_by_arm, ensemble):
    """(label, colour, {ood: [AUROC per run]}) for each method shown in auroc_summary.png."""
    rows = []
    for arm, results in results_by_arm.items():
        for score, score_label in (("gda_density", "GDA density"), ("softmax_entropy", "softmax entropy")):
            rows.append((f"{ARMS[arm][0]}: {score_label}", ARMS[arm][1],
                         {ood: [r["ood_auroc"][ood][score] for r in results] for ood in OODS}))
    m = len(ensemble["members"])
    for score, score_label in (("predictive_entropy", "predictive entropy"), ("mutual_information", "mutual info.")):
        rows.append((f"{m}-ensemble (no SN): {score_label}", ENSEMBLE_COLOR,
                     {ood: [ensemble["ood_auroc"][ood][score]] for ood in OODS}))
    return rows


def plot_auroc_summary(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.0 + 0.6 * len(rows)), sharey=True, layout="constrained")
    y = np.arange(len(rows))[::-1]
    for ax, ood in zip(axes, OODS):
        means = []
        for yi, (label, color, values) in zip(y, rows):
            v = 100 * np.asarray(values[ood])
            mean = v.mean()
            std = v.std(ddof=1) if len(v) > 1 else None  # same convention as summarise.py
            means.append(mean)
            ax.errorbar(mean, yi, xerr=std, fmt="o", color=color, ms=7, capsize=4, lw=1.8)
            text = f"{mean:.2f} ± {std:.2f} (n={len(v)})" if std is not None else f"{mean:.2f} (n=1)"
            ax.annotate(text, (mean, yi), xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=8, color=TEXT)
        pad = max(1.0, 0.25 * (max(means) - min(means)))
        ax.set_xlim(min(means) - pad, max(means) + pad)
        ax.set_ylim(-0.6, len(rows) - 0.2)
        ax.set_xlabel("AUROC (%)")
        ax.set_title(f"CIFAR-10 vs {SETS[ood][0].split(' test')[0]}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [label for label, _, _ in rows])
    fig.suptitle("OOD detection AUROC: mean ± std over seeds (a single ensemble has no bar)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="training run folders with log.jsonl, e.g. runs/sn_seed0")
    p.add_argument("--results-root", default="results", help="evaluate.py outputs, one folder per run name")
    p.add_argument("--ensemble", default=None, help="evaluate_ensemble.py output folder, e.g. results/ensemble_nosn")
    p.add_argument("--out", default="report/figures")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted((Run(Path(d), Path(args.results_root) / Path(d).name) for d in args.runs),
                  key=lambda r: (list(ARMS).index(r.arm), r.name))

    plot_training(runs, out / "training.png")
    print(f"wrote {out / 'training.png'}")

    densities = []
    for run in runs:
        if not run.has_features:
            print(f"{run.name}: no cached features in {run.results_dir / 'features'}; skipping its histogram and ROC")
            continue
        _, log_density, scores = load_scores(run.results_dir)
        densities.append((run, log_density))
        path = out / f"roc_{run.name}.png"
        plot_roc(scores, f"{run.name} ({ARMS[run.arm][0]}): OOD detection ROC (positive = OOD)", path)
        print(f"wrote {path}")
    if densities:
        plot_density_grid(densities, out / "gda_density.png")
        print(f"wrote {out / 'gda_density.png'}")

    results_by_arm = {arm: [r.results for r in runs if r.arm == arm and r.results] for arm in ARMS}
    ensemble_json = Path(args.ensemble) / "results.json" if args.ensemble else None
    missing = [f"{ARMS[a][0]} results" for a, res in results_by_arm.items() if not res]
    if ensemble_json is None or not ensemble_json.exists():
        missing.append("ensemble results (--ensemble)")
    if missing:
        print(f"skipping auroc_summary.png: missing {', '.join(missing)}")
    else:
        plot_auroc_summary(summary_rows(results_by_arm, json.loads(ensemble_json.read_text())),
                           out / "auroc_summary.png")
        print(f"wrote {out / 'auroc_summary.png'}")


if __name__ == "__main__":
    main()
