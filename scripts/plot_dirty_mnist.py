"""Claim 3 figures for any set of Dirty-MNIST runs, written as PNGs to report/figures/.

    python scripts/plot_dirty_mnist.py runs/dmnist_sn_seed* runs/dmnist_nosn_seed*

  dirty_mnist_training.png   training curves, as plot.py's training.png ("test accuracy" is MNIST
                             test accuracy here)
  dirty_mnist.png            per run (one row each): histograms of softmax entropy and of GDA
                             log-density on MNIST test, Ambiguous-MNIST test and Fashion-MNIST test,
                             like the paper's Figure 2

Run names must start with "dmnist_sn_" or "dmnist_nosn_". Each run's evaluate_dirty_mnist.py
output is read from <results-root>/<run name>/; runs without cached features are left out of
dirty_mnist.png. The GDA is refitted from the cached features exactly as the evaluate script
does, and every number in results.json is checked against the refit, so a figure can't silently
disagree with the reported numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from ddu.data import TRAIN_SIZES, train_indices  # noqa: E402
from ddu.dirty_mnist_metrics import compute_results, fit_gda, score_test_sets  # noqa: E402
from ddu.plotting import AQUA, ARMS, BLUE, ORANGE, find_runs, plot_training, plt  # noqa: E402
from ddu.utils import load_cached_features  # noqa: E402

SETS = {"mnist_test": ("MNIST test (clean)", BLUE),
        "amnist_test": ("Ambiguous-MNIST test (aleatoric)", ORANGE),
        "fashion_mnist_test": ("Fashion-MNIST test (OOD, epistemic)", AQUA)}
FEATURE_SETS = ["mnist_train", "amnist_train", *SETS]


def check_same(reported, recomputed, path=""):
    """Raise if any number in results.json differs from the recomputed one (dicts are compared key by key)."""
    if isinstance(reported, dict):
        for key in reported:
            check_same(reported[key], recomputed[key], f"{path}/{key}")
    elif isinstance(reported, float) and abs(reported - recomputed) > 1e-6:
        raise RuntimeError(f"{path}: recomputed {recomputed:.6f}, results.json {reported:.6f}")


def load_scores(results_dir: Path):
    """Refit the GDA from cached features; check every number against results.json."""
    results = json.loads((results_dir / "results.json").read_text())
    data = {name: load_cached_features(results_dir, name) for name in FEATURE_SETS}
    fit_indices = train_indices(results["train_holdout"], results["train_seed"], TRAIN_SIZES["dirty_mnist"])
    gda = fit_gda(data, fit_indices, results["covariance"])
    scores = score_test_sets(data, gda)
    for key, value in compute_results(data, gda, scores).items():
        if key not in results:
            raise RuntimeError(f"{results_dir}: results.json has no {key}: rerun evaluate_dirty_mnist.py")
        try:
            check_same(results[key], value, key)
        except RuntimeError as e:
            raise RuntimeError(f"{results_dir}: {e}: are the features from this run?") from None
    return results, scores


def plot_histograms(rows, path):
    """rows: list of (run name, arm label, results, scores). One row per run."""
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 0.8 + 3.0 * len(rows)), squeeze=False,
                             layout="constrained")
    for (name, arm_label, results, scores), (ax_entropy, ax_density) in zip(rows, axes):
        entropy_bins = np.linspace(0, np.log(10), 40)
        pooled = np.concatenate([scores[s]["log_density"] for s in SETS])
        lo, hi = np.percentile(pooled, [1, 99.9])  # a few extreme OOD values would squash everything else
        density_bins = np.linspace(lo, hi, 70)
        for set_name, (_, color) in SETS.items():
            style = dict(density=True, histtype="step", lw=1.8, color=color)
            ax_entropy.hist(scores[set_name]["softmax_entropy"], bins=entropy_bins, **style)
            ax_density.hist(np.clip(scores[set_name]["log_density"], lo, hi), bins=density_bins, **style)
        auroc = results["claim3_auroc"]
        for ax, score, title in ((ax_entropy, "softmax_entropy", "Softmax entropy"),
                                 (ax_density, "gda_density", "GDA log-density")):
            ax.set_title(f"{name} ({arm_label}): {title}\nAUROC clean vs ambiguous "
                         f"{100 * auroc['mnist_vs_ambiguous'][score]:.1f} · ambiguous vs OOD "
                         f"{100 * auroc['ambiguous_vs_fashion_mnist'][score]:.1f}", fontsize=9)
            ax.set_ylabel("Density")
        ax_entropy.set_xlim(0, np.log(10))
    axes[-1, 0].set_xlabel("Softmax entropy (nats; max ln 10 = 2.30)")
    axes[-1, 1].set_xlabel("GDA log-density (higher = more in-dist.); x range: 1st-99.9th pct.")
    handles = [Line2D([], [], color=color, lw=1.8, label=label) for label, color in SETS.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    fig.suptitle("Claim 3: entropy flags ambiguous digits, density flags OOD (paper Figure 2)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="training run folders with log.jsonl, e.g. runs/dmnist_sn_seed0")
    p.add_argument("--results-root", default="results")
    p.add_argument("--out", default="report/figures")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.runs, args.results_root)
    plot_training(runs, out / "dirty_mnist_training.png")
    print(f"wrote {out / 'dirty_mnist_training.png'}")

    rows = []
    for run in runs:
        if not run.has_features(FEATURE_SETS):
            print(f"{run.name}: no cached features in {run.results_dir / 'features'}; leaving it out of dirty_mnist.png")
            continue
        results, scores = load_scores(run.results_dir)
        rows.append((run.name, ARMS[run.arm][0], results, scores))
    if rows:
        plot_histograms(rows, out / "dirty_mnist.png")
        print(f"wrote {out / 'dirty_mnist.png'}")


if __name__ == "__main__":
    main()
