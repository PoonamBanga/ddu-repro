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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import plot  # noqa: E402  (also sets the shared matplotlib style)
from ddu import claim3  # noqa: E402
from ddu.data import TRAIN_SIZES, train_indices  # noqa: E402

plt = plot.plt
SETS = {"mnist_test": ("MNIST test (clean)", plot.BLUE),
        "amnist_test": ("Ambiguous-MNIST test (aleatoric)", plot.ORANGE),
        "fashion_mnist_test": ("Fashion-MNIST test (OOD, epistemic)", plot.AQUA)}
FEATURE_SETS = ["mnist_train", "amnist_train", *SETS]


def has_features(results_dir: Path) -> bool:
    return all((results_dir / "features" / f"{n}.npz").exists() for n in FEATURE_SETS)


def _close(a, b, path=""):
    if isinstance(a, dict):
        for k in a:
            _close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, float) and abs(a - b) > 1e-6:
        raise RuntimeError(f"{path}: recomputed {b:.6f}, results.json {a:.6f}")


def load_scores(results_dir: Path):
    """Refit the GDA from cached features; check every number against results.json."""
    res = json.loads((results_dir / "results.json").read_text())
    data = {}
    for name in FEATURE_SETS:
        z = np.load(results_dir / "features" / f"{name}.npz")
        data[name] = (z["logits"], z["features"], z["labels"])
    idx = train_indices(res["train_holdout"], res["train_seed"], TRAIN_SIZES["dirty_mnist"])
    gda = claim3.fit_gda(data, idx, res["covariance"])
    sc = claim3.scores(data, gda)
    recomputed = claim3.results(data, gda, sc)
    for key, value in recomputed.items():
        if key not in res:
            raise RuntimeError(f"{results_dir}: results.json has no {key}: rerun evaluate_dirty_mnist.py")
        try:
            _close(res[key], value, key)
        except RuntimeError as e:
            raise RuntimeError(f"{results_dir}: {e}: are the features from this run?") from None
    return res, sc


def plot_histograms(rows, path):
    """rows: list of (run name, arm label, results, scores). One row per run."""
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 0.8 + 3.0 * len(rows)), squeeze=False,
                             layout="constrained")
    for (name, arm_label, res, sc), (ax_h, ax_d) in zip(rows, axes):
        bins = np.linspace(0, np.log(10), 40)
        for s, (label, color) in SETS.items():
            ax_h.hist(sc[s]["softmax_entropy"], bins=bins, density=True, histtype="step", lw=1.8, color=color)
        pooled = np.concatenate([sc[s]["log_density"] for s in SETS])
        lo, hi = np.percentile(pooled, [1, 99.9])  # a few extreme OOD values would squash everything else
        dbins = np.linspace(lo, hi, 70)
        for s, (label, color) in SETS.items():
            ax_d.hist(np.clip(sc[s]["log_density"], lo, hi), bins=dbins, density=True, histtype="step",
                      lw=1.8, color=color)
        a = res["claim3_auroc"]
        for ax, score, what in ((ax_h, "softmax_entropy", "Softmax entropy"), (ax_d, "gda_density", "GDA log-density")):
            ax.set_title(f"{name} ({arm_label}): {what}\nAUROC clean vs ambiguous "
                         f"{100 * a['mnist_vs_ambiguous'][score]:.1f} · ambiguous vs OOD "
                         f"{100 * a['ambiguous_vs_fashion_mnist'][score]:.1f}", fontsize=9)
            ax.set_ylabel("Density")
        ax_h.set_xlim(0, np.log(10))
    axes[-1, 0].set_xlabel("Softmax entropy (nats; max ln 10 = 2.30)")
    axes[-1, 1].set_xlabel("GDA log-density (higher = more in-dist.); x range: 1st-99.9th pct.")
    handles = [plot.Line2D([], [], color=color, lw=1.8, label=label) for label, color in SETS.values()]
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
    runs = sorted((plot.Run(Path(d), Path(args.results_root) / Path(d).name) for d in args.runs),
                  key=lambda r: (list(plot.ARMS).index(r.arm), r.name))
    plot.plot_training(runs, out / "dirty_mnist_training.png")
    print(f"wrote {out / 'dirty_mnist_training.png'}")

    rows = []
    for run in runs:
        if not has_features(run.results_dir):
            print(f"{run.name}: no cached features in {run.results_dir / 'features'}; leaving it out of dirty_mnist.png")
            continue
        res, sc = load_scores(run.results_dir)
        rows.append((run.name, plot.ARMS[run.arm][0], res, sc))
    if rows:
        plot_histograms(rows, out / "dirty_mnist.png")
        print(f"wrote {out / 'dirty_mnist.png'}")


if __name__ == "__main__":
    main()
