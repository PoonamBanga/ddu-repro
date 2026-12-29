"""Collect results.json files into one table: mean ± std over seeds for each setting.

    python scripts/summarise.py results/sn_seed* --label "ResNet-18 + SN"
    python scripts/summarise.py results/nosn_seed* --label "ResNet-18, no SN"
    python scripts/summarise.py results/dmnist_sn_seed* --label "Dirty-MNIST, ResNet-18 + SN"

Values in %, except Spearman correlations (claim3_spearman_*), which are printed as they are.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def collect_rows(runs) -> dict:
    """{row name: [value per run]} for every number the runs' results.json files share."""
    first = runs[0]
    rows = {key: [run[key] for run in runs]
            for key in ("test_accuracy", "test_ece", "mnist_test_accuracy") if key in first}
    for ood, scores in first["ood_auroc"].items():
        for score in scores:
            rows[f"auroc[{ood}][{score}]"] = [run["ood_auroc"][ood][score] for run in runs]
    # Claim 3 (evaluate_dirty_mnist.py) only
    for pair, scores in first.get("claim3_auroc", {}).items():
        for score in scores:
            rows[f"claim3_auroc[{pair}][{score}]"] = [run["claim3_auroc"][pair][score] for run in runs]
    spearman = "claim3_spearman_vs_label_entropy"
    for score in first.get(spearman, {}):
        rows[f"{spearman}[{score}]"] = [run[spearman][score] for run in runs]
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--label", default="")
    args = p.parse_args()

    runs = [json.loads((Path(d) / "results.json").read_text()) for d in args.dirs]
    rows = collect_rows(runs)
    width = max(48, *(len(name) for name in rows))
    print(f"{args.label} (n={len(runs)} runs)")
    for name, values in rows.items():
        values = np.asarray(values) * (1 if "spearman" in name else 100)
        std = f"{values.std(ddof=1):5.2f}" if len(values) > 1 else "  n/a"  # one run has no spread; don't print 0.00
        print(f"  {name:{width}s} {values.mean():6.2f} ± {std}")


if __name__ == "__main__":
    main()
