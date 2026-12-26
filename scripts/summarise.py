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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--label", default="")
    args = p.parse_args()

    runs = [json.loads((Path(d) / "results.json").read_text()) for d in args.dirs]
    rows = {k: [r[k] for r in runs] for k in ("test_accuracy", "test_ece", "mnist_test_accuracy") if k in runs[0]}
    for ood, by_score in runs[0]["ood_auroc"].items():
        for score in by_score:
            rows[f"auroc[{ood}][{score}]"] = [r["ood_auroc"][ood][score] for r in runs]
    # Claim 3 (evaluate_dirty_mnist.py) only
    for key in ("claim3_auroc",):
        for pair, by_score in runs[0].get(key, {}).items():
            for score in by_score:
                rows[f"{key}[{pair}][{score}]"] = [r[key][pair][score] for r in runs]
    for score in runs[0].get("claim3_spearman_vs_label_entropy", {}):
        rows[f"claim3_spearman_vs_label_entropy[{score}]"] = [r["claim3_spearman_vs_label_entropy"][score]
                                                              for r in runs]

    width = max(48, *(len(k) for k in rows))
    print(f"{args.label} (n={len(runs)} runs)")
    for k, v in rows.items():
        v = np.asarray(v) * (1 if "spearman" in k else 100)
        std = f"{v.std(ddof=1):5.2f}" if len(v) > 1 else "  n/a"  # one run has no spread; don't print 0.00
        print(f"  {k:{width}s} {v.mean():6.2f} ± {std}")


if __name__ == "__main__":
    main()
