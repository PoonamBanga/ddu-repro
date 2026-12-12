"""Collect results.json files into one table: mean ± std over seeds for each setting.

    python scripts/summarise.py results/sn_seed* --label "ResNet-18 + SN"
    python scripts/summarise.py results/nosn_seed* --label "ResNet-18, no SN"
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
    rows = {"test_accuracy": [r["test_accuracy"] for r in runs], "test_ece": [r["test_ece"] for r in runs]}
    for ood, by_score in runs[0]["ood_auroc"].items():
        for score in by_score:
            rows[f"auroc[{ood}][{score}]"] = [r["ood_auroc"][ood][score] for r in runs]

    print(f"{args.label} (n={len(runs)} runs)")
    for k, v in rows.items():
        v = np.asarray(v) * 100
        std = f"{v.std(ddof=1):5.2f}" if len(v) > 1 else "  n/a"  # one run has no spread; don't print 0.00
        print(f"  {k:48s} {v.mean():6.2f} ± {std}")


if __name__ == "__main__":
    main()
