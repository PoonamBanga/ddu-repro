"""Deep-ensemble baseline for Claim 1: average the softmax of several no-SN models.

Run scripts/evaluate.py on each member first; this script reuses their cached logits.

    python scripts/evaluate_ensemble.py --members results/nosn_seed0 results/nosn_seed1 results/nosn_seed2 \
        --out results/ensemble_nosn

DDU compares against a 5-member ensemble. With 3 seeds you have a 3-member
ensemble: report that as a deviation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ddu.metrics import accuracy, entropy, expected_calibration_error, ood_auroc, softmax  # noqa: E402

SETS = ["cifar10_test", "svhn_test", "cifar100_test"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--members", nargs="+", required=True, help="output folders from evaluate.py")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    scores, labels, mean_probs = {}, None, {}
    for name in SETS:
        member_probs = []
        for m in args.members:
            z = np.load(Path(m) / "features" / f"{name}.npz")
            member_probs.append(softmax(z["logits"]))
            labels = z["labels"] if name == "cifar10_test" else labels
        member_probs = np.stack(member_probs)            # (M, N, C)
        mean = member_probs.mean(0)
        pred_entropy = entropy(mean)
        expected_entropy = np.mean([entropy(pm) for pm in member_probs], axis=0)
        scores[name] = {"predictive_entropy": pred_entropy, "mutual_information": pred_entropy - expected_entropy}
        mean_probs[name] = mean

    results = {
        "members": args.members,
        "test_accuracy": accuracy(mean_probs["cifar10_test"], labels),
        "test_ece": expected_calibration_error(mean_probs["cifar10_test"], labels),
        "ood_auroc": {
            ood: {s: ood_auroc(scores["cifar10_test"][s], scores[ood][s]) for s in scores[ood]}
            for ood in ["svhn_test", "cifar100_test"]
        },
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
