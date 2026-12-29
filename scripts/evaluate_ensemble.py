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

from ddu.metrics import (accuracy, auroc_per_score, entropy, expected_calibration_error,  # noqa: E402
                         softmax)
from ddu.utils import load_cached_features  # noqa: E402

OOD_SETS = ["svhn_test", "cifar100_test"]


def ensemble_scores(member_probs):
    """Uncertainty scores of an ensemble from its members' softmax, shape (members, images, classes)."""
    predictive_entropy = entropy(member_probs.mean(0))
    expected_entropy = np.mean([entropy(probs) for probs in member_probs], axis=0)
    return {"predictive_entropy": predictive_entropy, "mutual_information": predictive_entropy - expected_entropy}


def compute_results(members):
    member_probs = {name: np.stack([softmax(load_cached_features(member, name)[0]) for member in members])
                    for name in ["cifar10_test", *OOD_SETS]}
    scores = {name: ensemble_scores(probs) for name, probs in member_probs.items()}
    test_probs = member_probs["cifar10_test"].mean(0)
    _, _, test_labels = load_cached_features(members[0], "cifar10_test")
    return {
        "members": members,
        "test_accuracy": accuracy(test_probs, test_labels),
        "test_ece": expected_calibration_error(test_probs, test_labels),
        "ood_auroc": {ood: auroc_per_score(scores["cifar10_test"], scores[ood]) for ood in OOD_SETS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--members", nargs="+", required=True, help="output folders from evaluate.py")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    results = compute_results(args.members)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
