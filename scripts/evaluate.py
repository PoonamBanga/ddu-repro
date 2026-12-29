"""Evaluate one trained model: accuracy, ECE, and OOD AUROC for softmax entropy,
MSP and GDA feature density (Claims 1 and 2).

    python scripts/evaluate.py --ckpt runs/sn_seed0/final.pt --out results/sn_seed0

Also saves logits and features to <out>/features/*.npz, so you can re-analyse
on CPU without the GPU, and so Project 1 can reuse them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ddu.data import get_loader, train_indices  # noqa: E402
from ddu.gmm import GaussianDensity  # noqa: E402
from ddu.metrics import (accuracy, auroc_per_score, expected_calibration_error, softmax,  # noqa: E402
                         softmax_and_density_scores)
from ddu.utils import get_device, load_model_from_checkpoint, load_or_extract_features  # noqa: E402

FEATURE_SETS = {  # name: (dataset, train split?)
    # Used only to fit the Gaussians: the 45k images the model trained on (not the 5k held out),
    # as in the official code.
    "cifar10_train": ("cifar10", True),
    "cifar10_test": ("cifar10", False),
    "svhn_test": ("svhn", False),
    "cifar100_test": ("cifar100", False),
}
OOD_SETS = ["svhn_test", "cifar100_test"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--covariance", default="full", choices=["full", "tied"])
    p.add_argument("--limit", type=int, default=0, help="use only N images per set (smoke tests)")
    return p.parse_args()


def load_features(args, model, device):
    """{set name: (logits, features, labels)}, extracted with the model or read from the cache."""
    fit_indices = train_indices(model.train_args["holdout"], model.train_args["seed"])
    data = {}
    for name, (dataset, train) in FEATURE_SETS.items():
        def make_loader():
            return get_loader(dataset, args.data_dir, train=train, batch_size=args.batch_size,
                              num_workers=args.num_workers, limit=args.limit,
                              indices=fit_indices if name == "cifar10_train" else None)
        data[name] = load_or_extract_features(args.out, name, model, make_loader, device)
    return data


def compute_results(data, covariance):
    _, train_features, train_labels = data["cifar10_train"]
    gda = GaussianDensity(covariance).fit(train_features, train_labels, classes=np.arange(10))

    scores = {}
    for name in ["cifar10_test", *OOD_SETS]:
        logits, features, _ = data[name]
        scores[name] = softmax_and_density_scores(logits, gda.log_density(features))

    test_logits, _, test_labels = data["cifar10_test"]
    test_probs = softmax(test_logits)
    return {
        "covariance": covariance,
        "gda_jitter": gda.jitter_,
        "gda_fit_images": int(len(train_labels)),
        "test_accuracy": accuracy(test_probs, test_labels),
        "test_ece": expected_calibration_error(test_probs, test_labels),
        "ood_auroc": {ood: auroc_per_score(scores["cifar10_test"], scores[ood]) for ood in OOD_SETS},
    }


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model = load_model_from_checkpoint(args.ckpt, device)
    if model.train_args.get("dataset", "cifar10") != "cifar10":
        sys.exit(f"{args.ckpt} was trained on {model.train_args['dataset']}: use scripts/evaluate_dirty_mnist.py")

    data = load_features(args, model, device)
    results = {"ckpt": args.ckpt, **compute_results(data, args.covariance)}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
