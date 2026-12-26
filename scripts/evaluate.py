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
from ddu.metrics import (accuracy, entropy, expected_calibration_error, ood_auroc,  # noqa: E402
                         softmax)
from ddu.utils import extract, get_device, load_model_from_checkpoint  # noqa: E402

EVAL_SETS = {
    # Used only to fit the Gaussians: the 45k images the model trained on (not the 5k held out),
    # as in the official code.
    "cifar10_train": ("cifar10", True),
    "cifar10_test": ("cifar10", False),
    "svhn_test": ("svhn", False),
    "cifar100_test": ("cifar100", False),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--covariance", default="full", choices=["full", "tied"])
    p.add_argument("--limit", type=int, default=0, help="use only N images per set (smoke tests)")
    args = p.parse_args()

    out = Path(args.out)
    (out / "features").mkdir(parents=True, exist_ok=True)
    device = get_device()
    model = load_model_from_checkpoint(args.ckpt, device)
    if model.train_args.get("dataset", "cifar10") != "cifar10":
        sys.exit(f"{args.ckpt} was trained on {model.train_args['dataset']}: use scripts/evaluate_dirty_mnist.py")
    fit_idx = train_indices(model.train_args["holdout"], model.train_args["seed"])

    data = {}
    for name, (ds, train) in EVAL_SETS.items():
        cache = out / "features" / f"{name}.npz"
        if cache.exists():
            z = np.load(cache)
            data[name] = (z["logits"], z["features"], z["labels"])
            continue
        loader = get_loader(ds, args.data_dir, train=train, batch_size=args.batch_size,
                            num_workers=args.num_workers, limit=args.limit,
                            indices=fit_idx if name == "cifar10_train" else None)
        logits, feats, labels = extract(model, loader, device)
        np.savez(cache, logits=logits, features=feats, labels=labels)
        data[name] = (logits, feats, labels)
        print(f"extracted {name}: {len(labels)} images")

    _, train_feats, train_labels = data["cifar10_train"]
    gda = GaussianDensity(args.covariance).fit(train_feats, train_labels, classes=np.arange(10))

    scores = {}
    for name in ["cifar10_test", "svhn_test", "cifar100_test"]:
        logits, feats, _ = data[name]
        probs = softmax(logits)
        scores[name] = {
            "softmax_entropy": entropy(probs),
            "msp": -probs.max(1),
            "gda_density": -gda.log_density(feats),  # negated: higher = more uncertain
        }

    test_logits, _, test_labels = data["cifar10_test"]
    test_probs = softmax(test_logits)
    results = {
        "ckpt": args.ckpt,
        "covariance": args.covariance,
        "gda_jitter": gda.jitter_,
        "gda_fit_images": int(len(train_labels)),
        "test_accuracy": accuracy(test_probs, test_labels),
        "test_ece": expected_calibration_error(test_probs, test_labels),
        "ood_auroc": {
            ood: {s: ood_auroc(scores["cifar10_test"][s], scores[ood][s]) for s in scores[ood]}
            for ood in ["svhn_test", "cifar100_test"]
        },
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
