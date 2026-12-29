"""Evaluate one Dirty-MNIST model for Claim 3: softmax entropy should capture aleatoric
uncertainty (ambiguous digits) and feature density epistemic uncertainty (Fashion-MNIST).

    python scripts/evaluate_dirty_mnist.py --ckpt runs/dmnist_sn_seed0/final.pt --out results/dmnist_sn_seed0

Writes <out>/results.json:
  test_accuracy, test_ece      on the Dirty-MNIST test set (paper Table 9's ECE; this one is before
                               temperature scaling)
  mnist_test_accuracy          clean MNIST test digits only
  ood_auroc                    Dirty-MNIST test vs Fashion-MNIST (paper Table 9)
  claim3_auroc                 MNIST vs Ambiguous-MNIST test, and Ambiguous-MNIST vs Fashion-MNIST
  claim3_spearman_vs_label_entropy   (not in the paper) see ddu/dirty_mnist_metrics.py

The Gaussians are fitted on the (image, label) pairs the run trained on: its 108,000 of the
120,000 Dirty-MNIST training pairs, as in the official code. Logits and features of each unique
image are cached in <out>/features/*.npz; plot_dirty_mnist.py draws the histograms from them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from ddu.data import (AMNIST_URL, TRAIN_SIZES, load_ambiguous_mnist, load_mnist,  # noqa: E402
                      train_indices)
from ddu.dirty_mnist_metrics import compute_results, fit_gda, score_test_sets  # noqa: E402
from ddu.utils import get_device, load_model_from_checkpoint, load_or_extract_features  # noqa: E402

FEATURE_SETS = {  # name: (dataset, train split?)
    "mnist_train": ("mnist", True),
    "amnist_train": ("ambiguous_mnist", True),
    "mnist_test": ("mnist", False),
    "amnist_test": ("ambiguous_mnist", False),
    "fashion_mnist_test": ("fashion_mnist", False),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--covariance", default="full", choices=["full", "tied"])
    p.add_argument("--limit", type=int, default=0, help="use only N images per set (smoke tests)")
    return p.parse_args()


def load_features(args, model, device):
    """{set name: (logits, features, labels)}, extracted with the model or read from the cache."""
    data = {}
    for name, (dataset, train) in FEATURE_SETS.items():
        def make_loader():
            if dataset == "ambiguous_mnist":
                images, labels = load_ambiguous_mnist(args.data_dir, train)  # labels (N, 10)
            else:
                images, labels = load_mnist(dataset, args.data_dir, train)
            if args.limit:
                images, labels = images[:args.limit], labels[:args.limit]
            # Tensors are already in memory and normalised: no workers needed.
            return DataLoader(TensorDataset(images, labels), batch_size=args.batch_size, shuffle=False)
        data[name] = load_or_extract_features(args.out, name, model, make_loader, device)
    return data


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model = load_model_from_checkpoint(args.ckpt, device)
    train_args = model.train_args
    if train_args.get("dataset") != "dirty_mnist":
        sys.exit(f"{args.ckpt} was not trained on Dirty-MNIST: use scripts/evaluate.py")

    data = load_features(args, model, device)
    fit_indices = train_indices(train_args["holdout"], train_args["seed"], TRAIN_SIZES["dirty_mnist"])
    gda = fit_gda(data, fit_indices, args.covariance)
    results = {"ckpt": args.ckpt, "covariance": args.covariance, "amnist_url": AMNIST_URL,
               # plot_dirty_mnist.py rebuilds the density-fit pairs from these, without the checkpoint
               "train_seed": train_args["seed"], "train_holdout": train_args["holdout"],
               **compute_results(data, gda, score_test_sets(data, gda))}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
