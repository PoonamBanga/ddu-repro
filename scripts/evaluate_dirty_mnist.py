"""Evaluate one Dirty-MNIST model for Claim 3: softmax entropy should capture aleatoric
uncertainty (ambiguous digits) and feature density epistemic uncertainty (Fashion-MNIST).

    python scripts/evaluate_dirty_mnist.py --ckpt runs/dmnist_sn_seed0/final.pt --out results/dmnist_sn_seed0

Writes <out>/results.json:
  test_accuracy, test_ece      on the Dirty-MNIST test set (paper Table 9's ECE; ours is before
                               temperature scaling)
  mnist_test_accuracy          clean MNIST test digits only
  ood_auroc                    Dirty-MNIST test vs Fashion-MNIST (paper Table 9)
  claim3_auroc                 MNIST vs Ambiguous-MNIST test, and Ambiguous-MNIST vs Fashion-MNIST
  claim3_spearman_vs_label_entropy   (not in the paper) see ddu/claim3.py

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

import numpy as np  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from ddu import claim3  # noqa: E402
from ddu.data import AMNIST_URL, TRAIN_SIZES, ambiguous_mnist_unique, mnist_tensors, train_indices  # noqa: E402
from ddu.utils import extract, get_device, load_model_from_checkpoint  # noqa: E402

SETS = {  # name: (source, train split?)
    "mnist_train": ("mnist", True),
    "amnist_train": ("amnist", True),
    "mnist_test": ("mnist", False),
    "amnist_test": ("amnist", False),
    "fashion_mnist_test": ("fashion_mnist", False),
}


def load_tensors(source, root, train):
    if source == "amnist":
        return ambiguous_mnist_unique(root, train)  # labels (N, 10)
    return mnist_tensors(source, root, train)


def load_features(out: Path, data_dir, model, device, batch_size, limit):
    data = {}
    for name, (source, train) in SETS.items():
        cache = out / "features" / f"{name}.npz"
        if cache.exists():
            z = np.load(cache)
            data[name] = (z["logits"], z["features"], z["labels"])
            continue
        x, y = load_tensors(source, data_dir, train)
        if limit:
            x, y = x[:limit], y[:limit]
        # Tensors are already in memory and normalised: no workers needed.
        loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)
        logits, feats, labels = extract(model, loader, device)
        np.savez(cache, logits=logits, features=feats, labels=labels)
        data[name] = (logits, feats, labels)
        print(f"extracted {name}: {len(labels)} images")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--covariance", default="full", choices=["full", "tied"])
    p.add_argument("--limit", type=int, default=0, help="use only N images per set (smoke tests)")
    args = p.parse_args()

    out = Path(args.out)
    (out / "features").mkdir(parents=True, exist_ok=True)
    device = get_device()
    model = load_model_from_checkpoint(args.ckpt, device)
    train_args = model.train_args
    if train_args.get("dataset") != "dirty_mnist":
        sys.exit(f"{args.ckpt} was not trained on Dirty-MNIST: use scripts/evaluate.py")

    data = load_features(out, args.data_dir, model, device, args.batch_size, args.limit)
    fit_idx = train_indices(train_args["holdout"], train_args["seed"], TRAIN_SIZES["dirty_mnist"])
    gda = claim3.fit_gda(data, fit_idx, args.covariance)
    res = {"ckpt": args.ckpt, "covariance": args.covariance, "amnist_url": AMNIST_URL,
           # plot_dirty_mnist.py rebuilds the density-fit pairs from these, without the checkpoint
           "train_seed": train_args["seed"], "train_holdout": train_args["holdout"],
           **claim3.results(data, gda, claim3.scores(data, gda))}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
