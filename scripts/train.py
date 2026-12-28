"""Train ResNet-18 on CIFAR-10 (Claims 1, 2) or Dirty-MNIST (Claim 3), with or without
spectral normalisation.

Resumable: if <out>/last.pt exists, training continues from it. This matters on
Kaggle, where sessions have time limits.

Example (one of the six runs; both arms use --mod so only SN differs):
    python scripts/train.py --spectral-norm --mod --seed 0 --out runs/sn_seed0
    python scripts/train.py --mod --seed 0 --out runs/nosn_seed0
Claim 3 (official README command: "-sn --coeff 3.0", no "-mod"):
    python scripts/train.py --dataset dirty_mnist --spectral-norm --seed 0 --out runs/dmnist_sn_seed0
Without residual connections (follow-up to Claim 2, not in the paper):
    python scripts/train.py --spectral-norm --mod --no-residual --seed 0 --out runs/no_residual_sn_seed0
Smoke test on CPU:
    python scripts/train.py --epochs 1 --limit 256 --out runs/smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ddu.data import TRAIN_SIZES, get_loader, train_indices  # noqa: E402
from ddu.utils import build_model, get_device, make_grad_scaler, run_name_mismatch, set_seed  # noqa: E402

DATASET_DEFAULTS = {
    "cifar10": {"epochs": 350, "milestones": [150, 250], "holdout": 5000},
    "dirty_mnist": {"epochs": 50, "milestones": [25, 40], "holdout": 12000},
}
# Logged as test_acc: CIFAR-10 test, or MNIST test for Dirty-MNIST (accuracy on the ambiguous
# digits is limited by their label noise, so MNIST shows training progress more clearly).
TEST_SETS = {"cifar10": "cifar10", "dirty_mnist": "mnist"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="cifar10", choices=list(DATASET_DEFAULTS))
    p.add_argument("--spectral-norm", action="store_true", help="'-sn' in the official code")
    p.add_argument("--mod", action="store_true",
                   help="'-mod' in the official code: LeakyReLU + average-pool shortcuts. Their DDU command uses it.")
    p.add_argument("--no-residual", action="store_true",
                   help="remove all shortcuts (not in the official code), to test if they make SN unnecessary")
    p.add_argument("--coeff", type=float, default=3.0, help="SN coefficient (official default 3.0)")
    # Defaults match the official code (utils/args.py, train.py) and paper appendix D.2:
    # SGD, lr 0.1, momentum 0.9, no Nesterov, weight decay 5e-4, 350 epochs, x0.1 at 150 and 250,
    # batch 128, mean cross-entropy, 45k/5k train/validation split.
    # Dirty-MNIST: paper appendix D.1 says 50 epochs, x0.1 at 25 and 40 (the official code's defaults
    # would give 350 epochs; we follow the paper), and the official loader holds out 10% (12k of 120k).
    # --epochs, --milestones and --holdout default to the dataset's values in DATASET_DEFAULTS.
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--milestones", type=int, nargs="+", default=None)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", required=True)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--holdout", type=int, default=None,
                   help="training images held out as validation, as in the official code (0 = train on all)")
    p.add_argument("--limit", type=int, default=0, help="use only N train/test images (smoke tests)")
    args = p.parse_args()
    for k, v in DATASET_DEFAULTS[args.dataset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    # Stop before any training if the folder name (e.g. sn_seed1) contradicts the flags.
    problem = run_name_mismatch(args.out, args.dataset, args.spectral_norm, args.seed, args.mod,
                                args.no_residual)
    if problem:
        p.error(problem)
    return args


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = get_device()
    use_amp = device.type == "cuda" and not args.no_amp
    nb = device.type == "cuda"

    train_idx = train_indices(args.holdout, args.seed, TRAIN_SIZES[args.dataset])
    train_loader = get_loader(args.dataset, args.data_dir, train=True, batch_size=args.batch_size,
                              augment=args.dataset == "cifar10", shuffle=True, num_workers=args.num_workers,
                              limit=args.limit, indices=train_idx)
    test_loader = get_loader(TEST_SETS[args.dataset], args.data_dir, train=False, batch_size=512,
                             num_workers=args.num_workers, limit=args.limit)

    model = build_model(vars(args)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)
    scaler = make_grad_scaler(use_amp)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    last = out / "last.pt"
    if last.exists():
        ckpt = torch.load(last, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        torch.set_rng_state(ckpt["rng_cpu"].cpu())  # map_location moved it to the GPU; RNG state must be on CPU
        print(f"resumed from epoch {start_epoch}")

    log_path = out / "log.jsonl"
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_sum = correct = total = 0
        for x, y in train_loader:
            # non_blocking only on CUDA: on Apple MPS it can copy freed memory (garbage labels, silent 0 loss)
            x, y = x.to(device, non_blocking=nb), y.to(device, non_blocking=nb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        scheduler.step()

        record = {"epoch": epoch, "train_loss": loss_sum / total, "train_acc": correct / total,
                  "lr": optimizer.param_groups[0]["lr"], "elapsed_s": round(time.time() - t0, 1)}
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            record["test_acc"] = evaluate(model, test_loader, device)
        print(json.dumps(record))
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "args": vars(args), "rng_cpu": torch.get_rng_state()}, last)

    test_acc = evaluate(model, test_loader, device)
    torch.save({"model": model.state_dict(), "args": vars(args), "test_acc": test_acc}, out / "final.pt")
    print(f"done: test accuracy {test_acc:.4f}; checkpoint at {out / 'final.pt'}")


if __name__ == "__main__":
    main()
