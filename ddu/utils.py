"""Seeding, run-name check, checkpoint loading, and feature extraction with a cache on disk."""
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch

from .models import ResNet18


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


RUN_NAME = re.compile(r"^(?P<dmnist>dmnist_)?(?P<no_residual>no_residual_)?(?P<arm>sn|nosn)_seed(?P<seed>\d+)$")


def run_name_mismatch(out: str, dataset: str, spectral_norm: bool, seed: int, mod: bool,
                      no_residual: bool = False) -> str | None:
    """Check that a run folder named like the README's runs (sn_seed1, nosn_seed0, dmnist_sn_seed2,
    no_residual_sn_seed0) was started with the settings its name says. Returns what is wrong, or None.

    Added after a Kaggle version saved a no-SN seed-2 run as runs/sn_seed1: only the name in the
    notebook's RUN dict had been changed. Folders with other names (smoke tests) are not checked.
    """
    m = RUN_NAME.match(Path(out).name)
    if m is None:
        return None
    want = {
        "dataset": "dirty_mnist" if m["dmnist"] else "cifar10",
        "spectral_norm": m["arm"] == "sn",
        "seed": int(m["seed"]),
        # both CIFAR-10 arms use --mod (official command); Dirty-MNIST runs don't (official README)
        "mod": not m["dmnist"],
        "no_residual": bool(m["no_residual"]),
    }
    got = {"dataset": dataset, "spectral_norm": spectral_norm, "seed": seed, "mod": mod,
           "no_residual": no_residual}
    wrong = [f"{k}={got[k]} (name says {want[k]})" for k in want if got[k] != want[k]]
    return f"run folder '{Path(out).name}' does not match its settings: " + ", ".join(wrong) if wrong else None


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# Input shape per training dataset: (channels, pixels).
INPUT_SHAPES = {"cifar10": (3, 32), "dirty_mnist": (1, 28)}


def build_model(args: dict) -> ResNet18:
    # Checkpoints from before Claim 3 have no "dataset": they are all CIFAR-10.
    # Checkpoints from before --no-residual have no "no_residual": they all have residual connections.
    in_channels, input_size = INPUT_SHAPES[args.get("dataset", "cifar10")]
    return ResNet18(num_classes=10, spectral_norm=args["spectral_norm"], mod=args.get("mod", False),
                    coeff=args["coeff"], in_channels=in_channels, input_size=input_size,
                    residual=not args.get("no_residual", False))


def load_model_from_checkpoint(path: str, device="cpu") -> ResNet18:
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["args"])
    model.load_state_dict(ckpt["model"])
    model.train_args = ckpt["args"]  # evaluate.py needs the seed and holdout to rebuild the training split
    return model.to(device).eval()


@torch.no_grad()
def extract_features(model, loader, device):
    """Run the model once; return logits, penultimate features and labels as numpy arrays."""
    model.eval()
    all_logits, all_features, all_labels = [], [], []
    for images, labels in loader:
        features = model.features(images.to(device, non_blocking=device.type == "cuda"))  # unsafe on Apple MPS
        all_logits.append(model.fc(features).float().cpu())
        all_features.append(features.float().cpu())
        all_labels.append(labels)
    return torch.cat(all_logits).numpy(), torch.cat(all_features).numpy(), torch.cat(all_labels).numpy()


def feature_cache_path(results_dir, set_name: str) -> Path:
    return Path(results_dir) / "features" / f"{set_name}.npz"


def load_cached_features(results_dir, set_name: str):
    """(logits, features, labels) of one image set, as saved by the evaluate scripts."""
    cached = np.load(feature_cache_path(results_dir, set_name))
    return cached["logits"], cached["features"], cached["labels"]


def load_or_extract_features(results_dir, set_name: str, model, make_loader, device):
    """Read one image set's (logits, features, labels) from the cache, or run the model and cache them.
    make_loader is a function, so that a cached set needs no dataset."""
    path = feature_cache_path(results_dir, set_name)
    if path.exists():
        return load_cached_features(results_dir, set_name)
    logits, features, labels = extract_features(model, make_loader(), device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, logits=logits, features=features, labels=labels)
    print(f"extracted {set_name}: {len(labels)} images")
    return logits, features, labels
