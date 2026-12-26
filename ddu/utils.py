from __future__ import annotations

import random

import numpy as np
import torch

from .models import ResNet18


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    in_channels, input_size = INPUT_SHAPES[args.get("dataset", "cifar10")]
    return ResNet18(num_classes=10, spectral_norm=args["spectral_norm"], mod=args.get("mod", False),
                    coeff=args["coeff"], in_channels=in_channels, input_size=input_size)


def load_model_from_checkpoint(path: str, device="cpu") -> ResNet18:
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["args"])
    model.load_state_dict(ckpt["model"])
    model.train_args = ckpt["args"]  # evaluate.py needs the seed and holdout to rebuild the training split
    return model.to(device).eval()


@torch.no_grad()
def extract(model, loader, device):
    """Run the model once; return logits, penultimate features and labels as numpy arrays."""
    model.eval()
    logits, feats, labels = [], [], []
    for x, y in loader:
        f = model.features(x.to(device, non_blocking=device.type == "cuda"))  # unsafe on Apple MPS
        logits.append(model.fc(f).float().cpu())
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(feats).numpy(), torch.cat(labels).numpy()
