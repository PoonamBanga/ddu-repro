"""CIFAR-10 (in-distribution), SVHN and CIFAR-100 (OOD) loaders.

All datasets use CIFAR-10's normalisation statistics: the model only ever sees
inputs preprocessed the way it was trained.
"""
from __future__ import annotations

import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets

# Exactly as in the official code (data/ood_detection/cifar10.py). The std is the widely
# copied (0.2023, 0.1994, 0.2010), not the true per-channel std (~0.247, 0.243, 0.261);
# keep theirs so the reproduction matches.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def train_transform():
    return T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def test_transform():
    return T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


def get_dataset(name: str, root: str, train: bool, augment: bool = False) -> Dataset:
    tf = train_transform() if augment else test_transform()
    if name == "cifar10":
        return datasets.CIFAR10(root, train=train, transform=tf, download=True)
    if name == "cifar100":
        return datasets.CIFAR100(root, train=train, transform=tf, download=True)
    if name == "svhn":
        return datasets.SVHN(root, split="train" if train else "test", transform=tf, download=True)
    raise ValueError(f"unknown dataset {name}")


def holdout_split(n: int, holdout: int, seed: int):
    """Indices for (train, held-out validation). The official code trains on 45,000 CIFAR-10
    images and holds out 5,000 (val_size=0.1, split seeded by the run seed)."""
    import numpy as np
    perm = np.random.RandomState(seed).permutation(n)
    return sorted(perm[holdout:].tolist()), sorted(perm[:holdout].tolist())


def train_indices(holdout: int, seed: int):
    """The CIFAR-10 training images a run was trained on (None = all 50,000).

    train.py trains on these, and evaluate.py fits the Gaussian density on the same images,
    as the official code does (its gmm_fit uses train_loader, i.e. without the 10% val split).
    """
    return holdout_split(50000, holdout, seed)[0] if holdout else None


def get_loader(name: str, root: str, train: bool, batch_size: int, augment: bool = False,
               shuffle: bool = False, num_workers: int = 2, limit: int = 0, indices=None) -> DataLoader:
    ds = get_dataset(name, root, train, augment)
    if indices is not None:
        ds = Subset(ds, indices)
    if limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=True, drop_last=False)
