"""Data loaders.

Claims 1 and 2: CIFAR-10 (in-distribution), SVHN and CIFAR-100 (OOD). All three use CIFAR-10's
normalisation statistics: the model only ever sees inputs preprocessed the way it was trained.

Claim 3: Dirty-MNIST (in-distribution) = MNIST + Ambiguous-MNIST, Fashion-MNIST (OOD). All three
use MNIST's normalisation statistics, as in the official code (data/fast_mnist.py,
data/ambiguous_mnist/, data/fashion_mnist.py). No augmentation: the official Dirty-MNIST loader
accepts an `augment` argument and ignores it.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torchvision.transforms as T
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets
from torchvision.datasets.utils import check_integrity, download_url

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
    if name in MNIST_FAMILY:
        if augment:
            raise ValueError(f"{name}: no augmentation, as in the official Dirty-MNIST code")
        return MNIST_FAMILY[name](root, train)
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


# Training-set sizes, for the train/validation split.
TRAIN_SIZES = {"cifar10": 50000, "dirty_mnist": 120000}


def train_indices(holdout: int, seed: int, n: int = TRAIN_SIZES["cifar10"]):
    """The training images a run was trained on (None = all n).

    train.py trains on these, and the evaluate scripts fit the Gaussian density on the same
    images, as the official code does (its gmm_fit uses train_loader, i.e. without the 10% val
    split). n is 50,000 for CIFAR-10 and 120,000 for Dirty-MNIST.
    """
    return holdout_split(n, holdout, seed)[0] if holdout else None


def get_loader(name: str, root: str, train: bool, batch_size: int, augment: bool = False,
               shuffle: bool = False, num_workers: int = 2, limit: int = 0, indices=None) -> DataLoader:
    ds = get_dataset(name, root, train, augment)
    if indices is not None:
        ds = Subset(ds, indices)
    if limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=True, drop_last=False)


# ---------------------------------------------------------------------------------------------
# Claim 3: Dirty-MNIST
# ---------------------------------------------------------------------------------------------

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

# Ambiguous-MNIST (Mukhoti et al., appendix B), from the release the official DDU README names.
# The md5 sums are the ones BlackHC's ddu_dirty_mnist package pins for its data-v1.0.0 release;
# the data-v0.6.0 files have the same sizes. If the two releases differ, the download fails here
# instead of silently training on other data.
AMNIST_URL = "https://github.com/BlackHC/ddu_dirty_mnist/releases/download/data-v0.6.0/"
AMNIST_FILES = {"amnist_samples.pt": "4f7865093b1d28e34019847fab917722",
                "amnist_labels.pt": "3bfc055a9f91a76d8d493e8b898c3c95"}


def _normalise(x01: torch.Tensor) -> torch.Tensor:
    """Pixels in [0, 1], shape (N, 28, 28) or (N, 1, 28, 28) -> normalised float (N, 1, 28, 28)."""
    return ((x01.float().reshape(-1, 1, 28, 28) - MNIST_MEAN) / MNIST_STD).contiguous()


def mnist_tensors(name: str, root: str, train: bool):
    """MNIST or Fashion-MNIST as normalised tensors, like the official FastMNIST: the whole set is
    preprocessed once instead of image by image. Returns (x (N, 1, 28, 28), labels (N,))."""
    cls = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}[name]
    ds = cls(root, train=train, download=True)
    return _normalise(ds.data.float() / 255.0), ds.targets.long()


def ambiguous_mnist_unique(root: str, train: bool, download: bool = True):
    """The unique Ambiguous-MNIST images and their labels: (x (N, 1, 28, 28), labels (N, k)).

    The release has 12,000 images with k = 10 sampled labels each. The official loader repeats
    each image once per label and takes the first 60,000 (image, label) pairs for training and
    the rest for test, i.e. the first 6,000 images are training images.
    """
    root = Path(root)
    for fname, md5 in AMNIST_FILES.items():
        if not check_integrity(str(root / fname), md5):
            if not download:
                raise FileNotFoundError(f"{root / fname} missing or corrupt")
            download_url(AMNIST_URL + fname, str(root), fname, md5)
    samples = torch.load(root / "amnist_samples.pt", map_location="cpu")
    labels = torch.load(root / "amnist_labels.pt", map_location="cpu").long()
    if labels.ndim != 2 or samples.shape[0] != labels.shape[0] or samples[0].numel() != 28 * 28:
        raise ValueError(f"unexpected Ambiguous-MNIST shapes: samples {tuple(samples.shape)}, "
                         f"labels {tuple(labels.shape)}")
    lo, hi = float(samples.min()), float(samples.max())
    if lo < -1e-6 or hi > 1 + 1e-6:  # the official code normalises them like raw MNIST pixels
        raise ValueError(f"Ambiguous-MNIST samples should be pixels in [0, 1]; got [{lo:.3f}, {hi:.3f}]")
    n_train = len(samples) // 2
    sl = slice(None, n_train) if train else slice(n_train, None)
    return _normalise(samples[sl]), labels[sl]


class AmbiguousMNIST(Dataset):
    """Each image once per label, in the official order: item i is image i // k with label
    labels[i // k, i % k]. No noise is added, as in the official DDU code (BlackHC's package
    adds Gaussian noise with std 0.05 by default; DDU's copy of the loader does not)."""

    def __init__(self, root: str, train: bool, download: bool = True):
        self.x, self.labels = ambiguous_mnist_unique(root, train, download)
        self.k = self.labels.shape[1]

    def __len__(self):
        return len(self.x) * self.k

    def __getitem__(self, i):
        j, c = divmod(i, self.k)
        return self.x[j], self.labels[j, c]


def dirty_mnist(root: str, train: bool) -> Dataset:
    """MNIST followed by Ambiguous-MNIST (120,000 training, 70,000 test pairs), as the official
    ConcatDataset([mnist, AmbiguousMNIST])."""
    return ConcatDataset([TensorDataset(*mnist_tensors("mnist", root, train)), AmbiguousMNIST(root, train)])


def dirty_mnist_parts(indices, n_mnist: int, k: int):
    """Where each Dirty-MNIST item comes from, without loading it.

    Returns (is_mnist, row, label_col) arrays: item i is MNIST image row[i] if is_mnist[i], else
    unique Ambiguous-MNIST image row[i] with label labels[row[i], label_col[i]]. Lets the evaluate
    script extract features of each unique image once and still fit the density on exactly the
    (image, label) pairs the run trained on.
    """
    import numpy as np
    idx = np.asarray(indices)
    is_mnist = idx < n_mnist
    amb = idx - n_mnist
    row = np.where(is_mnist, idx, amb // k)
    col = np.where(is_mnist, -1, amb % k)
    return is_mnist, row, col


MNIST_FAMILY = {
    "mnist": lambda root, train: TensorDataset(*mnist_tensors("mnist", root, train)),
    "fashion_mnist": lambda root, train: TensorDataset(*mnist_tensors("fashion_mnist", root, train)),
    "dirty_mnist": dirty_mnist,
}
