"""Uncertainty and evaluation metrics. Uncertainty scores: higher = more uncertain / more OOD."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax as _softmax
from sklearn.metrics import roc_auc_score


def softmax(logits) -> np.ndarray:
    return _softmax(np.asarray(logits, dtype=np.float64), axis=1)


def entropy(probs) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def ood_auroc(id_uncertainty, ood_uncertainty) -> float:
    """AUROC for telling OOD (positive) from in-distribution, using an uncertainty score."""
    is_ood = np.concatenate([np.zeros(len(id_uncertainty)), np.ones(len(ood_uncertainty))])
    uncertainty = np.concatenate([id_uncertainty, ood_uncertainty])
    return float(roc_auc_score(is_ood, uncertainty))


def softmax_and_density_scores(logits, log_density) -> dict:
    """The three uncertainty scores compared on CIFAR-10, for one test set (higher = more uncertain)."""
    probs = softmax(logits)
    return {"softmax_entropy": entropy(probs), "msp": -probs.max(1), "gda_density": -log_density}


def auroc_per_score(id_scores: dict, ood_scores: dict) -> dict:
    """ood_auroc for each score name; both arguments map a score name to one value per image."""
    return {name: ood_auroc(id_scores[name], ood_scores[name]) for name in ood_scores}


def accuracy(probs, labels) -> float:
    return float((np.asarray(probs).argmax(1) == np.asarray(labels)).mean())


def expected_calibration_error(probs, labels, n_bins: int = 15) -> float:
    probs = np.asarray(probs)
    confidence = probs.max(1)
    correct = probs.argmax(1) == np.asarray(labels)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)
