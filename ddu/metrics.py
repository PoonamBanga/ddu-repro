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
    y = np.concatenate([np.zeros(len(id_uncertainty)), np.ones(len(ood_uncertainty))])
    s = np.concatenate([id_uncertainty, ood_uncertainty])
    return float(roc_auc_score(y, s))


def accuracy(probs, labels) -> float:
    return float((np.asarray(probs).argmax(1) == np.asarray(labels)).mean())


def expected_calibration_error(probs, labels, n_bins: int = 15) -> float:
    probs = np.asarray(probs)
    conf = probs.max(1)
    correct = probs.argmax(1) == np.asarray(labels)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)
