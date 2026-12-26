"""Claim 3 metrics: softmax entropy captures aleatoric uncertainty, feature density epistemic.

Works on cached model outputs, so evaluate_dirty_mnist.py and plot_dirty_mnist.py compute the
same numbers. `data` maps a set name to (logits, features, labels):

  mnist_train, amnist_train   unique training images; amnist labels are (N, k), k = 10
  mnist_test, amnist_test     unique test images (MNIST: clean, Ambiguous-MNIST: aleatoric)
  fashion_mnist_test          OOD (epistemic)

Ambiguous-MNIST images are stored and scored once each. The official data repeats each image
once per label with no noise, so the copies are identical inputs; where the official
composition matters (the density fit, and Table 9's Dirty-MNIST test set) the scores are
repeated k times instead of running the network k times.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .data import dirty_mnist_parts
from .gmm import GaussianDensity
from .metrics import accuracy, entropy, expected_calibration_error, ood_auroc, softmax

N_MNIST_TRAIN = 60000  # MNIST comes first in Dirty-MNIST, so indices >= 60,000 are ambiguous
TEST_SETS = ["mnist_test", "amnist_test", "fashion_mnist_test"]


def fit_set(data, indices):
    """Features and labels of exactly the Dirty-MNIST (image, label) pairs a run trained on.

    indices: the run's training indices into the 120,000 Dirty-MNIST pairs (None = all).
    With --limit (smoke tests) only the first few images were extracted; pairs whose image is
    missing are dropped.
    """
    _, mnist_f, mnist_y = data["mnist_train"]
    _, amb_f, amb_y = data["amnist_train"]
    k = amb_y.shape[1]
    if indices is None:
        indices = np.arange(N_MNIST_TRAIN + len(amb_y) * k)
    is_mnist, row, col = dirty_mnist_parts(indices, N_MNIST_TRAIN, k)
    keep = np.where(is_mnist, row < len(mnist_y), row < len(amb_y))
    is_mnist, row, col = is_mnist[keep], row[keep], col[keep]
    feats = np.empty((len(row), mnist_f.shape[1]), dtype=mnist_f.dtype)
    labels = np.empty(len(row), dtype=np.int64)
    feats[is_mnist] = mnist_f[row[is_mnist]]
    labels[is_mnist] = mnist_y[row[is_mnist]]
    amb = ~is_mnist
    feats[amb] = amb_f[row[amb]]
    labels[amb] = amb_y[row[amb], col[amb]]
    return feats, labels


def fit_gda(data, indices, covariance="full") -> GaussianDensity:
    feats, labels = fit_set(data, indices)
    gda = GaussianDensity(covariance).fit(feats, labels, classes=np.arange(10))
    gda.n_fit_ = len(labels)
    return gda


def scores(data, gda):
    """Per test set: softmax entropy and GDA log-density (higher log-density = more in-distribution)."""
    out = {}
    for name in TEST_SETS:
        logits, feats, _ = data[name]
        out[name] = {"softmax_entropy": entropy(softmax(logits)), "log_density": gda.log_density(feats)}
    return out


def uncertainty(s):
    """Uncertainty scores (higher = more uncertain) from scores() output for one set."""
    return {"softmax_entropy": s["softmax_entropy"], "gda_density": -s["log_density"]}


def label_entropy(labels_nk: np.ndarray) -> np.ndarray:
    """Entropy of each image's empirical label distribution (k sampled labels per image)."""
    counts = np.stack([(labels_nk == c).sum(1) for c in range(10)], axis=1)
    return entropy(counts / labels_nk.shape[1])


def results(data, gda, sc):
    k = data["amnist_test"][2].shape[1]
    u = {name: uncertainty(sc[name]) for name in TEST_SETS}

    # Table 9's Dirty-MNIST test set: MNIST test + each Ambiguous-MNIST test image once per label.
    m_logits, _, m_y = data["mnist_test"]
    a_logits, _, a_y = data["amnist_test"]
    dirty_probs = np.concatenate([softmax(m_logits), np.repeat(softmax(a_logits), k, axis=0)])
    dirty_labels = np.concatenate([m_y, a_y.reshape(-1)])
    dirty_u = {s: np.concatenate([u["mnist_test"][s], np.repeat(u["amnist_test"][s], k)]) for s in u["mnist_test"]}

    def aurocs(neg, pos):
        return {s: ood_auroc(neg[s], pos[s]) for s in neg}

    amb_label_h = label_entropy(a_y)
    return {
        "gda_jitter": gda.jitter_,
        "gda_fit_pairs": int(gda.n_fit_),  # (image, label) pairs: 108,000 for a full run
        "test_accuracy": accuracy(dirty_probs, dirty_labels),
        "test_ece": expected_calibration_error(dirty_probs, dirty_labels),
        "mnist_test_accuracy": accuracy(softmax(m_logits), m_y),
        # Paper Table 9: Dirty-MNIST test (in-distribution) vs Fashion-MNIST (OOD).
        "ood_auroc": {"fashion_mnist_test": aurocs(dirty_u, u["fashion_mnist_test"])},
        # The Claim 3 pattern. Entropy should separate ambiguous from clean digits (aleatoric) but
        # not ambiguous digits from OOD; density should do the opposite.
        "claim3_auroc": {
            "mnist_vs_ambiguous": aurocs(u["mnist_test"], u["amnist_test"]),
            "ambiguous_vs_fashion_mnist": aurocs(u["amnist_test"], u["fashion_mnist_test"]),
        },
        # Not in the paper: Spearman correlation, over the Ambiguous-MNIST test images, between each
        # uncertainty score and the entropy of the image's 10 sampled labels (its aleatoric noise).
        "claim3_spearman_vs_label_entropy": {
            s: float(spearmanr(u["amnist_test"][s], amb_label_h).correlation) for s in u["amnist_test"]
        },
    }
