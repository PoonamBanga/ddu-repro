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

from .data import locate_dirty_mnist_items
from .gmm import GaussianDensity
from .metrics import accuracy, auroc_per_score, entropy, expected_calibration_error, softmax

N_MNIST_TRAIN = 60000  # MNIST comes first in Dirty-MNIST, so indices >= 60,000 are ambiguous
TEST_SETS = ["mnist_test", "amnist_test", "fashion_mnist_test"]


def density_fit_pairs(data, indices):
    """Features and labels of exactly the Dirty-MNIST (image, label) pairs a run trained on.

    indices: the run's training indices into the 120,000 Dirty-MNIST pairs (None = all).
    With --limit (smoke tests) only the first few images were extracted; pairs whose image is
    missing are dropped.
    """
    _, mnist_features, mnist_labels = data["mnist_train"]
    _, ambiguous_features, ambiguous_labels = data["amnist_train"]
    labels_per_image = ambiguous_labels.shape[1]
    if indices is None:
        indices = np.arange(N_MNIST_TRAIN + len(ambiguous_labels) * labels_per_image)
    is_mnist, row, label_col = locate_dirty_mnist_items(indices, N_MNIST_TRAIN, labels_per_image)
    extracted = np.where(is_mnist, row < len(mnist_labels), row < len(ambiguous_labels))
    is_mnist, row, label_col = is_mnist[extracted], row[extracted], label_col[extracted]
    is_ambiguous = ~is_mnist

    features = np.empty((len(row), mnist_features.shape[1]), dtype=mnist_features.dtype)
    labels = np.empty(len(row), dtype=np.int64)
    features[is_mnist] = mnist_features[row[is_mnist]]
    labels[is_mnist] = mnist_labels[row[is_mnist]]
    features[is_ambiguous] = ambiguous_features[row[is_ambiguous]]
    labels[is_ambiguous] = ambiguous_labels[row[is_ambiguous], label_col[is_ambiguous]]
    return features, labels


def fit_gda(data, indices, covariance="full") -> GaussianDensity:
    features, labels = density_fit_pairs(data, indices)
    gda = GaussianDensity(covariance).fit(features, labels, classes=np.arange(10))
    gda.n_fit_ = len(labels)
    return gda


def score_test_sets(data, gda):
    """Per test set: softmax entropy and GDA log-density (higher log-density = more in-distribution)."""
    scores = {}
    for name in TEST_SETS:
        logits, features, _ = data[name]
        scores[name] = {"softmax_entropy": entropy(softmax(logits)), "log_density": gda.log_density(features)}
    return scores


def as_uncertainty(set_scores):
    """Uncertainty scores (higher = more uncertain) from score_test_sets() output for one set."""
    return {"softmax_entropy": set_scores["softmax_entropy"], "gda_density": -set_scores["log_density"]}


def label_entropy(image_labels: np.ndarray) -> np.ndarray:
    """Entropy of each image's empirical label distribution. image_labels: (images, labels per image)."""
    counts = np.stack([(image_labels == c).sum(1) for c in range(10)], axis=1)
    return entropy(counts / image_labels.shape[1])


def compute_results(data, gda, scores):
    """Everything evaluate_dirty_mnist.py writes to results.json about the model's uncertainty."""
    mnist_logits, _, mnist_labels = data["mnist_test"]
    ambiguous_logits, _, ambiguous_labels = data["amnist_test"]
    labels_per_image = ambiguous_labels.shape[1]

    uncertainty = {name: as_uncertainty(scores[name]) for name in TEST_SETS}
    clean, ambiguous, ood = (uncertainty[name] for name in TEST_SETS)

    # Table 9's Dirty-MNIST test set: MNIST test + each Ambiguous-MNIST test image once per label.
    dirty_probs = np.concatenate([softmax(mnist_logits),
                                  np.repeat(softmax(ambiguous_logits), labels_per_image, axis=0)])
    dirty_labels = np.concatenate([mnist_labels, ambiguous_labels.reshape(-1)])
    dirty = {score: np.concatenate([clean[score], np.repeat(ambiguous[score], labels_per_image)])
             for score in clean}

    label_noise = label_entropy(ambiguous_labels)
    return {
        "gda_jitter": gda.jitter_,
        "gda_fit_pairs": int(gda.n_fit_),  # (image, label) pairs: 108,000 for a full run
        "test_accuracy": accuracy(dirty_probs, dirty_labels),
        "test_ece": expected_calibration_error(dirty_probs, dirty_labels),
        "mnist_test_accuracy": accuracy(softmax(mnist_logits), mnist_labels),
        # Paper Table 9: Dirty-MNIST test (in-distribution) vs Fashion-MNIST (OOD).
        "ood_auroc": {"fashion_mnist_test": auroc_per_score(dirty, ood)},
        # The Claim 3 pattern. Entropy should separate ambiguous from clean digits (aleatoric) but
        # not ambiguous digits from OOD; density should do the opposite.
        "claim3_auroc": {
            "mnist_vs_ambiguous": auroc_per_score(clean, ambiguous),
            "ambiguous_vs_fashion_mnist": auroc_per_score(ambiguous, ood),
        },
        # Not in the paper: Spearman correlation, over the Ambiguous-MNIST test images, between each
        # uncertainty score and the entropy of the image's 10 sampled labels (its aleatoric noise).
        "claim3_spearman_vs_label_entropy": {
            score: float(spearmanr(ambiguous[score], label_noise).correlation) for score in ambiguous
        },
    }
