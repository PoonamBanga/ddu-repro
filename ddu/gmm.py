"""Class-conditional Gaussian feature density (the density half of DDU,
Mukhoti et al., CVPR 2023) and the tied-covariance Mahalanobis distance.

    log p(z) = log sum_c pi_c N(z; mu_c, Sigma_c)

Low density means the network has not produced features like these on its
training data, which DDU interprets as epistemic uncertainty.

covariance="full": one covariance per class, as in DDU. Needs many samples per
    class relative to the feature dimension (CIFAR-10: 5000 per class, 512-d).
covariance="tied": one shared covariance. Use when per-class covariances would
    be singular (e.g. ImageNet with ~20 fitting images per class and 768-2048-d
    features). That is "DDU-style" density, not DDU; say so when reporting it.

Identical copies live in ddu-reproduction/ddu/gmm.py and
failure-transfer/ftransfer/gmm.py. If you edit one, copy it to the other.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

# As in the official code (utils/gmm_utils.py): JITTERS = [0, double tiny] + [10**e for e in
# range(-308, 0)], trying each until every covariance is positive definite. We append 1, 10, 100
# as a last resort for high-dimensional features; these are only reached where the official
# list would have failed. Report the value used (self.jitter_).
# Difference from the official code: it adds no class prior (pure logsumexp of class densities).
# With balanced classes the prior is a constant shift, so AUROC is unaffected.
DEFAULT_JITTERS = (0.0, float(np.finfo(np.float64).tiny)) + tuple(10.0 ** p for p in range(-308, 3))

_LOG_2PI = float(np.log(2.0 * np.pi))


class GaussianDensity:
    def __init__(self, covariance: str = "full", jitters: Sequence[float] = DEFAULT_JITTERS):
        if covariance not in ("full", "tied"):
            raise ValueError("covariance must be 'full' or 'tied'")
        self.covariance = covariance
        self.jitters = tuple(jitters)

    def fit(self, features, labels, classes=None) -> "GaussianDensity":
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        classes = np.unique(y) if classes is None else np.asarray(classes)
        d = x.shape[1]
        means, covs, counts = [], [], []
        pooled = np.zeros((d, d))
        n_used = 0
        for c in classes:
            xc = x[y == c]
            if len(xc) < 2:
                raise ValueError(f"class {c} has {len(xc)} samples; need at least 2")
            mu = xc.mean(axis=0)
            centred = xc - mu
            scatter = centred.T @ centred
            means.append(mu)
            counts.append(len(xc))
            if self.covariance == "full":
                covs.append(scatter / (len(xc) - 1))
            else:
                pooled += scatter
                n_used += len(xc)
        if self.covariance == "tied":
            covs = [pooled / (n_used - len(classes))]

        self.classes_ = classes
        self.means_ = np.stack(means)
        counts = np.asarray(counts, dtype=np.float64)
        self.log_priors_ = np.log(counts / counts.sum())

        eye = np.eye(d)
        chols = None
        for jitter in self.jitters:
            try:
                chols = [np.linalg.cholesky(cov + jitter * eye) for cov in covs]
            except np.linalg.LinAlgError:
                continue
            break
        if chols is None:
            raise np.linalg.LinAlgError("no jitter in the list made the covariance positive definite")
        self.jitter_ = jitter
        self.chols_ = chols
        self.logdets_ = np.array([2.0 * np.log(np.diag(L)).sum() for L in chols])
        if self.covariance == "tied":
            self._whitened_means = solve_triangular(chols[0], self.means_.T, lower=True)  # (d, C)
        return self

    def _columns(self, class_subset) -> np.ndarray:
        if class_subset is None:
            return np.arange(len(self.classes_))
        lookup = {c: i for i, c in enumerate(self.classes_.tolist())}
        return np.array([lookup[c] for c in np.asarray(class_subset).tolist()])

    def mahalanobis(self, features, class_subset: Optional[np.ndarray] = None, chunk_size: int = 4096) -> np.ndarray:
        """Squared Mahalanobis distance from each input to each class mean, shape (N, C)."""
        cols = self._columns(class_subset)
        x = np.asarray(features)
        out = np.empty((len(x), len(cols)))
        for start in range(0, len(x), chunk_size):
            xb = np.asarray(x[start:start + chunk_size], dtype=np.float64)
            stop = start + len(xb)
            if self.covariance == "tied":
                z = solve_triangular(self.chols_[0], xb.T, lower=True)  # (d, n)
                m = self._whitened_means[:, cols]
                d2 = (z ** 2).sum(0)[:, None] + (m ** 2).sum(0)[None, :] - 2.0 * (z.T @ m)
                out[start:stop] = np.maximum(d2, 0.0)
            else:
                for j, k in enumerate(cols):
                    z = solve_triangular(self.chols_[k], (xb - self.means_[k]).T, lower=True)
                    out[start:stop, j] = (z ** 2).sum(0)
        return out

    def class_log_likelihoods(self, features, class_subset=None, chunk_size: int = 4096) -> np.ndarray:
        """log N(z; mu_c, Sigma_c) for each class, shape (N, C)."""
        cols = self._columns(class_subset)
        d = self.means_.shape[1]
        logdets = self.logdets_[cols] if self.covariance == "full" else self.logdets_[0]
        return -0.5 * (self.mahalanobis(features, class_subset, chunk_size) + logdets + d * _LOG_2PI)

    def log_density(self, features, class_subset=None, chunk_size: int = 4096) -> np.ndarray:
        """log sum_c pi_c N(z; mu_c, Sigma_c), shape (N,). Priors are renormalised over class_subset."""
        cols = self._columns(class_subset)
        log_priors = self.log_priors_[cols] - logsumexp(self.log_priors_[cols])
        return logsumexp(self.class_log_likelihoods(features, class_subset, chunk_size) + log_priors, axis=1)
