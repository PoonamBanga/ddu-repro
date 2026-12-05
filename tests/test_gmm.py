import numpy as np
import pytest
from scipy.stats import multivariate_normal

from ddu.gmm import GaussianDensity


def _blobs(n=400, d=5, seed=0):
    rng = np.random.RandomState(seed)
    x0 = rng.randn(n, d)
    x1 = rng.randn(n, d) * 0.5 + 6.0
    return np.vstack([x0, x1]), np.array([0] * n + [1] * n)


@pytest.mark.parametrize("covariance", ["full", "tied"])
def test_density_lower_far_from_data(covariance):
    x, y = _blobs()
    g = GaussianDensity(covariance).fit(x, y)
    near = g.log_density(np.zeros((1, 5)))
    far = g.log_density(np.full((1, 5), 40.0))
    assert near[0] > far[0]


def test_full_matches_scipy():
    x, y = _blobs()
    g = GaussianDensity("full").fit(x, y)
    q = np.random.RandomState(1).randn(10, 5)
    ours = g.class_log_likelihoods(q)[:, 0]
    ref = multivariate_normal(g.means_[0], np.cov(x[y == 0], rowvar=False)).logpdf(q)
    np.testing.assert_allclose(ours, ref, rtol=1e-6)
    assert g.jitter_ == 0.0


def test_tied_mahalanobis_matches_bruteforce():
    x, y = _blobs()
    g = GaussianDensity("tied").fit(x, y)
    q = np.random.RandomState(2).randn(7, 5)
    cov = g.chols_[0] @ g.chols_[0].T
    inv = np.linalg.inv(cov)
    brute = np.array([[(qi - m) @ inv @ (qi - m) for m in g.means_] for qi in q])
    np.testing.assert_allclose(g.mahalanobis(q, chunk_size=3), brute, rtol=1e-6)


def test_class_subset():
    x, y = _blobs()
    g = GaussianDensity("tied").fit(x, y)
    q = np.zeros((3, 5))
    assert g.mahalanobis(q, class_subset=[1]).shape == (3, 1)
    np.testing.assert_allclose(g.mahalanobis(q, class_subset=[1])[:, 0], g.mahalanobis(q)[:, 1])


def test_jitter_used_when_singular():
    rng = np.random.RandomState(0)
    x = rng.randn(4, 10)  # fewer samples than dimensions: singular covariance
    g = GaussianDensity("full").fit(np.vstack([x, x + 1]), np.array([0] * 4 + [1] * 4))
    assert g.jitter_ > 0
    assert np.isfinite(g.log_density(x)).all()
