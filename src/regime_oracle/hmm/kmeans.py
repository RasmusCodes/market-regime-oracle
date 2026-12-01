"""k-means with k-means++ seeding (Arthur and Vassilvitskii 2007), used to initialise EM.

EM for mixtures and HMMs only finds a local maximum, so the starting point matters. k-means gives a cheap,
sensible partition: seeds are drawn with probability proportional to the squared distance to the nearest
existing seed, then Lloyd iterations alternate assignment and centroid updates until nothing changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["KMeansResult", "kmeans", "kmeans_pp_seeds"]


@dataclass
class KMeansResult:
    centers: np.ndarray
    labels: np.ndarray
    inertia: float
    n_iter: int


def kmeans_pp_seeds(X, k: int, rng) -> np.ndarray:
    X = np.asarray(X, float)
    n = len(X)
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        tot = d2.sum()
        idx = rng.integers(n) if tot <= 0 else int(np.searchsorted(np.cumsum(d2), rng.random() * tot))
        centers[j] = X[min(idx, n - 1)]
        d2 = np.minimum(d2, ((X - centers[j]) ** 2).sum(axis=1))
    return centers


def _lloyd(X, centers, max_iter: int):
    labels = None
    for it in range(1, max_iter + 1):
        D = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new = D.argmin(axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(len(centers)):
            pts = X[labels == j]
            if len(pts):
                centers[j] = pts.mean(axis=0)
    D = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = D.argmin(axis=1)
    return centers, labels, float(D[np.arange(len(X)), labels].sum()), it


def kmeans(X, k: int, rng=None, n_init: int = 4, max_iter: int = 100, standardize: bool = True) -> KMeansResult:
    """Best of ``n_init`` k-means++ runs (lowest within-cluster sum of squares). With ``standardize`` the
    features are scaled to unit variance first so one wide feature does not dominate the distances."""
    rng = np.random.default_rng(rng)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xs = (X - mu) / sd if standardize else X
    best = None
    for _ in range(max(1, n_init)):
        c, lab, inertia, it = _lloyd(Xs, kmeans_pp_seeds(Xs, k, rng), max_iter)
        if best is None or inertia < best.inertia:
            best = KMeansResult(c * sd + mu if standardize else c, lab, inertia, it)
    return best
