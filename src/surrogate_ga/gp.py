"""A small Gaussian process regressor, and the features that describe a chromosome to it."""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, solve_triangular

from .mission import Mission


def features(chromosomes: list[tuple[int, ...]], mission: Mission) -> np.ndarray:
    """For each target: the drone that flies it and its place in that drone's route."""
    n = mission.n
    out = np.zeros((len(chromosomes), 2 * n))
    for row, chromosome in enumerate(chromosomes):
        drone = place = 0
        for gene in chromosome:
            if gene < n:
                out[row, 2 * gene] = drone / mission.uavs
                out[row, 2 * gene + 1] = place / n
                place += 1
            else:
                drone, place = drone + 1, 0
    return out


def sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.sum(a**2, axis=1)[:, None] + np.sum(b**2, axis=1)[None] - 2 * a @ b.T
    return np.maximum(d, 0.0)


class GaussianProcess:
    """Zero-mean process on standardized targets, RBF kernel with the median pairwise distance as
    length scale. `predict` returns the posterior mean and the standard deviation of a new noisy
    observation: the jitter that keeps the kernel matrix positive definite is part of the prior
    variance, so at a training point the deviation is about its square root, not zero."""

    def __init__(self, noise: float = 1e-4):
        self.noise = noise

    def fit(self, x: np.ndarray, y: np.ndarray) -> GaussianProcess:
        self.x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = float(y.mean())
        self.sd = float(y.std()) or 1.0
        d2 = sq_dist(self.x, self.x)
        apart = d2[np.triu_indices(len(d2), 1)]
        self.scale = float(np.median(apart[apart > 0])) if np.any(apart > 0) else 1.0
        kernel = np.exp(-0.5 * d2 / self.scale)
        for jitter in (self.noise, 10 * self.noise, 100 * self.noise, 1e-1):
            try:
                self.factor = cho_factor(kernel + jitter * np.eye(len(kernel)), lower=True)
                break
            except LinAlgError:
                continue
        else:
            raise LinAlgError("the kernel matrix is not positive definite")
        self.jitter = jitter
        self.weights = cho_solve(self.factor, (y - self.mu) / self.sd)
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = np.exp(-0.5 * sq_dist(np.asarray(x, dtype=float), self.x) / self.scale)
        mean = k @ self.weights
        v = solve_triangular(self.factor[0], k.T, lower=True)
        var = np.maximum(1.0 + self.jitter - np.sum(v**2, axis=0), 0.0)
        return mean * self.sd + self.mu, np.sqrt(var) * self.sd
