"""Distances et normalisation (z-score ajusté sur l'index uniquement)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import METRICS


@dataclass
class Standardizer:
    """z-score : (x - moyenne) / écart-type, ajusté sur l'index de référence.

    Une caractéristique constante (écart-type nul) est ramenée à 0 (pas de division par zéro).
    """
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 1:
            raise ValueError("fit attend une matrice (n, d) non vide.")
        std = X.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        return cls(X.mean(axis=0), std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.shape[-1] != self.mean.shape[0]:
            raise ValueError(f"Dimension {X.shape[-1]} != {self.mean.shape[0]} attendue.")
        return (X - self.mean) / self.std


def euclidean(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.sqrt(((M - q) ** 2).sum(axis=1))


def manhattan(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.abs(M - q).sum(axis=1)


def cosine(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Distance cosinus = 1 - cos ; vecteur nul -> distance 1 (cos non défini)."""
    nq, nM = np.linalg.norm(q), np.linalg.norm(M, axis=1)
    denom = nq * nM
    cos = np.divide(M @ q, denom, out=np.zeros(len(M)), where=denom > 1e-12)
    return 1.0 - cos


_REGISTRY = {"euclidean": euclidean, "manhattan": manhattan, "cosine": cosine}


def distances_to(q: np.ndarray, M: np.ndarray, metric: str) -> np.ndarray:
    if metric not in _REGISTRY:
        raise ValueError(f"Distance inconnue : {metric!r} (attendu : {METRICS})")
    q = np.asarray(q, dtype=float)
    M = np.asarray(M, dtype=float)
    if q.shape[0] != M.shape[1]:
        raise ValueError(f"Dimension requête {q.shape[0]} != index {M.shape[1]}.")
    return _REGISTRY[metric](q, M)
