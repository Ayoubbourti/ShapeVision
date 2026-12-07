"""Métriques de recherche. `rel` = vecteur booléen de pertinence, dans l'ordre du classement."""
from __future__ import annotations

import numpy as np


def precision_at_k(rel: np.ndarray, k: int) -> float:
    """Precision@K = (# pertinents dans les K premiers) / K."""
    if k < 1:
        raise ValueError("k >= 1")
    return float(np.sum(rel[:k])) / k


def recall_at_k(rel: np.ndarray, k: int, n_relevant: int) -> float:
    """Recall@K = (# pertinents dans les K premiers) / (# pertinents existants)."""
    if n_relevant < 1:
        raise ValueError("Recall indéfini sans image pertinente.")
    return float(np.sum(rel[:k])) / n_relevant


def average_precision(rel: np.ndarray, n_relevant: int) -> float:
    """AP = (1/R) Σ_i P@i · rel_i sur le classement complet."""
    if n_relevant < 1:
        raise ValueError("AP indéfinie sans image pertinente.")
    rel = np.asarray(rel, dtype=bool)
    hits = np.cumsum(rel)
    ranks = np.arange(1, len(rel) + 1)
    return float(np.sum((hits / ranks) * rel) / n_relevant)


def r_precision(rel: np.ndarray, n_relevant: int) -> float:
    """Precision au rang R (R = nombre de pertinents) : atteint 1.0 pour un classement parfait."""
    return precision_at_k(rel, n_relevant)
