"""Moteur de recherche : une requête -> images les plus proches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import KINDS, METRICS
from .distances import Standardizer, distances_to
from .features import ImageFeatures, extract_features, select_vector
from .index import ShapeIndex


@dataclass
class Hit:
    rank: int
    name: str
    label: str | None
    distance: float


class SearchEngine:
    """Le scaler est ajusté UNE fois sur l'index puis réutilisé tel quel pour les requêtes."""

    def __init__(self, index: ShapeIndex, kind: str = "combined", metric: str = "euclidean"):
        if kind not in KINDS:
            raise ValueError(f"kind doit être dans {KINDS}")
        if metric not in METRICS:
            raise ValueError(f"metric doit être dans {METRICS}")
        self.index, self.kind, self.metric = index, kind, metric
        self.raw = index.matrix(kind)
        self.scaler = Standardizer.fit(self.raw)
        self.X = self.scaler.transform(self.raw)

    def find_in_index(self, raw_query: np.ndarray, name: str | None) -> int | None:
        """Position de la requête dans l'index si (même nom ET mêmes caractéristiques)."""
        if name is None or name not in self.index.names:
            return None
        i = self.index.names.index(name)
        return i if np.allclose(self.raw[i], raw_query, rtol=1e-9, atol=1e-9) else None

    def search_vector(self, raw_query: np.ndarray, k: int = 10,
                      query_name: str | None = None) -> list[Hit]:
        if k < 1:
            raise ValueError("k doit être >= 1")
        raw_query = np.asarray(raw_query, dtype=float)
        d = distances_to(self.scaler.transform(raw_query), self.X, self.metric)
        order = np.argsort(d, kind="stable")      # ex-aequo : ordre de l'index (déterministe)
        self_pos = self.find_in_index(raw_query, query_name)
        if self_pos is not None:
            order = order[order != self_pos]       # la requête n'est jamais son propre résultat
        return [Hit(r + 1, self.index.names[i], self.index.labels[i], float(d[i]))
                for r, i in enumerate(order[:k])]

    def search_features(self, feats: ImageFeatures, k: int = 10,
                        query_name: str | None = None) -> list[Hit]:
        return self.search_vector(select_vector_from(feats, self.kind), k, query_name)

    def search_image(self, source, k: int = 10, query_name: str | None = None) -> list[Hit]:
        return self.search_features(extract_features(source, self.index.params), k, query_name)


def select_vector_from(feats: ImageFeatures, kind: str) -> np.ndarray:
    return select_vector(feats.shape, feats.skeleton, kind)
