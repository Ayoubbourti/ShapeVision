"""Détection des copies géométriques (miroir / rotations de 90°) d'une même silhouette.

Le dataset contient des silhouettes dupliquées par symétrie ou rotation : une recherche les
retrouve trivialement. On les détecte (préfiltre par distance de forme + confirmation par IoU)
pour mesurer leur effet sur l'évaluation.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .distances import Standardizer
from .index import ShapeIndex
from .preprocessing import preprocess

SIZE = 128


def _crop(mask: np.ndarray) -> np.ndarray:
    return mask[np.ix_(mask.any(axis=1), mask.any(axis=0))]


def _resize(m: np.ndarray) -> np.ndarray:
    return cv2.resize(m.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_AREA) > 0


def best_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU maximal entre a et les 8 transformations (miroir x rotations 90°) de b."""
    A = _resize(a)
    best = 0.0
    for flip in (False, True):
        for k in range(4):
            B = np.rot90(b[:, ::-1] if flip else b, k)
            B = _resize(B)
            best = max(best, float((A & B).sum() / max((A | B).sum(), 1)))
    return best


def find_duplicates(index: ShapeIndex, image_dir: Path, prefilter: float = 0.5,
                    iou_min: float = 0.99) -> dict[str, set[str]]:
    """Retourne {image: {copies géométriques}} (relation symétrique)."""
    X = Standardizer.fit(index.shape).transform(index.shape)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    cache: dict[int, np.ndarray] = {}

    def mask(i: int) -> np.ndarray:
        if i not in cache:
            cache[i] = _crop(preprocess(Path(image_dir) / index.names[i], index.params.pre).clean)
        return cache[i]

    out: dict[str, set[str]] = {}
    n = len(index)
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] < prefilter and best_iou(mask(i), mask(j)) >= iou_min:
                out.setdefault(index.names[i], set()).add(index.names[j])
                out.setdefault(index.names[j], set()).add(index.names[i])
    return out
