"""Construction des vecteurs de caractéristiques (Shape, Skeleton, Combined)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import EngineParams, KINDS
from .descriptors_shape import SHAPE_FEATURE_NAMES, shape_descriptors
from .descriptors_skeleton import SKELETON_FEATURE_NAMES, compute_skeleton, skeleton_descriptors
from .preprocessing import PreprocessResult, preprocess

COMBINED_FEATURE_NAMES = [f"shape.{n}" for n in SHAPE_FEATURE_NAMES] + \
                         [f"skel.{n}" for n in SKELETON_FEATURE_NAMES]
FEATURE_NAMES = {"shape": SHAPE_FEATURE_NAMES, "skeleton": SKELETON_FEATURE_NAMES,
                 "combined": COMBINED_FEATURE_NAMES}


@dataclass
class ImageFeatures:
    shape: np.ndarray       # (13,)
    skeleton: np.ndarray    # (8,)
    pre: PreprocessResult
    skel_mask: np.ndarray   # squelette (bool), pour visualisation

    def vector(self, kind: str) -> np.ndarray:
        return select_vector(self.shape, self.skeleton, kind)


def select_vector(shape_v: np.ndarray, skel_v: np.ndarray, kind: str) -> np.ndarray:
    """Retourne le vecteur du type demandé, ordre des composantes constant."""
    if kind == "shape":
        return shape_v
    if kind == "skeleton":
        return skel_v
    if kind == "combined":
        return np.concatenate([shape_v, skel_v])
    raise ValueError(f"Type de vecteur inconnu : {kind!r} (attendu : {KINDS})")


def extract_features(source, params: EngineParams | None = None) -> ImageFeatures:
    """Chemin / octets / tableau -> vecteurs. Lève InvalidImageError / InvalidShapeError."""
    params = params or EngineParams()
    pre = preprocess(source, params.pre)
    skel = compute_skeleton(pre.normalized, params.skel, params.pre.norm_size)
    sv = np.array([shape_descriptors(pre.normalized)[n] for n in SHAPE_FEATURE_NAMES], dtype=float)
    kv = np.array([skeleton_descriptors(pre.normalized, skel)[n] for n in SKELETON_FEATURE_NAMES],
                  dtype=float)
    return ImageFeatures(sv, kv, pre, skel)
