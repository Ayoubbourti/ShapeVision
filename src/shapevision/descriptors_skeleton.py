"""Descripteurs de squelette (squelette de Zhang-Suen, élagage des épines).

Définitions (squelette S, A = aire de la forme normalisée, L = sqrt(A) sert de longueur de
référence : les descripteurs de longueur sont ainsi sans dimension, invariants à l'échelle) :
  skel_length_norm   = longueur de S (pas 1 en 4-connexité, √2 en diagonale) / √A
  n_endpoints        = pixels de S avec un nombre de croisements (Rutovitz) CN = 1
  n_branchpoints     = amas 8-connexes de pixels avec CN >= 3 (un amas = une jonction)
  n_components       = nombre de composantes 8-connexes de S
  mean_branch_len    = longueur moyenne des segments (S privé des jonctions) / √A
  max_branch_len     = longueur du plus long segment / √A
  mean_radius_norm   = moyenne de la transformée de distance sur S / √A (épaisseur locale)
  radius_cv          = écart-type / moyenne du rayon le long de S (variation d'épaisseur)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from .config import SkeletonParams
from .exceptions import InvalidShapeError

SKELETON_FEATURE_NAMES = ["skel_length_norm", "n_endpoints", "n_branchpoints", "n_components",
                          "mean_branch_len", "max_branch_len", "mean_radius_norm", "radius_cv"]
_S8 = np.ones((3, 3), dtype=bool)


def crossing_number(skel: np.ndarray) -> np.ndarray:
    """Nombre de transitions 0→1 sur l'anneau des 8 voisins (0 hors squelette)."""
    p = np.pad(skel, 1).astype(np.int8)
    h, w = skel.shape
    ring = [p[0:h, 1:w + 1], p[0:h, 2:w + 2], p[1:h + 1, 2:w + 2], p[2:h + 2, 2:w + 2],
            p[2:h + 2, 1:w + 1], p[2:h + 2, 0:w], p[1:h + 1, 0:w], p[0:h, 0:w]]
    cn = np.zeros(skel.shape, dtype=np.int8)
    for i in range(8):
        cn += ((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.int8)
    return np.where(skel, cn, 0)


def skeleton_length(skel: np.ndarray) -> float:
    """Longueur pondérée : liens horizontaux/verticaux = 1, diagonaux = √2.

    Un lien diagonal est ignoré s'il est redondant (l'un des deux pixels communs aux deux
    extrémités appartient au squelette : coin en L déjà couvert par deux liens droits).
    """
    s = skel.astype(bool)
    straight = int((s[:, :-1] & s[:, 1:]).sum() + (s[:-1, :] & s[1:, :]).sum())
    d1 = s[:-1, :-1] & s[1:, 1:] & ~(s[:-1, 1:] | s[1:, :-1])   # diagonale « \\ »
    d2 = s[:-1, 1:] & s[1:, :-1] & ~(s[:-1, :-1] | s[1:, 1:])   # diagonale « / »
    return float(straight + np.sqrt(2) * int(d1.sum() + d2.sum()))


def _junction_mask(skel: np.ndarray) -> np.ndarray:
    return crossing_number(skel) >= 3


def _segments(skel: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Segments = squelette privé des jonctions dilatées. Retourne (labels, n, jonctions)."""
    junc = _junction_mask(skel)
    seg = skel & ~ndi.binary_dilation(junc, structure=_S8)
    lab, n = ndi.label(seg, structure=_S8)
    return lab, n, junc


def prune_spurs(skel: np.ndarray, mask: np.ndarray, min_protrusion: float,
                iterations: int = 3) -> np.ndarray:
    """Élague les épines : branches terminales dont le dépassement est < min_protrusion.

    Dépassement = longueur de la branche − rayon du disque inscrit à la jonction (transformée de
    distance). Un seuil de longueur fixe serait inefficace : sur un squelette de Zhang, une petite
    bosse du contour crée une épine qui court jusqu'à l'axe médian (longueur ≈ rayon local).
    """
    s = skel.copy()
    dist = ndi.distance_transform_edt(mask)
    for _ in range(iterations):
        lab, n, junc = _segments(s)
        if n == 0 or not junc.any():
            break
        cn = crossing_number(s)
        changed = False
        for i in range(1, n + 1):
            seg = lab == i
            if not (cn[seg] == 1).any():
                continue                                   # pas une branche terminale
            near = ndi.binary_dilation(seg, structure=_S8, iterations=3) & junc
            if not near.any():
                continue                                   # segment isolé (aucune jonction)
            length = skeleton_length(seg) + 3.0            # + pixels retirés autour de la jonction
            if length - float(dist[near].max()) < min_protrusion:
                s[seg] = False
                changed = True
        if not changed:
            break
        s = skeletonize(s)
    return s


def compute_skeleton(mask: np.ndarray, params: SkeletonParams, norm_size: int) -> np.ndarray:
    """Squelette fin 8-connexe du masque normalisé, éventuellement élagué."""
    skel = skeletonize(mask)
    if params.prune_ratio:
        skel = prune_spurs(skel, mask, params.prune_ratio * norm_size, params.prune_iterations)
    return skel


def skeleton_descriptors(mask: np.ndarray, skel: np.ndarray) -> dict[str, float]:
    """Calcule les descripteurs de squelette (ordre = SKELETON_FEATURE_NAMES)."""
    area = float(mask.sum())
    if area < 1:
        raise InvalidShapeError("Masque vide.")
    ref = np.sqrt(area)
    if not skel.any():
        return dict(zip(SKELETON_FEATURE_NAMES, [0.0] * len(SKELETON_FEATURE_NAMES)))
    cn = crossing_number(skel)
    n_end = int((cn == 1).sum())
    junc_lab, n_junc = ndi.label(cn >= 3, structure=_S8)
    _, n_comp = ndi.label(skel, structure=_S8)
    lab, n_seg, _ = _segments(skel)
    lens = [max(skeleton_length(lab == i), 1.0) for i in range(1, n_seg + 1)]
    dist = ndi.distance_transform_edt(mask)
    r = dist[skel]
    mean_r = float(r.mean())
    out = {
        "skel_length_norm": skeleton_length(skel) / ref,
        "n_endpoints": float(n_end),
        "n_branchpoints": float(n_junc),
        "n_components": float(n_comp),
        "mean_branch_len": (float(np.mean(lens)) / ref) if lens else 0.0,
        "max_branch_len": (float(np.max(lens)) / ref) if lens else 0.0,
        "mean_radius_norm": mean_r / ref,
        "radius_cv": float(r.std() / mean_r) if mean_r > 1e-12 else 0.0,
    }
    out = {k: float(v) for k, v in out.items()}
    if not all(np.isfinite(v) for v in out.values()):
        raise InvalidShapeError("Descripteur de squelette non fini.")
    return out
