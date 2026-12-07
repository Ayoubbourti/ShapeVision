"""Prétraitement : lecture, binarisation, polarité, nettoyage, normalisation.

Les images originales ne sont jamais modifiées : toutes les étapes travaillent sur des copies.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import MAX_PIXELS, PreprocessParams
from .exceptions import InvalidImageError, InvalidShapeError


@dataclass
class PreprocessResult:
    gray: np.ndarray        # image d'origine en niveaux de gris (uint8)
    binary: np.ndarray      # masque booléen brut (objet = True), polarité corrigée
    clean: np.ndarray       # masque nettoyé (bruit et petits trous retirés)
    normalized: np.ndarray  # masque recadré et redimensionné (norm_size)
    inverted: bool          # True si l'image a dû être inversée
    n_removed_components: int
    n_filled_holes: int


def load_gray(source: str | Path | bytes) -> np.ndarray:
    """Lit un fichier ou des octets en niveaux de gris ; lève InvalidImageError."""
    try:
        if isinstance(source, (bytes, bytearray)):
            buf = np.frombuffer(source, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        else:
            p = Path(source)
            if not p.is_file():
                raise InvalidImageError(f"Fichier introuvable : {p}")
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except InvalidImageError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InvalidImageError(f"Lecture impossible : {exc}") from exc
    if img is None or img.size == 0:
        raise InvalidImageError("Le fichier n'est pas une image lisible.")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise InvalidImageError("Image trop grande.")
    return img


def object_is_bright(gray: np.ndarray) -> bool:
    """Polarité : moyenne des 4 coins (robuste si la forme touche le bord).

    La règle « objet = classe minoritaire » est fausse sur ce dataset (objet > 50 % des pixels
    pour bell, apple, classic) : elle est volontairement NON utilisée.
    """
    h, w = gray.shape
    k = max(2, min(h, w) // 20)
    corners = np.concatenate([gray[:k, :k].ravel(), gray[:k, -k:].ravel(),
                              gray[-k:, :k].ravel(), gray[-k:, -k:].ravel()])
    return bool(corners.mean() < 128)


def binarize(gray: np.ndarray, params: PreprocessParams) -> tuple[np.ndarray, bool]:
    """Seuillage (fixe ou Otsu) + inversion automatique. Retourne (masque, inversé?)."""
    if params.threshold is None:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, bw = cv2.threshold(gray, params.threshold, 255, cv2.THRESH_BINARY)
    if params.polarity == "minority":      # règle rejetée, conservée pour la comparaison
        bright = bool((bw == 255).mean() < 0.5)
    else:
        bright = object_is_bright(gray)
    mask = (bw == 255) if bright else (bw == 0)
    return mask, (not bright)


def remove_small_components(mask: np.ndarray, ratio: float) -> tuple[np.ndarray, int]:
    """Supprime les composantes (8-connexes) dont l'aire < ratio × aire de la plus grande."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.copy(), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.concatenate([[False], areas >= ratio * areas.max()])
    return keep[lab], int((~keep[1:]).sum())


def fill_small_holes(mask: np.ndarray, ratio: float | None) -> tuple[np.ndarray, int]:
    """Comble les trous internes d'aire < ratio × aire de l'objet (ratio None : aucun)."""
    if ratio is None:
        return mask.copy(), 0
    area = int(mask.sum())
    padded = np.pad(~mask, 1, constant_values=True).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(padded, connectivity=4)
    outer = lab[0, 0]
    out = np.pad(mask, 1).copy()
    filled = 0
    for i in range(1, n):
        if i != outer and stats[i, cv2.CC_STAT_AREA] <= ratio * area:
            out[lab == i] = True
            filled += 1
    return out[1:-1, 1:-1], filled


def normalize_mask(mask: np.ndarray, size: int, pad: int) -> np.ndarray:
    """Recadre sur la boîte englobante, redimensionne (plus grand côté = size), re-binarise."""
    ys, xs = np.where(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    s = size / max(h, w)
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    resized = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
    resized = np.pad(resized, pad)
    return resized > 127


def preprocess(source: str | Path | bytes | np.ndarray,
               params: PreprocessParams | None = None) -> PreprocessResult:
    """Pipeline complet. Lève InvalidImageError / InvalidShapeError."""
    params = params or PreprocessParams()
    gray = source if isinstance(source, np.ndarray) else load_gray(source)
    if gray.ndim != 2:
        raise InvalidImageError("Image attendue en niveaux de gris (2D).")
    if gray.max() == gray.min():
        raise InvalidShapeError("Image uniforme : aucune silhouette.")
    mask, inverted = binarize(gray, params)
    if mask.sum() < 50 or mask.all():
        raise InvalidShapeError("Silhouette absente ou trop petite.")
    clean, n_rm = remove_small_components(mask, params.min_component_ratio)
    clean, n_fill = fill_small_holes(clean, params.hole_fill_ratio)
    if clean.sum() < 50:
        raise InvalidShapeError("Silhouette trop petite après nettoyage.")
    norm = normalize_mask(clean, params.norm_size, params.pad)
    return PreprocessResult(gray, mask, clean, norm, inverted, n_rm, n_fill)
