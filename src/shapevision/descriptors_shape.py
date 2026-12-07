"""Descripteurs de forme / contour, calculés sur le masque normalisé.

Tous sont invariants à la translation et à l'échelle (rapports sans dimension).
Invariance à la rotation : circularité, solidité, convexité, rectangularité, aspect,
excentricité et moments de Hu (les 7). Les moments de Hu sont pris en log10|h| (le signe est
ignoré : invariance à la réflexion en plus).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .exceptions import InvalidShapeError

HU_NAMES = [f"hu{i}" for i in range(1, 8)]
SHAPE_FEATURE_NAMES = ["circularity", "aspect_ratio", "solidity", "convexity",
                       "rectangularity", "eccentricity"] + HU_NAMES
_EPS = 1e-12


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if abs(b) > _EPS else default


CONTOUR_SIGMA = 2.0   # lissage (pixels) du contour avant mesure du périmètre


def smooth_perimeter(contour: np.ndarray, sigma: float = CONTOUR_SIGMA) -> float:
    """Périmètre d'un contour fermé après lissage gaussien des coordonnées.

    Le contour d'une image binaire est en escalier : sa longueur brute surestime le périmètre
    réel (≈ +8 % sur un disque), ce qui biaiserait circularité et convexité.
    """
    pts = contour.reshape(-1, 2).astype(float)
    if len(pts) < 3:
        return float(cv2.arcLength(contour, True))
    sm = gaussian_filter1d(pts, sigma, axis=0, mode="wrap")
    return float(np.linalg.norm(np.roll(sm, -1, axis=0) - sm, axis=1).sum())


def shape_descriptors(mask: np.ndarray) -> dict[str, float]:
    """Calcule les descripteurs de forme ; retourne un dict ordonné selon SHAPE_FEATURE_NAMES.

    Formules (A = aire en pixels, P = périmètre du contour externe lissé) :
      circularity    = 4πA / P²                       (1 pour un disque)
      aspect_ratio   = min(w,h)/max(w,h) du rectangle englobant d'aire minimale (rotation-inv.)
      solidity       = A / aire(enveloppe convexe)
      convexity      = P(enveloppe convexe) / P
      rectangularity = A / (w·h) du rectangle d'aire minimale
      eccentricity   = sqrt(1 - λ2/λ1), λ = valeurs propres de la matrice de covariance
      hu_i           = log10 |Hu_i|, i = 1..7
    """
    m8 = mask.astype(np.uint8)
    area = float(m8.sum())
    if area < 1:
        raise InvalidShapeError("Masque vide.")
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise InvalidShapeError("Aucun contour.")
    perimeter = float(sum(smooth_perimeter(c) for c in contours))
    pts = np.concatenate(contours)
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, True))
    (_, (rw, rh), _) = cv2.minAreaRect(pts)
    big, small = max(rw, rh), min(rw, rh)

    circularity = min(1.0, _safe_div(4 * math.pi * area, perimeter ** 2))
    aspect = _safe_div(small, big, 1.0)
    solidity = min(1.0, _safe_div(area, hull_area, 1.0))
    convexity = min(1.0, _safe_div(hull_perim, perimeter, 1.0))
    rectangularity = min(1.0, _safe_div(area, rw * rh, 1.0))

    mom = cv2.moments(m8, binaryImage=True)
    mu20, mu02, mu11 = mom["mu20"] / mom["m00"], mom["mu02"] / mom["m00"], mom["mu11"] / mom["m00"]
    tmp = math.sqrt(max(0.0, ((mu20 - mu02) / 2) ** 2 + mu11 ** 2))
    l1, l2 = (mu20 + mu02) / 2 + tmp, (mu20 + mu02) / 2 - tmp
    ecc = math.sqrt(max(0.0, 1 - _safe_div(l2, l1, 1.0)))

    hu = cv2.HuMoments(mom).ravel()
    hu_log = [math.log10(abs(h) + 1e-30) for h in hu]

    values = [circularity, aspect, solidity, convexity, rectangularity, ecc] + hu_log
    out = dict(zip(SHAPE_FEATURE_NAMES, values))
    if not all(math.isfinite(v) for v in out.values()):
        raise InvalidShapeError("Descripteur non fini.")
    return out
