"""Rendus visuels (contour, squelette) partagés par l'API Web et les notebooks."""
from __future__ import annotations

import cv2
import numpy as np

from .features import ImageFeatures

VIEW_SIZE = 256


def _fit(img: np.ndarray, size: int = VIEW_SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    out = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    canvas = np.full((size, size) + img.shape[2:], 24, dtype=np.uint8)
    y0, x0 = (size - out.shape[0]) // 2, (size - out.shape[1]) // 2
    canvas[y0:y0 + out.shape[0], x0:x0 + out.shape[1]] = out
    return canvas


def render_views(feats: ImageFeatures) -> dict[str, np.ndarray]:
    """Retourne 3 images BGR carrées : original, contour (vert) et squelette (orange)."""
    mask = feats.pre.normalized
    base = np.where(mask, 70, 24).astype(np.uint8)
    contour_img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(contour_img, cs, -1, (80, 220, 120), 2)
    skel_img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    thick = cv2.dilate(feats.skel_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    skel_img[thick] = (40, 140, 255)
    orig = cv2.cvtColor(feats.pre.gray, cv2.COLOR_GRAY2BGR)
    return {"original": _fit(orig), "contour": _fit(contour_img), "skeleton": _fit(skel_img)}


def to_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Encodage PNG impossible.")
    return buf.tobytes()
