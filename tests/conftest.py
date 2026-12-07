import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def canvas(h=300, w=300):
    return np.zeros((h, w), np.uint8)


def disk(r=80, size=300, c=None):
    img = canvas(size, size)
    cv2.circle(img, c or (size // 2, size // 2), r, 255, -1)
    return img


def rect(w=200, h=50, size=300):
    img = canvas(size, size)
    x0, y0 = (size - w) // 2, (size - h) // 2
    img[y0:y0 + h, x0:x0 + w] = 255
    return img


def cross(arm=100, thick=30, size=300):
    img = canvas(size, size)
    c = size // 2
    img[c - thick // 2:c + thick // 2, c - arm:c + arm] = 255
    img[c - arm:c + arm, c - thick // 2:c + thick // 2] = 255
    return img


@pytest.fixture
def shapes():
    return {"disk": disk(), "rect": rect(), "cross": cross()}


@pytest.fixture
def mini_dataset(tmp_path):
    """Petit jeu synthétique étiqueté : 4 disques, 4 rectangles, 3 croix, 1 singleton (triangle)."""
    d = tmp_path / "imgs"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(1, 5):
        cv2.imwrite(str(d / f"disk-{i}.png"), disk(int(rng.integers(50, 100))))
    for i in range(1, 5):
        cv2.imwrite(str(d / f"rect-{i}.png"), rect(int(rng.integers(150, 230)), int(rng.integers(30, 60))))
    for i in range(1, 4):
        cv2.imwrite(str(d / f"cross-{i}.png"), cross(int(rng.integers(80, 120)), int(rng.integers(20, 40))))
    tri = canvas()
    cv2.fillPoly(tri, [np.array([[50, 250], [250, 250], [150, 50]])], 255)
    cv2.imwrite(str(d / "tri-1.png"), tri)
    return d
