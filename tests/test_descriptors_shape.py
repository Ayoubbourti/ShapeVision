import cv2
import numpy as np
import pytest

from conftest import cross, disk, rect
from shapevision.descriptors_shape import SHAPE_FEATURE_NAMES, shape_descriptors
from shapevision.exceptions import InvalidShapeError
from shapevision.features import extract_features
from shapevision.preprocessing import preprocess


def d(img):
    return shape_descriptors(preprocess(img).normalized)


def test_names_and_order_constant():
    assert list(d(disk()).keys()) == SHAPE_FEATURE_NAMES and len(SHAPE_FEATURE_NAMES) == 13


def test_disk_values():
    v = d(disk())
    assert v["circularity"] > 0.8 and v["aspect_ratio"] > 0.95 and v["solidity"] > 0.98
    assert v["eccentricity"] < 0.1 and v["convexity"] > 0.95


def test_rectangle_values():
    v = d(rect(200, 50))
    assert abs(v["aspect_ratio"] - 0.25) < 0.03
    assert v["rectangularity"] > 0.97 and v["solidity"] > 0.97 and v["eccentricity"] > 0.9


def test_cross_is_not_convex():
    v = d(cross())
    assert v["solidity"] < 0.8 and v["convexity"] < 0.9


def test_circularity_ordering():
    assert d(disk())["circularity"] > d(rect(200, 50))["circularity"] > d(cross())["circularity"]


@pytest.mark.parametrize("name", SHAPE_FEATURE_NAMES)
def test_scale_invariance(name):
    a = d(disk(80, 300))
    b = d(disk(40, 300))
    big, small = d(cross(100, 30, 300)), d(cross(50, 15, 300))
    tol = 0.35 if name.startswith("hu") and int(name[2]) >= 5 else 0.06
    assert abs(big[name] - small[name]) < tol, name
    assert abs(a[name] - b[name]) < tol, name


@pytest.mark.parametrize("name", SHAPE_FEATURE_NAMES[:6] + SHAPE_FEATURE_NAMES[6:10])
def test_translation_invariance(name):
    base = cross(100, 30, 400)
    shifted = np.roll(np.roll(base, 20, axis=0), -15, axis=1)
    assert abs(d(base)[name] - d(shifted)[name]) < 1e-6


def test_rotation_90_invariance_of_hu():
    img = rect(200, 50)
    asym = img.copy(); asym[100:130, 60:100] = 255           # casse la symétrie
    a, b = d(asym), d(np.ascontiguousarray(np.rot90(asym)))
    for i in range(1, 5):
        assert abs(a[f"hu{i}"] - b[f"hu{i}"]) < 0.05, i
    assert abs(a["aspect_ratio"] - b["aspect_ratio"]) < 0.02


def test_division_by_zero_guards():
    tiny = np.zeros((20, 20), bool); tiny[10, 10] = True      # 1 pixel : périmètre nul
    v = shape_descriptors(tiny)
    assert all(np.isfinite(list(v.values())))
    with pytest.raises(InvalidShapeError):
        shape_descriptors(np.zeros((20, 20), bool))
