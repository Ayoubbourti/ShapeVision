import cv2
import numpy as np
import pytest

from conftest import disk, rect
from shapevision.config import PreprocessParams
from shapevision.exceptions import InvalidImageError, InvalidShapeError
from shapevision.preprocessing import (fill_small_holes, load_gray, normalize_mask, object_is_bright,
                                       preprocess, remove_small_components)


def test_polarity_corners_and_inversion_gives_same_mask():
    g = disk()
    a = preprocess(g)
    b = preprocess(255 - g)
    assert not a.inverted and b.inverted
    assert np.array_equal(a.clean, b.clean)


def test_polarity_robust_when_object_covers_most_of_image():
    g = np.zeros((200, 200), np.uint8)
    g[10:190, 10:190] = 255            # objet = 81 % des pixels, fond noir dans les coins
    assert object_is_bright(g)
    r = preprocess(g)
    assert not r.inverted and r.clean.sum() == 180 * 180


def test_threshold_otsu_equals_fixed_on_binary_image():
    a = preprocess(disk(), PreprocessParams(threshold=127))
    b = preprocess(disk(), PreprocessParams(threshold=None))
    assert np.array_equal(a.clean, b.clean)


def test_small_noise_component_removed():
    g = disk()
    g[5:9, 5:9] = 255                  # bruit de 16 px
    mask = g > 127
    out, n = remove_small_components(mask, 0.01)
    assert n == 1 and out.sum() == (disk() > 127).sum()


def test_large_second_component_kept():
    g = disk(40)
    cv2.circle(g, (250, 250), 30, 255, -1)
    out, n = remove_small_components(g > 127, 0.01)
    assert n == 0


def test_small_hole_filled_large_hole_kept():
    g = disk(100)
    cv2.circle(g, (150, 150), 2, 0, -1)       # petit trou
    cv2.circle(g, (150, 80), 25, 0, -1)       # grand trou
    out, n = fill_small_holes(g > 127, 0.0005 * 10)
    assert n >= 1
    assert out[150, 150]          # petit trou comblé (indexation [y, x])
    assert not out[80, 150]       # grand trou conservé
    out_none, n0 = fill_small_holes(g > 127, None)
    assert n0 == 0 and np.array_equal(out_none, g > 127)


def test_normalize_scale_and_aspect_preserved():
    m = rect(200, 50) > 127
    n = normalize_mask(m, 256, 4)
    ys, xs = np.where(n)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    assert max(h, w) == 256 and abs(w / h - 4.0) < 0.1


def test_original_not_modified():
    g = disk()
    before = g.copy()
    preprocess(g)
    assert np.array_equal(g, before)


def test_invalid_inputs():
    with pytest.raises(InvalidShapeError):
        preprocess(np.zeros((100, 100), np.uint8))
    with pytest.raises(InvalidShapeError):
        preprocess(np.full((100, 100), 255, np.uint8))
    with pytest.raises(InvalidImageError):
        load_gray(b"ceci n'est pas une image")
    with pytest.raises(InvalidImageError):
        load_gray("/chemin/inexistant.png")
    with pytest.raises(InvalidShapeError):
        g = np.zeros((100, 100), np.uint8); g[50, 50] = 255
        preprocess(g)


def test_load_gray_from_bytes_roundtrip():
    ok, buf = cv2.imencode(".png", disk())
    assert load_gray(buf.tobytes()).shape == (300, 300)
