import cv2
import numpy as np

from conftest import canvas
from shapevision.duplicates import best_iou, find_duplicates
from shapevision.evaluation import evaluate_loo
from shapevision.index import ShapeIndex


def asym(seed=0):
    img = canvas()
    rng = np.random.default_rng(seed)
    cv2.rectangle(img, (60, 100), (240, 180), 255, -1)
    cv2.circle(img, (80, 70), 35, 255, -1)
    cv2.fillPoly(img, [np.array([[200, 100], [260, 60], [250, 120]])], 255)
    return img


def test_best_iou_detects_flip_and_rotation_but_not_different_shapes():
    a = asym() > 0
    crop = lambda m: m[np.ix_(m.any(1), m.any(0))]
    assert best_iou(crop(a), crop(a[:, ::-1])) > 0.99
    assert best_iou(crop(a), crop(np.rot90(a))) > 0.99
    other = np.zeros_like(a); other[100:200, 100:130] = True
    assert best_iou(crop(a), crop(other)) < 0.8


def test_find_duplicates_and_deduplicated_evaluation(tmp_path):
    d = tmp_path / "i"; d.mkdir()
    base = asym()
    cv2.imwrite(str(d / "foo-1.png"), base)
    cv2.imwrite(str(d / "foo-2.png"), base[:, ::-1].copy())            # miroir
    cv2.imwrite(str(d / "foo-3.png"), cv2.circle(canvas(), (150, 150), 70, 255, -1))
    cv2.imwrite(str(d / "foo-4.png"), cv2.rectangle(canvas(), (50, 120), (250, 170), 255, -1))
    idx = ShapeIndex.build(d)
    dups = find_duplicates(idx, d)
    assert dups == {"foo-1.png": {"foo-2.png"}, "foo-2.png": {"foo-1.png"}}
    full = evaluate_loo(idx, "shape", "euclidean")
    dedup = evaluate_loo(idx, "shape", "euclidean", duplicates=dups)
    assert full[full.file == "foo-1.png"].n_relevant.iloc[0] == 3
    assert dedup[dedup.file == "foo-1.png"].n_relevant.iloc[0] == 2     # la copie n'est plus comptée pertinente
    assert dedup[dedup.file == "foo-3.png"].n_relevant.iloc[0] == 3
