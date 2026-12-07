import cv2
import numpy as np
import pytest

from conftest import canvas, cross, disk, rect
from shapevision.config import SkeletonParams
from shapevision.descriptors_skeleton import (SKELETON_FEATURE_NAMES, compute_skeleton, crossing_number,
                                              skeleton_descriptors, skeleton_length)
from shapevision.preprocessing import preprocess


def sk(img, prune=0.04):
    pre = preprocess(img)
    s = compute_skeleton(pre.normalized, SkeletonParams(prune_ratio=prune), 256)
    return pre.normalized, s, skeleton_descriptors(pre.normalized, s)


def test_names_order():
    assert list(sk(rect())[2].keys()) == SKELETON_FEATURE_NAMES and len(SKELETON_FEATURE_NAMES) == 8


def test_crossing_number_on_synthetic_skeleton():
    s = np.zeros((9, 9), bool)
    s[4, 1:8] = True; s[1:8, 4] = True                       # « + »
    cn = crossing_number(s)
    assert cn[4, 4] == 4 and cn[4, 1] == 1 and cn[4, 7] == 1 and cn[1, 4] == 1 and cn[7, 4] == 1
    assert (cn == 1).sum() == 4 and (cn >= 3).sum() == 1


def test_skeleton_length_known_values():
    s = np.zeros((5, 5), bool); s[2, :] = True
    assert skeleton_length(s) == 4.0
    s = np.zeros((5, 5), bool); np.fill_diagonal(s, True)
    assert abs(skeleton_length(s) - 4 * np.sqrt(2)) < 1e-9
    assert skeleton_length(np.zeros((5, 5), bool)) == 0.0


def test_rectangle_is_a_simple_segment():
    _, s, v = sk(rect(200, 40))
    assert v["n_endpoints"] == 2 and v["n_branchpoints"] == 0 and v["n_components"] == 1


def test_cross_has_four_endpoints_one_junction():
    _, s, v = sk(cross(100, 30))
    assert v["n_endpoints"] == 4 and v["n_branchpoints"] == 1 and v["n_components"] == 1


def test_two_disjoint_shapes_give_two_components():
    img = canvas(300, 600)
    cv2.circle(img, (150, 150), 60, 255, -1)
    cv2.circle(img, (450, 150), 60, 255, -1)
    pre = preprocess(img)
    s = compute_skeleton(pre.normalized, SkeletonParams(), 256)
    assert skeleton_descriptors(pre.normalized, s)["n_components"] == 2


@pytest.mark.parametrize("h", [3, 6, 8])
def test_pruning_removes_contour_bump_spur(h):
    bump = rect(200, 40)
    bump[130 - h:130, 140:150] = 255                          # petite bosse du contour
    _, _, raw = sk(bump, None)
    _, _, pruned = sk(bump, 0.04)
    assert raw["n_endpoints"] == 3 and raw["n_branchpoints"] == 1   # épine parasite détectée
    assert pruned["n_endpoints"] == 2 and pruned["n_branchpoints"] == 0


def test_pruning_keeps_real_branch():
    branch = rect(200, 40)
    branch[130 - 50:130, 140:170] = 255                       # vraie branche de 50 px
    v = sk(branch, 0.04)[2]
    assert v["n_endpoints"] == 3 and v["n_branchpoints"] == 1


def test_scale_invariance_of_normalized_lengths():
    a, b = sk(cross(100, 30))[2], sk(cross(50, 15))[2]
    for k in ("skel_length_norm", "mean_radius_norm", "max_branch_len"):
        assert abs(a[k] - b[k]) / a[k] < 0.08, k


def test_empty_skeleton_gives_zeros_not_nan():
    mask = np.ones((10, 10), bool)
    v = skeleton_descriptors(mask, np.zeros((10, 10), bool))
    assert all(x == 0.0 for x in v.values())


def test_all_values_finite_on_disk():
    assert all(np.isfinite(list(sk(disk())[2].values())))
