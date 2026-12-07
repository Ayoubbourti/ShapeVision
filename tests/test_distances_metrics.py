import numpy as np
import pytest

from shapevision.distances import Standardizer, cosine, distances_to, euclidean, manhattan
from shapevision.metrics import average_precision, precision_at_k, r_precision, recall_at_k


def test_distance_values():
    q, M = np.array([0., 0.]), np.array([[3., 4.], [1., 1.], [0., 0.]])
    assert np.allclose(euclidean(q, M), [5, np.sqrt(2), 0])
    assert np.allclose(manhattan(q, M), [7, 2, 0])
    assert np.allclose(distances_to(np.array([1., 0.]), np.array([[2., 0.], [0., 3.]]), "cosine"), [0, 1])


def test_distance_properties():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(20, 5)), rng.normal(size=(20, 5))
    for m in ("euclidean", "manhattan", "cosine"):
        assert np.allclose(distances_to(A[0], A, m)[0], 0, atol=1e-12)
        assert (distances_to(A[0], B, m) >= -1e-12).all()
    for m in ("euclidean", "manhattan"):
        assert np.isclose(distances_to(A[0], B[:1], m)[0], distances_to(B[0], A[:1], m)[0])
    assert (manhattan(A[0], B) >= euclidean(A[0], B) - 1e-12).all()


def test_cosine_zero_vector_guard():
    assert np.allclose(cosine(np.zeros(3), np.ones((2, 3))), 1.0)


def test_distance_errors():
    with pytest.raises(ValueError):
        distances_to(np.zeros(3), np.zeros((2, 4)), "euclidean")
    with pytest.raises(ValueError):
        distances_to(np.zeros(3), np.zeros((2, 3)), "hamming")


def test_standardizer_fit_only_on_reference_no_leak():
    ref = np.array([[0., 5.], [2., 5.], [4., 5.]])
    sc = Standardizer.fit(ref)
    assert np.allclose(sc.mean, [2, 5])
    Z = sc.transform(ref)
    assert np.allclose(Z.mean(axis=0), 0) and np.isclose(Z[:, 0].std(), 1)
    assert np.allclose(Z[:, 1], 0)                          # constante : pas de division par zéro
    q = sc.transform(np.array([100., 5.]))
    assert np.allclose(sc.mean, [2, 5])                     # transformer une requête ne modifie pas le scaler
    assert np.isclose(q[0], (100 - 2) / ref[:, 0].std())
    with pytest.raises(ValueError):
        sc.transform(np.zeros(3))


def test_precision_recall_known_values():
    rel = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 1], dtype=bool)
    assert precision_at_k(rel, 5) == 0.6 and precision_at_k(rel, 10) == 0.4
    assert recall_at_k(rel, 5, 4) == 0.75 and recall_at_k(rel, 10, 4) == 1.0
    assert np.isclose(average_precision(rel, 4), (1 + 2 / 3 + 3 / 4 + 4 / 10) / 4)


def test_perfect_and_worst_rankings():
    perfect = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    assert average_precision(perfect, 3) == 1.0 and r_precision(perfect, 3) == 1.0
    worst = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    assert average_precision(worst, 3) < 0.5


def test_metric_errors():
    with pytest.raises(ValueError):
        precision_at_k(np.array([1]), 0)
    with pytest.raises(ValueError):
        recall_at_k(np.array([1]), 1, 0)
    with pytest.raises(ValueError):
        average_precision(np.array([0]), 0)
