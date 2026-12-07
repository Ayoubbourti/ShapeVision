import cv2
import numpy as np
import pytest

from conftest import cross, disk, rect
from shapevision.evaluation import evaluate_loo, random_baseline, summarize
from shapevision.index import ShapeIndex
from shapevision.search import SearchEngine


@pytest.fixture
def idx(mini_dataset):
    return ShapeIndex.build(mini_dataset)


@pytest.mark.parametrize("kind", ["shape", "skeleton", "combined"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_search_all_combinations(idx, mini_dataset, kind, metric):
    eng = SearchEngine(idx, kind, metric)
    hits = eng.search_image(mini_dataset / "disk-1.png", k=5, query_name="disk-1.png")
    assert len(hits) == 5 and [h.rank for h in hits] == [1, 2, 3, 4, 5]
    d = [h.distance for h in hits]
    assert d == sorted(d)


def test_query_excluded_when_in_index(idx, mini_dataset):
    eng = SearchEngine(idx, "combined", "euclidean")
    hits = eng.search_image(mini_dataset / "rect-2.png", k=20, query_name="rect-2.png")
    assert "rect-2.png" not in [h.name for h in hits] and len(hits) == len(idx) - 1


def test_external_query_not_excluded_and_distance_zero_when_identical_features(idx, mini_dataset):
    eng = SearchEngine(idx, "shape", "euclidean")
    # même contenu mais autre nom : n'appartient pas à la base -> reste dans les résultats
    hits = eng.search_image(mini_dataset / "rect-2.png", k=3, query_name="autre_nom.png")
    assert hits[0].name == "rect-2.png" and hits[0].distance < 1e-9


def test_nearest_neighbours_are_same_class_on_synthetic_data(idx, mini_dataset):
    eng = SearchEngine(idx, "combined", "euclidean")
    for name, lab in [("disk-1.png", "disk"), ("rect-1.png", "rect"), ("cross-1.png", "cross")]:
        hits = eng.search_image(mini_dataset / name, k=2, query_name=name)
        assert hits[0].label == lab


def test_scaler_fitted_on_index_only(idx):
    eng = SearchEngine(idx, "shape", "euclidean")
    mean_before = eng.scaler.mean.copy()
    eng.search_vector(np.full(13, 1e6), k=3)
    assert np.array_equal(eng.scaler.mean, mean_before)
    assert np.allclose(eng.scaler.mean, idx.shape.mean(axis=0))


def test_invalid_search_arguments(idx):
    with pytest.raises(ValueError):
        SearchEngine(idx, "nope", "euclidean")
    with pytest.raises(ValueError):
        SearchEngine(idx, "shape", "nope")
    with pytest.raises(ValueError):
        SearchEngine(idx, "shape").search_vector(np.zeros(13), k=0)
    with pytest.raises(ValueError):
        SearchEngine(idx, "shape").search_vector(np.zeros(5), k=3)


def test_loo_excludes_query_and_singleton(idx):
    pq = evaluate_loo(idx, "combined", "euclidean")
    assert "tri-1.png" not in set(pq.file)                 # singleton : aucune image pertinente
    assert len(pq) == 11 and (pq.n_relevant >= 2).all()
    assert pq["P@5"].between(0, 1).all() and pq["AP"].between(0, 1).all()


def test_loo_matches_manual_computation(idx):
    pq = evaluate_loo(idx, "shape", "euclidean")
    i = idx.names.index("disk-1.png")
    X = idx.shape
    others = np.arange(len(X)) != i
    Z = (X - X[others].mean(0)) / np.where(X[others].std(0) < 1e-12, 1, X[others].std(0))
    d = np.linalg.norm(Z[others] - Z[i], axis=1)
    rel = np.array(idx.labels)[others][np.argsort(d, kind="stable")] == "disk"
    assert np.isclose(pq[pq.file == "disk-1.png"]["P@5"].iloc[0], rel[:5].mean())


def test_synthetic_performance_above_random_and_baseline_reproducible(idx):
    s = summarize(evaluate_loo(idx, "combined", "euclidean"))
    b1, b2 = random_baseline(idx, trials=50, seed=3), random_baseline(idx, trials=50, seed=3)
    assert b1 == b2 and s["MAP"] > b1["MAP"] + 0.2
