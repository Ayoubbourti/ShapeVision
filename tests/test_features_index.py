import json

import cv2
import numpy as np
import pytest

from conftest import cross, disk
from shapevision.exceptions import IndexError_
from shapevision.features import COMBINED_FEATURE_NAMES, extract_features
from shapevision.index import ShapeIndex, label_from_name


def test_vector_dimensions_and_combined_is_concatenation():
    f = extract_features(cross())
    assert f.vector("shape").shape == (13,) and f.vector("skeleton").shape == (8,)
    assert np.array_equal(f.vector("combined"), np.concatenate([f.shape, f.skeleton]))
    assert len(COMBINED_FEATURE_NAMES) == 21
    with pytest.raises(ValueError):
        f.vector("inconnu")


def test_features_deterministic():
    assert np.array_equal(extract_features(cross()).vector("combined"),
                          extract_features(cross()).vector("combined"))


def test_label_from_name():
    assert label_from_name("apple-12.jpg") == "apple" and label_from_name("Car-01.jpg") == "car"
    assert label_from_name("xyz.png") is None


def test_build_save_load_roundtrip_and_reproducible(mini_dataset, tmp_path):
    a = ShapeIndex.build(mini_dataset)
    b = ShapeIndex.build(mini_dataset)
    assert np.array_equal(a.shape, b.shape) and np.array_equal(a.skeleton, b.skeleton)
    assert a.dataset_sha1 == b.dataset_sha1 and len(a) == 12
    a.save(tmp_path / "idx")
    c = ShapeIndex.load(tmp_path / "idx")
    assert c.names == a.names and c.labels == a.labels
    assert np.allclose(c.shape, a.shape) and np.allclose(c.skeleton, a.skeleton)
    assert (tmp_path / "idx" / "features.csv").is_file()


def test_build_skips_invalid_images_and_records_errors(mini_dataset):
    cv2.imwrite(str(mini_dataset / "empty-1.png"), np.zeros((50, 50), np.uint8))
    (mini_dataset / "broken-1.png").write_bytes(b"not an image")
    idx = ShapeIndex.build(mini_dataset)
    assert len(idx) == 12 and set(idx.errors) == {"empty-1.png", "broken-1.png"}


def test_load_missing_or_corrupted_index(tmp_path, mini_dataset):
    with pytest.raises(IndexError_):
        ShapeIndex.load(tmp_path / "absent")
    idx = ShapeIndex.build(mini_dataset)
    idx.save(tmp_path / "i")
    meta = json.loads((tmp_path / "i" / "metadata.json").read_text())
    meta["feature_names"]["shape"] = list(reversed(meta["feature_names"]["shape"]))
    (tmp_path / "i" / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(IndexError_):
        ShapeIndex.load(tmp_path / "i")


def test_validate_detects_bad_shapes(mini_dataset):
    idx = ShapeIndex.build(mini_dataset)
    idx.shape = idx.shape[:, :5]
    with pytest.raises(IndexError_):
        idx.validate()
