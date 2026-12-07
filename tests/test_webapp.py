import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))
from app import create_app  # noqa: E402
from conftest import cross, disk  # noqa: E402
from shapevision.config import MAX_UPLOAD_BYTES  # noqa: E402
from shapevision.index import ShapeIndex  # noqa: E402


@pytest.fixture
def client(mini_dataset, tmp_path):
    ShapeIndex.build(mini_dataset).save(tmp_path / "idx")
    app = create_app(tmp_path / "idx", mini_dataset, tmp_path / "res")
    app.testing = True
    return app.test_client()


def png(img):
    return io.BytesIO(cv2.imencode(".png", img)[1].tobytes())


def post(client, **kw):
    return client.post("/api/search", data=kw, content_type="multipart/form-data")


def test_pages_render(client):
    for p in ("/", "/search", "/dataset", "/descriptors", "/evaluation"):
        r = client.get(p)
        assert r.status_code == 200 and b"ShapeVision" in r.data
        assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert client.get("/nimportequoi").status_code == 404


def test_search_by_dataset_image_calls_real_engine(client):
    r = post(client, image_name="cross-1.png", kind="shape", metric="manhattan", k="5")
    j = r.get_json()
    assert r.status_code == 200 and len(j["hits"]) == 5 and j["hits"][0]["label"] == "cross"
    assert "cross-1.png" not in [h["name"] for h in j["hits"]] and j["query"]["in_index"]
    assert j["query_metrics"]["precision_at_k"] == sum(h["relevant"] for h in j["hits"]) / 5
    assert j["query"]["views"]["skeleton"].startswith("data:image/png;base64,")


def test_search_by_upload(client):
    r = post(client, image=(png(cross(90, 25)), "ma_croix.png"), kind="combined", metric="euclidean", k="3")
    j = r.get_json()
    assert r.status_code == 200 and j["hits"][0]["label"] == "cross" and not j["query"]["in_index"]
    assert "query_metrics" not in j


@pytest.mark.parametrize("kind,metric,k,code", [("x", "euclidean", "5", 400), ("shape", "x", "5", 400),
                                                ("shape", "euclidean", "0", 400), ("shape", "euclidean", "999", 400),
                                                ("shape", "euclidean", "abc", 400)])
def test_parameter_validation(client, kind, metric, k, code):
    assert post(client, image_name="cross-1.png", kind=kind, metric=metric, k=k).status_code == code


def test_upload_validation_errors(client):
    assert post(client).status_code == 400
    assert post(client, image=(io.BytesIO(b"abc"), "x.txt")).status_code == 415
    assert post(client, image=(io.BytesIO(b"<?php echo 1;"), "x.png")).status_code == 422       # faux PNG
    assert post(client, image=(png(np.zeros((80, 80), np.uint8)), "noir.png")).status_code == 422  # sans silhouette
    assert post(client, image=(io.BytesIO(b"0" * (MAX_UPLOAD_BYTES + 10)), "big.png")).status_code == 413
    assert post(client, image_name="../../etc/passwd").status_code == 404
    assert post(client, image_name="inconnue.png").status_code == 404


def test_media_security_and_content(client):
    r = client.get("/media/contour/disk-1.png")
    assert r.status_code == 200 and r.mimetype == "image/png" and r.data[:4] == b"\x89PNG"
    assert client.get("/media/original/..%2Fconftest.py").status_code == 404
    assert client.get("/media/evil/disk-1.png").status_code == 404


def test_json_endpoints(client):
    m = client.get("/api/meta").get_json()
    assert m["n_images"] == 12 and m["dims"] == {"shape": 13, "skeleton": 8, "combined": 21}
    assert len(client.get("/api/dataset").get_json()) == 12
    d = client.get("/api/descriptors").get_json()
    assert len(d["features"]) == 21 and len(d["corr"]) == 21 and "disk" in d["per_class"]
    i = client.get("/api/image/disk-1.png").get_json()
    assert len(i["shape"]) == 13 and len(i["skeleton"]) == 8
    r = client.get("/api/evaluation")
    assert r.status_code == 404 and "evaluate.py" in r.get_json()["error"]   # pas de résultats inventés


def test_evaluation_api_keeps_full_precision(mini_dataset, tmp_path):
    """Pas de double arrondi : 0.129491 ne doit pas devenir 0.1295 (puis « 0.130 » à l'écran)."""
    ShapeIndex.build(mini_dataset).save(tmp_path / "idx")
    res = tmp_path / "res"
    (res / "figures").mkdir(parents=True)
    (res / "evaluation_summary.csv").write_text("kind,metric,MAP\nshape,euclidean,0.129491\n")
    app = create_app(tmp_path / "idx", mini_dataset, res)
    app.testing = True
    j = app.test_client().get("/api/evaluation").get_json()
    assert j["summary"][0]["MAP"] == 0.129491
