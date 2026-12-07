"""Intégration sur le vrai dataset Formes (ignoré s'il est absent)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from shapevision.config import DATA_DIR, ROOT
from shapevision.evaluation import evaluate_loo, summarize
from shapevision.index import ShapeIndex

pytestmark = pytest.mark.skipif(not DATA_DIR.is_dir(), reason="dataset absent")


@pytest.fixture(scope="module")
def subset(tmp_path_factory):
    d = tmp_path_factory.mktemp("sub")
    for cls in ("apple", "bat", "children", "classic"):
        for i in range(1, 9):
            f = DATA_DIR / f"{cls}-{i}.jpg"
            if not f.exists():
                f = DATA_DIR / f"{cls}-0{i}.jpg"
            shutil.copy(f, d / f.name)
    return d


def test_real_subset_index_and_retrieval(subset):
    idx = ShapeIndex.build(subset)
    assert len(idx) == 32 and not idx.errors
    s = summarize(evaluate_loo(idx, "combined", "euclidean"))
    assert s["MAP"] > 0.5 and s["n_queries"] == 32       # le hasard donnerait ~0.25


def test_cli_build_and_search(subset, tmp_path):
    out = tmp_path / "idx"
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_index.py"), "--images", str(subset),
                        "--out", str(out)], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and (out / "metadata.json").is_file(), r.stderr
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "search.py"), str(subset / "bat-1.jpg"),
                        "--index", str(out), "--kind", "shape", "--top", "5"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "bat-1.jpg" in r.stdout.splitlines()[0]
    assert "bat-1.jpg" not in "\n".join(r.stdout.splitlines()[2:])   # requête exclue des résultats
    bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "search.py"), "inexistant.jpg",
                          "--index", str(out)], capture_output=True, text=True, env=env)
    assert bad.returncode == 1 and "Erreur" in bad.stderr
