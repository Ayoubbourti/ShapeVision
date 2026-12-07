"""Application Flask ShapeVision : API JSON + pages. Le backend appelle le vrai moteur CBIR."""
from __future__ import annotations

import base64
import logging
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shapevision.config import (ALLOWED_EXT, DATA_DIR, FIGURES_DIR, INDEX_DIR, KINDS, METRICS,  # noqa: E402
                                MAX_UPLOAD_BYTES, RESULTS_DIR)
from shapevision.exceptions import InvalidImageError, InvalidShapeError, ShapeVisionError  # noqa: E402
from shapevision.features import COMBINED_FEATURE_NAMES, FEATURE_NAMES, extract_features  # noqa: E402
from shapevision.index import ShapeIndex  # noqa: E402
from shapevision.search import SearchEngine  # noqa: E402
from shapevision.visualization import render_views, to_png  # noqa: E402

log = logging.getLogger("shapevision.web")
MAX_K = 50
PAGES = {"dashboard": "Dashboard", "search": "Image Search", "dataset": "Dataset Explorer",
         "descriptors": "Descriptor Analysis", "evaluation": "Evaluation"}


def create_app(index_dir: Path | str = INDEX_DIR, image_dir: Path | str = DATA_DIR,
               results_dir: Path | str = RESULTS_DIR) -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024
    image_dir, results_dir = Path(image_dir), Path(results_dir)
    index = ShapeIndex.load(Path(index_dir))
    engines: dict[tuple[str, str], SearchEngine] = {}
    name_set = set(index.names)

    def engine(kind: str, metric: str) -> SearchEngine:
        if (kind, metric) not in engines:
            engines[(kind, metric)] = SearchEngine(index, kind, metric)
        return engines[(kind, metric)]

    @lru_cache(maxsize=512)
    def dataset_feats(name: str):
        return extract_features(image_dir / name, index.params)

    @lru_cache(maxsize=512)
    def views_png(name: str, view: str) -> bytes:
        return to_png(render_views(dataset_feats(name))[view])

    def err(msg: str, code: int):
        return jsonify({"error": msg}), code

    def data_uri(png: bytes) -> str:
        return "data:image/png;base64," + base64.b64encode(png).decode()

    # ---------------- sécurité : en-têtes ----------------
    @app.after_request
    def headers(resp: Response) -> Response:
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; "
                                                   "style-src 'self'; script-src 'self'")
        return resp

    # ---------------- pages ----------------
    @app.get("/")
    def page_dashboard():
        return render_template("dashboard.html", page="dashboard", pages=PAGES)

    for key in ("search", "dataset", "descriptors", "evaluation"):
        app.add_url_rule(f"/{key}", key, (lambda k=key: render_template(f"{k}.html", page=k, pages=PAGES)))

    # ---------------- médias ----------------
    @app.get("/media/<view>/<name>")
    def media(view: str, name: str):
        if name not in name_set or view not in ("original", "contour", "skeleton"):
            abort(404)
        try:
            return Response(views_png(name, view), mimetype="image/png",
                            headers={"Cache-Control": "public, max-age=3600"})
        except ShapeVisionError:
            abort(404)

    @app.get("/results/figures/<path:fname>")
    def figures(fname: str):
        return send_from_directory(results_dir / "figures", fname)

    # ---------------- API ----------------
    @app.get("/api/meta")
    def api_meta():
        classes = pd.Series([l or "?" for l in index.labels]).value_counts().sort_index()
        return jsonify({"n_images": len(index), "n_errors": len(index.errors), "classes": classes.to_dict(),
                        "kinds": list(KINDS), "metrics": list(METRICS), "max_k": MAX_K,
                        "dims": {"shape": index.shape.shape[1], "skeleton": index.skeleton.shape[1],
                                 "combined": index.shape.shape[1] + index.skeleton.shape[1]},
                        "params": index.params.to_dict(), "dataset_sha1": index.dataset_sha1[:12],
                        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024)})

    @app.get("/api/dataset")
    def api_dataset():
        return jsonify([{"name": n, "label": l} for n, l in zip(index.names, index.labels)])

    @app.get("/api/image/<name>")
    def api_image(name: str):
        if name not in name_set:
            return err("Image inconnue.", 404)
        f = dataset_feats(name)
        i = index.names.index(name)
        return jsonify({"name": name, "label": index.labels[i], "size": list(f.pre.gray.shape[::-1]),
                        "inverted": f.pre.inverted, "removed_components": f.pre.n_removed_components,
                        "filled_holes": f.pre.n_filled_holes,
                        "shape": dict(zip(FEATURE_NAMES["shape"], map(float, index.shape[i]))),
                        "skeleton": dict(zip(FEATURE_NAMES["skeleton"], map(float, index.skeleton[i])))})

    @app.get("/api/descriptors")
    def api_descriptors():
        X = index.matrix("combined")
        labels = np.array([l or "?" for l in index.labels])
        per_class, fisher = {}, {}
        for c in sorted(set(labels)):
            sub = X[labels == c]
            per_class[c] = {n: [float(sub[:, j].mean()), float(sub[:, j].std())]
                            for j, n in enumerate(COMBINED_FEATURE_NAMES)}
        gm = X.mean(axis=0)
        for j, n in enumerate(COMBINED_FEATURE_NAMES):
            between = sum((labels == c).sum() * (X[labels == c, j].mean() - gm[j]) ** 2 for c in set(labels))
            within = sum(((X[labels == c, j] - X[labels == c, j].mean()) ** 2).sum() for c in set(labels))
            fisher[n] = float(between / within) if within > 1e-12 else 0.0
        std = X.std(axis=0)
        Z = (X - X.mean(axis=0)) / np.where(std < 1e-12, 1, std)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.nan_to_num(np.corrcoef(Z.T))
        return jsonify({"features": COMBINED_FEATURE_NAMES, "per_class": per_class, "fisher": fisher,
                        "corr": corr.round(3).tolist(), "n_shape": index.shape.shape[1]})

    @app.get("/api/evaluation")
    def api_evaluation():
        def read(name):
            p = results_dir / name
            return pd.read_csv(p).round(6).to_dict("records") if p.is_file() else None
        out = {"summary": read("evaluation_summary.csv"), "per_class": read("evaluation_per_class.csv"),
               "ablation": read("ablation_summary.csv"), "baseline": read("evaluation_random_baseline.csv"),
               "preprocessing": read("preprocessing_comparison.csv"),
               "figures": [f.name for f in sorted((results_dir / "figures").glob("*.png"))
                           if f.name in ("map_comparison.png", "precision_recall_at_k.png",
                                         "ap_per_class.png", "preprocessing_comparison.png")]}
        if out["summary"] is None:
            return err("Aucun résultat d'évaluation : lancez `python scripts/evaluate.py`.", 404)
        return jsonify(out)

    @app.post("/api/search")
    def api_search():
        kind = request.form.get("kind", "combined")
        metric = request.form.get("metric", "euclidean")
        if kind not in KINDS:
            return err(f"Vecteur invalide (attendu : {', '.join(KINDS)}).", 400)
        if metric not in METRICS:
            return err(f"Distance invalide (attendu : {', '.join(METRICS)}).", 400)
        try:
            k = int(request.form.get("k", 10))
        except ValueError:
            return err("K doit être un entier.", 400)
        if not 1 <= k <= MAX_K:
            return err(f"K doit être entre 1 et {MAX_K}.", 400)
        t0 = time.perf_counter()
        try:
            up = request.files.get("image")
            ds_name = request.form.get("image_name", "").strip()
            if up and up.filename:
                ext = Path(up.filename).suffix.lower()
                if ext not in ALLOWED_EXT:
                    return err(f"Format non autorisé ({ext or 'aucun'}). Autorisés : "
                               f"{', '.join(sorted(ALLOWED_EXT))}.", 415)
                data = up.read(MAX_UPLOAD_BYTES + 1)
                if len(data) > MAX_UPLOAD_BYTES:
                    return err(f"Fichier trop volumineux (max {MAX_UPLOAD_BYTES // 1048576} Mo).", 413)
                feats = extract_features(data, index.params)
                qname = None
                qlabel = None
                qdisplay = Path(up.filename).name[:80]
            elif ds_name:
                if ds_name not in name_set:
                    return err("Image de la base inconnue.", 404)
                feats = dataset_feats(ds_name)
                qname, qdisplay = ds_name, ds_name
                qlabel = index.labels[index.names.index(ds_name)]
            else:
                return err("Fournissez une image (upload) ou choisissez une image de la base.", 400)
            hits = engine(kind, metric).search_features(feats, k, query_name=qname)
        except (InvalidImageError, InvalidShapeError) as exc:
            return err(str(exc), 422)
        except ShapeVisionError as exc:
            return err(str(exc), 400)
        except Exception:  # noqa: BLE001
            log.exception("Erreur interne de recherche")
            return err("Erreur interne du serveur.", 500)
        views = {k_: data_uri(to_png(v)) for k_, v in render_views(feats).items()}
        res = [{"rank": h.rank, "name": h.name, "label": h.label, "distance": round(h.distance, 5),
                "relevant": (h.label == qlabel) if qlabel else None} for h in hits]
        resp = {"query": {"name": qdisplay, "label": qlabel, "views": views,
                          "in_index": qname is not None},
                "kind": kind, "metric": metric, "k": k, "hits": res,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        if qlabel:
            n_rel_total = sum(1 for l in index.labels if l == qlabel) - 1
            n_ok = sum(1 for r in res if r["relevant"])
            resp["query_metrics"] = {"precision_at_k": n_ok / k,
                                     "recall_at_k": (n_ok / n_rel_total) if n_rel_total > 0 else None,
                                     "n_relevant_in_base": n_rel_total}
        return jsonify(resp)

    @app.errorhandler(413)
    def too_large(_):
        return err(f"Fichier trop volumineux (max {MAX_UPLOAD_BYTES // 1048576} Mo).", 413)

    @app.errorhandler(404)
    def not_found(e):
        if request.path.startswith("/api/"):
            return err("Ressource introuvable.", 404)
        return render_template("error.html", page="", pages=PAGES, message="Page introuvable."), 404

    return app


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    create_app().run(host=a.host, port=a.port, debug=False)
