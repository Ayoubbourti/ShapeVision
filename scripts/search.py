"""Recherche d'images similaires.

Usage : python scripts/search.py IMAGE [--kind shape|skeleton|combined]
                                       [--metric euclidean|manhattan|cosine] [--top 10]
"""
import _bootstrap  # noqa: F401
import argparse
import sys
from pathlib import Path

from shapevision.config import DATA_DIR, INDEX_DIR, KINDS, METRICS, setup_logging
from shapevision.exceptions import ShapeVisionError
from shapevision.index import ShapeIndex
from shapevision.search import SearchEngine


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("image", help="chemin de l'image requête, ou nom d'une image de la base")
    ap.add_argument("--kind", default="combined", choices=KINDS)
    ap.add_argument("--metric", default="euclidean", choices=METRICS)
    ap.add_argument("--top", type=int, default=10, help="K (5, 10, 20...)")
    ap.add_argument("--index", default=str(INDEX_DIR))
    a = ap.parse_args()
    setup_logging(40)
    path = Path(a.image)
    if not path.is_file() and (DATA_DIR / a.image).is_file():
        path = DATA_DIR / a.image
    try:
        eng = SearchEngine(ShapeIndex.load(a.index), a.kind, a.metric)
        hits = eng.search_image(path, a.top, query_name=path.name)
    except (ShapeVisionError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    print(f"Requête : {path.name} | vecteur : {a.kind} | distance : {a.metric} | Top-{a.top}")
    print(f"{'Rang':>4}  {'Image':<18}{'Classe':<10}{'Distance':>10}")
    for h in hits:
        print(f"{h.rank:>4}  {h.name:<18}{h.label or '?':<10}{h.distance:>10.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
