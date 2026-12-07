"""Construit l'index de caractéristiques.  Usage : python scripts/build_index.py [--images DIR] [--out DIR]"""
import _bootstrap  # noqa: F401
import argparse
import logging

from shapevision.config import DATA_DIR, INDEX_DIR, setup_logging
from shapevision.index import ShapeIndex


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", default=str(DATA_DIR), help="dossier des images")
    ap.add_argument("--out", default=str(INDEX_DIR), help="dossier de sortie de l'index")
    a = ap.parse_args()
    setup_logging()
    idx = ShapeIndex.build(a.images)
    idx.save(a.out)
    print(f"Index : {len(idx)} images | shape {idx.shape.shape} | skeleton {idx.skeleton.shape} "
          f"| ignorées : {len(idx.errors)} | sha1 jeu de données : {idx.dataset_sha1[:12]}")
    print(f"Écrit dans {a.out}")


if __name__ == "__main__":
    main()
