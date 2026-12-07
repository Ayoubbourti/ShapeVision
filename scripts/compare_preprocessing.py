"""Compare les choix de prétraitement (impact mesuré en MAP, leave-one-out, euclidienne).

Usage : python scripts/compare_preprocessing.py
Sortie : results/preprocessing_comparison.csv, results/figures/preprocessing_comparison.png
"""
import _bootstrap  # noqa: F401
import dataclasses
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from shapevision.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR, EngineParams, PreprocessParams, SkeletonParams, setup_logging
from shapevision.evaluation import evaluate_loo, summarize
from shapevision.index import ShapeIndex

P, K = PreprocessParams(), SkeletonParams()
VARIANTS = {
    "référence (retenu)": EngineParams(),
    "seuil Otsu": EngineParams(dataclasses.replace(P, threshold=None), K),
    "seuil fixe 200": EngineParams(dataclasses.replace(P, threshold=200), K),
    "polarité 'minoritaire' (rejetée)": EngineParams(dataclasses.replace(P, polarity="minority"), K),
    "sans suppression du bruit (ratio 0)": EngineParams(dataclasses.replace(P, min_component_ratio=0.0), K),
    "sans comblement des trous": EngineParams(dataclasses.replace(P, hole_fill_ratio=None), K),
    "comblement de tous les trous": EngineParams(dataclasses.replace(P, hole_fill_ratio=1.0), K),
    "normalisation 128 px": EngineParams(dataclasses.replace(P, norm_size=128), K),
    "normalisation 512 px": EngineParams(dataclasses.replace(P, norm_size=512), K),
    "sans élagage du squelette": EngineParams(P, SkeletonParams(prune_ratio=None)),
    "élagage 2 %": EngineParams(P, SkeletonParams(prune_ratio=0.02)),
    "élagage 8 %": EngineParams(P, SkeletonParams(prune_ratio=0.08)),
}


def main() -> None:
    setup_logging(40)
    rows = []
    for name, params in VARIANTS.items():
        t = time.time()
        idx = ShapeIndex.build(DATA_DIR, params)
        row = {"variante": name, "n_indexees": len(idx), "temps_s": round(time.time() - t, 1)}
        for kind in ("shape", "skeleton", "combined"):
            s = summarize(evaluate_loo(idx, kind, "euclidean"))
            row[f"MAP_{kind}"], row[f"P@10_{kind}"] = s["MAP"], s["P@10"]
        rows.append(row)
        print(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "preprocessing_comparison.csv", index=False, float_format="%.6f")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    d = df.set_index("variante")[["MAP_shape", "MAP_skeleton", "MAP_combined"]]
    d.columns = ["Forme", "Squelette", "Combiné"]
    d.plot.barh(ax=ax, color=["#2c7fb8", "#e08214", "#4d9221"], width=.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.invert_yaxis(); ax.set_ylabel(""); ax.set_xlabel("MAP (leave-one-out, distance euclidienne)")
    ax.set_title("Effet des choix de prétraitement")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "preprocessing_comparison.png", dpi=130)


if __name__ == "__main__":
    main()
