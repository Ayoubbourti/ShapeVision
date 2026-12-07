"""Évaluation leave-one-out : Precision@K, Recall@K, MAP.  Usage : python scripts/evaluate.py"""
import _bootstrap  # noqa: F401
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shapevision.config import FIGURES_DIR, INDEX_DIR, KINDS, KS, METRICS, RESULTS_DIR, setup_logging
from shapevision.config import DATA_DIR
from shapevision.duplicates import find_duplicates
from shapevision.evaluation import evaluate_loo, random_baseline, summarize
from shapevision.index import ShapeIndex

KL = {"shape": "Forme", "skeleton": "Squelette", "combined": "Combiné"}
ML = {"euclidean": "Euclidienne", "manhattan": "Manhattan", "cosine": "Cosinus"}
COLORS = {"shape": "#2c7fb8", "skeleton": "#e08214", "combined": "#4d9221"}
# colonnes de la matrice « combined » : 0-5 géométrie, 6-12 Hu, 13-15 topologie, 16-20 métrique
ABLATIONS = {
    "shape_geometry_only": list(range(0, 6)),
    "shape_hu_only": list(range(6, 13)),
    # retire eccentricity (r=0,99 avec hu2) et hu5-hu7 (corrélés à hu4, |r| >= 0,91) : test de redondance
    "shape_reduced_no_redundant": [0, 1, 2, 3, 4, 6, 7, 8, 9],
    "skeleton_topology_only": [14, 15, 16],
    "skeleton_metric_only": [13, 17, 18, 19, 20],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", default=str(INDEX_DIR))
    a = ap.parse_args()
    setup_logging()
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    idx = ShapeIndex.load(a.index)

    summ, per_class, per_query = [], [], []
    for kind in KINDS:
        for metric in METRICS:
            pq = evaluate_loo(idx, kind, metric)
            s = summarize(pq)
            summ.append({"kind": kind, "metric": metric, **s})
            pc = pq.groupby("class")[["AP", "P@5", "P@10", "P@20", "R@5", "R@10", "R@20"]].mean()
            pc.insert(0, "metric", metric); pc.insert(0, "kind", kind)
            per_class.append(pc.reset_index())
            pq.insert(0, "metric", metric); pq.insert(0, "kind", kind)
            per_query.append(pq)
    base = random_baseline(idx)
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(RESULTS_DIR / "evaluation_summary.csv", index=False, float_format="%.6f")
    pd.concat(per_class).to_csv(RESULTS_DIR / "evaluation_per_class.csv", index=False, float_format="%.6f")
    pd.concat(per_query).to_csv(RESULTS_DIR / "evaluation_per_query.csv", index=False, float_format="%.6f")
    pd.DataFrame([{"method": "random_ranking (200 essais, seed 0)", **base}]).to_csv(
        RESULTS_DIR / "evaluation_random_baseline.csv", index=False, float_format="%.6f")

    # Ablations (distance euclidienne)
    ab = []
    for name, cols in ABLATIONS.items():
        s = summarize(evaluate_loo(idx, "combined", "euclidean", columns=cols))
        ab.append({"variant": name, "n_features": len(cols), **s})
    w = (1 / np.sqrt(13), 1 / np.sqrt(8))
    s = summarize(evaluate_loo(idx, "combined", "euclidean", family_weights=w))
    ab.append({"variant": "combined_balanced_families", "n_features": 21, **s})
    pd.DataFrame(ab).to_csv(RESULTS_DIR / "ablation_summary.csv", index=False, float_format="%.6f")

    # Évaluation dédupliquée : les copies miroir / rotation 90° de la requête sont retirées de la base
    dups = find_duplicates(idx, DATA_DIR)
    pd.DataFrame([{"image": k, "copies_geometriques": ";".join(sorted(v))} for k, v in sorted(dups.items())]
                 ).to_csv(RESULTS_DIR / "duplicates.csv", index=False)
    dd = []
    for kind in KINDS:
        for metric in METRICS:
            s = summarize(evaluate_loo(idx, kind, metric, duplicates=dups))
            dd.append({"kind": kind, "metric": metric, **s})
    pd.DataFrame(dd).to_csv(RESULTS_DIR / "evaluation_dedup_summary.csv", index=False, float_format="%.6f")
    print(f"\nImages ayant au moins une copie géométrique : {len(dups)} / {len(idx)}")

    # Sensibilité : scaler ajusté sur tout l'index (fuite non-supervisée) vs strict
    sens = []
    for kind in KINDS:
        for strict in (True, False):
            s = summarize(evaluate_loo(idx, kind, "euclidean", strict_scaler=strict))
            sens.append({"kind": kind, "strict_scaler": strict, "MAP": s["MAP"], "P@10": s["P@10"]})
    pd.DataFrame(sens).to_csv(RESULTS_DIR / "scaler_sensitivity.csv", index=False, float_format="%.6f")

    # ---- Figures ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    wbar = 0.25
    for j, kind in enumerate(KINDS):
        v = [summ_df[(summ_df.kind == kind) & (summ_df.metric == m)].MAP.iloc[0] for m in METRICS]
        ax.bar(np.arange(3) + (j - 1) * wbar, v, wbar, label=KL[kind], color=COLORS[kind])
        for x, y in zip(np.arange(3) + (j - 1) * wbar, v):
            ax.text(x, y + 0.005, f"{y:.3f}", ha="center", fontsize=8)
    ax.axhline(base["MAP"], color="grey", ls="--", label=f"Niveau aléatoire ({base['MAP']:.3f})")
    ax.set_xticks(range(3)); ax.set_xticklabels([ML[m] for m in METRICS]); ax.set_ylabel("MAP"); ax.set_ylim(0, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
    ax.set_title("MAP (leave-one-out) par vecteur et par distance")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "map_comparison.png", dpi=130); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for kind in KINDS:
        r = summ_df[(summ_df.kind == kind) & (summ_df.metric == "euclidean")].iloc[0]
        axs[0].plot(KS, [r[f"P@{k}"] for k in KS], "o-", label=KL[kind], color=COLORS[kind])
        axs[1].plot(KS, [r[f"R@{k}"] for k in KS], "o-", label=KL[kind], color=COLORS[kind])
    axs[0].plot(KS, [base[f"P@{k}"] for k in KS], "--", color="grey", label="Niveau aléatoire")
    axs[0].set_title("Precision@K (euclidienne)"); axs[1].set_title("Recall@K (euclidienne)")
    for x in axs:
        x.set_xlabel("K"); x.set_xticks(KS); x.legend(); x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "precision_recall_at_k.png", dpi=130); plt.close(fig)

    pc = pd.concat(per_class)
    pc = pc[pc.metric == "euclidean"].pivot(index="class", columns="kind", values="AP")[list(KINDS)].rename(columns=KL)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pc.plot.bar(ax=ax, color=[COLORS[k] for k in KINDS], width=.8)
    ax.legend(title="Vecteur", loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    ax.set_xlabel(""); ax.set_ylim(0, 1.05); ax.set_ylabel("AP moyenne"); ax.set_title("Average Precision par classe (distance euclidienne)"); ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "ap_per_class.png", dpi=130); plt.close(fig)

    print(summ_df.round(4).to_string(index=False))
    print("\nBaseline aléatoire:", {k: round(v, 4) for k, v in base.items()})
    print("\n", pd.DataFrame(ab).round(4).to_string(index=False))
    print("\nDÉDUPLIQUÉ\n", pd.DataFrame(dd).round(4).to_string(index=False))
    print("\n", pd.DataFrame(sens).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
