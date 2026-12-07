"""Évaluation leave-one-out sans fuite : Precision@K, Recall@K, AP/MAP.

Pour chaque requête i : (1) elle est retirée de la base, (2) le scaler est RÉ-AJUSTÉ sur les
N-1 images restantes puis appliqué à la requête, (3) on classe les N-1 images, (4) pertinence =
même étiquette. Les requêtes sans autre image de leur classe sont exclues (métriques indéfinies).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import KS
from .distances import Standardizer, distances_to
from .index import ShapeIndex
from .metrics import average_precision, precision_at_k, r_precision, recall_at_k


def evaluate_loo(index: ShapeIndex, kind: str, metric: str, ks: tuple[int, ...] = KS,
                 columns: list[int] | None = None, family_weights: tuple[float, float] | None = None,
                 strict_scaler: bool = True,
                 duplicates: dict[str, set[str]] | None = None) -> pd.DataFrame:
    """Retourne un DataFrame (une ligne par requête évaluable).

    duplicates : {image: copies géométriques}. Si fourni, ces copies sont retirées de la base pour
    la requête concernée (évaluation « dédupliquée » : on mesure la généralisation, pas la
    reconnaissance d'une copie miroir).
    """
    X = index.matrix(kind)
    if columns is not None:
        X = X[:, columns]
    labels = np.array([l if l is not None else "" for l in index.labels])
    n = len(labels)
    pos = {nm: k for k, nm in enumerate(index.names)}
    rows = []
    for i in range(n):
        others = np.arange(n) != i
        if duplicates:
            for nm in duplicates.get(index.names[i], ()):
                others[pos[nm]] = False
        n_rel = int((labels[others] == labels[i]).sum())
        if n_rel < 1 or labels[i] == "":
            continue
        scaler = Standardizer.fit(X[others] if strict_scaler else X)
        Z = scaler.transform(X)
        if family_weights is not None:
            Z = Z * np.array([family_weights[0]] * 13 + [family_weights[1]] * 8)
        d = distances_to(Z[i], Z[others], metric)
        order = np.argsort(d, kind="stable")
        rel = (labels[others][order] == labels[i])
        row = {"file": index.names[i], "class": labels[i], "n_relevant": n_rel,
               "AP": average_precision(rel, n_rel), "R_precision": r_precision(rel, n_rel),
               "top1": float(rel[0])}
        for k in ks:
            row[f"P@{k}"] = precision_at_k(rel, k)
            row[f"R@{k}"] = recall_at_k(rel, k, n_rel)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_query: pd.DataFrame) -> dict[str, float]:
    """MAP (moyenne sur les requêtes) et moyennes macro (moyenne des moyennes par classe)."""
    cols = [c for c in per_query.columns if c not in ("file", "class", "n_relevant")]
    micro = per_query[cols].mean()
    macro = per_query.groupby("class")[cols].mean().mean()
    out = {f"{c}": float(micro[c]) for c in cols}
    out["MAP"] = out.pop("AP")
    out["macro_MAP"] = float(macro["AP"])
    out["n_queries"] = int(len(per_query))
    return out


def random_baseline(index: ShapeIndex, ks: tuple[int, ...] = KS, trials: int = 200,
                    seed: int = 0) -> dict[str, float]:
    """Classement aléatoire (graine fixe) : plancher de comparaison, calculé, non inventé."""
    rng = np.random.default_rng(seed)
    labels = np.array([l or "" for l in index.labels])
    n = len(labels)
    acc: dict[str, list[float]] = {}
    for i in range(n):
        n_rel = int((labels == labels[i]).sum()) - 1
        if n_rel < 1 or labels[i] == "":
            continue
        pool = labels[np.arange(n) != i] == labels[i]
        aps, ps = [], {k: [] for k in ks}
        for _ in range(trials):
            rel = rng.permutation(pool)
            aps.append(average_precision(rel, n_rel))
            for k in ks:
                ps[k].append(precision_at_k(rel, k))
        acc.setdefault("MAP", []).append(float(np.mean(aps)))
        for k in ks:
            acc.setdefault(f"P@{k}", []).append(float(np.mean(ps[k])))
    return {k: float(np.mean(v)) for k, v in acc.items()}
