"""Diagnostic quantitatif du dataset Formes (phase 1).

Aucune hypothèse n'est faite : tout est mesuré sur les fichiers réels.
Sorties : results/dataset_diagnostic.csv, results/dataset_summary.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Formes"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

NAME_RE = re.compile(r"^(?P<cls>[A-Za-z]+)-(?P<idx>\d+)\.(?P<ext>\w+)$")


def analyse(path: Path) -> dict:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    color = cv2.imread(str(path), cv2.IMREAD_COLOR)
    m = NAME_RE.match(path.name)
    h, w = gray.shape
    # Image réellement en niveaux de gris déguisés en RGB ?
    chan_diff = int(np.abs(color.astype(int)[..., 0] - color.astype(int)[..., 2]).max())
    # Pureté binaire : proportion de pixels hors {0,255} (artefacts JPEG)
    mid = float(((gray > 10) & (gray < 245)).mean())
    otsu_t, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fixed = (gray > 127).astype(np.uint8)
    # Polarité : moyenne des 4 coins (robuste même si la forme touche le bord).
    # NB : la règle « classe minoritaire = objet » a été testée et REJETÉE
    # (fausse sur 40/180 images : bell, apple, classic dont l'objet > 50 % des pixels).
    k = max(2, min(h, w) // 20)
    corners = np.concatenate([gray[:k, :k].ravel(), gray[:k, -k:].ravel(),
                              gray[-k:, :k].ravel(), gray[-k:, -k:].ravel()])
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    border_mean = float(border.mean())
    white_frac = float((bw == 255).mean())
    object_is_white = bool(corners.mean() < 128)
    fg = ((bw == 255) if object_is_white else (bw == 0)).astype(np.uint8)
    minority_rule_wrong = bool(((white_frac < 0.5) != object_is_white))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    areas = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)
    total = max(sum(areas), 1)
    # Trous (composantes du fond internes)
    bg = 1 - fg
    nb, labb, statsb, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    border_labels = set(np.unique(np.concatenate([labb[0], labb[-1], labb[:, 0], labb[:, -1]])))
    holes = [i for i in range(1, nb) if i not in border_labels]
    # Contact avec le bord
    touches = bool(fg[0].any() or fg[-1].any() or fg[:, 0].any() or fg[:, -1].any())
    return {
        "file": path.name,
        "class": m.group("cls") if m else None,
        "index_str": m.group("idx") if m else None,
        "ext": path.suffix.lower(),
        "bytes": path.stat().st_size,
        "width": w, "height": h,
        "aspect_wh": round(w / h, 3),
        "rgb_channel_max_diff": chan_diff,
        "pct_pixels_not_binary": round(100 * mid, 3),
        "n_unique_gray": int(len(np.unique(gray))),
        "mean_gray": round(float(gray.mean()), 2),
        "border_mean": round(border_mean, 2),
        "otsu_threshold": float(otsu_t),
        "pct_white": round(100 * white_frac, 2),
        "corner_mean": round(float(corners.mean()), 2),
        "object_is_white": object_is_white,
        "minority_rule_wrong": minority_rule_wrong,
        "pct_fg": round(100 * float(fg.mean()), 2),
        "fixed127_vs_otsu_pct_diff": round(100 * float(((gray > 127) != (bw == 255)).mean()), 4),
        "second_cc_area_px": int(areas[1]) if len(areas) > 1 else 0,
        "largest_hole_px": int(max((statsb[i, cv2.CC_STAT_AREA] for i in holes), default=0)),
        "n_components": int(n - 1),
        "n_components_ge_1pct": int(sum(a >= 0.01 * total for a in areas)),
        "largest_cc_share": round(areas[0] / total, 4) if areas else 0.0,
        "second_cc_share": round(areas[1] / total, 4) if len(areas) > 1 else 0.0,
        "n_holes": len(holes),
        "touches_border": touches,
    }


def main() -> None:
    files = sorted(RAW.glob("*"))
    files = [f for f in files if f.is_file()]
    df = pd.DataFrame([analyse(f) for f in files])
    df.to_csv(OUT / "dataset_diagnostic.csv", index=False)

    cls = df.groupby("class").size()
    summary = {
        "n_files": int(len(df)),
        "extensions": df["ext"].value_counts().to_dict(),
        "classes": cls.to_dict(),
        "n_classes": int(cls.shape[0]),
        "class_imbalance_ratio_max_min": float(cls.max() / cls.min()),
        "sizes_unique": int(df[["width", "height"]].drop_duplicates().shape[0]),
        "width_min_max": [int(df.width.min()), int(df.width.max())],
        "height_min_max": [int(df.height.min()), int(df.height.max())],
        "max_rgb_channel_diff": int(df.rgb_channel_max_diff.max()),
        "pct_not_binary_mean": float(df.pct_pixels_not_binary.mean()),
        "n_unique_gray_median": float(df.n_unique_gray.median()),
        "border_mean_min_max": [float(df.border_mean.min()), float(df.border_mean.max())],
        "pct_white_min_max": [float(df.pct_white.min()), float(df.pct_white.max())],
        "images_object_white_on_black": int(df.object_is_white.sum()),
        "images_black_object_on_white": int((~df.object_is_white).sum()),
        "images_pct_white_gt_50": int((df.pct_white > 50).sum()),
        "images_where_minority_rule_fails": int(df.minority_rule_wrong.sum()),
        "max_diff_fixed127_vs_otsu_pct": float(df.fixed127_vs_otsu_pct_diff.max()),
        "max_second_cc_area_px": int(df.second_cc_area_px.max()),
        "images_with_multiple_components": int((df.n_components > 1).sum()),
        "images_with_multiple_significant_components": int((df.n_components_ge_1pct > 1).sum()),
        "images_with_holes": int((df.n_holes > 0).sum()),
        "images_touching_border": int(df.touches_border.sum()),
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
