"""Index de caractéristiques : construction, sauvegarde, chargement, validation."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ALLOWED_EXT, EngineParams
from .descriptors_shape import SHAPE_FEATURE_NAMES
from .descriptors_skeleton import SKELETON_FEATURE_NAMES
from .exceptions import IndexError_, ShapeVisionError
from .features import FEATURE_NAMES, extract_features

log = logging.getLogger(__name__)
LABEL_RE = re.compile(r"^([A-Za-z]+)-\d+")
INDEX_VERSION = 1


def label_from_name(name: str) -> str | None:
    """Étiquette déduite du nom de fichier (ex. 'apple-12.jpg' -> 'apple')."""
    m = LABEL_RE.match(name)
    return m.group(1).lower() if m else None


@dataclass
class ShapeIndex:
    names: list[str]
    labels: list[str | None]
    shape: np.ndarray
    skeleton: np.ndarray
    params: EngineParams
    errors: dict[str, str] = field(default_factory=dict)
    dataset_sha1: str = ""

    def __len__(self) -> int:
        return len(self.names)

    def matrix(self, kind: str) -> np.ndarray:
        """Matrice (n, d) du type demandé : shape, skeleton ou combined (concaténation)."""
        if kind == "shape":
            return self.shape
        if kind == "skeleton":
            return self.skeleton
        if kind == "combined":
            return np.hstack([self.shape, self.skeleton])
        raise ValueError(f"Type de vecteur inconnu : {kind!r}")

    def validate(self) -> None:
        n = len(self.names)
        if self.shape.shape != (n, len(SHAPE_FEATURE_NAMES)) or \
                self.skeleton.shape != (n, len(SKELETON_FEATURE_NAMES)):
            raise IndexError_("Dimensions de l'index incohérentes.")
        if len(self.labels) != n or len(set(self.names)) != n:
            raise IndexError_("Noms/étiquettes incohérents ou dupliqués.")
        if not (np.isfinite(self.shape).all() and np.isfinite(self.skeleton).all()):
            raise IndexError_("Valeurs non finies dans l'index.")

    # ---- construction ----------------------------------------------------------------
    @classmethod
    def build(cls, image_dir: Path, params: EngineParams | None = None) -> "ShapeIndex":
        params = params or EngineParams()
        files = sorted(p for p in Path(image_dir).iterdir()
                       if p.is_file() and p.suffix.lower() in ALLOWED_EXT)
        if not files:
            raise IndexError_(f"Aucune image dans {image_dir}")
        names, labels, sv, kv, errors = [], [], [], [], {}
        sha = hashlib.sha1()
        for p in files:
            sha.update(p.name.encode())
            sha.update(p.read_bytes())
            try:
                f = extract_features(p, params)
            except ShapeVisionError as exc:
                log.warning("Image ignorée %s : %s", p.name, exc)
                errors[p.name] = str(exc)
                continue
            names.append(p.name)
            labels.append(label_from_name(p.name))
            sv.append(f.shape)
            kv.append(f.skeleton)
        idx = cls(names, labels, np.vstack(sv), np.vstack(kv), params, errors, sha.hexdigest())
        idx.validate()
        log.info("Index construit : %d images, %d ignorées", len(names), len(errors))
        return idx

    # ---- persistance -----------------------------------------------------------------
    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "features.npz", shape=self.shape, skeleton=self.skeleton)
        meta = {"version": INDEX_VERSION, "names": self.names, "labels": self.labels,
                "feature_names": {"shape": FEATURE_NAMES["shape"],
                                  "skeleton": FEATURE_NAMES["skeleton"]},
                "params": self.params.to_dict(), "errors": self.errors,
                "dataset_sha1": self.dataset_sha1}
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        df = pd.DataFrame(np.hstack([self.shape, self.skeleton]), columns=FEATURE_NAMES["combined"])
        df.insert(0, "label", self.labels)
        df.insert(0, "file", self.names)
        df.to_csv(out_dir / "features.csv", index=False, float_format="%.8g")

    @classmethod
    def load(cls, in_dir: Path) -> "ShapeIndex":
        in_dir = Path(in_dir)
        try:
            meta = json.loads((in_dir / "metadata.json").read_text())
            arr = np.load(in_dir / "features.npz")
        except FileNotFoundError as exc:
            raise IndexError_(f"Index absent dans {in_dir} : lancez scripts/build_index.py") from exc
        if meta.get("version") != INDEX_VERSION:
            raise IndexError_("Version d'index incompatible.")
        if meta["feature_names"]["shape"] != SHAPE_FEATURE_NAMES or \
                meta["feature_names"]["skeleton"] != SKELETON_FEATURE_NAMES:
            raise IndexError_("Ordre/noms des caractéristiques différent du code : reconstruisez.")
        idx = cls(meta["names"], meta["labels"], arr["shape"], arr["skeleton"],
                  EngineParams.from_dict(meta["params"]), meta.get("errors", {}),
                  meta.get("dataset_sha1", ""))
        idx.validate()
        return idx
