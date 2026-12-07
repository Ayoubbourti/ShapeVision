"""Configuration centralisée (chemins et hyperparamètres)."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "Formes"
INDEX_DIR = ROOT / "index"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

KINDS = ("shape", "skeleton", "combined")
METRICS = ("euclidean", "manhattan", "cosine")
KS = (5, 10, 20)
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 25_000_000


@dataclass(frozen=True)
class PreprocessParams:
    """Paramètres de prétraitement (valeurs justifiées dans docs/ et le rapport)."""

    threshold: int | None = 127          # None => Otsu
    min_component_ratio: float = 0.01    # supprime les composantes < 1 % de la plus grande
    hole_fill_ratio: float | None = 0.0005  # comble les trous < 0,05 % de l'objet ; None => aucun
    norm_size: int = 256                 # plus grand côté après normalisation
    pad: int = 4                         # marge autour de la boîte englobante
    polarity: str = "corners"            # "corners" (retenu) ou "minority" (expérience de comparaison)


@dataclass(frozen=True)
class SkeletonParams:
    prune_ratio: float | None = 0.04     # élague les branches terminales dépassant < 4 % de norm_size du disque inscrit ; None => aucun
    prune_iterations: int = 3


@dataclass(frozen=True)
class EngineParams:
    pre: PreprocessParams = field(default_factory=PreprocessParams)
    skel: SkeletonParams = field(default_factory=SkeletonParams)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "EngineParams":
        return EngineParams(PreprocessParams(**d["pre"]), SkeletonParams(**d["skel"]))


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
