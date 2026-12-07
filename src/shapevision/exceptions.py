"""Exceptions métier de ShapeVision."""


class ShapeVisionError(Exception):
    """Erreur de base."""


class InvalidImageError(ShapeVisionError):
    """Fichier illisible ou non image."""


class InvalidShapeError(ShapeVisionError):
    """Image lisible mais sans silhouette exploitable (vide, uniforme...)."""


class IndexError_(ShapeVisionError):
    """Index absent, corrompu ou incohérent."""
