"""Invented two-dimensional points, for showing what a method does. They are never graded."""

from __future__ import annotations

import numpy as np

from openset.types import Matrix

OPTIONS_2D: dict[str, dict[str, float]] = {"pca": {"variance": 0.5}}
"""With two features, PCA has to drop one of them."""


def band_and_group(size: int = 220, seed: int = 0) -> Matrix:
    """A bent band and a tight group, a shape that no single ellipse can follow."""
    rng = np.random.default_rng(seed)
    in_band = size * 8 // 11
    angle = rng.uniform(0, np.pi, in_band)
    band = np.column_stack([np.cos(angle), np.sin(angle)]) * 2.2 + rng.normal(scale=0.16, size=(in_band, 2))
    group = rng.normal([0.0, -0.9], 0.18, size=(size - in_band, 2))
    centred: Matrix = (np.vstack([band, group]) - np.array([0.0, 0.77])) / 1.45
    return centred


def cloud_and_intruders(size: int = 170, intruders: int = 8, seed: int = 4) -> tuple[Matrix, Matrix]:
    """A round cloud of usual points, and a few unusual ones that sit close together outside it."""
    rng = np.random.default_rng(seed)
    cloud = rng.normal([-0.55, -0.35], 0.62, size=(size, 2))
    return cloud, rng.normal([1.55, 1.35], 0.13, size=(intruders, 2))
