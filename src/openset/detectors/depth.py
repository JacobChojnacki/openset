"""Methods that look at the data from many random directions and ask how central a point is."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np
from pydantic import NonNegativeInt, PositiveInt
from pydantic.dataclasses import dataclass
from sklearn.covariance import LedoitWolf

from openset.detectors.base import STRICT, Detector
from openset.detectors.registry import About, register
from openset.types import Family, Matrix, Vector


@dataclass(config=STRICT)
class ProjectionDetector(Detector):
    """Template for all depths here: project on random unit vectors, compare in one dimension."""

    n_projections: PositiveInt = 1000
    seed: NonNegativeInt = 0

    def _fit(self, X: Matrix) -> None:
        directions = np.random.default_rng(self.seed).normal(size=(X.shape[1], self.n_projections))
        self.directions_ = directions / np.linalg.norm(directions, axis=0)
        self._fit_projections(X @ self.directions_)

    def _score(self, X: Matrix) -> Vector:
        return self._score_projections(X @ self.directions_)

    @abstractmethod
    def _fit_projections(self, P: Matrix) -> None: ...

    @abstractmethod
    def _score_projections(self, P: Matrix) -> Vector: ...


class RankDepth(ProjectionDetector):
    """Depths built from ranks: how many training points lie on each side along a direction?"""

    def _fit_projections(self, P: Matrix) -> None:
        self.sorted_ = np.sort(P, axis=0)

    def _smaller_side(self, P: Matrix) -> Matrix:
        """Share of training points on the emptier side of each point, per direction."""
        n = len(self.sorted_)
        below = np.column_stack(
            [np.searchsorted(self.sorted_[:, j], P[:, j], side="right") for j in range(P.shape[1])]
        )
        return np.minimum(below, n - below) / n


@register(
    "irw",
    About(
        title="Integrated rank depth (IRW)",
        family=Family.DEPTH,
        idea="Averaged over directions, how much data lies beyond the point?",
        paper="Ramsay et al., 2019; Colombo et al., 2022",
        url="https://arxiv.org/abs/2211.13527",
        since=2024,
    ),
)
@dataclass(config=STRICT)
class IRW(RankDepth):
    def _score_projections(self, P: Matrix) -> Vector:
        return -self._smaller_side(P).mean(axis=1)


@register(
    "ai-irw",
    About(
        title="Affine-invariant IRW",
        family=Family.DEPTH,
        idea="IRW after removing the scale and correlation of the features.",
        paper="Clémençon et al., 2023",
        url="https://doi.org/10.1214/23-EJS2189",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class AffineInvariantIRW(IRW):
    """Whitens the data with a shrinkage precision matrix, which exists even with few samples.

    Shrinkage pulls the covariance towards equal feature scales, so on raw data it would bring back
    the dependence on units that this depth is meant to remove. Hence each feature is first divided
    by its own spread.
    """

    def _fit(self, X: Matrix) -> None:
        spread = X.std(axis=0)
        scale = 1 / np.where(spread > 0, spread, 1)
        precision = LedoitWolf().fit(X * scale).precision_
        self.whitening_ = scale[:, None] * np.linalg.cholesky(precision)
        super()._fit(X @ self.whitening_)

    def _score(self, X: Matrix) -> Vector:
        return super()._score(X @ self.whitening_)


@register(
    "halfspace",
    About(
        title="Random Tukey depth",
        family=Family.DEPTH,
        idea="In the worst direction, how much data lies beyond the point?",
        paper="Cuesta-Albertos and Nieto-Reyes, 2008",
        url="https://arxiv.org/abs/0707.0167",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class RandomTukey(RankDepth):
    """Every point outside the training cloud gets depth 0, so ties are common in many dimensions."""

    def _score_projections(self, P: Matrix) -> Vector:
        return -self._smaller_side(P).min(axis=1)


@register(
    "projection",
    About(
        title="Projection outlyingness",
        family=Family.DEPTH,
        idea="In the worst direction, how many robust deviations from the median?",
        paper="Zuo and Serfling, 2000",
        url="https://doi.org/10.1214/aos/1016218226",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class ProjectionOutlyingness(ProjectionDetector):
    def _fit_projections(self, P: Matrix) -> None:
        self.median_ = np.median(P, axis=0)
        spread = np.median(np.abs(P - self.median_), axis=0)
        self.spread_ = np.where(spread > 0, spread, np.inf)

    def _score_projections(self, P: Matrix) -> Vector:
        return (np.abs(P - self.median_) / self.spread_).max(axis=1)
