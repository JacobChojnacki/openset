"""Methods that describe usual data by its mean and covariance."""

import numpy as np
from pydantic import NonNegativeInt
from pydantic.dataclasses import dataclass
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.decomposition import PCA

from openset.detectors.base import STRICT, Detector
from openset.detectors.registry import About, register
from openset.types import Family, Matrix, Share, Vector


@register(
    "mcd",
    About(
        title="Mahalanobis, robust (MCD)",
        family=Family.COVARIANCE,
        idea="How far from the centre, in units of the spread of the most compact half of the data?",
        paper="Rousseeuw and Van Driessen, 1999",
        url="https://doi.org/10.1080/00401706.1999.10485670",
        since=2024,
    ),
)
@dataclass(config=STRICT)
class RobustMahalanobis(Detector):
    """Minimum covariance determinant. It is only well defined for more than 2 samples per feature."""

    seed: NonNegativeInt = 0

    def _fit(self, X: Matrix) -> None:
        self.covariance_ = MinCovDet(random_state=self.seed).fit(X)

    def _score(self, X: Matrix) -> Vector:
        return np.asarray(self.covariance_.mahalanobis(X))


@register(
    "ledoit-wolf",
    About(
        title="Mahalanobis, shrinkage",
        family=Family.COVARIANCE,
        idea="How far from the centre, with a spread that stays stable when features outnumber samples?",
        paper="Ledoit and Wolf, 2004",
        url="https://doi.org/10.1016/S0047-259X%2803%2900096-4",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class ShrinkageMahalanobis(Detector):
    def _fit(self, X: Matrix) -> None:
        self.covariance_ = LedoitWolf().fit(X)

    def _score(self, X: Matrix) -> Vector:
        return np.asarray(self.covariance_.mahalanobis(X))


@register(
    "pca",
    About(
        title="PCA residual",
        family=Family.COVARIANCE,
        idea="How much of the point is lost when it is redrawn from the main directions of the data?",
        paper="Jackson and Mudholkar, 1979",
        url="https://doi.org/10.1080/00401706.1979.10489779",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class PCAResidual(Detector):
    """Keeps enough components for ``variance`` of the training variance and scores what is left.

    At least one direction is always left out: with all of them kept, the residual would be pure
    rounding error.
    """

    variance: Share = 0.9

    def _fit(self, X: Matrix) -> None:
        pca = PCA(svd_solver="full").fit(X)
        needed = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), self.variance)) + 1
        self.mean_: Vector = pca.mean_
        self.main_directions_: Matrix = pca.components_[: min(needed, X.shape[1] - 1)]

    def _score(self, X: Matrix) -> Vector:
        centred = X - self.mean_
        rebuilt = centred @ self.main_directions_.T @ self.main_directions_
        return np.asarray(np.square(centred - rebuilt).sum(axis=1))
