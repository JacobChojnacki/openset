"""Methods that look at one feature at a time."""

import numpy as np
from pydantic.dataclasses import dataclass

from openset.detectors.base import STRICT, Detector
from openset.detectors.registry import About, register
from openset.types import Family, Matrix, Vector


@register(
    "ecod",
    About(
        title="ECOD",
        family=Family.PER_FEATURE,
        idea="Summed over features, how far out in the tail is each value?",
        paper="Li et al., 2022",
        url="https://arxiv.org/abs/2201.00382",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class ECOD(Detector):
    """Empirical cumulative distributions, no parameters.

    The paper scores the points it was fitted on. To score new points, a value beyond all training
    values gets probability 1 / (n + 1) instead of 0, so its logarithm stays finite.
    As in Algorithm 1 of the paper, the largest of three sums is the score. The PyOD library takes the
    maximum per feature before summing, so its numbers differ.
    """

    def _fit(self, X: Matrix) -> None:
        self.sorted_ = np.sort(X, axis=0)
        # The sign of the third central moment is the sign of the skewness.
        self.left_skewed_ = np.power(X - X.mean(axis=0), 3).mean(axis=0) < 0

    def _score(self, X: Matrix) -> Vector:
        n = len(self.sorted_)
        columns = range(X.shape[1])
        up_to = np.column_stack([np.searchsorted(self.sorted_[:, j], X[:, j], side="right") for j in columns])
        before = np.column_stack([np.searchsorted(self.sorted_[:, j], X[:, j], side="left") for j in columns])
        left = -np.log((up_to + 1) / (n + 1))
        right = -np.log((n - before + 1) / (n + 1))
        by_skew = np.where(self.left_skewed_, left, right)
        return np.max([left.sum(axis=1), right.sum(axis=1), by_skew.sum(axis=1)], axis=0)
