"""The interface that every method shares."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from pydantic import ConfigDict

from openset.types import Mask, Matrix, Scores, Vector

STRICT = ConfigDict(extra="forbid", validate_default=True)
"""Settings of a detector are checked when it is built: no unknown names, no impossible values."""


class NotReadyError(RuntimeError):
    """A detector was asked for something before the step that makes it possible."""


def as_matrix(X: ArrayLike) -> Matrix:
    """Return ``X`` as a finite two-dimensional float array."""
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError(f"expected a non-empty (samples, features) array, got shape {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("the data contain missing or infinite values")
    return matrix


class Detector(ABC):
    """Learns what usual data look like, then scores how unusual new points are.

    This is a template method: the public methods check the input once, and a subclass fills in
    only ``_fit`` and ``_score``. Labels never enter, so no method can peek at them.
    """

    n_features_: int | None = None
    threshold_: float | None = None

    @property
    def min_samples(self) -> int:
        """Fewest training points that this method can work with."""
        return 2

    def fit(self, X: ArrayLike) -> Self:
        matrix = as_matrix(X)
        if len(matrix) < self.min_samples:
            raise ValueError(f"{type(self).__name__} needs at least {self.min_samples} training points")
        self.n_features_ = self.threshold_ = None  # a failed fit must not leave an old model usable
        self._fit(matrix)
        self.n_features_ = matrix.shape[1]
        return self

    def score(self, X: ArrayLike) -> Scores:
        """Return one number per row. Higher always means more unusual."""
        if self.n_features_ is None:
            raise NotReadyError(f"{type(self).__name__} must be fitted before it can score")
        matrix = as_matrix(X)
        if matrix.shape[1] != self.n_features_:
            raise ValueError(f"fitted on {self.n_features_} features, got {matrix.shape[1]}")
        scores = np.asarray(self._score(matrix), dtype=np.float64)
        if scores.shape != (len(matrix),) or not np.isfinite(scores).all():
            raise ArithmeticError(f"{type(self).__name__} did not return one finite score per point")
        return Scores(scores)

    def calibrate(self, X: ArrayLike, false_alarm_rate: float = 0.05) -> Self:
        """Choose the alarm threshold from usual points that were *not* used in ``fit``.

        About ``false_alarm_rate`` of usual points will then raise an alarm. Scores of the
        training points themselves are too optimistic for this, above all in many dimensions.
        """
        if not 0 < false_alarm_rate < 1:
            raise ValueError("false_alarm_rate must lie between 0 and 1")
        self.threshold_ = float(np.quantile(self.score(X), 1 - false_alarm_rate, method="higher"))
        return self

    def predict(self, X: ArrayLike) -> Mask:
        """Return True for every row that looks unusual."""
        if self.threshold_ is None:
            raise NotReadyError("call calibrate() on held-out usual data before predict()")
        return np.asarray(self.score(X) > self.threshold_, dtype=np.bool_)

    @abstractmethod
    def _fit(self, X: Matrix) -> None: ...

    @abstractmethod
    def _score(self, X: Matrix) -> Vector: ...
