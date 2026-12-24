"""Makes scikit-learn estimators speak the same language as the other detectors."""

from abc import abstractmethod

import numpy as np
from sklearn.base import BaseEstimator

from openset.detectors.base import Detector
from openset.types import Matrix, Vector


class SklearnDetector(Detector):
    """Adapter: scikit-learn scores usual points high, this package scores unusual points high."""

    @abstractmethod
    def _build(self) -> BaseEstimator: ...

    def _fit(self, X: Matrix) -> None:
        self.estimator_ = self._build()
        self.estimator_.fit(X)

    def _score(self, X: Matrix) -> Vector:
        return -np.asarray(self.estimator_.score_samples(X))
