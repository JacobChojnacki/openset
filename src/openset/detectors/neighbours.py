"""Methods that ask: how far away are the closest known points?"""

from typing import Annotated

from pydantic import Field, PositiveInt
from pydantic.dataclasses import dataclass
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from openset.detectors.adapter import SklearnDetector
from openset.detectors.base import STRICT, Detector
from openset.detectors.registry import About, register
from openset.types import Family, Matrix, Vector


@register(
    "lof",
    About(
        title="Local Outlier Factor",
        family=Family.NEIGHBOURS,
        idea="Is the point in a sparser spot than its neighbours are?",
        paper="Breunig et al., 2000",
        url="https://www.dbs.ifi.lmu.de/Publikationen/Papers/LOF.pdf",
        since=2024,
    ),
)
@dataclass(config=STRICT)
class LOF(SklearnDetector):
    k: PositiveInt = 20
    p: Annotated[float, Field(ge=1)] = 2

    @property
    def min_samples(self) -> int:
        return self.k + 1

    def _build(self) -> LocalOutlierFactor:
        return LocalOutlierFactor(n_neighbors=self.k, p=self.p, novelty=True)


@register(
    "knn",
    About(
        title="k-th neighbour distance",
        family=Family.NEIGHBOURS,
        idea="How far is the k-th closest known point?",
        paper="Ramaswamy et al., 2000; Sun et al., 2022",
        url="https://proceedings.mlr.press/v162/sun22d.html",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class KNN(Detector):
    """Starts from the same number of neighbours as LOF, so that the two are compared like with like."""

    k: PositiveInt = 20
    p: Annotated[float, Field(ge=1)] = 2

    @property
    def min_samples(self) -> int:
        return self.k

    def _fit(self, X: Matrix) -> None:
        self.index_ = NearestNeighbors(n_neighbors=self.k, p=self.p).fit(X)

    def _score(self, X: Matrix) -> Vector:
        distances: Matrix = self.index_.kneighbors(X)[0]
        return distances[:, -1]
