"""Methods that draw a border around usual data."""

from typing import Annotated

from pydantic import Field, NonNegativeInt, PositiveInt
from pydantic.dataclasses import dataclass
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from openset.detectors.adapter import SklearnDetector
from openset.detectors.base import STRICT
from openset.detectors.registry import About, register
from openset.types import Family


@register(
    "iforest",
    About(
        title="Isolation Forest",
        family=Family.BOUNDARY,
        idea="How few random cuts does it take to separate the point from the rest?",
        paper="Liu et al., 2008",
        url="https://doi.org/10.1109/ICDM.2008.17",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class IsolationTrees(SklearnDetector):
    n_trees: PositiveInt = 200
    seed: NonNegativeInt = 0

    def _build(self) -> IsolationForest:
        return IsolationForest(n_estimators=self.n_trees, random_state=self.seed)


@register(
    "ocsvm",
    About(
        title="One-class SVM",
        family=Family.BOUNDARY,
        idea="On which side of a smooth border around the known data does the point fall?",
        paper="Schölkopf et al., 2001",
        url="https://doi.org/10.1162/089976601750264965",
        since=2026,
    ),
)
@dataclass(config=STRICT)
class KernelBoundary(SklearnDetector):
    nu: Annotated[float, Field(gt=0, le=1)] = 0.5

    def _build(self) -> OneClassSVM:
        return OneClassSVM(kernel="rbf", gamma="scale", nu=self.nu)
