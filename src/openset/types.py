"""The vocabulary of the package. A type checker keeps these apart where Python itself would not."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, NewType

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

type Matrix = NDArray[np.float64]
"""Points as rows, features as columns."""

type Vector = NDArray[np.float64]
"""One number per point, before it has a more specific meaning."""

type Mask = NDArray[np.bool_]
"""One truth value per point. In labels, True marks an unusual point."""

type Rows = NDArray[np.intp]
"""Row numbers that select points from a matrix."""

Scores = NewType("Scores", np.ndarray[tuple[int], np.dtype[np.float64]])
"""How unusual each point looks. Units differ between methods; higher is always more unusual."""

Placements = NewType("Placements", np.ndarray[tuple[int], np.dtype[np.float64]])
"""How well each point was ranked against the other kind, from 0 to 1. See ``experiments.metrics``."""

type Share = Annotated[float, Field(gt=0, lt=1)]
"""A proportion that is neither nothing nor everything."""


class Family(StrEnum):
    """What a method looks at when it judges a point."""

    NEIGHBOURS = "Neighbours"
    COVARIANCE = "Covariance"
    DEPTH = "Depth"
    PER_FEATURE = "Per feature"
    BOUNDARY = "Boundary"


class Training(StrEnum):
    """What the detector is allowed to learn from."""

    CLEAN = "clean"
    """Usual points only: somebody checked the training data."""
    MIXED = "mixed"
    """Everything that was collected, with the unusual points hidden inside."""


class Scaling(StrEnum):
    """What happens to the units of the features."""

    STANDARD = "standard"
    """Mean 0 and spread 1 for every feature, learned on the training data."""
    NONE = "none"
    """Raw units, so features with large numbers dominate distances."""


class Splitting(StrEnum):
    """How points are dealt into folds."""

    RANDOM = "random"
    PAIRED = "paired"
    """Two points that are each other's closest neighbour always share a fold."""


class Factor(StrEnum):
    """The parts of an experiment that can be varied against each other."""

    TRAINING = "training"
    SCALING = "scaling"
    SPLITTING = "splitting"
