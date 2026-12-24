"""Grades scores without choosing a threshold, and says how sure the grade is.

Everything here rests on *placements* (DeLong et al., 1988). The placement of an unusual point is
the share of usual points that score lower than it does; the placement of a usual point is the share
of unusual points that score higher. The mean placement is the AUROC, and the spread of placements
gives its standard error. That spread is what makes ten wines weaker evidence than sixty-one voices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openset.types import Mask, Placements, Scores, Vector

Z95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class Estimate:
    """A value with its 95 % interval."""

    value: float
    low: float
    high: float


def placements(scores: Scores, y: Mask) -> Placements:
    """Placement of every point within one test fold. Ties count half."""
    usual, unusual = np.sort(scores[~y]), np.sort(scores[y])
    if not len(usual) or not len(unusual):
        raise ValueError("a test fold needs both usual and unusual points")
    result = np.empty(len(scores), dtype=np.float64)
    lower = np.searchsorted(usual, scores[y], side="left")
    lower_or_equal = np.searchsorted(usual, scores[y], side="right")
    result[y] = (lower + lower_or_equal) / (2 * len(usual))
    lower = np.searchsorted(unusual, scores[~y], side="left")
    lower_or_equal = np.searchsorted(unusual, scores[~y], side="right")
    result[~y] = 1 - (lower + lower_or_equal) / (2 * len(unusual))
    return Placements(result)


def _standard_error(values: Vector, y: Mask) -> float:
    return float(np.sqrt(values[y].var(ddof=1) / y.sum() + values[~y].var(ddof=1) / (~y).sum()))


def auroc(placed: Placements, y: Mask) -> Estimate:
    """AUROC with a 95 % interval over the points, from placements averaged over repeats."""
    value, error = float(placed[y].mean()), _standard_error(placed, y)
    return Estimate(value, max(0.0, value - Z95 * error), min(1.0, value + Z95 * error))


def difference(a: Placements, b: Placements, y: Mask) -> Estimate:
    """AUROC of ``a`` minus AUROC of ``b`` on the same points, with a paired 95 % interval."""
    gap = a - b
    value, error = float(gap[y].mean()), _standard_error(gap, y)
    return Estimate(value, value - Z95 * error, value + Z95 * error)
