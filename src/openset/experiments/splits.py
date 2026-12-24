"""Deals points into folds. The same seed always gives the same folds, for every detector."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from openset.data import Dataset
from openset.types import Matrix, Rows, Splitting, Training


class Split(NamedTuple):
    train: Rows
    test: Rows


def closest_pairs(X: Matrix) -> Rows:
    """Give two points the same number if each is the other's closest neighbour."""
    own = np.arange(len(X))
    scaled = StandardScaler().fit_transform(X)
    closest = NearestNeighbors(n_neighbors=1).fit(scaled).kneighbors(return_distance=False)[:, 0]
    mutual = closest[closest] == own
    return np.where(mutual, np.minimum(own, closest), own)


def split(dataset: Dataset, how: Splitting, folds: int, seed: int) -> list[Split]:
    """Stratified folds, so that every test fold holds some unusual points."""
    if how is Splitting.PAIRED:
        folder = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        parts = folder.split(dataset.X, dataset.y, groups=closest_pairs(dataset.X))
    else:
        folder = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        parts = folder.split(dataset.X, dataset.y)
    return [Split(train, test) for train, test in parts]


def training_rows(
    dataset: Dataset, rows: Rows, training: Training, hidden: int | None = None, seed: int = 0
) -> Rows:
    """Drop the unusual points, unless the experiment is about not knowing which they are.

    ``hidden`` keeps only that many of them, chosen at random. With the same seed, a larger number
    adds points and never swaps them, so that two results differ only in what was added.
    """
    if training is Training.CLEAN:
        return rows[~dataset.y[rows]]
    if hidden is None:
        return rows
    if hidden > (available := int(dataset.y[rows].sum())):
        raise ValueError(f"cannot hide {hidden} unusual points in {dataset.name}: a fold has {available}")
    order = np.random.default_rng(seed).permutation(rows[dataset.y[rows]])
    return rows[~np.isin(rows, order[hidden:])]
