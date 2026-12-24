"""Runs an experiment: the same splits for every detector, with labels used only for grading."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from inspect import signature
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from openset.data import Dataset, load
from openset.data.datasets import DEFAULT_ROOT
from openset.detectors import Detector, create, method
from openset.experiments.config import DetectorSpec, Experiment
from openset.experiments.metrics import auroc, difference, placements
from openset.experiments.splits import Split, split, training_rows
from openset.types import Placements, Scaling, Splitting, Training

type OnProgress = Callable[[int, int], None]
"""Called with the number of finished fits and the number of all fits."""


@dataclass(frozen=True, slots=True)
class Condition:
    """One cell of the experiment."""

    dataset: str
    training: Training
    scaling: Scaling
    splitting: Splitting
    hidden: int | None
    detector: DetectorSpec

    def is_peer_of(self, other: Condition) -> bool:
        """True if only the detector differs, so that the two may be ranked against each other."""
        return replace(self, detector=other.detector) == other


@dataclass(frozen=True, slots=True)
class Task:
    condition: Condition
    split: Split
    seed: int


@dataclass(frozen=True, slots=True)
class FoldResult:
    placed: Placements
    average_precision: float
    fit_seconds: float
    warned: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    """One line of a result table."""

    dataset: str
    training: Training
    scaling: Scaling
    splitting: Splitting
    detector: str
    label: str
    auroc: float
    auroc_low: float
    auroc_high: float
    tied_with_best: bool
    average_precision: float
    n_usual: int
    n_unusual: int
    fit_seconds: float
    fits_with_warning: float
    hidden: int | None = None
    contrast: str | None = None
    gap: float | None = None
    gap_low: float | None = None
    gap_high: float | None = None


class Results(NamedTuple):
    table: pd.DataFrame
    """One graded row per condition."""
    points: pd.DataFrame
    """The placement of every unusual point under every condition."""


def build(spec: DetectorSpec, seed: int) -> Detector:
    """Give randomised detectors a new seed in every repeat."""
    takes_seed = "seed" in signature(method(spec.name).build).parameters
    return create(spec.name, **({"seed": seed} if takes_seed else {}) | spec.params)


def run_task(dataset: Dataset, task: Task) -> tuple[Task, FoldResult]:
    """Fit on one training part, grade on the matching test fold."""
    condition, (train, test) = task.condition, task.split
    X_train = dataset.X[training_rows(dataset, train, condition.training, condition.hidden, task.seed)]
    X_test = dataset.X[test]
    if condition.scaling is Scaling.STANDARD:
        scaler = StandardScaler().fit(X_train)  # learned on training data only
        X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    detector = build(condition.detector, task.seed)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            detector.fit(X_train)
            seconds = time.perf_counter() - start
        scores = detector.score(X_test)
    except Exception as error:
        error.add_note(f"while running {condition.detector.label} on {condition.dataset}: {condition}")
        raise
    y = dataset.y[test]
    result = FoldResult(
        placed=placements(scores, y),
        average_precision=float(average_precision_score(y, scores)),
        fit_seconds=seconds,
        warned=any(issubclass(w.category, UserWarning | RuntimeWarning) for w in caught),
    )
    return task, result


def plan(experiment: Experiment, datasets: Mapping[str, Dataset]) -> list[Task]:
    """Everything that has to be computed. Splits are shared, so detectors are compared fairly."""
    seeds = range(experiment.seed, experiment.seed + experiment.repeats)
    splits = {
        (name, how, seed): split(datasets[name], how, experiment.folds, seed)
        for name, how, seed in product(experiment.datasets, experiment.splitting, seeds)
    }
    conditions = [
        Condition(*cell)
        for cell in product(
            experiment.datasets,
            experiment.training,
            experiment.scaling,
            experiment.splitting,
            experiment.hidden or (None,),
            experiment.detectors,
        )
    ]
    return [
        Task(condition, part, seed)
        for condition in conditions
        for seed in seeds
        for part in splits[condition.dataset, condition.splitting, seed]
    ]


def run(
    experiment: Experiment,
    data_root: Path = DEFAULT_ROOT,
    jobs: int = -1,
    on_progress: OnProgress | None = None,
) -> Results:
    """Fit every detector on every split and grade it."""
    datasets = {name: load(name, data_root) for name in experiment.datasets}
    tasks = plan(experiment, datasets)

    # joblib shares the data matrices between processes and gives each process its own cores.
    finished = Parallel(n_jobs=jobs, batch_size=1, return_as="generator_unordered")(
        delayed(run_task)(datasets[task.condition.dataset], task) for task in tasks
    )
    grouped: dict[Condition, list[FoldResult]] = {task.condition: [] for task in tasks}
    placed = {c: Placements(np.zeros(len(datasets[c.dataset].y))) for c in grouped}
    for done, (task, result) in enumerate(finished, start=1):
        grouped[task.condition].append(result)
        placed[task.condition][task.split.test] += result.placed / experiment.repeats
        if on_progress is not None:
            on_progress(done, len(tasks))

    rows = [_grade(experiment, datasets[c.dataset], c, folds, placed) for c, folds in grouped.items()]
    table = pd.DataFrame([asdict(row) for row in rows]).dropna(axis="columns", how="all")
    points = [_points(c, datasets[c.dataset], p) for c, p in placed.items()]
    return Results(table, pd.concat(points, ignore_index=True).dropna(axis="columns", how="all"))


def _points(condition: Condition, dataset: Dataset, placed: Placements) -> pd.DataFrame:
    rows = np.flatnonzero(dataset.y)
    cell = asdict(condition) | {"detector": condition.detector.label}
    return pd.DataFrame(cell | {"point": rows, "placement": placed[rows]})


def _grade(
    experiment: Experiment,
    dataset: Dataset,
    condition: Condition,
    folds: Sequence[FoldResult],
    placed: Mapping[Condition, Placements],
) -> Row:
    y = dataset.y
    grade = auroc(placed[condition], y)
    best = max((c for c in placed if c.is_peer_of(condition)), key=lambda c: auroc(placed[c], y).value)
    row = Row(
        dataset=condition.dataset,
        training=condition.training,
        scaling=condition.scaling,
        splitting=condition.splitting,
        detector=condition.detector.name,
        label=condition.detector.label,
        auroc=grade.value,
        auroc_low=grade.low,
        auroc_high=grade.high,
        tied_with_best=difference(placed[best], placed[condition], y).low <= 0,
        average_precision=float(np.mean([fold.average_precision for fold in folds])),
        n_usual=int((~y).sum()),
        n_unusual=int(y.sum()),
        fit_seconds=float(np.median([fold.fit_seconds for fold in folds])),
        fits_with_warning=float(np.mean([fold.warned for fold in folds])),
        hidden=condition.hidden,
    )
    if experiment.contrast is None:
        return row
    first, second = getattr(experiment, experiment.contrast)
    a, b = (replace(condition, **{experiment.contrast: value}) for value in (first, second))
    gap = difference(placed[a], placed[b], y)
    return replace(row, contrast=f"{first} - {second}", gap=gap.value, gap_low=gap.low, gap_high=gap.high)
