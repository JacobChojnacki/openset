from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from openset.data import Dataset
from openset.experiments import runner
from openset.experiments.config import DetectorSpec, Experiment, load_experiment
from openset.experiments.splits import closest_pairs, split, training_rows
from openset.types import Factor, Scaling, Splitting, Training

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.toml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_shipped_configs_are_valid(path):
    assert load_experiment(path).name == path.stem


@pytest.mark.parametrize(
    "mistake",
    [
        {"datasets": ["whine"]},
        {"detectors": [{"name": "knn", "neighbours": 3}]},
        {"detectors": [{"name": "knn"}, {"name": "knn"}]},
        {"detectors": []},
        {"folds": 1},
        {"training": ["dirty"]},
        {"fold": 5},
        {"contrast": "scaling"},
        {"hidden": [1]},
        {"training": ["mixed"], "hidden": [1, 1]},
    ],
    ids=str,
)
def test_mistakes_in_a_config_fail_before_anything_runs(mistake):
    correct = {"name": "x", "datasets": ["wine"], "detectors": [{"name": "knn"}]}
    Experiment.model_validate(correct)
    with pytest.raises(ValidationError):
        Experiment.model_validate(correct | mistake)


@pytest.mark.parametrize("how", Splitting)
def test_folds_share_no_points_and_always_hold_unusual_ones(toy, how):
    tested = []
    for train, test in split(toy, how, folds=5, seed=0):
        assert not set(train) & set(test)
        assert toy.y[test].any()
        tested.extend(test)
    assert sorted(tested) == list(range(len(toy.y)))


def test_closest_pairs_on_a_line():
    X = np.array([[0.0], [0.1], [5.0], [5.1], [5.5]])
    assert closest_pairs(X).tolist() == [0, 0, 2, 2, 4]


def test_pairs_are_never_separated(toy):
    pairs = closest_pairs(toy.X)
    for train, test in split(toy, Splitting.PAIRED, folds=5, seed=0):
        assert not set(pairs[train]) & set(pairs[test])


def test_clean_training_holds_no_unusual_points(toy):
    train = split(toy, Splitting.RANDOM, folds=5, seed=0)[0].train
    assert not toy.y[training_rows(toy, train, Training.CLEAN)].any()
    assert toy.y[training_rows(toy, train, Training.MIXED)].any()


def test_hidden_points_are_added_and_never_swapped(toy):
    train = split(toy, Splitting.RANDOM, folds=5, seed=0)[0].train
    grown = [set(training_rows(toy, train, Training.MIXED, hidden, seed=3)) for hidden in range(9)]
    assert [int(toy.y[list(rows)].sum()) for rows in grown] == list(range(9))
    assert all(fewer < more for fewer, more in pairwise(grown))
    assert grown[0] == set(training_rows(toy, train, Training.CLEAN))
    assert grown[8] == set(training_rows(toy, train, Training.MIXED))


def test_more_hidden_points_than_there_are_is_an_error(toy):
    train = split(toy, Splitting.RANDOM, folds=5, seed=0)[0].train
    with pytest.raises(ValueError, match="cannot hide 9 unusual points in toy: a fold has 8"):
        training_rows(toy, train, Training.MIXED, hidden=9)


def _task(dataset, spec):
    part = split(dataset, Splitting.RANDOM, folds=5, seed=0)[0]
    condition = runner.Condition("toy", Training.CLEAN, Scaling.STANDARD, Splitting.RANDOM, None, spec)
    return runner.Task(condition, part, seed=0)


def test_labels_of_the_test_fold_cannot_change_what_is_learned(toy, monkeypatch):
    seen = []

    def spy(spec, seed):
        detector = build(spec, seed)
        fit = detector.fit
        detector.fit = lambda X: (seen.append(X.copy()), fit(X))[1]
        return detector

    build = runner.build
    monkeypatch.setattr(runner, "build", spy)
    task = _task(toy, DetectorSpec(name="knn"))
    flipped = toy.y.copy()
    flipped[task.split.test] ^= True
    for y in (toy.y, flipped):
        runner.run_task(Dataset("toy", toy.X, y), task)
    np.testing.assert_array_equal(*seen)


def test_a_failure_names_the_condition(toy):
    with pytest.raises(ValueError, match="at least 501") as caught:
        runner.run_task(toy, _task(toy, DetectorSpec(name="lof", k=500)))
    assert "lof(k=500) on toy" in caught.value.__notes__[0]


def test_only_randomised_detectors_get_a_new_seed():
    assert runner.build(DetectorSpec(name="irw"), seed=7).seed == 7
    assert runner.build(DetectorSpec(name="irw", seed=1), seed=7).seed == 1
    assert not hasattr(runner.build(DetectorSpec(name="knn"), seed=7), "seed")


def test_run_grades_every_condition(toy, monkeypatch):
    monkeypatch.setattr(runner, "load", lambda name, root: toy)
    experiment = Experiment(
        name="x",
        datasets=("wine",),
        detectors=(DetectorSpec(name="knn"), DetectorSpec(name="iforest", n_trees=10)),
        training=tuple(Training),
        repeats=2,
        contrast=Factor.TRAINING,
    )
    progress = []
    table, points = runner.run(experiment, jobs=1, on_progress=lambda *step: progress.append(step))
    assert progress[-1] == (40, 40)
    assert len(table) == 4
    assert table.auroc.between(0.9, 1).all()
    assert table.groupby("training").tied_with_best.any().all()
    clean, mixed = (table[table.training == t].set_index("detector").auroc for t in Training)
    gaps = table[table.training == Training.CLEAN].set_index("detector").gap
    np.testing.assert_allclose(gaps, clean - mixed)
    means = points.groupby(["detector", "training"]).placement.mean()
    np.testing.assert_allclose(means["knn"][Training.CLEAN], clean["knn"])
