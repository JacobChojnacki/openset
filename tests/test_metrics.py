import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from openset.experiments.metrics import auroc, difference, placements


@pytest.fixture
def graded():
    rng = np.random.default_rng(0)
    y = np.repeat([False, True], [80, 20])
    return np.round(rng.normal(size=100) + y, 1), y  # rounding creates ties


def test_mean_placement_is_the_auroc(graded):
    scores, y = graded
    placed = placements(scores, y)
    assert placed[y].mean() == pytest.approx(roc_auc_score(y, scores))
    assert placed[~y].mean() == pytest.approx(roc_auc_score(y, scores))


def test_more_unusual_points_give_a_narrower_interval():
    rng = np.random.default_rng(0)

    def width(n_unusual):
        y = np.repeat([False, True], [500, n_unusual])
        grade = auroc(placements(rng.normal(size=len(y)) + y, y), y)
        return grade.high - grade.low

    assert width(300) < width(10)


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    y = np.repeat([False, True], [100, 40])
    hits = 0
    for _ in range(500):
        grade = auroc(placements(rng.normal(size=140) + y, y), y)
        hits += grade.low <= 0.7602 <= grade.high  # AUROC of two unit Gaussians one apart
    assert hits / 500 == pytest.approx(0.95, abs=0.03)


def test_a_method_never_differs_from_itself(graded):
    scores, y = graded
    placed = placements(scores, y)
    gap = difference(placed, placed, y)
    assert (gap.value, gap.low, gap.high) == (0, 0, 0)


def test_a_fold_without_unusual_points_is_an_error():
    with pytest.raises(ValueError, match="both"):
        placements(np.arange(3.0), np.zeros(3, dtype=bool))
