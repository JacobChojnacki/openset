import numpy as np
import pytest
from pydantic import ValidationError

from openset import available, create
from openset.detectors import About, Detector, NotReadyError, register
from openset.types import Family


@pytest.mark.parametrize("name", available())
class TestEveryDetector:
    def test_far_points_score_higher_than_usual_ones(self, name, toy):
        usual, unusual = toy.X[~toy.y], toy.X[toy.y]
        detector = create(name).fit(usual[:150])
        assert detector.score(unusual).min() > np.median(detector.score(usual[150:]))

    def test_same_input_gives_same_scores(self, name, cloud):
        first, second = (create(name).fit(cloud[:150]).score(cloud[150:]) for _ in range(2))
        np.testing.assert_array_equal(first, second)

    def test_a_score_does_not_depend_on_the_other_points_scored_with_it(self, name, cloud):
        detector = create(name).fit(cloud[:150])
        together = detector.score(cloud[150:])
        alone = np.concatenate([detector.score(row[None]) for row in cloud[150:]])
        np.testing.assert_allclose(together, alone, rtol=1e-9)

    def test_constant_feature_is_harmless(self, name, cloud):
        X = np.column_stack([cloud, np.zeros(len(cloud))])
        assert np.isfinite(create(name).fit(X[:150]).score(X[150:])).all()

    def test_calibration_sets_the_false_alarm_rate(self, name):
        X = np.random.default_rng(1).normal(size=(3000, 3))
        detector = create(name).fit(X[:1000]).calibrate(X[1000:2000], false_alarm_rate=0.1)
        assert detector.predict(X[2000:]).mean() == pytest.approx(0.1, abs=0.04)


def test_misuse_is_reported(cloud):
    detector = create("knn")
    with pytest.raises(NotReadyError, match="fitted"):
        detector.score(cloud)
    detector.fit(cloud)
    with pytest.raises(NotReadyError, match="calibrate"):
        detector.predict(cloud)
    with pytest.raises(ValueError, match="features"):
        detector.score(cloud[:, :2])
    with pytest.raises(ValueError, match="missing"):
        detector.fit(np.full((5, 2), np.nan))


def test_refitting_forgets_the_old_threshold(cloud):
    detector = create("knn").fit(cloud).calibrate(cloud)
    assert detector.fit(cloud).threshold_ is None


ABOUT = About(title="", family=Family.DEPTH, idea="", paper="", url="", since=2026)


def test_registry_rejects_unknown_and_duplicate_names():
    with pytest.raises(ValueError, match="unknown detector"):
        create("nope")
    with pytest.raises(ValueError, match="already registered"):
        register("lof", ABOUT)(type(create("lof")))
    with pytest.raises(TypeError, match="not a Detector"):
        register("text", ABOUT)(str)


def test_irw_matches_its_definition(cloud):
    """Compare with the formula written out point by point, as in the 2024 version."""
    detector = create("irw", n_projections=50).fit(cloud[:150])
    projected = cloud[:150] @ detector.directions_
    for x, score in zip(cloud[150:], detector.score(cloud[150:]), strict=True):
        gaps = projected - x @ detector.directions_
        depth = np.minimum((gaps <= 0).mean(axis=0), (gaps > 0).mean(axis=0)).mean()
        assert score == pytest.approx(-depth)


def test_affine_invariant_irw_ignores_units(cloud):
    """Going from metres to millimetres in one feature must not change AI-IRW, but it changes IRW."""

    def change(name):
        a, b = (create(name).fit(X[:150]).score(X[150:]) for X in (cloud, cloud * [1000, 1, 1, 1]))
        return np.abs(a - b).max()

    assert change("ai-irw") < 1e-9
    assert change("irw") > 0.01


def test_ecod_on_a_small_example():
    detector = create("ecod").fit(np.array([[0.0], [1.0], [2.0]]))
    # Beyond every training value: tail probability 1 / (3 + 1).
    np.testing.assert_allclose(detector.score(np.array([[9.0], [-9.0]])), np.log(4))


def test_knn_distance_on_a_line():
    detector = create("knn", k=2).fit(np.array([[0.0], [1.0], [5.0]]))
    np.testing.assert_allclose(detector.score(np.array([[0.0]])), [1.0])


@pytest.mark.parametrize(
    ("name", "params"),
    [("knn", {"k": 0}), ("knn", {"neighbours": 3}), ("pca", {"variance": 1.5}), ("ocsvm", {"nu": 0})],
)
def test_impossible_settings_are_refused(name, params):
    with pytest.raises(ValidationError):
        create(name, **params)


def test_too_few_training_points_are_refused(cloud):
    with pytest.raises(ValueError, match="at least 21"):
        create("lof", k=20).fit(cloud[:20])


def test_a_failed_fit_leaves_no_usable_model(cloud):
    detector = create("lof").fit(cloud)
    detector._fit = lambda X: 1 / 0
    with pytest.raises(ZeroDivisionError):
        detector.fit(cloud)
    with pytest.raises(NotReadyError):
        detector.score(cloud)


def test_broken_scores_never_reach_the_results(cloud):
    class Broken(Detector):
        def _fit(self, X): ...

        def _score(self, X):
            return np.full(len(X), np.nan)

    with pytest.raises(ArithmeticError, match="finite"):
        Broken().fit(cloud).score(cloud)


def test_pca_residual_always_leaves_a_direction_out():
    """With equally important features, 90 % of the variance would need all of them."""
    X = np.random.default_rng(0).normal(size=(500, 3))
    assert create("pca").fit(X).score(X).mean() > 0.5
