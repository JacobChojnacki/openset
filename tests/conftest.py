import numpy as np
import pytest

from openset.data import Dataset


@pytest.fixture
def cloud() -> np.ndarray:
    """200 usual points: a correlated Gaussian cloud in four dimensions."""
    rng = np.random.default_rng(0)
    return rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))


@pytest.fixture
def toy(cloud: np.ndarray) -> Dataset:
    """The cloud plus ten far-away points."""
    far = cloud[:10] + 25
    return Dataset("toy", np.vstack([cloud, far]), np.repeat([False, True], [200, 10]))
