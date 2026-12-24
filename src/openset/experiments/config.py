"""An experiment is a TOML file. This module turns it into checked, immutable Python objects."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

from openset.data import source
from openset.detectors import about, create
from openset.types import Factor, Scaling, Splitting, Training

type NonEmpty[T] = Annotated[tuple[T, ...], Field(min_length=1)]


class DetectorSpec(BaseModel):
    """A method and its settings. ``{ name = "lof", k = 2 }`` in a config file."""

    model_config = ConfigDict(frozen=True, extra="allow")
    name: str

    @model_validator(mode="after")
    def _can_be_built(self) -> Self:
        create(self.name, **self.params)  # a misspelled name or setting fails here, not after an hour
        return self

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @property
    def label(self) -> str:
        settings = ", ".join(f"{key}={value}" for key, value in self.params.items())
        return f"{self.name}({settings})" if settings else self.name

    @property
    def title(self) -> str:
        return about(self.name).title


class Experiment(BaseModel):
    """Every detector meets every dataset and every combination of factors, on the same splits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    datasets: NonEmpty[str]
    detectors: NonEmpty[DetectorSpec]
    training: NonEmpty[Training] = (Training.CLEAN,)
    scaling: NonEmpty[Scaling] = (Scaling.STANDARD,)
    splitting: NonEmpty[Splitting] = (Splitting.RANDOM,)
    hidden: tuple[NonNegativeInt, ...] = ()
    """Numbers of unusual points to hide in the training data. Empty means all there are."""
    folds: Annotated[int, Field(ge=2)] = 5
    repeats: PositiveInt = 5
    seed: NonNegativeInt = 0
    contrast: Factor | None = None
    save_points: bool = False
    """Also write the placement of every unusual point, not only their mean."""

    @field_validator("datasets")
    @classmethod
    def _datasets_are_known(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        for name in names:
            source(name)
        return names

    @model_validator(mode="after")
    def _is_consistent(self) -> Self:
        labels = [spec.label for spec in self.detectors]
        if len(set(labels)) != len(labels):
            raise ValueError("the same detector is listed twice")
        if len(set(self.hidden)) != len(self.hidden):
            raise ValueError("the same number of hidden points is listed twice")
        if self.hidden and self.training != (Training.MIXED,):
            raise ValueError("points can only be hidden in mixed training data")
        if self.contrast is not None and len(getattr(self, self.contrast)) != 2:
            raise ValueError(f"a contrast over {self.contrast} needs exactly two values")
        return self


def load_experiment(path: Path) -> Experiment:
    """Read an experiment; its name is the name of the file."""
    with path.open("rb") as file:
        return Experiment.model_validate(tomllib.load(file) | {"name": path.stem})
