"""Finds a method by name, so that experiments are written in config files and not in code."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from openset.detectors.base import Detector
from openset.types import Family


@dataclass(frozen=True, slots=True, kw_only=True)
class About:
    """What the reports say about a method."""

    title: str
    family: Family
    idea: str
    paper: str
    url: str
    since: int


@dataclass(frozen=True, slots=True)
class Method:
    name: str
    about: About
    build: type[Detector]


_METHODS: dict[str, Method] = {}


def register[C: type](name: str, about: About) -> Callable[[C], C]:
    """Class decorator that adds a detector to the registry."""

    def add(cls: C) -> C:
        if not issubclass(cls, Detector):
            raise TypeError(f"{cls.__name__} is not a Detector")
        if name in _METHODS:
            raise ValueError(f"a detector named {name!r} is already registered")
        _METHODS[name] = Method(name, about, cls)
        return cls

    return add


def available() -> list[str]:
    """Names of all methods, in the order in which they are reported."""
    return list(_METHODS)


def method(name: str) -> Method:
    try:
        return _METHODS[name]
    except KeyError:
        raise ValueError(f"unknown detector {name!r}; choose from {', '.join(_METHODS)}") from None


def about(name: str) -> About:
    return method(name).about


def create(name: str, **params: object) -> Detector:
    """Build a detector by name, for example ``create("knn", k=10)``."""
    return method(name).build(**params)
