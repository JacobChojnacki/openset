"""Where each dataset comes from, and how it is loaded.

The three datasets were prepared by ODDS (https://odds.cs.stonybrook.edu/), which states no licence,
so they are not stored in this repository. The README credits the original sources. Each file is
fetched from a public mirror at a fixed commit, and its checksum guarantees that everyone runs on the
same numbers.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

from openset.types import Mask, Matrix

DEFAULT_ROOT = Path("data")
MAX_BYTES = 50_000_000
TIMEOUT_SECONDS = 60

_ADBENCH = (
    "https://raw.githubusercontent.com/Minqi824/ADBench/"
    "3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/"
)
_PYOD = (
    "https://raw.githubusercontent.com/yzhao062/pyod/a94681fac14f24991410edb2b6fc21cf68339e27/notebooks/data/"
)


class IntegrityError(RuntimeError):
    """A dataset file is not the one that the results were computed on."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    title: str
    usual: str
    unusual: str
    url: str
    sha256: str
    page: str

    def __post_init__(self) -> None:
        if not self.url.startswith("https://"):
            raise ValueError(f"datasets are only fetched over https, got {self.url}")

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


@dataclass(frozen=True, slots=True)
class Dataset:
    """Features ``X`` and labels ``y``, where True marks an unusual point. Labels are for grading only."""

    name: str
    X: Matrix
    y: Mask

    def __post_init__(self) -> None:
        if self.X.ndim != 2 or self.y.shape != (len(self.X),):
            raise ValueError(f"{self.name}: shapes {self.X.shape} and {self.y.shape} do not fit together")
        if self.y.all() or not self.y.any():
            raise ValueError(f"{self.name}: needs both usual and unusual points")


DATASETS: dict[str, Source] = {
    "wine": Source(
        title="Wine",
        usual="chemical analyses of two grape varieties",
        unusual="ten wines of a third variety",
        url=_ADBENCH + "45_wine.npz",
        sha256="d5ad8965d92cc57122fe1e6572bb301adbaf795b3e166d187ae00a704d8f6e20",
        page="https://odds.cs.stonybrook.edu/wine-dataset/",
    ),
    "arrhythmia": Source(
        title="Arrhythmia",
        usual="measurements from heart recordings in the common classes",
        unusual="the eight rarest classes",
        url=_PYOD + "arrhythmia.mat",
        sha256="e4d47e499591ae31e5d7f0cd983367092353eac240f48e14c9b36457edb3460d",
        page="https://odds.cs.stonybrook.edu/arrhythmia-dataset/",
    ),
    "speech": Source(
        title="Speech",
        usual="speech segments with an American accent, as 400 numbers each",
        unusual="seven other accents",
        url=_ADBENCH + "36_speech.npz",
        sha256="aa647e9e3af9b021fc991bdf091e02ec8724fa8e9d3e8edf5394a8e6fe840190",
        page="https://odds.cs.stonybrook.edu/speech-dataset/",
    ),
}


def source(name: str) -> Source:
    try:
        return DATASETS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}") from None


def _verify(content: bytes, expected: str, name: str) -> None:
    if hashlib.sha256(content).hexdigest() != expected:
        raise IntegrityError(f"{name} does not match its checksum; delete it and download it again")


def _write_atomically(path: Path, content: bytes) -> None:
    """Never leave half a file behind, even if the program is stopped while writing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(content)
    os.replace(file.name, path)


def download(name: str, root: Path = DEFAULT_ROOT) -> Path:
    """Fetch one dataset unless a verified copy is already there, and return its path."""
    origin = source(name)
    path = Path(root) / origin.filename
    if path.exists():
        _verify(path.read_bytes(), origin.sha256, path.name)
        return path
    with urllib.request.urlopen(origin.url, timeout=TIMEOUT_SECONDS) as response:
        content: bytes = response.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise IntegrityError(f"{origin.filename} is larger than {MAX_BYTES} bytes")
    _verify(content, origin.sha256, origin.filename)
    _write_atomically(path, content)
    return path


def _read(path: Path) -> Mapping[str, Any]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:  # pickled files could run code
            return dict(archive)
    contents: dict[str, Any] = scipy.io.loadmat(path)
    return contents


def load(name: str, root: Path = DEFAULT_ROOT) -> Dataset:
    """Load a dataset, downloading it first if needed."""
    raw = _read(download(name, root))
    return Dataset(
        name=name,
        X=np.asarray(raw["X"], dtype=np.float64),
        y=np.asarray(raw["y"]).ravel().astype(np.bool_),
    )
