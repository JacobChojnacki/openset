"""All figures of the README, drawn from result tables."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import wraps
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from openset.data import DATASETS
from openset.detectors import about, available, create
from openset.types import Factor, Matrix, Scaling, Training

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#1f5fbf", "#d9622b"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])

STYLE: dict[Any, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.titlelocation": "left",
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
}


@dataclass(frozen=True, slots=True)
class Look:
    """How one series is drawn: never told apart by colour alone."""

    label: str
    color: str
    marker: str


def styled[**P](draw: Callable[P, Figure]) -> Callable[P, Figure]:
    """Apply the shared style while drawing, without changing global settings."""

    @wraps(draw)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Figure:
        with plt.rc_context(STYLE):
            return draw(*args, **kwargs)

    return wrapper


def save(figure: Figure, path: Path) -> None:
    figure.savefig(path, dpi=200, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def band_and_group(seed: int = 0) -> Matrix:
    """Synthetic 2-D points: a bent band and a tight group, a shape no single ellipse can follow."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, np.pi, 160)
    band = np.column_stack([np.cos(angle) * 2.2, np.sin(angle) * 2.2]) + rng.normal(scale=0.16, size=(160, 2))
    blob = rng.normal([0.0, -0.9], 0.18, size=(60, 2))
    return np.vstack([band, blob])


@styled
def landscapes() -> Figure:
    """What each method considers usual, on synthetic points that can be seen at a glance."""
    X = band_and_group()
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    side = np.linspace(-2.9, 2.9, 140)
    grid = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)

    figure, axes = plt.subplots(3, 4, figsize=(7.2, 5.9), layout="constrained")
    for ax, name in zip(axes.flat, available(), strict=True):
        # With two features, PCA has to drop one of them.
        detector = create(name, **({"variance": 0.5} if name == "pca" else {}))
        scores = detector.fit(X).score(grid)
        # Ranks make the maps comparable: methods use very different units.
        ranks = pd.Series(scores).rank(pct=True).to_numpy().reshape(len(side), -1)
        ax.contourf(side, side, ranks, levels=np.linspace(0, 1, 11), cmap=BLUES)
        ax.plot(*X.T, "o", ms=1.8, color=INK, mew=0)
        ax.set(title=about(name).title, xticks=[], yticks=[], aspect="equal")
        ax.title.set_fontsize(8)
        ax.spines[:].set_visible(False)
    return figure


def _panels(height: float) -> tuple[Figure, list[Axes]]:
    figure, axes = plt.subplots(1, len(DATASETS), figsize=(7.2, height), layout="constrained", sharey=True)
    return figure, list(axes)


def _pairs[K: StrEnum](
    ax: Axes, table: pd.DataFrame, names: list[str], factor: Factor, looks: Mapping[K, Look]
) -> None:
    """Two estimates per method, one above the other, each with its 95 % interval."""
    for shift, (value, look) in zip((-0.17, 0.17), looks.items(), strict=True):
        part = table[table[factor] == value].set_index("detector").loc[names]
        y = np.arange(len(names)) + shift
        ax.hlines(y, part.auroc_low, part.auroc_high, color=look.color, lw=1.2, alpha=0.55)
        ax.plot(part.auroc, y, ls="", ms=5, mec="white", mew=0.6, color=look.color, marker=look.marker)
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0.5)
    ax.set(xlim=(0.12, 1.03), xticks=[0.25, 0.5, 0.75, 1.0], ylim=(len(names) - 0.4, -0.6))
    ax.set_xticklabels(["0.25", "0.5", "0.75", "1"])
    ax.set_yticks(range(len(names)), [about(name).title for name in names])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")


def _dataset_title(table: pd.DataFrame, name: str) -> str:
    first = table[table.dataset == name].iloc[0]
    return f"{DATASETS[name].title}: {first.n_unusual} of {first.n_usual + first.n_unusual}"


def _comparison[K: StrEnum](table: pd.DataFrame, factor: Factor, looks: Mapping[K, Look]) -> Figure:
    names = [name for name in available() if name in set(table.detector)]
    figure, axes = _panels(0.9 + 0.31 * len(names))
    for ax, dataset in zip(axes, DATASETS, strict=True):
        _pairs(ax, table[table.dataset == dataset], names, factor, looks)
        ax.set_title(_dataset_title(table, dataset))
    axes[1].set_xlabel("AUROC with 95 % interval (0.5 = guessing, 1 = perfect)")
    handles = [
        Line2D([], [], ls="", ms=5, label=look.label, color=look.color, marker=look.marker)
        for look in looks.values()
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=2)
    return figure


@styled
def benchmark(table: pd.DataFrame) -> Figure:
    looks = {
        Training.CLEAN: Look("trained on usual points only", BLUE, "o"),
        Training.MIXED: Look("unusual points hidden in the training data", ORANGE, "D"),
    }
    return _comparison(table, Factor.TRAINING, looks)


@styled
def scaling(table: pd.DataFrame) -> Figure:
    looks = {
        Scaling.STANDARD: Look("every feature on the same scale", BLUE, "o"),
        Scaling.NONE: Look("raw units", ORANGE, "D"),
    }
    return _comparison(table, Factor.SCALING, looks)


@styled
def neighbours(table: pd.DataFrame) -> Figure:
    """AUROC of the two neighbour methods as the number of neighbours grows."""
    table = table.assign(k=table.label.str.extract(r"k=(\d+)", expand=False).astype(int))
    figure, axes = _panels(2.7)
    colors = {Training.CLEAN: BLUE, Training.MIXED: ORANGE}
    shapes: dict[str, dict[str, Any]] = {
        "lof": {"marker": "o", "ls": "-"},
        "knn": {"marker": "s", "ls": "--"},
    }
    for ax, dataset in zip(axes, DATASETS, strict=True):
        for detector, training in product(shapes, colors):
            chosen = (table.dataset == dataset) & (table.detector == detector) & (table.training == training)
            part = table[chosen].sort_values("k")
            ax.plot(part.k, part.auroc, color=colors[training], lw=1.6, ms=4, **shapes[detector])
        ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0.5)
        ks = sorted(table.k.unique())
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set(title=_dataset_title(table, dataset), ylim=(0.1, 1.03))
        ax.grid(axis="y")
    axes[0].set_ylabel("AUROC")
    axes[1].set_xlabel("number of neighbours k")
    words = {Training.CLEAN: "usual points only", Training.MIXED: "unusual points hidden in training"}
    handles = [
        Line2D([], [], color=colors[t], ms=4, lw=1.6, label=f"{about(d).title}, {words[t]}", **shapes[d])
        for d in shapes
        for t in colors
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=2)
    return figure
