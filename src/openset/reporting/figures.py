"""The still figures of the documentation, drawn from result tables."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from itertools import product
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from openset.data import DATASETS
from openset.detectors import about, available, create
from openset.reporting import tables
from openset.reporting.synthetic import OPTIONS_2D, band_and_group
from openset.reporting.terrain import Camera, Terrain
from openset.reporting.theme import INK, MUTED, PANEL, SEMIBOLD, UNUSUAL, USUAL, WIDTH, Look, styled
from openset.types import Factor, Scaling, Training

GLOW = ((7.0, 0.10), (4.0, 0.16), (1.9, 0.95))
"""Marker size and opacity, from the halo to the core."""


@styled
def landscapes() -> Figure:
    """What each method considers usual, on invented points that can be seen at a glance."""
    known, camera = band_and_group(), Camera(turn=25, tilt=42)
    figure, axes = plt.subplots(4, 3, figsize=(WIDTH, 7.6))
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.0, top=0.965, wspace=0.03, hspace=0.08)
    for ax, name in zip(axes.flat, available(), strict=True):
        detector = create(name, **OPTIONS_2D.get(name, {})).fit(known)
        terrain = Terrain.of(detector, known)
        terrain.draw(ax, camera)
        terrain.scatter(ax, camera, known, INK, 2.2)
        ax.set_title(about(name).title, family=SEMIBOLD, fontsize=11.5, loc="center", y=0.94)
        ax.set(xlim=(-4.3, 4.3), ylim=(-2.6, 3.6), aspect="equal")
        ax.axis("off")
    return figure


def _panels(height: float) -> tuple[Figure, list[Axes]]:
    figure, axes = plt.subplots(1, len(DATASETS), figsize=(WIDTH, height), layout="constrained", sharey=True)
    return figure, list(axes)


def _title(ax: Axes, table: pd.DataFrame, name: str) -> None:
    first = table[table.dataset == name].iloc[0]
    text = f"{first.n_unusual} of {first.n_usual + first.n_unusual} unusual"
    ax.set_title(DATASETS[name].title, family=SEMIBOLD, fontsize=13, pad=22)
    ax.annotate(text, (0, 1), (0, 5), "axes fraction", "offset points", color=MUTED, va="bottom")


def _method_axis(ax: Axes, names: list[str]) -> None:
    ax.set(ylim=(len(names) - 0.4, -0.6))
    ax.set_yticks(range(len(names)), [about(name).title for name in names])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


@styled
def benchmark(table: pd.DataFrame, points: pd.DataFrame) -> Figure:
    """Where every single unusual point lands, and the mean of a row, which is the AUROC."""
    names = [name for name in available() if name in set(table.detector)]
    figure, axes = _panels(6.4)
    rng = np.random.default_rng(0)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        clean = table[(table.dataset == dataset) & (table.training == Training.CLEAN)].set_index("detector")
        dots = points[(points.dataset == dataset) & (points.training == Training.CLEAN)]
        for row, name in enumerate(names):
            ax.plot([0, 1], [row, row], color=PANEL, lw=17, solid_capstyle="butt", zorder=0)
            placed = dots[dots.detector == name].placement.to_numpy()
            lift = row + rng.uniform(-0.22, 0.22, len(placed))
            for size, alpha in GLOW:
                ax.plot(placed, lift, "o", ms=size, mew=0, color=UNUSUAL, alpha=alpha)
            grade = clean.loc[name]
            ax.hlines(row, grade.auroc_low, grade.auroc_high, color=USUAL, lw=2.6, zorder=3)
            ax.vlines(grade.auroc, row - 0.36, row + 0.36, color=INK, lw=2.4, zorder=4)
            if grade.fits_with_warning:
                ax.text(-0.03, row, tables.WARNED, va="center", ha="right")
        ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set(xlim=(-0.02, 1.02), xticks=[0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        _method_axis(ax, names)
        _title(ax, table, dataset)
    figure.supxlabel(
        "share of usual points that look less strange\n0.5 = guessing, 1 = stranger than every usual point",
        color=MUTED,
        fontsize=11,
    )
    handles = [
        Line2D([], [], ls="", marker="o", ms=5, color=UNUSUAL, label="an unusual point"),
        Line2D([], [], ls="", marker="|", ms=11, mew=2.4, color=INK, label="their mean, the AUROC"),
        Line2D([], [], lw=2.6, color=USUAL, label="its 95 % interval"),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=3, columnspacing=1.2)
    return figure


def _pairs[K: StrEnum](
    ax: Axes, table: pd.DataFrame, names: list[str], factor: Factor, looks: Mapping[K, Look]
) -> None:
    """Two estimates per method, joined, with the 95 % interval of each."""
    for shift, (value, look) in zip((-0.17, 0.17), looks.items(), strict=True):
        part = table[table[factor] == value].set_index("detector").loc[names]
        y = np.arange(len(names)) + shift
        ax.hlines(y, part.auroc_low, part.auroc_high, color=look.color, lw=1.6, alpha=0.45)
        ax.plot(part.auroc, y, ls="", ms=6, mew=0, color=look.color, marker=look.marker)
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0.5)
    ax.set(xlim=(0.32, 1.03), xticks=[0.4, 0.6, 0.8, 1.0])
    _method_axis(ax, names)
    ax.grid(axis="x")


@styled
def scaling(table: pd.DataFrame) -> Figure:
    looks = {
        Scaling.STANDARD: Look("every feature on the same scale", USUAL, "o"),
        Scaling.NONE: Look("raw units", UNUSUAL, "D"),
    }
    names = [name for name in available() if name in set(table.detector)]
    figure, axes = _panels(1.6 + 0.36 * len(names))
    for ax, dataset in zip(axes, DATASETS, strict=True):
        _pairs(ax, table[table.dataset == dataset], names, Factor.SCALING, looks)
        _title(ax, table, dataset)
    figure.supxlabel("AUROC with 95 % interval (0.5 = guessing, 1 = perfect)", color=MUTED, fontsize=11)
    handles = [
        Line2D([], [], ls="", ms=6, label=look.label, color=look.color, marker=look.marker)
        for look in looks.values()
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=2)
    return figure


@styled
def neighbours(table: pd.DataFrame) -> Figure:
    """AUROC of the two neighbour methods as the number of neighbours grows."""
    table = table.assign(k=table.label.str.extract(r"k=(\d+)", expand=False).astype(int))
    figure, axes = _panels(4.6)
    colors = {Training.CLEAN: USUAL, Training.MIXED: UNUSUAL}
    shapes: dict[str, dict[str, Any]] = {
        "lof": {"marker": "o", "ls": "-"},
        "knn": {"marker": "s", "ls": "--"},
    }
    for ax, dataset in zip(axes, DATASETS, strict=True):
        for detector, training in product(shapes, colors):
            chosen = (table.dataset == dataset) & (table.detector == detector) & (table.training == training)
            part = table[chosen].sort_values("k")
            ax.plot(part.k, part.auroc, color=colors[training], lw=2, ms=5, **shapes[detector])
        ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0.5)
        ks = sorted(table.k.unique())
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set(ylim=(0.2, 1.03), yticks=[0.2, 0.4, 0.6, 0.8, 1.0])
        _title(ax, table, dataset)
        ax.grid(axis="y")
    axes[0].set_ylabel("AUROC")
    figure.supxlabel("number of neighbours k", color=MUTED, fontsize=11)
    words = {
        Training.CLEAN: "none hidden",
        Training.MIXED: "some hidden",
    }
    handles = [
        Line2D([], [], color=colors[t], ms=5, lw=2, label=f"{about(d).title}, {words[t]}", **shapes[d])
        for d in shapes
        for t in colors
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=2)
    return figure
