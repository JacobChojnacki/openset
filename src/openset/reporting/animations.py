"""The moving pictures of the documentation. Every frame is drawn from fitted detectors or result tables."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from textwrap import fill
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image

from openset.detectors import about, available, create
from openset.experiments.config import DetectorSpec
from openset.experiments.runner import build
from openset.reporting.synthetic import OPTIONS_2D, band_and_group, cloud_and_intruders
from openset.reporting.terrain import Camera, Terrain, ranks
from openset.reporting.theme import (
    FAINT,
    HEAVY,
    INK,
    LINE,
    MUTED,
    PANEL,
    SEMIBOLD,
    STRANGENESS,
    UNUSUAL,
    USUAL,
    WIDTH,
    styled,
)
from openset.types import Matrix, Training, Vector

type Pixels = NDArray[np.uint8]

SIZE = (WIDTH, 5.4)
DPI = 100
SMALL, MEDIUM, LARGE = 13, 15, 22
"""Font sizes. On a phone a picture shrinks to half its size, and SMALL is still readable there."""


class Moment(NamedTuple):
    """Where a frame falls: on its way from one stop to the next, or resting there."""

    stop: int
    share: float
    """0 on arrival at ``stop``, close to 1 just before the next one."""
    milliseconds: int
    """How long the frame stays on screen."""

    @property
    def nearest(self) -> int:
        return self.stop + (self.share > 0.5)


@dataclass(frozen=True, kw_only=True)
class Scene(ABC):
    """A film that visits a row of stops. A subclass says what the stops are and how one looks.

    The picture stands still at a stop. That leaves time to read, and one frame is enough for it,
    which keeps the file small.
    """

    rest: int = 900
    """Milliseconds spent at a stop."""
    final_rest: int = 2500
    """Milliseconds at the last stop, so that the result can be read."""
    move: int = 7
    """Frames spent on the way to the next stop."""
    pace: int = 70
    """Milliseconds per moving frame."""
    circular: bool = False
    """True if the film travels from the last stop back to the first."""

    @property
    @abstractmethod
    def stops(self) -> int: ...

    @abstractmethod
    def draw(self, figure: Figure, moment: Moment) -> None:
        """Draw one frame."""

    def moments(self) -> list[Moment]:
        shares = np.arange(1, self.move + 1) / (self.move + 1)
        frames = []
        for stop in range(self.stops):
            last = stop == self.stops - 1 and not self.circular
            frames.append(Moment(stop, 0.0, self.final_rest if last else self.rest))
            if not last:
                frames += [Moment(stop, float(s * s * (3 - 2 * s)), self.pace) for s in shares]
        return frames

    @styled
    def frame(self, moment: Moment) -> Pixels:
        figure = plt.figure(figsize=SIZE, dpi=DPI)
        try:
            self.draw(figure, moment)
            buffer = BytesIO()
            figure.savefig(buffer, format="raw", dpi=2 * DPI)  # drawn twice as large for smooth edges
            wide, high = (round(2 * DPI * inches) for inches in SIZE)
            large = Image.frombuffer("RGBA", (wide, high), buffer.getvalue()).convert("RGB")
            return np.asarray(large.reduce(2))
        finally:
            plt.close(figure)


def _palette(frames: Sequence[Pixels], colors: int) -> Image.Image:
    """One palette for the whole film, so that nothing flickers between frames."""
    sample = np.concatenate([frame[::2, ::2] for frame in frames[:: max(1, len(frames) // 12)]])
    return Image.fromarray(sample).quantize(colors, method=Image.Quantize.MEDIANCUT, kmeans=2)


def film(scene: Scene, path: Path, jobs: int = -1, colors: int = 128) -> None:
    """Draw all frames in parallel and write them as an endless GIF."""
    moments = scene.moments()
    scene.frame(moments[0])  # fits the detectors once, before the scene is sent to the workers
    frames: list[Pixels] = Parallel(n_jobs=jobs)(delayed(scene.frame)(moment) for moment in moments)
    palette = _palette(frames, colors)
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [moment.milliseconds for moment in moments]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False)


def _heading(figure: Figure, title: str, subtitle: str) -> None:
    figure.text(0.035, 0.925, title, family=HEAVY, fontsize=LARGE, va="center")
    figure.text(0.035, 0.875, fill(subtitle, 82), fontsize=SMALL, color=MUTED, va="top")


def _blank(figure: Figure, box: tuple[float, float, float, float]) -> Axes:
    ax = figure.add_axes(box)
    ax.axis("off")
    return ax


def _between(values: Vector | Matrix, moment: Moment) -> Vector:
    """The row of ``values`` at a moment, sliding between two stops while on the way."""
    here, after = values[moment.stop], values[(moment.stop + 1) % len(values)]
    return np.asarray(here + moment.share * (after - here))


def _landscape(terrains: Sequence[Terrain], moment: Moment) -> Terrain:
    here, after = terrains[moment.stop], terrains[(moment.stop + 1) % len(terrains)]
    return here.towards(after, moment.share) if moment.share else here


def _stage(figure: Figure, terrain: Terrain, camera: Camera, box: tuple[float, float, float, float]) -> Axes:
    ax = _blank(figure, box)
    terrain.draw(ax, camera)
    ax.set(xlim=(-4.35, 4.35), ylim=(-3.0, 3.4), aspect="equal")
    return ax


@dataclass(frozen=True, kw_only=True)
class Opinions(Scene):
    """One question, twelve answers: is the empty middle of a bent band usual?"""

    rest: int = 1100
    move: int = 10
    circular: bool = True
    draws: int = 20
    """The verdicts are averages over this many sets of invented points and random seeds."""

    @property
    def stops(self) -> int:
        return len(available())

    @cached_property
    def known(self) -> Matrix:
        return band_and_group()

    @cached_property
    def terrains(self) -> list[Terrain]:
        middle = np.zeros((1, 2))
        detectors = [create(name, **OPTIONS_2D.get(name, {})).fit(self.known) for name in available()]
        return [Terrain.of(detector, np.vstack([self.known, middle])) for detector in detectors]

    @cached_property
    def verdicts(self) -> Vector:
        """How strange each method finds the middle, next to 5000 fresh points."""
        middle, fresh = np.zeros((1, 2)), band_and_group(5000, seed=self.draws)
        shares = np.empty((self.stops, self.draws))
        for row, name in enumerate(available()):
            spec = DetectorSpec(name=name, **OPTIONS_2D.get(name, {}))
            for seed in range(self.draws):
                detector = build(spec, seed).fit(band_and_group(seed=seed))
                shares[row, seed] = ranks(detector.score(middle), detector.score(fresh))[0]
        return np.asarray(shares.mean(axis=1))

    def draw(self, figure: Figure, moment: Moment) -> None:
        shown = _landscape(self.terrains, moment)
        camera = Camera(turn=25 + 360 * (moment.stop + moment.share) / self.stops)
        ax = _stage(figure, shown, camera, (0.0, 0.13, 1.0, 0.72))
        shown.scatter(ax, camera, self.known, INK, 7)
        shown.pin(ax, camera, np.zeros(2), shown.at_points[-1])

        method = about(available()[moment.nearest % self.stops])
        _heading(figure, method.title, method.idea)
        self._verdict(_blank(figure, (0.035, 0.0, 0.93, 0.19)), moment)

    def _verdict(self, ax: Axes, moment: Moment) -> None:
        now = float(_between(self.verdicts, moment))
        ax.plot([0, 1], [0.36, 0.36], color=LINE, lw=5, solid_capstyle="round", zorder=0)
        ax.scatter(self.verdicts, np.full(self.stops, 0.36), s=46, color=FAINT, lw=0, zorder=2)
        ax.plot([0, now], [0.36, 0.36], color=USUAL, lw=5, solid_capstyle="round", zorder=1)
        ax.plot(now, 0.36, "o", ms=15, color=STRANGENESS(0.35 + 0.65 * now), mec=INK, mew=1.8, zorder=3)
        ax.text(-0.02, 0.72, "Does the ? belong?", fontsize=MEDIUM, family=SEMIBOLD, va="center")
        ax.text(
            1.02, 0.72, f"stranger than {now:.0%} of usual points", fontsize=SMALL, ha="right", va="center"
        )
        ax.set(xlim=(-0.02, 1.02), ylim=(0, 1))


@dataclass(frozen=True, kw_only=True)
class HiddenWines(Scene):
    """Real wines: what happens as unusual ones slip into the training data, one by one."""

    table: pd.DataFrame
    points: pd.DataFrame
    lanes: tuple[tuple[str, str], ...] = (
        ("mcd", "Mahalanobis, robust"),
        ("knn", "Neighbour distance, k = 20"),
        ("knn(k=5)", "Neighbour distance, k = 5"),
        ("pca", "PCA residual"),
    )
    """The label of a detector in the results, and its name in the film."""

    @property
    def stops(self) -> int:
        return int(self.table.hidden.max()) + 1

    @cached_property
    def placed(self) -> dict[str, Matrix]:
        """For each method: a row per number of hidden wines, a column per unusual wine."""
        return {
            str(label): part.pivot(index="hidden", columns="point", values="placement").to_numpy()
            for label, part in self.points.groupby("detector")
        }

    def draw(self, figure: Figure, moment: Moment) -> None:
        _heading(
            figure,
            "Unusual wines slip into the training data",
            "Each yellow dot is an unusual wine. Right: it is caught. Left: it passes as usual.",
        )
        self._counter(_blank(figure, (0.035, 0.68, 0.93, 0.09)), moment)
        self._lanes(_blank(figure, (0.035, 0.02, 0.93, 0.66)), moment)

    def _counter(self, ax: Axes, moment: Moment) -> None:
        inside = moment.stop + moment.share
        for i in range(self.stops - 1):
            x, filled = 0.27 + i * 0.045, float(np.clip(inside - i, 0, 1))
            ax.plot(x, 0.5, "o", ms=14, color=PANEL, mec=MUTED, mew=1)
            if filled:
                ax.plot(x, 0.5, "o", ms=14, color=UNUSUAL, mew=0, alpha=filled)
        ax.text(0, 0.5, f"{moment.nearest} hidden", fontsize=LARGE, family=HEAVY, va="center")
        ax.text(1, 0.5, "AUROC", fontsize=SMALL, color=MUTED, ha="right", va="center")
        ax.set(xlim=(0, 1), ylim=(0, 1))

    def _lanes(self, ax: Axes, moment: Moment) -> None:
        rng = np.random.default_rng(0)
        usual, unusual = (int(self.table[column].iloc[0]) for column in ("n_usual", "n_unusual"))
        crowd = np.linspace(0, 1, usual), rng.uniform(-0.17, 0.17, usual)
        lift = rng.permutation(np.linspace(-0.13, 0.13, unusual))
        for row, (label, title) in enumerate(self.lanes):
            values = _between(self.placed[label], moment)
            ax.text(-0.02, row - 0.44, title, fontsize=SMALL, va="center", family=SEMIBOLD)
            ax.text(
                1.02, row - 0.44, f"{values.mean():.2f}", ha="right", va="center", family=HEAVY, fontsize=16
            )
            ax.plot([0.012, 0.988], [row, row], color=PANEL, lw=30, solid_capstyle="round", zorder=0)
            ax.scatter(crowd[0], row + crowd[1], s=9, color=USUAL, alpha=0.55, lw=0)
            for size, alpha in ((300, 0.10), (160, 0.18), (62, 1.0)):
                ax.scatter(values, row + lift, s=size, color=UNUSUAL, alpha=alpha, lw=0, zorder=3)
        ax.set(xlim=(-0.02, 1.02), ylim=(len(self.lanes) - 0.6, -0.65))


@dataclass(frozen=True, kw_only=True)
class Cliff(Scene):
    """Eight unusual points shield each other until the number of neighbours outgrows them."""

    table: pd.DataFrame
    rest: int = 450
    move: int = 4

    @cached_property
    def neighbours(self) -> list[int]:
        return sorted(self.table.label.str.extract(r"k=(\d+)", expand=False).astype(int).unique())

    @property
    def stops(self) -> int:
        return len(self.neighbours)

    @cached_property
    def terrains(self) -> tuple[list[Terrain], Matrix, int]:
        cloud, intruders = cloud_and_intruders()
        known = np.vstack([cloud, intruders])
        spots = np.vstack([known, intruders.mean(axis=0)])
        return [Terrain.of(create("knn", k=k).fit(known), spots) for k in self.neighbours], known, len(cloud)

    def draw(self, figure: Figure, moment: Moment) -> None:
        terrains, known, usual = self.terrains
        shown, camera = _landscape(terrains, moment), Camera(turn=-8, tilt=44)
        ax = _stage(figure, shown, camera, (-0.02, 0.12, 0.62, 0.66))
        shown.scatter(ax, camera, known[:usual], INK, 6)
        Terrain(shown.heights, shown.at_points[usual:]).scatter(ax, camera, known[usual:], UNUSUAL, 26)
        shown.pin(ax, camera, known[usual:].mean(axis=0), shown.at_points[-1])
        _heading(
            figure,
            "Strength in numbers",
            "Eight unusual points (yellow) hide in training. A ninth, the ?, looks usual until k is over 8.",
        )
        ax.figure.text(
            0.035, 0.09, f"k = {self.neighbours[moment.nearest]}", family=HEAVY, fontsize=28, va="center"
        )
        self._curve(figure.add_axes((0.68, 0.17, 0.29, 0.48)), moment)

    def _curve(self, ax: Axes, moment: Moment) -> None:
        curves = self.table.assign(k=self.table.label.str.extract(r"k=(\d+)", expand=False).astype(int))
        curves = curves.pivot(index="k", columns="training", values="auroc")
        now = float(_between(np.array(self.neighbours, dtype=float), moment))
        mixed = curves[Training.MIXED]
        ax.plot(curves.index, curves[Training.CLEAN], color=USUAL, lw=2.6)
        ax.plot(curves.index, mixed, color=FAINT, lw=2.4)
        known = np.append(curves.index[curves.index <= now], now)
        line = np.interp(known, curves.index, mixed)
        ax.plot(known, line, color=UNUSUAL, lw=3)
        ax.plot(now, line[-1], "o", ms=11, color=UNUSUAL, mec=INK, mew=1.4, zorder=5)
        ax.text(16.3, 1.0, "none hidden", ha="right", va="bottom", fontsize=SMALL, color=USUAL)
        ax.text(16.3, 0.36, "8 hidden", ha="right", va="center", fontsize=SMALL, color=UNUSUAL)
        ax.set(xlim=(0.5, self.neighbours[-1] + 0.5), ylim=(0.25, 1.09), xticks=[1, 8, 16])
        ax.set(yticks=[0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("neighbours k", fontsize=SMALL)
        ax.tick_params(labelsize=SMALL)
        ax.set_title("Real wines, AUROC", family=SEMIBOLD, fontsize=MEDIUM, pad=12, loc="right")
        ax.grid(axis="y")
