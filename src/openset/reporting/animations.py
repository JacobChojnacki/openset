"""The moving pictures of the README. Every frame is drawn from fitted detectors or result tables."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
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
    styled,
)
from openset.types import Matrix, Training, Vector

type Pixels = NDArray[np.uint8]

SIZE = (9.6, 5.4)
DPI = 100


class Moment(NamedTuple):
    """Where a frame falls: on its way from one stop to the next, or resting there."""

    stop: int
    share: float
    """0 on arrival at ``stop``, close to 1 just before the next one."""


@dataclass(frozen=True, kw_only=True)
class Scene(ABC):
    """A film that visits a row of stops. A subclass says what the stops are and how one looks."""

    rest: int = 13
    """Frames spent standing at a stop."""
    move: int = 7
    """Frames spent on the way to the next one."""
    final_rest: int = 20
    """Extra frames at the last stop, so that the result can be read."""
    milliseconds: int = 70

    @property
    @abstractmethod
    def stops(self) -> int: ...

    @abstractmethod
    def draw(self, figure: Figure, moment: Moment, turn: float) -> None:
        """Draw one frame. ``turn`` runs from 0 to 1 over the whole film."""

    def moments(self) -> list[Moment]:
        frames = []
        for stop in range(self.stops):
            frames += [Moment(stop, 0.0)] * self.rest
            if stop < self.stops - 1:
                shares = np.arange(1, self.move + 1) / (self.move + 1)
                frames += [Moment(stop, float(s * s * (3 - 2 * s))) for s in shares]
        return frames + [Moment(self.stops - 1, 0.0)] * self.final_rest

    @styled
    def frame(self, moment: Moment, turn: float) -> Pixels:
        figure = plt.figure(figsize=SIZE, dpi=DPI)
        try:
            self.draw(figure, moment, turn)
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


def film(scene: Scene, path: Path, jobs: int = -1, colors: int = 192) -> None:
    """Draw all frames in parallel and write them as an endless GIF."""
    moments = scene.moments()
    scene.frame(moments[0], 0.0)  # fits the detectors once, before the scene is sent to the workers
    frames: list[Pixels] = Parallel(n_jobs=jobs)(
        delayed(scene.frame)(moment, i / len(moments)) for i, moment in enumerate(moments)
    )
    palette = _palette(frames, colors)
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=scene.milliseconds, loop=0, optimize=False
    )


def _heading(figure: Figure, title: str, subtitle: str) -> None:
    figure.text(0.03, 0.925, title, family=HEAVY, fontsize=19, va="center")
    figure.text(0.03, 0.868, subtitle, fontsize=10, color=MUTED, va="center")


def _blank(figure: Figure, box: tuple[float, float, float, float]) -> Axes:
    ax = figure.add_axes(box)
    ax.axis("off")
    return ax


def _between(values: Vector | Matrix, moment: Moment) -> Vector:
    """The row of ``values`` at a moment, sliding between two stops while on the way."""
    after = min(moment.stop + 1, len(values) - 1)
    return np.asarray(values[moment.stop] + moment.share * (values[after] - values[moment.stop]))


def _stage(figure: Figure, terrain: Terrain, camera: Camera, box: tuple[float, float, float, float]) -> Axes:
    ax = _blank(figure, box)
    terrain.draw(ax, camera)
    ax.set(xlim=(-4.35, 4.35), ylim=(-3.1, 3.5), aspect="equal")
    return ax


@dataclass(frozen=True, kw_only=True)
class Opinions(Scene):
    """One question, twelve answers: is the empty middle of a bent band usual?"""

    @property
    def stops(self) -> int:
        return len(available())

    @cached_property
    def known(self) -> Matrix:
        return band_and_group()

    @cached_property
    def opinions(self) -> tuple[list[Terrain], Vector]:
        """The landscape of every method, and how strange the middle is next to 5000 fresh points."""
        middle, fresh = np.zeros((1, 2)), band_and_group(5000, seed=1)
        terrains, verdicts = [], []
        for name in available():
            detector = create(name, **OPTIONS_2D.get(name, {})).fit(self.known)
            terrains.append(Terrain.of(detector, np.vstack([self.known, middle])))
            verdicts.append(ranks(detector.score(middle), detector.score(fresh))[0])
        return terrains, np.array(verdicts)

    def draw(self, figure: Figure, moment: Moment, turn: float) -> None:
        terrains, verdicts = self.opinions
        shown = terrains[moment.stop]
        if moment.share:
            shown = shown.towards(terrains[moment.stop + 1], moment.share)
        camera = Camera(turn=25 + 360 * turn)
        ax = _stage(figure, shown, camera, (0.0, 0.0, 0.66, 0.86))
        shown.scatter(ax, camera, self.known, INK, 5)
        shown.pin(ax, camera, np.zeros(2), shown.at_points[-1])

        name = available()[moment.stop + (moment.share > 0.5)]
        _heading(figure, about(name).title, about(name).idea)
        self._answers(_blank(figure, (0.70, 0.05, 0.27, 0.80)), verdicts, moment)
        figure.text(0.70, 0.93, "Does the ? belong?", family=SEMIBOLD, fontsize=12.5, va="center")
        figure.text(
            0.70, 0.885, "Share of usual points that look less strange", fontsize=8, color=MUTED, va="center"
        )

    def _answers(self, ax: Axes, verdicts: Vector, moment: Moment) -> None:
        for row, name in enumerate(available()):
            grown = 1.0 if row <= moment.stop else moment.share if row == moment.stop + 1 else 0.0
            active = row == moment.stop + (moment.share > 0.5)
            ax.text(
                0, row - 0.38, about(name).title, fontsize=8.5, va="center", color=INK if grown else MUTED
            )
            ax.plot([0, 1], [row, row], color=LINE, lw=3, solid_capstyle="round")
            if grown:
                value = verdicts[row]
                ax.plot([0, value * grown], [row, row], color=USUAL, lw=3, solid_capstyle="round")
                color = STRANGENESS(0.35 + 0.65 * value)
                size = 9 if active else 7
                ax.plot(value * grown, row, "o", ms=size, color=color, mec=INK, mew=1.2, clip_on=False)
                ax.text(
                    1.0, row - 0.38, f"{value:.0%}", ha="right", va="center", fontsize=8.5, family=SEMIBOLD
                )
        ax.set(xlim=(0, 1.02), ylim=(len(verdicts) - 0.6, -0.75))


@dataclass(frozen=True, kw_only=True)
class HiddenWines(Scene):
    """Real wines: what happens as unusual ones slip into the training data, one by one."""

    table: pd.DataFrame
    points: pd.DataFrame
    lanes: tuple[str, ...] = ("mcd", "lof", "knn", "pca")

    @property
    def stops(self) -> int:
        return int(self.table.hidden.max()) + 1

    @cached_property
    def placed(self) -> dict[str, Matrix]:
        """For each method: a row per number of hidden wines, a column per unusual wine."""
        return {
            str(name): part.pivot(index="hidden", columns="point", values="placement").to_numpy()
            for name, part in self.points.groupby("detector")
        }

    def draw(self, figure: Figure, moment: Moment, turn: float) -> None:
        _heading(
            figure,
            "Ten unusual wines try to hide",
            "Every yellow dot is an unusual wine. On the right it is caught, on the left it looks usual.",
        )
        self._counter(_blank(figure, (0.03, 0.72, 0.55, 0.09)), moment)
        self._lanes(_blank(figure, (0.03, 0.05, 0.55, 0.64)), moment)
        self._curves(figure.add_axes((0.66, 0.13, 0.31, 0.65)), moment)

    def _counter(self, ax: Axes, moment: Moment) -> None:
        inside = moment.stop + moment.share
        for i in range(self.stops - 1):
            filled = float(np.clip(inside - i, 0, 1))
            ax.plot(0.52 + i * 0.045, 0.5, "o", ms=11, color=PANEL, mec=MUTED, mew=1)
            if filled:
                ax.plot(0.52 + i * 0.045, 0.5, "o", ms=11, color=UNUSUAL, mew=0, alpha=filled)
        count = moment.stop + (moment.share > 0.5)
        ax.text(0, 0.5, "Hidden in the training data", fontsize=11, family=SEMIBOLD, va="center")
        ax.text(0.90, 0.5, f"{count}", fontsize=17, family=HEAVY, va="center", color=INK)
        ax.set(xlim=(0, 1), ylim=(0, 1))

    def _lanes(self, ax: Axes, moment: Moment) -> None:
        rng = np.random.default_rng(0)
        crowd = np.linspace(0, 1, 119), rng.uniform(-0.2, 0.2, 119)
        lift = rng.permutation(np.linspace(-0.17, 0.17, 10))
        for row, name in enumerate(self.lanes):
            ax.text(0, row - 0.42, about(name).title, fontsize=10, va="center", family=SEMIBOLD)
            ax.plot([0, 1], [row, row], color=PANEL, lw=30, solid_capstyle="round", zorder=0)
            ax.scatter(crowd[0], row + crowd[1], s=7, color=USUAL, alpha=0.55, lw=0)
            values = _between(self.placed[name], moment)
            heights = row + lift
            for size, alpha in ((230, 0.10), (120, 0.18), (42, 1.0)):
                ax.scatter(values, heights, s=size, color=UNUSUAL, alpha=alpha, lw=0, zorder=3)
            ax.text(1.0, row - 0.42, f"{values.mean():.2f}", ha="right", va="center", family=HEAVY)
        ax.set(xlim=(-0.03, 1.03), ylim=(len(self.lanes) - 0.6, -0.65))

    def _lane(self, name: str) -> int:
        return self.lanes.index(name) if name in self.lanes else len(self.lanes)

    def _curves(self, ax: Axes, moment: Moment) -> None:
        curves = self.table.pivot(index="hidden", columns="detector", values="auroc")
        now = moment.stop + moment.share
        ends: list[float] = []
        for name in sorted(available(), key=self._lane):
            focal = name in self.lanes
            known = np.append(curves.index[curves.index <= now], now)
            line = np.interp(known, curves.index, curves[name])
            ax.plot(known, line, color=USUAL if focal else FAINT, lw=2.4 if focal else 1.2, zorder=2 + focal)
            if focal:
                ax.plot(now, line[-1], "o", ms=8, color=UNUSUAL, mew=0, zorder=5)
                label = {"mcd": "MCD", "lof": "LOF", "knn": "kNN", "pca": "PCA"}.get(name, name)
                ends.append(min(line[-1], ends[-1] - 0.045) if ends else line[-1])
                ax.text(now + 0.28, ends[-1], label, fontsize=9, va="center", family=SEMIBOLD, zorder=5)
        ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.text(0.05, 0.482, "guessing", fontsize=8, color=MUTED, va="top")
        ax.set(xlim=(-0.2, self.stops + 0.2), ylim=(0.25, 1.02), xticks=range(self.stops))
        ax.set(yticks=[0.4, 0.6, 0.8, 1.0], xlabel="unusual wines hidden in training")
        ax.set_title("AUROC, all twelve methods", family=SEMIBOLD, fontsize=11, pad=10)
        ax.grid(axis="y")


@dataclass(frozen=True, kw_only=True)
class Cliff(Scene):
    """Eight unusual points shield each other until the number of neighbours outgrows them."""

    table: pd.DataFrame
    rest: int = 7
    move: int = 5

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

    def draw(self, figure: Figure, moment: Moment, turn: float) -> None:
        terrains, known, usual = self.terrains
        shown = terrains[moment.stop]
        if moment.share:
            shown = shown.towards(terrains[moment.stop + 1], moment.share)
        camera = Camera(turn=-8, tilt=44)
        ax = _stage(figure, shown, camera, (0.015, 0.02, 0.6, 0.84))
        shown.scatter(ax, camera, known[:usual], INK, 6)
        Terrain(shown.heights, shown.at_points[usual:]).scatter(ax, camera, known[usual:], UNUSUAL, 22)
        shown.pin(ax, camera, known[usual:].mean(axis=0), shown.at_points[-1])

        k = self.neighbours[moment.stop + (moment.share > 0.5)]
        _heading(
            figure,
            "Strength in numbers",
            "Invented points. Eight unusual ones hide among them, so a ninth looks usual until k is over 8.",
        )
        figure.text(0.03, 0.08, f"k = {k}", family=HEAVY, fontsize=24, va="center")
        self._curve(figure.add_axes((0.67, 0.13, 0.30, 0.62)), moment)

    def _curve(self, ax: Axes, moment: Moment) -> None:
        curves = self.table.assign(k=self.table.label.str.extract(r"k=(\d+)", expand=False).astype(int))
        curves = curves.pivot(index="k", columns="training", values="auroc")
        now = _between(np.array(self.neighbours, dtype=float), moment)
        mixed = curves[Training.MIXED]
        ax.plot(curves.index, curves[Training.CLEAN], color=USUAL, lw=2)
        ax.plot(curves.index, mixed, color=FAINT, lw=2)
        known = np.append(curves.index[curves.index <= now], now)
        line = np.interp(known, curves.index, mixed)
        ax.plot(known, line, color=UNUSUAL, lw=2.6)
        ax.plot(now, line[-1], "o", ms=9, color=UNUSUAL, mec=INK, mew=1.2, zorder=5)
        ax.text(16, 0.99, "trained on usual wines only", ha="right", va="bottom", fontsize=8.5, color=USUAL)
        ax.text(16, 0.36, "eight unusual wines hidden", ha="right", va="top", fontsize=8.5, color=UNUSUAL)
        ax.set(xlim=(0.5, self.neighbours[-1] + 0.5), ylim=(0.25, 1.06), xticks=[1, 4, 8, 12, 16])
        ax.set(yticks=[0.4, 0.6, 0.8, 1.0], xlabel="number of neighbours k")
        ax.set_title("The same on real wines: AUROC", family=SEMIBOLD, fontsize=11, pad=10)
        ax.grid(axis="y")
