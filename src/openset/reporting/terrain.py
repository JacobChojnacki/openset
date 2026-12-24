"""Draws the opinion of a detector as a landscape: valleys are usual, mountains are strange."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from matplotlib.axes import Axes
from scipy.ndimage import map_coordinates

from openset.detectors import Detector
from openset.reporting.theme import INK, STAGE, STRANGENESS, UNUSUAL
from openset.types import Matrix, Scores, Vector

EXTENT = 2.6
HEIGHT = 1.7
LIGHT = np.array([-0.5, -0.45, 0.74])


def ranks(scores: Scores, among: Scores) -> Vector:
    """Share of ``among`` that is not stranger. Makes methods with different units comparable."""
    return np.searchsorted(np.sort(among), scores, side="right") / len(among)


@dataclass(frozen=True, slots=True)
class Camera:
    """Looks at the origin. Angles in degrees; ``turn`` goes around, ``tilt`` lifts the eye."""

    turn: float
    tilt: float = 38.0
    distance: float = 9.0

    def project(self, points: Matrix) -> tuple[Matrix, Vector]:
        """Screen position of every point, and how far away it is."""
        a, b = np.radians([self.turn, self.tilt])
        x, y, z = np.moveaxis(points, -1, 0)
        side, away = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        up, depth = away * np.sin(b) + z * np.cos(b), away * np.cos(b) - z * np.sin(b)
        shrink = self.distance / (self.distance + depth)
        return np.stack([side * shrink, up * shrink], axis=-1), depth

    @property
    def towards(self) -> Vector:
        """Unit vector from the scene to the eye."""
        a, b = np.radians([self.turn, self.tilt])
        return np.array([-np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])


@dataclass(frozen=True, slots=True)
class Terrain:
    """Strangeness from 0 to 1 on a square grid, and at some points of interest."""

    heights: Matrix
    at_points: Vector

    @classmethod
    def of(cls, detector: Detector, points: Matrix, cells: int = 100) -> Self:
        """Ask a fitted detector about every spot of the map."""
        side = np.linspace(-EXTENT, EXTENT, cells)
        everywhere = detector.score(np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2))
        heights = ranks(everywhere, everywhere).reshape(cells, cells)
        return cls(heights, ranks(detector.score(points), everywhere))

    def towards(self, other: Terrain, share: float) -> Terrain:
        """A state between two terrains, used only for transitions."""
        return Terrain(
            self.heights + share * (other.heights - self.heights),
            self.at_points + share * (other.at_points - self.at_points),
        )

    def draw(self, ax: Axes, camera: Camera) -> None:
        cells = len(self.heights)
        side = np.linspace(-EXTENT, EXTENT, cells)
        z = self.heights * HEIGHT
        screen, depth = camera.project(np.dstack([*np.meshgrid(side, side), z]))
        slope_y, slope_x = np.gradient(z, side, side)
        normal = np.dstack([-slope_x, -slope_y, np.ones_like(z)])
        light = np.clip((normal / np.linalg.norm(normal, axis=-1, keepdims=True)) @ LIGHT, 0, 1)
        colors = STRANGENESS(self.heights)[..., :3] * (0.5 + 0.62 * light[..., None])
        colors = np.clip(colors, 0, 1)

        # Paint from the far edge to the near one, so that mountains cover what is behind them.
        rows = slice(None, None, -1 if depth[-1].mean() > depth[0].mean() else 1)
        columns = slice(None, None, -1 if depth[:, -1].mean() > depth[:, 0].mean() else 1)
        x, y = screen[rows, columns, 0], screen[rows, columns, 1]
        ax.pcolormesh(x, y, colors[rows, columns], shading="gouraud", clip_on=False)

    def scatter(self, ax: Axes, camera: Camera, points: Matrix, color: str, size: float) -> None:
        """Points lie on the surface; the ones behind a mountain are left out."""
        spots = np.column_stack([points, self.at_points[: len(points)] * HEIGHT + 0.03])
        seen = self._visible(camera, spots)
        screen, _ = camera.project(spots[seen])
        ax.scatter(screen[:, 0], screen[:, 1], s=size, color=color, lw=0.5, ec=STAGE, zorder=3, clip_on=False)

    def pin(self, ax: Axes, camera: Camera, spot: Vector, height: float) -> None:
        """Mark one place with a needle that stays visible from everywhere."""
        foot = np.array([*spot, height * HEIGHT])
        screen, _ = camera.project(np.stack([foot, foot + np.array([0, 0, 0.75])]))
        x, y = screen[1]
        ax.plot(screen[:, 0], screen[:, 1], color=STAGE, lw=3.4, zorder=4, solid_capstyle="round")
        ax.plot(screen[:, 0], screen[:, 1], color=INK, lw=1.6, zorder=4, solid_capstyle="round")
        for size, alpha in ((44, 0.10), (32, 0.16)):
            ax.plot(x, y, "o", ms=size, color=UNUSUAL, mew=0, alpha=alpha, zorder=5)
        ax.plot(x, y, "o", ms=20, color=UNUSUAL, mec=STAGE, mew=1.4, zorder=5)
        ax.text(x, y, "?", ha="center", va="center_baseline", fontsize=13, color=STAGE, zorder=6)

    def _visible(self, camera: Camera, spots: Matrix) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        """Walk from each spot towards the eye and look for ground above the path."""
        steps = np.linspace(0.05, 2 * EXTENT, 90)[:, None, None]
        path = spots + steps * camera.towards
        cell = (path[..., 1::-1] + EXTENT) / (2 * EXTENT) * (len(self.heights) - 1)
        ground = map_coordinates(self.heights, np.moveaxis(cell, -1, 0), order=1, cval=-1.0) * HEIGHT
        return np.asarray((ground <= path[..., 2] + 0.02).all(axis=0))
