"""The look that all figures share: a dark stage, blue for usual, yellow for unusual."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from PIL import Image

STAGE, PANEL, LINE, FAINT = "#0a0c12", "#12151f", "#2a3042", "#4a546e"
INK, MUTED = "#f4f6fb", "#a0a8ba"
USUAL, UNUSUAL = "#5b9dff", "#ffd21a"
STRANGENESS = LinearSegmentedColormap.from_list(
    "strangeness", ["#0f1a40", "#1b3a8a", "#2f6fe0", "#69b4ff", "#ffe9a0", UNUSUAL]
)
"""Dark blue is the most usual, yellow the strangest. Lightness rises all the way."""

WIDTH = 7.2
"""Inches. Narrow on purpose: text keeps its size when a phone shrinks the picture."""

SANS = "Schibsted Grotesk"
SEMIBOLD, HEAVY = f"{SANS} SemiBold", f"{SANS} ExtraBold"
for _file in sorted((Path(__file__).parent / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(_file)

STYLE: dict[Any, Any] = {
    "font.family": [SANS, "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "text.color": INK,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.facecolor": STAGE,
    "axes.edgecolor": LINE,
    "axes.labelcolor": MUTED,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.facecolor": STAGE,
    "grid.color": LINE,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "xtick.color": LINE,
    "ytick.color": LINE,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": INK,
}


@dataclass(frozen=True, slots=True)
class Look:
    """How one series is drawn: never told apart by colour alone."""

    label: str
    color: str
    marker: str


def styled[**P, R](draw: Callable[P, R]) -> Callable[P, R]:
    """Apply the shared style while drawing, without changing global settings."""

    @wraps(draw)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with plt.rc_context(STYLE):
            return draw(*args, **kwargs)

    return wrapper


def save(figure: Figure, path: Path) -> None:
    """Write a PNG with 256 colours, which looks the same and loads several times faster."""
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=200)
    plt.close(figure)
    with Image.open(buffer) as image:
        few = image.convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT, kmeans=2)
    few.save(path, optimize=True)
