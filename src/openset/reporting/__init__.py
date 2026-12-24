"""Turns result tables into the figures, films and tables shown in the README."""

from pathlib import Path

import pandas as pd

from openset.reporting import animations, figures, tables
from openset.reporting.theme import save


def write_report(results: Path, figure_dir: Path, readme: Path, films: bool = True) -> list[Path]:
    """Redraw everything from the CSV files, so the README cannot drift away from the results."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    table = {path.stem: pd.read_csv(path) for path in sorted(results.glob("*.csv"))}
    drawings = {
        "landscapes.png": figures.landscapes(),
        "benchmark.png": figures.benchmark(table["benchmark"], table["benchmark-points"]),
        "neighbours.png": figures.neighbours(table["neighbours"]),
        "scaling.png": figures.scaling(table["scaling"]),
    }
    for name, figure in drawings.items():
        save(figure, figure_dir / name)

    scenes: dict[str, animations.Scene] = {
        "opinions.gif": animations.Opinions(),
        "hidden.gif": animations.HiddenWines(table=table["hidden"], points=table["hidden-points"]),
        "cliff.gif": animations.Cliff(table=table["cliff"]),
    }
    if films:
        for name, scene in scenes.items():
            animations.film(scene, figure_dir / name)

    text = readme.read_text(encoding="utf-8")
    text = tables.fill(text, "methods", tables.methods())
    text = tables.fill(text, "results", tables.results(table["benchmark"]))
    text = tables.fill(text, "pairs", tables.pairs(table["pairs"]))
    readme.write_text(text, encoding="utf-8")
    return [*(figure_dir / name for name in [*drawings, *(scenes if films else ())]), readme]
