"""Turns result tables into the figures and tables shown in the README."""

from pathlib import Path

import pandas as pd

from openset.reporting import figures, tables


def write_report(results: Path, figure_dir: Path, readme: Path) -> list[Path]:
    """Redraw everything from the CSV files, so the README cannot drift away from the results."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    benchmark = pd.read_csv(results / "benchmark.csv")
    drawings = {
        "landscapes.png": figures.landscapes(),
        "benchmark.png": figures.benchmark(benchmark),
        "neighbours.png": figures.neighbours(pd.read_csv(results / "neighbours.csv")),
        "scaling.png": figures.scaling(pd.read_csv(results / "scaling.csv")),
    }
    written = []
    for name, figure in drawings.items():
        figures.save(figure, figure_dir / name)
        written.append(figure_dir / name)

    text = readme.read_text(encoding="utf-8")
    text = tables.fill(text, "methods", tables.methods())
    text = tables.fill(text, "results", tables.results(benchmark))
    text = tables.fill(text, "pairs", tables.pairs(pd.read_csv(results / "pairs.csv")))
    readme.write_text(text, encoding="utf-8")
    return [*written, readme]
