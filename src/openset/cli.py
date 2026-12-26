"""Command line: ``openset download``, ``openset run configs/*.toml``, ``openset report``."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskID, TextColumn, TimeElapsedColumn

from openset.data import DATASETS, IntegrityError, load
from openset.data.datasets import DEFAULT_ROOT

app = typer.Typer(help="Twelve ways to notice that a data point does not belong.", no_args_is_help=True)
console = Console()

DataRoot = Annotated[Path, typer.Option("--data", help="Folder for the datasets.")]
ResultRoot = Annotated[Path, typer.Option("--results", help="Folder for the result tables.")]


@app.command()
def download(data: DataRoot = DEFAULT_ROOT) -> None:
    """Fetch the datasets and verify their checksums."""
    for name in DATASETS:
        dataset = load(name, data)
        points, features = dataset.X.shape
        console.print(f"{name}: {points} points, {features} features, {dataset.y.sum()} unusual")


def _advance(progress: Progress, bar: TaskID, done: int, total: int) -> None:
    progress.update(bar, completed=done, total=total)


@app.command()
def run(
    configs: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False)],
    data: DataRoot = DEFAULT_ROOT,
    results: ResultRoot = Path("results"),
    jobs: Annotated[int, typer.Option(help="Parallel processes; -1 uses all cores.")] = -1,
) -> None:
    """Run one or more experiments and write one table for each."""
    from openset.experiments.config import load_experiment
    from openset.experiments.runner import run as run_experiment

    try:
        experiments = [load_experiment(path) for path in configs]  # check all before starting any
    except ValidationError as error:
        raise typer.BadParameter(str(error)) from None
    results.mkdir(parents=True, exist_ok=True)
    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn())
    with Progress(*columns, console=console) as progress:
        for experiment in experiments:
            bar = progress.add_task(experiment.name, total=None)

            table, points = run_experiment(experiment, data, jobs, partial(_advance, progress, bar))
            table.to_csv(results / f"{experiment.name}.csv", index=False, float_format="%.4f")
            if experiment.save_points:
                points.to_csv(results / f"{experiment.name}-points.csv", index=False, float_format="%.4f")


@app.command()
def report(
    results: ResultRoot = Path("results"),
    figures: Annotated[Path, typer.Option(help="Folder for the figures.")] = Path("docs/figures"),
    page: Annotated[Path, typer.Option(help="File whose tables are refilled.")] = Path("docs/details.md"),
    films: Annotated[bool, typer.Option(help="Also draw the GIFs, about a minute.")] = True,
) -> None:
    """Redraw the figures and refill the tables in docs/details.md from the result tables."""
    from openset.reporting import write_report

    for path in write_report(results, figures, page, films):
        console.print(f"wrote {path}")


def main() -> None:
    try:
        app()
    except IntegrityError as error:
        console.print(f"[bold]Refused:[/bold] {error}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
