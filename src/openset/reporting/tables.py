"""Markdown tables that are written into docs/details.md between marker comments."""

from __future__ import annotations

import re

import pandas as pd

from openset.data import DATASETS
from openset.detectors import about, available
from openset.types import Training

WARNED = "†"
"""Stands next to a result whose fits ended with a warning, so that it is not read as a clean win."""


def fill(text: str, name: str, table: str) -> str:
    """Replace what stands between ``<!-- name -->`` and ``<!-- /name -->``."""
    pattern = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"the page has no <!-- {name} --> block")
    return pattern.sub(lambda match: match[1] + table + "\n" + match[2], text)


def _markdown(header: list[str], rows: list[list[str]], align: str) -> str:
    rule = [{"l": "---", "c": ":---:"}[a] for a in align]
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, rule, *rows])


def methods() -> str:
    rows = []
    for name in available():
        method = about(name)
        new = "" if method.since == 2024 else "new"
        paper = f"[{method.paper}]({method.url})"
        rows.append([method.family, method.title, f"`{name}`", method.idea, paper, new])
    return _markdown(["Family", "Method", "Name", "The question it asks", "Paper", ""], rows, "llllll")


def results(table: pd.DataFrame) -> str:
    """AUROC per method, bold where the data cannot tell it apart from the best of its column.

    A result whose fits ended with a warning gets a mark and is never bold.
    """
    kinds = list(Training)
    keys = zip(table.detector, table.dataset, table.training, strict=True)
    bold = table.tied_with_best & (table.fits_with_warning == 0)
    cells = dict(zip(keys, zip(table.auroc, bold, table.fits_with_warning, strict=True), strict=True))
    rows = []
    for name in available():
        row = [about(name).title]
        for dataset in DATASETS:
            for kind in kinds:
                value, best, warned = cells[name, dataset, kind]
                text = f"{value:.2f}"
                row.append(f"**{text}**" if best else f"{text} {WARNED}" if warned else text)
        rows.append(row)
    header = ["Method", *(f"{source.title}, {kind}" for source in DATASETS.values() for kind in kinds)]
    return _markdown(header, rows, "l" + "c" * (len(header) - 1))


def pairs(table: pd.DataFrame) -> str:
    """AUROC on Speech with and without the closest partner in the training data."""
    rows = []
    for label, part in table.groupby("label", sort=False):
        by_split = part.set_index("splitting").auroc
        gap = part.iloc[0]
        rows.append(
            [
                f"`{label}`",
                f"{by_split['random']:.2f}",
                f"{by_split['paired']:.2f}",
                f"{gap.gap:+.2f} ({gap.gap_low:+.2f} to {gap.gap_high:+.2f})",
            ]
        )
    header = ["Method", "Partner may be in training", "Partner kept out", "Difference (95 % interval)"]
    return _markdown(header, rows, "lccc")
