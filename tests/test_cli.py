import re

import pandas as pd
import pytest
from typer.testing import CliRunner

from openset import cli
from openset.data import DATASETS, IntegrityError
from openset.experiments import runner

CONFIG = """
datasets = ["wine"]
folds = 2
repeats = 1
save_points = true
detectors = [{ name = "knn", k = 3 }]
"""


def call(*words):
    return CliRunner().invoke(cli.app, [str(word) for word in words])


def test_download_describes_every_dataset(toy, monkeypatch):
    monkeypatch.setattr(cli, "load", lambda name, root: toy)
    answer = call("download")
    assert answer.exit_code == 0
    assert answer.output.count("210 points, 4 features, 10 unusual") == len(DATASETS)


def test_run_writes_one_table_per_experiment(toy, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "load", lambda name, root: toy)
    (tmp_path / "small.toml").write_text(CONFIG)
    answer = call("run", tmp_path / "small.toml", "--results", tmp_path / "out", "--jobs", 1)
    assert answer.exit_code == 0, answer.output
    assert pd.read_csv(tmp_path / "out" / "small.csv").label.tolist() == ["knn(k=3)"]
    assert len(pd.read_csv(tmp_path / "out" / "small-points.csv")) == 10


def test_a_broken_config_stops_the_run_before_it_starts(tmp_path):
    (tmp_path / "broken.toml").write_text(CONFIG.replace("knn", "kn"))
    answer = call("run", tmp_path / "broken.toml", "--results", tmp_path / "out")
    assert answer.exit_code == 2
    assert "kn" in re.sub(r"\s+", " ", answer.output)
    assert not (tmp_path / "out").exists()


def test_a_changed_dataset_ends_with_a_message_and_not_a_traceback(monkeypatch, capsys):
    def refuse():
        raise IntegrityError("wine.npz has another checksum")

    monkeypatch.setattr(cli, "app", refuse)
    with pytest.raises(SystemExit) as end:
        cli.main()
    assert end.value.code == 1
    assert "another checksum" in capsys.readouterr().out
