import hashlib
import io

import numpy as np
import pytest

from openset.data import datasets


@pytest.fixture
def served(monkeypatch):
    """Replace the network with a tiny in-memory file."""
    buffer = io.BytesIO()
    np.savez(buffer, X=np.eye(3), y=np.array([1, 0, 0]))
    content = buffer.getvalue()
    source = datasets.Source(
        title="Tiny",
        usual="",
        unusual="",
        url="https://example.org/tiny.npz",
        sha256=hashlib.sha256(content).hexdigest(),
        page="",
    )
    monkeypatch.setitem(datasets.DATASETS, "tiny", source)
    requests = []

    def urlopen(url, timeout):
        requests.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(datasets.urllib.request, "urlopen", urlopen)
    return requests


def test_download_happens_once(served, tmp_path):
    first = datasets.load("tiny", tmp_path)
    datasets.load("tiny", tmp_path)
    assert first.X.shape == (3, 3)
    assert first.y.tolist() == [True, False, False]
    assert len(served) == 1


def test_a_changed_file_is_refused(served, tmp_path):
    datasets.download("tiny", tmp_path).write_bytes(b"something else")
    with pytest.raises(datasets.IntegrityError, match="checksum"):
        datasets.load("tiny", tmp_path)


def test_an_unexpected_download_is_not_saved(served, tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"error page"))
    with pytest.raises(datasets.IntegrityError, match="checksum"):
        datasets.load("tiny", tmp_path)
    assert not list(tmp_path.iterdir())


def test_an_oversized_download_is_stopped(served, tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "MAX_BYTES", 10)
    with pytest.raises(datasets.IntegrityError, match="larger"):
        datasets.load("tiny", tmp_path)


def test_plain_http_is_refused():
    with pytest.raises(ValueError, match="https"):
        datasets.Source(title="", usual="", unusual="", url="http://example.org/x.npz", sha256="", page="")


def test_datasets_need_both_kinds_of_points():
    with pytest.raises(ValueError, match="both"):
        datasets.Dataset("x", np.eye(3), np.zeros(3, dtype=bool))
