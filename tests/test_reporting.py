import pytest

from openset.detectors import available
from openset.reporting import tables


def test_fill_replaces_only_the_marked_block():
    text = "before\n<!-- x -->\nold\n<!-- /x -->\nafter"
    assert tables.fill(text, "x", "new") == "before\n<!-- x -->\nnew\n<!-- /x -->\nafter"
    with pytest.raises(ValueError, match="no <!-- y -->"):
        tables.fill(text, "y", "new")


def test_every_method_is_listed_with_its_paper():
    rows = tables.methods().splitlines()[2:]
    assert len(rows) == len(available())
    assert all("](https://" in row for row in rows)
