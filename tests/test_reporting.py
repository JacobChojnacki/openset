import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from openset.detectors import available, create
from openset.reporting import tables, write_report
from openset.reporting.animations import Cliff, HiddenWines, Opinions, Scene, film
from openset.reporting.terrain import Camera, Terrain

ROOT = Path(__file__).parents[1]


def test_fill_replaces_only_the_marked_block():
    text = "before\n<!-- x -->\nold\n<!-- /x -->\nafter"
    assert tables.fill(text, "x", "new") == "before\n<!-- x -->\nnew\n<!-- /x -->\nafter"
    with pytest.raises(ValueError, match="no <!-- y -->"):
        tables.fill(text, "y", "new")


def test_every_method_is_listed_with_its_paper():
    rows = tables.methods().splitlines()[2:]
    assert len(rows) == len(available())
    assert all("](https://" in row for row in rows)


def test_a_terrain_puts_strange_places_higher(cloud):
    terrain = Terrain.of(create("knn").fit(cloud[:, :2]), np.array([[0.0, 0.0], [2.5, -2.5]]), cells=20)
    assert terrain.heights.min() > 0
    assert terrain.heights.max() == 1
    assert terrain.at_points[0] < terrain.at_points[1]


def test_a_mountain_hides_what_is_behind_it():
    heights = np.zeros((21, 21))
    heights[9:12] = 1  # a wall across the middle
    in_front, behind = [0.0, -1.5], [0.0, 1.5]
    terrain = Terrain(heights, np.zeros(2))
    seen = terrain._visible(Camera(turn=0, tilt=20), np.array([[*in_front, 0.0], [*behind, 0.0]]))
    assert seen.tolist() == [True, False]


@dataclass(frozen=True, kw_only=True)
class Blink(Scene):
    move: int = 3
    stops: int = 3

    def draw(self, figure, moment):
        figure.add_axes((0, 0, 1, 1), xlim=(0, 3)).axvline(moment.stop + moment.share)


def test_a_film_visits_every_stop_and_never_jumps(tmp_path):
    scene = Blink()
    places = [moment.stop + moment.share for moment in scene.moments()]
    assert places == sorted(places)
    assert set(range(3)) <= set(places)
    assert max(np.diff(places)) < 0.5
    assert scene.moments()[-1].milliseconds == scene.final_rest

    film(scene, tmp_path / "blink.gif", jobs=1)
    with Image.open(tmp_path / "blink.gif") as gif:
        assert gif.size == (720, 540)
        assert gif.info["loop"] == 0  # plays forever
        assert gif.info["duration"] == scene.rest
        assert gif.n_frames == len(places)


def test_a_circular_film_ends_on_the_way_back_to_the_start():
    last = Blink(circular=True).moments()[-1]
    assert last.stop == 2
    assert last.share > 0.5


@pytest.fixture(scope="module")
def shipped():
    return {path.stem: pd.read_csv(path) for path in (ROOT / "results").glob("*.csv")}


def test_every_film_can_be_drawn_at_any_moment(shipped):
    scenes = [
        Opinions(draws=1),
        HiddenWines(table=shipped["hidden"], points=shipped["hidden-points"]),
        Cliff(table=shipped["cliff"]),
    ]
    for scene in scenes:
        still, moving = scene.moments()[0], scene.moments()[scene.move // 2 + 1]
        frames = [scene.frame(still), scene.frame(moving)]
        assert frames[0].shape == (540, 720, 3)
        assert (frames[0] != frames[1]).any()


def test_a_result_with_warnings_is_marked_and_never_bold(shipped):
    row = next(line for line in tables.results(shipped["benchmark"]).splitlines() if "(MCD)" in line)
    assert row.count("**") == 4  # the two results on Wine
    assert row.count(tables.WARNED) == 4  # Arrhythmia and Speech


def test_the_details_page_agrees_with_the_results(tmp_path):
    source = ROOT / "docs" / "details.md"
    page = shutil.copy(source, tmp_path)
    write_report(ROOT / "results", tmp_path / "figures", Path(page), films=False)
    assert Path(page).read_text(encoding="utf-8") == source.read_text(encoding="utf-8")
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4


def _anchor(heading):
    return re.sub(r"[^\w\- ]", "", heading.lower()).strip().replace(" ", "-")


@pytest.mark.parametrize("page", ["README.md", "docs/details.md"])
def test_links_inside_the_repository_lead_somewhere(page):
    source = ROOT / page
    for link in re.findall(r"\]\((?!https?:)([^)]+)\)", source.read_text(encoding="utf-8")):
        path, _, anchor = link.partition("#")
        target = source.parent / path if path else source
        assert target.exists(), link
        if anchor:
            headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
            assert anchor in map(_anchor, headings), link
