from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from openset.detectors import available, create
from openset.reporting import tables
from openset.reporting.animations import Scene, film
from openset.reporting.terrain import Camera, Terrain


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
    rest: int = 2
    move: int = 3
    final_rest: int = 1
    stops: int = 3

    def draw(self, figure, moment, turn):
        figure.add_axes((0, 0, 1, 1), xlim=(0, 3)).axvline(moment.stop + moment.share)


def test_a_film_visits_every_stop_and_never_jumps(tmp_path):
    scene = Blink()
    places = [moment.stop + moment.share for moment in scene.moments()]
    assert places == sorted(places)
    assert set(range(3)) <= set(places)
    assert max(np.diff(places)) < 0.5

    film(scene, tmp_path / "blink.gif", jobs=1)
    with Image.open(tmp_path / "blink.gif") as gif:
        assert gif.size == (960, 540)
        assert gif.info["loop"] == 0  # plays forever
        assert gif.n_frames > 3
