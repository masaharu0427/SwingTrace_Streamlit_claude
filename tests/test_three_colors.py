"""Backswing, downswing and follow-through colors (run: python -m pytest tests)."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Sample  # noqa: E402
from trajectory import lowest_frame  # noqa: E402
from video_io import Trail, TrailStyle  # noqa: E402

HEIGHTS = [900, 700, 400, 200, 150, 200, 400, 700, 880, 905, 700, 400, 150, 500, 950, 950]


def test_the_follow_starts_at_the_lowest_point_not_where_the_club_is_put_down():
    path = [Sample((100, y), "head") for y in HEIGHTS]
    assert lowest_frame(path, 8, 4, 10.0) == 9
    assert lowest_frame(path, None, 4, 10.0) is None
    assert lowest_frame(path, 8, None, 10.0) is None


def phases(split, impact):
    path = [Sample((20 + 50 * i, 100), "head") for i in range(12)]
    trail = Trail(path, 640, 200, split, 11, TrailStyle(thickness=30), None, impact)
    return [trail.phase(i) for i in range(12)]


def test_each_part_has_its_own_color():
    assert phases(3, 7) == [0] * 4 + [1] * 4 + [2] * 4
    assert phases(3, None) == [0] * 4 + [1] * 8
    assert phases(None, None) == [0] * 12
    blue, red, yellow = TrailStyle().colors_bgr()
    assert np.argmax(blue) == 0 and np.argmax(red) == 2 and min(yellow[1:]) > 200 > yellow[0]
