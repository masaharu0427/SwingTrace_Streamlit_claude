"""Dashes where the player hides the club after impact (run: python -m pytest tests)."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Sample  # noqa: E402
from trajectory import hidden_range  # noqa: E402
from video_io import Trail, TrailStyle  # noqa: E402

HEAD, GONE = Sample((1, 1), "head"), Sample(None, "missing", True)


def test_only_the_gap_after_impact_that_is_seen_again():
    path = [HEAD] * 5 + [GONE] * 6 + [HEAD] * 10 + [GONE] * 8 + [HEAD] * 5
    assert hidden_range(path, 19, 30.0) == (21, 28)   # not the gap before impact
    assert hidden_range(path[:29], 19, 30.0) is None  # the club never comes back
    assert hidden_range([HEAD] * 20 + [GONE] * 2 + [HEAD] * 9, 19, 30.0) is None  # too short to be hidden
    assert hidden_range([HEAD] * 60 + [GONE] * 8 + [HEAD] * 5, 19, 30.0) is None  # long after impact


def drawn(dashed, hidden=(4, 9)):
    """A line across the picture that speeds up; returns which columns have color."""
    x = np.r_[20, 30, 60, 100, 150, 215, 300, 400, 510, 620, 710, 780]
    path = [Sample((int(v), 100), "head") for v in x]
    trail = Trail(path, 800, 200, None, 11, TrailStyle(thickness=30, dashed=dashed), hidden)
    for index in range(12):
        trail.extend(index)
    return trail.masks[0][100] > 127


def lengths(row):
    edges = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
    return np.diff(edges)[1::2], np.diff(edges)[::2]


def test_dashes_are_even_and_only_in_the_hidden_part():
    assert drawn(False)[20:780].all()
    row = drawn(True)
    assert row[20:100].all() and row[715:780].all()
    spaces, dashes = lengths(row[100:710])
    assert len(spaces) >= 6
    # The first and last ones are cut where the hidden part begins and ends.
    assert np.ptp(spaces[1:-1]) <= 2 and np.ptp(dashes[1:-1]) <= 2


def test_everything_is_solid_when_the_drawing_stops_before_the_club_returns():
    assert drawn(True, (4, 11))[20:780].all()
