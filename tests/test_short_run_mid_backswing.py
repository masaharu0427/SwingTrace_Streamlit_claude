"""A few detections between two gaps mid-backswing (Robert Rock, run: python -m pytest tests).

The head was lost at 92-98 and 102-106 (behind the hands, then blurred over the sweater) and
seen at 99-101 only. Drawn alone through those three points, the line bent into an S there.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Sample  # noqa: E402
from trajectory import render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "robert_rock.csv"
WIDTH, HEIGHT, FPS = 1092, 1080, 29.97


def web_path():
    path = []
    for row in DATA.read_text().splitlines()[2:]:
        if not row:
            continue
        _, kind, review, x, y = row.split(",")
        point = None if not x else (round(float(x) * WIDTH), round(float(y) * HEIGHT))
        path.append(Sample(point, kind, review == "1"))
    return path


def test_mid_backswing_stays_straight_through_a_short_run():
    path = web_path()
    drawn = render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1)
    points = np.asarray([drawn[i].point for i in range(91, 108)], dtype=float)
    steps = np.diff(points, axis=0)
    angles = np.degrees(np.arctan2(steps[:, 1], steps[:, 0]))
    # The head moves up and to the left at a steady angle; it does not wiggle sideways.
    assert np.ptp(angles) < 8, angles.round(1)
