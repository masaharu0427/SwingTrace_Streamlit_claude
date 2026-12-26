"""Bends in miyu.mp4 (1080x1920, 29.97 fps; run: python -m pytest tests).

Detections of SwingTrace Web for every frame. Heads named below were read by eye.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_head_outside_and_grip_end as recorded  # noqa: E402
from motion import _track  # noqa: E402
from tracking import Sample  # noqa: E402
from video_io import VideoInfo  # noqa: E402


def drawn():
    before = recorded.DATA
    recorded.DATA = before.with_name("miyu_detections.csv")
    try:
        return recorded.drawn()
    finally:
        recorded.DATA = before


def off(line, heads):
    return {i: round(float(np.linalg.norm(np.subtract(line[i].point, head)))) for i, head in heads.items()}


def test_backswing_is_not_pulled_to_the_hands():
    """The tip at 128 was at the hands: the line was 80-290 px off at 120-127."""
    _, _, line = drawn()
    errors = off(line, {110: (618, 1445), 114: (514, 1328), 117: (450, 1207), 120: (374, 1087),
                        123: (299, 953), 125: (249, 858), 127: (198, 771)})
    assert max(errors.values()) < 35, errors


def test_follow_through_has_no_corner_after_the_ball():
    _, _, line = drawn()
    errors = off(line, {211: (818, 1490), 214: (724, 1343), 217: (636, 1150), 219: (573, 1045)})
    assert max(errors.values()) < 45, errors
    steps = np.diff([line[i].point for i in range(209, 220)], axis=0).astype(float)
    turns = np.abs(np.diff(np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))))
    assert np.degrees(turns).max() < 15, np.degrees(turns).round()


def test_slow_head_at_the_top_keeps_the_shaft_tip():
    """Frames 153-155: what differs between frames lay 50 px down the shaft."""
    path = [Sample((91, 269), "head"), Sample((98, 271), "head"),
            *[Sample(None, "missing", True)] * 3, Sample((168, 331), "head")]
    streaks = {2: [(np.array([100., 270.]), np.array([124., 305.]), 0.0)],
               3: [(np.array([110., 280.]), np.array([134., 313.]), 0.0)],
               4: [(np.array([125., 300.]), np.array([153., 337.]), 0.0)]}
    tips = {2: (97, 275), 3: (96, 262), 4: (106, 269)}
    assert _track(path, streaks, tips, 1, 5, VideoInfo(29.97, 1080, 1920, 6)) == {}
