"""Blurred heads found from motion (run: python -m pytest tests)."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_head_outside_and_grip_end as recorded  # noqa: E402
from motion import MAX_CLUTTER, _frame_streaks, _track  # noqa: E402
from tracking import Sample  # noqa: E402
from video_io import VideoInfo  # noqa: E402

INFO = VideoInfo(30.0, 1080, 1920, 9)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def frame(head, seed):
    """A noisy dark net with a player whose jacket creases move, and a pale club streak."""
    noise = np.random.default_rng(seed)
    image = noise.integers(20, 30, (1920, 1080, 3), dtype=np.uint8)
    cv2.rectangle(image, (450, 600), (700, 1100), (200, 200, 200), -1)
    for y in range(620, 1080, 24):
        cv2.line(image, (455, y + seed * 5 % 24), (695, y + seed * 5 % 24), (120, 120, 120), 9)
    if head is not None:
        cv2.line(image, head, (460, 700), (110, 110, 110), 14)
        cv2.circle(image, head, 24, (190, 190, 190), -1)
    return image


def test_follows_the_streak_and_stops_at_the_player():
    heads = [(300 - 30 * i, 300 + 14 * i * i + 40 * i) for i in range(6)] + [(200, 1050)] + [(560, 900), (800, 1300)]
    frames = [frame(head, i) for i, head in enumerate(heads)]
    streaks = {i: _frame_streaks(frames[i - 1], frames[i], frames[i + 1], KERNEL, 1.0) for i in range(1, 8)}
    path = [Sample(heads[0], "head"), *[Sample(None, "missing", True)] * 7, Sample(heads[8], "head")]
    found = _track(path, streaks, {}, 0, 8, INFO)
    assert {1, 2, 3, 4, 5, 6} <= set(found), found
    assert all(np.linalg.norm(np.subtract(found[i], heads[i])) < 30 for i in range(1, 7)), found
    assert 7 not in found  # over the jacket
    assert MAX_CLUTTER < 0.1


def test_line_runs_through_the_blurred_head():
    before = recorded.DATA
    recorded.DATA = before.with_name("faceon_rh_1797507544125_motion.csv")
    try:
        _, timing, line = recorded.drawn()
    finally:
        recorded.DATA = before
    # Read by eye. From both sides alone the line was 87 px and 116 px off at 188 and 190.
    for index, head in {186: (225, 326), 188: (205, 390), 190: (285, 600), 192: (610, 1100)}.items():
        assert np.linalg.norm(np.subtract(line[index].point, head)) < 55, index
    # The head hidden behind the player at 191 is not the end of the downswing.
    assert timing.end == 195, timing


def test_legs_followed_from_the_ball_do_not_cancel_the_head():
    """Streaks as found with OpenCV 4.11, the version on the Space, where 188-190 were lost."""
    recorded_streaks = json.loads((Path(__file__).with_name("data")
                                   / "faceon_rh_1797507544125_streaks.json").read_text())
    streaks = {int(i): [(np.array(s[:2]), np.array(s[2:4]), s[4]) for s in hits]
               for i, hits in recorded_streaks.items()}
    path = [Sample(None, "missing", True) for _ in range(196)]
    path[184], path[185] = Sample((305, 340), "head"), Sample((267, 321), "head")
    path[195] = Sample((801, 1393), "head")
    found = _track(path, streaks, {193: (736, 1309)}, 185, 195, INFO)
    for index, head in {186: (225, 326), 188: (205, 390), 189: (215, 440), 190: (285, 600)}.items():
        assert index in found, found
        assert np.linalg.norm(np.subtract(found[index], head)) < 60, found
