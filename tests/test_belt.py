"""The belt taken for the club while the head was missed (Video_2025-04-08, 1080x1920, 30 fps).

Heads named below were read by eye (run: python -m pytest tests).
"""
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_background_shafts import detections, off  # noqa: E402
from tracking import _drop_resting_shafts, estimate_path  # noqa: E402
from trajectory import estimate_timing, render_trajectory  # noqa: E402

RECORDED = detections("belt_0408_detections.csv")
HEADS = {52: (362, 1236), 53: (328, 1172), 54: (296, 1094), 55: (254, 1026), 56: (235, 953)}


def test_backswing_is_not_bent_to_the_belt():
    path = estimate_path(RECORDED, {}, 30.0, 1080, 1920)
    timing = estimate_timing(path, 30.0, 1920, 1080)
    line = [s.point for s in render_trajectory(path, 30.0, 1080, 1920, 201, occlusion_end=timing.end)]
    assert max(off(line, HEADS).values()) < 40, off(line, HEADS)  # Before: up to 65 px.
    assert max(off(line, {i: HEADS[i] for i in (53, 54, 55)}).values()) < 25


def test_only_the_belt_is_dropped():
    kept = _drop_resting_shafts(RECORDED, 30.0, 2203.0)
    assert [i for i in range(len(kept)) if kept[i] != RECORDED[i]] == [53, 54, 55, 56]


def test_a_club_that_really_rests_is_kept():
    # At the top the head is where it was before the gap, so the club may well be still.
    still = [replace(d, head=(362, 1236), confidence=0.6) if i in (52, 57) else d
             for i, d in enumerate(RECORDED)]
    kept = _drop_resting_shafts(still, 30.0, 2203.0)
    assert all(kept[i] == still[i] for i in range(53, 57))
