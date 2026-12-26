"""A pipe taken for the club while the head is not detected (Video_2025-04-14, 1080x1920, 30 fps).

Heads named below were read by eye (run: python -m pytest tests).
"""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion import CONFIDENCE, _track  # noqa: E402
from test_background_shafts import DATA, detections, off  # noqa: E402
from tracking import _drop_background_shafts, estimate_path  # noqa: E402
from trajectory import estimate_timing, hidden_range, render_trajectory  # noqa: E402
from video_io import VideoInfo  # noqa: E402

INFO = VideoInfo(30.0, 1080, 1920, 301)
RECORDED = detections("pipe_0414_detections.csv")


def drawn(found):
    current = list(RECORDED)
    for i, p in found.items():
        current[i] = replace(current[i], head=p, confidence=CONFIDENCE,
                             heads=current[i].heads + ((p, CONFIDENCE),))
    path = estimate_path(current, {}, 30.0, 1080, 1920)
    timing = estimate_timing(path, 30.0, 1920, 1080)
    return path, timing, [s.point for s in render_trajectory(path, 30.0, 1080, 1920, 221,
                                                             occlusion_end=timing.end)]


def test_the_pipe_is_dropped_also_where_the_hands_hide_part_of_it():
    kept = _drop_background_shafts(RECORDED, 2203.0)
    assert not any(kept[i].shaft_tip for i in range(56, 70))
    assert not any(abs(box[2] - 625) < 15 and abs(box[3] - 1414) < 15 for i in range(158, 178)
                   for box in kept[i].shafts)
    assert all(kept[i].shaft_tip == RECORDED[i].shaft_tip for i in (*range(0, 54), 72, 144, 156, 175))


def test_takeaway_follows_the_head_and_not_the_pipe():
    line = drawn({})[2]
    heads = {57: (645, 1270), 60: (567, 1120), 63: (513, 945), 66: (400, 726), 69: (310, 510)}
    assert max(off(line, heads).values()) < 40, off(line, heads)


def test_downswing_streak_is_followed_and_not_the_trousers():
    path = estimate_path(RECORDED, {}, 30.0, 1080, 1920)
    streaks = {int(i): [(np.array(s[:2]), np.array(s[2:4]), s[4]) for s in hits]
               for i, hits in json.loads((DATA / "pipe_0414_streaks.json").read_text()).items()}
    found = _track(path, streaks, {}, 147, 154, INFO)
    assert set(found) == set(range(148, 154))
    assert found[151] == (540, 1159) or off(found, {151: (540, 1159)})[151] < 5  # Not (416, 1078).
    found[147] = path[147].point  # As fill_blurred_heads keeps it.
    line = drawn(found)[2]
    heads = {145: (172, 314), 146: (159, 344), 148: (180, 475), 149: (237, 620), 151: (494, 1077)}
    assert max(off(line, heads).values()) < 35, off(line, heads)


def test_follow_uses_the_shaft_as_soon_as_it_comes_out():
    path, timing, line = drawn({})
    assert hidden_range(path, timing.end, 30.0) == (157, 169)
    tips = {i: RECORDED[i].shaft_tip for i in (173, 174, 175, 176)}
    assert max(off(line, tips).values()) < 25, off(line, tips)  # Before: up to 80 px late.
