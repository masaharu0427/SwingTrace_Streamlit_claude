"""The blurred head after impact, next to the flying ball (run: python -m pytest tests).

Streaks of Video_2025-04-14 (1080x1920, 30 fps); heads and balls were read by eye.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from follow import follow, streak_centers  # noqa: E402
from motion import CONFIDENCE  # noqa: E402
from test_background_shafts import DATA, detections, off  # noqa: E402
from tracking import estimate_path  # noqa: E402
from trajectory import estimate_timing, hidden_range, render_trajectory  # noqa: E402
from video_io import VideoInfo  # noqa: E402

INFO = VideoInfo(30.0, 1080, 1920, 301)
HEADS = {156: (753, 1375), 157: (738, 1323), 158: (701, 1252), 159: (667, 1174), 160: (625, 1098),
         161: (578, 1019), 162: (533, 956), 163: (484, 886)}
BALL = {158: (709, 1119), 159: (693, 1035), 160: (680, 972)}


def streaks():
    recorded = json.loads((DATA / "pipe_0414_follow.json").read_text())
    return {int(i): [np.array(p) for p in points] for i, points in recorded.items()}


def test_the_head_is_followed_and_not_the_ball():
    candidates = streaks()
    assert all(min(np.linalg.norm(p - np.array(BALL[i])) for p in candidates[i]) < 25 for i in BALL)
    path = estimate_path(detections("pipe_0414_detections.csv"), {}, 30.0, 1080, 1920)
    found = follow(path, candidates, 154, 170, INFO)
    assert {157, 158, 159, 160, 163} <= set(found), found
    assert max(off(found, {i: HEADS[i] for i in HEADS if i in found}).values()) < 30


def test_the_line_stays_on_the_head_until_the_player_hides_it():
    current = detections("pipe_0414_detections.csv")

    def drawn(used):
        path = estimate_path(used, {}, 30.0, 1080, 1920)
        timing = estimate_timing(path, 30.0, 1920, 1080)
        return hidden_range(path, timing.end, 30.0), [s.point for s in render_trajectory(
            path, 30.0, 1080, 1920, 221, occlusion_end=timing.end)]

    assert max(off(drawn(current)[1], HEADS).values()) > 70  # What it was: inside of the head.
    path = estimate_path(current, {}, 30.0, 1080, 1920)
    for i, p in follow(path, streaks(), 154, 170, INFO).items():
        current[i] = replace(current[i], head=p, confidence=CONFIDENCE,
                             heads=((p, CONFIDENCE),) + current[i].heads)
    hidden, line = drawn(current)
    assert max(off(line, HEADS).values()) < 30, off(line, HEADS)
    assert hidden == (164, 166)  # Dashes only behind the player.


def test_nothing_is_added_when_only_the_ball_is_seen():
    path = estimate_path(detections("pipe_0414_detections.csv"), {}, 30.0, 1080, 1920)
    ball = {i: [np.array((720.0 - 8 * (i - 157), 1218.0 - 80 * (i - 157)))] for i in range(157, 165)}
    assert follow(path, ball, 154, 170, INFO) == {}


def test_folds_of_the_clothes_are_not_streaks():
    solid = np.zeros((600, 600), np.uint8)
    solid[100:160, 100:130] = 255                     # Alone in front of the background.
    solid[400:460, 400:430] = 255
    mask = solid.copy()
    mask[330:530:8, 330:500] = 255                    # Movement all around the second one.
    mask[331:530:8, 330:500] = 255
    centers = streak_centers(mask, solid, 1.0)
    assert len(centers) == 1 and np.linalg.norm(centers[0] - (114.5, 129.5)) < 2
