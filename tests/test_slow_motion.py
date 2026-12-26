"""A swing slowed down about three times (Robert_Rock_Slow_Motion_DTL, 1092x1080, 29.97 fps).

Heads named below were read by eye (run: python -m pytest tests).
"""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_background_shafts import detections, off  # noqa: E402
from tracking import Sample, estimate_path  # noqa: E402
from trajectory import estimate_timing, hidden_range, render_trajectory, swing_fps  # noqa: E402

RECORDED = detections("slow_motion_detections.csv")
FPS, WIDTH, HEIGHT = 30000 / 1001, 1092, 1080
BACKSWING = {184: (533, 660), 193: (493, 580), 196: (473, 563), 199: (452, 530), 202: (443, 517),
             205: (422, 483), 208: (403, 457), 211: (395, 437)}


def measure(name, fps, width, height):
    recorded = detections(name)
    return swing_fps(lambda rate: estimate_path(recorded, {}, rate, width, height), fps, height, width)


def drawn(fps):
    path = estimate_path(RECORDED, {}, fps, WIDTH, HEIGHT)
    timing = estimate_timing(path, fps, HEIGHT, WIDTH)
    line = render_trajectory(path, fps, WIDTH, HEIGHT, 837,
                             occlusion_end=timing.end if timing.occlusion_found else None)
    return path, timing, [s.point for s in line]


def test_slow_motion_is_measured_and_normal_speed_is_left_alone():
    assert 80 < measure("slow_motion_detections.csv", FPS, WIDTH, HEIGHT) < 100
    for name in ("belt_0408_detections.csv", "top_1119_detections.csv", "pipe_0414_detections.csv"):
        assert measure(name, 30.0, 1080, 1920) == 30.0, name


def test_backswing_does_not_wave_and_the_club_is_hidden_after_impact():
    assert max(off(drawn(FPS)[2], BACKSWING).values()) > 55  # What it was.
    path, timing, line = drawn(measure("slow_motion_detections.csv", FPS, WIDTH, HEIGHT))
    assert max(off(line, BACKSWING).values()) < 30, off(line, BACKSWING)
    assert all(line[i + 1][1] <= line[i][1] + 1 for i in range(150, 280))  # Always on the way up.
    assert timing.occlusion_found
    assert hidden_range(path, timing.end, 90.0, HEIGHT) == (523, 538)


@pytest.mark.parametrize("y, expected", [(300, (3, 7)), (10, None)])
def test_a_club_above_the_picture_is_not_hidden_by_the_player(y, expected):
    path = [Sample((100, 300), "head")] * 3 + [Sample(None, "missing", True)] * 5 + [Sample((200, y), "head")] * 3
    assert hidden_range(path, 1, 30.0, 1080) == expected
