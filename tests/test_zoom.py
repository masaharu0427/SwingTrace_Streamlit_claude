"""The head around the top, looked for again in a turned picture (run: python -m pytest tests).

Heads of Video_2025-04-14 named below were read by eye at the middle of the face.
"""
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_background_shafts import detections, off  # noqa: E402
from tracking import estimate_path, make_detection  # noqa: E402
from trajectory import estimate_timing, render_trajectory  # noqa: E402
import zoom  # noqa: E402

FACE = {111: (398, 372), 114: (414, 416), 117: (427, 450), 120: (437, 477), 124: (448, 503),
        127: (449, 510), 130: (443, 508), 133: (427, 494), 136: (395, 462), 138: (362, 430)}


class Turned:
    """Finds a white square only when it stands on its corner, that is, turned by 45 degrees."""
    def __init__(self):
        self.calls = 0

    def infer(self, frames, size, offset=(0, 0)):
        self.calls += 1
        mask = (frames[0].min(axis=2) > 200).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        heads = ()
        if len(xs):
            (x, y), _, angle = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
            if abs(angle % 90 - 45) < 15:
                heads = (((round(x), round(y)), 0.6),)
        return [make_detection(heads, None)]


def encoded(center):
    frame = np.zeros((1920, 1080, 3), np.uint8)
    x, y = center
    cv2.rectangle(frame, (x - 12, y - 12), (x + 12, y + 12), (255, 255, 255), -1)
    return cv2.imencode(".jpg", frame)[1]


def test_positions_are_turned_back_and_followed_around_the_top():
    detector = Turned()
    heads = {i: (round(400 + 50 * np.sin(i / 20 * np.pi)), 400 + 6 * i if i <= 10 else 520 - 6 * i)
             for i in range(21)}
    frames = {i: encoded(p) for i, p in heads.items() if 0 < i < 20}
    found = zoom._follow(lambda i, center, view: zoom._look(detector, frames[i], center, view),
                         heads[0], heads[20], 0, 20, 2203.0, set(frames))
    assert set(found) == set(range(1, 20))
    assert max(np.linalg.norm(np.subtract(found[i][0], heads[i])) for i in found) < 4
    assert detector.calls < 25  # The angle that worked is tried first.


def test_it_gives_up_quickly_where_nothing_is_found():
    calls = []
    assert zoom._follow(lambda *a: calls.append(a) or [], (400, 400), (450, 450), 0, 40, 2203.0,
                        set(range(1, 40))) == {}
    assert len(calls) <= 28


def test_the_line_goes_around_the_top_on_the_face_and_not_on_the_hosel():
    current = detections("pipe_0414_detections.csv")

    def line(found):
        used = [replace(d, head=found[i], confidence=0.5) if i in found else d
                for i, d in enumerate(current)]
        path = estimate_path(used, {}, 30.0, 1080, 1920)
        timing = estimate_timing(path, 30.0, 1920, 1080)
        return timing, [s.point for s in render_trajectory(path, 30.0, 1080, 1920, 221,
                                                           occlusion_end=timing.end)]

    assert max(off(line({})[1], FACE).values()) > 35  # What it was: beside the face.
    timing, drawn = line(FACE)
    assert max(off(drawn, FACE).values()) < 10, off(drawn, FACE)
    assert 124 <= timing.split <= 130, timing  # The color changes where the head turns back.


def test_the_middle_of_the_gap_is_searched_when_its_sides_are_not_found():
    # Video_2026-11-19: nothing beside the gap, but the head is clear where it turns back.
    heads = {i: (round(471 + 92 * np.sin((i - 95) / 34 * np.pi)), round(500 + 141 * np.sin((i - 95) / 34 * np.pi)))
             for i in range(95, 124)}

    def look(index, center, view):
        near = np.linalg.norm(np.subtract(heads[index], center)) < 0.17 * 1080
        return [(heads[index], 0.7)] if 98 <= index <= 119 and near and view == zoom.VIEWS[0] else []

    found = zoom._follow(look, heads[95], heads[123], 95, 123, 2203.0, set(range(96, 123)))
    assert set(found) >= set(range(99, 119)), sorted(found)


def test_no_loop_where_the_club_turns_back():
    # Video_2026-11-19: heads read by eye. The line used to make a small loop beside the hosel.
    top = {98: (500, 543), 102: (532, 593), 106: (554, 628), 110: (562, 636), 114: (561, 636),
           118: (546, 617), 121: (516, 587)}
    current = [replace(d, head=top[i], confidence=0.5) if i in top else d
               for i, d in enumerate(detections("top_1119_detections.csv"))]
    path = estimate_path(current, {}, 30.0, 1080, 1920)
    timing = estimate_timing(path, 30.0, 1920, 1080)
    drawn = [s.point for s in render_trajectory(path, 30.0, 1080, 1920, 208, occlusion_end=timing.end)]
    assert max(off(drawn, top).values()) < 12, off(drawn, top)
    assert 108 <= timing.split <= 116, timing
