"""Turf and trees taken for the club (outdoor video, 720x1280, 30 fps; run: python -m pytest tests).

Detections of SwingTrace Web for every frame. Heads named below were read by eye.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Detection, estimate_path  # noqa: E402
from trajectory import estimate_timing, render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "outdoor_720p_detections.csv"
WIDTH, HEIGHT, FPS = 720, 1280, 30.0


def drawn():
    detections = []
    for row in DATA.read_text().splitlines()[1:]:
        _, hx, hy, confidence, tx, ty, heads, shafts = row.split(",")
        hits = [hit.split(":") for hit in heads.split()]
        detections.append(Detection(
            (int(hx), int(hy)) if hx else None, float(confidence),
            (int(tx), int(ty)) if tx else None,
            tuple(((int(x), int(y)), float(score)) for x, y, score in hits),
            tuple(tuple(map(int, box.split(":"))) for box in shafts.split())))
    path = estimate_path(detections, {}, FPS, WIDTH, HEIGHT)
    timing = estimate_timing(path, FPS, HEIGHT, WIDTH)
    return render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1,
                             occlusion_end=timing.end if timing.occlusion_found else None)


def off(line, heads):
    return {i: round(float(np.linalg.norm(np.subtract(line[i].point, head)))) for i, head in heads.items()}


def test_line_does_not_follow_the_turf():
    errors = off(drawn(), {149: (478, 1000), 150: (465, 970), 151: (457, 928), 154: (404, 834),
                           223: (311, 52), 228: (345, 69), 233: (376, 85)})
    assert max(errors.values()) < 20, errors


def test_backswing_does_not_run_ahead_and_come_back():
    """At 52 the shaft box ran on into the trees, twice as long as at 53."""
    line = drawn()
    errors = off(line, {51: (248, 534), 52: (223, 482), 53: (204, 449), 55: (186, 410)})
    assert max(errors.values()) < 65, errors
    assert all(line[i + 1].point[1] <= line[i].point[1] + 1 for i in range(40, 70))
