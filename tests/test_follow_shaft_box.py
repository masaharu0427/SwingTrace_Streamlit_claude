"""The line stays with the head through a slow start of the downswing (run: python -m pytest tests).

IMG_3661 (1080x1920, 30 fps), frames 100-260 as detected by SwingTrace Web. Heads named
below were read by eye from the video.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Detection, Sample, _follow_shaft_boxes, estimate_path  # noqa: E402
from trajectory import render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "img_3661_detections.csv"
WIDTH, HEIGHT, FPS, FIRST = 1080, 1920, 30.0, 100


def detections():
    result = []
    for row in DATA.read_text().splitlines()[1:]:
        _, hx, hy, confidence, tx, ty, heads, shafts = row.split(",")
        hits = [hit.split(":") for hit in heads.split()]
        result.append(Detection(
            (int(hx), int(hy)) if hx else None, float(confidence),
            (int(tx), int(ty)) if tx else None,
            tuple(((int(x), int(y)), float(score)) for x, y, score in hits),
            tuple(tuple(map(int, box.split(":"))) for box in shafts.split())))
    return result


def drawn():
    path = estimate_path(detections(), {}, FPS, WIDTH, HEIGHT)
    # 253 is where the head goes behind the player after impact, as estimate_timing finds it.
    return path, render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1, occlusion_end=253 - FIRST)


def test_downswing_does_not_run_ahead_of_the_head():
    path, line = drawn()
    # 233-238 are cut off by the left edge and are joined from both sides.
    assert all(path[i - FIRST].source == "shaft" for i in (231, 232, 239, 240))
    # Before: 300-340 px ahead of the head in these frames.
    for frame, head in {239: (22, 591), 241: (82, 700), 242: (124, 764), 243: (182, 854), 244: (236, 940)}.items():
        assert np.linalg.norm(np.subtract(line[frame - FIRST].point, head)) < 90, frame


def test_mid_backswing_reaches_the_head_not_the_hosel():
    _, line = drawn()
    # Before: 20-45 px off, bending the line towards the player and back.
    for frame, head in {113: (374, 1060), 119: (241, 902), 120: (231, 871), 121: (205, 845)}.items():
        assert np.linalg.norm(np.subtract(line[frame - FIRST].point, head)) < 20, frame


def follow(boxes):
    found = [Detection(None, 0.0, None, (), (box,)) for box in boxes]
    path = [Sample(boxes[0][:2], "head")] + [Sample(None, "missing", True) for _ in boxes[1:]]
    _follow_shaft_boxes(path, found, FPS, WIDTH, HEIGHT, float(np.hypot(WIDTH, HEIGHT)))
    return [sample.source for sample in path[1:]]


def test_stops_where_the_head_leaves_the_picture_or_a_wire_joins():
    assert follow([(20, 400, 300, 700), (0, 410, 250, 680), (15, 420, 260, 690)]) == ["missing", "shaft"]
    assert follow([(40, 400, 300, 700), (0, 380, 600, 900)]) == ["missing"]
    assert follow([(40, 400, 300, 700), (30, 410, 295, 715)]) == ["shaft"]
