"""Head above the picture, and the tip jumping to the grip (run: python -m pytest tests).

Golf_FaceOn_RH_1797507544125 (1080x1920, 29.97 fps), frames 0-235 as detected by SwingTrace
Web. Heads named below were read by eye from the video.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Detection, estimate_path  # noqa: E402
from trajectory import estimate_timing, render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "faceon_rh_1797507544125_detections.csv"
WIDTH, HEIGHT, FPS = 1080, 1920, 29.97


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
    timing = estimate_timing(path, FPS, HEIGHT, WIDTH)
    return path, timing, render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1,
                                           occlusion_end=timing.end)


def test_line_leaves_the_picture_instead_of_following_its_edge():
    path, _, line = drawn()
    assert all(path[i].point is None for i in range(125, 137))
    assert all(line[i].point[1] < 0 for i in range(125, 136))


def test_backswing_has_no_dent_where_the_shaft_is_followed():
    _, _, line = drawn()
    # Before: 90-110 px off at 116-122. At 114-118 nothing is detected, so the speed is a guess.
    for frame, head in {114: (333, 657), 116: (263, 508), 118: (182, 349), 120: (120, 210), 122: (87, 98)}.items():
        assert np.linalg.norm(np.subtract(line[frame].point, head)) < 70, frame


def test_tip_stays_at_the_head_end_at_the_top():
    path, timing, _ = drawn()
    # The grip is near (456, 438), the head end near (590, 575).
    assert all(path[i].point[0] > 540 for i in range(155, 177))
    assert 157 <= timing.split <= 176, timing


def test_downswing_does_not_run_ahead_of_the_head():
    _, _, line = drawn()
    # Before: 280 and 430 px ahead at 188 and 190.
    for frame, head in {186: (225, 326), 188: (205, 390), 190: (285, 600), 192: (610, 1100)}.items():
        assert np.linalg.norm(np.subtract(line[frame].point, head)) < 130, frame
