"""Pipes and net wires that look like a shaft (MIYU_AID, 720x960, 30 fps; run: python -m pytest tests).

Detections of SwingTrace Web for every frame. Heads named below were read by eye.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion import _track, find_gaps  # noqa: E402
from tracking import Detection, _drop_background_shafts, estimate_path  # noqa: E402
from trajectory import estimate_timing, render_trajectory  # noqa: E402
from video_io import VideoInfo  # noqa: E402

DATA = Path(__file__).with_name("data")
INFO = VideoInfo(30.0, 720, 960, 310)


def detections(name="miyu_aid_detections.csv"):
    result = []
    for row in (DATA / name).read_text().splitlines()[1:]:
        _, hx, hy, confidence, tx, ty, heads, shafts = row.split(",")
        hits = [hit.split(":") for hit in heads.split()]
        result.append(Detection(
            (int(hx), int(hy)) if hx else None, float(confidence),
            (int(tx), int(ty)) if tx else None,
            tuple(((int(x), int(y)), float(score)) for x, y, score in hits),
            tuple(tuple(map(int, box.split(":"))) for box in shafts.split())))
    return result


def off(points, heads):
    return {i: round(float(np.linalg.norm(np.subtract(points[i], head)))) for i, head in heads.items()}


def test_pipes_are_dropped_and_the_club_is_kept():
    kept = _drop_background_shafts(detections(), 1200.0)
    pipe = (142, 341, 331, 512)
    assert not any(np.abs(np.subtract(box, pipe)).max() < 15 for d in kept for box in d.shafts)
    assert (299, 160, 403, 439) in kept[131].shafts
    assert all(kept[i].shaft_tip is not None for i in (0, 60, 100, 125, 135, 156, 240, 285))


def test_line_does_not_jump_to_the_pipe():
    path = estimate_path(detections(), {}, 30.0, 720, 960)
    timing = estimate_timing(path, 30.0, 960, 720)
    line = render_trajectory(path, 30.0, 720, 960, 309, occlusion_end=timing.end)
    # Before: the corner of the pipe at (162, 505).
    assert all(line[i].point[1] < 90 for i in range(246, 283))
    assert all(path[i].point is None or np.linalg.norm(np.subtract(path[i].point, (332, 341))) > 50
               for i in range(208, 213))


def test_head_is_followed_back_from_the_downswing_in_front_of_the_wire():
    path = estimate_path(detections(), {}, 30.0, 720, 960)
    timing = estimate_timing(path, 30.0, 960, 720)
    assert (164, 206) in find_gaps(path, timing.top, timing.end, 30.0)
    streaks = {int(i): [(np.array(s[:2]), np.array(s[2:4]), s[4]) for s in hits]
               for i, hits in json.loads((DATA / "miyu_aid_streaks.json").read_text()).items()}
    found = _track(path, streaks, {}, 164, 206, INFO)
    heads = {194: (377, 262), 196: (350, 223), 198: (332, 198), 200: (311, 181),
             202: (289, 162), 204: (272, 161), 205: (270, 188)}
    assert set(heads) <= set(found), found
    assert max(off(found, heads).values()) < 15, off(found, heads)
