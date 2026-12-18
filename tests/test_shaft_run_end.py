"""A run that ends on a shaft tip is not pinned there (run: python -m pytest tests).

Golf_FaceOn_RH 720p (720x1280, 29.97 fps), frames 80-139 as detected by SwingTrace Web.
The head is lost after 108, and 108 itself is only a shaft tip, beside the head. As a fixed
end of the fit it pulled the line into a dent before it turned up to the top.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Detection, estimate_path  # noqa: E402
from trajectory import render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "faceon_rh_720p_detections.csv"
WIDTH, HEIGHT, FPS = 720, 1280, 29.97
FIRST = 80


def detections():
    result = []
    for row in DATA.read_text().splitlines()[1:]:
        _, hx, hy, confidence, tx, ty = row.split(",")
        head = (int(hx), int(hy)) if hx else None
        tip = (int(tx), int(ty)) if tx else None
        score = float(confidence)
        result.append(Detection(head, score, tip, ((head, score),) if head else ()))
    return result


def test_no_dent_where_the_head_is_lost():
    path = estimate_path(detections(), {}, FPS, WIDTH, HEIGHT)
    assert path[108 - FIRST].source == "shaft" and path[109 - FIRST].point is None
    drawn = render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1)
    # 105-110 stay on the line from 104 to 111 (before: up to 16 px below it, a dent at 108).
    a, b = (np.asarray(drawn[i - FIRST].point, dtype=float) for i in (104, 111))
    normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
    off = [abs(float((np.asarray(drawn[i - FIRST].point) - a) @ normal)) for i in range(105, 111)]
    assert max(off) < 6, off

if __name__ == "__main__":
    test_no_dent_where_the_head_is_lost()
    print("no dent at a shaft-tip run end: OK")
