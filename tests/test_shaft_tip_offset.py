"""Shaft tips moved onto the head center (run: python -m pytest tests).

Golf_FaceOn_RH (1080x1920, 29.97 fps), frames 60-94 as detected by SwingTrace Web. The head
blurs at 71-78 and only the shaft tip (the hosel) is found, 30-40 px inside the head; the
line ran along the hosel and bent back at 70 and 80 (an S in the backswing).
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Detection, estimate_path  # noqa: E402

DATA = Path(__file__).with_name("data") / "faceon_rh_detections.csv"
WIDTH, HEIGHT, FPS = 1080, 1920, 29.97


def detections():
    result = []
    for row in DATA.read_text().splitlines()[1:]:
        _, hx, hy, confidence, tx, ty = row.split(",")
        head = (int(hx), int(hy)) if hx else None
        tip = (int(tx), int(ty)) if tx else None
        score = float(confidence)
        result.append(Detection(head, score, tip, ((head, score),) if head else ()))
    return result


def test_tips_follow_the_head_not_the_hosel():
    path = estimate_path(detections(), {}, FPS, WIDTH, HEIGHT)
    first = 60
    assert [path[i - first].source for i in range(71, 79)] == ["shaft"] * 8
    # Seen in the video: the head is about 30 px right of and 20 px above the tip here.
    assert np.allclose(np.subtract(path[75 - first].point, (610, 1367)), (31, -26), atol=6)
    # No S-bend: 71-78 stay near the line between the heads seen at 70 and 80
    # (before: 34-49 px to the inside along the hosel).
    a, b = (np.asarray(path[i - first].point, dtype=float) for i in (70, 80))
    normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
    off = [abs(float((np.asarray(path[i - first].point) - a) @ normal)) for i in range(71, 79)]
    assert max(off) < 15, off

if __name__ == "__main__":
    test_tips_follow_the_head_not_the_hosel()
    print("shaft tips moved onto the head: OK")
