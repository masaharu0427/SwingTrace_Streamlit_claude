"""Downswing reaching the ball when it is not seen near impact (run: python -m pytest tests)."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Sample  # noqa: E402
from trajectory import estimate_timing, render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "faceon_rh.csv"
WIDTH, HEIGHT, FPS = 1080, 1920, 29.97
# Head positions read from the video (Golf_FaceOn_RH, right-handed, from behind at an angle).
SEEN = {104: (0.20, 0.26), 106: (0.20, 0.29), 107: (0.22, 0.34), 108: (0.26, 0.40),
        111: (0.64, 0.75), 112: (0.68, 0.77)}


def web_path():
    path = []
    for row in DATA.read_text().splitlines()[2:]:
        _, kind, review, x, y = row.split(",")
        point = None if not x else (round(float(x) * WIDTH), round(float(y) * HEIGHT))
        path.append(Sample(point, kind, review == "1"))
    return path


def drawn():
    path = web_path()
    timing = estimate_timing(path, FPS, HEIGHT, WIDTH)
    return path, render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1,
                                   occlusion_end=timing.end if timing.occlusion_found else None)


def test_downswing_lags_at_the_top_instead_of_cutting_across():
    # 103-112 are not detected. The head drops on the player's right side and swings out
    # late; a straight line from the top to the ball passed 60-70 px inside it.
    _, rendered = drawn()
    line = np.asarray([s.point for s in rendered[100:116]], dtype=float)
    for frame, (x, y) in SEEN.items():
        seen = np.array([x * WIDTH, y * HEIGHT])
        a, b = line[:-1], line[1:]
        t = np.clip(((seen - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
        gap = np.min(np.linalg.norm(a + t[:, None] * (b - a) - seen, axis=1))
        assert gap < 40, (frame, gap)


def test_line_reaches_the_ball():
    # 113 is just short of the ball, and the ball is gone in 114 (only a shaft estimate).
    path, rendered = drawn()
    address = np.median([path[i].point for i in range(5)], axis=0)
    assert np.linalg.norm(np.asarray(rendered[114].point) - address) < 3
    assert rendered[113].point == path[113].point or np.linalg.norm(
        np.asarray(rendered[113].point) - path[113].point) < 0.02 * WIDTH
