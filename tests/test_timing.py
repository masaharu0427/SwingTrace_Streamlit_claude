"""Color change at the head's turnaround (run: python -m pytest tests or python tests/test_timing.py)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Sample  # noqa: E402
from trajectory import estimate_timing  # noqa: E402

DATA = Path(__file__).with_name("data") / "2273.csv"


def recorded_path(width=720, height=1280):
    """Head positions copied from SwingTrace Android for 2273.mp4 (behind view, 30 fps)."""
    rows = DATA.read_text().splitlines()[2:]
    path = []
    for row in rows:
        f = row.split(",")
        point = None if not f[3] else (float(f[3]) * width, float(f[4]) * height)
        path.append(Sample(point, "head" if f[1] == "HEAD" else "estimate", f[2] == "1"))
    return path


def test_tip_behind_the_head():
    timing = estimate_timing(recorded_path(), 30.075, 1280, 720)
    # Highest point at frame 81; the head drifts behind the player's head and turns back at 127.
    assert 125 <= timing.split <= 129, timing


def test_direct_turn_keeps_the_top():
    # Up to the top and straight back down: the color changes at the highest point.
    import math
    path = []
    for i in range(60):
        t = i / 59
        y = 1000 - 800 * math.sin(math.pi * t)
        path.append(Sample((360 - 250 * math.sin(math.pi * t), y), "head"))
    path = [Sample((360, 1000), "head")] * 6 + path + [Sample((360, 900), "head")] * 4
    timing = estimate_timing(path, 30, 1280, 720)
    assert abs(timing.split - 35) <= 1, timing


if __name__ == "__main__":
    test_tip_behind_the_head()
    test_direct_turn_keeps_the_top()
    print("color change at the turnaround: OK", estimate_timing(recorded_path(), 30.075, 1280, 720))
