"""2503.mp4 (behind view), track exported by SwingTrace Android 1.0.42 (run: python -m pytest tests).

The head leaves the top of the picture at the top and in the finish, and after the top it
drops far behind the player's head (129-142) before turning back.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Sample  # noqa: E402
from trajectory import curve_segments, estimate_timing, render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "2503.csv"
WIDTH, HEIGHT, FPS = 720, 1280, 29.966
SOURCES = {"HEAD": "head", "SHAFT": "shaft", "ESTIMATE": "interpolated"}


def android_path():
    path = []
    for row in DATA.read_text().splitlines()[2:]:
        if not row:
            continue
        _, kind, review, x, y, *_ = row.split(",")
        point = None if not x else (round(float(x) * WIDTH), round(float(y) * HEIGHT))
        path.append(Sample(point, SOURCES.get(kind, "missing") if point else "missing", review == "1"))
    return path


def test_color_changes_at_the_deep_turnaround():
    # It changed at 117, on the way to the turnaround; it was set to 141 by hand.
    timing = estimate_timing(android_path(), FPS, HEIGHT, WIDTH)
    assert 128 <= timing.split <= 143, timing


def test_line_leaves_the_picture_instead_of_running_along_the_edge():
    path = android_path()
    drawn = render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1)
    assert min(drawn[i].point[1] for i in range(94, 106)) < 0
    curves = curve_segments(drawn, len(path) - 1, WIDTH, HEIGHT)
    assert curves[99][:, 1].max() < 0  # in 1/16 px: wholly above the picture


if __name__ == "__main__":
    test_color_changes_at_the_deep_turnaround()
    test_line_leaves_the_picture_instead_of_running_along_the_edge()
    print("2503.mp4: OK")
