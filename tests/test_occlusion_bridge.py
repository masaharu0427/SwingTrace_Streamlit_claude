"""Follow-through drawn across the head hidden after impact (run: python -m pytest tests)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import Sample  # noqa: E402
from trajectory import estimate_timing, render_trajectory  # noqa: E402

DATA = Path(__file__).with_name("data") / "genki1.csv"
WIDTH, HEIGHT, FPS = 720, 1280, 30.0


def web_path():
    """Path exported by SwingTrace Web for げんき1.mp4 (behind view, 30 fps)."""
    path = []
    for row in DATA.read_text().splitlines()[2:]:
        _, kind, review, x, y = row.split(",")
        point = None if not x else (round(float(x) * WIDTH), round(float(y) * HEIGHT))
        path.append(Sample(point, kind, review == "1"))
    return path


def test_shaft_right_after_impact_still_bridges_the_gap():
    # The head is last seen at 229 (ball), a shaft estimate follows at 230, then the head
    # is hidden until 255. The follow-through must not swing below and past the ball.
    path = web_path()
    timing = estimate_timing(path, FPS, HEIGHT, WIDTH)
    assert timing.occlusion_found and timing.end == 229, timing
    drawn = render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1, occlusion_end=timing.end)
    ball_y = path[229].point[1]
    lowest = max(drawn[i].point[1] for i in range(230, 257))
    assert lowest <= ball_y + 0.02 * HEIGHT, lowest


if __name__ == "__main__":
    test_shaft_right_after_impact_still_bridges_the_gap()
    print("follow-through bridge: OK")
