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



def test_top_does_not_follow_a_wire_to_the_edge():
    # 208-212 came from a shaft box merged with a net wire running to the left edge; the
    # head was really near (0.19, 0.26) at 205. Such tips on the edge are no longer used.
    from tracking import at_border, shaft_tip
    import numpy as np
    diagonal = float(np.hypot(WIDTH, HEIGHT))
    path = [Sample(None, "missing", True)
            if s.source == "shaft" and at_border(s.point, (0, 0, WIDTH, HEIGHT), diagonal) else s
            for s in web_path()]
    path[213] = Sample(None, "missing", True)  # interpolated from the edge point
    timing = estimate_timing(path, FPS, HEIGHT, WIDTH)
    drawn = render_trajectory(path, FPS, WIDTH, HEIGHT, len(path) - 1, occlusion_end=timing.end)
    x, y = drawn[205].point
    assert abs(x / WIDTH - 0.19) < 0.04 and abs(y / HEIGHT - 0.26) < 0.03, (x / WIDTH, y / HEIGHT)
    # Coming down: the head arrives low and nearly flat (seen near (0.51, 0.71) at 226),
    # not along a straight steep line from the top.
    x, y = drawn[226].point
    assert abs(x / WIDTH - 0.51) < 0.04 and abs(y / HEIGHT - 0.71) < 0.03, (x / WIDTH, y / HEIGHT)
    # After impact it leaves the ball upwards, not off to the right of the ball.
    assert max(drawn[i].point[0] for i in range(230, 257)) <= path[229].point[0] + 0.01 * WIDTH
    # The color changes where the head turns back from farthest behind the player (219).
    assert 216 <= timing.split <= 221, timing

    # With a shaft box running to the edge and a shorter one, the shorter one gives the tip.
    hand = ((188, 420), 0.9)
    long_box = ((2, 302, 188, 420), 0.6)
    short_box = ((110, 330, 188, 420), 0.5)
    assert shaft_tip([long_box, short_box], [hand], diagonal, (0, 0, WIDTH, HEIGHT)) == (110, 330)


if __name__ == "__main__":
    test_shaft_right_after_impact_still_bridges_the_gap()
    test_top_does_not_follow_a_wire_to_the_edge()
    print("follow-through bridge: OK")
