"""Estimate swing landmarks and prepare a continuous, editable overlay."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from tracking import Point, Sample


@dataclass(frozen=True)
class Timing:
    split: int | None
    end: int
    occlusion_found: bool
    top: int | None = None
    impact: int | None = None  # About where the head is back at the ball; see lowest_frame.


def estimate_timing(path: list[Sample], fps: float, height: int, width: int | None = None) -> Timing:
    valid = np.array([i for i, sample in enumerate(path) if sample.point is not None], dtype=int)
    fallback = Timing(None, int(valid[-1]) if len(valid) else len(path) - 1, False)
    if len(valid) < 5:
        return fallback

    first = int(valid[0])
    times = np.arange(first, int(valid[-1]) + 1)
    sigma = max(0.7, fps * 0.035)
    y = gaussian_filter1d(np.interp(times, valid, [path[i].point[1] for i in valid]), sigma, mode="nearest")
    x = gaussian_filter1d(np.interp(times, valid, [path[i].point[0] for i in valid]), sigma, mode="nearest")
    width = width or round(height * 9 / 16)
    address = float(np.median(y[:max(3, round(fps * 0.16))]))
    tops, _ = find_peaks(-y, prominence=height * 0.13)
    for top in tops:
        lift = address - y[top]
        if lift < height * 0.16:
            continue
        descent = np.flatnonzero(y[top + 1:] >= y[top] + 0.78 * lift)
        if not len(descent):
            continue
        impact = top + 1 + int(descent[0])
        if (not np.any(np.abs(valid - (top + first)) <= max(1, round(fps * 0.08)))
                and not _above_picture(path, valid, top + first, height)):
            continue
        split = first + find_turnaround(x / width, y / height, int(top), impact, lift / height, fps)
        near_impact = np.flatnonzero(y[impact:] >= y[top] + 0.90 * lift)
        impact_frame = int(first + impact + (near_impact[0] if len(near_impact) else 0))
        end = find_occlusion_end(path, impact_frame, split, fps, lowest=y[top] + 0.60 * lift)
        return Timing(split, end if end is not None else fallback.end, end is not None, first + int(top),
                      impact_frame)
    return fallback


SWING_SECONDS = 2.2  # From the highest point of the backswing to impact, in the videos measured.


def swing_fps(path_at, fps: float, height: int, width: int) -> float:
    """Frames per second of the swing itself, which a slow-motion video shows more slowly.

    All time limits here and in the tracking are for a swing at normal speed. In a video slowed
    down three times the club was hidden behind the player for longer than they allow, and the
    line bent at every small error (Robert_Rock_Slow_Motion_DTL). ``path_at`` gives the path for
    a frame rate.
    """
    timing = estimate_timing(path_at(fps), fps, height, width)
    if timing.top is None or timing.impact is None:
        return fps
    slower = (timing.impact - timing.top) / (SWING_SECONDS * fps)
    return fps * min(slower, 8.0) if slower >= 1.8 else fps


def lowest_frame(path: list[Sample], impact: int | None, split: int | None, fps: float) -> int | None:
    """Frame where the drawn line reaches the ball: its lowest point around the impact.

    The follow-through color starts there, so the color changes where the line turns up again.
    """
    if impact is None or split is None:
        return None
    first = max(split + 1, impact - round(0.10 * fps))
    frames = [i for i in range(first, min(len(path), impact + round(0.25 * fps) + 1))
              if path[i].point is not None]
    return max(frames, key=lambda i: path[i].point[1], default=None)


def _above_picture(path: list[Sample], valid: np.ndarray, top: int, height: int) -> bool:
    """No position near the top, because the head left through the upper edge and came back."""
    before, after = valid[valid < top], valid[valid > top]
    return bool(len(before) and len(after)
                and max(path[before[-1]].point[1], path[after[0]].point[1]) < 0.05 * height)


def find_turnaround(x: np.ndarray, y: np.ndarray, top: int, impact: int, lift: float, fps: float) -> int:
    """Frame where the color changes: where the head turns back, not only its highest point.

    Coordinates are normalized to the frame (0 to 1). This matches SwingTrace Android 1.0.43.
    Seen from behind, the head often drifts behind the player's head after its highest
    point, slowly and for over a second in some swings, and turns back from a sharp tip.
    """
    tip = _back_tip(x, y, top, impact - 1, lift)
    if tip < 0:
        tip = _behind_tip(x, y, top, impact - 1, lift)
    return tip if tip >= 0 else _sideways(x, y, top, impact, lift, fps)


def _behind_tip(x: np.ndarray, y: np.ndarray, top: int, limit: int, lift: float) -> int:
    # When the top is very high (club pointing up early), the downswing also moves away from
    # it, so the farthest point is not a turnaround. Use the point farthest behind the player,
    # on the side away from where the head comes down, if the head clearly went there.
    side = float(np.sign(x[top] - x[limit]))
    if not side:
        return -1
    best = -1
    for i in range(top + 1, min(limit, len(y) - 1) + 1):
        if y[i] - y[top] > 0.35 * lift:
            break
        if best < 0 or side * x[i] > side * x[best]:
            best = i
    return best if best >= 0 and side * (x[best] - x[top]) >= 0.04 else -1


def _back_tip(x: np.ndarray, y: np.ndarray, top: int, limit: int, lift: float) -> int:
    # Follow the head while it moves away from the top; it turns back once it is clearly
    # away from that farthest point without getting farther from the top.
    tip, reach = -1, 0.0
    for i in range(top + 1, min(limit, len(y) - 1) + 1):
        # The head can drop far behind the player's head before it turns back (2503.mp4: about
        # 42% of the lift, frames 129-142), so allow half the lift, as Android 1.0.43 does.
        # A real downswing keeps moving away from the top and never turns back here.
        if y[i] - y[top] > 0.50 * lift:
            break
        length = float(np.hypot(x[i] - x[top], y[i] - y[top]))
        if length > reach:
            tip, reach = i, length
        elif reach >= 0.04 and np.hypot(x[i] - x[tip], y[i] - y[tip]) >= 0.25 * reach:
            return tip
    return -1


def _sideways(x: np.ndarray, y: np.ndarray, top: int, impact: int, lift: float, fps: float) -> int:
    # The head may keep travelling sideways past its highest point before it turns back.
    start = max(0, top - max(2, round(fps * 0.10)))
    travel = x[top] - x[start]
    if abs(travel) < 0.012:
        return top
    side = float(np.sign(travel))
    limit = min(impact - 1, top + round(fps * 0.40), len(y) - 1)
    best, farthest = top, side * x[top]
    for i in range(top + 1, limit + 1):
        if y[i] - y[top] > 0.30 * lift:
            break
        reach = side * x[i]
        if reach > farthest:
            best, farthest = i, reach
        elif farthest - reach > 0.008:
            break
    return best if side * (x[best] - x[top]) >= 0.004 else top


def find_occlusion_end(path: list[Sample], impact: int, split: int, fps: float,
                       lowest: float = -np.inf) -> int | None:
    # Shaft estimates and interpolated points can remain available while the head is hidden.
    direct = {i for i, sample in enumerate(path)
              if sample.point is not None and sample.source in ("head", "manual")}
    visible = sorted(i for i in direct if not path[i].suspect or i - 1 in direct or i + 1 in direct)
    gap_size = max(3, round(fps * 0.10))
    earliest = max(split + 1, impact - round(fps * 0.08))
    # The blurred head is followed until it is hidden, about half a second after impact in a
    # smooth swing (follow.py; IMG_3661: 266).
    latest = impact + round(fps * 0.65)
    for left, right in zip(visible, [*visible[1:], len(path)]):
        first_hidden = left + 1
        # Hidden while still high: the head is passing behind the player on the way down.
        if (earliest <= first_hidden <= latest and right - first_hidden >= gap_size
                and path[left].point[1] >= lowest):
            return left
    return None


def first_out(path: list[Sample], left: int, end: int) -> int | None:
    """Where the club is seen again after it went behind the player."""
    # The far side of the gap is the next direct head position, matching find_occlusion_end:
    # a shaft estimate right after the last visible head (e.g. at impact) is not the far side.
    right = next((i for i in range(left + 1, end + 1)
                  if path[i].point is not None and path[i].source in ("head", "manual")), None)
    if right is None:
        right = next((i for i in range(left + 1, end + 1) if path[i].point is not None), None)
    if right is None:
        return None
    # The shaft can come out from behind the player some frames before the head is detected;
    # the line follows it from there (Video_2025-04-14: 170-177, up to 100 px late).
    out = right
    while out - 1 > left and path[out - 1].point is not None:
        out -= 1
    return out if out - left > 3 and right - out >= 3 else right


def render_trajectory(path: list[Sample], fps: float, width: int, height: int, end: int,
                      *, occlusion_end: int | None = None) -> list[Sample]:
    """The drawn path: smoothed, with gaps joined and the downswing reaching the ball."""
    address = find_address(path, fps, width, height)
    result = _render(path, fps, width, height, end, occlusion_end, address)
    impact = impact_frame(path, address, width, height)
    if impact is not None and impact <= end:
        result[impact] = Sample(tuple(map(int, np.rint(address.point))), "interpolated", True)
    return result


def _render(path: list[Sample], fps: float, width: int, height: int, end: int,
            occlusion_end: int | None, address: "Address | None") -> list[Sample]:
    if occlusion_end is None or not 0 <= occlusion_end < end:
        return smooth_path(path, fps, width, height, end, address=address)
    left = occlusion_end
    right = first_out(path, left, end)
    if right is None or right == left + 1 or path[left].point is None:
        return smooth_path(path, fps, width, height, end, address=address)
    if all(sample.source == "shaft" for sample in path[left + 1:right]):
        # The club was in view all the time, only its head too blurred: nothing to join. Doing
        # so made corners right after the ball (miyu.mp4: 208 and 212).
        return smooth_path(path, fps, width, height, end, address=address)

    before = smooth_path(path, fps, width, height, left, address=address)
    after = smooth_path(path, fps, width, height, end, start=right, address=address)
    result = before[:left + 1] + path[left + 1:right] + after[right:]
    if any(sample.source == "excluded" for sample in path[left + 1:right]):
        return result

    p0 = np.asarray(before[left].point, dtype=float)
    p1 = np.asarray(after[right].point, dtype=float)
    t0 = p0 - before[left - 1].point if left and before[left - 1].point is not None else None
    t1 = (np.asarray(after[right + 1].point) - p1
          if right < end and after[right + 1].point is not None else None)
    for index, point in enumerate(bridge_gap(p0, p1, t0, t1, left, right, width, height,
                                             along_start=True), left + 1):
        result[index] = Sample(point, "interpolated", True)
    return result


@dataclass(frozen=True)
class Address:
    point: np.ndarray     # head position while the player stands still at address
    takeaway: np.ndarray  # unit direction in which the head leaves the ball


def find_address(path: list[Sample], fps: float, width: int, height: int) -> Address | None:
    """The still head position at the start and the direction it first moves away in."""
    direct = [i for i, sample in enumerate(path)
              if sample.point is not None and sample.source in ("head", "manual")]
    count = max(3, round(fps * 0.16))
    if len(direct) <= count:
        return None
    diagonal = float(np.hypot(width, height))
    still = np.asarray([path[i].point for i in direct[:count]], dtype=float)
    point = np.median(still, axis=0)
    if np.max(np.linalg.norm(still - point, axis=1)) > 0.03 * diagonal:
        return None
    away = next((np.asarray(path[i].point, dtype=float) for i in direct[count:]
                 if np.linalg.norm(np.asarray(path[i].point) - point) >= 0.08 * diagonal), None)
    if away is None:
        return None
    return Address(point, (away - point) / np.linalg.norm(away - point))


def impact_frame(path: list[Sample], address: Address | None, width: int, height: int) -> int | None:
    """The frame to draw at the ball when no frame shows the head there.

    At 30 fps the head can be seen just short of the ball in one frame and already past it
    in the next (Golf_FaceOn_RH: frames 113 and 114), so the line turned back before the
    ball. The head passes its address position at impact, so the frame after the last one
    short of the ball is drawn there, unless the head itself was detected in that frame.
    The gaps on both sides are joined from the detected positions before this is applied.
    """
    if address is None:
        return None
    diagonal = float(np.hypot(width, height))
    top = next((i for i, sample in enumerate(path) if sample.point is not None
                and address.point[1] - sample.point[1] >= 0.16 * height), None)
    if top is None:
        return None
    approach = next((i for i in range(top + 1, len(path) - 1)
                     if path[i].point is not None and path[i].source in ("head", "manual")
                     and np.linalg.norm(np.asarray(path[i].point) - address.point) <= 0.06 * diagonal), None)
    if approach is None or path[approach + 1].source in ("head", "manual", "excluded"):
        return None
    short = address.point - np.asarray(path[approach].point, dtype=float)
    # Still on the way in (on the takeaway side of the ball), and not already at it.
    if np.linalg.norm(short) <= 0.015 * diagonal or float(short @ -address.takeaway) <= 0:
        return None
    return approach + 1


def _loose(points, width: int, height: int):
    """Keep points that left the picture (as Android 1.0.43 does).

    At the top of a long backswing and in the finish the head goes above the frame
    (2503.mp4: frames 94-105 and 189-193). Clamping those points to the edge drew a line
    along it, so only far-off values are limited; drawing clips at the frame.
    """
    return np.clip(points, [-0.25 * width, -0.25 * height], [1.25 * width, 1.25 * height])


def bridge_gap(p0, p1, t0, t1, left: int, right: int, width: int, height: int,
               *, along_start: bool = False, arrival: np.ndarray | None = None) -> list[Point]:
    """Points for the frames between left and right, joined by the tangents at both sides."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    mean_velocity = (p1 - p0) / (right - left)
    limit = max(0.005 * np.hypot(width, height), 2.4 * np.linalg.norm(mean_velocity))
    tangents = [mean_velocity if t is None else np.asarray(t, dtype=float) for t in (t0, t1)]
    # Over a long gap, a head speed measured at one side (e.g. at impact) must not carry the
    # curve backwards (below and past the ball): keep only the part of each tangent along the gap.
    chord = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
    tangents = [v - min(0.0, float(v @ chord)) * chord for v in tangents]
    if arrival is not None and t1 is not None:
        t1, mean_speed = np.asarray(t1, dtype=float), np.linalg.norm(mean_velocity)
        speed = float(np.linalg.norm(t1))
        if float(t1 @ chord) < 0:
            # The far side is at the ball and the next frame already shows the head going back
            # up, so its direction says nothing about how the head came in. It comes back to
            # the ball along the line it left it in, lagging at the top and swinging out late
            # (Golf_FaceOn_RH: frames 103-112).
            tangents[1] = -arrival * 2.4 * mean_speed
        elif speed < 0.5 * mean_speed and float(t1 @ -arrival) > 0.8 * speed:
            # Coming in along that line, but far slower than on average over the gap, which a
            # head at the ball never is: the direction is right, the speed is not. The line
            # then ran up to 430 px ahead of the head halfway down
            # (Golf_FaceOn_RH_1797507544125: frames 186-192).
            direction = t1 / speed + chord
            tangents[1] = direction / np.linalg.norm(direction) * 2.4 * mean_speed
    if along_start:
        # Right after impact the head leaves the ball upwards, not in the direction it came
        # in, so the speed at impact says nothing about the sideways direction.
        tangents[0] = max(0.0, float(tangents[0] @ chord)) * chord
    tangents = [v * min(1, limit / max(np.linalg.norm(v), 1e-6)) for v in tangents]
    bridge = CubicHermiteSpline([left, right], [p0, p1], tangents, axis=0)
    points = np.rint(_loose(bridge(np.arange(left + 1, right)), width, height))
    return [tuple(map(int, point)) for point in points]


def smooth_path(path: list[Sample], fps: float, width: int, height: int, end: int,
                *, start: int = 0, address: Address | None = None) -> list[Sample]:
    """Fit a smooth curve to detected points within the chosen drawing range."""
    updated = list(path)
    stop = min(end + 1, len(path))
    diagonal = float(np.hypot(width, height))
    # A long run of undetected frames (e.g. the head slowly passing behind the player at the
    # top) is joined by its two sides' tangents; the smoothing fit alone swings far off there.
    long_gap = max(3, round(fps * 0.15))
    breaks = [start - 1, *(i for i in range(start, stop) if path[i].source == "excluded"), stop]
    for previous_break, finish in zip(breaks, breaks[1:]):
        known = [i for i in range(previous_break + 1, finish) if path[i].point is not None]
        if len(known) < 2:
            continue
        runs = np.split(np.asarray(known), np.flatnonzero(np.diff(known) > long_gap + 1) + 1)
        runs = _absorb_short_runs(path, [list(map(int, run)) for run in runs])
        fitted_runs = []
        for run in runs:
            run = [int(i) for i in run]
            frames = np.arange(run[0], run[-1] + 1)
            observed = np.asarray([path[i].point for i in run], dtype=float)
            if len(run) == 1:
                fitted = observed
            elif len(run) < 3 or len(frames) < 4:
                fitted = PchipInterpolator(run, observed, axis=0)(frames)
            else:
                fitted = fit_points(path, run, frames, observed, fps, diagonal)
            fitted = np.rint(_loose(fitted, width, height)).astype(int)
            fitted_runs.append((frames, fitted))
        for (frames, fitted), (next_frames, next_fitted) in zip(fitted_runs, fitted_runs[1:]):
            left, right = int(frames[-1]), int(next_frames[0])
            t0 = fitted[-1] - fitted[-2] if len(fitted) > 1 else None
            t1 = next_fitted[1] - next_fitted[0] if len(next_fitted) > 1 else None
            arrives = (address is not None
                       and np.linalg.norm(next_fitted[0] - address.point) <= 0.06 * diagonal
                       and np.linalg.norm(fitted[-1] - address.point) >= 0.2 * diagonal)
            for index, point in enumerate(bridge_gap(
                    fitted[-1], next_fitted[0], t0, t1, left, right, width, height,
                    arrival=address.takeaway if arrives else None), left + 1):
                updated[index] = Sample(point, "interpolated", True)
        for frames, fitted in fitted_runs:
            for index, point in zip(frames, fitted):
                original = path[index]
                if original.source == "manual":
                    continue
                updated[index] = (Sample(tuple(map(int, point)), original.source, original.suspect)
                                  if original.point is not None else
                                  Sample(tuple(map(int, point)), "interpolated", True))
    return updated


def _absorb_short_runs(path: list[Sample], runs: list[list[int]], minimum: int = 4,
                       max_turn: float = 20.0) -> list[list[int]]:
    """Join a run of a few frames to both neighbors when the head passes it in a straight line.

    Alone it was drawn exactly through its own detections, so their few pixels of jitter and
    their local direction bent the line mid-backswing (Robert Rock: frames 99-101 between
    gaps at 92-98 and 102-106). Joined, the smoothing fit straightens it. Where the head turns
    (at the top, at the ball) the gaps keep being joined by their sides' tangents.
    """
    result = [list(run) for run in runs]
    index = 1
    while index < len(result) - 1:
        before, run, after = result[index - 1:index + 2]
        if len(run) < minimum and len(before) >= 2 and len(after) >= 2:
            p = lambda i: np.asarray(path[i].point, dtype=float)
            incoming, outgoing = p(run[0]) - p(before[-1]), p(after[0]) - p(run[-1])
            norms = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
            if norms > 0 and np.degrees(np.arccos(np.clip(incoming @ outgoing / norms, -1, 1))) <= max_turn:
                result[index - 1:index + 2] = [before + run + after]
                continue
        index += 1
    return result


SHAFT_WEIGHT = 9  # Of evenly and quickly moving shaft tips, compared with 0.25 for others.
RELAX = 40  # How much weaker the smoothing gets where the head moves a full diagonal per second.


def fit_points(path, known, frames, observed, fps, diagonal):
    first, count = int(frames[0]), len(frames)
    local_known = np.asarray(known) - first
    observations = np.zeros((count, 2))
    observations[local_known] = observed
    weights = np.zeros(count)
    for index in known:
        sample = path[index]
        weights[index - first] = (
            (0.55 if sample.suspect else 1.0) if sample.source == "head" else
            0.25 if sample.source == "shaft" else 0.08
        )
    # Trust observed head positions more where fast motion is visible in successive frames.
    frame_steps = np.diff(local_known)
    speeds = np.linalg.norm(np.diff(observed, axis=0), axis=1) / frame_steps
    speeds[frame_steps != 1] = 0
    adjacent_speed = np.maximum(np.r_[0, speeds], np.r_[speeds, 0])
    for offset, index in enumerate(known):
        if path[index].source == "head":
            boost = 1 + 8 * min(1, (adjacent_speed[offset] * fps / diagonal) ** 2)
            weights[index - first] *= boost
    base_weights = weights.copy()

    # Fix the visible endpoints and all corrections without resampling the clicks. An end that
    # is only a shaft tip is not fixed: the tip is the hosel, beside the head, and pinning it
    # pulled the line into a dent where the head was lost (Golf_FaceOn_RH 720p: frame 108).
    ends = [i for i in (0, count - 1) if path[first + i].source != "shaft"]
    fixed = sorted({*ends, *(i - first for i in known if path[i].source == "manual")})
    free = np.setdiff1d(np.arange(count), fixed, assume_unique=True)
    points = observations.copy()
    if not len(free):
        return points

    difference = diags([-1., 3., -3., 1.], [0, 1, 2, 3],
                       shape=(count - 3, count), format="csc")
    strength = 110 * np.clip(fps / 30, 0.65, 6) ** 6
    # On the way down the head speeds up several times over within a few frames. Smoothing that
    # away put the line up to 140 px from the head there, so it is relaxed where the head
    # itself was seen moving that fast (not from shaft tips, whose jumps need smoothing).
    fast = np.zeros(count)
    for (a, b), step, start, finish in zip(zip(known, known[1:]), np.diff(local_known),
                                           observed, observed[1:]):
        if step <= 2 and path[a].source == path[b].source == "head":
            speed = np.linalg.norm(finish - start) / step * fps / diagonal
            fast[a - first:b - first + 1] = np.maximum(
                fast[a - first:b - first + 1], np.clip((speed - 0.6) / 0.4, 0, 1))
        elif step <= 3 and {path[a].source, path[b].source} == {"head", "shaft"}:
            # Just before the ball the head covers so much ground that being a hosel's width
            # off matters less than being a frame late (Golf_FaceOn_RH_1797507544125: 193).
            speed = np.linalg.norm(finish - start) / step * fps / diagonal
            if speed > 2:
                fast[a - first:b - first + 1] = 1
                base_weights[[a - first, b - first]] = np.maximum(base_weights[[a - first, b - first]], 2)
    # Shaft tips that move evenly over four frames are as good as heads. At a quarter of their
    # weight the line left them at once and was joined to the far side of the player in a bow
    # (miyu.mp4: 213-216).
    for k in range(len(known) - 3):
        four = known[k:k + 4]
        if (four[3] - four[0] == 3 and all(path[i].source == "shaft" for i in four)
                and np.linalg.norm(np.diff(observed[k:k + 4], 3, axis=0)) <= 0.01 * diagonal
                and speeds[k:k + 3].min() * fps / diagonal >= 0.6):
            base_weights[np.array(four) - first] = SHAFT_WEIGHT
    weights = base_weights.copy()
    window = np.maximum.reduce([fast[k:count - 3 + k] for k in range(4)])
    relaxed = diags(1 / (1 + RELAX * window), format="csc")
    stiffness = strength * (difference.T @ relaxed @ difference)
    fixed_term = stiffness[free, :][:, fixed] @ points[fixed]
    free_stiffness = stiffness[free, :][:, free]

    for _ in range(2):
        system = free_stiffness + diags(weights[free], format="csc")
        points[free] = spsolve(system, weights[free, None] * observations[free] - fixed_term)
        # A detection that briefly moves from the center to the heel should not bend the path.
        residual = np.linalg.norm(points[free] - observations[free], axis=1)
        robust = np.clip(diagonal * 0.012 / np.maximum(residual, 1e-6), 0.60, 1.0)
        weights[free] = base_weights[free] * robust
    return points


def hidden_range(path: list[Sample], downswing_end: int, fps: float,
                 height: int | None = None) -> tuple[int, int] | None:
    """First and last frame after impact in which the player hides the club.

    Neither the head nor the shaft was detected there; the line is an estimate from both sides.
    A club that left the picture at the top is not behind the player.
    """
    unseen = ("missing", "interpolated")
    longest = None  # Before it a few single frames can be missed while the club is in view.
    index = downswing_end + 1
    while index < len(path) and index <= downswing_end + round(0.6 * fps):
        if path[index].source not in unseen:
            index += 1
            continue
        last = index
        while last + 1 < len(path) and path[last + 1].source in unseen:
            last += 1
        outside = height is not None and last + 1 < len(path) and any(
            path[i].point is not None and path[i].point[1] <= 0.04 * height for i in (index - 1, last + 1))
        if (last + 1 < len(path) and last - index + 1 >= 3 and not outside
                and (longest is None or last - index > longest[1] - longest[0])):
            longest = index, last
        index = last + 1
    return longest


def dashed(curves: dict[int, np.ndarray], first: int, last: int, dash: float,
           gap: float) -> dict[int, list[np.ndarray]]:
    """Cut the curves of these frames into even dashes, whatever the speed of the head.

    Keyed by frame like the curves; a dash across two frames is drawn in two parts.
    """
    result, position = {}, 0.0
    for frame in range(first, last + 1):
        vertices = curves.get(frame)
        if vertices is None:
            continue
        points = vertices.astype(float) / 16
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        length = along[-1]
        pieces = []
        start = -(position % (dash + gap))
        while start < length:
            begin, finish = max(0.0, start), min(length, start + dash)
            if finish > begin:
                at = np.r_[begin, along[(along > begin) & (along < finish)], finish]
                piece = np.column_stack([np.interp(at, along, points[:, axis]) for axis in (0, 1)])
                pieces.append(np.rint(piece * 16).astype(np.int32))
            start += dash + gap
        result[frame] = pieces
        position += length
    return result


def curve_segments(path: list[Sample], end: int, width: int, height: int) -> dict[int, np.ndarray]:
    """Build short subpixel curves for the preview and MP4 to share."""
    active = np.array([i for i, sample in enumerate(path[:end + 1]) if sample.point is not None])
    curves = {}
    for group in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
        if len(group) < 2:
            continue
        points = np.array([path[i].point for i in group])
        curve = CubicSpline(group, points, axis=0, bc_type="natural")
        for i in group[1:]:
            vertices = curve(np.linspace(i - 1, i, 10))
            curves[int(i)] = np.rint(_loose(vertices, width, height) * 16).astype(np.int32)
    return curves
