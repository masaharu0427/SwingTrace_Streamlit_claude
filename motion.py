"""Find the blurred club head from motion where the detector sees nothing.

Halfway down the head is a pale streak, and the detector misses it for 5-10 frames in
a row. The line was then only a guess between both sides, and ran outside of the head
(Golf_FaceOn_RH_1797507544125: 186-192, IMG_3661: 241-247). What differs from the frames
shortly before and after is the club and the edges of the player, so the streak stands out.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from tracking import STRONG_HEAD, Detection, Sample, _fix_swapped_tips, distance, estimate_path
from trajectory import estimate_timing

CONFIDENCE = STRONG_HEAD + 0.02  # Used as a head position, but marked for review.
THRESHOLD = 22
MAX_CLUTTER = 0.07
REPEATED = 0.004  # Of the diagonal: less movement than this is the same picture shown again.


def fill_blurred_heads(video: Path, info, detections: list[Detection]) -> list[Detection]:
    """Add head positions found from motion between the top and impact."""
    path = estimate_path(detections, {}, info.fps, info.width, info.height)
    timing = estimate_timing(path, info.fps, info.height, info.width)
    if timing.top is None or not timing.occlusion_found:
        return detections
    gaps = find_gaps(path, timing.top, timing.end, info.fps)
    if not gaps:
        return detections
    offset = max(1, round(info.fps / 15))
    streaks = _streaks(video, info, gaps, offset)
    tips = {i: detection.shaft_tip for i, detection in enumerate(
        _fix_swapped_tips(detections, float(np.hypot(info.width, info.height))))
        if detection.shaft_tip is not None}
    result = list(detections)
    for left, right in gaps:
        found = _track(path, streaks, tips, left, right, info)
        for index in (left, right) if found else ():
            # A faint head was accepted beside an empty gap. Once the gap is filled, the nearest
            # positions reach across it and it was turned down (Video_2025-04-14: 147).
            if detections[index].confidence < STRONG_HEAD:
                found[index] = path[index].point
        for index, point in found.items():
            path[index] = Sample(point, "head", True)  # Gives the next gap its speed.
            result[index] = replace(detections[index], head=point, confidence=CONFIDENCE,
                                    heads=detections[index].heads + ((point, CONFIDENCE),))
    return result


def find_gaps(path: list[Sample], top: int, end: int, fps: float) -> list[tuple[int, int]]:
    """Neighboring detected heads with at least two frames between them, from top to impact.

    Not on the way up: there the head passes in front of the sleeves, and one position beside
    a sleeve bent an otherwise straight line (IMG_3661: 110).
    """
    heads = [i for i, sample in enumerate(path[:end + 1]) if sample.source == "head"]
    return [(a, b) for a, b in zip(heads, heads[1:]) if a >= top and 3 <= b - a <= round(fps * 1.6)]


def _track_kernel(scale: float):
    size = max(3, round(7 * scale)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _read_around(video: Path, wanted: set[int], offset: int):
    """Every wanted frame with the ones before and after it."""
    needed = {j for i in wanted for j in (i - offset, i, i + offset)}
    frames = {}
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(max(needed) + 1):
            if not capture.grab():
                break
            if index in needed:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                frames[index] = frame
            middle = index - offset
            if middle in wanted and all(j in frames for j in (middle - offset, middle, index)):
                yield middle, (frames[middle - offset], frames[middle], frames[index])
            for old in [j for j in frames if j < index - 2 * offset]:
                del frames[old]
    finally:
        capture.release()


def _streaks(video: Path, info, gaps, offset: int) -> dict[int, list[tuple[np.ndarray, np.ndarray, float]]]:
    """Per frame: the club end, the head center and the clutter of every moving streak."""
    wanted = {i for left, right in gaps for i in range(left + 1, right)}
    scale = min(info.width, info.height) / 1080
    kernel = _track_kernel(scale)
    return {index: _frame_streaks(*frames, kernel, scale)
            for index, frames in _read_around(video, wanted, offset)}


def _changes(before, frame, after, kernel, threshold: int = THRESHOLD):
    # Different from both sides: the club is only here in this frame.
    change = cv2.min(cv2.absdiff(frame, before), cv2.absdiff(frame, after))
    channels = cv2.split(change)
    change = cv2.max(cv2.max(channels[0], channels[1]), channels[2])
    mask = cv2.threshold(change, threshold, 255, cv2.THRESH_BINARY)[1]
    return mask, cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _frame_streaks(before, frame, after, kernel, scale: float):
    mask, solid = _changes(before, frame, after, kernel)
    ys, xs = np.nonzero(solid)
    if not len(xs):
        return []
    body = np.array([np.median(xs), np.median(ys)])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    streaks = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 300 * scale ** 2 or max(w, h) < 30 * scale:
            continue
        rows, columns = np.nonzero(labels[y:y + h, x:x + w] == label)
        points = np.column_stack([columns + x, rows + y]).astype(float)
        # Both ends are kept: when the player hardly moves, the club makes up most of the
        # change and the end away from the middle of it can be the grip.
        far = points[np.argmax(np.linalg.norm(points - body, axis=1))]
        opposite = points[np.argmax(np.linalg.norm(points - far, axis=1))]
        for end in (far, opposite):
            near = points[np.linalg.norm(points - end, axis=1) <= 60 * scale]
            streaks.append((end, near.mean(axis=0), _clutter(mask, labels == label, end, scale)))
    return streaks


def _clutter(mask, streak, end, scale: float) -> float:
    """Share of other movement around the club end: near zero over the background, and high
    over the player, where folds and hands move as well."""
    reach = round(70 * scale)
    x, y = np.rint(end).astype(int)
    window = (slice(max(0, y - reach), y + reach + 1), slice(max(0, x - reach), x + reach + 1))
    margin = 2 * round(4 * scale) + 1
    own = cv2.dilate(streak[window].astype(np.uint8), np.ones((margin, margin), np.uint8)) > 0
    around = ~own
    return float(np.count_nonzero(mask[window][around]) / max(1, np.count_nonzero(around)))


def _track(path, streaks, tips, left: int, right: int, info) -> dict[int, tuple[int, int]]:
    """Follow the streak from the detected heads on both sides into the gap."""
    diagonal = float(np.hypot(info.width, info.height))
    sides = []
    for start, stop, step in ((left, right, 1), (right, left, -1)):
        found = {}
        last = np.asarray(path[start].point, dtype=float)
        # A video converted from 24 to 30 fps shows every fourth frame twice, so the speed is
        # taken from the nearest frame where the head was at another place (MIYU_AID: 206-207).
        earlier = next((path[i] for i in range(start - step, start - 4 * step, -step)
                        if 0 <= i < len(path) and path[i].source == "head"
                        and distance(path[i].point, path[start].point) > REPEATED * diagonal), None)
        known = earlier is not None and (path[start - step] is earlier
                                         or path[start - step].source == "head")
        # Without a second detection the speed is unknown, and it is high near impact.
        velocity = last - earlier.point if known else np.zeros(2)
        reach = (0.04 if known else 0.075) * diagonal
        repeated, gain = False, np.zeros(2)
        for index in range(start + step, stop, step):
            # Halfway down the head still speeds up from frame to frame (Video_2025-04-14: 150).
            expected = last + velocity + 0.5 * gain
            candidates = [(np.linalg.norm(center - expected), end, center)
                          for end, center, clutter in streaks.get(index, [])
                          if clutter <= MAX_CLUTTER]
            if not candidates:
                break
            error, end, center = min(candidates, key=lambda hit: hit[0])
            tip = tips.get(index)
            if (error > reach + 0.5 * np.linalg.norm(velocity)
                    or (tip is not None and distance(tip, center) > 0.05 * diagonal)):
                break  # Lost, or something else than the club whose shaft was detected here.
            reach = 0.04 * diagonal
            step_length, previous = np.linalg.norm(center - last), np.linalg.norm(velocity)
            same = step_length <= REPEATED * diagonal and not repeated
            if previous > 0.04 * diagonal and step_length < 0.3 * previous and not same:
                break  # The head does not stop from one frame to the next: this is the player.
            if not same:
                gain = center - last - velocity
                if step == -1 or not previous or step_length < previous:
                    gain = np.zeros(2)
                velocity = center - last
            repeated, last = same, center
            # Cut off by the image edge: the head itself is outside.
            inside = min(*end, info.width - 1 - end[0], info.height - 1 - end[1]) >= 0.003 * diagonal
            # A nearly still head overlaps itself in the compared frames, and what is left lies
            # down the shaft (miyu.mp4: 153-182, 50 px off at the top). The shaft tip is better.
            blurred = tip is None or step_length * info.fps >= 0.6 * diagonal
            if inside and blurred:
                found[index] = center
        sides.append(found)
    return _join(path[left].point, path[right].point, left, right, *sides, diagonal)


def _roughness(track) -> float:
    """The largest change of speed from one position to the next.

    The head speeds up, and either end of a long streak can be found, so a change along the
    way counts less than one to the side: that is a leg or a sleeve (Video_2025-04-14: 151).
    """
    speeds = [(q - p) / (b - a) for (a, p), (b, q) in zip(track, track[1:])]
    if len(speeds) == 1:
        return float(np.linalg.norm(speeds[0]))
    worst = 0.0
    for before, after in zip(speeds, speeds[1:]):
        way = before + after
        way = way / max(np.linalg.norm(way), 1e-6)
        change = after - before
        along = float(change @ way)
        worst = max(worst, float(np.hypot(along / 3, np.linalg.norm(change - along * way))))
    return worst


def _join(start, stop, left: int, right: int, forward: dict, backward: dict,
          diagonal: float) -> dict[int, tuple[int, int]]:
    """Use the forward track up to one frame and the backward track from a later one.

    One of them may have gone over to the player's legs or hands behind the point where the
    club passes the body. Dropping every frame where they disagree also lost the correct ones
    (Golf_FaceOn_RH_1797507544125: 188-190), so the change is made where the head keeps its
    speed and direction best all the way.
    """
    ahead = [(left, np.asarray(start, dtype=float)), *sorted(forward.items())]
    behind = [*sorted(backward.items()), (right, np.asarray(stop, dtype=float))]
    best, used = None, ([], [])
    for m in range(1, len(ahead) + 1):
        for n in range(len(behind)):
            (a, p), (b, q) = ahead[m - 1], behind[n]
            if b <= a:
                continue
            change = _roughness(ahead[:m] + behind[n:])
            frames = {i for i, _ in ahead[1:m]} | {i for i, _ in behind[n:-1]}
            unused = len(set(forward) | set(backward)) - len(frames)
            cost = change + 0.03 * diagonal * unused
            if best is None or cost < best:
                best, used = cost, (ahead[1:m], behind[n:-1])
    return {i: (int(round(p[0])), int(round(p[1]))) for part in used for i, p in part}
