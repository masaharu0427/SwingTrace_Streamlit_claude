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
        for index, point in _track(path, streaks, tips, left, right, info).items():
            result[index] = replace(detections[index], head=point, confidence=CONFIDENCE,
                                    heads=detections[index].heads + ((point, CONFIDENCE),))
    return result


def find_gaps(path: list[Sample], top: int, end: int, fps: float) -> list[tuple[int, int]]:
    """Neighboring detected heads with at least two frames between them, from top to impact.

    Not on the way up: there the head passes in front of the sleeves, and one position beside
    a sleeve bent an otherwise straight line (IMG_3661: 110).
    """
    heads = [i for i, sample in enumerate(path[:end + 1]) if sample.source == "head"]
    return [(a, b) for a, b in zip(heads, heads[1:]) if a >= top and 3 <= b - a <= round(fps * 1.0)]


def _streaks(video: Path, info, gaps, offset: int) -> dict[int, list[tuple[np.ndarray, np.ndarray, float]]]:
    """Per frame: the club end, the head center and the clutter of every moving streak."""
    wanted = {i for left, right in gaps for i in range(left + 1, right)}
    needed = {j for i in wanted for j in (i - offset, i, i + offset)}
    scale = min(info.width, info.height) / 1080
    size = max(3, round(7 * scale)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    frames, found = {}, {}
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
                found[middle] = _frame_streaks(frames[middle - offset], frames[middle],
                                               frames[index], kernel, scale)
            for old in [j for j in frames if j < index - 2 * offset]:
                del frames[old]
    finally:
        capture.release()
    return found


def _frame_streaks(before, frame, after, kernel, scale: float):
    # Different from both sides: the club is only here in this frame.
    change = cv2.min(cv2.absdiff(frame, before), cv2.absdiff(frame, after))
    channels = cv2.split(change)
    change = cv2.max(cv2.max(channels[0], channels[1]), channels[2])
    mask = cv2.threshold(change, THRESHOLD, 255, cv2.THRESH_BINARY)[1]
    solid = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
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
        earlier = path[start - step] if 0 <= start - step < len(path) else None
        known = earlier is not None and earlier.source == "head"
        # Without a second detection the speed is unknown, and it is high near impact.
        velocity = last - earlier.point if known else np.zeros(2)
        reach = (0.04 if known else 0.06) * diagonal
        for index in range(start + step, stop, step):
            expected = last + velocity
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
            velocity, last = center - last, center
            # Cut off by the image edge: the head itself is outside.
            if min(*end, info.width - 1 - end[0], info.height - 1 - end[1]) >= 0.003 * diagonal:
                found[index] = center
        sides.append(found)
    forward, backward = sides
    result = {}
    for index in {*forward, *backward}:
        a, b = forward.get(index), backward.get(index)
        if a is not None and b is not None and np.linalg.norm(a - b) > 0.02 * diagonal:
            continue  # The two sides follow different things.
        x, y = np.rint(a if a is not None else b).astype(int)
        result[index] = (int(x), int(y))
    return result
