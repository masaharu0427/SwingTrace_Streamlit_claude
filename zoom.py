"""Look again for the head around the top, with the picture enlarged and turned.

At the top the club lies across the picture behind the hands, and the detector, which mostly
learned clubs pointing up or down, misses the head for many frames although it is sharp and
slow (Video_2025-04-14: 111-136). The line was then joined past the hosel instead of the
face. Turned by 45 degrees, the same detector finds the middle of the face in those frames.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from motion import CONFIDENCE, find_gaps
from tracking import Detection, distance, estimate_path
from trajectory import estimate_timing

SIDE = 640
# Angle, and the part of the shorter side of the picture that is enlarged. A small head needs the
# stronger enlargement (Video_2026-11-19: 98-121), a large one more of its surroundings.
VIEWS = ((-45, 0.35), (135, 0.35), (-45, 0.593), (135, 0.593), (45, 0.35), (-135, 0.35))
SURE = 0.3  # For a head in the middle of a gap, without a neighbor to compare with.
MIN_SCORE = 0.12
MAX_MISSES = 2
MAX_SPEED = 0.02  # Of the diagonal per frame, on average: faster heads are blurred (motion.py).


def find_turned_heads(video: Path, info, detections: list[Detection], detector,
                      progress=lambda: None) -> list[Detection]:
    """Add the heads found this way in the gaps between the top and impact."""
    path = estimate_path(detections, {}, info.fps, info.width, info.height)
    timing = estimate_timing(path, info.fps, info.height, info.width)
    if timing.top is None:
        return detections
    diagonal = float(np.hypot(info.width, info.height))
    gaps = [(a, b) for a, b in find_gaps(path, timing.top, timing.end, info.fps) if b - a > 4
            and distance(path[a].point, path[b].point) * info.fps / 30 <= MAX_SPEED * diagonal * (b - a)]
    if not gaps:
        return detections
    frames = _read(video, {i for left, right in gaps for i in range(left + 1, right)})
    result = list(detections)
    for left, right in gaps:
        def look(index: int, center, view):
            progress()
            return _look(detector, frames[index], center, view)

        found = _follow(look, path[left].point, path[right].point, left, right,
                        diagonal, set(frames))
        for index, (point, score) in found.items():
            score = max(CONFIDENCE, score)
            result[index] = replace(detections[index], head=point, confidence=score,
                                    heads=((point, score),) + detections[index].heads)
    return result


def _read(video: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """The wanted frames, compressed: a long gap in a large video would fill the memory."""
    frames = {}
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(max(wanted) + 1):
            if not capture.grab():
                break
            if index in wanted:
                ok, frame = capture.retrieve()
                if ok:
                    frames[index] = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    finally:
        capture.release()
    return frames


def _look(detector, encoded, center, view: tuple[int, float]) -> list[tuple[tuple[int, int], float]]:
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    angle, part = view
    scale = SIDE / (part * min(frame.shape[:2]))
    turn = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
    turn[:, 2] += SIDE / 2 - np.asarray(center, dtype=float)
    picture = cv2.warpAffine(frame, turn, (SIDE, SIDE), borderValue=(114, 114, 114))
    back = cv2.invertAffineTransform(turn)
    height, width = frame.shape[:2]
    hits = []
    for (x, y), score in detector.infer([picture], SIDE)[0].heads:
        px, py = back @ (x, y, 1)
        if score >= MIN_SCORE and 0 <= px < width and 0 <= py < height:
            hits.append(((round(px), round(py)), score))
    return hits


def _follow(look, start, stop, left: int, right: int, diagonal: float, available: set[int]):
    """Follow the head from both sides of the gap, and from the middle if a part is left."""
    found: dict[int, tuple[tuple[int, int], float]] = {}
    order = list(VIEWS)

    def walk(known, last: int, step: int) -> None:
        misses, first = 0, known[-1][0]
        for index in range(first + step, last, step):
            if index in found or index not in available or misses >= MAX_MISSES:
                break
            seen, position = known[-1]
            expected = np.asarray(position, dtype=float)
            if len(known) > 1:
                before, earlier = known[-2]
                expected += np.subtract(position, earlier) / abs(seen - before) * abs(index - seen)
            reach = (0.02 + 0.01 * abs(index - seen)) * diagonal
            # Every view once; later only the two that are most likely.
            for view in list(order if index == first + step and len(known) == 1 else order[:2]):
                hits = [hit for hit in look(index, expected, view) if distance(hit[0], expected) <= reach]
                if hits:
                    found[index] = max(hits, key=lambda hit: hit[1])
                    known.append((index, found[index][0]))
                    order.remove(view)
                    order.insert(0, view)  # Most likely the best one for the next frame too.
                    break
            misses = 0 if index in found else misses + 1

    walk([(left, start)], right, 1)
    walk([(right, stop)], left, -1)
    points = {left: start, **{i: hit[0] for i, hit in found.items()}, right: stop}
    known = sorted(points)
    a, b = max(zip(known, known[1:]), key=lambda pair: pair[1] - pair[0])
    if b - a > 6:
        # The head is missed right beside the gap, but it is often clear where it turns back.
        middle = np.add(points[a], points[b]) / 2
        for index in ((a + b) // 2, (3 * a + b) // 4, (a + 3 * b) // 4):
            if index not in available:
                continue
            hits = [hit for view in order[:4] for hit in look(index, middle, view)
                    if hit[1] >= SURE and distance(hit[0], middle) <= 0.09 * diagonal]
            if hits:
                found[index] = max(hits, key=lambda hit: hit[1])
                walk([(index, found[index][0])], b, 1)
                walk([(index, found[index][0])], a, -1)
                break
    return _without_outliers(found, start, stop, left, right, diagonal)


def _without_outliers(found, start, stop, left: int, right: int, diagonal: float):
    points = {left: start, **{i: hit[0] for i, hit in found.items()}, right: stop}
    order = sorted(points)
    kept = {}
    for before, index, after in zip(order, order[1:], order[2:]):
        ratio = (index - before) / (after - before)
        middle = np.add(np.multiply(points[before], 1 - ratio), np.multiply(points[after], ratio))
        if distance(points[index], middle) <= 0.012 * diagonal + 0.25 * distance(points[before], points[after]):
            kept[index] = found[index]
    return kept
