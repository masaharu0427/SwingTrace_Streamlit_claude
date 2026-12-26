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

ANGLES = (-45, 135, 45, -135)
SIDE = 640
CROP = 0.593  # Of the shorter side of the picture (640 px of 1080).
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
        def look(index: int, center, angle: int):
            progress()
            return _look(detector, frames[index], center, angle)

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


def _look(detector, encoded, center, angle: int) -> list[tuple[tuple[int, int], float]]:
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    scale = SIDE / (CROP * min(frame.shape[:2]))
    turn = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
    turn[:, 2] += SIDE / 2 - np.asarray(center, dtype=float)
    view = cv2.warpAffine(frame, turn, (SIDE, SIDE), borderValue=(114, 114, 114))
    back = cv2.invertAffineTransform(turn)
    height, width = frame.shape[:2]
    hits = []
    for (x, y), score in detector.infer([view], SIDE)[0].heads:
        px, py = back @ (x, y, 1)
        if score >= MIN_SCORE and 0 <= px < width and 0 <= py < height:
            hits.append(((round(px), round(py)), score))
    return hits


def _follow(look, start, stop, left: int, right: int, diagonal: float, available: set[int]):
    """Follow the head from both sides of the gap while it is slow enough to be sharp."""
    found: dict[int, tuple[tuple[int, int], float]] = {}
    for first, last, step in ((left, right, 1), (right, left, -1)):
        known = [(first, start if step == 1 else stop)]
        order, misses = list(ANGLES), 0
        for index in range(first + step, last, step):
            if index in found or index not in available or misses >= MAX_MISSES:
                break
            seen, position = known[-1]
            expected = np.asarray(position, dtype=float)
            if len(known) > 1:
                before, earlier = known[-2]
                expected += np.subtract(position, earlier) / abs(seen - before) * abs(index - seen)
            reach = (0.02 + 0.01 * abs(index - seen)) * diagonal
            # Every angle once; later only the two that are most likely.
            for angle in list(order[:4 if index == first + step else 2]):
                hits = [hit for hit in look(index, expected, angle) if distance(hit[0], expected) <= reach]
                if hits:
                    found[index] = max(hits, key=lambda hit: hit[1])
                    known.append((index, found[index][0]))
                    order.remove(angle)
                    order.insert(0, angle)  # Most likely the best one for the next frame too.
                    break
            misses = 0 if index in found else misses + 1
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
