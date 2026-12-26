"""Find the blurred head between impact and where it goes behind the player.

After impact the head is still in view for about a third of a second, but as a pale streak that
the detector does not know, next to the flying ball. The line was therefore joined from the ball
straight to where the club comes out on the other side, and ran inside of the real path
(Video_2025-04-14: 157-163). The streaks of all frames are looked at together: the head is the
one that moves smoothly from the ball to that place, while the ball flies away from it.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from motion import CONFIDENCE, _changes, _clutter, _read_around, _track_kernel
from tracking import Detection, Sample, estimate_path
from trajectory import estimate_timing, first_out

SLOWEST, FASTEST = 0.008, 0.07  # Speed of the head after impact, in diagonals per frame at 30 fps.
SKIPPED = 0.010  # Cost of a frame without a position; costs are in diagonals per frame.
MAX_GAP = 5  # Frames without a streak while the head is behind the player.
LEAST = 3
MOST_CLUTTER = 0.12
THRESHOLDS = (22, 13)  # The lower one for a streak that is faint in front of the bright range.


def find_follow_heads(video: Path, info, detections: list[Detection]) -> list[Detection]:
    """Twice: the heads found first can show that the club was in view for longer."""
    for _ in range(2):
        found = _find(video, info, detections)
        if found is None:
            break
        detections = found
    return detections


def _find(video: Path, info, detections: list[Detection]) -> list[Detection] | None:
    path = estimate_path(detections, {}, info.fps, info.width, info.height)
    timing = estimate_timing(path, info.fps, info.height, info.width)
    if timing.top is None or not timing.occlusion_found:
        return None
    left = next((i for i in range(timing.end, timing.top, -1) if path[i].source == "head"), None)
    right = first_out(path, timing.end, len(path) - 1)
    # A head found once more just after impact is not yet the other side (Video_2026-11-19: 147).
    while (left is not None and right is not None and right - left < 5
           and right <= timing.end + round(0.3 * info.fps)
           and any(path[i].source == "shaft" for i in range(left + 1, right))):
        left, right = right, first_out(path, right, len(path) - 1)
    if left is None or right is None or not 5 <= right - left <= round(info.fps):
        return None
    offset = max(1, round(info.fps / 15))
    candidates = _candidates(video, info, left, right, offset)
    points = follow(path, candidates, left, right, info)
    if not points:
        return None
    result = list(detections)
    for index, point in points.items():
        result[index] = replace(detections[index], head=point, confidence=CONFIDENCE,
                                heads=((point, CONFIDENCE),) + detections[index].heads)
    return result


def _candidates(video: Path, info, left: int, right: int, offset: int) -> dict[int, list[np.ndarray]]:
    scale = min(info.width, info.height) / 1080
    kernel = _track_kernel(scale)
    result = {}
    for index, (before, frame, after) in _read_around(video, set(range(left + 1, right)), offset):
        result[index] = [center for threshold in THRESHOLDS for center in streak_centers(
            *_changes(before, frame, after, kernel, threshold), scale)]
    return result


def streak_centers(mask, solid, scale: float) -> list[np.ndarray]:
    """The middle of every compact streak, and both ends of the long ones (head and shaft).

    Not over the player, where the folds of the clothes move all around: while the club is
    behind the body, a fold on the way would be taken for it.
    """
    count, labels, stats, centers = cv2.connectedComponentsWithStats(solid, connectivity=8)
    found = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 300 * scale ** 2 or max(w, h) < 30 * scale:
            continue
        if max(w, h) <= 150 * scale:
            if _clutter(mask, labels == label, centers[label], scale) <= MOST_CLUTTER:
                found.append(centers[label])
            continue
        rows, columns = np.nonzero(labels[y:y + h, x:x + w] == label)
        points = np.column_stack([columns + x, rows + y]).astype(float)
        far = points[np.argmax(np.linalg.norm(points - centers[label], axis=1))]
        opposite = points[np.argmax(np.linalg.norm(points - far, axis=1))]
        for end in (far, opposite):
            if _clutter(mask, labels == label, end, scale) <= MOST_CLUTTER:
                found.append(points[np.linalg.norm(points - end, axis=1) <= 60 * scale].mean(axis=0))
    return found


def follow(path: list[Sample], candidates, left: int, right: int, info) -> dict[int, tuple[int, int]]:
    """The smoothest way through the streaks from the ball to where the club comes out."""
    diagonal = float(np.hypot(info.width, info.height))
    rate = info.fps / 30
    start, goal = (np.asarray(path[i].point, dtype=float) for i in (left, right))
    way = (goal - start) / max(np.linalg.norm(goal - start), 1e-6)
    beyond = next((i for i in range(right + 1, min(right + 4, len(path))) if path[i].point is not None), None)
    leaving = None if beyond is None else (np.asarray(path[beyond].point) - goal) / (beyond - right)
    nodes = [(left, start)] + [(i, np.asarray(p, dtype=float)) for i in sorted(candidates)
                               for p in candidates[i]] + [(right, goal)]
    last = len(nodes) - 1

    def turn(before, after) -> float:
        # Along the way the speed is less certain: either end of a streak can be found.
        direction = before + after
        direction = direction / max(np.linalg.norm(direction), 1e-6)
        change = after - before
        along = float(change @ direction)
        return float(np.hypot(along / 3, np.linalg.norm(change - along * direction)))

    links: dict[int, list[tuple[int, np.ndarray, float]]] = {}  # to: [(from, speed, skipped)]
    for b in range(1, len(nodes)):
        for a in range(b):
            step = nodes[b][0] - nodes[a][0]
            if not 1 <= step <= round(MAX_GAP * rate) + 1:
                continue
            speed = (nodes[b][1] - nodes[a][1]) / step
            length = np.linalg.norm(speed) * rate / diagonal
            if SLOWEST <= length <= FASTEST and float(speed @ way) > 0:
                links.setdefault(b, []).append((a, speed, (step - 1) * SKIPPED * diagonal / rate))
    best: dict[tuple[int, int], tuple[float, tuple[int, int] | None]] = {}
    speeds = {}
    for b in sorted(links):
        for a, speed, skipped in links[b]:
            speeds[a, b] = speed
            if a == 0:
                best[a, b] = (skipped, None)
                continue
            options = [(best[c, a][0] + turn(speeds[c, a], speed), (c, a))
                       for c, _, _ in links.get(a, []) if (c, a) in best]
            if options:
                cost, before = min(options, key=lambda option: option[0])
                best[a, b] = (cost + skipped, before)
    ends = [(cost + (0 if leaving is None else 0.5 * turn(speeds[a, b], leaving)), (a, b))
            for (a, b), (cost, _) in best.items() if b == last]
    if not ends:
        return {}
    _, state = min(ends, key=lambda option: option[0])
    chain = []
    while state is not None:
        chain.append(state)
        state = best[state][1]
    chain.reverse()
    turns = [turn(speeds[p], speeds[q]) for p, q in zip(chain, chain[1:])]
    if len(chain) - 1 < LEAST or max(turns) > 0.012 * diagonal / rate:
        return {}
    # A single position in the middle of the hidden part is a fold or a hand after all.
    kept = [b for (a, b), (_, c) in zip(chain, chain[1:])
            if min(nodes[b][0] - nodes[a][0], nodes[c][0] - nodes[b][0]) < max(3, round(3 * rate))]
    return {nodes[b][0]: tuple(int(round(v)) for v in nodes[b][1]) for b in kept}
