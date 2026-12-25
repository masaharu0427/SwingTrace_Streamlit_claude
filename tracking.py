"""Inference with the original SwingTrace weights and editable 2-D trajectory."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
import os
import threading
import urllib.request
from zipfile import is_zipfile

import numpy as np

Point = tuple[int, int]
Box = tuple[int, int, int, int]
MODEL_SHA256 = "fcda5469a9cede0d4745d15dc797cd2ebcca4bda8b4e7e717b0b8c00a56d8744"
MODEL_URL = (
    "https://raw.githubusercontent.com/nishsm/golf-club-detection-swingtrace/"
    "609af10e19bae6741e016c41caa966c6e6124faf/weights/best.pt"
)

HEAD = 1
SHAFT = 0
HANDS = 2
STRONG_HEAD = 0.28


@dataclass(frozen=True)
class Detection:
    head: Point | None
    confidence: float
    shaft_tip: Point | None = None
    heads: tuple[tuple[Point, float], ...] = ()
    shafts: tuple[Box, ...] = ()


@dataclass(frozen=True)
class Sample:
    point: Point | None
    source: str
    suspect: bool = False


def model_path() -> Path:
    path = Path(__file__).resolve().parent / "weights" / "best.pt"
    if path.exists():
        with path.open("rb") as existing:
            if file_digest(existing, "sha256").hexdigest() == MODEL_SHA256:
                return path
        raise RuntimeError("weights/best.pt が公開モデルと一致しません。READMEの手順で入れ直してください。")

    path.parent.mkdir(exist_ok=True)
    partial = path.with_suffix(".download")
    digest = sha256()
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=30) as response, partial.open("wb") as output:
            size = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > 50 * 1024 * 1024:
                    raise RuntimeError("モデルのダウンロードサイズが上限を超えました。")
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != MODEL_SHA256 or not is_zipfile(partial):
            raise RuntimeError("ダウンロードしたモデルが公開モデルと一致しません。")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


class Detector:
    def __init__(self) -> None:
        from ultralytics import YOLO
        import torch

        # One thread per CPU the container may use (see cpu_limits.py); more only slows down.
        threads = int(os.environ.get("OMP_NUM_THREADS", "2") or 2)
        torch.set_num_threads(max(1, threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # Already set once in this process.
        self.model = YOLO(str(model_path()), task="detect")
        if [str(self.model.names[i]) for i in range(len(self.model.names))] != ["0", "1", "3"]:
            raise RuntimeError("SwingTraceのクラス構成を確認できません。")
        self.lock = threading.Lock()

    def infer(self, frames: list[np.ndarray], size: int, offset=(0, 0)) -> list[Detection]:
        with self.lock:
            results = self.model.predict(
                frames, device="cpu", imgsz=size, conf=0.09,
                classes=[HEAD, SHAFT, HANDS], max_det=24, verbose=False,
            )
        detections = []
        for result in results:
            heads, shafts, hands = [], [], []
            ox, oy = offset
            for x1, y1, x2, y2, score, label in result.boxes.data.cpu().tolist():
                box = (round(x1 + ox), round(y1 + oy), round(x2 + ox), round(y2 + oy))
                center = (round((x1 + x2) / 2 + ox), round((y1 + y2) / 2 + oy))
                if int(label) == HEAD:
                    heads.append((center, score))
                elif int(label) == SHAFT and score >= 0.30:
                    shafts.append((box, score))
                elif int(label) == HANDS and score >= 0.28:
                    hands.append((center, score))
            height, width = result.orig_shape[:2]
            tip = shaft_tip(shafts, hands, float(np.hypot(width, height)), (ox, oy, ox + width, oy + height))
            detections.append(make_detection(heads, tip, tuple(box for box, _ in shafts)))
        return detections

    def predict(self, frames: list[np.ndarray], image_size: int) -> list[Detection]:
        base = self.infer(frames, min(640, image_size))
        if image_size <= 640:
            return base

        missing = [i for i, detection in enumerate(base) if detection.confidence < STRONG_HEAD]
        for start in range(0, len(missing), 2):
            indices = missing[start:start + 2]
            retry = self.infer([frames[i] for i in indices], image_size)
            for i, secondary in zip(indices, retry):
                detected = base[i]
                tip = secondary.shaft_tip or detected.shaft_tip
                heads = detected.heads + secondary.heads
                if tip is not None and max((score for _, score in heads), default=0) < STRONG_HEAD:
                    frame = frames[i]
                    height, width = frame.shape[:2]
                    crop_width = max(1, round(width * 0.52))
                    crop_height = max(1, round(height * 0.52))
                    x = min(width - crop_width, max(0, tip[0] - crop_width // 2))
                    y = min(height - crop_height, max(0, tip[1] - crop_height // 2))
                    crop = frame[y:y + crop_height, x:x + crop_width]
                    zoomed = self.infer([crop], 640, (x, y))[0]
                    radius = 0.10 * float(np.hypot(width, height))
                    heads += tuple((point, score) for point, score in zoomed.heads
                                   if distance(point, tip) <= radius)
                base[i] = make_detection(heads, tip, detected.shafts + secondary.shafts)
        return base


def distance(a: Point, b: Point) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def at_border(point: Point, bounds: Box, diagonal: float) -> bool:
    """A shaft box cut off by the image edge (or merged with a wire running to it) does not
    show where the head is, so its far corner on the edge is not used as the head."""
    margin = 0.012 * diagonal
    x, y = point
    left, top, right, bottom = bounds
    return x - left < margin or y - top < margin or right - x < margin or bottom - y < margin


def shaft_tip(shafts, hands, diagonal: float, bounds: Box | None = None) -> Point | None:
    """The shaft end opposite the detected grip, when both boxes agree."""
    best = None
    best_cost = float("inf")
    for (x1, y1, x2, y2), shaft_confidence in shafts:
        length = distance((x1, y1), (x2, y2))
        if not 0.045 * diagonal <= length <= 0.48 * diagonal:
            continue
        corners = ((x1, y1), (x1, y2), (x2, y1), (x2, y2))
        for hand, hand_confidence in hands:
            ordered = sorted(range(4), key=lambda i: distance(hand, corners[i]))
            grip, alternate = ordered[:2]
            error = distance(hand, corners[grip])
            if error > min(0.055 * diagonal, max(0.018 * diagonal, 0.24 * length)):
                continue
            if (distance(hand, corners[alternate]) - error < 0.008 * diagonal
                    and distance(corners[grip], corners[alternate]) > 0.045 * diagonal):
                continue
            if bounds is not None and at_border(corners[3 - grip], bounds, diagonal):
                continue
            cost = error / length - 0.20 * (shaft_confidence + hand_confidence)
            if cost < best_cost:
                best = corners[3 - grip]
                best_cost = cost
    return best


def make_detection(heads, tip: Point | None, shafts: tuple[Box, ...] = ()) -> Detection:
    candidates = tuple(sorted(heads, key=lambda hit: hit[1], reverse=True)[:8])
    point, score = candidates[0] if candidates else (None, 0.0)
    return Detection(point, score, tip, candidates, shafts)


def estimate_path(
    detections: list[Detection], corrections: dict[int, Point | None],
    fps: float, width: int, height: int,
) -> list[Sample]:
    def clip(point: Point) -> Point:
        return min(width - 1, max(0, point[0])), min(height - 1, max(0, point[1]))

    def interpolate(a: Point, b: Point, ratio: float) -> Point:
        return round(a[0] + (b[0] - a[0]) * ratio), round(a[1] + (b[1] - a[1]) * ratio)

    diagonal = float(np.hypot(width, height))
    path = [Sample(clip(d.head), "head", d.confidence < 0.5)
            if d.head is not None and d.confidence >= STRONG_HEAD
            else Sample(None, "missing", True) for d in detections]
    for index, point in corrections.items():
        path[index] = Sample(clip(point), "manual") if point is not None else Sample(None, "excluded")

    # Discard isolated jumps when the surrounding positions agree.
    for index in range(1, len(path) - 1):
        prev, current, after = path[index - 1:index + 2]
        if current.source != "head" or prev.point is None or after.point is None:
            continue
        step = distance(prev.point, after.point)
        offset = distance(current.point, interpolate(prev.point, after.point, 0.5))
        if offset > max(0.045 * diagonal, 1.15 * step):
            path[index] = Sample(None, "missing", True)

    anchor_before = None
    nearby = max(2, round(fps * 0.16))
    references: list[Point | None] = [None] * len(path)
    bracketed = set()
    anchors = [i for i, sample in enumerate(path) if sample.point is not None or sample.source == "excluded"]
    right_anchors = iter(anchors)
    anchor_after = next(right_anchors, None)
    for i, sample in enumerate(path):
        if i == anchor_after:
            anchor_before = i
            anchor_after = next(right_anchors, None)
            continue
        left = path[anchor_before].point if anchor_before is not None and i - anchor_before <= nearby else None
        right = path[anchor_after].point if anchor_after is not None and anchor_after - i <= nearby else None
        if left is not None and right is not None:
            references[i] = interpolate(left, right, (i - anchor_before) / (anchor_after - anchor_before))
            bracketed.add(i)
        else:
            references[i] = left if left is not None else right

    previous_pass = list(path)
    from_tip = set()
    for i, detection in enumerate(detections):
        if previous_pass[i].source != "missing":
            continue
        reference, tip = references[i], detection.shaft_tip
        if tip is not None and at_border(tip, (0, 0, width, height), diagonal):
            tip = None  # Also for detections saved before tips on the edge were skipped.
        adjacent_tips = [detections[j].shaft_tip for j in (i - 1, i + 1)
                         if 0 <= j < len(path) and previous_pass[j].source != "excluded"]
        tip_agrees = tip is not None and (
            (reference is not None and distance(reference, tip) <= 0.15 * diagonal)
            or any(other is not None and distance(tip, other) <= 0.12 * diagonal
                   for other in adjacent_tips)
        )
        candidates = [
            (point, score) for point, score in detection.heads
            if ((tip_agrees and distance(tip, point) <= 0.08 * diagonal)
                or (reference is not None and distance(reference, point) <= 0.055 * diagonal))
            and (reference is None or distance(reference, point) <= 0.18 * diagonal)
        ]
        if candidates:
            point, _ = max(candidates, key=lambda hit: hit[1])
            path[i] = Sample(clip(point), "head", True)
        elif tip_agrees:
            path[i] = Sample(clip(tip), "shaft", True)
            from_tip.add(i)
        elif i in bracketed and detection.shafts:
            corners = [(x, y) for x1, y1, x2, y2 in detection.shafts
                       for x in (x1, x2) for y in (y1, y2)]
            closest = min(corners, key=lambda corner: distance(reference, corner))
            if distance(reference, closest) <= 0.055 * diagonal:
                path[i] = Sample(clip(closest), "shaft", True)

    _move_tips_to_head(path, detections, from_tip, fps, width, height, diagonal)

    _follow_shaft_boxes(path, detections, width, height, diagonal)

    gap_span = max(1, round(fps * 0.14))
    anchors = [i for i, sample in enumerate(path) if sample.point is not None or sample.source == "excluded"]
    for left, right in zip(anchors, anchors[1:]):
        first, last = path[left].point, path[right].point
        if first is None or last is None or right - left > gap_span + 1:
            continue
        if distance(first, last) > diagonal * min(0.34, (right - left) * 0.11):
            continue
        for index in range(left + 1, right):
            point = interpolate(first, last, (index - left) / (right - left))
            path[index] = Sample(point, "interpolated", True)
    return path


def _move_tips_to_head(path: list[Sample], detections: list[Detection], from_tip: set[int],
                       fps: float, width: int, height: int, diagonal: float) -> None:
    """Shift runs of shaft tips onto the head center.

    The shaft tip is the hosel, not the middle of the head. When the head blurs for several
    frames in a row, the line ran along the hosel and came back to the head at both ends:
    an S-bend in the backswing (Golf_FaceOn_RH: tips 71-78 are 30-40 px inside the head).
    The frames right next to such a run show both, so their head-to-tip offset is added,
    changing linearly across the run when both sides have one.

    Only runs of 3 or more frames are moved, and only with an offset seen in at least two
    frames that start right next to the run and agree. Near impact the club turns so fast
    that the offset a few frames away no longer holds (2487.mp4: 162-168 were pushed into
    the mat), and there the runs are short anyway.
    """
    def offset(start: int, step: int) -> np.ndarray | None:
        found = []
        index = start
        while 0 <= index < len(path) and len(found) < 3:
            sample, tip = path[index], detections[index].shaft_tip
            if sample.source != "head" or tip is None \
                    or at_border(tip, (0, 0, width, height), diagonal):
                break
            found.append(np.subtract(sample.point, tip))
            index += step
        if len(found) < 2:
            return None
        if len(found) == 3 and np.linalg.norm(np.subtract(found[2], np.median(found, axis=0))) > 0.01 * diagonal:
            found.pop()  # One bad tip two frames away must not cancel the two that agree.
        median = np.median(found, axis=0)
        spread = max(np.linalg.norm(np.subtract(found, median), axis=1))
        if np.linalg.norm(median) > 0.04 * diagonal or spread > 0.01 * diagonal:
            return None
        return median

    ordered = sorted(from_tip)
    runs = np.split(np.asarray(ordered, dtype=int), np.flatnonzero(np.diff(ordered) > 1) + 1) \
        if ordered else []
    for run in runs:
        first, last = int(run[0]), int(run[-1])
        if last - first + 1 < 3:
            continue
        before, after = offset(first - 1, -1), offset(last + 1, 1)
        if before is None and after is None:
            continue
        for index in range(first, last + 1):
            ratio = (index - first + 1) / (last - first + 2)
            shift = (before if after is None else after if before is None
                     else before * (1 - ratio) + after * ratio)
            x, y = np.rint(np.add(path[index].point, shift)).astype(int)
            path[index] = Sample((min(width - 1, max(0, int(x))), min(height - 1, max(0, int(y)))),
                                 "shaft", True)


def _follow_shaft_boxes(path: list[Sample], detections: list[Detection],
                        width: int, height: int, diagonal: float) -> None:
    """Keep following the club end of the shaft box where no tip was accepted.

    A tip needs a detected grip and must not lie on the image edge. Early in the downswing
    both can fail for many frames while the shaft is still found in each one (IMG_3661:
    231-240, hands blurred and the head just at the left edge). The line then cut straight
    across from the top while the head was still far behind it.

    Starting from an accepted position that is a corner of its own shaft box, the same corner
    is followed from frame to frame. A corner on the image edge is used only while the box
    does not get shorter: a shorter one means that the head has left the picture. A box that
    suddenly gets longer has merged with something else, such as a wire.
    """
    def corner(box: Box, which: tuple[int, int]) -> Point:
        return box[0 if which[0] == 0 else 2], box[1 if which[1] == 0 else 3]

    def length(box: Box) -> float:
        return distance((box[0], box[1]), (box[2], box[3]))

    for step in (1, -1):
        index = 0 if step == 1 else len(path) - 1
        while 0 <= index + step < len(path):
            start, index = index, index + step
            if path[start].source not in ("head", "shaft") or path[index].source != "missing":
                continue
            ends = [(distance(path[start].point, corner(box, (h, v))), (h, v), box)
                    for box in detections[start].shafts for h in (0, 1) for v in (0, 1)]
            if not ends:
                continue
            error, which, box = min(ends)
            if error > 0.02 * diagonal:
                continue
            point, longest = corner(box, which), length(box)
            while 0 <= index < len(path) and path[index].source == "missing":
                following = [(distance(point, corner(other, which)), other)
                             for other in detections[index].shafts
                             if 0.6 * length(box) <= length(other) <= 1.3 * length(box)]
                if not following:
                    break
                moved, other = min(following)
                target = corner(other, which)
                on_edge = (min(target[0], target[1], width - target[0], height - target[1])
                           < 0.004 * diagonal)
                if moved > 0.045 * diagonal or (on_edge and length(other) < 0.95 * longest):
                    break
                point, box, longest = target, other, max(longest, length(other))
                path[index] = Sample((min(width - 1, max(0, point[0])),
                                      min(height - 1, max(0, point[1]))), "shaft", True)
                index += step
