"""Inference with the original SwingTrace weights and editable 2-D trajectory."""
from __future__ import annotations

from dataclasses import dataclass, replace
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
    detections = _drop_background_shafts(detections, diagonal)
    detections = _drop_resting_shafts(detections, fps, diagonal)
    detections = _drop_merged_shafts(_fix_swapped_tips(detections, diagonal), diagonal)
    detections = _keep_head_at_shaft(detections, fps, diagonal)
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

    _follow_shaft_boxes(path, detections, fps, width, height, diagonal)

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
    def offset(start: int, step: int, other: np.ndarray | None = None) -> np.ndarray | None:
        found = []
        index = start
        while 0 <= index < len(path) and len(found) < 3:
            sample, tip = path[index], detections[index].shaft_tip
            if sample.source != "head" or tip is None \
                    or at_border(tip, (0, 0, width, height), diagonal):
                break
            found.append(np.subtract(sample.point, tip))
            index += step
        if len(found) == 1 and other is not None and np.linalg.norm(found[0] - other) <= 0.02 * diagonal:
            return found[0]  # A single frame counts only when it bears out the other side.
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
        if after is None:
            after = offset(last + 1, 1, before)
        elif before is None:
            before = offset(first - 1, -1, after)
        for index in range(first, last + 1):
            ratio = (index - first + 1) / (last - first + 2)
            shift = (before if after is None else after if before is None
                     else before * (1 - ratio) + after * ratio)
            x, y = np.rint(np.add(path[index].point, shift)).astype(int)
            path[index] = Sample((min(width - 1, max(0, int(x))), min(height - 1, max(0, int(y)))),
                                 "shaft", True)


def _box_length(box: Box) -> float:
    return distance((box[0], box[1]), (box[2], box[3]))


def _box_corner(box: Box, which: tuple[int, int]) -> Point:
    return box[2 if which[0] else 0], box[3 if which[1] else 1]


def _follow_shaft_boxes(path: list[Sample], detections: list[Detection], fps: float,
                        width: int, height: int, diagonal: float) -> None:
    """Keep following the club end of the shaft box where no tip was accepted.

    A tip needs a detected grip and must not lie on the image edge. Early in the downswing
    both can fail for many frames while the shaft is still found in each one (IMG_3661:
    231-240, hands blurred and the head just at the left edge). The line then cut straight
    across from the top while the head was still far behind it.

    Starting from an accepted position that is a corner of its own shaft box, the same corner
    is followed from frame to frame, across single frames without a box. A corner cut off by
    the image edge is followed but not used: the head is somewhere outside, and using the cut
    drew a line along the edge (Golf_FaceOn_RH_1797507544125: 124-136). Those frames are
    joined from both sides instead, so the line leaves the picture and comes back.
    A box that suddenly gets longer has merged with something else, such as a wire.
    """
    followed = set()
    for step in (1, -1):
        for start in (range(len(path)) if step == 1 else range(len(path) - 1, -1, -1)):
            index = start + step
            if (path[start].source not in ("head", "shaft") or not 0 <= index < len(path)
                    or path[index].source != "missing"):
                continue
            ends = [(distance(path[start].point, _box_corner(box, (h, v))), (h, v), box)
                    for box in detections[start].shafts for h in (0, 1) for v in (0, 1)]
            if not ends:
                continue
            error, which, box = min(ends)
            if error > 0.02 * diagonal:
                continue
            last = start
            while (0 <= index < len(path) and path[index].source == "missing"
                   and abs(index - last) <= 2):
                following = [(distance(_box_corner(box, which), _box_corner(other, which)), other)
                             for other in detections[index].shafts
                             if 0.6 * _box_length(box) <= _box_length(other) <= 1.3 * _box_length(box)]
                if following:
                    moved, other = min(following)
                    if moved > 0.06 * diagonal:
                        break
                    box, last = other, index
                    x, y = _box_corner(box, which)
                    if min(x, y, width - x, height - y) >= 0.002 * diagonal:
                        path[index] = Sample((x, y), "shaft", True)
                        followed.add(index)
                index += step
    _move_followed_to_head(path, detections, followed, fps, width, height, diagonal)


def _move_followed_to_head(path: list[Sample], detections: list[Detection], followed: set[int],
                           fps: float, width: int, height: int, diagonal: float) -> None:
    """Shift followed shaft ends from the hosel onto the head, as _move_tips_to_head does.

    No frame right next to them shows both, so the offset is taken from the nearest such
    frames on each side within about half a second, and only when both sides agree
    (Golf_FaceOn_RH_1797507544125: 120-123 were a dent of about 60 px in the backswing).
    """
    known = {i: np.subtract(sample.point, detections[i].shaft_tip)
             for i, sample in enumerate(path)
             if sample.source == "head" and detections[i].shaft_tip is not None
             and not at_border(detections[i].shaft_tip, (0, 0, width, height), diagonal)}
    reach = round(0.55 * fps)

    def side(frames: list[int]) -> tuple[float, np.ndarray] | None:
        values = [known[i] for i in frames[:3]]
        if len(values) < 2:
            return None
        median = np.median(values, axis=0)
        if (np.linalg.norm(median) > 0.04 * diagonal
                or max(np.linalg.norm(np.subtract(values, median), axis=1)) > 0.01 * diagonal):
            return None
        return float(np.mean(frames[:3])), median

    ordered = sorted(followed)
    runs = np.split(np.asarray(ordered, dtype=int), np.flatnonzero(np.diff(ordered) > 2) + 1) \
        if ordered else []
    for run in runs:
        first, last = int(run[0]), int(run[-1])
        before = side(sorted((i for i in known if first - reach <= i < first), reverse=True))
        after = side(sorted(i for i in known if last < i <= last + reach))
        if before is None or after is None or np.linalg.norm(before[1] - after[1]) > 0.025 * diagonal:
            continue
        for index in map(int, run):
            ratio = (index - before[0]) / (after[0] - before[0])
            x, y = np.rint(path[index].point + before[1] * (1 - ratio) + after[1] * ratio).astype(int)
            path[index] = Sample((min(width - 1, max(0, int(x))), min(height - 1, max(0, int(y)))),
                                 "shaft", True)


def _fix_swapped_tips(detections: list[Detection], diagonal: float) -> list[Detection]:
    """Use one end of the shaft while its box stays in place.

    With the club behind the player's head at the top, the hands are detected near either end
    of the shaft in turn, and the tip jumped to the grip and back (Golf_FaceOn_RH_1797507544125:
    160-172). The club cannot turn end for end while its box hardly moves, so when the tip is
    at the same end at the start and the finish of such a stretch, that end is used throughout.

    Where the head itself was detected in the stretch, it decides (miyu.mp4: at 128 the tip was
    at the hands, which bent the line into the body from 117 on).
    """
    result = list(detections)

    def tip_end(index: int):
        tip = detections[index].shaft_tip
        for box in detections[index].shafts:
            for which in ((0, 0), (0, 1), (1, 0), (1, 1)):
                if tip is not None and _box_corner(box, which) == tip:
                    return which, box
        return None

    def settle(track: dict[int, Box]) -> None:
        tips = {i: found[0] for i in track if (found := tip_end(i)) is not None}
        if len(tips) < 3:
            return
        votes = []
        for i, box in track.items():
            head = detections[i].head
            if head is not None and detections[i].confidence >= STRONG_HEAD:
                gap, which = min((distance(head, _box_corner(box, (h, v))), (h, v))
                                 for h in (0, 1) for v in (0, 1))
                if gap <= 0.04 * diagonal:
                    votes.append(which)
        if len(votes) >= 2:
            # The far end from the head is the grip, also where the club passes the vertical.
            for end in ((0, 0), (0, 1), (1, 0), (1, 1)):
                if votes.count(end) >= 0.8 * len(votes):
                    for i, which in tips.items():
                        if which == (1 - end[0], 1 - end[1]):
                            result[i] = replace(detections[i], shaft_tip=_box_corner(track[i], end))
                    return
        ordered = list(tips.values())
        end = ordered[0]
        other = (1 - end[0], 1 - end[1])
        if ordered[-1] != end or other not in ordered or 3 * ordered.count(end) < len(ordered):
            return
        for i, which in tips.items():
            if which == other:
                result[i] = replace(detections[i], shaft_tip=_box_corner(track[i], end))

    track: dict[int, Box] = {}
    for index, detection in enumerate(detections):
        found = tip_end(index)
        if track:
            box = track[index - 1]
            near = [(distance(box[:2], other[:2]) + distance(box[2:], other[2:]), other)
                    for other in detection.shafts
                    if distance(box[:2], other[:2]) <= 0.03 * diagonal
                    and distance(box[2:], other[2:]) <= 0.03 * diagonal]
            if near:
                track[index] = min(near)[1]
                continue
            settle(track)
            track = {}
        if found is not None:
            track = {index: found[1]}
    settle(track)

    # A single frame between others without a tip: the end beside the next head counts.
    for index, detection in enumerate(result):
        found = tip_end(index)
        if found is None or detection.head is not None or result[index].shaft_tip != detections[index].shaft_tip:
            continue
        opposite = _box_corner(found[1], (1 - found[0][0], 1 - found[0][1]))
        heads = [detections[j].head for j in (index - 1, index + 1)
                 if 0 <= j < len(detections) and detections[j].confidence >= STRONG_HEAD]
        if heads and all(distance(head, opposite) <= 0.06 * diagonal
                         and distance(head, detection.shaft_tip) >= 0.12 * diagonal for head in heads):
            result[index] = replace(detection, shaft_tip=opposite)
    return result


def _drop_merged_shafts(detections: list[Detection], diagonal: float) -> list[Detection]:
    """Drop a shaft box that is suddenly much longer than next to it, where the head was seen.

    In front of trees the box of one frame ran on past the head, and the line went there and
    back (outdoor 720p: 52, twice as long as at 53).
    """
    def club(index: int) -> tuple[Point, Box] | None:
        if not 0 <= index < len(detections) or detections[index].shaft_tip is None:
            return None
        tip = detections[index].shaft_tip
        return next(((tip, box) for box in detections[index].shafts
                     if any(_box_corner(box, (h, v)) == tip for h in (0, 1) for v in (0, 1))), None)

    result = list(detections)
    for index, detection in enumerate(detections):
        current = club(index)
        if current is None:
            continue
        for other in (index - 1, index + 1):
            beside = club(other)
            if beside is None or detections[other].head is None:
                continue
            if (detections[other].confidence >= STRONG_HEAD
                    and distance(detections[other].head, beside[0]) <= 0.04 * diagonal
                    and _box_length(current[1]) > 1.4 * _box_length(beside[1])
                    and distance(current[0], beside[0]) > 0.05 * diagonal
                    and (detection.head is None
                         or distance(detection.head, current[0]) > 0.04 * diagonal)):
                result[index] = replace(detection, shaft_tip=None, shafts=tuple(
                    box for box in detection.shafts if box != current[1]))
    return result


def _keep_head_at_shaft(detections: list[Detection], fps: float, diagonal: float) -> list[Detection]:
    """Of several heads in one frame, take the one where the shaft says it is.

    Flying turf looks like a head and often scores higher (outdoor 720p: 149-151 and 222-235);
    the line followed it off the club. The head keeps its place relative to the shaft tip from
    one frame to the next, so that place is compared, not only the distance to the tip.
    """
    result = list(detections)
    offset, seen = None, -len(detections)
    for index, detection in enumerate(detections):
        tip, head = detection.shaft_tip, detection.head
        if tip is None or head is None:
            continue
        near = 0.03 * diagonal
        if offset is not None and index - seen <= max(3, round(fps * 0.2)) and len(detection.heads) > 1:
            expected = (tip[0] + offset[0], tip[1] + offset[1])
            point, score = min(detection.heads, key=lambda hit: distance(hit[0], expected))
            gap = distance(point, expected)
            if gap <= near and distance(head, expected) > gap + 0.005 * diagonal \
                    and distance(point, head) > 0.01 * diagonal:
                # The score was lowered by the turf beside it, not by a doubtful position.
                result[index] = replace(detection, head=point, confidence=max(score, STRONG_HEAD))
                head = point
        if distance(head, tip) <= near:
            offset, seen = (head[0] - tip[0], head[1] - tip[1]), index
    return result


def _drop_resting_shafts(detections: list[Detection], fps: float, diagonal: float) -> list[Detection]:
    """Drop shaft boxes that rest for some frames while the head passes by.

    The belt of the player was taken for the club in the four frames whose head was missed, and
    bent the backswing (Video_2025-04-08: 53-56). Between the heads found before and after, the
    club goes on moving; a box that stays where it is cannot be the club.
    """
    heads = [i for i, d in enumerate(detections) if d.head is not None and d.confidence >= STRONG_HEAD]
    longest = max(4, round(0.3 * fps))
    result = list(detections)
    for left, right in zip(heads, heads[1:]):
        if not 4 <= right - left <= longest:
            continue
        speed = distance(detections[left].head, detections[right].head) / (right - left)
        if speed * fps / 30 < 0.012 * diagonal:
            continue
        for box in detections[left + 1].shafts + detections[left + 2].shafts:
            resting = {}
            for i in range(left + 1, right):
                same = [other for other in detections[i].shafts
                        if max(distance(box[:2], other[:2]), distance(box[2:], other[2:])) <= 0.012 * diagonal]
                if same:
                    resting[i] = same
            if len(resting) < 3 or max(resting) - min(resting) < 0.024 * diagonal / speed:
                continue
            for i, same in resting.items():
                shafts = tuple(other for other in result[i].shafts if other not in same)
                tip = result[i].shaft_tip
                on_box = tip is not None and any(
                    distance(tip, _box_corner(other, (h, v))) <= 1 for other in same for h in (0, 1) for v in (0, 1))
                result[i] = replace(result[i], shafts=shafts, shaft_tip=None if on_box else tip)
    return result


def _drop_background_shafts(detections: list[Detection], diagonal: float) -> list[Detection]:
    """Drop shaft boxes that stay where they are while the head is somewhere else.

    The pipes of a training aid and the wires of the net look like shafts in every frame
    (MIYU_AID: the line jumped to a pipe at 208-212 and 251-277). A club box always has the
    head at one of its ends, so a place that had a box in several frames whose head was
    clearly seen elsewhere is not the club, in any frame.

    A pipe can also be taken for the club just while the head is not detected
    (Video_2025-04-14: 56-69 and 158-172, with the head seen elsewhere only at 70 and 71).
    Then a box that stays there in many frames without a head at it counts as well.
    """
    near, same = 0.06 * diagonal, 0.015 * diagonal

    def head_near(point: Point, box: Box) -> bool:
        return min(distance(point, _box_corner(box, (h, v))) for h in (0, 1) for v in (0, 1)) <= near

    def alike(a: Box, b: Box, limit: float) -> bool:
        return distance(a[:2], b[:2]) <= limit and distance(a[2:], b[2:]) <= limit

    evidence: list[list] = []  # [box, frames with the head elsewhere]
    for detection in detections:
        if detection.head is None or detection.confidence < 0.5:
            continue
        for box in detection.shafts:
            if head_near(detection.head, box):
                continue
            for entry in evidence:
                if alike(entry[0], box, same):
                    entry[1] += 1
                    break
            else:
                evidence.append([box, 1])

    def without_head(place: Box) -> int:
        return sum(any(alike(place, box, 1.5 * same) and not any(
            score >= STRONG_HEAD and head_near(point, box) for point, score in detection.heads)
            for box in detection.shafts) for detection in detections)

    background = [box for box, count in evidence
                  if count >= 5 or (count >= 2 and without_head(box) >= 10)]
    if not background:
        return detections

    def covered(box: Box) -> bool:
        """The same pipe, partly hidden behind the hands: one end stays, the other is on it."""
        for other in background:
            a, b = np.asarray(other[:2], dtype=float), np.asarray(other[2:], dtype=float)
            length = np.linalg.norm(b - a)
            for fixed, moved in ((box[2:], box[:2]), (box[:2], box[2:])):
                end = other[2:] if fixed == box[2:] else other[:2]
                along = float((np.asarray(moved) - a) @ (b - a)) / length ** 2
                beside = np.linalg.norm(a + along * (b - a) - moved)
                if (distance(fixed, end) <= same and 0 <= along <= 1 and beside <= 0.4 * same
                        and distance(box[:2], box[2:]) >= 0.6 * length):
                    return True
        return False

    def is_background(box: Box) -> bool:
        return any(alike(other, box, 1.5 * same) for other in background) or covered(box)

    result = []
    for detection in detections:
        kept = tuple(box for box in detection.shafts if not is_background(box))
        tip = detection.shaft_tip
        if tip is not None and len(kept) < len(detection.shafts) and not any(
                _box_corner(box, (h, v)) == tip for box in kept for h in (0, 1) for v in (0, 1)):
            tip = None
        result.append(replace(detection, shaft_tip=tip, shafts=kept))
    return result
