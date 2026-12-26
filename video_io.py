"""Normalize phone video and render an MP4 with a cumulative club-head trail."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import imageio_ffmpeg
import numpy as np

from tracking import Sample
from trajectory import curve_segments, dashed

MAX_SECONDS = 30
MAX_FRAMES = 1800
WINDOWS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class TrailStyle:
    before: str = "#127EFF"
    after: str = "#FF3024"
    thickness: int = 4
    dashed: bool = True  # Dashes where the player hides the club after impact.
    follow: str = "#FFE31A"

    def colors_bgr(self) -> tuple[tuple[int, ...], ...]:
        """Backswing, downswing and follow-through."""
        return tuple(tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))
                     for color in (self.before, self.after, self.follow))


DEFAULT_TRAIL_STYLE = TrailStyle()
# Opacity of the dark edge around the line (0xb0 in SwingTrace Android).
OUTLINE_OPACITY = 0xB0
SHAFT_EXTENSION = 2.2
# Length of a dash and of the space after it, in line widths (the round ends take one of them).
DASH, GAP = 2.8, 2.4


@dataclass(frozen=True)
class ShaftPlane:
    start: int
    points: tuple[tuple[float, float], tuple[float, float]]

    def draw(self, frame: np.ndarray, index: int) -> None:
        if index < self.start:
            return
        height, width = frame.shape[:2]
        (ax, ay), (bx, by) = self.points
        first = (round(ax * (width - 1)), round(ay * (height - 1)))
        last = (round((ax + (bx - ax) * SHAFT_EXTENSION) * (width - 1)),
                round((ay + (by - ay) * SHAFT_EXTENSION) * (height - 1)))
        cv2.line(frame, first, last, (255, 255, 255), 2, cv2.LINE_AA)


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frames: int


def ffmpeg() -> list[str]:
    return [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]


def run_ffmpeg(args: list[str], tick=None) -> None:
    """Run FFmpeg, calling tick(elapsed_seconds) while it works so the caller can stop it."""
    started = time.monotonic()
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(ffmpeg() + args, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=errors,
                                   creationflags=WINDOWS_FLAGS)
        try:
            while True:
                try:
                    returncode = process.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    if elapsed > 180:
                        raise RuntimeError("動画の変換に時間がかかりすぎました。短い動画でお試しください。")
                    if tick is not None:
                        tick(elapsed)
        finally:
            # Also stops FFmpeg when the cancel button interrupts the script.
            if process.poll() is None:
                process.kill()
                process.wait()
        if returncode:
            errors.seek(0)
            details = errors.read().decode(errors="replace").strip()
            raise RuntimeError(f"動画を変換できませんでした。{details[-500:]}")


@contextmanager
def open_video(path: Path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not capture.isOpened():
            raise RuntimeError("動画を開けませんでした。MP4またはMOVでお試しください。")
        yield capture
    finally:
        capture.release()


def normalize(source: Path, output: Path, tick=None) -> VideoInfo:
    scale = "scale='min(1920,iw)':'min(1920,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
    run_ffmpeg([
        "-threads", "2", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
        "-t", str(MAX_SECONDS + 1), "-filter_threads", "2", "-vf", scale,
        "-fps_mode", "cfr", "-c:v", "libx264", "-threads:v", "2",
        "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-movflags", "+faststart", str(output),
    ], tick)
    with open_video(output) as capture:
        info = VideoInfo(capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    if info.frames < 1 or not np.isfinite(info.fps) or info.fps <= 0:
        raise RuntimeError("動画のフレーム情報を取得できませんでした。")
    if info.frames > MAX_FRAMES or info.frames / info.fps > MAX_SECONDS + 0.05:
        raise RuntimeError(f"{MAX_SECONDS}秒・{MAX_FRAMES:,}コマ以内のスイング動画に切り詰めてください。")
    return info


ORIGINAL_MAX_SIDE = 3840


def prepare_original(source: Path, output: Path, analysis: VideoInfo, max_fps: float | None,
                     max_seconds: float, tick=None) -> VideoInfo:
    """Decode the original video with the same frame timing as the analysis video, at full size.

    The analysis video was made with the same frame filters plus a smaller scale, so the frames
    match one to one. Sizes above 4K are reduced to a long side of 3840 px.
    """
    filters = [f"scale=w='min({ORIGINAL_MAX_SIDE},iw)':h='min({ORIGINAL_MAX_SIDE},ih)':"
               "force_original_aspect_ratio=decrease:force_divisible_by=2", "setsar=1"]
    if max_fps is not None:
        filters.append(f"fps='min(source_fps,{max_fps:g})'")
    args = ["-nostdin", "-threads", "2", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
            "-t", str(max_seconds + 1), "-filter_threads", "2", "-vf", ",".join(filters)]
    if max_fps is None:
        args += ["-fps_mode", "cfr"]
    args += ["-c:v", "libx264", "-threads:v", "2", "-preset", "veryfast", "-crf", "16",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(output)]
    try:
        run_ffmpeg(args, tick)
        with open_video(output) as capture:
            info = VideoInfo(capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                             int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if info.frames != analysis.frames or abs(info.fps - analysis.fps) > 0.01:
            raise RuntimeError("元の動画と解析した動画のコマが一致しません。解析に使った動画と同じものを選ぶか、"
                               "解析用の解像度で保存してください。")
        if abs(info.width / info.height - analysis.width / analysis.height) > 0.01:
            raise RuntimeError("元の動画と解析した動画の縦横の比率が一致しません。同じ動画を選んでください。")
        return info
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def scale_path(path: list[Sample], sx: float, sy: float) -> list[Sample]:
    """Head positions moved from the analysis size to another size of the same video."""
    return [sample if sample.point is None else
            replace(sample, point=(round(sample.point[0] * sx), round(sample.point[1] * sy)))
            for sample in path]


def analyze(path: Path, info: VideoInfo, detector, image_size: int, progress):
    detections = []
    with open_video(path) as capture:
        for start in range(0, info.frames, 4):
            frames = []
            for _ in range(min(4, info.frames - start)):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("動画の途中に読み取れないコマがありました。")
                frames.append(frame)
            detections.extend(detector.predict(frames, image_size))
            progress(len(detections), info.frames)
    return detections


def read_frame(path: Path, index: int) -> np.ndarray:
    with open_video(path) as capture:
        if index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
    if not ok:
        raise RuntimeError("このコマを読み込めませんでした。")
    return frame


class Trail:
    def __init__(self, path: list[Sample], width: int, height: int, split: int | None, end: int,
                 style: TrailStyle = DEFAULT_TRAIL_STYLE, hidden: tuple[int, int] | None = None,
                 impact: int | None = None):
        self.split = split
        self.impact = impact
        self.end = end
        self.thickness = max(1, round(style.thickness * min(height, width) / 1080))
        self.marker_radius = max(2, round(min(height, width) / 270)) + 4
        self.colors = style.colors_bgr()
        self.masks = tuple(np.zeros((height, width), dtype=np.uint8) for _ in self.colors)
        # A dark edge under all colors, as in SwingTrace Android, so the line stays clear over
        # bright clothes and dark nets alike.
        self.outline = np.zeros((height, width), dtype=np.uint8)
        self.curves = {i: [line] for i, line in curve_segments(path, end, width, height).items()}
        if style.dashed and hidden is not None and hidden[1] < end:
            # Up to and including the piece that reaches the first frame seen again.
            self.curves.update(dashed({i: lines[0] for i, lines in self.curves.items()},
                                      hidden[0], hidden[1] + 1, DASH * self.thickness, GAP * self.thickness))

    def phase(self, index: int) -> int:
        if self.split is None or index <= self.split:
            return 0
        return 2 if self.impact is not None and index > self.impact else 1

    def extend(self, index: int) -> None:
        lines = self.curves.get(index)
        if lines:
            cv2.polylines(self.outline, lines, False, OUTLINE_OPACITY, self.thickness + 2,
                          cv2.LINE_AA, shift=4)
            mask = self.masks[self.phase(index)]
            cv2.polylines(mask, lines, False, 255, self.thickness, cv2.LINE_AA, shift=4)

    def composite(self, frame: np.ndarray, sample: Sample, index: int, *, review=False,
                  marker=True) -> None:
        for mask, color in ((self.outline, (0, 0, 0)), *zip(self.masks, self.colors)):
            indices = np.nonzero(mask)
            opacity = mask[indices].astype(np.float32)[:, None] / 255.0
            frame[indices] = frame[indices] * (1 - opacity) + np.asarray(color) * opacity
        if not marker:
            return
        height, width = frame.shape[:2]
        if (sample.point is None or index > self.end
                or not (0 <= sample.point[0] < width and 0 <= sample.point[1] < height)):
            return  # no marker for a head outside the picture
        color = self.colors[self.phase(index)]
        if review and sample.source == "manual":
            color = (255, 220, 40)
        elif review and sample.suspect:
            color = (30, 175, 255)
        radius = self.marker_radius
        cv2.circle(frame, sample.point, radius + 1, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.circle(frame, sample.point, radius, color, 2, cv2.LINE_AA)


def preview_jpeg(source: Path, path: list[Sample], index: int, show_trail: bool,
                 *, split: int | None, end: int, review_sample: Sample,
                 style: TrailStyle = DEFAULT_TRAIL_STYLE, shaft_plane: ShaftPlane | None = None,
                 hidden: tuple[int, int] | None = None, impact: int | None = None) -> bytes:
    frame = read_frame(source, index)
    if shaft_plane is not None:
        shaft_plane.draw(frame, index)
    height, width = frame.shape[:2]
    trail = Trail(path, width, height, split, end, style, hidden, impact)
    if show_trail:
        for i in range(1, min(index, end) + 1):
            trail.extend(i)
    trail.composite(frame, review_sample, index, review=True)
    ratio = min(1.0, 960 / max(height, width))
    if ratio < 1:
        frame = cv2.resize(frame, (round(width * ratio), round(height * ratio)),
                           interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("確認画像を作成できませんでした。")
    return jpeg.tobytes()


def export_video(source: Path, info: VideoInfo, path: list[Sample], target: Path, progress,
                 *, split: int | None, end: int, style: TrailStyle = DEFAULT_TRAIL_STYLE,
                 shaft_plane: ShaftPlane | None = None, hidden: tuple[int, int] | None = None,
                 impact: int | None = None) -> None:
    if len(path) != info.frames or not any(sample.point is not None for sample in path[:end + 1]):
        raise RuntimeError("保存できる軌道がありません。")
    trail = Trail(path, info.width, info.height, split, end, style, hidden, impact)
    temporary = target.with_name("exporting.mp4")
    command = ffmpeg() + [
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{info.width}x{info.height}",
        "-framerate", f"{info.fps:.12g}", "-i", "pipe:0", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy", "-t", f"{info.frames / info.fps:.9f}",
        "-c:v", "libx264", "-threads:v", "2", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ]
    try:
        with tempfile.TemporaryFile() as errors, open_video(source) as capture:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors,
                                  creationflags=WINDOWS_FLAGS) as encoder:
                try:
                    for index, sample in enumerate(path):
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError("出力中に動画のコマを読み取れませんでした。")
                        if shaft_plane is not None:
                            shaft_plane.draw(frame, index)
                        trail.extend(index)
                        # The ring marks the head for checking it while reviewing; in the
                        # saved video the line's tip already shows where the head is.
                        trail.composite(frame, sample, index, marker=False)
                        encoder.stdin.write(frame.tobytes())
                        if index % 8 == 0 or index + 1 == info.frames:
                            progress(index + 1, info.frames)
                    encoder.stdin.close()
                    if encoder.wait(timeout=90):
                        raise RuntimeError("MP4エンコーダーが停止しました。")
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired) as error:
                    errors.seek(0)
                    detail = errors.read().decode(errors="replace").strip()
                    raise RuntimeError(f"MP4を書き出せませんでした。{detail[-500:]}") from error
                finally:
                    if encoder.poll() is None:
                        encoder.kill()
                        encoder.wait()
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
