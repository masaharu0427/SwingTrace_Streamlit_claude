"""SwingTrace review and export app (NiceGUI version for Hugging Face Spaces)."""
from __future__ import annotations

import asyncio
from base64 import b64encode
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import re
from shutil import copyfileobj, rmtree
import tempfile
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

from cpu_limits import configure_threads

CPU_THREADS = configure_threads()  # Must run before cv2 / numpy / torch are imported.

import cv2  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from nicegui import Client, app, background_tasks, run, ui  # noqa: E402

from follow import find_follow_heads  # noqa: E402
from motion import fill_blurred_heads  # noqa: E402
from tracking import Detection, Detector, estimate_path  # noqa: E402
from trajectory import estimate_timing, hidden_range, lowest_frame, render_trajectory, swing_fps  # noqa: E402
from zoom import find_turned_heads  # noqa: E402
from video_io import (  # noqa: E402
    DEFAULT_TRAIL_STYLE, MAX_FRAMES, MAX_SECONDS, SHAFT_EXTENSION, ShaftPlane, TrailStyle,
    VideoInfo, analyze, export_video, normalize, open_video, prepare_original, preview_jpeg, run_ffmpeg,
    scale_path,
)

DEFAULT_SHAFT_POINTS = ((.70, .85), (.52, .52))
MAX_UPLOAD_MB = 200
CHUNK_BYTES = 1024 * 1024
MOBILE_MAX_SECONDS = 60
MOBILE_MAX_FPS = 60
MOBILE_MAX_SIDE = 1920
COMPRESSED_MAX_SIDE = 1280

JOBS_ROOT = Path(tempfile.gettempdir()) / "swingtrace-jobs"
UPLOADS_ROOT = Path(tempfile.gettempdir()) / "swingtrace-uploads"
JOB_TTL_SECONDS = 24 * 60 * 60
UPLOAD_TTL_SECONDS = 2 * 60 * 60
JOB_ID = re.compile(r"[0-9a-f]{32}")
TRANSFER_ID = re.compile(r"[A-Za-z0-9-]{8,80}")
MEDIA_URL = "/swingtrace-media"
# Editing state that is written to disk so a reload of the page can restore it.
SAVED_FIELDS = ("split", "impact", "end", "follow_end", "drawing_scope", "trail_style", "shaft_start",
                "shaft_points", "style_changed", "shaft_changed", "tracking_seconds",
                "upload_kind", "export_original", "auto_export_pending", "swing_fps")

STATUS = {
    "head": "AI検出",
    "shaft": "シャフトから推定",
    "interpolated": "前後のコマから補間",
    "missing": "未検出",
    "manual": "手動修正済み",
    "excluded": "軌道から除外",
}
METHODS = {
    "normal": "通常（PCなど）",
    "mobile": "Android向け（分割送信）",
    "compressed": "縮小して送信",
}

cv2.setNumThreads(CPU_THREADS)
print(f"[SwingTrace] compute threads: {CPU_THREADS} (host CPUs: {os.cpu_count()})", flush=True)

JOBS_ROOT.mkdir(parents=True, exist_ok=True)
UPLOADS_ROOT.mkdir(parents=True, exist_ok=True)
app.add_media_files(MEDIA_URL, JOBS_ROOT)


_handle_disconnect = Client.handle_disconnect


def _keep_newer_connection(self: Client, socket_id: str) -> None:
    """NiceGUI 2.24 forgets the browser tab when any connection of a page ends. After a phone
    has reconnected, the old connection times out only later; from then on the server ignored
    every button of the page although it was connected again."""
    tab_id = self.tab_id
    _handle_disconnect(self, socket_id)
    if any(count > 0 for count in self._num_connections.values()):
        self.tab_id = tab_id


Client.handle_disconnect = _keep_newer_connection
_prune_instances = Client.prune_instances


def _prune_unless_waiting(**kwargs) -> None:
    """Every 10 seconds NiceGUI also removed pages that were still within reconnect_timeout,
    for example while a video was being chosen on the phone."""
    waiting = {key: client for key, client in Client.instances.items()
               if client._delete_tasks and not client.has_socket_connection}
    for key in waiting:
        del Client.instances[key]
    try:
        _prune_instances(**kwargs)
    finally:
        Client.instances.update(waiting)


Client.prune_instances = staticmethod(_prune_unless_waiting)


class Cancelled(Exception):
    """Raised from progress callbacks when the user presses a cancel button."""


# --------------------------------------------------------------------------------------
# Shared model
# --------------------------------------------------------------------------------------
_detector: Detector | None = None
_detector_lock = threading.Lock()


def get_detector() -> Detector:
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = Detector()
        return _detector


# --------------------------------------------------------------------------------------
# Chunked uploads (used by the "縮小して送信" and "Android向け（分割送信）" pickers)
# --------------------------------------------------------------------------------------
TRANSFERS: dict[str, dict] = {}
TRANSFERS_LOCK = threading.Lock()


def remove_old_uploads() -> None:
    limit = time.time() - UPLOAD_TTL_SECONDS
    with TRANSFERS_LOCK:
        for transfer_id, state in list(TRANSFERS.items()):
            if state["created"] < limit:
                TRANSFERS.pop(transfer_id, None)
    for directory in UPLOADS_ROOT.iterdir():
        try:
            if directory.stat().st_mtime < limit:
                rmtree(directory, ignore_errors=True)
        except OSError:
            pass


def upload_failure(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.post("/api/swingtrace/upload/{transfer_id}/begin")
async def upload_begin(transfer_id: str, request: Request):
    if not TRANSFER_ID.fullmatch(transfer_id):
        return upload_failure("送信IDが不正です。")
    try:
        body = await request.json()
    except ValueError:
        return upload_failure("送信データが不正です。")
    size, name = body.get("size"), body.get("name")
    if type(size) is not int or not 0 < size <= MAX_UPLOAD_MB * 1024 * 1024:
        return upload_failure(f"空の動画、または{MAX_UPLOAD_MB}MBを超える動画です。")
    if not isinstance(name, str) or not 0 < len(name) <= 512:
        return upload_failure("ファイル名が不正です。")
    remove_old_uploads()
    directory = UPLOADS_ROOT / uuid4().hex
    directory.mkdir(parents=True)
    with TRANSFERS_LOCK:
        previous = TRANSFERS.pop(transfer_id, None)
        if previous:
            rmtree(previous["dir"], ignore_errors=True)
        TRANSFERS[transfer_id] = dict(name=name, size=size, dir=directory, path=directory / "video",
                                      received=0, next_seq=0, created=time.time())
    return {"next_seq": 0}


@app.post("/api/swingtrace/upload/{transfer_id}/{seq}")
async def upload_chunk(transfer_id: str, seq: int, request: Request):
    with TRANSFERS_LOCK:
        state = TRANSFERS.get(transfer_id)
    if state is None:
        return upload_failure("送信が見つかりません。もう一度送信してください。", 404)
    data = await request.body()
    if seq < state["next_seq"]:  # A retried chunk that already arrived.
        return {"next_seq": state["next_seq"]}
    if seq != state["next_seq"]:
        return upload_failure("動画の一部を受信できませんでした。もう一度送信してください。")
    expected = min(CHUNK_BYTES, state["size"] - state["received"])
    if not expected or len(data) != expected:
        return upload_failure("動画の一部を受信できませんでした。もう一度送信してください。")
    try:
        with state["path"].open("ab") as output:
            output.write(data)
    except OSError:
        return upload_failure("サーバーに動画を保存できませんでした。", 500)
    state["next_seq"] += 1
    state["received"] += len(data)
    return {"next_seq": state["next_seq"], "complete": state["received"] == state["size"]}


@dataclass
class Upload:
    name: str
    size: int
    path: Path
    kind: str  # "normal", "mobile" or "compressed"


# --------------------------------------------------------------------------------------
# Job storage (survives a page reload for 24 hours)
# --------------------------------------------------------------------------------------
def remove_old_jobs(keep: str | None = None) -> None:
    if not JOBS_ROOT.is_dir():
        return
    limit = time.time() - JOB_TTL_SECONDS
    for directory in JOBS_ROOT.iterdir():
        try:
            if directory.name != keep and directory.stat().st_mtime < limit:
                rmtree(directory, ignore_errors=True)
        except OSError:
            pass


def save_detections(directory: Path, detections: list[Detection]) -> None:
    rows = [[d.head, d.confidence, d.shaft_tip, d.heads, d.shafts] for d in detections]
    (directory / "detections.json").write_text(json.dumps(rows), encoding="utf-8")


def load_detections(directory: Path) -> list[Detection]:
    def point(value):
        return None if value is None else (int(value[0]), int(value[1]))

    rows = json.loads((directory / "detections.json").read_text(encoding="utf-8"))
    return [Detection(point(head), float(confidence), point(tip),
                      tuple((point(p), float(score)) for p, score in heads),
                      tuple(tuple(int(v) for v in box) for box in shafts))
            for head, confidence, tip, heads, shafts in rows]


def save_job(job) -> None:
    """Write the editable state so an accidental reload does not lose it."""
    state = {name: job.get(name) for name in SAVED_FIELDS}
    state.update(
        info=[job["info"].fps, job["info"].width, job["info"].height, job["info"].frames],
        image_size=job["image_size"], filename=job["filename"],
        corrections={str(i): p for i, p in job.get("corrections", {}).items()},
        frame=job.get("frame", 1), shaft_enabled=bool(job.get("shaft_enabled")),
    )
    text = json.dumps(state, ensure_ascii=False)
    if text == job.get("saved_state"):
        return
    try:
        partial = job["dir"] / "state.json.partial"
        partial.write_text(text, encoding="utf-8")
        partial.replace(job["dir"] / "state.json")
    except OSError:
        return
    job["saved_state"] = text


def restore_job(job_id: str):
    directory = JOBS_ROOT / job_id
    if not JOB_ID.fullmatch(job_id) or not (directory / "normalized.mp4").is_file():
        return None
    try:
        state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
        detections = load_detections(directory)
        fps, width, height, frames = state["info"]
        info = VideoInfo(float(fps), int(width), int(height), int(frames))
        if len(detections) != info.frames:
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    export = directory / "swingtrace.mp4"
    job = {
        "id": job_id, "dir": directory, "source": directory / "normalized.mp4", "info": info,
        "detections": detections, "image_size": int(state["image_size"]),
        "filename": str(state["filename"]), "export": export if export.is_file() else None,
        "corrections": {int(i): None if p is None else tuple(p)
                        for i, p in state.get("corrections", {}).items()},
    }
    for name in SAVED_FIELDS:
        value = state.get(name)
        if value is not None:
            job[name] = value
    if "trail_style" in job:
        # Saved before dashes (three values) or before the follow-through color (four).
        saved = tuple(job["trail_style"])
        job["trail_style"] = saved + (DEFAULT_TRAIL_STYLE.dashed, DEFAULT_TRAIL_STYLE.follow)[len(saved) - 3:]
    if "shaft_points" in job:
        job["shaft_points"] = tuple(tuple(p) for p in job["shaft_points"])
    frame = state.get("frame", 1)
    job["frame"] = frame if type(frame) is int and 1 <= frame <= info.frames else 1
    job["shaft_enabled"] = bool(state.get("shaft_enabled"))
    job["saved_state"] = None
    return job


def discard_job(job) -> None:
    rmtree(job["dir"], ignore_errors=True)


def invalidate_export(job) -> None:
    if job["export"] is not None:
        job["export"].unlink(missing_ok=True)
        job["export"] = None


def original_file(job) -> Path | None:
    """The original video kept on the server (not available after 縮小して送信 until chosen again)."""
    return next((path for path in sorted(job["dir"].glob("original.*")) if path.is_file()), None)


def original_export_source(job, tick=None) -> tuple[Path, VideoInfo]:
    """Full-size video with the same frames as the analysis video, made once per job."""
    output = job["dir"] / "export_source.mp4"
    analysis = job["info"]
    if output.is_file():
        with open_video(output) as capture:
            info = VideoInfo(capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if info.frames == analysis.frames:
            return output, info
        output.unlink(missing_ok=True)
    source = original_file(job)
    if source is None:
        raise RuntimeError("元の動画を選んでください。")
    normal = job.get("upload_kind") == "normal"
    info = prepare_original(source, output, analysis, None if normal else MOBILE_MAX_FPS,
                            MAX_SECONDS if normal else MOBILE_MAX_SECONDS, tick)
    return output, info


def change_shaft_plane(job, start: int | None = None) -> None:
    if start is not None:
        job["shaft_start"] = start
    if job["export"] is not None:
        invalidate_export(job)
        job["shaft_changed"] = True


# --------------------------------------------------------------------------------------
# Video loading and tracking (run in a worker thread)
# --------------------------------------------------------------------------------------
def normalize_mobile(source: Path, output: Path, tick=None) -> VideoInfo:
    # Preserve the detail available to the high-resolution and shaft-crop detection passes.
    scale = (f"scale=w='min({MOBILE_MAX_SIDE},iw)':h='min({MOBILE_MAX_SIDE},ih)':"
             "force_original_aspect_ratio=decrease:"
             f"force_divisible_by=2,setsar=1,fps='min(source_fps,{MOBILE_MAX_FPS})'")
    run_ffmpeg([
        "-nostdin", "-threads", "2", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
        "-t", str(MOBILE_MAX_SECONDS + 1), "-filter_threads", "2", "-vf", scale,
        "-c:v", "libx264", "-threads:v", "2", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(output),
    ], tick)
    return inspect_mobile_video(output, MOBILE_MAX_SIDE)


def inspect_mobile_video(path: Path, max_side: int) -> VideoInfo:
    with open_video(path) as capture:
        info = VideoInfo(
            capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        if info.frames < 1 or not 0 < info.fps <= MOBILE_MAX_FPS or not capture.grab():
            raise RuntimeError("動画の映像やフレーム情報を取得できませんでした。")
    if min(info.width, info.height) <= 0 or max(info.width, info.height) > max_side:
        raise RuntimeError("動画の解像度が対応範囲を超えています。")
    if info.frames / info.fps > MOBILE_MAX_SECONDS + 0.05:
        raise RuntimeError(f"動画を{MOBILE_MAX_SECONDS}秒以内に切り出してください。")
    return info


@dataclass
class Progress:
    """Progress shared between a worker thread and the page's polling timer."""
    text: str = ""
    value: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()


@dataclass
class Work:
    """Tracking or MP4 export that goes on when the page is left, so a new page can join it."""
    progress: Progress
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    page: object = None  # The page that shows it: the newest one that joined.
    job: dict | None = None
    message: tuple[str, str] | None = None
    discard: bool = False


TRACKING: dict[str, Work] = {}
EXPORTS: dict[str, Work] = {}


async def track(work: Work, job_id: str, upload: Upload, image_size: int, settings: dict,
                previous: dict | None) -> None:
    """Independent of the page: on a phone it may be gone before the tracking is done."""
    try:
        job = await run.io_bound(start_job, upload, image_size, work.progress, job_id)
        if work.discard:
            discard_job(job)
        else:
            job.update(settings)
            save_job(job)
            work.job = job
            if previous is not None:
                discard_job(previous)
    except Cancelled:
        work.message = ("info", "自動追跡を中止しました。")
    except Exception as error:
        work.message = ("error", f"自動追跡を開始または完了できませんでした。{error}")
    finally:
        TRACKING.pop(job_id, None)
        work.finished.set()


def start_job(upload: Upload, image_size: int, progress: Progress, job_id: str | None = None) -> dict:
    job_id = job_id or uuid4().hex
    remove_old_jobs()
    root = JOBS_ROOT / job_id
    root.mkdir(parents=True)
    suffix = Path(upload.name).suffix.lower()
    input_path = root / ("original" + (suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix) else ".mp4"))
    source = root / "normalized.mp4"
    try:
        started = time.monotonic()
        with upload.path.open("rb") as data, input_path.open("wb") as file:
            copyfileobj(data, file)
        progress.text, progress.value = "動画を読み込んでいます…", None
        progress.check()

        def tick(elapsed: float) -> None:
            progress.text = f"動画を読み込んでいます… {elapsed:.0f}秒"
            progress.check()

        try:
            if upload.kind == "compressed":
                info = inspect_mobile_video(input_path, COMPRESSED_MAX_SIDE)
                input_path.replace(source)
            else:
                info = (normalize_mobile if upload.kind == "mobile" else normalize)(input_path, source, tick)
                # Kept for saving the MP4 at the original resolution (removed with the job after 24 hours).
        except RuntimeError as error:
            raise RuntimeError(f"動画は受信済みですが、読み込みに失敗しました。{error}") from error
        progress.check()
        loaded = time.monotonic()
        progress.text = "SwingTraceモデルを準備中です。初回は約40MBを取得します…"
        detector = get_detector()
        progress.check()
        progress.text, progress.value = "クラブヘッドを追跡しています…", 0.0
        tracking_started = time.monotonic()

        def step(done: int, total: int) -> None:
            progress.value = done / total
            progress.text = f"自動追跡中 · {done:,} / {total:,} コマ"
            progress.check()

        detections = analyze(source, info, detector, image_size, step)
        # From here on the time limits follow the speed of the swing, also in slow motion.
        swing = replace(info, fps=measure_swing(detections, info))
        progress.text = "トップ付近のヘッドを拡大して探しています…"
        try:
            detections = find_turned_heads(source, swing, detections, detector, progress.check)
        except (cv2.error, ValueError, IndexError) as error:
            print(f"[SwingTrace] トップ付近の再検出を省略しました: {error}", flush=True)
        progress.text = "ぶれたヘッドの位置を映像の動きから探しています…"
        try:
            detections = fill_blurred_heads(source, swing, detections)
            progress.check()
            detections = find_follow_heads(source, swing, detections)
        except (cv2.error, ValueError, IndexError) as error:
            print(f"[SwingTrace] ぶれたヘッドの補完を省略しました: {error}", flush=True)
        progress.check()
        finished = time.monotonic()
        print(f"[SwingTrace] {info.width}x{info.height} {info.fps:g}fps {info.frames}コマ: "
              f"読み込み {loaded - started:.1f}s / モデル準備 {tracking_started - loaded:.1f}s / "
              f"追跡 {finished - tracking_started:.1f}s ({(finished - tracking_started) / info.frames * 1000:.0f}ms/コマ)",
              flush=True)
        save_detections(root, detections)
    except BaseException:
        # Also runs when the analysis is stopped with the cancel button.
        rmtree(root, ignore_errors=True)
        raise
    return {
        "id": job_id, "dir": root, "source": source, "info": info,
        "detections": detections, "image_size": image_size, "swing_fps": swing.fps,
        "split": None, "impact": None, "end": None, "export": None, "frame": 1, "shaft_enabled": False,
        "filename": f"{Path(upload.name).stem}_swingtrace.mp4", "upload_kind": upload.kind,
        "tracking_seconds": round(time.monotonic() - started, 1),
    }


def measure_swing(detections, info: VideoInfo) -> float:
    return swing_fps(lambda fps: estimate_path(detections, {}, fps, info.width, info.height),
                     info.fps, info.height, info.width)


def derive(job: dict, scope: str) -> SimpleNamespace:
    """Trajectory values that only change when the editing state changes (not on seeking)."""
    key = (scope, job.get("end"), job.get("follow_end"), job.get("split"), job.get("impact"),
           tuple(sorted(job.get("corrections", {}).items())))
    cached = job.get("_derived")
    if cached is not None and cached[0] == key:
        return cached[1]
    info = job["info"]
    if job.get("swing_fps") is None:  # Saved before slow motion was measured.
        job["swing_fps"] = measure_swing(job["detections"], info)
    fps = job["swing_fps"]
    path = estimate_path(job["detections"], job.get("corrections", {}), fps, info.width, info.height)
    suggestion = estimate_timing(path, fps, info.height, info.width)
    include_follow = scope == "follow"
    end_key = "follow_end" if include_follow else "end"
    last_seen = next((i for i in reversed(range(len(path))) if path[i].point is not None), suggestion.end)
    default_end = last_seen
    if not include_follow:
        default_end = suggestion.end if suggestion.occlusion_found else -1
    manual_end = job.get(end_key)
    end = default_end if manual_end is None else manual_end
    render_path = render_trajectory(
        path, fps, info.width, info.height, end,
        occlusion_end=suggestion.end if include_follow and suggestion.occlusion_found else None,
    )
    split = job.get("split")
    split = suggestion.split if split is None else split
    split = split if split is not None and split <= end else None
    impact = job.get("impact")
    impact = lowest_frame(render_path, suggestion.impact, split, fps) if impact is None else impact
    impact = impact if split is not None and impact is not None and split < impact <= end else None
    result = SimpleNamespace(
        path=path, suggestion=suggestion, include_follow=include_follow, end_key=end_key,
        last_seen=last_seen, manual_end=manual_end, end=end, render_path=render_path, split=split,
        impact=impact,
        hidden=(hidden_range(path, suggestion.end, fps, info.height)
                if include_follow and suggestion.occlusion_found else None),
        has_tracking=any(sample.point is not None for sample in path),
        direct=sum(sample.source == "head" for sample in path),
        estimated=sum(sample.source in ("shaft", "interpolated") for sample in path),
        missing=sum(sample.source == "missing" for sample in render_path[:end + 1]),
        auto_filled=sum(before.point is None and after.point is not None
                        for before, after in zip(path[:end + 1], render_path[:end + 1])),
        can_export=end >= 0 and any(p.point is not None for p in render_path[:end + 1]),
    )
    job["_derived"] = (key, result)
    return result


# --------------------------------------------------------------------------------------
# Browser-side code
# --------------------------------------------------------------------------------------
STYLE = r"""
<style>
:root {
    color-scheme: dark;
    --golf-bg: #101c21; --golf-panel: #172a30; --golf-control: #223a42;
    --golf-border: #41616a; --golf-text: #eff7f6; --golf-muted: #bfd2d4; --golf-accent: #68e5bd;
    --q-primary: #68e5bd; --q-dark: #172a30; --q-dark-page: #101c21;
}
html, body { overscroll-behavior-y: contain; }  /* No reload by pulling down. */
html, body, body.body--dark { background: var(--golf-bg) !important; color: var(--golf-text); }
.nicegui-content { padding: 1rem; }
.st-main { width: 100%; max-width: 1000px; margin: 0 auto; gap: .75rem; }
.st-caption { color: var(--golf-muted); font-size: .875rem; line-height: 1.5; }
.st-title { font-size: 2rem; font-weight: 700; line-height: 1.2; }
.st-subheader { font-size: 1.35rem; font-weight: 600; margin-top: .5rem; }
.st-divider { border-top: 1px solid var(--golf-border); width: 100%; margin: .75rem 0; }
.st-box { padding: .6rem .9rem; border-radius: 7px; background: var(--golf-control); width: 100%; }
.st-box.error { border-left: 4px solid #ff6b6b; }
.st-box.success { border-left: 4px solid var(--golf-accent); }
.st-box.warning { border-left: 4px solid #ffc857; }
.st-box.info { border-left: 4px solid #58b4ef; }
.q-btn { text-transform: none; }
.q-btn.bg-primary { color: #102821 !important; }
.q-expansion-item { background: var(--golf-panel); border: 1px solid var(--golf-border); border-radius: 7px; width: 100%; }
.q-uploader { width: 100%; background: var(--golf-panel); }
html { scrollbar-width: thin; }
html::-webkit-scrollbar:vertical { width: 12px; }
html::-webkit-scrollbar-track:vertical { background: #101c21; }
html::-webkit-scrollbar-thumb:vertical { background: #48656c; border: 2px solid #101c21; border-radius: 6px; }
@media (pointer: coarse) { .nicegui-content { padding-right: max(1.5rem, env(safe-area-inset-right)); } }

/* Page scrollbar for touch screens */
#st-rail { position: fixed; top: 1rem; bottom: max(8px, env(safe-area-inset-bottom));
           right: max(3px, env(safe-area-inset-right)); width: 14px; z-index: 3000;
           background: #172a30; border-radius: 7px; touch-action: none; user-select: none; }
#st-rail[hidden] { display: none; }
#st-thumb { position: absolute; left: 2px; right: 2px; background: #66878e; border-radius: 5px; }

/* Review preview */
#st-review { position: relative; margin: 0 auto; width: 100%; }
#st-review img { display: block; width: 100%; user-select: none; border-radius: 7px; }
#st-shaft-editor { position: absolute; inset: 0; overflow: hidden; pointer-events: none; touch-action: none; }
#st-shaft-editor[hidden] { display: none; }
#st-shaft-editor svg { display: block; width: 100%; height: 100%; }
#st-shaft-line { stroke: white; stroke-width: 2; }
#st-shaft-hit { stroke: transparent; stroke-width: 26; pointer-events: stroke; }
#st-shaft-hit, .st-shaft-handle { touch-action: none; cursor: grab; }
.st-shaft-handle { position: absolute; width: 40px; height: 40px; transform: translate(-50%, -50%); pointer-events: auto; }
.st-shaft-handle::after { content: ""; position: absolute; inset: 12px; border-radius: 50%;
                          border: 2px solid #163c30; background: #58d6ef; }
.st-shaft-handle[data-point="1"]::after { background: #e9f38a; }
#st-review-controls { position: absolute; inset: 6px 6px auto; box-sizing: border-box; color: #eff7f6;
                      background: rgba(16, 28, 33, .92); border-radius: 7px; padding: 2px 6px 4px;
                      font: 14px system-ui, sans-serif; }
#st-review-controls.bottom { inset: auto 6px 6px; }
#st-review-controls[hidden] { display: none; }
.st-review-row { display: flex; align-items: center; gap: 6px; }
.st-review-status { justify-content: space-between; min-height: 30px; padding-left: 4px; }
#st-review button, .st-picker button, .st-share button {
    min-width: 44px; min-height: 38px; border: 1px solid #41616a; border-radius: 5px;
    color: #eff7f6; background: #223a42; font: inherit; cursor: pointer; }
#st-review button:disabled, .st-picker button:disabled, .st-share button:disabled { opacity: .45; cursor: default; }
#st-move-controls { min-height: 30px !important; border: 0 !important; background: transparent !important; }
#st-position { flex: 1; min-width: 0; margin: 0; height: 38px; accent-color: #68e5bd; cursor: pointer; touch-action: none; }
@media (pointer: coarse) { #st-review button, #st-position { min-height: 44px; } }

/* Chunked upload picker */
.st-picker { padding: 12px; background: #172a30; border: 1px solid #41616a; border-radius: 8px; width: 100%; }
.st-picker button { padding: 12px; border-radius: 6px; margin: 4px 4px 4px 0; }
.st-picker .send { background: #68e5bd; color: #102821; }
.st-picker .name { margin: 10px 0; overflow-wrap: anywhere; font-weight: bold; }
.st-picker .status { font-size: 14px; line-height: 1.6; white-space: pre-wrap; }
.st-picker progress { width: 100%; height: 18px; accent-color: #68e5bd; }
.st-picker small { display: block; margin: 8px 0; color: #bfd2d4; line-height: 1.6; }

/* Shown while the connection is being restored */
#popup { display: none !important; }
#st-cover { position: fixed; inset: 0; z-index: 9000; display: flex; align-items: center; justify-content: center;
            padding: 24px; background: rgba(16, 28, 33, .88); color: #eff7f6; text-align: center; line-height: 1.7; }
#st-cover button { margin-top: 14px; padding: 10px 18px; border: 1px solid #68e5bd; border-radius: 6px; background: #223a42; color: #eff7f6; }

/* Share */
.st-share .share { min-height: 44px; width: 100%; padding: 8px 12px; color: #102821; background: #68e5bd; border-color: #68e5bd; border-radius: 8px; }
.st-share p { margin: 6px 0 0; font-size: 14px; color: #bfd2d4; }
</style>
"""

SCRIPT = r"""
<script>
(() => {
  const waitFor = (selector, done, tries = 100) => {
    const el = document.querySelector(selector);
    if (el) return done(el);
    if (tries > 0) setTimeout(() => waitFor(selector, done, tries - 1), 50);
  };
  const eventId = () => Date.now().toString(36) + Math.random().toString(36).slice(2);
  const clamp = (value, min = 0, max = 1) => Math.max(min, Math.min(max, value));
  const percent = (value) => (value * 100) + "%";

  // ---------------- Page scrollbar for touch screens ----------------
  function mountScrollbar() {
    if (document.getElementById("st-rail")) return;
    const rail = document.createElement("div");
    rail.id = "st-rail"; rail.hidden = true; rail.tabIndex = 0;
    rail.setAttribute("role", "scrollbar"); rail.setAttribute("aria-label", "ページの縦スクロール");
    rail.setAttribute("aria-orientation", "vertical");
    rail.setAttribute("aria-valuemin", "0"); rail.setAttribute("aria-valuemax", "100");
    const thumb = document.createElement("div");
    thumb.id = "st-thumb"; rail.appendChild(thumb); document.body.appendChild(rail);
    const page = document.scrollingElement;
    const touch = matchMedia("(pointer: coarse)");
    let maxScroll = 0, travel = 0, drag = null;
    function sync() {
      maxScroll = Math.max(0, page.scrollHeight - page.clientHeight);
      rail.hidden = !touch.matches || maxScroll < 2;
      if (rail.hidden) return;
      const height = rail.clientHeight;
      const thumbHeight = Math.min(height, Math.max(44, height * page.clientHeight / page.scrollHeight));
      travel = height - thumbHeight;
      const fraction = clamp(page.scrollTop / maxScroll);
      thumb.style.height = thumbHeight + "px";
      thumb.style.top = fraction * travel + "px";
      rail.setAttribute("aria-valuenow", Math.round(fraction * 100));
    }
    function scrollAt(clientY) {
      if (!travel) return;
      const top = clientY - rail.getBoundingClientRect().top - drag.offset;
      page.scrollTop = maxScroll * clamp(top / travel);
      sync();
    }
    rail.addEventListener("pointerdown", event => {
      if (event.button !== 0 || drag || !travel) return;
      event.preventDefault();
      const box = thumb.getBoundingClientRect();
      const onThumb = event.clientY >= box.top && event.clientY <= box.bottom;
      drag = {id: event.pointerId, offset: onThumb ? event.clientY - box.top : box.height / 2};
      rail.setPointerCapture(event.pointerId);
      if (!onThumb) scrollAt(event.clientY);
    });
    rail.addEventListener("pointermove", event => { if (drag?.id === event.pointerId) scrollAt(event.clientY); });
    rail.addEventListener("lostpointercapture", event => { if (drag?.id === event.pointerId) drag = null; });
    rail.addEventListener("keydown", event => {
      const steps = {ArrowUp: -40, ArrowDown: 40, PageUp: -page.clientHeight,
                     PageDown: page.clientHeight, Home: -maxScroll, End: maxScroll};
      if (!Object.hasOwn(steps, event.key)) return;
      event.preventDefault();
      page.scrollTop += steps[event.key];
      sync();
    });
    document.addEventListener("scroll", sync, {capture: true});
    window.addEventListener("resize", sync);
    touch.addEventListener("change", sync);
    new ResizeObserver(sync).observe(document.body);
    sync();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mountScrollbar);
  else mountScrollbar();

  // ---------------- Review preview with frame controls and shaft editor ----------------
  const review = {mounted: false};
  function mountReview(root) {
    const $ = (id) => root.querySelector("#" + id);
    Object.assign(review, {
      root, photo: $("st-photo"), controls: $("st-review-controls"), position: $("st-position"),
      number: $("st-frame-number"), previous: $("st-previous"), next: $("st-next"),
      moveControls: $("st-move-controls"), editor: $("st-shaft-editor"), line: $("st-shaft-line"),
      hit: $("st-shaft-hit"), currentFrame: null, pendingSeek: null, shaftPoints: null,
      shaftExtension: null, shaftDrag: null, pendingShaft: null, mounted: true,
    });
    review.handles = [...review.editor.querySelectorAll(".st-shaft-handle")];
    const r = review;
    const send = (value) => emitEvent("swingtrace_review", value);
    function drawShaft() {
      const [a, b] = r.shaftPoints;
      for (const line of [r.line, r.hit]) {
        line.setAttribute("x1", percent(a[0]));
        line.setAttribute("y1", percent(a[1]));
        line.setAttribute("x2", percent(a[0] + (b[0] - a[0]) * r.shaftExtension));
        line.setAttribute("y2", percent(a[1] + (b[1] - a[1]) * r.shaftExtension));
      }
      r.handles.forEach((handle, i) => {
        handle.style.left = percent(r.shaftPoints[i][0]);
        handle.style.top = percent(r.shaftPoints[i][1]);
      });
    }
    r.drawShaft = drawShaft;
    function shaftPosition(event) {
      const bounds = r.photo.getBoundingClientRect();
      return [(event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height];
    }
    r.editor.addEventListener("pointerdown", (event) => {
      const target = event.target;
      if (event.button !== 0 || r.shaftDrag || r.pendingSeek || r.pendingShaft || !r.shaftPoints ||
          (target !== r.hit && !r.handles.includes(target))) return;
      r.shaftDrag = {id: event.pointerId, frame: r.currentFrame, start: shaftPosition(event),
                     point: target === r.hit ? null : Number(target.dataset.point), original: r.shaftPoints};
      target.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    r.editor.addEventListener("pointermove", (event) => {
      if (r.shaftDrag?.id !== event.pointerId) return;
      const {original, point, start} = r.shaftDrag;
      const delta = shaftPosition(event).map((value, i) => value - start[i]);
      if (point === null) {
        const limits = delta.map((value, i) => clamp(value, -Math.min(original[0][i], original[1][i]),
                                                     1 - Math.max(original[0][i], original[1][i])));
        r.shaftPoints = original.map(p => p.map((value, i) => value + limits[i]));
      } else {
        r.shaftPoints = original.map((p, j) => j === point ? p.map((value, i) => clamp(value + delta[i])) : p);
      }
      drawShaft();
    });
    r.editor.addEventListener("pointerup", (event) => {
      if (r.shaftDrag?.id !== event.pointerId) return;
      const {frame: editedFrame, original} = r.shaftDrag;
      r.shaftDrag = null;
      if (original.every((point, i) => point.every((value, j) => value === r.shaftPoints[i][j]))) return;
      r.pendingShaft = eventId();
      send({kind: "shaft", id: r.pendingShaft, frame: editedFrame, points: r.shaftPoints});
    });
    r.editor.addEventListener("lostpointercapture", (event) => {
      if (r.shaftDrag?.id !== event.pointerId) return;
      r.shaftPoints = r.shaftDrag.original;
      r.shaftDrag = null;
      drawShaft();
    });
    function updateControls() {
      r.number.textContent = r.position.value + " / " + r.position.max + " コマ";
      r.previous.disabled = Number(r.position.value) <= 1;
      r.next.disabled = Number(r.position.value) >= Number(r.position.max);
    }
    r.updateControls = updateControls;
    function seek(target) {
      if (r.currentFrame === null || r.shaftDrag || r.pendingShaft) return;
      r.position.value = target;
      updateControls();
      if (r.pendingSeek === null && Number(r.position.value) === r.currentFrame) return;
      r.pendingSeek = eventId();
      send({kind: "seek", id: r.pendingSeek, frame: Number(r.position.value)});
    }
    r.position.addEventListener("input", updateControls);
    r.position.addEventListener("change", () => seek(r.position.value));
    r.previous.addEventListener("click", () => seek(Number(r.position.value) - 1));
    r.next.addEventListener("click", () => seek(Number(r.position.value) + 1));
    r.moveControls.addEventListener("click", () => {
      const direction = r.controls.classList.toggle("bottom") ? "上へ" : "下へ";
      r.moveControls.textContent = direction;
      r.moveControls.setAttribute("aria-label", "操作バーを" + direction + "移動");
    });
    if (review.queued) { const args = review.queued; review.queued = null; renderReview(args); }
  }
  function renderReview(args) {
    const r = review;
    if (!r.mounted || !document.body.contains(r.root)) {
      r.mounted = false;
      r.queued = args;
      waitFor("#st-review", mountReview);
      return;
    }
    r.currentFrame = args.frame;
    r.position.max = args.total_frames;
    r.controls.hidden = args.total_frames < 2;
    if (args.ack === r.pendingSeek) r.pendingSeek = null;
    if (r.pendingSeek === null) r.position.value = r.currentFrame;
    r.updateControls();
    if (args.ack === r.pendingShaft) r.pendingShaft = null;
    if (!args.shaft_points) { r.shaftDrag = null; r.pendingShaft = null; }
    if (!r.shaftDrag && !r.pendingShaft) r.shaftPoints = args.shaft_points;
    r.shaftExtension = args.shaft_extension;
    r.editor.hidden = !r.shaftPoints;
    if (r.shaftPoints) r.drawShaft();
    if (args.image) {
      const url = "data:image/jpeg;base64," + args.image;
      if (r.photo.getAttribute("src") !== url) {
        r.root.style.maxWidth = Math.round(Math.min(960, 720 * args.aspect)) + "px";
        r.photo.style.aspectRatio = args.aspect;
        r.photo.src = url;
      }
    }
  }

  // ---------------- Chunked upload picker (optionally compressed on the device) ----------------
  async function compressVideo(bytes, o, status) {
    const workerCode = `
      self.onmessage = async ({data: bytes}) => {
        try {
          const core = 'https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/umd/ffmpeg-core';
          importScripts(core + '.js');
          const wasmURL = core + '.wasm';
          const ffmpeg = await createFFmpegCore({
            mainScriptUrlOrBlob: core + '.js#' + btoa(JSON.stringify({wasmURL})),
          });
          ffmpeg.FS.writeFile('input', new Uint8Array(bytes), {canOwn: true});
          const scale = "scale=w='min(${o.maxSide},iw)':h='min(${o.maxSide},ih)':" +
            "force_original_aspect_ratio=decrease:force_divisible_by=2," +
            "setsar=1,fps='min(source_fps,${o.maxFps})'";
          ffmpeg.setProgress(({progress}) => postMessage({progress}));
          const result = ffmpeg.exec('-loglevel', 'error', '-threads', '1', '-i', 'input',
            '-map', '0:v:0', '-map', '0:a:0?', '-filter_threads', '1', '-vf', scale,
            '-t', '${o.encodeSeconds}', '-c:v', 'libx264', '-threads:v', '1',
            '-preset', 'ultrafast', '-crf', '24', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', 'output.mp4');
          if (result !== 0) throw Error('変換に失敗しました。');
          const output = ffmpeg.FS.readFile('output.mp4');
          postMessage({output}, [output.buffer]);
        } catch {
          postMessage({failed: true});
        }
      };
    `;
    const url = URL.createObjectURL(new Blob([workerCode], {type: "text/javascript"}));
    let worker, timeout;
    try {
      worker = new Worker(url);
      return await new Promise((resolve, reject) => {
        timeout = setTimeout(() => reject(Error("縮小に時間がかかっています。")), 180000);
        worker.onerror = () => reject(Error("端末での縮小を開始できませんでした。"));
        worker.onmessage = ({data}) => {
          if (data.failed) reject(Error("端末で動画を縮小できませんでした。"));
          else if (data.output) resolve(data.output);
          else if (Number.isFinite(data.progress)) {
            status("端末で動画を縮小中… " + Math.round(clamp(data.progress) * 100) + "%");
          }
        };
        worker.postMessage(bytes, [bytes]);
      });
    } finally {
      clearTimeout(timeout);
      worker?.terminate();
      URL.revokeObjectURL(url);
    }
  }

  function mountPicker(o) {
    waitFor(".st-picker-root", (root) => {
      const sendLabel = o.compress ? "縮小して送信" : "動画を送信";
      root.innerHTML = `<div class="st-picker"><button class="choose">① ファイルから動画を選ぶ</button>` +
        `<button class="gallery">写真・動画から選ぶ</button><input type="file" class="files" hidden>` +
        `<input type="file" class="videos" accept="video/*" hidden><div class="name">動画はまだ選ばれていません</div>` +
        `<button class="send" disabled>② ${sendLabel}</button><progress value="0" max="100"></progress>` +
        `<div class="status" role="status">端末内に保存した動画を選んでください（${o.limitMb}MBまで）</div>` +
        `<small>動画名が出たら「② ${sendLabel}」を押してください${o.afterSend}</small></div>`;
      const q = (c) => root.querySelector("." + c);
      const bar = root.querySelector("progress");
      let file = null, busy = false, picker = false, prepared = null;
      const status = (t) => { q("status").textContent = t; };
      const controls = () => {
        for (const c of ["choose", "gallery", "files", "videos"]) q(c).disabled = busy;
        q("send").disabled = busy || !file;
      };
      for (const [button, input] of [["choose", "files"], ["gallery", "videos"]]) {
        q(button).onclick = () => { picker = true; q(input).value = ""; q(input).click(); };
        q(input).onchange = () => {
          picker = false;
          const f = q(input).files[0];
          if (!f) return;
          file = f;
          q("name").textContent = f.name + "（" + (f.size / 1048576).toFixed(1) + " MB）";
          bar.value = 0;
          if (!f.size || f.size > o.limitMb * 1048576) {
            file = null;
            status(`空の動画、または${o.limitMb}MBを超える動画です。別の動画を選んでください。`);
          } else status(`動画を選択しました。「② ${sendLabel}」を押してください。`);
          controls();
        };
      }
      window.addEventListener("focus", () => {
        if (picker) setTimeout(() => {
          if (picker) { picker = false; status("動画名がまだ返っていません。「① ファイルから動画を選ぶ」で端末内の動画を選んでください。"); }
        }, 2000);
      });
      async function prepareUpload(source) {
        if (prepared?.source === source) return prepared.video;
        status("端末で動画を縮小しています… 初回は変換機能を読み込みます。");
        try {
          const output = await compressVideo(await source.arrayBuffer(), o, status);
          if (output.byteLength >= source.size) throw Error("この動画は縮小しても容量が小さくなりませんでした。");
          if (!output.byteLength || output.byteLength > o.limitMb * 1048576)
            throw Error("縮小版を送信できません。短い動画を選び直してください。");
          const stem = source.name.replace(/\.[^.]+$/, "").slice(0, 240) || "swing";
          const video = new File([output], stem + ".mp4", {type: "video/mp4"});
          prepared = {source, video};
          q("name").textContent = source.name + "（" + (source.size / 1048576).toFixed(1) +
            " MB → " + (video.size / 1048576).toFixed(1) + " MB）";
          return video;
        } catch (error) {
          throw Error(error.message + " 「通常（PCなど）」または「Android向け（分割送信）」も選べます。");
        }
      }
      async function post(url, body, json) {
        for (let attempt = 1; ; attempt++) {
          const abort = new AbortController();
          const timer = setTimeout(() => abort.abort(), 30000);
          try {
            const response = await fetch(url, {method: "POST", body, signal: abort.signal,
              headers: json ? {"Content-Type": "application/json"} : {"Content-Type": "application/octet-stream"}});
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw Object.assign(Error(data.error || "送信に失敗しました。"), {fatal: true});
            return data;
          } catch (error) {
            if (error.fatal || attempt >= 3) throw Error(error.fatal ? error.message :
              "応答がありません。アプリを開き直してから、もう一度送信してください。");
            status("接続を確認して再送しています…");
          } finally { clearTimeout(timer); }
        }
      }
      q("send").onclick = async () => {
        if (!file || busy) return;
        const id = eventId() + "-" + eventId();
        busy = true; controls();
        try {
          const chosen = o.compress ? await prepareUpload(file) : file;
          status("送信を開始しています…");
          const base = `/api/swingtrace/upload/${id}`;
          await post(base + "/begin", JSON.stringify({name: chosen.name, size: chosen.size}), true);
          let seq = 0;
          for (let offset = 0; offset < chosen.size; offset += o.chunk) {
            const end = Math.min(chosen.size, offset + o.chunk);
            status("動画を送信中… " + Math.floor(offset / chosen.size * 100) + "%");
            await post(`${base}/${seq}`, chosen.slice(offset, end), false);
            seq++;
            bar.value = Math.round(end / chosen.size * 100);
          }
          emitEvent("swingtrace_transfer", {id, kind: o.kind});
          status("受信完了" + o.afterSend);
        } catch (e) {
          status(e.message);
        } finally { busy = false; controls(); }
      };
    });
  }

  // ---------------- Share sheet (save to Photos on iPhone) ----------------
  const shareCache = {url: null, file: null};
  function mountShare(o) {
    waitFor(".st-share-root", async (root) => {
      if (!navigator.share || !navigator.canShare) { root.innerHTML = ""; return; }
      root.innerHTML = `<div class="st-share"><button class="share" type="button" disabled>写真アプリに保存（共有メニュー）</button>` +
        `<p role="status"></p></div>`;
      const button = root.querySelector("button"), note = root.querySelector("p");
      const fallback = "うまくいかない場合は下の「軌道付きMP4を保存」を使ってください。";
      let file = null;
      note.textContent = "保存の準備をしています…";
      button.onclick = async () => {
        if (!file) return;
        try { await navigator.share({files: [file]}); }
        catch (error) { if (error.name !== "AbortError") note.textContent = "共有メニューを開けませんでした。" + fallback; }
      };
      try {
        if (shareCache.url === o.url) file = shareCache.file;
        else {
          const response = await fetch(o.url);
          if (!response.ok) throw Error();
          file = new File([await response.blob()], o.name, {type: "video/mp4"});
          Object.assign(shareCache, {url: o.url, file});
        }
        if (!navigator.canShare({files: [file]})) { root.innerHTML = ""; return; }
        button.disabled = false;
        note.textContent = "共有メニューで「ビデオを保存」を選ぶと写真アプリに入ります。";
      } catch { note.textContent = "保存の準備ができませんでした。" + fallback; }
    });
  }

  // ---------------- Leaving by mistake (back gesture on Android) ----------------
  const STORAGE = "swingtrace-job";
  let ended = false;
  function remember(id) {
    try { id ? localStorage.setItem(STORAGE, id) : localStorage.removeItem(STORAGE); } catch { /* private mode */ }
    history.replaceState(history.state, "", id ? "?job=" + id : location.pathname);
  }
  // One extra history entry takes the back gesture. Browsers skip entries made without a
  // touch, so it is added at the first touch, and again after each time it was used up.
  function guard() {
    if (ended || history.state?.swingtraceGuard) return;
    history.pushState({...history.state, swingtraceGuard: true}, "", location.href);
  }
  function start() {
    addEventListener("click", guard, true);
    addEventListener("popstate", () => { if (!ended && !history.state?.swingtraceGuard) emitEvent("swingtrace_back", {}); });
    try { return localStorage.getItem(STORAGE); } catch { return null; }
  }
  const finish = () => { ended = true; };

  // ---------------- Coming back after a pause ----------------
  // A phone drops the connection of a page in the background without telling the page, which
  // then took over a minute to notice: every button was dead until it did. The server may also
  // have gone to sleep. So the connection is checked on return and at the first touch after a pause.
  const PAUSE = 25000;  // The server sends a sign of life every 16 seconds (reconnect_timeout in ui.run).
  let checking = false, lastOk = Date.now(), hiddenAt = 0;
  const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));
  function cover(text) {
    let el = document.getElementById("st-cover");
    if (!text) { el?.remove(); return; }
    if (!el) {
      el = document.createElement("div");
      el.id = "st-cover";
      el.innerHTML = `<div><p role="status"></p><button type="button">読み込み直す</button></div>`;
      el.querySelector("button").onclick = () => location.reload();
      document.body.appendChild(el);
    }
    el.querySelector("p").textContent = text;
  }
  function connectAgain() {
    return new Promise(resolve => {
      const socket = window.socket;
      const done = (ok) => { clearTimeout(timer); clearInterval(poll); resolve(ok); };
      const timer = setTimeout(() => done(false), 8000);
      window.did_handshake = false;  // Set by NiceGUI when the server has accepted the page.
      const poll = setInterval(() => { if (socket.connected && window.did_handshake) done(true); }, 50);
      socket.disconnect();
      socket.connect();
    });
  }
  async function check() {
    if (checking || ended || !window.socket) return;
    checking = true;
    const slow = setTimeout(() => cover("接続を確認しています…"), 700);
    const started = Date.now();
    try {
      // Always a new connection: a request could wait on the dead one. If the server no longer
      // knows this page, NiceGUI reloads it at this point and the job is restored.
      while (!await connectAgain()) {
        cover(Date.now() - started < 12000 ? "接続し直しています…" :
          "サーバーの応答を待っています。休止していた場合は、起動に1〜数分かかります。このままお待ちください。");
        await sleep(1000);
      }
      // Anything sent while the connection was dead is lost, so do not wait for its answer.
      review.pendingSeek = review.pendingShaft = null;
      lastOk = Date.now();
      clearTimeout(slow);
      cover(null);
    } finally { clearTimeout(slow); checking = false; }
  }
  // Replaces NiceGUI's English "Connection lost" notice.
  const watch = setInterval(() => {
    if (!window.socket) return;
    clearInterval(watch);
    const alive = () => { lastOk = Date.now(); };
    window.socket.io.on("ping", alive);
    window.socket.onAny(alive);
    window.socket.on("disconnect", () => { if (document.visibilityState === "visible") check(); });
  }, 200);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") hiddenAt = Date.now();
    else if (Date.now() - hiddenAt > 3000 || Date.now() - lastOk > PAUSE) check();
  });
  addEventListener("pageshow", (event) => { if (event.persisted) check(); });
  addEventListener("online", check);
  addEventListener("pointerdown", () => { if (Date.now() - lastOk > PAUSE) check(); }, true);
  const restart = () => location.replace(location.pathname);

  window.SwingTrace = {render: renderReview, mountPicker, mountShare, remember, start, finish, restart};
})();
</script>
"""

REVIEW_HTML = """
<div id="st-review">
  <img id="st-photo" alt="スイング動画の確認コマ" draggable="false">
  <div id="st-shaft-editor" hidden>
    <svg aria-hidden="true"><line id="st-shaft-line"></line><line id="st-shaft-hit"></line></svg>
    <span class="st-shaft-handle" data-point="0" title="ヘッド側の調整点"></span>
    <span class="st-shaft-handle" data-point="1" title="グリップ側の調整点"></span>
  </div>
  <div id="st-review-controls" role="group" aria-label="コマの移動" hidden>
    <div class="st-review-row st-review-status">
      <span id="st-frame-number"></span>
      <button id="st-move-controls" type="button" aria-label="操作バーを下へ移動">下へ</button>
    </div>
    <div class="st-review-row">
      <button id="st-previous" type="button" aria-label="前のコマ">◀</button>
      <input id="st-position" type="range" min="1" step="1" aria-label="コマ番号">
      <button id="st-next" type="button" aria-label="次のコマ">▶</button>
    </div>
  </div>
</div>
"""


# --------------------------------------------------------------------------------------
# Small UI helpers for captions, messages and headings
# --------------------------------------------------------------------------------------
def caption(text: str) -> ui.label:
    return ui.label(text).classes("st-caption")


def message(kind: str, text: str) -> ui.label:
    return ui.label(text).classes(f"st-box {kind}")


def subheader(text: str) -> ui.label:
    return ui.label(text).classes("st-subheader")


def divider() -> None:
    ui.element("div").classes("st-divider")


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------
class SwingTracePage:
    def __init__(self, client: Client):
        self.client = client
        self.job: dict | None = None
        self.upload: Upload | None = None
        self.upload_error: str | None = None
        self.method = "normal"
        self.image_size = 640
        self.scope = "follow"
        self.before = DEFAULT_TRAIL_STYLE.before
        self.after = DEFAULT_TRAIL_STYLE.after
        self.thickness = DEFAULT_TRAIL_STYLE.thickness
        self.dashed = DEFAULT_TRAIL_STYLE.dashed
        self.follow = DEFAULT_TRAIL_STYLE.follow
        self.auto_export = True
        self.show_trail = True
        self.busy: str | None = None  # "tracking" or "export"
        self.progress = Progress()
        self.tracking_message: tuple[str, str] | None = None
        self.export_message: tuple[str, str] | None = None
        self.render_seq = 0
        self.ended = False

    # ---------- helpers ----------
    @property
    def style(self) -> TrailStyle:
        return TrailStyle(self.before, self.after, int(self.thickness), self.dashed, self.follow)

    @property
    def style_key(self):
        return (self.before, self.after, int(self.thickness), self.dashed, self.follow)

    def alive(self) -> bool:
        return self.client.id in Client.instances

    # A handler runs in the slot of the element that fired it. When a redraw replaces that
    # element, ui.notify / ui.run_javascript / ui.download would fail with "The parent element
    # this slot belongs to has been deleted", so they always go through the client instead.
    def js(self, code: str) -> None:
        if self.alive():
            self.client.run_javascript(code)

    def notify(self, *args, **kwargs) -> None:
        if self.alive():
            with self.client:
                ui.notify(*args, **kwargs)

    def download(self, *args, **kwargs) -> None:
        if self.alive():
            with self.client:
                ui.download(*args, **kwargs)

    def refresh_all(self) -> None:
        if not self.alive():
            return
        with self.client:
            self.upload_status.refresh()
            self.track_area.refresh()
            self.job_header.refresh()
            self.job_controls.refresh()
            self.export_area.refresh()
            self.sync_job_visibility()

    def sync_job_visibility(self) -> None:
        job = self.job
        self.job_container.set_visibility(job is not None)
        if job is not None:
            frames = job["info"].frames
            self.slider_expansion.set_visibility(frames > 1)
            self.slider.props(f"max={max(frames, 2)}")
            if self.slider.value != job["frame"]:
                self.slider.value = job["frame"]

    # ---------- layout ----------
    def build(self) -> None:
        ui.add_head_html(STYLE)
        ui.add_body_html(SCRIPT)
        ui.on("swingtrace_review", self.on_review_event)
        ui.on("swingtrace_transfer", self.on_transfer)
        ui.on("swingtrace_back", self.ask_exit)
        with ui.dialog() as self.exit_dialog, ui.card():
            ui.label("SwingTraceを終了しますか？").classes("text-lg")
            caption("動画と解析結果はサーバーから消えます。軌道付きMP4が必要な場合は、先に保存してください。"
                    "解析中・作成中の処理も止まります。")
            with ui.row().classes("w-full justify-end"):
                ui.button("このまま続ける", on_click=self.exit_dialog.close).props("color=primary unelevated")
                ui.button("終了する", on_click=self.exit).props("outline color=red-3")
        self.end_screen = ui.column().classes("st-main items-center")
        with self.end_screen:
            ui.label("終了しました").classes("st-title")
            caption("この画面は閉じてかまいません。")
            ui.button("もう一度使う").props("color=primary unelevated") \
                .on("click", js_handler="() => window.SwingTrace.restart()")
        self.end_screen.set_visibility(False)
        self.main = ui.column().classes("st-main")
        with self.main:
            with ui.row().classes("w-full justify-end gap-2"):
                # Handled in the browser, so it also works when the connection is lost.
                ui.button("読み込み直す").props("outline dense").classes("px-3") \
                    .on("click", js_handler="() => location.reload()")
                ui.button("終了", on_click=self.ask_exit).props("outline dense color=red-3").classes("px-3")
            ui.label("SwingTrace クラブヘッド追跡").classes("st-title")
            caption("スイング動画を選択 → 自動追跡 → MP4を保存")

            subheader("動画を選択")
            ui.label("動画の取り込み方法").classes("text-sm")
            ui.radio(METHODS, value=self.method, on_change=self.on_method).props("inline")
            self.upload_area()
            self.upload_status()
            ui.label("追跡モード").classes("text-sm")
            ui.radio({640: "標準", 480: "高速"}, value=self.image_size,
                     on_change=lambda e: setattr(self, "image_size", e.value)).props("inline")
            caption("高速は処理が速い代わりに、小さく写ったヘッドを見落としやすくなります。"
                    "ヘッドがぼける場合は、明るい場所で60 fpsで撮影すると検出しやすくなります。")
            ui.label("軌道の描画範囲").classes("text-sm")
            self.scope_radio = ui.radio(
                {"stop": "体に隠れるまで", "follow": "隠れた区間も補完してフォローまで"},
                value=self.scope, on_change=self.on_scope).props("inline")
            self.dashed_box = ui.checkbox("フォローで体に隠れた部分を点線にする", value=self.dashed,
                                          on_change=self.on_style)
            with ui.expansion("軌道線の色と太さ"):
                self.before_input = ui.color_input("バックスイングの色", value=self.before,
                                                   on_change=self.on_style).classes("w-full")
                self.after_input = ui.color_input("ダウンスイングの色", value=self.after,
                                                  on_change=self.on_style).classes("w-full")
                self.follow_input = ui.color_input("フォローの色", value=self.follow,
                                                   on_change=self.on_style).classes("w-full")
                ui.label("線の太さ（短辺1080px換算）").classes("text-sm")
                self.thickness_slider = ui.slider(min=1, max=16, step=1, value=self.thickness) \
                    .props("label-always")
                self.thickness_slider.on("change", self.on_style)
            ui.checkbox("解析後に軌道付きMP4も自動で作成", value=self.auto_export,
                        on_change=lambda e: setattr(self, "auto_export", e.value))
            self.track_area()

            self.job_container = ui.column().classes("w-full gap-3")
            with self.job_container:
                divider()
                self.job_header()
                ui.html(REVIEW_HTML).classes("w-full")
                self.slider_expansion = ui.expansion("プレビューの下でコマを調整")
                with self.slider_expansion:
                    ui.label("コマ番号").classes("text-sm")
                    self.slider = ui.slider(min=1, max=2, step=1, value=1).props("label-always")
                    self.slider.on("change", self.on_slider)
                self.job_controls()
                self.export_area()
            divider()
            ui.button("終了", on_click=self.ask_exit).props("outline color=red-3").classes("w-full")
        ui.timer(0.25, self.poll_progress)
        self.sync_job_visibility()

    @ui.refreshable_method
    def upload_area(self) -> None:
        if self.method == "compressed":
            caption(f"端末内で長辺最大{COMPRESSED_MAX_SIDE:,} px・最大{MOBILE_MAX_FPS} fpsに変換し、"
                    f"縮小版を送信します。動画は{MAX_UPLOAD_MB} MB・{MOBILE_MAX_SECONDS}秒までです。"
                    "軌道付きMP4も縮小版の解像度で保存します。")
            ui.element("div").classes("st-picker-root w-full")
        elif self.method == "mobile":
            ui.element("div").classes("st-picker-root w-full")
            caption(f"上限{MAX_UPLOAD_MB} MB・{MOBILE_MAX_SECONDS}秒。"
                    f"解析用の映像は長辺{MOBILE_MAX_SIDE:,} px・最大{MOBILE_MAX_FPS} fpsです。")
        else:
            ui.upload(label="動画を選択", auto_upload=True, max_files=1,
                      max_file_size=MAX_UPLOAD_MB * 1024 * 1024, on_upload=self.on_upload,
                      on_rejected=lambda: self.set_upload_error(
                          f"動画の容量が上限を超えています。{MAX_UPLOAD_MB} MB以下に短くして選び直してください。"),
                      ).props("flat bordered color=primary text-color=dark").classes("w-full")
            caption(f"上限{MAX_UPLOAD_MB} MB・{MAX_SECONDS}秒・{MAX_FRAMES:,}コマ。"
                    "ファイル名が出ない場合は「Android向け（分割送信）」を選んでください。")

    @ui.refreshable_method
    def upload_status(self) -> None:
        if self.upload_error:
            message("error", self.upload_error)
        elif self.upload is not None:
            message("success", f"動画を受け取りました（{self.upload.size / (1024 * 1024):.1f} MB）。"
                               "「自動追跡する」を押してください。")

    def mount_picker(self) -> None:
        if self.method not in ("compressed", "mobile") or not self.alive():
            return
        options = {
            "compress": self.method == "compressed", "kind": self.method, "limitMb": MAX_UPLOAD_MB,
            "chunk": CHUNK_BYTES, "maxSide": COMPRESSED_MAX_SIDE, "maxFps": MOBILE_MAX_FPS,
            "encodeSeconds": MOBILE_MAX_SECONDS + 1, "afterSend": "。下の「自動追跡する」を押してください。",
        }
        self.js(f"window.SwingTrace.mountPicker({json.dumps(options)})")

    @ui.refreshable_method
    def track_area(self) -> None:
        if self.tracking_message:
            message(*self.tracking_message)
        ui.button("自動追跡する", on_click=self.on_track).props("color=primary unelevated") \
            .set_enabled(self.upload is not None and self.upload_error is None and self.busy is None)
        if self.busy == "tracking":
            ui.button("中止", on_click=self.progress.cancel.set).props("outline") \
                .tooltip("動画の読み込み中・自動追跡中のどちらでも止められます。")
            self.progress_label = caption(self.progress.text)
            self.progress_bar = ui.linear_progress(value=0, show_value=False).props("color=primary")

    @ui.refreshable_method
    def job_header(self) -> None:
        job = self.job
        if job is None:
            return
        info = job["info"]
        d = derive(job, self.scope)
        subheader("軌道のプレビュー")
        tracking_seconds = job.get("tracking_seconds")
        tracking_time = f" · 追跡時間 {tracking_seconds:.1f}秒" if tracking_seconds is not None else ""
        caption(f"{job['filename']} · {info.frames:,}コマ · {info.fps:g} fps{tracking_time}")
        caption(f"ヘッド直接検出 {d.direct:,} · シャフト推定・補間 {d.estimated:,} · "
                f"曲線で補間 {d.auto_filled:,} · 未検出 {d.missing:,}")
        if not d.has_tracking:
            hint = "標準モードで再解析してください。" if job.get("image_size", 640) < 640 else ""
            message("warning", f"クラブヘッドの位置を特定できませんでした。{hint}")
        ui.checkbox("確認画像に軌道を表示", value=self.show_trail, on_change=self.on_show_trail)
        if self.show_trail and d.end < 0 and d.has_tracking:
            caption("描画終了点を設定するまでは、確認画像に検出済みの軌道を表示します。")
        ui.checkbox("シャフトプレーンを表示（P1〜最後）", value=bool(job.get("shaft_enabled")),
                    on_change=self.on_shaft_enabled)
        if job.get("shaft_enabled"):
            index = job["frame"] - 1
            shaft_start = job.get("shaft_start", 0)
            edit_shaft = index == shaft_start
            with ui.row().classes("w-full no-wrap"):
                ui.button("このコマをP1に設定", on_click=lambda: self.set_p1(index)) \
                    .classes("flex-1").set_enabled(not edit_shaft)
                ui.button("P1へ移動", on_click=lambda: self.go_to(shaft_start + 1)) \
                    .classes("flex-1").set_enabled(not edit_shaft)
            caption(f"P1は {shaft_start + 1:,} コマ目。P1のプレビューで、2つの丸または白い線をドラッグして調整します。")

    @ui.refreshable_method
    def job_controls(self) -> None:
        job = self.job
        if job is None:
            return
        info = job["info"]
        d = derive(job, self.scope)
        index = job["frame"] - 1
        if d.end < 0 and d.has_tracking:
            message("info", "ヘッドが体に隠れる位置を特定できませんでした。"
                            "フォローまで補間してMP4を作成するか、プレビューで終了コマを選べます。")
            ui.button("フォローまで補間してMP4を作成", on_click=self.request_follow_export).classes("w-full")
        ui.button("このコマで描画終了", on_click=self.set_end).classes("w-full")
        caption(f"{index + 1:,} / {info.frames:,} コマ · {index / info.fps:.3f}秒 · "
                f"{STATUS[self.review_sample(d, index).source]}")

        subheader("軌道の色と描画範囲")
        if d.split is None:
            caption("切り返しのコマを指定すると、そこからダウンスイングの色に変わります。")
        else:
            top = d.suggestion.top
            caption(f"切り返し　{d.split + 1:,}コマ目（{d.split / info.fps:.2f}秒）"
                    f"{' ・ 自動候補' if job.get('split') is None else ' ・ 手動指定'}"
                    f"{f'（最高点 {top + 1:,}コマ目）' if top is not None else ''}")
            if d.impact is not None:
                caption(f"インパクト　{d.impact + 1:,}コマ目（{d.impact / info.fps:.2f}秒）"
                        f"{' ・ 自動候補' if job.get('impact') is None else ' ・ 手動指定'}")
        if d.include_follow and d.suggestion.occlusion_found and d.last_seen <= d.suggestion.end:
            caption("ヘッドが再び見えるコマを検出できた場合に、フォローまで描画します。")
        if d.end >= 0:
            end_label = " ・ 手動指定" if d.manual_end is not None else (
                " ・ 最後の検出点" if d.include_follow else " ・ 隠れる直前の自動候補"
            )
            caption(f"描画終了　{d.end + 1:,}コマ目（{d.end / info.fps:.2f}秒）{end_label}")
        ui.button("軌道データをダウンロード（確認用）", on_click=self.download_track).classes("w-full")
        ui.button("このコマからダウンスイングの色にする", on_click=self.set_split).classes("w-full") \
            .set_enabled(index < d.end)
        ui.button("このコマからフォローの色にする", on_click=self.set_impact).classes("w-full") \
            .set_enabled(d.split is not None and d.split < index < d.end)

    @ui.refreshable_method
    def export_area(self) -> None:
        job = self.job
        if job is None:
            return
        d = derive(job, self.scope)
        divider()
        subheader("軌道付き動画")
        caption("描画範囲内の未検出区間は前後の動きから推定します。描画終了後も軌道を表示したまま再生します。")
        if d.missing:
            caption(f"描画範囲内に補間できなかったコマが {d.missing:,} 枚あります。")
        info = job["info"]
        ui.label("保存する動画の解像度").classes("text-sm")
        ui.radio({False: f"解析用の解像度（{info.width}×{info.height}）", True: "元の解像度"},
                 value=bool(job.get("export_original")), on_change=self.on_export_resolution) \
            .props("inline").set_enabled(self.busy is None)
        needs_original = bool(job.get("export_original")) and original_file(job) is None \
            and not (job["dir"] / "export_source.mp4").is_file()
        if job.get("export_original"):
            if needs_original:
                caption("「縮小して送信」で取り込んだため、サーバーには縮小版しかありません。"
                        "縮小する前の同じ元の動画を選んでください。")
                ui.upload(label="元の動画を選択", auto_upload=True, max_files=1,
                          max_file_size=MAX_UPLOAD_MB * 1024 * 1024, on_upload=self.on_original_upload,
                          on_rejected=lambda: self.notify(f"{MAX_UPLOAD_MB} MB以下の動画を選んでください。",
                                                          type="warning")) \
                    .props("flat bordered color=primary text-color=dark").classes("w-full")
            else:
                caption("元の動画の解像度で書き出します（4Kを超える場合は長辺3840 px）。"
                        "初回は元の動画の準備に少し時間がかかります。")
        ui.button("軌道付きMP4を作成", on_click=lambda: self.export(requested=True)) \
            .props("color=primary unelevated").set_enabled(d.can_export and self.busy is None
                                                           and not needs_original)
        if self.export_message:
            message(*self.export_message)
        if self.busy == "export":
            ui.button("MP4の作成を中止", on_click=self.progress.cancel.set).props("outline")
            self.progress_label = caption(self.progress.text)
            self.progress_bar = ui.linear_progress(value=0, show_value=False).props("color=primary")
        if job.get("style_changed") and job["export"] is None:
            caption("現在の色と太さで保存するには「軌道付きMP4を作成」を押してください。")
        if job.get("shaft_changed") and job["export"] is None:
            caption("シャフトプレーンの設定を保存動画に反映するには「軌道付きMP4を作成」を押してください。")
        if job["export"] is not None and job["export"].is_file():
            size = job.get("export_size")
            if size:
                caption(f"保存した動画の解像度　{size[0]}×{size[1]}")
            version = job["export"].stat().st_mtime_ns
            url = f"{MEDIA_URL}/{job['id']}/swingtrace.mp4?v={version}"
            ui.video(url).classes("w-full").style("max-height: 80vh")
            ui.element("div").classes("st-share-root w-full")
            self.js(f"window.SwingTrace.mountShare({json.dumps({'url': url, 'name': job['filename']})})")
            ui.button("軌道付きMP4を保存", on_click=lambda: self.download(url, job["filename"]))
            caption("iPhoneでは「軌道付きMP4を保存」でファイルアプリの「ダウンロード」にMP4で保存されます。"
                    "写真アプリに入れる場合は上の共有メニューのボタンを使うか、"
                    "ファイルアプリでMP4を開いて共有から「ビデオを保存」を選んでください。")

    # ---------- preview ----------
    @staticmethod
    def review_sample(d, index: int):
        current = d.path[index]
        preview_path = d.render_path if d.end >= 0 else d.path
        return preview_path[index] if current.source == "missing" else current

    async def update_preview(self) -> None:
        job = self.job
        if job is None or not self.alive():
            return
        self.render_seq += 1
        seq = self.render_seq
        info = job["info"]
        d = derive(job, self.scope)
        index = job["frame"] - 1
        preview_end = d.end if d.end >= 0 else d.last_seen
        preview_path = d.render_path if d.end >= 0 else d.path
        shaft_plane = None
        edit_shaft = False
        if job.get("shaft_enabled"):
            shaft_start = job.get("shaft_start", 0)
            shaft_plane = ShaftPlane(shaft_start, job.get("shaft_points", DEFAULT_SHAFT_POINTS))
            edit_shaft = index == shaft_start
        # Keep the line visible when the review image is reduced to phone width.
        style = self.style
        preview_style = TrailStyle(style.before, style.after, style.thickness + 4, style.dashed,
                                   style.follow)
        args = {
            "frame": index + 1, "total_frames": info.frames, "ack": job.get("review_ack"),
            "shaft_points": shaft_plane.points if edit_shaft else None,
            "shaft_extension": SHAFT_EXTENSION, "aspect": info.width / info.height, "image": None,
        }
        try:
            jpeg = await run.io_bound(
                preview_jpeg, job["source"], preview_path, index, self.show_trail,
                split=d.split, end=preview_end, review_sample=self.review_sample(d, index),
                style=preview_style, shaft_plane=None if edit_shaft else shaft_plane,
                hidden=d.hidden, impact=d.impact,
            )
        except RuntimeError as error:
            self.notify(str(error), type="negative")
        else:
            args["image"] = b64encode(jpeg).decode("ascii")
        if seq != self.render_seq or not self.alive() or self.job is not job:
            return  # A newer preview was requested meanwhile.
        self.js(f"window.SwingTrace.render({json.dumps(args)})")

    async def after_change(self, *, preview: bool = True, frame_only: bool = False) -> None:
        """Refresh the page after an edit, save the state and start any pending export."""
        job = self.job
        if job is not None:
            save_job(job)
        if frame_only:
            # Seeking only changes the frame-dependent controls; the exported video stays as is.
            if self.alive():
                with self.client:
                    self.job_header.refresh()
                    self.job_controls.refresh()
                    self.sync_job_visibility()
        else:
            self.refresh_all()
        if preview:
            await self.update_preview()
        await self.maybe_export()

    # ---------- events: upload ----------
    def set_upload_error(self, text: str | None) -> None:
        self.upload_error = text
        self.upload = None
        self.upload_status.refresh()
        self.track_area.refresh()

    async def on_method(self, e) -> None:
        self.method = e.value
        self.upload = None
        self.upload_error = None
        self.upload_area.refresh()
        self.upload_status.refresh()
        self.track_area.refresh()
        self.mount_picker()

    def on_upload(self, e) -> None:
        directory = UPLOADS_ROOT / uuid4().hex
        directory.mkdir(parents=True)
        target = directory / "video"
        # Copy right away: the uploaded file is closed when the upload request ends.
        with target.open("wb") as output:
            copyfileobj(e.content, output)
        size = target.stat().st_size
        if size == 0:
            self.set_upload_error("動画が空です。端末に保存した動画を選び直してください。")
            return
        self.upload = Upload(e.name or "swing.mp4", size, target, "normal")
        self.upload_error = None
        self.upload_status.refresh()
        self.track_area.refresh()

    def on_transfer(self, e) -> None:
        data = e.args if isinstance(e.args, dict) else {}
        transfer_id, kind = data.get("id"), data.get("kind")
        with TRANSFERS_LOCK:
            state = TRANSFERS.get(transfer_id) if isinstance(transfer_id, str) else None
        if state is None or kind != self.method or state["received"] != state["size"]:
            return
        self.upload = Upload(state["name"], state["size"], state["path"], kind)
        self.upload_error = None
        self.upload_status.refresh()
        self.track_area.refresh()

    # ---------- events: settings ----------
    async def on_scope(self, e) -> None:
        self.scope = e.value
        job = self.job
        if job is not None and job.get("drawing_scope", "stop") != self.scope:
            invalidate_export(job)
            job["drawing_scope"] = self.scope
            job["auto_export_pending"] = self.auto_export
            await self.after_change()

    async def on_style(self, _=None) -> None:
        self.before = self.before_input.value or self.before
        self.after = self.after_input.value or self.after
        self.follow = self.follow_input.value or self.follow
        self.thickness = int(self.thickness_slider.value)
        self.dashed = bool(self.dashed_box.value)
        job = self.job
        if job is None or job.get("trail_style") == self.style_key:
            return
        old_style = job.get("trail_style")
        job["trail_style"] = self.style_key
        if old_style is not None:
            invalidate_export(job)
            if not job.get("auto_export_pending"):
                job["style_changed"] = True
        await self.after_change()

    async def on_show_trail(self, e) -> None:
        self.show_trail = e.value
        self.job_header.refresh()
        await self.update_preview()

    async def on_shaft_enabled(self, e) -> None:
        job = self.job
        if job is None:
            return
        job["shaft_enabled"] = bool(e.value)
        change_shaft_plane(job)
        await self.after_change()

    async def set_p1(self, index: int) -> None:
        if self.job is not None:
            change_shaft_plane(self.job, index)
            await self.after_change()

    async def go_to(self, frame: int) -> None:
        job = self.job
        if job is None or not 1 <= frame <= job["info"].frames:
            return
        job["frame"] = frame
        await self.after_change(frame_only=True)

    async def on_slider(self, e) -> None:
        value = e.args if isinstance(e.args, (int, float)) else self.slider.value
        await self.go_to(int(value))

    async def set_end(self) -> None:
        job = self.job
        if job is None:
            return
        d = derive(job, self.scope)
        job[d.end_key] = job["frame"] - 1
        invalidate_export(job)
        job["auto_export_pending"] = self.auto_export
        await self.after_change()

    async def on_export_resolution(self, e) -> None:
        job = self.job
        if job is None or bool(job.get("export_original")) == bool(e.value):
            return
        job["export_original"] = bool(e.value)
        invalidate_export(job)
        save_job(job)
        self.export_area.refresh()

    def on_original_upload(self, e) -> None:
        job = self.job
        if job is None:
            return
        for previous in job["dir"].glob("original.*"):
            previous.unlink(missing_ok=True)
        suffix = Path(e.name or "").suffix.lower()
        target = job["dir"] / ("original" + (suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix) else ".mp4"))
        # Copy right away: the uploaded file is closed when the upload request ends.
        with target.open("wb") as output:
            copyfileobj(e.content, output)
        if target.stat().st_size == 0:
            target.unlink(missing_ok=True)
            self.notify("動画が空です。選び直してください。", type="warning")
            return
        (job["dir"] / "export_source.mp4").unlink(missing_ok=True)
        self.export_area.refresh()

    async def download_track(self) -> None:
        """Per-frame head positions, to reproduce the color change outside the app."""
        job = self.job
        if job is None:
            return
        info = job["info"]
        d = derive(job, self.scope)
        t = d.suggestion
        lines = [f"SwingTrace Web fps={info.fps:.3f} slow={job['swing_fps'] / info.fps:.2f}x "
                 f"size={info.width}x{info.height} top={t.top} "
                 f"split={t.split} drawnSplit={d.split} override={job.get('split')} end={d.end} "
                 f"impact={d.impact}",
                 "frame,kind,review,x,y"]
        for i, sample in enumerate(d.path):
            point = sample.point
            xy = "," if point is None else f"{point[0] / info.width:.4f},{point[1] / info.height:.4f}"
            lines.append(f"{i},{sample.source},{int(bool(sample.suspect))},{xy}")
        self.download(("\n".join(lines) + "\n").encode(), "swingtrace_track.csv")

    async def set_split(self) -> None:
        job = self.job
        if job is None:
            return
        job["split"] = job["frame"] - 1
        invalidate_export(job)
        await self.after_change()

    async def set_impact(self) -> None:
        job = self.job
        if job is None:
            return
        job["impact"] = job["frame"] - 1
        invalidate_export(job)
        await self.after_change()

    async def request_follow_export(self) -> None:
        job = self.job
        if job is None:
            return
        job["follow_export_requested"] = True
        if self.scope != "follow":
            self.scope_radio.value = "follow"  # Runs on_scope, which also refreshes and exports.
        else:
            await self.after_change()

    async def on_review_event(self, e) -> None:
        job = self.job
        event = e.args
        if job is None or not isinstance(event, dict) or not isinstance(event.get("id"), str):
            return
        kind = event.get("kind")
        if kind not in ("seek", "shaft"):
            return
        job["review_ack"] = event["id"]
        position = event.get("frame")
        if type(position) is not int or not 1 <= position <= job["info"].frames:
            await self.update_preview()
            return
        if kind == "seek":
            job["frame"] = position
            await self.after_change(frame_only=True)
            return
        if (not job.get("shaft_enabled") or position != job.get("shaft_start", 0) + 1 or
                position != job["frame"]):
            await self.update_preview()
            return
        points = event.get("points")
        if not isinstance(points, list) or len(points) != 2 or not all(
            isinstance(point, list) and len(point) == 2 and
            all(type(value) in (int, float) and 0 <= value <= 1 for value in point)
            for point in points
        ):
            await self.update_preview()
            return
        updated = (tuple(points[0]), tuple(points[1]))
        if updated != job.get("shaft_points", DEFAULT_SHAFT_POINTS):
            job["shaft_points"] = updated
            change_shaft_plane(job)
        await self.after_change()

    # ---------- long running work ----------
    def poll_progress(self) -> None:
        if self.busy is None:
            return
        try:
            self.progress_label.set_text(self.progress.text)
            if self.progress.value is None:
                self.progress_bar.props("indeterminate")
            else:
                self.progress_bar.props(remove="indeterminate")
                self.progress_bar.set_value(self.progress.value)
        except (AttributeError, RuntimeError):
            pass

    async def on_track(self) -> None:
        upload = self.upload
        if upload is None or self.busy is not None:
            return
        self.tracking_message = None
        job_id = uuid4().hex
        work = Work(Progress(text="動画を読み込んでいます…"))
        settings = {"auto_export_pending": self.auto_export, "drawing_scope": self.scope,
                    "trail_style": self.style_key}
        TRACKING[job_id] = work
        background_tasks.create(track(work, job_id, upload, self.image_size, settings, self.job),
                                name=f"track {job_id}")
        await self.join_tracking(job_id, work)

    async def join_tracking(self, job_id: str, work: Work) -> None:
        """Show running tracking, started by this page or by one that was left."""
        work.page = self
        self.busy, self.progress = "tracking", work.progress
        self.remember(job_id)
        self.refresh_all()
        await work.finished.wait()
        self.busy = None
        if work.page is not self or self.ended or not self.alive():
            return
        self.tracking_message = work.message
        if work.job is not None:
            self.job = work.job
            self.apply_job_settings()
        else:
            self.remember(self.job["id"] if self.job is not None else None)
        await self.after_change()

    def remember(self, job_id: str | None) -> None:
        """Keep the job in the address and in the browser: inside huggingface.co the address
        of the app is lost when the page is left."""
        self.js(f"window.SwingTrace.remember({json.dumps(job_id)})")

    def apply_job_settings(self) -> None:
        job = self.job
        if job.get("drawing_scope") in ("stop", "follow"):
            self.scope = job["drawing_scope"]
            self.scope_radio.set_value(self.scope)
        if "trail_style" in job:
            self.before, self.after, self.thickness, self.dashed, self.follow = job["trail_style"]
            self.before_input.set_value(self.before)
            self.after_input.set_value(self.after)
            self.follow_input.set_value(self.follow)
            self.thickness_slider.set_value(self.thickness)
            self.dashed_box.set_value(self.dashed)

    # ---------- leaving ----------
    def ask_exit(self, _=None) -> None:
        if not self.ended:
            self.exit_dialog.open()

    async def exit(self) -> None:
        """Stop running work, remove the video from the server and show a closing screen."""
        if self.ended:
            return
        self.ended = True
        self.exit_dialog.close()
        job, upload, self.job, self.upload = self.job, self.upload, None, None
        for work in [w for w in (*TRACKING.values(), *EXPORTS.values()) if w.page is self]:
            work.discard = True  # Its files are removed when it has stopped.
            work.progress.cancel.set()
        if job is not None and job["id"] not in EXPORTS:
            discard_job(job)
        self.remember(None)
        self.js("window.SwingTrace.finish()")
        self.main.set_visibility(False)
        self.end_screen.set_visibility(True)
        if upload is not None and self.busy != "tracking":
            rmtree(upload.path.parent, ignore_errors=True)

    async def maybe_export(self) -> None:
        await self.export(requested=False)

    async def export(self, *, requested: bool) -> None:
        job = self.job
        if job is None or self.busy is not None or job["id"] in EXPORTS:
            return
        d = derive(job, self.scope)
        auto_requested = d.can_export and job.pop("auto_export_pending", False)
        follow_requested = job.pop("follow_export_requested", False)
        if not (d.can_export and (auto_requested or requested or follow_requested)):
            return
        if job.get("export_original") and original_file(job) is None \
                and not (job["dir"] / "export_source.mp4").is_file():
            if requested:
                self.export_message = ("error", "元の解像度で保存するには、元の動画を選んでください。")
                self.export_area.refresh()
            return
        self.busy = "export"
        self.progress = Progress(text="軌道付き動画を書き出しています…", value=0.0)
        work = EXPORTS[job["id"]] = Work(self.progress, page=self)
        self.export_message = None
        self.refresh_all()
        target = job["source"].with_name("swingtrace.mp4")
        progress = self.progress
        shaft_plane = None
        if job.get("shaft_enabled"):
            shaft_plane = ShaftPlane(job.get("shaft_start", 0), job.get("shaft_points", DEFAULT_SHAFT_POINTS))

        def step(done: int, total: int) -> None:
            progress.value = done / total
            progress.text = f"MP4作成中 · {done:,} / {total:,} コマ"
            progress.check()

        started = time.monotonic()
        try:
            source, info, path = job["source"], job["info"], d.render_path
            if job.get("export_original"):
                def tick(elapsed: float) -> None:
                    progress.text = f"元の解像度の動画を準備しています… {elapsed:.0f}秒"
                    progress.check()

                progress.text, progress.value = "元の解像度の動画を準備しています…", None
                source, info = await run.io_bound(original_export_source, job, tick)
                analysis = job["info"]
                path = scale_path(path, info.width / analysis.width, info.height / analysis.height)
                progress.value = 0.0
            await run.io_bound(export_video, source, info, path, target, step,
                               split=d.split, end=d.end, style=self.style, shaft_plane=shaft_plane,
                               hidden=d.hidden, impact=d.impact)
            job["export_size"] = (info.width, info.height)
            job["export"] = target
            print(f"[SwingTrace] MP4作成 {info.width}x{info.height} {time.monotonic() - started:.1f}s", flush=True)
            job.pop("style_changed", None)
            job.pop("shaft_changed", None)
        except Cancelled:
            self.export_message = ("info", "MP4の作成を中止しました。")
        except Exception as error:
            self.export_message = ("error", f"MP4を作成できませんでした。{error}")
        finally:
            self.busy = None
            work.message = self.export_message
            if work.discard:
                discard_job(job)
            else:
                save_job(job)
            EXPORTS.pop(job["id"], None)
            work.finished.set()
        if not self.ended:
            self.refresh_all()

    # ---------- startup ----------
    async def start(self, job_id: str | None) -> None:
        try:
            await self.client.connected(timeout=60)
        except TimeoutError:
            return
        self.mount_picker()
        from_address = job_id is not None
        try:
            stored = await self.client.run_javascript("window.SwingTrace.start()", timeout=10)
        except TimeoutError:
            stored = None
        if job_id is None:
            job_id = stored if isinstance(stored, str) and JOB_ID.fullmatch(stored) else None
        if job_id is None:
            return
        if job_id in TRACKING:
            self.notify("解析を続けています")
            await self.join_tracking(job_id, TRACKING[job_id])
            return
        work = EXPORTS.get(job_id)
        if work is not None:
            # Another page of the same browser started it and was left.
            work.page = self
            self.busy, self.progress = "tracking", work.progress
            self.refresh_all()
            await work.finished.wait()
            self.busy = None
            self.export_message = work.message
            if self.ended or not self.alive():
                return
        restored = restore_job(job_id)
        if restored is None:
            self.remember(None)
            if from_address:
                self.tracking_message = ("info", "前回の編集データは保存期間（24時間）を過ぎたか、"
                                                 "サーバーの再起動で消えたため復元できませんでした。")
            self.refresh_all()
            return
        self.job = restored
        self.remember(job_id)
        self.apply_job_settings()
        self.notify("編集中のデータを復元しました")
        await self.after_change()


# The page is kept for five minutes, so that a phone coming back goes on where it was.
@ui.page("/", reconnect_timeout=300)
async def index(client: Client, job: str | None = None) -> None:
    ui.dark_mode(True)
    ui.colors(primary="#68E5BD", dark="#172a30", dark_page="#101c21")
    page = SwingTracePage(client)
    page.build()
    await page.start(job)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(host="0.0.0.0", port=7860, title="SwingTrace クラブヘッド追跡", favicon="⛳",
           dark=True, reload=False, show=False, reconnect_timeout=20)
