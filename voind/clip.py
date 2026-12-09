"""Recording the composited result as an ordinary video file.

Frames are written on a background thread through a bounded queue, so a slow
disk never stalls the camera. The output runs at a constant frame rate: each
submitted frame carries its capture time, and the writer repeats or skips
frames to keep the video's clock in step with real time. A camera that
delivers 24 frames one second and 30 the next still produces a recording that
plays back at the speed it happened, and so does the animation inside it.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ClipStats:
    path: Path | None = None
    submitted: int = 0
    written: int = 0
    repeated: int = 0
    skipped: int = 0
    dropped: int = 0          # frames lost because the writer fell behind
    error: str | None = None
    seconds: float = 0.0


def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    """MP4 when the local OpenCV build can write it, otherwise MJPG in AVI."""
    for suffix, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
        target = path.with_suffix(suffix)
        vw = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if vw.isOpened():
            return vw, target
        vw.release()
        if target.exists() and target.stat().st_size == 0:
            target.unlink()
    raise OSError(f"Could not create a video file at {path.parent}")


class ClipRecorder:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], max_queue: int = 64,
                 constant_rate: bool = True):
        self.requested = Path(path)
        self.fps = float(fps)
        self.size = size
        self.constant_rate = constant_rate
        self.stats = ClipStats()
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None
        self._writer: cv2.VideoWriter | None = None
        self._t0: float | None = None

    @property
    def path(self) -> Path | None:
        return self.stats.path

    def start(self) -> Path:
        self.requested.parent.mkdir(parents=True, exist_ok=True)
        self._writer, self.stats.path = _open_writer(self.requested, self.fps, self.size)
        self._thread = threading.Thread(target=self._loop, name="voind-clip", daemon=True)
        self._thread.start()
        return self.stats.path

    def submit(self, frame: np.ndarray, t: float) -> None:
        """Queue a frame captured at ``t`` seconds (any monotonic clock)."""
        if self._thread is None or self.stats.error:
            return
        self.stats.submitted += 1
        try:
            self._q.put_nowait((t, frame))
        except queue.Full:
            self.stats.dropped += 1

    def stop(self) -> ClipStats:
        if self._thread is not None:
            self._q.put(None)
            self._thread.join(timeout=15)
            self._thread = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return self.stats

    def _loop(self) -> None:
        last = None
        written_until = 0          # number of output frames written so far
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                t, frame = item
                if frame.shape[1::-1] != tuple(self.size):
                    frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
                if not self.constant_rate:
                    self._writer.write(frame)
                    self.stats.written += 1
                    continue
                if self._t0 is None:
                    self._t0 = t
                due = int(round((t - self._t0) * self.fps)) + 1   # frames the video should hold by now
                if due <= written_until:
                    self.stats.skipped += 1
                    last = frame
                    continue
                while written_until < due - 1 and last is not None:
                    self._writer.write(last)         # fill a gap with the previous frame
                    written_until += 1
                    self.stats.repeated += 1
                self._writer.write(frame)
                written_until += 1
                last = frame
            self.stats.written += written_until
            self.stats.seconds = written_until / self.fps
        except Exception as exc:  # reported to the user by the worker
            self.stats.error = f"Recording stopped: {exc}"


def recording_paths(folder: str | Path, with_original: bool) -> dict[str, Path]:
    """Timestamped names that say which file holds what."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(folder)
    out = {"composited": folder / f"voind-{stamp}-with-effect"}
    if with_original:
        out["original"] = folder / f"voind-{stamp}-original"
    return out


def now() -> float:
    return time.monotonic()
