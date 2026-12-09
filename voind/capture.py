"""Camera and video-file input."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


class SourceError(RuntimeError):
    pass


@dataclass
class SourceInfo:
    kind: str                 # 'camera' | 'file'
    name: str                 # camera index or file path
    width: int
    height: int
    fps: float | None         # as reported by the source; None when unknown
    frame_count: int | None   # files only

    def to_dict(self) -> dict:
        return asdict(self)


def processing_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    """Largest size no wider than ``max_width`` with the source aspect ratio.

    Dimensions are rounded to even numbers, which video codecs prefer. Frames
    are never upscaled.
    """
    if width <= 0 or height <= 0:
        raise ValueError("source dimensions must be positive")
    scale = min(1.0, max_width / width)
    w = max(2, int(round(width * scale / 2)) * 2)
    h = max(2, int(round(height * scale / 2)) * 2)
    return w, h


def resize_for_processing(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (frame.shape[1], frame.shape[0]) == size:
        return frame
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _sane_fps(value: float) -> float | None:
    return float(value) if value and 1.0 <= value <= 1000.0 else None


class VideoSource:
    """Thin wrapper over ``cv2.VideoCapture`` that validates the source up front.

    Opening reads one frame so that a camera that enumerates but delivers
    nothing, or a file OpenCV cannot decode, fails immediately with a clear
    message instead of producing an empty stream.
    """

    def __init__(self, cap: cv2.VideoCapture, info: SourceInfo, first: np.ndarray):
        self.cap = cap
        self.info = info
        self._pending: np.ndarray | None = first
        self.frames_read = 0

    @classmethod
    def open_camera(cls, index: int) -> "VideoSource":
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(index), backend)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"Camera {index} could not be opened. It may be absent or in use by another program.")
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise SourceError(f"Camera {index} opened but delivered no frames.")
        info = SourceInfo("camera", str(index), frame.shape[1], frame.shape[0],
                          _sane_fps(cap.get(cv2.CAP_PROP_FPS)), None)
        return cls(cap, info, frame)

    @classmethod
    def open_file(cls, path: str | Path) -> "VideoSource":
        path = Path(path)
        if not path.is_file():
            raise SourceError(f"Video file not found: {path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"{path.name} is not a video format OpenCV can open.")
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise SourceError(f"{path.name} opened but no frame could be decoded.")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        info = SourceInfo("file", str(path), frame.shape[1], frame.shape[0],
                          _sane_fps(cap.get(cv2.CAP_PROP_FPS)), count if count > 0 else None)
        return cls(cap, info, frame)

    def read(self) -> tuple[np.ndarray | None, int, float | None]:
        """Return (frame or None at end/failure, source frame index, position in ms)."""
        if self._pending is not None:
            frame, self._pending = self._pending, None
            ok = True
        else:
            ok, frame = self.cap.read()
        if not ok or frame is None:
            return None, self.frames_read, None
        idx = self.frames_read
        self.frames_read += 1
        pos_ms = None
        if self.info.kind == "file" and self.info.fps:
            pos_ms = idx * 1000.0 / self.info.fps
        return frame, idx, pos_ms

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
