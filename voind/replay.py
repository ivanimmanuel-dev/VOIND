"""Replay helpers: interval grouping over recorded states and sidecar video access.

Nothing here recomputes a measurement. Replay shows what was recorded; a
different answer requires a new processing run and a new session.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROBLEM_STATES = ("DEGRADED", "LOST", "RECOVERING")


@dataclass
class Interval:
    state: str
    start: int        # position in SessionData.frames (inclusive)
    end: int          # position in SessionData.frames (inclusive)
    start_frame: int  # frame_index at start
    end_frame: int
    t_start: float
    t_end: float

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def state_intervals(frames: list[dict], states=PROBLEM_STATES) -> list[Interval]:
    """Group consecutive rows sharing a state into intervals, keeping only ``states``."""
    out: list[Interval] = []
    i, n = 0, len(frames)
    while i < n:
        s = frames[i]["state"]
        j = i
        while j + 1 < n and frames[j + 1]["state"] == s:
            j += 1
        if s in states:
            out.append(Interval(s, i, j, frames[i]["frame_index"], frames[j]["frame_index"],
                                frames[i]["t"], frames[j]["t"]))
        i = j + 1
    return out


SEVERITY = {"RECOVERING": 1, "DEGRADED": 2, "LOST": 3}


@dataclass
class Incident:
    """One continuous stretch of trouble, e.g. DEGRADED -> LOST -> RECOVERING."""
    start: int
    end: int
    start_frame: int
    end_frame: int
    t_start: float
    t_end: float
    worst: str
    lost_frames: int
    onset: int  # position of the first frame in the worst state

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def incidents(frames: list[dict]) -> list[Incident]:
    out: list[Incident] = []
    i, n = 0, len(frames)
    while i < n:
        if frames[i]["state"] not in SEVERITY:
            i += 1
            continue
        j = i
        while j + 1 < n and frames[j + 1]["state"] in SEVERITY:
            j += 1
        run = frames[i:j + 1]
        worst = max((f["state"] for f in run), key=SEVERITY.__getitem__)
        onset = i + next(k for k, f in enumerate(run) if f["state"] == worst)
        out.append(Incident(i, j, frames[i]["frame_index"], frames[j]["frame_index"], frames[i]["t"],
                            frames[j]["t"], worst, sum(f["state"] == "LOST" for f in run), onset))
        i = j + 1
    return out


class SidecarVideo:
    """Random access to the session's MJPG sidecar by video frame index."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise OSError(f"Cannot open video {self.path.name}")
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next = 0  # index the next sequential read would return

    def read(self, index: int) -> np.ndarray | None:
        if index is None or index < 0:
            return None
        if index != self._next:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            self._next = -1
            return None
        self._next = index + 1
        return frame

    def release(self) -> None:
        self.cap.release()
