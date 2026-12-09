"""Background thread for the tracked-surface experience.

Reads frames, tracks the selected surface, draws the effect and records, all
off the UI thread. The UI receives the newest frame through a two-slot queue
(older frames are dropped, never queued up) and sends commands through a
second queue that is applied between frames.

Each frame exists at two sizes: an **output** frame (up to 1280 px wide) that
is shown and recorded, and a **processing** frame (up to 640 px wide, grey)
derived from it, which tracking uses. Tracking always runs on the camera
image itself, never on the composited result.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .capture import SourceError, VideoSource, processing_size
from .clip import ClipRecorder, ClipStats, recording_paths
from .compositor import Fader, Sprite, placement, render
from .surface import SurfaceParams, SurfaceResult, SurfaceTarget, SurfaceTracker, TargetError, build_target
from .worker import _offer_latest

OUTPUT_MAX_WIDTH = 1280
PROC_MAX_WIDTH = 640


def proc_gray(out_frame: np.ndarray, proc_size: tuple[int, int]) -> np.ndarray:
    """The tracking image for an output frame. The UI uses the same function for selection."""
    small = out_frame if out_frame.shape[1::-1] == tuple(proc_size) else \
        cv2.resize(out_frame, proc_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


@dataclass
class SurfaceFrame:
    id: int
    raw: np.ndarray                 # output-size camera image, untouched
    out: np.ndarray                 # the same with the effect drawn on
    result: SurfaceResult | None
    fade: float
    quad_out: np.ndarray | None     # outline as drawn, output pixels
    proc_fps: float | None
    track_ms: float
    render_ms: float
    recording: ClipStats | None


class SurfaceWorker(threading.Thread):
    def __init__(self, open_source: Callable[[], VideoSource], sprite: Sprite | Callable[[], Sprite | None] | None,
                 recordings: Path, realtime_files: bool = True, params: SurfaceParams | None = None):
        super().__init__(name="voind-surface", daemon=True)
        self.open_source = open_source
        self.sprite = sprite
        self.recordings = Path(recordings)
        self.realtime_files = realtime_files
        self.params = params or SurfaceParams()
        self.frames: queue.Queue = queue.Queue(maxsize=2)
        self.messages: queue.Queue = queue.Queue(maxsize=200)
        self._commands: queue.Queue = queue.Queue()
        self._halt = threading.Event()
        # effect state, touched only by this thread
        self._paused = False
        self._playing = True
        self._strength = 1.0
        self._grid: Sprite | None = None
        self._show_grid = False
        self._anim_t = 0.0
        self._fader = Fader()
        self._last_pose = None
        self._recorders: dict[str, ClipRecorder] = {}
        self.tracker: SurfaceTracker | None = None
        self.target: SurfaceTarget | None = None

    # -- UI thread --------------------------------------------------------------
    def stop(self) -> None:
        self._halt.set()

    def command(self, *cmd) -> None:
        self._commands.put(cmd)

    # -- worker thread ------------------------------------------------------------
    def _say(self, *msg) -> None:
        try:
            self.messages.put_nowait(msg)
        except queue.Full:
            pass

    def run(self) -> None:
        try:
            src = self.open_source()
        except SourceError as exc:
            self._say("error", str(exc))
            self._say("stopped")
            return
        except Exception as exc:
            self._say("error", f"Could not open the source: {exc}")
            self._say("stopped")
            return
        if callable(self.sprite):
            try:
                self.sprite = self.sprite()
            except Exception as exc:
                self.sprite = None
                self._say("error", f"The animation could not be loaded, so the alignment grid stands in: {exc}")
        info = src.info
        out_size = processing_size(info.width, info.height, OUTPUT_MAX_WIDTH)
        proc_size = processing_size(out_size[0], out_size[1], PROC_MAX_WIDTH)
        self.out_size, self.proc_size = out_size, proc_size
        self.scale = out_size[0] / proc_size[0]
        self.tracker = SurfaceTracker(None, self.params, proc_size)
        self.info = info
        self._say("opened", info, out_size, proc_size, None if self.sprite is None else self.sprite.name)

        done: deque[float] = deque(maxlen=31)
        frame_id = 0
        misses = 0
        stalled = False
        next_due = None
        last_t = None
        pace = info.kind == "file" and self.realtime_files and info.fps
        try:
            while not self._halt.is_set():
                self._handle_commands()
                if self._paused:
                    time.sleep(0.02)
                    next_due, last_t = None, None
                    continue
                frame, src_idx, pos_ms = src.read()
                if frame is None:
                    if info.kind == "file":
                        self._say("ended")
                        break
                    misses += 1
                    if misses == 15 and not stalled:
                        stalled = True
                        self._say("camera", False)
                    if misses > 150:
                        self._say("error", "The camera stopped delivering frames.")
                        break
                    time.sleep(0.01)
                    continue
                if stalled:
                    stalled = False
                    self._say("camera", True)
                misses = 0

                t = pos_ms / 1000.0 if pos_ms is not None else time.monotonic()
                dt = 0.0 if last_t is None else min(max(t - last_t, 0.0), 0.25)
                last_t = t
                out = frame if frame.shape[1::-1] == out_size else cv2.resize(frame, out_size, interpolation=cv2.INTER_AREA)
                gray = proc_gray(out, proc_size)

                t0 = time.perf_counter()
                result = self.tracker.process(gray) if self.target is not None else None
                t1 = time.perf_counter()
                composed, quad_out, fade = self._draw(out, result, dt)
                t2 = time.perf_counter()

                self._record(out, composed, t)
                now = time.monotonic()
                done.append(now)
                fps = (len(done) - 1) / (done[-1] - done[0]) if len(done) >= 2 and done[-1] > done[0] else None
                rec = self._recorders.get("composited")
                _offer_latest(self.frames, SurfaceFrame(frame_id, out, composed, result, fade, quad_out, fps,
                                                       (t1 - t0) * 1000, (t2 - t1) * 1000,
                                                       rec.stats if rec else None))
                frame_id += 1
                if pace:
                    period = 1.0 / info.fps
                    next_due = (now if next_due is None else next_due) + period
                    delay = next_due - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    elif delay < -0.25:
                        next_due = None
        finally:
            self._stop_recording()
            src.release()
            self._say("stopped")

    def _draw(self, out: np.ndarray, result: SurfaceResult | None, dt: float):
        if result is None or self.target is None:
            return out, None, 0.0
        if self._playing:
            self._anim_t += dt
        visible = result.visible
        if visible:
            S = np.diag([self.scale, self.scale, 1.0])
            to_out = S @ result.H                 # reference (processing px) → output px
            self._last_pose = (to_out, result.quad * self.scale)
        # Inside the grace period the overlay holds where it was; it fades only once the surface is lost.
        holding = not visible and result.state == "TRACKING" and self._last_pose is not None
        fade = self._fader.value if holding else self._fader.update(visible, dt if dt > 0 else 1 / 30)
        if fade <= 0:
            self._last_pose = None
        sprite = self._grid if (self._show_grid or self.sprite is None) else self.sprite
        if self._last_pose is None or sprite is None or self._strength <= 0:
            return out, (self._last_pose[1] if self._last_pose else None), fade
        to_out, quad_out = self._last_pose
        fill = sprite is self._grid
        A = placement(sprite.size, self.target.surface_size, fill=fill)
        composed = out.copy()
        render(composed, sprite.frame_at(self._anim_t), to_out @ self.target.to_ref @ A, quad_out,
               self._strength * fade)
        return composed, quad_out, fade

    # -- commands ------------------------------------------------------------------
    def _handle_commands(self) -> None:
        while True:
            try:
                cmd = self._commands.get_nowait()
            except queue.Empty:
                return
            name, args = cmd[0], cmd[1:]
            if name == "pause":
                self._paused = True
            elif name == "resume":
                self._paused = False
            elif name == "target":
                self._set_target(*args)
            elif name == "clear_target":
                self.target = None
                self.tracker.set_target(None)
                self._fader.reset()
                self._last_pose = None
            elif name == "playing":
                self._playing = bool(args[0])
            elif name == "strength":
                self._strength = float(np.clip(args[0], 0, 1))
            elif name == "sprite":
                try:
                    self.sprite = args[0]() if callable(args[0]) else args[0]
                except Exception as exc:
                    self._say("error", f"The animation could not be loaded: {exc}")
            elif name == "grid":
                self._show_grid = bool(args[0])
                if self._show_grid and self._grid is None:
                    from .compositor import alignment_grid
                    self._grid = Sprite.from_animation(alignment_grid(), shadow=0)
            elif name == "record_start":
                self._start_recording(*args)
            elif name == "record_stop":
                self._stop_recording()

    def _set_target(self, gray: np.ndarray, quad_proc: np.ndarray) -> None:
        try:
            target = build_target(gray, quad_proc, self.params)
        except TargetError as exc:
            self._say("target_error", str(exc))
            return
        self.target = target
        self.tracker.set_target(target)
        self._fader.reset()
        self._last_pose = None
        self._anim_t = 0.0
        if self.sprite is None and self._grid is None:
            from .compositor import alignment_grid
            self._grid = Sprite.from_animation(alignment_grid(), shadow=0)
        self._say("target_set", len(target.keypoints), target.surface_size)

    # -- recording ---------------------------------------------------------------------
    def _start_recording(self, with_original: bool = False) -> None:
        if self._recorders:
            return
        fps = self.info.fps if self.info.fps and 5 <= self.info.fps <= 120 else 30.0
        paths = recording_paths(self.recordings, with_original)
        started = {}
        try:
            for kind, path in paths.items():
                rec = ClipRecorder(path, fps, self.out_size)
                rec.start()
                started[kind] = rec
        except OSError as exc:
            for rec in started.values():
                rec.stop()
            self._say("error", str(exc))
            return
        self._recorders = started
        self._say("recording", {k: r.path for k, r in started.items()})

    def _record(self, raw: np.ndarray, composed: np.ndarray, t: float) -> None:
        if not self._recorders:
            return
        if "composited" in self._recorders:
            self._recorders["composited"].submit(composed, t)
        if "original" in self._recorders:
            self._recorders["original"].submit(raw, t)
        if any(r.stats.error for r in self._recorders.values()):
            self._stop_recording()

    def _stop_recording(self) -> None:
        if not self._recorders:
            return
        recs, self._recorders = self._recorders, {}
        self._say("recorded", {k: r.stop() for k, r in recs.items()})
