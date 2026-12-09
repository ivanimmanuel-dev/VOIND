"""Background processing thread for a live source.

The worker reads, processes and (optionally) records frames. It talks to the
UI through two queues:

* ``frames`` holds at most two (FrameResult, image) pairs. When the UI falls
  behind, the oldest pair is discarded, so the display always shows the newest
  frame and memory stays flat.
* ``messages`` carries rare status updates: opened, recording started/stopped,
  errors, end of stream.

Commands from the UI (pause, reset, record) go through a third queue and are
applied between frames, so the tracker and recorder are only ever touched by
this thread.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from .calibration import Calibration, CalibrationError
from .capture import SourceError, VideoSource, processing_size, resize_for_processing
from .config import ProcessingSettings
from .storage import RecordingError, SessionInfo, SessionRecorder
from .tracker import Tracker


def _offer_latest(q: queue.Queue, item) -> None:
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


class StreamWorker(threading.Thread):
    def __init__(self, open_source: Callable[[], VideoSource], settings: ProcessingSettings,
                 calibration: Calibration | None, db_path: Path):
        super().__init__(name="voind-stream", daemon=True)
        self.open_source = open_source
        self.settings = settings
        self.calibration = calibration
        self.db_path = Path(db_path)
        self.frames: queue.Queue = queue.Queue(maxsize=2)
        self.messages: queue.Queue = queue.Queue(maxsize=200)
        self._commands: queue.Queue = queue.Queue()
        self._halt = threading.Event()
        self._paused = False
        self.recorder: SessionRecorder | None = None

    # -- called from the UI thread ----------------------------------------
    def stop(self) -> None:
        self._halt.set()

    def command(self, name: str) -> None:
        self._commands.put(name)

    # -- worker ------------------------------------------------------------
    def _say(self, kind: str, *payload) -> None:
        try:
            self.messages.put_nowait((kind, *payload))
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

        info = src.info
        proc_size = processing_size(info.width, info.height, self.settings.max_width)
        calib = None
        calib_note = "none loaded"
        if self.calibration is not None:
            try:
                calib = self.calibration.for_resolution(*proc_size)
                calib_note = f"applied, scaled to {proc_size[0]}x{proc_size[1]}"
                if self.calibration.image_size != (info.width, info.height):
                    calib_note += (f" (calibrated at {self.calibration.image_size[0]}x"
                                   f"{self.calibration.image_size[1]}, source is {info.width}x{info.height})")
            except CalibrationError as exc:
                calib_note = f"not applied: {exc}"
        self._calib_applied = calib
        tracker = Tracker(self.settings.tracker, calib)
        self._say("opened", info, proc_size, calib_note)

        done_times: deque[float] = deque(maxlen=31)  # completion times of the last 30 frame intervals
        next_due = None
        camera_misses = 0
        pace = info.kind == "file" and self.settings.realtime_files and info.fps
        try:
            while not self._halt.is_set():
                self._handle_commands(tracker, info, proc_size)
                if self._paused:
                    time.sleep(0.03)
                    done_times.clear()
                    next_due = None
                    continue

                frame, src_idx, pos_ms = src.read()
                if frame is None:
                    if info.kind == "file":
                        self._say("ended", "End of video file.")
                        break
                    camera_misses += 1
                    if camera_misses > 50:
                        self._say("error", "The camera stopped delivering frames.")
                        break
                    time.sleep(0.01)
                    continue
                camera_misses = 0

                t_cap = time.monotonic()
                small = resize_for_processing(frame, proc_size)
                res = tracker.process(small, t_cap, src_idx, pos_ms)

                now = time.monotonic()
                done_times.append(now)
                if len(done_times) >= 2 and done_times[-1] > done_times[0]:
                    res.proc_fps = (len(done_times) - 1) / (done_times[-1] - done_times[0])

                if self.recorder is not None:
                    self.recorder.submit(res, small)
                    if self.recorder.stats.error:
                        self._stop_recording()
                _offer_latest(self.frames, (res, small, self.recorder.stats if self.recorder else None))

                if pace:
                    period = 1.0 / info.fps
                    next_due = (now if next_due is None else next_due) + period
                    delay = next_due - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    elif delay < -0.25:
                        next_due = None  # fell behind; stop trying to catch up
        finally:
            self._stop_recording()
            src.release()
            self._say("stopped")

    def _handle_commands(self, tracker: Tracker, info, proc_size) -> None:
        while True:
            try:
                cmd = self._commands.get_nowait()
            except queue.Empty:
                return
            if cmd == "pause":
                self._paused = True
            elif cmd == "resume":
                self._paused = False
            elif cmd == "reset":
                tracker.request_reset()
            elif cmd == "record_start" and self.recorder is None:
                self._start_recording(info, proc_size)
            elif cmd == "record_stop":
                self._stop_recording()

    def _start_recording(self, info, proc_size) -> None:
        calib = self._calib_applied
        session = SessionInfo(
            source=info.to_dict(), proc_size=proc_size, settings=self.settings.to_dict(),
            calibration=calib.to_dict() if calib is not None else None)
        rec = SessionRecorder(self.db_path, session, info.fps,
                              store_points=self.settings.store_overlay_points)
        try:
            rec.start()
        except RecordingError as exc:
            self._say("error", str(exc))
            return
        self.recorder = rec
        self._say("recording", rec.session_id, rec.video_path)

    def _stop_recording(self) -> None:
        if self.recorder is None:
            return
        rec, self.recorder = self.recorder, None
        stats = rec.stop()
        self._say("recorded", rec.session_id, stats)
