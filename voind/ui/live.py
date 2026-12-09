"""Diagnostics page: whole-scene tracking with every measurement on show, recorded as a session."""

from __future__ import annotations

import queue
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog

from ..capture import VideoSource
from ..diagnosis import LiveDiagnoser
from ..overlay import draw
from ..worker import StreamWorker
from . import inspector as I
from . import theme as T
from . import widgets as W
from .video import Timeline, VideoView


def result_to_row(res) -> dict:
    td = res.translation_dir or (None, None, None)
    return {
        "state": res.state, "segment_id": res.segment_id, "quality": res.quality, "ref_gap": res.ref_gap,
        "n_features": res.n_features, "n_candidates": res.n_candidates, "n_filtered": res.n_filtered,
        "n_inliers": res.n_inliers, "inlier_ratio": res.inlier_ratio, "geom_model": res.geom_model,
        "geom_ok": res.geom_ok, "geom_reason": res.geom_reason, "median_disp_px": res.median_disp_px,
        "motion_evidence": res.motion_evidence, "pose_model": res.pose_model, "rotation_deg": res.rotation_deg,
        "tdir_x": td[0], "tdir_y": td[1], "tdir_z": td[2], "pose_note": res.pose_note,
        "brightness": res.brightness, "contrast": res.contrast, "sharpness": res.sharpness,
        "proc_ms": res.proc_ms, "proc_fps": res.proc_fps,
    }


def frame_pill(row: dict):
    state = row["state"]
    if state == "TRACKING":
        return None
    label = {"LOST": "Tracking lost", "RECOVERING": f"Recovering · segment {row['segment_id']}",
             "DEGRADED": "Tracking degraded", "INITIALIZING": "Starting"}.get(state, state.title())
    return label, T.STATE_COLOUR.get(state, T.GREY)


def frame_note(row: dict, diag):
    if row["state"] == "TRACKING" or diag is None or not diag.findings:
        return None
    lead = diag.primary
    return lead.title, f"{sentence(lead.cause)} {sentence(lead.evidence)}", T.LEVEL_COLOUR.get(diag.level, T.ORANGE)


def sentence(text: str) -> str:
    text = text.strip()
    return f"{text[:1].upper()}{text[1:]}{'' if text.endswith('.') else '.'}" if text else ""


class LivePage(tk.Frame):
    HISTORY = 600

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.SURFACE)
        self.app = app
        self.worker: StreamWorker | None = None
        self._pending = None
        self.kind = None
        self.paused = False
        self.recording = False
        self.rec_started = None
        self.calibrated = False
        self.camera_index = 0
        self.diagnoser = LiveDiagnoser()
        self.hist = I.new_history()
        self._states = deque(maxlen=self.HISTORY)
        self._ratios = deque(maxlen=self.HISTORY)
        self._last = None
        self._last_series = 0.0
        self.source_text = ""

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_header().grid(row=0, column=0, columnspan=2, sticky="ew", padx=28, pady=(22, 16))

        left = tk.Frame(self, bg=T.SURFACE)
        left.grid(row=1, column=0, sticky="nsew", padx=(28, 16), pady=(0, 24))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.video = VideoView(left)
        self.video.grid(row=0, column=0, sticky="nsew")
        self.video.empty("camera", "No source", "Open a camera or a video file. Nothing is captured until you do.")

        tl = W.Card(left, bg=T.SURFACE, pad=(16, 12), height=96)
        tl.grid(row=1, column=0, sticky="ew", pady=(14, 0))
        head = tk.Frame(tl.body, bg=T.CARD)
        head.pack(fill="x")
        tk.Label(head, text="Tracking quality", bg=T.CARD, fg=T.TEXT2, font=W.F.small_sb).pack(side="left")
        self.tl_caption = tk.Label(head, text="", bg=T.CARD, fg=T.TEXT3, font=W.F.small)
        self.tl_caption.pack(side="right")
        self.timeline = Timeline(tl.body, height=52)
        self.timeline.pack(fill="both", expand=True, pady=(6, 0))

        self._build_dock(left).grid(row=2, column=0, sticky="ew", pady=(14, 0))

        self.side = W.ScrollArea(self, bg=T.SURFACE)
        self.side.canvas.configure(width=372)
        self.side.grid(row=1, column=1, sticky="ns", padx=(0, 24), pady=(0, 24))
        body = self.side.body
        self.status = I.StatusCard(body)
        self.status.pack(fill="x", pady=(0, 12))
        self.metrics = I.MetricsCards(body)
        self.view_card = I.ViewCard(body, app)
        self.view_card.pack(fill="x", pady=(0, 12))
        self._build_recording_card(body).pack(fill="x")
        self._sync()

    # -- layout --------------------------------------------------------------
    def _build_header(self):
        h = tk.Frame(self, bg=T.SURFACE)
        left = tk.Frame(h, bg=T.SURFACE)
        left.pack(side="left")
        tk.Label(left, text="Diagnostics", bg=T.SURFACE, fg=T.TEXT, font=W.F.title).pack(anchor="w")
        self.subtitle = tk.Label(left, text="No source open", bg=T.SURFACE, fg=T.TEXT3, font=W.F.body)
        self.subtitle.pack(anchor="w")
        right = tk.Frame(h, bg=T.SURFACE)
        right.pack(side="right", anchor="e")
        self.rec_badge = W.Badge(right, "", T.RED, bg=T.SURFACE)
        self.state_badge = W.Badge(right, "Idle", T.GREY, bg=T.SURFACE)
        self.state_badge.pack(side="right")
        return h

    def _build_dock(self, parent):
        d = W.Card(parent, bg=T.SURFACE, pad=(12, 10), height=58)
        b = d.body
        tk.Label(b, text="Camera", bg=T.CARD, fg=T.TEXT3, font=W.F.small).pack(side="left", padx=(6, 8))
        self.cam_seg = W.Segmented(b, [(i, str(i)) for i in range(4)], 0, self._pick_camera, min_seg=34, height=32)
        self.cam_seg.pack(side="left", padx=(0, 8))
        self.btn_cam = W.Button(b, "Open camera", "camera", self.open_camera, "primary")
        self.btn_cam.pack(side="left", padx=(0, 8))
        self.btn_file = W.Button(b, "Open video", "folder", self.open_file)
        self.btn_file.pack(side="left")
        self.btn_rec = W.Button(b, "Record", "record", self.toggle_record, "danger")
        self.btn_rec.pack(side="right")
        self.btn_reset = W.Button(b, "", "reset", self.reset_reference, tip="Reset reference")
        self.btn_reset.pack(side="right", padx=(0, 12))
        self.btn_stop = W.Button(b, "", "stop", self.stop)
        self.btn_stop.pack(side="right", padx=(0, 6))
        self.btn_pause = W.Button(b, "", "pause", self.toggle_pause)
        self.btn_pause.pack(side="right", padx=(0, 6))
        return d

    def _build_recording_card(self, parent):
        c = I.card(parent, "Recording")
        self.rec_status = W.KeyValue(c.body, "Status")
        self.rec_status.pack(fill="x", pady=(0, 4))
        self.rec_frames = W.KeyValue(c.body, "Frames saved")
        self.rec_frames.pack(fill="x", pady=(0, 4))
        self.rec_drops = W.KeyValue(c.body, "Dropped")
        self.rec_drops.pack(fill="x")
        self.rec_status.set("Not recording", T.TEXT3)
        return c

    # -- actions ---------------------------------------------------------------
    def _pick_camera(self, idx):
        self.camera_index = idx

    def open_camera(self):
        idx = self.camera_index
        self._start(lambda: VideoSource.open_camera(idx), "camera", f"Opening camera {idx}…")

    def open_file(self):
        path = filedialog.askopenfilename(
            title="Open video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.m4v *.wmv"), ("All files", "*.*")])
        if path:
            self._start(lambda: VideoSource.open_file(path), "file", f"Opening {Path(path).name}…")

    def _start(self, opener, kind, message):
        if self.worker is not None and self.worker.is_alive():
            self._pending = (opener, kind, message)
            self.worker.stop()
            return
        if not self.app.claim_source(self, lambda: self._start(opener, kind, message)):
            return
        self.app.replay.pause()
        self.kind, self.paused = kind, False
        self._states.clear()
        self._ratios.clear()
        self.hist = I.new_history()
        self.diagnoser.reset()
        self.timeline.set_data([], [])
        self.tl_caption.configure(text="")
        self.video.empty("camera" if kind == "camera" else "video", message, "Validating the source…")
        self.worker = StreamWorker(opener, self.app.settings, self.app.calibration, self.app.db_path)
        self.worker.start()
        self._sync()

    def stop(self):
        if self.worker is not None:
            self.worker.stop()

    def toggle_pause(self):
        if self.worker is None or self.kind != "file":
            return
        self.paused = not self.paused
        self.worker.command("pause" if self.paused else "resume")
        self._sync()

    def reset_reference(self):
        if self.worker is not None:
            self.worker.command("reset")
            self.app.toast("Reference reset. A new segment starts with the next good frame.", "info")

    def toggle_record(self):
        if self.worker is None:
            return
        self.worker.command("record_stop" if self.recording else "record_start")
        self.btn_rec.set_enabled(False)

    def _sync(self):
        running = self.worker is not None and self.worker.is_alive()
        for w in (self.btn_stop, self.btn_reset, self.btn_rec):
            w.set_enabled(running)
        self.btn_pause.set_enabled(running and self.kind == "file")
        self.btn_pause.set(icon="play" if self.paused else "pause")
        if self.recording:
            self.btn_rec.set("Stop recording", "stop", "solid_danger")
        else:
            self.btn_rec.set("Record", "record", "danger")
        self.btn_rec.set_enabled(running)
        if not self.recording:
            self.rec_badge.pack_forget()

    # -- polling ----------------------------------------------------------------
    def poll(self):
        w = self.worker
        if w is None:
            return
        while True:
            try:
                msg = w.messages.get_nowait()
            except queue.Empty:
                break
            self._on_message(msg)
        latest = None
        while True:
            try:
                latest = w.frames.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            self._render(*latest)
        if self.recording and self.rec_started:
            secs = int(time.monotonic() - self.rec_started)
            self.rec_badge.set(f"REC  {secs // 60:02d}:{secs % 60:02d}", T.RED)

    def _on_message(self, msg):
        kind = msg[0]
        if kind == "opened":
            info, proc, calib_note = msg[1:]
            name = f"Camera {info.name}" if info.kind == "camera" else Path(info.name).name
            self.calibrated = calib_note.startswith("applied")
            fps = f"{info.fps:.0f} fps source" if info.fps else "source fps not reported"
            self.source_text = f"{name} · {info.width}×{info.height} → {proc[0]}×{proc[1]} · {fps}"
            self.subtitle.configure(text=self.source_text)
            self.metrics.src_fps.set(f"{info.fps:.2f} fps" if info.fps else "not reported",
                                     T.TEXT2 if info.fps else T.TEXT3)
            if "not applied" in calib_note:
                self.app.toast(f"Calibration {calib_note}", "warn", 7000)
        elif kind == "recording":
            self.recording, self.rec_started = True, time.monotonic()
            self.rec_status.set(f"Recording · {msg[1]}", T.RED)
            self.rec_badge.pack(side="right", padx=(0, 8))
            self.app.toast("Recording started.", "info")
            self._sync()
        elif kind == "recorded":
            sid, stats = msg[1], msg[2]
            self.recording, self.rec_started = False, None
            if stats.error:
                self.rec_status.set("Failed", T.RED)
                self.app.toast(stats.error, "bad", 9000)
            else:
                self.rec_status.set(f"Saved · {sid}", T.GREEN)
                self.app.toast(f"Session saved: {stats.submitted} frames. Open it from Replay.", "ok", 5000)
            self._show_stats(stats)
            self.app.replay.refresh_library()
            self._sync()
        elif kind == "error":
            self.app.toast(msg[1], "bad", 9000)
        elif kind == "ended":
            self.app.toast("Reached the end of the video.", "info")
        elif kind == "stopped":
            self.worker = None
            self.recording = False
            self._sync()
            if self._pending:
                pending, self._pending = self._pending, None
                self._start(*pending)
            else:
                self._last = None
                self.video.empty("camera", "Stopped", "Open a camera or a video to continue.")
                self.subtitle.configure(text="No source open")
                self.state_badge.set("Idle", T.GREY)
                self.status.idle("Source closed", "The camera and any recording have been released.")

    def _show_stats(self, stats):
        self.rec_frames.set(str(stats.submitted))
        drops = stats.video_dropped + stats.rows_dropped
        self.rec_drops.set(str(drops), T.ORANGE if drops else T.TEXT2)

    def _render(self, res, image, rec_stats):
        row = result_to_row(res)
        diag = self.diagnoser.update(row)
        self._last = (res, image, row, diag)
        self.redraw_frame()
        self.state_badge.set(T.STATE_LABEL.get(res.state, res.state), T.STATE_COLOUR.get(res.state, T.GREY))
        seg = f"Segment {res.segment_id}" if res.segment_id is not None else "No reference"
        self.status.update(res.state, diag, f"{seg}\n{res.quality.replace('_', ' ')} frame")
        self.metrics.fill(row, self.calibrated)
        for k in I.SERIES_KEYS:
            self.hist[k].append(row[k])
        self._states.append(res.state)
        self._ratios.append(res.inlier_ratio)
        if rec_stats is not None:
            self._show_stats(rec_stats)
        now = time.monotonic()
        if now - self._last_series > 0.2:
            self._last_series = now
            self.metrics.series(self.hist)
            self.timeline.set_data(self._states, self._ratios)
            self.tl_caption.configure(text=f"last {len(self._states)} frames")

    def redraw_frame(self):
        if self._last is None:
            return
        res, image, row, diag = self._last
        img = draw(image, self.app.flags, res.features, res.ref_pts, res.cur_pts, res.inlier_mask)
        self.video.show(img, T.STATE_COLOUR.get(res.state), frame_pill(row), frame_note(row, diag))
