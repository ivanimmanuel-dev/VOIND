"""Replay page: a session library, then frame-by-frame review of one session."""

from __future__ import annotations

import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog

import numpy as np

from ..diagnosis import baseline_from, explain, explain_interval
from ..overlay import draw
from ..replay import SidecarVideo, incidents
from ..report import build_report
from ..storage import SessionStore
from . import inspector as I
from . import theme as T
from . import widgets as W
from .live import frame_note, frame_pill
from .video import Timeline, VideoView

PREROLL = 15  # frames shown before an incident when jumping to it
SPEEDS = [(0.25, "¼×"), (0.5, "½×"), (1.0, "1×"), (2.0, "2×"), (4.0, "4×")]


def _when(created_utc: str) -> str:
    return created_utc[:16].replace("T", "  ") + " UTC"


class ReplayPage(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=T.SURFACE)
        self.app = app
        self.db: Path = app.db_path
        self.store: SessionStore | None = None
        self.data = None
        self.video: SidecarVideo | None = None
        self.base = None
        self.incidents = []
        self.incident_rows: list[W.ListRow] = []
        self.pos = 0
        self.speed = 1.0
        self.playing = False
        self.calibrated = False
        self._job = None
        self._highlight = None
        self._current = None
        self._building = False

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_header().grid(row=0, column=0, sticky="ew", padx=28, pady=(22, 16))
        self.library = self._build_library()
        self.session = self._build_session()
        for f in (self.library, self.session):
            f.grid(row=1, column=0, sticky="nsew")
        self.show_library()

    # -- layout ----------------------------------------------------------------
    def _build_header(self):
        h = tk.Frame(self, bg=T.SURFACE)
        left = tk.Frame(h, bg=T.SURFACE)
        left.pack(side="left")
        row = tk.Frame(left, bg=T.SURFACE)
        row.pack(anchor="w")
        self.btn_back = W.Button(row, "", "back", self.show_library, "ghost", bg=T.SURFACE, height=32)
        self.title = tk.Label(row, text="Replay", bg=T.SURFACE, fg=T.TEXT, font=W.F.title)
        self.title.pack(side="left")
        self.subtitle = tk.Label(left, text="", bg=T.SURFACE, fg=T.TEXT3, font=W.F.body)
        self.subtitle.pack(anchor="w")
        right = tk.Frame(h, bg=T.SURFACE)
        right.pack(side="right")
        self.btn_report = W.Button(right, "Export report", "report", self.export_report, "primary", bg=T.SURFACE)
        self.btn_other = W.Button(right, "Open database", "database", self.choose_database, bg=T.SURFACE)
        self.state_badge = W.Badge(right, "", T.GREY, bg=T.SURFACE)
        self._header_right = right
        return h

    def _build_library(self):
        f = tk.Frame(self, bg=T.SURFACE)
        self.lib_scroll = W.ScrollArea(f, bg=T.SURFACE)
        self.lib_scroll.pack(fill="both", expand=True, padx=(28, 28), pady=(0, 24))
        return f

    def _build_session(self):
        f = tk.Frame(self, bg=T.SURFACE)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)
        left = tk.Frame(f, bg=T.SURFACE)
        left.grid(row=0, column=0, sticky="nsew", padx=(28, 16), pady=(0, 24))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.view = VideoView(left)
        self.view.grid(row=0, column=0, sticky="nsew")

        tl = W.Card(left, bg=T.SURFACE, pad=(16, 12), height=104)
        tl.grid(row=1, column=0, sticky="ew", pady=(14, 0))
        head = tk.Frame(tl.body, bg=T.CARD)
        head.pack(fill="x")
        tk.Label(head, text="Tracking quality", bg=T.CARD, fg=T.TEXT2, font=W.F.small_sb).pack(side="left")
        self.tl_caption = tk.Label(head, text="", bg=T.CARD, fg=T.TEXT3, font=W.F.small)
        self.tl_caption.pack(side="right")
        self.timeline = Timeline(tl.body, height=60, on_seek=self._seek_click)
        self.timeline.pack(fill="both", expand=True, pady=(6, 0))

        d = W.Card(left, bg=T.SURFACE, pad=(12, 10), height=58)
        d.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        b = d.body
        W.Button(b, "", "prev", lambda: self.jump_incident(-1)).pack(side="left")
        W.Button(b, "", "back", lambda: self.step(-1)).pack(side="left", padx=(6, 0))
        self.btn_play = W.Button(b, "Play", "play", self.toggle_play, "primary", width=96)
        self.btn_play.pack(side="left", padx=6)
        W.Button(b, "", "forward", lambda: self.step(1)).pack(side="left")
        W.Button(b, "", "next", lambda: self.jump_incident(1)).pack(side="left", padx=(6, 0))
        self.lbl_pos = tk.Label(b, text="", bg=T.CARD, fg=T.TEXT2, font=W.F.body)
        self.lbl_pos.pack(side="left", padx=(16, 0))
        W.Segmented(b, SPEEDS, 1.0, self._set_speed, height=32, min_seg=40).pack(side="right")

        self.side = W.ScrollArea(f, bg=T.SURFACE)
        self.side.canvas.configure(width=372)
        self.side.grid(row=0, column=1, sticky="ns", padx=(0, 24), pady=(0, 24))
        body = self.side.body
        self.status = I.StatusCard(body)
        self.status.pack(fill="x", pady=(0, 12))

        pc = I.card(body, "Problems")
        pc.pack(fill="x", pady=(0, 12))
        self.problems = tk.Frame(pc.body, bg=T.CARD)
        self.problems.pack(fill="x")

        fc = I.card(body, "This frame")
        fc.pack(fill="x", pady=(0, 12))
        self.kv_frame = W.KeyValue(fc.body, "Frame")
        self.kv_time = W.KeyValue(fc.body, "Time")
        self.kv_segment = W.KeyValue(fc.body, "Segment")
        self.kv_video = W.KeyValue(fc.body, "Video image")
        self.kv_events = W.KeyValue(fc.body, "Events")
        for kv in (self.kv_frame, self.kv_time, self.kv_segment, self.kv_video, self.kv_events):
            kv.pack(fill="x", pady=(0, 4))

        self.metrics = I.MetricsCards(body)
        self.view_card = I.ViewCard(body, self.app)
        self.view_card.pack(fill="x", pady=(0, 12))

        sc = I.card(body, "Session")
        sc.pack(fill="x")
        self.kv_sid = W.KeyValue(sc.body, "Session")
        self.kv_source = W.KeyValue(sc.body, "Source")
        self.kv_size = W.KeyValue(sc.body, "Resolution")
        self.kv_status = W.KeyValue(sc.body, "Status")
        self.kv_calib = W.KeyValue(sc.body, "Calibration")
        for kv in (self.kv_sid, self.kv_source, self.kv_size, self.kv_status, self.kv_calib):
            kv.pack(fill="x", pady=(0, 4))
        self.warn_lbl = tk.Label(sc.body, text="", bg=T.CARD, fg=T.ORANGE, font=W.F.small, anchor="w",
                                 justify="left", wraplength=I.WRAP)
        self.warn_lbl.pack(fill="x", pady=(6, 0))
        return f

    # -- library ----------------------------------------------------------------
    def _set_header(self, mode: str):
        for w in self._header_right.winfo_children():
            w.pack_forget()
        if mode == "library":
            self.btn_back.pack_forget()
            self.title.configure(text="Replay")
            self.btn_other.pack(side="right")
        else:
            self.btn_back.pack(side="left", padx=(0, 8), before=self.title)
            self.btn_report.pack(side="right")
            self.state_badge.pack(side="right", padx=(0, 12))

    def show_library(self):
        self.close()
        self._set_header("library")
        self.library.tkraise()
        self.refresh_library()

    def refresh_library(self):
        body = self.lib_scroll.body
        for w in body.winfo_children():
            w.destroy()
        sessions, health, error = [], {}, None
        if self.db.is_file():
            try:
                store = SessionStore(self.db)
                sessions = store.list_sessions()
                for sid, state, n in store.conn.execute(
                        "SELECT session_id, state, COUNT(*) FROM frames GROUP BY session_id, state"):
                    health.setdefault(sid, {})[state] = n
                store.close()
            except Exception as exc:
                error = str(exc)
        if not self.winfo_ismapped() or self.data is None:
            n = len(sessions)
            self.subtitle.configure(text=f"{n} recorded session{'s' if n != 1 else ''}" if n else "")

        if not sessions:
            c = W.Card(body, bg=T.SURFACE, pad=(28, 40))
            c.pack(fill="x")
            tk.Label(c.body, text=T.ICON["library"], bg=T.CARD, fg=T.TEXT3, font=W.F.icon_xl).pack()
            tk.Label(c.body, text="No sessions yet", bg=T.CARD, fg=T.TEXT, font=W.F.heading).pack(pady=(14, 4))
            msg = error or ("Press Record on the Live page and a session lands here, with its video, every "
                            "measurement and an explanation of each failure.")
            tk.Label(c.body, text=msg, bg=T.CARD, fg=T.TEXT2, font=W.F.body, wraplength=460,
                     justify="center").pack()
            W.Button(c.body, "Go to Live", "live", lambda: self.app.show("live"), "primary").pack(pady=(18, 0))
            return

        c = W.Card(body, bg=T.SURFACE, pad=(10, 10))
        c.pack(fill="x")
        head = tk.Frame(c.body, bg=T.CARD)
        head.pack(fill="x", padx=8, pady=(4, 6))
        tk.Label(head, text="Sessions", bg=T.CARD, fg=T.TEXT, font=W.F.heading).pack(side="left")
        tk.Label(head, text=self.db.name, bg=T.CARD, fg=T.TEXT3, font=W.F.small).pack(side="right")
        for s in sessions:
            counts = health.get(s["id"], {})
            total = sum(counts.values()) or 1
            ok = counts.get("TRACKING", 0) / total
            warn = (counts.get("DEGRADED", 0) + counts.get("RECOVERING", 0)) / total
            lost = counts.get("LOST", 0) / total
            start = counts.get("INITIALIZING", 0) / total
            bar = [(start, T.GREY), (ok, T.GREEN), (warn, T.ORANGE), (lost, T.RED)]
            kind = "camera" if s["source_kind"] == "camera" else "video"
            name = f"Camera {s['source_name']}" if kind == "camera" else Path(s["source_name"]).name
            status = "" if s["status"] == "complete" else f" · {s['status']}"
            sub = f"{_when(s['created_utc'])} · {s['rows_stored']} frames · {ok * 100:.0f}% tracked{status}"
            colour = T.RED if lost > 0.05 else (T.ORANGE if warn + lost > 0.05 else T.GREEN)
            W.ListRow(c.body, name, sub, s["id"], icon=kind, colour=colour, height=66, bar=bar,
                      command=lambda sid=s["id"]: self.load(self.db, sid)).pack(fill="x", pady=1)

    def choose_database(self):
        path = filedialog.askopenfilename(title="Open session database", filetypes=[("SQLite", "*.db")])
        if path:
            self.db = Path(path)
            self.refresh_library()

    # -- session ------------------------------------------------------------------
    def load(self, db_path: Path, session_id: str):
        self.close()
        try:
            self.store = SessionStore(db_path)
            self.data = self.store.load(session_id)
        except Exception as exc:
            self.app.toast(f"Could not open the session: {exc}", "bad", 8000)
            self.close()
            return
        self.db = Path(db_path)
        d, m = self.data, self.data.meta
        warnings = list(d.warnings)
        if d.video_path is not None:
            try:
                self.video = SidecarVideo(d.video_path)
                stored = sum(1 for f in d.frames if f["video_frame_index"] is not None)
                if self.video.frame_count and self.video.frame_count < stored:
                    warnings.append(f"The video holds {self.video.frame_count} frames for {stored} rows, "
                                    "so the last frames show measurements only.")
            except OSError as exc:
                warnings.append(f"{exc}. Measurements are still available.")
                self.video = None
        else:
            warnings.append("No video was saved with this session. Measurements are still available.")
        self.calibrated = bool(m.get("calibration_json"))
        self.base = baseline_from(d.frames)
        self.incidents = incidents(d.frames)

        name = f"Camera {m['source_name']}" if m["source_kind"] == "camera" else Path(m["source_name"]).name
        self.title.configure(text=name)
        dur = d.frames[-1]["t"] if d.frames else 0
        self.subtitle.configure(text=f"{_when(m['created_utc'])} · {dur:.1f} s · {len(d.frames)} frames")
        self._set_header("session")
        self.session.tkraise()
        self.side.to_top()

        self.kv_sid.set(m["id"])
        self.kv_source.set(m["source_kind"])
        self.kv_size.set(f"{m['source_width']}×{m['source_height']} → {m['proc_width']}×{m['proc_height']}")
        self.kv_status.set(m["status"], T.GREEN if m["status"] == "complete" else T.ORANGE)
        self.kv_calib.set("loaded" if self.calibrated else "none", T.TEXT2 if self.calibrated else T.TEXT3)
        self.warn_lbl.configure(text="\n".join(warnings))
        if m["source_fps"]:
            self.metrics.src_fps.set(f"{m['source_fps']:.2f} fps")
        else:
            self.metrics.src_fps.set("not reported", T.TEXT3)

        self._fill_problems()
        self.timeline.set_data([f["state"] for f in d.frames], [f["inlier_ratio"] for f in d.frames])
        n_inc = len(self.incidents)
        self.tl_caption.configure(text=f"{n_inc} problem{'s' if n_inc != 1 else ''} · click to seek")
        self.metrics.series(self._series(d.frames))
        if d.frames:
            self.seek(0)
        else:
            self.view.empty("video", "Empty session", "This session has no stored frames.")

    @staticmethod
    def _series(frames, n: int = 240):
        step = max(1, len(frames) // n)
        sample = frames[::step]
        return {k: [f[k] for f in sample] for k in I.SERIES_KEYS}

    def _fill_problems(self):
        for w in self.problems.winfo_children():
            w.destroy()
        self.incident_rows = []
        frames = self.data.frames
        if not self.incidents:
            tk.Label(self.problems, text="None. Tracking held for the whole session.", bg=T.CARD, fg=T.TEXT2,
                     font=W.F.body, anchor="w").pack(fill="x")
            return
        for k, inc in enumerate(self.incidents):
            diag = explain_interval(frames[max(0, inc.start - 10):inc.start], frames[inc.start:inc.end + 1],
                                    self.base)
            lead = diag.primary
            sub = lead.title if lead else diag.detail
            colour = T.STATE_COLOUR.get(inc.worst, T.ORANGE)
            row = W.ListRow(self.problems, diag.headline, sub, f"{inc.t_start:.1f} s · {inc.duration:.1f} s",
                            marker=str(k + 1), colour=colour, command=lambda k=k: self.open_incident(k))
            row.pack(fill="x", pady=1)
            self.incident_rows.append(row)

    def close(self):
        self.pause()
        if self.video:
            self.video.release()
        if self.store:
            self.store.close()
        self.video = self.store = self.data = None
        self.incidents, self._highlight, self._current = [], None, None

    # -- navigation -----------------------------------------------------------------
    def _seek_click(self, pos):
        self.pause()
        self.seek(pos)

    def seek(self, pos: int, keep_highlight: bool = False):
        if not self.data or not self.data.frames:
            return
        self.pos = int(np.clip(pos, 0, len(self.data.frames) - 1))
        if not keep_highlight:
            self._select(None)
        self.show_current()

    def step(self, delta: int):
        self.pause()
        self.seek(self.pos + delta, keep_highlight=True)

    def _select(self, k):
        self._current = k
        self._highlight = None if k is None else (self.incidents[k].start, self.incidents[k].end)
        for i, row in enumerate(self.incident_rows):
            if row.selected != (i == k):
                row.set_selected(i == k)

    def open_incident(self, k: int):
        inc = self.incidents[k]
        self.pause()
        self._select(k)
        self.seek(max(0, inc.start - PREROLL), keep_highlight=True)

    def jump_incident(self, direction: int):
        if not self.incidents:
            return
        if direction > 0:
            k = next((i for i, inc in enumerate(self.incidents) if inc.start > self.pos), None)
        else:
            k = next((i for i in range(len(self.incidents) - 1, -1, -1)
                      if self.incidents[i].end < self.pos - PREROLL), None)
        if k is not None:
            self.open_incident(k)

    def _set_speed(self, v):
        self.speed = float(v)

    def toggle_play(self):
        if self.playing:
            self.pause()
        elif self.data and self.data.frames:
            if self.pos >= len(self.data.frames) - 1:
                self.pos = 0
            self.playing = True
            self.btn_play.set("Pause", "pause")
            self._schedule()

    def pause(self):
        self.playing = False
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        if hasattr(self, "btn_play"):
            self.btn_play.set("Play", "play")

    def _schedule(self):
        frames = self.data.frames
        if self.pos >= len(frames) - 1:
            self.pause()
            return
        dt = frames[self.pos + 1]["t"] - frames[self.pos]["t"]
        self._job = self.after(int(np.clip(dt / self.speed * 1000.0, 1, 1000)), self._advance)

    def _advance(self):
        self._job = None
        if not self.playing:
            return
        self.pos += 1
        self.show_current()
        self._schedule()

    def show_current(self):
        d = self.data
        f = d.frames[self.pos]
        diag = explain(f, self.base)
        img = None
        if self.video is not None and f["video_frame_index"] is not None:
            img = self.video.read(f["video_frame_index"])
        if img is None:
            self.view.empty("video", "No image for this frame",
                            "The video writer skipped it to keep up. Its measurements are on the right.")
        else:
            pts = self.store.load_points(d.meta["id"], f["frame_index"])
            if pts is not None:
                img = draw(img, self.app.flags, *pts)
            self.view.show(img, T.STATE_COLOUR.get(f["state"]), frame_pill(f), frame_note(f, diag))

        self.state_badge.set(T.STATE_LABEL.get(f["state"], f["state"]), T.STATE_COLOUR.get(f["state"], T.GREY))
        self.status.update(f["state"], diag, f"Segment {f['segment_id']}" if f["segment_id"] is not None else "")
        self.kv_frame.set(f"{f['frame_index']} of {d.frames[-1]['frame_index']}")
        src = f" · source {f['source_pos_ms'] / 1000:.2f} s" if f["source_pos_ms"] is not None else ""
        self.kv_time.set(f"{f['t']:.3f} s{src}")
        seg = "none" if f["segment_id"] is None else str(f["segment_id"])
        self.kv_segment.set(seg + (f" · {f['quality'].replace('_', ' ')} frame" if f["quality"] else ""))
        has_img = f["video_frame_index"] is not None
        self.kv_video.set(f"#{f['video_frame_index']}" if has_img else "not saved", T.TEXT2 if has_img else T.ORANGE)
        evs = [e for e in d.events if e["frame_index"] == f["frame_index"]]
        self.kv_events.set("\n".join(self._event_text(e) for e in evs) if evs else I.DASH)
        self.metrics.fill(f, self.calibrated)
        self.lbl_pos.configure(text=f"{f['t']:.2f} s  ·  frame {self.pos + 1} of {len(d.frames)}")
        self.timeline.set_cursor(self.pos, self._highlight)

    @staticmethod
    def _event_text(e) -> str:
        reason = e["detail"].get("reason", "").replace("_", " ")
        if e["kind"] in ("reference_set", "reference_reset"):
            verb = "new reference" if e["kind"] == "reference_set" else "reference dropped"
            return f"{verb}, segment {e['segment_id']} ({reason})"
        return f"{e['from_state'].lower()} → {e['to_state'].lower()} ({reason})"

    def redraw_frame(self):
        if self.data and self.data.frames:
            self.show_current()

    # -- report ------------------------------------------------------------------------
    def export_report(self):
        if not self.data or self._building:
            return
        self._building = True
        self.btn_report.set("Building…")
        self.btn_report.set_enabled(False)
        sid, db, result = self.data.meta["id"], self.db, {}

        def work():
            try:
                result["path"] = build_report(db, sid)
            except Exception as exc:  # surfaced to the user below
                result["error"] = str(exc)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def wait():
            if thread.is_alive():
                self.after(100, wait)
                return
            self._building = False
            self.btn_report.set("Export report")
            self.btn_report.set_enabled(True)
            if "error" in result:
                self.app.toast(f"Report failed: {result['error']}", "bad", 8000)
            else:
                path = result["path"]
                self.app.toast(f"Report saved as {path.name}. Opening it in your browser.", "ok", 5000)
                if not self.app.headless:
                    webbrowser.open(path.resolve().as_uri())

        wait()
