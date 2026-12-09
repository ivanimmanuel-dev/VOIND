"""Surface page: pin an animation to a flat surface the camera can see.

The flow is three steps: open a camera or video, select a surface by clicking
its four corners on a frozen frame, and watch the animation ride on it. The
page shows the picture, one status pill and a slim dock of controls. Numbers
stay behind the Diagnostics toggle.
"""

from __future__ import annotations

import queue
import time
import tkinter as tk
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from tkinter import filedialog

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..capture import VideoSource
from ..surface import (LOCKING, LOST, REACQUIRING, TRACKING, CornerSelection, check_corners, display_to_image,
                       fit_rect, order_corners, texture_check)
from ..surface_worker import SurfaceWorker, proc_gray
from . import theme as T
from . import widgets as W
from .video import RADIUS, VideoView, _note, _pill

STATUS = {LOCKING: ("Locking on", T.BLUE), TRACKING: ("Tracking", T.GREEN), LOST: ("Surface lost", T.RED),
          REACQUIRING: ("Reacquiring", T.ORANGE)}

TIPS = ("Pick something flat with plenty of print: a poster, a book cover, a magazine page. "
        "Plain walls, screens and shiny surfaces give the tracker nothing to hold on to.")


def _rgb(colour: str) -> tuple[int, int, int]:
    return T.hex_rgb(colour)


@lru_cache(maxsize=32)
def _banner(text: str) -> Image.Image:
    s = 2
    font = T.pil_font(15 * s, "semibold")
    w, h = int(font.getlength(text)) + 40 * s, 38 * s
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), h // 2, fill=(12, 12, 14, 205))
    d.text((w // 2, h // 2), text, font=font, fill=(245, 245, 247, 255), anchor="mm")
    return img.resize((w // s, h // s), Image.LANCZOS)


def _hud(rows: tuple[tuple[str, str], ...]) -> Image.Image:
    s = 2
    kf, vf = T.pil_font(12 * s), T.pil_font(12 * s, "semibold")
    lh = 19 * s
    kw = max(kf.getlength(k) for k, _ in rows)
    vw = max(vf.getlength(v) for _, v in rows)
    w, h = int(kw + vw + 46 * s), int(lh * len(rows) + 22 * s)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 12 * s, fill=(12, 12, 14, 210))
    y = 11 * s
    for k, v in rows:
        d.text((14 * s, y), k, font=kf, fill=(160, 160, 168, 255))
        d.text((w - 14 * s, y), v, font=vf, fill=(240, 240, 245, 255), anchor="ra")
        y += lh
    return img.resize((w // s, h // s), Image.LANCZOS)


@dataclass
class Layers:
    """What to draw over the picture. Coordinates are image pixels."""

    pill: tuple[str, str] | None = None
    banner: str | None = None
    note: tuple[str, str, str] | None = None
    outline: np.ndarray | None = None
    outline_colour: str = T.GREEN
    fill: float = 0.0
    points: list = field(default_factory=list)
    cursor: tuple[float, float] | None = None
    active: int | None = None
    dots: np.ndarray | None = None
    hud: tuple[tuple[str, str], ...] | None = None
    dim: bool = False


class Stage(VideoView):
    """The picture, with selection handles, outlines and the status drawn over it."""

    def __init__(self, parent, bg: str = T.SURFACE):
        super().__init__(parent, bg)
        self._base_key = None
        self._base = None

    @property
    def image_size(self) -> tuple[int, int] | None:
        if self._state and self._state[0] == "stage":
            h, w = self._state[1].shape[:2]
            return w, h
        return None

    def view_size(self) -> tuple[int, int]:
        return self.winfo_width(), self.winfo_height()

    def to_image(self, x: float, y: float, clamp: bool = False):
        size = self.image_size
        return None if size is None else display_to_image(x, y, size, self.view_size(), clamp)

    def px_per_image_px(self) -> float:
        size = self.image_size
        return 1.0 if size is None else fit_rect(size, self.view_size())[3] / size[0]

    def stage(self, bgr: np.ndarray, layers: Layers):
        self._state = ("stage", bgr, layers)
        self._redraw()

    def _redraw(self):
        if not self._state or self._state[0] != "stage":
            return super()._redraw()
        cw, ch = self.view_size()
        if cw < 20 or ch < 20:
            return
        self.delete("all")
        _, bgr, L = self._state
        ih, iw = bgr.shape[:2]
        _, ox, oy, dw, dh = fit_rect((iw, ih), (cw, ch))
        key = (id(bgr), dw, dh, L.dim)
        if key != self._base_key:
            interp = cv2.INTER_AREA if dw < iw else cv2.INTER_LINEAR
            base = cv2.cvtColor(cv2.resize(bgr, (dw, dh), interpolation=interp), cv2.COLOR_BGR2RGB)
            if L.dim:
                base = (base.astype(np.float32) * 0.6).astype(np.uint8)
            self._base, self._base_key = base, key
        rgb = self._base.copy()
        k = np.array([dw / iw, dh / ih])

        def fixed(pts):
            return np.round(np.asarray(pts, np.float64).reshape(-1, 2) * k * 16).astype(np.int32)

        if L.dots is not None and len(L.dots):
            for x, y in (np.asarray(L.dots).reshape(-1, 2)[:500] * k).astype(int):
                cv2.circle(rgb, (int(x), int(y)), 2, _rgb(T.CYAN), -1, cv2.LINE_AA)
        if L.outline is not None:
            q = fixed(L.outline)
            if L.fill > 0:
                tint = rgb.copy()
                cv2.fillPoly(tint, [q], _rgb(L.outline_colour), cv2.LINE_AA, shift=4)
                cv2.addWeighted(tint, L.fill, rgb, 1 - L.fill, 0, rgb)
            cv2.polylines(rgb, [q], True, _rgb(L.outline_colour), 2, cv2.LINE_AA, shift=4)
        if L.points:
            chain = list(L.points) + ([L.cursor] if (L.cursor is not None and len(L.points) < 4) else [])
            if len(chain) >= 2 and len(L.points) < 4:
                cv2.polylines(rgb, [fixed(chain)], False, _rgb(T.BLUE), 2, cv2.LINE_AA, shift=4)
            for i, (x, y) in enumerate(np.asarray(L.points, float) * k):
                r = 10 if i == L.active else 8
                c = (int(round(x)), int(round(y)))
                cv2.circle(rgb, c, r + 2, (12, 12, 14), -1, cv2.LINE_AA)
                cv2.circle(rgb, c, r, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(rgb, c, r - 4, _rgb(T.BLUE), -1, cv2.LINE_AA)

        frame = Image.fromarray(rgb).convert("RGBA")
        if L.pill:
            frame.alpha_composite(_pill(*L.pill), (14, 14))
        if L.banner:
            b = _banner(L.banner)
            frame.alpha_composite(b, (max(0, (dw - b.width) // 2), 14))
        if L.hud:
            hud = _hud(L.hud)
            frame.alpha_composite(hud, (max(0, dw - hud.width - 14), max(0, dh - hud.height - 14)))
        if L.note:
            n = _note(*L.note, max_w=min(460, dw - 28 - (230 if L.hud else 0)))
            frame.alpha_composite(n, (14, max(0, dh - n.height - 14)))
        out = Image.new("RGBA", (dw, dh), (*T.hex_rgb(self.parent_bg), 255))
        out.paste(frame, (0, 0), T.rounded_pil(dw, dh, RADIUS, "#ffffff", None))
        self._photo = T.Photo(out)
        self.create_image(ox, oy, anchor="nw", image=self._photo)


class SurfacePage(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=T.SURFACE)
        self.app = app
        self.worker: SurfaceWorker | None = None
        self._pending = None
        self.kind = None
        self.out_size = self.proc_size = None
        self.last = None
        self.mode = "idle"            # idle | live | select
        self.sel = CornerSelection()
        self.drag = None
        self.cursor = None
        self.hover = None
        self.frozen = None
        self.sel_quad = None          # validated quad in processing pixels, or None
        self.sel_problem = ""
        self.has_target = False
        self.ever_selected = False
        self.cam_ok = True
        self.ended = False
        self.playing = True
        self.strength = 1.0
        self.show_diag = False
        self.recording = False
        self.rec_started = None
        self._lost_since = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_header().grid(row=0, column=0, sticky="ew", padx=28, pady=(22, 16))
        self.stage = Stage(self)
        self.stage.grid(row=1, column=0, sticky="nsew", padx=28)
        self.stage.empty("surface", "Pin an animation to the world",
                         "Open a camera or a video, pick a flat patterned surface, and the animation rides on it. "
                         "The camera only turns on when you ask.")
        self.stage.bind("<ButtonPress-1>", self._press)
        self.stage.bind("<B1-Motion>", self._drag)
        self.stage.bind("<ButtonRelease-1>", self._release)
        self.stage.bind("<Motion>", self._motion)
        self.stage.bind("<Leave>", self._leave)

        self.dock = W.Card(self, bg=T.SURFACE, pad=(12, 10), height=58)
        self.dock.grid(row=2, column=0, sticky="ew", padx=28, pady=(14, 24))
        self._build_main_bar(self.dock.body)
        self._build_select_bar(self.dock.body)
        self.main_bar.pack(fill="both", expand=True)
        self._sync()

    # -- layout ---------------------------------------------------------------
    def _build_header(self):
        h = tk.Frame(self, bg=T.SURFACE)
        left = tk.Frame(h, bg=T.SURFACE)
        left.pack(side="left")
        tk.Label(left, text="Surface", bg=T.SURFACE, fg=T.TEXT, font=W.F.title).pack(anchor="w")
        self.subtitle = tk.Label(left, text="No source open", bg=T.SURFACE, fg=T.TEXT3, font=W.F.body)
        self.subtitle.pack(anchor="w")
        right = tk.Frame(h, bg=T.SURFACE)
        right.pack(side="right", anchor="e")
        self.rec_badge = W.Badge(right, "", T.RED, bg=T.SURFACE)
        return h

    def _sep(self, parent):
        tk.Frame(parent, bg=T.LINE, width=1, height=26).pack(side="left", padx=12)

    def _build_main_bar(self, parent):
        b = self.main_bar = tk.Frame(parent, bg=T.CARD)
        self.btn_cam = W.Button(b, "Open camera", "camera", self.open_camera, "primary")
        self.btn_cam.pack(side="left", padx=(2, 8))
        self.btn_file = W.Button(b, "Open video", "folder", self.open_file)
        self.btn_file.pack(side="left", padx=(0, 6))
        self.btn_stop = W.Button(b, "", "stop", self.stop, tip="Close source")
        self.btn_stop.pack(side="left")
        self._sep(b)
        self.btn_select = W.Button(b, "Select surface", "select", self.begin_select)
        self.btn_select.pack(side="left", padx=(0, 8))
        self.btn_play = W.Button(b, "", "pause", self.toggle_effect, tip="Pause the animation")
        self.btn_play.pack(side="left")
        self._sep(b)
        tk.Label(b, text="Intensity", bg=T.CARD, fg=T.TEXT3, font=W.F.small).pack(side="left", padx=(0, 4))
        self.slider = W.Slider(b, self.strength, self._set_strength, width=150)
        self.slider.pack(side="left")
        self.btn_diag = W.Button(b, "", "diagnostics", self.toggle_diag, "ghost", tip="Diagnostics")
        self.btn_diag.pack(side="right", padx=(8, 2))
        self.btn_rec = W.Button(b, "Record", "record", self.toggle_record, "danger")
        self.btn_rec.pack(side="right")

    def _build_select_bar(self, parent):
        b = self.select_bar = tk.Frame(parent, bg=T.CARD)
        tk.Label(b, text=T.ICON["select"], bg=T.CARD, fg=T.BLUE, font=W.F.icon_lg).pack(side="left", padx=(8, 10))
        self.sel_text = tk.Label(b, text="", bg=T.CARD, fg=T.TEXT, font=W.F.body_sb, anchor="w")
        self.sel_text.pack(side="left", fill="x", expand=True)
        self.btn_confirm = W.Button(b, "Use this surface", "check", self.confirm_select, "primary")
        self.btn_confirm.pack(side="right", padx=(8, 2))
        W.Button(b, "Cancel", None, self.cancel_select).pack(side="right", padx=(8, 0))
        self.btn_undo = W.Button(b, "Undo", "undo", self.undo_corner)
        self.btn_undo.pack(side="right")

    # -- sources ------------------------------------------------------------------
    def open_camera(self):
        idx = self.app.camera_index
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
        self._reset_session()
        self.kind = kind
        self.stage.empty("camera" if kind == "camera" else "video", message, "Checking that frames arrive…")
        self.worker = SurfaceWorker(opener, self.app.sprite_loader(), self.app.recordings_dir,
                                    self.app.settings.realtime_files)
        self.worker.command("playing", self.playing)
        self.worker.command("strength", self.strength)
        self.worker.command("grid", self.app.effect == "grid")
        self.worker.start()
        self._sync()

    def _reset_session(self):
        if self.mode == "select":
            self._show_bar(self.main_bar)
        self.mode = "idle"
        self.last = self.frozen = None
        self.sel.clear()
        self.has_target = False
        self.cam_ok, self.ended = True, False
        self._lost_since = None
        self.subtitle.configure(text="Opening…")

    def stop(self):
        if self.worker is not None:
            self._pending = None
            self.worker.stop()

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    # -- effect controls --------------------------------------------------------------
    def toggle_effect(self):
        self.playing = not self.playing
        if self.worker:
            self.worker.command("playing", self.playing)
        self._sync()

    def _set_strength(self, v):
        self.strength = v
        if self.worker:
            self.worker.command("strength", v)

    def toggle_diag(self):
        self.show_diag = not self.show_diag
        self._sync()
        self._render()

    def toggle_record(self):
        if not self.running:
            return
        self.worker.command("record_stop" if self.recording else "record_start", self.app.save_original)
        self.btn_rec.set_enabled(False)

    def apply_effect(self):
        """Called by Settings when the chosen animation changes."""
        if self.running:
            if self.app.effect != "grid":
                self.worker.command("sprite", self.app.sprite_loader())
            self.worker.command("grid", self.app.effect == "grid")

    # -- selection --------------------------------------------------------------------
    def begin_select(self):
        if not self.running or self.last is None:
            return
        self.frozen = self.last.raw
        self.sel.clear()
        self.sel_quad, self.sel_problem = None, ""
        self.mode = "select"
        if self.kind == "file":
            self.worker.command("pause")
        self._show_bar(self.select_bar)
        self._sync()
        self._render()

    def cancel_select(self):
        if self.mode != "select":
            return
        self.mode = "live"
        self.frozen = None
        if self.kind == "file" and self.running:
            self.worker.command("resume")
        self._show_bar(self.main_bar)
        self._sync()
        self._render()

    def undo_corner(self):
        if self.mode == "select":
            self.sel.undo()
            self._evaluate()

    def confirm_select(self):
        if self.mode != "select" or self.sel_quad is None or self.sel_problem or not self.running:
            return
        gray = proc_gray(self.frozen, self.proc_size)
        self.worker.command("target", gray, self.sel_quad)
        self.has_target, self.ever_selected = True, True
        self._lost_since = None
        self.cancel_select()

    def _scale(self) -> float:
        return self.out_size[0] / self.proc_size[0]

    def _evaluate(self):
        self.sel_quad, self.sel_problem = None, ""
        if self.sel.complete:
            pts = np.array(self.sel.points, np.float32) / self._scale()
            check = check_corners(pts, self.proc_size)
            if not check.ok:
                self.sel_problem = check.reason[:1].upper() + check.reason[1:] + "."
            else:
                self.sel_quad = check.quad
                self.sel_problem = texture_check(proc_gray(self.frozen, self.proc_size), check.quad)
        self._sync()
        self._render()

    def _press(self, e):
        if self.mode != "select":
            return
        pt = self.stage.to_image(e.x, e.y)
        if pt is None:
            return
        radius = 16 / self.stage.px_per_image_px()
        hit = self.sel.handle_at(*pt, radius)
        if hit is not None:
            self.drag = hit
        elif not self.sel.complete:
            self.sel.add(*pt)
            self._evaluate()

    def _drag(self, e):
        if self.mode == "select" and self.drag is not None:
            pt = self.stage.to_image(e.x, e.y, clamp=True)
            self.sel.move(self.drag, *pt)
            self.sel_quad, self.sel_problem = None, ""
            self._render()

    def _release(self, _e):
        if self.drag is not None:
            self.drag = None
            self._evaluate()

    def _motion(self, e):
        if self.mode != "select":
            return
        self.cursor = self.stage.to_image(e.x, e.y)
        hover = None if self.cursor is None else self.sel.handle_at(*self.cursor, 16 / self.stage.px_per_image_px())
        self.stage.configure(cursor="fleur" if hover is not None else "crosshair")
        if hover != self.hover or len(self.sel.points) < 4:
            self.hover = hover
            self._render()

    def _leave(self, _e):
        self.cursor = None
        if self.mode == "select":
            self._render()

    # -- keys ------------------------------------------------------------------------------
    def key(self, keysym: str) -> bool:
        if self.mode == "select":
            if keysym == "Escape":
                self.cancel_select()
            elif keysym in ("BackSpace", "z", "Z"):
                self.undo_corner()
            elif keysym == "Return":
                self.confirm_select()
            else:
                return False
            return True
        if keysym in ("s", "S"):
            self.begin_select()
        elif keysym == "space":
            self.toggle_effect()
        elif keysym in ("d", "D"):
            self.toggle_diag()
        else:
            return False
        return True

    # -- state ------------------------------------------------------------------------------
    def _show_bar(self, bar):
        for b in (self.main_bar, self.select_bar):
            b.pack_forget()
        bar.pack(fill="both", expand=True)

    def _sync(self):
        running = self.running
        self.btn_stop.set_enabled(running)
        self.btn_select.set_enabled(running and self.last is not None)
        self.btn_select.set("Reselect" if self.has_target else "Select surface")
        self.btn_play.set(icon="pause" if self.playing else "play")
        self.btn_rec.set_enabled(running)
        if self.recording:
            self.btn_rec.set("Stop recording", "stop", "solid_danger")
        else:
            self.btn_rec.set("Record", "record", "danger")
            self.rec_badge.pack_forget()
        self.btn_diag.set(variant="accent" if self.show_diag else "ghost")
        n = len(self.sel.points)
        if n < 4:
            text, colour = (f"Click corner {n + 1} of 4 on the surface's edge" if n else
                            "Click the four corners of a flat, patterned surface"), T.TEXT
        elif self.sel_problem:
            text, colour = self.sel_problem, T.ORANGE
        elif self.sel_quad is None:
            text, colour = "Drop the corner to check it", T.TEXT2
        else:
            text, colour = "Looks trackable. Drag a corner to fine-tune, or use it.", T.GREEN
        self.sel_text.configure(text=text, fg=colour, wraplength=max(200, self.dock.winfo_width() - 420))
        self.btn_undo.set_enabled(n > 0)
        self.btn_confirm.set_enabled(self.sel_quad is not None and not self.sel_problem)

    # -- polling -----------------------------------------------------------------------------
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
            first = self.last is None
            self.last = latest
            if self.mode == "idle":
                self.mode = "live"
            if first:
                self._sync()
            if self.mode != "select":
                self._render()
        if self.recording and self.rec_started:
            secs = int(time.monotonic() - self.rec_started)
            self.rec_badge.set(f"REC  {secs // 60:02d}:{secs % 60:02d}", T.RED)

    def _on_message(self, msg):
        kind = msg[0]
        if kind == "opened":
            info, out_size, proc_size, sprite = msg[1:]
            self.out_size, self.proc_size = out_size, proc_size
            name = f"Camera {info.name}" if info.kind == "camera" else Path(info.name).name
            effect = "Alignment grid" if (self.app.effect == "grid" or sprite is None) else self.app.effect_label()
            self.subtitle.configure(text=f"{name}  ·  {info.width}×{info.height}  ·  {effect}")
            if sprite is None and self.app.effect != "grid":
                self.app.toast("No animation prepared yet, so the alignment grid stands in. "
                               "Run python -m voind prepare-gif to add yours.", "info", 7000)
        elif kind == "target_error":
            self.has_target = False
            self.app.toast(msg[1], "warn", 9000)
            self._sync()
        elif kind == "camera":
            self.cam_ok = bool(msg[1])
            self._render()
        elif kind == "recording":
            self.recording, self.rec_started = True, time.monotonic()
            self.rec_badge.pack(side="right")
            self.app.toast("Recording the picture with the effect.", "info")
            self._sync()
        elif kind == "recorded":
            self.recording, self.rec_started = False, None
            stats = msg[1]
            main = stats.get("composited")
            errors = [s.error for s in stats.values() if s.error]
            if errors:
                self.app.toast(errors[0], "bad", 9000)
            elif main and main.path:
                extra = " and the original" if "original" in stats else ""
                self.app.toast(f"Saved {main.path.name}{extra} ({main.seconds:.1f} s) in {main.path.parent.name}.",
                               "ok", 6000)
            self._sync()
        elif kind == "error":
            self.app.toast(msg[1], "bad", 9000)
        elif kind == "ended":
            self.ended = True
            self.app.toast("Reached the end of the video.", "info")
        elif kind == "stopped":
            self.worker = None
            self.recording = False
            if self.mode == "select":
                self.mode = "live"
                self._show_bar(self.main_bar)
            if self._pending:
                pending, self._pending = self._pending, None
                self._sync()
                self._start(*pending)
                return
            if self.ended and self.last is not None:
                self._render()
            else:
                self.last = None
                self.mode = "idle"
                self.has_target = False
                self.stage.empty("camera", "Source closed",
                                 "The camera has been released. Open a camera or a video to start again.")
                self.subtitle.configure(text="No source open")
            self._sync()

    # -- drawing -----------------------------------------------------------------------------
    def _render(self):
        if self.mode == "select" and self.frozen is not None:
            return self._render_select()
        f = self.last
        if f is None:
            return
        res = f.result
        L = Layers()
        if not self.cam_ok:
            L.pill = ("Camera not responding", T.RED)
            L.note = ("No new frames", "The camera stopped sending pictures. If another app is using it, close "
                      "that app; the stream picks up again on its own.", T.RED)
        elif self.ended and not self.running:
            L.pill = ("End of video", T.GREY)
        elif res is None:
            L.pill = ("Select a surface", T.GREY)
            if not self.ever_selected:
                L.note = ("Pick a surface", "Press Select surface (or S), then click its four corners. " + TIPS,
                          T.BLUE)
        else:
            L.pill = STATUS.get(res.state, ("Select a surface", T.GREY))
            if res.state in (LOST, REACQUIRING):
                self._lost_since = self._lost_since or time.monotonic()
                if time.monotonic() - self._lost_since > 1.2:
                    L.note = ("Surface lost", "Point the camera back at the surface you picked. The animation "
                              "returns as soon as it is found again.", T.RED)
            else:
                self._lost_since = None
        if self.show_diag:
            self._diag_layers(f, L)
        self.stage.stage(f.out, L)

    def _diag_layers(self, f, L: Layers):
        res = f.result
        rows = [("Processing", f"{f.proc_fps:.1f} fps" if f.proc_fps else "–"),
                ("Tracking", f"{f.track_ms:.1f} ms"), ("Drawing", f"{f.render_ms:.1f} ms")]
        if res is not None:
            scale = self._scale()
            if f.quad_out is not None:
                L.outline, L.outline_colour = f.quad_out, (T.GREEN if res.visible else T.ORANGE)
            if res.inliers is not None:
                L.dots = res.inliers * scale
            how = {"match": "matched to reference", "flow": "optical-flow bridge"}.get(res.method, "–")
            rows += [("State", res.label), ("Features in view", f"{res.n_features}"),
                     ("Matches", f"{res.n_matches}"), ("Agreeing", f"{res.n_inliers} · {res.cells}/16 cells"),
                     ("Placement", how), ("Overlay", f"{f.fade * 100:.0f}%")]
            if res.confirm and res.state != TRACKING:
                rows.append(("Confirming", f"{res.confirm} frames"))
            if res.reason:
                rows.append(("Last rejection", res.reason[:34]))
        if f.recording is not None:
            rows.append(("Recorded", f"{f.recording.submitted} frames, {f.recording.dropped} dropped"))
        L.hud = tuple(rows)

    def _render_select(self):
        L = Layers(dim=False)
        pts = list(self.sel.points)
        L.points, L.cursor, L.active = pts, self.cursor, (self.drag if self.drag is not None else self.hover)
        L.banner = "Click the four corners of a flat, patterned surface" if len(pts) < 4 else None
        if len(pts) == 4:
            ok = self.sel_quad is not None and not self.sel_problem
            colour = T.GREEN if ok else (T.ORANGE if self.sel_problem else T.BLUE)
            ordered = order_corners(pts)   # clicks can come in any order; draw the outline they describe
            L.outline = ordered if ordered is not None else np.array(pts)
            L.outline_colour, L.fill = colour, 0.16
            if self.sel_problem:
                L.note = ("Hard to track", self.sel_problem, T.ORANGE)
        elif not pts:
            L.note = ("Tip", TIPS, T.BLUE)
        L.pill = ("Selecting · picture frozen", T.BLUE)
        self.stage.stage(self.frozen, L)
