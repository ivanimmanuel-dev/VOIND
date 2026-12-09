"""Settings page: the effect, recording, and the Diagnostics view's processing options."""

from __future__ import annotations

import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

from ..calibration import Calibration, CalibrationError
from . import theme as T
from . import widgets as W
from .app import pretty as app_pretty

WIDTHS = [(320, "320"), (480, "480"), (640, "640"), (960, "960"), (1280, "1280")]
FEATURES = [(500, "500"), (1000, "1000"), (2000, "2000"), (3000, "3000")]
MODELS = [("fundamental", "Fundamental"), ("homography", "Homography")]


class SettingsPage(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=T.SURFACE)
        self.app = app
        s = app.settings

        head = tk.Frame(self, bg=T.SURFACE)
        head.pack(fill="x", padx=28, pady=(22, 16))
        tk.Label(head, text="Settings", bg=T.SURFACE, fg=T.TEXT, font=W.F.title).pack(anchor="w")
        tk.Label(head, text="Everything stays on this computer.", bg=T.SURFACE, fg=T.TEXT3,
                 font=W.F.body).pack(anchor="w")

        scroll = W.ScrollArea(self, bg=T.SURFACE)
        scroll.pack(fill="both", expand=True, padx=28, pady=(0, 24))
        col = tk.Frame(scroll.body, bg=T.SURFACE, width=760)
        col.pack(anchor="nw", fill="x")

        c = self._card(col, "Surface")
        options = [(name, app_pretty(name)) for name, _ in app.animations] + [("grid", "Alignment grid")]
        hint = ("Animations prepared from your own GIFs live in assets/local. Add one with "
                "python -m voind prepare-gif. The grid makes any slip between picture and surface easy to see."
                if app.animations else "No animation prepared yet. Add one with python -m voind prepare-gif; "
                "until then the alignment grid shows where the surface is.")
        self._row(c, "Effect", hint, W.Segmented(c, options, app.effect, app.set_effect))
        self._row(c, "Camera", "Which camera Open camera uses. Built-in cameras are usually 0.",
                  W.Segmented(c, [(i, str(i)) for i in range(4)], app.camera_index,
                              lambda v: setattr(app, "camera_index", v), min_seg=38))
        self._row(c, "Also keep the original", "Record saves the picture with the effect. Turn this on to keep the "
                  "untouched footage too, in a second file ending in -original.",
                  W.Toggle(c, app.save_original, lambda v: setattr(app, "save_original", v)))
        self._row(c, "Recordings", str(app.recordings_dir),
                  W.Button(c, "Show folder", "folder", lambda: self.open_folder(app.recordings_dir)), last=True)

        c = self._card(col, "Diagnostics view")
        tk.Label(c, text="These apply to the Diagnostics page, the next time a source opens there.", bg=T.CARD,
                 fg=T.TEXT3, font=W.F.small, anchor="w").pack(fill="x", pady=(0, 10))
        self._row(c, "Processing width", "Frames wider than this are scaled down before matching. "
                  "Smaller is faster; larger keeps finer detail.",
                  W.Segmented(c, WIDTHS, s.max_width, lambda v: setattr(s, "max_width", v)))
        self._row(c, "ORB features", "How many corners to look for in each frame.",
                  W.Segmented(c, FEATURES, s.tracker.orb_features,
                              lambda v: setattr(s.tracker, "orb_features", v)))
        self._row(c, "Consistency model", "Fundamental suits any scene with depth. Homography suits flat "
                  "scenes and pure rotation.",
                  W.Segmented(c, MODELS, s.tracker.geometry_model,
                              lambda v: setattr(s.tracker, "geometry_model", v)))
        self._row(c, "Play files in real time", "Off processes video files as fast as the machine allows.",
                  W.Toggle(c, s.realtime_files, lambda v: setattr(s, "realtime_files", v)), last=True)

        c = self._card(col, "Camera calibration")
        tk.Label(c, text="With the camera's lens measured, Diagnostics adds rotation and the direction of travel "
                         "to every frame. Load a calibration file to turn that on.",
                 bg=T.CARD, fg=T.TEXT2, font=W.F.body, wraplength=640, justify="left", anchor="w").pack(
            fill="x", pady=(0, 12))
        row = tk.Frame(c, bg=T.CARD)
        row.pack(fill="x")
        self.calib_lbl = tk.Label(row, text="", bg=T.CARD, font=W.F.body_sb, anchor="w")
        self.calib_lbl.pack(side="left")
        self.btn_clear = W.Button(row, "Clear", None, self.clear_calibration)
        self.btn_clear.pack(side="right")
        W.Button(row, "Load file", "open", self.load_calibration).pack(side="right", padx=(0, 8))
        self._show_calibration()

        c = self._card(col, "Storage")
        self._row(c, "Session database", str(app.db_path),
                  W.Button(c, "Show folder", "folder", lambda: self.open_folder(app.db_path.parent)), last=True)

    def _card(self, parent, title):
        card = W.Card(parent, bg=T.SURFACE, pad=(22, 18))
        card.pack(fill="x", pady=(0, 14))
        tk.Label(card.body, text=title, bg=T.CARD, fg=T.TEXT, font=W.F.heading, anchor="w").pack(
            fill="x", pady=(0, 10))
        return card.body

    def _row(self, parent, label, hint, control, last=False):
        row = tk.Frame(parent, bg=T.CARD)
        row.pack(fill="x", pady=(4, 12 if not last else 2))
        control.pack(in_=row, side="right", padx=(24, 0))
        text = tk.Frame(row, bg=T.CARD)
        text.pack(side="left", fill="x", expand=True)
        tk.Label(text, text=label, bg=T.CARD, fg=T.TEXT, font=W.F.body_sb, anchor="w").pack(fill="x")
        tk.Label(text, text=hint, bg=T.CARD, fg=T.TEXT3, font=W.F.small, anchor="w", justify="left",
                 wraplength=420).pack(fill="x")
        if not last:
            tk.Frame(parent, bg=T.LINE, height=1).pack(fill="x")
        tk.Misc.tkraise(control)

    def _show_calibration(self):
        cal = self.app.calibration
        if cal is None:
            self.calib_lbl.configure(text="No calibration loaded", fg=T.TEXT3)
            self.btn_clear.set_enabled(False)
        else:
            w, h = cal.image_size
            self.calib_lbl.configure(text=f"{Path(cal.source).name if cal.source else 'Calibration'}  ·  "
                                          f"{w}×{h}  ·  f ≈ {cal.focal_px:.0f} px", fg=T.GREEN)
            self.btn_clear.set_enabled(True)

    def load_calibration(self):
        path = filedialog.askopenfilename(title="Load calibration", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self.app.calibration = Calibration.load(path)
        except CalibrationError as exc:
            self.app.toast(str(exc), "bad", 8000)
            return
        self._show_calibration()
        self.app.toast("Calibration loaded. It applies when the next source opens.", "ok")

    def clear_calibration(self):
        self.app.calibration = None
        self._show_calibration()

    def open_folder(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(folder)  # noqa: S606 - opens the user's own folder in Explorer
