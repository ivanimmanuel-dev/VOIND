"""Inspector cards shared by the Live and Replay pages."""

from __future__ import annotations

import tkinter as tk
from collections import deque

import numpy as np

from ..diagnosis import Diagnosis
from ..motion import describe_direction
from . import theme as T
from . import widgets as W

DASH = "—"
WRAP = 300
EVIDENCE = {"measurable": ("Moving", T.GREEN), "insufficient": ("Static", T.ORANGE),
            "unavailable": ("No data", T.GREY)}
SERIES_KEYS = ("n_features", "n_filtered", "n_inliers", "inlier_ratio", "median_disp_px",
               "brightness", "contrast", "sharpness", "proc_ms")


def fmt(v, spec="{:.0f}") -> str:
    return DASH if v is None else spec.format(v)


def card(parent, title: str | None = None) -> W.Card:
    c = W.Card(parent, bg=T.SURFACE, pad=(18, 16))
    if title:
        tk.Label(c.body, text=title, bg=T.CARD, fg=T.TEXT, font=W.F.heading, anchor="w").pack(
            fill="x", pady=(0, 10))
    return c


def tile_grid(parent, labels, spark=True):
    grid = tk.Frame(parent, bg=T.CARD)
    grid.columnconfigure(0, weight=1, uniform="t")
    grid.columnconfigure(1, weight=1, uniform="t")
    tiles = {}
    for i, (key, label) in enumerate(labels):
        t = W.Tile(grid, label, spark=spark)
        t.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, 5) if i % 2 == 0 else (5, 0),
               pady=(0, 10))
        tiles[key] = t
    return grid, tiles


class StatusCard(W.Card):
    def __init__(self, parent):
        super().__init__(parent, bg=T.SURFACE, pad=(20, 18))
        b = self.body
        top = tk.Frame(b, bg=T.CARD)
        top.pack(fill="x")
        self.state = tk.Label(top, text="Idle", bg=T.CARD, fg=T.TEXT3, font=W.F.hero, anchor="w")
        self.state.pack(side="left")
        self.meta = tk.Label(top, text="", bg=T.CARD, fg=T.TEXT3, font=W.F.small, anchor="e", justify="right")
        self.meta.pack(side="right", anchor="s", pady=(0, 6))
        self.headline = tk.Label(b, text="Nothing to analyse yet", bg=T.CARD, fg=T.TEXT, font=W.F.body_sb,
                                 anchor="w", justify="left", wraplength=WRAP)
        self.headline.pack(fill="x", pady=(8, 2))
        self.detail = tk.Label(b, text="Open a camera or a video to start.", bg=T.CARD, fg=T.TEXT2,
                               font=W.F.body, anchor="w", justify="left", wraplength=WRAP)
        self.detail.pack(fill="x")
        self.evidence = tk.Label(b, text="", bg=T.CARD, fg=T.TEXT3, font=W.F.small, anchor="w",
                                 justify="left", wraplength=WRAP)
        self.evidence.pack(fill="x", pady=(6, 0))

    def update(self, state: str | None, diag: Diagnosis | None, meta: str = ""):
        if state is None:
            self.state.configure(text="Idle", fg=T.TEXT3)
        else:
            self.state.configure(text=T.STATE_LABEL.get(state, state.title()), fg=T.STATE_COLOUR.get(state, T.GREY))
        self.meta.configure(text=meta)
        if diag is not None:
            self.headline.configure(text=diag.headline)
            self.detail.configure(text=diag.detail)
            ev = " · ".join(f.evidence for f in diag.findings[:2])
            self.evidence.configure(text=ev)

    def idle(self, headline: str, detail: str):
        self.state.configure(text="Idle", fg=T.TEXT3)
        self.meta.configure(text="")
        self.headline.configure(text=headline)
        self.detail.configure(text=detail)
        self.evidence.configure(text="")


class MetricsCards:
    """Matching, Motion and Image cards, filled from one recorded or live row."""

    def __init__(self, parent, timing: bool = True):
        m = card(parent, "Matching")
        m.pack(fill="x", pady=(0, 12))
        g, self.match = tile_grid(m.body, [("features", "Features"), ("matches", "Matches"),
                                           ("inliers", "Geometric inliers"), ("ratio", "Inlier ratio")])
        g.pack(fill="x")
        self.candidates = W.KeyValue(m.body, "Candidate matches")
        self.candidates.pack(fill="x", pady=(0, 4))
        self.geometry = W.KeyValue(m.body, "Consistency check")
        self.geometry.pack(fill="x")

        mo = card(parent, "Motion")
        mo.pack(fill="x", pady=(0, 12))
        g, self.motion = tile_grid(mo.body, [("disp", "Displacement"), ("evidence", "Motion")])
        g.pack(fill="x")
        self.motion["evidence"].spark = False
        self.rotation = W.KeyValue(mo.body, "Rotation")
        self.rotation.pack(fill="x", pady=(0, 4))
        self.direction = W.KeyValue(mo.body, "Translation direction")
        self.direction.pack(fill="x")

        im = card(parent, "Image")
        im.pack(fill="x", pady=(0, 12))
        labels = [("brightness", "Brightness"), ("contrast", "Contrast"), ("sharpness", "Sharpness")]
        if timing:
            labels.append(("proc", "Pipeline"))
        g, self.image = tile_grid(im.body, labels)
        g.pack(fill="x")
        self.fps = W.KeyValue(im.body, "Processing rate") if timing else None
        if self.fps:
            self.fps.pack(fill="x", pady=(0, 4))
        self.src_fps = W.KeyValue(im.body, "Source rate") if timing else None
        if self.src_fps:
            self.src_fps.pack(fill="x")

    def fill(self, r: dict, calibrated: bool):
        self.match["features"].set(fmt(r["n_features"]))
        self.match["matches"].set(fmt(r["n_filtered"]))
        self.match["inliers"].set(fmt(r["n_inliers"]))
        ratio = r["inlier_ratio"]
        self.match["ratio"].set(DASH if ratio is None else f"{ratio * 100:.0f}", unit="" if ratio is None else "%")
        self.candidates.set(fmt(r["n_candidates"]))
        if r["geom_ok"] is None:
            self.geometry.set(f"{r['geom_model'].title()} · not run", T.TEXT3)
        elif r["geom_ok"]:
            self.geometry.set(f"{r['geom_model'].title()} · consistent")
        else:
            self.geometry.set(f"{r['geom_model'].title()} · {r['geom_reason']}", T.ORANGE)

        disp, gap = r["median_disp_px"], r.get("ref_gap")
        self.motion["disp"].set(fmt(disp, "{:.2f}"), unit="" if disp is None else
                                ("px" if not gap or gap <= 1 else f"px / {gap} fr"))
        text, colour = EVIDENCE.get(r["motion_evidence"], (r["motion_evidence"], T.GREY))
        self.motion["evidence"].set(text, colour)

        if not calibrated:
            self.rotation.set("needs calibration", T.TEXT3)
            self.direction.set("needs calibration", T.TEXT3)
        elif r["rotation_deg"] is None:
            self.rotation.set(r["pose_note"] or "unavailable", T.TEXT3)
            self.direction.set(r["pose_note"] or "unavailable", T.TEXT3)
        else:
            self.rotation.set(f"{r['rotation_deg']:.2f}° · {r['pose_model']}", T.TEXT)
            if r["tdir_x"] is None:
                self.direction.set(r["pose_note"] or "unobservable", T.ORANGE)
            else:
                v = np.array([r["tdir_x"], r["tdir_y"], r["tdir_z"]])
                self.direction.set(f"{describe_direction(v)} ({v[0]:+.2f}, {v[1]:+.2f}, {v[2]:+.2f}), "
                                   "scale unknown", T.TEXT)

        self.image["brightness"].set(fmt(r["brightness"]), unit="" if r["brightness"] is None else "/ 255")
        self.image["contrast"].set(fmt(r["contrast"]))
        self.image["sharpness"].set(fmt(r["sharpness"]))
        if "proc" in self.image:
            self.image["proc"].set(fmt(r["proc_ms"], "{:.1f}"), unit="ms")
            self.fps.set(fmt(r["proc_fps"], "{:.1f} fps"))

    def series(self, hist: dict):
        self.match["features"].series(hist["n_features"])
        self.match["matches"].series(hist["n_filtered"])
        self.match["inliers"].series(hist["n_inliers"])
        self.match["ratio"].series(hist["inlier_ratio"])
        self.motion["disp"].series(hist["median_disp_px"])
        self.image["brightness"].series(hist["brightness"], T.GREY)
        self.image["contrast"].series(hist["contrast"], T.GREY)
        self.image["sharpness"].series(hist["sharpness"], T.GREY)
        if "proc" in self.image:
            self.image["proc"].series(hist["proc_ms"], T.GREY)

    def clear(self):
        for group in (self.match, self.motion, self.image):
            for t in group.values():
                t.set(DASH)
                t.series([])


def new_history(n: int = 120) -> dict:
    return {k: deque(maxlen=n) for k in SERIES_KEYS}


class ViewCard(W.Card):
    """Overlay toggles, doubling as the colour legend."""

    ROWS = [("enabled", "Show overlays", None),
            ("features", "Detected features", T.GREY),
            ("accepted", "Accepted matches", T.CYAN),
            ("rejected", "Rejected matches", T.PURPLE)]

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.SURFACE)
        self.app = app
        tk.Label(self.body, text="View", bg=T.CARD, fg=T.TEXT, font=W.F.heading, anchor="w").pack(
            fill="x", pady=(0, 6))
        self.toggles = {}
        for key, label, colour in self.ROWS:
            row = tk.Frame(self.body, bg=T.CARD)
            row.pack(fill="x", pady=3)
            if colour:
                dot = tk.Canvas(row, width=14, height=14, bg=T.CARD, highlightthickness=0)
                dot._img = T.circle_photo(10, colour)
                dot.create_image(2, 2, anchor="nw", image=dot._img)
                dot.pack(side="left", padx=(0, 8))
            tk.Label(row, text=label, bg=T.CARD, fg=T.TEXT2 if colour else T.TEXT,
                     font=W.F.body, anchor="w").pack(side="left")
            t = W.Toggle(row, getattr(app.flags, key), command=lambda v, k=key: app.set_flag(k, v))
            t.pack(side="right")
            self.toggles[key] = t
        tk.Label(self.body, text="Lines run from where a point was in the reference frame to where it is now.  "
                                 "Press O to toggle.", bg=T.CARD, fg=T.TEXT3, font=W.F.small, anchor="w",
                 justify="left", wraplength=WRAP).pack(fill="x", pady=(8, 0))

    def sync(self, flags):
        for key, t in self.toggles.items():
            t.set(getattr(flags, key))
            if key != "enabled":
                t.set_enabled(flags.enabled)
