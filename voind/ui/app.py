"""Application shell: navigation rail, pages, keyboard shortcuts and shutdown.

Everything here runs on the Tk main thread. Frames are processed on worker
threads (``SurfaceWorker`` for the Surface page, ``StreamWorker`` for
Diagnostics); the shell polls their queues with ``after`` and only ever draws
the newest frame. Only one of them holds a camera or video at a time.
"""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw, ImageTk

from .. import __version__
from ..config import ProcessingSettings
from ..overlay import OverlayFlags
from . import theme as T
from . import widgets as W

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "sessions" / "voind.db"
ASSETS = PROJECT_ROOT / "assets" / "local"
RECORDINGS = PROJECT_ROOT / "recordings"


def find_animations(folder: Path = ASSETS) -> list[tuple[str, Path]]:
    """Prepared animations as (name, path), sorted by name."""
    found = sorted(folder.glob("*/animation.npz")) if folder.is_dir() else []
    return [(p.parent.name, p) for p in found]


def pretty(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").strip().capitalize()


def logo(size: int) -> ImageTk.PhotoImage:
    s = 4
    big = size * s
    grad = Image.new("RGBA", (big, big))
    top, bottom = T.hex_rgb(T.CYAN), T.hex_rgb(T.BLUE)
    px = ImageDraw.Draw(grad)
    for y in range(big):
        a = y / (big - 1)
        px.line((0, y, big, y), fill=tuple(int(top[i] + (bottom[i] - top[i]) * a) for i in range(3)) + (255,))
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), int(big * 0.3), fill=255)
    out = Image.new("RGBA", (big, big), (*T.hex_rgb(T.BG), 255))
    out.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(out)
    # A ring with a tracked point: the shape of what the app does
    c, r, w = big / 2, big * 0.27, big * 0.075
    d.ellipse((c - r, c - r, c + r, c + r), outline=(255, 255, 255, 255), width=int(w))
    dot = big * 0.08
    d.ellipse((c - dot, c - dot, c + dot, c + dot), fill=(255, 255, 255, 255))
    return T.Photo(out.resize((size, size), Image.LANCZOS))


class App:
    def __init__(self, root: tk.Tk, db_path: Path | None = None, headless: bool = False):
        self.root = root
        self.headless = headless
        self.db_path = Path(db_path) if db_path else DEFAULT_DB
        self.settings = ProcessingSettings()
        self.calibration = None
        self.flags = OverlayFlags(True, True, True, True)
        self.camera_index = 0
        self.save_original = False
        self.recordings_dir = RECORDINGS
        self.animations = find_animations()
        self.effect = self.animations[0][0] if self.animations else "grid"
        self._sprites = {}
        self._sprite_lock = threading.Lock()
        W.init(root)

        root.title("VOIND")
        root.configure(bg=T.BG)
        root.geometry("1480x940")
        root.minsize(1200, 760)
        self._icon = logo(64)
        root.iconphoto(True, self._icon)
        T.dark_title_bar(root)

        rail = tk.Frame(root, bg=T.BG, width=92)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        self._logo = logo(40)
        tk.Label(rail, image=self._logo, bg=T.BG).pack(pady=(20, 22))
        self.nav = {}
        for key, icon, label in (("surface", "surface", "Surface"), ("live", "diagnostics", "Diagnostics"),
                                 ("replay", "replay", "Replay"), ("settings", "settings", "Settings")):
            item = W.NavItem(rail, icon, label, lambda k=key: self.show(k))
            item.pack(pady=2)
            self.nav[key] = item
        tk.Label(rail, text=f"v{__version__}", bg=T.BG, fg=T.TEXT3, font=W.F.tiny).pack(side="bottom", pady=14)

        self.content = tk.Frame(root, bg=T.SURFACE)
        self.content.pack(side="left", fill="both", expand=True)
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)
        self.toaster = W.Toaster(self.content)

        from .live import LivePage
        from .replay import ReplayPage
        from .settings import SettingsPage
        from .studio import SurfacePage
        self.surface = SurfacePage(self.content, self)
        self.live = LivePage(self.content, self)
        self.replay = ReplayPage(self.content, self)
        self.settings_page = SettingsPage(self.content, self)
        self.pages = {"surface": self.surface, "live": self.live, "replay": self.replay,
                      "settings": self.settings_page}
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")
        self.page = None
        self.show("surface")

        root.bind("<KeyPress>", self._key)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._closing_since = None
        self._poll()

    # -- navigation ----------------------------------------------------------
    def show(self, key: str):
        if key == self.page:
            return
        if self.page == "replay":
            self.replay.pause()
        self.page = key
        self.pages[key].tkraise()
        for k, item in self.nav.items():
            item.set_active(k == key)
        if key == "replay" and self.replay.data is None:
            self.replay.refresh_library()

    def toast(self, text: str, level: str = "info", ms: int = 3800):
        self.toaster.show(text, level, ms)

    # -- sources and effects ----------------------------------------------------
    def claim_source(self, page, retry) -> bool:
        """One camera or video at a time: stop the other page's source, then retry."""
        busy = [p for p in (self.surface, self.live) if p is not page and p.worker is not None
                and p.worker.is_alive()]
        if not busy:
            self._claim_tries = 0
            return True
        for p in busy:
            p._pending = None
            p.stop()
        self._claim_tries = getattr(self, "_claim_tries", 0) + 1
        if self._claim_tries < 200:
            self.root.after(40, retry)
        return False

    def effect_label(self) -> str:
        return "Alignment grid" if self.effect == "grid" else pretty(self.effect)

    def sprite_loader(self):
        """A callable that loads (once) and returns the chosen animation, for a worker thread to run."""
        name = self.effect if self.effect != "grid" else (self.animations[0][0] if self.animations else None)
        path = dict(self.animations).get(name)

        def load():
            if path is None:
                return None
            with self._sprite_lock:
                if name not in self._sprites:
                    from ..compositor import Sprite
                    from ..cutout import Animation
                    self._sprites[name] = Sprite.from_animation(Animation.load(path), pretty(name))
                return self._sprites[name]
        return load

    def set_effect(self, name: str):
        self.effect = name
        self.surface.apply_effect()

    # -- overlays ------------------------------------------------------------
    def set_flag(self, key: str, value: bool):
        setattr(self.flags, key, value)
        for card in (self.live.view_card, self.replay.view_card):
            card.sync(self.flags)
        self.live.redraw_frame()
        self.replay.redraw_frame()

    # -- keys ------------------------------------------------------------------
    def _key(self, event):
        if isinstance(event.widget, tk.Entry):
            return
        k = event.keysym
        if self.page == "surface":
            self.surface.key(k)
            return
        if self.page == "settings":
            return
        if k in ("o", "O"):
            self.set_flag("enabled", not self.flags.enabled)
        elif k == "space":
            (self.replay.toggle_play if self.page == "replay" else self.live.toggle_pause)()
        elif self.page == "replay" and k in ("Left", "Right"):
            self.replay.step(-1 if k == "Left" else 1)
        elif self.page == "replay" and k in ("bracketleft", "bracketright"):
            self.replay.jump_incident(-1 if k == "bracketleft" else 1)
        elif self.page == "live" and k in ("r", "R"):
            self.live.reset_reference()

    # -- lifecycle ---------------------------------------------------------------
    def _poll(self):
        T.reap_photos()
        self.surface.poll()
        self.live.poll()
        if self._closing_since is not None:
            alive = any(p.worker is not None and p.worker.is_alive() for p in (self.surface, self.live))
            if not alive or self.root.tk.call("clock", "milliseconds") - self._closing_since > 8000:
                self.replay.close()
                self.root.destroy()
                return
        self.root.after(15, self._poll)

    def close(self):
        if self._closing_since is not None:
            return
        self._closing_since = self.root.tk.call("clock", "milliseconds")
        busy = False
        for page in (self.surface, self.live):
            page._pending = None
            page.stop()
            busy = busy or page.worker is not None
        if busy:
            self.toast("Closing: releasing the camera and finishing any recording…", "info", 8000)


def run_app() -> None:
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()
