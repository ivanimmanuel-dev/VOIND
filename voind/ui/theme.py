"""Colours, type and shape rendering shared by every widget.

Rounded shapes are rendered with Pillow at 3x and downsampled, because Tk's
canvas draws curves without antialiasing. Rendered images are cached by size
and colour, so redrawing a card or button costs a dictionary lookup.
"""

from __future__ import annotations

import sys
import threading
import tkinter
import tkinter.font as tkfont
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageTk

_orphans: list = []


def _on_tk_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


class _TkPhoto(tkinter.PhotoImage):
    """Tk's own image object, deleted on the Tk thread whichever thread frees it."""

    def __del__(self) -> None:
        if _on_tk_thread():
            super().__del__()
        elif self.name:
            _orphans.append((self.tk, self.name))
            self.name = None


class Photo(ImageTk.PhotoImage):
    """A Pillow PhotoImage that is safe to free from any thread.

    Tk may only be called from the thread that created it. Widgets reference
    their parents and children, so the images they hold are freed by Python's
    cycle collector, which runs on whichever thread happens to be allocating,
    often a video worker. Deleting a Tk image from there stalls the worker
    until the Tk thread answers, or fails outright. Images freed off the Tk
    thread are parked instead, and ``reap_photos`` deletes them on the Tk
    thread.
    """

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self._PhotoImage__photo.__class__ = _TkPhoto

    def __del__(self) -> None:
        if _on_tk_thread():
            super().__del__()


def reap_photos() -> None:
    """Delete images that were freed on another thread. Call from the Tk thread."""
    while _orphans:
        app, name = _orphans.pop()
        try:
            app.call("image", "delete", name)
        except Exception:
            pass                        # the window it belonged to is already gone


# Surfaces, darkest to lightest
BG = "#0e0f11"        # window chrome and navigation rail
SURFACE = "#141517"   # page background
CARD = "#1c1d21"      # cards
RAISED = "#26272c"    # controls, hover, tiles
RAISED_HI = "#303137" # pressed / selected control
LINE = "#2b2c31"

TEXT = "#f2f2f7"
TEXT2 = "#aeaeb2"
TEXT3 = "#6e6e76"

BLUE = "#0a84ff"
GREEN = "#30d158"
ORANGE = "#ff9f0a"
RED = "#ff453a"
GREY = "#8e8e93"
CYAN = "#64d2ff"
PURPLE = "#bf5af2"

STATE_COLOUR = {"TRACKING": GREEN, "DEGRADED": ORANGE, "RECOVERING": ORANGE, "LOST": RED, "INITIALIZING": GREY}
STATE_LABEL = {"TRACKING": "Tracking", "DEGRADED": "Degraded", "RECOVERING": "Recovering",
               "LOST": "Lost", "INITIALIZING": "Starting"}
LEVEL_COLOUR = {"ok": GREEN, "info": GREY, "warn": ORANGE, "bad": RED}

# Segoe Fluent Icons code points
ICON = {
    "live": "\uE714", "replay": "\uE81C", "settings": "\uE713", "camera": "\uE722",
    "folder": "\uE838", "play": "\uE768", "pause": "\uE769", "stop": "\uE71A",
    "prev": "\uE892", "next": "\uE893", "back": "\uE76B", "forward": "\uE76C",
    "reset": "\uE72C", "record": "\uE7C8", "report": "\uE8A5", "warning": "\uE7BA",
    "error": "\uE783", "info": "\uE946", "check": "\uE73E", "video": "\uE8B2",
    "library": "\uE8F1", "database": "\uE8B7", "open": "\uE8A7", "eye": "\uE890",
    "surface": "\uE8B9", "diagnostics": "\uE9D9", "select": "\uE7C5", "undo": "\uE7A7",
    "close": "\uE711", "grid": "\uE80A",
}

SS = 3  # supersampling factor for shape rendering


def hex_rgb(colour: str) -> tuple[int, int, int]:
    c = colour.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def blend(fg: str, bg: str, alpha: float) -> str:
    f, b = hex_rgb(fg), hex_rgb(bg)
    return "#%02x%02x%02x" % tuple(int(round(b[i] + (f[i] - b[i]) * alpha)) for i in range(3))


class Fonts:
    """Tk fonts, created once a root window exists."""

    def __init__(self, root):
        fam = set(tkfont.families(root))
        disp = "Segoe UI Variable Display" if "Segoe UI Variable Display" in fam else "Segoe UI"
        disp_sb = "Segoe UI Variable Display Semib" if "Segoe UI Variable Display Semib" in fam else disp
        text = "Segoe UI Variable Text" if "Segoe UI Variable Text" in fam else "Segoe UI"
        text_sb = "Segoe UI Variable Text Semibold" if "Segoe UI Variable Text Semibold" in fam else text
        small = "Segoe UI Variable Small" if "Segoe UI Variable Small" in fam else "Segoe UI"
        icons = "Segoe Fluent Icons" if "Segoe Fluent Icons" in fam else "Segoe MDL2 Assets"
        mono = "Cascadia Mono" if "Cascadia Mono" in fam else "Consolas"
        bold_disp = () if disp_sb != disp else ("bold",)
        bold_text = () if text_sb != text else ("bold",)

        def f(family, size, *style):
            return tkfont.Font(root=root, family=family, size=size, weight="bold" if "bold" in style else "normal")

        self.title = f(disp_sb, 20, *bold_disp)
        self.hero = f(disp_sb, 22, *bold_disp)
        self.metric = f(disp_sb, 17, *bold_disp)
        self.heading = f(text_sb, 11, *bold_text)
        self.body_sb = f(text_sb, 10, *bold_text)
        self.body = f(text, 10)
        self.small = f(small, 9)
        self.small_sb = f(text_sb, 9, *bold_text)
        self.tiny = f(small, 8)
        self.mono = f(mono, 9)
        self.icon = f(icons, 12)
        self.icon_lg = f(icons, 15)
        self.icon_xl = f(icons, 30)
        self.nav = f(small, 8)


_FONT_DIR = Path("C:/Windows/Fonts") if sys.platform == "win32" else None


@lru_cache(maxsize=32)
def pil_font(size: int, weight: str = "regular") -> ImageFont.ImageFont:
    names = {"regular": ["segoeui.ttf", "DejaVuSans.ttf"],
             "semibold": ["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]}[weight]
    for name in names:
        for candidate in ([_FONT_DIR / name] if _FONT_DIR else []) + [Path(name)]:
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Antialiased shapes
# ---------------------------------------------------------------------------

def _rgba(colour: str | None, alpha: int = 255):
    if colour is None:
        return (0, 0, 0, 0)
    return (*hex_rgb(colour), alpha)


@lru_cache(maxsize=512)
def rounded_pil(w: int, h: int, r: int, fill: str | None, bg: str | None,
                outline: str | None = None, width: int = 1) -> Image.Image:
    """RGBA rounded rectangle. ``bg=None`` gives transparent corners."""
    w, h = max(w, 1), max(h, 1)
    big = Image.new("RGBA", (w * SS, h * SS), _rgba(bg) if bg else (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    r = max(0, min(r, w // 2, h // 2))
    if outline:
        d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), r * SS, fill=_rgba(outline))
        inset = width * SS
        d.rounded_rectangle((inset, inset, w * SS - 1 - inset, h * SS - 1 - inset), max(0, (r - width) * SS),
                            fill=_rgba(fill) if fill else (_rgba(bg) if bg else (0, 0, 0, 0)))
    else:
        d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), r * SS, fill=_rgba(fill))
    return big.resize((w, h), Image.LANCZOS)


_photo_cache: dict = {}


def rounded_photo(w: int, h: int, r: int, fill: str | None, bg: str | None,
                  outline: str | None = None, width: int = 1) -> ImageTk.PhotoImage:
    key = (w, h, r, fill, bg, outline, width)
    photo = _photo_cache.get(key)
    if photo is None:
        if len(_photo_cache) > 600:
            _photo_cache.clear()
        photo = Photo(rounded_pil(w, h, r, fill, bg, outline, width))
        _photo_cache[key] = photo
    return photo


@lru_cache(maxsize=64)
def circle_pil(d: int, fill: str, bg: str | None = None) -> Image.Image:
    big = Image.new("RGBA", (d * SS, d * SS), _rgba(bg) if bg else (0, 0, 0, 0))
    ImageDraw.Draw(big).ellipse((0, 0, d * SS - 1, d * SS - 1), fill=_rgba(fill))
    return big.resize((d, d), Image.LANCZOS)


def circle_photo(d: int, fill: str, bg: str | None = None) -> ImageTk.PhotoImage:
    key = ("circle", d, fill, bg)
    photo = _photo_cache.get(key)
    if photo is None:
        photo = Photo(circle_pil(d, fill, bg))
        _photo_cache[key] = photo
    return photo


def dark_title_bar(window) -> None:
    """Match the Windows 11 title bar to the app's chrome."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        dwm = ctypes.windll.dwmapi
        on = ctypes.c_int(1)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))  # immersive dark mode
        r, g, b = hex_rgb(BG)
        caption = ctypes.c_int(r | (g << 8) | (b << 16))
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))  # caption colour
        tr, tg, tb = hex_rgb(TEXT2)
        text = ctypes.c_int(tr | (tg << 8) | (tb << 16))
        dwm.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text), ctypes.sizeof(text))  # caption text
    except Exception:
        pass
