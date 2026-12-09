"""Widget kit: everything drawn with antialiased shapes from ``theme``."""

from __future__ import annotations

import tkinter as tk

from PIL import Image, ImageDraw, ImageTk

from . import theme as T

F: T.Fonts | None = None  # set once by the app


def init(root) -> None:
    global F
    F = T.Fonts(root)
    T._photo_cache.clear()   # images belong to one Tk interpreter; a new window needs its own


def _bind_click(widget, enter, leave, press, release):
    widget.bind("<Enter>", enter)
    widget.bind("<Leave>", leave)
    widget.bind("<ButtonPress-1>", press)
    widget.bind("<ButtonRelease-1>", release)


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

class Card(tk.Frame):
    """Rounded surface hosting ``self.body``. Sizes to its content unless given a height."""

    def __init__(self, parent, bg: str, fill: str = T.CARD, pad=(18, 16), radius: int = 16,
                 height: int | None = None, outline: str | None = None):
        super().__init__(parent, bg=bg)
        self.fill, self.parent_bg, self.radius, self.outline = fill, bg, radius, outline
        self._bg = tk.Label(self, bg=bg, bd=0, highlightthickness=0)
        self._bg.place(x=0, y=0, relwidth=1, relheight=1)
        self.body = tk.Frame(self, bg=fill)
        self.body.pack(fill="both", expand=True, padx=pad[0], pady=pad[1])
        if height is not None:
            self.configure(height=height)
            self.pack_propagate(False)
        self.bind("<Configure>", self._layout)
        self._size = None

    def _layout(self, e):
        if (e.width, e.height) != self._size and e.width > 2 and e.height > 2:
            self._size = (e.width, e.height)
            self._bg.configure(image=T.rounded_photo(e.width, e.height, self.radius, self.fill,
                                                     self.parent_bg, self.outline))


class ScrollArea(tk.Frame):
    """Vertically scrolling column with wheel support and no visible scrollbar."""

    def __init__(self, parent, bg: str):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.body = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=(0, 0, 1, self.body.winfo_reqheight())))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.bind_all("<MouseWheel>", self._wheel, add="+")

    def _wheel(self, event):
        w = event.widget
        try:
            while w is not None and w is not self:
                w = w.master
        except AttributeError:
            return
        if w is self and self.body.winfo_reqheight() > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-event.delta / 120) * 3, "units")

    def to_top(self):
        self.canvas.yview_moveto(0)


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------

VARIANTS = {
    # fill, hover, pressed, text
    "primary": (T.BLUE, T.blend("#ffffff", T.BLUE, 0.12), T.blend("#000000", T.BLUE, 0.15), "#ffffff"),
    "secondary": (T.RAISED, T.RAISED_HI, T.blend("#ffffff", T.RAISED_HI, 0.06), T.TEXT),
    "danger": (T.blend(T.RED, T.CARD, 0.16), T.blend(T.RED, T.CARD, 0.26), T.blend(T.RED, T.CARD, 0.34), T.RED),
    "solid_danger": (T.RED, T.blend("#ffffff", T.RED, 0.12), T.blend("#000000", T.RED, 0.15), "#ffffff"),
    "ghost": (None, T.RAISED, T.RAISED_HI, T.TEXT2),
    "accent": (T.blend(T.BLUE, T.CARD, 0.2), T.blend(T.BLUE, T.CARD, 0.3), T.blend(T.BLUE, T.CARD, 0.38), "#8cc4ff"),
}


class Button(tk.Canvas):
    def __init__(self, parent, text: str = "", icon: str | None = None, command=None,
                 variant: str = "secondary", bg: str = T.CARD, height: int = 34, radius: int = 10,
                 width: int | None = None, tip: str | None = None, round_: bool = False):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, height=height, cursor="hand2")
        self.command, self.variant, self.parent_bg = command, variant, bg
        self.h, self.radius, self.fixed_w, self.round = height, radius, width, round_
        self.enabled, self._hover, self._down = True, False, False
        self._img = self.create_image(0, 0, anchor="nw")
        self._icon = self.create_text(0, 0, font=F.icon, anchor="center")
        self._text = self.create_text(0, 0, font=F.body_sb, anchor="center")
        self.set(text, icon)
        _bind_click(self, self._enter, self._leave, self._press, self._release)

    def set(self, text: str | None = None, icon: str | None = None, variant: str | None = None):
        if text is not None:
            self.text = text
        if icon is not None:
            self.icon = icon or None
        elif not hasattr(self, "icon"):
            self.icon = None
        if variant:
            self.variant = variant
        tw = F.body_sb.measure(self.text) if self.text else 0
        iw = 16 if self.icon else 0
        gap = 8 if (tw and iw) else 0
        w = self.fixed_w or (tw + iw + gap + 32 if tw else self.h)
        self.w = w
        self.configure(width=w)
        x0 = (w - (tw + iw + gap)) / 2
        self.coords(self._icon, x0 + iw / 2, self.h / 2 + 1)
        self.coords(self._text, x0 + iw + gap + tw / 2, self.h / 2)
        self.itemconfigure(self._icon, text=T.ICON.get(self.icon, self.icon or ""))
        self.itemconfigure(self._text, text=self.text)
        self._paint()

    def set_enabled(self, on: bool):
        self.enabled = on
        self.configure(cursor="hand2" if on else "arrow")
        self._paint()

    def _paint(self):
        fill, hover, pressed, fg = VARIANTS[self.variant]
        colour = pressed if (self._down and self._hover) else hover if self._hover else fill
        if not self.enabled:
            colour = None if fill is None else T.blend(fill, self.parent_bg, 0.45)
            fg = T.TEXT3
        r = self.h // 2 if self.round else self.radius
        self.itemconfigure(self._img, image=T.rounded_photo(self.w, self.h, r, colour or self.parent_bg,
                                                            self.parent_bg))
        self.itemconfigure(self._icon, fill=fg)
        self.itemconfigure(self._text, fill=fg)

    def _enter(self, _e):
        self._hover = self.enabled
        self._paint()

    def _leave(self, _e):
        self._hover = False
        self._paint()

    def _press(self, _e):
        if self.enabled:
            self._down = True
            self._paint()

    def _release(self, _e):
        fire = self._down and self._hover and self.enabled
        self._down = False
        self._paint()
        if fire and self.command:
            self.command()


class Segmented(tk.Canvas):
    def __init__(self, parent, options, value, command=None, bg: str = T.CARD, height: int = 30,
                 min_seg: int = 46):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, height=height, cursor="hand2")
        self.options = [(v, str(l)) for v, l in options]
        self.value, self.command, self.parent_bg, self.h = value, command, bg, height
        self.enabled = True
        self.seg_w = [max(min_seg, F.small_sb.measure(l) + 24) for _, l in self.options]
        self.w = sum(self.seg_w) + 4
        self.configure(width=self.w)
        self.bind("<ButtonRelease-1>", self._click)
        self._draw()

    def _draw(self):
        self.delete("all")
        self._imgs = [T.rounded_photo(self.w, self.h, 9, T.RAISED, self.parent_bg)]
        self.create_image(0, 0, anchor="nw", image=self._imgs[0])
        x = 2
        for (v, label), sw in zip(self.options, self.seg_w):
            on = v == self.value
            if on:
                img = T.rounded_photo(sw, self.h - 4, 7, "#3d3e45" if self.enabled else T.RAISED_HI, T.RAISED)
                self._imgs.append(img)
                self.create_image(x, 2, anchor="nw", image=img)
            colour = (T.TEXT if on else T.TEXT2) if self.enabled else T.TEXT3
            self.create_text(x + sw / 2, self.h / 2, text=label, fill=colour,
                             font=F.small_sb if on else F.small)
            x += sw

    def _click(self, e):
        if not self.enabled:
            return
        x = 2
        for (v, _), sw in zip(self.options, self.seg_w):
            if x <= e.x < x + sw:
                if v != self.value:
                    self.value = v
                    self._draw()
                    if self.command:
                        self.command(v)
                return
            x += sw

    def set(self, value):
        self.value = value
        self._draw()

    def set_enabled(self, on: bool):
        self.enabled = on
        self.configure(cursor="hand2" if on else "arrow")
        self._draw()


class Slider(tk.Canvas):
    """A horizontal 0-1 slider with a filled track and a round knob."""

    def __init__(self, parent, value: float = 1.0, command=None, bg: str = T.CARD, width: int = 140,
                 height: int = 30):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, width=width, height=height, cursor="hand2")
        self.value, self.command, self.parent_bg = float(value), command, bg
        self.w, self.h, self.enabled = width, height, True
        for ev in ("<Button-1>", "<B1-Motion>"):
            self.bind(ev, self._drag)
        self._draw()

    def _draw(self):
        self.delete("all")
        pad, th = 10, 6
        span = self.w - 2 * pad
        x = pad + span * self.value
        y0 = (self.h - th) // 2
        self._track = T.rounded_photo(span, th, th // 2, T.RAISED_HI, self.parent_bg)
        self.create_image(pad, y0, anchor="nw", image=self._track)
        if x - pad >= th:
            self._fill = T.rounded_photo(int(x - pad), th, th // 2, T.BLUE if self.enabled else T.TEXT3,
                                         self.parent_bg)
            self.create_image(pad, y0, anchor="nw", image=self._fill)
        self._knob = T.circle_photo(18, "#ffffff" if self.enabled else T.TEXT3)
        self.create_image(x - 9, self.h / 2 - 9, anchor="nw", image=self._knob)

    def _drag(self, e):
        if not self.enabled:
            return
        pad = 10
        self.set(min(1.0, max(0.0, (e.x - pad) / (self.w - 2 * pad))))
        if self.command:
            self.command(self.value)

    def set(self, value: float):
        self.value = float(value)
        self._draw()

    def set_enabled(self, on: bool):
        self.enabled = on
        self.configure(cursor="hand2" if on else "arrow")
        self._draw()


class Toggle(tk.Canvas):
    def __init__(self, parent, value: bool = False, command=None, bg: str = T.CARD):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, width=40, height=24, cursor="hand2")
        self.value, self.command, self.parent_bg, self.enabled = value, command, bg, True
        self.bind("<ButtonRelease-1>", self._click)
        self._draw()

    def _draw(self):
        self.delete("all")
        track = (T.GREEN if self.value else "#3a3b41") if self.enabled else T.RAISED
        self._t = T.rounded_photo(40, 24, 12, track, self.parent_bg)
        self._k = T.circle_photo(20, "#ffffff" if self.enabled else T.TEXT3)
        self.create_image(0, 0, anchor="nw", image=self._t)
        self.create_image(18 if self.value else 2, 2, anchor="nw", image=self._k)

    def _click(self, _e):
        if self.enabled:
            self.set(not self.value)
            if self.command:
                self.command(self.value)

    def set(self, value: bool):
        self.value = bool(value)
        self._draw()

    def get(self) -> bool:
        return self.value

    def set_enabled(self, on: bool):
        self.enabled = on
        self._draw()


class Badge(tk.Canvas):
    """Pill with a coloured dot: state and status labels."""

    def __init__(self, parent, text: str = "", colour: str = T.GREY, bg: str = T.SURFACE, height: int = 28,
                 dot: bool = True):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, height=height)
        self.parent_bg, self.h, self.dot = bg, height, dot
        self._key = None
        self.set(text, colour)

    def set(self, text: str, colour: str):
        if (text, colour) == self._key:
            return
        self._key = (text, colour)
        self.delete("all")
        tw = F.small_sb.measure(text)
        dot_w = 14 if self.dot else 0
        w = tw + dot_w + 24
        self.configure(width=w)
        self._img = T.rounded_photo(w, self.h, self.h // 2, T.blend(colour, self.parent_bg, 0.16), self.parent_bg)
        self.create_image(0, 0, anchor="nw", image=self._img)
        if self.dot:
            self._dot = T.circle_photo(8, colour)
            self.create_image(12, self.h / 2 - 4, anchor="nw", image=self._dot)
        self.create_text(12 + dot_w, self.h / 2, text=text, fill=colour, font=F.small_sb, anchor="w")


def sparkline(values, w: int, h: int, colour: str, bg: str) -> ImageTk.PhotoImage:
    """Antialiased line with a soft fill. ``None`` values leave gaps."""
    big = Image.new("RGBA", (w * 2, h * 2), (*T.hex_rgb(bg), 255))
    vals = [v for v in values if v is not None]
    if len(values) >= 2 and vals:
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            lo, hi = lo - 1, hi + 1
        span = hi - lo
        n = len(values)
        pts_runs, run = [], []
        for i, v in enumerate(values):
            if v is None:
                if run:
                    pts_runs.append(run)
                run = []
                continue
            x = i / (n - 1) * (w * 2 - 2) + 1
            y = (h * 2 - 3) - (v - lo) / span * (h * 2 - 6)
            run.append((x, y))
        if run:
            pts_runs.append(run)
        layer = Image.new("RGBA", big.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        rgb = T.hex_rgb(colour)
        for run in pts_runs:
            if len(run) >= 2:
                d.polygon(run + [(run[-1][0], h * 2), (run[0][0], h * 2)], fill=(*rgb, 40))
                d.line(run, fill=(*rgb, 255), width=3, joint="curve")
        big = Image.alpha_composite(big, layer)
    return T.Photo(big.resize((w, h), Image.LANCZOS))


class Tile(tk.Canvas):
    """Metric tile: caption, large value, optional unit and sparkline."""

    def __init__(self, parent, label: str, bg: str = T.CARD, height: int = 86, spark: bool = True):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, height=height)
        self.parent_bg, self.h, self.spark = bg, height, spark
        self.fill = T.blend("#ffffff", T.CARD, 0.035)
        self._img = self.create_image(0, 0, anchor="nw")
        self._label = self.create_text(12, 11, text=label, fill=T.TEXT3, font=F.small, anchor="nw")
        self._value = self.create_text(12, 28, text="—", fill=T.TEXT, font=F.metric, anchor="nw")
        self._unit = self.create_text(12, 36, text="", fill=T.TEXT3, font=F.small, anchor="nw")
        self._spark = self.create_image(10, height - 28, anchor="nw")
        self._series, self._colour, self._width = [], T.CYAN, 0
        self.bind("<Configure>", self._layout)

    def _layout(self, e):
        self._width = e.width
        self.itemconfigure(self._img, image=T.rounded_photo(e.width, e.height, 12, self.fill, self.parent_bg))
        self._draw_spark()

    def set(self, value: str, colour: str = T.TEXT, unit: str = ""):
        self.itemconfigure(self._value, text=value, fill=colour)
        x = 12 + F.metric.measure(value) + 4
        self.coords(self._unit, x, 36)
        self.itemconfigure(self._unit, text=unit)

    def series(self, values, colour: str = T.CYAN):
        self._series, self._colour = list(values), colour
        self._draw_spark()

    def _draw_spark(self):
        if not self.spark or self._width < 30:
            return
        self._spark_img = sparkline(self._series, self._width - 20, 20, self._colour, self.fill)
        self.itemconfigure(self._spark, image=self._spark_img)


class KeyValue(tk.Frame):
    """A label on the left and a value on the right, for compact detail rows."""

    def __init__(self, parent, key: str, bg: str = T.CARD, wrap: int = 190):
        super().__init__(parent, bg=bg)
        self.columnconfigure(1, weight=1)
        tk.Label(self, text=key, bg=bg, fg=T.TEXT3, font=F.small, anchor="w").grid(row=0, column=0, sticky="nw")
        self.value = tk.Label(self, text="—", bg=bg, fg=T.TEXT2, font=F.small, anchor="e",
                              justify="right", wraplength=wrap)
        self.value.grid(row=0, column=1, sticky="ne", padx=(12, 0))

    def set(self, text: str, colour: str = T.TEXT2):
        if self.value.cget("text") != text or self.value.cget("fg") != colour:
            self.value.configure(text=text, fg=colour)


def section_title(parent, text: str, bg: str = T.CARD, right: tk.Widget | None = None) -> tk.Frame:
    row = tk.Frame(parent, bg=bg)
    tk.Label(row, text=text, bg=bg, fg=T.TEXT, font=F.heading, anchor="w").pack(side="left")
    return row


class Toaster:
    """Transient notifications in the top-right corner of a container."""

    def __init__(self, parent):
        self.parent = parent
        self.canvas: tk.Canvas | None = None
        self._job = None

    def show(self, text: str, level: str = "info", ms: int = 3800):
        if self.canvas is not None:
            self.canvas.destroy()
        if self._job:
            self.parent.after_cancel(self._job)
        colour = {"ok": T.GREEN, "info": T.BLUE, "warn": T.ORANGE, "bad": T.RED}.get(level, T.BLUE)
        icon = {"ok": "check", "info": "info", "warn": "warning", "bad": "error"}.get(level, "info")
        wrap = 340
        lines = tk.Label(self.parent, text=text, font=F.body, wraplength=wrap, justify="left")
        lines.update_idletasks()
        tw, th = lines.winfo_reqwidth(), lines.winfo_reqheight()
        lines.destroy()
        w, h = min(wrap, tw) + 64, max(52, th + 28)
        c = tk.Canvas(self.parent, width=w, height=h, bg=T.SURFACE, highlightthickness=0, bd=0)
        c._img = T.rounded_photo(w, h, 14, T.RAISED, T.SURFACE, T.LINE)
        c.create_image(0, 0, anchor="nw", image=c._img)
        c.create_text(24, h / 2 + 1, text=T.ICON[icon], font=F.icon_lg, fill=colour)
        c.create_text(46, h / 2, text=text, font=F.body, fill=T.TEXT, anchor="w", width=wrap)
        c.place(relx=0.5, y=20, anchor="n")
        tk.Misc.tkraise(c)
        c.bind("<Button-1>", lambda _e: self.hide())
        self.canvas = c
        self._job = self.parent.after(ms, self.hide)

    def hide(self):
        if self.canvas is not None:
            self.canvas.destroy()
            self.canvas = None
        self._job = None


class NavItem(tk.Canvas):
    def __init__(self, parent, icon: str, label: str, command):
        super().__init__(parent, bg=T.BG, highlightthickness=0, bd=0, width=88, height=62, cursor="hand2")
        self.command, self.active, self.hover = command, False, False
        self._bgimg = self.create_image(12, 2, anchor="nw")
        self._bar = self.create_image(0, 19, anchor="nw")
        self._icon = self.create_text(44, 23, text=T.ICON[icon], font=F.icon_lg)
        self._label = self.create_text(44, 45, text=label, font=F.nav)
        _bind_click(self, self._enter, self._leave, lambda _e: None, self._release)
        self._paint()

    def _paint(self):
        fill = T.RAISED if self.active else (T.blend("#ffffff", T.BG, 0.05) if self.hover else None)
        self._bg = T.rounded_photo(64, 58, 14, fill or T.BG, T.BG)
        self.itemconfigure(self._bgimg, image=self._bg)
        self._barimg = T.rounded_photo(4, 24, 2, T.BLUE if self.active else T.BG, T.BG)
        self.itemconfigure(self._bar, image=self._barimg)
        colour = T.TEXT if self.active else (T.TEXT2 if self.hover else T.TEXT3)
        self.itemconfigure(self._icon, fill=T.BLUE if self.active else colour)
        self.itemconfigure(self._label, fill=colour)

    def set_active(self, on: bool):
        self.active = on
        self._paint()

    def _enter(self, _e):
        self.hover = True
        self._paint()

    def _leave(self, _e):
        self.hover = False
        self._paint()

    def _release(self, _e):
        if self.hover:
            self.command()


def ellipsize(font, text: str, width: int) -> str:
    if font.measure(text) <= width:
        return text
    while text and font.measure(text + "…") > width:
        text = text[:-1]
    return text.rstrip() + "…"


class ListRow(tk.Canvas):
    """Clickable two-line row with a leading marker, used for incidents and sessions."""

    def __init__(self, parent, title: str, subtitle: str, meta: str = "", marker: str = "",
                 colour: str = T.GREY, command=None, bg: str = T.CARD, height: int = 58,
                 bar: list[tuple[float, str]] | None = None, icon: str | None = None):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, height=height, cursor="hand2")
        self.parent_bg, self.h, self.command = bg, height, command
        self.title, self.subtitle, self.meta, self.marker, self.colour = title, subtitle, meta, marker, colour
        self.bar, self.icon = bar, icon
        self.hover = self.selected = False
        _bind_click(self, self._enter, self._leave, lambda _e: None, self._release)
        self.bind("<Configure>", lambda _e: self._draw())

    def _draw(self):
        w = self.winfo_width()
        if w < 40:
            return
        self.delete("all")
        fill = T.RAISED_HI if self.selected else (T.RAISED if self.hover else self.parent_bg)
        self._bg = T.rounded_photo(w, self.h, 12, fill, self.parent_bg)
        self.create_image(0, 0, anchor="nw", image=self._bg)
        cy = self.h / 2
        if self.icon:
            self._disc = T.rounded_photo(36, 36, 10, T.blend(self.colour, fill, 0.18), fill)
            self.create_image(10, cy - 18, anchor="nw", image=self._disc)
            self.create_text(28, cy + 1, text=T.ICON.get(self.icon, self.icon), font=F.icon, fill=self.colour)
        else:
            self._disc = T.circle_photo(24, T.blend(self.colour, fill, 0.22), fill)
            self.create_image(14, cy - 12, anchor="nw", image=self._disc)
            self.create_text(26, cy, text=self.marker, font=F.small_sb, fill=self.colour)
        x = 58 if self.icon else 50
        meta_w = F.small.measure(self.meta) + 14 if self.meta else 0
        text_w = w - x - meta_w - 12
        dy = 9 if self.bar else 0
        self.create_text(x, cy - 10 - dy / 2, text=ellipsize(F.body_sb, self.title, text_w), anchor="w",
                         font=F.body_sb, fill=T.TEXT)
        self.create_text(x, cy + 10 - dy / 2, text=ellipsize(F.small, self.subtitle, text_w), anchor="w",
                         font=F.small, fill=T.TEXT2)
        if self.meta:
            self.create_text(w - 14, cy - dy / 2, text=self.meta, anchor="e", font=F.small, fill=T.TEXT3)
        if self.bar:
            bw = w - x - 14
            img = Image.new("RGBA", (max(bw, 1), 4), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            pos = 0.0
            for frac, colour in self.bar:
                d.rectangle((pos * bw, 0, (pos + frac) * bw, 4), fill=(*T.hex_rgb(colour), 255))
                pos += frac
            mask = T.rounded_pil(max(bw, 1), 4, 2, "#ffffff", None).getchannel("A")
            base = Image.new("RGBA", img.size, (*T.hex_rgb(fill), 255))
            base.paste(img, (0, 0), mask)
            self._barimg = T.Photo(base)
            self.create_image(x, cy + 19, anchor="nw", image=self._barimg)

    def set_selected(self, on: bool):
        self.selected = on
        self._draw()

    def _enter(self, _e):
        self.hover = True
        self._draw()

    def _leave(self, _e):
        self.hover = False
        self._draw()

    def _release(self, _e):
        if self.hover and self.command:
            self.command()
